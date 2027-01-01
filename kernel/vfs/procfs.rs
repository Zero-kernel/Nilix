//! Process filesystem (procfs)
//!
//! Provides /proc virtual filesystem with process information:
//! - /proc/self - Symlink to current process directory
//! - /proc/thread-self - Symlink to the calling task's `<tgid>/task/<tid>`
//! - /proc/[pid]/ - Per-process directory (listed for thread-group leaders;
//!   any task id resolves)
//! - /proc/[pid]/task/[tid]/ - Per-task directories of pid's thread group
//! - /proc/[pid]/status - Process status
//! - /proc/[pid]/cmdline - Command line
//! - /proc/[pid]/stat - Process statistics
//! - /proc/meminfo - System memory information
//! - /proc/cpuinfo - CPU information
//! - /proc/waitstat - wait4/waitid over-wake counter (GAP-6 W-3)

use crate::traits::{FileSystem, Inode, PreparedFileHandle};
use crate::types::{DirEntry, FileMode, FileType, FsError, OpenFlags, Stat, TimeSpec};
#[cfg(test)]
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use core::any::Any;
use core::fmt::Write;
use core::sync::atomic::Ordering;
use kernel_core::user_namespace;
use kernel_core::FileDescriptor;
// Import process module for real process information
use kernel_core::process::{self, ProcessArc, ProcessState, ProcessWeak, PROCESS_TABLE};
// Import time module for uptime and mm for memory stats
use kernel_core::time;
use mm::memory::FrameAllocator;
use mm::page_cache::PAGE_CACHE;
use mm::{arc_charge_bytes, try_reserve_heap, AdmittedString, AdmittedVec, HeapCharge, HeapClass};

static FAIL_NEXT_PROCFS_ARC: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Build one procfs-owned Arc only after admitting its complete allocation.
/// The charge is embedded as the final payload field, matching the existing
/// ramfs/devfs inode discipline. Procfs never stores Weak inode references, so
/// the final strong drop immediately destroys the payload and then its control
/// block; process Arcs use the stronger allocator-owned lifetime below because
/// procfs deliberately retains `ProcessWeak` handles.
fn try_new_procfs_arc<T>(build: impl FnOnce(HeapCharge) -> T) -> Result<Arc<T>, FsError> {
    if FAIL_NEXT_PROCFS_ARC.swap(false, Ordering::AcqRel) {
        return Err(FsError::NoMem);
    }
    let bytes = arc_charge_bytes::<T>().map_err(|_| FsError::NoMem)?;
    let reservation = try_reserve_heap(HeapClass::Procfs, bytes).map_err(|_| FsError::NoMem)?;
    let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
    Arc::try_new(build(charge)).map_err(|_| FsError::NoMem)
}

/// Stable identity and namespace view for every per-process
/// procfs inode. Holding the exact Process Arc prevents any later raw-PID
/// lookup from crossing a recycled table slot.
#[derive(Clone)]
struct ProcIdentity {
    /// A procfs descriptor must not retain an exited task's complete PCB/MM/FD
    /// graph indefinitely. Upgrade only while validating or snapshotting.
    process: ProcessWeak,
    pid: u32,
    generation: u64,
    display_pid: u32,
    viewer_ns: Option<kernel_core::PidNamespaceArc>,
    /// True when `viewer_ns` is pinned to a mounted `ProcFs` instance's PID
    /// namespace (so readers from an ancestor/sibling PID namespace still view
    /// processes through the mount's PID namespace while enforcing caller DAC).
    pinned_mount_ns: bool,
    /// A procfs lookup may be opened by the creator of a newly-created user
    /// namespace even though the target's UID is not mapped yet.  Keep the
    /// creator's generation so a recycled PID can never inherit that map-write
    /// authority.
    id_map_parent: Option<IdMapParentAuth>,
}

type BoundProcess = ProcessArc;

#[derive(Clone, Copy)]
struct IdMapParentAuth {
    pid: u32,
    generation: u64,
}

// ============================================================================
// ProcFs
// ============================================================================

/// Mount-time options for a `proc` filesystem instance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProcMountOptions {
    /// When `true` (`subset=pid`), hide all non-PID root entries (`/proc/sys`,
    /// `/proc/net`, `/proc/meminfo`, etc.) and expose only PID directories,
    /// `self`, and `thread-self`.
    pub subset_pid: bool,
}

/// Process filesystem
pub struct ProcFs {
    fs_id: u64,
    root: Arc<ProcRootInode>,
    /// Admission for the ProcFs Arc itself.
    _heap_charge: Option<HeapCharge>,
}

impl ProcFs {
    /// Create a new procfs through fully fallible, admitted Arc publication.
    /// When mounted at boot without a pinned PID namespace, lookups use the
    /// caller's active PID namespace.
    pub fn try_new() -> Result<Arc<Self>, FsError> {
        Self::try_new_with_pid_ns_and_options(None, ProcMountOptions::default())
    }

    /// Create a procfs instance pinned to the mounter's active PID namespace
    /// (Linux `proc_fill_super` / `fs_context` PID namespace binding).
    pub fn try_new_for_pid_ns(pid_ns: kernel_core::PidNamespaceArc) -> Result<Arc<Self>, FsError> {
        Self::try_new_with_pid_ns_and_options(Some(pid_ns), ProcMountOptions::default())
    }

    /// Create a procfs instance pinned to `pid_ns` with explicit mount options.
    pub fn try_new_for_pid_ns_with_options(
        pid_ns: kernel_core::PidNamespaceArc,
        options: ProcMountOptions,
    ) -> Result<Arc<Self>, FsError> {
        Self::try_new_with_pid_ns_and_options(Some(pid_ns), options)
    }

    fn try_new_with_pid_ns_and_options(
        pid_ns: Option<kernel_core::PidNamespaceArc>,
        options: ProcMountOptions,
    ) -> Result<Arc<Self>, FsError> {
        // overflow-safe ID allocation (standardized per R105-5 pattern)
        let fs_id = crate::identity::allocate_fs_id()?;

        let root = try_new_procfs_arc(|charge| ProcRootInode {
            fs_id,
            pid_ns,
            subset_pid: options.subset_pid,
            _heap_charge: Some(charge),
        })?;

        try_new_procfs_arc(|charge| Self {
            fs_id,
            root,
            _heap_charge: Some(charge),
        })
    }

    /// deterministic production-path test: every procfs Arc is
    /// admitted, an injected allocation failure returns ENOMEM semantics with
    /// no ledger drift, and dropping the complete private filesystem releases
    /// all Procfs-class bytes.
    pub fn run_admission_self_test() {
        let before = mm::heap_class_snapshot(HeapClass::Procfs);
        let fs = Self::try_new().expect("RF180-40 procfs fixture");
        let root = fs.root_inode();
        let stable = mm::heap_class_snapshot(HeapClass::Procfs);

        FAIL_NEXT_PROCFS_ARC.store(true, Ordering::Release);
        assert!(matches!(fs.lookup(&root, "meminfo"), Err(FsError::NoMem)));
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::Procfs),
            stable,
            "RF180-40 failed procfs inode publication drifted admission"
        );

        for name in [
            "meminfo",
            "cpuinfo",
            "uptime",
            "version",
            "waitstat",
            "schedstat",
            "mounts",
            "net",
        ] {
            let inode = fs
                .lookup(&root, name)
                .expect("RF180-40 admitted procfs inode publication");
            if name == "net" {
                let fw = fs
                    .lookup(&inode, "firewall")
                    .expect("RF180-40 admitted /proc/net/firewall inode publication");
                drop(fw);
            }
            drop(inode);
            assert_eq!(
                mm::heap_class_snapshot(HeapClass::Procfs),
                stable,
                "RF180-40 dropped procfs inode retained admission"
            );
        }

        drop(root);
        drop(fs);
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::Procfs),
            before,
            "RF180-40 procfs fixture leaked admission"
        );
    }
}

impl FileSystem for ProcFs {
    /// Synthetic and volatile; success says nothing about persistent media.
    fn sync(&self) -> Result<(), FsError> {
        Ok(())
    }

    fn enforces_rlimit_fsize(&self) -> bool {
        false
    }

    /// Linux procfs rejects directory-tree mutations (`unlink`, `rmdir`, `create`,
    /// `mknod_device`, `rename`, `symlink`, `link`) with `EPERM` (`FsError::NotPermitted`)
    /// rather than `ENOSYS` (`FsError::NotSupported`), while preserving Linux VFS
    /// errno precedence (`ENOENT` / `ENOTDIR` / `EISDIR` / `EEXIST` checked first).
    fn create(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        _mode: FileMode,
        _context: &crate::topology::MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        if self.lookup(parent, name).is_ok() {
            return Err(FsError::Exists);
        }
        Err(FsError::NotPermitted)
    }

    fn mknod_device(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        _mode: FileMode,
        _rdev: u64,
        _context: &crate::topology::MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        if self.lookup(parent, name).is_ok() {
            return Err(FsError::Exists);
        }
        Err(FsError::NotPermitted)
    }

    fn unlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        _expected_ino: u64,
        must_be_dir: Option<bool>,
        _context: &crate::topology::MutationContext<'_>,
    ) -> Result<(), FsError> {
        let child = self.lookup(parent, name)?;
        match must_be_dir {
            Some(true) if !child.is_dir() => return Err(FsError::NotDir),
            Some(false) if child.is_dir() => return Err(FsError::IsDir),
            _ => {}
        }
        Err(FsError::NotPermitted)
    }

    fn rename(
        &self,
        _old_parent: &Arc<dyn Inode>,
        _old_name: &str,
        _new_parent: &Arc<dyn Inode>,
        _new_name: &str,
        _noreplace: bool,
        _expected_src_ino: u64,
        _expected_dest_ino: Option<u64>,
        _context: &crate::topology::MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::NotPermitted)
    }

    fn rename_exchange(
        &self,
        _old_parent: &Arc<dyn Inode>,
        _old_name: &str,
        _new_parent: &Arc<dyn Inode>,
        _new_name: &str,
        _expected_a_ino: u64,
        _expected_b_ino: u64,
        _context: &crate::topology::MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::NotPermitted)
    }

    fn rename_whiteout(
        &self,
        _old_parent: &Arc<dyn Inode>,
        _old_name: &str,
        _new_parent: &Arc<dyn Inode>,
        _new_name: &str,
        _noreplace: bool,
        _expected_src_ino: u64,
        _expected_dest_ino: Option<u64>,
        _context: &crate::topology::MutationContext<'_>,
    ) -> Result<Option<Arc<dyn Inode>>, FsError> {
        Err(FsError::NotPermitted)
    }

    fn symlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        _target: &str,
        _context: &crate::topology::MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        if self.lookup(parent, name).is_ok() {
            return Err(FsError::Exists);
        }
        Err(FsError::NotPermitted)
    }

    fn link(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        _target: &Arc<dyn Inode>,
        _context: &crate::topology::MutationContext<'_>,
    ) -> Result<(), FsError> {
        if self.lookup(parent, name).is_ok() {
            return Err(FsError::Exists);
        }
        Err(FsError::NotPermitted)
    }

    fn directory_parent(
        &self,
        inode: &Arc<dyn Inode>,
    ) -> Result<Option<crate::traits::DirectoryParent>, FsError> {
        if inode.fs_id() != self.fs_id {
            return Err(FsError::CrossDev);
        }
        if inode.ino() == 1 {
            return Ok(None);
        }
        if let Some(directory) = inode.as_any().downcast_ref::<ProcPidDirInode>() {
            if validate_proc_identity_binding(&directory.identity).is_none() {
                return Err(FsError::NotFound);
            }
            return Ok(Some(crate::traits::DirectoryParent {
                inode: self.root.clone(),
                name: crate::types::try_dirent_name_from_u64(
                    directory.identity.display_pid as u64,
                )?,
                attached: true,
            }));
        }
        if let Some(directory) = inode.as_any().downcast_ref::<ProcPidFdDirInode>() {
            if validate_proc_identity_binding(&directory.identity).is_none() {
                return Err(FsError::NotFound);
            }
            let parent = try_new_procfs_arc(|charge| ProcPidDirInode {
                fs_id: self.fs_id,
                identity: directory.identity.clone(),
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name("fd")?,
                attached: true,
            }));
        }
        if let Some(directory) = inode.as_any().downcast_ref::<ProcPidFdInfoDirInode>() {
            if validate_proc_identity_binding(&directory.identity).is_none() {
                return Err(FsError::NotFound);
            }
            let parent = try_new_procfs_arc(|charge| ProcPidDirInode {
                fs_id: self.fs_id,
                identity: directory.identity.clone(),
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name("fdinfo")?,
                attached: true,
            }));
        }
        if let Some(directory) = inode.as_any().downcast_ref::<ProcPidNsDirInode>() {
            if validate_proc_identity_binding(&directory.identity).is_none() {
                return Err(FsError::NotFound);
            }
            let parent = try_new_procfs_arc(|charge| ProcPidDirInode {
                fs_id: self.fs_id,
                identity: directory.identity.clone(),
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name("ns")?,
                attached: true,
            }));
        }
        // G8: /proc/[pid]/task → /proc/[pid]
        if let Some(directory) = inode.as_any().downcast_ref::<ProcPidTaskDirInode>() {
            if validate_proc_identity_binding(&directory.identity).is_none() {
                return Err(FsError::NotFound);
            }
            let parent = try_new_procfs_arc(|charge| ProcPidDirInode {
                fs_id: self.fs_id,
                identity: directory.identity.clone(),
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name("task")?,
                attached: true,
            }));
        }
        // G8: /proc/[pid]/task/[tid] → /proc/[pid]/task
        if let Some(directory) = inode.as_any().downcast_ref::<ProcTaskTidDirInode>() {
            if validate_proc_identity_binding(&directory.task).is_none()
                || validate_proc_identity_binding(&directory.group).is_none()
            {
                return Err(FsError::NotFound);
            }
            let parent = try_new_procfs_arc(|charge| ProcPidTaskDirInode {
                fs_id: self.fs_id,
                identity: directory.group.clone(),
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name_from_u64(directory.task.display_pid as u64)?,
                attached: true,
            }));
        }
        if inode.as_any().is::<ProcNetDirInode>() {
            return Ok(Some(crate::traits::DirectoryParent {
                inode: self.root.clone(),
                name: crate::types::try_dirent_name("net")?,
                attached: true,
            }));
        }
        if inode.as_any().is::<ProcPressureDirInode>() {
            return Ok(Some(crate::traits::DirectoryParent {
                inode: self.root.clone(),
                name: crate::types::try_dirent_name("pressure")?,
                attached: true,
            }));
        }
        if inode.as_any().is::<ProcSysDirInode>() {
            return Ok(Some(crate::traits::DirectoryParent {
                inode: self.root.clone(),
                name: crate::types::try_dirent_name("sys")?,
                attached: true,
            }));
        }
        if inode.as_any().is::<ProcSysKernelDirInode>() {
            let parent: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcSysDirInode {
                fs_id: self.fs_id,
                pid_ns: self.root.pid_ns.clone(),
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name("kernel")?,
                attached: true,
            }));
        }
        if inode.as_any().is::<ProcSysFsDirInode>() {
            let parent: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcSysDirInode {
                fs_id: self.fs_id,
                pid_ns: self.root.pid_ns.clone(),
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name("fs")?,
                attached: true,
            }));
        }
        if inode.as_any().is::<ProcBinfmtMiscDirInode>() {
            let parent: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcSysFsDirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name("binfmt_misc")?,
                attached: true,
            }));
        }
        if inode.as_any().is::<ProcSysVmDirInode>() {
            let parent: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcSysDirInode {
                fs_id: self.fs_id,
                pid_ns: self.root.pid_ns.clone(),
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name("vm")?,
                attached: true,
            }));
        }
        if inode.as_any().is::<ProcSysUserDirInode>() {
            let parent: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcSysDirInode {
                fs_id: self.fs_id,
                pid_ns: self.root.pid_ns.clone(),
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name("user")?,
                attached: true,
            }));
        }
        if inode.as_any().is::<ProcSysKernelRandomDirInode>() {
            let parent: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcSysKernelDirInode {
                fs_id: self.fs_id,
                pid_ns: self.root.pid_ns.clone(),
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name("random")?,
                attached: true,
            }));
        }
        if inode.as_any().is::<ProcSysFsInotifyDirInode>() {
            let parent: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcSysFsDirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name("inotify")?,
                attached: true,
            }));
        }
        if inode.as_any().is::<ProcSysFsEpollDirInode>() {
            let parent: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcSysFsDirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name("epoll")?,
                attached: true,
            }));
        }
        if inode.as_any().is::<ProcSysNetDirInode>() {
            let parent: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcSysDirInode {
                fs_id: self.fs_id,
                pid_ns: self.root.pid_ns.clone(),
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name("net")?,
                attached: true,
            }));
        }
        if inode.as_any().is::<ProcSysNetIpv4DirInode>() {
            let parent: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcSysNetDirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name("ipv4")?,
                attached: true,
            }));
        }
        if inode.as_any().is::<ProcSysNetCoreDirInode>() {
            let parent: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcSysNetDirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name("core")?,
                attached: true,
            }));
        }
        if let Some(attr_dir) = inode.as_any().downcast_ref::<ProcPidAttrDirInode>() {
            let parent: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcPidDirInode {
                fs_id: self.fs_id,
                identity: attr_dir.identity.clone(),
                _heap_charge: Some(charge),
            })?;
            return Ok(Some(crate::traits::DirectoryParent {
                inode: parent,
                name: crate::types::try_dirent_name("attr")?,
                attached: true,
            }));
        }
        Err(FsError::NotDir)
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "proc"
    }

    fn is_proc_subset_pid(&self) -> bool {
        self.root.subset_pid
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        self.root.clone()
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        // Check if parent is root
        if parent.ino() == 1 {
            return self.root.lookup_child(name);
        }

        // Check if parent is a PID directory
        if let Some(proc_dir) = parent.as_any().downcast_ref::<ProcPidDirInode>() {
            return proc_dir.lookup_child(name, ProcStatScope::Pid);
        }

        // Traverse /proc/self/<...> by delegating to the current PID directory
        if let Some(self_link) = parent.as_any().downcast_ref::<ProcSelfSymlink>() {
            let alias_dir = ProcPidDirInode {
                fs_id: self.fs_id,
                identity: self_link.identity.clone(),
                _heap_charge: None,
            };
            return alias_dir.lookup_child(name, ProcStatScope::Pid);
        }

        // Resolve entries under /proc/[pid]/fd
        if let Some(fd_dir) = parent.as_any().downcast_ref::<ProcPidFdDirInode>() {
            return fd_dir.lookup_child(name);
        }

        // Resolve entries under /proc/[pid]/fdinfo
        if let Some(fdinfo_dir) = parent.as_any().downcast_ref::<ProcPidFdInfoDirInode>() {
            return fdinfo_dir.lookup_child(name);
        }

        // Resolve entries under /proc/[pid]/ns
        if let Some(ns_dir) = parent.as_any().downcast_ref::<ProcPidNsDirInode>() {
            return ns_dir.lookup_child(name);
        }

        // G8: /proc/[pid]/task and /proc/[pid]/task/[tid]
        if let Some(task_dir) = parent.as_any().downcast_ref::<ProcPidTaskDirInode>() {
            return task_dir.lookup_child(name);
        }
        if let Some(tid_dir) = parent.as_any().downcast_ref::<ProcTaskTidDirInode>() {
            return task_entry_lookup(self.fs_id, &tid_dir.task, name);
        }

        // Traverse /proc/thread-self/<...> like /proc/self above.
        if let Some(link) = parent.as_any().downcast_ref::<ProcThreadSelfSymlink>() {
            return task_entry_lookup(self.fs_id, &link.identity, name);
        }

        // Resolve entries under /proc/net
        if let Some(net_dir) = parent.as_any().downcast_ref::<ProcNetDirInode>() {
            return net_dir.lookup_child(name);
        }

        // Resolve entries under /proc/pressure
        if let Some(psi_dir) = parent.as_any().downcast_ref::<ProcPressureDirInode>() {
            return psi_dir.lookup_child(name);
        }

        // Resolve entries under /proc/sys, /proc/sys/kernel, /proc/sys/fs, /proc/sys/fs/binfmt_misc
        if let Some(sys_dir) = parent.as_any().downcast_ref::<ProcSysDirInode>() {
            return sys_dir.lookup_child(name);
        }
        if let Some(kernel_dir) = parent.as_any().downcast_ref::<ProcSysKernelDirInode>() {
            return kernel_dir.lookup_child(name);
        }
        if let Some(fs_dir) = parent.as_any().downcast_ref::<ProcSysFsDirInode>() {
            return fs_dir.lookup_child(name);
        }
        if let Some(binfmt_dir) = parent.as_any().downcast_ref::<ProcBinfmtMiscDirInode>() {
            return binfmt_dir.lookup_child(name);
        }
        if let Some(vm_dir) = parent.as_any().downcast_ref::<ProcSysVmDirInode>() {
            return vm_dir.lookup_child(name);
        }
        if let Some(rnd_dir) = parent
            .as_any()
            .downcast_ref::<ProcSysKernelRandomDirInode>()
        {
            return rnd_dir.lookup_child(name);
        }
        if let Some(ino_dir) = parent.as_any().downcast_ref::<ProcSysFsInotifyDirInode>() {
            return ino_dir.lookup_child(name);
        }
        if let Some(epoll_dir) = parent.as_any().downcast_ref::<ProcSysFsEpollDirInode>() {
            return epoll_dir.lookup_child(name);
        }
        if let Some(net_sys) = parent.as_any().downcast_ref::<ProcSysNetDirInode>() {
            return net_sys.lookup_child(name);
        }
        if let Some(ipv4_sys) = parent.as_any().downcast_ref::<ProcSysNetIpv4DirInode>() {
            return ipv4_sys.lookup_child(name);
        }
        if let Some(core_sys) = parent.as_any().downcast_ref::<ProcSysNetCoreDirInode>() {
            return core_sys.lookup_child(name);
        }
        if let Some(user_sys) = parent.as_any().downcast_ref::<ProcSysUserDirInode>() {
            return user_sys.lookup_child(name);
        }
        if let Some(attr_dir) = parent.as_any().downcast_ref::<ProcPidAttrDirInode>() {
            return attr_dir.lookup_child(name);
        }

        Err(FsError::NotFound)
    }
}

// ============================================================================
// Root Directory (/proc)
// ============================================================================

/// /proc root directory inode
struct ProcRootInode {
    fs_id: u64,
    pid_ns: Option<kernel_core::PidNamespaceArc>,
    subset_pid: bool,
    _heap_charge: Option<HeapCharge>,
}

impl ProcRootInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        if self.subset_pid && !matches!(name, "self" | "thread-self") {
            if !name.is_empty()
                && !name.starts_with('0')
                && name.bytes().all(|b| b.is_ascii_digit())
            {
                if let Ok(ns_pid) = name.parse::<u32>() {
                    let identity = bind_named_proc_identity_in(ns_pid, self.pid_ns.clone())?;
                    return Ok(try_new_procfs_arc(|charge| ProcPidDirInode {
                        fs_id: self.fs_id,
                        identity,
                        _heap_charge: Some(charge),
                    })?);
                }
            }
            return Err(FsError::NotFound);
        }
        match name {
            "self" => {
                // G8: Linux `/proc/self` names the caller's thread group
                // (getpid()), not the calling thread. A leader that cannot be
                // bound (already a zombie, or refused by DAC) falls back to the
                // calling task itself.
                let current = get_current_pid();
                let identity = match current_group_leader_pid() {
                    Some(leader) => bind_current_proc_identity_in(leader, self.pid_ns.clone())
                        .or_else(|_| bind_current_proc_identity_in(current, self.pid_ns.clone()))?,
                    None => bind_current_proc_identity_in(current, self.pid_ns.clone())?,
                };
                Ok(try_new_procfs_arc(|charge| ProcSelfSymlink {
                    fs_id: self.fs_id,
                    identity,
                    _heap_charge: Some(charge),
                })?)
            }
            "thread-self" => {
                let identity =
                    bind_current_proc_identity_in(get_current_pid(), self.pid_ns.clone())?;
                let task = validate_proc_identity_binding(&identity).ok_or(FsError::NotFound)?;
                let group_display = task_group_fields(&identity, &task)?.ns_tgid;
                drop(task);
                let group_display = u32::try_from(group_display)
                    .ok()
                    .filter(|&id| id != 0)
                    .ok_or(FsError::NotFound)?;
                Ok(try_new_procfs_arc(|charge| ProcThreadSelfSymlink {
                    fs_id: self.fs_id,
                    identity,
                    group_display,
                    _heap_charge: Some(charge),
                })?)
            }
            "meminfo" => Ok(try_new_procfs_arc(|charge| ProcMeminfoInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "vmstat" => Ok(try_new_procfs_arc(|charge| ProcVmstatInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "softirqs" => Ok(try_new_procfs_arc(|charge| ProcSoftirqsInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "cpuinfo" => Ok(try_new_procfs_arc(|charge| ProcCpuinfoInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "uptime" => Ok(try_new_procfs_arc(|charge| ProcUptimeInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "version" => Ok(try_new_procfs_arc(|charge| ProcVersionInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "waitstat" => Ok(try_new_procfs_arc(|charge| ProcWaitstatInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "schedstat" => Ok(try_new_procfs_arc(|charge| ProcSchedstatInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "mounts" => Ok(try_new_procfs_arc(|charge| ProcMountsInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "net" => Ok(try_new_procfs_arc(|charge| ProcNetDirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "sys" => Ok(try_new_procfs_arc(|charge| ProcSysDirInode {
                fs_id: self.fs_id,
                pid_ns: self.pid_ns.clone(),
                _heap_charge: Some(charge),
            })?),
            "swaps" => Ok(try_new_procfs_arc(|charge| ProcSwapsInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "filesystems" => Ok(try_new_procfs_arc(|charge| ProcFilesystemsInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "cgroups" => Ok(try_new_procfs_arc(|charge| ProcCgroupsInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "stat" => Ok(try_new_procfs_arc(|charge| ProcStatInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "loadavg" => Ok(try_new_procfs_arc(|charge| ProcLoadavgInode {
                fs_id: self.fs_id,
                pid_ns: self.pid_ns.clone(),
                _heap_charge: Some(charge),
            })?),
            "devices" => Ok(try_new_procfs_arc(|charge| {
                ProcStaticTextInode {
                fs_id: self.fs_id,
                ino: 30,
                content: "Character devices:\n  1 mem\n  4 /dev/vc/0\n  4 tty\n  5 /dev/tty\n  5 /dev/console\n  5 /dev/ptmx\n 10 misc\n136 pts\n\nBlock devices:\n  7 loop\n  8 sd\n253 virtblk\n259 blkext\n",
                _heap_charge: Some(charge),
            }
            })?),
            "modules" => Ok(try_new_procfs_arc(|charge| ProcStaticTextInode {
                fs_id: self.fs_id,
                ino: 31,
                content: "",
                _heap_charge: Some(charge),
            })?),
            "cmdline" => Ok(try_new_procfs_arc(|charge| ProcCmdlineInode {
                fs_id: self.fs_id,
                ino: 32,
                _heap_charge: Some(charge),
            })?),
            "pressure" => Ok(try_new_procfs_arc(|charge| ProcPressureDirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "sysrq-trigger" => Ok(try_new_procfs_arc(|charge| ProcSysrqTriggerInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            _ => {
                // Try to parse as canonical decimal PID (reject "+1", "01", "0").
                if !name.is_empty()
                    && !name.starts_with('0')
                    && name.bytes().all(|b| b.is_ascii_digit())
                {
                    if let Ok(ns_pid) = name.parse::<u32>() {
                        let identity = bind_named_proc_identity_in(ns_pid, self.pid_ns.clone())?;
                        return Ok(try_new_procfs_arc(|charge| ProcPidDirInode {
                            fs_id: self.fs_id,
                            identity,
                            _heap_charge: Some(charge),
                        })?);
                    }
                }
                Err(FsError::NotFound)
            }
        }
    }
}

impl Inode for ProcRootInode {
    fn ino(&self) -> u64 {
        1
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 1,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        // Directories can only be opened for read-only operations (getdents64)
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        const ALL_STATIC_ENTRIES: &[&str] = &[
            "self",
            "meminfo",
            "cpuinfo",
            "uptime",
            "version",
            "waitstat",
            "schedstat",
            "thread-self",
            "mounts",
            "net",
            "sys",
            "swaps",
            "filesystems",
            "cgroups",
            "stat",
            "loadavg",
            "devices",
            "modules",
            "cmdline",
            "pressure",
            "softirqs",
            "sysrq-trigger",
        ];
        const SUBSET_PID_ENTRIES: &[&str] = &["self", "thread-self"];
        let static_entries: &[&str] = if self.subset_pid {
            SUBSET_PID_ENTRIES
        } else {
            ALL_STATIC_ENTRIES
        };

        if offset < static_entries.len() {
            let name = static_entries[offset];
            let file_type = if matches!(name, "self" | "thread-self") {
                FileType::Symlink
            } else if matches!(name, "net" | "sys" | "pressure") {
                FileType::Directory
            } else {
                FileType::Regular
            };
            let ino = match name {
                "swaps" => 20,
                "filesystems" => 21,
                "cgroups" => 22,
                "stat" => 23,
                "loadavg" => 24,
                "devices" => 30,
                "modules" => 31,
                "cmdline" => 32,
                "pressure" => 70,
                "softirqs" => PROC_SOFTIRQS_INO,
                "sysrq-trigger" => PROC_SYSRQ_TRIGGER_INO,
                "thread-self" => 9,
                _ => (offset + 2) as u64,
            };
            return Ok(Some((
                offset + 1,
                DirEntry {
                    // Was annotated BOUNDED and left infallible. Bounded is
                    // not fallible — a small allocation still aborts the kernel on
                    // an exhausted heap.
                    name: crate::types::try_dirent_name(name)?,
                    ino,
                    file_type,
                },
            )));
        }

        // List PIDs filtered by access control (self/root/same owner) using the
        // namespace-local PID as the directory cookie so a full `/proc` listing
        // performs one linear pass with zero snapshot allocation, never skips
        // live processes when an earlier PID exits, and never leaks global PIDs
        // through `d_off` in non-root PID namespaces.
        let start_pid = offset.saturating_sub(static_entries.len()).max(1);
        if let Some(display_pid) = next_visible_proc_leader_in(self.pid_ns.as_ref(), start_pid) {
            let next_offset = static_entries
                .len()
                .checked_add(display_pid as usize)
                .and_then(|v| v.checked_add(1))
                .ok_or(FsError::Invalid)?;
            return Ok(Some((
                next_offset,
                DirEntry {
                    // Fallible decimal rendering (was infallible format!).
                    name: crate::types::try_dirent_name_from_u64(display_pid as u64)?,
                    // Use namespace-local PID for inode number to
                    // prevent leaking global kernel PIDs via d_ino in getdents64().
                    ino: ProcIno::PidDir.for_pid(display_pid),
                    file_type: FileType::Directory,
                },
            )));
        }

        Ok(None)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/self Symlink
// ============================================================================

struct ProcSelfSymlink {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl ProcSelfSymlink {
    fn pid_dir(&self) -> ProcPidDirInode {
        ProcPidDirInode {
            fs_id: self.fs_id,
            identity: self.identity.clone(),
            _heap_charge: None,
        }
    }

    /// Return the namespace-local PID captured with the stable identity.
    fn display_pid(&self) -> u32 {
        self.identity.display_pid
    }
}

impl Inode for ProcSelfSymlink {
    fn ino(&self) -> u64 {
        2
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        // Compute namespace-local PID symlink length on the stack without heap
        // allocation so `stat(/proc/self)` is infallible under memory pressure.
        let mut pid = self.display_pid();
        let mut size = 1u64;
        while pid >= 10 {
            pid /= 10;
            size += 1;
        }
        Ok(Stat {
            dev: self.fs_id,
            ino: 2,
            mode: FileMode::new(FileType::Symlink, 0o777),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        Err(FsError::Invalid)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let mut digits = [0u8; 16];
        read_from_content(
            format_u32_decimal(self.display_pid(), &mut digits),
            offset,
            buf,
        )
    }

    fn is_dir(&self) -> bool {
        // /proc/self is a symlink, not a directory.
        // Now that symlink resolution is implemented, return false and rely
        // on the VFS manager to follow the symlink automatically.
        false
    }

    fn is_symlink(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        // Check PID namespace visibility and access permission,
        // not just existence. A recycled PID might be visible but belong to a
        // different namespace than the caller expected.
        if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        self.pid_dir().readdir(offset)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/thread-self Symlink (GAP-5 G8)
// ============================================================================

/// `/proc/thread-self` → `<tgid>/task/<tid>` for the calling task, both ids
/// in the caller's PID namespace.
struct ProcThreadSelfSymlink {
    fs_id: u64,
    /// The calling task.
    identity: ProcIdentity,
    /// Its thread group's id, captured with `identity` in the same view.
    group_display: u32,
    _heap_charge: Option<HeapCharge>,
}

impl ProcThreadSelfSymlink {
    fn target(&self) -> Result<AdmittedString, FsError> {
        try_format_content(format_args!(
            "{}/task/{}",
            self.group_display, self.identity.display_pid
        ))
    }
}

impl Inode for ProcThreadSelfSymlink {
    fn ino(&self) -> u64 {
        // Offset 7 of the /proc root listing (offset + 2).
        9
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let target = self.target()?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::new(FileType::Symlink, 0o777),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: target.len() as u64,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        Err(FsError::Invalid)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let target = self.target()?;
        read_from_content(&target, offset, buf)
    }

    fn is_dir(&self) -> bool {
        false
    }

    fn is_symlink(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        // Same contract as /proc/self: revalidate, then list the task entries.
        if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        task_dir_readdir(self.identity.display_pid, offset)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/ Directory
// ============================================================================

/// The top byte separates procfs objects. Indexed entries use the next
/// 24 bits for the namespace-local PID (including namespace PIDs above
/// 65535) and all 32 low bits for a descriptor, TID or namespace index.
/// Never expose a global kernel PID through stat or getdents.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum ProcIno {
    PidDir = 1,
    Status,
    Cmdline,
    Stat,
    Maps,
    UidMap,
    GidMap,
    FdDir,
    TaskDir,
    Exe,
    NsDir,
    TimensOffsets,
    FdInfoDir,
    Smaps,
    Mountinfo,
    Cgroup,
    Limits,
    Comm,
    Setgroups,
    OomScoreAdj,
    Cwd,
    Root,
    Environ,
    AttrDir,
    Mem,
    Syscall,
    Wchan,
    Io,
    Statm,
    SmapsRollup,
    Stack,
    Sched,
    Autogroup,
    Loginuid,
    Sessionid,
    TaskTidDir,
    TaskStat,
    NsLink,
    FdLink,
    FdInfo,
    AttrCurrent,
    AttrExec,
}

impl ProcIno {
    fn for_pid(self, display_pid: u32) -> u64 {
        ((self as u64) << 56) | u64::from(display_pid)
    }

    fn indexed(self, display_pid: u32, index: u32) -> u64 {
        debug_assert!(display_pid < 1 << 24);
        ((self as u64) << 56) | (u64::from(display_pid) << 32) | u64::from(index)
    }
}

/// Keep directory offsets stable. Task directories omit just the task subdirectory.
const PID_DIR_ENTRIES: [(&str, ProcIno); 34] = [
    ("status", ProcIno::Status),
    ("cmdline", ProcIno::Cmdline),
    ("stat", ProcIno::Stat),
    ("maps", ProcIno::Maps),
    ("uid_map", ProcIno::UidMap),
    ("gid_map", ProcIno::GidMap),
    ("fd", ProcIno::FdDir),
    ("task", ProcIno::TaskDir),
    ("exe", ProcIno::Exe),
    ("ns", ProcIno::NsDir),
    ("timens_offsets", ProcIno::TimensOffsets),
    ("fdinfo", ProcIno::FdInfoDir),
    ("smaps", ProcIno::Smaps),
    ("mountinfo", ProcIno::Mountinfo),
    ("cgroup", ProcIno::Cgroup),
    ("limits", ProcIno::Limits),
    ("comm", ProcIno::Comm),
    ("setgroups", ProcIno::Setgroups),
    ("oom_score_adj", ProcIno::OomScoreAdj),
    ("cwd", ProcIno::Cwd),
    ("root", ProcIno::Root),
    ("environ", ProcIno::Environ),
    ("attr", ProcIno::AttrDir),
    ("mem", ProcIno::Mem),
    ("syscall", ProcIno::Syscall),
    ("wchan", ProcIno::Wchan),
    ("io", ProcIno::Io),
    ("statm", ProcIno::Statm),
    ("smaps_rollup", ProcIno::SmapsRollup),
    ("stack", ProcIno::Stack),
    ("sched", ProcIno::Sched),
    ("autogroup", ProcIno::Autogroup),
    ("loginuid", ProcIno::Loginuid),
    ("sessionid", ProcIno::Sessionid),
];

fn pid_dir_readdir(
    display_pid: u32,
    scope: ProcStatScope,
    offset: usize,
) -> Result<Option<(usize, DirEntry)>, FsError> {
    let task = matches!(scope, ProcStatScope::Task);
    let Some(&(name, kind)) = PID_DIR_ENTRIES
        .iter()
        .filter(|(_, kind)| !task || *kind != ProcIno::TaskDir)
        .nth(offset)
    else {
        return Ok(None);
    };
    let kind = if task && kind == ProcIno::Stat {
        ProcIno::TaskStat
    } else {
        kind
    };
    let file_type = match kind {
        ProcIno::FdDir
        | ProcIno::FdInfoDir
        | ProcIno::TaskDir
        | ProcIno::NsDir
        | ProcIno::AttrDir => FileType::Directory,
        ProcIno::Exe | ProcIno::Cwd | ProcIno::Root => FileType::Symlink,
        _ => FileType::Regular,
    };
    Ok(Some((
        offset + 1,
        DirEntry {
            name: crate::types::try_dirent_name(name)?,
            ino: kind.for_pid(display_pid),
            file_type,
        },
    )))
}

fn task_dir_readdir(tid_display: u32, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
    pid_dir_readdir(tid_display, ProcStatScope::Task, offset)
}

struct ProcPidDirInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl ProcPidDirInode {
    fn lookup_child(
        &self,
        name: &str,
        stat_scope: ProcStatScope,
    ) -> Result<Arc<dyn Inode>, FsError> {
        // A newly-created user namespace has no UID mapping yet, so its
        // creator cannot pass the normal host-UID /proc DAC check.  Permit the
        // two map files through the narrowly-scoped map validator; every
        // other child still uses the ordinary process-information check.
        let id_map = matches!(name, "uid_map" | "gid_map" | "setgroups");
        if id_map {
            if validate_proc_identity_for_id_map(&self.identity).is_none() {
                return Err(FsError::PermDenied);
            }
        } else if validate_proc_identity(&self.identity).is_none() {
            // Check access permission before returning child entries
            return Err(FsError::PermDenied);
        }
        match name {
            "status" => Ok(try_new_procfs_arc(|charge| ProcPidStatusInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "cmdline" => Ok(try_new_procfs_arc(|charge| ProcPidCmdlineInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "stat" => Ok(try_new_procfs_arc(|charge| ProcPidStatInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                scope: stat_scope,
                _heap_charge: Some(charge),
            })?),
            "maps" => Ok(try_new_procfs_arc(|charge| ProcPidMapsInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "uid_map" => Ok(try_new_procfs_arc(|charge| ProcPidIdMapInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                kind: IdMapKind::Uid,
                _heap_charge: Some(charge),
            })?),
            "gid_map" => Ok(try_new_procfs_arc(|charge| ProcPidIdMapInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                kind: IdMapKind::Gid,
                _heap_charge: Some(charge),
            })?),
            "fd" => Ok(try_new_procfs_arc(|charge| ProcPidFdDirInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "task" => Ok(try_new_procfs_arc(|charge| ProcPidTaskDirInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "exe" => Ok(try_new_procfs_arc(|charge| ProcPidExeInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "ns" => Ok(try_new_procfs_arc(|charge| ProcPidNsDirInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "timens_offsets" => Ok(try_new_procfs_arc(|charge| ProcPidTimensOffsetsInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "fdinfo" => Ok(try_new_procfs_arc(|charge| ProcPidFdInfoDirInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "smaps" => Ok(try_new_procfs_arc(|charge| ProcPidSmapsInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "mountinfo" => Ok(try_new_procfs_arc(|charge| ProcPidMountinfoInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "cgroup" => Ok(try_new_procfs_arc(|charge| ProcPidCgroupInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "limits" => Ok(try_new_procfs_arc(|charge| ProcPidLimitsInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "comm" => Ok(try_new_procfs_arc(|charge| ProcPidCommInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "setgroups" => Ok(try_new_procfs_arc(|charge| ProcPidSetgroupsInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "oom_score_adj" => Ok(try_new_procfs_arc(|charge| ProcPidOomScoreAdjInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "cwd" => Ok(try_new_procfs_arc(|charge| ProcPidPathLinkInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                is_root: false,
                _heap_charge: Some(charge),
            })?),
            "root" => Ok(try_new_procfs_arc(|charge| ProcPidPathLinkInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                is_root: true,
                _heap_charge: Some(charge),
            })?),
            "environ" => Ok(try_new_procfs_arc(|charge| ProcPidEnvironInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "attr" => Ok(try_new_procfs_arc(|charge| ProcPidAttrDirInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "mem" => Ok(try_new_procfs_arc(|charge| ProcPidMemInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                _heap_charge: Some(charge),
            })?),
            "syscall" => Ok(try_new_procfs_arc(|charge| ProcPidExtraInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                kind: ProcPidExtraKind::Syscall,
                _heap_charge: Some(charge),
            })?),
            "wchan" => Ok(try_new_procfs_arc(|charge| ProcPidExtraInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                kind: ProcPidExtraKind::Wchan,
                _heap_charge: Some(charge),
            })?),
            "io" => Ok(try_new_procfs_arc(|charge| ProcPidExtraInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                kind: ProcPidExtraKind::Io,
                _heap_charge: Some(charge),
            })?),
            "statm" => Ok(try_new_procfs_arc(|charge| ProcPidExtraInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                kind: ProcPidExtraKind::Statm,
                _heap_charge: Some(charge),
            })?),
            "smaps_rollup" => Ok(try_new_procfs_arc(|charge| ProcPidExtraInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                kind: ProcPidExtraKind::SmapsRollup,
                _heap_charge: Some(charge),
            })?),
            "stack" => Ok(try_new_procfs_arc(|charge| ProcPidExtraInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                kind: ProcPidExtraKind::Stack,
                _heap_charge: Some(charge),
            })?),
            "sched" => Ok(try_new_procfs_arc(|charge| ProcPidExtraInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                kind: ProcPidExtraKind::Sched,
                _heap_charge: Some(charge),
            })?),
            "autogroup" => Ok(try_new_procfs_arc(|charge| ProcPidExtraInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                kind: ProcPidExtraKind::Autogroup,
                _heap_charge: Some(charge),
            })?),
            "loginuid" => Ok(try_new_procfs_arc(|charge| ProcPidExtraInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                kind: ProcPidExtraKind::Loginuid,
                _heap_charge: Some(charge),
            })?),
            "sessionid" => Ok(try_new_procfs_arc(|charge| ProcPidExtraInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                kind: ProcPidExtraKind::Sessionid,
                _heap_charge: Some(charge),
            })?),
            _ => Err(FsError::NotFound),
        }
    }
}

impl Inode for ProcPidDirInode {
    fn ino(&self) -> u64 {
        // Use namespace-local PID to prevent leaking global PIDs
        // via fstat()/getdents64() inode numbers on procfs PID directories.
        ProcIno::PidDir.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        // Path traversal stats every intermediate directory before looking up
        // its final component.  A map-authorized parent therefore needs the
        // narrowly-scoped id-map validator here; readdir/open of the directory
        // itself remain protected by the ordinary validator below.
        let process =
            validate_proc_identity_for_id_map(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        // Directories can only be opened for read-only operations (getdents64)
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        // A direct creator may need to enumerate the fixed map-file names
        // before opening one.  The map-aware validator exposes only these
        // names; lookup_child still applies ordinary DAC to every sensitive
        // entry other than uid_map/gid_map.
        if validate_proc_identity_for_id_map(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        pid_dir_readdir(self.identity.display_pid, ProcStatScope::Pid, offset)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/uid_map and gid_map
// ============================================================================

#[derive(Clone, Copy)]
enum IdMapKind {
    Uid,
    Gid,
}

struct ProcPidIdMapInode {
    fs_id: u64,
    identity: ProcIdentity,
    kind: IdMapKind,
    _heap_charge: Option<HeapCharge>,
}

impl ProcPidIdMapInode {
    fn mappings(&self) -> Result<(BoundProcess, Arc<kernel_core::UserNamespace>), FsError> {
        let process =
            validate_proc_identity_for_id_map(&self.identity).ok_or(FsError::PermDenied)?;
        let ns = process.lock().user_ns.clone();
        Ok((process, ns))
    }

    fn render(&self) -> Result<AdmittedString, FsError> {
        let (_process, ns) = self.mappings()?;
        let mappings = match self.kind {
            IdMapKind::Uid => ns.try_uid_mappings().map_err(|_| FsError::NoMem)?,
            IdMapKind::Gid => ns.try_gid_mappings().map_err(|_| FsError::NoMem)?,
        };
        let mut out = AdmittedString::new(HeapClass::Procfs);
        if mappings.is_empty() && ns.is_root() {
            // Root is an implicit identity map.  A u32 range cannot be
            // represented as count 2^32, so use the largest ABI value.
            out.try_push_str("0 0 4294967295\n")
                .map_err(|_| FsError::NoMem)?;
        } else {
            for mapping in mappings {
                write!(
                    &mut out,
                    "{} {} {}\n",
                    mapping.ns_id, mapping.host_id, mapping.count
                )
                .map_err(|_| FsError::NoMem)?;
            }
        }
        Ok(out)
    }
}

// These writable controls have no stored file contents to discard. Opt in
// per inode so read-only entries and controls with their own truncate checks
// retain those checks. Only write_at parses and applies a new value.
macro_rules! proc_control_open_truncate {
    () => {
        fn truncate_on_open(&self) -> Result<bool, FsError> {
            Ok(false)
        }
    };
}

impl Inode for ProcPidIdMapInode {
    proc_control_open_truncate!();

    fn ino(&self) -> u64 {
        match self.kind {
            IdMapKind::Uid => ProcIno::UidMap,
            IdMapKind::Gid => ProcIno::GidMap,
        }
        .for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process =
            validate_proc_identity_for_id_map(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        // Linux treats uid_map/gid_map as kernel-mediated write interfaces:
        // the direct creator may write even while the target UID is unmapped
        // (and therefore cannot be represented by ordinary inode ownership).
        // Advertise write permission to that already-authorized caller so the
        // generic VFS DAC check does not reject a valid parent; write_at still
        // repeats the authoritative relationship and namespace checks.
        let creator_write = id_map_parent_still_authorized(&self.identity, &process);
        let self_write =
            is_same_thread_group(self.identity.pid, &process) && !process.lock().user_ns.is_root();
        let req_cap = match self.kind {
            IdMapKind::Uid => kernel_core::process::CAP_SETUID,
            IdMapKind::Gid => kernel_core::process::CAP_SETGID,
        };
        let mode = if creator_write
            || self_write
            || kernel_core::process::current_has_root_cap(req_cap)
            || caller_has_id_map_cap_for_target(&process, req_cap)
        {
            0o666
        } else {
            0o644
        };
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(mode),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if validate_proc_identity_for_id_map(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = self.render()?;
        read_from_content(&content, offset, buf)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        // Mapping files are single-write interfaces.  Reject append/partial
        // writes so a caller cannot bypass the parser by composing lines over
        // multiple offsets.
        if offset != 0 || data.is_empty() || data.len() > user_namespace::MAX_MAPPING_TEXT_BYTES {
            return Err(FsError::Invalid);
        }
        let (target, ns) = self.mappings()?;
        let (_, _, caller_is_host_root) = current_id_map_writer_snapshot(self.kind)?;
        let req_cap = match self.kind {
            IdMapKind::Uid => kernel_core::process::CAP_SETUID,
            IdMapKind::Gid => kernel_core::process::CAP_SETGID,
        };
        // Only host root, a helper with CAP_SETUID/CAP_SETGID in target's parent
        // (or ancestor of parent) user namespace, the target's direct creator in
        // the parent user namespace, or the task itself in a newly unshared/cloned
        // non-root user namespace may publish a map.
        let self_write = is_same_thread_group(self.identity.pid, &target) && !ns.is_root();
        let parent_cap_write = caller_has_id_map_cap_for_target(&target, req_cap);
        if !caller_is_host_root
            && !parent_cap_write
            && !self_write
            && !id_map_parent_still_authorized(&self.identity, &target)
        {
            return Err(FsError::PermDenied);
        }
        let mappings = user_namespace::parse_mapping_text(data).map_err(|error| match error {
            user_namespace::UserNsError::OutOfMemory => FsError::NoMem,
            user_namespace::UserNsError::PermissionDenied => FsError::PermDenied,
            _ => FsError::Invalid,
        })?;
        let result = match self.kind {
            // The public setters perform the same exact-parent namespace and
            // credential snapshot check internally.  Procfs has already
            // authenticated the direct creator above; using these canonical
            // setters keeps the production write path tied to the API named by
            // the user-namespace contract and closes future bypasses.
            IdMapKind::Uid => ns.set_uid_map(mappings),
            IdMapKind::Gid => ns.set_gid_map(mappings),
        };
        result.map(|_| data.len()).map_err(|error| match error {
            user_namespace::UserNsError::OutOfMemory => FsError::NoMem,
            user_namespace::UserNsError::PermissionDenied => FsError::PermDenied,
            user_namespace::UserNsError::MappingAlreadySet => FsError::Busy,
            _ => FsError::Invalid,
        })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/status
// ============================================================================

// Bind procfs authorization to process identity (generation).
// Prevents PID-reuse attacks where authorization check at open-time succeeds,
// but reads occur after the original process exits and a new process reuses the PID.
struct ProcPidStatusInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidStatusInode {
    fn ino(&self) -> u64 {
        // Namespace-local PID for inode number
        ProcIno::Status.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid, unmapped) = get_process_owner_info(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(proc_pid_self_mode(
                0o400,
                &self.identity,
                &process,
                unmapped,
            )),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        // Validate BOTH ownership and generation on every read.
        // Prevents PID-reuse attacks: if the original process exits and a new process
        // reuses the PID, generation mismatch blocks access even if UIDs match.
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let content = generate_status(&self.identity, &process)?;
        read_from_content(&content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/exe (symlink to process executable)
// ============================================================================

pub(crate) struct ProcPidExeInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

/// Linux `CAP_SYS_PTRACE` capability bit (19).
const CAP_SYS_PTRACE_BIT: u64 = 1u64 << 19;

fn is_same_or_ancestor_user_ns(
    candidate: &Arc<kernel_core::UserNamespace>,
    target: &Arc<kernel_core::UserNamespace>,
) -> bool {
    let mut cursor = Some(Arc::clone(target));
    while let Some(ns) = cursor {
        if Arc::ptr_eq(&ns, candidate) {
            return true;
        }
        cursor = ns.parent();
    }
    false
}

/// Enforce Linux `PTRACE_MODE_READ_FSCREDS` + `lsm::hook_ptrace(..., READ)`
/// atomically bound to a snapshot extracted under the target PCB lock.
fn authorize_proc_ptrace_read<T>(
    identity: &ProcIdentity,
    extract: impl FnOnce(&kernel_core::process::Process) -> T,
) -> Result<T, FsError> {
    let target_bound = validate_proc_identity_binding(identity).ok_or(FsError::PermDenied)?;
    let caller_pid = process::current_pid().ok_or(FsError::PermDenied)?;
    let caller_arc = {
        let table = PROCESS_TABLE.read();
        table
            .get(caller_pid)
            .and_then(|slot| slot.as_ref())
            .cloned()
            .ok_or(FsError::PermDenied)?
    };

    // Snapshot caller identity first (never nest two PCB locks).
    let (
        caller_group,
        caller_user_ns,
        caller_fsuid,
        caller_fsgid,
        caller_cap_effective,
        tracer_ctx,
        caller_domain,
    ) = {
        let caller = caller_arc.lock();
        let creds = caller.try_credentials_read().ok_or(FsError::Again)?;
        let user_ns = Arc::clone(&caller.user_ns);
        let fsuid = user_ns.map_uid_from_ns(creds.fsuid);
        let fsgid = user_ns.map_gid_from_ns(creds.fsgid);
        let h_uid = user_ns.map_uid_from_ns(creds.uid);
        let h_gid = user_ns.map_gid_from_ns(creds.gid);
        let h_euid = user_ns.map_uid_from_ns(creds.euid);
        let h_egid = user_ns.map_gid_from_ns(creds.egid);
        let ctx = match (h_uid, h_gid, h_euid, h_egid) {
            (Some(uid), Some(gid), Some(euid), Some(egid)) => Some(lsm::ProcessCtx::new(
                caller.pid,
                caller.tgid,
                uid,
                gid,
                euid,
                egid,
            )),
            _ => None,
        };
        (
            Arc::clone(&caller.thread_group),
            user_ns,
            fsuid,
            fsgid,
            creds.cap_effective,
            ctx,
            caller.landlock_domain.clone(),
        )
    };

    let (value, foreign_check) =
        {
            let target = target_bound.lock();
            if target.generation != identity.generation || !proc_task_visible(&target) {
                return Err(FsError::PermDenied);
            }
            if !kernel_core::syscall::LandlockDomain::is_same_or_ancestor(
                caller_domain.as_ref(),
                target.landlock_domain.as_ref(),
            ) {
                return Err(FsError::PermDenied);
            }
            let value = extract(&target);
            if Arc::ptr_eq(&target.thread_group, &caller_group) {
                (value, None)
            } else {
                if target.exec_in_progress {
                    return Err(FsError::Again);
                }
                let creds = target.try_credentials_read().ok_or(FsError::Again)?;
                let (target_dumpable, mm_user_ns) = {
                    let mm = target.mm.lock();
                    (mm.dumpable, Arc::clone(&mm.user_ns))
                };
                let user_ns = Arc::clone(&target.user_ns);
                let t_uid = user_ns.map_uid_from_ns(creds.uid);
                let t_euid = user_ns.map_uid_from_ns(creds.euid);
                let t_suid = user_ns.map_uid_from_ns(creds.suid);
                let t_gid = user_ns.map_gid_from_ns(creds.gid);
                let t_egid = user_ns.map_gid_from_ns(creds.egid);
                let t_sgid = user_ns.map_gid_from_ns(creds.sgid);
                let target_ctx =
                    match (t_uid, t_gid, t_euid, t_egid) {
                        (Some(uid), Some(gid), Some(euid), Some(egid)) => Some(
                            lsm::ProcessCtx::new(target.pid, target.tgid, uid, gid, euid, egid),
                        ),
                        _ => None,
                    };
                (
                    value,
                    Some((
                        user_ns,
                        target_dumpable,
                        mm_user_ns,
                        creds.cap_permitted,
                        t_uid,
                        t_euid,
                        t_suid,
                        t_gid,
                        t_egid,
                        t_sgid,
                        target_ctx,
                    )),
                )
            }
        };

    if let Some((
        target_user_ns,
        target_dumpable,
        mm_user_ns,
        target_cap_permitted,
        t_uid,
        t_euid,
        t_suid,
        t_gid,
        t_egid,
        t_sgid,
        target_ctx,
    )) = foreign_check
    {
        let caller_has_ptrace_cap = (caller_cap_effective & CAP_SYS_PTRACE_BIT) != 0;
        let cap_ok =
            caller_has_ptrace_cap && is_same_or_ancestor_user_ns(&caller_user_ns, &target_user_ns);
        if !target_dumpable
            && !(caller_has_ptrace_cap && is_same_or_ancestor_user_ns(&caller_user_ns, &mm_user_ns))
        {
            return Err(FsError::PermDenied);
        }
        let ids_and_caps_match = target_dumpable
            && Arc::ptr_eq(&caller_user_ns, &target_user_ns)
            && (target_cap_permitted & !caller_cap_effective) == 0
            && match (
                caller_fsuid,
                caller_fsgid,
                t_uid,
                t_euid,
                t_suid,
                t_gid,
                t_egid,
                t_sgid,
            ) {
                (
                    Some(cu),
                    Some(cg),
                    Some(tu),
                    Some(teu),
                    Some(tsu),
                    Some(tg),
                    Some(teg),
                    Some(tsg),
                ) => cu == tu && cu == teu && cu == tsu && cg == tg && cg == teg && cg == tsg,
                _ => false,
            };
        if !ids_and_caps_match && !cap_ok {
            return Err(FsError::PermDenied);
        }
        let tracer_ctx = tracer_ctx.ok_or(FsError::PermDenied)?;
        let target_ctx = target_ctx.ok_or(FsError::PermDenied)?;
        lsm::hook_ptrace(&tracer_ctx, &target_ctx, lsm::ptrace_op::READ)
            .map_err(|_| FsError::PermDenied)?;
    }

    Ok(value)
}

impl ProcPidExeInode {
    /// N4: Enforce Linux `PTRACE_MODE_READ_FSCREDS` + `lsm::hook_ptrace(..., READ)`
    /// atomically bound to the exact `(exe_path, credentials)` snapshot observed
    /// under the target PCB lock.
    fn authorize_proc_exe_read(&self) -> Result<Arc<kernel_core::process::ExePathEntry>, FsError> {
        authorize_proc_ptrace_read(&self.identity, |target| target.exe_path.clone())?
            .ok_or(FsError::NotFound)
    }

    /// N4: Resolve `/proc/[pid]/exe` as a magiclink directly to the pinned
    /// executed file handle so rename/replacement/unlink never redirect opens
    /// and re-exec through `/proc/self/exe` preserves the original identity.
    pub(crate) fn resolve_handle(
        &self,
    ) -> Result<(Arc<crate::path::ExecFileHandle>, String), FsError> {
        let entry = self.authorize_proc_exe_read()?;
        let handle_any = entry.file_handle().ok_or(FsError::NotFound)?;
        let handle = Arc::clone(handle_any)
            .as_any_arc()
            .downcast::<crate::path::ExecFileHandle>()
            .map_err(|_| FsError::NotFound)?;
        let mut fallback = String::new();
        let raw = entry.as_str();
        if !raw.is_empty() {
            fallback
                .try_reserve_exact(raw.len())
                .map_err(|_| FsError::NoMem)?;
            fallback.push_str(raw);
        }
        Ok((handle, fallback))
    }

    fn render_link_target(&self) -> Result<String, FsError> {
        let entry = self.authorize_proc_exe_read()?;
        if let Some(handle_any) = entry.file_handle() {
            if let Some(handle) = handle_any
                .as_any()
                .downcast_ref::<crate::path::ExecFileHandle>()
            {
                return crate::manager::VFS.render_exec_handle_path(handle, entry.as_str());
            }
        }
        let path = entry.as_str();
        if path.is_empty() {
            return Err(FsError::NotFound);
        }
        let mut out = String::new();
        out.try_reserve_exact(path.len())
            .map_err(|_| FsError::NoMem)?;
        out.push_str(path);
        Ok(out)
    }
}

impl Inode for ProcPidExeInode {
    fn is_magiclink(&self) -> bool {
        true
    }

    fn ino(&self) -> u64 {
        ProcIno::Exe.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        // Linux `/proc/[pid]/exe` reports `st_size == 0` for `lstat(2)`;
        // computing the dynamic rendered target here would acquire
        // `topology::read()` while metadata operations may already hold
        // `topology::write()`.
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::new(FileType::Symlink, 0o777),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        Err(FsError::Invalid)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let rendered = self.render_link_target()?;
        read_from_content(&rendered, offset, buf)
    }

    fn is_dir(&self) -> bool {
        false
    }

    fn is_symlink(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/ns/ Directory & Namespace Magiclinks
// ============================================================================

const NS_DIR_ENTRIES: [&str; 10] = [
    "mnt",
    "uts",
    "ipc",
    "net",
    "pid",
    "pid_for_children",
    "cgroup",
    "user",
    "time",
    "time_for_children",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProcNsKind {
    Mnt,
    Uts,
    Ipc,
    Net,
    Pid,
    PidForChildren,
    Cgroup,
    User,
    Time,
    TimeForChildren,
}

impl ProcNsKind {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "mnt" => Some(Self::Mnt),
            "uts" => Some(Self::Uts),
            "ipc" => Some(Self::Ipc),
            "net" => Some(Self::Net),
            "pid" => Some(Self::Pid),
            "pid_for_children" => Some(Self::PidForChildren),
            "cgroup" => Some(Self::Cgroup),
            "user" => Some(Self::User),
            "time" => Some(Self::Time),
            "time_for_children" => Some(Self::TimeForChildren),
            _ => None,
        }
    }

    fn index(self) -> u32 {
        match self {
            Self::Mnt => 0,
            Self::Uts => 1,
            Self::Ipc => 2,
            Self::Net => 3,
            Self::Pid => 4,
            Self::PidForChildren => 5,
            Self::Cgroup => 6,
            Self::User => 7,
            Self::Time => 8,
            Self::TimeForChildren => 9,
        }
    }
}

enum ResolvedProcNs {
    Mnt(Arc<kernel_core::MountNamespace>),
    Uts(Arc<kernel_core::UtsNamespace>),
    Ipc(Arc<kernel_core::IpcNamespace>),
    Net(Arc<kernel_core::NetNamespace>),
    Pid(kernel_core::PidNamespaceArc),
    Cgroup(Arc<kernel_core::CgroupNamespace>),
    User(Arc<kernel_core::UserNamespace>),
    Time(Arc<kernel_core::TimeNamespace>),
}

impl ResolvedProcNs {
    fn link_prefix(&self) -> &'static str {
        match self {
            Self::Mnt(_) => "mnt",
            Self::Uts(_) => "uts",
            Self::Ipc(_) => "ipc",
            Self::Net(_) => "net",
            Self::Pid(_) => "pid",
            Self::Cgroup(_) => "cgroup",
            Self::User(_) => "user",
            Self::Time(_) => "time",
        }
    }

    fn proc_ino(&self) -> u64 {
        match self {
            Self::Mnt(ns) => {
                kernel_core::namespace_proc_ino(kernel_core::CLONE_NEWNS, ns.id().raw())
            }
            Self::Uts(ns) => {
                kernel_core::namespace_proc_ino(kernel_core::CLONE_NEWUTS, ns.id().raw())
            }
            Self::Ipc(ns) => {
                kernel_core::namespace_proc_ino(kernel_core::CLONE_NEWIPC, ns.id().raw())
            }
            Self::Net(ns) => {
                kernel_core::namespace_proc_ino(kernel_core::CLONE_NEWNET, ns.id().raw())
            }
            Self::Pid(ns) => {
                kernel_core::namespace_proc_ino(kernel_core::CLONE_NEWPID, ns.id().raw())
            }
            Self::Cgroup(ns) => {
                kernel_core::namespace_proc_ino(kernel_core::CLONE_NEWCGROUP, ns.id().raw())
            }
            Self::User(ns) => {
                kernel_core::namespace_proc_ino(kernel_core::CLONE_NEWUSER, ns.id().raw())
            }
            Self::Time(ns) => {
                kernel_core::namespace_proc_ino(kernel_core::CLONE_NEWTIME, ns.id().raw())
            }
        }
    }

    fn open_fd(&self) -> Result<FileDescriptor, FsError> {
        Ok(match self {
            Self::Mnt(ns) => FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
                .map_err(|_| FsError::NoMem)?
                .finalize(kernel_core::MountNamespaceFd::new(Arc::clone(ns))),
            Self::Uts(ns) => FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
                .map_err(|_| FsError::NoMem)?
                .finalize(kernel_core::UtsNamespaceFd::new(Arc::clone(ns))),
            Self::Ipc(ns) => FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
                .map_err(|_| FsError::NoMem)?
                .finalize(kernel_core::IpcNamespaceFd::new(Arc::clone(ns))),
            Self::Net(ns) => FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
                .map_err(|_| FsError::NoMem)?
                .finalize(kernel_core::NetNamespaceFd::new(Arc::clone(ns))),
            Self::Pid(ns) => FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
                .map_err(|_| FsError::NoMem)?
                .finalize(kernel_core::PidNamespaceFd::new(Arc::clone(ns))),
            Self::Cgroup(ns) => FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
                .map_err(|_| FsError::NoMem)?
                .finalize(kernel_core::CgroupNamespaceFd::new(Arc::clone(ns))),
            Self::User(ns) => FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
                .map_err(|_| FsError::NoMem)?
                .finalize(kernel_core::UserNamespaceFd::new(Arc::clone(ns))),
            Self::Time(ns) => FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
                .map_err(|_| FsError::NoMem)?
                .finalize(kernel_core::TimeNamespaceFd::new(Arc::clone(ns))),
        })
    }
}

struct ProcPidNsDirInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl ProcPidNsDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        let kind = ProcNsKind::from_name(name).ok_or(FsError::NotFound)?;
        Ok(try_new_procfs_arc(|charge| ProcPidNsEntryInode {
            fs_id: self.fs_id,
            identity: self.identity.clone(),
            kind,
            _heap_charge: Some(charge),
        })?)
    }
}

impl Inode for ProcPidNsDirInode {
    fn ino(&self) -> u64 {
        ProcIno::NsDir.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid, unmapped) = get_process_owner_info(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::directory(proc_pid_self_mode(
                0o511,
                &self.identity,
                &process,
                unmapped,
            )),
            nlink: 2,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        let Some(&name) = NS_DIR_ENTRIES.get(offset) else {
            return Ok(None);
        };
        Ok(Some((
            offset + 1,
            DirEntry {
                name: crate::types::try_dirent_name(name)?,
                ino: ProcIno::NsLink.indexed(self.identity.display_pid, offset as u32),
                file_type: FileType::Symlink,
            },
        )))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Magiclink inode representing `/proc/[pid]/ns/<type>`.
pub(crate) struct ProcPidNsEntryInode {
    fs_id: u64,
    identity: ProcIdentity,
    kind: ProcNsKind,
    _heap_charge: Option<HeapCharge>,
}

impl ProcPidNsEntryInode {
    fn resolve_ns(&self) -> Result<ResolvedProcNs, FsError> {
        let kind = self.kind;
        authorize_proc_ptrace_read(&self.identity, |target| match kind {
            ProcNsKind::Mnt => ResolvedProcNs::Mnt(Arc::clone(&target.mount_ns)),
            ProcNsKind::Uts => ResolvedProcNs::Uts(Arc::clone(&target.uts_ns)),
            ProcNsKind::Ipc => ResolvedProcNs::Ipc(Arc::clone(&target.ipc_ns)),
            ProcNsKind::Net => ResolvedProcNs::Net(Arc::clone(&target.net_ns)),
            ProcNsKind::Pid => ResolvedProcNs::Pid(
                kernel_core::owning_namespace(&target.pid_ns_chain)
                    .unwrap_or_else(|| Arc::clone(&kernel_core::ROOT_PID_NAMESPACE)),
            ),
            ProcNsKind::PidForChildren => {
                ResolvedProcNs::Pid(Arc::clone(&target.pid_ns_for_children))
            }
            ProcNsKind::Cgroup => ResolvedProcNs::Cgroup(Arc::clone(&target.cgroup_ns)),
            ProcNsKind::User => ResolvedProcNs::User(Arc::clone(&target.user_ns)),
            ProcNsKind::Time => ResolvedProcNs::Time(Arc::clone(&target.time_ns)),
            ProcNsKind::TimeForChildren => {
                ResolvedProcNs::Time(Arc::clone(&target.time_ns_for_children))
            }
        })
    }

    /// Resolve this magiclink directly into an openable nsfs target inode.
    pub(crate) fn resolve_target_inode(&self) -> Result<Arc<dyn Inode>, FsError> {
        let target = self.resolve_ns()?;
        Ok(try_new_procfs_arc(|charge| ProcNsTargetInode {
            fs_id: self.fs_id,
            target,
            _heap_charge: Some(charge),
        })?)
    }
}

impl Inode for ProcPidNsEntryInode {
    fn is_magiclink(&self) -> bool {
        true
    }

    fn ino(&self) -> u64 {
        ProcIno::NsLink.indexed(self.identity.display_pid, self.kind.index())
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::new(FileType::Symlink, 0o777),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        Err(FsError::Invalid)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let ns = self.resolve_ns()?;
        let mut stack_buf = [0u8; 32];
        let mut len = 0usize;
        let prefix = ns.link_prefix().as_bytes();
        stack_buf[..prefix.len()].copy_from_slice(prefix);
        len += prefix.len();
        stack_buf[len] = b':';
        stack_buf[len + 1] = b'[';
        len += 2;
        let mut num_buf = [0u8; 20];
        let mut n = ns.proc_ino();
        let mut digits = 0usize;
        loop {
            num_buf[digits] = b'0' + (n % 10) as u8;
            digits += 1;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        for i in (0..digits).rev() {
            stack_buf[len] = num_buf[i];
            len += 1;
        }
        stack_buf[len] = b']';
        len += 1;
        let rendered = core::str::from_utf8(&stack_buf[..len]).map_err(|_| FsError::Invalid)?;
        read_from_content(rendered, offset, buf)
    }

    fn is_dir(&self) -> bool {
        false
    }

    fn is_symlink(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Target nsfs pseudo-file resolved when following `/proc/[pid]/ns/<type>`.
struct ProcNsTargetInode {
    fs_id: u64,
    target: ResolvedProcNs,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcNsTargetInode {
    fn ino(&self) -> u64 {
        self.target.proc_ino()
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: kernel_core::NSFS_DEV_ID,
            ino: self.target.proc_ino(),
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        if flags.is_writable() || flags.is_truncate() || flags.is_append() {
            return Err(FsError::ReadOnly);
        }
        self.target.open_fd()
    }

    fn is_dir(&self) -> bool {
        false
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/cmdline
// ============================================================================

// Bind procfs authorization to process identity (generation)
struct ProcPidCmdlineInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidCmdlineInode {
    fn ino(&self) -> u64 {
        // Namespace-local PID for inode number
        ProcIno::Cmdline.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid, unmapped) = get_process_owner_info(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(proc_pid_self_mode(
                0o400,
                &self.identity,
                &process,
                unmapped,
            )),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        // Validate both ownership and generation
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let content = get_process_cmdline(&process)?;
        let bytes = content.as_slice();
        let off = offset as usize;
        if off >= bytes.len() {
            return Ok(0);
        }
        let avail = &bytes[off..];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        Ok(n)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/stat
// ============================================================================

/// The leader also has a per-task stat file under `task/<tgid>`.
#[derive(Clone, Copy)]
enum ProcStatScope {
    Pid,
    Task,
}

// Bind procfs authorization to process identity (generation)
struct ProcPidStatInode {
    fs_id: u64,
    identity: ProcIdentity,
    scope: ProcStatScope,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidStatInode {
    fn ino(&self) -> u64 {
        // Distinguish process-wide `/proc/<pid>/stat` from per-task
        // `/proc/<pid>/task/<tid>/stat`, which expose different CPU counters
        // for the thread-group leader.
        match self.scope {
            ProcStatScope::Pid => ProcIno::Stat.for_pid(self.identity.display_pid),
            ProcStatScope::Task => ProcIno::TaskStat.for_pid(self.identity.display_pid),
        }
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid, unmapped) = get_process_owner_info(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(proc_pid_self_mode(
                0o400,
                &self.identity,
                &process,
                unmapped,
            )),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        // Validate both ownership and generation
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let content = generate_stat(&self.identity, &process, self.scope)?;
        read_from_content(&content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/maps
// ============================================================================

// Bind procfs authorization to process identity (generation)
struct ProcPidMapsInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidMapsInode {
    fn ino(&self) -> u64 {
        // Namespace-local PID for inode number
        ProcIno::Maps.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid, unmapped) = get_process_owner_info(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(proc_pid_self_mode(
                0o400,
                &self.identity,
                &process,
                unmapped,
            )),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, true));
        }
        authorize_proc_ptrace_read(&self.identity, |_| ())?;
        let opened: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcPidMapsOpenInode {
            fs_id: self.fs_id,
            identity: self.identity.clone(),
            kind: MapsStreamKind::Maps,
            cursor: spin::Mutex::new(MapsCursorState::new()),
            #[cfg(test)]
            formatted_vmas: core::sync::atomic::AtomicUsize::new(0),
            _heap_charge: Some(charge),
        })?;
        Ok(prepared.finalize(opened, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        // Capture the maps snapshot atomically inside `authorize_proc_ptrace_read`
        // under the same target PCB lock as the PTRACE_MODE_READ_FSCREDS check so a
        // concurrent setuid exec cannot leak the new image's mappings.
        let content = generate_maps(&self.identity)?;
        read_from_content(&content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MapsStreamKind {
    Maps,
    Smaps,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MapsStreamStage {
    Vmas { next_addr: usize },
    Tail,
    Done,
}

struct MapsCursorState {
    file_offset: u64,
    pending: AdmittedString,
    pending_pos: usize,
    stage: MapsStreamStage,
    entries_emitted: usize,
    bytes_emitted: usize,
    emitted_any: bool,
    truncated: bool,
    heap_emitted: bool,
}

impl MapsCursorState {
    const fn new() -> Self {
        Self {
            file_offset: 0,
            pending: AdmittedString::new(HeapClass::Procfs),
            pending_pos: 0,
            stage: MapsStreamStage::Vmas { next_addr: 0 },
            entries_emitted: 0,
            bytes_emitted: 0,
            emitted_any: false,
            truncated: false,
            heap_emitted: false,
        }
    }

    fn unread_len(&self) -> usize {
        self.pending.len().saturating_sub(self.pending_pos)
    }

    fn reset(&mut self) -> AdmittedString {
        self.file_offset = 0;
        self.pending_pos = 0;
        self.stage = MapsStreamStage::Vmas { next_addr: 0 };
        self.entries_emitted = 0;
        self.bytes_emitted = 0;
        self.emitted_any = false;
        self.truncated = false;
        self.heap_emitted = false;
        core::mem::replace(&mut self.pending, AdmittedString::new(HeapClass::Procfs))
    }
}

/// Per-open streaming inode for `/proc/[pid]/maps` and `/proc/[pid]/smaps`.
///
/// Tracks the next VMA address and any unread tail of the last formatted batch
/// so sequential reads scale linearly in the number of VMAs instead of
/// regenerating and formatting the entire VMA table on every `read_at`.
struct ProcPidMapsOpenInode {
    fs_id: u64,
    identity: ProcIdentity,
    kind: MapsStreamKind,
    cursor: spin::Mutex<MapsCursorState>,
    #[cfg(test)]
    formatted_vmas: core::sync::atomic::AtomicUsize,
    _heap_charge: Option<HeapCharge>,
}

struct MapsVmaBatch {
    chunk: AdmittedString,
    next_stage: MapsStreamStage,
    entries_emitted: usize,
    bytes_emitted: usize,
    emitted_any: bool,
    truncated: bool,
    heap_emitted: bool,
    formatted_now: usize,
}

impl ProcPidMapsOpenInode {
    #[cfg(test)]
    fn formatted_vmas_count(&self) -> usize {
        self.formatted_vmas
            .load(core::sync::atomic::Ordering::Relaxed)
    }

    #[allow(clippy::too_many_arguments)]
    fn format_vma_batch(
        &self,
        next_addr: usize,
        entries_emitted: usize,
        bytes_emitted: usize,
        emitted_any: bool,
        truncated: bool,
        heap_emitted: bool,
        batch_limit: usize,
    ) -> Result<MapsVmaBatch, FsError> {
        let max_entries = runtime_max_maps_entries();
        let max_output = match self.kind {
            MapsStreamKind::Maps => runtime_max_maps_output(),
            MapsStreamKind::Smaps => runtime_max_smaps_output(),
        };
        let vma_budget = match self.kind {
            MapsStreamKind::Maps => max_output.saturating_sub(MAPS_STACK_RESERVE),
            MapsStreamKind::Smaps => max_output,
        };

        if entries_emitted >= max_entries || bytes_emitted > vma_budget {
            return Ok(MapsVmaBatch {
                chunk: AdmittedString::new(HeapClass::Procfs),
                next_stage: MapsStreamStage::Tail,
                entries_emitted,
                bytes_emitted,
                emitted_any,
                truncated: true,
                heap_emitted,
                formatted_now: 0,
            });
        }

        let remaining_entries = max_entries - entries_emitted;
        // Fetch one extra slot (capped by `batch_limit + 1`) so we can tell
        // whether more VMAs remain beyond this batch without another scan.
        let want = batch_limit.min(remaining_entries).max(1);
        let probe = want.saturating_add(1);

        let (batch, has_more, heap_info) = authorize_proc_ptrace_read(&self.identity, |proc| {
            let mm = proc.mm.lock();
            let mut regions = AdmittedVec::new(HeapClass::Procfs);
            regions
                .try_reserve_exact(want)
                .map_err(|_| FsError::NoMem)?;
            let mut has_more = false;
            for (&start, &entry) in mm.mmap_regions.range(next_addr..).take(probe) {
                if regions.len() == want {
                    has_more = true;
                    break;
                }
                let file_meta = mm
                    .file_regions
                    .get(&start)
                    .map(|r| (r.file_offset, r.backing.dev_ino()));
                let madv_flags = match self.kind {
                    MapsStreamKind::Maps => 0u8,
                    MapsStreamKind::Smaps => mm.query_madv_flags(start),
                };
                regions
                    .push_reserved((start, entry.raw(), file_meta, madv_flags))
                    .map_err(|_| FsError::NoMem)?;
            }
            let heap_info = if !heap_emitted {
                snapshot_brk_heap_range(mm.brk_start, mm.brk)
                    .filter(|&(lo, _)| lo >= next_addr as u64)
                    .map(|(lo, hi)| {
                        let madv = match self.kind {
                            MapsStreamKind::Maps => 0u8,
                            MapsStreamKind::Smaps => {
                                range_madv_flags_union(&mm, lo as usize, hi as usize)
                            }
                        };
                        (lo, hi, madv)
                    })
            } else {
                None
            };
            Ok::<_, FsError>((regions, has_more, heap_info))
        })??;

        let mut chunk = AdmittedString::new(HeapClass::Procfs);
        let reserve_hint = match self.kind {
            MapsStreamKind::Maps => batch
                .len()
                .saturating_add(usize::from(heap_info.is_some()))
                .saturating_mul(80),
            MapsStreamKind::Smaps => batch
                .len()
                .saturating_add(usize::from(heap_info.is_some()))
                .saturating_mul(384),
        };
        if reserve_hint > 0 {
            chunk
                .try_reserve(reserve_hint)
                .map_err(|_| FsError::NoMem)?;
        }

        let mut entries = entries_emitted;
        let mut total_bytes = bytes_emitted;
        let mut any = emitted_any;
        let mut trunc = truncated;
        let mut heap_pending = heap_info;
        let mut heap_done = heap_emitted;
        let mut last_start: Option<usize> = None;
        let mut formatted_now = 0usize;

        let emit_heap = |chunk: &mut AdmittedString,
                         entries: &mut usize,
                         total_bytes: &mut usize,
                         any: &mut bool,
                         trunc: &mut bool,
                         heap_lo: u64,
                         heap_hi: u64,
                         heap_madv: u8|
         -> Result<bool, FsError> {
            if *entries >= max_entries || *total_bytes > vma_budget {
                *trunc = true;
                return Ok(false);
            }
            let before = chunk.len();
            match self.kind {
                MapsStreamKind::Maps => {
                    format_maps_heap_line(chunk, heap_lo, heap_hi)?;
                }
                MapsStreamKind::Smaps => {
                    format_smaps_entry(
                        chunk,
                        heap_lo,
                        heap_hi,
                        *b"rw-p",
                        false,
                        heap_madv,
                        false,
                        None,
                        Some("[heap]"),
                    )?;
                }
            }
            let added = chunk.len() - before;
            if total_bytes.saturating_add(added) > vma_budget {
                chunk.truncate(before);
                *trunc = true;
                return Ok(false);
            }
            *total_bytes = total_bytes.saturating_add(added);
            *entries += 1;
            *any = true;
            Ok(true)
        };

        for &(start, raw, file_meta, madv_flags) in &batch {
            if let Some((heap_lo, heap_hi, heap_madv)) = heap_pending {
                if heap_lo <= start as u64 {
                    if !emit_heap(
                        &mut chunk,
                        &mut entries,
                        &mut total_bytes,
                        &mut any,
                        &mut trunc,
                        heap_lo,
                        heap_hi,
                        heap_madv,
                    )? {
                        break;
                    }
                    heap_pending = None;
                    heap_done = true;
                }
            }
            if entries >= max_entries || total_bytes > vma_budget {
                trunc = true;
                break;
            }
            let before = chunk.len();
            match self.kind {
                MapsStreamKind::Maps => {
                    format_maps_vma_line(&mut chunk, start, raw, file_meta)?;
                }
                MapsStreamKind::Smaps => {
                    let end = start.saturating_add(raw & !0xfff);
                    let flags = raw & 0xfff;
                    let perms = kernel_core::mmap_flags_to_perms(flags);
                    let is_prot_none = (flags & (1 << 2)) != 0;
                    let is_mlocked = (flags & (1 << 10)) != 0;
                    format_smaps_entry(
                        &mut chunk,
                        start as u64,
                        end as u64,
                        perms,
                        is_prot_none,
                        madv_flags,
                        is_mlocked,
                        file_meta,
                        None,
                    )?;
                }
            }
            let added = chunk.len() - before;
            if total_bytes.saturating_add(added) > vma_budget {
                chunk.truncate(before);
                trunc = true;
                break;
            }
            total_bytes = total_bytes.saturating_add(added);
            entries += 1;
            any = true;
            last_start = Some(start);
            formatted_now += 1;
        }

        if !trunc && !has_more {
            if let Some((heap_lo, heap_hi, heap_madv)) = heap_pending {
                if emit_heap(
                    &mut chunk,
                    &mut entries,
                    &mut total_bytes,
                    &mut any,
                    &mut trunc,
                    heap_lo,
                    heap_hi,
                    heap_madv,
                )? {
                    heap_done = true;
                }
            }
        }

        let next_stage = if trunc {
            MapsStreamStage::Tail
        } else if !has_more {
            MapsStreamStage::Tail
        } else if entries >= max_entries {
            // There is at least one more VMA beyond `max_entries`.
            trunc = true;
            MapsStreamStage::Tail
        } else {
            match last_start.and_then(|s| s.checked_add(1)) {
                Some(addr) => MapsStreamStage::Vmas { next_addr: addr },
                None => MapsStreamStage::Tail,
            }
        };

        Ok(MapsVmaBatch {
            chunk,
            next_stage,
            entries_emitted: entries,
            bytes_emitted: total_bytes,
            emitted_any: any,
            truncated: trunc,
            heap_emitted: heap_done,
            formatted_now,
        })
    }

    fn format_tail(
        &self,
        entries_emitted: usize,
        bytes_emitted: usize,
        emitted_any: bool,
        truncated: bool,
    ) -> Result<(AdmittedString, usize, bool, bool), FsError> {
        let max_entries = runtime_max_maps_entries();
        let max_output = match self.kind {
            MapsStreamKind::Maps => runtime_max_maps_output(),
            MapsStreamKind::Smaps => runtime_max_smaps_output(),
        };

        let stack_range = authorize_proc_ptrace_read(&self.identity, |proc| {
            let mm = proc.mm.lock();
            snapshot_user_stack_range(
                mm.stack_floor_committed,
                mm.stack_top,
                proc.user_stack.map(|s| s.as_u64()),
            )
            .map(|(lo, hi)| {
                let madv = match self.kind {
                    MapsStreamKind::Maps => 0u8,
                    MapsStreamKind::Smaps => range_madv_flags_union(&mm, lo as usize, hi as usize),
                };
                (lo, hi, madv)
            })
        })?;

        let mut chunk = AdmittedString::new(HeapClass::Procfs);
        let mut total_bytes = bytes_emitted;
        let mut any = emitted_any;
        let mut trunc = truncated;

        match self.kind {
            MapsStreamKind::Maps => {
                if let Some((stack_bottom, stack_top, _)) = stack_range {
                    let before = chunk.len();
                    write!(
                        &mut chunk,
                        "{:016x}-{:016x} rw-p 00000000 00:00 0    [stack]\n",
                        stack_bottom, stack_top
                    )
                    .map_err(|_| FsError::NoMem)?;
                    let added = chunk.len() - before;
                    if total_bytes.saturating_add(added) > max_output {
                        chunk.truncate(before);
                        trunc = true;
                    } else {
                        total_bytes = total_bytes.saturating_add(added);
                        any = true;
                    }
                }
                if !any && !trunc {
                    let line =
                        "0000000000400000-0000000000401000 r-xp 00000000 00:00 0    [code]\n";
                    chunk.try_push_str(line).map_err(|_| FsError::NoMem)?;
                    total_bytes = total_bytes.saturating_add(line.len());
                    any = true;
                }
            }
            MapsStreamKind::Smaps => {
                if !trunc {
                    if let Some((stack_bottom, stack_top, stack_madv)) = stack_range {
                        if entries_emitted < max_entries {
                            let before = chunk.len();
                            format_smaps_entry(
                                &mut chunk,
                                stack_bottom,
                                stack_top,
                                *b"rw-p",
                                false,
                                stack_madv,
                                false,
                                None,
                                Some("[stack]"),
                            )?;
                            let added = chunk.len() - before;
                            if total_bytes.saturating_add(added) > max_output {
                                chunk.truncate(before);
                                trunc = true;
                            } else {
                                total_bytes = total_bytes.saturating_add(added);
                                any = true;
                            }
                        } else {
                            trunc = true;
                        }
                    }
                }
                if !any && !trunc {
                    let before = chunk.len();
                    format_smaps_entry(
                        &mut chunk,
                        0x0040_0000,
                        0x0040_1000,
                        *b"r-xp",
                        false,
                        0,
                        false,
                        None,
                        Some("[code]"),
                    )?;
                    total_bytes = total_bytes.saturating_add(chunk.len() - before);
                    any = true;
                }
            }
        }

        if trunc {
            let marker = "... (truncated)\n";
            chunk.try_push_str(marker).map_err(|_| FsError::NoMem)?;
            total_bytes = total_bytes.saturating_add(marker.len());
        }

        Ok((chunk, total_bytes, any, trunc))
    }
}

impl Inode for ProcPidMapsOpenInode {
    fn ino(&self) -> u64 {
        match self.kind {
            MapsStreamKind::Maps => ProcIno::Maps.for_pid(self.identity.display_pid),
            MapsStreamKind::Smaps => ProcIno::Smaps.for_pid(self.identity.display_pid),
        }
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid, unmapped) = get_process_owner_info(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(proc_pid_self_mode(
                0o400,
                &self.identity,
                &process,
                unmapped,
            )),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, true));
        }
        authorize_proc_ptrace_read(&self.identity, |_| ())?;
        let opened: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcPidMapsOpenInode {
            fs_id: self.fs_id,
            identity: self.identity.clone(),
            kind: self.kind,
            cursor: spin::Mutex::new(MapsCursorState::new()),
            #[cfg(test)]
            formatted_vmas: core::sync::atomic::AtomicUsize::new(0),
            _heap_charge: Some(charge),
        })?;
        Ok(prepared.finalize(opened, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        if buf.is_empty() {
            authorize_proc_ptrace_read(&self.identity, |_| ())?;
            return Ok(0);
        }

        enum Step {
            Done(usize),
            FetchVmas {
                expected_offset: u64,
                next_addr: usize,
                entries_emitted: usize,
                bytes_emitted: usize,
                emitted_any: bool,
                truncated: bool,
                heap_emitted: bool,
                batch_limit: usize,
            },
            FetchTail {
                expected_offset: u64,
                entries_emitted: usize,
                bytes_emitted: usize,
                emitted_any: bool,
                truncated: bool,
            },
        }

        loop {
            let mut retired = AdmittedString::new(HeapClass::Procfs);
            let step = {
                let mut st = self.cursor.lock();
                if offset < st.file_offset {
                    retired = st.reset();
                }

                // Discard buffered bytes when seeking forward past `file_offset`.
                if offset > st.file_offset {
                    let unread = st.unread_len();
                    if unread > 0 {
                        let skip = ((offset - st.file_offset) as usize).min(unread);
                        st.pending_pos += skip;
                        st.file_offset += skip as u64;
                        if st.pending_pos >= st.pending.len() {
                            retired = core::mem::replace(
                                &mut st.pending,
                                AdmittedString::new(HeapClass::Procfs),
                            );
                            st.pending_pos = 0;
                        }
                    }
                }

                let unread = st.unread_len();
                if offset == st.file_offset
                    && (unread >= buf.len() || st.stage == MapsStreamStage::Done)
                {
                    let to_copy = buf.len().min(unread);
                    if to_copy > 0 {
                        buf[..to_copy].copy_from_slice(
                            &st.pending.as_bytes()[st.pending_pos..st.pending_pos + to_copy],
                        );
                        st.pending_pos += to_copy;
                        st.file_offset += to_copy as u64;
                        if st.pending_pos >= st.pending.len() {
                            retired = core::mem::replace(
                                &mut st.pending,
                                AdmittedString::new(HeapClass::Procfs),
                            );
                            st.pending_pos = 0;
                        }
                    }
                    Step::Done(to_copy)
                } else if offset > st.file_offset && st.stage == MapsStreamStage::Done {
                    Step::Done(0)
                } else {
                    let needed = if offset > st.file_offset {
                        ((offset - st.file_offset) as usize).saturating_add(buf.len())
                    } else {
                        buf.len().saturating_sub(unread)
                    };
                    match st.stage {
                        MapsStreamStage::Vmas { next_addr } => {
                            let batch_limit = match self.kind {
                                MapsStreamKind::Maps => {
                                    (needed / 48).saturating_add(2).clamp(1, 64)
                                }
                                MapsStreamKind::Smaps => {
                                    (needed / 256).saturating_add(1).clamp(1, 16)
                                }
                            };
                            Step::FetchVmas {
                                expected_offset: st.file_offset,
                                next_addr,
                                entries_emitted: st.entries_emitted,
                                bytes_emitted: st.bytes_emitted,
                                emitted_any: st.emitted_any,
                                truncated: st.truncated,
                                heap_emitted: st.heap_emitted,
                                batch_limit,
                            }
                        }
                        MapsStreamStage::Tail => Step::FetchTail {
                            expected_offset: st.file_offset,
                            entries_emitted: st.entries_emitted,
                            bytes_emitted: st.bytes_emitted,
                            emitted_any: st.emitted_any,
                            truncated: st.truncated,
                        },
                        MapsStreamStage::Done => Step::Done(0),
                    }
                }
            };
            drop(retired);

            match step {
                Step::Done(n) => return Ok(n),
                Step::FetchVmas {
                    expected_offset,
                    next_addr,
                    entries_emitted,
                    bytes_emitted,
                    emitted_any,
                    truncated,
                    heap_emitted,
                    batch_limit,
                } => {
                    let MapsVmaBatch {
                        chunk,
                        next_stage,
                        entries_emitted: new_entries,
                        bytes_emitted: new_bytes,
                        emitted_any: new_any,
                        truncated: new_trunc,
                        heap_emitted: new_heap_emitted,
                        formatted_now,
                    } = self.format_vma_batch(
                        next_addr,
                        entries_emitted,
                        bytes_emitted,
                        emitted_any,
                        truncated,
                        heap_emitted,
                        batch_limit,
                    )?;
                    #[cfg(test)]
                    self.formatted_vmas
                        .fetch_add(formatted_now, core::sync::atomic::Ordering::Relaxed);
                    #[cfg(not(test))]
                    let _ = formatted_now;

                    let mut chunk = Some(chunk);
                    // Merge unread tail + new chunk outside the spinlock if needed.
                    let mut old_pending = AdmittedString::new(HeapClass::Procfs);
                    let mut retry_merge = false;
                    {
                        let mut st = self.cursor.lock();
                        if st.file_offset == expected_offset
                            && st.stage == (MapsStreamStage::Vmas { next_addr })
                            && st.heap_emitted == heap_emitted
                        {
                            if st.pending_pos >= st.pending.len() {
                                if let Some(c) = chunk.take() {
                                    old_pending = core::mem::replace(&mut st.pending, c);
                                }
                                st.pending_pos = 0;
                                st.stage = next_stage;
                                st.entries_emitted = new_entries;
                                st.bytes_emitted = new_bytes;
                                st.emitted_any = new_any;
                                st.truncated = new_trunc;
                                st.heap_emitted = new_heap_emitted;
                            } else {
                                retry_merge = true;
                            }
                        }
                    }
                    drop(old_pending);

                    if retry_merge {
                        if let Some(c) = chunk.take() {
                            // Snapshot the short unread tail (at most ~1 buffer), build
                            // the combined `AdmittedString` outside the lock, and commit.
                            let mut combined = {
                                let st = self.cursor.lock();
                                if st.file_offset != expected_offset
                                    || st.stage != (MapsStreamStage::Vmas { next_addr })
                                    || st.heap_emitted != heap_emitted
                                {
                                    continue;
                                }
                                let tail = &st.pending.as_str()[st.pending_pos..];
                                let mut copy = AdmittedString::new(HeapClass::Procfs);
                                copy.try_reserve(tail.len().saturating_add(c.len()))
                                    .map_err(|_| FsError::NoMem)?;
                                copy.try_push_str(tail).map_err(|_| FsError::NoMem)?;
                                copy
                            };
                            combined
                                .try_push_str(c.as_str())
                                .map_err(|_| FsError::NoMem)?;
                            let mut old_pending = AdmittedString::new(HeapClass::Procfs);
                            {
                                let mut st = self.cursor.lock();
                                if st.file_offset == expected_offset
                                    && st.stage == (MapsStreamStage::Vmas { next_addr })
                                    && st.heap_emitted == heap_emitted
                                {
                                    old_pending = core::mem::replace(&mut st.pending, combined);
                                    st.pending_pos = 0;
                                    st.stage = next_stage;
                                    st.entries_emitted = new_entries;
                                    st.bytes_emitted = new_bytes;
                                    st.emitted_any = new_any;
                                    st.truncated = new_trunc;
                                    st.heap_emitted = new_heap_emitted;
                                }
                            }
                            drop(old_pending);
                        }
                    }
                }
                Step::FetchTail {
                    expected_offset,
                    entries_emitted,
                    bytes_emitted,
                    emitted_any,
                    truncated,
                } => {
                    let (chunk, new_bytes, new_any, new_trunc) =
                        self.format_tail(entries_emitted, bytes_emitted, emitted_any, truncated)?;
                    let mut chunk = Some(chunk);
                    let mut old_pending = AdmittedString::new(HeapClass::Procfs);
                    let mut retry_merge = false;
                    {
                        let mut st = self.cursor.lock();
                        if st.file_offset == expected_offset && st.stage == MapsStreamStage::Tail {
                            if st.pending_pos >= st.pending.len() {
                                if let Some(c) = chunk.take() {
                                    old_pending = core::mem::replace(&mut st.pending, c);
                                }
                                st.pending_pos = 0;
                                st.stage = MapsStreamStage::Done;
                                st.bytes_emitted = new_bytes;
                                st.emitted_any = new_any;
                                st.truncated = new_trunc;
                            } else {
                                retry_merge = true;
                            }
                        }
                    }
                    drop(old_pending);

                    if retry_merge {
                        if let Some(c) = chunk.take() {
                            let mut combined = {
                                let st = self.cursor.lock();
                                if st.file_offset != expected_offset
                                    || st.stage != MapsStreamStage::Tail
                                {
                                    continue;
                                }
                                let tail = &st.pending.as_str()[st.pending_pos..];
                                let mut copy = AdmittedString::new(HeapClass::Procfs);
                                copy.try_reserve(tail.len().saturating_add(c.len()))
                                    .map_err(|_| FsError::NoMem)?;
                                copy.try_push_str(tail).map_err(|_| FsError::NoMem)?;
                                copy
                            };
                            combined
                                .try_push_str(c.as_str())
                                .map_err(|_| FsError::NoMem)?;
                            let mut old_pending = AdmittedString::new(HeapClass::Procfs);
                            {
                                let mut st = self.cursor.lock();
                                if st.file_offset == expected_offset
                                    && st.stage == MapsStreamStage::Tail
                                {
                                    old_pending = core::mem::replace(&mut st.pending, combined);
                                    st.pending_pos = 0;
                                    st.stage = MapsStreamStage::Done;
                                    st.bytes_emitted = new_bytes;
                                    st.emitted_any = new_any;
                                    st.truncated = new_trunc;
                                }
                            }
                            drop(old_pending);
                        }
                    }
                }
            }
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/mem (PTRACE_MODE_ATTACH_FSCREDS + open-time mm pinning)
// ============================================================================

fn map_proc_mem_err(err: kernel_core::SyscallError) -> FsError {
    match err {
        kernel_core::SyscallError::EACCES | kernel_core::SyscallError::EPERM => FsError::PermDenied,
        kernel_core::SyscallError::ESRCH => FsError::NotFound,
        kernel_core::SyscallError::ENOMEM => FsError::NoMem,
        kernel_core::SyscallError::EAGAIN => FsError::Again,
        _ => FsError::Io,
    }
}

struct ProcPidMemInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidMemInode {
    fn ino(&self) -> u64 {
        ProcIno::Mem.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid, unmapped) = get_process_owner_info(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(proc_pid_self_mode(
                0o600,
                &self.identity,
                &process,
                unmapped,
            )),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        // Authorize via PTRACE_MODE_ATTACH_FSCREDS and pin the target's `mm`
        // snapshot at open() time (preventing post-open execve CVE-2012-0056).
        let snapshot = kernel_core::syscall::proc_mem_open_snapshot(
            self.identity.pid as usize,
            self.identity.generation,
        )
        .map_err(map_proc_mem_err)?;
        let opened: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcPidMemOpenInode {
            fs_id: self.fs_id,
            identity: self.identity.clone(),
            snapshot,
            _heap_charge: Some(charge),
        })?;
        Ok(prepared.finalize(opened, flags, true))
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::PermDenied)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::PermDenied)
    }

    fn truncate(&self, _len: u64) -> Result<(), FsError> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcPidMemOpenInode {
    fs_id: u64,
    identity: ProcIdentity,
    snapshot: kernel_core::syscall::ProcMemSnapshot,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidMemOpenInode {
    fn ino(&self) -> u64 {
        ProcIno::Mem.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid, unmapped) = get_process_owner_info(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(proc_pid_self_mode(
                0o600,
                &self.identity,
                &process,
                unmapped,
            )),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let snapshot = kernel_core::syscall::proc_mem_open_snapshot(
            self.identity.pid as usize,
            self.identity.generation,
        )
        .map_err(map_proc_mem_err)?;
        let opened: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcPidMemOpenInode {
            fs_id: self.fs_id,
            identity: self.identity.clone(),
            snapshot,
            _heap_charge: Some(charge),
        })?;
        Ok(prepared.finalize(opened, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        kernel_core::syscall::proc_mem_read(&self.snapshot, offset, buf).map_err(map_proc_mem_err)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        kernel_core::syscall::proc_mem_write(&self.snapshot, offset, data).map_err(map_proc_mem_err)
    }

    fn truncate(&self, _len: u64) -> Result<(), FsError> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/fd/ Directory
// ============================================================================

struct ProcPidFdDirInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl ProcPidFdDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        // Enforce PTRACE_MODE_READ_FSCREDS and check FD membership atomically
        // under the same target PCB lock.
        let fd: u32 = name.parse().map_err(|_| FsError::NotFound)?;
        let exists = authorize_proc_ptrace_read(&self.identity, |proc| {
            let files = proc.files.lock();
            files.fd_table.contains_key(&(fd as i32))
        })?;
        if !exists {
            return Err(FsError::NotFound);
        }
        Ok(try_new_procfs_arc(|charge| ProcPidFdSymlink {
            fs_id: self.fs_id,
            identity: self.identity.clone(),
            fd,
            _heap_charge: Some(charge),
        })?)
    }
}

impl Inode for ProcPidFdDirInode {
    fn ino(&self) -> u64 {
        // Namespace-local PID for inode number
        ProcIno::FdDir.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid, unmapped) = get_process_owner_info(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::directory(proc_pid_self_mode(
                0o500,
                &self.identity,
                &process,
                unmapped,
            )),
            nlink: 2,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        // Directories can only be opened for read-only operations (getdents64)
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        if flags.is_path() {
            validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        } else {
            authorize_proc_ptrace_read(&self.identity, |_| ())?;
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let Ok(min_fd) = i32::try_from(offset) else {
            return Ok(None);
        };
        // Resume directly at `min_fd` in the target's sorted `BTreeMap` under
        // the same PCB lock as the PTRACE_MODE_READ_FSCREDS check (O(log F),
        // zero snapshot allocation, never skips later FDs when earlier ones close).
        let next_fd = authorize_proc_ptrace_read(&self.identity, |target| {
            next_process_fd_from_locked(target, min_fd)
        })?;
        if let Some(fd) = next_fd {
            return Ok(Some((
                (fd as usize).saturating_add(1),
                DirEntry {
                    // Fallible decimal rendering (was infallible format!).
                    name: crate::types::try_dirent_name_from_u64(fd as u64)?,
                    ino: ProcIno::FdLink.indexed(self.identity.display_pid, fd),
                    file_type: FileType::Symlink,
                },
            )));
        }
        Ok(None)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/fd/<n> Symlink
// ============================================================================

pub(crate) struct ProcPidFdSymlink {
    fs_id: u64,
    identity: ProcIdentity,
    fd: u32,
    _heap_charge: Option<HeapCharge>,
}

impl ProcPidFdSymlink {
    /// Follow `/proc/[pid]/fd/<N>` as a Linux magic link (`proc_fd_link` /
    /// `nd_jump_link`) directly to the open FD's pinned `(mount, inode)` or
    /// anonymous/special target inode (including unmounted `memfd_create` FDs
    /// used by `runc` `execve("/proc/self/fd/N")` self-clone).
    pub(crate) fn resolve_magic_target(&self) -> Result<crate::devfs::DevFdMagicTarget, FsError> {
        // Match Linux `fs/proc/fd.c::proc_fd_link` (`PTRACE_MODE_READ_FSCREDS`):
        // authorize against target euid/suid, dumpable flag, user_ns, and LSM
        // ptrace hook rather than real UID alone.
        let cloned = authorize_proc_ptrace_read(&self.identity, |proc| {
            proc.get_fd(self.fd as i32)
                .and_then(|d| d.try_clone_box().ok())
        })?
        .ok_or(FsError::NotFound)?;
        if let Some(src_fh) = cloned.as_any().downcast_ref::<crate::traits::FileHandle>() {
            if src_fh.inode.as_any().is::<crate::devfs::DevFdEntryInode>()
                || src_fh.inode.as_any().is::<ProcPidFdSymlink>()
            {
                return Err(FsError::SymlinkLoop);
            }
            if !src_fh.has_special_endpoint() {
                if let Some(mount) = src_fh.pinned_mount() {
                    return Ok(crate::devfs::DevFdMagicTarget::VfsPath {
                        mount: Arc::clone(mount),
                        inode: Arc::clone(&src_fh.inode),
                        parent_dir: src_fh.pinned_parent().cloned(),
                        parent_leaf: src_fh
                            .pinned_leaf()
                            .and_then(crate::traits::PinnedLeafName::from_path),
                    });
                }
                // Anonymous unmounted regular files (e.g. `memfd_create`) must stay
                // wrapped in `DevFdSpecialTargetInode` so `open()` rebinds the
                // `FileLifetime::Filesystem` owner instead of panicking on `procfs` vs
                // memfd `fs_id` mismatch.
            }
        }
        crate::devfs::wrap_fd_special_target(self.fs_id, self.ino(), cloned)
    }
}

impl Inode for ProcPidFdSymlink {
    fn is_magiclink(&self) -> bool {
        true
    }

    fn ino(&self) -> u64 {
        // Namespace-local PID for inode number
        ProcIno::FdLink.indexed(self.identity.display_pid, self.fd)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        // Re-check access permission on each stat call to prevent
        // PID-reuse information leaks. If the original process exits and a new
        // process reuses the PID, we must not expose the new process's FD info.
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        let fd_present = {
            let proc = process.lock();
            let files = proc.files.lock();
            files.fd_table.contains_key(&(self.fd as i32))
        };
        if !fd_present {
            return Err(FsError::NotFound);
        }
        // Linux `fs/proc/fd.c` (`proc_fd_instantiate`) sets fixed `i_size = 64`
        // for `/proc/[pid]/fd/<N>` symlinks and never resolves the dynamic
        // target pathname inside `stat(2)`, which would re-entrantly acquire
        // `topology::read()` while metadata/mount paths hold `topology::write()`.
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::new(FileType::Symlink, 0o777),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 64,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        Err(FsError::Invalid)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        // Enforce `PTRACE_MODE_READ_FSCREDS` on readlink(`/proc/<pid>/fd/<N>`)
        // to prevent leaking open file paths of setuid/non-dumpable processes.
        enum FdTarget {
            VfsHandle(crate::traits::FileHandle),
            Fallback(&'static str),
            Missing,
        }
        let snapshot = authorize_proc_ptrace_read(&self.identity, |proc| {
            let files = proc.files.lock();
            match files.fd_table.get(&(self.fd as i32)) {
                Some(fd_obj) => {
                    if let Some(fh) = fd_obj.as_any().downcast_ref::<crate::traits::FileHandle>() {
                        FdTarget::VfsHandle(fh.clone())
                    } else {
                        FdTarget::Fallback(fd_obj.type_name())
                    }
                }
                None => FdTarget::Missing,
            }
        })?;
        let target = match snapshot {
            FdTarget::VfsHandle(fh) => {
                if let Ok(Some(rendered)) = crate::manager::VFS.render_fd_handle_path(&fh) {
                    AdmittedString::try_from_str(HeapClass::Procfs, &rendered)
                        .map_err(|_| FsError::NoMem)?
                } else {
                    AdmittedString::try_from_str(HeapClass::Procfs, "FileHandle")
                        .map_err(|_| FsError::NoMem)?
                }
            }
            FdTarget::Fallback(name) => {
                AdmittedString::try_from_str(HeapClass::Procfs, name).map_err(|_| FsError::NoMem)?
            }
            FdTarget::Missing => return Err(FsError::NotFound),
        };
        read_from_content(&target, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

const CAP_SYS_TIME_BIT: u64 = 1u64 << 25;

fn can_write_timens_offsets(time_ns: &Arc<kernel_core::TimeNamespace>) -> Result<(), FsError> {
    let caller_pid = process::current_pid().ok_or(FsError::PermDenied)?;
    let caller_arc = {
        let table = PROCESS_TABLE.read();
        table
            .get(caller_pid)
            .and_then(|slot| slot.as_ref())
            .cloned()
            .ok_or(FsError::PermDenied)?
    };
    let (caller_user_ns, caller_has_time_cap) = {
        let caller = caller_arc.lock();
        let creds = caller.try_credentials_read().ok_or(FsError::Again)?;
        let user_ns = Arc::clone(&caller.user_ns);
        let has_cap = (creds.cap_effective & CAP_SYS_TIME_BIT) != 0;
        (user_ns, has_cap)
    };
    if caller_has_time_cap && is_same_or_ancestor_user_ns(&caller_user_ns, time_ns.owner_user_ns())
    {
        return Ok(());
    }
    Err(FsError::PermDenied)
}

// ============================================================================
// /proc/[pid]/timens_offsets
// ============================================================================

struct ProcPidTimensOffsetsInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidTimensOffsetsInode {
    fn ino(&self) -> u64 {
        ProcIno::TimensOffsets.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let time_ns = {
            let p = process.lock();
            Arc::clone(&p.time_ns_for_children)
        };
        let rendered = time_ns.format_offsets().map_err(|_| FsError::NoMem)?;
        read_from_content(&rendered, offset, buf)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if data.is_empty() || data.len() > 4096 {
            return Err(FsError::Invalid);
        }
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let time_ns = {
            let p = process.lock();
            Arc::clone(&p.time_ns_for_children)
        };
        can_write_timens_offsets(&time_ns)?;
        let host_mono_ns = time::monotonic_ns();
        time_ns
            .parse_and_set_offsets(data, host_mono_ns, host_mono_ns)
            .map_err(|err| match err {
                kernel_core::SyscallError::EACCES | kernel_core::SyscallError::EPERM => {
                    FsError::PermDenied
                }
                kernel_core::SyscallError::ERANGE => FsError::Range,
                kernel_core::SyscallError::ENOMEM => FsError::NoMem,
                _ => FsError::Invalid,
            })?;
        Ok(data.len())
    }

    fn truncate(&self, size: u64) -> Result<(), FsError> {
        if size != 0 {
            return Err(FsError::Invalid);
        }
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let time_ns = {
            let p = process.lock();
            Arc::clone(&p.time_ns_for_children)
        };
        can_write_timens_offsets(&time_ns)?;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/fdinfo/ Directory and Entries
// ============================================================================

struct ProcPidFdInfoDirInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl ProcPidFdInfoDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        let fd: u32 = name.parse().map_err(|_| FsError::NotFound)?;
        let exists = authorize_proc_ptrace_read(&self.identity, |target| {
            let files = target.files.lock();
            files.fd_table.contains_key(&(fd as i32))
        })?;
        if !exists {
            return Err(FsError::NotFound);
        }
        Ok(try_new_procfs_arc(|charge| ProcPidFdInfoEntryInode {
            fs_id: self.fs_id,
            identity: self.identity.clone(),
            fd,
            _heap_charge: Some(charge),
        })?)
    }
}

impl Inode for ProcPidFdInfoDirInode {
    fn ino(&self) -> u64 {
        ProcIno::FdInfoDir.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid, unmapped) = get_process_owner_info(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::directory(proc_pid_self_mode(
                0o500,
                &self.identity,
                &process,
                unmapped,
            )),
            nlink: 2,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let Ok(min_fd) = i32::try_from(offset) else {
            return Ok(None);
        };
        let next_fd = authorize_proc_ptrace_read(&self.identity, |target| {
            next_process_fd_from_locked(target, min_fd)
        })?;
        if let Some(fd) = next_fd {
            return Ok(Some((
                (fd as usize).saturating_add(1),
                DirEntry {
                    name: crate::types::try_dirent_name_from_u64(fd as u64)?,
                    ino: ProcIno::FdInfo.indexed(self.identity.display_pid, fd),
                    file_type: FileType::Regular,
                },
            )));
        }
        Ok(None)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcPidFdInfoEntryInode {
    fs_id: u64,
    identity: ProcIdentity,
    fd: u32,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidFdInfoEntryInode {
    fn ino(&self) -> u64 {
        ProcIno::FdInfo.indexed(self.identity.display_pid, self.fd)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let (exists, ns_creds, target_tgid, user_ns) =
            authorize_proc_ptrace_read(&self.identity, |target| {
                let exists = target.files.lock().fd_table.contains_key(&(self.fd as i32));
                let ns_creds = target.try_credentials_read().map(|c| (c.uid, c.gid));
                (exists, ns_creds, target.tgid, target.user_ns.clone())
            })?;
        if !exists {
            return Err(FsError::NotFound);
        }
        let (ns_uid, ns_gid) = ns_creds.ok_or(FsError::Busy)?;
        let (uid, gid, unmapped) = if user_ns.is_root() {
            (ns_uid, ns_gid, false)
        } else {
            let mapped_uid = user_ns.map_uid_from_ns(ns_uid);
            let mapped_gid = user_ns.map_gid_from_ns(ns_gid);
            (
                mapped_uid.unwrap_or(65534),
                mapped_gid.unwrap_or(65534),
                mapped_uid.is_none(),
            )
        };
        let same_group = current_in_thread_group(self.identity.pid, target_tgid);
        let perm = if unmapped && same_group {
            0o400 | ((0o400 >> 6) & 0o7)
        } else {
            0o400
        };
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(perm),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        } else {
            authorize_proc_ptrace_read(&self.identity, |_| ())?;
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = generate_fdinfo(&self.identity, self.fd)?;
        read_from_content(&content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/smaps
// ============================================================================

struct ProcPidSmapsInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidSmapsInode {
    fn ino(&self) -> u64 {
        ProcIno::Smaps.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid, unmapped) = get_process_owner_info(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(proc_pid_self_mode(
                0o400,
                &self.identity,
                &process,
                unmapped,
            )),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, true));
        }
        authorize_proc_ptrace_read(&self.identity, |_| ())?;
        let opened: Arc<dyn Inode> = try_new_procfs_arc(|charge| ProcPidMapsOpenInode {
            fs_id: self.fs_id,
            identity: self.identity.clone(),
            kind: MapsStreamKind::Smaps,
            cursor: spin::Mutex::new(MapsCursorState::new()),
            #[cfg(test)]
            formatted_vmas: core::sync::atomic::AtomicUsize::new(0),
            _heap_charge: Some(charge),
        })?;
        Ok(prepared.finalize(opened, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = generate_smaps(&self.identity)?;
        read_from_content(&content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/mountinfo
// ============================================================================

struct ProcPidMountinfoInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidMountinfoInode {
    fn ino(&self) -> u64 {
        ProcIno::Mountinfo.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (mount_ns, fs_root) = {
            let p = process.lock();
            let state = p.fs.state();
            (Arc::clone(&p.mount_ns), state.root)
        };
        let content = crate::manager::VFS.render_mountinfo_for_process(&mount_ns, &fs_root)?;
        read_from_content(&content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/cgroup
// ============================================================================

struct ProcPidCgroupInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidCgroupInode {
    fn ino(&self) -> u64 {
        ProcIno::Cgroup.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let content = generate_cgroup(&process)?;
        read_from_content(&content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/limits
// ============================================================================

struct ProcPidLimitsInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidLimitsInode {
    fn ino(&self) -> u64 {
        ProcIno::Limits.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::PermDenied);
        }
        if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let content = generate_limits(&process)?;
        read_from_content(&content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[derive(Clone, Copy)]
enum ProcPidExtraKind {
    Syscall,
    Wchan,
    Io,
    Statm,
    SmapsRollup,
    Stack,
    Sched,
    Autogroup,
    Loginuid,
    Sessionid,
}

impl ProcPidExtraKind {
    const fn ino_kind(self) -> ProcIno {
        match self {
            Self::Syscall => ProcIno::Syscall,
            Self::Wchan => ProcIno::Wchan,
            Self::Io => ProcIno::Io,
            Self::Statm => ProcIno::Statm,
            Self::SmapsRollup => ProcIno::SmapsRollup,
            Self::Stack => ProcIno::Stack,
            Self::Sched => ProcIno::Sched,
            Self::Autogroup => ProcIno::Autogroup,
            Self::Loginuid => ProcIno::Loginuid,
            Self::Sessionid => ProcIno::Sessionid,
        }
    }

    const fn mode_perm(self) -> u16 {
        match self {
            Self::Syscall | Self::Io | Self::Stack => 0o400,
            Self::Wchan
            | Self::Statm
            | Self::SmapsRollup
            | Self::Sched
            | Self::Autogroup
            | Self::Loginuid
            | Self::Sessionid => 0o444,
        }
    }
}

/// Read-only Linux `/proc/[pid]/{syscall,wchan,io,statm,smaps_rollup,stack,sched,autogroup,loginuid,sessionid}` (#470).
struct ProcPidExtraInode {
    fs_id: u64,
    identity: ProcIdentity,
    kind: ProcPidExtraKind,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidExtraInode {
    fn ino(&self) -> u64 {
        self.kind.ino_kind().for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid, unmapped) = get_process_owner_info(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(proc_pid_self_mode(
                self.kind.mode_perm(),
                &self.identity,
                &process,
                unmapped,
            )),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::PermDenied);
        }
        if matches!(self.kind, ProcPidExtraKind::SmapsRollup) {
            authorize_proc_ptrace_read(&self.identity, |_| ())?;
        } else if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let mut out = AdmittedString::new(HeapClass::Procfs);
        match self.kind {
            ProcPidExtraKind::Syscall => {
                let is_running = authorize_proc_ptrace_read(&self.identity, |p| {
                    matches!(p.state, ProcessState::Running | ProcessState::Ready)
                        && !p.is_sleep_armed()
                })?;
                if is_running {
                    out.try_push_str("running\n").map_err(|_| FsError::NoMem)?;
                } else {
                    out.try_push_str("0 0x0 0x0 0x0 0x0 0x0 0x0 0x0 0x0\n")
                        .map_err(|_| FsError::NoMem)?;
                }
            }
            ProcPidExtraKind::Wchan => {
                let _bound = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
                out.try_push_str("0").map_err(|_| FsError::NoMem)?;
            }
            ProcPidExtraKind::Io => {
                authorize_proc_ptrace_read(&self.identity, |_| ())?;
                out.try_push_str(
                    "rchar: 0\nwchar: 0\nsyscr: 0\nsyscw: 0\nread_bytes: 0\nwrite_bytes: 0\ncancelled_write_bytes: 0\n",
                )
                .map_err(|_| FsError::NoMem)?;
            }
            ProcPidExtraKind::Statm => {
                let bound = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
                let mem = {
                    let p = bound.lock();
                    task_memory(&p)
                };
                let (size_pg, rss_pg, shared_pg, text_pg, data_pg) = match mem {
                    Some(m) => (
                        m.vsize_bytes / 4096,
                        m.vm_rss_kb / 4,
                        m.rss_file_kb.saturating_add(m.rss_shmem_kb) / 4,
                        m.vm_exe_kb / 4,
                        m.vm_data_kb.saturating_add(m.vm_stk_kb) / 4,
                    ),
                    None => (0, 0, 0, 0, 0),
                };
                write!(
                    &mut out,
                    "{size_pg} {rss_pg} {shared_pg} {text_pg} 0 {data_pg} 0\n"
                )
                .map_err(|_| FsError::NoMem)?;
            }
            ProcPidExtraKind::SmapsRollup => {
                let (mem, first_start, last_end) =
                    authorize_proc_ptrace_read(&self.identity, |p| {
                        let m = task_memory(p);
                        let (lo, hi) = if let Some(ref mem) = m {
                            let lo = if mem.startcode != 0 {
                                mem.startcode
                            } else {
                                0x1000
                            };
                            let hi = if mem.startstack != 0 {
                                mem.startstack
                            } else {
                                lo.saturating_add(mem.vsize_bytes)
                            };
                            (lo, hi.max(lo))
                        } else {
                            (0, 0)
                        };
                        (m, lo, hi)
                    })?;
                if let Some(m) = mem {
                    let rss = m.vm_rss_kb;
                    let anon = m.rss_anon_kb;
                    let file = m.rss_file_kb;
                    let shmem = m.rss_shmem_kb;
                    let pss_dirty = anon.saturating_add(shmem);
                    write!(
                        &mut out,
                        "{first_start:08x}-{last_end:08x} ---p 00000000 00:00 0                          [rollup]\n\
                         Rss:{rss:20} kB\n\
                         Pss:{rss:20} kB\n\
                         Pss_Dirty:{pss_dirty:14} kB\n\
                         Pss_Anon:{anon:15} kB\n\
                         Pss_File:{file:15} kB\n\
                         Pss_Shmem:{shmem:14} kB\n\
                         Shared_Clean:{file:11} kB\n\
                         Shared_Dirty:{shmem:11} kB\n\
                         Private_Clean:         0 kB\n\
                         Private_Dirty:{anon:10} kB\n\
                         Referenced:{rss:13} kB\n\
                         Anonymous:{anon:14} kB\n\
                         Swap:                  0 kB\n"
                    )
                    .map_err(|_| FsError::NoMem)?;
                }
            }
            ProcPidExtraKind::Stack => {
                authorize_proc_ptrace_read(&self.identity, |_| ())?;
                out.try_push_str("[<0>] 0x0\n")
                    .map_err(|_| FsError::NoMem)?;
            }
            ProcPidExtraKind::Sched => {
                let bound = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
                let (name, cpu_ms) = {
                    let p = bound.lock();
                    let name = process::ProcessNameSnapshot::from_parts(&p.name, "");
                    let (u, s) = add_task_cpu_ms((0, 0), &p);
                    (name, u.saturating_add(s))
                };
                let threads = task_group_fields(&self.identity, &bound)?.threads;
                write!(
                    &mut out,
                    "{} ({}, #threads: {})\n\
                     -------------------------------------------------------------------\n\
                     se.sum_exec_runtime                          : {:20}.000000\n\
                     nr_switches                                  : {:20}\n\
                     nr_voluntary_switches                        : {:20}\n\
                     nr_involuntary_switches                      : {:20}\n",
                    name.as_str(),
                    self.identity.display_pid,
                    threads,
                    cpu_ms,
                    0u64,
                    0u64,
                    0u64,
                )
                .map_err(|_| FsError::NoMem)?;
            }
            ProcPidExtraKind::Autogroup => {
                let bound = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
                let nice = bound.lock().nice;
                write!(&mut out, "/autogroup-0 nice {nice}\n").map_err(|_| FsError::NoMem)?;
            }
            ProcPidExtraKind::Loginuid | ProcPidExtraKind::Sessionid => {
                let _bound = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
                out.try_push_str("4294967295").map_err(|_| FsError::NoMem)?;
            }
        }
        read_from_content(&out, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn task_dir_ino(group_display: u32) -> u64 {
    ProcIno::TaskDir.for_pid(group_display)
}

fn task_tid_dir_ino(group_display: u32, tid_display: u32) -> u64 {
    ProcIno::TaskTidDir.indexed(group_display, tid_display)
}

/// /proc/[pid]/task: one directory per live member of pid's thread group.
struct ProcPidTaskDirInode {
    fs_id: u64,
    /// The task named by [pid]; any member names the same group.
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl ProcPidTaskDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        let group = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let ns_tid: u32 = name.parse().map_err(|_| FsError::NotFound)?;
        // The binding re-checks DAC and the viewer namespace for the member
        // itself, exactly as a /proc/[tid] lookup does.
        let pinned_ns = if self.identity.pinned_mount_ns {
            self.identity.viewer_ns.clone()
        } else {
            None
        };
        let task = bind_named_proc_identity_in(ns_tid, pinned_ns)?;
        let bound = validate_proc_identity_binding(&task).ok_or(FsError::NotFound)?;
        // Membership is the identity of the shared group object; a tgid
        // number alone could name a recycled group.
        if !same_thread_group(&group, &bound) {
            return Err(FsError::NotFound);
        }
        drop(bound);
        drop(group);
        Ok(try_new_procfs_arc(|charge| ProcTaskTidDirInode {
            fs_id: self.fs_id,
            group: self.identity.clone(),
            task,
            _heap_charge: Some(charge),
        })?)
    }
}

impl Inode for ProcPidTaskDirInode {
    fn ino(&self) -> u64 {
        task_dir_ino(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        let facts = scan_thread_group(&process, self.identity.viewer_ns.as_ref(), None)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::directory(0o555),
            nlink: 2u32.saturating_add(u32::try_from(facts.visible_in_ns).unwrap_or(u32::MAX)),
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        // Directories can only be opened for read-only operations (getdents64)
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        // Cookie 0 emits the thread-group leader first (if visible) and advances
        // to cookie 1; cookies >= 1 resume scanning non-leader group members at
        // global TID `offset`, so a full `/proc/<pid>/task` listing is a single
        // linear pass with zero snapshot allocation and no skipped TIDs on exit.
        let next = next_thread_group_member(&process, self.identity.viewer_ns.as_ref(), offset);
        drop(process);
        let Some((next_offset, display_tid)) = next else {
            return Ok(None);
        };
        Ok(Some((
            next_offset,
            DirEntry {
                name: crate::types::try_dirent_name_from_u64(display_tid as u64)?,
                ino: task_tid_dir_ino(self.identity.display_pid, display_tid),
                file_type: FileType::Directory,
            },
        )))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// /proc/[pid]/task/[tid]: the per-pid files, describing thread [tid].
struct ProcTaskTidDirInode {
    fs_id: u64,
    /// The directory this one was found in (its `..`).
    group: ProcIdentity,
    /// The member this directory describes.
    task: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

/// Look up one per-task file of `task` through the per-pid implementation;
/// a task directory has no nested `task` directory.
fn task_entry_lookup(
    fs_id: u64,
    task: &ProcIdentity,
    name: &str,
) -> Result<Arc<dyn Inode>, FsError> {
    if name == "task" {
        return Err(FsError::NotFound);
    }
    let alias_dir = ProcPidDirInode {
        fs_id,
        identity: task.clone(),
        _heap_charge: None,
    };
    alias_dir.lookup_child(name, ProcStatScope::Task)
}

impl Inode for ProcTaskTidDirInode {
    fn ino(&self) -> u64 {
        task_tid_dir_ino(self.group.display_pid, self.task.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.task.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        // As /proc/[pid]: traversal to uid_map/gid_map stats this directory
        // under the narrowly-scoped map validator.
        let process = validate_proc_identity_for_id_map(&self.task).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        // Directories can only be opened for read-only operations (getdents64)
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if validate_proc_identity_for_id_map(&self.task).is_none() {
            return Err(FsError::PermDenied);
        }
        task_dir_readdir(self.task.display_pid, offset)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/swaps
// ============================================================================

struct ProcSwapsInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcSwapsInode {
    fn ino(&self) -> u64 {
        20
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 20,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = kernel_core::swap::format_proc_swaps().map_err(|_| FsError::NoMem)?;
        read_from_content(&content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/filesystems, /proc/cgroups, /proc/stat, /proc/loadavg
// ============================================================================

struct ProcFilesystemsInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcFilesystemsInode {
    fn ino(&self) -> u64 {
        21
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 21,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        const CONTENT: &str = "\
nodev\tramfs\n\
nodev\ttmpfs\n\
nodev\tproc\n\
nodev\tsysfs\n\
nodev\tdevfs\n\
nodev\tdevtmpfs\n\
nodev\tdevpts\n\
nodev\tmqueue\n\
nodev\tcgroup2\n\
nodev\toverlay\n\
nodev\ttracefs\n\
nodev\tbpf\n\
nodev\thugetlbfs\n\
nodev\tfuse\n\
\text2\n\
\text3\n\
\text4\n\
\tvfat\n\
\tsquashfs\n\
\tiso9660\n";
        read_from_content(CONTENT, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcCgroupsInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcCgroupsInode {
    fn ino(&self) -> u64 {
        22
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 22,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        const CONTENT: &str = "\
#subsys_name\thierarchy\tnum_cgroups\tenabled\n\
cpu\t0\t1\t1\n\
memory\t0\t1\t1\n\
pids\t0\t1\t1\n\
io\t0\t1\t1\n";
        read_from_content(CONTENT, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcStatInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcStatInode {
    fn ino(&self) -> u64 {
        23
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 23,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        const MS_PER_USER_TICK: u64 = 10;
        let online_mask = {
            let mask = process::sched_online_cpu_mask();
            if mask == 0 {
                1u64
            } else {
                mask
            }
        };

        let mut total = process::CpuTimeStats::default();
        let mut m = online_mask;
        while m != 0 {
            let cpu = m.trailing_zeros() as usize;
            m &= m - 1;
            let st = process::cpu_time_stats(cpu);
            total.user_ticks = total.user_ticks.saturating_add(st.user_ticks);
            total.nice_ticks = total.nice_ticks.saturating_add(st.nice_ticks);
            total.system_ticks = total.system_ticks.saturating_add(st.system_ticks);
            total.idle_ticks = total.idle_ticks.saturating_add(st.idle_ticks);
            total.iowait_ticks = total.iowait_ticks.saturating_add(st.iowait_ticks);
            total.irq_ticks = total.irq_ticks.saturating_add(st.irq_ticks);
            total.softirq_ticks = total.softirq_ticks.saturating_add(st.softirq_ticks);
        }

        let mut out = AdmittedString::new(HeapClass::Procfs);
        write!(
            &mut out,
            "cpu  {} {} {} {} {} {} {} 0 0 0\n",
            total.user_ticks / MS_PER_USER_TICK,
            total.nice_ticks / MS_PER_USER_TICK,
            total.system_ticks / MS_PER_USER_TICK,
            total.idle_ticks / MS_PER_USER_TICK,
            total.iowait_ticks / MS_PER_USER_TICK,
            total.irq_ticks / MS_PER_USER_TICK,
            total.softirq_ticks / MS_PER_USER_TICK,
        )
        .map_err(|_| FsError::NoMem)?;

        let mut m = online_mask;
        while m != 0 {
            let cpu = m.trailing_zeros() as usize;
            m &= m - 1;
            let st = process::cpu_time_stats(cpu);
            write!(
                &mut out,
                "cpu{} {} {} {} {} {} {} {} 0 0 0\n",
                cpu,
                st.user_ticks / MS_PER_USER_TICK,
                st.nice_ticks / MS_PER_USER_TICK,
                st.system_ticks / MS_PER_USER_TICK,
                st.idle_ticks / MS_PER_USER_TICK,
                st.iowait_ticks / MS_PER_USER_TICK,
                st.irq_ticks / MS_PER_USER_TICK,
                st.softirq_ticks / MS_PER_USER_TICK,
            )
            .map_err(|_| FsError::NoMem)?;
        }

        let mut procs_running: u64 = 0;
        let mut procs_blocked: u64 = 0;
        {
            let table = PROCESS_TABLE.read();
            for slot in table.iter() {
                let Some(proc_arc) = slot.as_ref() else {
                    continue;
                };
                if let Some(p) = proc_arc.try_lock() {
                    if matches!(p.state, ProcessState::Zombie | ProcessState::Terminated) {
                        continue;
                    }
                    if p.is_sleep_uninterruptible() {
                        procs_blocked = procs_blocked.saturating_add(1);
                    } else if matches!(p.state, ProcessState::Ready | ProcessState::Running)
                        && !p.is_sched_stopped()
                        && !p.is_sleep_armed()
                    {
                        procs_running = procs_running.saturating_add(1);
                    }
                }
            }
        }

        let intr = process::total_interrupts();
        let ctxt = process::total_context_switches();
        let btime = time::boot_time_secs();
        let processes = process::total_processes_created().max(1);
        write!(
            &mut out,
            "intr {}\nctxt {}\nbtime {}\nprocesses {}\nprocs_running {}\nprocs_blocked {}\n",
            intr,
            ctxt,
            btime,
            processes,
            procs_running.max(1),
            procs_blocked,
        )
        .map_err(|_| FsError::NoMem)?;
        read_from_content(out.as_str(), offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcLoadavgInode {
    fs_id: u64,
    pid_ns: Option<kernel_core::PidNamespaceArc>,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcLoadavgInode {
    fn ino(&self) -> u64 {
        24
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 24,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let global_pid = get_current_pid();
        let viewer_ns = self.pid_ns.clone().or_else(current_viewer_namespace);
        let pid = match viewer_ns.as_ref() {
            Some(ns) => ns
                .lookup_ns_pid(global_pid as usize)
                .and_then(|local| u32::try_from(local).ok())
                .unwrap_or(0),
            None => global_pid,
        };
        let mut out = AdmittedString::new(HeapClass::Procfs);
        write!(&mut out, "0.00 0.00 0.00 1/1 {}\n", pid).map_err(|_| FsError::NoMem)?;
        read_from_content(out.as_str(), offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/[pid]/comm, /proc/[pid]/setgroups, /proc/[pid]/oom_score_adj
// ============================================================================

struct ProcPidCommInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidCommInode {
    proc_control_open_truncate!();

    fn ino(&self) -> u64 {
        ProcIno::Comm.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let mut out = AdmittedString::new(HeapClass::Procfs);
        {
            let proc = process.lock();
            out.try_push_str(proc.name.as_str())
                .map_err(|_| FsError::NoMem)?;
        }
        out.try_push_str("\n").map_err(|_| FsError::NoMem)?;
        read_from_content(out.as_str(), offset, buf)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let caller = get_current_pid();
        if caller != self.identity.pid
            && !kernel_core::process::current_has_root_cap(kernel_core::process::CAP_SYS_PTRACE)
        {
            return Err(FsError::PermDenied);
        }
        let trimmed = match data.iter().position(|&b| b == b'\n' || b == 0) {
            Some(pos) => &data[..pos],
            None => data,
        };
        let full_text = core::str::from_utf8(trimmed).map_err(|_| FsError::Invalid)?;
        let mut cap = full_text.len().min(15);
        while cap > 0 && !full_text.is_char_boundary(cap) {
            cap -= 1;
        }
        let text = &full_text[..cap];
        let mut s = alloc::string::String::new();
        s.try_reserve(text.len()).map_err(|_| FsError::NoMem)?;
        s.push_str(text);
        let mut proc = process.lock();
        proc.name = s;
        proc.bump_task_slow_event_seq();
        Ok(data.len())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcPidSetgroupsInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidSetgroupsInode {
    proc_control_open_truncate!();

    fn ino(&self) -> u64 {
        ProcIno::Setgroups.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process =
            validate_proc_identity_for_id_map(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        let creator_write = id_map_parent_still_authorized(&self.identity, &process);
        let self_write = is_same_thread_group(self.identity.pid, &process);
        let mode = if creator_write
            || self_write
            || kernel_core::process::current_has_root_cap(kernel_core::process::CAP_SETGID)
            || caller_has_id_map_cap_for_target(&process, kernel_core::process::CAP_SETGID)
        {
            0o666
        } else {
            0o644
        };
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(mode),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if validate_proc_identity_for_id_map(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let process =
            validate_proc_identity_for_id_map(&self.identity).ok_or(FsError::PermDenied)?;
        let denied = process.lock().user_ns.is_setgroups_denied();
        let content = if denied { "deny\n" } else { "allow\n" };
        read_from_content(content, offset, buf)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if offset != 0 {
            return Err(FsError::Invalid);
        }
        let process =
            validate_proc_identity_for_id_map(&self.identity).ok_or(FsError::PermDenied)?;
        let authorized = is_same_thread_group(self.identity.pid, &process)
            || id_map_parent_still_authorized(&self.identity, &process)
            || kernel_core::process::current_has_root_cap(kernel_core::process::CAP_SETGID)
            || caller_has_id_map_cap_for_target(&process, kernel_core::process::CAP_SETGID);
        if !authorized {
            return Err(FsError::PermDenied);
        }
        let text = core::str::from_utf8(data)
            .map_err(|_| FsError::Invalid)?
            .trim();
        let target_user_ns = process.lock().user_ns.clone();
        match text {
            "deny" => {
                // Linux user_namespaces(7) / kc-process-8: atomically reject
                // root user_ns and concurrent post-gid_map writes directly on
                // the identity-validated `target_user_ns` without raw-PID re-lookup.
                kernel_core::process::set_user_ns_setgroups_denied(&target_user_ns)
                    .map_err(|_| FsError::PermDenied)?;
                Ok(data.len())
            }
            "allow" => {
                if target_user_ns.is_setgroups_denied() {
                    // Sticky once denied, matching Linux user_namespaces(7).
                    return Err(FsError::PermDenied);
                }
                Ok(data.len())
            }
            _ => Err(FsError::Invalid),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcPidOomScoreAdjInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidOomScoreAdjInode {
    proc_control_open_truncate!();

    fn ino(&self) -> u64 {
        ProcIno::OomScoreAdj.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let adj = process.lock().oom_score_adj;
        let mut out = AdmittedString::new(HeapClass::Procfs);
        write!(&mut out, "{}\n", adj).map_err(|_| FsError::NoMem)?;
        read_from_content(out.as_str(), offset, buf)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let is_self_group = is_same_thread_group(self.identity.pid, &process);
        let is_priv = kernel_core::process::current_has_root_cap_or_admin(
            kernel_core::process::CAP_SYS_RESOURCE,
        );
        let (target_uid, _, target_unmapped) = get_process_owner_info(&process)?;
        let same_owner = !target_unmapped && kernel_core::current_host_euid() == Some(target_uid);
        if !is_self_group && !is_priv && !same_owner {
            return Err(FsError::PermDenied);
        }
        let text = core::str::from_utf8(data)
            .map_err(|_| FsError::Invalid)?
            .trim();
        let val: i32 = text.parse().map_err(|_| FsError::Invalid)?;
        if !(-1000..=1000).contains(&val) {
            return Err(FsError::Invalid);
        }
        let mut proc = process.lock();
        if val < proc.oom_score_adj && !is_priv {
            return Err(FsError::PermDenied);
        }
        proc.oom_score_adj = val;
        Ok(data.len())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// Static /proc helpers, /proc/sys/*, /proc/net/*, /proc/[pid]/{cwd,root,environ,attr}
// ============================================================================

const DEFAULT_BOOT_CMDLINE: &str = "console=ttyS0 root=/dev/vda rw\n";

/// Stored kernel boot command line exported via `/proc/cmdline`.
/// Fixed inline buffer avoids heap allocation and allows early-boot publication.
static BOOT_CMDLINE_STORAGE: spin::RwLock<([u8; 257], usize)> = spin::RwLock::new(([0u8; 257], 0));

/// Publish the active UEFI/bootloader command line so `/proc/cmdline` exposes
/// the real boot parameters instead of a hardcoded fallback string.
pub fn set_boot_cmdline(cmdline: &str) {
    let trimmed = cmdline.trim_matches(|c: char| c == '\0' || c == '\r' || c == '\n' || c == ' ');
    let mut guard = BOOT_CMDLINE_STORAGE.write();
    if trimmed.is_empty() {
        guard.1 = 0;
        return;
    }
    let bytes = trimmed.as_bytes();
    let copy_len = bytes.len().min(256);
    guard.0[..copy_len].copy_from_slice(&bytes[..copy_len]);
    guard.0[copy_len] = b'\n';
    guard.1 = copy_len + 1;
}

struct ProcCmdlineInode {
    fs_id: u64,
    ino: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcCmdlineInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let guard = BOOT_CMDLINE_STORAGE.read();
        let content = if guard.1 == 0 {
            DEFAULT_BOOT_CMDLINE
        } else {
            core::str::from_utf8(&guard.0[..guard.1]).unwrap_or(DEFAULT_BOOT_CMDLINE)
        };
        read_from_content(content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcStaticTextInode {
    fs_id: u64,
    ino: u64,
    content: &'static str,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcStaticTextInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        read_from_content(self.content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[derive(Clone, Copy)]
enum ProcUtsSysctlKind {
    Ostype,
    Osrelease,
    Hostname,
    Domainname,
    LinuxCompat,
}

struct ProcUtsSysctlInode {
    fs_id: u64,
    kind: ProcUtsSysctlKind,
    _heap_charge: Option<HeapCharge>,
}

fn uts_field_to_str(field: &[u8; 65]) -> &str {
    let len = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    core::str::from_utf8(&field[..len]).unwrap_or("")
}

fn str_to_uts_field(s: &str) -> Result<[u8; 65], FsError> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 || bytes.contains(&0) {
        return Err(FsError::Invalid);
    }
    let mut out = [0u8; 65];
    out[..bytes.len()].copy_from_slice(bytes);
    Ok(out)
}

impl Inode for ProcUtsSysctlInode {
    proc_control_open_truncate!();

    fn ino(&self) -> u64 {
        match self.kind {
            ProcUtsSysctlKind::Ostype => 33,
            ProcUtsSysctlKind::Osrelease => 34,
            ProcUtsSysctlKind::Hostname => 35,
            ProcUtsSysctlKind::Domainname => 36,
            ProcUtsSysctlKind::LinuxCompat => 37,
        }
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let uts_ns = kernel_core::current_uts_ns()
            .unwrap_or_else(kernel_core::uts_namespace::root_uts_namespace);
        let strings = uts_ns.read_strings();
        let mut out = AdmittedString::new(HeapClass::Procfs);
        match self.kind {
            ProcUtsSysctlKind::Ostype => {
                out.try_push_str(uts_field_to_str(&strings.sysname))
                    .map_err(|_| FsError::NoMem)?;
            }
            ProcUtsSysctlKind::Osrelease => {
                out.try_push_str(uts_field_to_str(&strings.release))
                    .map_err(|_| FsError::NoMem)?;
            }
            ProcUtsSysctlKind::Hostname => {
                out.try_push_str(uts_field_to_str(&strings.nodename))
                    .map_err(|_| FsError::NoMem)?;
            }
            ProcUtsSysctlKind::Domainname => {
                out.try_push_str(uts_field_to_str(&strings.domainname))
                    .map_err(|_| FsError::NoMem)?;
            }
            ProcUtsSysctlKind::LinuxCompat => {
                out.try_push_str(if uts_ns.is_linux_compat() { "1" } else { "0" })
                    .map_err(|_| FsError::NoMem)?;
            }
        }
        out.try_push_str("\n").map_err(|_| FsError::NoMem)?;
        read_from_content(out.as_str(), offset, buf)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let is_priv = kernel_core::process::current_has_root_cap_or_admin(
            kernel_core::process::CAP_SYS_ADMIN,
        );
        if !is_priv {
            return Err(FsError::PermDenied);
        }
        let text = core::str::from_utf8(data)
            .map_err(|_| FsError::Invalid)?
            .trim();
        let uts_ns = kernel_core::current_uts_ns()
            .unwrap_or_else(kernel_core::uts_namespace::root_uts_namespace);
        match self.kind {
            ProcUtsSysctlKind::Ostype => uts_ns.set_sysname(str_to_uts_field(text)?),
            ProcUtsSysctlKind::Osrelease => uts_ns.set_release(str_to_uts_field(text)?),
            ProcUtsSysctlKind::Hostname => uts_ns.set_nodename(str_to_uts_field(text)?),
            ProcUtsSysctlKind::Domainname => uts_ns.set_domainname(str_to_uts_field(text)?),
            ProcUtsSysctlKind::LinuxCompat => match text {
                "0" => uts_ns.set_linux_compat(false),
                "1" => uts_ns.set_linux_compat(true),
                _ => return Err(FsError::Invalid),
            },
        }
        Ok(data.len())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Format 16 bytes into a standard RFC 4122 UUID v4 string (`36` chars + `\n`).
fn format_uuid_v4(mut raw: [u8; 16]) -> Result<AdmittedString, FsError> {
    raw[6] = (raw[6] & 0x0f) | 0x40;
    raw[8] = (raw[8] & 0x3f) | 0x80;
    let mut out = AdmittedString::new(HeapClass::Procfs);
    write!(
        &mut out,
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}\n",
        raw[0], raw[1], raw[2], raw[3],
        raw[4], raw[5], raw[6], raw[7],
        raw[8], raw[9], raw[10], raw[11],
        raw[12], raw[13], raw[14], raw[15],
    )
    .map_err(|_| FsError::NoMem)?;
    Ok(out)
}

fn fill_uuid_entropy(out: &mut [u8; 16]) {
    if security::rng::fill_random(out).is_err() {
        static FALLBACK_SEQ: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);
        let seq = FALLBACK_SEQ
            .fetch_update(
                core::sync::atomic::Ordering::Relaxed,
                core::sync::atomic::Ordering::Relaxed,
                |v| Some(v.wrapping_add(1)),
            )
            .unwrap_or(1);
        let t = time::get_ticks();
        out[..8].copy_from_slice(&t.to_le_bytes());
        out[8..].copy_from_slice(&seq.to_le_bytes());
    }
}

static BOOT_UUID_BYTES: spin::Once<[u8; 16]> = spin::Once::new();

struct ProcSysKernelRandomDirInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl ProcSysKernelRandomDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        match name {
            "boot_id" => Ok(try_new_procfs_arc(|charge| ProcRandomUuidInode {
                fs_id: self.fs_id,
                boot_id: true,
                _heap_charge: Some(charge),
            })?),
            "uuid" => Ok(try_new_procfs_arc(|charge| ProcRandomUuidInode {
                fs_id: self.fs_id,
                boot_id: false,
                _heap_charge: Some(charge),
            })?),
            "entropy_avail" => Ok(try_new_procfs_arc(|charge| ProcStaticTextInode {
                fs_id: self.fs_id,
                ino: PROC_SYS_KERNEL_RANDOM_ENTROPY_AVAIL_INO,
                content: "256\n",
                _heap_charge: Some(charge),
            })?),
            _ => Err(FsError::NotFound),
        }
    }
}

impl Inode for ProcSysKernelRandomDirInode {
    fn ino(&self) -> u64 {
        42
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 42,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        match offset {
            0 => Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name("boot_id")?,
                    ino: 43,
                    file_type: FileType::Regular,
                },
            ))),
            1 => Ok(Some((
                2,
                DirEntry {
                    name: crate::types::try_dirent_name("uuid")?,
                    ino: 44,
                    file_type: FileType::Regular,
                },
            ))),
            2 => Ok(Some((
                3,
                DirEntry {
                    name: crate::types::try_dirent_name("entropy_avail")?,
                    ino: PROC_SYS_KERNEL_RANDOM_ENTROPY_AVAIL_INO,
                    file_type: FileType::Regular,
                },
            ))),
            _ => Ok(None),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcRandomUuidInode {
    fs_id: u64,
    boot_id: bool,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcRandomUuidInode {
    fn ino(&self) -> u64 {
        if self.boot_id {
            43
        } else {
            44
        }
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let raw = if self.boot_id {
            *BOOT_UUID_BYTES.call_once(|| {
                let mut b = [0u8; 16];
                fill_uuid_entropy(&mut b);
                b
            })
        } else {
            let mut b = [0u8; 16];
            fill_uuid_entropy(&mut b);
            b
        };
        let rendered = format_uuid_v4(raw)?;
        read_from_content(rendered.as_str(), offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[derive(Clone, Copy)]
enum InotifySysctlKind {
    MaxUserWatches,
    MaxUserInstances,
    MaxQueuedEvents,
}

/// Live root-writable `/proc/sys/fs/inotify/*` sysctl inode wired directly to
/// `kernel_core::fs_notify`.
struct ProcSysFsInotifyTunInode {
    fs_id: u64,
    ino: u64,
    kind: InotifySysctlKind,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcSysFsInotifyTunInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() && !current_is_root_sysctl_writer() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn truncate(&self, _length: u64) -> Result<(), FsError> {
        if !current_is_root_sysctl_writer() {
            return Err(FsError::PermDenied);
        }
        Ok(())
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let val = match self.kind {
            InotifySysctlKind::MaxUserWatches => kernel_core::fs_notify::inotify_max_user_watches(),
            InotifySysctlKind::MaxUserInstances => {
                kernel_core::fs_notify::inotify_max_user_instances()
            }
            InotifySysctlKind::MaxQueuedEvents => {
                kernel_core::fs_notify::inotify_max_queued_events()
            }
        };
        let content = try_format_content(format_args!("{}\n", val))?;
        read_from_content(&content, offset, buf)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if !current_is_root_sysctl_writer() {
            return Err(FsError::PermDenied);
        }
        let text = core::str::from_utf8(data)
            .map_err(|_| FsError::Invalid)?
            .trim();
        let val: usize = text.parse().map_err(|_| FsError::Invalid)?;
        let res = match self.kind {
            InotifySysctlKind::MaxUserWatches => {
                kernel_core::fs_notify::set_inotify_max_user_watches(val)
            }
            InotifySysctlKind::MaxUserInstances => {
                kernel_core::fs_notify::set_inotify_max_user_instances(val)
            }
            InotifySysctlKind::MaxQueuedEvents => {
                kernel_core::fs_notify::set_inotify_max_queued_events(val)
            }
        };
        res.map_err(|_| FsError::Invalid)?;
        Ok(data.len())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcSysFsInotifyDirInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl ProcSysFsInotifyDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        match name {
            "max_user_watches" => Ok(try_new_procfs_arc(|charge| ProcSysFsInotifyTunInode {
                fs_id: self.fs_id,
                ino: 50,
                kind: InotifySysctlKind::MaxUserWatches,
                _heap_charge: Some(charge),
            })?),
            "max_user_instances" => Ok(try_new_procfs_arc(|charge| ProcSysFsInotifyTunInode {
                fs_id: self.fs_id,
                ino: 51,
                kind: InotifySysctlKind::MaxUserInstances,
                _heap_charge: Some(charge),
            })?),
            "max_queued_events" => Ok(try_new_procfs_arc(|charge| ProcSysFsInotifyTunInode {
                fs_id: self.fs_id,
                ino: 52,
                kind: InotifySysctlKind::MaxQueuedEvents,
                _heap_charge: Some(charge),
            })?),
            _ => Err(FsError::NotFound),
        }
    }
}

impl Inode for ProcSysFsInotifyDirInode {
    fn ino(&self) -> u64 {
        49
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 49,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let entries: [(&str, u64); 3] = [
            ("max_user_watches", 50),
            ("max_user_instances", 51),
            ("max_queued_events", 52),
        ];
        if let Some(&(name, ino)) = entries.get(offset) {
            return Ok(Some((
                offset + 1,
                DirEntry {
                    name: crate::types::try_dirent_name(name)?,
                    ino,
                    file_type: FileType::Regular,
                },
            )));
        }
        Ok(None)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcSysNetDirInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl ProcSysNetDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        match name {
            "ipv4" => Ok(try_new_procfs_arc(|charge| ProcSysNetIpv4DirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "core" => Ok(try_new_procfs_arc(|charge| ProcSysNetCoreDirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            _ => Err(FsError::NotFound),
        }
    }
}

impl Inode for ProcSysNetDirInode {
    fn ino(&self) -> u64 {
        53
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 53,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        match offset {
            0 => Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name("ipv4")?,
                    ino: 54,
                    file_type: FileType::Directory,
                },
            ))),
            1 => Ok(Some((
                2,
                DirEntry {
                    name: crate::types::try_dirent_name("core")?,
                    ino: 57,
                    file_type: FileType::Directory,
                },
            ))),
            _ => Ok(None),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

const PROC_SYS_NET_IPV4_IP_LOCAL_PORT_RANGE_INO: u64 = 96;
const PROC_SYS_NET_IPV4_TCP_SYNCOOKIES_INO: u64 = 98;
const PROC_SYSRQ_TRIGGER_INO: u64 = 99;
const PROC_SYS_KERNEL_NS_LAST_PID_INO: u64 = 100;
const PROC_SYS_KERNEL_RANDOM_ENTROPY_AVAIL_INO: u64 = 101;
const PROC_SYS_NET_IPV4_PING_GROUP_RANGE_INO: u64 = 102;
const PROC_SYS_NET_IPV4_TCP_TW_REUSE_INO: u64 = 103;

/// Write-only `/proc/sysrq-trigger` (`0o200`, root / `CAP_SYS_ADMIN` only, #470).
struct ProcSysrqTriggerInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcSysrqTriggerInode {
    proc_control_open_truncate!();

    fn ino(&self) -> u64 {
        PROC_SYSRQ_TRIGGER_INO
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: PROC_SYSRQ_TRIGGER_INO,
            mode: FileMode::regular(0o200),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_readable()
            || !kernel_core::process::current_has_root_cap_or_admin(
                kernel_core::process::CAP_SYS_ADMIN,
            )
        {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::Io)
    }

    fn write_at(&self, _offset: u64, buf: &[u8]) -> Result<usize, FsError> {
        if !kernel_core::process::current_has_root_cap_or_admin(kernel_core::process::CAP_SYS_ADMIN)
        {
            return Err(FsError::PermDenied);
        }
        Ok(buf.len())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcSysNetIpv4DirInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl ProcSysNetIpv4DirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        match name {
            "ip_forward" => Ok(try_new_procfs_arc(|charge| ProcSysNetIpForwardInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "ip_unprivileged_port_start" => Ok(try_new_procfs_arc(|charge| ProcStaticTextInode {
                fs_id: self.fs_id,
                ino: 56,
                content: "1024\n",
                _heap_charge: Some(charge),
            })?),
            "ip_local_port_range" => Ok(try_new_procfs_arc(|charge| ProcNetInfoInode {
                fs_id: self.fs_id,
                kind: ProcNetInfoKind::IpLocalPortRange,
                _heap_charge: Some(charge),
            })?),
            "tcp_syncookies" => Ok(try_new_procfs_arc(|charge| ProcNetInfoInode {
                fs_id: self.fs_id,
                kind: ProcNetInfoKind::TcpSyncookies,
                _heap_charge: Some(charge),
            })?),
            "ping_group_range" => Ok(try_new_procfs_arc(|charge| ProcStaticTextInode {
                fs_id: self.fs_id,
                ino: PROC_SYS_NET_IPV4_PING_GROUP_RANGE_INO,
                content: "0\t2147483647\n",
                _heap_charge: Some(charge),
            })?),
            "tcp_tw_reuse" => Ok(try_new_procfs_arc(|charge| ProcStaticTextInode {
                fs_id: self.fs_id,
                ino: PROC_SYS_NET_IPV4_TCP_TW_REUSE_INO,
                content: "2\n",
                _heap_charge: Some(charge),
            })?),
            _ => Err(FsError::NotFound),
        }
    }
}

impl Inode for ProcSysNetIpv4DirInode {
    fn ino(&self) -> u64 {
        54
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 54,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        match offset {
            0 => Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name("ip_forward")?,
                    ino: 55,
                    file_type: FileType::Regular,
                },
            ))),
            1 => Ok(Some((
                2,
                DirEntry {
                    name: crate::types::try_dirent_name("ip_unprivileged_port_start")?,
                    ino: 56,
                    file_type: FileType::Regular,
                },
            ))),
            2 => Ok(Some((
                3,
                DirEntry {
                    name: crate::types::try_dirent_name("ip_local_port_range")?,
                    ino: PROC_SYS_NET_IPV4_IP_LOCAL_PORT_RANGE_INO,
                    file_type: FileType::Regular,
                },
            ))),
            3 => Ok(Some((
                4,
                DirEntry {
                    name: crate::types::try_dirent_name("tcp_syncookies")?,
                    ino: PROC_SYS_NET_IPV4_TCP_SYNCOOKIES_INO,
                    file_type: FileType::Regular,
                },
            ))),
            4 => Ok(Some((
                5,
                DirEntry {
                    name: crate::types::try_dirent_name("ping_group_range")?,
                    ino: PROC_SYS_NET_IPV4_PING_GROUP_RANGE_INO,
                    file_type: FileType::Regular,
                },
            ))),
            5 => Ok(Some((
                6,
                DirEntry {
                    name: crate::types::try_dirent_name("tcp_tw_reuse")?,
                    ino: PROC_SYS_NET_IPV4_TCP_TW_REUSE_INO,
                    file_type: FileType::Regular,
                },
            ))),
            _ => Ok(None),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcSysNetIpForwardInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcSysNetIpForwardInode {
    proc_control_open_truncate!();

    fn ino(&self) -> u64 {
        55
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 55,
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let s = if kernel_core::net_namespace::current_ip_forward_enabled() {
            "1\n"
        } else {
            "0\n"
        };
        read_from_content(s, offset, buf)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let text = core::str::from_utf8(data)
            .map_err(|_| FsError::Invalid)?
            .trim();
        let enabled = match text {
            "0" => false,
            "1" => true,
            _ => return Err(FsError::Invalid),
        };
        kernel_core::net_namespace::set_current_ip_forward(enabled)
            .map_err(map_firewall_ctrl_err)?;
        Ok(data.len())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcSysNetCoreDirInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl ProcSysNetCoreDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        match name {
            "somaxconn" => Ok(try_new_procfs_arc(|charge| ProcStaticTextInode {
                fs_id: self.fs_id,
                ino: 58,
                content: "4096\n",
                _heap_charge: Some(charge),
            })?),
            _ => Err(FsError::NotFound),
        }
    }
}

impl Inode for ProcSysNetCoreDirInode {
    fn ino(&self) -> u64 {
        57
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 57,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if offset == 0 {
            return Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name("somaxconn")?,
                    ino: 58,
                    file_type: FileType::Regular,
                },
            )));
        }
        Ok(None)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[derive(Clone, Copy)]
enum ProcNetInfoKind {
    Dev,
    Route,
    Tcp,
    Udp,
    Unix,
    IfInet6,
    Ipv6Route,
    IpLocalPortRange,
    TcpSyncookies,
}

struct ProcNetInfoInode {
    fs_id: u64,
    kind: ProcNetInfoKind,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcNetInfoInode {
    fn ino(&self) -> u64 {
        match self.kind {
            ProcNetInfoKind::Dev => 60,
            ProcNetInfoKind::Route => 61,
            ProcNetInfoKind::Tcp => 62,
            ProcNetInfoKind::Udp => 63,
            ProcNetInfoKind::Unix => 64,
            ProcNetInfoKind::IfInet6 => 65,
            ProcNetInfoKind::Ipv6Route => 66,
            ProcNetInfoKind::IpLocalPortRange => PROC_SYS_NET_IPV4_IP_LOCAL_PORT_RANGE_INO,
            ProcNetInfoKind::TcpSyncookies => PROC_SYS_NET_IPV4_TCP_SYNCOOKIES_INO,
        }
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if matches!(
            self.kind,
            ProcNetInfoKind::IpLocalPortRange | ProcNetInfoKind::TcpSyncookies
        ) && flags.is_writable()
        {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        match self.kind {
            ProcNetInfoKind::IpLocalPortRange => {
                use kernel_core::net_namespace::{EPHEMERAL_PORT_END, EPHEMERAL_PORT_START};
                let content = try_format_content(format_args!(
                    "{EPHEMERAL_PORT_START}\t{EPHEMERAL_PORT_END}\n"
                ))?;
                read_from_content(&content, offset, buf)
            }
            ProcNetInfoKind::TcpSyncookies => {
                let mode = if kernel_core::net_namespace::TCP_SYN_COOKIES_ON_PRESSURE {
                    "1\n"
                } else {
                    "0\n"
                };
                read_from_content(mode, offset, buf)
            }
            ProcNetInfoKind::Dev => {
                let s = kernel_core::net_namespace::format_current_net_dev()
                    .map_err(|_| FsError::NoMem)?;
                read_from_content(s.as_str(), offset, buf)
            }
            ProcNetInfoKind::Route => {
                let s = kernel_core::net_namespace::format_current_net_route()
                    .map_err(|_| FsError::NoMem)?;
                read_from_content(s.as_str(), offset, buf)
            }
            ProcNetInfoKind::Tcp => read_from_content(
                "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n",
                offset,
                buf,
            ),
            ProcNetInfoKind::Udp => read_from_content(
                "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode ref pointer drops\n",
                offset,
                buf,
            ),
            ProcNetInfoKind::Unix => read_from_content(
                "Num       RefCount Protocol Flags    Type St Inode Path\n",
                offset,
                buf,
            ),
            ProcNetInfoKind::IfInet6 => read_from_content(
                "00000000000000000000000000000001 01 80 10 80       lo\n",
                offset,
                buf,
            ),
            ProcNetInfoKind::Ipv6Route => read_from_content(
                "00000000000000000000000000000001 80 00000000000000000000000000000000 00 00000000000000000000000000000000 00000000 00000001 00000000 00000001       lo\n",
                offset,
                buf,
            ),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) struct ProcPidPathLinkInode {
    fs_id: u64,
    identity: ProcIdentity,
    is_root: bool,
    _heap_charge: Option<HeapCharge>,
}

impl ProcPidPathLinkInode {
    /// Follow `/proc/[pid]/cwd` or `/proc/[pid]/root` as a Linux magiclink
    /// directly to the target process's saved `DirectoryHandle` without
    /// re-entrantly acquiring `topology::read()` inside `resolve_at_inner`.
    pub(crate) fn resolve_magic_dir(
        &self,
    ) -> Result<Option<Arc<dyn kernel_core::fs_context::FsDirectoryHandle>>, FsError> {
        authorize_proc_ptrace_read(&self.identity, |proc| {
            let state = proc.fs.state();
            if self.is_root {
                state.root
            } else {
                state.cwd
            }
        })
    }
}

impl Inode for ProcPidPathLinkInode {
    fn is_magiclink(&self) -> bool {
        true
    }

    fn ino(&self) -> u64 {
        let kind = if self.is_root {
            ProcIno::Root
        } else {
            ProcIno::Cwd
        };
        kind.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::new(FileType::Symlink, 0o777),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        Err(FsError::Invalid)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let context = crate::context::OperationContext::current()?;
        let target = crate::manager::VFS.render_proc_dir_link(&context, self)?;
        read_from_content(&target, offset, buf)
    }

    fn is_symlink(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcPidEnvironInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidEnvironInode {
    fn ino(&self) -> u64 {
        ProcIno::Environ.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid, unmapped) = get_process_owner_info(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(proc_pid_self_mode(
                0o400,
                &self.identity,
                &process,
                unmapped,
            )),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let _ = authorize_proc_ptrace_read(&self.identity, |_| ())?;
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let snapshot = authorize_proc_ptrace_read(&self.identity, |proc| {
            mm::AdmittedVec::try_copy_from_slice(HeapClass::Procfs, proc.environ.as_slice())
        })?
        .map_err(|_| FsError::NoMem)?;
        let bytes = snapshot.as_slice();
        let off = offset as usize;
        if off >= bytes.len() {
            return Ok(0);
        }
        let avail = &bytes[off..];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        Ok(n)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcPidAttrDirInode {
    fs_id: u64,
    identity: ProcIdentity,
    _heap_charge: Option<HeapCharge>,
}

impl ProcPidAttrDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        match name {
            "current" => Ok(try_new_procfs_arc(|charge| ProcPidAttrFileInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                is_exec: false,
                _heap_charge: Some(charge),
            })?),
            "exec" => Ok(try_new_procfs_arc(|charge| ProcPidAttrFileInode {
                fs_id: self.fs_id,
                identity: self.identity.clone(),
                is_exec: true,
                _heap_charge: Some(charge),
            })?),
            _ => Err(FsError::NotFound),
        }
    }
}

impl Inode for ProcPidAttrDirInode {
    fn ino(&self) -> u64 {
        ProcIno::AttrDir.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        match offset {
            0 => Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name("current")?,
                    ino: ProcIno::AttrCurrent.for_pid(self.identity.display_pid),
                    file_type: FileType::Regular,
                },
            ))),
            1 => Ok(Some((
                2,
                DirEntry {
                    name: crate::types::try_dirent_name("exec")?,
                    ino: ProcIno::AttrExec.for_pid(self.identity.display_pid),
                    file_type: FileType::Regular,
                },
            ))),
            _ => Ok(None),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcPidAttrFileInode {
    fs_id: u64,
    identity: ProcIdentity,
    is_exec: bool,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPidAttrFileInode {
    fn ino(&self) -> u64 {
        let kind = if self.is_exec {
            ProcIno::AttrExec
        } else {
            ProcIno::AttrCurrent
        };
        kind.for_pid(self.identity.display_pid)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.identity.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let process = validate_proc_identity(&self.identity).ok_or(FsError::PermDenied)?;
        let (uid, gid) = get_process_owner(&process)?;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(0o666),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        if validate_proc_identity(&self.identity).is_none() {
            return Err(FsError::PermDenied);
        }
        let content = if self.is_exec { "" } else { "unconfined\n" };
        read_from_content(content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/meminfo
// ============================================================================

struct ProcMeminfoInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcMeminfoInode {
    fn ino(&self) -> u64 {
        3
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 3,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = generate_meminfo()?;
        read_from_content(&content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/cpuinfo
// ============================================================================

struct ProcCpuinfoInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcCpuinfoInode {
    fn ino(&self) -> u64 {
        4
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 4,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = generate_cpuinfo()?;
        read_from_content(&content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/uptime
// ============================================================================

struct ProcUptimeInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcUptimeInode {
    fn ino(&self) -> u64 {
        5
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 5,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = generate_uptime()?;
        read_from_content(&content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/version
// ============================================================================

struct ProcVersionInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcVersionInode {
    fn ino(&self) -> u64 {
        6
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 6,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = "Zero-OS version 1.6.0 (rustc) #1 SMP PREEMPT_DYNAMIC Nilix 1.6.0\n";
        read_from_content(content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/waitstat
// ============================================================================

/// Exposes the wait over-wake counter so the Ring-3 rubric can
/// bound it (a pid-targeted wait must not be woken by sibling exits).
struct ProcWaitstatInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcWaitstatInode {
    fn ino(&self) -> u64 {
        7
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 7,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = try_format_content(format_args!(
            "over_wakes {}\n",
            process::wait_over_wake_count()
        ))?;
        read_from_content(&content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/schedstat
// ============================================================================

/// per-CPU scheduler counters and the RCU callback backlog, which
/// pressure runs sample so their retained logs carry migration and backlog
/// evidence.
struct ProcSchedstatInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcSchedstatInode {
    fn ino(&self) -> u64 {
        8
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 8,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = generate_schedstat()?;
        read_from_content(&content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/mounts
// ============================================================================

/// Lists active mounts visible in the calling process's mount namespace
/// and root confinement (`<source> <target> <fstype> rw 0 0`).
struct ProcMountsInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcMountsInode {
    fn ino(&self) -> u64 {
        10
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 10,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = crate::VFS.render_mounts()?;
        read_from_content(&content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/net and /proc/net/firewall
// ============================================================================

/// Maximum single-write command length accepted by `/proc/net/firewall`.
const MAX_FIREWALL_CMD_BYTES: usize = 256;

/// `/proc/sys` directory inode (inode 13).
struct ProcSysDirInode {
    fs_id: u64,
    pid_ns: Option<kernel_core::PidNamespaceArc>,
    _heap_charge: Option<HeapCharge>,
}

impl ProcSysDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        match name {
            "kernel" => Ok(try_new_procfs_arc(|charge| ProcSysKernelDirInode {
                fs_id: self.fs_id,
                pid_ns: self.pid_ns.clone(),
                _heap_charge: Some(charge),
            })?),
            "fs" => Ok(try_new_procfs_arc(|charge| ProcSysFsDirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "vm" => Ok(try_new_procfs_arc(|charge| ProcSysVmDirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "net" => Ok(try_new_procfs_arc(|charge| ProcSysNetDirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "user" => Ok(try_new_procfs_arc(|charge| ProcSysUserDirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            _ => Err(FsError::NotFound),
        }
    }
}

impl Inode for ProcSysDirInode {
    fn ino(&self) -> u64 {
        13
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 13,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        match offset {
            0 => Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name("kernel")?,
                    ino: 14,
                    file_type: FileType::Directory,
                },
            ))),
            1 => Ok(Some((
                2,
                DirEntry {
                    name: crate::types::try_dirent_name("fs")?,
                    ino: 16,
                    file_type: FileType::Directory,
                },
            ))),
            2 => Ok(Some((
                3,
                DirEntry {
                    name: crate::types::try_dirent_name("vm")?,
                    ino: 27,
                    file_type: FileType::Directory,
                },
            ))),
            3 => Ok(Some((
                4,
                DirEntry {
                    name: crate::types::try_dirent_name("net")?,
                    ino: 53,
                    file_type: FileType::Directory,
                },
            ))),
            4 => Ok(Some((
                5,
                DirEntry {
                    name: crate::types::try_dirent_name("user")?,
                    ino: 84,
                    file_type: FileType::Directory,
                },
            ))),
            _ => Ok(None),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/proc/sys/user` directory inode (inode 84) exposing Linux-compatible
/// per-host-UID namespace quotas (`max_*_namespaces`).
struct ProcSysUserDirInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

const PROC_SYS_USER_NS_ENTRIES: [(&str, u64, kernel_core::namespace_accounting::NamespaceKind);
    kernel_core::namespace_accounting::NAMESPACE_KIND_COUNT] = [
    (
        "max_user_namespaces",
        85,
        kernel_core::namespace_accounting::NamespaceKind::User,
    ),
    (
        "max_pid_namespaces",
        86,
        kernel_core::namespace_accounting::NamespaceKind::Pid,
    ),
    (
        "max_mnt_namespaces",
        87,
        kernel_core::namespace_accounting::NamespaceKind::Mount,
    ),
    (
        "max_ipc_namespaces",
        88,
        kernel_core::namespace_accounting::NamespaceKind::Ipc,
    ),
    (
        "max_uts_namespaces",
        89,
        kernel_core::namespace_accounting::NamespaceKind::Uts,
    ),
    (
        "max_cgroup_namespaces",
        90,
        kernel_core::namespace_accounting::NamespaceKind::Cgroup,
    ),
    (
        "max_time_namespaces",
        91,
        kernel_core::namespace_accounting::NamespaceKind::Time,
    ),
    (
        "max_net_namespaces",
        92,
        kernel_core::namespace_accounting::NamespaceKind::Net,
    ),
];

impl ProcSysUserDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        for &(entry_name, ino, kind) in &PROC_SYS_USER_NS_ENTRIES {
            if entry_name == name {
                return Ok(try_new_procfs_arc(|charge| ProcSysUserNsLimitInode {
                    fs_id: self.fs_id,
                    ino,
                    kind,
                    _heap_charge: Some(charge),
                })?);
            }
        }
        Err(FsError::NotFound)
    }
}

impl Inode for ProcSysUserDirInode {
    fn ino(&self) -> u64 {
        84
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 84,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let Some(&(name, ino, _)) = PROC_SYS_USER_NS_ENTRIES.get(offset) else {
            return Ok(None);
        };
        Ok(Some((
            offset + 1,
            DirEntry {
                name: crate::types::try_dirent_name(name)?,
                ino,
                file_type: FileType::Regular,
            },
        )))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Live root-writable `/proc/sys/user/max_*_namespaces` sysctl inode wired
/// directly to `kernel_core::namespace_accounting`.
struct ProcSysUserNsLimitInode {
    fs_id: u64,
    ino: u64,
    kind: kernel_core::namespace_accounting::NamespaceKind,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcSysUserNsLimitInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() && !current_is_root_sysctl_writer() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn truncate(&self, _length: u64) -> Result<(), FsError> {
        if !current_is_root_sysctl_writer() {
            return Err(FsError::PermDenied);
        }
        Ok(())
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let val = kernel_core::namespace_accounting::max_namespaces_per_user(self.kind);
        let content = try_format_content(format_args!("{}\n", val))?;
        read_from_content(&content, offset, buf)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if !current_is_root_sysctl_writer() {
            return Err(FsError::PermDenied);
        }
        let text = core::str::from_utf8(data)
            .map_err(|_| FsError::Invalid)?
            .trim();
        let val: u32 = text.parse().map_err(|_| FsError::Invalid)?;
        kernel_core::namespace_accounting::set_max_namespaces_per_user(self.kind, val)
            .map_err(|_| FsError::Invalid)?;
        Ok(data.len())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/proc/sys/kernel` directory inode (inode 14).
struct ProcSysKernelDirInode {
    fs_id: u64,
    pid_ns: Option<kernel_core::PidNamespaceArc>,
    _heap_charge: Option<HeapCharge>,
}

impl ProcSysKernelDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        match name {
            "core_pattern" => Ok(try_new_procfs_arc(|charge| ProcCorePatternInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "kexec_loaded" => Ok(try_new_procfs_arc(|charge| ProcKexecLoadedInode {
                fs_id: self.fs_id,
                on_crash: false,
                _heap_charge: Some(charge),
            })?),
            "kexec_crash_loaded" => Ok(try_new_procfs_arc(|charge| ProcKexecLoadedInode {
                fs_id: self.fs_id,
                on_crash: true,
                _heap_charge: Some(charge),
            })?),
            "sched_rt_period_us" => Ok(try_new_procfs_arc(|charge| ProcSchedSysctlInode {
                fs_id: self.fs_id,
                kind: ProcSchedSysctlKind::RtPeriodUs,
                _heap_charge: Some(charge),
            })?),
            "sched_rt_runtime_us" => Ok(try_new_procfs_arc(|charge| ProcSchedSysctlInode {
                fs_id: self.fs_id,
                kind: ProcSchedSysctlKind::RtRuntimeUs,
                _heap_charge: Some(charge),
            })?),
            "sched_util_clamp_min" => Ok(try_new_procfs_arc(|charge| ProcSchedSysctlInode {
                fs_id: self.fs_id,
                kind: ProcSchedSysctlKind::UclampMin,
                _heap_charge: Some(charge),
            })?),
            "sched_util_clamp_max" => Ok(try_new_procfs_arc(|charge| ProcSchedSysctlInode {
                fs_id: self.fs_id,
                kind: ProcSchedSysctlKind::UclampMax,
                _heap_charge: Some(charge),
            })?),
            "ostype" => Ok(try_new_procfs_arc(|charge| ProcUtsSysctlInode {
                fs_id: self.fs_id,
                kind: ProcUtsSysctlKind::Ostype,
                _heap_charge: Some(charge),
            })?),
            "osrelease" => Ok(try_new_procfs_arc(|charge| ProcUtsSysctlInode {
                fs_id: self.fs_id,
                kind: ProcUtsSysctlKind::Osrelease,
                _heap_charge: Some(charge),
            })?),
            "hostname" => Ok(try_new_procfs_arc(|charge| ProcUtsSysctlInode {
                fs_id: self.fs_id,
                kind: ProcUtsSysctlKind::Hostname,
                _heap_charge: Some(charge),
            })?),
            "domainname" => Ok(try_new_procfs_arc(|charge| ProcUtsSysctlInode {
                fs_id: self.fs_id,
                kind: ProcUtsSysctlKind::Domainname,
                _heap_charge: Some(charge),
            })?),
            "linux_compat" => Ok(try_new_procfs_arc(|charge| ProcUtsSysctlInode {
                fs_id: self.fs_id,
                kind: ProcUtsSysctlKind::LinuxCompat,
                _heap_charge: Some(charge),
            })?),
            "pid_max" => Ok(try_new_procfs_arc(|charge| ProcStaticTextInode {
                fs_id: self.fs_id,
                ino: 38,
                content: "32768\n",
                _heap_charge: Some(charge),
            })?),
            "threads-max" => Ok(try_new_procfs_arc(|charge| ProcStaticTextInode {
                fs_id: self.fs_id,
                ino: 39,
                content: "32768\n",
                _heap_charge: Some(charge),
            })?),
            "ngroups_max" => Ok(try_new_procfs_arc(|charge| ProcStaticTextInode {
                fs_id: self.fs_id,
                ino: 40,
                content: "65536\n",
                _heap_charge: Some(charge),
            })?),
            "cap_last_cap" => Ok(try_new_procfs_arc(|charge| ProcStaticTextInode {
                fs_id: self.fs_id,
                ino: 41,
                content: "40\n",
                _heap_charge: Some(charge),
            })?),
            "tainted" => Ok(try_new_procfs_arc(|charge| ProcStaticTextInode {
                fs_id: self.fs_id,
                ino: 79,
                content: "0\n",
                _heap_charge: Some(charge),
            })?),
            "perf_event_paranoid" => Ok(try_new_procfs_arc(|charge| ProcPerfEventParanoidInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "overflowuid" => Ok(try_new_procfs_arc(|charge| ProcReadOnlyUsizeInode {
                fs_id: self.fs_id,
                ino: PROC_SYS_KERNEL_OVERFLOW_UID_INO,
                getter: || process::OVERFLOW_UID as usize,
                _heap_charge: Some(charge),
            })?),
            "overflowgid" => Ok(try_new_procfs_arc(|charge| ProcReadOnlyUsizeInode {
                fs_id: self.fs_id,
                ino: PROC_SYS_KERNEL_OVERFLOW_GID_INO,
                getter: || process::OVERFLOW_GID as usize,
                _heap_charge: Some(charge),
            })?),
            "ns_last_pid" => Ok(try_new_procfs_arc(|charge| ProcNsLastPidInode {
                fs_id: self.fs_id,
                pid_ns: self.pid_ns.clone(),
                _heap_charge: Some(charge),
            })?),
            "random" => Ok(try_new_procfs_arc(|charge| ProcSysKernelRandomDirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            _ => Err(FsError::NotFound),
        }
    }
}

impl Inode for ProcSysKernelDirInode {
    fn ino(&self) -> u64 {
        14
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 14,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        match offset {
            0 => Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name("core_pattern")?,
                    ino: 15,
                    file_type: FileType::Regular,
                },
            ))),
            1 => Ok(Some((
                2,
                DirEntry {
                    name: crate::types::try_dirent_name("kexec_loaded")?,
                    ino: 20,
                    file_type: FileType::Regular,
                },
            ))),
            2 => Ok(Some((
                3,
                DirEntry {
                    name: crate::types::try_dirent_name("kexec_crash_loaded")?,
                    ino: 21,
                    file_type: FileType::Regular,
                },
            ))),
            3 => Ok(Some((
                4,
                DirEntry {
                    name: crate::types::try_dirent_name("sched_rt_period_us")?,
                    ino: 22,
                    file_type: FileType::Regular,
                },
            ))),
            4 => Ok(Some((
                5,
                DirEntry {
                    name: crate::types::try_dirent_name("sched_rt_runtime_us")?,
                    ino: 23,
                    file_type: FileType::Regular,
                },
            ))),
            5 => Ok(Some((
                6,
                DirEntry {
                    name: crate::types::try_dirent_name("sched_util_clamp_min")?,
                    ino: 24,
                    file_type: FileType::Regular,
                },
            ))),
            6 => Ok(Some((
                7,
                DirEntry {
                    name: crate::types::try_dirent_name("sched_util_clamp_max")?,
                    ino: 25,
                    file_type: FileType::Regular,
                },
            ))),
            7 => Ok(Some((
                8,
                DirEntry {
                    name: crate::types::try_dirent_name("ostype")?,
                    ino: 33,
                    file_type: FileType::Regular,
                },
            ))),
            8 => Ok(Some((
                9,
                DirEntry {
                    name: crate::types::try_dirent_name("osrelease")?,
                    ino: 34,
                    file_type: FileType::Regular,
                },
            ))),
            9 => Ok(Some((
                10,
                DirEntry {
                    name: crate::types::try_dirent_name("hostname")?,
                    ino: 35,
                    file_type: FileType::Regular,
                },
            ))),
            10 => Ok(Some((
                11,
                DirEntry {
                    name: crate::types::try_dirent_name("domainname")?,
                    ino: 36,
                    file_type: FileType::Regular,
                },
            ))),
            11 => Ok(Some((
                12,
                DirEntry {
                    name: crate::types::try_dirent_name("linux_compat")?,
                    ino: 37,
                    file_type: FileType::Regular,
                },
            ))),
            12 => Ok(Some((
                13,
                DirEntry {
                    name: crate::types::try_dirent_name("pid_max")?,
                    ino: 38,
                    file_type: FileType::Regular,
                },
            ))),
            13 => Ok(Some((
                14,
                DirEntry {
                    name: crate::types::try_dirent_name("threads-max")?,
                    ino: 39,
                    file_type: FileType::Regular,
                },
            ))),
            14 => Ok(Some((
                15,
                DirEntry {
                    name: crate::types::try_dirent_name("ngroups_max")?,
                    ino: 40,
                    file_type: FileType::Regular,
                },
            ))),
            15 => Ok(Some((
                16,
                DirEntry {
                    name: crate::types::try_dirent_name("cap_last_cap")?,
                    ino: 41,
                    file_type: FileType::Regular,
                },
            ))),
            16 => Ok(Some((
                17,
                DirEntry {
                    name: crate::types::try_dirent_name("random")?,
                    ino: 42,
                    file_type: FileType::Directory,
                },
            ))),
            17 => Ok(Some((
                18,
                DirEntry {
                    name: crate::types::try_dirent_name("tainted")?,
                    ino: 79,
                    file_type: FileType::Regular,
                },
            ))),
            18 => Ok(Some((
                19,
                DirEntry {
                    name: crate::types::try_dirent_name("perf_event_paranoid")?,
                    ino: PROC_SYS_KERNEL_PERF_EVENT_PARANOID_INO,
                    file_type: FileType::Regular,
                },
            ))),
            19 => Ok(Some((
                20,
                DirEntry {
                    name: crate::types::try_dirent_name("overflowuid")?,
                    ino: PROC_SYS_KERNEL_OVERFLOW_UID_INO,
                    file_type: FileType::Regular,
                },
            ))),
            20 => Ok(Some((
                21,
                DirEntry {
                    name: crate::types::try_dirent_name("overflowgid")?,
                    ino: PROC_SYS_KERNEL_OVERFLOW_GID_INO,
                    file_type: FileType::Regular,
                },
            ))),
            21 => Ok(Some((
                22,
                DirEntry {
                    name: crate::types::try_dirent_name("ns_last_pid")?,
                    ino: PROC_SYS_KERNEL_NS_LAST_PID_INO,
                    file_type: FileType::Regular,
                },
            ))),
            _ => Ok(None),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Namespace-scoped read-only `/proc/sys/kernel/ns_last_pid` inode.
///
/// Always reads the last allocated PID from the procfs mount's bound PID
/// namespace (or the caller's active PID namespace when mounted at boot),
/// never leaking host global PIDs into child PID namespaces.
struct ProcNsLastPidInode {
    fs_id: u64,
    pid_ns: Option<kernel_core::PidNamespaceArc>,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcNsLastPidInode {
    fn ino(&self) -> u64 {
        PROC_SYS_KERNEL_NS_LAST_PID_INO
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: PROC_SYS_KERNEL_NS_LAST_PID_INO,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let viewer_ns = self.pid_ns.clone().or_else(current_viewer_namespace);
        let last_pid = match viewer_ns.as_ref() {
            Some(ns) => ns.last_allocated_pid(),
            None => process::last_allocated_global_pid(),
        };
        let mut out = AdmittedString::new(HeapClass::Procfs);
        write!(&mut out, "{last_pid}\n").map_err(|_| FsError::NoMem)?;
        read_from_content(&out, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Unique procfs inode number for `/proc/sys/kernel/perf_event_paranoid`
/// (distinct from `/proc/sys/user/max_*_namespaces` inodes 85..=92).
const PROC_SYS_KERNEL_PERF_EVENT_PARANOID_INO: u64 = 93;
const PROC_SYS_KERNEL_OVERFLOW_UID_INO: u64 = 94;
const PROC_SYS_KERNEL_OVERFLOW_GID_INO: u64 = 95;

/// `/proc/sys/kernel/perf_event_paranoid` sysctl file.
struct ProcPerfEventParanoidInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPerfEventParanoidInode {
    fn ino(&self) -> u64 {
        PROC_SYS_KERNEL_PERF_EVENT_PARANOID_INO
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: PROC_SYS_KERNEL_PERF_EVENT_PARANOID_INO,
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() && !current_is_root_sysctl_writer() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let val = kernel_core::syscall::perf_event_paranoid();
        let mut tmp = [0u8; 24];
        let mut cursor = tmp.len();
        cursor -= 1;
        tmp[cursor] = b'\n';
        let neg = val < 0;
        let mut mag = val.unsigned_abs();
        if mag == 0 {
            cursor -= 1;
            tmp[cursor] = b'0';
        } else {
            while mag > 0 {
                cursor -= 1;
                tmp[cursor] = b'0' + (mag % 10) as u8;
                mag /= 10;
            }
        }
        if neg {
            cursor -= 1;
            tmp[cursor] = b'-';
        }
        let slice = &tmp[cursor..];
        let off = offset as usize;
        if off >= slice.len() {
            return Ok(0);
        }
        let avail = &slice[off..];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        Ok(n)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if !current_is_root_sysctl_writer() {
            return Err(FsError::PermDenied);
        }
        let text = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
        let val = text.trim().parse::<i32>().map_err(|_| FsError::Invalid)?;
        kernel_core::syscall::set_perf_event_paranoid(val).map_err(|_| FsError::Invalid)?;
        Ok(data.len())
    }

    fn truncate(&self, _length: u64) -> Result<(), FsError> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/proc/sys/kernel/core_pattern` sysctl file (inode 15).
struct ProcCorePatternInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcCorePatternInode {
    fn ino(&self) -> u64 {
        15
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 15,
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() && !current_is_root_sysctl_writer() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let mut raw = [0u8; kernel_core::coredump::CORE_PATTERN_MAX_LEN + 2];
        let len = kernel_core::coredump::read_core_pattern_line(&mut raw);
        let off = offset as usize;
        if off >= len {
            return Ok(0);
        }
        let avail = &raw[off..len];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        Ok(n)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        kernel_core::coredump::write_core_pattern(data).map_err(|_| FsError::Invalid)?;
        Ok(data.len())
    }

    fn truncate(&self, _length: u64) -> Result<(), FsError> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn current_is_root_sysctl_writer() -> bool {
    kernel_core::process::current_pid()
        .and_then(|pid| {
            kernel_core::process::with_process_ref(pid, |p| {
                let proc = p.lock();
                proc.user_ns.is_root()
                    && proc
                        .try_credentials_read()
                        .map(|c| c.has_cap(kernel_core::process::CAP_SYS_ADMIN))
                        .unwrap_or(false)
            })
        })
        .unwrap_or(false)
}

fn map_binfmt_err(err: kernel_core::syscall::SyscallError) -> FsError {
    use kernel_core::syscall::SyscallError;
    match err {
        SyscallError::ENOENT => FsError::NotFound,
        SyscallError::EEXIST => FsError::Exists,
        SyscallError::ENOMEM => FsError::NoMem,
        SyscallError::ENOSPC => FsError::NoSpace,
        SyscallError::EPERM | SyscallError::EACCES => FsError::PermDenied,
        _ => FsError::Invalid,
    }
}

fn binfmt_entry_ino(name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in name.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    0x0003_0000_0000_0000 | (h & 0x0000_ffff_ffff_ffff)
}

/// `/proc/sys/kernel/kexec_loaded` (ino 20) and `kexec_crash_loaded` (ino 21).
struct ProcKexecLoadedInode {
    fs_id: u64,
    on_crash: bool,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcKexecLoadedInode {
    fn ino(&self) -> u64 {
        if self.on_crash {
            21
        } else {
            20
        }
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 2,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content: &[u8] = if kernel_core::kexec::has_loaded_image(self.on_crash) {
            b"1\n"
        } else {
            b"0\n"
        };
        let off = offset as usize;
        if off >= content.len() {
            return Ok(0);
        }
        let avail = &content[off..];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        Ok(n)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Read-only numeric sysctl under `/proc/sys`.
struct ProcReadOnlyUsizeInode {
    fs_id: u64,
    ino: u64,
    getter: fn() -> usize,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcReadOnlyUsizeInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = try_format_content(format_args!("{}\n", (self.getter)()))?;
        read_from_content(&content, offset, buf)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/proc/sys/fs/epoll` directory inode (inode 81).
struct ProcSysFsEpollDirInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl ProcSysFsEpollDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        match name {
            "max_user_watches" => Ok(try_new_procfs_arc(|charge| ProcReadOnlyUsizeInode {
                fs_id: self.fs_id,
                ino: 82,
                getter: kernel_core::epoll::runtime_epoll_max_watches,
                _heap_charge: Some(charge),
            })?),
            _ => Err(FsError::NotFound),
        }
    }
}

impl Inode for ProcSysFsEpollDirInode {
    fn ino(&self) -> u64 {
        81
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 81,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if offset == 0 {
            return Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name("max_user_watches")?,
                    ino: 82,
                    file_type: FileType::Regular,
                },
            )));
        }
        Ok(None)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn proc_fs_nr_open() -> usize {
    kernel_core::process::MAX_FD as usize
}

/// `/proc/sys/fs` directory inode (inode 16).
struct ProcSysFsDirInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl ProcSysFsDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        match name {
            "binfmt_misc" => Ok(try_new_procfs_arc(|charge| ProcBinfmtMiscDirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            // Linux 7.x `fs.file-max` defaults to `LONG_MAX` (9223372036854775807).
            "file-max" => Ok(try_new_procfs_arc(|charge| ProcStaticTextInode {
                fs_id: self.fs_id,
                ino: 47,
                content: "9223372036854775807\n",
                _heap_charge: Some(charge),
            })?),
            "nr_open" => Ok(try_new_procfs_arc(|charge| ProcReadOnlyUsizeInode {
                fs_id: self.fs_id,
                ino: 48,
                getter: proc_fs_nr_open,
                _heap_charge: Some(charge),
            })?),
            "pipe-max-size" => Ok(try_new_procfs_arc(|charge| ProcStaticTextInode {
                fs_id: self.fs_id,
                ino: 83,
                content: "1048576\n",
                _heap_charge: Some(charge),
            })?),
            "inotify" => Ok(try_new_procfs_arc(|charge| ProcSysFsInotifyDirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "epoll" => Ok(try_new_procfs_arc(|charge| ProcSysFsEpollDirInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            _ => Err(FsError::NotFound),
        }
    }
}

impl Inode for ProcSysFsDirInode {
    fn ino(&self) -> u64 {
        16
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 16,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let entries: [(&str, u64, FileType); 6] = [
            ("binfmt_misc", 17, FileType::Directory),
            ("file-max", 47, FileType::Regular),
            ("nr_open", 48, FileType::Regular),
            ("pipe-max-size", 83, FileType::Regular),
            ("inotify", 49, FileType::Directory),
            ("epoll", 81, FileType::Directory),
        ];
        if let Some(&(name, ino, file_type)) = entries.get(offset) {
            return Ok(Some((
                offset + 1,
                DirEntry {
                    name: crate::types::try_dirent_name(name)?,
                    ino,
                    file_type,
                },
            )));
        }
        Ok(None)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/proc/sys/fs/binfmt_misc` directory inode (inode 17).
struct ProcBinfmtMiscDirInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl ProcBinfmtMiscDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        match name {
            "register" => Ok(try_new_procfs_arc(|charge| ProcBinfmtRegisterInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "status" => Ok(try_new_procfs_arc(|charge| ProcBinfmtStatusInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            other => {
                if !kernel_core::binfmt_misc::entry_exists(other) {
                    return Err(FsError::NotFound);
                }
                let entry_name = crate::types::try_dirent_name(other)?;
                Ok(try_new_procfs_arc(|charge| ProcBinfmtEntryInode {
                    fs_id: self.fs_id,
                    name: entry_name,
                    _heap_charge: Some(charge),
                })?)
            }
        }
    }
}

impl Inode for ProcBinfmtMiscDirInode {
    fn ino(&self) -> u64 {
        17
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 17,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        match offset {
            0 => Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name("register")?,
                    ino: 18,
                    file_type: FileType::Regular,
                },
            ))),
            1 => Ok(Some((
                2,
                DirEntry {
                    name: crate::types::try_dirent_name("status")?,
                    ino: 19,
                    file_type: FileType::Regular,
                },
            ))),
            idx => {
                let names = kernel_core::binfmt_misc::list_entry_names().map_err(map_binfmt_err)?;
                let entry_idx = idx - 2;
                let Some(entry_name) = names.get(entry_idx) else {
                    return Ok(None);
                };
                Ok(Some((
                    idx + 1,
                    DirEntry {
                        name: crate::types::try_dirent_name(entry_name)?,
                        ino: binfmt_entry_ino(entry_name),
                        file_type: FileType::Regular,
                    },
                )))
            }
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/proc/sys/fs/binfmt_misc/register` (inode 18, write-only).
struct ProcBinfmtRegisterInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcBinfmtRegisterInode {
    fn ino(&self) -> u64 {
        18
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 18,
            mode: FileMode::regular(0o200),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_readable() || (flags.is_writable() && !current_is_root_sysctl_writer()) {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        kernel_core::binfmt_misc::register_entry(data).map_err(map_binfmt_err)?;
        Ok(data.len())
    }

    fn truncate(&self, _length: u64) -> Result<(), FsError> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/proc/sys/fs/binfmt_misc/status` (inode 19).
struct ProcBinfmtStatusInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcBinfmtStatusInode {
    fn ino(&self) -> u64 {
        19
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 19,
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() && !current_is_root_sysctl_writer() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = kernel_core::binfmt_misc::status_text().as_bytes();
        let off = offset as usize;
        if off >= content.len() {
            return Ok(0);
        }
        let avail = &content[off..];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        Ok(n)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        kernel_core::binfmt_misc::write_global_status(data).map_err(map_binfmt_err)?;
        Ok(data.len())
    }

    fn truncate(&self, _length: u64) -> Result<(), FsError> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/proc/sys/fs/binfmt_misc/<name>` per-entry status & removal inode.
struct ProcBinfmtEntryInode {
    fs_id: u64,
    name: String,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcBinfmtEntryInode {
    fn ino(&self) -> u64 {
        binfmt_entry_ino(&self.name)
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() && !current_is_root_sysctl_writer() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let Some(text) =
            kernel_core::binfmt_misc::format_entry(&self.name).map_err(map_binfmt_err)?
        else {
            return Err(FsError::NotFound);
        };
        let bytes = text.as_bytes();
        let off = offset as usize;
        if off >= bytes.len() {
            return Ok(0);
        }
        let avail = &bytes[off..];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        Ok(n)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        kernel_core::binfmt_misc::write_entry_status(&self.name, data).map_err(map_binfmt_err)?;
        Ok(data.len())
    }

    fn truncate(&self, _length: u64) -> Result<(), FsError> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[derive(Clone, Copy)]
enum ProcSchedSysctlKind {
    RtPeriodUs,
    RtRuntimeUs,
    UclampMin,
    UclampMax,
}

/// `/proc/sys/kernel/sched_{rt_period_us,rt_runtime_us,util_clamp_min,util_clamp_max}`.
struct ProcSchedSysctlInode {
    fs_id: u64,
    kind: ProcSchedSysctlKind,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcSchedSysctlInode {
    fn ino(&self) -> u64 {
        match self.kind {
            ProcSchedSysctlKind::RtPeriodUs => 22,
            ProcSchedSysctlKind::RtRuntimeUs => 23,
            ProcSchedSysctlKind::UclampMin => 24,
            ProcSchedSysctlKind::UclampMax => 25,
        }
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() && !current_is_root_sysctl_writer() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let mut text = String::new();
        text.try_reserve(32).map_err(|_| FsError::NoMem)?;
        match self.kind {
            ProcSchedSysctlKind::RtPeriodUs => {
                let _ = core::fmt::write(
                    &mut text,
                    format_args!("{}\n", kernel_core::sched_policy::get_rt_period_us()),
                );
            }
            ProcSchedSysctlKind::RtRuntimeUs => {
                let _ = core::fmt::write(
                    &mut text,
                    format_args!("{}\n", kernel_core::sched_policy::get_rt_runtime_us()),
                );
            }
            ProcSchedSysctlKind::UclampMin => {
                let _ = core::fmt::write(
                    &mut text,
                    format_args!("{}\n", kernel_core::sched_policy::get_sysctl_uclamp_min()),
                );
            }
            ProcSchedSysctlKind::UclampMax => {
                let _ = core::fmt::write(
                    &mut text,
                    format_args!("{}\n", kernel_core::sched_policy::get_sysctl_uclamp_max()),
                );
            }
        }
        let bytes = text.as_bytes();
        let off = offset as usize;
        if off >= bytes.len() {
            return Ok(0);
        }
        let avail = &bytes[off..];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        Ok(n)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let s = core::str::from_utf8(data)
            .map_err(|_| FsError::Invalid)?
            .trim();
        match self.kind {
            ProcSchedSysctlKind::RtPeriodUs => {
                let v: u64 = s.parse().map_err(|_| FsError::Invalid)?;
                kernel_core::sched_policy::set_rt_period_us(v).map_err(|_| FsError::Invalid)?;
            }
            ProcSchedSysctlKind::RtRuntimeUs => {
                let v: i64 = s.parse().map_err(|_| FsError::Invalid)?;
                kernel_core::sched_policy::set_rt_runtime_us(v).map_err(|_| FsError::Invalid)?;
            }
            ProcSchedSysctlKind::UclampMin => {
                let v: u32 = s.parse().map_err(|_| FsError::Invalid)?;
                kernel_core::sched_policy::set_sysctl_uclamp_min(v)
                    .map_err(|_| FsError::Invalid)?;
            }
            ProcSchedSysctlKind::UclampMax => {
                let v: u32 = s.parse().map_err(|_| FsError::Invalid)?;
                kernel_core::sched_policy::set_sysctl_uclamp_max(v)
                    .map_err(|_| FsError::Invalid)?;
            }
        }
        Ok(data.len())
    }

    fn truncate(&self, _length: u64) -> Result<(), FsError> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/proc/vmstat` inode (inode 26): Active/Inactive LRU, kswapd reclaim & compaction counters.
struct ProcVmstatInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcVmstatInode {
    fn ino(&self) -> u64 {
        26
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 26,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let vm = mm::reclaim::vmstat_snapshot();
        let vma = kernel_core::vma_lock::vma_lock_stats();
        let ra = mm::page_cache::readahead_direct_io_stats();
        let nr_dirty = mm::page_cache::dirty_page_count();
        let nr_written = mm::page_cache::pages_written_count();
        let content = try_format_content(format_args!(
            "nr_active_anon {}\n\
             nr_inactive_anon {}\n\
             nr_active_file {}\n\
             nr_inactive_file {}\n\
             nr_dirty {}\n\
             nr_written {}\n\
             pgscan_kswapd {}\n\
             pgsteal_kswapd {}\n\
             pgscan_direct {}\n\
             pgsteal_direct {}\n\
             pswpin {}\n\
             pswpout {}\n\
             compact_success {}\n\
             compact_fail {}\n\
             compact_migrate_scanned {}\n\
             compact_free_scanned {}\n\
             compact_file_migrated {}\n\
             workingset_refault_file {}\n\
             workingset_activate_file {}\n\
             memcg_reclaimed {}\n\
             shmem_swapped_out {}\n\
             shmem_swapped_in {}\n\
             vma_lock_success {}\n\
             vma_lock_abort {}\n\
             vma_lock_retry {}\n\
             vma_lock_miss {}\n\
             pgreadahead_pages {}\n\
             pgreadahead_hits {}\n\
             direct_io_reads {}\n\
             direct_io_writes {}\n",
            vm.nr_active_anon,
            vm.nr_inactive_anon,
            vm.nr_active_file,
            vm.nr_inactive_file,
            nr_dirty,
            nr_written,
            vm.pgscan_kswapd,
            vm.pgsteal_kswapd,
            vm.pgscan_direct,
            vm.pgsteal_direct,
            vm.pswpin,
            vm.pswpout,
            vm.compact_success,
            vm.compact_fail,
            vm.compact_migrate_scanned,
            vm.compact_free_scanned,
            vm.compact_file_migrated,
            vm.workingset_refault_file,
            vm.workingset_activate_file,
            vm.memcg_reclaimed,
            vm.shmem_swapped_out,
            vm.shmem_swapped_in,
            vma.vma_lock_success,
            vma.vma_lock_abort,
            vma.vma_lock_retry,
            vma.vma_lock_miss,
            ra.pgreadahead_pages,
            ra.pgreadahead_hits,
            ra.direct_io_reads,
            ra.direct_io_writes,
        ))?;
        let bytes = content.as_bytes();
        let off = offset as usize;
        if off >= bytes.len() {
            return Ok(0);
        }
        let avail = &bytes[off..];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        Ok(n)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Distinct inode number for `/proc/softirqs` (unused across all root/subdir inodes).
const PROC_SOFTIRQS_INO: u64 = 80;

/// `/proc/softirqs` inode (inode 80): per-CPU softirq invocation counters.
struct ProcSoftirqsInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcSoftirqsInode {
    fn ino(&self) -> u64 {
        PROC_SOFTIRQS_INO
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: PROC_SOFTIRQS_INO,
            mode: FileMode::regular(0o444),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = kernel_core::softirq::format_proc_softirqs().map_err(|_| FsError::NoMem)?;
        let bytes = content.as_bytes();
        let off = offset as usize;
        if off >= bytes.len() {
            return Ok(0);
        }
        let avail = &bytes[off..];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        Ok(n)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/proc/sys/vm/overcommit_memory` — live-wired to `kernel_core::syscall::OvercommitPolicy`.
struct ProcSysVmOvercommitInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcSysVmOvercommitInode {
    proc_control_open_truncate!();

    fn ino(&self) -> u64 {
        45
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 45,
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = match kernel_core::syscall::current_overcommit_policy() {
            kernel_core::syscall::OvercommitPolicy::Heuristic => "0\n",
            kernel_core::syscall::OvercommitPolicy::Always => "1\n",
            kernel_core::syscall::OvercommitPolicy::Never => "2\n",
        };
        read_from_content(content, offset, buf)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let is_priv = kernel_core::process::current_has_root_cap_or_admin(
            kernel_core::process::CAP_SYS_ADMIN,
        );
        if !is_priv {
            return Err(FsError::PermDenied);
        }
        let text = core::str::from_utf8(data)
            .map_err(|_| FsError::Invalid)?
            .trim();
        let policy = match text {
            "0" => kernel_core::syscall::OvercommitPolicy::Heuristic,
            "1" => kernel_core::syscall::OvercommitPolicy::Always,
            "2" => kernel_core::syscall::OvercommitPolicy::Never,
            _ => return Err(FsError::Invalid),
        };
        kernel_core::syscall::set_overcommit_policy(policy);
        Ok(data.len())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/proc/sys/vm/max_map_count` (ino 46) — live-wired to
/// `kernel_core::syscall::vm_max_map_count` / `set_vm_max_map_count` (`64..=1_048_576`).
struct ProcSysVmMaxMapCountInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcSysVmMaxMapCountInode {
    fn ino(&self) -> u64 {
        46
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 46,
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() && !current_is_root_sysctl_writer() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn truncate(&self, _length: u64) -> Result<(), FsError> {
        if !current_is_root_sysctl_writer() {
            return Err(FsError::PermDenied);
        }
        Ok(())
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = try_format_content(format_args!(
            "{}\n",
            kernel_core::syscall::vm_max_map_count()
        ))?;
        read_from_content(&content, offset, buf)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if !current_is_root_sysctl_writer() {
            return Err(FsError::PermDenied);
        }
        let text = core::str::from_utf8(data)
            .map_err(|_| FsError::Invalid)?
            .trim();
        let val: usize = text.parse().map_err(|_| FsError::Invalid)?;
        kernel_core::syscall::set_vm_max_map_count(val).map_err(|()| FsError::Invalid)?;
        Ok(data.len())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/proc/sys/vm/swappiness` (ino 74) — live-wired to `mm::reclaim::swappiness` (`0..=200`).
struct ProcSysVmSwappinessInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcSysVmSwappinessInode {
    proc_control_open_truncate!();

    fn ino(&self) -> u64 {
        74
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 74,
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = try_format_content(format_args!("{}\n", mm::reclaim::swappiness()))?;
        read_from_content(&content, offset, buf)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let is_priv = kernel_core::process::current_has_root_cap_or_admin(
            kernel_core::process::CAP_SYS_ADMIN,
        );
        if !is_priv {
            return Err(FsError::PermDenied);
        }
        let text = core::str::from_utf8(data)
            .map_err(|_| FsError::Invalid)?
            .trim();
        let val: u32 = text.parse().map_err(|_| FsError::Invalid)?;
        mm::reclaim::set_swappiness(val).map_err(|()| FsError::Invalid)?;
        Ok(data.len())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[derive(Clone, Copy)]
enum DirtySysctlKind {
    BackgroundRatio,
    DirtyRatio,
    WritebackCentisecs,
    ExpireCentisecs,
}

impl DirtySysctlKind {
    #[inline]
    const fn ino(self) -> u64 {
        match self {
            Self::BackgroundRatio => 75,
            Self::DirtyRatio => 76,
            Self::WritebackCentisecs => 77,
            Self::ExpireCentisecs => 78,
        }
    }

    #[inline]
    fn read_value(self) -> u64 {
        match self {
            Self::BackgroundRatio => mm::page_cache::dirty_background_ratio(),
            Self::DirtyRatio => mm::page_cache::dirty_ratio(),
            Self::WritebackCentisecs => mm::page_cache::dirty_writeback_centisecs(),
            Self::ExpireCentisecs => mm::page_cache::dirty_expire_centisecs(),
        }
    }

    fn write_value(self, val: u64) -> Result<(), FsError> {
        let res = match self {
            Self::BackgroundRatio => mm::page_cache::set_dirty_background_ratio(val),
            Self::DirtyRatio => mm::page_cache::set_dirty_ratio(val),
            Self::WritebackCentisecs => mm::page_cache::set_dirty_writeback_centisecs(val),
            Self::ExpireCentisecs => mm::page_cache::set_dirty_expire_centisecs(val),
        };
        res.map_err(|()| FsError::Invalid)?;
        kernel_core::bdi_flush::wakeup_bdi_flush();
        Ok(())
    }
}

/// `/proc/sys/vm/dirty_{background_ratio,ratio,writeback_centisecs,expire_centisecs}`
/// (inodes 75..=78) — live-wired to `mm::page_cache` and `kernel_core::bdi_flush`.
struct ProcSysVmDirtyInode {
    fs_id: u64,
    kind: DirtySysctlKind,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcSysVmDirtyInode {
    proc_control_open_truncate!();

    fn ino(&self) -> u64 {
        self.kind.ino()
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.kind.ino(),
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = try_format_content(format_args!("{}\n", self.kind.read_value()))?;
        read_from_content(&content, offset, buf)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let is_priv = kernel_core::process::current_has_root_cap_or_admin(
            kernel_core::process::CAP_SYS_ADMIN,
        );
        if !is_priv {
            return Err(FsError::PermDenied);
        }
        let text = core::str::from_utf8(data)
            .map_err(|_| FsError::Invalid)?
            .trim();
        let val: u64 = text.parse().map_err(|_| FsError::Invalid)?;
        self.kind.write_value(val)?;
        Ok(data.len())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

const PROC_SYS_VM_MMAP_MIN_ADDR_INO: u64 = 97;

/// `/proc/sys/vm` directory inode (inode 27).
struct ProcSysVmDirInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl ProcSysVmDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        match name {
            "nr_hugepages" => Ok(try_new_procfs_arc(|charge| ProcVmHugepagesInode {
                fs_id: self.fs_id,
                overcommit: false,
                _heap_charge: Some(charge),
            })?),
            "nr_overcommit_hugepages" => Ok(try_new_procfs_arc(|charge| ProcVmHugepagesInode {
                fs_id: self.fs_id,
                overcommit: true,
                _heap_charge: Some(charge),
            })?),
            "overcommit_memory" => Ok(try_new_procfs_arc(|charge| ProcSysVmOvercommitInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "max_map_count" => Ok(try_new_procfs_arc(|charge| ProcSysVmMaxMapCountInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "swappiness" => Ok(try_new_procfs_arc(|charge| ProcSysVmSwappinessInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "dirty_background_ratio" => Ok(try_new_procfs_arc(|charge| ProcSysVmDirtyInode {
                fs_id: self.fs_id,
                kind: DirtySysctlKind::BackgroundRatio,
                _heap_charge: Some(charge),
            })?),
            "dirty_ratio" => Ok(try_new_procfs_arc(|charge| ProcSysVmDirtyInode {
                fs_id: self.fs_id,
                kind: DirtySysctlKind::DirtyRatio,
                _heap_charge: Some(charge),
            })?),
            "dirty_writeback_centisecs" => Ok(try_new_procfs_arc(|charge| ProcSysVmDirtyInode {
                fs_id: self.fs_id,
                kind: DirtySysctlKind::WritebackCentisecs,
                _heap_charge: Some(charge),
            })?),
            "dirty_expire_centisecs" => Ok(try_new_procfs_arc(|charge| ProcSysVmDirtyInode {
                fs_id: self.fs_id,
                kind: DirtySysctlKind::ExpireCentisecs,
                _heap_charge: Some(charge),
            })?),
            "mmap_min_addr" => Ok(try_new_procfs_arc(|charge| ProcReadOnlyUsizeInode {
                fs_id: self.fs_id,
                ino: PROC_SYS_VM_MMAP_MIN_ADDR_INO,
                getter: || kernel_core::usercopy::MMAP_MIN_ADDR,
                _heap_charge: Some(charge),
            })?),
            _ => Err(FsError::NotFound),
        }
    }
}

impl Inode for ProcSysVmDirInode {
    fn ino(&self) -> u64 {
        27
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 27,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        match offset {
            0 => Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name("nr_hugepages")?,
                    ino: 28,
                    file_type: FileType::Regular,
                },
            ))),
            1 => Ok(Some((
                2,
                DirEntry {
                    name: crate::types::try_dirent_name("nr_overcommit_hugepages")?,
                    ino: 29,
                    file_type: FileType::Regular,
                },
            ))),
            2 => Ok(Some((
                3,
                DirEntry {
                    name: crate::types::try_dirent_name("overcommit_memory")?,
                    ino: 45,
                    file_type: FileType::Regular,
                },
            ))),
            3 => Ok(Some((
                4,
                DirEntry {
                    name: crate::types::try_dirent_name("max_map_count")?,
                    ino: 46,
                    file_type: FileType::Regular,
                },
            ))),
            4 => Ok(Some((
                5,
                DirEntry {
                    name: crate::types::try_dirent_name("swappiness")?,
                    ino: 74,
                    file_type: FileType::Regular,
                },
            ))),
            5 => Ok(Some((
                6,
                DirEntry {
                    name: crate::types::try_dirent_name("dirty_background_ratio")?,
                    ino: 75,
                    file_type: FileType::Regular,
                },
            ))),
            6 => Ok(Some((
                7,
                DirEntry {
                    name: crate::types::try_dirent_name("dirty_ratio")?,
                    ino: 76,
                    file_type: FileType::Regular,
                },
            ))),
            7 => Ok(Some((
                8,
                DirEntry {
                    name: crate::types::try_dirent_name("dirty_writeback_centisecs")?,
                    ino: 77,
                    file_type: FileType::Regular,
                },
            ))),
            8 => Ok(Some((
                9,
                DirEntry {
                    name: crate::types::try_dirent_name("dirty_expire_centisecs")?,
                    ino: 78,
                    file_type: FileType::Regular,
                },
            ))),
            9 => Ok(Some((
                10,
                DirEntry {
                    name: crate::types::try_dirent_name("mmap_min_addr")?,
                    ino: PROC_SYS_VM_MMAP_MIN_ADDR_INO,
                    file_type: FileType::Regular,
                },
            ))),
            _ => Ok(None),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/proc/sys/vm/nr_hugepages` (ino 28) & `nr_overcommit_hugepages` (ino 29).
struct ProcVmHugepagesInode {
    fs_id: u64,
    overcommit: bool,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcVmHugepagesInode {
    fn ino(&self) -> u64 {
        if self.overcommit {
            29
        } else {
            28
        }
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() && !current_is_root_sysctl_writer() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let stats = mm::hugetlb::pool_stats(mm::hugetlb::HugePageSize::Size2M);
        let val = if self.overcommit {
            stats.max_overcommit
        } else {
            stats.persistent()
        };
        let mut text = String::new();
        text.try_reserve(24).map_err(|_| FsError::NoMem)?;
        let _ = core::fmt::write(&mut text, format_args!("{}\n", val));
        let bytes = text.as_bytes();
        let off = offset as usize;
        if off >= bytes.len() {
            return Ok(0);
        }
        let avail = &bytes[off..];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        Ok(n)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let s = core::str::from_utf8(data)
            .map_err(|_| FsError::Invalid)?
            .trim();
        let val: usize = s.parse().map_err(|_| FsError::Invalid)?;
        if self.overcommit {
            mm::hugetlb::set_overcommit_hugepages(mm::hugetlb::HugePageSize::Size2M, val)
                .map_err(|_| FsError::Invalid)?;
        } else {
            let _ = mm::hugetlb::set_nr_hugepages(mm::hugetlb::HugePageSize::Size2M, val)
                .map_err(|_| FsError::Invalid)?;
        }
        Ok(data.len())
    }

    fn truncate(&self, _length: u64) -> Result<(), FsError> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /proc/pressure/{cpu,memory,io} (PSI — Linux 4.20+)
// ============================================================================

struct ProcPressureDirInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl ProcPressureDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        let (ino, resource) = match name {
            "cpu" => (71, kernel_core::cgroup::PsiResource::Cpu),
            "memory" => (72, kernel_core::cgroup::PsiResource::Memory),
            "io" => (73, kernel_core::cgroup::PsiResource::Io),
            _ => return Err(FsError::NotFound),
        };
        Ok(try_new_procfs_arc(|charge| ProcPressureFileInode {
            fs_id: self.fs_id,
            ino,
            resource,
            _heap_charge: Some(charge),
        })?)
    }
}

impl Inode for ProcPressureDirInode {
    fn ino(&self) -> u64 {
        70
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 70,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        const ENTRIES: [(&str, u64); 3] = [("cpu", 71), ("memory", 72), ("io", 73)];
        let Some(&(name, ino)) = ENTRIES.get(offset) else {
            return Ok(None);
        };
        Ok(Some((
            offset + 1,
            DirEntry {
                name: crate::types::try_dirent_name(name)?,
                ino,
                file_type: FileType::Regular,
            },
        )))
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::IsDir)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::IsDir)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ProcPressureFileInode {
    fs_id: u64,
    ino: u64,
    resource: kernel_core::cgroup::PsiResource,
    _heap_charge: Option<HeapCharge>,
}

impl Inode for ProcPressureFileInode {
    proc_control_open_truncate!();

    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn is_dir(&self) -> bool {
        false
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let now_ns = kernel_core::get_ticks().saturating_mul(1_000_000);
        let snap = kernel_core::cgroup::system_psi_snapshot(self.resource, now_ns);
        let mut out = AdmittedString::new(HeapClass::Procfs);
        out.try_reserve(160).map_err(|_| FsError::NoMem)?;
        // Linux `/proc/pressure/cpu` exposes only the `some` line (system-wide CPU `full`
        // is undefined); `/proc/pressure/{memory,io}` expose both `some` and `full`.
        if self.resource == kernel_core::cgroup::PsiResource::Cpu {
            write!(
                out,
                "some avg10={}.{:02} avg60={}.{:02} avg300={}.{:02} total={}\n",
                snap.some_avg10.0,
                snap.some_avg10.1,
                snap.some_avg60.0,
                snap.some_avg60.1,
                snap.some_avg300.0,
                snap.some_avg300.1,
                snap.some_total_us,
            )
            .map_err(|_| FsError::NoMem)?;
        } else {
            write!(
                out,
                "some avg10={}.{:02} avg60={}.{:02} avg300={}.{:02} total={}\nfull avg10={}.{:02} avg60={}.{:02} avg300={}.{:02} total={}\n",
                snap.some_avg10.0,
                snap.some_avg10.1,
                snap.some_avg60.0,
                snap.some_avg60.1,
                snap.some_avg300.0,
                snap.some_avg300.1,
                snap.some_total_us,
                snap.full_avg10.0,
                snap.full_avg10.1,
                snap.full_avg60.0,
                snap.full_avg60.1,
                snap.full_avg300.0,
                snap.full_avg300.1,
                snap.full_total_us,
            )
            .map_err(|_| FsError::NoMem)?;
        }
        let bytes = out.as_bytes();
        let start = offset as usize;
        if start >= bytes.len() {
            return Ok(0);
        }
        let end = (start + buf.len()).min(bytes.len());
        let n = end - start;
        buf[..n].copy_from_slice(&bytes[start..end]);
        Ok(n)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        // Pressure triggers require initial-namespace CAP_SYS_RESOURCE or ADMIN,
        // offset == 0, and bounded payload size.
        let is_priv = kernel_core::process::current_has_root_cap_or_admin(
            kernel_core::process::CAP_SYS_RESOURCE,
        );
        if !is_priv {
            return Err(FsError::PermDenied);
        }
        if offset != 0 || data.is_empty() || data.len() > 64 {
            return Err(FsError::Invalid);
        }
        let text = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
        let (is_full, _, _) =
            kernel_core::cgroup::parse_psi_trigger(text).map_err(|_| FsError::Invalid)?;
        if self.resource == kernel_core::cgroup::PsiResource::Cpu && is_full {
            return Err(FsError::Invalid);
        }
        Ok(data.len())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/proc/net` directory inode (inode 11).
struct ProcNetDirInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

impl ProcNetDirInode {
    fn lookup_child(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        match name {
            "firewall" => Ok(try_new_procfs_arc(|charge| ProcNetFirewallInode {
                fs_id: self.fs_id,
                _heap_charge: Some(charge),
            })?),
            "dev" => Ok(try_new_procfs_arc(|charge| ProcNetInfoInode {
                fs_id: self.fs_id,
                kind: ProcNetInfoKind::Dev,
                _heap_charge: Some(charge),
            })?),
            "route" => Ok(try_new_procfs_arc(|charge| ProcNetInfoInode {
                fs_id: self.fs_id,
                kind: ProcNetInfoKind::Route,
                _heap_charge: Some(charge),
            })?),
            "tcp" => Ok(try_new_procfs_arc(|charge| ProcNetInfoInode {
                fs_id: self.fs_id,
                kind: ProcNetInfoKind::Tcp,
                _heap_charge: Some(charge),
            })?),
            "udp" => Ok(try_new_procfs_arc(|charge| ProcNetInfoInode {
                fs_id: self.fs_id,
                kind: ProcNetInfoKind::Udp,
                _heap_charge: Some(charge),
            })?),
            "unix" => Ok(try_new_procfs_arc(|charge| ProcNetInfoInode {
                fs_id: self.fs_id,
                kind: ProcNetInfoKind::Unix,
                _heap_charge: Some(charge),
            })?),
            "if_inet6" => Ok(try_new_procfs_arc(|charge| ProcNetInfoInode {
                fs_id: self.fs_id,
                kind: ProcNetInfoKind::IfInet6,
                _heap_charge: Some(charge),
            })?),
            "ipv6_route" => Ok(try_new_procfs_arc(|charge| ProcNetInfoInode {
                fs_id: self.fs_id,
                kind: ProcNetInfoKind::Ipv6Route,
                _heap_charge: Some(charge),
            })?),
            _ => Err(FsError::NotFound),
        }
    }
}

impl Inode for ProcNetDirInode {
    fn ino(&self) -> u64 {
        11
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 11,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let entries: [(&str, u64); 8] = [
            ("firewall", 12),
            ("dev", 60),
            ("route", 61),
            ("tcp", 62),
            ("udp", 63),
            ("unix", 64),
            ("if_inet6", 65),
            ("ipv6_route", 66),
        ];
        if let Some(&(name, ino)) = entries.get(offset) {
            return Ok(Some((
                offset + 1,
                DirEntry {
                    name: crate::types::try_dirent_name(name)?,
                    ino,
                    file_type: FileType::Regular,
                },
            )));
        }
        Ok(None)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/proc/net/firewall` per-namespace firewall control plane (inode 12).
///
/// Strictly scoped to the calling process's network namespace and gated by
/// host root or `CapRights::ADMIN` (`CAP_NET_ADMIN`). Default-deny
/// and `INVALID -> DROP` remain intact unless explicitly opened by admin.
struct ProcNetFirewallInode {
    fs_id: u64,
    _heap_charge: Option<HeapCharge>,
}

fn map_firewall_ctrl_err(err: kernel_core::net_namespace::FirewallControlError) -> FsError {
    use kernel_core::net_namespace::FirewallControlError;
    match err {
        FirewallControlError::PermissionDenied => FsError::PermDenied,
        FirewallControlError::InvalidCommand => FsError::Invalid,
        FirewallControlError::TooManyRules => FsError::NoSpace,
        FirewallControlError::OutOfMemory => FsError::NoMem,
    }
}

impl Inode for ProcNetFirewallInode {
    fn ino(&self) -> u64 {
        12
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 12,
            mode: FileMode::regular(0o600),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if !kernel_core::net_namespace::current_can_admin_netns_firewall() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let content = kernel_core::net_namespace::format_current_netns_firewall()
            .map_err(map_firewall_ctrl_err)?;
        read_from_content(&content, offset, buf)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        // musl stdio line-buffered writev() splits `cmd` + `"\n"` across two
        // sequential write() calls. Allow a trailing 1-2 byte ASCII-whitespace
        // flush at non-zero offset after verifying admin privilege, while still
        // rejecting any multi-write command composition.
        if offset != 0 {
            if !data.is_empty() && data.len() <= 2 && data.iter().all(|b| b.is_ascii_whitespace()) {
                if !kernel_core::net_namespace::current_can_admin_netns_firewall() {
                    return Err(FsError::PermDenied);
                }
                return Ok(data.len());
            }
            return Err(FsError::Invalid);
        }
        if data.is_empty() || data.len() > MAX_FIREWALL_CMD_BYTES {
            return Err(FsError::Invalid);
        }
        let text = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
        kernel_core::net_namespace::apply_current_netns_firewall_cmd(text)
            .map_err(map_firewall_ctrl_err)?;
        Ok(data.len())
    }

    fn truncate(&self, size: u64) -> Result<(), FsError> {
        // Allow O_TRUNC (e.g., `echo ... > /proc/net/firewall`) as a verified admin no-op.
        if size != 0 {
            return Err(FsError::Invalid);
        }
        if !kernel_core::net_namespace::current_can_admin_netns_firewall() {
            return Err(FsError::PermDenied);
        }
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// One line per online CPU (`cpuN switches=S migrations_in=M`), then the RCU
/// callback backlog, the W-3 wait over-wake count and the #92 idle self-arm
/// count. Every value is read lock-free.
///
/// C3 E1 (#90) appends four lines:
/// - `ipis_sent` and `ipis_handled`: reschedule and TLB-shootdown IPIs sent to
///   each online CPU and handled on it, one value per CPU in the order of the
///   `cpuN` lines (compact, so the 2 KiB `syscall_test` reader keeps room);
/// - `tlb_shootdowns targeted= broadcast= ipis=`: remote target scans by
///   outcome, and the shootdown IPIs sent, resends included;
/// - `pt_lock acquired= contended= busy= wait_tsc= wait_tsc_max= hold_tsc=
///   hold_tsc_max=`: global page-table lock use, in TSC cycles.
///
/// These are independent cumulative samples, not a coherent snapshot. IPI
/// delivery can precede send accounting, and events can occur between reads,
/// so `ipis_handled` may exceed `ipis_sent`. LAPIC coalescing also means their
/// difference cannot measure pending or dropped requests. Compare same-boot
/// interval deltas for each CPU's counter separately, allowing for u64 wrap.
///
/// The C3 repair (#90) appends `kstack_flush batches= stacks= by_count=
/// by_age= quarantined=`: completed kernel-stack flush batches (one CR3-0
/// broadcast each), the stacks they covered, the batches completed for being
/// full and for being old, and the stacks quarantined after their flush.
/// `stacks / batches` is the mean batch size.
///
/// The work-stealing hint (C3, #90) appends `steal scans= hint_skips=
/// lock_skips= stolen= full_passes=`, summed over the CPUs: source queues a
/// steal pass examined under their lock, queues it ruled out without touching
/// the lock (nothing published since it last looked, or empty), queues it
/// skipped because their lock was held, tasks it took, and passes that
/// ignored what had been seen.
///
/// The CPU-identity change (C3, #90) appends `identity method= checks=`: how
/// `current_cpu_id()` finds the CPU (`lapic`, `rdtscp` or `rdpid`) and the
/// timer tick's cross-checks against the LAPIC, summed over the CPUs. The line
/// does not start with `cpu` and a digit, which readers take for a per-CPU line.
///
/// The blocked-wait halt (C3, #90) appends `wait halts= seq_aborts= kicks=
/// targeted= notified=`, summed over the CPUs: halts taken in blocked waits,
/// halts not taken there because a wake for the CPU's queue moved its
/// sequence, IPIs sent to halted CPUs for plain wakes, IPIs sent by the
/// targeted kick of the wakes that used to broadcast, and those wakes.
/// `targeted / notified` is IPIs per such wake.
fn generate_schedstat() -> Result<AdmittedString, FsError> {
    let mut content = AdmittedString::new(HeapClass::Procfs);
    let online = process::sched_online_cpu_mask();
    content
        .write_fmt(format_args!("cpus_online {}\n", online.count_ones()))
        .map_err(|_| FsError::NoMem)?;
    let mut remaining = online;
    while remaining != 0 {
        let cpu = remaining.trailing_zeros() as usize;
        remaining &= remaining - 1;
        let (switches, migrations_in) = process::cpu_sched_counters(cpu);
        content
            .write_fmt(format_args!(
                "cpu{} switches={} migrations_in={}\n",
                cpu, switches, migrations_in
            ))
            .map_err(|_| FsError::NoMem)?;
    }
    content
        .write_fmt(format_args!(
            "rcu_backlog {}\nwait_over_wakes {}\nidle_rearms {}\n",
            kernel_core::rcu::callback_backlog(),
            process::wait_over_wake_count(),
            process::idle_rearm_count()
        ))
        .map_err(|_| FsError::NoMem)?;
    let ipi_lines: [(&str, fn((u64, u64)) -> u64); 2] = [
        ("ipis_sent", |(sent, _)| sent),
        ("ipis_handled", |(_, handled)| handled),
    ];
    for (label, pick) in ipi_lines {
        content.try_push_str(label).map_err(|_| FsError::NoMem)?;
        let mut remaining = online;
        while remaining != 0 {
            let cpu = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            content
                .write_fmt(format_args!(" {}", pick(process::cpu_ipi_counters(cpu))))
                .map_err(|_| FsError::NoMem)?;
        }
        content.try_push_str("\n").map_err(|_| FsError::NoMem)?;
    }
    let tlb = mm::tlb_shootdown::get_stats();
    let pt = mm::page_table::pt_lock_stats();
    content
        .write_fmt(format_args!(
            "tlb_shootdowns targeted={} broadcast={} ipis={} zero_ipi={}\n\
             pt_lock acquired={} contended={} busy={} wait_tsc={} wait_tsc_max={} hold_tsc={} hold_tsc_max={}\n",
            tlb.targeted_shootdowns,
            tlb.broadcast_fallbacks,
            tlb.shootdown_ipis,
            tlb.targeted_zero_ipi,
            pt.acquired,
            pt.contended,
            pt.busy,
            pt.wait_tsc,
            pt.wait_tsc_max,
            pt.hold_tsc,
            pt.hold_tsc_max
        ))
        .map_err(|_| FsError::NoMem)?;
    let kstack = kernel_core::kstack_flush::stats();
    content
        .write_fmt(format_args!(
            "kstack_flush batches={} stacks={} by_count={} by_age={} quarantined={}\n",
            kstack.batches, kstack.stacks, kstack.by_count, kstack.by_age, kstack.quarantined
        ))
        .map_err(|_| FsError::NoMem)?;
    let steal = kernel_core::steal_hint::hint().stats();
    content
        .write_fmt(format_args!(
            "steal scans={} hint_skips={} lock_skips={} stolen={} full_passes={}\n",
            steal.scans, steal.hint_skips, steal.lock_skips, steal.stolen, steal.full_passes
        ))
        .map_err(|_| FsError::NoMem)?;
    let (identity_method, identity_checks) = process::cpu_identity_stats();
    content
        .write_fmt(format_args!(
            "identity method={} checks={}\n",
            identity_method, identity_checks
        ))
        .map_err(|_| FsError::NoMem)?;
    let wait = kernel_core::wait_kick::stats();
    content
        .write_fmt(format_args!(
            "wait halts={} seq_aborts={} kicks={} targeted={} notified={}\n",
            wait.halts, wait.seq_aborts, wait.kicks, wait.targeted, wait.notified
        ))
        .map_err(|_| FsError::NoMem)?;
    let pcp = mm::buddy_allocator::pcp_stats();
    content
        .write_fmt(format_args!(
            "pcp_cache hits={} misses={} cached={} refills={} drains={} frees_cached={} cross_drains={}\n",
            pcp.hits,
            pcp.misses,
            pcp.cached_pages,
            pcp.refills,
            pcp.drains,
            pcp.frees_cached,
            pcp.cross_cpu_drains
        ))
        .map_err(|_| FsError::NoMem)?;
    Ok(content)
}

// ============================================================================
// Helper functions
// ============================================================================

fn read_from_content(content: &str, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
    let bytes = content.as_bytes();
    if offset >= bytes.len() as u64 {
        return Ok(0);
    }
    let start = offset as usize;
    let len = buf.len().min(bytes.len() - start);
    buf[..len].copy_from_slice(&bytes[start..start + len]);
    Ok(len)
}

/// Get current process ID
///
/// Now returns the actual current PID from the scheduler
fn get_current_pid() -> u32 {
    process::current_pid().unwrap_or(0) as u32
}

/// Translate a global PID to the namespace-local PID as seen by
/// the current caller. Returns `None` if the caller has no PID namespace
/// (kernel context) or the target is not visible.
/// Authorize the exact process object captured by procfs, not
/// whichever process happens to occupy the numeric PID slot during a later
/// credentials lookup.
fn can_access_process(pid: u32, target: &BoundProcess) -> bool {
    let cur_pid = process::current_pid();
    // Self and same-thread-group access (including `/proc/self/*` from a
    // non-leader worker thread in an unmapped child user namespace) is always allowed.
    if is_same_thread_group(pid, target) {
        return true;
    }
    // P-11 (N-5): Privileged cross-process /proc access requires root-ns
    // CAP_SYS_PTRACE, CAP_DAC_OVERRIDE, or root-ns CapRights::ADMIN (never bare euid == 0).
    if kernel_core::process::current_has_root_cap_or_admin(kernel_core::process::CAP_SYS_PTRACE)
        || kernel_core::process::current_has_root_cap(kernel_core::process::CAP_DAC_OVERRIDE)
    {
        return true;
    }
    // Only same UID can access; same GID is NOT sufficient
    // Use host-mapped UIDs for both caller and target to prevent
    // cross-user-namespace collisions.  Two processes in different user namespaces
    // can have the same numeric UID (e.g., both mapped to 1000) but correspond to
    // completely different host users.
    // Codex review: use Option-based comparison — if either UID is unmapped,
    // deny access rather than risking a false match on OVERFLOW_UID.
    let cur_host_uid = cur_pid.and_then(|cp| get_process_host_uid_opt(cp as u32));
    let target_host_uid = get_bound_process_host_uid_opt(target);
    match (cur_host_uid, target_host_uid) {
        (Some(cur), Some(target)) => cur == target,
        _ => false, // Unmapped UID on either side → deny
    }
}

fn current_viewer_namespace() -> Option<kernel_core::PidNamespaceArc> {
    let table = PROCESS_TABLE.read();
    process::current_pid()
        .and_then(|pid| table.get(pid))
        .and_then(|slot| slot.as_ref())
        .and_then(|proc| kernel_core::owning_namespace(&proc.lock().pid_ns_chain))
}

fn same_viewer_namespace(identity: &ProcIdentity) -> bool {
    if identity.pinned_mount_ns {
        return true;
    }
    match (current_viewer_namespace(), identity.viewer_ns.as_ref()) {
        (None, None) => true,
        (Some(current), Some(bound)) => Arc::ptr_eq(&current, bound),
        _ => false,
    }
}

/// Resolve a namespace-local name without the old global-PID
/// fallback, then bind it to the exact process object and viewer namespace.
fn bind_named_proc_identity_in(
    ns_pid: u32,
    pinned_ns: Option<kernel_core::PidNamespaceArc>,
) -> Result<ProcIdentity, FsError> {
    let pinned_mount_ns = pinned_ns.is_some();
    let viewer_ns = pinned_ns.or_else(current_viewer_namespace);
    let global_pid = match viewer_ns.as_ref() {
        Some(ns) => kernel_core::resolve_pid_in_namespace(ns, ns_pid as usize)
            .map(|pid| pid as u32)
            .ok_or(FsError::NotFound)?,
        None => ns_pid,
    };
    bind_proc_identity(global_pid, viewer_ns, Some(ns_pid), pinned_mount_ns)
}

fn bind_current_proc_identity_in(
    global_pid: u32,
    pinned_ns: Option<kernel_core::PidNamespaceArc>,
) -> Result<ProcIdentity, FsError> {
    let pinned_mount_ns = pinned_ns.is_some();
    let viewer_ns = pinned_ns.or_else(current_viewer_namespace);
    bind_proc_identity(global_pid, viewer_ns, None, pinned_mount_ns)
}

fn bind_proc_identity(
    pid: u32,
    viewer_ns: Option<kernel_core::PidNamespaceArc>,
    expected_display_pid: Option<u32>,
    pinned_mount_ns: bool,
) -> Result<ProcIdentity, FsError> {
    if pid == 0 {
        return Err(FsError::PermDenied);
    }

    let process = {
        let table = PROCESS_TABLE.read();
        table
            .get(pid as usize)
            .and_then(|slot| slot.as_ref())
            .cloned()
            .ok_or(FsError::NotFound)?
    };
    let ordinary_access = can_access_process(pid, &process);
    let id_map_parent = id_map_parent_auth_for_target(pid, &process);
    let id_map_cap =
        caller_has_id_map_cap_for_target_arc(&process, kernel_core::process::CAP_SETUID)
            || caller_has_id_map_cap_for_target_arc(&process, kernel_core::process::CAP_SETGID);
    if !ordinary_access && id_map_parent.is_none() && !id_map_cap {
        return Err(FsError::PermDenied);
    }
    let (generation, display_pid, visible) = {
        let target = process.lock();
        let display_pid = match viewer_ns.as_ref() {
            Some(ns) => target
                .pid_ns_chain
                .iter()
                .find(|membership| Arc::ptr_eq(&membership.ns, ns))
                .and_then(|membership| u32::try_from(membership.pid).ok())
                .ok_or(FsError::NotFound)?,
            None => pid,
        };
        (target.generation, display_pid, proc_task_visible(&target))
    };
    if !visible {
        return Err(FsError::NotFound);
    }
    if expected_display_pid
        .map(|expected| expected != display_pid)
        .unwrap_or(false)
    {
        return Err(FsError::NotFound);
    }
    let identity = ProcIdentity {
        process: Arc::downgrade(&process),
        pid,
        generation,
        display_pid,
        viewer_ns,
        pinned_mount_ns,
        id_map_parent,
    };
    // Re-check only the stable binding here.  An authorized parent is
    // intentionally not required to pass ordinary /proc DAC while the child
    // namespace has an empty UID map; map-file access revalidates the parent
    // relationship on every operation below.
    if validate_proc_identity_binding(&identity).is_none() {
        return Err(FsError::NotFound);
    }
    Ok(identity)
}

/// Verify namespace membership, generation, and table-slot identity, returning
/// the same exact process object the caller must snapshot.  This deliberately
/// omits DAC; map files need a separate narrowly-scoped parent authorization
/// while a new child namespace's UID is still unmapped.
fn validate_proc_identity_binding(identity: &ProcIdentity) -> Option<BoundProcess> {
    if !same_viewer_namespace(identity) {
        return None;
    }
    let process = match identity.process.upgrade() {
        Some(process) => process,
        None => return None,
    };
    let attached = {
        let table = PROCESS_TABLE.read();
        table
            .get(identity.pid as usize)
            .and_then(|slot| slot.as_ref())
            .map(|candidate| Arc::ptr_eq(candidate, &process))
            .unwrap_or(false)
    };
    if !attached {
        return None;
    }
    let namespace_matches = {
        let target = process.lock();
        if target.generation != identity.generation || !proc_task_visible(&target) {
            return None;
        }
        match identity.viewer_ns.as_ref() {
            Some(ns) => target.pid_ns_chain.iter().any(|membership| {
                Arc::ptr_eq(&membership.ns, ns)
                    && u32::try_from(membership.pid).ok() == Some(identity.display_pid)
            }),
            None => identity.display_pid == identity.pid,
        }
    };
    if !namespace_matches {
        return None;
    }
    Some(process)
}

/// Verify the ordinary /proc DAC policy for a bound identity.
fn validate_proc_identity(identity: &ProcIdentity) -> Option<BoundProcess> {
    let process = validate_proc_identity_binding(identity)?;
    if !can_access_process(identity.pid, &process) {
        return None;
    }
    Some(process)
}

/// Capture the direct creator relationship used to reach a newly-created
/// user-namespace map.  The caller's process generation is retained so a
/// recycled PID cannot inherit the authority.
fn id_map_parent_auth_for_target(pid: u32, target: &BoundProcess) -> Option<IdMapParentAuth> {
    let caller_pid = process::current_pid()? as u32;
    if caller_pid == pid {
        return None;
    }

    let caller = {
        let table = PROCESS_TABLE.read();
        table
            .get(caller_pid as usize)
            .and_then(|slot| slot.as_ref())
            .cloned()?
    };
    let (caller_generation, caller_user_ns) = {
        let caller_guard = caller.lock();
        (caller_guard.generation, caller_guard.user_ns.clone())
    };
    let (target_ppid, target_parent_user_ns) = {
        let target_guard = target.lock();
        (target_guard.ppid, target_guard.user_ns.parent())
    };

    if target_ppid != caller_pid as usize {
        return None;
    }
    match target_parent_user_ns {
        Some(parent) if Arc::ptr_eq(&parent, &caller_user_ns) => Some(IdMapParentAuth {
            pid: caller_pid,
            generation: caller_generation,
        }),
        _ => None,
    }
}

/// Revalidate the creator relationship at map-write time.  This check is
/// intentionally independent of ordinary /proc DAC because the target UID may
/// still be unmapped.
fn id_map_parent_still_authorized(identity: &ProcIdentity, target: &BoundProcess) -> bool {
    let Some(auth) = identity.id_map_parent else {
        return false;
    };
    let Some(caller_pid) = process::current_pid().map(|pid| pid as u32) else {
        return false;
    };
    if caller_pid != auth.pid {
        return false;
    }

    let caller = {
        let table = PROCESS_TABLE.read();
        match table
            .get(caller_pid as usize)
            .and_then(|slot| slot.as_ref())
            .cloned()
        {
            Some(caller) => caller,
            None => return false,
        }
    };
    let (caller_generation, caller_user_ns) = {
        let caller_guard = caller.lock();
        (caller_guard.generation, caller_guard.user_ns.clone())
    };
    if caller_generation != auth.generation {
        return false;
    }

    let target_guard = target.lock();
    if target_guard.ppid != caller_pid as usize
        || matches!(
            target_guard.state,
            ProcessState::Zombie | ProcessState::Terminated
        )
    {
        return false;
    }
    match target_guard.user_ns.parent() {
        Some(parent) => Arc::ptr_eq(&parent, &caller_user_ns),
        None => false,
    }
}

/// Return `true` iff the current caller holds `cap_bit` (`CAP_SETUID`/`CAP_SETGID`)
/// in `target`'s parent user namespace or an ancestor thereof (mirroring Linux
/// `newuidmap`/`newgidmap` helpers in nested user namespaces).
fn caller_has_id_map_cap_for_target_arc(target: &ProcessArc, cap_bit: u32) -> bool {
    let Some(caller_pid) = process::current_pid() else {
        return false;
    };
    let caller = {
        let table = PROCESS_TABLE.read();
        match table
            .get(caller_pid)
            .and_then(|slot| slot.as_ref())
            .cloned()
        {
            Some(c) => c,
            None => return false,
        }
    };
    let target_parent_ns = {
        let target_guard = target.lock();
        target_guard.user_ns.parent()
    };
    let Some(parent_ns) = target_parent_ns else {
        return false;
    };
    let (caller_ns, has_cap) = {
        let caller_guard = caller.lock();
        let has_cap = caller_guard
            .try_credentials_read()
            .map(|c| c.has_cap(cap_bit))
            .unwrap_or(false);
        (caller_guard.user_ns.clone(), has_cap)
    };
    has_cap && caller_ns.is_same_or_ancestor_of(&parent_ns)
}

#[inline]
fn caller_has_id_map_cap_for_target(target: &BoundProcess, cap_bit: u32) -> bool {
    caller_has_id_map_cap_for_target_arc(target, cap_bit)
}

/// Validate a map inode for read/stat/open.  Ordinary DAC remains sufficient;
/// the creator exception is admitted only for the two id-map files.
fn validate_proc_identity_for_id_map(identity: &ProcIdentity) -> Option<BoundProcess> {
    let process = validate_proc_identity_binding(identity)?;
    if can_access_process(identity.pid, &process)
        || kernel_core::process::current_has_root_cap(kernel_core::process::CAP_SETUID)
        || kernel_core::process::current_has_root_cap(kernel_core::process::CAP_SETGID)
        || caller_has_id_map_cap_for_target(&process, kernel_core::process::CAP_SETUID)
        || caller_has_id_map_cap_for_target(&process, kernel_core::process::CAP_SETGID)
        || id_map_parent_still_authorized(identity, &process)
    {
        Some(process)
    } else {
        None
    }
}

/// Snapshot the current map writer's namespace and effective ID.  The caller
/// namespace is passed explicitly to UserNamespace so namespace-local UID 0
/// cannot silently become a host-root bypass.
fn current_id_map_writer_snapshot(
    kind: IdMapKind,
) -> Result<(Arc<kernel_core::UserNamespace>, u32, bool), FsError> {
    let pid = process::current_pid().ok_or(FsError::PermDenied)? as u32;
    let caller = {
        let table = PROCESS_TABLE.read();
        table
            .get(pid as usize)
            .and_then(|slot| slot.as_ref())
            .cloned()
            .ok_or(FsError::PermDenied)?
    };
    let req_cap = match kind {
        IdMapKind::Uid => kernel_core::process::CAP_SETUID,
        IdMapKind::Gid => kernel_core::process::CAP_SETGID,
    };
    let (caller_user_ns, caller_euid, caller_egid, caller_has_cap) = {
        let caller_guard = caller.lock();
        let creds = caller_guard.try_credentials_read().ok_or(FsError::Busy)?;
        (
            caller_guard.user_ns.clone(),
            creds.euid,
            creds.egid,
            creds.has_cap(req_cap),
        )
    };
    let caller_id = match kind {
        IdMapKind::Uid => caller_euid,
        IdMapKind::Gid => caller_egid,
    };
    // Host-root privilege requires root user namespace plus CAP_SETUID/CAP_SETGID
    // from the same snapshot (never bare euid == 0).
    let caller_is_host_root = caller_user_ns.is_root() && caller_has_cap;
    Ok((caller_user_ns, caller_id, caller_is_host_root))
}

#[cfg(test)]
static PROC_READDIR_SLOTS_VISITED: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

#[inline]
fn record_proc_readdir_slot_visit() {
    #[cfg(test)]
    // lint-fetch-add: allow
    PROC_READDIR_SLOTS_VISITED.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
}

/// Resume `/proc` root directory listing at `start_pid` (`>= 1`) and return
/// the first visible, accessible thread-group leader `(global_pid, display_pid)`.
///
/// Snapshots the caller's namespace, privilege, thread-group, and host UID once
/// before acquiring `PROCESS_TABLE.read()`, so an entire `/proc` listing performs
/// a single linear scan across `PROCESS_TABLE` with zero snapshot heap allocation.
fn next_visible_proc_leader_in(
    pinned_ns: Option<&kernel_core::PidNamespaceArc>,
    start_pid: usize,
) -> Option<u32> {
    let cur_pid = process::current_pid();
    let caller_privileged =
        kernel_core::process::current_has_root_cap_or_admin(kernel_core::process::CAP_SYS_PTRACE)
            || kernel_core::process::current_has_root_cap(kernel_core::process::CAP_DAC_OVERRIDE);

    let (caller_ns, caller_group, caller_ns_uid, caller_user_ns) = if let Some(cp) = cur_pid {
        let caller_arc = {
            let table = PROCESS_TABLE.read();
            table.get(cp).and_then(|slot| slot.as_ref()).cloned()
        };
        if let Some(caller) = caller_arc {
            let guard = caller.lock();
            let owning_ns = if pinned_ns.is_none() {
                kernel_core::owning_namespace(&guard.pid_ns_chain)
            } else {
                None
            };
            let group = Arc::clone(&guard.thread_group);
            let ns_uid = guard.try_credentials_read().map(|c| c.uid);
            let user_ns = Arc::clone(&guard.user_ns);
            (owning_ns, Some(group), ns_uid, Some(user_ns))
        } else {
            (None, None, None, None)
        }
    } else {
        (None, None, None, None)
    };
    let caller_host_uid = if caller_privileged {
        None
    } else {
        caller_ns_uid.and_then(|u| caller_user_ns.as_ref()?.map_uid_from_ns(u))
    };
    let view_ns = pinned_ns.cloned().or(caller_ns);
    let start = start_pid.max(1);

    // Non-root PID namespace: iterate `ns.next_member_from(cursor)` in ascending
    // namespace-local PID order without holding `PROCESS_TABLE` across the
    // namespace lock, so `d_off` cookies remain strictly namespace-local.
    if let Some(ns) = view_ns.as_ref().filter(|ns| !ns.is_root()) {
        let mut cursor = start;
        while let Some((ns_pid, global_pid)) = ns.next_member_from(cursor) {
            record_proc_readdir_slot_visit();
            let allowed = {
                let table = PROCESS_TABLE.read();
                match table.get(global_pid).and_then(|slot| slot.as_ref()) {
                    Some(proc_arc) => {
                        let p = proc_arc.lock();
                        if !proc_task_visible(&p)
                            || !is_thread_group_leader(p.pid, p.tgid)
                            || !p
                                .pid_ns_chain
                                .iter()
                                .any(|m| Arc::ptr_eq(&m.ns, ns) && m.pid == ns_pid)
                        {
                            false
                        } else {
                            let same_group = cur_pid == Some(global_pid)
                                || caller_group
                                    .as_ref()
                                    .is_some_and(|cg| Arc::ptr_eq(cg, &p.thread_group));
                            if caller_privileged || same_group {
                                drop(p);
                                true
                            } else {
                                let target_ns_uid = p.try_credentials_read().map(|c| c.uid);
                                let target_user_ns = Arc::clone(&p.user_ns);
                                drop(p);
                                match (
                                    caller_host_uid,
                                    target_ns_uid.and_then(|u| target_user_ns.map_uid_from_ns(u)),
                                ) {
                                    (Some(cur), Some(target)) => cur == target,
                                    _ => false,
                                }
                            }
                        }
                    }
                    None => false,
                }
            };
            if allowed {
                if let Ok(display_pid) = u32::try_from(ns_pid) {
                    return Some(display_pid);
                }
            }
            let Some(next) = ns_pid.checked_add(1) else {
                break;
            };
            cursor = next;
        }
        return None;
    }

    let table = PROCESS_TABLE.read();
    for (pid, slot) in table.iter().enumerate().skip(start) {
        record_proc_readdir_slot_visit();
        let Some(proc_arc) = slot.as_ref() else {
            continue;
        };
        let p = proc_arc.lock();
        if !proc_task_visible(&p) {
            continue;
        }
        // G8: as on Linux, readdir of /proc lists thread-group leaders only.
        if !is_thread_group_leader(p.pid, p.tgid) {
            continue;
        }
        let Ok(display_pid) = u32::try_from(pid) else {
            continue;
        };
        let same_group = cur_pid == Some(pid)
            || caller_group
                .as_ref()
                .is_some_and(|cg| Arc::ptr_eq(cg, &p.thread_group));
        let allowed = if caller_privileged || same_group {
            drop(p);
            true
        } else {
            let target_ns_uid = p.try_credentials_read().map(|c| c.uid);
            let target_user_ns = Arc::clone(&p.user_ns);
            drop(p);
            match (
                caller_host_uid,
                target_ns_uid.and_then(|u| target_user_ns.map_uid_from_ns(u)),
            ) {
                (Some(cur), Some(target)) => cur == target,
                _ => false,
            }
        };
        if allowed {
            return Some(display_pid);
        }
    }
    None
}

/// Resume `/proc/<pid>/task` directory listing at cookie `offset`.
///
/// Cookie `0` checks the thread-group leader first and returns `(1, leader_tid)`
/// when visible; if the leader is absent/hidden or `offset >= 1`, resumes a linear
/// scan of non-leader members starting at namespace-local `tid = offset.max(1)`
/// and returns `(display_tid + 1, display_tid)`.
fn next_thread_group_member(
    bound: &BoundProcess,
    viewer_ns: Option<&kernel_core::PidNamespaceArc>,
    offset: usize,
) -> Option<(usize, u32)> {
    let (group, leader_tgid) = {
        let guard = bound.lock();
        (Arc::clone(&guard.thread_group), guard.tgid)
    };

    if offset == 0 {
        let table = PROCESS_TABLE.read();
        if let Some(Some(leader_arc)) = table.get(leader_tgid) {
            record_proc_readdir_slot_visit();
            let leader = leader_arc.lock();
            if Arc::ptr_eq(&leader.thread_group, &group)
                && is_thread_group_leader(leader.pid, leader.tgid)
                && proc_task_visible(&leader)
            {
                let display = match viewer_ns {
                    Some(ns) => leader
                        .pid_ns_chain
                        .iter()
                        .find(|m| Arc::ptr_eq(&m.ns, ns))
                        .and_then(|m| u32::try_from(m.pid).ok()),
                    None => u32::try_from(leader_tgid).ok(),
                };
                if let Some(display_tid) = display {
                    return Some((1, display_tid));
                }
            }
        }
    }

    let start_tid = offset.max(1);
    if let Some(ns) = viewer_ns.filter(|ns| !ns.is_root()) {
        let mut cursor = start_tid;
        while let Some((ns_tid, global_tid)) = ns.next_member_from(cursor) {
            record_proc_readdir_slot_visit();
            let matched = {
                let table = PROCESS_TABLE.read();
                table
                    .get(global_tid)
                    .and_then(|slot| slot.as_ref())
                    .is_some_and(|task_arc| {
                        let task = task_arc.lock();
                        Arc::ptr_eq(&task.thread_group, &group)
                            && !is_thread_group_leader(task.pid, task.tgid)
                            && proc_task_visible(&task)
                            && task
                                .pid_ns_chain
                                .iter()
                                .any(|m| Arc::ptr_eq(&m.ns, ns) && m.pid == ns_tid)
                    })
            };
            if matched {
                if let Ok(display_tid) = u32::try_from(ns_tid) {
                    return Some((ns_tid.saturating_add(1), display_tid));
                }
            }
            let Some(next) = ns_tid.checked_add(1) else {
                break;
            };
            cursor = next;
        }
        return None;
    }

    let table = PROCESS_TABLE.read();
    for (pid, slot) in table.iter().enumerate().skip(start_tid) {
        record_proc_readdir_slot_visit();
        let Some(task_arc) = slot.as_ref() else {
            continue;
        };
        let task = task_arc.lock();
        if !Arc::ptr_eq(&task.thread_group, &group) {
            continue;
        }
        if is_thread_group_leader(task.pid, task.tgid) {
            continue;
        }
        if !proc_task_visible(&task) {
            continue;
        }
        if let Ok(display_tid) = u32::try_from(pid) {
            return Some((pid.saturating_add(1), display_tid));
        }
    }
    None
}

// ============================================================================
// G8: thread-group membership for /proc/[pid]/task and Threads:
// ============================================================================

/// G8: whether procfs shows a task. A zombie is hidden, except a group
/// leader whose group still has live threads: as on Linux, its id keeps naming
/// the process (the kernel keeps its PID-namespace identity until then). A
/// task still being created is hidden too, as Linux attaches a new task's ids
/// only when it is complete.
fn proc_task_visible(task: &kernel_core::process::Process) -> bool {
    if task.procfs_unpublished {
        return false;
    }
    match task.state {
        ProcessState::Provisioning | ProcessState::Terminated => false,
        ProcessState::Zombie => {
            is_thread_group_leader(task.pid, task.tgid) && task.thread_group.live() > 0
        }
        _ => true,
    }
}

/// A task is listed in /proc when it leads its thread group.
fn is_thread_group_leader(pid: usize, tgid: usize) -> bool {
    pid == tgid
}

/// One live member of a thread group, named for one procfs viewer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TaskMember {
    /// Global (kernel) task id.
    tid: u32,
    /// Task id in the viewer's PID namespace.
    display_tid: u32,
    /// The member leads the group (`tgid == pid`).
    leader: bool,
}

/// Group-wide facts gathered by one `scan_thread_group` pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ThreadGroupFacts {
    /// Members procfs shows (`proc_task_visible`): the live ones, and a
    /// zombie leader while its group has live threads, which Linux still
    /// lists and counts.
    live: usize,
    /// Subset of `live` members that have a visible PID in `viewer_ns` (matches
    /// the subdirectories emitted by `/proc/[pid]/task` `readdir` and therefore
    /// `st_nlink == 2 + visible_in_ns`).
    visible_in_ns: usize,
    /// Global pid of the leader's parent while the leader is in the table
    /// (a zombie leader stays there until its group is empty).
    leader_ppid: Option<usize>,
    /// The leader's id in the viewer's namespace while its PID chain is
    /// attached (the chain is detached when the leader exits).
    leader_display: Option<u32>,
    /// Group user and system time, including reaped members, before tick conversion.
    cpu_ms: (u64, u64),
}

fn add_task_cpu_ms((user, sys): (u64, u64), task: &process::Process) -> (u64, u64) {
    (
        user.saturating_add(task.user_ticks()),
        sys.saturating_add(task.sys_ticks_u64()),
    )
}

/// Scan PROCESS_TABLE once for the members of `bound`'s thread group.
///
/// Lock order is PROCESS_TABLE, then one PCB at a time; no PCB lock is held
/// when PROCESS_TABLE is taken. A task is a member iff its `thread_group` is
/// the same `Arc` as `bound`'s (a tgid is a reusable number). The scan covers
/// at most the table length (`PID_MAX`). When `members` is given it receives
/// every live member visible in `viewer_ns`, in table (global id) order. Its
/// capacity is reserved, fallibly and before PROCESS_TABLE is taken, from the
/// group's reference count: every member PCB holds one reference, so the
/// count bounds the member PCBs. A group that grows before the scan only
/// makes the push below grow the vector, still fallibly.
fn scan_thread_group(
    bound: &BoundProcess,
    viewer_ns: Option<&kernel_core::PidNamespaceArc>,
    mut members: Option<&mut AdmittedVec<TaskMember>>,
) -> Result<ThreadGroupFacts, FsError> {
    if let Some(out) = members.as_deref_mut() {
        let references = Arc::strong_count(&bound.lock().thread_group);
        out.try_reserve_exact(references.min(process::PID_MAX))
            .map_err(|_| FsError::NoMem)?;
    }
    let table = PROCESS_TABLE.read();
    // Read under PROCESS_TABLE: the CLONE_THREAD commit installs a new
    // member's group while holding it.
    let group = Arc::clone(&bound.lock().thread_group);
    // The reaper transfers ticks and removes the PCB under the table write
    // lock. Sample both sources under this read lock to count each task once.
    let mut facts = ThreadGroupFacts {
        cpu_ms: group.exited_member_ticks(),
        ..ThreadGroupFacts::default()
    };
    for (pid, slot) in table.iter().enumerate().skip(1) {
        let Some(task) = slot.as_ref() else {
            continue;
        };
        let task = task.lock();
        if !Arc::ptr_eq(&task.thread_group, &group) {
            continue;
        }
        // A zombie worker disappears from the listing before it is reaped.
        facts.cpu_ms = add_task_cpu_ms(facts.cpu_ms, &task);
        let display = match viewer_ns {
            Some(ns) => task
                .pid_ns_chain
                .iter()
                .find(|membership| Arc::ptr_eq(&membership.ns, ns))
                .and_then(|membership| u32::try_from(membership.pid).ok()),
            None => u32::try_from(pid).ok(),
        };
        let leader = is_thread_group_leader(task.pid, task.tgid);
        if leader {
            facts.leader_ppid = Some(task.ppid);
            facts.leader_display = display;
        }
        if !proc_task_visible(&task) {
            continue;
        }
        facts.live += 1;
        if let Some(display_tid) = display {
            facts.visible_in_ns += 1;
            if let Some(out) = members.as_deref_mut() {
                let member = TaskMember {
                    tid: u32::try_from(pid).map_err(|_| FsError::Invalid)?,
                    display_tid,
                    leader,
                };
                // Normally within the reservation; any growth stays fallible.
                out.try_push(member).map_err(|_| FsError::NoMem)?;
            }
        }
    }
    drop(table);
    drop(group);
    Ok(facts)
}

/// Order a task listing as Linux does: the leader first, then the other
/// members in their existing (table) order.
#[cfg(test)]
fn order_task_members(members: &mut [TaskMember]) {
    if let Some(leader) = members.iter().position(|member| member.leader) {
        members[..=leader].rotate_right(1);
    }
}

/// Whether two bound tasks share one thread group (`Arc` identity). The two
/// PCB locks are taken one after the other, never nested.
fn same_thread_group(a: &BoundProcess, b: &BoundProcess) -> bool {
    let group = Arc::clone(&a.lock().thread_group);
    let same = Arc::ptr_eq(&b.lock().thread_group, &group);
    drop(group);
    same
}

/// The group-derived identity of one task as its procfs viewer sees it. On
/// Linux a thread's Tgid is its group's id, its PPid is the group leader's
/// parent, and `Threads:` (stat field 20) counts the group's live members.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TaskGroupFields {
    /// Thread-group id in the viewer's namespace (0 if it has no name there).
    ns_tgid: usize,
    /// The group's parent in the viewer's namespace (0 if none or hidden).
    ns_ppid: usize,
    /// Live members of the group.
    threads: usize,
    /// Total user and system milliseconds for the group.
    cpu_ms: (u64, u64),
}

fn task_group_fields(
    identity: &ProcIdentity,
    bound: &BoundProcess,
) -> Result<TaskGroupFields, FsError> {
    let viewer = identity.viewer_ns.as_ref();
    let (tgid, pid, own_ppid, cached_ns_tgid, owned_by_viewer, solo_cpu_ms) = {
        let task = bound.lock();
        let owned_by_viewer = match (viewer, task.pid_ns_chain.last()) {
            (Some(ns), Some(owning)) => Arc::ptr_eq(ns, &owning.ns),
            _ => false,
        };
        (
            task.tgid,
            task.pid,
            task.ppid,
            task.ns_tgid,
            owned_by_viewer,
            // Each member PCB holds one reference to the group, so a count
            // of one proves no other task shares it; every single-threaded
            // process takes this path and skips the table scan.
            (Arc::strong_count(&task.thread_group) == 1)
                .then(|| add_task_cpu_ms(task.thread_group.exited_member_ticks(), &task)),
        )
    };
    let leader = is_thread_group_leader(pid, tgid);
    let (threads, group_ppid, leader_display, cpu_ms) = if let Some(cpu_ms) = solo_cpu_ms {
        (1, own_ppid, None, cpu_ms)
    } else {
        let facts = scan_thread_group(bound, viewer, None)?;
        // A thread is outside the process tree (ppid 0); its group's parent
        // is the leader's.
        let group_ppid = if leader {
            own_ppid
        } else {
            facts.leader_ppid.unwrap_or(own_ppid)
        };
        (facts.live, group_ppid, facts.leader_display, facts.cpu_ms)
    };
    // PID-namespace lookups run with no PROCESS_TABLE or PCB lock held.
    let ns_tgid = match viewer {
        None => tgid,
        Some(_) if leader => identity.display_pid as usize,
        Some(ns) => leader_display
            .map(|id| id as usize)
            // G5 cache: the group id in the thread's own namespace.
            .or_else(|| (owned_by_viewer && cached_ns_tgid != 0).then_some(cached_ns_tgid))
            .or_else(|| kernel_core::pid_in_namespace(ns, tgid))
            .unwrap_or(0),
    };
    let ns_ppid = match viewer {
        Some(ns) => kernel_core::pid_in_namespace(ns, group_ppid).unwrap_or(0),
        None => group_ppid,
    };
    Ok(TaskGroupFields {
        ns_tgid,
        ns_ppid,
        threads,
        cpu_ms,
    })
}

/// The global pid `/proc/self` should name for a non-leader caller: its
/// group's leader while that is still a live task of the caller's group.
/// `None` for a leader (it names itself) or when no live leader remains.
fn current_group_leader_pid() -> Option<u32> {
    let table = PROCESS_TABLE.read();
    let current = process::current_pid()?;
    let task = table.get(current)?.as_ref()?;
    let (tgid, pid, group) = {
        let task = task.lock();
        (task.tgid, task.pid, Arc::clone(&task.thread_group))
    };
    if is_thread_group_leader(pid, tgid) {
        return None;
    }
    let leader = table.get(tgid)?.as_ref()?;
    let live_leader = {
        let leader = leader.lock();
        leader.pid == tgid
            && is_thread_group_leader(leader.pid, leader.tgid)
            && Arc::ptr_eq(&leader.thread_group, &group)
            && proc_task_visible(&leader)
    };
    drop(table);
    drop(group);
    if live_leader {
        u32::try_from(tgid).ok()
    } else {
        None
    }
}

/// Get host-mapped process owner `(uid, gid, uid_unmapped)`.
///
/// Maps the process's namespace-local `(uid, gid)` through `process.user_ns`
/// (falling back to `65534` / `OVERFLOW_ID` when unmapped in a new user
/// namespace) after releasing the PCB lock.
fn get_process_owner_info(process: &BoundProcess) -> Result<(u32, u32, bool), FsError> {
    let (ns_uid, ns_gid, user_ns) = {
        let p = process.lock();
        let creds = p.try_credentials_read().ok_or(FsError::Busy)?;
        (creds.uid, creds.gid, p.user_ns.clone())
    };
    if user_ns.is_root() {
        return Ok((ns_uid, ns_gid, false));
    }
    let host_uid = user_ns.map_uid_from_ns(ns_uid);
    let host_gid = user_ns.map_gid_from_ns(ns_gid);
    Ok((
        host_uid.unwrap_or(65534),
        host_gid.unwrap_or(65534),
        host_uid.is_none(),
    ))
}

/// Get host-mapped process owner `(uid, gid)`.
fn get_process_owner(process: &BoundProcess) -> Result<(u32, u32), FsError> {
    let (uid, gid, _) = get_process_owner_info(process)?;
    Ok((uid, gid))
}

/// True when the current task is `identity_pid` or belongs to the same thread
/// group (`tgid == target_tgid`). Drops `PROCESS_TABLE` before returning.
fn current_in_thread_group(identity_pid: u32, target_tgid: usize) -> bool {
    let Some(cur_pid) = process::current_pid() else {
        return false;
    };
    if cur_pid as u32 == identity_pid {
        return true;
    }
    let cur_proc = {
        let table = PROCESS_TABLE.read();
        table.get(cur_pid).and_then(|slot| slot.as_ref()).cloned()
    };
    cur_proc.is_some_and(|p| p.lock().tgid == target_tgid)
}

/// True when the current task is `identity_pid` or shares `target`'s thread group.
fn is_same_thread_group(identity_pid: u32, target: &BoundProcess) -> bool {
    let Some(cur_pid) = process::current_pid() else {
        return false;
    };
    if cur_pid as u32 == identity_pid {
        return true;
    }
    let target_tgid = target.lock().tgid;
    current_in_thread_group(identity_pid, target_tgid)
}

/// Effective mode for `0o400`/`0o500`/`0o511`/`0o600` per-PID procfs entries
/// whose caller has already passed `validate_proc_identity()`. When a task
/// accesses its own thread group's `/proc/self/*` entry while its UID is
/// unmapped in a newly created user namespace, mirror owner permission bits
/// into `other` so generic VFS DAC allows self-access without altering
/// root-namespace modes or weakening cross-process isolation.
#[inline]
fn proc_pid_self_mode(
    base_mode: u16,
    identity: &ProcIdentity,
    process: &BoundProcess,
    uid_unmapped: bool,
) -> u16 {
    if uid_unmapped && is_same_thread_group(identity.pid, process) {
        base_mode | ((base_mode >> 6) & 0o7)
    } else {
        base_mode
    }
}

/// Map a process's UID through its user namespace to obtain the host UID.
///
/// Returns `None` if the process doesn't exist or the UID has no mapping in the
/// user namespace.  Callers should treat `None` as "deny" rather than collapsing
/// to a sentinel value (Codex review: prevents false match on OVERFLOW_UID).
///
/// Drops PROCESS_TABLE lock before calling into user_ns to avoid lock ordering issues
/// (same pattern as current_host_euid() in process.rs:1918).
fn get_process_host_uid_opt(pid: u32) -> Option<u32> {
    if pid == 0 {
        return None;
    }

    let table = PROCESS_TABLE.read();
    let (ns_uid, user_ns) = match table.get(pid as usize) {
        Some(Some(proc)) => {
            let p = proc.lock();
            let ns_uid = p.try_credentials_read()?.uid;
            let user_ns = p.user_ns.clone();
            (ns_uid, user_ns)
        }
        _ => return None,
    };

    // Drop PROCESS_TABLE lock before mapping to avoid holding it across
    // user_ns operations (follows established lock ordering pattern).
    drop(table);

    user_ns.map_uid_from_ns(ns_uid)
}

fn get_bound_process_host_uid_opt(process: &BoundProcess) -> Option<u32> {
    let (ns_uid, user_ns) = {
        let process = process.lock();
        let ns_uid = process.try_credentials_read()?.uid;
        (ns_uid, process.user_ns.clone())
    };
    user_ns.map_uid_from_ns(ns_uid)
}

/// Get process command line (NUL-separated `argv` from `execve`, falling back to `comm\0`).
fn get_process_cmdline(process: &BoundProcess) -> Result<AdmittedVec<u8>, FsError> {
    let process = process.lock();
    if !process.cmdline.is_empty() {
        return AdmittedVec::try_copy_from_slice(HeapClass::Procfs, process.cmdline.as_slice())
            .map_err(|_| FsError::NoMem);
    }
    let mut output = AdmittedVec::new(HeapClass::Procfs);
    output
        .try_reserve(process.name.len().saturating_add(1))
        .map_err(|_| FsError::NoMem)?;
    output
        .try_extend_from_slice(process.name.as_bytes())
        .map_err(|_| FsError::NoMem)?;
    output.try_push(0).map_err(|_| FsError::NoMem)?;
    Ok(output)
}

fn try_format_content(args: core::fmt::Arguments<'_>) -> Result<AdmittedString, FsError> {
    let mut content = AdmittedString::new(HeapClass::Procfs);
    content.write_fmt(args).map_err(|_| FsError::NoMem)?;
    Ok(content)
}

/// Return the smallest open file descriptor `>= min_fd` in `process`.
fn next_process_fd_from_locked(
    process: &kernel_core::process::Process,
    min_fd: i32,
) -> Option<u32> {
    let files = process.files.lock();
    let next = files
        .fd_table
        .range(min_fd..)
        .next()
        .map(|(&fd, _)| fd as u32);
    next
}

/// A bounded snapshot of the PID columns visible through one procfs mount.
/// Formatting (and growing the procfs string) happens after releasing PCB locks.
#[derive(Clone, Copy)]
struct StatusPidPath {
    ids: [u32; kernel_core::MAX_PID_NS_LEVEL as usize + 1],
    len: usize,
}

impl StatusPidPath {
    const EMPTY: Self = Self {
        ids: [0; kernel_core::MAX_PID_NS_LEVEL as usize + 1],
        len: 0,
    };

    fn capture(
        &mut self,
        task: &process::Process,
        viewer: Option<&kernel_core::PidNamespaceArc>,
    ) -> Result<(), FsError> {
        self.len = 0;
        // Only an unnamespaced view of an unnamespaced task uses global IDs.
        if viewer.is_none() && task.pid_ns_chain.is_empty() {
            self.ids[0] = u32::try_from(task.pid).map_err(|_| FsError::Invalid)?;
            self.len = 1;
            return Ok(());
        }
        let first = match viewer {
            Some(ns) => task
                .pid_ns_chain
                .iter()
                .position(|m| Arc::ptr_eq(&m.ns, ns))
                .ok_or(FsError::NotFound)?,
            None => 0,
        };
        for member in &task.pid_ns_chain.as_slice()[first..] {
            let id = self.ids.get_mut(self.len).ok_or(FsError::Invalid)?;
            *id = u32::try_from(member.pid).map_err(|_| FsError::Invalid)?;
            self.len += 1;
        }
        Ok(())
    }
}

impl core::fmt::Display for StatusPidPath {
    fn fmt(&self, out: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        for id in &self.ids[..self.len] {
            write!(out, "\t{id}")?;
        }
        Ok(())
    }
}

struct StatusPidPaths {
    tgids: StatusPidPath,
    tids: StatusPidPath,
    pgids: StatusPidPath,
    sids: StatusPidPath,
}

impl StatusPidPaths {
    const EMPTY: Self = Self {
        tgids: StatusPidPath::EMPTY,
        tids: StatusPidPath::EMPTY,
        pgids: StatusPidPath::EMPTY,
        sids: StatusPidPath::EMPTY,
    };

    fn capture_task(
        &mut self,
        task: &process::Process,
        viewer: Option<&kernel_core::PidNamespaceArc>,
    ) -> Result<(), FsError> {
        self.tids.capture(task, viewer)?;
        let job = task.thread_group.job_pid_snapshot();
        self.pgids.len = self.tids.len;
        self.sids.len = self.tids.len;
        // Reuse exactly the suffix validated by NSpid. Only a task with
        // no namespace chain has a single synthetic global column.
        let mut memberships = task.pid_ns_chain.iter().rev();
        for index in (0..self.tids.len).rev() {
            let (pgid, sid) = job.ids_in(memberships.next().map(|m| &m.ns));
            self.pgids.ids[index] = u32::try_from(pgid).map_err(|_| FsError::Invalid)?;
            self.sids.ids[index] = u32::try_from(sid).map_err(|_| FsError::Invalid)?;
        }
        Ok(())
    }
}

/// Workers share the leader's namespace hierarchy but have their own TIDs.
/// Read the retained leader chain even for a zombie with surviving workers.
/// Never follow a reused numeric TGID into a different thread group.
fn status_pid_paths(
    identity: &ProcIdentity,
    bound: &BoundProcess,
    ns_tgid: usize,
    paths: &mut StatusPidPaths,
) -> Result<(), FsError> {
    let viewer = identity.viewer_ns.as_ref();
    let task = bound.lock();
    paths.capture_task(&task, viewer)?;
    if paths.tids.ids[0] != identity.display_pid || !proc_task_visible(&task) {
        return Err(FsError::NotFound);
    }
    if task.pid == task.tgid {
        paths.tgids = paths.tids;
        return Ok(());
    }
    let tgid = task.tgid;
    let group = Arc::clone(&task.thread_group);
    let owner = kernel_core::owning_namespace(&task.pid_ns_chain);
    let cached = task.ns_tgid;
    drop(task);

    let table = PROCESS_TABLE.read();
    let Some(leader) = table.get(tgid).and_then(Option::as_ref) else {
        // Only the owning namespace has a cached group ID. It cannot supply
        // the missing ancestor columns of a wider mount.
        if let (Some(ns), Some(own)) = (viewer, owner.as_ref()) {
            if Arc::ptr_eq(ns, own) && cached != 0 && cached == ns_tgid {
                paths.tgids.ids[0] = u32::try_from(cached).map_err(|_| FsError::Invalid)?;
                paths.tgids.len = 1;
                return Ok(());
            }
        }
        return Err(FsError::NotFound);
    };
    let leader = leader.lock();
    if !Arc::ptr_eq(&leader.thread_group, &group)
        || leader.pid != tgid
        || leader.tgid != tgid
        || !proc_task_visible(&leader)
    {
        return Err(FsError::NotFound);
    }
    match (owner.as_ref(), leader.pid_ns_chain.last()) {
        (Some(own), Some(last)) if Arc::ptr_eq(own, &last.ns) => {}
        (None, None) => {}
        _ => return Err(FsError::NotFound),
    }
    paths.tgids.capture(&leader, viewer)?;
    if paths.tgids.len != paths.tids.len || paths.tgids.ids[0] as usize != ns_tgid {
        return Err(FsError::NotFound);
    }
    Ok(())
}

/// A ptrace attachment belongs to one task. Resolve its generation and
/// namespace membership together so a reused tracer PID cannot change the
/// result. The tracee's PCB lock must already have been released.
fn status_tracer_pid(identity: &ProcIdentity, tracer: Option<(usize, u64)>) -> usize {
    let Some((pid, generation)) = tracer else {
        return 0;
    };
    process::with_process_ref(pid, |task| {
        let task = task.lock();
        if task.generation != generation || !proc_task_visible(&task) {
            return 0;
        }
        match &identity.viewer_ns {
            Some(ns) => task
                .pid_ns_chain
                .iter()
                .find(|membership| Arc::ptr_eq(&membership.ns, ns))
                .map_or(0, |membership| membership.pid),
            None => pid,
        }
    })
    .unwrap_or(0)
}

struct TaskMemory {
    vsize_bytes: u64,
    vm_lck_kb: u64,
    vm_hwm_kb: u64,
    vm_rss_kb: u64,
    rss_anon_kb: u64,
    rss_file_kb: u64,
    rss_shmem_kb: u64,
    vm_data_kb: u64,
    vm_stk_kb: u64,
    vm_exe_kb: u64,
    vm_lib_kb: u64,
    vm_pte_kb: u64,
    startcode: u64,
    endcode: u64,
    startstack: u64,
}

/// Sample the bound task once under PCB -> MmState. The virtual size uses
/// mapping metadata only, with no page-table walks or per-thread summation.
/// Even a detached task retains an MmLock, possibly with old image metadata.
fn task_memory(task: &process::Process) -> Option<TaskMemory> {
    if task.memory_space == 0
        || task.is_kthread
        || matches!(task.state, ProcessState::Zombie | ProcessState::Terminated)
    {
        return None;
    }
    let mm = task.mm.lock();
    let vsize_bytes = mm.proc_vsize_bytes();
    let vm_rss_kb = mm.elf_charged_bytes.saturating_add(mm.vm_charged_bytes) / 1024;
    let vm_lck_kb = mm.total_locked_vm_bytes() / 1024;
    let vm_hwm_kb = u64::from(mm.hiwater_rss_kb).max(vm_rss_kb);
    let mut rss_file_kb = mm.elf_charged_bytes / 1024;
    let mut rss_shmem_kb = 0u64;
    let mut vm_data_bytes = mm.brk.saturating_sub(mm.brk_start) as u64;
    let mut vm_lib_bytes = 0u64;
    for &entry in mm.mmap_regions.values() {
        if entry.has_transient() || entry.is_prot_none() {
            continue;
        }
        let len = entry.len() as u64;
        if entry.is_file() {
            if entry.prot_exec() {
                vm_lib_bytes = vm_lib_bytes.saturating_add(len);
            }
            rss_file_kb = rss_file_kb.saturating_add(len / 1024);
        } else if entry.is_shared() {
            rss_shmem_kb = rss_shmem_kb.saturating_add(len / 1024);
        } else {
            vm_data_bytes = vm_data_bytes.saturating_add(len);
        }
    }
    rss_file_kb = rss_file_kb.min(vm_rss_kb);
    rss_shmem_kb = rss_shmem_kb.min(vm_rss_kb.saturating_sub(rss_file_kb));
    let rss_anon_kb = vm_rss_kb.saturating_sub(rss_file_kb.saturating_add(rss_shmem_kb));
    let vm_stk_kb = if mm.stack_floor_committed > 0 && mm.stack_top > mm.stack_floor_committed {
        ((mm.stack_top - mm.stack_floor_committed) as u64) / 1024
    } else {
        0
    };
    let (startcode, endcode, vm_exe_bytes) = mm
        .elf_segments
        .as_ref()
        .and_then(|segs| segs.first().copied())
        .and_then(|(s, e)| {
            let s = s as u64;
            let e = e as u64;
            (e > s).then(|| (s, e, e - s))
        })
        .unwrap_or((0, 0, 0));
    // Prefer the exec-recorded initial user RSP (`user_stack`, matching Linux
    // `mm->start_stack`), falling back to `mm.stack_top` for synthetic tasks.
    let startstack = task
        .user_stack
        .map(|s| s.as_u64())
        .filter(|&v| v != 0)
        .unwrap_or(mm.stack_top as u64);
    let vm_pte_kb = (mm.pt_charged_bytes / 1024).max(4);
    Some(TaskMemory {
        vsize_bytes,
        vm_lck_kb,
        vm_hwm_kb,
        vm_rss_kb,
        rss_anon_kb,
        rss_file_kb,
        rss_shmem_kb,
        vm_data_kb: vm_data_bytes / 1024,
        vm_stk_kb,
        vm_exe_kb: vm_exe_bytes / 1024,
        vm_lib_kb: vm_lib_bytes / 1024,
        vm_pte_kb,
        startcode,
        endcode,
        startstack,
    })
}

struct StatusSignals {
    pending: u64,
    shared_pending: u64,
    blocked: u64,
    ignored: u64,
    caught: u64,
}

/// Keep the two pending sets separate, including signals present in both.
/// Under the bound PCB lock, sample both dispositions with one SignalTable
/// leaf lock. Only explicit SIG_IGN counts, even for default-ignore signals.
fn status_signals(task: &process::Process) -> StatusSignals {
    let actions = task.sigactions.lock();
    let mut ignored = 0;
    let mut caught = 0;
    for (index, action) in actions.iter().enumerate() {
        if action.handler == kernel_core::signal::SIG_IGN {
            ignored |= 1u64 << index;
        } else if action.is_handler() {
            caught |= 1u64 << index;
        }
    }
    StatusSignals {
        pending: task.pending_signals.bits(),
        shared_pending: task.thread_group.shared_pending(),
        blocked: task.blocked,
        ignored,
        caught,
    }
}

/// Generate /proc/[pid]/status content from the bound task.
fn generate_status(
    identity: &ProcIdentity,
    bound: &BoundProcess,
) -> Result<AdmittedString, FsError> {
    // Snapshot the bound process Arc, never a raw PID relookup.
    struct StatusSnap {
        name: process::ProcessNameSnapshot,
        tracer: Option<(usize, u64)>,
        fd_size: usize,
        is_kthread: bool,
        umask: u16,
        state_char: char,
        state_name: &'static str,
        uid: u32,
        euid: u32,
        suid: u32,
        fsuid: u32,
        gid: u32,
        egid: u32,
        sgid: u32,
        fsgid: u32,
        cap_inh: u64,
        cap_prm: u64,
        cap_eff: u64,
        cap_bnd: u64,
        cap_amb: u64,
        no_new_privs: u8,
        seccomp_mode: u8,
        spec_ssb: &'static str,
        allowed_cpus: u64,
        sigq_limit: u64,
        memory: Option<TaskMemory>,
        signals: StatusSignals,
    }

    // UIDs/GIDs follow the reader's user namespace independently of the proc
    // mount's PID namespace. Take this lock before locking the target.
    let reader_ns = process::current_pid()
        .and_then(|pid| process::with_process_ref(pid, |p| Arc::clone(&p.lock().user_ns)));
    let (snap, groups) = {
        let process = bound.lock();
        let allowed_cpus = process::try_task_cpu_mask(&process).ok_or(FsError::Busy)?;
        let signals = status_signals(&process);
        let (state_char, state_name) = match process.state {
            ProcessState::Zombie => ('Z', "zombie"),
            ProcessState::Terminated => ('X', "dead"),
            ProcessState::Stopped if process.ptrace_stopped => ('t', "tracing stop"),
            ProcessState::Stopped => ('T', "stopped"),
            _ if process.ptrace_stopped => ('t', "tracing stop"),
            _ if process.stopped => ('T', "stopped"),
            ProcessState::Ready | ProcessState::Running if process.is_sleep_armed() => {
                if process.is_sleep_uninterruptible() {
                    ('D', "disk sleep")
                } else {
                    ('S', "sleeping")
                }
            }
            ProcessState::Ready | ProcessState::Running => ('R', "running"),
            ProcessState::Provisioning | ProcessState::Blocked | ProcessState::Sleeping => {
                ('S', "sleeping")
            }
        };
        let target_ns = Arc::clone(&process.user_ns);
        let credentials = process.shared_credentials();
        let creds = credentials.try_read().ok_or(FsError::Busy)?;
        let seccomp_mode = if process.seccomp_state.has_filters() {
            2
        } else {
            0
        };
        let spec_ssb = {
            let caps = process::query_spec_ctrl_caps();
            let policy_on = (caps & process::SPEC_CAP_POLICY_ENABLED) != 0;
            let ssbd_supported = (caps & process::SPEC_CAP_SSBD_SUPPORTED) != 0;
            let ssb_no = (caps & process::SPEC_CAP_SSB_NO) != 0;
            let ssbd_global = (caps & process::SPEC_CAP_SSBD_GLOBAL) != 0;
            if ssb_no {
                "not vulnerable"
            } else if !policy_on || !ssbd_supported {
                "vulnerable"
            } else if ssbd_global {
                "globally mitigated"
            } else {
                let flags = process
                    .spec_ctrl_flags
                    .load(core::sync::atomic::Ordering::Acquire);
                if (flags & process::SPEC_FLAG_SSBD_FORCE) != 0 {
                    "thread force mitigated"
                } else if (flags & process::SPEC_FLAG_SSBD) != 0 {
                    "thread mitigated"
                } else {
                    "thread vulnerable"
                }
            }
        };
        let memory = task_memory(&process);
        let mut snap = StatusSnap {
            name: process::ProcessNameSnapshot::from_parts(&process.name, ""),
            tracer: process
                .tracer_pid
                .map(|pid| (pid, process.tracer_generation)),
            fd_size: process.fd_table_size(),
            is_kthread: process.is_kthread,
            umask: process.fs.umask(),
            state_char,
            state_name,
            uid: process::OVERFLOW_UID,
            euid: process::OVERFLOW_UID,
            suid: process::OVERFLOW_UID,
            fsuid: process::OVERFLOW_UID,
            gid: process::OVERFLOW_UID,
            egid: process::OVERFLOW_UID,
            sgid: process::OVERFLOW_UID,
            fsgid: process::OVERFLOW_UID,
            cap_inh: creds.cap_inheritable,
            cap_prm: creds.cap_permitted,
            cap_eff: creds.cap_effective,
            cap_bnd: creds.cap_bounding,
            cap_amb: creds.cap_ambient,
            no_new_privs: u8::from(process.seccomp_state.no_new_privs),
            seccomp_mode,
            spec_ssb,
            allowed_cpus,
            sigq_limit: process
                .effective_rlimit(process::RLIMIT_SIGPENDING)
                .rlim_cur,
            memory,
            signals,
        };
        drop(process);

        // Translate real/effective/saved/fs UIDs and GIDs into the reader's
        // user namespace after releasing the target PCB lock (#468).
        let map_uid = |host: Option<u32>| -> u32 {
            host.and_then(|h| reader_ns.as_ref()?.map_uid_to_ns(h))
                .unwrap_or(process::OVERFLOW_UID)
        };
        let map_gid = |host: Option<u32>| -> u32 {
            host.and_then(|h| reader_ns.as_ref()?.map_gid_to_ns(h))
                .unwrap_or(process::OVERFLOW_UID)
        };
        let (real_host_uid, real_host_gid) = creds.host_real_ids(&target_ns);
        let (eff_host_uid, eff_host_gid) = creds.host_effective_ids(&target_ns);
        let (saved_host_uid, saved_host_gid) = creds.host_saved_ids(&target_ns);
        let (fs_host_uid, fs_host_gid) = creds.host_fs_ids(&target_ns);
        snap.uid = map_uid(real_host_uid);
        snap.euid = map_uid(eff_host_uid);
        snap.suid = map_uid(saved_host_uid);
        snap.fsuid = map_uid(fs_host_uid);
        snap.gid = map_gid(real_host_gid);
        snap.egid = map_gid(eff_host_gid);
        snap.sgid = map_gid(saved_host_gid);
        snap.fsgid = map_gid(fs_host_gid);

        // Preserve inherited groups' original mapping and one output entry
        // per group, including those unmapped in the reader's namespace.
        let mut groups = AdmittedVec::try_copy_from_slice(
            HeapClass::Procfs,
            creds.supplementary_groups.as_slice(),
        )
        .map_err(|_| FsError::NoMem)?;
        for gid in groups.iter_mut() {
            *gid = creds
                .host_group(&target_ns, *gid)
                .and_then(|host| reader_ns.as_ref()?.map_gid_to_ns(host))
                .unwrap_or(process::OVERFLOW_UID);
        }
        (snap, groups)
    };
    // G8: Tgid, PPid and Threads describe the task's thread group.
    let group = task_group_fields(identity, bound)?;
    // Fill one stack snapshot in place. Borrow its columns only after
    // capture succeeds and the task and leader guards have been released.
    let mut paths = StatusPidPaths::EMPTY;
    status_pid_paths(identity, bound, group.ns_tgid, &mut paths)?;
    let StatusPidPaths {
        tgids,
        tids,
        pgids,
        sids,
    } = &paths;

    {
        let s = snap;
        let mut output = AdmittedString::new(HeapClass::Procfs);
        write!(
            &mut output,
            "Name:\t{}\n\
                 Umask:\t{:04o}\n\
                 State:\t{} ({})\n\
                 Tgid:\t{}\n\
                 Pid:\t{}\n\
                 PPid:\t{}\n\
                 TracerPid:\t{}\n\
                 Uid:\t{}\t{}\t{}\t{}\n\
                 Gid:\t{}\t{}\t{}\t{}\n\
                 FDSize:\t{}\n\
                 Groups:\t",
            s.name.as_str(),
            s.umask,
            s.state_char,
            s.state_name,
            group.ns_tgid,
            identity.display_pid,
            group.ns_ppid,
            status_tracer_pid(identity, s.tracer),
            s.uid,
            s.euid,
            s.suid,
            s.fsuid,
            s.gid,
            s.egid,
            s.sgid,
            s.fsgid,
            s.fd_size,
        )
        .map_err(|_| FsError::NoMem)?;
        for gid in groups.iter() {
            write!(&mut output, "{gid} ").map_err(|_| FsError::NoMem)?;
        }
        write!(
            &mut output,
            "\nNStgid:{tgids}\n\
                 NSpid:{tids}\n\
                 NSpgid:{pgids}\n\
                 NSsid:{sids}\n\
                 Threads:\t{}\n",
            group.threads,
        )
        .map_err(|_| FsError::NoMem)?;
        writeln!(&mut output, "Kthread:\t{}", u8::from(s.is_kthread))
            .map_err(|_| FsError::NoMem)?;
        if let Some(memory) = s.memory {
            let vsize_kb = memory.vsize_bytes / 1024;
            writeln!(
                &mut output,
                "VmPeak:\t{:8} kB\n\
                 VmSize:\t{:8} kB\n\
                 VmLck:\t{:8} kB\n\
                 VmPin:\t{:8} kB\n\
                 VmHWM:\t{:8} kB\n\
                 VmRSS:\t{:8} kB\n\
                 RssAnon:\t{:8} kB\n\
                 RssFile:\t{:8} kB\n\
                 RssShmem:\t{:8} kB\n\
                 VmData:\t{:8} kB\n\
                 VmStk:\t{:8} kB\n\
                 VmExe:\t{:8} kB\n\
                 VmLib:\t{:8} kB\n\
                 VmPTE:\t{:8} kB\n\
                 VmSwap:\t{:8} kB",
                vsize_kb,
                vsize_kb,
                memory.vm_lck_kb,
                0u64,
                memory.vm_hwm_kb,
                memory.vm_rss_kb,
                memory.rss_anon_kb,
                memory.rss_file_kb,
                memory.rss_shmem_kb,
                memory.vm_data_kb,
                memory.vm_stk_kb,
                memory.vm_exe_kb,
                memory.vm_lib_kb,
                memory.vm_pte_kb,
                0u64,
            )
            .map_err(|_| FsError::NoMem)?;
        }
        let sigq_cur = (s.signals.pending | s.signals.shared_pending).count_ones();
        write!(
            &mut output,
            "SigQ:\t{}/{}\n\
             SigPnd:\t{:016x}\n\
             ShdPnd:\t{:016x}\n\
             SigBlk:\t{:016x}\n\
             SigIgn:\t{:016x}\n\
             SigCgt:\t{:016x}\n\
             CapInh:\t{:016x}\n\
             CapPrm:\t{:016x}\n\
             CapEff:\t{:016x}\n\
             CapBnd:\t{:016x}\n\
             CapAmb:\t{:016x}\n\
             NoNewPrivs:\t{}\n\
             Seccomp:\t{}\n\
             Speculation_Store_Bypass:\t{}\n\
             Cpus_allowed:\t{:08x},{:08x}\n\
             Cpus_allowed_list:\t",
            sigq_cur,
            s.sigq_limit,
            s.signals.pending,
            s.signals.shared_pending,
            s.signals.blocked,
            s.signals.ignored,
            s.signals.caught,
            s.cap_inh,
            s.cap_prm,
            s.cap_eff,
            s.cap_bnd,
            s.cap_amb,
            s.no_new_privs,
            s.seccomp_mode,
            s.spec_ssb,
            // The possible CPU set spans 64 bits, in high-to-low 32-bit groups.
            s.allowed_cpus >> 32,
            s.allowed_cpus as u32,
        )
        .map_err(|_| FsError::NoMem)?;
        crate::cgroupfs::write_cpulist(&mut output, s.allowed_cpus)?;
        output
            .try_push_str(
                "Mems_allowed:\t1\n\
                 Mems_allowed_list:\t0\n\
                 voluntary_ctxt_switches:\t0\n\
                 nonvoluntary_ctxt_switches:\t0\n",
            )
            .map_err(|_| FsError::NoMem)?;
        Ok(output)
    }
}

/// Generate a process or task stat line, converting CPU time to USER_HZ only
/// after combining the millisecond counters.
fn generate_stat(
    identity: &ProcIdentity,
    bound: &BoundProcess,
    scope: ProcStatScope,
) -> Result<AdmittedString, FsError> {
    const MS_PER_USER_TICK: u64 = 10;
    // Linux `do_task_stat`: only expose ASLR/stack addresses (fields 26-28:
    // `startcode`, `endcode`, `startstack`) when `ptrace_may_access(READ_FSCREDS)`
    // succeeds; otherwise zero them out. Capture the addresses atomically under
    // the same target PCB lock inside `authorize_proc_ptrace_read` (before
    // locking `bound`) to close any setuid-`execve` TOCTOU without nesting locks.
    let (startcode, endcode, startstack) = authorize_proc_ptrace_read(identity, |target| {
        task_memory(target).map_or((0, 0, 0), |m| (m.startcode, m.endcode, m.startstack))
    })
    .unwrap_or((0, 0, 0));
    // Snapshot the exact bound process object.
    let snapshot = {
        let process = bound.lock();
        let state_char = match process.state {
            ProcessState::Zombie => 'Z',
            ProcessState::Terminated => 'X',
            ProcessState::Stopped if process.ptrace_stopped => 't',
            ProcessState::Stopped => 'T',
            _ if process.ptrace_stopped => 't',
            _ if process.stopped => 'T',
            ProcessState::Ready | ProcessState::Running if process.is_sleep_armed() => {
                if process.is_sleep_uninterruptible() {
                    'D'
                } else {
                    'S'
                }
            }
            ProcessState::Ready | ProcessState::Running => 'R',
            ProcessState::Provisioning | ProcessState::Blocked | ProcessState::Sleeping => 'S',
        };
        // A direct /proc/<nonleader-tid>/stat lookup also names one task.
        let whole_group = matches!(scope, ProcStatScope::Pid)
            && is_thread_group_leader(process.pid, process.tgid);
        let task_cpu_ms = (!whole_group).then(|| add_task_cpu_ms((0, 0), &process));
        let (cu_ms, cs_ms, _) = process.thread_group.children_rusage();
        let mem = task_memory(&process);
        (
            AdmittedString::try_from_str(HeapClass::Procfs, process.name.as_str())
                .map_err(|_| FsError::NoMem)?,
            state_char,
            task_cpu_ms,
            cu_ms / MS_PER_USER_TICK,
            cs_ms / MS_PER_USER_TICK,
            process.priority,
            process.nice,
            process.created_at / MS_PER_USER_TICK,
            mem.as_ref().map_or(0, |m| m.vsize_bytes),
            mem.as_ref().map_or(0, |m| m.vm_rss_kb / 4),
            process.effective_rlimit(process::RLIMIT_RSS).rlim_cur,
            startcode,
            endcode,
            startstack,
            u32::from(process.last_cpu),
        )
    };

    let (
        name,
        state_char,
        task_cpu_ms,
        cutime,
        cstime,
        priority,
        nice,
        starttime,
        vsize_bytes,
        rss_pages,
        rsslim,
        startcode,
        endcode,
        startstack,
        processor,
    ) = snapshot;
    // G8: the parent, process group and num_threads of a thread are
    // its group's.
    let group = task_group_fields(identity, bound)?;
    let (user_ms, sys_ms) = task_cpu_ms.unwrap_or(group.cpu_ms);

    let mut output = AdmittedString::new(HeapClass::Procfs);
    write_stat_line(
        &mut output,
        &StatLine {
            pid: identity.display_pid as usize,
            comm: name.as_str(),
            state: state_char,
            ppid: group.ns_ppid,
            pgrp: group.ns_tgid,
            session: group.ns_tgid,
            utime: user_ms / MS_PER_USER_TICK,
            stime: sys_ms / MS_PER_USER_TICK,
            cutime,
            cstime,
            priority,
            nice,
            num_threads: group.threads,
            starttime,
            vsize_bytes,
            rss_pages,
            rsslim,
            startcode,
            endcode,
            startstack,
            processor,
        },
    )
    .map_err(|_| FsError::NoMem)?;
    Ok(output)
}

/// The fields of one proc(5) `/proc/[pid]/stat` line this kernel tracks.
struct StatLine<'a> {
    pid: usize,
    comm: &'a str,
    state: char,
    ppid: usize,
    pgrp: usize,
    session: usize,
    /// User CPU time in clock ticks (`USER_HZ = 100` Hz), field 14 (`utime`).
    utime: u64,
    /// Kernel CPU time in clock ticks (`USER_HZ = 100` Hz), field 15 (`stime`).
    stime: u64,
    /// Waited-for children user CPU time (`USER_HZ = 100` Hz), field 16 (`cutime`).
    cutime: u64,
    /// Waited-for children kernel CPU time (`USER_HZ = 100` Hz), field 17 (`cstime`).
    cstime: u64,
    priority: u8,
    /// Process nice value (`-20..=19`), field 19 (`nice`).
    nice: i32,
    num_threads: usize,
    /// Process creation timestamp in ticks since boot (`USER_HZ = 100` Hz), field 22 (`starttime`).
    starttime: u64,
    /// Virtual address-space size in bytes, field 23 (`vsize`).
    vsize_bytes: u64,
    /// Resident set size in pages, field 24 (`rss`).
    rss_pages: u64,
    /// Soft RSS limit in bytes, field 25 (`rsslim`).
    rsslim: u64,
    /// Start address of executable text, field 26 (`startcode`).
    startcode: u64,
    /// End address of executable text, field 27 (`endcode`).
    endcode: u64,
    /// Start address of user stack, field 28 (`startstack`).
    startstack: u64,
    /// Last executed CPU number, field 39 (`processor`).
    processor: u32,
}

/// Fields 29..=38 of proc(5) (kstkesp .. exit_signal); untracked.
const STAT_UNTRACKED_MID_FIELDS: usize = 10;
/// Fields 40..=52 of proc(5) (rt_priority .. exit_code); untracked.
const STAT_UNTRACKED_TAIL_FIELDS: usize = 13;

/// Write one 52-field Linux stat line. Untracked fields are 0 (tpgid -1).
/// Fields 1-28: pid (comm) state ppid pgrp session tty_nr tpgid flags minflt
/// cminflt majflt cmajflt utime stime cutime cstime priority nice num_threads
/// itrealvalue starttime vsize rss rsslim startcode endcode startstack.
/// Field 39: processor.
fn write_stat_line(out: &mut impl Write, line: &StatLine<'_>) -> core::fmt::Result {
    write!(
        out,
        "{} ({}) {} {} {} {} 0 -1 0 0 0 0 0 {} {} {} {} {} {} {} 0 {} {} {} {} {} {} {}",
        line.pid,
        line.comm,
        line.state,
        line.ppid,
        line.pgrp,
        line.session,
        line.utime,
        line.stime,
        line.cutime,
        line.cstime,
        line.priority,
        line.nice,
        line.num_threads,
        line.starttime,
        line.vsize_bytes,
        line.rss_pages,
        line.rsslim,
        line.startcode,
        line.endcode,
        line.startstack,
    )?;
    for _ in 0..STAT_UNTRACKED_MID_FIELDS {
        out.write_str(" 0")?;
    }
    write!(out, " {}", line.processor)?;
    for _ in 0..STAT_UNTRACKED_TAIL_FIELDS {
        out.write_str(" 0")?;
    }
    out.write_char('\n')
}

/// Maximum number of mmap entries to emit in `/proc/[pid]/maps` & `smaps`
/// (scales from 2048 at 1x up to 65_536 on multi-GiB guests).
const MAX_MAPS_ENTRIES: usize = 2048;
const MAX_MAPS_ENTRIES_CEILING: usize = 65_536;

/// Maximum byte budget for `/proc/[pid]/maps` output (192 KiB at 1x, up to 2 MiB scaled).
const MAX_MAPS_OUTPUT: usize = 192 * 1024;
const MAX_MAPS_OUTPUT_CEILING: usize = 2 * 1024 * 1024;

/// Maximum byte budget for `/proc/[pid]/smaps` output (128 KiB at 1x, up to 2 MiB scaled).
const MAX_SMAPS_OUTPUT_CEILING: usize = 2 * 1024 * 1024;

#[inline]
fn runtime_max_maps_entries() -> usize {
    MAX_MAPS_ENTRIES
        .saturating_mul(mm::heap_admission::admission_scale())
        .min(MAX_MAPS_ENTRIES_CEILING)
}

#[inline]
fn runtime_max_maps_output() -> usize {
    MAX_MAPS_OUTPUT
        .saturating_mul(mm::heap_admission::admission_scale())
        .min(MAX_MAPS_OUTPUT_CEILING)
}

#[inline]
fn runtime_max_smaps_output() -> usize {
    MAX_SMAPS_OUTPUT
        .saturating_mul(mm::heap_admission::admission_scale())
        .min(MAX_SMAPS_OUTPUT_CEILING)
}

/// Reserved tail budget inside `MAX_MAPS_OUTPUT` so the `[stack]` VMA is
/// always emitted even when a process exceeds the mmap entry budget.
const MAPS_STACK_RESERVE: usize = 96;

/// Compute the page-aligned `[stack]` VMA `(low, high)` for `/proc/[pid]/maps`
/// and `/proc/[pid]/smaps`.
///
/// Linux glibc's `pthread_getattr_np()` scans `/proc/self/maps` looking for an
/// entry satisfying `from <= __libc_stack_end && __libc_stack_end < to`.
/// Because `proc.user_stack` stores the initial `RSP` (`__libc_stack_end`),
/// emitting `to == proc.user_stack` breaks `pthread_getattr_np()` on the main
/// thread (triggering Firefox `MOZ_RELEASE_ASSERT(!res)` on startup). Always
/// use the committed page-aligned `[stack_floor_committed, stack_top)` range
/// and guarantee strictly `sp < high`.
fn snapshot_user_stack_range(
    stack_floor_committed: usize,
    mm_stack_top: usize,
    user_stack: Option<u64>,
) -> Option<(u64, u64)> {
    const PAGE_MASK: u64 = !0xfff;
    let floor = (stack_floor_committed as u64) & PAGE_MASK;
    let top = (mm_stack_top as u64).saturating_add(0xfff) & PAGE_MASK;
    if floor != 0 && top > floor {
        let lo = match user_stack {
            Some(sp) => floor.min(sp & PAGE_MASK),
            None => floor,
        };
        let hi = match user_stack {
            Some(sp) => top.max(sp.saturating_add(0x1000) & PAGE_MASK),
            None => top,
        };
        return Some((lo, hi));
    }
    user_stack.map(|sp| {
        let hi = sp.saturating_add(0x1000) & PAGE_MASK;
        let lo = hi.saturating_sub(0x10000);
        (lo, hi)
    })
}

/// Compute the page-aligned `[heap]` VMA `(low, high)` for `/proc/[pid]/maps`
/// and `/proc/[pid]/smaps`.
///
/// Matches Linux: emitted only when the process has an active committed brk
/// heap (`brk_start != 0 && brk > brk_start`).
fn snapshot_brk_heap_range(brk_start: usize, brk: usize) -> Option<(u64, u64)> {
    if brk_start == 0 || brk <= brk_start {
        return None;
    }
    const PAGE_MASK: u64 = !0xfff;
    let lo = (brk_start as u64) & PAGE_MASK;
    let hi = (brk as u64).saturating_add(0xfff) & PAGE_MASK;
    (hi > lo).then_some((lo, hi))
}

fn range_madv_flags_union(mm: &kernel_core::process::MmState, lo: usize, hi: usize) -> u8 {
    if lo >= hi || mm.madv_flags.is_empty() {
        return 0;
    }
    let mut flags = 0u8;
    if let Some((&_ps, &(pe, pm))) = mm.madv_flags.range(..lo).next_back() {
        if pe > lo {
            flags |= pm;
        }
    }
    for (&_ms, &(_me, mmask)) in mm.madv_flags.range(lo..hi) {
        flags |= mmask;
    }
    flags
}

fn format_maps_heap_line(out: &mut AdmittedString, start: u64, end: u64) -> Result<(), FsError> {
    write!(
        out,
        "{:016x}-{:016x} rw-p 00000000 00:00 0    [heap]\n",
        start, end
    )
    .map_err(|_| FsError::NoMem)
}

fn format_maps_vma_line(
    out: &mut AdmittedString,
    start: usize,
    raw: usize,
    file_meta: Option<(u64, (u64, u64))>,
) -> Result<(), FsError> {
    let end = start.saturating_add(raw & !0xfff);
    let perms = kernel_core::mmap_flags_to_perms(raw & 0xfff);
    let perms_str = core::str::from_utf8(&perms).unwrap_or("rw-p");
    if let Some((file_off, (dev, ino))) = file_meta {
        write!(
            out,
            "{:016x}-{:016x} {} {:08x} {:02x}:{:02x} {}    [file]\n",
            start,
            end,
            perms_str,
            file_off,
            (dev >> 8) & 0xff,
            dev & 0xff,
            ino
        )
        .map_err(|_| FsError::NoMem)?;
    } else {
        write!(
            out,
            "{:016x}-{:016x} {} 00000000 00:00 0    [anon]\n",
            start, end, perms_str
        )
        .map_err(|_| FsError::NoMem)?;
    }
    Ok(())
}

/// Generate /proc/[pid]/maps content
///
/// Shows the memory mappings for the process in Linux format:
/// address           perms offset  dev   inode   pathname
///
/// Output is bounded by MAX_MAPS_ENTRIES and MAX_MAPS_OUTPUT
/// to prevent kernel OOM from processes with many mmap regions. When the
/// budget is exceeded, a `... (truncated)\n` marker is appended.
fn generate_maps(identity: &ProcIdentity) -> Result<AdmittedString, FsError> {
    let max_entries = runtime_max_maps_entries();
    let max_output = runtime_max_maps_output();
    // Snapshot mmap_regions, brk heap, and stack bounds atomically inside
    // `authorize_proc_ptrace_read` under the target PCB lock, then drop all
    // locks before string formatting.
    let (regions, heap_range, stack_range) = authorize_proc_ptrace_read(identity, |proc| {
        let mm = proc.mm.lock();
        // D2 Phase 2: mmap_regions values are MmapEntry; snapshot the raw
        // packed word so the downstream formatting (len/flags decode) is
        // unchanged.
        let count = mm.mmap_regions.len().min(max_entries);
        let mut regions = AdmittedVec::new(HeapClass::Procfs);
        regions
            .try_reserve_exact(count)
            .map_err(|_| FsError::NoMem)?;
        for (&start, &entry) in mm.mmap_regions.iter().take(max_entries) {
            let file_meta = mm
                .file_regions
                .get(&start)
                .map(|r| (r.file_offset, r.backing.dev_ino()));
            regions
                .push_reserved((start, entry.raw(), file_meta))
                .map_err(|_| FsError::NoMem)?;
        }
        let heap = snapshot_brk_heap_range(mm.brk_start, mm.brk);
        let stack = snapshot_user_stack_range(
            mm.stack_floor_committed,
            mm.stack_top,
            proc.user_stack.map(|s| s.as_u64()),
        );
        Ok::<_, FsError>((regions, heap, stack))
    })??;

    // Reserve proportionally to actual VMA count instead of eagerly reserving
    // `max_output` so 1x `HeapClass::Procfs` (512 KiB) never OOMs on small reads.
    let initial_cap = regions
        .len()
        .saturating_add(usize::from(heap_range.is_some()))
        .saturating_mul(80)
        .saturating_add(256)
        .min(max_output + 128);
    let mut result = AdmittedString::new(HeapClass::Procfs);
    result
        .try_reserve(initial_cap)
        .map_err(|_| FsError::NoMem)?;
    let mut entries = 0usize;
    let mut truncated = false;
    let mut heap_pending = heap_range;
    let mmap_budget = max_output.saturating_sub(MAPS_STACK_RESERVE);

    for &(start, size, file_meta) in &regions {
        if let Some((heap_lo, heap_hi)) = heap_pending {
            if heap_lo <= start as u64 {
                if entries >= max_entries || result.len() > mmap_budget {
                    truncated = true;
                    break;
                }
                let before = result.len();
                format_maps_heap_line(&mut result, heap_lo, heap_hi)?;
                if result.len() > mmap_budget {
                    result.truncate(before);
                    truncated = true;
                    break;
                }
                entries += 1;
                heap_pending = None;
            }
        }
        if entries >= max_entries || result.len() > mmap_budget {
            truncated = true;
            break;
        }
        let before = result.len();
        format_maps_vma_line(&mut result, start, size, file_meta)?;
        if result.len() > mmap_budget {
            result.truncate(before);
            truncated = true;
            break;
        }
        entries += 1;
    }

    if !truncated {
        if let Some((heap_lo, heap_hi)) = heap_pending {
            if entries >= max_entries || result.len() > mmap_budget {
                truncated = true;
            } else {
                let before = result.len();
                format_maps_heap_line(&mut result, heap_lo, heap_hi)?;
                if result.len() > mmap_budget {
                    result.truncate(before);
                    truncated = true;
                }
            }
        }
    }

    if let Some((stack_bottom, stack_top)) = stack_range {
        let before = result.len();
        write!(
            &mut result,
            "{:016x}-{:016x} rw-p 00000000 00:00 0    [stack]\n",
            stack_bottom, stack_top
        )
        .map_err(|_| FsError::NoMem)?;
        if result.len() > max_output {
            result.truncate(before);
            truncated = true;
        }
    }

    if result.is_empty() && !truncated {
        result
            .try_push_str("0000000000400000-0000000000401000 r-xp 00000000 00:00 0    [code]\n")
            .map_err(|_| FsError::NoMem)?;
    }

    if truncated {
        result
            .try_push_str("... (truncated)\n")
            .map_err(|_| FsError::NoMem)?;
    }

    Ok(result)
}

/// Maximum byte budget for `/proc/[pid]/smaps` output.
const MAX_SMAPS_OUTPUT: usize = 128 * 1024;

/// Generate `/proc/[pid]/fdinfo/<fd>` content.
///
/// Authorized via `PTRACE_MODE_READ_FSCREDS` + LSM `hook_ptrace(..., READ)`.
/// Reads `FileHandle` offset lock-free via `SharedFileOffset::load_lockfree()`
/// (avoiding `PCB -> files -> SharedFileOffset` inversion / self-deadlock), and
/// clones non-`FileHandle` descriptors so `status_flags()` runs outside all
/// process/files locks.
fn generate_fdinfo(identity: &ProcIdentity, fd: u32) -> Result<AdmittedString, FsError> {
    enum FdInfoSnap {
        VfsFile {
            pos: u64,
            flags: u32,
            mnt_id: u64,
            ino: u64,
        },
        Foreign {
            fd_clone: Option<FileDescriptor>,
            cloexec_bit: u32,
        },
    }

    let snap = authorize_proc_ptrace_read(identity, |target| {
        let files = target.files.lock();
        let fd_key = fd as i32;
        let fd_obj = files.fd_table.get(&fd_key).ok_or(FsError::NotFound)?;
        let cloexec_bit: u32 = if files.cloexec_fds.contains(&fd_key) {
            0o2000000 // Linux O_CLOEXEC
        } else {
            0
        };
        if let Some(fh) = fd_obj.as_any().downcast_ref::<crate::traits::FileHandle>() {
            Ok(FdInfoSnap::VfsFile {
                pos: fh.offset.load_lockfree(),
                flags: fh.flags().0 | cloexec_bit,
                mnt_id: fh.mount_id(),
                ino: fh.inode.ino(),
            })
        } else {
            Ok(FdInfoSnap::Foreign {
                fd_clone: fd_obj.try_clone().ok(),
                cloexec_bit,
            })
        }
    })??;

    let (pos, flags, mnt_id, ino) = match snap {
        FdInfoSnap::VfsFile {
            pos,
            flags,
            mnt_id,
            ino,
        } => (pos, flags, mnt_id, ino),
        FdInfoSnap::Foreign {
            fd_clone,
            cloexec_bit,
        } => {
            let base_flags = fd_clone
                .as_ref()
                .and_then(|d| d.status_flags().ok())
                .unwrap_or(0);
            (0u64, base_flags | cloexec_bit, 0u64, 0u64)
        }
    };

    let mut out = AdmittedString::new(HeapClass::Procfs);
    write!(
        &mut out,
        "pos:\t{}\nflags:\t0{:o}\nmnt_id:\t{}\nino:\t{}\n",
        pos, flags, mnt_id, ino
    )
    .map_err(|_| FsError::NoMem)?;
    Ok(out)
}

/// Format Linux `VmFlags:` tokens corresponding to a 4-byte `rwxp`/`rwxs` string.
fn write_vm_flags(
    out: &mut AdmittedString,
    perms: &[u8; 4],
    madv_flags: u8,
    is_mlocked: bool,
) -> Result<(), FsError> {
    out.try_push_str("VmFlags:").map_err(|_| FsError::NoMem)?;
    if perms[0] == b'r' {
        out.try_push_str(" rd").map_err(|_| FsError::NoMem)?;
    }
    if perms[1] == b'w' {
        out.try_push_str(" wr").map_err(|_| FsError::NoMem)?;
    }
    if perms[2] == b'x' {
        out.try_push_str(" ex").map_err(|_| FsError::NoMem)?;
    }
    if perms[3] == b's' {
        out.try_push_str(" sh mr mw me ms")
            .map_err(|_| FsError::NoMem)?;
    } else {
        out.try_push_str(" mr mw me").map_err(|_| FsError::NoMem)?;
    }
    if is_mlocked {
        out.try_push_str(" lo").map_err(|_| FsError::NoMem)?;
    }
    if (madv_flags & kernel_core::VMA_MADV_DONTFORK) != 0 {
        out.try_push_str(" dc").map_err(|_| FsError::NoMem)?;
    }
    if (madv_flags & kernel_core::VMA_MADV_DONTDUMP) != 0 {
        out.try_push_str(" dd").map_err(|_| FsError::NoMem)?;
    }
    if (madv_flags & kernel_core::VMA_MADV_WIPEONFORK) != 0 {
        out.try_push_str(" wf").map_err(|_| FsError::NoMem)?;
    }
    if (madv_flags & kernel_core::VMA_FLAG_GROWSDOWN) != 0 {
        out.try_push_str(" gd").map_err(|_| FsError::NoMem)?;
    }
    out.try_push_str("\n").map_err(|_| FsError::NoMem)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn format_smaps_entry(
    out: &mut AdmittedString,
    start: u64,
    end: u64,
    perms: [u8; 4],
    is_prot_none: bool,
    madv_flags: u8,
    is_mlocked: bool,
    file_meta: Option<(u64, (u64, u64))>,
    label: Option<&str>,
) -> Result<(), FsError> {
    let perms_str = core::str::from_utf8(&perms).unwrap_or("rw-p");
    if let Some((file_off, (dev, ino))) = file_meta {
        write!(
            out,
            "{:016x}-{:016x} {} {:08x} {:02x}:{:02x} {}    [file]\n",
            start,
            end,
            perms_str,
            file_off,
            (dev >> 8) & 0xff,
            dev & 0xff,
            ino
        )
        .map_err(|_| FsError::NoMem)?;
    } else {
        let tag = label.unwrap_or("[anon]");
        write!(
            out,
            "{:016x}-{:016x} {} 00000000 00:00 0    {}\n",
            start, end, perms_str, tag
        )
        .map_err(|_| FsError::NoMem)?;
    }
    let size_kb = end.saturating_sub(start) / 1024;
    let rss_kb = if is_prot_none { 0 } else { size_kb };
    let is_shared = perms[3] == b's';
    let is_writable = perms[1] == b'w';
    let is_anon = file_meta.is_none();
    let shared_clean = if is_shared && !is_writable { rss_kb } else { 0 };
    let shared_dirty = if is_shared && is_writable { rss_kb } else { 0 };
    let private_clean = if !is_shared && !is_writable {
        rss_kb
    } else {
        0
    };
    let private_dirty = if !is_shared && is_writable { rss_kb } else { 0 };
    let anon_kb = if is_anon { rss_kb } else { 0 };
    write!(
        out,
        "Size:           {:8} kB\n\
         KernelPageSize:        4 kB\n\
         MMUPageSize:           4 kB\n\
         Rss:            {:8} kB\n\
         Pss:            {:8} kB\n\
         Shared_Clean:   {:8} kB\n\
         Shared_Dirty:   {:8} kB\n\
         Private_Clean:  {:8} kB\n\
         Private_Dirty:  {:8} kB\n\
         Referenced:     {:8} kB\n\
         Anonymous:      {:8} kB\n\
         Swap:                  0 kB\n",
        size_kb,
        rss_kb,
        rss_kb,
        shared_clean,
        shared_dirty,
        private_clean,
        private_dirty,
        rss_kb,
        anon_kb,
    )
    .map_err(|_| FsError::NoMem)?;
    write_vm_flags(out, &perms, madv_flags, is_mlocked)?;
    Ok(())
}

/// Generate `/proc/[pid]/smaps` content in Linux format, authorized via
/// `PTRACE_MODE_READ_FSCREDS` + LSM `hook_ptrace(..., READ)`.
fn generate_smaps(identity: &ProcIdentity) -> Result<AdmittedString, FsError> {
    let max_entries = runtime_max_maps_entries();
    let max_smaps_output = runtime_max_smaps_output();
    let (regions, heap_range, user_stack) = authorize_proc_ptrace_read(identity, |proc| {
        let mm = proc.mm.lock();
        let count = mm.mmap_regions.len().min(max_entries);
        let mut regions = AdmittedVec::new(HeapClass::Procfs);
        regions
            .try_reserve_exact(count)
            .map_err(|_| FsError::NoMem)?;
        for (&start, &entry) in mm.mmap_regions.iter().take(max_entries) {
            let file_meta = mm
                .file_regions
                .get(&start)
                .map(|r| (r.file_offset, r.backing.dev_ino()));
            let madv_flags = mm.query_madv_flags(start);
            regions
                .push_reserved((start, entry.raw(), file_meta, madv_flags))
                .map_err(|_| FsError::NoMem)?;
        }
        let heap = snapshot_brk_heap_range(mm.brk_start, mm.brk).map(|(lo, hi)| {
            (
                lo,
                hi,
                range_madv_flags_union(&mm, lo as usize, hi as usize),
            )
        });
        let stack = snapshot_user_stack_range(
            mm.stack_floor_committed,
            mm.stack_top,
            proc.user_stack.map(|s| s.as_u64()),
        )
        .map(|(lo, hi)| {
            (
                lo,
                hi,
                range_madv_flags_union(&mm, lo as usize, hi as usize),
            )
        });
        Ok::<_, FsError>((regions, heap, stack))
    })??;

    let mut result = AdmittedString::new(HeapClass::Procfs);
    result.try_reserve(16 * 1024).map_err(|_| FsError::NoMem)?;
    let mut entries = 0usize;
    let mut truncated = false;
    let mut heap_pending = heap_range;

    for &(start, raw, file_meta, madv_flags) in &regions {
        if let Some((heap_lo, heap_hi, heap_madv)) = heap_pending {
            if heap_lo <= start as u64 {
                if entries >= max_entries || result.len() > max_smaps_output {
                    truncated = true;
                    break;
                }
                let before = result.len();
                format_smaps_entry(
                    &mut result,
                    heap_lo,
                    heap_hi,
                    *b"rw-p",
                    false,
                    heap_madv,
                    false,
                    None,
                    Some("[heap]"),
                )?;
                if result.len() > max_smaps_output {
                    result.truncate(before);
                    truncated = true;
                    break;
                }
                entries += 1;
                heap_pending = None;
            }
        }
        if entries >= max_entries || result.len() > max_smaps_output {
            truncated = true;
            break;
        }
        let end = start.saturating_add(raw & !0xfff);
        let flags = raw & 0xfff;
        let perms = kernel_core::mmap_flags_to_perms(flags);
        let is_prot_none = (flags & (1 << 2)) != 0;
        let is_mlocked = (flags & (1 << 10)) != 0;
        let before = result.len();
        format_smaps_entry(
            &mut result,
            start as u64,
            end as u64,
            perms,
            is_prot_none,
            madv_flags,
            is_mlocked,
            file_meta,
            None,
        )?;
        if result.len() > max_smaps_output {
            result.truncate(before);
            truncated = true;
            break;
        }
        entries += 1;
    }

    if !truncated {
        if let Some((heap_lo, heap_hi, heap_madv)) = heap_pending {
            if entries < max_entries {
                let before = result.len();
                format_smaps_entry(
                    &mut result,
                    heap_lo,
                    heap_hi,
                    *b"rw-p",
                    false,
                    heap_madv,
                    false,
                    None,
                    Some("[heap]"),
                )?;
                if result.len() > max_smaps_output {
                    result.truncate(before);
                    truncated = true;
                } else {
                    entries += 1;
                }
            } else {
                truncated = true;
            }
        }
    }

    if !truncated {
        if let Some((stack_bottom, stack_top, stack_madv)) = user_stack {
            if entries < max_entries {
                let before = result.len();
                format_smaps_entry(
                    &mut result,
                    stack_bottom,
                    stack_top,
                    *b"rw-p",
                    false,
                    stack_madv,
                    false,
                    None,
                    Some("[stack]"),
                )?;
                if result.len() > max_smaps_output {
                    result.truncate(before);
                    truncated = true;
                }
            } else {
                truncated = true;
            }
        }
    }

    if result.is_empty() && !truncated {
        format_smaps_entry(
            &mut result,
            0x0040_0000,
            0x0040_1000,
            *b"r-xp",
            false,
            0,
            false,
            None,
            Some("[code]"),
        )?;
    }

    if truncated {
        result
            .try_push_str("... (truncated)\n")
            .map_err(|_| FsError::NoMem)?;
    }

    Ok(result)
}

/// Generate `/proc/[pid]/cgroup` content (cgroup v2 unified hierarchy `0::<path>\n`),
/// relative to the reader's cgroup namespace root.
fn generate_cgroup(bound: &BoundProcess) -> Result<AdmittedString, FsError> {
    // Snapshot reader's cgroup namespace root first (never nest two PCB locks).
    let reader_root_id = process::current_pid()
        .and_then(|cpid| {
            let table = PROCESS_TABLE.read();
            table.get(cpid).and_then(|s| s.as_ref()).cloned()
        })
        .map(|caller| caller.lock().cgroup_ns.root_cgroup_id());

    let (target_cgroup_id, target_root_id) = {
        let p = bound.lock();
        (p.cgroup_id, p.cgroup_ns.root_cgroup_id())
    };
    let root_id = reader_root_id.unwrap_or(target_root_id);

    let mut out = AdmittedString::new(HeapClass::Procfs);
    out.try_push_str("0::").map_err(|_| FsError::NoMem)?;

    if target_cgroup_id == root_id {
        out.try_push_str("/\n").map_err(|_| FsError::NoMem)?;
        return Ok(out);
    }

    // Collect path components from target up to root_id (or global root 0).
    let mut components: AdmittedVec<u64> = AdmittedVec::new(HeapClass::Procfs);
    let mut cur = kernel_core::cgroup::lookup_cgroup(target_cgroup_id);
    let mut reached_ns_root = false;
    for _ in 0..64 {
        let Some(node) = cur else {
            break;
        };
        let id = node.id();
        if id == root_id {
            reached_ns_root = true;
            break;
        }
        if id != 0 {
            components.try_push(id).map_err(|_| FsError::NoMem)?;
        }
        cur = node.parent();
    }

    if !reached_ns_root && root_id != 0 {
        // Target sits outside the reader's cgroup namespace subtree; emit `/..`
        // steps from reader's cgroup_ns root up to global root, then down.
        let mut rcur = kernel_core::cgroup::lookup_cgroup(root_id);
        for _ in 0..64 {
            let Some(node) = rcur else {
                break;
            };
            if node.id() == 0 {
                break;
            }
            out.try_push_str("/..").map_err(|_| FsError::NoMem)?;
            rcur = node.parent();
        }
    }

    if components.is_empty() {
        if out.as_str() == "0::" {
            out.try_push_str("/").map_err(|_| FsError::NoMem)?;
        }
    } else {
        for &id in components.iter().rev() {
            if let Some(named) = crate::cgroupfs::lookup_cgroup_name(id)? {
                out.try_push_str("/").map_err(|_| FsError::NoMem)?;
                out.try_push_str(named.as_str())
                    .map_err(|_| FsError::NoMem)?;
            } else {
                write!(&mut out, "/{}", id).map_err(|_| FsError::NoMem)?;
            }
        }
    }
    out.try_push_str("\n").map_err(|_| FsError::NoMem)?;
    Ok(out)
}

/// Generate `/proc/[pid]/limits` content in Linux `proc_pid_limits` table format.
fn generate_limits(bound: &BoundProcess) -> Result<AdmittedString, FsError> {
    const LIMIT_DESCRIPTORS: [(&str, &str); kernel_core::process::RLIMIT_NLIMITS] = [
        ("Max cpu time", "seconds"),
        ("Max file size", "bytes"),
        ("Max data size", "bytes"),
        ("Max stack size", "bytes"),
        ("Max core file size", "bytes"),
        ("Max resident set", "bytes"),
        ("Max processes", "processes"),
        ("Max open files", "files"),
        ("Max locked memory", "bytes"),
        ("Max address space", "bytes"),
        ("Max file locks", "locks"),
        ("Max pending signals", "signals"),
        ("Max msgqueue size", "bytes"),
        ("Max nice priority", ""),
        ("Max realtime priority", ""),
        ("Max realtime timeout", "us"),
    ];

    let rlimits = {
        let p = bound.lock();
        p.effective_rlimits()
    };

    let mut out = AdmittedString::new(HeapClass::Procfs);
    out.try_reserve(1600).map_err(|_| FsError::NoMem)?;
    out.try_push_str(
        "Limit                     Soft Limit           Hard Limit           Units     \n",
    )
    .map_err(|_| FsError::NoMem)?;

    for (idx, (name, units)) in LIMIT_DESCRIPTORS.iter().enumerate() {
        let rl = rlimits[idx];
        write!(&mut out, "{:<25} ", name).map_err(|_| FsError::NoMem)?;
        if rl.rlim_cur == kernel_core::process::RLIM_INFINITY {
            write!(&mut out, "{:<20} ", "unlimited").map_err(|_| FsError::NoMem)?;
        } else {
            write!(&mut out, "{:<20} ", rl.rlim_cur).map_err(|_| FsError::NoMem)?;
        }
        if rl.rlim_max == kernel_core::process::RLIM_INFINITY {
            write!(&mut out, "{:<20} ", "unlimited").map_err(|_| FsError::NoMem)?;
        } else {
            write!(&mut out, "{:<20} ", rl.rlim_max).map_err(|_| FsError::NoMem)?;
        }
        write!(&mut out, "{:<10}\n", units).map_err(|_| FsError::NoMem)?;
    }

    Ok(out)
}

/// Generate /proc/meminfo content
///
/// Shows real memory statistics from the buddy allocator and page cache.
/// When the calling process is in a non-root cgroup with a
/// configured memory.max, returns cgroup-relative totals instead of
/// host-global physical memory stats.  This prevents namespaced containers
/// from fingerprinting the host or detecting co-residency.
fn generate_meminfo() -> Result<AdmittedString, FsError> {
    // Virtualize for cgroup-limited containers.
    if let Some(cgroup_id) = process::current_cgroup_id() {
        if cgroup_id != 0 {
            if let Some(cgroup) = kernel_core::cgroup::lookup_cgroup(cgroup_id) {
                let limits = cgroup.limits();
                if let Some(memory_max) = limits.memory_max {
                    // Treat u64::MAX as "no limit" (Linux cgroup2 "max" semantics).
                    if memory_max != u64::MAX {
                        let snap = cgroup.get_stats();
                        let memory_current = snap.memory_current;

                        let total_kb = (memory_max / 1024) as usize;
                        let used_kb = (memory_current / 1024) as usize;
                        let free_kb = (memory_max.saturating_sub(memory_current) / 1024) as usize;

                        return try_format_content(format_args!(
                            "MemTotal:       {:8} kB\n\
                             MemFree:        {:8} kB\n\
                             MemAvailable:   {:8} kB\n\
                             Buffers:        {:8} kB\n\
                             Cached:         {:8} kB\n\
                             SwapTotal:      {:8} kB\n\
                             SwapFree:       {:8} kB\n\
                             Active:         {:8} kB\n\
                             Inactive:       {:8} kB\n\
                             Dirty:          {:8} kB\n\
                             KernelHeap:     {:8} kB\n",
                            total_kb,
                            free_kb,
                            free_kb, // MemAvailable ~= MemFree in cgroup view
                            0,       // Buffers: not tracked per-cgroup
                            0,       // Cached: not tracked per-cgroup
                            0,       // SwapTotal
                            0,       // SwapFree
                            used_kb, // Active ~= memory.current
                            0,       // Inactive
                            0,       // Dirty
                            0,       // KernelHeap: host-global, not exposed
                        ));
                    }
                }
            }
        }
    }

    // Root cgroup or no memory limit: show host-global stats (original behavior).
    let mem_stats = FrameAllocator::new().stats();
    let cache_stats = PAGE_CACHE.stats();

    // Convert pages to KB (4KB pages)
    let total_kb = mem_stats.total_physical_pages * 4;
    let free_kb = mem_stats.free_physical_pages * 4;
    // Match /proc/vmstat. Cached pages already belong to one of the file LRUs.
    let vm = mm::reclaim::vmstat_snapshot();
    let active_kb = vm
        .nr_active_anon
        .saturating_add(vm.nr_active_file)
        .saturating_mul(4);
    let inactive_kb = vm
        .nr_inactive_anon
        .saturating_add(vm.nr_inactive_file)
        .saturating_mul(4);
    let cached_kb = cache_stats.nr_pages as usize * 4;
    let buffers_kb = cache_stats.nr_dirty as usize * 4;
    let available_kb = free_kb + cached_kb;
    let (swap_total_kb, swap_used_kb) = kernel_core::swap::swap_stats_kb();
    let swap_free_kb = swap_total_kb.saturating_sub(swap_used_kb);
    let hp = mm::hugetlb::pool_stats(mm::hugetlb::HugePageSize::Size2M);

    try_format_content(format_args!(
        "MemTotal:       {:8} kB\n\
         MemFree:        {:8} kB\n\
         MemAvailable:   {:8} kB\n\
         Buffers:        {:8} kB\n\
         Cached:         {:8} kB\n\
         SwapTotal:      {:8} kB\n\
         SwapFree:       {:8} kB\n\
         Active:         {:8} kB\n\
         Inactive:       {:8} kB\n\
         Dirty:          {:8} kB\n\
         KernelHeap:     {:8} kB\n\
         HugePages_Total: {:7}\n\
         HugePages_Free:  {:7}\n\
         HugePages_Rsvd:  {:7}\n\
         HugePages_Surp:  {:7}\n\
         Hugepagesize:       2048 kB\n",
        total_kb,
        free_kb,
        available_kb,
        buffers_kb,
        cached_kb,
        swap_total_kb,
        swap_free_kb,
        active_kb,
        inactive_kb,
        buffers_kb, // Dirty = dirty pages in cache
        mem_stats.heap_used_bytes / 1024,
        hp.total,
        hp.free,
        hp.reserved,
        hp.surplus,
    ))
}

/// Probe architectural x86-64 CPUID feature flags actually usable by Ring-3
/// (gating AVX/AVX2/FMA on kernel-enabled `XCR0`, and omitting unenabled AVX-512
/// or FSGSBASE bits). Uses a fixed static buffer so it is zero-allocation and
/// 100% fallible-lint clean.
fn detect_cpuinfo_flags() -> &'static str {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        static FLAGS_ONCE: spin::Once<([u8; 512], usize)> = spin::Once::new();
        let (buf, len) = FLAGS_ONCE.call_once(|| {
            let mut out = [0u8; 512];
            let mut pos = 0usize;
            let mut push = |tok: &str| {
                let b = tok.as_bytes();
                let need = if pos == 0 { b.len() } else { b.len() + 1 };
                if pos + need <= out.len() {
                    if pos != 0 {
                        out[pos] = b' ';
                        pos += 1;
                    }
                    out[pos..pos + b.len()].copy_from_slice(b);
                    pos += b.len();
                }
            };
            push("fpu vme de pse tsc msr pae mce cx8");
            #[allow(unused_unsafe)]
            let (cpuid1, leaf7, ext1) = unsafe {
                let cpuid1 = core::arch::x86_64::__cpuid(1);
                let max_leaf = core::arch::x86_64::__cpuid(0).eax;
                let leaf7 = if max_leaf >= 7 {
                    Some(core::arch::x86_64::__cpuid_count(7, 0))
                } else {
                    None
                };
                let ext_max = core::arch::x86_64::__cpuid(0x8000_0000).eax;
                let ext1 = if ext_max >= 0x8000_0001 {
                    Some(core::arch::x86_64::__cpuid(0x8000_0001))
                } else {
                    None
                };
                (cpuid1, leaf7, ext1)
            };
            let xcr0 = kernel_core::fpu::xcr0_mask();
            let avx_usable = (xcr0 & kernel_core::fpu::XCR0_AVX) != 0;
            if (cpuid1.edx & (1 << 9)) != 0 {
                push("apic");
            }
            if (cpuid1.edx & (1 << 15)) != 0 {
                push("cmov");
            }
            if (cpuid1.edx & (1 << 19)) != 0 {
                push("clflush");
            }
            if (cpuid1.edx & (1 << 23)) != 0 {
                push("mmx");
            }
            if (cpuid1.edx & (1 << 24)) != 0 {
                push("fxsr");
            }
            if (cpuid1.edx & (1 << 25)) != 0 {
                push("sse");
            }
            if (cpuid1.edx & (1 << 26)) != 0 {
                push("sse2");
            }
            if (cpuid1.ecx & (1 << 0)) != 0 {
                push("pni");
            }
            if (cpuid1.ecx & (1 << 1)) != 0 {
                push("pclmulqdq");
            }
            if (cpuid1.ecx & (1 << 9)) != 0 {
                push("ssse3");
            }
            if avx_usable && (cpuid1.ecx & (1 << 12)) != 0 {
                push("fma");
            }
            if (cpuid1.ecx & (1 << 13)) != 0 {
                push("cx16");
            }
            if (cpuid1.ecx & (1 << 19)) != 0 {
                push("sse4_1");
            }
            if (cpuid1.ecx & (1 << 20)) != 0 {
                push("sse4_2");
            }
            if (cpuid1.ecx & (1 << 22)) != 0 {
                push("movbe");
            }
            if (cpuid1.ecx & (1 << 23)) != 0 {
                push("popcnt");
            }
            if (cpuid1.ecx & (1 << 25)) != 0 {
                push("aes");
            }
            if xcr0 != 0 && (cpuid1.ecx & (1 << 26)) != 0 {
                push("xsave");
            }
            if avx_usable && (cpuid1.ecx & (1 << 28)) != 0 {
                push("avx");
            }
            if avx_usable && (cpuid1.ecx & (1 << 29)) != 0 {
                push("f16c");
            }
            if (cpuid1.ecx & (1 << 30)) != 0 {
                push("rdrand");
            }
            if let Some(l7) = leaf7 {
                if (l7.ebx & (1 << 3)) != 0 {
                    push("bmi1");
                }
                if avx_usable && (l7.ebx & (1 << 5)) != 0 {
                    push("avx2");
                }
                if (l7.ebx & (1 << 7)) != 0 {
                    push("smep");
                }
                if (l7.ebx & (1 << 8)) != 0 {
                    push("bmi2");
                }
                if (l7.ebx & (1 << 18)) != 0 {
                    push("rdseed");
                }
                if (l7.ebx & (1 << 19)) != 0 {
                    push("adx");
                }
                if (l7.ebx & (1 << 20)) != 0 {
                    push("smap");
                }
                if (l7.ebx & (1 << 29)) != 0 {
                    push("sha_ni");
                }
                if (l7.ecx & (1 << 2)) != 0 {
                    push("umip");
                }
            }
            if let Some(e1) = ext1 {
                if (e1.edx & (1 << 11)) != 0 {
                    push("syscall");
                }
                if (e1.edx & (1 << 20)) != 0 {
                    push("nx");
                }
                if (e1.edx & (1 << 27)) != 0 {
                    push("rdtscp");
                }
                if (e1.edx & (1 << 29)) != 0 {
                    push("lm");
                }
                if (e1.ecx & (1 << 0)) != 0 {
                    push("lahf_lm");
                }
                if (e1.ecx & (1 << 5)) != 0 {
                    push("abm");
                }
            }
            (out, pos)
        });
        core::str::from_utf8(&buf[..*len]).unwrap_or("fpu vme de pse tsc msr pae mce cx8")
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        "fpu vme de pse tsc msr pae mce cx8 sse sse2 syscall nx lm"
    }
}

/// Generate /proc/cpuinfo content
fn generate_cpuinfo() -> Result<AdmittedString, FsError> {
    let online_mask = kernel_core::online_cpu_mask();
    let cpu_count = (online_mask.count_ones() as usize).max(1);
    let flags = detect_cpuinfo_flags();
    let mut out = AdmittedString::new(HeapClass::Procfs);
    for cpu_id in 0..cpu_count {
        let mut id_buf = [0u8; 12];
        let id_str = format_u32_decimal(cpu_id as u32, &mut id_buf);
        out.try_push_str("processor\t: ")
            .map_err(|_| FsError::NoMem)?;
        out.try_push_str(id_str).map_err(|_| FsError::NoMem)?;
        out.try_push_str(
            "\nvendor_id\t: Zero-OS\n\
             cpu family\t: 6\n\
             model\t\t: 0\n\
             model name\t: Zero-OS Virtual CPU\n\
             stepping\t: 0\n\
             cpu MHz\t\t: 1000.000\n\
             cache size\t: 0 KB\n\
             flags\t\t: ",
        )
        .map_err(|_| FsError::NoMem)?;
        out.try_push_str(flags).map_err(|_| FsError::NoMem)?;
        out.try_push_str("\nbogomips\t: 2000.00\n\n")
            .map_err(|_| FsError::NoMem)?;
    }
    Ok(out)
}

#[inline]
fn format_u32_decimal<const N: usize>(mut n: u32, buf: &mut [u8; N]) -> &str {
    const { assert!(N >= 10) };
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    core::str::from_utf8(&buf[i..]).unwrap_or("0")
}

/// Generate /proc/uptime content
///
/// Only uptime follows the time namespace. Idle time is summed over the CPUs.
/// Format: uptime_seconds idle_seconds
fn generate_uptime() -> Result<AdmittedString, FsError> {
    let uptime = time::current_boottime_ns();
    let uptime_secs = uptime / 1_000_000_000;
    let uptime_frac = (uptime % 1_000_000_000) / 10_000_000;

    // Sum idle milliseconds across all online CPUs (matching Linux /proc/uptime).
    let mut online_mask = process::sched_online_cpu_mask();
    if online_mask == 0 {
        online_mask = 1u64;
    }
    let mut total_idle_ms = 0u64;
    while online_mask != 0 {
        let cpu = online_mask.trailing_zeros() as usize;
        online_mask &= online_mask - 1;
        total_idle_ms = total_idle_ms.saturating_add(process::cpu_time_stats(cpu).idle_ticks);
    }
    let idle_secs = total_idle_ms / 1000;
    let idle_frac = (total_idle_ms % 1000) / 10;

    try_format_content(format_args!(
        "{}.{:02} {}.{:02}\n",
        uptime_secs, uptime_frac, idle_secs, idle_frac
    ))
}

#[cfg(test)]
mod id_map_tests {
    use super::*;
    use crate::HEAP_TEST_LOCK as TEST_LOCK;
    use alloc::string::ToString;
    use kernel_core::process::{Process, ProcessNameSnapshot};

    fn fixture() -> (ProcPidIdMapInode, ProcessArc) {
        let process = Process::try_new_pcb(
            1,
            0,
            ProcessNameSnapshot::from_parts("r188-id-map", ""),
            120,
        )
        .expect("id-map inode process fixture");
        let inode = ProcPidIdMapInode {
            fs_id: 1,
            identity: ProcIdentity {
                process: Arc::downgrade(&process),
                pid: 1,
                generation: 1,
                display_pid: 1,
                viewer_ns: None,
                pinned_mount_ns: false,
                id_map_parent: None,
            },
            kind: IdMapKind::Uid,
            _heap_charge: None,
        };
        (inode, process)
    }

    #[test]
    fn id_map_write_is_single_bounded_record() {
        // The PCB fixture changes CoreProcess charges observed by VFS lifetime tests.
        let _serial = TEST_LOCK.lock();
        let (inode, _process) = fixture();
        assert_eq!(inode.write_at(1, b"0 1000 1\n"), Err(FsError::Invalid));
        assert_eq!(inode.write_at(0, &[]), Err(FsError::Invalid));
        let oversized = alloc::vec![b'0'; user_namespace::MAX_MAPPING_TEXT_BYTES + 1];
        assert_eq!(inode.write_at(0, &oversized), Err(FsError::Invalid));
        // Dynamic procfs inodes expose their process generation to Landlock so
        // PID reuse cannot match a rule pinned to an earlier process instance.
        assert_eq!(inode.landlock_generation(), Some(inode.identity.generation));
        let mut recycled_identity = inode.identity.clone();
        recycled_identity.generation = recycled_identity.generation.wrapping_add(1);
        let dir_old = ProcPidDirInode {
            fs_id: inode.fs_id,
            identity: inode.identity.clone(),
            _heap_charge: None,
        };
        let dir_new = ProcPidDirInode {
            fs_id: inode.fs_id,
            identity: recycled_identity,
            _heap_charge: None,
        };
        assert_eq!(dir_old.ino(), dir_new.ino());
        assert_ne!(dir_old.landlock_generation(), dir_new.landlock_generation());
    }

    #[test]
    fn direct_parent_can_publish_unmapped_child_maps() {
        let _serial = TEST_LOCK.lock();
        let root_user_ns = user_namespace::root_user_namespace();
        let child_user_ns =
            user_namespace::UserNamespace::new_child(root_user_ns.clone()).expect("child ns");

        // Pick a small group of currently-unused table slots so this hosted
        // regression can coexist with a boot fixture that may already have an
        // init task at PID 1.
        let (parent_pid, target_pid, other_pid) = {
            let table = PROCESS_TABLE.read();
            let mut found = None;
            for parent_pid in 64..(64 + 256) {
                let target_pid = parent_pid + 1;
                let other_pid = parent_pid + 2;
                if table.get(parent_pid).is_none_or(Option::is_none)
                    && table.get(target_pid).is_none_or(Option::is_none)
                    && table.get(other_pid).is_none_or(Option::is_none)
                {
                    found = Some((parent_pid, target_pid, other_pid));
                    break;
                }
            }
            found.expect("free process-table slots for id-map regression")
        };

        let parent = Process::try_new_pcb(
            parent_pid,
            0,
            ProcessNameSnapshot::from_parts("r188-map-parent", ""),
            120,
        )
        .expect("parent pcb");
        let target = Process::try_new_pcb(
            target_pid,
            parent_pid,
            ProcessNameSnapshot::from_parts("r188-map-target", ""),
            120,
        )
        .expect("target pcb");
        let other = Process::try_new_pcb(
            other_pid,
            0,
            ProcessNameSnapshot::from_parts("r188-map-other", ""),
            120,
        )
        .expect("other pcb");

        {
            let mut parent_guard = parent.lock();
            parent_guard.state = ProcessState::Ready;
            parent_guard.user_ns = root_user_ns.clone();
            parent_guard.user_ns_for_children = root_user_ns.clone();
        }
        {
            let mut target_guard = target.lock();
            target_guard.state = ProcessState::Ready;
            target_guard.user_ns = child_user_ns.clone();
            target_guard.user_ns_for_children = child_user_ns.clone();
        }
        {
            let mut other_guard = other.lock();
            other_guard.state = ProcessState::Ready;
            other_guard.user_ns = root_user_ns.clone();
            other_guard.user_ns_for_children = root_user_ns.clone();
        }

        {
            let mut table = PROCESS_TABLE.lock();
            let needed = other_pid + 1;
            if table.len() < needed {
                let missing = needed - table.len();
                table
                    .try_reserve_exact(missing)
                    .expect("process-table test capacity");
                while table.len() < needed {
                    table
                        .push_reserved(None)
                        .expect("reserved process-table test slot");
                }
            }
            assert!(table[parent_pid].is_none());
            assert!(table[target_pid].is_none());
            assert!(table[other_pid].is_none());
            table[parent_pid] = Some(parent.clone());
            table[target_pid] = Some(target.clone());
            table[other_pid] = Some(other.clone());
        }

        process::set_current_pid(Some(parent_pid));
        let fs = ProcFs::try_new().expect("procfs fixture");
        let proc_root = fs.root_inode();
        let target_dir = fs
            .lookup(&proc_root, &target_pid.to_string())
            .expect("parent can bind child proc directory for map access");
        let uid_map = fs
            .lookup(&target_dir, "uid_map")
            .expect("uid_map lookup for direct parent");
        let gid_map = fs
            .lookup(&target_dir, "gid_map")
            .expect("gid_map lookup for direct parent");

        let uid_text = b"0 65534 1\n";
        assert_eq!(uid_map.write_at(0, uid_text), Ok(uid_text.len()));
        assert_eq!(uid_map.write_at(0, uid_text), Err(FsError::Busy));
        let mut rendered = [0u8; 32];
        let rendered_len = uid_map
            .read_at(0, &mut rendered)
            .expect("read published uid map");
        assert_eq!(&rendered[..rendered_len], uid_text);

        let gid_text = b"0 65534 1\n";
        // CVE-2014-8989: unprivileged gid_map write must fail until /proc/<pid>/setgroups
        // is set to "deny".
        assert_eq!(gid_map.write_at(0, gid_text), Err(FsError::PermDenied));
        let setgroups = fs
            .lookup(&target_dir, "setgroups")
            .expect("setgroups lookup for direct parent");
        assert_eq!(setgroups.write_at(0, b"deny\n"), Ok(5));
        assert_eq!(gid_map.write_at(0, gid_text), Ok(gid_text.len()));
        drop(setgroups);

        // A same-UID process is allowed to inspect an already-mapped file, but
        // it is not the target's creator and must not gain write authority.
        process::set_current_pid(Some(other_pid));
        assert_eq!(uid_map.write_at(0, uid_text), Err(FsError::PermDenied));

        process::set_current_pid(None);
        drop(uid_map);
        drop(gid_map);
        drop(target_dir);
        drop(proc_root);
        drop(fs);

        // Remove the exact Arc identities before dropping the local strong refs;
        // no PID slot is left pointing at a test process.
        let detached = {
            let mut table = PROCESS_TABLE.lock();
            (
                table[parent_pid].take(),
                table[target_pid].take(),
                table[other_pid].take(),
            )
        };
        drop(detached);
        drop(parent);
        drop(target);
        drop(other);
        drop(child_user_ns);
    }

    #[test]
    fn multi_extent_procfs_uid_gid_map_write_read_and_nested_parent_cap_helper() {
        let _serial = TEST_LOCK.lock();
        let root_user_ns = user_namespace::root_user_namespace();
        let parent_ns =
            user_namespace::UserNamespace::new_child(root_user_ns.clone()).expect("parent ns");
        parent_ns
            .set_uid_map_from_parent(
                alloc::vec![
                    user_namespace::UidGidMapping {
                        ns_id: 0,
                        host_id: 1000,
                        count: 1,
                    },
                    user_namespace::UidGidMapping {
                        ns_id: 1,
                        host_id: 100_000,
                        count: 65536,
                    },
                ],
                &root_user_ns,
                0,
                true,
                true,
            )
            .expect("seed parent uid_map");
        parent_ns
            .set_gid_map_from_parent(
                alloc::vec![
                    user_namespace::UidGidMapping {
                        ns_id: 0,
                        host_id: 1000,
                        count: 1,
                    },
                    user_namespace::UidGidMapping {
                        ns_id: 1,
                        host_id: 100_000,
                        count: 65536,
                    },
                ],
                &root_user_ns,
                0,
                true,
                true,
            )
            .expect("seed parent gid_map");
        let child_ns =
            user_namespace::UserNamespace::new_child(parent_ns.clone()).expect("child ns");

        let (helper_pid, target_pid, unpriv_sibling_pid) = {
            let table = PROCESS_TABLE.read();
            let mut found = None;
            for pid in 128..(128 + 256) {
                if table.get(pid).is_none_or(Option::is_none)
                    && table.get(pid + 1).is_none_or(Option::is_none)
                    && table.get(pid + 2).is_none_or(Option::is_none)
                {
                    found = Some((pid, pid + 1, pid + 2));
                    break;
                }
            }
            found.expect("free process slots")
        };

        // Helper is NOT the direct ppid of target (ppid = 0), simulating newuidmap/newgidmap
        // inside a non-root parent user namespace with CAP_SETUID + CAP_SETGID.
        let helper = Process::try_new_pcb(
            helper_pid,
            0,
            ProcessNameSnapshot::from_parts("newuidmap-helper", ""),
            120,
        )
        .expect("helper pcb");
        let target = Process::try_new_pcb(
            target_pid,
            0,
            ProcessNameSnapshot::from_parts("nested-target", ""),
            120,
        )
        .expect("target pcb");
        let unpriv = Process::try_new_pcb(
            unpriv_sibling_pid,
            0,
            ProcessNameSnapshot::from_parts("unpriv-sibling", ""),
            120,
        )
        .expect("unpriv pcb");

        {
            let mut g = helper.lock();
            g.state = ProcessState::Ready;
            g.user_ns = parent_ns.clone();
            g.user_ns_for_children = parent_ns.clone();
            g.shared_credentials().hosted_mutate_credentials(|c| {
                c.uid = 0;
                c.euid = 0;
                c.suid = 0;
                c.gid = 0;
                c.egid = 0;
                c.sgid = 0;
                c.cap_effective = (1u64 << kernel_core::process::CAP_SETUID)
                    | (1u64 << kernel_core::process::CAP_SETGID);
            });
        }
        {
            let mut g = target.lock();
            g.state = ProcessState::Ready;
            g.user_ns = child_ns.clone();
            g.user_ns_for_children = child_ns.clone();
        }
        {
            let mut g = unpriv.lock();
            g.state = ProcessState::Ready;
            g.user_ns = parent_ns.clone();
            g.user_ns_for_children = parent_ns.clone();
            g.shared_credentials().hosted_mutate_credentials(|c| {
                c.uid = 50;
                c.euid = 50;
                c.suid = 50;
                c.gid = 50;
                c.egid = 50;
                c.sgid = 50;
                c.cap_effective = 0;
            });
        }

        {
            let mut table = PROCESS_TABLE.lock();
            let needed = unpriv_sibling_pid + 1;
            if table.len() < needed {
                let missing = needed - table.len();
                table.try_reserve_exact(missing).expect("table reserve");
                while table.len() < needed {
                    table.push_reserved(None).expect("table push");
                }
            }
            table[helper_pid] = Some(helper.clone());
            table[target_pid] = Some(target.clone());
            table[unpriv_sibling_pid] = Some(unpriv.clone());
        }

        let fs = ProcFs::try_new().expect("procfs");
        let proc_root = fs.root_inode();

        // Unprivileged sibling without CAP_SETUID/CAP_SETGID cannot bind or write target's map.
        process::set_current_pid(Some(unpriv_sibling_pid));
        assert_eq!(
            fs.lookup(&proc_root, &target_pid.to_string()).err(),
            Some(FsError::PermDenied)
        );

        // Helper in parent_ns with CAP_SETUID/CAP_SETGID can write multi-extent uid_map & gid_map
        // spanning parent's adjacent extents [0..1) and [1..65537) without needing setgroups="deny".
        process::set_current_pid(Some(helper_pid));
        let target_dir = fs
            .lookup(&proc_root, &target_pid.to_string())
            .expect("helper binds target proc dir");
        let uid_map = fs.lookup(&target_dir, "uid_map").expect("uid_map");
        let gid_map = fs.lookup(&target_dir, "gid_map").expect("gid_map");
        assert_eq!(uid_map.stat().expect("stat uid_map").mode.perm, 0o666);
        assert_eq!(gid_map.stat().expect("stat gid_map").mode.perm, 0o666);

        let multi_map = b"100 100 500\n0 0 10\n";
        assert_eq!(uid_map.write_at(0, multi_map), Ok(multi_map.len()));
        assert_eq!(gid_map.write_at(0, multi_map), Ok(multi_map.len()));

        // Rendered output is sorted ascending by ns_id and translates through parent_ns to host.
        let mut buf = [0u8; 64];
        let n = uid_map.read_at(0, &mut buf).expect("read uid_map");
        assert_eq!(&buf[..n], b"0 0 10\n100 100 500\n");
        assert_eq!(child_ns.map_uid_from_ns(0), Some(1000));
        assert_eq!(child_ns.map_uid_from_ns(1), Some(100_000));
        assert_eq!(child_ns.map_uid_from_ns(100), Some(100_099));

        process::set_current_pid(None);
        drop(uid_map);
        drop(gid_map);
        drop(target_dir);
        drop(proc_root);
        drop(fs);
        let detached = {
            let mut table = PROCESS_TABLE.lock();
            (
                table[helper_pid].take(),
                table[target_pid].take(),
                table[unpriv_sibling_pid].take(),
            )
        };
        drop(detached);
        drop(helper);
        drop(target);
        drop(unpriv);
        drop(child_ns);
        drop(parent_ns);
    }
}

#[cfg(test)]
mod thread_listing_tests {
    use super::*;
    use crate::HEAP_TEST_LOCK as TEST_LOCK;
    use alloc::string::ToString;
    use alloc::vec::Vec;
    use kernel_core::process::{Process, ProcessNameSnapshot};

    fn member(tid: u32, leader: bool) -> TaskMember {
        TaskMember {
            tid,
            display_tid: tid,
            leader,
        }
    }

    #[test]
    fn task_listing_puts_the_leader_first() {
        let mut members = [member(3, false), member(5, true), member(7, false)];
        order_task_members(&mut members);
        let expected = [member(5, true), member(3, false), member(7, false)];
        assert_eq!(members, expected);
        // A leader already first, or no live leader: table order is kept.
        order_task_members(&mut members);
        assert_eq!(members, expected);
        let mut orphans = [member(3, false), member(7, false)];
        order_task_members(&mut orphans);
        assert_eq!(orphans, [member(3, false), member(7, false)]);
        // Only a leader is listed in the /proc root.
        assert!(is_thread_group_leader(5, 5));
        assert!(!is_thread_group_leader(6, 5));
        // Task-directory inode numbers never alias each other.
        assert_ne!(task_tid_dir_ino(5, 6), task_tid_dir_ino(6, 5));
        assert_ne!(task_dir_ino(5), task_tid_dir_ino(5, 5));
    }

    #[test]
    fn stat_line_reports_num_threads_as_field_20() {
        let mut line = String::new();
        write_stat_line(
            &mut line,
            &StatLine {
                pid: 6,
                comm: "worker",
                state: 'S',
                ppid: 1,
                pgrp: 5,
                session: 5,
                utime: 17,
                stime: 9,
                cutime: 4,
                cstime: 2,
                priority: 120,
                nice: -5,
                num_threads: 3,
                starttime: 42,
                vsize_bytes: 17 * 4096,
                rss_pages: 9,
                rsslim: u64::MAX,
                startcode: 0x40_0000,
                endcode: 0x40_4000,
                startstack: 0x7fff_f000,
                processor: 3,
            },
        )
        .expect("stat line");
        assert!(line.ends_with('\n'));
        let fields: Vec<&str> = line.trim_end().split(' ').collect();
        assert_eq!(fields.len(), 52, "proc(5) stat has 52 fields");
        assert_eq!(fields[0], "6");
        assert_eq!(fields[1], "(worker)");
        assert_eq!(fields[2], "S");
        assert_eq!(fields[3], "1", "field 4: ppid");
        assert_eq!(fields[4], "5", "field 5: pgrp");
        assert_eq!(fields[5], "5", "field 6: session");
        assert_eq!(fields[7], "-1", "field 8: tpgid");
        assert_eq!(fields[13], "17", "field 14: utime");
        assert_eq!(fields[14], "9", "field 15: stime");
        assert_eq!(fields[15], "4", "field 16: cutime");
        assert_eq!(fields[16], "2", "field 17: cstime");
        assert_eq!(fields[17], "120", "field 18: priority");
        assert_eq!(fields[18], "-5", "field 19: nice");
        assert_eq!(fields[19], "3", "field 20: num_threads");
        assert_eq!(fields[20], "0", "field 21: itrealvalue");
        assert_eq!(fields[21], "42", "field 22: starttime");
        assert_eq!(fields[22], "69632", "field 23: vsize in bytes");
        assert_eq!(fields[23], "9", "field 24: rss in pages");
        assert_eq!(fields[25], "4194304", "field 26: startcode");
        assert_eq!(fields[26], "4210688", "field 27: endcode");
        assert_eq!(fields[27], "2147479552", "field 28: startstack");
        assert_eq!(fields[38], "3", "field 39: processor");
    }

    // lint-fallible-fn: INFALLIBLE-OK(hosted test helper; at most 1024 bytes)
    fn read_all(inode: &Arc<dyn Inode>) -> String {
        let mut buf = [0u8; 1024];
        let len = inode.read_at(0, &mut buf).expect("procfs read");
        String::from(core::str::from_utf8(&buf[..len]).expect("procfs text"))
    }

    // lint-fallible-fn: INFALLIBLE-OK(hosted test helper over a small fixture table)
    fn names(dir: &Arc<dyn Inode>) -> Vec<String> {
        let mut out = Vec::new();
        let mut offset = 0;
        while let Some((next, entry)) = dir.readdir(offset).expect("procfs readdir") {
            assert!(next > offset, "readdir cookies advance");
            out.push(entry.name);
            offset = next;
        }
        out
    }

    #[test]
    fn status_kthread_uses_the_bound_task_flag_even_without_an_address_space() {
        let _serial = TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fixture = listing_tasks();
        let [leader, worker, _, _] = &fixture.tasks;
        let pid = leader.lock().pid;
        let tid = worker.lock().pid;
        process::set_current_pid(Some(pid));
        let fs = ProcFs::try_new().unwrap();
        let root = fs.root_inode();
        let dir = fs.lookup(&root, &pid.to_string()).unwrap();
        let tasks = fs.lookup(&dir, "task").unwrap();
        let status = |dir: &Arc<dyn Inode>| fs.lookup(dir, "status").unwrap();
        let leader_status = status(&dir);
        let direct = status(&fs.lookup(&root, &tid.to_string()).unwrap());
        let nested = status(&fs.lookup(&tasks, &tid.to_string()).unwrap());
        let check = |file: &Arc<dyn Inode>, expected: &str| {
            let text = read_all(file);
            let mut fields = text.lines().filter(|line| line.starts_with("Kthread:"));
            assert_eq!(fields.next(), Some(expected), "{text}");
            assert_eq!(fields.next(), None, "{text}");
        };

        // A detached user task also has no address space. Vary the flag
        // independently on the same bound inodes, leaving the leader intact.
        for (space, flag, expected) in [
            (0x1000, false, "Kthread:\t0"),
            (0, false, "Kthread:\t0"),
            (0, true, "Kthread:\t1"),
            (0x1000, true, "Kthread:\t1"),
        ] {
            {
                let mut task = worker.lock();
                task.memory_space = space;
                task.is_kthread = flag;
            }
            check(&leader_status, "Kthread:\t0");
            check(&direct, expected);
            check(&nested, expected);
        }
        leader.lock().is_kthread = true;
        check(&leader_status, "Kthread:\t1");
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn status_pid_columns_start_at_the_procfs_mount() {
        use kernel_core::pid_namespace::assign_pid_chain_with_requested;
        use kernel_core::syscall::hosted_job_control::{inherit, setsid};
        use kernel_core::{PidNamespace, ROOT_PID_NAMESPACE};

        let _serial = TEST_LOCK.lock();
        mm::publish_heap_budgets();
        process::force_init_current_pid();
        let outer = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone()).unwrap();
        let inner = PidNamespace::new_child(outer.clone()).unwrap();
        let [parent, pid, tid] = process::reserve_test_pids();
        struct Restore(Option<usize>, [(usize, ProcessArc); 3]);
        impl Drop for Restore {
            fn drop(&mut self) {
                process::set_current_pid(self.0);
                for (id, task) in self.1.iter().rev() {
                    process::remove_process_for_test(*id, task);
                    let chain = core::mem::replace(
                        &mut task.lock().pid_ns_chain,
                        AdmittedVec::new(HeapClass::CoreProcess),
                    );
                    kernel_core::detach_pid_chain(&chain, *id);
                }
            }
        }
        let fixture = Restore(
            process::current_pid(),
            [parent, pid, tid].map(|id| {
                let name = ProcessNameSnapshot::from_parts("ns-status", "");
                let task = Process::try_new_pcb(id, 0, name, 120).unwrap();
                task.lock().state = ProcessState::Ready;
                process::insert_process_for_test(id, task.clone());
                (id, task)
            }),
        );
        let [(_, init), (_, leader), (_, worker)] = &fixture.1;
        init.lock().pid_ns_chain =
            assign_pid_chain_with_requested(outer.clone(), parent, &[1]).unwrap();
        leader.lock().pid_ns_chain =
            assign_pid_chain_with_requested(inner.clone(), pid, &[1, 41]).unwrap();
        worker.lock().pid_ns_chain =
            assign_pid_chain_with_requested(inner.clone(), tid, &[7, 52]).unwrap();
        inherit(leader, init);
        let group = leader.lock().thread_group.clone();
        {
            let mut task = worker.lock();
            task.tgid = pid;
            task.ns_tgid = 1;
            task.thread_group = group;
            task.is_thread = true;
        }
        process::set_current_pid(Some(tid));
        assert_eq!(setsid(), Ok(1));

        // A reader in the innermost namespace sees the mount's suffix.
        let check = |ns, tgid: usize, thread: usize, groups: &str, tasks: &str| {
            let fs = ProcFs::try_new_for_pid_ns(ns).unwrap();
            let mut buf = [0; 12];
            let dir = fs
                .lookup(&fs.root_inode(), format_u32_decimal(tgid as u32, &mut buf))
                .unwrap();
            let status = read_all(&fs.lookup(&dir, "status").unwrap());
            assert!(
                status.contains(&format!(
                    "NStgid:\t{groups}\nNSpid:\t{groups}\nNSpgid:\t{groups}\nNSsid:\t{groups}\n"
                )),
                "{status}"
            );
            let task = fs.lookup(&dir, "task").unwrap();
            let task = fs
                .lookup(&task, format_u32_decimal(thread as u32, &mut buf))
                .unwrap();
            let file = fs.lookup(&task, "status").unwrap();
            let status = read_all(&file);
            assert!(
                status.contains(&format!("Tgid:\t{tgid}\nPid:\t{thread}\n")),
                "{status}"
            );
            assert!(
                status.contains(&format!(
                    "NStgid:\t{groups}\nNSpid:\t{tasks}\nNSpgid:\t{groups}\nNSsid:\t{groups}\n"
                )),
                "{status}"
            );
            // A short read rebuilds the snapshot and crosses the PGID/SID boundary.
            let offset = status.find("\nNSsid:").unwrap() - 1;
            let mut chunk = [0; 10];
            assert_eq!(file.read_at(offset as u64, &mut chunk), Ok(chunk.len()));
            assert_eq!(&chunk[..], &status.as_bytes()[offset..offset + chunk.len()]);
            file
        };
        check(
            ROOT_PID_NAMESPACE.clone(),
            pid,
            tid,
            &format!("{pid}\t41\t1"),
            &format!("{tid}\t52\t7"),
        );
        leader.lock().state = ProcessState::Zombie;
        let ancestor = check(outer, 41, 52, "41\t1", "52\t7");
        let own = check(inner, 1, 7, "1", "7");

        // A detached leader's cached local TGID cannot fill ancestor columns.
        process::remove_process_for_test(pid, leader);
        assert_eq!(ancestor.read_at(0, &mut [0; 128]), Err(FsError::NotFound));
        assert!(read_all(&own).contains("NStgid:\t1\nNSpid:\t7\nNSpgid:\t1\nNSsid:\t1\n"));
        process::insert_process_for_test(pid, leader.clone());
        let unrelated = init.lock().thread_group.clone();
        leader.lock().thread_group = unrelated;
        assert_eq!(ancestor.read_at(0, &mut [0; 128]), Err(FsError::NotFound));
    }

    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    #[test]
    fn status_job_columns_survive_reaped_leaders_and_reused_pids() {
        use kernel_core::pid_namespace::assign_pid_chain_with_requested;
        use kernel_core::syscall::hosted_job_control::{inherit, setpgid, setsid};
        use kernel_core::{PidNamespace, ROOT_PID_NAMESPACE};

        let _serial = TEST_LOCK.lock();
        mm::publish_heap_budgets();
        process::force_init_current_pid();
        let root = ROOT_PID_NAMESPACE.clone();
        let outer = PidNamespace::new_child(root.clone()).unwrap();
        let inner = PidNamespace::new_child(outer.clone()).unwrap();

        fn insert(pid: usize) -> ProcessArc {
            let name = ProcessNameSnapshot::from_parts("ns-job", "");
            let task = Process::try_new_pcb(pid, 0, name, 120).unwrap();
            task.lock().state = ProcessState::Ready;
            process::insert_process_for_test(pid, task.clone());
            task
        }
        fn detach(task: &ProcessArc) {
            let pid = task.lock().pid;
            process::remove_process_for_test(pid, task);
            let chain = core::mem::replace(
                &mut task.lock().pid_ns_chain,
                AdmittedVec::new(HeapClass::CoreProcess),
            );
            kernel_core::detach_pid_chain(&chain, pid);
        }
        struct Tasks(Option<usize>, [ProcessArc; 7]);
        impl Drop for Tasks {
            fn drop(&mut self) {
                process::set_current_pid(self.0);
                for task in self.1.iter().rev() {
                    detach(task);
                }
            }
        }
        let ids = process::reserve_test_pids();
        let [parent, outer_init, inner_init, session, group, pid, tid] = ids;
        let mut fixture = Tasks(process::current_pid(), ids.map(insert));
        let tasks = &mut fixture.1;
        tasks[0].lock().pid_ns_chain =
            assign_pid_chain_with_requested(root.clone(), parent, &[]).unwrap();
        tasks[1].lock().pid_ns_chain =
            assign_pid_chain_with_requested(outer.clone(), outer_init, &[1]).unwrap();
        for (i, local) in [(2, 1), (3, 4), (4, 5), (5, 6), (6, 7)] {
            tasks[i].lock().pid_ns_chain =
                assign_pid_chain_with_requested(inner.clone(), ids[i], &[local, 10 + local])
                    .unwrap();
        }

        let status = |ns, tgid: usize, thread: Option<usize>| {
            let fs = ProcFs::try_new_for_pid_ns(ns).unwrap();
            let mut buf = [0; 12];
            let tgid = u32::try_from(tgid).unwrap();
            let dir = fs
                .lookup(&fs.root_inode(), format_u32_decimal(tgid, &mut buf))
                .unwrap();
            let entry = if let Some(thread) = thread {
                let task = fs.lookup(&dir, "task").unwrap();
                let thread = u32::try_from(thread).unwrap();
                fs.lookup(&task, format_u32_decimal(thread, &mut buf))
                    .unwrap()
            } else {
                dir
            };
            fs.lookup(&entry, "status").unwrap()
        };
        let check = |file: &Arc<dyn Inode>, pgids: &str, sids: &str| {
            let text = read_all(file);
            assert!(
                text.contains(&format!("\nNSpgid:\t{pgids}\nNSsid:\t{sids}\nThreads:")),
                "{text}"
            );
        };

        inherit(&tasks[1], &tasks[0]);
        process::set_current_pid(Some(outer_init));
        assert_eq!(setsid(), Ok(1));
        inherit(&tasks[2], &tasks[1]);
        process::set_current_pid(Some(inner_init));
        // A task can be visible where one or both job leaders have no PID.
        let ancestor = format!("{outer_init}\t1\t0");
        let init_status = status(root.clone(), inner_init, None);
        check(&init_status, &ancestor, &ancestor);
        assert_eq!(setpgid(0, 0), Ok(0));
        check(&init_status, &format!("{inner_init}\t11\t1"), &ancestor);
        check(&status(inner.clone(), 1, None), "1", "0");

        inherit(&tasks[3], &tasks[2]);
        process::set_current_pid(Some(session));
        assert_eq!(setsid(), Ok(4));
        inherit(&tasks[4], &tasks[3]);
        process::set_current_pid(Some(group));
        assert_eq!(setpgid(0, 0), Ok(0));
        inherit(&tasks[5], &tasks[3]);
        {
            let shared = tasks[5].lock().thread_group.clone();
            let mut worker = tasks[6].lock();
            worker.thread_group = shared;
            worker.tgid = pid;
            worker.ns_tgid = 6;
            worker.is_thread = true;
        }

        process::set_current_pid(Some(tid));
        let leader = status(root.clone(), pid, None);
        let worker = status(root, pid, Some(tid));
        let wider = status(outer, 16, Some(17));
        let local = status(inner.clone(), 6, Some(7));
        let session_ids = format!("{session}\t14\t4");
        check(&worker, &session_ids, &session_ids);
        assert_eq!(setpgid(0, 0), Ok(0));
        let own_ids = format!("{pid}\t16\t6");
        check(&leader, &own_ids, &session_ids);
        assert_eq!(setpgid(0, 5), Ok(0));
        let group_ids = format!("{group}\t15\t5");
        check(&worker, &group_ids, &session_ids);

        // Remove both leaders and their mappings, then put unrelated tasks
        // with different local IDs in the same global process-table slots.
        for (i, local_pid) in [(3, 9), (4, 10)] {
            detach(&tasks[i]);
            tasks[i] = insert(ids[i]);
            tasks[i].lock().pid_ns_chain = assign_pid_chain_with_requested(
                inner.clone(),
                ids[i],
                &[local_pid, 10 + local_pid],
            )
            .unwrap();
        }
        check(&leader, &group_ids, &session_ids);
        check(&worker, &group_ids, &session_ids);
        check(&wider, "15\t5", "14\t4");
        check(&local, "5", "4");
        // A worker starting a new session uses the leader's PID, not its TID.
        assert_eq!(setsid(), Ok(6));
        check(&worker, &own_ids, &own_ids);
        check(&local, "6", "6");
    }

    struct ListingTasks {
        tasks: [ProcessArc; 4],
        saved_pid: Option<usize>,
    }

    impl Drop for ListingTasks {
        fn drop(&mut self) {
            process::set_current_pid(self.saved_pid);
            for task in self.tasks.iter().rev() {
                let (pid, chain) = {
                    let mut pcb = task.lock();
                    let chain = core::mem::replace(
                        &mut pcb.pid_ns_chain,
                        AdmittedVec::new(HeapClass::CoreProcess),
                    );
                    (pcb.pid, chain)
                };
                let removed = PROCESS_TABLE.lock()[pid].take();
                kernel_core::detach_pid_chain(&chain, pid);
                drop(removed);
            }
        }
    }

    fn listing_tasks() -> ListingTasks {
        let root_user_ns = user_namespace::root_user_namespace();

        // Four free consecutive slots: a leader, two threads of its group, and
        // an unrelated task whose numeric tgid names the leader.
        let base = {
            let table = PROCESS_TABLE.read();
            (64..(64 + 256))
                .find(|&base| {
                    (base..base + 4).all(|pid| table.get(pid).is_none_or(Option::is_none))
                })
                .expect("free process-table slots for the thread-listing fixture")
        };
        let (leader_pid, thread_pid, second_pid, impostor_pid) =
            (base, base + 1, base + 2, base + 3);
        let pcb = |pid: usize, ppid: usize, name: &str| {
            let process =
                Process::try_new_pcb(pid, ppid, ProcessNameSnapshot::from_parts(name, ""), 120)
                    .expect("thread-listing fixture pcb");
            {
                let mut guard = process.lock();
                guard.state = ProcessState::Ready;
                guard.user_ns = root_user_ns.clone();
                guard.user_ns_for_children = root_user_ns.clone();
            }
            process
        };
        let leader = pcb(leader_pid, 1, "g8-leader");
        let thread = pcb(thread_pid, 0, "g8-thread");
        let second = pcb(second_pid, 0, "g8-second");
        let impostor = pcb(impostor_pid, 1, "g8-impostor");
        let group = Arc::clone(&leader.lock().thread_group);
        for member in [&thread, &second] {
            let mut guard = member.lock();
            guard.tgid = leader_pid;
            guard.is_thread = true;
            guard.thread_group = Arc::clone(&group);
        }
        // Same tgid number, different group object: never a member.
        impostor.lock().tgid = leader_pid;
        for (member, user, sys) in [
            (&leader, 86, 59),
            (&thread, 167, 17),
            (&second, 18, 17),
            (&impostor, 5000, 5000),
        ] {
            let mut task = member.lock();
            task.cpu_time = user + u64::from(sys);
            task.sys_ticks = sys;
        }

        {
            let mut table = PROCESS_TABLE.lock();
            let needed = impostor_pid + 1;
            if table.len() < needed {
                let missing = needed - table.len();
                table
                    .try_reserve_exact(missing)
                    .expect("process-table test capacity");
                while table.len() < needed {
                    table
                        .push_reserved(None)
                        .expect("reserved process-table test slot");
                }
            }
            for (pid, process) in [
                (leader_pid, &leader),
                (thread_pid, &thread),
                (second_pid, &second),
                (impostor_pid, &impostor),
            ] {
                assert!(table[pid].is_none());
                table[pid] = Some(process.clone());
            }
        }

        ListingTasks {
            tasks: [leader, thread, second, impostor],
            saved_pid: process::current_pid(),
        }
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn status_reports_task_groups_fd_size_and_viewer_tracer_pid() {
        use kernel_core::pid_namespace::assign_pid_chain_with_requested;
        use user_namespace::{UidGidMapping, UserNamespace};

        let _serial = TEST_LOCK.lock();
        let fixture = listing_tasks();
        let [leader, worker, second, tracer] = &fixture.tasks;
        let pid_ns = kernel_core::PidNamespace::new_child(kernel_core::ROOT_PID_NAMESPACE.clone())
            .expect("mounted PID namespace");
        let attach = |task: &ProcessArc, local_pid| {
            let pid = task.lock().pid;
            let chain = assign_pid_chain_with_requested(pid_ns.clone(), pid, &[local_pid])
                .expect("publish PID mapping");
            task.lock().pid_ns_chain = chain;
        };
        attach(leader, 1);
        attach(worker, 12);
        attach(second, 13);
        let (tracer_pid, tracer_generation) = {
            let pcb = tracer.lock();
            (pcb.pid, pcb.generation)
        };
        {
            let mut pcb = worker.lock();
            pcb.tracer_pid = Some(tracer_pid);
            pcb.tracer_generation = tracer_generation;
        }
        let root_ns = user_namespace::root_user_namespace();
        let reader_ns = UserNamespace::new_child(root_ns.clone()).unwrap();
        reader_ns
            .set_gid_map_from_parent(
                alloc::vec![UidGidMapping {
                    ns_id: 41,
                    host_id: 7000,
                    count: 2,
                }],
                &root_ns,
                0,
                true,
                true,
            )
            .unwrap();
        let creds = worker.lock().shared_credentials();
        creds.hosted_mutate_credentials(|c| {
            c.supplementary_groups
                .try_extend_from_slice(&[7000, 7001, 7002, 7003])
                .unwrap();
        });
        // The worker inherited its groups from the root user namespace.
        creds
            .hosted_inherit_dac_ids(&root_ns, creds.generation())
            .unwrap();
        let target_ns = UserNamespace::new_child(root_ns).unwrap();
        worker.lock().user_ns = target_ns;
        let leader_pid = leader.lock().pid;
        process::set_current_pid(Some(leader_pid));
        let fs = ProcFs::try_new_for_pid_ns(pid_ns.clone()).unwrap();
        let leader_dir = fs.lookup(&fs.root_inode(), "1").unwrap();
        let task_dir = fs.lookup(&leader_dir, "task").unwrap();
        let worker_dir = fs.lookup(&task_dir, "12").unwrap();
        let status = fs.lookup(&worker_dir, "status").unwrap();
        let leader_status = read_all(&fs.lookup(&leader_dir, "status").unwrap());
        assert!(
            leader_status.contains("\nTracerPid:\t0\n"),
            "{leader_status}"
        );
        assert!(
            leader_status.contains("\nFDSize:\t128\nGroups:\t\n"),
            "{leader_status}"
        );

        let hidden = read_all(&status);
        assert!(hidden.contains("\nTracerPid:\t0\n"), "{hidden}");
        assert!(
            hidden.contains("\nGroups:\t7000 7001 7002 7003 \n"),
            "{hidden}"
        );
        attach(tracer, 37);
        leader.lock().user_ns = reader_ns;
        // A sparse dup2-style publication does not grow the reservation bitmap.
        let ramfs = crate::RamFs::try_new().unwrap();
        let prepared = PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(ramfs.clone());
        let desc = ramfs
            .root_inode()
            .open(OpenFlags::new(OpenFlags::O_RDONLY), prepared)
            .unwrap();
        let installed = worker.lock().replace_fd_charged(901, desc);
        assert!(matches!(installed, Ok(None)));
        let visible = read_all(&status);
        let direct = fs.lookup(&fs.root_inode(), "12").unwrap();
        let direct_status = read_all(&fs.lookup(&direct, "status").unwrap());
        let removed = worker.lock().remove_fd(901);
        drop(removed);
        assert_eq!(direct_status, visible);
        assert!(visible.contains("\nTracerPid:\t37\n"), "{visible}");
        assert!(
            visible.contains("\nFDSize:\t960\nGroups:\t41 42 65534 65534 \n"),
            "{visible}"
        );
        assert!(visible.contains("\nThreads:\t3\n"), "{visible}");

        // Keep the expanded bitmap after cancelling the open. The stale
        // attachment must not be attributed to a recycled tracer slot.
        let fd = worker
            .lock()
            .reserve_fd_from_with_cloexec(160, false)
            .unwrap();
        assert!(worker.lock().cancel_fd_reservation(fd));
        worker.lock().tracer_generation = tracer_generation.wrapping_add(1);
        let stale = read_all(&status);
        assert!(stale.contains("\nTracerPid:\t0\n"), "{stale}");
        assert!(stale.contains("\nFDSize:\t640\n"), "{stale}");
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn status_signal_masks_separate_task_and_group_pending() {
        use kernel_core::signal::{send_signal, send_signal_thread, Signal};

        let _serial = TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fixture = listing_tasks();
        let [leader, worker, second, _] = &fixture.tasks;
        let pid = leader.lock().pid;
        let tid = worker.lock().pid;
        let high = Signal::from_index(Signal::SIGRTMAX).unwrap();
        let shared = Signal::SIGUSR1;
        leader.lock().blocked = shared.bit() | Signal::SIGHUP.bit();
        worker.lock().blocked = shared.bit() | high.bit() | Signal::SIGUSR2.bit();
        second.lock().blocked = shared.bit();
        process::set_current_pid(Some(pid));
        send_signal(pid, shared).unwrap();
        send_signal_thread(pid, Signal::SIGHUP).unwrap();
        send_signal_thread(tid, high).unwrap();
        // The same number can be pending independently in both queues.
        send_signal_thread(tid, shared).unwrap();

        let fs = ProcFs::try_new().unwrap();
        let root = fs.root_inode();
        let dir = fs.lookup(&root, &pid.to_string()).unwrap();
        let tasks = fs.lookup(&dir, "task").unwrap();
        let status = |dir: &Arc<dyn Inode>| read_all(&fs.lookup(dir, "status").unwrap());
        let leader_text = status(&dir);
        assert!(leader_text.contains(
            "\nSigPnd:\t0000000000000001\nShdPnd:\t0000000000000200\nSigBlk:\t0000000000000201\n"
        ), "{leader_text}");
        assert_eq!(
            status(&fs.lookup(&tasks, &pid.to_string()).unwrap()),
            leader_text
        );
        let worker_text = status(&fs.lookup(&tasks, &tid.to_string()).unwrap());
        assert!(worker_text.contains(
            "\nSigPnd:\t8000000000000200\nShdPnd:\t0000000000000200\nSigBlk:\t8000000000000a00\n"
        ), "{worker_text}");
        assert_eq!(
            status(&fs.lookup(&root, &tid.to_string()).unwrap()),
            worker_text
        );
        let second_tid = second.lock().pid;
        let other_text = status(&fs.lookup(&tasks, &second_tid.to_string()).unwrap());
        assert!(other_text.contains(
            "\nSigPnd:\t0000000000000000\nShdPnd:\t0000000000000200\nSigBlk:\t0000000000000200\n"
        ), "{other_text}");
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn status_cpu_masks_follow_the_bound_task_and_online_set() {
        let _serial = TEST_LOCK.lock();
        mm::publish_heap_budgets();
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                process::set_test_online_cpu_mask_override(0);
            }
        }
        let _restore = Restore;
        process::set_test_online_cpu_mask_override(0x8000_0001_8000_002d);
        let fixture = listing_tasks();
        let [leader, worker, _, _] = &fixture.tasks;
        let pid = leader.lock().pid;
        let tid = worker.lock().pid;
        process::set_current_pid(Some(pid));
        leader.lock().allowed_cpus = 0;
        // Includes offline CPU 62 and a contiguous range crossing a word boundary.
        worker.lock().allowed_cpus = 0x4000_0001_8000_002c;

        let fs = ProcFs::try_new().unwrap();
        let root = fs.root_inode();
        let mut id_buf = [0; 12];
        let pid = u32::try_from(pid).unwrap();
        let tid = u32::try_from(tid).unwrap();
        let dir = fs
            .lookup(&root, format_u32_decimal(pid, &mut id_buf))
            .unwrap();
        let tasks = fs.lookup(&dir, "task").unwrap();
        let thread = fs
            .lookup(&tasks, format_u32_decimal(tid, &mut id_buf))
            .unwrap();
        let file = fs.lookup(&thread, "status").unwrap();
        let leader_text = read_all(&fs.lookup(&dir, "status").unwrap());
        assert!(
            leader_text.contains(
                "\nCpus_allowed:\t80000001,8000002d\nCpus_allowed_list:\t0,2-3,5,31-32,63\n"
            ),
            "{leader_text}"
        );
        let direct = fs
            .lookup(&root, format_u32_decimal(tid, &mut id_buf))
            .unwrap();
        let text = read_all(&file);
        assert_eq!(text, read_all(&fs.lookup(&direct, "status").unwrap()));
        assert!(
            text.contains("\nCpus_allowed:\t00000001,8000002c\nCpus_allowed_list:\t2-3,5,31-32\n"),
            "{text}"
        );
        let pos = text.find("Cpus_allowed_list:").unwrap();
        let mut buf = [0; 7];
        assert_eq!(file.read_at(pos as u64, &mut buf), Ok(buf.len()));
        assert_eq!(buf, *b"Cpus_al");
        assert_eq!(file.read_at(text.len() as u64, &mut buf), Ok(0));

        // Re-read the same file with a different affinity and topology.
        worker.lock().allowed_cpus = 1 << 63;
        let single = read_all(&file);
        assert!(
            single.contains("\nCpus_allowed:\t80000000,00000000\nCpus_allowed_list:\t63\n"),
            "{single}"
        );
        process::set_test_online_cpu_mask_override(1);
        // With the requested CPU offline, only an explicit kernel-thread
        // pin prevents migration to the remaining root CPU.
        worker.lock().is_kthread = false;
        let migratable = read_all(&file);
        assert!(
            migratable.contains("\nCpus_allowed:\t00000000,00000001\nCpus_allowed_list:\t0\n"),
            "{migratable}"
        );
        worker.lock().is_kthread = true;
        let pinned = read_all(&file);
        assert!(
            pinned.contains("\nCpus_allowed:\t00000000,00000000\nCpus_allowed_list:\t\n"),
            "{pinned}"
        );

        // The hosted fixture has no scheduler registry. A non-root cpuset
        // cannot be inferred from the PCB or an online-mask override.
        worker.lock().cpuset_id = 1;
        assert_eq!(file.read_at(0, &mut buf), Err(FsError::Busy));
    }

    #[test]
    fn status_signal_masks_track_shared_disposition_changes() {
        use kernel_core::signal::{SigAction, Signal, SA_RESTART, SA_RESTORER, SIG_IGN};

        let _serial = TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fixture = listing_tasks();
        let [leader, worker, _, _] = &fixture.tasks;
        let pid = leader.lock().pid;
        let tid = worker.lock().pid;
        let actions = Arc::clone(&leader.lock().sigactions);
        worker.lock().sigactions = Arc::clone(&actions);
        process::set_current_pid(Some(pid));
        let fs = ProcFs::try_new().unwrap();
        let dir = fs.lookup(&fs.root_inode(), &pid.to_string()).unwrap();
        let tasks = fs.lookup(&dir, "task").unwrap();
        let thread = fs.lookup(&tasks, &tid.to_string()).unwrap();
        let leader_status = fs.lookup(&dir, "status").unwrap();
        let worker_status = fs.lookup(&thread, "status").unwrap();
        let check = |expected: &str| {
            for file in [&leader_status, &worker_status] {
                let text = read_all(file);
                assert!(text.contains(expected), "{text}");
            }
        };

        // SIGCHLD's default action is ignore, but only SIG_IGN sets SigIgn.
        // A default handler with extra flags sets neither disposition bit.
        actions.replace(
            Signal::SIGCHLD.as_u8() as usize - 1,
            SigAction {
                flags: SA_RESTART,
                ..SigAction::default_action()
            },
        );
        check("\nSigIgn:\t0000000000000000\nSigCgt:\t0000000000000000\n");
        let ignored = SigAction {
            handler: SIG_IGN,
            ..SigAction::default_action()
        };
        let caught = SigAction {
            handler: 0x400000,
            flags: SA_RESTORER,
            restorer: 0x401000,
            mask: 0,
        };
        let high = Signal::SIGRTMAX as usize - 1;
        actions.replace(0, ignored);
        actions.replace(high, caught);
        check("\nSigIgn:\t0000000000000001\nSigCgt:\t8000000000000000\n");
        actions.replace(0, caught);
        actions.replace(high, ignored);
        check("\nSigIgn:\t8000000000000000\nSigCgt:\t0000000000000001\n");
        assert!(actions.reset_if_unchanged(0, caught));
        actions.replace(high, SigAction::default_action());
        check("\nSigIgn:\t0000000000000000\nSigCgt:\t0000000000000000\n");
    }

    #[test]
    fn procfs_virtual_size_uses_one_live_mm_for_pid_and_task() {
        use kernel_core::syscall::MmapEntry;

        let _serial = TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fixture = listing_tasks();
        let [leader, worker, second, _] = &fixture.tasks;
        let pid = leader.lock().pid;
        let tid = worker.lock().pid;
        let shared_mm = Arc::clone(&leader.lock().mm);
        for member in [leader, worker, second] {
            let mut task = member.lock();
            task.mm = Arc::clone(&shared_mm);
            task.memory_space = 0x1000;
            task.created_at = 420;
            task.last_cpu = 3;
        }
        {
            // Four ELF pages (two unfaulted), three heap pages after rounding,
            // three committed stack pages, vvar/vDSO, plus a sparse >4 GiB VMA.
            let mut mm = shared_mm.lock();
            mm.elf_segments = Some(Arc::new(alloc::vec![(0x400000, 0x404000)]));
            mm.elf_unfaulted_pages = 2;
            mm.elf_charged_bytes = 5 * 4096;
            mm.brk_start = 0x404000;
            mm.brk = 0x406123;
            mm.vm_charged_bytes = 3 * 4096;
            mm.stack_floor_committed = 0x7fff_0000_0000;
            mm.stack_top = mm.stack_floor_committed + 3 * 4096;
            mm.vvar_va = mm.stack_top + 4096;
            mm.vdso_va = mm.vvar_va + 4096;
            mm.mmap_regions
                .try_insert(0x1000_0000, MmapEntry::prot_none((1usize << 32) + 5 * 4096))
                .unwrap();
        }

        process::set_current_pid(Some(pid));

        let fs = ProcFs::try_new().unwrap();
        let dir = fs.lookup(&fs.root_inode(), &pid.to_string()).unwrap();
        let tasks = fs.lookup(&dir, "task").unwrap();
        let thread = fs.lookup(&tasks, &tid.to_string()).unwrap();
        for entry in [&dir, &thread] {
            let listed = names(entry);
            for name in ["stat", "status"] {
                assert!(listed.iter().any(|item| item == name));
                let inode = fs.lookup(entry, name).unwrap();
                assert_eq!(inode.stat().unwrap().mode.perm, 0o400);
                let text = read_all(&inode);
                let value = if name == "stat" {
                    let fields: Vec<_> = text.split_whitespace().collect();
                    assert_eq!(fields.len(), 52);
                    assert_eq!(&fields[21..24], &["42", "4295036928", "8"]);
                    assert_eq!(fields[38], "3");
                    "4295036928"
                } else {
                    assert!(text.contains("VmSize:\t 4194372 kB\n"), "{text}");
                    "4194372"
                };
                let offset = text.find(value).unwrap() as u64;
                let mut buf = [0u8; 4];
                assert_eq!(inode.read_at(offset + 1, &mut buf), Ok(4));
                assert_eq!(&buf, &value.as_bytes()[1..5]);
                assert_eq!(inode.read_at(text.len() as u64, &mut buf), Ok(0));
            }
        }

        let stat = fs.lookup(&dir, "stat").unwrap();
        let status = fs.lookup(&dir, "status").unwrap();
        // Demand faults change resident charges but leave virtual spans intact.
        {
            let mut mm = shared_mm.lock();
            mm.elf_unfaulted_pages -= 1;
            mm.elf_charged_bytes += 4096;
        }
        assert_eq!(
            read_all(&stat).split_whitespace().nth(22),
            Some("4295036928")
        );
        shared_mm.lock().mmap_regions.remove(&0x1000_0000);
        assert_eq!(read_all(&stat).split_whitespace().nth(22), Some("49152"));
        let check_live = |inode: &Arc<dyn Inode>| {
            let text = read_all(inode);
            assert!(text.contains("VmSize:\t      48 kB\n"), "{text}");
            assert!(text.contains("VmRSS:\t      36 kB\n"), "{text}");
        };
        check_live(&status);

        // The leader can retain the live workers' charged mm after detaching.
        // A zombie leader remains visible even before its root is cleared.
        process::set_current_pid(Some(tid));
        let worker_status = fs.lookup(&thread, "status").unwrap();
        let worker_stat = fs.lookup(&thread, "stat").unwrap();
        for (state, root, kthread) in [
            (ProcessState::Ready, 0x1000, true),
            (ProcessState::Ready, 0, false),
            (ProcessState::Zombie, 0x1000, false),
            (ProcessState::Zombie, 0, false),
        ] {
            {
                let mut task = leader.lock();
                task.state = state;
                task.memory_space = root;
                task.is_kthread = kthread;
            }
            let text = read_all(&status);
            assert!(!text.contains("VmSize:"), "{text}");
            assert!(!text.contains("VmRSS:"), "{text}");
            assert_eq!(read_all(&stat).split_whitespace().nth(22), Some("0"));
            check_live(&worker_status);
            assert_eq!(
                read_all(&worker_stat).split_whitespace().nth(22),
                Some("49152")
            );
        }

        leader.lock().state = ProcessState::Terminated;
        for inode in [stat, status] {
            assert_eq!(inode.read_at(0, &mut [0; 1]), Err(FsError::PermDenied));
        }
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn issue_910_proc_inode_bands_dirents_and_self_offsets() {
        use kernel_core::pid_namespace::assign_pid_chain_with_requested;

        let _serial = TEST_LOCK.lock();
        mm::publish_heap_budgets();
        process::force_init_current_pid();
        let fixture = listing_tasks();
        let [leader, worker, second, init] = &fixture.tasks;
        let ns =
            kernel_core::PidNamespace::new_child(kernel_core::ROOT_PID_NAMESPACE.clone()).unwrap();
        for (task, local_pid) in [(init, 1), (leader, 9001), (worker, 9002), (second, 65537)] {
            let pid = task.lock().pid;
            let chain = assign_pid_chain_with_requested(ns.clone(), pid, &[local_pid]).unwrap();
            task.lock().pid_ns_chain = chain;
        }
        let leader_pid = leader.lock().pid;
        process::set_current_pid(Some(leader_pid));
        let fs = ProcFs::try_new_for_pid_ns(ns).unwrap();
        let root = fs.root_inode();
        let link = fs.lookup(&root, "self").unwrap();
        let mut buf = [0xaa; 4];
        crate::allocation_probe::begin_counting();
        let middle = link.read_at(1, &mut buf[..2]);
        let tail = link.read_at(3, &mut buf[2..]);
        let eof = link.read_at(u64::MAX, &mut buf);
        assert_eq!(crate::allocation_probe::end_counting(), 0);
        assert_eq!((middle, tail, eof), (Ok(2), Ok(1), Ok(0)));
        assert_eq!(buf, [b'0', b'0', b'1', 0xaa]);

        let dir = fs.lookup(&root, "9001").unwrap();
        let mut offset = 0;
        loop {
            let (next, entry) = root.readdir(offset).unwrap().expect("listed PID 9001");
            if entry.name == "9001" {
                assert_eq!(entry.ino, dir.stat().unwrap().ino);
                break;
            }
            offset = next;
        }
        let first = fs.lookup(&root, "1").unwrap();
        assert_ne!(dir.ino(), fs.lookup(&first, "status").unwrap().ino());
        let tasks = fs.lookup(&dir, "task").unwrap();
        let worker_dir = fs.lookup(&tasks, "9002").unwrap();
        let own_task_dir = fs.lookup(&tasks, "9001").unwrap();
        assert_ne!(
            fs.lookup(&dir, "stat").unwrap().ino(),
            fs.lookup(&own_task_dir, "stat").unwrap().ino()
        );
        let verify_dirents = |parent: &Arc<dyn Inode>, expected| {
            let mut offset = 0;
            let mut seen = [0u64; 34];
            let mut count = 0;
            while let Some((next, entry)) = parent.readdir(offset).unwrap() {
                let child = fs.lookup(parent, &entry.name).unwrap();
                assert_eq!(entry.ino, child.stat().unwrap().ino, "{}", entry.name);
                assert!(!seen[..count].contains(&entry.ino), "{}", entry.name);
                seen[count] = entry.ino;
                count += 1;
                offset = next;
            }
            assert_eq!(count, expected);
        };
        verify_dirents(&dir, 34);
        verify_dirents(&worker_dir, 33);
        verify_dirents(&fs.lookup(&tasks, "65537").unwrap(), 33);
        verify_dirents(&own_task_dir, 33);
        verify_dirents(&tasks, 3);
        verify_dirents(&fs.lookup(&dir, "ns").unwrap(), 10);
        verify_dirents(&fs.lookup(&dir, "attr").unwrap(), 2);

        let ramfs = crate::RamFs::try_new().unwrap();
        for (task, fd) in [(leader, 1000), (worker, 0)] {
            let prepared = PreparedFileHandle::try_new()
                .unwrap()
                .bind_filesystem(ramfs.clone());
            let desc = ramfs
                .root_inode()
                .open(OpenFlags::new(OpenFlags::O_RDONLY), prepared)
                .unwrap();
            assert!(task
                .lock()
                .files
                .lock()
                .fd_table
                .try_insert(fd, desc)
                .is_ok());
        }
        let fd_dir = fs.lookup(&dir, "fd").unwrap();
        let info_dir = fs.lookup(&dir, "fdinfo").unwrap();
        verify_dirents(&fd_dir, 1);
        verify_dirents(&info_dir, 1);
        let next_fd_dir = fs.lookup(&worker_dir, "fd").unwrap();
        let fd_ino = fs.lookup(&fd_dir, "1000").unwrap().ino();
        assert_ne!(fd_ino, fs.lookup(&next_fd_dir, "0").unwrap().ino());
        assert_ne!(fd_ino, fs.lookup(&info_dir, "1000").unwrap().ino());
        assert_ne!(
            ProcIno::FdInfo.indexed(1, 0),
            ProcIno::FdInfo.indexed(65537, 0)
        );
        assert_ne!(
            ProcIno::FdLink.indexed(9001, 0),
            ProcIno::FdLink.indexed(9001, 1 << 24)
        );
    }

    #[test]
    fn root_lists_leaders_and_task_dir_lists_members() {
        let _serial = TEST_LOCK.lock();
        let fixture = listing_tasks();
        let [leader, thread, second, _] = &fixture.tasks;
        let [leader_pid, thread_pid, second_pid, impostor_pid] =
            fixture.tasks.each_ref().map(|task| task.lock().pid);
        let group = Arc::clone(&leader.lock().thread_group);
        process::set_current_pid(Some(leader_pid));
        let fs = ProcFs::try_new().expect("procfs fixture");
        let root = fs.root_inode();

        // The root lists the leader, not its threads; a thread id resolves.
        let listed = names(&root);
        assert!(listed.contains(&leader_pid.to_string()));
        assert!(!listed.contains(&thread_pid.to_string()));
        assert!(!listed.contains(&second_pid.to_string()));
        assert!(listed.iter().any(|name| name == "thread-self"));
        let thread_dir = fs
            .lookup(&root, &thread_pid.to_string())
            .expect("a non-leader task id stays reachable by lookup");

        // /proc/<pid>/task lists every live member, leader first; any
        // member's directory names the same group.
        let leader_dir = fs
            .lookup(&root, &leader_pid.to_string())
            .expect("leader directory");
        assert!(names(&leader_dir).iter().any(|name| name == "task"));
        let task_dir = fs.lookup(&leader_dir, "task").expect("task directory");
        let all = [
            leader_pid.to_string(),
            thread_pid.to_string(),
            second_pid.to_string(),
        ];
        assert_eq!(names(&task_dir), all);
        // Linux `proc_task_getattr` sets `st_nlink = 2 + nr_threads` (required
        // by Chromium/Electron `ThreadHelpers::IsSingleThreaded()`).
        assert_eq!(task_dir.stat().expect("task dir stat").nlink, 2 + 3);
        let via_thread = fs.lookup(&thread_dir, "task").expect("thread's task dir");
        assert_eq!(names(&via_thread), all);
        assert_eq!(
            via_thread.stat().expect("via_thread task stat").nlink,
            2 + 3
        );
        let impostor_dir = fs
            .lookup(&root, &impostor_pid.to_string())
            .expect("impostor dir");
        let impostor_task_dir = fs.lookup(&impostor_dir, "task").expect("impostor task dir");
        assert_eq!(
            impostor_task_dir
                .stat()
                .expect("single-threaded task dir stat")
                .nlink,
            3
        );
        assert!(matches!(
            fs.lookup(&task_dir, &impostor_pid.to_string()),
            Err(FsError::NotFound)
        ));

        // /proc/<pid>/task/<tid> describes the thread with group fields.
        let tid_dir = fs
            .lookup(&task_dir, &thread_pid.to_string())
            .expect("per-task directory");
        assert!(!names(&tid_dir).iter().any(|name| name == "task"));
        assert!(matches!(
            fs.lookup(&tid_dir, "task"),
            Err(FsError::NotFound)
        ));
        let status = read_all(&fs.lookup(&tid_dir, "status").expect("task status"));
        assert!(
            status.contains(&format!("Tgid:\t{leader_pid}\n")),
            "{status}"
        );
        assert!(
            status.contains(&format!("Pid:\t{thread_pid}\n")),
            "{status}"
        );
        assert!(status.contains("PPid:\t1\n"), "{status}");
        assert!(
            status.contains(&format!("NStgid:\t{leader_pid}\nNSpid:\t{thread_pid}\nNSpgid:\t{leader_pid}\nNSsid:\t{leader_pid}\n")),
            "{status}"
        );
        assert!(status.contains("Threads:\t3\n"), "{status}");
        let stat = read_all(&fs.lookup(&tid_dir, "stat").expect("task stat"));
        let fields: Vec<&str> = stat.trim_end().split(' ').collect();
        assert_eq!(fields[0], thread_pid.to_string());
        assert_eq!(fields[3], "1");
        assert_eq!(fields[4], leader_pid.to_string());
        assert_eq!(fields[19], "3");
        let leader_status = read_all(&fs.lookup(&leader_dir, "status").expect("status"));
        assert!(leader_status.contains("Threads:\t3\n"), "{leader_status}");

        // The group has 271 user and 93 system ms. Rounding each thread
        // separately would lose ticks in both fields.
        let stat_ticks = |dir: &Arc<dyn Inode>| {
            let line = read_all(&fs.lookup(dir, "stat").expect("stat"));
            let mut fields = line.split_whitespace().skip(13);
            let user = fields.next().unwrap().parse::<u64>().unwrap();
            let sys = fields.next().unwrap().parse::<u64>().unwrap();
            (user, sys)
        };
        let leader_task = fs.lookup(&task_dir, &all[0]).expect("leader task");
        assert_eq!(stat_ticks(&leader_dir), (27, 9));
        assert_eq!(stat_ticks(&leader_task), (8, 5));
        assert_eq!(stat_ticks(&tid_dir), (16, 1));
        assert_eq!(stat_ticks(&thread_dir), (16, 1));

        // `..` walks back up the new directories.
        let up = fs
            .directory_parent(&tid_dir)
            .expect("task entry parent")
            .expect("attached");
        assert_eq!(up.name, thread_pid.to_string());
        assert_eq!(up.inode.ino(), task_dir.ino());
        let up = fs
            .directory_parent(&task_dir)
            .expect("task dir parent")
            .expect("attached");
        assert_eq!(up.name, "task");
        assert_eq!(up.inode.ino(), leader_dir.ino());

        // From the thread, /proc/self names the group and thread-self the task.
        process::set_current_pid(Some(thread_pid));
        let self_link = fs.lookup(&root, "self").expect("self");
        assert_eq!(read_all(&self_link), leader_pid.to_string());
        let thread_self = fs.lookup(&root, "thread-self").expect("thread-self");
        assert_eq!(
            read_all(&thread_self),
            format!("{leader_pid}/task/{thread_pid}")
        );

        assert_eq!(stat_ticks(&self_link), (27, 9));
        assert_eq!(stat_ticks(&thread_self), (16, 1));

        // A zombie member leaves the listing and the count, but retains its
        // CPU time through the transfer to the reaped-member counters.
        process::set_current_pid(Some(leader_pid));
        second.lock().state = ProcessState::Zombie;
        assert_eq!(stat_ticks(&leader_dir), (27, 9));
        assert_eq!(
            names(&task_dir),
            [leader_pid.to_string(), thread_pid.to_string()]
        );
        let leader_status = read_all(&fs.lookup(&leader_dir, "status").expect("status"));
        assert!(leader_status.contains("Threads:\t2\n"), "{leader_status}");

        // A member still being created is neither listed nor reachable.
        {
            let mut task = second.lock();
            group.record_exited_member_ticks(18, 17);
            task.cpu_time = 0;
            task.sys_ticks = 0;
            task.state = ProcessState::Provisioning;
        }
        assert_eq!(stat_ticks(&leader_dir), (27, 9));
        assert_eq!(stat_ticks(&leader_task), (8, 5));
        assert_eq!(
            names(&task_dir),
            [leader_pid.to_string(), thread_pid.to_string()]
        );
        assert!(matches!(
            fs.lookup(&task_dir, &second_pid.to_string()),
            Err(FsError::NotFound)
        ));

        // A zombie leader whose thread lives on stays listed and counted, as
        // on Linux.
        leader.lock().state = ProcessState::Zombie;
        assert_eq!(
            names(&task_dir),
            [leader_pid.to_string(), thread_pid.to_string()]
        );
        let thread_status = read_all(&fs.lookup(&thread_dir, "status").expect("status"));
        assert!(thread_status.contains("Threads:\t2\n"), "{thread_status}");
        leader.lock().state = ProcessState::Ready;

        // Tracing stops (`ptrace_stopped`) report lowercase `t (tracing stop)` / `t`,
        // while ordinary job-control stops retain uppercase `T (stopped)` / `T`.
        {
            let mut p = thread.lock();
            p.state = ProcessState::Stopped;
            p.stopped = false;
            p.ptrace_stopped = true;
        }
        let traced_status = read_all(&fs.lookup(&thread_dir, "status").expect("status"));
        let traced_stat = read_all(&fs.lookup(&thread_dir, "stat").expect("stat"));
        assert!(
            traced_status.contains("State:\tt (tracing stop)\n"),
            "ptrace stop must report lowercase t: {traced_status}"
        );
        let traced_fields: Vec<&str> = traced_stat.trim_end().split(' ').collect();
        assert_eq!(traced_fields[2], "t", "stat field 3 for tracing stop");

        {
            let mut p = thread.lock();
            p.state = ProcessState::Stopped;
            p.stopped = true;
            p.ptrace_stopped = false;
        }
        let job_status = read_all(&fs.lookup(&thread_dir, "status").expect("status"));
        let job_stat = read_all(&fs.lookup(&thread_dir, "stat").expect("stat"));
        assert!(
            job_status.contains("State:\tT (stopped)\n"),
            "job-control stop must retain uppercase T: {job_status}"
        );
        let job_fields: Vec<&str> = job_stat.trim_end().split(' ').collect();
        assert_eq!(job_fields[2], "T", "stat field 3 for job-control stop");
        {
            let mut p = thread.lock();
            p.state = ProcessState::Ready;
            p.stopped = false;
        }
    }

    #[test]
    fn proc_mounts_exposes_active_namespace_mounts() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let fs = ProcFs::try_new().expect("procfs fixture");
        let root = fs.root_inode();

        // /proc root lists "mounts" and resolves to regular 0o444 inode #10.
        let mut found_mounts = false;
        let mut off = 0usize;
        while let Some((next, entry)) = root.readdir(off).expect("proc root readdir") {
            if entry.name == "mounts" {
                assert_eq!(entry.ino, 10);
                assert_eq!(entry.file_type, FileType::Regular);
                found_mounts = true;
            }
            off = next;
        }
        assert!(found_mounts, "/proc readdir must include mounts");

        let mounts_inode = fs.lookup(&root, "mounts").expect("/proc/mounts lookup");
        let st = mounts_inode.stat().expect("/proc/mounts stat");
        assert!(st.mode.is_file());
        assert_eq!(st.mode.perm, 0o444);
        assert_eq!(st.ino, 10);

        // Verify mount rendering on a private VFS + mount namespace with /, /dev, /proc.
        let vfs = crate::manager::Vfs::new();
        let ns = kernel_core::ROOT_MNT_NAMESPACE.clone();
        let root_ramfs = crate::RamFs::try_new().expect("ramfs");
        let dev_fs = crate::DevFs::new();
        vfs.mount_in_namespace(&ns, "/", root_ramfs.clone())
            .expect("mount /");
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            let ram_root = root_ramfs.root_inode();
            root_ramfs
                .create(&ram_root, "dev", FileMode::directory(0o755), &ctx)
                .expect("mkdir /dev");
            root_ramfs
                .create(&ram_root, "proc", FileMode::directory(0o755), &ctx)
                .expect("mkdir /proc");
        }
        vfs.mount_in_namespace(&ns, "/dev", dev_fs)
            .expect("mount /dev");
        vfs.mount_in_namespace(&ns, "/proc", fs.clone())
            .expect("mount /proc");

        let rendered = vfs
            .render_mounts_in_namespace(&ns)
            .expect("render /proc/mounts");
        assert!(
            rendered.contains("ramfs / ramfs rw 0 0\n"),
            "missing root ramfs line: {rendered}"
        );
        assert!(
            rendered.contains("devfs /dev devfs rw 0 0\n"),
            "missing /dev devfs line: {rendered}"
        );
        assert!(
            rendered.contains("proc /proc proc rw 0 0\n"),
            "missing /proc proc line: {rendered}"
        );

        let _ = vfs.umount_in_namespace(&ns, "/proc");
        let _ = vfs.umount_in_namespace(&ns, "/dev");
    }

    #[test]
    fn proc_net_firewall_lookup_and_permission_gate() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let fs = ProcFs::try_new().expect("procfs fixture");
        let root = fs.root_inode();

        // /proc root lists "net" as directory inode #11.
        let mut found_net = false;
        let mut off = 0usize;
        while let Some((next, entry)) = root.readdir(off).expect("proc root readdir") {
            if entry.name == "net" {
                assert_eq!(entry.ino, 11);
                assert_eq!(entry.file_type, FileType::Directory);
                found_net = true;
            }
            off = next;
        }
        assert!(found_net, "/proc readdir must include net");

        let net_dir = fs.lookup(&root, "net").expect("/proc/net lookup");
        let net_st = net_dir.stat().expect("/proc/net stat");
        assert!(net_st.mode.is_dir());
        assert_eq!(net_st.ino, 11);

        let parent = fs
            .directory_parent(&net_dir)
            .expect("/proc/net directory_parent")
            .expect("/proc/net has parent");
        assert_eq!(parent.inode.ino(), 1);
        assert_eq!(parent.name, "net");

        // /proc/net lists "firewall" as regular 0o600 inode #12.
        let (next, entry) = net_dir
            .readdir(0)
            .expect("/proc/net readdir")
            .expect("firewall entry");
        assert_eq!(next, 1);
        assert_eq!(entry.name, "firewall");
        assert_eq!(entry.ino, 12);
        assert_eq!(entry.file_type, FileType::Regular);
        assert!(net_dir.readdir(8).expect("/proc/net readdir eof").is_none());

        let fw = fs
            .lookup(&net_dir, "firewall")
            .expect("/proc/net/firewall lookup");
        let fw_st = fw.stat().expect("/proc/net/firewall stat");
        assert!(fw_st.mode.is_file());
        assert_eq!(fw_st.mode.perm, 0o600);
        assert_eq!(fw_st.ino, 12);

        // Without a privileged current process context, read/write/truncate fail closed.
        let mut buf = [0u8; 64];
        assert!(matches!(fw.read_at(0, &mut buf), Err(FsError::PermDenied)));
        assert!(matches!(
            fw.write_at(0, b"allow tcp dport 8080\n"),
            Err(FsError::PermDenied)
        ));
        assert!(matches!(fw.truncate(0), Err(FsError::PermDenied)));
        // Invalid offset/length fails with Invalid before mutating anything.
        assert!(matches!(fw.write_at(1, b"reset"), Err(FsError::Invalid)));
        assert!(matches!(fw.write_at(0, b""), Err(FsError::Invalid)));
        assert!(matches!(
            fw.write_at(0, &[b'a'; MAX_FIREWALL_CMD_BYTES + 1]),
            Err(FsError::Invalid)
        ));
    }

    #[test]
    fn proc_ns_target_inode_stat_and_open_fd() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let proc_fs: Arc<dyn FileSystem> = ProcFs::try_new().expect("procfs fixture");
        let targets = [
            (
                "mnt",
                ResolvedProcNs::Mnt(kernel_core::ROOT_MNT_NAMESPACE.clone()),
                "mount_namespace_fd",
            ),
            (
                "uts",
                ResolvedProcNs::Uts(kernel_core::ROOT_UTS_NAMESPACE.clone()),
                "uts_namespace_fd",
            ),
            (
                "ipc",
                ResolvedProcNs::Ipc(kernel_core::ROOT_IPC_NAMESPACE.clone()),
                "ipc_namespace_fd",
            ),
            (
                "net",
                ResolvedProcNs::Net(kernel_core::ROOT_NET_NAMESPACE.clone()),
                "net_namespace_fd",
            ),
            (
                "pid",
                ResolvedProcNs::Pid(kernel_core::ROOT_PID_NAMESPACE.clone()),
                "pid_namespace_fd",
            ),
            (
                "cgroup",
                ResolvedProcNs::Cgroup(kernel_core::ROOT_CGROUP_NAMESPACE.clone()),
                "cgroup_namespace_fd",
            ),
            (
                "user",
                ResolvedProcNs::User(kernel_core::ROOT_USER_NAMESPACE.clone()),
                "user_namespace_fd",
            ),
        ];

        let mut seen_inos = alloc::vec::Vec::new();
        for (prefix, target, expected_type) in targets {
            assert_eq!(target.link_prefix(), prefix);
            let expected_ino = target.proc_ino();
            assert!(
                !seen_inos.contains(&expected_ino),
                "namespace inode numbers must be distinct across types"
            );
            seen_inos.push(expected_ino);

            let inode = try_new_procfs_arc(|charge| ProcNsTargetInode {
                fs_id: proc_fs.fs_id(),
                target,
                _heap_charge: Some(charge),
            })
            .expect("allocate ProcNsTargetInode");

            let st = inode.stat().expect("stat ns target");
            assert!(st.mode.is_file());
            assert_eq!(st.mode.perm, 0o444);
            assert_eq!(st.dev, kernel_core::NSFS_DEV_ID);
            assert_eq!(st.ino, expected_ino);

            // Writable open fails closed with ReadOnly.
            let write_prepared = PreparedFileHandle::try_new().expect("prepare write handle");
            assert!(matches!(
                Arc::clone(&inode).open(OpenFlags(OpenFlags::O_WRONLY), write_prepared),
                Err(FsError::ReadOnly)
            ));

            // O_PATH open returns a path-only handle (not an active *NamespaceFd).
            let path_prepared = PreparedFileHandle::try_new()
                .expect("prepare O_PATH handle")
                .bind_filesystem(Arc::clone(&proc_fs));
            let path_fd = Arc::clone(&inode)
                .open(OpenFlags(OpenFlags::O_PATH), path_prepared)
                .expect("open ns target with O_PATH");
            assert!(!path_fd.is_namespace_fd());

            // Read-only open returns the matching *NamespaceFd with matching (st_dev, st_ino).
            let read_prepared = PreparedFileHandle::try_new().expect("prepare read handle");
            let fd = Arc::clone(&inode)
                .open(OpenFlags(OpenFlags::O_RDONLY), read_prepared)
                .expect("open ns target read-only");
            assert!(fd.is_namespace_fd());
            assert_eq!(fd.type_name(), expected_type);
            let fd_st = fd.stat().expect("fstat ns fd");
            assert_eq!(fd_st.dev, st.dev);
            assert_eq!(fd_st.ino, expected_ino);
            assert_eq!(fd_st.mode, 0o100444);
        }
    }

    #[test]
    fn proc_sys_binfmt_misc_and_kexec_loaded_roundtrip() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let proc_fs: Arc<dyn FileSystem> = ProcFs::try_new().expect("procfs fixture");
        let root = proc_fs.root_inode();

        // /proc/sys/kernel/kexec_loaded and kexec_crash_loaded reflect staged kexec state.
        let sys_dir = proc_fs.lookup(&root, "sys").expect("lookup /proc/sys");
        let kernel_dir = proc_fs
            .lookup(&sys_dir, "kernel")
            .expect("lookup /proc/sys/kernel");
        let kexec_loaded = proc_fs
            .lookup(&kernel_dir, "kexec_loaded")
            .expect("lookup kexec_loaded");
        let kexec_crash = proc_fs
            .lookup(&kernel_dir, "kexec_crash_loaded")
            .expect("lookup kexec_crash_loaded");

        kernel_core::kexec::unload_image(false);
        kernel_core::kexec::unload_image(true);
        let mut buf = [0u8; 64];
        let n = kexec_loaded
            .read_at(0, &mut buf)
            .expect("read kexec_loaded");
        assert_eq!(&buf[..n], b"0\n");
        let n = kexec_crash
            .read_at(0, &mut buf)
            .expect("read kexec_crash_loaded");
        assert_eq!(&buf[..n], b"0\n");

        // /proc/sys/fs/binfmt_misc/{register,status,<name>}
        let fs_dir = proc_fs.lookup(&sys_dir, "fs").expect("lookup /proc/sys/fs");
        let binfmt_dir = proc_fs
            .lookup(&fs_dir, "binfmt_misc")
            .expect("lookup /proc/sys/fs/binfmt_misc");
        let status = proc_fs
            .lookup(&binfmt_dir, "status")
            .expect("lookup status");
        let register = proc_fs
            .lookup(&binfmt_dir, "register")
            .expect("lookup register");

        // Flush any prior entries, register a magic handler, verify lookup + read + remove.
        status.write_at(0, b"-1\n").expect("flush binfmt_misc");
        status.write_at(0, b"1\n").expect("enable binfmt_misc");
        let n = status.read_at(0, &mut buf).expect("read status");
        assert_eq!(&buf[..n], b"enabled\n");

        let spec = b":procfs_demo:M:0:\\x7fDEMO::/usr/bin/demo:P\n";
        register.write_at(0, spec).expect("register handler");
        let entry = proc_fs
            .lookup(&binfmt_dir, "procfs_demo")
            .expect("lookup registered entry");
        let mut out = [0u8; 256];
        let n = entry.read_at(0, &mut out).expect("read entry");
        let text = core::str::from_utf8(&out[..n]).expect("utf8");
        assert!(text.contains("enabled\n"));
        assert!(text.contains("interpreter /usr/bin/demo\n"));
        assert!(text.contains("flags: P\n"));

        // Remove entry and verify NotFound.
        entry.write_at(0, b"-1\n").expect("remove entry");
        assert!(matches!(
            proc_fs.lookup(&binfmt_dir, "procfs_demo"),
            Err(FsError::NotFound)
        ));
    }

    #[test]
    fn proc_sys_kernel_overflow_ids_have_distinct_directory_entries() {
        let _serial = TEST_LOCK.lock();
        let fs = ProcFs::try_new().expect("procfs");
        let sys = fs.lookup(&fs.root_inode(), "sys").expect("sys");
        let kernel = fs.lookup(&sys, "kernel").expect("kernel");
        let user = fs.lookup(&sys, "user").expect("user");

        // Include the neighboring max_*_namespaces inode range in the collision check.
        let mut seen = Vec::new();
        let mut listed = Vec::new();
        for dir in [&kernel, &user] {
            let mut off = 0;
            while let Some((next, entry)) = dir.readdir(off).expect("readdir sysctl") {
                assert!(next > off);
                let inode = fs.lookup(dir, &entry.name).expect("lookup listed sysctl");
                let stat = inode.stat().expect("stat listed sysctl");
                assert_eq!((stat.dev, stat.ino), (fs.fs_id(), entry.ino));
                assert_eq!(inode.ino(), entry.ino);
                assert_eq!(stat.mode.file_type, entry.file_type);
                assert!(
                    !seen.contains(&entry.ino),
                    "duplicate inode for {}",
                    entry.name
                );
                seen.push(entry.ino);
                if dir.ino() == kernel.ino() {
                    listed.push(entry.name);
                }
                off = next;
            }
        }
        assert_eq!(
            &listed[17..21],
            [
                "tainted",
                "perf_event_paranoid",
                "overflowuid",
                "overflowgid"
            ]
        );
        assert!(kernel.readdir(usize::MAX).unwrap().is_none());
        assert!(matches!(
            fs.lookup(&kernel, "overflowid"),
            Err(FsError::NotFound)
        ));
        assert!(matches!(
            fs.lookup(&user, "overflowuid"),
            Err(FsError::NotFound)
        ));
    }

    #[test]
    fn proc_sys_kernel_overflow_ids_are_read_only_proc_text() {
        let _serial = TEST_LOCK.lock();
        let fs: Arc<dyn FileSystem> = ProcFs::try_new().expect("procfs");
        let sys = fs.lookup(&fs.root_inode(), "sys").expect("sys");
        let kernel = fs.lookup(&sys, "kernel").expect("kernel");
        let prepare = || {
            PreparedFileHandle::try_new()
                .expect("prepare sysctl handle")
                .bind_filesystem(Arc::clone(&fs))
        };
        for name in ["overflowuid", "overflowgid"] {
            let inode = fs.lookup(&kernel, name).expect("lookup overflow ID");
            let stat = inode.stat().expect("stat overflow ID");
            assert_eq!(stat.mode, FileMode::regular(0o444));
            assert_eq!(stat.ino, fs.lookup(&kernel, name).unwrap().ino());
            for flags in [OpenFlags::O_WRONLY, OpenFlags::O_RDWR] {
                assert!(matches!(
                    Arc::clone(&inode).open(OpenFlags(flags), prepare()),
                    Err(FsError::PermDenied)
                ));
            }
            assert_eq!(inode.write_at(0, b"0\n"), Err(FsError::NotSupported));
            assert_eq!(inode.truncate(0), Err(FsError::NotSupported));
            assert_eq!(read_all(&inode), "65534\n");
            assert_eq!(inode.read_at(0, &mut []), Ok(0));
            assert_eq!(inode.read_at(u64::MAX, &mut [0; 1]), Ok(0));

            let fd = inode
                .open(OpenFlags(OpenFlags::O_RDONLY), prepare())
                .expect("open overflow ID");
            let file = fd
                .as_any()
                .downcast_ref::<crate::traits::FileHandle>()
                .unwrap();
            let mut buf = [0u8; 8];
            assert_eq!(file.read(&mut buf[..2]), Ok(2));
            assert_eq!(file.read(&mut buf[2..]), Ok(4));
            assert_eq!(&buf, b"65534\n\0\0");
            assert_eq!(file.read(&mut buf), Ok(0));
        }
    }

    #[test]
    fn proc_sys_vm_mmap_min_addr_lookup_and_readdir() {
        let _serial = TEST_LOCK.lock();
        let fs: Arc<dyn FileSystem> = ProcFs::try_new().expect("procfs");
        let sys = fs.lookup(&fs.root_inode(), "sys").expect("sys");
        let vm = fs.lookup(&sys, "vm").expect("sys/vm");
        let inode = fs.lookup(&vm, "mmap_min_addr").expect("mmap_min_addr");
        let stat = inode.stat().expect("stat mmap_min_addr");
        assert_eq!(inode.ino(), 97);
        assert_eq!((stat.dev, stat.ino), (fs.fs_id(), inode.ino()));
        assert!(stat.mode.is_file());
        assert_eq!((stat.mode.perm, stat.uid, stat.gid), (0o444, 0, 0));

        // The component cache bypasses dynamic filesystems like procfs.
        let again = crate::cache::lookup_cached(&fs, &vm, "mmap_min_addr").expect("lookup again");
        assert_eq!((again.fs_id(), again.ino()), (stat.dev, stat.ino));
        assert!(matches!(
            fs.lookup(&vm, "mmap_min_addr_extra"),
            Err(FsError::NotFound)
        ));

        let mut offset = 0;
        let mut found = 0;
        while let Some((next, entry)) = vm.readdir(offset).expect("readdir sys/vm") {
            assert_eq!(next, offset + 1);
            if entry.name == "mmap_min_addr" {
                assert_eq!(offset, 9);
                assert_eq!(entry.ino, stat.ino);
                assert_eq!(entry.file_type, FileType::Regular);
                found += 1;
            } else {
                assert_ne!(entry.ino, stat.ino);
            }
            offset = next;
        }
        assert_eq!(found, 1);
    }

    #[test]
    fn proc_sys_vm_mmap_min_addr_is_read_only_and_tracks_the_mapping_floor() {
        let _serial = TEST_LOCK.lock();
        let fs: Arc<dyn FileSystem> = ProcFs::try_new().expect("procfs");
        let sys = fs.lookup(&fs.root_inode(), "sys").expect("sys");
        let vm = fs.lookup(&sys, "vm").expect("sys/vm");
        let inode = fs.lookup(&vm, "mmap_min_addr").expect("mmap_min_addr");
        let expected = alloc::format!("{}\n", kernel_core::usercopy::MMAP_MIN_ADDR);
        let prepare = || {
            PreparedFileHandle::try_new()
                .expect("prepare file handle")
                .bind_filesystem(fs.clone())
        };
        for flags in [
            OpenFlags::O_WRONLY,
            OpenFlags::O_RDWR,
            OpenFlags::O_WRONLY | OpenFlags::O_TRUNC,
        ] {
            assert!(matches!(
                inode.clone().open(OpenFlags(flags), prepare()),
                Err(FsError::PermDenied)
            ));
        }
        assert!(inode.write_at(0, b"0\n").is_err());
        assert!(inode.truncate(0).is_err());
        assert_eq!(read_all(&inode), expected);

        let fd = inode
            .clone()
            .open(OpenFlags(OpenFlags::O_RDONLY), prepare())
            .expect("open mmap_min_addr");
        let file = fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("vfs file handle");
        assert_eq!(file.write(b"0\n"), Err(FsError::BadFd));
        let mut buf = [0u8; 2];
        for chunk in expected.as_bytes().chunks(buf.len()) {
            assert_eq!(file.read(&mut buf), Ok(chunk.len()));
            assert_eq!(&buf[..chunk.len()], chunk);
        }
        assert_eq!(file.read(&mut buf), Ok(0));
        assert_eq!(inode.read_at(1, &mut buf[..1]), Ok(1));
        assert_eq!(buf[0], expected.as_bytes()[1]);
        assert_eq!(inode.read_at(expected.len() as u64, &mut buf), Ok(0));
        assert_eq!(inode.read_at(u64::MAX, &mut buf), Ok(0));
    }

    #[test]
    fn proc_sys_kernel_sched_sysctls_roundtrip() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let proc_fs: Arc<dyn FileSystem> = ProcFs::try_new().expect("procfs fixture");
        let root = proc_fs.root_inode();
        let sys_dir = proc_fs.lookup(&root, "sys").expect("lookup /proc/sys");
        let kernel_dir = proc_fs
            .lookup(&sys_dir, "kernel")
            .expect("lookup /proc/sys/kernel");

        let rt_period = proc_fs
            .lookup(&kernel_dir, "sched_rt_period_us")
            .expect("lookup sched_rt_period_us");
        let rt_runtime = proc_fs
            .lookup(&kernel_dir, "sched_rt_runtime_us")
            .expect("lookup sched_rt_runtime_us");
        let uclamp_min = proc_fs
            .lookup(&kernel_dir, "sched_util_clamp_min")
            .expect("lookup sched_util_clamp_min");
        let uclamp_max = proc_fs
            .lookup(&kernel_dir, "sched_util_clamp_max")
            .expect("lookup sched_util_clamp_max");

        let mut buf = [0u8; 64];
        let n = rt_period.read_at(0, &mut buf).expect("read rt_period");
        assert_eq!(&buf[..n], b"1000000\n");
        let n = rt_runtime.read_at(0, &mut buf).expect("read rt_runtime");
        assert_eq!(&buf[..n], b"950000\n");

        uclamp_min.write_at(0, b"128\n").expect("set uclamp_min");
        uclamp_max.write_at(0, b"768\n").expect("set uclamp_max");
        let n = uclamp_min.read_at(0, &mut buf).expect("read uclamp_min");
        assert_eq!(&buf[..n], b"128\n");
        let n = uclamp_max.read_at(0, &mut buf).expect("read uclamp_max");
        assert_eq!(&buf[..n], b"768\n");

        // Restore defaults cleanly.
        uclamp_max.write_at(0, b"1024\n").expect("reset uclamp_max");
        uclamp_min.write_at(0, b"0\n").expect("reset uclamp_min");
    }

    #[test]
    fn proc_runtime_runc_sys_net_and_pid_entries() {
        let _serial = TEST_LOCK.lock();
        let proc_fs: Arc<dyn FileSystem> = ProcFs::try_new().expect("procfs fixture");
        let root = proc_fs.root_inode();

        // Top-level runtime/container entries.
        let filesystems = read_all(&proc_fs.lookup(&root, "filesystems").expect("filesystems"));
        assert!(filesystems.contains("tmpfs\n"));
        assert!(filesystems.contains("overlay\n"));
        assert!(filesystems.contains("cgroup2\n"));
        let cgroups = read_all(&proc_fs.lookup(&root, "cgroups").expect("cgroups"));
        assert!(cgroups.contains("#subsys_name\thierarchy\tnum_cgroups\tenabled"));
        let stat_txt = read_all(&proc_fs.lookup(&root, "stat").expect("stat"));
        assert!(stat_txt.contains("cpu "));
        assert!(stat_txt.contains("btime "));
        let loadavg = read_all(&proc_fs.lookup(&root, "loadavg").expect("loadavg"));
        assert!(loadavg.contains("0.00 0.00 0.00"));
        let devices = read_all(&proc_fs.lookup(&root, "devices").expect("devices"));
        assert!(devices.contains("Character devices:"));
        let _modules = read_all(&proc_fs.lookup(&root, "modules").expect("modules"));
        let _cmdline = read_all(&proc_fs.lookup(&root, "cmdline").expect("cmdline"));

        // /proc/sys/kernel/* & random/*
        let sys_dir = proc_fs.lookup(&root, "sys").expect("sys");
        let kernel_dir = proc_fs.lookup(&sys_dir, "kernel").expect("sys/kernel");
        let cap_last = read_all(
            &proc_fs
                .lookup(&kernel_dir, "cap_last_cap")
                .expect("cap_last_cap"),
        );
        assert_eq!(cap_last, "40\n");
        let pid_max = read_all(&proc_fs.lookup(&kernel_dir, "pid_max").expect("pid_max"));
        assert_eq!(pid_max, "32768\n");
        let random_dir = proc_fs
            .lookup(&kernel_dir, "random")
            .expect("sys/kernel/random");
        let uuid = read_all(&proc_fs.lookup(&random_dir, "uuid").expect("uuid"));
        assert_eq!(uuid.trim().len(), 36);
        assert_eq!(uuid.as_bytes()[8], b'-');
        assert_eq!(uuid.as_bytes()[14], b'4');
        let boot_id = read_all(&proc_fs.lookup(&random_dir, "boot_id").expect("boot_id"));
        assert_eq!(boot_id.trim().len(), 36);

        let linux_compat = proc_fs
            .lookup(&kernel_dir, "linux_compat")
            .expect("linux_compat");
        let ostype = proc_fs.lookup(&kernel_dir, "ostype").expect("ostype");
        let osrelease = proc_fs.lookup(&kernel_dir, "osrelease").expect("osrelease");
        assert_eq!(read_all(&linux_compat), "0\n");
        assert_eq!(read_all(&ostype), "Zero-OS\n");
        assert_eq!(read_all(&osrelease), "1.6.0\n");
        // Without a privileged caller, sysctl writes fail closed.
        process::set_current_pid(None);
        assert!(matches!(
            linux_compat.write_at(0, b"1\n"),
            Err(FsError::PermDenied)
        ));

        // Mount a temporary root process in PROCESS_TABLE to test privileged sysctls & /proc/<pid>/*.
        let pid = {
            let table = PROCESS_TABLE.read();
            (64..(64 + 256))
                .find(|&p| table.get(p).is_none_or(Option::is_none))
                .expect("free pid slot")
        };
        let proc_arc = Process::try_new_pcb(
            pid,
            1,
            ProcessNameSnapshot::from_parts("runc-test", ""),
            120,
        )
        .expect("test pcb");
        {
            let mut g = proc_arc.lock();
            g.state = ProcessState::Ready;
            g.user_ns = user_namespace::root_user_namespace();
            g.user_ns_for_children = user_namespace::root_user_namespace();
            g.environ
                .try_extend_from_slice(b"PATH=/usr/bin\0HOME=/root\0")
                .expect("seed environ");
            g.shared_credentials().hosted_mutate_credentials(|c| {
                c.uid = 0;
                c.euid = 0;
                c.suid = 0;
                c.gid = 0;
                c.egid = 0;
                c.sgid = 0;
                c.cap_effective = u64::MAX;
                c.cap_permitted = u64::MAX;
            });
        }
        {
            let mut table = PROCESS_TABLE.lock();
            if table.len() <= pid {
                let missing = pid + 1 - table.len();
                table.try_reserve_exact(missing).expect("reserve table");
                while table.len() <= pid {
                    table.push_reserved(None).expect("push slot");
                }
            }
            table[pid] = Some(proc_arc.clone());
        }
        process::set_current_pid(Some(pid));
        struct PidCleanup(usize);
        impl Drop for PidCleanup {
            fn drop(&mut self) {
                kernel_core::uts_namespace::root_uts_namespace().set_linux_compat(false);
                process::set_current_pid(None);
                let detached = PROCESS_TABLE.lock()[self.0].take();
                drop(detached);
            }
        }
        let _cleanup = PidCleanup(pid);

        // Privileged linux_compat round-trip (restore afterwards).
        linux_compat
            .write_at(0, b"1\n")
            .expect("enable linux_compat");
        assert_eq!(read_all(&linux_compat), "1\n");
        assert_eq!(read_all(&ostype), "Linux\n");
        assert_eq!(read_all(&osrelease), "6.12.0-nilix\n");
        linux_compat
            .write_at(0, b"0\n")
            .expect("restore linux_compat");
        assert_eq!(read_all(&ostype), "Zero-OS\n");

        // /proc/sys/vm/*, /proc/sys/fs/*, /proc/sys/net/*
        let vm_dir = proc_fs.lookup(&sys_dir, "vm").expect("sys/vm");
        let overcommit = proc_fs
            .lookup(&vm_dir, "overcommit_memory")
            .expect("overcommit_memory");
        let orig_oc = read_all(&overcommit);
        assert_eq!(orig_oc, "2\n");
        overcommit.write_at(0, b"0\n").expect("set overcommit 0");
        assert_eq!(read_all(&overcommit), "0\n");
        overcommit.write_at(0, b"1\n").expect("set overcommit 1");
        assert_eq!(read_all(&overcommit), "1\n");
        overcommit
            .write_at(0, orig_oc.as_bytes())
            .expect("restore overcommit");
        let max_map_count = proc_fs
            .lookup(&vm_dir, "max_map_count")
            .expect("max_map_count");
        assert_eq!(
            read_all(&max_map_count),
            alloc::format!("{}\n", kernel_core::syscall::vm_max_map_count())
        );
        max_map_count
            .truncate(0)
            .expect("root truncate on max_map_count (O_WRONLY|O_TRUNC)");
        max_map_count
            .write_at(0, b"1048576\n")
            .expect("set max_map_count 1048576");
        assert_eq!(read_all(&max_map_count), "1048576\n");
        assert!(matches!(
            max_map_count.write_at(0, b"0\n"),
            Err(FsError::Invalid)
        ));
        kernel_core::syscall::reset_vm_max_map_count_override();
        let swappiness = proc_fs.lookup(&vm_dir, "swappiness").expect("swappiness");
        let orig_swap = read_all(&swappiness);
        assert_eq!(orig_swap, "60\n");
        swappiness
            .write_at(0, b"120\n")
            .expect("set swappiness 120");
        assert_eq!(read_all(&swappiness), "120\n");
        assert!(matches!(
            swappiness.write_at(0, b"201\n"),
            Err(FsError::Invalid)
        ));
        swappiness
            .write_at(0, orig_swap.as_bytes())
            .expect("restore swappiness");
        let vmstat_inode = proc_fs.lookup(&root, "vmstat").expect("vmstat");
        let vmstat_text = read_all(&vmstat_inode);
        assert!(vmstat_text.contains("pswpin "));
        assert!(vmstat_text.contains("pswpout "));
        let fs_dir = proc_fs.lookup(&sys_dir, "fs").expect("sys/fs");
        let inotify_dir = proc_fs.lookup(&fs_dir, "inotify").expect("sys/fs/inotify");
        assert_eq!(
            read_all(
                &proc_fs
                    .lookup(&inotify_dir, "max_user_watches")
                    .expect("max_user_watches")
            ),
            "65536\n"
        );
        let sys_net = proc_fs.lookup(&sys_dir, "net").expect("sys/net");
        let ipv4_dir = proc_fs.lookup(&sys_net, "ipv4").expect("sys/net/ipv4");
        let ip_forward = proc_fs.lookup(&ipv4_dir, "ip_forward").expect("ip_forward");
        let orig_fwd = read_all(&ip_forward);
        ip_forward.write_at(0, b"1\n").expect("enable ip_forward");
        assert_eq!(read_all(&ip_forward), "1\n");
        ip_forward
            .write_at(0, orig_fwd.as_bytes())
            .expect("restore ip_forward");

        // /proc/net/{dev,route,tcp,udp,unix,if_inet6,ipv6_route}
        let net_dir = proc_fs.lookup(&root, "net").expect("proc/net");
        let net_dev = read_all(&proc_fs.lookup(&net_dir, "dev").expect("net/dev"));
        assert!(net_dev.contains("Inter-|"));
        assert!(net_dev.contains("lo:"));
        let net_route = read_all(&proc_fs.lookup(&net_dir, "route").expect("net/route"));
        assert!(net_route.contains("Iface\tDestination"));
        assert!(
            read_all(&proc_fs.lookup(&net_dir, "tcp").expect("net/tcp")).contains("local_address")
        );
        assert!(
            read_all(&proc_fs.lookup(&net_dir, "udp").expect("net/udp")).contains("local_address")
        );
        assert!(read_all(&proc_fs.lookup(&net_dir, "unix").expect("net/unix")).contains("Num"));

        // /proc/<pid>/{comm,setgroups,oom_score_adj,environ,cwd,root,attr/current,status}
        let pid_dir = proc_fs
            .lookup(&root, &alloc::format!("{pid}"))
            .expect("lookup /proc/<pid>");
        let comm = proc_fs.lookup(&pid_dir, "comm").expect("comm");
        assert_eq!(read_all(&comm), "runc-test\n");
        let env_inode = proc_fs.lookup(&pid_dir, "environ").expect("environ");
        let mut env_buf = [0u8; 64];
        let env_n = env_inode.read_at(0, &mut env_buf).expect("read environ");
        assert_eq!(&env_buf[..env_n], b"PATH=/usr/bin\0HOME=/root\0");
        let oom = proc_fs
            .lookup(&pid_dir, "oom_score_adj")
            .expect("oom_score_adj");
        assert_eq!(read_all(&oom), "0\n");
        oom.write_at(0, b"-500\n").expect("set oom_score_adj");
        assert_eq!(read_all(&oom), "-500\n");
        let setgroups = proc_fs.lookup(&pid_dir, "setgroups").expect("setgroups");
        assert_eq!(read_all(&setgroups), "allow\n");
        // kc-process-8: writing "deny" in the root user namespace must return EPERM.
        assert_eq!(setgroups.write_at(0, b"deny\n"), Err(FsError::PermDenied));
        assert_eq!(read_all(&setgroups), "allow\n");
        assert_eq!(setgroups.write_at(0, b"allow\n"), Ok(6));
        let status_txt = read_all(&proc_fs.lookup(&pid_dir, "status").expect("status"));
        assert!(status_txt.contains("CapEff:\t"));
        assert!(status_txt.contains("CapBnd:\t"));
        assert!(status_txt.contains("CapAmb:\t"));
        assert!(status_txt.contains("NoNewPrivs:\t"));
        assert!(status_txt.contains("Seccomp:\t"));
        let attr_dir = proc_fs.lookup(&pid_dir, "attr").expect("attr");
        assert_eq!(
            read_all(&proc_fs.lookup(&attr_dir, "current").expect("attr/current")),
            "unconfined\n"
        );
        // Direct inode reads use the global VFS. Bind the fixture to a real
        // root so both links can render their saved directory handles.
        let vfs = &*crate::manager::VFS;
        if matches!(vfs.stat_trusted("/"), Err(FsError::NotFound)) {
            vfs.mount_in_namespace(
                &kernel_core::ROOT_MNT_NAMESPACE,
                "/",
                crate::RamFs::try_new().unwrap(),
            )
            .unwrap();
        }
        let (_, context) = vfs.exec_path_test_context("/").unwrap();
        let _ = proc_arc.lock().fs.replace(context.fs);
        let cwd_inode = proc_fs.lookup(&pid_dir, "cwd").expect("cwd");
        assert!(cwd_inode.stat().expect("stat cwd").mode.is_symlink());
        assert_eq!(read_all(&cwd_inode), "/");
        let root_inode = proc_fs.lookup(&pid_dir, "root").expect("root");
        assert!(root_inode.stat().expect("stat root").mode.is_symlink());
        assert_eq!(read_all(&root_inode), "/");

        drop(_cleanup);
        drop(proc_arc);
    }

    #[test]
    fn proc_pressure_psi_directory_and_triggers() {
        let _serial = TEST_LOCK.lock();
        let proc_fs: Arc<dyn FileSystem> = ProcFs::try_new().expect("procfs fixture");
        let root = proc_fs.root_inode();

        let pdir = proc_fs
            .lookup(&root, "pressure")
            .expect("lookup /proc/pressure");
        assert!(pdir.is_dir());
        assert_eq!(pdir.ino(), 70);
        // Verify no collision with /proc/sys/kernel/ostype (ino 33).
        let sys_dir = proc_fs.lookup(&root, "sys").expect("sys");
        let kern_dir = proc_fs.lookup(&sys_dir, "kernel").expect("sys/kernel");
        let ostype = proc_fs.lookup(&kern_dir, "ostype").expect("ostype");
        assert_ne!(pdir.ino(), ostype.ino());

        let parent = proc_fs
            .directory_parent(&pdir)
            .expect("dir parent")
            .expect("has parent");
        assert_eq!(parent.name, "pressure");
        assert_eq!(parent.inode.ino(), root.ino());

        let mut names = alloc::vec::Vec::new();
        let mut inos = alloc::vec::Vec::new();
        let mut off = 0usize;
        while let Some((next, ent)) = pdir.readdir(off).expect("readdir pressure") {
            names.push(ent.name);
            inos.push(ent.ino);
            off = next;
        }
        assert_eq!(names, alloc::vec!["cpu", "memory", "io"]);
        assert_eq!(inos, alloc::vec![71, 72, 73]);

        // Unprivileged caller (no active root process) must be denied PSI trigger writes.
        let mem_file = proc_fs.lookup(&pdir, "memory").expect("lookup memory");
        assert_eq!(
            mem_file.write_at(0, b"some 150000 1000000\n"),
            Err(FsError::PermDenied)
        );

        // Install a temporary host-root process fixture for privileged trigger writes.
        process::set_current_pid(None);
        let pid = {
            let table = PROCESS_TABLE.read();
            (64..(64 + 256))
                .find(|&p| table.get(p).is_none_or(Option::is_none))
                .expect("free pid slot")
        };
        let proc_arc =
            Process::try_new_pcb(pid, 1, ProcessNameSnapshot::from_parts("psi-test", ""), 120)
                .expect("test pcb");
        {
            let mut g = proc_arc.lock();
            g.state = ProcessState::Ready;
            g.user_ns = user_namespace::root_user_namespace();
            g.user_ns_for_children = user_namespace::root_user_namespace();
            g.shared_credentials().hosted_mutate_credentials(|c| {
                c.uid = 0;
                c.euid = 0;
                c.suid = 0;
                c.gid = 0;
                c.egid = 0;
                c.sgid = 0;
                c.cap_effective = u64::MAX;
                c.cap_permitted = u64::MAX;
            });
        }
        {
            let mut table = PROCESS_TABLE.lock();
            if table.len() <= pid {
                let missing = pid + 1 - table.len();
                table.try_reserve_exact(missing).expect("reserve table");
                while table.len() <= pid {
                    table.push_reserved(None).expect("push slot");
                }
            }
            table[pid] = Some(proc_arc.clone());
        }
        process::set_current_pid(Some(pid));
        struct PidCleanup(usize);
        impl Drop for PidCleanup {
            fn drop(&mut self) {
                process::set_current_pid(None);
                let detached = PROCESS_TABLE.lock()[self.0].take();
                drop(detached);
            }
        }
        let _cleanup = PidCleanup(pid);

        kernel_core::cgroup::record_system_psi_stall(
            kernel_core::cgroup::PsiResource::Memory,
            5_000_000,
            2_000_000,
        );
        for name in ["cpu", "memory", "io"] {
            let f = proc_fs.lookup(&pdir, name).expect("lookup psi file");
            let txt = read_all(&f);
            assert!(txt.contains("some avg10="));
            assert!(txt.contains("total="));
            if name == "cpu" {
                assert!(
                    !txt.contains("full avg10="),
                    "/proc/pressure/cpu must omit full line"
                );
                assert_eq!(
                    f.write_at(0, b"full 150000 1000000\n"),
                    Err(FsError::Invalid)
                );
            } else {
                assert!(txt.contains("full avg10="));
                assert_eq!(
                    f.write_at(0, b"full 150000 1000000\n")
                        .expect("valid full trigger"),
                    20
                );
            }
            assert_eq!(
                f.write_at(0, b"some 150000 1000000\n")
                    .expect("valid some trigger"),
                20
            );
            assert_eq!(
                f.write_at(1, b"some 150000 1000000\n"),
                Err(FsError::Invalid)
            );
            assert_eq!(f.write_at(0, b""), Err(FsError::Invalid));
            assert_eq!(f.write_at(0, &[b'a'; 65]), Err(FsError::Invalid));
            assert_eq!(f.write_at(0, b"some 0 1000000"), Err(FsError::Invalid));
            assert_eq!(f.write_at(0, b"bogus 100 1000000"), Err(FsError::Invalid));
        }

        drop(_cleanup);
        drop(proc_arc);
    }

    #[test]
    fn procfs_sys_vm_dirty_writeback_controls() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let proc_fs = ProcFs::try_new().expect("create procfs");
        let root = proc_fs.root_inode();
        let sys_dir = proc_fs.lookup(&root, "sys").expect("sys");
        let vm_dir = proc_fs.lookup(&sys_dir, "vm").expect("vm");

        let read_all = |inode: &Arc<dyn Inode>| {
            let mut buf = [0u8; 1024];
            let n = inode.read_at(0, &mut buf).expect("read procfs");
            alloc::string::String::from_utf8_lossy(&buf[..n]).into_owned()
        };

        let bg = proc_fs
            .lookup(&vm_dir, "dirty_background_ratio")
            .expect("dirty_background_ratio");
        let ratio = proc_fs.lookup(&vm_dir, "dirty_ratio").expect("dirty_ratio");
        let wb = proc_fs
            .lookup(&vm_dir, "dirty_writeback_centisecs")
            .expect("dirty_writeback_centisecs");
        let exp = proc_fs
            .lookup(&vm_dir, "dirty_expire_centisecs")
            .expect("dirty_expire_centisecs");

        // Distinct inodes 75..=78 and 0o644 writable permissions.
        assert_eq!(bg.ino(), 75);
        assert_eq!(ratio.ino(), 76);
        assert_eq!(wb.ino(), 77);
        assert_eq!(exp.ino(), 78);
        assert_eq!(bg.stat().expect("stat bg").mode, FileMode::regular(0o644));
        assert_eq!(
            ratio.stat().expect("stat ratio").mode,
            FileMode::regular(0o644)
        );

        // Without a privileged current process, writes must be rejected with PermDenied.
        assert_eq!(bg.write_at(0, b"15\n"), Err(FsError::PermDenied));

        // Install a root fixture process for privileged sysctl round-trip verification.
        let pid = {
            let table = PROCESS_TABLE.read();
            (90usize..256)
                .find(|&p| table.get(p).is_none_or(Option::is_none))
                .expect("free pid slot")
        };
        let proc_arc = Process::try_new_pcb(
            pid,
            1,
            ProcessNameSnapshot::from_parts("dirty-ctl", ""),
            120,
        )
        .expect("test pcb");
        {
            let mut g = proc_arc.lock();
            g.state = ProcessState::Ready;
            g.user_ns = user_namespace::root_user_namespace();
            g.user_ns_for_children = user_namespace::root_user_namespace();
            g.shared_credentials().hosted_mutate_credentials(|c| {
                c.uid = 0;
                c.euid = 0;
                c.suid = 0;
                c.gid = 0;
                c.egid = 0;
                c.sgid = 0;
                c.cap_effective = u64::MAX;
                c.cap_permitted = u64::MAX;
            });
        }
        {
            let mut table = PROCESS_TABLE.lock();
            if table.len() <= pid {
                let missing = pid + 1 - table.len();
                table.try_reserve_exact(missing).expect("reserve table");
                while table.len() <= pid {
                    table.push_reserved(None).expect("push slot");
                }
            }
            table[pid] = Some(proc_arc.clone());
        }
        process::set_current_pid(Some(pid));
        struct DirtyPidCleanup(usize);
        impl Drop for DirtyPidCleanup {
            fn drop(&mut self) {
                process::set_current_pid(None);
                let detached = PROCESS_TABLE.lock()[self.0].take();
                drop(detached);
            }
        }
        let _cleanup = DirtyPidCleanup(pid);

        // Read defaults, write valid values, reject out-of-range writes, and restore defaults.
        assert_eq!(read_all(&bg), "10\n");
        assert_eq!(bg.write_at(0, b"15\n"), Ok(3));
        assert_eq!(read_all(&bg), "15\n");
        assert_eq!(bg.write_at(0, b"101\n"), Err(FsError::Invalid));
        assert_eq!(bg.write_at(0, b"10\n"), Ok(3));

        assert_eq!(read_all(&ratio), "20\n");
        assert_eq!(ratio.write_at(0, b"35\n"), Ok(3));
        assert_eq!(read_all(&ratio), "35\n");
        assert_eq!(ratio.write_at(0, b"0\n"), Err(FsError::Invalid));
        assert_eq!(ratio.write_at(0, b"101\n"), Err(FsError::Invalid));
        assert_eq!(ratio.write_at(0, b"20\n"), Ok(3));

        assert_eq!(read_all(&wb), "500\n");
        assert_eq!(wb.write_at(0, b"0\n"), Ok(2));
        assert_eq!(read_all(&wb), "0\n");
        assert_eq!(wb.write_at(0, b"360001\n"), Err(FsError::Invalid));
        assert_eq!(wb.write_at(0, b"500\n"), Ok(4));

        assert_eq!(read_all(&exp), "3000\n");
        assert_eq!(exp.write_at(0, b"1500\n"), Ok(5));
        assert_eq!(read_all(&exp), "1500\n");
        assert_eq!(exp.write_at(0, b"360001\n"), Err(FsError::Invalid));
        assert_eq!(exp.write_at(0, b"3000\n"), Ok(5));

        let vmstat = proc_fs.lookup(&root, "vmstat").expect("vmstat");
        let vmstat_txt = read_all(&vmstat);
        assert!(vmstat_txt.contains("nr_dirty "));
        assert!(vmstat_txt.contains("nr_written "));
        assert!(vmstat_txt.contains("vma_lock_success "));
        assert!(vmstat_txt.contains("vma_lock_abort "));
        assert!(vmstat_txt.contains("vma_lock_retry "));
        assert!(vmstat_txt.contains("vma_lock_miss "));
        assert!(vmstat_txt.contains("pgreadahead_pages "));
        assert!(vmstat_txt.contains("pgreadahead_hits "));
        assert!(vmstat_txt.contains("direct_io_reads "));
        assert!(vmstat_txt.contains("direct_io_writes "));
        assert!(vmstat_txt.contains("compact_file_migrated "));
        assert!(vmstat_txt.contains("workingset_refault_file "));
        assert!(vmstat_txt.contains("workingset_activate_file "));
        assert!(vmstat_txt.contains("memcg_reclaimed "));
        assert!(vmstat_txt.contains("shmem_swapped_out "));
        assert!(vmstat_txt.contains("shmem_swapped_in "));
    }

    #[test]
    fn procfs_softirqs_exposes_linux_vectors_and_distinct_inode() {
        let proc_fs = ProcFs::try_new().expect("create procfs");
        let root = proc_fs.root_inode();
        let softirqs = proc_fs.lookup(&root, "softirqs").expect("/proc/softirqs");
        assert_eq!(softirqs.ino(), PROC_SOFTIRQS_INO);
        assert_eq!(softirqs.stat().expect("stat").ino, PROC_SOFTIRQS_INO);

        let text = read_all(&softirqs);
        assert!(text.contains("CPU0"));
        for name in kernel_core::softirq::SOFTIRQ_NAMES {
            assert!(text.contains(name), "missing softirq vector {}", name);
        }

        // Verify readdir reports the same inode number for `softirqs`.
        let mut found = false;
        let mut off = 0usize;
        while let Ok(Some((next, entry))) = root.readdir(off) {
            if entry.name == "softirqs" {
                assert_eq!(entry.ino, PROC_SOFTIRQS_INO);
                found = true;
                break;
            }
            off = next;
        }
        assert!(found, "softirqs missing from /proc readdir");
    }

    #[test]
    fn procfs_user_stack_range_strictly_contains_initial_rsp() {
        // Committed stack window from ELF loader + ASLR initial RSP.
        let floor = 0x0000_7fff_ff7f_e000usize;
        let top = 0x0000_7fff_ffff_e000usize;
        let initial_rsp = 0x0000_7fff_fffd_1620u64;
        let (lo, hi) =
            snapshot_user_stack_range(floor, top, Some(initial_rsp)).expect("stack range");
        assert_eq!(lo & 0xfff, 0);
        assert_eq!(hi & 0xfff, 0);
        assert!(lo <= initial_rsp && initial_rsp < hi);
        assert_eq!(lo, floor as u64);
        assert_eq!(hi, top as u64);

        // Fallback when stack_floor_committed is unset still strictly brackets SP.
        let (f_lo, f_hi) = snapshot_user_stack_range(0, 0, Some(initial_rsp)).expect("fallback");
        assert_eq!(f_lo & 0xfff, 0);
        assert_eq!(f_hi & 0xfff, 0);
        assert!(f_lo <= initial_rsp && initial_rsp < f_hi);
    }

    #[test]
    fn procfs_cpuinfo_reports_flags_without_unenabled_avx512() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let text = generate_cpuinfo().expect("generate_cpuinfo");
        assert!(text.contains("processor\t: 0\n"));
        assert!(text.contains("flags\t\t: fpu "));
        assert!(
            !text.contains("avx512"),
            "cpuinfo must not advertise unenabled AVX-512 bits"
        );
    }

    #[test]
    fn procfs_sys_fs_linux7_limits_and_live_inotify_tunables() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let proc_fs = ProcFs::try_new().expect("create procfs");
        let root = proc_fs.root_inode();
        let sys = proc_fs.lookup(&root, "sys").expect("/proc/sys");
        let fs_dir = proc_fs.lookup(&sys, "fs").expect("/proc/sys/fs");

        let file_max = proc_fs.lookup(&fs_dir, "file-max").expect("file-max");
        assert_eq!(read_all(&file_max).trim(), "9223372036854775807");

        let nr_open = proc_fs.lookup(&fs_dir, "nr_open").expect("nr_open");
        assert_eq!(
            read_all(&nr_open).trim().parse::<i32>().expect("nr_open"),
            kernel_core::process::MAX_FD
        );

        let pipe_max = proc_fs
            .lookup(&fs_dir, "pipe-max-size")
            .expect("pipe-max-size");
        assert_ne!(
            pipe_max.ino(),
            PROC_SOFTIRQS_INO,
            "pipe-max-size inode must not collide with /proc/softirqs"
        );
        assert_eq!(read_all(&pipe_max).trim(), "1048576");

        let epoll_dir = proc_fs
            .lookup(&fs_dir, "epoll")
            .expect("/proc/sys/fs/epoll");
        let epoll_watches = proc_fs
            .lookup(&epoll_dir, "max_user_watches")
            .expect("epoll max_user_watches");
        assert_eq!(
            read_all(&epoll_watches)
                .trim()
                .parse::<usize>()
                .expect("epoll watches"),
            kernel_core::epoll::runtime_epoll_max_watches()
        );

        let inotify_dir = proc_fs
            .lookup(&fs_dir, "inotify")
            .expect("/proc/sys/fs/inotify");
        let max_watches = proc_fs
            .lookup(&inotify_dir, "max_user_watches")
            .expect("inotify max_user_watches");
        let orig = kernel_core::fs_notify::inotify_max_user_watches();
        assert_eq!(
            read_all(&max_watches)
                .trim()
                .parse::<usize>()
                .expect("inotify watches"),
            orig
        );
        // Live update via atomic setter reflects immediately on readback.
        kernel_core::fs_notify::set_inotify_max_user_watches(131_072).expect("set watches");
        assert_eq!(read_all(&max_watches).trim(), "131072");
        kernel_core::fs_notify::set_inotify_max_user_watches(orig).expect("restore watches");
    }

    #[test]
    fn procfs_stat_reports_realtime_btime() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        struct WallClockRestore(u64);
        impl Drop for WallClockRestore {
            fn drop(&mut self) {
                if self.0 == 0 {
                    kernel_core::time::set_wall_clock_epoch_secs(0);
                } else {
                    let target = self.0.saturating_add(kernel_core::time::monotonic_ns());
                    let _ = kernel_core::time::set_wall_clock_ns(target);
                }
            }
        }
        let _restore = WallClockRestore(kernel_core::time::wall_clock_offset_ns());

        const EPOCH: u64 = 1_760_000_000;
        kernel_core::time::set_wall_clock_epoch_secs(EPOCH);

        let proc_fs = ProcFs::try_new().expect("create procfs");
        let root = proc_fs.root_inode();
        let stat_inode = proc_fs.lookup(&root, "stat").expect("/proc/stat");
        let text = read_all(&stat_inode);
        let btime_line = text
            .lines()
            .find(|l| l.starts_with("btime "))
            .expect("btime line in /proc/stat");
        let btime: u64 = btime_line
            .strip_prefix("btime ")
            .unwrap()
            .trim()
            .parse()
            .expect("parse btime");
        assert_eq!(btime, kernel_core::time::boot_time_secs());
        assert!(btime >= EPOCH - 60 && btime <= EPOCH);
    }

    #[test]
    fn procfs_stat_multi_cpu_user_hz_and_process_counters() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Snapshot baselines before bumping per-CPU stats and simulating 2 online CPUs.
        struct OnlineMaskRestore;
        impl Drop for OnlineMaskRestore {
            fn drop(&mut self) {
                process::set_test_online_cpu_mask_override(0);
            }
        }
        let _restore_mask = OnlineMaskRestore;
        process::set_test_online_cpu_mask_override(0b11);

        let before0 = process::cpu_time_stats(0);
        let before1 = process::cpu_time_stats(1);
        let before_intr = process::total_interrupts();
        let before_ctxt = process::total_context_switches();

        // Add exact multiples of 10 ms (1 USER_HZ jiffy = 10 ms).
        process::note_cpu_user_ticks(0, 40, false); // +4 user
        process::note_cpu_user_ticks(0, 20, true); // +2 nice
        process::note_cpu_system_ticks(0, 10); // +1 system
        process::note_cpu_idle_ticks(0, 300); // +30 idle
        process::note_cpu_idle_ticks(1, 500); // +50 idle
        process::note_cpu_interrupt(0);
        process::note_cpu_interrupt(1);
        process::note_context_switch(0);

        let proc_fs = ProcFs::try_new().expect("create procfs");
        let root = proc_fs.root_inode();
        let stat_inode = proc_fs.lookup(&root, "stat").expect("/proc/stat");
        let mut buf = [0u8; 4096];
        let len = stat_inode.read_at(0, &mut buf).expect("read /proc/stat");
        let text = core::str::from_utf8(&buf[..len]).expect("utf8 /proc/stat");

        let parse_cpu = |prefix: &str| -> Vec<u64> {
            let line = text
                .lines()
                .find(|l| l.starts_with(prefix))
                .unwrap_or_else(|| panic!("missing line '{prefix}' in:\n{text}"));
            line.split_whitespace()
                .skip(1)
                .map(|tok| tok.parse::<u64>().expect("parse cpu tick"))
                // lint-fallible: INFALLIBLE-OK(hosted unit test)
                .collect()
        };

        let agg = parse_cpu("cpu  ");
        let c0 = parse_cpu("cpu0 ");
        let c1 = parse_cpu("cpu1 ");
        assert_eq!(agg.len(), 10);
        assert_eq!(c0.len(), 10);
        assert_eq!(c1.len(), 10);

        assert_eq!(c0[0], (before0.user_ticks + 40) / 10);
        assert_eq!(c0[1], (before0.nice_ticks + 20) / 10);
        assert_eq!(c0[2], (before0.system_ticks + 10) / 10);
        assert_eq!(c0[3], (before0.idle_ticks + 300) / 10);
        assert_eq!(c1[3], (before1.idle_ticks + 500) / 10);
        // Aggregate line reflects all online CPUs (user/nice/system/idle >= c0 + c1).
        assert!(agg[3] >= c0[3] + c1[3]);

        let parse_kv = |key: &str| -> u64 {
            text.lines()
                .find_map(|l| l.strip_prefix(key))
                .unwrap_or_else(|| panic!("missing '{key}' in /proc/stat"))
                .trim()
                .parse()
                .expect("parse scalar")
        };
        assert!(parse_kv("intr ") >= before_intr + 2);
        assert!(parse_kv("ctxt ") >= before_ctxt + 1);
        assert!(parse_kv("processes ") >= 1);
        assert!(parse_kv("procs_running ") >= 1);
    }

    #[test]
    fn procfs_pid_status_and_stat_report_sleeping_for_armed_nanosleep_and_last_cpu() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let root_user_ns = user_namespace::ROOT_USER_NAMESPACE.clone();
        let pid = {
            let table = PROCESS_TABLE.read();
            (128..384)
                .find(|&p| table.get(p).is_none_or(Option::is_none))
                .expect("free pid slot")
        };
        let proc_arc = Process::try_new_pcb(
            pid,
            1,
            ProcessNameSnapshot::from_parts("nano-sleeper", ""),
            120,
        )
        .expect("create sleeper pcb");
        {
            let mut g = proc_arc.lock();
            g.state = ProcessState::Running;
            g.user_ns = root_user_ns.clone();
            g.user_ns_for_children = root_user_ns.clone();
            g.cpu_time = 250; // 150 ms user + 100 ms sys => utime=15, stime=10 at USER_HZ=100
            g.sys_ticks = 100;
            g.nice = 5;
            g.last_cpu = 2;
            g.sleep_until_tick.store(999_999, Ordering::Release);
        }
        {
            let mut table = PROCESS_TABLE.lock();
            if table.len() <= pid {
                let missing = pid + 1 - table.len();
                table.try_reserve_exact(missing).expect("reserve table");
                while table.len() <= pid {
                    table.push_reserved(None).expect("push none");
                }
            }
            table[pid] = Some(proc_arc.clone());
        }
        struct TableCleanup(usize, Option<usize>);
        impl Drop for TableCleanup {
            fn drop(&mut self) {
                process::set_current_pid(self.1);
                PROCESS_TABLE.lock()[self.0] = None;
            }
        }
        let prev_cur = process::current_pid();
        let _cleanup = TableCleanup(pid, prev_cur);
        process::set_current_pid(Some(pid));

        let proc_fs = ProcFs::try_new().expect("create procfs");
        let root = proc_fs.root_inode();
        let dir = proc_fs
            // lint-fallible: INFALLIBLE-OK(hosted unit test)
            .lookup(&root, &pid.to_string())
            .expect("/proc/<pid>");
        let status_inode = proc_fs.lookup(&dir, "status").expect("status");
        let stat_inode = proc_fs.lookup(&dir, "stat").expect("stat");

        // 1) sleep_until_tick armed while state == Running -> S (sleeping)
        let status_s = read_all(&status_inode);
        assert!(
            status_s.contains("State:\tS (sleeping)\n"),
            "expected S (sleeping), got:\n{status_s}"
        );
        let stat_s = read_all(&stat_inode);
        // lint-fallible: INFALLIBLE-OK(hosted unit test)
        let fields: Vec<&str> = stat_s.trim_end().split(' ').collect();
        assert_eq!(fields.len(), 52);
        assert_eq!(fields[2], "S", "field 3 state while sleep_until_tick armed");
        assert_eq!(fields[13], "15", "field 14 utime (150ms / 10)");
        assert_eq!(fields[14], "10", "field 15 stime (100ms / 10)");
        assert_eq!(fields[18], "5", "field 19 nice");
        assert_eq!(fields[38], "2", "field 39 processor (last_cpu)");

        // With no sibling PCB left, process time still includes reaped
        // workers. The leader's own task line remains unchanged.
        proc_arc
            .lock()
            .thread_group
            .record_exited_member_ticks(31, 22);
        let after = read_all(&stat_inode);
        let mut times = after.split_whitespace().skip(13);
        assert_eq!((times.next(), times.next()), (Some("18"), Some("12")));
        let tasks = proc_fs.lookup(&dir, "task").unwrap();
        let own = proc_fs.lookup(&tasks, &format!("{pid}")).unwrap();
        let own_stat_inode = proc_fs.lookup(&own, "stat").unwrap();
        let timens_inode = proc_fs.lookup(&dir, "timens_offsets").unwrap();
        assert_ne!(
            stat_inode.ino(),
            own_stat_inode.ino(),
            "/proc/<pid>/stat and /proc/<pid>/task/<pid>/stat must have distinct inodes"
        );
        assert_ne!(
            own_stat_inode.ino(),
            timens_inode.ino(),
            "/proc/<pid>/task/<pid>/stat must not collide with /proc/<pid>/timens_offsets"
        );
        let own_stat = read_all(&own_stat_inode);
        let mut times = own_stat.split_whitespace().skip(13);
        assert_eq!((times.next(), times.next()), (Some("15"), Some("10")));

        // 2) sleep_until_ns armed only -> still S (sleeping)
        {
            let g = proc_arc.lock();
            g.sleep_until_tick.store(0, Ordering::Release);
            g.sleep_until_ns.store(5_000_000_000, Ordering::Release);
        }
        assert!(read_all(&status_inode).contains("State:\tS (sleeping)\n"));
        assert_eq!(
            read_all(&stat_inode).trim_end().split(' ').nth(2).unwrap(),
            "S"
        );

        // 3) uninterruptible sleep -> D (disk sleep)
        proc_arc.lock().set_sleep_uninterruptible(true);
        assert!(read_all(&status_inode).contains("State:\tD (disk sleep)\n"));

        // 4) disarmed -> R (running)
        {
            let g = proc_arc.lock();
            g.set_sleep_uninterruptible(false);
            g.sleep_until_ns.store(0, Ordering::Release);
        }
        assert!(read_all(&status_inode).contains("State:\tR (running)\n"));
        assert_eq!(
            read_all(&stat_inode).trim_end().split(' ').nth(2).unwrap(),
            "R"
        );
    }

    #[test]
    fn unmapped_self_can_read_status_and_write_self_id_maps() {
        let _serial = TEST_LOCK.lock();
        let root_user_ns = user_namespace::root_user_namespace();
        let child_user_ns =
            user_namespace::UserNamespace::new_child_with_owner(root_user_ns, Some((1000, 1000)))
                .expect("child user_ns");

        let self_pid = {
            let table = PROCESS_TABLE.read();
            let mut found = None;
            for pid in 256..512 {
                if table.get(pid).is_none_or(Option::is_none) {
                    found = Some(pid);
                    break;
                }
            }
            found.expect("free pid slot")
        };

        let proc_arc = Process::try_new_pcb(
            self_pid,
            1,
            ProcessNameSnapshot::from_parts("unshare-self", ""),
            120,
        )
        .expect("self pcb");
        {
            let mut p = proc_arc.lock();
            p.state = ProcessState::Ready;
            p.user_ns = child_user_ns.clone();
            p.user_ns_for_children = child_user_ns.clone();
            let creds = p.shared_credentials();
            creds.hosted_mutate_credentials(|c| {
                c.uid = 1000;
                c.euid = 1000;
                c.suid = 1000;
                c.fsuid = 1000;
                c.gid = 1000;
                c.egid = 1000;
                c.sgid = 1000;
                c.fsgid = 1000;
            });
        }
        {
            let mut table = PROCESS_TABLE.lock();
            if table.len() <= self_pid {
                let missing = self_pid + 1 - table.len();
                table.try_reserve_exact(missing).expect("reserve table");
                while table.len() <= self_pid {
                    table.push_reserved(None).expect("push slot");
                }
            }
            table[self_pid] = Some(proc_arc.clone());
        }

        let prev_pid = process::current_pid();
        process::set_current_pid(Some(self_pid));

        let fs = ProcFs::try_new().expect("procfs");
        let root = fs.root_inode();
        // lint-fallible: INFALLIBLE-OK(hosted unit test)
        let pid_str = alloc::format!("{}", self_pid);
        let self_dir = fs.lookup(&root, &pid_str).expect("lookup /proc/<self>");

        // 1) /proc/self/status must be readable via `other` bits while self is unmapped.
        let status = fs.lookup(&self_dir, "status").expect("lookup status");
        let status_st = status.stat().expect("stat status");
        assert_eq!(status_st.mode.perm & 0o004, 0o004);
        assert_eq!((status_st.uid, status_st.gid), (65534, 65534));
        let mut buf = [0u8; 256];
        let n = status.read_at(0, &mut buf).expect("read status");
        assert!(n > 0);

        // 2) /proc/self/uid_map, gid_map, setgroups advertise write access to self.
        let uid_map = fs.lookup(&self_dir, "uid_map").expect("lookup uid_map");
        let gid_map = fs.lookup(&self_dir, "gid_map").expect("lookup gid_map");
        let setgroups = fs.lookup(&self_dir, "setgroups").expect("lookup setgroups");
        assert_eq!(uid_map.stat().expect("uid_map stat").mode.perm, 0o666);
        assert_eq!(gid_map.stat().expect("gid_map stat").mode.perm, 0o666);
        assert_eq!(setgroups.stat().expect("setgroups stat").mode.perm, 0o666);

        // 3) CVE-2014-8989: gid_map before setgroups="deny" fails; non-owner uid fails.
        assert_eq!(uid_map.write_at(0, b"0 9999 1\n"), Err(FsError::PermDenied));
        assert_eq!(gid_map.write_at(0, b"0 1000 1\n"), Err(FsError::PermDenied));

        // 4) Single-extent self uid_map + setgroups="deny" + self gid_map succeed.
        assert_eq!(uid_map.write_at(0, b"0 1000 1\n"), Ok(9));
        assert_eq!(uid_map.write_at(0, b"0 1000 1\n"), Err(FsError::Busy));
        assert_eq!(setgroups.write_at(0, b"deny\n"), Ok(5));
        assert_eq!(gid_map.write_at(0, b"0 1000 1\n"), Ok(9));
        assert!(child_user_ns.uid_map_is_set());
        assert!(child_user_ns.gid_map_is_set());

        // 5) ProcFs rejects unlink/rename/symlink/link/mknod with EPERM (NotPermitted)
        // while preserving Linux VFS ENOTDIR/EISDIR/EEXIST precedence.
        let exe = fs.lookup(&self_dir, "exe").expect("lookup exe");
        let fd_dir = fs.lookup(&self_dir, "fd").expect("lookup fd");
        let g = crate::topology::write();
        let m = g.setup(0, 0);
        assert_eq!(
            fs.unlink(&self_dir, "exe", exe.ino(), Some(false), &m),
            Err(FsError::NotPermitted)
        );
        assert_eq!(
            fs.unlink(&self_dir, "exe", exe.ino(), Some(true), &m),
            Err(FsError::NotDir)
        );
        assert_eq!(
            fs.unlink(&self_dir, "fd", fd_dir.ino(), Some(false), &m),
            Err(FsError::IsDir)
        );
        assert_eq!(
            fs.unlink(&self_dir, "fd", fd_dir.ino(), Some(true), &m),
            Err(FsError::NotPermitted)
        );
        assert_eq!(
            fs.create(&self_dir, "exe", FileMode::regular(0o644), &m)
                .err(),
            Some(FsError::Exists)
        );
        assert_eq!(
            fs.create(&self_dir, "new_file", FileMode::regular(0o644), &m)
                .err(),
            Some(FsError::NotPermitted)
        );
        assert_eq!(
            fs.mknod_device(&self_dir, "exe", FileMode::char_device(0o666), 0x0103, &m)
                .err(),
            Some(FsError::Exists)
        );
        assert_eq!(
            fs.mknod_device(
                &self_dir,
                "new_dev",
                FileMode::char_device(0o666),
                0x0103,
                &m
            )
            .err(),
            Some(FsError::NotPermitted)
        );
        assert_eq!(
            fs.rename(
                &self_dir,
                "exe",
                &self_dir,
                "exe2",
                false,
                exe.ino(),
                None,
                &m
            ),
            Err(FsError::NotPermitted)
        );
        assert_eq!(fs.link(&self_dir, "exe", &exe, &m), Err(FsError::Exists));
        assert_eq!(
            fs.link(&self_dir, "exe2", &exe, &m),
            Err(FsError::NotPermitted)
        );
        assert_eq!(
            fs.symlink(&self_dir, "exe", "exe", &m).err(),
            Some(FsError::Exists)
        );
        assert_eq!(
            fs.symlink(&self_dir, "sym", "exe", &m).err(),
            Some(FsError::NotPermitted)
        );

        // Cleanup table slot & restore current_pid.
        process::set_current_pid(prev_pid);
        PROCESS_TABLE.lock()[self_pid] = None;
    }

    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    #[test]
    fn proc_sys_user_namespace_limits_roundtrip_and_bounds() {
        use kernel_core::namespace_accounting::{
            max_namespaces_per_user, set_max_namespaces_per_user, NamespaceKind,
            MAX_SYSCTL_NS_PER_USER,
        };

        let _serial = TEST_LOCK.lock();

        let root_pid = {
            let table = PROCESS_TABLE.read();
            let mut found = None;
            for pid in 256..512 {
                if table.get(pid).is_none_or(Option::is_none) {
                    found = Some(pid);
                    break;
                }
            }
            found.expect("free pid slot")
        };

        let proc_arc = Process::try_new_pcb(
            root_pid,
            1,
            ProcessNameSnapshot::from_parts("sysctl-root", ""),
            120,
        )
        .expect("root pcb");
        {
            let p = proc_arc.lock();
            p.shared_credentials().hosted_mutate_credentials(|c| {
                c.uid = 0;
                c.euid = 0;
                c.cap_effective = 1u64 << kernel_core::process::CAP_SYS_ADMIN;
                c.cap_permitted = 1u64 << kernel_core::process::CAP_SYS_ADMIN;
            });
        }
        {
            let mut table = PROCESS_TABLE.lock();
            if table.len() <= root_pid {
                let missing = root_pid + 1 - table.len();
                table.try_reserve_exact(missing).expect("reserve table");
                while table.len() <= root_pid {
                    table.push_reserved(None).expect("push slot");
                }
            }
            table[root_pid] = Some(proc_arc.clone());
        }

        let prev_pid = process::current_pid();
        process::set_current_pid(None);

        let fs = ProcFs::try_new().expect("procfs");
        let root = fs.root_inode();
        let sys_dir = fs.lookup(&root, "sys").expect("lookup /proc/sys");
        let user_dir = fs.lookup(&sys_dir, "user").expect("lookup /proc/sys/user");

        let mut names = alloc::vec::Vec::new();
        let mut off = 0usize;
        while let Some((next, entry)) = user_dir.readdir(off).expect("readdir /proc/sys/user") {
            names.push(entry.name);
            off = next;
        }
        assert_eq!(names.len(), 8);
        assert!(names.iter().any(|n| n == "max_user_namespaces"));
        assert!(names.iter().any(|n| n == "max_net_namespaces"));

        let max_user = fs
            .lookup(&user_dir, "max_user_namespaces")
            .expect("lookup max_user_namespaces");
        let orig = max_namespaces_per_user(NamespaceKind::User);

        // Unprivileged / missing caller cannot write sysctl.
        assert_eq!(max_user.write_at(0, b"128\n"), Err(FsError::PermDenied));

        // Root in initial user namespace with CAP_SYS_ADMIN can read and tune the limit.
        process::set_current_pid(Some(root_pid));

        let mut buf = [0u8; 32];
        let n = max_user.read_at(0, &mut buf).expect("read default");
        let expected_default = alloc::format!("{}\n", orig);
        assert_eq!(&buf[..n], expected_default.as_bytes());

        assert_eq!(max_user.write_at(0, b"128\n"), Ok(4));
        assert_eq!(max_namespaces_per_user(NamespaceKind::User), 128);
        let n2 = max_user.read_at(0, &mut buf).expect("read updated");
        assert_eq!(&buf[..n2], b"128\n");

        // Reject out-of-range and non-numeric writes without changing value.
        let too_large = alloc::format!("{}\n", MAX_SYSCTL_NS_PER_USER + 1);
        assert_eq!(
            max_user.write_at(0, too_large.as_bytes()),
            Err(FsError::Invalid)
        );
        assert_eq!(
            max_user.write_at(0, b"not-a-number\n"),
            Err(FsError::Invalid)
        );
        assert_eq!(max_namespaces_per_user(NamespaceKind::User), 128);

        // Restore original limit, current_pid, and PROCESS_TABLE slot.
        let _ = set_max_namespaces_per_user(NamespaceKind::User, orig);
        process::set_current_pid(prev_pid);
        PROCESS_TABLE.lock()[root_pid] = None;
    }

    #[test]
    fn procfs_readdir_linear_cookie_scan_and_no_skip_on_removal() {
        let _serial = TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let prev_pid = process::current_pid();
        // Spread 16 live leader processes across a ~4000-slot PROCESS_TABLE
        // (stride 128). An O(N^2) rescan would visit >16 * 3900 = 62,400 slots,
        // whereas our PID-cookie linear scan visits <= 1x table_len slots while
        // staying well within the hosted Process heap budget.
        let base_pid = 2000usize;
        let stride = 128usize;
        let count = 16usize;
        let leader_pids: alloc::vec::Vec<usize> =
            (0..count).map(|i| base_pid + i * stride).collect();
        let last_pid = *leader_pids.last().unwrap();
        let thread_tid_1 = last_pid + 1;
        let thread_tid_2 = last_pid + 2;
        let total_slots = thread_tid_2 + 1;

        let mut installed = alloc::vec::Vec::with_capacity(count + 2);
        {
            let mut table = PROCESS_TABLE.lock();
            if table.len() < total_slots {
                let extra = total_slots - table.len();
                table.try_reserve(extra).unwrap();
                while table.len() < total_slots {
                    let _ = table.try_push(None);
                }
            }
            for &pid in &leader_pids {
                if table[pid].is_none() {
                    let pcb = kernel_core::process::Process::try_new_pcb(
                        pid,
                        1,
                        kernel_core::process::ProcessNameSnapshot::from_parts("p", ""),
                        120,
                    )
                    .expect("alloc pcb");
                    {
                        let mut g = pcb.lock();
                        g.state = ProcessState::Ready;
                        g.tgid = pid;
                    }
                    table[pid] = Some(pcb);
                    installed.push(pid);
                }
            }
            let leader_group = Arc::clone(&table[base_pid].as_ref().unwrap().lock().thread_group);
            for tid in [thread_tid_1, thread_tid_2] {
                if table[tid].is_none() {
                    let pcb = kernel_core::process::Process::try_new_pcb(
                        tid,
                        1,
                        kernel_core::process::ProcessNameSnapshot::from_parts("t", ""),
                        120,
                    )
                    .expect("alloc thread pcb");
                    {
                        let mut g = pcb.lock();
                        g.state = ProcessState::Ready;
                        g.tgid = base_pid;
                        g.thread_group = Arc::clone(&leader_group);
                    }
                    table[tid] = Some(pcb);
                    installed.push(tid);
                }
            }
        }
        process::set_current_pid(Some(base_pid));

        let fs = ProcFs::try_new().expect("procfs");
        let root = fs.root_inode();

        // 1. Full `/proc` listing over all 64 processes across 4000+ slots must visit O(table_len) slots.
        PROC_READDIR_SLOTS_VISITED.store(0, core::sync::atomic::Ordering::Relaxed);
        let mut seen_leaders = 0usize;
        let mut off = 0usize;
        while let Some((next, entry)) = root.readdir(off).expect("proc root readdir") {
            if let Ok(pid) = entry.name.parse::<usize>() {
                if leader_pids.binary_search(&pid).is_ok() {
                    seen_leaders += 1;
                }
            }
            off = next;
        }
        let visited = PROC_READDIR_SLOTS_VISITED.load(core::sync::atomic::Ordering::Relaxed);
        assert_eq!(seen_leaders, count, "all leader PIDs must be listed");
        assert!(
            visited <= total_slots + 64,
            "expected linear /proc scan (<= {} slots), visited {}",
            total_slots + 64,
            visited
        );

        // 2. Removing an already-returned process between two readdir calls must not skip any PID.
        let pid1 = leader_pids[1];
        let pid2 = leader_pids[2];
        let mut off = 0usize;
        let mut resume_off = 0usize;
        let mut removed_pid = None;
        while let Some((next, entry)) = root.readdir(off).expect("readdir step 1") {
            off = next;
            if entry.name.parse::<usize>() == Ok(pid1) {
                removed_pid = Some(pid1);
                resume_off = next;
                break;
            }
        }
        assert_eq!(removed_pid, Some(pid1));
        PROCESS_TABLE.lock()[pid1] = None;
        let mut saw_next_after_removed = false;
        let mut remaining = 0usize;
        let mut off = resume_off;
        while let Some((next, entry)) = root.readdir(off).expect("readdir step 2") {
            if let Ok(pid) = entry.name.parse::<usize>() {
                if pid == pid2 {
                    saw_next_after_removed = true;
                }
                if pid >= pid2 && leader_pids.binary_search(&pid).is_ok() {
                    remaining += 1;
                }
            }
            off = next;
        }
        assert!(
            saw_next_after_removed,
            "PID {} must not be skipped after removing {}",
            pid2, pid1
        );
        assert_eq!(remaining, count - 2);

        // 3. `/proc/<pid>/task` lists leader first, visits O(table_len) slots, and does not skip
        //    remaining threads when an already-returned thread exits.
        let leader_dir = fs
            .lookup(&root, &alloc::format!("{base_pid}"))
            .expect("lookup leader dir");
        let task_dir = fs.lookup(&leader_dir, "task").expect("lookup task dir");
        PROC_READDIR_SLOTS_VISITED.store(0, core::sync::atomic::Ordering::Relaxed);
        let (off1, e0) = task_dir.readdir(0).expect("task 0").expect("leader entry");
        assert_eq!(e0.name, alloc::format!("{base_pid}"));
        let (off2, e1) = task_dir
            .readdir(off1)
            .expect("task 1")
            .expect("thread 1 entry");
        assert_eq!(e1.name, alloc::format!("{thread_tid_1}"));
        // Remove already-returned thread_tid_1 before resuming readdir.
        PROCESS_TABLE.lock()[thread_tid_1] = None;
        let (off3, e2) = task_dir
            .readdir(off2)
            .expect("task 2")
            .expect("thread 2 entry");
        assert_eq!(e2.name, alloc::format!("{thread_tid_2}"));
        assert!(task_dir.readdir(off3).expect("task eof").is_none());
        let task_visited = PROC_READDIR_SLOTS_VISITED.load(core::sync::atomic::Ordering::Relaxed);
        assert!(
            task_visited <= total_slots + 64,
            "expected linear task scan (<= {} slots), visited {}",
            total_slots + 64,
            task_visited
        );

        // 4. `/proc/<pid>/fd` and `/proc/<pid>/fdinfo` resume at next fd >= cookie without skipping.
        let dummy_fs = crate::RamFs::try_new().expect("ramfs");
        let dummy_root = dummy_fs.root_inode();
        {
            let table = PROCESS_TABLE.read();
            let leader = table[base_pid].as_ref().unwrap();
            let proc_g = leader.lock();
            let mut files = proc_g.files.lock();
            for fd in [0i32, 5, 12] {
                let prepared = PreparedFileHandle::try_new()
                    .expect("prep")
                    .bind_filesystem(dummy_fs.clone());
                let desc = Arc::clone(&dummy_root)
                    .open(OpenFlags::new(OpenFlags::O_RDONLY), prepared)
                    .expect("open dummy");
                let _ = files.fd_table.try_insert(fd, desc);
            }
        }
        let fd_dir = fs.lookup(&leader_dir, "fd").expect("lookup fd");
        let fdinfo_dir = fs.lookup(&leader_dir, "fdinfo").expect("lookup fdinfo");
        let (f_next1, f0) = fd_dir.readdir(0).expect("fd 0").expect("entry 0");
        assert_eq!(f0.name, "0");
        // Close fd 0 before resuming; fd 5 and fd 12 must NOT be skipped.
        {
            let table = PROCESS_TABLE.read();
            let leader = table[base_pid].as_ref().unwrap();
            let proc_g = leader.lock();
            let _ = proc_g.files.lock().fd_table.remove(&0);
        }
        let (f_next2, f5) = fd_dir.readdir(f_next1).expect("fd 5").expect("entry 5");
        assert_eq!(f5.name, "5");
        let (f_next3, f12) = fd_dir.readdir(f_next2).expect("fd 12").expect("entry 12");
        assert_eq!(f12.name, "12");
        assert!(fd_dir.readdir(f_next3).expect("fd eof").is_none());

        let (fi_next1, fi5) = fdinfo_dir.readdir(0).expect("fdinfo 5").expect("entry 5");
        assert_eq!(fi5.name, "5");
        let (fi_next2, fi12) = fdinfo_dir
            .readdir(fi_next1)
            .expect("fdinfo 12")
            .expect("entry 12");
        assert_eq!(fi12.name, "12");
        assert!(fdinfo_dir.readdir(fi_next2).expect("fdinfo eof").is_none());

        // Cleanup all installed slots & restore current_pid.
        process::set_current_pid(prev_pid);
        let mut table = PROCESS_TABLE.lock();
        for pid in installed {
            if pid < table.len() {
                table[pid] = None;
            }
        }
    }

    #[test]
    fn proc_sys_ipv4_local_port_range_is_read_only_and_tracks_allocator() {
        use kernel_core::net_namespace::{EPHEMERAL_PORT_END, EPHEMERAL_PORT_START};

        let _serial = TEST_LOCK.lock();
        let fs = ProcFs::try_new().expect("procfs");
        let sys = fs.lookup(&fs.root_inode(), "sys").expect("sys");
        let net = fs.lookup(&sys, "net").expect("sys/net");
        let ipv4 = fs.lookup(&net, "ipv4").expect("sys/net/ipv4");
        for (offset, name, ino, mode) in [
            (0, "ip_forward", 55, 0o644),
            (1, "ip_unprivileged_port_start", 56, 0o444),
            (2, "ip_local_port_range", 96, 0o444),
            (3, "tcp_syncookies", 98, 0o444),
            (4, "ping_group_range", 102, 0o444),
            (5, "tcp_tw_reuse", 103, 0o444),
        ] {
            let (next, entry) = ipv4.readdir(offset).expect("readdir").expect("entry");
            assert_eq!(next, offset + 1);
            assert_eq!(entry.name, name);
            assert_eq!(entry.file_type, FileType::Regular);
            assert_eq!(entry.ino, ino);
            let child = fs.lookup(&ipv4, name).expect("lookup ipv4 entry");
            let stat = child.stat().expect("stat ipv4 entry");
            assert_eq!(child.ino(), ino);
            assert_eq!((stat.dev, stat.ino), (ipv4.fs_id(), ino));
            assert_eq!(stat.mode, FileMode::regular(mode));
        }
        assert!(ipv4.readdir(6).expect("directory EOF").is_none());

        let range = fs.lookup(&ipv4, "ip_local_port_range").expect("port range");
        let text = read_all(&range);
        let (start, end) = text.strip_suffix('\n').unwrap().split_once('\t').unwrap();
        assert_eq!(start.parse::<u16>(), Ok(EPHEMERAL_PORT_START));
        assert_eq!(end.parse::<u16>(), Ok(EPHEMERAL_PORT_END));

        let prepare = || {
            PreparedFileHandle::try_new()
                .expect("prepare")
                .bind_filesystem(fs.clone())
        };
        for flags in [OpenFlags::O_WRONLY, OpenFlags::O_RDWR] {
            assert!(matches!(
                range.clone().open(OpenFlags(flags), prepare()),
                Err(FsError::PermDenied)
            ));
        }
        let fd = range
            .clone()
            .open(OpenFlags(OpenFlags::O_RDONLY), prepare())
            .expect("open");
        let file = fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("file handle");
        let mut buf = [0; 4];
        for chunk in text.as_bytes().chunks(buf.len()) {
            assert_eq!(file.read(&mut buf), Ok(chunk.len()));
            assert_eq!(&buf[..chunk.len()], chunk);
        }
        assert_eq!(file.read(&mut buf), Ok(0));
        assert_eq!(range.read_at(u64::MAX, &mut buf), Ok(0));
    }

    #[test]
    fn proc_sys_ipv4_tcp_syncookies_reports_read_only_pressure_mode() {
        let _serial = TEST_LOCK.lock();
        let fs = ProcFs::try_new().expect("procfs");
        let sys = fs.lookup(&fs.root_inode(), "sys").unwrap();
        let net = fs.lookup(&sys, "net").unwrap();
        let ipv4 = fs.lookup(&net, "ipv4").unwrap();
        let cookies = fs.lookup(&ipv4, "tcp_syncookies").unwrap();
        assert_eq!(read_all(&cookies), "1\n");
        assert_eq!(cookies.read_at(0, &mut []), Ok(0));

        let prepare = || {
            PreparedFileHandle::try_new()
                .unwrap()
                .bind_filesystem(fs.clone())
        };
        for flags in [
            OpenFlags::O_WRONLY,
            OpenFlags::O_RDWR,
            OpenFlags::O_WRONLY | OpenFlags::O_TRUNC,
        ] {
            assert!(matches!(
                cookies.clone().open(OpenFlags(flags), prepare()),
                Err(FsError::PermDenied)
            ));
        }
        let fd = cookies
            .clone()
            .open(OpenFlags(OpenFlags::O_RDONLY), prepare())
            .unwrap();
        let file = fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .unwrap();
        assert_eq!(file.write(b"0\n"), Err(FsError::BadFd));
        let mut byte = [0; 1];
        for expected in b"1\n" {
            assert_eq!(file.read(&mut byte), Ok(1));
            assert_eq!(byte[0], *expected);
        }
        assert_eq!(file.read(&mut byte), Ok(0));
        assert_eq!(cookies.read_at(u64::MAX, &mut byte), Ok(0));
    }

    #[test]
    fn proc_sys_kernel_perf_event_paranoid_has_unique_inode_identity() {
        let fs = ProcFs::try_new().expect("procfs");
        let root = fs.root_inode();
        let sys = fs.lookup(&root, "sys").expect("lookup sys");
        let kernel_dir = fs.lookup(&sys, "kernel").expect("lookup kernel");
        let user_dir = fs.lookup(&sys, "user").expect("lookup user");

        let paranoid_inode = fs
            .lookup(&kernel_dir, "perf_event_paranoid")
            .expect("lookup perf_event_paranoid");
        let userns_inode = fs
            .lookup(&user_dir, "max_user_namespaces")
            .expect("lookup max_user_namespaces");

        let paranoid_stat = paranoid_inode.stat().expect("stat perf_event_paranoid");
        let userns_stat = userns_inode.stat().expect("stat max_user_namespaces");

        assert_eq!(
            paranoid_inode.ino(),
            PROC_SYS_KERNEL_PERF_EVENT_PARANOID_INO
        );
        assert_eq!(paranoid_stat.ino, PROC_SYS_KERNEL_PERF_EVENT_PARANOID_INO);
        assert_ne!(
            (paranoid_stat.dev, paranoid_stat.ino),
            (userns_stat.dev, userns_stat.ino),
            "/proc/sys/kernel/perf_event_paranoid must not collide with /proc/sys/user/max_user_namespaces"
        );

        let mut found_dirent_ino = None;
        let mut off = 0usize;
        while let Some((next, entry)) = kernel_dir.readdir(off).expect("readdir kernel") {
            if entry.name == "perf_event_paranoid" {
                found_dirent_ino = Some(entry.ino);
                break;
            }
            off = next;
        }
        assert_eq!(
            found_dirent_ino,
            Some(PROC_SYS_KERNEL_PERF_EVENT_PARANOID_INO)
        );
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn proc_status_uid_gid_respects_reader_user_ns_and_saved_fs_ids() {
        use user_namespace::{UidGidMapping, UserNamespace};

        let _serial = TEST_LOCK.lock();
        let root_ns = user_namespace::root_user_namespace();
        let child_ns = UserNamespace::new_child_with_owner(root_ns.clone(), Some((1000, 2000)))
            .expect("child user_ns");

        let (child_pid, host_reader_pid) = {
            let table = PROCESS_TABLE.read();
            let mut found = [0usize; 2];
            let mut count = 0usize;
            for pid in 320..512 {
                if table.get(pid).is_none_or(Option::is_none) {
                    found[count] = pid;
                    count += 1;
                    if count == 2 {
                        break;
                    }
                }
            }
            assert_eq!(count, 2, "two free pid slots");
            (found[0], found[1])
        };

        let child_arc = Process::try_new_pcb(
            child_pid,
            1,
            ProcessNameSnapshot::from_parts("status-userns", ""),
            120,
        )
        .expect("child pcb");
        {
            let mut p = child_arc.lock();
            p.state = ProcessState::Ready;
            p.user_ns = child_ns.clone();
            p.user_ns_for_children = child_ns.clone();
            let creds = p.shared_credentials();
            creds.hosted_mutate_credentials(|c| {
                c.uid = 1000;
                c.euid = 1001;
                c.suid = 1002;
                c.fsuid = 1003;
                c.gid = 2000;
                c.egid = 2001;
                c.sgid = 2002;
                c.fsgid = 2003;
            });
            creds
                .hosted_inherit_dac_ids(&root_ns, creds.generation())
                .expect("inherit dac ids from root");
        }
        let host_reader_arc = Process::try_new_pcb(
            host_reader_pid,
            1,
            ProcessNameSnapshot::from_parts("status-host", ""),
            120,
        )
        .expect("host reader pcb");
        {
            let mut p = host_reader_arc.lock();
            p.state = ProcessState::Ready;
            p.user_ns = root_ns.clone();
            p.shared_credentials().hosted_mutate_credentials(|c| {
                c.cap_effective |= 1u64 << process::CAP_SYS_PTRACE;
            });
        }
        {
            let mut table = PROCESS_TABLE.lock();
            let max_pid = child_pid.max(host_reader_pid);
            if table.len() <= max_pid {
                let missing = max_pid + 1 - table.len();
                table.try_reserve_exact(missing).expect("reserve table");
                while table.len() <= max_pid {
                    table.push_reserved(None).expect("push slot");
                }
            }
            table[child_pid] = Some(child_arc.clone());
            table[host_reader_pid] = Some(host_reader_arc.clone());
        }

        let prev_pid = process::current_pid();
        process::set_current_pid(Some(child_pid));

        let fs = ProcFs::try_new().expect("procfs");
        let root = fs.root_inode();
        // lint-fallible: INFALLIBLE-OK(hosted unit test)
        let pid_str = alloc::format!("{}", child_pid);
        let child_dir = fs.lookup(&root, &pid_str).expect("lookup /proc/<child>");
        let status = fs.lookup(&child_dir, "status").expect("lookup status");

        // 1) Before uid_map/gid_map is written, self sees overflow IDs (65534).
        let unmapped = read_all(&status);
        assert!(
            unmapped.contains("\nUid:\t65534\t65534\t65534\t65534\n"),
            "expected unmapped overflow Uid, got:\n{unmapped}"
        );
        assert!(
            unmapped.contains("\nGid:\t65534\t65534\t65534\t65534\n"),
            "expected unmapped overflow Gid, got:\n{unmapped}"
        );

        // 2) Install partial maps: UIDs 1000..1003 -> 0..3 (1003 unmapped),
        //    GIDs 2000..2002 -> 10..12 (2002..2004 unmapped).
        child_ns
            .set_uid_map_from_parent(
                // lint-fallible: INFALLIBLE-OK(hosted unit test)
                alloc::vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 3,
                }],
                &root_ns,
                0,
                true,
                true,
            )
            .expect("uid_map");
        child_ns
            .set_gid_map_from_parent(
                // lint-fallible: INFALLIBLE-OK(hosted unit test)
                alloc::vec![UidGidMapping {
                    ns_id: 10,
                    host_id: 2000,
                    count: 2,
                }],
                &root_ns,
                0,
                true,
                true,
            )
            .expect("gid_map");

        let mapped = read_all(&status);
        assert!(
            mapped.contains("\nUid:\t0\t1\t2\t65534\n"),
            "expected mapped real/eff/saved/fs Uid, got:\n{mapped}"
        );
        assert!(
            mapped.contains("\nGid:\t10\t11\t65534\t65534\n"),
            "expected mapped real/eff/saved/fs Gid, got:\n{mapped}"
        );

        // 3) Reader in the root user namespace sees the full host IDs.
        process::set_current_pid(Some(host_reader_pid));
        let host_view = read_all(&status);
        assert!(
            host_view.contains("\nUid:\t1000\t1001\t1002\t1003\n"),
            "expected host Uid view, got:\n{host_view}"
        );
        assert!(
            host_view.contains("\nGid:\t2000\t2001\t2002\t2003\n"),
            "expected host Gid view, got:\n{host_view}"
        );

        process::set_current_pid(prev_pid);
        let mut table = PROCESS_TABLE.lock();
        table[child_pid] = None;
        table[host_reader_pid] = None;
    }

    #[test]
    fn test_proc_loadavg_translates_pid_into_mount_namespace() {
        let _guard = TEST_LOCK.lock();
        use kernel_core::{PidNamespace, ROOT_PID_NAMESPACE};
        use process::{ProcessNameSnapshot, ProcessState};

        let inner = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone()).expect("child pidns");
        let host_pid = 481usize;
        let child_global_pid = 482usize;

        let host_arc = Process::try_new_pcb(
            host_pid,
            1,
            ProcessNameSnapshot::from_parts("loadavg_host", ""),
            120,
        )
        .expect("host pcb");
        let child_arc = Process::try_new_pcb(
            child_global_pid,
            host_pid,
            ProcessNameSnapshot::from_parts("loadavg_child", ""),
            120,
        )
        .expect("child pcb");

        // Attach host_proc only to root ns, and child_proc to root + inner ns.
        let root_chain =
            kernel_core::assign_pid_chain(ROOT_PID_NAMESPACE.clone(), host_pid).unwrap();
        {
            let mut p = host_arc.lock();
            p.state = ProcessState::Ready;
            p.pid_ns_chain = root_chain;
        }
        let child_chain = kernel_core::assign_pid_chain(inner.clone(), child_global_pid).unwrap();
        let child_local_pid = inner
            .lookup_ns_pid(child_global_pid)
            .expect("child local pid");
        assert!(child_local_pid < child_global_pid);
        {
            let mut p = child_arc.lock();
            p.state = ProcessState::Ready;
            p.pid_ns_chain = child_chain;
        }

        {
            let mut table = PROCESS_TABLE.lock();
            let max_pid = child_global_pid.max(host_pid);
            if table.len() <= max_pid {
                let missing = max_pid + 1 - table.len();
                table.try_reserve_exact(missing).expect("reserve table");
                while table.len() <= max_pid {
                    table.push_reserved(None).expect("push slot");
                }
            }
            table[host_pid] = Some(host_arc.clone());
            table[child_global_pid] = Some(child_arc.clone());
        }

        let prev_pid = process::current_pid();
        let fs = ProcFs::try_new_for_pid_ns(inner.clone()).expect("ns procfs");
        let root = fs.root_inode();
        let loadavg = fs.lookup(&root, "loadavg").expect("lookup loadavg");

        // Inside child PID namespace: reports local PID, never host global PID.
        process::set_current_pid(Some(child_global_pid));
        let inner_text = read_all(&loadavg);
        let last_inner: usize = inner_text
            .split_whitespace()
            .last()
            .expect("last field")
            .parse()
            .expect("numeric pid");
        assert_eq!(last_inner, child_local_pid);
        assert!(last_inner < child_global_pid);

        // From host namespace reading the child procfs mount: caller has no PID
        // in `inner`, so `/proc/loadavg` reports 0 instead of leaking `host_pid`.
        process::set_current_pid(Some(host_pid));
        let host_text = read_all(&loadavg);
        let last_host: usize = host_text
            .split_whitespace()
            .last()
            .expect("last field")
            .parse()
            .expect("numeric pid");
        assert_eq!(last_host, 0);

        process::set_current_pid(prev_pid);
        {
            let mut p = child_arc.lock();
            kernel_core::detach_pid_chain(p.pid_ns_chain.as_slice(), child_global_pid);
            p.pid_ns_chain.clear();
        }
        {
            let mut p = host_arc.lock();
            kernel_core::detach_pid_chain(p.pid_ns_chain.as_slice(), host_pid);
            p.pid_ns_chain.clear();
        }
        let mut table = PROCESS_TABLE.lock();
        table[host_pid] = None;
        table[child_global_pid] = None;
    }

    #[test]
    fn test_proc_maps_and_smaps_stream_linearly_with_cursor() {
        let _guard = TEST_LOCK.lock();
        use process::{ProcessNameSnapshot, ProcessState};

        let pid = 483usize;
        let proc_arc = Process::try_new_pcb(
            pid,
            1,
            ProcessNameSnapshot::from_parts("maps_stream", ""),
            120,
        )
        .expect("maps_stream pcb");

        // Populate 200 distinct VMAs (enough to span multiple 4 KiB reads for both
        // `maps` and `smaps`, while fitting comfortably in hosted 1x Procfs budget).
        let vma_count = 200usize;
        {
            let mut p = proc_arc.lock();
            p.state = ProcessState::Ready;
            let mut mm = p.mm.lock();
            mm.mmap_regions
                .try_reserve(vma_count)
                .expect("reserve mmap_regions");
            for i in 0..vma_count {
                let start = 0x1000_0000usize + i * 0x2000;
                // 4 KiB RW private anonymous VMA (flags = 0x0 -> rw-p).
                let entry = kernel_core::syscall::MmapEntry::from_raw(0x1000);
                mm.mmap_regions
                    .try_insert(start, entry)
                    .expect("insert vma");
            }
            mm.stack_floor_committed = 0x7fff_fff0_0000;
            mm.stack_top = 0x7fff_ffff_0000;
        }
        {
            let mut table = PROCESS_TABLE.lock();
            if table.len() <= pid {
                let missing = pid + 1 - table.len();
                table.try_reserve_exact(missing).expect("reserve table");
                while table.len() <= pid {
                    table.push_reserved(None).expect("push slot");
                }
            }
            table[pid] = Some(proc_arc.clone());
        }

        let prev_pid = process::current_pid();
        process::set_current_pid(Some(pid));

        let fs = ProcFs::try_new().expect("procfs");
        let root = fs.root_inode();
        // lint-fallible: INFALLIBLE-OK(hosted unit test)
        let pid_str = alloc::format!("{}", pid);
        let pid_dir = fs.lookup(&root, &pid_str).expect("lookup /proc/<pid>");

        let read_full = |inode: &Arc<dyn Inode>| -> String {
            // lint-fallible: INFALLIBLE-OK(hosted unit test)
            let mut out = alloc::vec::Vec::new();
            let mut chunk = [0u8; 4096];
            let mut off = 0u64;
            loop {
                let n = inode.read_at(off, &mut chunk).expect("full read");
                if n == 0 {
                    break;
                }
                out.extend_from_slice(&chunk[..n]);
                off += n as u64;
            }
            String::from(core::str::from_utf8(&out).expect("utf8"))
        };

        // 1) Verify `/proc/<pid>/maps` streaming matches full snapshot byte-for-byte
        //    and formats each VMA exactly once across sequential 4 KiB reads.
        let maps_inode = fs.lookup(&pid_dir, "maps").expect("lookup maps");
        let expected_maps = read_full(&maps_inode);
        let maps_fd = maps_inode
            .clone()
            .open(
                OpenFlags(OpenFlags::O_RDONLY),
                PreparedFileHandle::try_new()
                    .expect("prepare")
                    .bind_filesystem(fs.clone()),
            )
            .expect("open maps");
        let maps_fh = maps_fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("file handle");
        let maps_open = maps_fh
            .inode
            .as_any()
            .downcast_ref::<ProcPidMapsOpenInode>()
            .expect("streaming open inode");

        // lint-fallible: INFALLIBLE-OK(hosted unit test)
        let mut streamed_maps = alloc::vec::Vec::new();
        let mut buf = [0u8; 4096];
        let mut off = 0u64;
        loop {
            let n = maps_fh.inode.read_at(off, &mut buf).expect("read maps");
            if n == 0 {
                break;
            }
            streamed_maps.extend_from_slice(&buf[..n]);
            off += n as u64;
        }
        assert_eq!(
            core::str::from_utf8(&streamed_maps).expect("utf8"),
            expected_maps
        );
        assert_eq!(
            maps_open.formatted_vmas_count(),
            vma_count,
            "sequential 4 KiB reads must format each VMA once (linear, not quadratic)"
        );

        // Rewinding to offset 0 restarts cleanly and yields identical content.
        // lint-fallible: INFALLIBLE-OK(hosted unit test)
        let mut rewound = alloc::vec::Vec::new();
        off = 0;
        loop {
            let n = maps_fh.inode.read_at(off, &mut buf).expect("reread maps");
            if n == 0 {
                break;
            }
            rewound.extend_from_slice(&buf[..n]);
            off += n as u64;
        }
        assert_eq!(core::str::from_utf8(&rewound).expect("utf8"), expected_maps);

        // 2) Verify `/proc/<pid>/smaps` streaming matches full snapshot byte-for-byte
        //    and formats each VMA at most once across sequential 4 KiB reads.
        let smaps_inode = fs.lookup(&pid_dir, "smaps").expect("lookup smaps");
        let expected_smaps = read_full(&smaps_inode);
        let smaps_fd = smaps_inode
            .clone()
            .open(
                OpenFlags(OpenFlags::O_RDONLY),
                PreparedFileHandle::try_new()
                    .expect("prepare")
                    .bind_filesystem(fs.clone()),
            )
            .expect("open smaps");
        let smaps_fh = smaps_fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("file handle");
        let smaps_open = smaps_fh
            .inode
            .as_any()
            .downcast_ref::<ProcPidMapsOpenInode>()
            .expect("streaming smaps open inode");

        // lint-fallible: INFALLIBLE-OK(hosted unit test)
        let mut streamed_smaps = alloc::vec::Vec::new();
        off = 0;
        loop {
            let n = smaps_fh.inode.read_at(off, &mut buf).expect("read smaps");
            if n == 0 {
                break;
            }
            streamed_smaps.extend_from_slice(&buf[..n]);
            off += n as u64;
        }
        assert_eq!(
            core::str::from_utf8(&streamed_smaps).expect("utf8"),
            expected_smaps
        );
        assert!(
            smaps_open.formatted_vmas_count() <= vma_count,
            "smaps sequential 4 KiB reads must not re-format VMAs quadratically (got {})",
            smaps_open.formatted_vmas_count()
        );

        process::set_current_pid(prev_pid);
        let mut table = PROCESS_TABLE.lock();
        table[pid] = None;
    }

    #[test]
    fn audit_447_kc_process_8_procfs_setgroups_rejects_deny_in_root_userns() {
        let _guard = TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let proc_fs = ProcFs::try_new().expect("ProcFs::try_new");
        let root = proc_fs.root_inode();
        let pid = 961usize;
        let proc_arc = Process::try_new_pcb(
            pid,
            1,
            kernel_core::process::ProcessNameSnapshot::from_parts("p8-procfs", ""),
            10,
        )
        .expect("PCB");
        {
            let mut p = proc_arc.lock();
            p.user_ns = user_namespace::root_user_namespace();
            p.shared_credentials().hosted_mutate_credentials(|c| {
                c.uid = 1000;
                c.euid = 1000;
            });
        }
        process::insert_process_for_test(pid, proc_arc.clone());
        let prev_pid = process::current_pid();
        process::set_current_pid(Some(pid));

        let pid_dir = proc_fs
            .lookup(&root, &alloc::format!("{pid}"))
            .expect("lookup /proc/<pid>");
        let setgroups = proc_fs.lookup(&pid_dir, "setgroups").expect("setgroups");
        assert_eq!(read_all(&setgroups), "allow\n");
        assert_eq!(
            setgroups.write_at(0, b"deny\n"),
            Err(FsError::PermDenied),
            "kc-process-8: unprivileged write of 'deny' in root userns must return EPERM"
        );
        assert_eq!(read_all(&setgroups), "allow\n");

        // Now move the process into a fresh non-root user namespace (before
        // gid_map is written): "deny" succeeds and becomes sticky.
        let child_ns =
            user_namespace::UserNamespace::new_child(user_namespace::root_user_namespace())
                .expect("child userns");
        proc_arc.lock().user_ns = child_ns.clone();
        assert_eq!(setgroups.write_at(0, b"deny\n"), Ok(5));
        assert_eq!(read_all(&setgroups), "deny\n");
        assert_eq!(setgroups.write_at(0, b"allow\n"), Err(FsError::PermDenied));
        assert!(child_ns.is_setgroups_denied());

        process::set_current_pid(prev_pid);
        process::remove_process_for_test(pid, &proc_arc);
    }

    #[test]
    fn audit_447_procfs_setgroups_rejects_deny_after_gid_map_written() {
        let _guard = TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let proc_fs = ProcFs::try_new().expect("ProcFs::try_new");
        let root = proc_fs.root_inode();
        let pid = 962usize;
        let root_user_ns = user_namespace::root_user_namespace();
        let child_ns =
            user_namespace::UserNamespace::new_child(root_user_ns.clone()).expect("child userns");
        child_ns
            .set_gid_map_from_parent(
                alloc::vec![user_namespace::UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 1,
                }],
                &root_user_ns,
                0,
                true,
                true,
            )
            .expect("write child gid_map");

        let proc_arc = Process::try_new_pcb(
            pid,
            1,
            kernel_core::process::ProcessNameSnapshot::from_parts("p8-postgid", ""),
            10,
        )
        .expect("PCB");
        {
            let mut p = proc_arc.lock();
            p.user_ns = child_ns.clone();
            p.shared_credentials().hosted_mutate_credentials(|c| {
                c.uid = 0;
                c.euid = 0;
                c.cap_effective = u64::MAX;
                c.cap_permitted = u64::MAX;
            });
        }
        process::insert_process_for_test(pid, proc_arc.clone());
        let prev_pid = process::current_pid();
        process::set_current_pid(Some(pid));

        let pid_dir = proc_fs
            .lookup(&root, &alloc::format!("{pid}"))
            .expect("lookup /proc/<pid>");
        let setgroups = proc_fs.lookup(&pid_dir, "setgroups").expect("setgroups");
        assert_eq!(read_all(&setgroups), "allow\n");
        assert_eq!(
            setgroups.write_at(0, b"deny\n"),
            Err(FsError::PermDenied),
            "writing 'deny' to /proc/<pid>/setgroups after gid_map is set must return EPERM"
        );
        assert_eq!(read_all(&setgroups), "allow\n");
        assert!(!child_ns.is_setgroups_denied());

        process::set_current_pid(prev_pid);
        process::remove_process_for_test(pid, &proc_arc);
    }

    #[test]
    fn test_proc_maps_and_smaps_include_brk_heap_in_va_order() {
        let _guard = TEST_LOCK.lock();
        use process::{ProcessNameSnapshot, ProcessState};

        let pid = 484usize;
        let proc_arc = Process::try_new_pcb(
            pid,
            1,
            ProcessNameSnapshot::from_parts("maps_heap", ""),
            120,
        )
        .expect("maps_heap pcb");

        {
            let mut p = proc_arc.lock();
            p.state = ProcessState::Ready;
            let mut mm = p.mm.lock();
            mm.brk_start = 0x0060_0000;
            mm.brk = 0x0060_3000;
            mm.update_madv_flags(0x0060_0000, 0x0060_3000, kernel_core::VMA_MADV_DONTDUMP, 0)
                .expect("set heap madv flags");
            mm.mmap_regions.try_reserve(2).expect("reserve vmas");
            // One VMA below brk and one VMA above brk to verify ascending VA ordering.
            mm.mmap_regions
                .try_insert(
                    0x0040_0000,
                    kernel_core::syscall::MmapEntry::from_raw(0x1000),
                )
                .expect("insert low vma");
            mm.mmap_regions
                .try_insert(
                    0x1000_0000,
                    kernel_core::syscall::MmapEntry::from_raw(0x2000),
                )
                .expect("insert high vma");
            mm.stack_floor_committed = 0x7fff_fff0_0000;
            mm.stack_top = 0x7fff_ffff_0000;
        }
        {
            let mut table = PROCESS_TABLE.lock();
            if table.len() <= pid {
                let missing = pid + 1 - table.len();
                table.try_reserve_exact(missing).expect("reserve table");
                while table.len() <= pid {
                    table.push_reserved(None).expect("push slot");
                }
            }
            table[pid] = Some(proc_arc.clone());
        }

        let prev_pid = process::current_pid();
        process::set_current_pid(Some(pid));

        let fs = ProcFs::try_new().expect("procfs");
        let root = fs.root_inode();
        // lint-fallible: INFALLIBLE-OK(hosted unit test)
        let pid_str = alloc::format!("{}", pid);
        let pid_dir = fs.lookup(&root, &pid_str).expect("lookup /proc/<pid>");

        let read_all = |inode: &Arc<dyn Inode>| -> String {
            // lint-fallible: INFALLIBLE-OK(hosted unit test)
            let mut out = alloc::vec::Vec::new();
            let mut chunk = [0u8; 64];
            let mut off = 0u64;
            loop {
                let n = inode.read_at(off, &mut chunk).expect("read");
                if n == 0 {
                    break;
                }
                out.extend_from_slice(&chunk[..n]);
                off += n as u64;
            }
            String::from(core::str::from_utf8(&out).expect("utf8"))
        };

        let maps_inode = fs.lookup(&pid_dir, "maps").expect("lookup maps");
        let expected_maps = read_all(&maps_inode);
        let heap_line = "0000000000600000-0000000000603000 rw-p 00000000 00:00 0    [heap]\n";
        let low_pos = expected_maps
            .find("0000000000400000-0000000000401000")
            .expect("low vma present");
        let heap_pos = expected_maps.find(heap_line).expect("[heap] present");
        let high_pos = expected_maps
            .find("0000000010000000-0000000010002000")
            .expect("high vma present");
        let stack_pos = expected_maps.find("[stack]").expect("[stack] present");
        assert!(
            low_pos < heap_pos && heap_pos < high_pos && high_pos < stack_pos,
            "maps must emit [heap] in ascending VA order:\n{}",
            expected_maps
        );

        let maps_fd = maps_inode
            .clone()
            .open(
                OpenFlags(OpenFlags::O_RDONLY),
                PreparedFileHandle::try_new()
                    .expect("prepare")
                    .bind_filesystem(fs.clone()),
            )
            .expect("open maps");
        let maps_fh = maps_fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("file handle");
        let streamed_maps = read_all(&maps_fh.inode);
        assert_eq!(streamed_maps, expected_maps);

        let smaps_inode = fs.lookup(&pid_dir, "smaps").expect("lookup smaps");
        let expected_smaps = read_all(&smaps_inode);
        assert!(expected_smaps.contains(heap_line));
        let heap_smaps_idx = expected_smaps.find(heap_line).expect("smaps [heap]");
        let heap_block = &expected_smaps[heap_smaps_idx..];
        let vmflags_line = heap_block
            .lines()
            .find(|line| line.starts_with("VmFlags:"))
            .expect("heap VmFlags line");
        assert!(
            vmflags_line.contains(" dd"),
            "smaps [heap] must report MADV_DONTDUMP flag: {}",
            vmflags_line
        );

        let smaps_fd = smaps_inode
            .clone()
            .open(
                OpenFlags(OpenFlags::O_RDONLY),
                PreparedFileHandle::try_new()
                    .expect("prepare")
                    .bind_filesystem(fs.clone()),
            )
            .expect("open smaps");
        let smaps_fh = smaps_fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("file handle");
        let streamed_smaps = read_all(&smaps_fh.inode);
        assert_eq!(streamed_smaps, expected_smaps);

        // When brk == brk_start (empty heap), [heap] must be omitted.
        {
            let p = proc_arc.lock();
            let mut mm = p.mm.lock();
            mm.brk = mm.brk_start;
        }
        let no_heap_maps = read_all(&maps_inode);
        assert!(
            !no_heap_maps.contains("[heap]"),
            "empty brk heap must not emit [heap]:\n{}",
            no_heap_maps
        );

        process::set_current_pid(prev_pid);
        let mut table = PROCESS_TABLE.lock();
        table[pid] = None;
    }

    #[test]
    fn test_proc_smaps_stack_dontdump_and_trailing_brk_heap() {
        let _guard = TEST_LOCK.lock();
        use process::{ProcessNameSnapshot, ProcessState};

        let pid = 485usize;
        let proc_arc = Process::try_new_pcb(
            pid,
            1,
            ProcessNameSnapshot::from_parts("smaps_stk_heap", ""),
            120,
        )
        .expect("smaps_stk_heap pcb");

        let stack_lo = 0x7fff_fff0_0000usize;
        let stack_hi = 0x7fff_ffff_0000usize;
        {
            let mut p = proc_arc.lock();
            p.state = ProcessState::Ready;
            let mut mm = p.mm.lock();
            mm.brk_start = 0x0060_0000;
            mm.brk = 0x0060_2000;
            mm.mmap_regions.try_reserve(1).expect("reserve low vma");
            // Only a VMA strictly below `heap_lo` (NO VMA above `heap_lo`) so
            // `[heap]` exercises trailing emission after all mmap_regions.
            mm.mmap_regions
                .try_insert(
                    0x0040_0000,
                    kernel_core::syscall::MmapEntry::from_raw(0x1000),
                )
                .expect("insert low vma");
            mm.stack_floor_committed = stack_lo;
            mm.stack_top = stack_hi;
            mm.update_madv_flags(stack_lo, stack_hi, kernel_core::VMA_MADV_DONTDUMP, 0)
                .expect("set stack MADV_DONTDUMP");
        }
        {
            let mut table = PROCESS_TABLE.lock();
            if table.len() <= pid {
                let missing = pid + 1 - table.len();
                table.try_reserve_exact(missing).expect("reserve table");
                while table.len() <= pid {
                    table.push_reserved(None).expect("push slot");
                }
            }
            table[pid] = Some(proc_arc.clone());
        }

        let prev_pid = process::current_pid();
        process::set_current_pid(Some(pid));

        let fs = ProcFs::try_new().expect("procfs");
        let root = fs.root_inode();
        // lint-fallible: INFALLIBLE-OK(hosted unit test)
        let pid_str = alloc::format!("{}", pid);
        let pid_dir = fs.lookup(&root, &pid_str).expect("lookup /proc/<pid>");

        let read_all = |inode: &Arc<dyn Inode>| -> String {
            // lint-fallible: INFALLIBLE-OK(hosted unit test)
            let mut out = alloc::vec::Vec::new();
            let mut chunk = [0u8; 64];
            let mut off = 0u64;
            loop {
                let n = inode.read_at(off, &mut chunk).expect("read");
                if n == 0 {
                    break;
                }
                out.extend_from_slice(&chunk[..n]);
                off += n as u64;
            }
            String::from(core::str::from_utf8(&out).expect("utf8"))
        };
        let read_streamed = |inode: &Arc<dyn Inode>| -> String {
            let fd = inode
                .clone()
                .open(
                    OpenFlags(OpenFlags::O_RDONLY),
                    PreparedFileHandle::try_new()
                        .expect("prepare")
                        .bind_filesystem(fs.clone()),
                )
                .expect("open proc file");
            let fh = fd
                .as_any()
                .downcast_ref::<crate::traits::FileHandle>()
                .expect("file handle");
            read_all(&fh.inode)
        };

        let heap_line = "0000000000600000-0000000000602000 rw-p 00000000 00:00 0    [heap]\n";
        let maps_inode = fs.lookup(&pid_dir, "maps").expect("lookup maps");
        let smaps_inode = fs.lookup(&pid_dir, "smaps").expect("lookup smaps");

        // 1) Low VMA only (no VMA above `heap_lo`): trailing [heap] emitted in
        //    both snapshot & streamed maps/smaps, and [stack] reports `" dd"`.
        let maps_snap = read_all(&maps_inode);
        let maps_stream = read_streamed(&maps_inode);
        assert_eq!(maps_stream, maps_snap);
        let low_pos = maps_snap
            .find("0000000000400000-0000000000401000")
            .expect("low vma present");
        let heap_pos = maps_snap.find(heap_line).expect("trailing [heap] in maps");
        let stack_pos = maps_snap.find("[stack]").expect("[stack] in maps");
        assert!(
            low_pos < heap_pos && heap_pos < stack_pos,
            "trailing [heap] must appear after low VMA and before [stack]:\n{}",
            maps_snap
        );

        let smaps_snap = read_all(&smaps_inode);
        let smaps_stream = read_streamed(&smaps_inode);
        assert_eq!(smaps_stream, smaps_snap);
        for (label, text) in [("snapshot", &smaps_snap), ("streamed", &smaps_stream)] {
            let h_pos = text.find(heap_line).expect("trailing [heap] in smaps");
            let s_pos = text.find("[stack]").expect("[stack] in smaps");
            assert!(
                h_pos < s_pos,
                "{} smaps must emit trailing [heap] before [stack]:\n{}",
                label,
                text
            );
            let stack_block = &text[s_pos..];
            let vmflags_line = stack_block
                .lines()
                .find(|line| line.starts_with("VmFlags:"))
                .expect("stack VmFlags line");
            assert!(
                vmflags_line.contains(" dd"),
                "{} smaps [stack] must report MADV_DONTDUMP flag: {}",
                label,
                vmflags_line
            );
        }

        // 2) Zero VMAs at all: trailing [heap] must still be emitted in both maps and smaps.
        {
            let p = proc_arc.lock();
            p.mm.lock().mmap_regions.clear();
        }
        let zero_vma_maps = read_all(&maps_inode);
        assert_eq!(read_streamed(&maps_inode), zero_vma_maps);
        assert!(
            zero_vma_maps.contains(heap_line) && zero_vma_maps.contains("[stack]"),
            "zero-VMA PCB must emit trailing [heap] and [stack] in maps:\n{}",
            zero_vma_maps
        );
        let zero_vma_smaps = read_all(&smaps_inode);
        assert_eq!(read_streamed(&smaps_inode), zero_vma_smaps);
        assert!(
            zero_vma_smaps.contains(heap_line) && zero_vma_smaps.contains("[stack]"),
            "zero-VMA PCB must emit trailing [heap] and [stack] in smaps:\n{}",
            zero_vma_smaps
        );

        process::set_current_pid(prev_pid);
        let mut table = PROCESS_TABLE.lock();
        table[pid] = None;
    }

    #[test]
    fn issue_470_procfs_sysctls_readonly_open_status_and_pid_entries() {
        let _guard = TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = ProcFs::try_new().expect("procfs");
        let root = fs.root_inode();

        // 1. Remaining /proc/sys and /proc entries.
        let sys = fs.lookup(&root, "sys").expect("sys");
        let kernel = fs.lookup(&sys, "kernel").expect("kernel");
        let ns_last_pid = fs.lookup(&kernel, "ns_last_pid").expect("ns_last_pid");
        assert!(!read_all(&ns_last_pid).trim().is_empty());
        let random = fs.lookup(&kernel, "random").expect("random");
        let entropy = fs.lookup(&random, "entropy_avail").expect("entropy_avail");
        assert_eq!(read_all(&entropy), "256\n");
        let net = fs.lookup(&sys, "net").expect("net");
        let ipv4 = fs.lookup(&net, "ipv4").expect("ipv4");
        let ping_range = fs
            .lookup(&ipv4, "ping_group_range")
            .expect("ping_group_range");
        assert_eq!(read_all(&ping_range), "0\t2147483647\n");
        let tw_reuse = fs.lookup(&ipv4, "tcp_tw_reuse").expect("tcp_tw_reuse");
        assert_eq!(read_all(&tw_reuse), "2\n");
        let sysrq = fs.lookup(&root, "sysrq-trigger").expect("sysrq-trigger");
        assert_eq!(sysrq.stat().expect("stat").mode.perm, 0o200);

        // 2. Read-only procfs files reject writable opens with PermDenied (not ENOSYS).
        let pid_max = fs.lookup(&kernel, "pid_max").expect("pid_max");
        let meminfo = fs.lookup(&root, "meminfo").expect("meminfo");
        for ro in [&pid_max, &meminfo, &tw_reuse] {
            let prepared = PreparedFileHandle::try_new().expect("prepared");
            assert_eq!(
                ro.clone()
                    .open(
                        OpenFlags::new(OpenFlags::O_WRONLY | OpenFlags::O_TRUNC),
                        prepared
                    )
                    .map(|_| ()),
                Err(FsError::PermDenied)
            );
        }

        // 3 & 4. Per-PID 10 files + expanded /proc/<pid>/status & /proc/<pid>/stat.
        let [pid] = process::reserve_test_pids::<1>();
        let proc_arc = Process::try_new_pcb(
            pid,
            pid,
            process::ProcessNameSnapshot::from_parts("p470", ""),
            120,
        )
        .expect("pcb");
        {
            let mut p = proc_arc.lock();
            p.memory_space = 0x1000;
            let mut mm = p.mm.lock();
            mm.elf_charged_bytes = 16 * 1024;
            mm.vm_charged_bytes = 20 * 1024;
            mm.stack_top = 0x7fff_f000;
            mm.stack_floor_committed = 0x7fff_b000;
        }
        process::insert_process_for_test(pid, Arc::clone(&proc_arc));
        let prev_pid = process::current_pid();
        process::set_current_pid(Some(pid));

        let pid_dir = fs.lookup(&root, &alloc::format!("{pid}")).expect("pid dir");
        let status = read_all(&fs.lookup(&pid_dir, "status").expect("status"));
        for field in [
            "VmPeak:",
            "VmSize:",
            "VmLck:",
            "VmPin:",
            "VmHWM:",
            "VmRSS:",
            "RssAnon:",
            "RssFile:",
            "RssShmem:",
            "VmData:",
            "VmStk:",
            "VmExe:",
            "VmLib:",
            "VmPTE:",
            "VmSwap:",
            "SigQ:",
            "Speculation_Store_Bypass:",
            "Mems_allowed:",
            "Mems_allowed_list:",
            "voluntary_ctxt_switches:",
            "nonvoluntary_ctxt_switches:",
        ] {
            assert!(
                status.contains(field),
                "missing {field} in status:\n{status}"
            );
        }

        let stat = read_all(&fs.lookup(&pid_dir, "stat").expect("stat"));
        let fields: alloc::vec::Vec<&str> = stat.trim_end().split(' ').collect();
        assert_eq!(fields.len(), 52);
        assert_eq!(
            fields[23], "9",
            "stat field 24 rss = 36 KiB / 4 KiB = 9 pages"
        );
        assert_eq!(fields[27], "2147479552", "stat field 28 startstack");

        for extra in [
            "syscall",
            "wchan",
            "io",
            "statm",
            "smaps_rollup",
            "stack",
            "sched",
            "autogroup",
            "loginuid",
            "sessionid",
        ] {
            let inode = fs.lookup(&pid_dir, extra).expect(extra);
            let body = read_all(&inode);
            assert!(!body.is_empty(), "/proc/{pid}/{extra} should be non-empty");
        }

        // Verify `stack_floor_committed == 0` never underflows `VmStk` to ~128 TiB.
        {
            let p = proc_arc.lock();
            p.mm.lock().stack_floor_committed = 0;
            let mem = task_memory(&p).expect("task_memory");
            assert_eq!(mem.vm_stk_kb, 0);
        }

        // Verify `/proc/sys/kernel/ns_last_pid` returns the global allocator cursor
        // for `ROOT_PID_NAMESPACE`-pinned mounts (never `0`) and isolates child
        // PID namespaces without leaking global PIDs.
        {
            use kernel_core::pid_namespace::{assign_pid_chain, detach_pid_chain};
            use kernel_core::{PidNamespace, ROOT_PID_NAMESPACE};
            let prev_hint = process::set_next_pid_hint_for_test(pid + 1);
            let root_pinned_fs =
                ProcFs::try_new_for_pid_ns(ROOT_PID_NAMESPACE.clone()).expect("root procfs");
            let root_sys = root_pinned_fs
                .lookup(&root_pinned_fs.root_inode(), "sys")
                .expect("root sys");
            let root_kernel = root_pinned_fs
                .lookup(&root_sys, "kernel")
                .expect("root kernel");
            let root_last_pid = read_all(
                &root_pinned_fs
                    .lookup(&root_kernel, "ns_last_pid")
                    .expect("root ns_last_pid"),
            );
            let child_ns = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone()).expect("child ns");
            let chain = assign_pid_chain(child_ns.clone(), pid).expect("child pid chain");
            let child_fs = ProcFs::try_new_for_pid_ns(child_ns).expect("child procfs");
            let child_sys = child_fs
                .lookup(&child_fs.root_inode(), "sys")
                .expect("child sys");
            let child_kernel = child_fs.lookup(&child_sys, "kernel").expect("child kernel");
            let child_last_pid = read_all(
                &child_fs
                    .lookup(&child_kernel, "ns_last_pid")
                    .expect("child ns_last_pid"),
            );
            detach_pid_chain(&chain, pid);
            process::set_next_pid_hint_for_test(prev_hint);
            assert_eq!(root_last_pid, alloc::format!("{pid}\n"));
            assert_eq!(child_last_pid, "1\n");
        }

        process::set_current_pid(prev_pid);
        process::remove_process_for_test(pid, &proc_arc);
    }

    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    #[test]
    fn issue_470_sysrq_trigger_and_readonly_limits_autogroup_open_gates() {
        let _guard = TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let [pid] = process::reserve_test_pids::<1>();
        let proc_arc = Process::try_new_pcb(
            pid,
            pid,
            process::ProcessNameSnapshot::from_parts("p470_gates", ""),
            120,
        )
        .expect("pcb");
        process::insert_process_for_test(pid, Arc::clone(&proc_arc));
        struct Cleanup(usize, Option<usize>, kernel_core::ProcessArc);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                process::set_current_pid(self.1);
                process::remove_process_for_test(self.0, &self.2);
            }
        }
        let _cleanup = Cleanup(pid, process::current_pid(), Arc::clone(&proc_arc));
        process::set_current_pid(Some(pid));

        let fs = ProcFs::try_new().expect("procfs");
        let root = fs.root_inode();
        let sysrq = fs.lookup(&root, "sysrq-trigger").expect("sysrq-trigger");

        // 1. With CAP_SYS_ADMIN: O_RDONLY and O_RDWR fail PermDenied, O_WRONLY
        //    succeeds, read_at fails Io, and write_at(0, b"h") returns Ok(1).
        proc_arc
            .lock()
            .shared_credentials()
            .hosted_mutate_credentials(|c| {
                c.uid = 0;
                c.euid = 0;
                c.suid = 0;
                c.fsuid = 0;
                c.cap_effective = 1u64 << process::CAP_SYS_ADMIN;
                c.cap_permitted = c.cap_effective;
            });
        for bad_flags in [OpenFlags::O_RDONLY, OpenFlags::O_RDWR] {
            let prepared = PreparedFileHandle::try_new().expect("prepared");
            assert_eq!(
                sysrq
                    .clone()
                    .open(OpenFlags::new(bad_flags), prepared)
                    .map(|_| ()),
                Err(FsError::PermDenied),
                "sysrq-trigger must reject flags={bad_flags:#x} with PermDenied"
            );
        }
        let prepared = PreparedFileHandle::try_new()
            .expect("prepared")
            .bind_filesystem(fs.clone());
        assert!(
            sysrq
                .clone()
                .open(OpenFlags::new(OpenFlags::O_WRONLY), prepared)
                .is_ok(),
            "sysrq-trigger O_WRONLY must succeed with CAP_SYS_ADMIN"
        );
        let mut rbuf = [0u8; 8];
        assert_eq!(sysrq.read_at(0, &mut rbuf), Err(FsError::Io));
        assert_eq!(sysrq.write_at(0, b"h"), Ok(1));

        // 2. Unprivileged caller (no CAP_SYS_ADMIN): O_WRONLY and write_at fail PermDenied.
        proc_arc
            .lock()
            .shared_credentials()
            .hosted_mutate_credentials(|c| {
                c.uid = 1000;
                c.euid = 1000;
                c.suid = 1000;
                c.fsuid = 1000;
                c.cap_effective = 0;
                c.cap_permitted = 0;
            });
        let prepared = PreparedFileHandle::try_new().expect("prepared");
        assert_eq!(
            sysrq
                .clone()
                .open(OpenFlags::new(OpenFlags::O_WRONLY), prepared)
                .map(|_| ()),
            Err(FsError::PermDenied)
        );
        assert_eq!(sysrq.write_at(0, b"h"), Err(FsError::PermDenied));

        // 3. ProcPidLimitsInode::open (/proc/<pid>/limits) and ProcPidExtraInode::open
        //    (/proc/<pid>/autogroup) reject O_WRONLY and O_RDWR with PermDenied while
        //    allowing O_RDONLY.
        let pid_dir = fs.lookup(&root, &alloc::format!("{pid}")).expect("pid dir");
        let limits = fs.lookup(&pid_dir, "limits").expect("limits");
        let autogroup = fs.lookup(&pid_dir, "autogroup").expect("autogroup");
        for inode in [&limits, &autogroup] {
            for writable in [OpenFlags::O_WRONLY, OpenFlags::O_RDWR] {
                let prepared = PreparedFileHandle::try_new().expect("prepared");
                assert_eq!(
                    inode
                        .clone()
                        .open(OpenFlags::new(writable), prepared)
                        .map(|_| ()),
                    Err(FsError::PermDenied)
                );
            }
            let prepared = PreparedFileHandle::try_new()
                .expect("prepared")
                .bind_filesystem(fs.clone());
            assert!(inode
                .clone()
                .open(OpenFlags::new(OpenFlags::O_RDONLY), prepared)
                .is_ok());
        }
    }

    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    #[test]
    fn issue_470_per_pid_extra_entries_exact_format_and_task_tid_mirror() {
        let _guard = TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let [pid] = process::reserve_test_pids::<1>();
        let proc_arc = Process::try_new_pcb(
            pid,
            pid,
            process::ProcessNameSnapshot::from_parts("p470_extra", ""),
            120,
        )
        .expect("pcb");
        {
            let mut p = proc_arc.lock();
            p.state = ProcessState::Ready;
            p.nice = 5;
            p.memory_space = 0x1000;
            let mut mm = p.mm.lock();
            mm.elf_segments =
                Some(Arc::try_new(alloc::vec![(0x0040_0000, 0x0040_4000)]).expect("segs"));
            mm.elf_charged_bytes = 16 * 1024;
            mm.brk_start = 0x0060_0000;
            mm.brk = 0x0060_2000;
            mm.vm_charged_bytes = 24 * 1024;
            mm.stack_top = 0x0000_7fff_f000;
            mm.stack_floor_committed = 0x0000_7fff_c000;
        }
        process::insert_process_for_test(pid, Arc::clone(&proc_arc));
        struct Cleanup(usize, Option<usize>, kernel_core::ProcessArc);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                process::set_current_pid(self.1);
                process::remove_process_for_test(self.0, &self.2);
            }
        }
        let _cleanup = Cleanup(pid, process::current_pid(), Arc::clone(&proc_arc));
        process::set_current_pid(Some(pid));

        let fs = ProcFs::try_new().expect("procfs");
        let root = fs.root_inode();
        let pid_str = alloc::format!("{pid}");
        let pid_dir = fs.lookup(&root, &pid_str).expect("pid dir");
        let task_dir = fs.lookup(&pid_dir, "task").expect("task dir");
        let tid_dir = fs.lookup(&task_dir, &pid_str).expect("task/<tid> dir");

        let mem = task_memory(&proc_arc.lock()).expect("task_memory");
        let expected_statm = alloc::format!(
            "{} {} {} {} 0 {} 0\n",
            mem.vsize_bytes / 4096,
            mem.vm_rss_kb / 4,
            mem.rss_file_kb.saturating_add(mem.rss_shmem_kb) / 4,
            mem.vm_exe_kb / 4,
            mem.vm_data_kb.saturating_add(mem.vm_stk_kb) / 4,
        );
        let expected_io = "rchar: 0\nwchar: 0\nsyscr: 0\nsyscw: 0\nread_bytes: 0\nwrite_bytes: 0\ncancelled_write_bytes: 0\n";

        // Verify all 10 entries under both `/proc/<pid>/` and `/proc/<pid>/task/<tid>/`.
        for (scope, dir) in [("pid", &pid_dir), ("task/<tid>", &tid_dir)] {
            // 1. syscall on Ready -> "running\n"; on Blocked -> "0 0x0 ..."
            proc_arc.lock().state = ProcessState::Ready;
            let syscall_inode = fs.lookup(dir, "syscall").expect("syscall");
            assert_eq!(
                read_all(&syscall_inode),
                "running\n",
                "{scope}/syscall Ready"
            );
            proc_arc.lock().state = ProcessState::Blocked;
            assert_eq!(
                read_all(&syscall_inode),
                "0 0x0 0x0 0x0 0x0 0x0 0x0 0x0 0x0\n",
                "{scope}/syscall Blocked"
            );
            proc_arc.lock().state = ProcessState::Ready;

            // 2. wchan
            assert_eq!(
                read_all(&fs.lookup(dir, "wchan").expect("wchan")),
                "0",
                "{scope}/wchan"
            );

            // 3. io
            assert_eq!(
                read_all(&fs.lookup(dir, "io").expect("io")),
                expected_io,
                "{scope}/io"
            );

            // 4. statm (7 columns matching task_memory)
            let statm = read_all(&fs.lookup(dir, "statm").expect("statm"));
            assert_eq!(statm, expected_statm, "{scope}/statm");
            assert_eq!(statm.split_whitespace().count(), 7);

            // 5. smaps_rollup ([rollup] + Rss:/Pss:)
            let rollup = read_all(&fs.lookup(dir, "smaps_rollup").expect("smaps_rollup"));
            assert!(
                rollup.contains("[rollup]\n"),
                "{scope}/smaps_rollup missing [rollup]:\n{rollup}"
            );
            assert!(
                rollup.contains(&alloc::format!("Rss:{:20} kB\n", mem.vm_rss_kb)),
                "{scope}/smaps_rollup Rss mismatch:\n{rollup}"
            );
            assert!(
                rollup.contains(&alloc::format!("Pss:{:20} kB\n", mem.vm_rss_kb)),
                "{scope}/smaps_rollup Pss mismatch:\n{rollup}"
            );

            // 6. stack
            assert_eq!(
                read_all(&fs.lookup(dir, "stack").expect("stack")),
                "[<0>] 0x0\n",
                "{scope}/stack"
            );

            // 7. sched
            let sched = read_all(&fs.lookup(dir, "sched").expect("sched"));
            assert!(
                sched.starts_with(&alloc::format!("p470_extra ({pid}, #threads: 1)\n")),
                "{scope}/sched header mismatch:\n{sched}"
            );
            assert!(sched.contains("se.sum_exec_runtime"));
            assert!(sched.contains("nr_switches"));

            // 8. autogroup
            assert_eq!(
                read_all(&fs.lookup(dir, "autogroup").expect("autogroup")),
                "/autogroup-0 nice 5\n",
                "{scope}/autogroup"
            );

            // 9. loginuid
            assert_eq!(
                read_all(&fs.lookup(dir, "loginuid").expect("loginuid")),
                "4294967295",
                "{scope}/loginuid"
            );

            // 10. sessionid
            assert_eq!(
                read_all(&fs.lookup(dir, "sessionid").expect("sessionid")),
                "4294967295",
                "{scope}/sessionid"
            );
        }
    }

    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    #[test]
    fn issue_470_task_memory_status_and_stat_exact_numeric_fields() {
        let _guard = TEST_LOCK.lock();
        mm::publish_heap_budgets();

        use kernel_core::syscall::{
            MmapEntry, MMAP_REGION_FLAG_PROT_EXEC, MMAP_REGION_FLAG_PROT_READ,
            MMAP_REGION_FLAG_PROT_WRITE,
        };
        const FLAG_SHARED: usize = 1 << 7;
        const FLAG_FILE: usize = 1 << 11;

        let [pid] = process::reserve_test_pids::<1>();
        let proc_arc = Process::try_new_pcb(
            pid,
            pid,
            process::ProcessNameSnapshot::from_parts("p470_mem", ""),
            120,
        )
        .expect("pcb");

        let startcode_addr = 0x0040_0000usize;
        let endcode_addr = 0x0040_4000usize; // 16 KiB executable text
        let startstack_addr = 0x0000_7fff_f000u64;
        let rsslim_val = 123_456_789u64;
        let sigq_limit = {
            let mut p = proc_arc.lock();
            p.state = ProcessState::Ready;
            p.memory_space = 0x1000;
            let mut rss_lim = p.effective_rlimit(kernel_core::process::RLIMIT_RSS);
            rss_lim.rlim_cur = rsslim_val;
            p.set_rlimit(kernel_core::process::RLIMIT_RSS, rss_lim);
            p.pending_signals.set(kernel_core::signal::Signal::SIGUSR1);

            let file_exec = MmapEntry::from_len_flags(
                24 * 1024,
                FLAG_FILE | MMAP_REGION_FLAG_PROT_READ | MMAP_REGION_FLAG_PROT_EXEC,
            );
            assert!(file_exec.is_file() && file_exec.prot_exec() && !file_exec.is_prot_none());

            let shmem_vma = MmapEntry::from_len_flags(
                12 * 1024,
                FLAG_SHARED | MMAP_REGION_FLAG_PROT_READ | MMAP_REGION_FLAG_PROT_WRITE,
            );
            assert!(shmem_vma.is_shared() && !shmem_vma.is_file() && !shmem_vma.is_prot_none());

            let anon_vma = MmapEntry::from_len_flags(
                32 * 1024,
                MMAP_REGION_FLAG_PROT_READ | MMAP_REGION_FLAG_PROT_WRITE,
            );
            assert!(!anon_vma.is_file() && !anon_vma.is_shared() && !anon_vma.is_prot_none());

            let prot_none_vma = MmapEntry::prot_none(64 * 1024);
            assert!(prot_none_vma.is_prot_none());

            {
                let mut mm = p.mm.lock();
                mm.elf_segments =
                    Some(Arc::try_new(alloc::vec![(startcode_addr, endcode_addr)]).expect("segs"));
                mm.elf_charged_bytes = 16 * 1024;
                mm.brk_start = 0x0060_0000;
                mm.brk = 0x0060_3000; // 12 KiB brk
                mm.stack_top = 0x0000_7fff_f000;
                mm.stack_floor_committed = 0x0000_7fff_a000; // 20 KiB stack
                mm.mmap_regions
                    .try_insert(0x1000_0000, file_exec)
                    .expect("file_exec");
                mm.mmap_regions
                    .try_insert(0x2000_0000, shmem_vma)
                    .expect("shmem_vma");
                mm.mmap_regions
                    .try_insert(0x3000_0000, anon_vma)
                    .expect("anon_vma");
                mm.mmap_regions
                    .try_insert(0x4000_0000, prot_none_vma)
                    .expect("prot_none_vma");
                mm.vm_charged_bytes = 100 * 1024; // total VmRSS = 16 + 100 = 116 KiB
                mm.locked_vm_bytes = 8 * 1024; // VmLck = 8 KiB
                mm.hiwater_rss_kb = 200; // VmHWM = max(200, 116) = 200 KiB
            }
            p.effective_rlimit(kernel_core::process::RLIMIT_SIGPENDING)
                .rlim_cur
        };

        // 1. Direct task_memory() exact numeric assertions.
        {
            let p = proc_arc.lock();
            let mem = task_memory(&p).expect("task_memory");
            assert_eq!(mem.vm_lck_kb, 8);
            assert_eq!(mem.vm_hwm_kb, 200);
            assert_eq!(mem.vm_rss_kb, 116);
            assert_eq!(mem.rss_file_kb, 40); // 16 KiB ELF + 24 KiB file-exec VMA
            assert_eq!(mem.rss_shmem_kb, 12); // 12 KiB shared anon VMA
            assert_eq!(mem.rss_anon_kb, 64); // 116 - 40 - 12
            assert_eq!(mem.vm_data_kb, 44); // 12 KiB brk + 32 KiB private anon VMA (PROT_NONE skipped)
            assert_eq!(mem.vm_stk_kb, 20);
            assert_eq!(mem.vm_exe_kb, 16);
            assert_eq!(mem.vm_lib_kb, 24);
            assert_eq!(mem.startcode, startcode_addr as u64);
            assert_eq!(mem.endcode, endcode_addr as u64);
            assert_eq!(mem.startstack, startstack_addr);
        }

        process::insert_process_for_test(pid, Arc::clone(&proc_arc));
        struct Cleanup(usize, Option<usize>, kernel_core::ProcessArc);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                process::set_current_pid(self.1);
                process::remove_process_for_test(self.0, &self.2);
            }
        }
        let _cleanup = Cleanup(pid, process::current_pid(), Arc::clone(&proc_arc));
        process::set_current_pid(Some(pid));

        let fs = ProcFs::try_new().expect("procfs");
        let root = fs.root_inode();
        let pid_dir = fs.lookup(&root, &alloc::format!("{pid}")).expect("pid dir");

        // 2. /proc/<pid>/status exact formatted lines.
        let status = read_all(&fs.lookup(&pid_dir, "status").expect("status"));
        for expected_line in [
            "VmLck:\t       8 kB\n",
            "VmHWM:\t     200 kB\n",
            "VmRSS:\t     116 kB\n",
            "RssAnon:\t      64 kB\n",
            "RssFile:\t      40 kB\n",
            "RssShmem:\t      12 kB\n",
            "VmData:\t      44 kB\n",
            "VmStk:\t      20 kB\n",
            "VmExe:\t      16 kB\n",
            "VmLib:\t      24 kB\n",
        ] {
            assert!(
                status.contains(expected_line),
                "status missing exact line {expected_line:?}:\n{status}"
            );
        }
        let expected_sigq = alloc::format!("SigQ:\t1/{sigq_limit}\n");
        assert!(
            status.contains(&expected_sigq),
            "status missing {expected_sigq:?}:\n{status}"
        );

        // 3. /proc/<pid>/stat fields 24..=28 (0-indexed 23..=27: rss, rsslim, startcode, endcode, startstack).
        let stat = read_all(&fs.lookup(&pid_dir, "stat").expect("stat"));
        // lint-fallible: INFALLIBLE-OK(hosted unit test)
        let fields: alloc::vec::Vec<&str> = stat.trim_end().split(' ').collect();
        assert_eq!(fields.len(), 52);
        assert_eq!(fields[23], "29", "stat field 24 rss = 116 KiB / 4 KiB = 29");
        assert_eq!(
            fields[24],
            alloc::format!("{rsslim_val}"),
            "stat field 25 rsslim"
        );
        assert_eq!(
            fields[25],
            alloc::format!("{startcode_addr}"),
            "stat field 26 startcode"
        );
        assert_eq!(
            fields[26],
            alloc::format!("{endcode_addr}"),
            "stat field 27 endcode"
        );
        assert_eq!(
            fields[27],
            alloc::format!("{startstack_addr}"),
            "stat field 28 startstack"
        );
    }

    #[test]
    fn test_proc_smaps_reports_gd_vmflag_for_growsdown_vma() {
        let _guard = TEST_LOCK.lock();
        mm::publish_heap_budgets();
        use process::{ProcessNameSnapshot, ProcessState};

        let pid = 489usize;
        let proc_arc =
            Process::try_new_pcb(pid, 1, ProcessNameSnapshot::from_parts("smaps_gd", ""), 120)
                .expect("smaps_gd pcb");

        let gd_base = 0x2000_0000usize;
        let plain_base = 0x2001_0000usize;
        {
            let mut p = proc_arc.lock();
            p.state = ProcessState::Ready;
            let mut mm = p.mm.lock();
            let entry = kernel_core::syscall::MmapEntry::from_raw(0x1000);
            mm.mmap_regions
                .try_insert(gd_base, entry)
                .expect("insert growsdown vma");
            mm.mmap_regions
                .try_insert(plain_base, entry)
                .expect("insert plain vma");
            mm.update_madv_flags(
                gd_base,
                gd_base + 0x1000,
                kernel_core::VMA_FLAG_GROWSDOWN,
                0,
            )
            .expect("tag VMA_FLAG_GROWSDOWN");
        }

        {
            let mut table = PROCESS_TABLE.lock();
            if table.len() <= pid {
                let missing = pid + 1 - table.len();
                table.try_reserve_exact(missing).expect("reserve table");
                while table.len() <= pid {
                    table.push_reserved(None).expect("push slot");
                }
            }
            table[pid] = Some(proc_arc.clone());
        }
        struct Cleanup(usize, Option<usize>);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                process::set_current_pid(self.1);
                let mut table = PROCESS_TABLE.lock();
                if let Some(slot) = table.get_mut(self.0) {
                    *slot = None;
                }
            }
        }
        let _cleanup = Cleanup(pid, process::current_pid());
        process::set_current_pid(Some(pid));

        let fs = ProcFs::try_new().expect("procfs");
        let root = fs.root_inode();
        // lint-fallible: INFALLIBLE-OK(hosted unit test)
        let pid_str = alloc::format!("{}", pid);
        let pid_dir = fs.lookup(&root, &pid_str).expect("lookup /proc/<pid>");
        let smaps_inode = fs.lookup(&pid_dir, "smaps").expect("lookup smaps");

        // lint-fallible: INFALLIBLE-OK(hosted unit test)
        let mut raw = alloc::vec::Vec::new();
        let mut chunk = [0u8; 4096];
        let mut off = 0u64;
        loop {
            let n = smaps_inode.read_at(off, &mut chunk).expect("read smaps");
            if n == 0 {
                break;
            }
            // lint-fallible: INFALLIBLE-OK(hosted unit test)
            raw.extend_from_slice(&chunk[..n]);
            off += n as u64;
        }
        let smaps = core::str::from_utf8(&raw).expect("smaps utf8");

        let find_vmflags = |start_hex: &str| -> Option<&str> {
            let mut in_vma = false;
            for line in smaps.lines() {
                if line.starts_with(start_hex) {
                    in_vma = true;
                } else if in_vma && line.starts_with("VmFlags:") {
                    return Some(line);
                } else if in_vma && !line.contains(':') {
                    break;
                }
            }
            None
        };

        let gd_flags =
            find_vmflags("0000000020000000-0000000020001000").expect("growsdown VMA VmFlags line");
        assert!(
            gd_flags.contains(" gd"),
            "growsdown VMA VmFlags must include ' gd', got: {gd_flags}"
        );
        let plain_flags =
            find_vmflags("0000000020010000-0000000020011000").expect("plain VMA VmFlags line");
        assert!(
            !plain_flags.contains(" gd"),
            "non-growsdown VMA VmFlags must not include ' gd', got: {plain_flags}"
        );
    }
}
