//! One stable authorization and filesystem snapshot for a pathname operation.
use alloc::sync::Arc;
use kernel_core::fs_context::FsContextState;
use kernel_core::process::{CredentialAuthorization, ProcessArc};
use kernel_core::{current_pid, get_process, MountNamespace, UserNamespace};
use mm::{AdmittedVec, HeapClass};

use crate::types::{FileMode, FsError, Stat};

const MAX_ACTIVE_OP_CREDS: usize = 128;

#[derive(Clone, Copy)]
struct ActiveOpCredEntry {
    pid: kernel_core::ProcessId,
    fsuid: u32,
    fsgid: u32,
}

struct ActiveOpCredsTable {
    entries: [ActiveOpCredEntry; MAX_ACTIVE_OP_CREDS],
    len: usize,
}

impl ActiveOpCredsTable {
    const fn new() -> Self {
        Self {
            entries: [ActiveOpCredEntry {
                pid: 0,
                fsuid: 0,
                fsgid: 0,
            }; MAX_ACTIVE_OP_CREDS],
            len: 0,
        }
    }

    fn insert_entry(&mut self, pid: kernel_core::ProcessId, fsuid: u32, fsgid: u32) -> bool {
        if self.len >= MAX_ACTIVE_OP_CREDS {
            return false;
        }
        self.entries[self.len] = ActiveOpCredEntry { pid, fsuid, fsgid };
        self.len += 1;
        true
    }

    fn pop_matching(&mut self, pid: kernel_core::ProcessId, fsuid: u32, fsgid: u32) {
        for idx in (0..self.len).rev() {
            let e = self.entries[idx];
            if e.pid == pid && e.fsuid == fsuid && e.fsgid == fsgid {
                self.len -= 1;
                if idx < self.len {
                    self.entries.copy_within(idx + 1..=self.len, idx);
                }
                return;
            }
        }
    }

    fn lookup(&self, pid: kernel_core::ProcessId) -> Option<(u32, u32)> {
        for idx in (0..self.len).rev() {
            let e = self.entries[idx];
            if e.pid == pid {
                return Some((e.fsuid, e.fsgid));
            }
        }
        None
    }
}

static ACTIVE_OP_CREDS: spin::Mutex<ActiveOpCredsTable> =
    spin::Mutex::new(ActiveOpCredsTable::new());

/// Look up the host-mapped `(fsuid, fsgid)` from the innermost active
/// `OperationContext` for `pid`, avoiding re-entering credential reader locks
/// during VFS callbacks (e.g. VirtIO-FS / FUSE).
pub(crate) fn active_operation_creds(pid: kernel_core::ProcessId) -> Option<(u32, u32)> {
    if pid == 0 {
        return None;
    }
    ACTIVE_OP_CREDS.lock().lookup(pid)
}

pub(crate) struct ActiveOpCredsGuard {
    pid: kernel_core::ProcessId,
    fsuid: u32,
    fsgid: u32,
    registered: bool,
}

impl ActiveOpCredsGuard {
    fn register(pid: kernel_core::ProcessId, fsuid: u32, fsgid: u32) -> Self {
        let registered = if pid != 0 {
            ACTIVE_OP_CREDS.lock().insert_entry(pid, fsuid, fsgid)
        } else {
            false
        };
        Self {
            pid,
            fsuid,
            fsgid,
            registered,
        }
    }

    fn none() -> Self {
        Self {
            pid: 0,
            fsuid: 0,
            fsgid: 0,
            registered: false,
        }
    }
}

impl Drop for ActiveOpCredsGuard {
    fn drop(&mut self) {
        if self.registered {
            ACTIVE_OP_CREDS
                .lock()
                .pop_matching(self.pid, self.fsuid, self.fsgid);
        }
    }
}

pub(crate) struct OperationContext {
    pub process: Option<ProcessArc>,
    /// PID captured alongside an omitted `process` snapshot (`AT_FDCWD` opens)
    /// so `revalidate()` can resolve the process on the rare `snapshot_seq`
    /// mismatch path without cloning `ProcessArc` on the hot path.
    snapshot_pid: Option<kernel_core::ProcessId>,
    pub authorization: Option<CredentialAuthorization>,
    /// `None` denotes `ROOT_MNT_NAMESPACE` (avoids global `Arc` refcount bounce).
    namespace: Option<Arc<MountNamespace>>,
    /// `None` denotes `ROOT_USER_NAMESPACE` (avoids global `Arc` refcount bounce).
    user_namespace: Option<Arc<UserNamespace>>,
    /// Immutable Landlock enforcement stack captured alongside credentials.
    pub landlock_domain: Option<Arc<kernel_core::syscall::LandlockDomain>>,
    pub fs: FsContextState,
    pub umask: u16,
    pub uid: u32,
    pub gid: u32,
    /// Filesystem UID/GID (`fsuid`/`fsgid`) mapped from `authorization` for
    /// filesystem ownership defaults (e.g., `tmpfs`/`ramfs` root inode).
    pub fsuid: u32,
    pub fsgid: u32,
    /// Effective `CAP_SYS_ADMIN` sampled from `authorization` so mount/umount
    /// authority is tied to the exact credential snapshot verified by `revalidate()`.
    pub has_cap_sys_admin: bool,
    pub groups: AdmittedVec<u32>,
    pub subject: lsm::ProcessCtx,
    /// `kernel_core::process::fs_ctx_mutation_seq()` snapshot captured under
    /// `Process.lock()` so `revalidate()` proves invariance in one L1 load
    /// when no filesystem/namespace/credential mutation occurred.
    snapshot_seq: u64,
    /// True when `fs.cwd` was intentionally omitted for an absolute-path open
    /// after verifying `cwd.is_some()` under the snapshot lock.
    cwd_omitted: bool,
    /// RAII registration of `(pid, fsuid, fsgid)` while this context is active.
    _active_creds_guard: ActiveOpCredsGuard,
}

impl OperationContext {
    #[inline]
    pub fn is_root_mount_ns(&self) -> bool {
        match &self.namespace {
            None => true,
            Some(ns) => ns.id() == kernel_core::ROOT_MNT_NAMESPACE.id(),
        }
    }

    #[inline]
    pub fn mount_namespace(&self) -> &Arc<MountNamespace> {
        self.namespace
            .as_ref()
            .unwrap_or(&*kernel_core::ROOT_MNT_NAMESPACE)
    }

    #[inline]
    pub fn user_namespace(&self) -> &Arc<UserNamespace> {
        self.user_namespace
            .as_ref()
            .unwrap_or(&*kernel_core::ROOT_USER_NAMESPACE)
    }

    #[inline]
    pub(crate) fn with_process<R>(&self, f: impl FnOnce(&ProcessArc) -> R) -> Option<R> {
        if let Some(p) = &self.process {
            Some(f(p))
        } else {
            let pid = self.snapshot_pid?;
            kernel_core::process::with_process_ref(pid, f)
        }
    }

    pub fn current() -> Result<Self, FsError> {
        Self::current_with_cwd_hint(true)
    }

    /// Snapshot current task context for a pathname operation, omitting the
    /// `cwd` clone when `path` is absolute (still verifying `cwd.is_some()`
    /// under the lock via `snapshot_for_open(false)`).
    pub fn current_for_path(path: &str) -> Result<Self, FsError> {
        Self::current_with_cwd_hint(!path.starts_with('/'))
    }

    fn current_with_cwd_hint(need_cwd: bool) -> Result<Self, FsError> {
        let pid = current_pid().ok_or(FsError::PermDenied)?;
        let root_mnt_ns_id = kernel_core::ROOT_MNT_NAMESPACE.id();
        let (
            credentials,
            namespace,
            user_namespace,
            landlock_domain,
            fs,
            umask,
            cwd_omitted,
            tgid,
            seq0,
        ) = kernel_core::process::with_current_process_locked(pid, |proc| {
            let seq0 = kernel_core::process::fs_ctx_mutation_seq();
            let (fs, umask, cwd_omitted) = proc.fs.snapshot_for_open(need_cwd);
            let mount_ns = if proc.mount_ns.id() == root_mnt_ns_id {
                None
            } else {
                Some(proc.mount_ns.clone())
            };
            let user_ns = if proc.user_ns.is_root() {
                None
            } else {
                Some(proc.user_ns.clone())
            };
            (
                proc.shared_credentials(),
                mount_ns,
                user_ns,
                proc.landlock_domain.clone(),
                fs,
                umask,
                cwd_omitted,
                proc.tgid,
                seq0,
            )
        })
        .ok_or(FsError::PermDenied)?;
        let authorization = credentials
            .try_begin_authorization()
            .ok_or(FsError::PermDenied)?;
        // Fast path: if no filesystem, namespace, or credential mutation ran
        // anywhere in the kernel between Lock #1 and `try_begin_authorization()`,
        // the snapshot is already consistent — skip Lock #2 and `ProcessArc` clone.
        let (process, snapshot_seq) = if kernel_core::process::fs_ctx_mutation_seq() == seq0 {
            (None, seq0)
        } else {
            let process = get_process(pid).ok_or(FsError::PermDenied)?;
            let seq = {
                let proc = process.lock();
                let seq = kernel_core::process::fs_ctx_mutation_seq();
                let expected_mnt = namespace
                    .as_ref()
                    .unwrap_or(&*kernel_core::ROOT_MNT_NAMESPACE);
                let expected_usr = user_namespace
                    .as_ref()
                    .unwrap_or(&*kernel_core::ROOT_USER_NAMESPACE);
                let fs_ok = if cwd_omitted {
                    proc.fs.matches_root(&fs)
                } else {
                    proc.fs.matches(&fs)
                };
                let ll_ok = match (&proc.landlock_domain, &landlock_domain) {
                    (None, None) => true,
                    (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                    _ => false,
                };
                if !proc.credentials_match_authorization(&authorization)
                    || !Arc::ptr_eq(&proc.mount_ns, expected_mnt)
                    || !Arc::ptr_eq(&proc.user_ns, expected_usr)
                    || !fs_ok
                    || !ll_ok
                {
                    return Err(FsError::PermDenied);
                }
                seq
            };
            (Some(process), seq)
        };
        Self::finish_from_parts(
            pid,
            tgid,
            process,
            authorization,
            namespace,
            user_namespace,
            landlock_domain,
            fs,
            umask,
            snapshot_seq,
            cwd_omitted,
        )
    }

    pub fn current_using(existing: Option<&CredentialAuthorization>) -> Result<Self, FsError> {
        let pid = current_pid().ok_or(FsError::PermDenied)?;
        let process = get_process(pid).ok_or(FsError::PermDenied)?;
        Self::from_process(pid, process, existing)
    }

    /// Build an `OperationContext` from a pre-captured `VfsOpenProcessSnapshot`
    /// without re-acquiring `Process.lock()`. Any credential/fs/namespace
    /// mutation between the snapshot and `begin_authorization()` bumps
    /// `FS_CTX_MUTATION_SEQ`, forcing `revalidate()` onto its full locked check.
    pub(crate) fn from_snapshot(
        snapshot: kernel_core::syscall::VfsOpenProcessSnapshot,
        existing: &CredentialAuthorization,
    ) -> Result<Self, FsError> {
        let kernel_core::syscall::VfsOpenProcessSnapshot {
            pid,
            tgid,
            process,
            mount_ns: namespace,
            user_ns: user_namespace,
            landlock_domain,
            fs,
            umask,
            snapshot_seq,
            cwd_omitted,
        } = snapshot;
        let authorization = existing.derive();
        Self::finish_from_parts(
            pid,
            tgid,
            process,
            authorization,
            namespace,
            user_namespace,
            landlock_domain,
            fs,
            umask,
            snapshot_seq,
            cwd_omitted,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_from_parts(
        pid: kernel_core::ProcessId,
        tgid: kernel_core::ProcessId,
        process: Option<ProcessArc>,
        authorization: CredentialAuthorization,
        namespace: Option<Arc<MountNamespace>>,
        user_namespace: Option<Arc<UserNamespace>>,
        landlock_domain: Option<Arc<kernel_core::syscall::LandlockDomain>>,
        fs: FsContextState,
        umask: u16,
        snapshot_seq: u64,
        cwd_omitted: bool,
    ) -> Result<Self, FsError> {
        let (uid, gid, fsuid, fsgid, has_cap_sys_admin, groups, subject) = {
            let creds = authorization.read();
            let has_cap_sys_admin = creds.has_cap(kernel_core::process::CAP_SYS_ADMIN);
            let is_root_user_ns = match &user_namespace {
                None => true,
                Some(ns) => ns.is_root(),
            };
            if is_root_user_ns {
                let uid = creds.euid;
                let gid = creds.egid;
                let fsuid = creds.fsuid;
                let fsgid = creds.fsgid;
                let mut groups = AdmittedVec::new(HeapClass::Vfs);
                if !creds.supplementary_groups.is_empty() {
                    groups
                        .try_reserve_exact(creds.supplementary_groups.len())
                        .map_err(|_| FsError::NoMem)?;
                    for &group in creds.supplementary_groups.iter() {
                        groups.push_reserved(group).map_err(|_| FsError::NoMem)?;
                    }
                }
                let subject = lsm::ProcessCtx::new(pid, tgid, creds.uid, creds.gid, uid, gid);
                (uid, gid, fsuid, fsgid, has_cap_sys_admin, groups, subject)
            } else {
                let uns = user_namespace
                    .as_ref()
                    .expect("non-root user_namespace present");
                let map_uid = |value| uns.map_uid_from_ns(value).ok_or(FsError::PermDenied);
                let map_gid = |value| uns.map_gid_from_ns(value).ok_or(FsError::PermDenied);
                let uid = map_uid(creds.euid)?;
                let gid = map_gid(creds.egid)?;
                let fsuid = map_uid(creds.fsuid)?;
                let fsgid = map_gid(creds.fsgid)?;
                let mut groups = AdmittedVec::new(HeapClass::Vfs);
                if !creds.supplementary_groups.is_empty() {
                    groups
                        .try_reserve_exact(creds.supplementary_groups.len())
                        .map_err(|_| FsError::NoMem)?;
                    for &group in creds.supplementary_groups.iter() {
                        groups
                            .push_reserved(map_gid(group)?)
                            .map_err(|_| FsError::NoMem)?;
                    }
                }
                let subject = lsm::ProcessCtx::new(
                    pid,
                    tgid,
                    map_uid(creds.uid)?,
                    map_gid(creds.gid)?,
                    uid,
                    gid,
                );
                (uid, gid, fsuid, fsgid, has_cap_sys_admin, groups, subject)
            }
        };
        if fs.root.is_none() || (!cwd_omitted && fs.cwd.is_none()) {
            return Err(FsError::PermDenied);
        }
        Ok(Self {
            snapshot_pid: if process.is_none() { Some(pid) } else { None },
            process,
            authorization: Some(authorization),
            namespace,
            user_namespace,
            landlock_domain,
            fs,
            umask,
            uid,
            gid,
            fsuid,
            fsgid,
            has_cap_sys_admin,
            groups,
            subject,
            snapshot_seq,
            cwd_omitted,
            _active_creds_guard: ActiveOpCredsGuard::register(pid, fsuid, fsgid),
        })
    }

    pub(crate) fn from_process(
        pid: kernel_core::ProcessId,
        process: ProcessArc,
        existing: Option<&CredentialAuthorization>,
    ) -> Result<Self, FsError> {
        let root_mnt_ns_id = kernel_core::ROOT_MNT_NAMESPACE.id();
        let (
            authorization,
            namespace,
            user_namespace,
            landlock_domain,
            fs,
            umask,
            tgid,
            snapshot_seq,
        ) = if let Some(existing) = existing {
            // Fast path (syscall open/openat): caller already holds a live
            // `CredentialAuthorization` span, so derive and validate it
            // inside ONE `Process` lock instead of locking twice.
            let authorization = existing.derive();
            let proc = process.lock();
            let seq = kernel_core::process::fs_ctx_mutation_seq();
            if !proc.credentials_match_authorization(&authorization) {
                return Err(FsError::PermDenied);
            }
            let (fs, umask) = proc.fs.snapshot();
            let mount_ns = if proc.mount_ns.id() == root_mnt_ns_id {
                None
            } else {
                Some(proc.mount_ns.clone())
            };
            let user_ns = if proc.user_ns.is_root() {
                None
            } else {
                Some(proc.user_ns.clone())
            };
            (
                authorization,
                mount_ns,
                user_ns,
                proc.landlock_domain.clone(),
                fs,
                umask,
                proc.tgid,
                seq,
            )
        } else {
            let (credentials, namespace, user_namespace, landlock_domain, fs, umask, tgid) = {
                let proc = process.lock();
                let (fs, umask) = proc.fs.snapshot();
                let mount_ns = if proc.mount_ns.id() == root_mnt_ns_id {
                    None
                } else {
                    Some(proc.mount_ns.clone())
                };
                let user_ns = if proc.user_ns.is_root() {
                    None
                } else {
                    Some(proc.user_ns.clone())
                };
                (
                    proc.shared_credentials(),
                    mount_ns,
                    user_ns,
                    proc.landlock_domain.clone(),
                    fs,
                    umask,
                    proc.tgid,
                )
            };
            let authorization = credentials
                .try_begin_authorization()
                .ok_or(FsError::PermDenied)?;
            let seq = {
                let proc = process.lock();
                let seq = kernel_core::process::fs_ctx_mutation_seq();
                let expected_mnt = namespace
                    .as_ref()
                    .unwrap_or(&*kernel_core::ROOT_MNT_NAMESPACE);
                let expected_usr = user_namespace
                    .as_ref()
                    .unwrap_or(&*kernel_core::ROOT_USER_NAMESPACE);
                let ll_ok = match (&proc.landlock_domain, &landlock_domain) {
                    (None, None) => true,
                    (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                    _ => false,
                };
                if !proc.credentials_match_authorization(&authorization)
                    || !Arc::ptr_eq(&proc.mount_ns, expected_mnt)
                    || !Arc::ptr_eq(&proc.user_ns, expected_usr)
                    || !proc.fs.matches(&fs)
                    || !ll_ok
                {
                    return Err(FsError::PermDenied);
                }
                seq
            };
            (
                authorization,
                namespace,
                user_namespace,
                landlock_domain,
                fs,
                umask,
                tgid,
                seq,
            )
        };
        Self::finish_from_parts(
            pid,
            tgid,
            Some(process),
            authorization,
            namespace,
            user_namespace,
            landlock_domain,
            fs,
            umask,
            snapshot_seq,
            false,
        )
    }

    /// Only explicit VFS boot/setup entrypoints use this authority. Process
    /// entrypoints always call current/current_using, including failed snapshots.
    pub(crate) fn trusted(namespace: Arc<MountNamespace>, fs: FsContextState) -> Self {
        Self {
            process: None,
            snapshot_pid: None,
            authorization: None,
            namespace: Some(namespace),
            user_namespace: None,
            landlock_domain: None,
            fs,
            umask: 0,
            uid: 0,
            gid: 0,
            fsuid: 0,
            fsgid: 0,
            has_cap_sys_admin: true,
            groups: AdmittedVec::new(HeapClass::Vfs),
            subject: lsm::ProcessCtx::new(0, 0, 0, 0, 0, 0),
            snapshot_seq: 0,
            cwd_omitted: false,
            _active_creds_guard: ActiveOpCredsGuard::none(),
        }
    }

    pub fn permits(&self, stat: &Stat, read: bool, write: bool, execute: bool) -> bool {
        super::manager::permission_bits_allow(
            self.uid,
            self.gid,
            &self.groups,
            stat,
            read,
            write,
            execute,
        )
    }

    #[inline]
    pub fn permits_dac(
        &self,
        dac: &crate::traits::DacMeta,
        read: bool,
        write: bool,
        execute: bool,
    ) -> bool {
        super::manager::permission_bits_allow_dac(
            self.uid,
            self.gid,
            &self.groups,
            dac.perm,
            dac.uid,
            dac.gid,
            read,
            write,
            execute,
        )
    }

    pub fn creation_mode(&self, mode: FileMode) -> FileMode {
        let mut perm = mode.perm & !self.umask;
        if self.uid != 0 {
            perm &= !0o4000;
            if !mode.is_dir() {
                perm &= !0o2000;
            }
        }
        FileMode::new(mode.file_type, perm)
    }

    pub fn revalidate(&self) -> Result<(), FsError> {
        if self.process.is_none() && self.snapshot_pid.is_none() {
            return Ok(());
        }
        if self.snapshot_seq != 0
            && kernel_core::process::fs_ctx_mutation_seq() == self.snapshot_seq
        {
            return Ok(());
        }
        let resolved;
        let process = match &self.process {
            Some(p) => p,
            None => {
                let pid = self.snapshot_pid.ok_or(FsError::PermDenied)?;
                resolved = get_process(pid).ok_or(FsError::PermDenied)?;
                &resolved
            }
        };
        let proc = process.lock();
        let fs_ok = if self.cwd_omitted {
            proc.fs.matches_root(&self.fs)
        } else {
            proc.fs.matches(&self.fs)
        };
        let ll_ok = match (&proc.landlock_domain, &self.landlock_domain) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        if !self
            .authorization
            .as_ref()
            .map(|authorization| proc.credentials_match_authorization(authorization))
            .unwrap_or(false)
            || !Arc::ptr_eq(&proc.mount_ns, self.mount_namespace())
            || !Arc::ptr_eq(&proc.user_ns, self.user_namespace())
            || !fs_ok
            || !ll_ok
        {
            return Err(FsError::PermDenied);
        }
        Ok(())
    }
}
