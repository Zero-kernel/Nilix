//! One stable authorization and filesystem snapshot for a pathname operation.
use alloc::sync::Arc;
use kernel_core::fs_context::FsContextState;
use kernel_core::process::{CredentialAuthorization, ProcessArc};
use kernel_core::{current_pid, get_process, MountNamespace, UserNamespace};
use mm::{AdmittedVec, HeapClass};

use crate::types::{FileMode, FsError, Stat};

pub(crate) struct OperationContext {
    pub process: Option<ProcessArc>,
    pub authorization: Option<CredentialAuthorization>,
    pub namespace: Arc<MountNamespace>,
    pub user_namespace: Arc<UserNamespace>,
    pub fs: FsContextState,
    pub umask: u16,
    pub uid: u32,
    pub gid: u32,
    pub groups: AdmittedVec<u32>,
    pub subject: lsm::ProcessCtx,
}

impl OperationContext {
    pub fn current() -> Result<Self, FsError> {
        Self::current_using(None)
    }

    pub fn current_using(existing: Option<&CredentialAuthorization>) -> Result<Self, FsError> {
        let pid = current_pid().ok_or(FsError::PermDenied)?;
        let process = get_process(pid).ok_or(FsError::PermDenied)?;
        Self::from_process(pid, process, existing)
    }

    pub(crate) fn from_process(
        pid: kernel_core::ProcessId,
        process: ProcessArc,
        existing: Option<&CredentialAuthorization>,
    ) -> Result<Self, FsError> {
        let (authorization, namespace, user_namespace, fs, umask, tgid) =
            if let Some(existing) = existing {
                // Fast path (syscall open/openat): caller already holds a live
                // `CredentialAuthorization` span, so derive and validate it
                // inside ONE `Process` lock instead of locking twice.
                let authorization = existing.derive();
                let proc = process.lock();
                if !proc.credentials_match_authorization(&authorization) {
                    return Err(FsError::PermDenied);
                }
                let (fs, umask) = proc.fs.snapshot();
                (
                    authorization,
                    proc.mount_ns.clone(),
                    proc.user_ns.clone(),
                    fs,
                    umask,
                    proc.tgid,
                )
            } else {
                let (credentials, namespace, user_namespace, fs, umask, tgid) = {
                    let proc = process.lock();
                    let (fs, umask) = proc.fs.snapshot();
                    (
                        proc.shared_credentials(),
                        proc.mount_ns.clone(),
                        proc.user_ns.clone(),
                        fs,
                        umask,
                        proc.tgid,
                    )
                };
                let authorization = credentials
                    .try_begin_authorization()
                    .ok_or(FsError::PermDenied)?;
                {
                    let proc = process.lock();
                    if !proc.credentials_match_authorization(&authorization)
                        || !Arc::ptr_eq(&proc.mount_ns, &namespace)
                        || !Arc::ptr_eq(&proc.user_ns, &user_namespace)
                        || !proc.fs.matches(&fs)
                    {
                        return Err(FsError::PermDenied);
                    }
                }
                (authorization, namespace, user_namespace, fs, umask, tgid)
            };
        let (uid, gid, groups, subject) = {
            let creds = authorization.read();
            if user_namespace.is_root() {
                let uid = creds.euid;
                let gid = creds.egid;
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
                (uid, gid, groups, subject)
            } else {
                let map_uid = |value| {
                    user_namespace
                        .map_uid_from_ns(value)
                        .ok_or(FsError::PermDenied)
                };
                let map_gid = |value| {
                    user_namespace
                        .map_gid_from_ns(value)
                        .ok_or(FsError::PermDenied)
                };
                let uid = map_uid(creds.euid)?;
                let gid = map_gid(creds.egid)?;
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
                (uid, gid, groups, subject)
            }
        };
        if fs.root.is_none() || fs.cwd.is_none() {
            return Err(FsError::PermDenied);
        }
        Ok(Self {
            process: Some(process),
            authorization: Some(authorization),
            namespace,
            user_namespace,
            fs,
            umask,
            uid,
            gid,
            groups,
            subject,
        })
    }

    /// Only explicit VFS boot/setup entrypoints use this authority. Process
    /// entrypoints always call current/current_using, including failed snapshots.
    pub(crate) fn trusted(namespace: Arc<MountNamespace>, fs: FsContextState) -> Self {
        Self {
            process: None,
            authorization: None,
            namespace,
            user_namespace: kernel_core::ROOT_USER_NAMESPACE.clone(),
            fs,
            umask: 0,
            uid: 0,
            gid: 0,
            groups: AdmittedVec::new(HeapClass::Vfs),
            subject: lsm::ProcessCtx::new(0, 0, 0, 0, 0, 0),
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
        if let Some(process) = &self.process {
            let proc = process.lock();
            if !self
                .authorization
                .as_ref()
                .map(|authorization| proc.credentials_match_authorization(authorization))
                .unwrap_or(false)
                || !Arc::ptr_eq(&proc.mount_ns, &self.namespace)
                || !Arc::ptr_eq(&proc.user_ns, &self.user_namespace)
                || !proc.fs.matches(&self.fs)
            {
                return Err(FsError::PermDenied);
            }
        }
        Ok(())
    }
}
