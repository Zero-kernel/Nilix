//! One stable authorization and filesystem snapshot for a pathname operation.
use alloc::sync::Arc;
use alloc::vec::Vec;
use kernel_core::fs_context::FsContextState;
use kernel_core::process::{CredentialAuthorization, ProcessArc};
use kernel_core::{current_pid, get_process, MountNamespace, UserNamespace};
use mm::{AdmittedVec, HeapClass};

use crate::types::{FileMode, FsError, Stat};

#[derive(Clone, Copy)]
struct ActiveOpCredEntry {
    pid: kernel_core::ProcessId,
    fsuid: Option<u32>,
    fsgid: Option<u32>,
    in_initial_user_ns: bool,
    has_root_cap_sys_resource: bool,
}

impl ActiveOpCredEntry {
    const EMPTY: Self = Self {
        pid: 0,
        fsuid: None,
        fsgid: None,
        in_initial_user_ns: false,
        has_root_cap_sys_resource: false,
    };
}

const ACTIVE_OP_CREDS_SHARDS: usize = 64;
const ACTIVE_OP_CREDS_INLINE_CAP: usize = 4;

struct ActiveOpCredsShardInner {
    inline: [ActiveOpCredEntry; ACTIVE_OP_CREDS_INLINE_CAP],
    inline_len: usize,
    overflow: Vec<ActiveOpCredEntry>,
}

impl ActiveOpCredsShardInner {
    const fn new() -> Self {
        Self {
            inline: [ActiveOpCredEntry::EMPTY; ACTIVE_OP_CREDS_INLINE_CAP],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }
}

#[repr(align(64))]
struct ActiveOpCredsShard {
    inner: spin::Mutex<ActiveOpCredsShardInner>,
}

impl ActiveOpCredsShard {
    const fn new() -> Self {
        Self {
            inner: spin::Mutex::new(ActiveOpCredsShardInner::new()),
        }
    }
}

/// 64 cache-line-padded shards keyed by Fibonacci-hashed PID so concurrent VFS
/// pathname syscalls across SMP cores never contend on a single global mutex
/// and perform zero heap allocation in the common case (`<= 4` concurrent
/// entries per shard).
static ACTIVE_OP_CREDS: [ActiveOpCredsShard; ACTIVE_OP_CREDS_SHARDS] =
    [const { ActiveOpCredsShard::new() }; ACTIVE_OP_CREDS_SHARDS];

#[inline]
fn active_op_creds_shard(pid: kernel_core::ProcessId) -> &'static ActiveOpCredsShard {
    let idx = ((pid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize;
    &ACTIVE_OP_CREDS[idx & (ACTIVE_OP_CREDS_SHARDS - 1)]
}

/// Look up the host-mapped `(fsuid, fsgid)` from the innermost active
/// `OperationContext` for `pid`, avoiding re-entering credential reader locks
/// during VFS callbacks (e.g. VirtIO-FS / FUSE). `None` components indicate
/// unmapped IDs in a child user namespace (never impersonating `0` or `65534`).
pub(crate) fn active_operation_creds(
    pid: kernel_core::ProcessId,
) -> Option<(Option<u32>, Option<u32>)> {
    active_operation_quota_creds(pid).map(|(fsuid, fsgid, _, _)| (fsuid, fsgid))
}

/// Look up host-mapped `(fsuid, fsgid, in_initial_user_ns, has_root_cap_sys_resource)`
/// from the innermost active `OperationContext` for `pid` without re-entering
/// `SharedCredentials::begin_authorization()`.
pub(crate) fn active_operation_quota_creds(
    pid: kernel_core::ProcessId,
) -> Option<(Option<u32>, Option<u32>, bool, bool)> {
    if pid == 0 {
        return None;
    }
    let shard = active_op_creds_shard(pid).inner.lock();
    for entry in shard.overflow.iter().rev() {
        if entry.pid == pid {
            return Some((
                entry.fsuid,
                entry.fsgid,
                entry.in_initial_user_ns,
                entry.has_root_cap_sys_resource,
            ));
        }
    }
    for entry in shard.inline[..shard.inline_len].iter().rev() {
        if entry.pid == pid {
            return Some((
                entry.fsuid,
                entry.fsgid,
                entry.in_initial_user_ns,
                entry.has_root_cap_sys_resource,
            ));
        }
    }
    None
}

/// PTY ownership follows the current open's mapped filesystem IDs. A writer
/// may already be waiting for that open to release its credential token, so
/// never block on reader admission here, even without an operation context.
pub(crate) fn ptmx_owner(pid: kernel_core::ProcessId) -> Result<(u32, u32), FsError> {
    let (uid, gid) = if let Some(ids) = active_operation_creds(pid) {
        ids
    } else {
        let task = get_process(pid).ok_or(FsError::PermDenied)?;
        let proc = task.lock();
        let identity = proc.shared_credentials();
        let auth = identity.try_begin_authorization().ok_or(FsError::Again)?;
        let user_ns = proc.user_ns.clone();
        drop(proc);
        let creds = auth.read();
        creds.host_fs_ids(&user_ns)
    };
    uid.zip(gid).ok_or(FsError::PermDenied)
}

pub(crate) struct ActiveOpCredsGuard {
    pid: kernel_core::ProcessId,
    fsuid: Option<u32>,
    fsgid: Option<u32>,
    registered: bool,
}

impl ActiveOpCredsGuard {
    #[cfg(test)]
    pub(crate) fn register_for_test(
        pid: kernel_core::ProcessId,
        fsuid: Option<u32>,
        fsgid: Option<u32>,
    ) -> Result<Self, FsError> {
        Self::register(pid, fsuid, fsgid, true, false)
    }

    fn register(
        pid: kernel_core::ProcessId,
        fsuid: Option<u32>,
        fsgid: Option<u32>,
        in_initial_user_ns: bool,
        has_root_cap_sys_resource: bool,
    ) -> Result<Self, FsError> {
        if pid == 0 {
            return Ok(Self::none());
        }
        let entry = ActiveOpCredEntry {
            pid,
            fsuid,
            fsgid,
            in_initial_user_ns,
            has_root_cap_sys_resource,
        };
        let mut shard = active_op_creds_shard(pid).inner.lock();
        if shard.overflow.is_empty() && shard.inline_len < ACTIVE_OP_CREDS_INLINE_CAP {
            let idx = shard.inline_len;
            shard.inline[idx] = entry;
            shard.inline_len = idx + 1;
        } else {
            shard.overflow.try_reserve(1).map_err(|_| FsError::NoMem)?;
            // lint-fallible: PREALLOCATED(try_reserve(1) above)
            shard.overflow.push(entry);
        }
        Ok(Self {
            pid,
            fsuid,
            fsgid,
            registered: true,
        })
    }

    fn none() -> Self {
        Self {
            pid: 0,
            fsuid: None,
            fsgid: None,
            registered: false,
        }
    }
}

impl Drop for ActiveOpCredsGuard {
    fn drop(&mut self) {
        if self.registered {
            let mut shard = active_op_creds_shard(self.pid).inner.lock();
            if let Some(pos) = shard
                .overflow
                .iter()
                .rposition(|e| e.pid == self.pid && e.fsuid == self.fsuid && e.fsgid == self.fsgid)
            {
                shard.overflow.remove(pos);
                return;
            }
            if let Some(pos) = shard.inline[..shard.inline_len]
                .iter()
                .rposition(|e| e.pid == self.pid && e.fsuid == self.fsuid && e.fsgid == self.fsgid)
            {
                let last = shard.inline_len - 1;
                if pos != last {
                    shard.inline.copy_within((pos + 1)..=last, pos);
                }
                shard.inline[last] = ActiveOpCredEntry::EMPTY;
                shard.inline_len = last;
            }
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
    /// Host-mapped effective UID/GID (`None` when unmapped in a child user namespace).
    pub uid: Option<u32>,
    pub gid: Option<u32>,
    /// Host-mapped filesystem UID/GID (`fsuid`/`fsgid`, `None` when unmapped in a
    /// child user namespace so DAC evaluates `other` bits only without matching `0` or `65534`).
    pub fsuid: Option<u32>,
    pub fsgid: Option<u32>,
    /// Host-mapped real UID/GID (`None` when unmapped), used by `access(2)` /
    /// `faccessat(2)` without `AT_EACCESS` so unmapped tasks never falsely match `65534`.
    pub real_uid: Option<u32>,
    pub real_gid: Option<u32>,
    /// Effective `CAP_SYS_ADMIN` sampled from `authorization` so mount/umount
    /// authority is tied to the exact credential snapshot verified by `revalidate()`.
    pub has_cap_sys_admin: bool,
    /// Full effective Linux POSIX capability bitmask sampled from `authorization`.
    pub cap_effective: u64,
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

    #[cfg(test)]
    pub(crate) fn set_user_namespace(&mut self, ns: Option<Arc<UserNamespace>>) {
        self.user_namespace = ns;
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
        let (
            uid,
            gid,
            fsuid,
            fsgid,
            real_uid,
            real_gid,
            has_cap_sys_admin,
            cap_effective,
            groups,
            subject,
        ) = {
            let creds = authorization.read();
            let has_cap_sys_admin = creds.has_cap(kernel_core::process::CAP_SYS_ADMIN);
            let cap_effective = creds.cap_effective;
            let is_root_user_ns = match &user_namespace {
                None => true,
                Some(ns) => ns.is_root(),
            };
            if is_root_user_ns {
                let uid = Some(creds.euid);
                let gid = Some(creds.egid);
                let fsuid = Some(creds.fsuid);
                let fsgid = Some(creds.fsgid);
                let real_uid = Some(creds.uid);
                let real_gid = Some(creds.gid);
                let mut groups = AdmittedVec::new(HeapClass::Vfs);
                if !creds.supplementary_groups.is_empty() {
                    groups
                        .try_reserve_exact(creds.supplementary_groups.len())
                        .map_err(|_| FsError::NoMem)?;
                    for &group in creds.supplementary_groups.iter() {
                        groups.push_reserved(group).map_err(|_| FsError::NoMem)?;
                    }
                }
                let subject =
                    lsm::ProcessCtx::new(pid, tgid, creds.uid, creds.gid, creds.euid, creds.egid)
                        .with_audit_ids(creds.euid, creds.egid, 0);
                (
                    uid,
                    gid,
                    fsuid,
                    fsgid,
                    real_uid,
                    real_gid,
                    has_cap_sys_admin,
                    cap_effective,
                    groups,
                    subject,
                )
            } else {
                let uns = user_namespace
                    .as_ref()
                    .expect("non-root user_namespace present");
                // Resolve inherited IDs through their original maps. Truly
                // unmapped local IDs remain absent from DAC comparisons.
                let (uid, gid) = creds.host_effective_ids(uns);
                let (fsuid, fsgid) = creds.host_fs_ids(uns);
                let (real_uid, real_gid) = creds.host_real_ids(uns);
                let mut groups = AdmittedVec::new(HeapClass::Vfs);
                if !creds.supplementary_groups.is_empty() {
                    groups
                        .try_reserve_exact(creds.supplementary_groups.len())
                        .map_err(|_| FsError::NoMem)?;
                    for &group in creds.supplementary_groups.iter() {
                        if let Some(host_gid) = creds.host_group(uns, group) {
                            groups.push_reserved(host_gid).map_err(|_| FsError::NoMem)?;
                        }
                    }
                }
                const OVERFLOW_ID: u32 = 65534;
                let subject = lsm::ProcessCtx::new(
                    pid,
                    tgid,
                    real_uid.unwrap_or(OVERFLOW_ID),
                    real_gid.unwrap_or(OVERFLOW_ID),
                    uid.unwrap_or(OVERFLOW_ID),
                    gid.unwrap_or(OVERFLOW_ID),
                )
                .with_audit_ids(
                    uid.unwrap_or(OVERFLOW_ID),
                    gid.unwrap_or(OVERFLOW_ID),
                    uns.id().raw(),
                );
                (
                    uid,
                    gid,
                    fsuid,
                    fsgid,
                    real_uid,
                    real_gid,
                    has_cap_sys_admin,
                    cap_effective,
                    groups,
                    subject,
                )
            }
        };
        if fs.root.is_none() || (!cwd_omitted && fs.cwd.is_none()) {
            return Err(FsError::PermDenied);
        }
        let in_initial_user_ns = user_namespace.as_ref().is_none_or(|ns| ns.is_root());
        let has_root_cap_sys_resource = in_initial_user_ns
            && (cap_effective & (1u64 << kernel_core::process::CAP_SYS_RESOURCE)) != 0;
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
            real_uid,
            real_gid,
            has_cap_sys_admin,
            cap_effective,
            groups,
            subject,
            snapshot_seq,
            cwd_omitted,
            _active_creds_guard: ActiveOpCredsGuard::register(
                pid,
                fsuid,
                fsgid,
                in_initial_user_ns,
                has_root_cap_sys_resource,
            )?,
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
            uid: Some(0),
            gid: Some(0),
            fsuid: Some(0),
            fsgid: Some(0),
            real_uid: Some(0),
            real_gid: Some(0),
            has_cap_sys_admin: true,
            cap_effective: kernel_core::process::CAP_VALID_MASK,
            groups: AdmittedVec::new(HeapClass::Vfs),
            subject: lsm::ProcessCtx::new(0, 0, 0, 0, 0, 0),
            snapshot_seq: 0,
            cwd_omitted: false,
            _active_creds_guard: ActiveOpCredsGuard::none(),
        }
    }

    #[inline]
    pub fn has_cap(&self, cap_bit: u32) -> bool {
        cap_bit <= kernel_core::process::CAP_LAST_CAP
            && (self.cap_effective & (1u64 << cap_bit)) != 0
    }

    #[inline]
    pub fn has_root_cap(&self, cap_bit: u32) -> bool {
        self.user_namespace().is_root() && self.has_cap(cap_bit)
    }

    /// Linux `capable_wrt_inode_uidgid(idmap, inode, cap)`:
    /// - On non-idmapped mounts, preserves exact root-namespace capability policy.
    /// - On idmapped mounts, requires both `fs_uid` and `fs_gid` to map through
    ///   the mount's idmap (fail-closed even for host root on unmapped inodes),
    ///   AND requires the caller to hold `cap_bit` in a user namespace that maps
    ///   both resulting host VFS IDs (allowing rootless containers to administer
    ///   files inside their own idmapped mounts).
    #[inline]
    pub(crate) fn has_cap_wrt_inode(
        &self,
        mount: &crate::path::Mount,
        fs_uid: u32,
        fs_gid: u32,
        cap_bit: u32,
    ) -> bool {
        if !mount.is_idmapped() {
            return self.has_root_cap(cap_bit);
        }
        if !self.has_cap(cap_bit) {
            return false;
        }
        let (Some(vfsuid), Some(vfsgid)) =
            (mount.map_uid_from_fs(fs_uid), mount.map_gid_from_fs(fs_gid))
        else {
            return false;
        };
        let user_ns = self.user_namespace();
        if user_ns.is_root() {
            return true;
        }
        user_ns.map_uid_to_ns(vfsuid).is_some() && user_ns.map_gid_to_ns(vfsgid).is_some()
    }

    pub fn permits(&self, stat: &Stat, read: bool, write: bool, execute: bool) -> bool {
        const CAP_DAC_OVERRIDE: u32 = 1;
        const CAP_DAC_READ_SEARCH: u32 = 2;
        super::manager::permission_bits_allow_with_caps(
            self.fsuid,
            self.fsgid,
            &self.groups,
            stat,
            read,
            write,
            execute,
            self.has_root_cap(CAP_DAC_OVERRIDE),
            self.has_root_cap(CAP_DAC_READ_SEARCH),
        )
    }

    /// Mount-aware DAC check: translates `stat.{uid, gid}` through `mount`'s
    /// idmap and evaluates `CAP_DAC_OVERRIDE` / `CAP_DAC_READ_SEARCH` via
    /// [`Self::has_cap_wrt_inode`].
    pub(crate) fn permits_on_mount(
        &self,
        mount: &crate::path::Mount,
        stat: &Stat,
        read: bool,
        write: bool,
        execute: bool,
    ) -> bool {
        const CAP_DAC_OVERRIDE: u32 = 1;
        const CAP_DAC_READ_SEARCH: u32 = 2;
        if !mount.is_idmapped() {
            return self.permits(stat, read, write, execute);
        }
        let vfsuid = mount.map_uid_from_fs(stat.uid);
        let vfsgid = mount.map_gid_from_fs(stat.gid);
        super::manager::permission_bits_allow_dac_opt(
            self.fsuid,
            self.fsgid,
            &self.groups,
            stat.mode.perm,
            vfsuid,
            vfsgid,
            read,
            write,
            execute,
            self.has_cap_wrt_inode(mount, stat.uid, stat.gid, CAP_DAC_OVERRIDE),
            self.has_cap_wrt_inode(mount, stat.uid, stat.gid, CAP_DAC_READ_SEARCH),
            stat.mode.is_dir(),
        )
    }

    /// Strict POSIX owner/group/other mode check using filesystem credentials
    /// (`fsuid`/`fsgid`) without the implicit `uid == 0` bypass (callers combine
    /// with explicit capability checks like `CAP_DAC_OVERRIDE`).
    pub fn permits_strict(&self, stat: &Stat, read: bool, write: bool, execute: bool) -> bool {
        super::manager::permission_bits_allow_strict(
            self.fsuid,
            self.fsgid,
            &self.groups,
            stat.mode.perm,
            stat.uid,
            stat.gid,
            read,
            write,
            execute,
        )
    }

    /// Mount-aware strict POSIX owner/group/other mode check without capability bypass.
    pub(crate) fn permits_strict_on_mount(
        &self,
        mount: &crate::path::Mount,
        stat: &Stat,
        read: bool,
        write: bool,
        execute: bool,
    ) -> bool {
        if !mount.is_idmapped() {
            return self.permits_strict(stat, read, write, execute);
        }
        super::manager::permission_bits_allow_strict_opt(
            self.fsuid,
            self.fsgid,
            &self.groups,
            stat.mode.perm,
            mount.map_uid_from_fs(stat.uid),
            mount.map_gid_from_fs(stat.gid),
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
        const CAP_DAC_OVERRIDE: u32 = 1;
        const CAP_DAC_READ_SEARCH: u32 = 2;
        super::manager::permission_bits_allow_dac(
            self.fsuid,
            self.fsgid,
            &self.groups,
            dac.perm,
            dac.uid,
            dac.gid,
            read,
            write,
            execute,
            self.has_root_cap(CAP_DAC_OVERRIDE),
            self.has_root_cap(CAP_DAC_READ_SEARCH),
            true,
        )
    }

    #[inline]
    pub(crate) fn permits_dac_on_mount(
        &self,
        mount: &crate::path::Mount,
        dac: &crate::traits::DacMeta,
        read: bool,
        write: bool,
        execute: bool,
    ) -> bool {
        const CAP_DAC_OVERRIDE: u32 = 1;
        const CAP_DAC_READ_SEARCH: u32 = 2;
        if !mount.is_idmapped() {
            return self.permits_dac(dac, read, write, execute);
        }
        let vfsuid = mount.map_uid_from_fs(dac.uid);
        let vfsgid = mount.map_gid_from_fs(dac.gid);
        super::manager::permission_bits_allow_dac_opt(
            self.fsuid,
            self.fsgid,
            &self.groups,
            dac.perm,
            vfsuid,
            vfsgid,
            read,
            write,
            execute,
            self.has_cap_wrt_inode(mount, dac.uid, dac.gid, CAP_DAC_OVERRIDE),
            self.has_cap_wrt_inode(mount, dac.uid, dac.gid, CAP_DAC_READ_SEARCH),
            true,
        )
    }

    pub fn creation_mode(&self, mode: FileMode) -> FileMode {
        let mut perm = mode.perm & !self.umask;
        if self.uid != Some(0) {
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

    /// Resolve the owning process's shared `Arc<FsContextHandle>` while the
    /// caller already holds `PROCESS_TABLE.read()` (canonical `PROCESS_TABLE ->
    /// PCB` lock order). Tracking the `FsContextHandle` pointer rather than a
    /// single PCB slot ensures `CLONE_FS` siblings sharing the same handle are
    /// detected even when an earlier slot in `PROCESS_TABLE` rebounds the
    /// handle first.
    pub(crate) fn resolve_fs_handle_under_table(
        &self,
        table: &[Option<ProcessArc>],
    ) -> Option<Arc<kernel_core::fs_context::FsContextHandle>> {
        if let Some(p) = self.process.as_ref() {
            Some(Arc::clone(&p.lock().fs))
        } else if let Some(pid) = self.snapshot_pid {
            table
                .get(pid)
                .and_then(|slot| slot.as_ref())
                .map(|p| Arc::clone(&p.lock().fs))
        } else {
            None
        }
    }

    /// Synchronize this `OperationContext`'s cached `FsContextState` after
    /// `rebind_redirected_fs_handles_locked` replaces `pivot_root`-redirected
    /// handles. Advances `self.fs.generation` by 1 ONLY when the owning
    /// process's own `FsContextHandle` was rebound in that same sweep (clearing
    /// `snapshot_seq` so the next `revalidate()` performs full PCB verification
    /// and still rejects any concurrent `chdir`/`chroot`).
    pub(crate) fn sync_after_redirected_fs_rebind(
        &mut self,
        proc_rebound: bool,
        new_root_handle: &Arc<dyn kernel_core::fs_context::FsDirectoryHandle>,
        rebind_root: bool,
        rebind_cwd: bool,
    ) {
        if rebind_root {
            self.fs.root = Some(Arc::clone(new_root_handle));
        }
        if rebind_cwd {
            self.fs.cwd = Some(Arc::clone(new_root_handle));
        }
        if proc_rebound {
            self.fs.generation = self.fs.generation.wrapping_add(1);
            self.snapshot_seq = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_op_creds_sharded_nesting_inline_and_overflow_preserves_lifo() {
        let pid = 0x55AA_1234;
        assert_eq!(active_operation_creds(pid), None);

        let g1 = ActiveOpCredsGuard::register_for_test(pid, Some(1001), Some(2001)).expect("g1");
        assert_eq!(active_operation_creds(pid), Some((Some(1001), Some(2001))));

        assert_eq!(ptmx_owner(pid), Ok((1001, 2001)));
        let g2 = ActiveOpCredsGuard::register_for_test(pid, Some(1002), Some(2002)).expect("g2");
        let g3 = ActiveOpCredsGuard::register_for_test(pid, Some(1003), Some(2003)).expect("g3");
        let g4 = ActiveOpCredsGuard::register_for_test(pid, Some(1004), Some(2004)).expect("g4");
        // 5th and 6th push into shard overflow while preserving LIFO order.
        let g5 = ActiveOpCredsGuard::register_for_test(pid, Some(1005), Some(2005)).expect("g5");
        let g6 = ActiveOpCredsGuard::register_for_test(pid, None, None).expect("g6");
        assert_eq!(active_operation_creds(pid), Some((None, None)));
        assert_eq!(ptmx_owner(pid), Err(FsError::PermDenied));

        // Unrelated PID on a distinct shard does not interfere.
        let other_pid = pid + 1;
        let other =
            ActiveOpCredsGuard::register_for_test(other_pid, Some(777), Some(888)).expect("other");
        assert_eq!(
            active_operation_creds(other_pid),
            Some((Some(777), Some(888)))
        );
        assert_eq!(active_operation_creds(pid), Some((None, None)));

        drop(g6);
        assert_eq!(active_operation_creds(pid), Some((Some(1005), Some(2005))));
        drop(g5);
        assert_eq!(active_operation_creds(pid), Some((Some(1004), Some(2004))));
        drop(g4);
        drop(g3);
        drop(g2);
        assert_eq!(active_operation_creds(pid), Some((Some(1001), Some(2001))));
        drop(g1);
        assert_eq!(active_operation_creds(pid), None);
        drop(other);
        assert_eq!(active_operation_creds(other_pid), None);
    }
}
