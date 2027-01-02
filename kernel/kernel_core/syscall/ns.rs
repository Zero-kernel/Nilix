//! Syscall family module: `ns` (split from monolithic `syscall.rs`, N2.0a).

use super::*;

/// Returns `true` when the calling process belongs to the initial (root) user
/// namespace and holds effective POSIX `CAP_SYS_ADMIN` or capability-table
/// `CapRights::ADMIN`.
///
/// Uses `SharedCredentials::begin_authorization()` outside the PCB lock so
/// concurrent sibling credential updates cannot trigger spurious `EPERM`.
pub(super) fn caller_has_root_ns_admin() -> bool {
    let Some(pid) = current_pid() else {
        return false;
    };
    let Some(proc_arc) = get_process(pid) else {
        return false;
    };
    let (creds_arc, has_cap_admin) = {
        let proc = proc_arc.lock();
        if !proc.user_ns.is_root() {
            return false;
        }
        (
            proc.shared_credentials(),
            proc.has_cap_rights(cap::CapRights::ADMIN),
        )
    };
    if has_cap_admin {
        return true;
    }
    let auth = creds_arc.begin_authorization();
    let creds = auth.read();
    creds.has_cap(crate::process::CAP_SYS_ADMIN)
}

/// Returns `true` when the calling process holds effective POSIX
/// `CAP_SYS_ADMIN` in its *current* user namespace, or capability-table
/// `CapRights::ADMIN` in the initial (root) user namespace.
///
/// Matches Linux `ns_capable(current_user_ns(), CAP_SYS_ADMIN)` used by
/// `create_new_namespaces()` for `unshare(2)` / `clone(2)` / `clone3(2)` (#468).
pub(super) fn caller_has_current_ns_admin() -> bool {
    let Some(pid) = current_pid() else {
        return false;
    };
    let Some(proc_arc) = get_process(pid) else {
        return false;
    };
    let (creds_arc, has_root_cap_admin) = {
        let proc = proc_arc.lock();
        (
            proc.shared_credentials(),
            proc.user_ns.is_root() && proc.has_cap_rights(cap::CapRights::ADMIN),
        )
    };
    if has_root_cap_admin {
        return true;
    }
    let auth = creds_arc.begin_authorization();
    let creds = auth.read();
    creds.has_cap(crate::process::CAP_SYS_ADMIN)
}

/// Check if `target` is a strict descendant of `ancestor` in the user namespace tree.
fn user_ns_is_strict_descendant(
    ancestor: &Arc<crate::user_namespace::UserNamespace>,
    target: &Arc<crate::user_namespace::UserNamespace>,
) -> bool {
    let mut cursor = target.parent();
    while let Some(ns) = cursor {
        if Arc::ptr_eq(&ns, ancestor) {
            return true;
        }
        cursor = ns.parent();
    }
    false
}

/// Translate `creds` from `source_ns` into `target_ns`, respecting inherited
/// `dac_origins` and failing closed if any UID/GID has no representation in
/// `target_ns`. Preserves the underlying host real UID across namespace entry.
fn translate_credentials_for_user_ns(
    creds: &crate::process::Credentials,
    source_ns: &crate::user_namespace::UserNamespace,
    target_ns: &crate::user_namespace::UserNamespace,
) -> Result<crate::process::Credentials, SyscallError> {
    let map_host_uid = |host: Option<u32>| -> Result<u32, SyscallError> {
        host.and_then(|h| target_ns.map_uid_to_ns(h))
            .ok_or(SyscallError::EPERM)
    };
    let map_host_gid = |host: Option<u32>| -> Result<u32, SyscallError> {
        host.and_then(|h| target_ns.map_gid_to_ns(h))
            .ok_or(SyscallError::EPERM)
    };
    let (host_ruid, host_rgid) = creds.host_real_ids(source_ns);
    let (host_euid, host_egid) = creds.host_effective_ids(source_ns);
    let (host_suid, host_sgid) = creds.host_saved_ids(source_ns);
    let (host_fsuid, host_fsgid) = creds.host_fs_ids(source_ns);
    let mut groups = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    if !creds.supplementary_groups.is_empty() {
        groups
            .try_reserve(creds.supplementary_groups.len())
            .map_err(|_| SyscallError::ENOMEM)?;
        for &g in creds.supplementary_groups.iter() {
            let host_g = creds.host_group(source_ns, g);
            groups
                .try_push(map_host_gid(host_g)?)
                .map_err(|_| SyscallError::ENOMEM)?;
        }
    }
    Ok(crate::process::Credentials {
        uid: map_host_uid(host_ruid)?,
        gid: map_host_gid(host_rgid)?,
        euid: map_host_uid(host_euid)?,
        egid: map_host_gid(host_egid)?,
        suid: map_host_uid(host_suid)?,
        sgid: map_host_gid(host_sgid)?,
        fsuid: map_host_uid(host_fsuid)?,
        fsgid: map_host_gid(host_fsgid)?,
        cap_effective: creds.cap_effective,
        cap_permitted: creds.cap_permitted,
        cap_inheritable: creds.cap_inheritable,
        cap_bounding: creds.cap_bounding,
        cap_ambient: creds.cap_ambient,
        keepcaps: creds.keepcaps,
        supplementary_groups: groups,
        dac_origins: Default::default(),
    })
}

/// sys_unshare - Unshare namespaces for the current process
///
/// Supports `CLONE_NEWPID`, `CLONE_NEWNS`, `CLONE_NEWUTS`, `CLONE_NEWIPC`,
/// `CLONE_NEWNET`, `CLONE_NEWCGROUP`, `CLONE_NEWUSER`, `CLONE_FS`, and
/// `CLONE_SYSVSEM`. A standalone `CLONE_FILES` splits the descriptor table.
///
/// All requested namespaces are prepared and validated before acquiring the
/// process table lock, and committed atomically in a single publication step.
/// Displaced namespace Arcs are dropped outside every lock.
pub(super) fn sys_unshare(flags: u64) -> SyscallResult {
    let supported = CLONE_NEWPID
        | CLONE_NEWNS
        | CLONE_NEWUTS
        | CLONE_NEWIPC
        | CLONE_NEWNET
        | CLONE_NEWCGROUP
        | CLONE_NEWUSER
        | crate::CLONE_NEWTIME
        | CLONE_FS
        | CLONE_SYSVSEM;
    let unsupported = flags & !supported;

    if unsupported != 0 && flags != CLONE_FILES {
        kprintln!("[sys_unshare] Unsupported flags: 0x{:x}", unsupported);
        return Err(SyscallError::EINVAL);
    }

    if flags == 0 {
        return Ok(0);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;

    // Invoke the dedicated task-level LSM hook before any cap check or mutation.
    {
        let ctx = {
            let proc = proc_arc.lock();
            lsm_process_ctx_from(&proc)?
        };
        if lsm::hook_task_unshare(&ctx, flags).is_err() {
            return Err(SyscallError::EPERM);
        }
    }

    // Run the same fallible table split as CLOSE_RANGE_UNSHARE, after
    // the LSM hook. Mixed requests would need a joint namespace commit.
    if flags == CLONE_FILES {
        unshare_files(&proc_arc, None)?;
        return Ok(0);
    }

    // Privilege gate: CLONE_NEWUSER does not require CAP_SYS_ADMIN (and when
    // combined with other CLONE_NEW* flags, matches Linux/sys_clone by creating
    // the child user namespace first). CLONE_FS/CLONE_SYSVSEM alone do not
    // require privilege.
    let privileged_ns_mask = CLONE_NEWPID
        | CLONE_NEWNS
        | CLONE_NEWUTS
        | CLONE_NEWIPC
        | CLONE_NEWNET
        | CLONE_NEWCGROUP
        | crate::CLONE_NEWTIME;
    let creating_user_ns = flags & CLONE_NEWUSER != 0;
    if (flags & privileged_ns_mask) != 0 && !creating_user_ns && !caller_has_current_ns_admin() {
        kprintln!("[sys_unshare] permission denied: requires CAP_SYS_ADMIN in current userns");
        return Err(SyscallError::EPERM);
    }

    // Snapshot every source under one PCB lock.
    let (
        tgid,
        cgroup_id,
        current_pid_children_ns,
        current_mount_ns,
        current_uts_ns,
        current_ipc_ns,
        current_net_ns,
        current_cgroup_ns,
        current_user_ns,
        current_time_children_ns,
        fs_context,
        fs_umask,
        fs_shared,
        initial_live_threads,
    ) = {
        let proc = proc_arc.lock();
        let (fs_state, umask) = proc.fs.snapshot();
        (
            proc.tgid,
            proc.cgroup_id,
            proc.pid_ns_for_children.clone(),
            proc.mount_ns.clone(),
            proc.uts_ns.clone(),
            proc.ipc_ns.clone(),
            proc.net_ns.clone(),
            proc.cgroup_ns.clone(),
            proc.user_ns.clone(),
            proc.time_ns_for_children.clone(),
            fs_state,
            umask,
            Arc::strong_count(&proc.fs) > 1,
            proc.thread_group.live(),
        )
    };

    // Chrooted processes may not create a new user namespace (Linux create_user_ns).
    if creating_user_ns && fs_context.chrooted {
        return Err(SyscallError::EPERM);
    }

    // Single-threaded contract for CLONE_NEWNS and CLONE_NEWUSER.
    let requires_single_thread = (flags & (CLONE_NEWNS | CLONE_NEWUSER)) != 0;
    if requires_single_thread {
        if let Err(err) = ensure_single_live_thread(initial_live_threads) {
            if err == SyscallError::EINVAL {
                kprintln!(
                    "[sys_unshare] CLONE_NEWNS/CLONE_NEWUSER denied: thread group has {} threads (must be 1)",
                    initial_live_threads
                );
            }
            return Err(err);
        }
    }

    // PREPARE phase: construct all requested namespaces before locking PROCESS_TABLE.
    // Prepare CLONE_NEWUSER first so any accompanying CLONE_NEW* records and
    // charges the newly created user namespace as its owner (matching Linux unshare).
    // Linux `create_user_ns()`: require the creator's `(euid, egid)` to be mapped
    // in `current_user_ns` (`EPERM` if unmapped) and read credentials outside the
    // PCB lock via `begin_authorization()` so write contention never drops owner IDs.
    // Snapshot the caller's effective host UID ONCE via `begin_authorization()`
    // before preparing any namespace so every namespace created by a multi-flag
    // `unshare` charges the exact same creator UID without re-reading
    // credentials or falling back on lock contention.
    let mut user_cred_source = None;
    let mut prepared_nproc_plan: Option<crate::process::NprocRebindPlan> = None;
    let (creator_host_uid, user_ns_prep) = {
        let (creds_arc, group) = {
            let p = proc_arc.lock();
            (p.shared_credentials(), Arc::clone(&p.thread_group))
        };
        let rlim_nproc = group.rlimit_nproc_cur();
        let auth = creds_arc.begin_authorization();
        let c = auth.read();
        if creating_user_ns {
            user_cred_source = Some((Arc::clone(&creds_arc), creds_arc.generation()));
            let owner = c
                .namespace_owner(&current_user_ns)
                .ok_or(SyscallError::EPERM)?;
            let host_euid = current_user_ns
                .map_uid_from_ns(owner.0)
                .ok_or(SyscallError::EPERM)?;
            let host_ruid = c
                .host_real_ids(&current_user_ns)
                .0
                .ok_or(SyscallError::EPERM)?;
            let nproc_limit =
                crate::process::enforced_nproc_rlimit(&c, &current_user_ns, rlim_nproc);
            (host_euid, Some((owner, host_ruid, nproc_limit, group)))
        } else {
            let host_uid = c.host_effective_ids(&current_user_ns).0.unwrap_or(u32::MAX);
            (host_uid, None)
        }
    };
    let prepared_user_ns = if let Some((
        (owner_euid, owner_egid),
        host_ruid,
        parent_nproc_limit,
        group,
    )) = user_ns_prep
    {
        let new_ns = crate::user_namespace::clone_user_namespace_with_owner_and_nproc(
            current_user_ns.clone(),
            Some((owner_euid, owner_egid)),
            Some(creator_host_uid),
            Some(host_ruid),
            parent_nproc_limit,
        )
        .map_err(|e| match e {
            crate::user_namespace::UserNsError::MaxDepthExceeded
            | crate::user_namespace::UserNsError::MaxNamespaces
            | crate::user_namespace::UserNsError::NamespaceIdOverflow => SyscallError::ENOSPC,
            _ => SyscallError::ENOMEM,
        })?;
        prepared_nproc_plan = Some(crate::process::NprocRebindPlan::prepare_namespace_change(
            &group, &new_ns, host_ruid,
        )?);
        Some(new_ns)
    } else {
        None
    };

    let effective_owner_user_ns = prepared_user_ns.as_ref().unwrap_or(&current_user_ns);

    let (prepared_pid_ns, publication_sources) = if flags & CLONE_NEWPID != 0 {
        let sources = crate::pid_namespace::PidPublicationSources::from_leaf(Arc::clone(
            &current_pid_children_ns,
        ))
        .ok_or(SyscallError::EAGAIN)?;
        let new_ns = crate::pid_namespace::PidNamespace::new_child_in_user_ns(
            current_pid_children_ns.clone(),
            effective_owner_user_ns,
            creator_host_uid,
        )
        .map_err(|e| {
            klog_ratelimited!(
                Error,
                "[sys_unshare] Failed to prepare PID namespace: {:?}",
                e
            );
            match e {
                crate::pid_namespace::PidNamespaceError::MaxDepthExceeded
                | crate::pid_namespace::PidNamespaceError::MaxNamespaces
                | crate::pid_namespace::PidNamespaceError::NamespaceIdOverflow => {
                    SyscallError::ENOSPC
                }
                crate::pid_namespace::PidNamespaceError::NamespaceShuttingDown => {
                    SyscallError::EAGAIN
                }
                _ => SyscallError::ENOMEM,
            }
        })?;
        (Some(new_ns), Some(sources))
    } else {
        (None, None)
    };

    let (prepared_mount_ns, mut prepared_mount_table_guard, mut prepared_fs, binding_permit) =
        if flags & CLONE_NEWNS != 0 {
            let owner_user_ns = prepared_user_ns
                .as_ref()
                .unwrap_or(&current_user_ns)
                .clone();
            let new_ns = crate::mount_namespace::clone_namespace_with_owner_and_creator(
                current_mount_ns.clone(),
                owner_user_ns,
                creator_host_uid,
            )
            .map_err(|e| {
                klog_ratelimited!(
                    Error,
                    "[sys_unshare] Failed to prepare mount namespace: {:?}",
                    e
                );
                match e {
                    crate::mount_namespace::MountNsError::MaxDepthExceeded
                    | crate::mount_namespace::MountNsError::MaxCountExceeded => {
                        SyscallError::ENOSPC
                    }
                    crate::mount_namespace::MountNsError::NamespaceShuttingDown => {
                        SyscallError::EAGAIN
                    }
                    _ => SyscallError::ENOMEM,
                }
            })?;

            materialize_namespace(&current_mount_ns)?;
            materialize_namespace(&new_ns)?;
            let guard = PreparedMountTableGuard {
                ns: Arc::clone(&new_ns),
                armed: true,
            };
            let bindings = (crate::fs_context::callbacks()?.namespace_bindings)(
                &current_mount_ns,
                &new_ns,
                &fs_context,
            )?;
            let new_fs_handle = Arc::try_new(crate::fs_context::FsContextHandle::new(
                bindings.state,
                fs_umask,
            ))
            .map_err(|_| SyscallError::ENOMEM)?;
            (
                Some(new_ns),
                Some(guard),
                Some(new_fs_handle),
                Some(bindings.permit),
            )
        } else if (flags & (CLONE_FS | CLONE_NEWUSER)) != 0 && fs_shared {
            // Linux unshare(CLONE_NEWUSER) implicitly unshares CLONE_FS.
            let new_fs_handle = Arc::try_new(crate::fs_context::FsContextHandle::new(
                fs_context.clone(),
                fs_umask,
            ))
            .map_err(|_| SyscallError::ENOMEM)?;
            (None, None, Some(new_fs_handle), None)
        } else {
            (None, None, None, None)
        };

    let prepared_uts_ns = if flags & CLONE_NEWUTS != 0 {
        Some(
            crate::uts_namespace::clone_uts_namespace_in_user_ns(
                current_uts_ns.clone(),
                effective_owner_user_ns,
                creator_host_uid,
            )
            .map_err(|e| match e {
                crate::uts_namespace::UtsNsError::MaxDepthExceeded
                | crate::uts_namespace::UtsNsError::MaxNamespaces
                | crate::uts_namespace::UtsNsError::NamespaceIdOverflow => SyscallError::ENOSPC,
                crate::uts_namespace::UtsNsError::OutOfMemory => SyscallError::ENOMEM,
            })?,
        )
    } else {
        None
    };

    let prepared_ipc_ns = if flags & CLONE_NEWIPC != 0 {
        Some(
            crate::ipc_namespace::clone_ipc_namespace_in_user_ns(
                current_ipc_ns.clone(),
                effective_owner_user_ns,
                creator_host_uid,
            )
            .map_err(|e| match e {
                crate::ipc_namespace::IpcNsError::MaxDepthExceeded
                | crate::ipc_namespace::IpcNsError::MaxNamespaces
                | crate::ipc_namespace::IpcNsError::NamespaceIdOverflow => SyscallError::ENOSPC,
                _ => SyscallError::ENOMEM,
            })?,
        )
    } else {
        None
    };

    let prepared_net_ns = if flags & CLONE_NEWNET != 0 {
        let owner_user_ns = prepared_user_ns
            .as_ref()
            .unwrap_or(&current_user_ns)
            .clone();
        Some(
            crate::net_namespace::clone_net_namespace_in_user_ns_with_creator(
                current_net_ns.clone(),
                owner_user_ns,
                creator_host_uid,
            )
            .map_err(|e| match e {
                crate::net_namespace::NetNsError::MaxDepthExceeded
                | crate::net_namespace::NetNsError::MaxNamespaces
                | crate::net_namespace::NetNsError::NamespaceIdOverflow => SyscallError::ENOSPC,
                _ => SyscallError::ENOMEM,
            })?,
        )
    } else {
        None
    };

    let prepared_cgroup_ns = if flags & CLONE_NEWCGROUP != 0 {
        Some(
            crate::cgroup_namespace::clone_cgroup_namespace_in_user_ns(
                current_cgroup_ns.clone(),
                cgroup_id,
                effective_owner_user_ns,
                creator_host_uid,
            )
            .map_err(|e| match e {
                crate::cgroup_namespace::CgroupNsError::MaxDepthExceeded
                | crate::cgroup_namespace::CgroupNsError::MaxNamespaces
                | crate::cgroup_namespace::CgroupNsError::NamespaceIdOverflow => {
                    SyscallError::ENOSPC
                }
                crate::cgroup_namespace::CgroupNsError::OutOfMemory => SyscallError::ENOMEM,
            })?,
        )
    } else {
        None
    };

    let prepared_time_ns = if flags & crate::CLONE_NEWTIME != 0 {
        let owner_user_ns = prepared_user_ns
            .as_ref()
            .unwrap_or(&current_user_ns)
            .clone();
        Some(
            crate::time_namespace::clone_time_namespace_with_owner_and_creator(
                current_time_children_ns.clone(),
                owner_user_ns,
                creator_host_uid,
            )
            .map_err(|e| match e {
                crate::time_namespace::TimeNsError::MaxDepthExceeded
                | crate::time_namespace::TimeNsError::MaxNamespaces
                | crate::time_namespace::TimeNsError::NamespaceIdOverflow => SyscallError::ENOSPC,
                crate::time_namespace::TimeNsError::OutOfMemory => SyscallError::ENOMEM,
            })?,
        )
    } else {
        None
    };

    struct DisplacedUnshare {
        pid_children: Option<crate::pid_namespace::PidNamespaceArc>,
        mount: Option<Arc<crate::mount_namespace::MountNamespace>>,
        mount_children: Option<Arc<crate::mount_namespace::MountNamespace>>,
        uts: Option<Arc<crate::uts_namespace::UtsNamespace>>,
        ipc: Option<Arc<crate::ipc_namespace::IpcNamespace>>,
        ipc_children: Option<Arc<crate::ipc_namespace::IpcNamespace>>,
        net: Option<Arc<crate::net_namespace::NetNamespace>>,
        net_children: Option<Arc<crate::net_namespace::NetNamespace>>,
        cgroup: Option<Arc<crate::cgroup_namespace::CgroupNamespace>>,
        user: Option<Arc<crate::user_namespace::UserNamespace>>,
        user_children: Option<Arc<crate::user_namespace::UserNamespace>>,
        nproc: Option<crate::process::NprocDisplaced>,
        session_keyring: i32,
        time_children: Option<Arc<crate::time_namespace::TimeNamespace>>,
        fs: Option<Arc<crate::fs_context::FsContextHandle>>,
    }

    // COMMIT: PID lifecycle source -> PROCESS_TABLE (read) -> PCB canonical lock order.
    // Holding `PROCESS_TABLE.read()` serializes against concurrent
    // `clone(CLONE_THREAD)` publication (`PROCESS_TABLE.lock()` +
    // `ThreadGroup::join_locked()`) without taking the exclusive global write
    // lock or scanning/locking unrelated processes.
    let mut publish = || -> Result<DisplacedUnshare, SyscallError> {
        let table = crate::process::PROCESS_TABLE.read();
        let live_slot = table
            .get(pid)
            .and_then(Option::as_ref)
            .is_some_and(|entry| Arc::ptr_eq(entry, &proc_arc));
        if !live_slot {
            return Err(SyscallError::ESRCH);
        }
        let mut proc = proc_arc.lock();
        if requires_single_thread {
            ensure_single_live_thread(proc.thread_group.live())?;
        }
        let pid_source_changed = prepared_pid_ns.is_some()
            && !Arc::ptr_eq(&proc.pid_ns_for_children, &current_pid_children_ns);
        let mount_source_changed = prepared_mount_ns.is_some()
            && (!Arc::ptr_eq(&proc.mount_ns, &current_mount_ns) || !proc.fs.matches(&fs_context));
        let fs_only_changed =
            prepared_mount_ns.is_none() && prepared_fs.is_some() && !proc.fs.matches(&fs_context);
        let uts_source_changed =
            prepared_uts_ns.is_some() && !Arc::ptr_eq(&proc.uts_ns, &current_uts_ns);
        let ipc_source_changed =
            prepared_ipc_ns.is_some() && !Arc::ptr_eq(&proc.ipc_ns, &current_ipc_ns);
        let net_source_changed =
            prepared_net_ns.is_some() && !Arc::ptr_eq(&proc.net_ns, &current_net_ns);
        let cgroup_source_changed = prepared_cgroup_ns.is_some()
            && (!Arc::ptr_eq(&proc.cgroup_ns, &current_cgroup_ns) || proc.cgroup_id != cgroup_id);
        let user_source_changed =
            prepared_user_ns.is_some() && !Arc::ptr_eq(&proc.user_ns, &current_user_ns);
        let time_source_changed = prepared_time_ns.is_some()
            && !Arc::ptr_eq(&proc.time_ns_for_children, &current_time_children_ns);

        if proc.tgid != tgid
            || pid_source_changed
            || mount_source_changed
            || fs_only_changed
            || uts_source_changed
            || ipc_source_changed
            || net_source_changed
            || cgroup_source_changed
            || user_source_changed
            || time_source_changed
        {
            return Err(SyscallError::EAGAIN);
        }
        if creating_user_ns && proc.fs.is_chrooted() {
            return Err(SyscallError::EPERM);
        }
        if creating_user_ns && prepared_fs.is_none() && Arc::strong_count(&proc.fs) > 1 {
            return Err(SyscallError::EAGAIN);
        }

        // Last fallible step. The single-thread check and PCB lock keep
        // credential inheritance and namespace publication together.
        if let Some((source, generation)) = &user_cred_source {
            validate_unshare_user_cred_inheritance_locked(
                &proc,
                &current_user_ns,
                source,
                *generation,
            )?;
        }

        let mut displaced = DisplacedUnshare {
            pid_children: None,
            mount: None,
            mount_children: None,
            uts: None,
            ipc: None,
            ipc_children: None,
            net: None,
            net_children: None,
            cgroup: None,
            user: None,
            user_children: None,
            nproc: None,
            session_keyring: 0,
            time_children: None,
            fs: None,
        };

        if let Some(ref new_ns) = prepared_pid_ns {
            displaced.pid_children = Some(core::mem::replace(
                &mut proc.pid_ns_for_children,
                Arc::clone(new_ns),
            ));
        }
        if let Some(ref new_ns) = prepared_mount_ns {
            displaced.mount = Some(core::mem::replace(&mut proc.mount_ns, Arc::clone(new_ns)));
            displaced.mount_children = Some(core::mem::replace(
                &mut proc.mount_ns_for_children,
                Arc::clone(new_ns),
            ));
        }
        if let Some(new_fs) = prepared_fs.take() {
            let current_umask = proc.fs.umask();
            if current_umask != fs_umask {
                new_fs.set_umask(current_umask);
            }
            displaced.fs = Some(core::mem::replace(&mut proc.fs, new_fs));
            crate::process::bump_fs_ctx_mutation_seq();
        }
        if let Some(ref new_ns) = prepared_uts_ns {
            displaced.uts = Some(core::mem::replace(&mut proc.uts_ns, Arc::clone(new_ns)));
        }
        if let Some(ref new_ns) = prepared_ipc_ns {
            displaced.ipc = Some(core::mem::replace(&mut proc.ipc_ns, Arc::clone(new_ns)));
            displaced.ipc_children = Some(core::mem::replace(
                &mut proc.ipc_ns_for_children,
                Arc::clone(new_ns),
            ));
        }
        if let Some(ref new_ns) = prepared_net_ns {
            displaced.net = Some(core::mem::replace(&mut proc.net_ns, Arc::clone(new_ns)));
            displaced.net_children = Some(core::mem::replace(
                &mut proc.net_ns_for_children,
                Arc::clone(new_ns),
            ));
        }
        if let Some(ref new_ns) = prepared_cgroup_ns {
            displaced.cgroup = Some(core::mem::replace(&mut proc.cgroup_ns, Arc::clone(new_ns)));
        }
        if let Some(ref new_ns) = prepared_user_ns {
            let (old_user, old_user_children, old_nproc, old_keyring) =
                commit_unshare_user_ns_locked(&mut proc, new_ns, &mut prepared_nproc_plan);
            displaced.user = Some(old_user);
            displaced.user_children = Some(old_user_children);
            displaced.nproc = old_nproc;
            displaced.session_keyring = old_keyring;
        }
        if let Some(ref new_ns) = prepared_time_ns {
            // Linux time_namespaces(7): unshare(CLONE_NEWTIME) changes only
            // `time_ns_for_children` so caller can configure `timens_offsets`
            // before spawning the first child process.
            displaced.time_children = Some(core::mem::replace(
                &mut proc.time_ns_for_children,
                Arc::clone(new_ns),
            ));
        }
        crate::process::bump_syscall_slow_event_seq();
        Ok(displaced)
    };

    let displaced = if let Some(ref sources) = publication_sources {
        sources
            .with_live_publication(publish)
            .map_err(|_| SyscallError::EAGAIN)??
    } else {
        publish()?
    };

    if let Some(guard) = prepared_mount_table_guard.as_mut() {
        guard.commit();
    }
    drop(binding_permit);
    let displaced_user_ns_id = displaced.user.as_ref().map(|ns| ns.id().raw());
    let displaced_session_keyring = displaced.session_keyring;
    drop(displaced);
    if let Some(old_user_ns_id) = displaced_user_ns_id {
        crate::syscall::cleanup_process_keyrings(
            pid,
            tgid,
            true,
            old_user_ns_id,
            displaced_session_keyring,
        );
    }

    let emit_ns_audit = |ns_id: u64, ns_type: u64, parent_id: u64| {
        let _ = audit::emit(
            AuditKind::Process,
            AuditOutcome::Success,
            get_audit_subject(),
            AuditObject::Namespace {
                ns_id,
                ns_type: ns_type as u32,
                parent_id,
            },
            &[272, flags, ns_type],
            0,
            crate::time::current_timestamp_ms(),
        );
    };

    if let Some(new_ns) = prepared_pid_ns {
        let parent_id = new_ns.parent().map(|p| p.id().raw()).unwrap_or(0);
        emit_ns_audit(new_ns.id().raw(), CLONE_NEWPID, parent_id);
    }
    if let Some(new_ns) = prepared_mount_ns {
        let parent_id = new_ns.parent().map(|p| p.id().raw()).unwrap_or(0);
        emit_ns_audit(new_ns.id().raw(), CLONE_NEWNS, parent_id);
    }
    if let Some(new_ns) = prepared_uts_ns {
        let parent_id = new_ns.parent().map(|p| p.id().raw()).unwrap_or(0);
        emit_ns_audit(new_ns.id().raw(), CLONE_NEWUTS, parent_id);
    }
    if let Some(new_ns) = prepared_ipc_ns {
        let parent_id = new_ns.parent().map(|p| p.id().raw()).unwrap_or(0);
        emit_ns_audit(new_ns.id().raw(), CLONE_NEWIPC, parent_id);
    }
    if let Some(new_ns) = prepared_net_ns {
        let parent_id = new_ns.parent().map(|p| p.id().raw()).unwrap_or(0);
        emit_ns_audit(new_ns.id().raw(), CLONE_NEWNET, parent_id);
    }
    if let Some(new_ns) = prepared_cgroup_ns {
        let parent_id = new_ns.parent().map(|p| p.id().raw()).unwrap_or(0);
        emit_ns_audit(new_ns.id().raw(), CLONE_NEWCGROUP, parent_id);
    }
    if let Some(new_ns) = prepared_user_ns {
        let parent_id = new_ns.parent().map(|p| p.id().raw()).unwrap_or(0);
        emit_ns_audit(new_ns.id().raw(), CLONE_NEWUSER, parent_id);
    }
    if let Some(new_ns) = prepared_time_ns {
        let parent_id = new_ns.parent().map(|p| p.id().raw()).unwrap_or(0);
        emit_ns_audit(new_ns.id().raw(), crate::CLONE_NEWTIME, parent_id);
    }

    Ok(0)
}

/// Resolved target namespace from a `/proc/<pid>/ns/<type>` descriptor.
enum SetnsTarget {
    Mount(Arc<crate::mount_namespace::MountNamespace>),
    Uts(Arc<crate::uts_namespace::UtsNamespace>),
    Ipc(Arc<crate::ipc_namespace::IpcNamespace>),
    Net(Arc<crate::net_namespace::NetNamespace>),
    Pid(crate::pid_namespace::PidNamespaceArc),
    Cgroup(Arc<crate::cgroup_namespace::CgroupNamespace>),
    User(Arc<crate::user_namespace::UserNamespace>),
    Time(Arc<crate::time_namespace::TimeNamespace>),
}

impl SetnsTarget {
    fn ns_type(&self) -> u64 {
        match self {
            Self::Mount(_) => CLONE_NEWNS,
            Self::Uts(_) => CLONE_NEWUTS,
            Self::Ipc(_) => CLONE_NEWIPC,
            Self::Net(_) => CLONE_NEWNET,
            Self::Pid(_) => CLONE_NEWPID,
            Self::Cgroup(_) => CLONE_NEWCGROUP,
            Self::User(_) => CLONE_NEWUSER,
            Self::Time(_) => crate::CLONE_NEWTIME,
        }
    }

    fn ns_id(&self) -> u64 {
        match self {
            Self::Mount(ns) => ns.id().raw(),
            Self::Uts(ns) => ns.id().raw(),
            Self::Ipc(ns) => ns.id().raw(),
            Self::Net(ns) => ns.id().raw(),
            Self::Pid(ns) => ns.id().raw(),
            Self::Cgroup(ns) => ns.id().raw(),
            Self::User(ns) => ns.id().raw(),
            Self::Time(ns) => ns.id().raw(),
        }
    }

    fn parent_id(&self) -> u64 {
        match self {
            Self::Mount(ns) => ns.parent().map(|p| p.id().raw()).unwrap_or(0),
            Self::Uts(ns) => ns.parent().map(|p| p.id().raw()).unwrap_or(0),
            Self::Ipc(ns) => ns.parent().map(|p| p.id().raw()).unwrap_or(0),
            Self::Net(ns) => ns.parent().map(|p| p.id().raw()).unwrap_or(0),
            Self::Pid(ns) => ns.parent().map(|p| p.id().raw()).unwrap_or(0),
            Self::Cgroup(ns) => ns.parent().map(|p| p.id().raw()).unwrap_or(0),
            Self::User(ns) => ns.parent().map(|p| p.id().raw()).unwrap_or(0),
            Self::Time(ns) => ns.parent().map(|p| p.id().raw()).unwrap_or(0),
        }
    }
}

/// Check if `target` is equal to or a descendant of `ancestor` in the PID namespace tree.
fn pid_ns_is_self_or_descendant(
    ancestor: &crate::pid_namespace::PidNamespaceArc,
    target: &crate::pid_namespace::PidNamespaceArc,
) -> bool {
    let mut cursor = Some(Arc::clone(target));
    while let Some(ns) = cursor {
        if Arc::ptr_eq(&ns, ancestor) {
            return true;
        }
        cursor = ns.parent();
    }
    false
}

/// sys_setns - Reassociate calling thread with an existing namespace.
///
/// Supports all 7 namespace types (`CLONE_NEWNS`, `CLONE_NEWUTS`, `CLONE_NEWIPC`,
/// `CLONE_NEWNET`, `CLONE_NEWPID`, `CLONE_NEWCGROUP`, `CLONE_NEWUSER`).
pub(super) fn sys_setns(fd: i32, nstype: i32) -> SyscallResult {
    let nstype_u64 = nstype as u32 as u64;
    let valid_nstype = nstype == 0
        || matches!(
            nstype_u64,
            CLONE_NEWNS
                | CLONE_NEWUTS
                | CLONE_NEWIPC
                | CLONE_NEWNET
                | CLONE_NEWPID
                | CLONE_NEWCGROUP
                | CLONE_NEWUSER
                | crate::CLONE_NEWTIME
        );
    if !valid_nstype {
        kprintln!("[sys_setns] Invalid nstype: 0x{:x}", nstype);
        return Err(SyscallError::EINVAL);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }

    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;

    // Resolve target namespace descriptor and snapshot current namespaces under one PCB lock.
    // Validate fd/nstype before privilege checks to match Linux errno precedence.
    let (
        target,
        tgid,
        current_mount_ns,
        current_user_ns,
        current_owning_pid_ns,
        fs_context,
        creds_arc,
    ) = {
        let proc = proc_arc.lock();
        let fd_entry = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        let any = fd_entry.as_any();
        let target = if let Some(ns_fd) =
            any.downcast_ref::<crate::mount_namespace::MountNamespaceFd>()
        {
            SetnsTarget::Mount(ns_fd.namespace())
        } else if let Some(ns_fd) = any.downcast_ref::<crate::uts_namespace::UtsNamespaceFd>() {
            SetnsTarget::Uts(ns_fd.namespace())
        } else if let Some(ns_fd) = any.downcast_ref::<crate::ipc_namespace::IpcNamespaceFd>() {
            SetnsTarget::Ipc(ns_fd.namespace())
        } else if let Some(ns_fd) = any.downcast_ref::<crate::net_namespace::NetNamespaceFd>() {
            SetnsTarget::Net(ns_fd.namespace())
        } else if let Some(ns_fd) = any.downcast_ref::<crate::pid_namespace::PidNamespaceFd>() {
            SetnsTarget::Pid(ns_fd.namespace())
        } else if let Some(ns_fd) = any.downcast_ref::<crate::cgroup_namespace::CgroupNamespaceFd>()
        {
            SetnsTarget::Cgroup(ns_fd.namespace())
        } else if let Some(ns_fd) = any.downcast_ref::<crate::user_namespace::UserNamespaceFd>() {
            SetnsTarget::User(ns_fd.namespace())
        } else if let Some(ns_fd) = any.downcast_ref::<crate::time_namespace::TimeNamespaceFd>() {
            SetnsTarget::Time(ns_fd.namespace())
        } else {
            kprintln!("[sys_setns] fd {} is not a namespace fd", fd);
            return Err(SyscallError::EINVAL);
        };
        let owning_pid_ns = crate::pid_namespace::owning_namespace(&proc.pid_ns_chain)
            .unwrap_or_else(|| Arc::clone(&crate::pid_namespace::ROOT_PID_NAMESPACE));
        (
            target,
            proc.tgid,
            proc.mount_ns.clone(),
            proc.user_ns.clone(),
            owning_pid_ns,
            proc.fs.state(),
            proc.shared_credentials(),
        )
    };

    if nstype != 0 && nstype_u64 != target.ns_type() {
        return Err(SyscallError::EINVAL);
    }

    // Security: Require root-user-namespace host root, CAP_SYS_ADMIN, or CapRights::ADMIN.
    if !caller_has_root_ns_admin() {
        kprintln!(
            "[sys_setns] Permission denied: requires root-namespace CAP_SYS_ADMIN or host root"
        );
        return Err(SyscallError::EPERM);
    }

    // Early type-specific validation (fail-fast before LSM / allocations).
    // Linux semantics:
    // - `CLONE_NEWUSER` (`userns_install`) requires a single-threaded process AND unshared `fs`.
    // - `CLONE_NEWNS` (`mntns_install`) only requires unshared `fs` (`current->fs->users == 1`),
    //   allowing a multi-threaded caller (e.g. Go `runc` mount-source thread) that called
    //   `unshare(CLONE_FS)` to join a mount namespace.
    let requires_single_thread = matches!(target, SetnsTarget::User(_));
    let requires_unshared_fs = matches!(target, SetnsTarget::Mount(_) | SetnsTarget::User(_));
    if requires_single_thread || requires_unshared_fs {
        let (live_threads, fs_shared) = {
            let proc = proc_arc.lock();
            (proc.thread_group.live(), Arc::strong_count(&proc.fs) > 1)
        };
        if requires_single_thread {
            ensure_single_live_thread(live_threads)?;
        }
        if requires_unshared_fs && fs_shared {
            return Err(SyscallError::EINVAL);
        }
    }
    let mut prepared_user_creds_reservation: Option<mm::heap_admission::HeapReservation> = None;
    let mut prepared_user_creds: Option<Arc<crate::process::SharedCredentials>> = None;
    let mut prepared_nproc_plan: Option<crate::process::NprocRebindPlan> = None;
    let mut expected_cred_gen = 0u64;
    if let SetnsTarget::User(ref target_user_ns) = target {
        if fs_context.chrooted {
            return Err(SyscallError::EPERM);
        }
        if Arc::ptr_eq(&current_user_ns, target_user_ns) {
            return Err(SyscallError::EINVAL);
        }
        if !user_ns_is_strict_descendant(&current_user_ns, target_user_ns) {
            return Err(SyscallError::EPERM);
        }
        let group = Arc::clone(&proc_arc.lock().thread_group);
        let (translated, host_ruid) = {
            let auth = creds_arc.begin_authorization();
            expected_cred_gen = creds_arc.generation();
            let cur_creds = auth.read();
            let host_ruid = cur_creds
                .host_real_ids(&current_user_ns)
                .0
                .ok_or(SyscallError::EPERM)?;
            let translated =
                translate_credentials_for_user_ns(&cur_creds, &current_user_ns, target_user_ns)?;
            debug_assert_eq!(
                translated.host_real_ids(target_user_ns).0,
                Some(host_ruid),
                "setns(CLONE_NEWUSER) credential translation must preserve host real UID"
            );
            (translated, host_ruid)
        };
        let cred_bytes = mm::arc_charge_bytes::<crate::process::SharedCredentials>()
            .map_err(|_| SyscallError::ENOMEM)?;
        let cred_res = mm::try_reserve_heap(mm::HeapClass::CoreProcess, cred_bytes)
            .map_err(|_| SyscallError::ENOMEM)?;
        let new_creds = Arc::try_new(crate::process::SharedCredentials::new(translated))
            .map_err(|_| SyscallError::ENOMEM)?;
        prepared_nproc_plan = Some(crate::process::NprocRebindPlan::prepare_namespace_change(
            &group,
            target_user_ns,
            host_ruid,
        )?);
        prepared_user_creds_reservation = Some(cred_res);
        prepared_user_creds = Some(new_creds);
    }
    if let SetnsTarget::Pid(ref target_pid_ns) = target {
        if !pid_ns_is_self_or_descendant(&current_owning_pid_ns, target_pid_ns) {
            return Err(SyscallError::EINVAL);
        }
        if target_pid_ns.is_shutting_down() {
            return Err(SyscallError::ENOMEM);
        }
    }

    // Invoke task-level LSM mediation before namespace mutation.
    {
        let ctx = {
            let proc = proc_arc.lock();
            lsm_process_ctx_from(&proc)?
        };
        if lsm::hook_task_setns(&ctx, target.ns_type(), target.ns_id()).is_err() {
            return Err(SyscallError::EPERM);
        }
    }

    // Prepare mount namespace filesystem rebinding if joining a mount namespace.
    let (binding_permit, mut prepared_fs) = if let SetnsTarget::Mount(ref target_ns) = target {
        let bindings = (crate::fs_context::callbacks()?.namespace_bindings)(
            &current_mount_ns,
            target_ns,
            &fs_context,
        )?;
        (Some(bindings.permit), Some(bindings.state))
    } else {
        (None, None)
    };

    // Prepare PID publication guard if joining a PID namespace (canonical lock
    // order: PID source -> PROCESS_TABLE -> PCB).
    let pid_sources = if let SetnsTarget::Pid(ref target_pid_ns) = target {
        Some(
            crate::pid_namespace::PidPublicationSources::from_leaf(Arc::clone(target_pid_ns))
                .ok_or(SyscallError::EINVAL)?,
        )
    } else {
        None
    };

    enum DisplacedSetns {
        Mount(
            Arc<crate::mount_namespace::MountNamespace>,
            Arc<crate::mount_namespace::MountNamespace>,
            crate::fs_context::FsContextState,
        ),
        Uts(Arc<crate::uts_namespace::UtsNamespace>),
        Ipc(
            Arc<crate::ipc_namespace::IpcNamespace>,
            Arc<crate::ipc_namespace::IpcNamespace>,
        ),
        Net(
            Arc<crate::net_namespace::NetNamespace>,
            Arc<crate::net_namespace::NetNamespace>,
        ),
        Pid(crate::pid_namespace::PidNamespaceArc),
        Cgroup(Arc<crate::cgroup_namespace::CgroupNamespace>),
        User(
            Arc<crate::user_namespace::UserNamespace>,
            Arc<crate::user_namespace::UserNamespace>,
            Arc<crate::process::SharedCredentials>,
            Option<crate::process::NprocDisplaced>,
        ),
        Time(Arc<crate::time_namespace::TimeNamespace>),
    }

    let mut old_ns_id = 0u64;
    let mut displaced_session_keyring = 0i32;

    let displaced = if requires_unshared_fs {
        const TXN_MAX_RETRIES: usize = 64;
        let mut last_result = None;
        for _ in 0..TXN_MAX_RETRIES {
            let res = crate::process::with_process_registry_txn(|txn| {
                if !txn.contains(pid) {
                    return Ok(Err(SyscallError::ESRCH));
                }
                let mut proc = txn.try_lock_process(pid)?;

                if requires_single_thread {
                    if let Err(err) = ensure_single_live_thread(proc.thread_group.live()) {
                        return Ok(Err(err));
                    }
                }
                if Arc::strong_count(&proc.fs) > 1 {
                    return Ok(Err(SyscallError::EINVAL));
                }
                if proc.tgid != tgid {
                    return Ok(Err(SyscallError::EAGAIN));
                }

                let displaced = match &target {
                    SetnsTarget::Mount(target_ns) => {
                        if !Arc::ptr_eq(&proc.mount_ns, &current_mount_ns) {
                            return Ok(Err(SyscallError::EAGAIN));
                        }
                        let displaced_fs = match proc.fs.replace_if_matches(
                            &fs_context,
                            prepared_fs.take().expect("prepared setns filesystem state"),
                        ) {
                            Ok(displaced) => displaced,
                            Err(rejected) => {
                                prepared_fs = Some(rejected);
                                return Ok(Err(SyscallError::EAGAIN));
                            }
                        };
                        old_ns_id = proc.mount_ns.id().raw();
                        let displaced_self =
                            core::mem::replace(&mut proc.mount_ns, Arc::clone(target_ns));
                        let displaced_children = core::mem::replace(
                            &mut proc.mount_ns_for_children,
                            Arc::clone(target_ns),
                        );
                        crate::process::bump_fs_ctx_mutation_seq();
                        DisplacedSetns::Mount(displaced_self, displaced_children, displaced_fs)
                    }
                    SetnsTarget::User(target_ns) => {
                        if proc.fs.is_chrooted() {
                            return Ok(Err(SyscallError::EPERM));
                        }
                        if !Arc::ptr_eq(&proc.user_ns, &current_user_ns)
                            || !Arc::ptr_eq(&proc.shared_credentials(), &creds_arc)
                            || proc.cred_generation() != expected_cred_gen
                        {
                            return Ok(Err(SyscallError::EAGAIN));
                        }
                        // Honor `with_process_registry_txn`'s try-only locking contract:
                        // commit the prepared NPROC transfer strictly via `try_lock()`
                        // BEFORE mutating any PCB field so contention retries cleanly
                        // without partial mutation or blocking under `PROCESS_TABLE`.
                        let displaced_nproc = match prepared_nproc_plan.as_mut() {
                            Some(plan) => Some(
                                plan.try_commit_namespace_only()
                                    .map_err(|()| crate::process::RegistryTxnError::Contention)?,
                            ),
                            None => None,
                        };
                        let _ = prepared_nproc_plan.take();
                        let next_creds = prepared_user_creds
                            .take()
                            .expect("prepared translated credentials");
                        old_ns_id = proc.user_ns.id().raw();
                        displaced_session_keyring =
                            core::mem::replace(&mut proc.session_keyring, 0);
                        let displaced_self =
                            core::mem::replace(&mut proc.user_ns, Arc::clone(target_ns));
                        let displaced_children = core::mem::replace(
                            &mut proc.user_ns_for_children,
                            Arc::clone(target_ns),
                        );
                        let displaced_creds = proc.replace_credentials_arc(next_creds);
                        crate::process::bump_fs_ctx_mutation_seq();
                        DisplacedSetns::User(
                            displaced_self,
                            displaced_children,
                            displaced_creds,
                            displaced_nproc,
                        )
                    }
                    _ => unreachable!("single-thread setns target mismatch"),
                };
                crate::process::bump_syscall_slow_event_seq();
                Ok(Ok(displaced))
            });
            match res {
                Ok(outcome) => {
                    last_result = Some(outcome);
                    break;
                }
                Err(_) => core::hint::spin_loop(),
            }
        }
        match last_result {
            Some(Ok(displaced)) => displaced,
            Some(Err(err)) => return Err(err),
            None => return Err(SyscallError::EAGAIN),
        }
    } else {
        let mut publish_direct = || -> Result<DisplacedSetns, SyscallError> {
            let table = crate::process::PROCESS_TABLE.read();
            let live_slot = table
                .get(pid)
                .and_then(Option::as_ref)
                .is_some_and(|entry| Arc::ptr_eq(entry, &proc_arc));
            if !live_slot {
                return Err(SyscallError::ESRCH);
            }
            let mut proc = proc_arc.lock();
            if proc.tgid != tgid {
                return Err(SyscallError::EAGAIN);
            }
            let displaced = match &target {
                SetnsTarget::Uts(target_ns) => {
                    old_ns_id = proc.uts_ns.id().raw();
                    let displaced_self =
                        core::mem::replace(&mut proc.uts_ns, Arc::clone(target_ns));
                    DisplacedSetns::Uts(displaced_self)
                }
                SetnsTarget::Ipc(target_ns) => {
                    old_ns_id = proc.ipc_ns.id().raw();
                    let displaced_self =
                        core::mem::replace(&mut proc.ipc_ns, Arc::clone(target_ns));
                    let displaced_children =
                        core::mem::replace(&mut proc.ipc_ns_for_children, Arc::clone(target_ns));
                    DisplacedSetns::Ipc(displaced_self, displaced_children)
                }
                SetnsTarget::Net(target_ns) => {
                    old_ns_id = proc.net_ns.id().raw();
                    let displaced_self =
                        core::mem::replace(&mut proc.net_ns, Arc::clone(target_ns));
                    let displaced_children =
                        core::mem::replace(&mut proc.net_ns_for_children, Arc::clone(target_ns));
                    DisplacedSetns::Net(displaced_self, displaced_children)
                }
                SetnsTarget::Pid(target_ns) => {
                    old_ns_id = proc.pid_ns_for_children.id().raw();
                    let displaced_children =
                        core::mem::replace(&mut proc.pid_ns_for_children, Arc::clone(target_ns));
                    DisplacedSetns::Pid(displaced_children)
                }
                SetnsTarget::Cgroup(target_ns) => {
                    old_ns_id = proc.cgroup_ns.id().raw();
                    let displaced_self =
                        core::mem::replace(&mut proc.cgroup_ns, Arc::clone(target_ns));
                    DisplacedSetns::Cgroup(displaced_self)
                }
                SetnsTarget::Time(target_ns) => {
                    old_ns_id = proc.time_ns_for_children.id().raw();
                    let displaced_children =
                        core::mem::replace(&mut proc.time_ns_for_children, Arc::clone(target_ns));
                    DisplacedSetns::Time(displaced_children)
                }
                _ => unreachable!("direct setns target mismatch"),
            };
            crate::process::bump_syscall_slow_event_seq();
            Ok(displaced)
        };
        if let Some(ref sources) = pid_sources {
            sources
                .with_live_publication(publish_direct)
                .map_err(|_| SyscallError::ENOMEM)??
        } else {
            publish_direct()?
        }
    };
    drop(binding_permit);
    drop(displaced);
    // Drop the local snapshot of the displaced `SharedCredentials` Arc BEFORE
    // releasing `prepared_user_creds_reservation` so two credential allocations
    // never temporarily coexist against a single admitted slot.
    drop(creds_arc);
    drop(prepared_user_creds_reservation);
    if matches!(target, SetnsTarget::User(_)) {
        crate::syscall::cleanup_process_keyrings(
            pid,
            tgid,
            true,
            old_ns_id,
            displaced_session_keyring,
        );
    }

    // Audit: Emit namespace switch event.
    let _ = audit::emit(
        AuditKind::Process,
        AuditOutcome::Success,
        get_audit_subject(),
        AuditObject::Namespace {
            ns_id: target.ns_id(),
            ns_type: target.ns_type() as u32,
            parent_id: target.parent_id(),
        },
        &[308, fd as u64, old_ns_id],
        0,
        crate::time::current_timestamp_ms(),
    );

    Ok(0)
}

/// D3 NETNS-DATAPLANE-CONFIG: Move a network device between namespaces.
///
/// Reassigns ownership of a registered network device from the current
/// process's network namespace to a target namespace identified by a
/// `/proc/[pid]/ns/net` file descriptor (`NetNamespaceFd`).
///
/// # Arguments
///
/// * `device_idx` - Network device registry index
/// * `target_netns_fd` - File descriptor referencing the target `NetNamespace`
///
/// # Returns
///
/// - `Ok(0)` on success
/// - `EBADF`: `target_netns_fd` is invalid or not a network namespace fd
/// - `EPERM`: Missing `CAP_NET_ADMIN` in source or target namespace, or denied by LSM
/// - `ENODEV`: Device not found or not owned by current namespace
/// - `EINVAL`: Source and target namespaces are the same, or caller is multi-threaded
/// - `EBUSY`: Device already exists in target namespace
///
/// # Security & Revocation
///
/// - Enforces per-namespace `CAP_NET_ADMIN` in BOTH source and target
///   namespaces (`ns_capable(net->user_ns, CAP_NET_ADMIN)`) plus LSM
///   `hook_net_device_move`.
/// - Atomically bumps the per-device seqlock ownership generation and runs
///   `net::quiesce_device_tx()` so no in-flight TX from the old owner can
///   enqueue after return, and subsequent RX polls attribute frames strictly
///   to the new owner.
/// - Destroying a child namespace automatically re-homes its devices back to
///   the root namespace (`NetNamespace::Drop`).
pub(super) fn sys_move_net_device(device_idx: u32, target_netns_fd: i32) -> SyscallResult {
    const MOVE_NET_DEVICE_ARMED: bool = true;
    if !MOVE_NET_DEVICE_ARMED {
        return Err(SyscallError::ENOSYS);
    }

    if target_netns_fd < 0 {
        return Err(SyscallError::EBADF);
    }

    // Get current process and validate single-threaded
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;

    // Network namespace operations require single-threaded process
    // (same constraint as setns - prevents thread-local divergence)
    let (source_ns, target_ns) = {
        let proc = proc_arc.lock();
        let thread_count = proc.thread_group.live();
        if let Err(err) = ensure_single_live_thread(thread_count) {
            if err == SyscallError::EINVAL {
                kprintln!(
                    "[sys_move_net_device] Denied: thread group has {} threads (must be 1)",
                    thread_count
                );
            }
            return Err(err);
        }
        let source_ns = proc.net_ns.clone();
        let fd_entry = proc.get_fd(target_netns_fd).ok_or(SyscallError::EBADF)?;
        let target_ns = if let Some(ns_fd) = fd_entry
            .as_any()
            .downcast_ref::<crate::net_namespace::NetNamespaceFd>()
        {
            ns_fd.namespace()
        } else {
            kprintln!(
                "[sys_move_net_device] fd {} is not a network namespace fd",
                target_netns_fd
            );
            return Err(SyscallError::EBADF);
        };
        (source_ns, target_ns)
    };

    // Reject no-op moves
    if source_ns.id() == target_ns.id() {
        kprintln!(
            "[sys_move_net_device] Source and target are the same namespace (id={})",
            source_ns.id().raw()
        );
        return Err(SyscallError::EINVAL);
    }

    // Require per-namespace CAP_NET_ADMIN in BOTH source and target namespaces
    // before invoking LSM or mutating ownership.
    if !crate::net_namespace::current_has_net_admin_in(&source_ns)
        || !crate::net_namespace::current_has_net_admin_in(&target_ns)
    {
        return Err(SyscallError::EPERM);
    }

    // LSM hook: gate device reassignment (after validation, before mutation)
    {
        let ctx = {
            let proc = proc_arc.lock();
            lsm_process_ctx_from(&proc)?
        };
        if lsm::hook_net_device_move(&ctx, device_idx, source_ns.id().raw(), target_ns.id().raw())
            .is_err()
        {
            kprintln!(
                "[sys_move_net_device] LSM denied device {} move from ns {} to ns {}",
                device_idx,
                source_ns.id().raw(),
                target_ns.id().raw()
            );
            return Err(SyscallError::EPERM);
        }
    }

    klog!(
        Info,
        "[sys_move_net_device] Process {} moving device {} from ns {} (level {}) to ns {} (level {})",
        pid,
        device_idx,
        source_ns.id().raw(),
        source_ns.level(),
        target_ns.id().raw(),
        target_ns.level()
    );

    // Perform the device move (re-checks per-ns CAP_NET_ADMIN internally)
    crate::net_namespace::move_device(device_idx, &source_ns, &target_ns).map_err(|e| {
        kprintln!("[sys_move_net_device] move_device failed: {:?}", e);
        match e {
            crate::net_namespace::NetNsError::DeviceNotFound => SyscallError::ENODEV,
            crate::net_namespace::NetNsError::DeviceExists => SyscallError::EBUSY,
            crate::net_namespace::NetNsError::PermissionDenied => SyscallError::EPERM,
            _ => SyscallError::EINVAL,
        }
    })?;

    // Audit: Device reassignment (security-relevant boundary change)
    let _ = audit::emit(
        AuditKind::Network,
        AuditOutcome::Success,
        get_audit_subject(),
        AuditObject::None,
        &[
            518,
            device_idx as u64,
            source_ns.id().raw(),
            target_ns.id().raw(),
        ],
        0,
        crate::time::current_timestamp_ms(),
    );

    Ok(0)
}

/// Copy an optional NUL-terminated user string into a caller-supplied stack buffer.
/// Returns `Ok(None)` when `ptr` is null; validates readability and returns `EFAULT`
/// or `ENAMETOOLONG` on invalid/unterminated user strings.
fn copy_optional_user_cstr<'a>(
    ptr: *const u8,
    buf: &'a mut [u8],
) -> Result<Option<&'a str>, SyscallError> {
    if ptr.is_null() {
        return Ok(None);
    }
    validate_user_ptr(ptr, 1)?;
    let addr = ptr as usize;
    let max_len = buf.len();
    let mut len = 0usize;
    while len < max_len {
        let mut byte = [0u8; 1];
        let cur = addr.checked_add(len).ok_or(SyscallError::EFAULT)?;
        crate::usercopy::copy_from_user_safe(&mut byte, cur as *const u8)
            .map_err(|_| SyscallError::EFAULT)?;
        if byte[0] == 0 {
            let s = core::str::from_utf8(&buf[..len]).map_err(|_| SyscallError::EINVAL)?;
            return Ok(Some(s));
        }
        buf[len] = byte[0];
        len += 1;
    }
    Err(SyscallError::ENAMETOOLONG)
}

/// Check whether the current task holds mount/umount admin authority over its
/// current mount namespace:
/// - object capability `CapRights::ADMIN` in the initial (root) user namespace, or
/// - effective POSIX `CAP_SYS_ADMIN` in a user namespace that is the same as or
///   an ancestor of `proc.mount_ns.owner_user_ns()` (Linux `may_mount()`:
///   `ns_capable(current->nsproxy->mnt_ns->user_ns, CAP_SYS_ADMIN)`, #468).
///
/// VFS (`operations.rs`) enforces all non-root user-namespace mount restrictions
/// (`FS_USERNS_MOUNT` whitelist, forced `MS_NODEV`, locked mount flags, and
/// non-root mount namespace ownership).
fn current_has_mount_admin() -> bool {
    let Some(pid) = current_pid() else {
        return false;
    };
    let Some(proc_arc) = get_process(pid) else {
        return false;
    };
    let (creds_arc, has_root_cap_admin, owns_mount_ns) = {
        let proc = proc_arc.lock();
        let owns_mount_ns = proc
            .user_ns
            .is_same_or_ancestor_of(proc.mount_ns.owner_user_ns());
        (
            proc.shared_credentials(),
            proc.user_ns.is_root() && proc.has_cap_rights(cap::CapRights::ADMIN),
            owns_mount_ns,
        )
    };
    if has_root_cap_admin {
        return true;
    }
    if !owns_mount_ns {
        return false;
    }
    let auth = creds_arc.begin_authorization();
    let creds = auth.read();
    creds.has_cap(crate::process::CAP_SYS_ADMIN)
}

fn current_has_root_ns_obj_cap_admin() -> bool {
    let Some(pid) = current_pid() else {
        return false;
    };
    let Some(proc_arc) = get_process(pid) else {
        return false;
    };
    let proc = proc_arc.lock();
    proc.user_ns.is_root() && proc.has_cap_rights(cap::CapRights::ADMIN)
}

/// Linux `mount(2)` (syscall 165): mount a filesystem, bind-mount, remount, move,
/// or adjust mount propagation flags within the caller's mount namespace.
pub(super) fn sys_mount(
    source_ptr: *const u8,
    target_ptr: *const u8,
    fstype_ptr: *const u8,
    mountflags: u64,
    data_ptr: *const u8,
) -> SyscallResult {
    if target_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let has_obj_cap_admin = current_has_root_ns_obj_cap_admin();
    if !has_obj_cap_admin && !current_has_mount_admin() {
        return Err(SyscallError::EPERM);
    }

    let mut fstype_buf = [0u8; 64];
    let mut data_buf = [0u8; 512];

    const MS_MGC_MSK: u64 = 0xffff_0000;
    const MS_MGC_VAL: u64 = 0xc0ed_0000;
    const MS_REMOUNT: u64 = 32;
    const MS_BIND: u64 = 4096;
    const MS_MOVE: u64 = 8192;
    const MS_PROPAGATION_MASK: u64 = (1 << 17) | (1 << 18) | (1 << 19) | (1 << 20);
    let effective_flags = if (mountflags & MS_MGC_MSK) == MS_MGC_VAL {
        mountflags & !MS_MGC_MSK
    } else {
        mountflags
    };
    // Linux `mount(2)` ignores `data` for bind mounts (including `MS_REMOUNT | MS_BIND`),
    // moves (`MS_MOVE`), and propagation changes (`MS_PRIVATE`/`MS_UNBINDABLE`/etc.),
    // and ignores `fstype` for all of those plus `MS_REMOUNT`. Skip decoding/length
    // validation for ignored parameters so callers passing unused strings are not rejected.
    let mode_ignores_data = (effective_flags & (MS_BIND | MS_MOVE | MS_PROPAGATION_MASK)) != 0;
    let mode_ignores_fstype = mode_ignores_data || (effective_flags & MS_REMOUNT) != 0;

    let fstype = if fstype_ptr.is_null() || mode_ignores_fstype {
        None
    } else {
        copy_optional_user_cstr(fstype_ptr, &mut fstype_buf)?
    };
    let data = if data_ptr.is_null() || mode_ignores_data {
        None
    } else {
        // Copy mount options faithfully; never silently discard options exceeding
        // the buffer limit (return EINVAL so unsupported/oversized options fail closed).
        match copy_optional_user_cstr(data_ptr, &mut data_buf) {
            Ok(opt) => opt,
            Err(SyscallError::ENAMETOOLONG) => return Err(SyscallError::EINVAL),
            Err(e) => return Err(e),
        }
    };

    let cb = get_vfs_extended_callbacks()?;
    if source_ptr.is_null() {
        with_user_path_str(target_ptr, |target| {
            (cb.mount)(None, target, fstype, mountflags, data, has_obj_cap_admin)
        })?;
    } else {
        with_user_path_str(source_ptr, |source| {
            with_user_path_str(target_ptr, |target| {
                (cb.mount)(
                    Some(source),
                    target,
                    fstype,
                    mountflags,
                    data,
                    has_obj_cap_admin,
                )
            })
        })?;
    }
    Ok(0)
}

/// Linux `umount2(2)` (syscall 166): unmount a filesystem from the caller's mount namespace.
pub(super) fn sys_umount2(target_ptr: *const u8, flags: u32) -> SyscallResult {
    if target_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let has_obj_cap_admin = current_has_root_ns_obj_cap_admin();
    if !has_obj_cap_admin && !current_has_mount_admin() {
        return Err(SyscallError::EPERM);
    }
    let cb = get_vfs_extended_callbacks()?;
    with_user_path_str(target_ptr, |target| {
        (cb.umount2)(target, flags, has_obj_cap_admin)
    })?;
    Ok(0)
}

/// Validate that a thread group has exactly one live member (`ThreadGroup::live()`)
/// in O(1) without scanning `PROCESS_TABLE` or locking sibling PCBs (`kc-cgroup-ns-8`).
#[inline]
fn ensure_single_live_thread(live_threads: usize) -> Result<(), SyscallError> {
    if live_threads > 1 {
        Err(SyscallError::EINVAL)
    } else if live_threads == 0 {
        Err(SyscallError::ESRCH)
    } else {
        Ok(())
    }
}

/// Last fallible credential-inheritance gate for `sys_unshare(CLONE_NEWUSER)`
/// under the held PCB lock, strictly BEFORE mutating `proc.user_ns` or
/// committing `prepared_nproc_plan`.
fn validate_unshare_user_cred_inheritance_locked(
    proc: &crate::process::Process,
    current_user_ns: &Arc<crate::user_namespace::UserNamespace>,
    source: &Arc<crate::process::SharedCredentials>,
    expected_generation: u64,
) -> Result<(), SyscallError> {
    if !Arc::ptr_eq(source, &proc.shared_credentials()) {
        return Err(SyscallError::EAGAIN);
    }
    source
        .try_enter_new_user_ns(current_user_ns, expected_generation)
        .ok_or(SyscallError::EAGAIN)?;
    Ok(())
}

/// Infallible user-namespace + `RLIMIT_NPROC` namespace-only commit half of
/// `sys_unshare(CLONE_NEWUSER)` under the held PCB lock, returning all
/// displaced references so the caller drops them outside PCB locks.
fn commit_unshare_user_ns_locked(
    proc: &mut crate::process::Process,
    new_ns: &Arc<crate::user_namespace::UserNamespace>,
    prepared_nproc_plan: &mut Option<crate::process::NprocRebindPlan>,
) -> (
    Arc<crate::user_namespace::UserNamespace>,
    Arc<crate::user_namespace::UserNamespace>,
    Option<crate::process::NprocDisplaced>,
    i32,
) {
    let old_user = core::mem::replace(&mut proc.user_ns, Arc::clone(new_ns));
    let old_user_children = core::mem::replace(&mut proc.user_ns_for_children, Arc::clone(new_ns));
    let old_nproc = prepared_nproc_plan
        .take()
        .map(crate::process::NprocRebindPlan::commit_namespace_only);
    let old_keyring = core::mem::replace(&mut proc.session_keyring, 0);
    crate::process::bump_fs_ctx_mutation_seq();
    (old_user, old_user_children, old_nproc, old_keyring)
}

#[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
mod unshare_nproc_rollback_tests {
    use super::*;

    /// R2-C6: Exercise the production `sys_unshare(CLONE_NEWUSER)` credential-
    /// inheritance validation + namespace/NPROC commit helpers when the final
    /// credential-generation check fails AFTER `NprocRebindPlan::prepare_namespace_change`,
    /// verifying unchanged credentials, namespaces, UID epoch, session keyring,
    /// original charges, and destination bucket unpin/removal, followed by a
    /// clean retry that commits successfully.
    #[test]
    fn rlimit_nproc_unshare_user_ns_production_rollback_and_retry() {
        mm::publish_heap_budgets();
        let root_ns = crate::user_namespace::ROOT_USER_NAMESPACE.clone();
        const CREATOR_RUID: u32 = 459_001;
        let ns_a = crate::user_namespace::clone_user_namespace_with_owner_and_nproc(
            Arc::clone(&root_ns),
            Some((CREATOR_RUID, CREATOR_RUID)),
            Some(CREATOR_RUID),
            Some(CREATOR_RUID),
            10,
        )
        .expect("ns_a");
        let root_id = root_ns.id().raw();
        let a_id = ns_a.id().raw();

        let pcb = crate::process::Process::try_new_pcb(
            9978,
            1,
            crate::process::ProcessNameSnapshot::from_parts("unshare-rb", ""),
            120,
        )
        .expect("pcb");
        let r_live = crate::process::NprocReservation::try_acquire_standalone(
            crate::process::NprocIdentity::new(Arc::clone(&ns_a), CREATOR_RUID),
            10,
            false,
        )
        .expect("live nproc");
        let (group, creds_arc) = {
            let mut p = pcb.lock();
            p.user_ns = Arc::clone(&ns_a);
            p.user_ns_for_children = Arc::clone(&ns_a);
            p.session_keyring = 0xBEEF;
            let disarmed = r_live.attach_to_pcb_locked(&mut p, 0);
            drop(disarmed);
            p.commit_pending_nproc_locked();
            (Arc::clone(&p.thread_group), p.shared_credentials())
        };
        let gen0 = creds_arc.generation();
        assert_eq!(crate::process::nproc_count_for((a_id, CREATOR_RUID)), 1);
        assert_eq!(crate::process::nproc_count_for((root_id, CREATOR_RUID)), 1);

        // Prepare child user_ns + NPROC namespace-only rebind plan.
        let ns_b = crate::user_namespace::clone_user_namespace_with_owner_and_nproc(
            Arc::clone(&ns_a),
            Some((0, 0)),
            Some(CREATOR_RUID),
            Some(CREATOR_RUID),
            10,
        )
        .expect("ns_b");
        let b_id = ns_b.id().raw();
        let prepared_plan = Some(
            crate::process::NprocRebindPlan::prepare_namespace_change(&group, &ns_b, CREATOR_RUID)
                .expect("prepare unshare plan"),
        );
        assert!(crate::process::nproc_key_present((b_id, CREATOR_RUID)));
        assert_eq!(crate::process::nproc_pins_for((b_id, CREATOR_RUID)), 1);

        // Force credential generation to advance before the production unshare
        // publication transaction runs (mirroring concurrent cred mutation).
        creds_arc
            .mutate(|_c| Ok(crate::process::CredentialMutation::Changed(())))
            .expect("bump cred gen");
        let gen1 = creds_arc.generation();
        assert_ne!(gen1, gen0);

        // Production unshare transaction MUST fail with EAGAIN without mutating
        // `proc.user_ns`, `proc.user_ns_for_children`, `session_keyring`, or
        // consuming `prepared_plan`.
        let err = {
            let p = pcb.lock();
            validate_unshare_user_cred_inheritance_locked(&p, &ns_a, &creds_arc, gen0)
        };
        assert_eq!(err, Err(SyscallError::EAGAIN));
        assert!(prepared_plan.is_some());
        drop(prepared_plan);

        assert!(!crate::process::nproc_key_present((b_id, CREATOR_RUID)));
        assert_eq!(crate::process::nproc_count_for((a_id, CREATOR_RUID)), 1);
        assert_eq!(crate::process::nproc_count_for((root_id, CREATOR_RUID)), 1);
        assert_eq!(group.nproc_uid_epoch(), 0);
        {
            let p = pcb.lock();
            assert!(Arc::ptr_eq(&p.user_ns, &ns_a));
            assert!(Arc::ptr_eq(&p.user_ns_for_children, &ns_a));
            assert_eq!(p.session_keyring, 0xBEEF);
        }

        // Retry with the fresh credential generation: succeeds and transfers
        // accounting cleanly into `ns_b` while keeping `ns_a` and `root_ns`.
        let mut retry_plan = Some(
            crate::process::NprocRebindPlan::prepare_namespace_change(&group, &ns_b, CREATOR_RUID)
                .expect("prepare retry plan"),
        );
        let displaced = {
            let mut p = pcb.lock();
            validate_unshare_user_cred_inheritance_locked(&p, &ns_a, &creds_arc, gen1)
                .expect("fresh cred gen succeeds");
            commit_unshare_user_ns_locked(&mut p, &ns_b, &mut retry_plan)
        };
        assert!(retry_plan.is_none());
        drop(displaced);
        {
            let p = pcb.lock();
            assert!(Arc::ptr_eq(&p.user_ns, &ns_b));
            assert!(Arc::ptr_eq(&p.user_ns_for_children, &ns_b));
            assert_eq!(p.session_keyring, 0);
        }
        assert_eq!(crate::process::nproc_count_for((b_id, CREATOR_RUID)), 1);
        assert_eq!(crate::process::nproc_pins_for((b_id, CREATOR_RUID)), 0);
        assert_eq!(crate::process::nproc_count_for((a_id, CREATOR_RUID)), 1);
        assert_eq!(crate::process::nproc_count_for((root_id, CREATOR_RUID)), 1);
        assert_eq!(group.nproc_uid_epoch(), 0);

        drop(pcb);
        assert!(!crate::process::nproc_key_present((b_id, CREATOR_RUID)));
        assert!(!crate::process::nproc_key_present((a_id, CREATOR_RUID)));
        assert!(!crate::process::nproc_key_present((root_id, CREATOR_RUID)));
    }

    /// Regression test for #440 (`kc-cgroup-ns-8`): single-thread validation in
    /// `sys_unshare`, `sys_setns`, and `sys_move_net_device` must check O(1)
    /// `ThreadGroup::live()` instead of locking unrelated PCBs across `PROCESS_TABLE`.
    #[test]
    fn unshare_single_thread_check_uses_thread_group_live_without_scanning_unrelated_pcbs() {
        assert_eq!(ensure_single_live_thread(0), Err(SyscallError::ESRCH));
        assert_eq!(ensure_single_live_thread(1), Ok(()));
        assert_eq!(ensure_single_live_thread(2), Err(SyscallError::EINVAL));

        let _cpu_ctx = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let root_ns = crate::user_namespace::ROOT_USER_NAMESPACE.clone();
        const TEST_UID: u32 = 459_002;
        let caller = crate::process::Process::try_new_pcb(
            9979,
            1,
            crate::process::ProcessNameSnapshot::from_parts("unshare-live", ""),
            120,
        )
        .expect("caller pcb");
        let bystander = crate::process::Process::try_new_pcb(
            9980,
            1,
            crate::process::ProcessNameSnapshot::from_parts("bystander", ""),
            120,
        )
        .expect("bystander pcb");

        let r_live = crate::process::NprocReservation::try_acquire_standalone(
            crate::process::NprocIdentity::new(Arc::clone(&root_ns), TEST_UID),
            10,
            false,
        )
        .expect("live nproc");

        let (caller_pid, bystander_pid, group, caller_creds) = {
            let mut table = crate::process::PROCESS_TABLE.lock();
            if table.is_empty() {
                table.try_push(None).expect("reserve pid 0 slot");
            }
            let c_pid = table.len();
            table
                .try_push(Some(Arc::clone(&caller)))
                .expect("push caller");
            let b_pid = table.len();
            table
                .try_push(Some(Arc::clone(&bystander)))
                .expect("push bystander");
            let (group, creds_arc) = {
                let mut p = caller.lock();
                p.pid = c_pid;
                p.tgid = c_pid;
                let disarmed = r_live.attach_to_pcb_locked(&mut p, 0);
                drop(disarmed);
                p.commit_pending_nproc_locked();
                (Arc::clone(&p.thread_group), p.shared_credentials())
            };
            {
                let mut bp = bystander.lock();
                bp.pid = b_pid;
                bp.tgid = b_pid;
            }
            (c_pid, b_pid, group, creds_arc)
        };
        caller_creds
            .mutate(|c| {
                c.uid = TEST_UID;
                c.euid = TEST_UID;
                c.suid = TEST_UID;
                c.fsuid = TEST_UID;
                c.gid = TEST_UID;
                c.egid = TEST_UID;
                c.sgid = TEST_UID;
                c.fsgid = TEST_UID;
                Ok(crate::process::CredentialMutation::Changed(()))
            })
            .expect("set caller credentials");

        struct Cleanup {
            caller_pid: usize,
            bystander_pid: usize,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                crate::process::set_current_pid(None);
                let mut table = crate::process::PROCESS_TABLE.lock();
                if let Some(slot) = table.get_mut(self.caller_pid) {
                    *slot = None;
                }
                if let Some(slot) = table.get_mut(self.bystander_pid) {
                    *slot = None;
                }
            }
        }
        let _cleanup = Cleanup {
            caller_pid,
            bystander_pid,
        };
        crate::process::set_current_pid(Some(caller_pid));

        // Hold an unrelated bystander PCB lock across real `sys_unshare`,
        // `sys_setns`, and `sys_move_net_device` calls: any full-table PCB
        // scan would deadlock or fail contention.
        {
            let _bystander_guard = bystander.lock();

            // Joining a second thread makes `sys_unshare(CLONE_NEWUSER)` and
            // `sys_move_net_device` fail with EINVAL in O(1) without scanning PCBs.
            group.join_locked();
            assert_eq!(group.live(), 2);
            assert_eq!(sys_unshare(CLONE_NEWUSER), Err(SyscallError::EINVAL));
            assert_eq!(sys_move_net_device(0, 0), Err(SyscallError::EINVAL));

            // Leaving restores single-threaded eligibility; `sys_unshare`
            // commits without taking `PROCESS_TABLE.lock()` or locking bystander.
            assert!(!group.leave_live());
            assert_eq!(group.live(), 1);
            assert_eq!(sys_unshare(CLONE_NEWUSER), Ok(0));
            assert!(!caller.lock().user_ns.is_root());
        }
    }

    /// Regression test for #468 (Item 3): an unprivileged task entering a new
    /// user namespace via `unshare(CLONE_NEWUSER)` receives full capabilities
    /// scoped to that namespace, can create child namespaces (`CLONE_NEWUTS`,
    /// `CLONE_NEWIPC`, `CLONE_NEWPID`, `CLONE_NEWNET`, `CLONE_NEWCGROUP`,
    /// `CLONE_NEWTIME`), is still denied mount admin over the inherited root
    /// mount namespace, and gains mount admin once it owns a child mount
    /// namespace.
    #[test]
    fn unpriv_userns_grants_ns_caps_enables_unshare_and_scopes_mount_admin() {
        let _cpu_ctx = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let root_ns = crate::user_namespace::ROOT_USER_NAMESPACE.clone();
        const UNPRIV_UID: u32 = 468_100;
        let caller = crate::process::Process::try_new_pcb(
            9981,
            1,
            crate::process::ProcessNameSnapshot::from_parts("userns-468", ""),
            120,
        )
        .expect("caller pcb");
        let r_live = crate::process::NprocReservation::try_acquire_standalone(
            crate::process::NprocIdentity::new(Arc::clone(&root_ns), UNPRIV_UID),
            10,
            false,
        )
        .expect("live nproc");

        let (caller_pid, caller_creds) = {
            let mut table = crate::process::PROCESS_TABLE.lock();
            if table.is_empty() {
                table.try_push(None).expect("reserve pid 0 slot");
            }
            let c_pid = table.len();
            table
                .try_push(Some(Arc::clone(&caller)))
                .expect("push caller");
            let creds_arc = {
                let mut p = caller.lock();
                p.pid = c_pid;
                p.tgid = c_pid;
                let disarmed = r_live.attach_to_pcb_locked(&mut p, 0);
                drop(disarmed);
                p.commit_pending_nproc_locked();
                p.shared_credentials()
            };
            (c_pid, creds_arc)
        };
        caller_creds
            .mutate(|c| {
                c.uid = UNPRIV_UID;
                c.euid = UNPRIV_UID;
                c.suid = UNPRIV_UID;
                c.fsuid = UNPRIV_UID;
                c.gid = UNPRIV_UID;
                c.egid = UNPRIV_UID;
                c.sgid = UNPRIV_UID;
                c.fsgid = UNPRIV_UID;
                c.cap_effective = 0;
                c.cap_permitted = 0;
                c.cap_inheritable = 0;
                c.cap_ambient = 0;
                Ok(crate::process::CredentialMutation::Changed(()))
            })
            .expect("drop caller caps");

        struct Cleanup {
            caller_pid: usize,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                crate::process::set_current_pid(None);
                let mut table = crate::process::PROCESS_TABLE.lock();
                if let Some(slot) = table.get_mut(self.caller_pid) {
                    *slot = None;
                }
            }
        }
        let _cleanup = Cleanup { caller_pid };
        crate::process::set_current_pid(Some(caller_pid));

        // 1. Before CLONE_NEWUSER: unprivileged task has no admin in root ns.
        assert!(!caller_has_root_ns_admin());
        assert!(!caller_has_current_ns_admin());
        assert!(!current_has_mount_admin());
        assert_eq!(sys_unshare(CLONE_NEWUTS), Err(SyscallError::EPERM));

        // 2. Enter a new user namespace: grants full namespace-scoped caps,
        //    never root-namespace admin, never mount admin over root mnt_ns,
        //    and blocks `setgroups(2)` before `gid_map` is set (CVE-2014-8989).
        assert_eq!(sys_unshare(CLONE_NEWUSER), Ok(0));
        assert!(!caller_has_root_ns_admin());
        assert!(caller_has_current_ns_admin());
        assert!(
            !current_has_mount_admin(),
            "must remain denied on inherited root mount namespace"
        );
        assert!(
            !caller.lock().user_ns.may_setgroups(),
            "CVE-2014-8989: setgroups must remain denied before gid_map is written"
        );
        assert_eq!(
            crate::process::set_current_supplementary_groups(&[]),
            Err(crate::process::CredentialsError::PermissionDenied)
        );
        {
            let auth = caller_creds.begin_authorization();
            let c = auth.read();
            assert_eq!(c.cap_effective, crate::process::CAP_VALID_MASK);
            assert_eq!(c.cap_permitted, crate::process::CAP_VALID_MASK);
            assert_eq!(c.cap_bounding, crate::process::CAP_VALID_MASK);
            assert_eq!(c.cap_inheritable, 0);
            assert_eq!(c.cap_ambient, 0);
        }

        // 3. Subsequent namespace creation inside the child userns succeeds.
        assert_eq!(
            sys_unshare(
                CLONE_NEWUTS
                    | CLONE_NEWIPC
                    | CLONE_NEWPID
                    | CLONE_NEWNET
                    | CLONE_NEWCGROUP
                    | crate::CLONE_NEWTIME
            ),
            Ok(0)
        );

        // 4. Once owning a child mount namespace created under this userns,
        //    mount/umount admin is granted (Linux may_mount()); entering a
        //    nested userns over that parent-owned mount namespace revokes it.
        let child_user_ns = caller.lock().user_ns.clone();
        let child_mnt_ns =
            crate::mount_namespace::MountNamespace::new_child_with_owner_and_creator(
                caller.lock().mount_ns.clone(),
                Arc::clone(&child_user_ns),
                UNPRIV_UID,
            )
            .expect("child mount ns");
        {
            let mut p = caller.lock();
            p.mount_ns = Arc::clone(&child_mnt_ns);
            p.mount_ns_for_children = Arc::clone(&child_mnt_ns);
        }
        assert!(
            current_has_mount_admin(),
            "CAP_SYS_ADMIN in mount_ns owner userns must grant mount admin"
        );

        // Dropping CAP_SYS_ADMIN revokes both namespace creation and mount admin.
        caller_creds
            .mutate(|c| {
                c.cap_effective &= !(1u64 << crate::process::CAP_SYS_ADMIN);
                Ok(crate::process::CredentialMutation::Changed(()))
            })
            .expect("drop CAP_SYS_ADMIN");
        assert!(!caller_has_current_ns_admin());
        assert!(!current_has_mount_admin());
        assert_eq!(sys_unshare(CLONE_NEWUTS), Err(SyscallError::EPERM));
    }

    #[test]
    fn unpriv_userns_nested_unshare_revokes_and_ancestor_owns_mount_admin() {
        let _cpu_ctx = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let root_ns = crate::user_namespace::ROOT_USER_NAMESPACE.clone();
        const UNPRIV_UID: u32 = 468_200;
        let [caller_pid] = crate::process::reserve_test_pids::<1>();
        let caller = crate::process::Process::try_new_pcb(
            caller_pid,
            1,
            crate::process::ProcessNameSnapshot::from_parts("userns-468-nest", ""),
            120,
        )
        .expect("caller pcb");
        let r_live = crate::process::NprocReservation::try_acquire_standalone(
            crate::process::NprocIdentity::new(Arc::clone(&root_ns), UNPRIV_UID),
            10,
            false,
        )
        .expect("live nproc");
        let caller_creds = {
            let mut p = caller.lock();
            let disarmed = r_live.attach_to_pcb_locked(&mut p, 0);
            drop(disarmed);
            p.commit_pending_nproc_locked();
            p.shared_credentials()
        };
        caller_creds
            .mutate(|c| {
                c.uid = UNPRIV_UID;
                c.euid = UNPRIV_UID;
                c.suid = UNPRIV_UID;
                c.fsuid = UNPRIV_UID;
                c.gid = UNPRIV_UID;
                c.egid = UNPRIV_UID;
                c.sgid = UNPRIV_UID;
                c.fsgid = UNPRIV_UID;
                c.cap_effective = 0;
                c.cap_permitted = 0;
                c.cap_inheritable = 0;
                c.cap_ambient = 0;
                Ok(crate::process::CredentialMutation::Changed(()))
            })
            .expect("drop caller caps");

        crate::process::insert_process_for_test(caller_pid, Arc::clone(&caller));
        struct Cleanup {
            caller_pid: usize,
            saved_pid: Option<usize>,
            caller: crate::process::ProcessArc,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.saved_pid);
                crate::process::remove_process_for_test(self.caller_pid, &self.caller);
            }
        }
        let _cleanup = Cleanup {
            caller_pid,
            saved_pid: current_pid(),
            caller: Arc::clone(&caller),
        };
        crate::process::set_current_pid(Some(caller_pid));

        // 1. First unshare(CLONE_NEWUSER) enters `parent_user_ns`, maps UNPRIV_UID
        //    so nested CLONE_NEWUSER is permitted (Linux create_user_ns requires
        //    mapped euid/egid), and attaches a child mount_ns owned by `parent_user_ns`.
        let unshare_user_retry = || {
            crate::retry_hosted_contention(|| match sys_unshare(CLONE_NEWUSER) {
                Err(SyscallError::EAGAIN) => None,
                other => Some(other),
            })
        };
        assert_eq!(unshare_user_retry(), Ok(0));
        let parent_user_ns = caller.lock().user_ns.clone();
        let id_map = alloc::vec![crate::user_namespace::UidGidMapping {
            ns_id: 0,
            host_id: UNPRIV_UID,
            count: 1,
        }];
        parent_user_ns
            .set_uid_map_from_parent(id_map.clone(), &root_ns, UNPRIV_UID, true, true)
            .expect("uid_map for parent_user_ns");
        parent_user_ns
            .set_gid_map_from_parent(id_map, &root_ns, UNPRIV_UID, true, true)
            .expect("gid_map for parent_user_ns");
        let child_mnt_ns =
            crate::mount_namespace::MountNamespace::new_child_with_owner_and_creator(
                caller.lock().mount_ns.clone(),
                Arc::clone(&parent_user_ns),
                UNPRIV_UID,
            )
            .expect("child mount ns");
        {
            let mut p = caller.lock();
            p.mount_ns = Arc::clone(&child_mnt_ns);
            p.mount_ns_for_children = Arc::clone(&child_mnt_ns);
        }
        assert!(current_has_mount_admin());

        // 2. Second unshare(CLONE_NEWUSER) while still on `child_mnt_ns` enters
        //    `grandchild_user_ns`: caller keeps current-ns admin, but MUST lose
        //    mount admin over parent-owned `child_mnt_ns`.
        assert_eq!(unshare_user_retry(), Ok(0));
        let grandchild_user_ns = caller.lock().user_ns.clone();
        assert!(!Arc::ptr_eq(&grandchild_user_ns, &parent_user_ns));
        assert!(caller_has_current_ns_admin());
        assert!(
            !current_has_mount_admin(),
            "nested userns must NOT have mount admin over parent-owned child_mnt_ns"
        );

        // 3. Ancestor userns ownership: `parent_user_ns` holding CAP_SYS_ADMIN
        //    has mount admin over a `mount_ns` owned by descendant `grandchild_user_ns`,
        //    whereas an unrelated sibling userns does not.
        let grandchild_mnt_ns =
            crate::mount_namespace::MountNamespace::new_child_with_owner_and_creator(
                Arc::clone(&child_mnt_ns),
                Arc::clone(&grandchild_user_ns),
                UNPRIV_UID,
            )
            .expect("grandchild mount ns");
        assert!(parent_user_ns.is_same_or_ancestor_of(grandchild_mnt_ns.owner_user_ns()));
        {
            let mut p = caller.lock();
            p.user_ns = Arc::clone(&parent_user_ns);
            p.mount_ns = Arc::clone(&grandchild_mnt_ns);
            p.mount_ns_for_children = Arc::clone(&grandchild_mnt_ns);
        }
        assert!(
            current_has_mount_admin(),
            "ancestor user_ns with CAP_SYS_ADMIN must have mount admin over child_user_ns-owned mount_ns"
        );

        let sibling_user_ns = crate::user_namespace::UserNamespace::new_child(Arc::clone(&root_ns))
            .expect("sibling user_ns");
        caller.lock().user_ns = sibling_user_ns;
        assert!(
            !current_has_mount_admin(),
            "unrelated sibling user_ns must NOT have mount admin over grandchild_mnt_ns"
        );
    }

    /// Regression test for #440 / PR #847 (`kc-cgroup-ns-8`): `sys_setns` on a
    /// `UserNamespaceFd` must check `ThreadGroup::live()` (rejecting `live() == 2`
    /// with `EINVAL` and committing `live() == 1` with `Ok(0)`) without locking
    /// unrelated PCBs across `PROCESS_TABLE`.
    #[test]
    fn setns_user_namespace_uses_thread_group_live_without_scanning_unrelated_pcbs() {
        let _cpu_ctx = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let root_ns = crate::user_namespace::ROOT_USER_NAMESPACE.clone();
        let child_ns = crate::user_namespace::UserNamespace::new_child(Arc::clone(&root_ns))
            .expect("child user_ns");
        let id_map = alloc::vec![crate::user_namespace::UidGidMapping {
            ns_id: 0,
            host_id: 0,
            count: 1,
        }];
        child_ns
            .set_uid_map_from_parent(id_map.clone(), &root_ns, 0, true, true)
            .expect("set uid_map");
        child_ns
            .set_gid_map_from_parent(id_map, &root_ns, 0, true, true)
            .expect("set gid_map");

        let caller = crate::process::Process::try_new_pcb(
            9981,
            1,
            crate::process::ProcessNameSnapshot::from_parts("setns-live", ""),
            120,
        )
        .expect("caller pcb");
        let bystander = crate::process::Process::try_new_pcb(
            9982,
            1,
            crate::process::ProcessNameSnapshot::from_parts("setns-bystander", ""),
            120,
        )
        .expect("bystander pcb");

        let r_live = crate::process::NprocReservation::try_acquire_standalone(
            crate::process::NprocIdentity::new(Arc::clone(&root_ns), 0),
            64,
            true,
        )
        .expect("live nproc");

        let ns_fd_obj = crate::process::FileDescriptor::try_new(
            crate::user_namespace::UserNamespaceFd::new(Arc::clone(&child_ns)),
            mm::HeapClass::CoreProcess,
        )
        .expect("user_ns fd");

        let (caller_pid, bystander_pid, group, ns_fd, caller_creds) = {
            let mut table = crate::process::PROCESS_TABLE.lock();
            if table.is_empty() {
                table.try_push(None).expect("reserve pid 0 slot");
            }
            let c_pid = table.len();
            table
                .try_push(Some(Arc::clone(&caller)))
                .expect("push caller");
            let b_pid = table.len();
            table
                .try_push(Some(Arc::clone(&bystander)))
                .expect("push bystander");
            let (group, fd, creds_arc) = {
                let mut p = caller.lock();
                p.pid = c_pid;
                p.tgid = c_pid;
                let disarmed = r_live.attach_to_pcb_locked(&mut p, 0);
                drop(disarmed);
                p.commit_pending_nproc_locked();
                let fd = p.allocate_fd(ns_fd_obj).expect("install UserNamespaceFd");
                (Arc::clone(&p.thread_group), fd, p.shared_credentials())
            };
            {
                let mut bp = bystander.lock();
                bp.pid = b_pid;
                bp.tgid = b_pid;
            }
            (c_pid, b_pid, group, fd, creds_arc)
        };
        caller_creds
            .mutate(|c| {
                c.uid = 0;
                c.euid = 0;
                c.suid = 0;
                c.fsuid = 0;
                c.gid = 0;
                c.egid = 0;
                c.sgid = 0;
                c.fsgid = 0;
                c.cap_effective = crate::process::CAP_VALID_MASK;
                c.cap_permitted = crate::process::CAP_VALID_MASK;
                Ok(crate::process::CredentialMutation::Changed(()))
            })
            .expect("grant root creds to setns caller");

        let saved_pid = crate::process::current_pid();
        struct Cleanup {
            caller_pid: usize,
            caller: crate::process::ProcessArc,
            bystander_pid: usize,
            bystander: crate::process::ProcessArc,
            saved_pid: Option<crate::process::ProcessId>,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.saved_pid);
                crate::process::remove_process_for_test(self.caller_pid, &self.caller);
                crate::process::remove_process_for_test(self.bystander_pid, &self.bystander);
            }
        }
        let _cleanup = Cleanup {
            caller_pid,
            caller: Arc::clone(&caller),
            bystander_pid,
            bystander: Arc::clone(&bystander),
            saved_pid,
        };
        crate::process::set_current_pid(Some(caller_pid));

        // Hold an unrelated bystander PCB lock across `sys_setns(CLONE_NEWUSER)`:
        // any full-table PCB scan would deadlock.
        {
            let _bystander_guard = bystander.lock();

            group.join_locked();
            assert_eq!(group.live(), 2);
            assert_eq!(
                sys_setns(ns_fd, CLONE_NEWUSER as i32),
                Err(SyscallError::EINVAL),
                "multi-threaded ThreadGroup::live() == 2 must fail sys_setns(User) with EINVAL"
            );

            assert!(!group.leave_live());
            assert_eq!(group.live(), 1);
            assert_eq!(
                sys_setns(ns_fd, CLONE_NEWUSER as i32),
                Ok(0),
                "single-threaded ThreadGroup::live() == 1 must commit sys_setns(User) while bystander PCB is locked"
            );
            assert!(Arc::ptr_eq(&caller.lock().user_ns, &child_ns));
        }
    }
}
