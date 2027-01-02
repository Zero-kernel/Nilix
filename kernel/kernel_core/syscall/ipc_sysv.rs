//! SysV IPC (`shm*`, `sem*`, `msg*`) and POSIX Message Queue (`mq_*`)
//! syscall handlers (18 P1 syscalls -> 285/386, 100% P0 + P1 complete).
//!
//! Wires `lsm::hook_ipc_shm` (`29, 30, 31, 67`), `lsm::hook_ipc_send`
//! (`68, 69, 71, 240, 241, 242, 244, 245`), and `lsm::hook_ipc_recv`
//! (`70, 243`) directly in each handler body.

use super::*;
use crate::ipc_sysv::{
    self, MqAttr, MsqidDs, Sembuf, SemidDs, ShmidDs, SigEvent, GETALL, GETNCNT, GETPID, GETVAL,
    GETZCNT, IPC_INFO, IPC_RMID, IPC_SET, IPC_STAT, MSG_INFO, MSG_STAT, MSG_STAT_ANY, O_ACCMODE_MQ,
    O_CLOEXEC_MQ, O_CREAT_MQ, O_NONBLOCK_MQ, O_RDONLY_MQ, O_RDWR_MQ, O_WRONLY_MQ, SEM_INFO,
    SEM_MAX_OPS, SEM_STAT, SEM_STAT_ANY, SETALL, SETVAL, SHM_EXEC, SHM_INFO, SHM_LOCK, SHM_RDONLY,
    SHM_REMAP, SHM_RND, SHM_STAT, SHM_STAT_ANY, SHM_UNLOCK,
};

#[inline]
fn copy_from_user_slice(user_src: *const u8, dest: &mut [u8]) -> Result<(), SyscallError> {
    copy_from_user(dest, user_src)
}

#[inline]
fn copy_to_user_slice(user_dst: *mut u8, src: &[u8]) -> Result<(), SyscallError> {
    copy_to_user(user_dst, src)
}

#[inline]
fn copy_from_user_struct<T: Copy + Default>(user_src: *const u8) -> Result<T, SyscallError> {
    let mut val = T::default();
    // lint-repr-c-copy: allow (destination is T::default() repr(C) ABI struct filled from userspace)
    let dst = unsafe {
        core::slice::from_raw_parts_mut(
            (&mut val as *mut T).cast::<u8>(),
            core::mem::size_of::<T>(),
        )
    };
    copy_from_user(dst, user_src)?;
    Ok(val)
}

#[inline]
fn copy_to_user_struct<T: Copy>(user_dst: *mut u8, val: &T) -> Result<(), SyscallError> {
    // lint-repr-c-copy: allow (all callers pass repr(C) Linux ABI structs with explicit zeroed pad fields)
    let src = unsafe {
        core::slice::from_raw_parts((val as *const T).cast::<u8>(), core::mem::size_of::<T>())
    };
    copy_to_user(user_dst, src)
}

const CAP_DAC_OVERRIDE_IPC: u32 = 1;
const CAP_IPC_OWNER: u32 = 15;
const CAP_SYS_ADMIN_IPC: u32 = 21;
const OVERFLOW_ID: u32 = 65534;

struct CallerIpcAuth {
    pid: usize,
    tgid: usize,
    ipc_ns_id: u64,
    // Keep the namespace live through publication, including user copies.
    ipc_ns: Arc<crate::ipc_namespace::IpcNamespace>,
    /// Host-mapped real UID (for `RLIMIT_MSGQUEUE` per-user accounting) and
    /// effective UID/GID (for IPC object ownership and DAC checks).
    ruid: u32,
    euid: u32,
    egid: u32,
    umask: u32,
    has_cap_dac_override: bool,
    has_cap_ipc_owner: bool,
    has_cap_sys_admin: bool,
    has_cap_sys_resource: bool,
    rlimit_msgqueue: u64,
    user_ns: alloc::sync::Arc<crate::user_namespace::UserNamespace>,
    lsm_ctx: lsm::ProcessCtx,
}

fn current_ipc_auth() -> Result<CallerIpcAuth, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    crate::process::with_process_ref(pid, |process| -> Result<CallerIpcAuth, SyscallError> {
        let proc = process.lock();
        let creds_arc = proc.shared_credentials();
        let creds = creds_arc.try_read().ok_or(SyscallError::EAGAIN)?;
        let lsm_ctx = lsm_process_ctx_from_credentials(&proc, &creds);
        let root_ns = proc.user_ns.is_root();
        let (host_ruid, _) = creds.host_real_ids(&proc.user_ns);
        let (host_euid, host_egid) = creds.host_effective_ids(&proc.user_ns);
        Ok(CallerIpcAuth {
            pid,
            tgid: proc.tgid,
            ipc_ns_id: proc.ipc_ns.id().raw(),
            ipc_ns: Arc::clone(&proc.ipc_ns),
            ruid: host_ruid.unwrap_or_else(|| proc.user_ns.network_owner_uid()),
            euid: host_euid.unwrap_or(OVERFLOW_ID),
            egid: host_egid.unwrap_or(OVERFLOW_ID),
            umask: proc.fs.umask() as u32,
            has_cap_dac_override: root_ns && creds.has_cap(CAP_DAC_OVERRIDE_IPC),
            has_cap_ipc_owner: root_ns && creds.has_cap(CAP_IPC_OWNER),
            has_cap_sys_admin: root_ns && creds.has_cap(CAP_SYS_ADMIN_IPC),
            has_cap_sys_resource: root_ns && creds.has_cap(crate::process::CAP_SYS_RESOURCE),
            rlimit_msgqueue: proc
                .effective_rlimit(crate::process::RLIMIT_MSGQUEUE)
                .rlim_cur,
            user_ns: alloc::sync::Arc::clone(&proc.user_ns),
            lsm_ctx,
        })
    })
    .ok_or(SyscallError::ESRCH)?
}

#[inline]
fn map_perm_to_ns(perm: &mut ipc_sysv::IpcPerm, ns: &crate::user_namespace::UserNamespace) {
    perm.uid = ns.map_uid_to_ns(perm.uid).unwrap_or(OVERFLOW_ID);
    perm.gid = ns.map_gid_to_ns(perm.gid).unwrap_or(OVERFLOW_ID);
    perm.cuid = ns.map_uid_to_ns(perm.cuid).unwrap_or(OVERFLOW_ID);
    perm.cgid = ns.map_gid_to_ns(perm.cgid).unwrap_or(OVERFLOW_ID);
}

#[inline]
fn map_perm_from_ns(
    perm: &mut ipc_sysv::IpcPerm,
    ns: &crate::user_namespace::UserNamespace,
) -> Result<(), SyscallError> {
    perm.uid = ns.map_uid_from_ns(perm.uid).ok_or(SyscallError::EINVAL)?;
    perm.gid = ns.map_gid_from_ns(perm.gid).ok_or(SyscallError::EINVAL)?;
    Ok(())
}

fn copy_user_timespec_rel_ns(ts_ptr: *const u8) -> Result<Option<u64>, SyscallError> {
    if ts_ptr.is_null() {
        return Ok(None);
    }
    let ts: TimeSpec = copy_from_user_struct(ts_ptr)?;
    if ts.tv_sec < 0 || ts.tv_nsec < 0 || ts.tv_nsec >= 1_000_000_000 {
        return Err(SyscallError::EINVAL);
    }
    let ns = (ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64);
    Ok(Some(ns))
}

fn copy_user_timespec_abs_ns(ts_ptr: *const u8) -> Result<Option<u64>, SyscallError> {
    if ts_ptr.is_null() {
        return Ok(None);
    }
    let ts: TimeSpec = copy_from_user_struct(ts_ptr)?;
    if ts.tv_sec < 0 || ts.tv_nsec < 0 || ts.tv_nsec >= 1_000_000_000 {
        return Err(SyscallError::EINVAL);
    }
    let ns = (ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64);
    Ok(Some(ns))
}

// ============================================================================
// 1. SysV Shared Memory: shmget(29), shmat(30), shmctl(31), shmdt(67)
// ============================================================================

/// shmget(29) - allocate or look up a System V shared memory segment.
pub(super) fn sys_shmget(key: i32, size: usize, shmflg: i32) -> SyscallResult {
    let auth = current_ipc_auth()?;
    lsm::hook_ipc_shm(&auth.lsm_ctx, key as u64, size, cap::CapRights::RW)
        .map_err(lsm_error_to_syscall)?;
    if key == ipc_sysv::IPC_PRIVATE || shmflg & ipc_sysv::IPC_CREAT != 0 {
        auth.ipc_ns
            .prepare_ipc_objects()
            .map_err(|_| SyscallError::ENOSPC)?;
    }
    let id = ipc_sysv::shm_get(
        auth.ipc_ns_id,
        key,
        size,
        shmflg,
        auth.tgid as i32,
        auth.euid,
        auth.egid,
        auth.has_cap_ipc_owner,
    )?;
    Ok(id as usize)
}

/// shmat(30) - attach a System V shared memory segment into the caller's address space.
pub(super) fn sys_shmat(shmid: i32, shmaddr: usize, shmflg: i32) -> SyscallResult {
    let auth = current_ipc_auth()?;
    let rdonly = (shmflg & SHM_RDONLY) != 0;
    let exec = (shmflg & SHM_EXEC) != 0;
    let rnd = (shmflg & SHM_RND) != 0;
    let remap = (shmflg & SHM_REMAP) != 0;
    if remap && shmaddr == 0 {
        return Err(SyscallError::EINVAL);
    }
    let rights = if rdonly {
        cap::CapRights::READ
    } else {
        cap::CapRights::RW
    };
    lsm::hook_ipc_shm(&auth.lsm_ctx, shmid as u64, 0, rights).map_err(lsm_error_to_syscall)?;

    let effective_addr = if shmaddr == 0 {
        0
    } else if rnd {
        shmaddr & !0xfff
    } else if (shmaddr & 0xfff) != 0 {
        return Err(SyscallError::EINVAL);
    } else {
        shmaddr
    };
    use super::memory::MmapArm;
    let arm = if remap {
        MmapArm::Fixed
    } else if effective_addr != 0 {
        MmapArm::Exact
    } else {
        MmapArm::Auto
    };

    let mut prot = PROT_READ;
    if !rdonly {
        prot |= PROT_WRITE;
    }
    if exec {
        if !rdonly {
            return Err(SyscallError::EACCES);
        }
        prot |= PROT_EXEC;
    }

    let (aligned_len, backing, attach_token) = ipc_sysv::shm_prepare_attach(
        auth.ipc_ns_id,
        shmid,
        rdonly,
        exec,
        auth.tgid as i32,
        auth.euid,
        auth.egid,
        auth.has_cap_ipc_owner,
    )?;
    super::memory::mmap_attach_shared_backing(
        effective_addr,
        aligned_len,
        prot,
        arm,
        backing,
        Some(attach_token),
    )
}

/// shmctl(31) - System V shared memory control operations.
pub(super) fn sys_shmctl(shmid: i32, cmd: i32, buf: *mut u8) -> SyscallResult {
    let auth = current_ipc_auth()?;
    let raw_cmd = cmd & !0x100; // Strip IPC_64 compatibility bit
    let shmid = if matches!(raw_cmd, SHM_STAT | SHM_STAT_ANY) {
        ipc_sysv::shm_id_at(auth.ipc_ns_id, shmid)?
    } else {
        shmid
    };
    lsm::hook_ipc_shm(&auth.lsm_ctx, shmid as u64, 0, cap::CapRights::RW)
        .map_err(lsm_error_to_syscall)?;

    match raw_cmd {
        IPC_STAT | SHM_STAT | SHM_STAT_ANY => {
            if buf.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let mut ds = ipc_sysv::shm_stat(
                auth.ipc_ns_id,
                shmid,
                auth.euid,
                auth.egid,
                auth.has_cap_ipc_owner || raw_cmd == SHM_STAT_ANY,
            )?;
            map_perm_to_ns(&mut ds.shm_perm, &auth.user_ns);
            // lint-repr-c-copy: allow (ShmidDs is 112B Linux ABI struct with zeroed padding)
            copy_to_user_struct(buf, &ds)?;
            if raw_cmd == SHM_STAT || raw_cmd == SHM_STAT_ANY {
                Ok(shmid as usize)
            } else {
                Ok(0)
            }
        }
        IPC_SET => {
            if buf.is_null() {
                return Err(SyscallError::EFAULT);
            }
            // lint-repr-c-copy: allow (ShmidDs is 112B Linux ABI struct)
            let mut ds: ShmidDs = copy_from_user_struct(buf)?;
            map_perm_from_ns(&mut ds.shm_perm, &auth.user_ns)?;
            ipc_sysv::shm_set(
                auth.ipc_ns_id,
                shmid,
                &ds,
                auth.euid,
                auth.has_cap_sys_admin,
            )?;
            Ok(0)
        }
        IPC_RMID => {
            ipc_sysv::shm_rmid(auth.ipc_ns_id, shmid, auth.euid, auth.has_cap_sys_admin)?;
            Ok(0)
        }
        IPC_INFO => {
            if buf.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let (max_index, info) = ipc_sysv::shm_info_limits(auth.ipc_ns_id);
            // lint-repr-c-copy: allow (ShmInfoLimits is 72B Linux ABI struct)
            copy_to_user_struct(buf, &info)?;
            Ok(max_index)
        }
        SHM_INFO => {
            if buf.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let (max_index, info) = ipc_sysv::shm_info_stats(auth.ipc_ns_id);
            // lint-repr-c-copy: allow (ShmInfoStats is 48B Linux ABI struct)
            copy_to_user_struct(buf, &info)?;
            Ok(max_index)
        }
        SHM_LOCK | SHM_UNLOCK => {
            let _ = ipc_sysv::shm_stat(
                auth.ipc_ns_id,
                shmid,
                auth.euid,
                auth.egid,
                auth.has_cap_ipc_owner,
            )?;
            Ok(0)
        }
        _ => Err(SyscallError::EINVAL),
    }
}

/// shmdt(67) - detach a System V shared memory segment from the caller's address space.
pub(super) fn sys_shmdt(shmaddr: usize) -> SyscallResult {
    let auth = current_ipc_auth()?;
    lsm::hook_ipc_shm(&auth.lsm_ctx, shmaddr as u64, 0, cap::CapRights::READ)
        .map_err(lsm_error_to_syscall)?;
    let _shmid = super::memory::detach_shm_mapping(shmaddr)?;
    Ok(0)
}

// ============================================================================
// 2. SysV Semaphores: semget(64), semop(65), semctl(66), semtimedop(220)
// ============================================================================

/// semget(64) - get a System V semaphore set identifier.
pub(super) fn sys_semget(key: i32, nsems: i32, semflg: i32) -> SyscallResult {
    let auth = current_ipc_auth()?;
    if key == ipc_sysv::IPC_PRIVATE || semflg & ipc_sysv::IPC_CREAT != 0 {
        auth.ipc_ns
            .prepare_ipc_objects()
            .map_err(|_| SyscallError::ENOSPC)?;
    }
    let id = ipc_sysv::sem_get(
        auth.ipc_ns_id,
        key,
        nsems,
        semflg,
        auth.euid,
        auth.egid,
        auth.has_cap_ipc_owner,
    )?;
    Ok(id as usize)
}

/// semop(65) - perform operations on a System V semaphore set.
pub(super) fn sys_semop(semid: i32, sops: *const u8, nsops: usize) -> SyscallResult {
    sys_semtimedop(semid, sops, nsops, core::ptr::null())
}

/// semtimedop(220) - perform operations on a System V semaphore set with optional timeout.
pub(super) fn sys_semtimedop(
    semid: i32,
    sops: *const u8,
    nsops: usize,
    timeout: *const u8,
) -> SyscallResult {
    if nsops == 0 {
        return Err(SyscallError::EINVAL);
    }
    if nsops > SEM_MAX_OPS {
        return Err(SyscallError::E2BIG);
    }
    if sops.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let auth = current_ipc_auth()?;
    let timeout_ns = copy_user_timespec_rel_ns(timeout)?;

    const INLINE_OPS: usize = 32;
    let mut inline_ops = [Sembuf::default(); INLINE_OPS];
    let mut heap_ops: mm::AdmittedVec<Sembuf> = mm::AdmittedVec::new(mm::HeapClass::BlockingIo);
    let ops: &mut [Sembuf] = if nsops <= INLINE_OPS {
        &mut inline_ops[..nsops]
    } else {
        heap_ops
            .try_reserve_exact(nsops)
            .map_err(|_| SyscallError::ENOMEM)?;
        for _ in 0..nsops {
            heap_ops
                .push_reserved(Sembuf::default())
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        heap_ops.as_mut_slice()
    };
    let elem_size = core::mem::size_of::<Sembuf>();
    for (i, slot) in ops.iter_mut().enumerate() {
        let ptr = (sops as usize)
            .checked_add(i * elem_size)
            .ok_or(SyscallError::EFAULT)? as *const u8;
        // lint-repr-c-copy: allow (Sembuf is 6B packed Linux ABI struct)
        *slot = copy_from_user_struct(ptr)?;
    }

    ipc_sysv::sem_timedop(
        auth.ipc_ns_id,
        semid,
        ops,
        timeout_ns,
        auth.tgid,
        auth.euid,
        auth.egid,
        auth.has_cap_ipc_owner,
    )?;
    Ok(0)
}

/// semctl(66) - System V semaphore control operations.
pub(super) fn sys_semctl(semid: i32, semnum: i32, cmd: i32, arg: usize) -> SyscallResult {
    let auth = current_ipc_auth()?;
    let raw_cmd = cmd & !0x100; // Strip IPC_64 compatibility bit
    let semid = if matches!(raw_cmd, SEM_STAT | SEM_STAT_ANY) {
        ipc_sysv::sem_id_at(auth.ipc_ns_id, semid)?
    } else {
        semid
    };
    match raw_cmd {
        IPC_STAT | SEM_STAT | SEM_STAT_ANY => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut ds = ipc_sysv::sem_ctl_stat(
                auth.ipc_ns_id,
                semid,
                auth.euid,
                auth.egid,
                auth.has_cap_ipc_owner || raw_cmd == SEM_STAT_ANY,
            )?;
            map_perm_to_ns(&mut ds.sem_perm, &auth.user_ns);
            // lint-repr-c-copy: allow (SemidDs is 104B Linux ABI struct)
            copy_to_user_struct(arg as *mut u8, &ds)?;
            if raw_cmd == SEM_STAT || raw_cmd == SEM_STAT_ANY {
                Ok(semid as usize)
            } else {
                Ok(0)
            }
        }
        IPC_SET => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            // lint-repr-c-copy: allow (SemidDs is 104B Linux ABI struct)
            let mut ds: SemidDs = copy_from_user_struct(arg as *const u8)?;
            map_perm_from_ns(&mut ds.sem_perm, &auth.user_ns)?;
            ipc_sysv::sem_ctl_set(
                auth.ipc_ns_id,
                semid,
                &ds,
                auth.euid,
                auth.has_cap_sys_admin,
            )?;
            Ok(0)
        }
        IPC_RMID => {
            ipc_sysv::sem_ctl_rmid(auth.ipc_ns_id, semid, auth.euid, auth.has_cap_sys_admin)?;
            Ok(0)
        }
        IPC_INFO | SEM_INFO => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let (max_index, info) = ipc_sysv::sem_info(auth.ipc_ns_id, raw_cmd == SEM_INFO);
            // lint-repr-c-copy: allow (SemInfo is 40B Linux ABI struct)
            copy_to_user_struct(arg as *mut u8, &info)?;
            Ok(max_index)
        }
        GETVAL | GETPID | GETNCNT | GETZCNT | SETVAL => ipc_sysv::sem_ctl_single(
            auth.ipc_ns_id,
            semid,
            semnum,
            raw_cmd,
            arg as i32,
            auth.tgid as i32,
            auth.euid,
            auth.egid,
            auth.has_cap_ipc_owner,
        ),
        GETALL => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let vals = ipc_sysv::sem_ctl_getall(
                auth.ipc_ns_id,
                semid,
                auth.euid,
                auth.egid,
                auth.has_cap_ipc_owner,
            )?;
            let mut raw = mm::AdmittedVec::try_zeroed(
                mm::HeapClass::CoreProcess,
                vals.len().saturating_mul(2),
            )
            .map_err(|_| SyscallError::ENOMEM)?;
            for (i, &v) in vals.as_slice().iter().enumerate() {
                raw.as_mut_slice()[i * 2..i * 2 + 2].copy_from_slice(&v.to_ne_bytes());
            }
            copy_to_user_slice(arg as *mut u8, raw.as_slice())?;
            Ok(0)
        }
        SETALL => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let nsems = ipc_sysv::sem_nsems(auth.ipc_ns_id, semid)?;
            let byte_len = nsems.saturating_mul(2);
            let mut raw = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, byte_len)
                .map_err(|_| SyscallError::ENOMEM)?;
            copy_from_user_slice(arg as *const u8, raw.as_mut_slice())?;
            let mut vals: mm::AdmittedVec<u16> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            vals.try_reserve(nsems).map_err(|_| SyscallError::ENOMEM)?;
            for i in 0..nsems {
                let v = u16::from_ne_bytes([raw.as_slice()[i * 2], raw.as_slice()[i * 2 + 1]]);
                vals.try_push(v).map_err(|_| SyscallError::ENOMEM)?;
            }
            ipc_sysv::sem_ctl_setall(
                auth.ipc_ns_id,
                semid,
                vals.as_slice(),
                auth.tgid as i32,
                auth.euid,
                auth.egid,
                auth.has_cap_ipc_owner,
            )?;
            Ok(0)
        }
        _ => Err(SyscallError::EINVAL),
    }
}

// ============================================================================
// 3. SysV Message Queues: msgget(68), msgsnd(69), msgrcv(70), msgctl(71)
// ============================================================================

/// msgget(68) - get a System V message queue identifier.
pub(super) fn sys_msgget(key: i32, msgflg: i32) -> SyscallResult {
    let auth = current_ipc_auth()?;
    let ipc_ctx = lsm::IpcCtx::new(key as u64, 0);
    lsm::hook_ipc_send(&auth.lsm_ctx, &ipc_ctx).map_err(lsm_error_to_syscall)?;
    if key == ipc_sysv::IPC_PRIVATE || msgflg & ipc_sysv::IPC_CREAT != 0 {
        auth.ipc_ns
            .prepare_ipc_objects()
            .map_err(|_| SyscallError::ENOSPC)?;
    }
    let id = ipc_sysv::msg_get(
        auth.ipc_ns_id,
        key,
        msgflg,
        auth.euid,
        auth.egid,
        auth.has_cap_ipc_owner,
    )?;
    Ok(id as usize)
}

/// msgsnd(69) - append a message to a System V message queue.
pub(super) fn sys_msgsnd(msqid: i32, msgp: *const u8, msgsz: usize, msgflg: i32) -> SyscallResult {
    if msgp.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if msgsz > ipc_sysv::MSG_MAX_SIZE {
        return Err(SyscallError::EINVAL);
    }
    let auth = current_ipc_auth()?;
    let ipc_ctx = lsm::IpcCtx::new(msqid as u64, msgsz);
    lsm::hook_ipc_send(&auth.lsm_ctx, &ipc_ctx).map_err(lsm_error_to_syscall)?;

    let mut mtype_bytes = [0u8; 8];
    copy_from_user_slice(msgp, &mut mtype_bytes)?;
    let mtype = i64::from_ne_bytes(mtype_bytes);
    if mtype <= 0 {
        return Err(SyscallError::EINVAL);
    }

    let mut payload = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, msgsz)
        .map_err(|_| SyscallError::ENOMEM)?;
    if msgsz > 0 {
        let data_ptr = (msgp as usize).checked_add(8).ok_or(SyscallError::EFAULT)? as *const u8;
        copy_from_user_slice(data_ptr, payload.as_mut_slice())?;
    }

    ipc_sysv::msg_send(
        auth.ipc_ns_id,
        msqid,
        mtype,
        payload.as_slice(),
        msgflg,
        auth.tgid as i32,
        auth.euid,
        auth.egid,
        auth.has_cap_ipc_owner,
    )?;
    Ok(0)
}

/// msgrcv(70) - receive a message from a System V message queue.
pub(super) fn sys_msgrcv(
    msqid: i32,
    msgp: *mut u8,
    msgsz: usize,
    msgtyp: i64,
    msgflg: i32,
) -> SyscallResult {
    if msgp.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if msgsz > ipc_sysv::MSG_HARD_QBYTES {
        return Err(SyscallError::EINVAL);
    }
    let auth = current_ipc_auth()?;
    let ipc_ctx = lsm::IpcCtx::new(msqid as u64, msgsz);
    lsm::hook_ipc_recv(&auth.lsm_ctx, &ipc_ctx).map_err(lsm_error_to_syscall)?;

    let (mtype, data) = ipc_sysv::msg_recv(
        auth.ipc_ns_id,
        msqid,
        msgsz,
        msgtyp,
        msgflg,
        auth.tgid as i32,
        auth.euid,
        auth.egid,
        auth.has_cap_ipc_owner,
    )?;
    copy_to_user_slice(msgp, &mtype.to_ne_bytes())?;
    if !data.is_empty() {
        let data_ptr = (msgp as usize).checked_add(8).ok_or(SyscallError::EFAULT)? as *mut u8;
        copy_to_user_slice(data_ptr, data.as_slice())?;
    }
    Ok(data.len())
}

/// msgctl(71) - System V message queue control operations.
pub(super) fn sys_msgctl(msqid: i32, cmd: i32, buf: *mut u8) -> SyscallResult {
    let auth = current_ipc_auth()?;
    let raw_cmd = cmd & !0x100; // Strip IPC_64 compatibility bit
    let msqid = if matches!(raw_cmd, MSG_STAT | MSG_STAT_ANY) {
        ipc_sysv::msg_id_at(auth.ipc_ns_id, msqid)?
    } else {
        msqid
    };
    let ipc_ctx = lsm::IpcCtx::new(msqid as u64, 0);
    lsm::hook_ipc_send(&auth.lsm_ctx, &ipc_ctx).map_err(lsm_error_to_syscall)?;

    match raw_cmd {
        IPC_STAT | MSG_STAT | MSG_STAT_ANY => {
            if buf.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let mut ds = ipc_sysv::msg_ctl_stat(
                auth.ipc_ns_id,
                msqid,
                auth.euid,
                auth.egid,
                auth.has_cap_ipc_owner || raw_cmd == MSG_STAT_ANY,
            )?;
            map_perm_to_ns(&mut ds.msg_perm, &auth.user_ns);
            // lint-repr-c-copy: allow (MsqidDs is 120B Linux ABI struct)
            copy_to_user_struct(buf, &ds)?;
            if raw_cmd == MSG_STAT || raw_cmd == MSG_STAT_ANY {
                Ok(msqid as usize)
            } else {
                Ok(0)
            }
        }
        IPC_SET => {
            if buf.is_null() {
                return Err(SyscallError::EFAULT);
            }
            // lint-repr-c-copy: allow (MsqidDs is 120B Linux ABI struct)
            let mut ds: MsqidDs = copy_from_user_struct(buf)?;
            map_perm_from_ns(&mut ds.msg_perm, &auth.user_ns)?;
            ipc_sysv::msg_ctl_set(
                auth.ipc_ns_id,
                msqid,
                &ds,
                auth.euid,
                auth.has_cap_sys_admin,
            )?;
            Ok(0)
        }
        IPC_RMID => {
            ipc_sysv::msg_ctl_rmid(auth.ipc_ns_id, msqid, auth.euid, auth.has_cap_sys_admin)?;
            Ok(0)
        }
        IPC_INFO | MSG_INFO => {
            if buf.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let (max_index, info) = ipc_sysv::msg_info(auth.ipc_ns_id, raw_cmd == MSG_INFO);
            // lint-repr-c-copy: allow (MsgInfo is 32B Linux ABI struct)
            copy_to_user_struct(buf, &info)?;
            Ok(max_index)
        }
        _ => Err(SyscallError::EINVAL),
    }
}

// ============================================================================
// 4. POSIX Message Queues: mq_open(240), mq_unlink(241), mq_timedsend(242),
//    mq_timedreceive(243), mq_notify(244), mq_getsetattr(245)
// ============================================================================

fn lookup_mq_handle(mqdes: i32) -> Result<(u64, bool, bool, bool), SyscallError> {
    if mqdes < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    crate::process::with_process_ref(
        pid,
        |process| -> Result<(u64, bool, bool, bool), SyscallError> {
            let proc = process.lock();
            let fd_obj = proc.get_fd(mqdes).ok_or(SyscallError::EBADF)?;
            let mq_file = fd_obj
                .as_any()
                .downcast_ref::<MqFile>()
                .ok_or(SyscallError::EBADF)?;
            Ok((
                mq_file.mq_id,
                mq_file.readable,
                mq_file.writable,
                mq_file.is_nonblock(),
            ))
        },
    )
    .ok_or(SyscallError::ESRCH)?
}

/// mq_open(240) - open or create a POSIX message queue.
pub(super) fn sys_mq_open(
    name: *const u8,
    oflag: i32,
    mode: u32,
    attr: *const u8,
) -> SyscallResult {
    let auth = current_ipc_auth()?;
    let ipc_ctx = lsm::IpcCtx::new(0, 0);
    lsm::hook_ipc_send(&auth.lsm_ctx, &ipc_ctx).map_err(lsm_error_to_syscall)?;

    let oflag_u32 = oflag as u32;
    let parsed_attr: Option<MqAttr> = if (oflag_u32 & O_CREAT_MQ) != 0 && !attr.is_null() {
        // lint-repr-c-copy: allow (MqAttr is 64B Linux ABI struct)
        Some(copy_from_user_struct(attr)?)
    } else {
        None
    };

    let accmode = oflag_u32 & O_ACCMODE_MQ;
    if accmode > O_RDWR_MQ {
        return Err(SyscallError::EINVAL);
    }
    let readable = accmode == O_RDONLY_MQ || accmode == O_RDWR_MQ;
    let writable = accmode == O_WRONLY_MQ || accmode == O_RDWR_MQ;
    let nonblock = (oflag_u32 & O_NONBLOCK_MQ) != 0;
    let cloexec = (oflag_u32 & O_CLOEXEC_MQ) != 0;

    if oflag_u32 & O_CREAT_MQ != 0 {
        auth.ipc_ns
            .prepare_ipc_objects()
            .map_err(|_| SyscallError::ENOSPC)?;
    }
    let proc_arc = get_process(auth.pid).ok_or(SyscallError::ESRCH)?;
    let descriptor = crate::process::FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
        .map_err(|_| SyscallError::ENOMEM)?;
    let open_desc = super::abi::MqOpenDesc::try_prepare()?;
    let fd_reservation = FdPublicationReservation::try_new(proc_arc, cloexec)?;

    let (mq_id, mq_arc) = with_user_path_str(name, |name_str| {
        ipc_sysv::mq_open_arc_with_limits(
            auth.ipc_ns_id,
            name_str,
            oflag_u32,
            mode,
            auth.umask,
            parsed_attr,
            auth.ruid,
            auth.euid,
            auth.egid,
            auth.has_cap_dac_override,
            auth.has_cap_sys_resource,
            auth.rlimit_msgqueue,
        )
    })?;

    let desc = descriptor.finalize(MqFile::from_arc_with_desc(
        mq_id, mq_arc, open_desc, readable, writable, nonblock,
    ));
    match fd_reservation.install(desc) {
        Ok(fd) => Ok(fd as usize),
        Err(desc) => {
            drop(desc);
            Err(SyscallError::EMFILE)
        }
    }
}

/// mq_unlink(241) - remove a POSIX message queue name.
pub(super) fn sys_mq_unlink(name: *const u8) -> SyscallResult {
    let auth = current_ipc_auth()?;
    let ipc_ctx = lsm::IpcCtx::new(0, 0);
    lsm::hook_ipc_send(&auth.lsm_ctx, &ipc_ctx).map_err(lsm_error_to_syscall)?;
    with_user_path_str(name, |name_str| {
        ipc_sysv::mq_unlink(auth.ipc_ns_id, name_str, auth.euid, auth.has_cap_sys_admin)
    })?;
    Ok(0)
}

/// mq_timedsend(242) - send a message to a POSIX message queue with optional deadline.
pub(super) fn sys_mq_timedsend(
    mqdes: i32,
    msg_ptr: *const u8,
    msg_len: usize,
    msg_prio: u32,
    abs_timeout: *const u8,
) -> SyscallResult {
    if msg_len > 0 && msg_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if msg_len > ipc_sysv::MQ_HARD_MSGSIZE {
        return Err(SyscallError::EMSGSIZE);
    }
    let auth = current_ipc_auth()?;
    let (mq_id, _readable, writable, nonblock) = lookup_mq_handle(mqdes)?;
    if !writable {
        return Err(SyscallError::EBADF);
    }
    let ipc_ctx = lsm::IpcCtx::new(mq_id, msg_len);
    lsm::hook_ipc_send(&auth.lsm_ctx, &ipc_ctx).map_err(lsm_error_to_syscall)?;

    let abs_dl = copy_user_timespec_abs_ns(abs_timeout)?;
    let mut payload = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, msg_len)
        .map_err(|_| SyscallError::ENOMEM)?;
    if msg_len > 0 {
        copy_from_user_slice(msg_ptr, payload.as_mut_slice())?;
    }
    let mq = ipc_sysv::get_mq(mq_id).ok_or(SyscallError::EBADF)?;
    mq.timedsend(payload.as_slice(), msg_prio, nonblock, abs_dl)?;
    Ok(0)
}

/// mq_timedreceive(243) - receive a message from a POSIX message queue with optional deadline.
pub(super) fn sys_mq_timedreceive(
    mqdes: i32,
    msg_ptr: *mut u8,
    msg_len: usize,
    msg_prio: *mut u32,
    abs_timeout: *const u8,
) -> SyscallResult {
    if msg_len > 0 && msg_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let auth = current_ipc_auth()?;
    let (mq_id, readable, _writable, nonblock) = lookup_mq_handle(mqdes)?;
    if !readable {
        return Err(SyscallError::EBADF);
    }
    let ipc_ctx = lsm::IpcCtx::new(mq_id, msg_len);
    lsm::hook_ipc_recv(&auth.lsm_ctx, &ipc_ctx).map_err(lsm_error_to_syscall)?;

    let abs_dl = copy_user_timespec_abs_ns(abs_timeout)?;
    let mq = ipc_sysv::get_mq(mq_id).ok_or(SyscallError::EBADF)?;
    let (prio, data) = mq.timedreceive(msg_len, nonblock, abs_dl)?;
    if !data.is_empty() {
        copy_to_user_slice(msg_ptr, data.as_slice())?;
    }
    if !msg_prio.is_null() {
        copy_to_user_slice(msg_prio as *mut u8, &prio.to_ne_bytes())?;
    }
    Ok(data.len())
}

/// mq_notify(244) - register or unregister asynchronous notification on a POSIX message queue.
pub(super) fn sys_mq_notify(mqdes: i32, sevp: *const u8) -> SyscallResult {
    let auth = current_ipc_auth()?;
    let (mq_id, _readable, _writable, _nonblock) = lookup_mq_handle(mqdes)?;
    let ipc_ctx = lsm::IpcCtx::new(mq_id, 0);
    lsm::hook_ipc_send(&auth.lsm_ctx, &ipc_ctx).map_err(lsm_error_to_syscall)?;

    let ev: Option<SigEvent> = if sevp.is_null() {
        None
    } else {
        // lint-repr-c-copy: allow (SigEvent is 64B Linux ABI struct)
        Some(copy_from_user_struct(sevp)?)
    };
    let mq = ipc_sysv::get_mq(mq_id).ok_or(SyscallError::EBADF)?;
    let sig_id = crate::process::current_signal_identity().ok_or(SyscallError::ESRCH)?;
    mq.set_notify(auth.tgid, sig_id.group_id, sig_id.mm_exec_gen, ev)?;
    Ok(0)
}

/// Fast-leaf `semop(65)` / `semtimedop(220)` for single-op non-blocking calls.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_semop_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    ipc_ns_id: u64,
    tgid: usize,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
    semid: i32,
    sops: *const u8,
    nsops: usize,
    timeout: *const u8,
) -> Option<SyscallResult> {
    if nsops == 0 || nsops > ipc_sysv::FAST_SEM_MAX_OPS || sops.is_null() {
        return None;
    }
    if !timeout.is_null() {
        let mut ts_raw = [0u8; 16];
        if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut ts_raw, timeout).is_err() {
            return Some(Err(SyscallError::EFAULT));
        }
        let tv_sec = i64::from_ne_bytes(ts_raw[0..8].try_into().unwrap());
        let tv_nsec = i64::from_ne_bytes(ts_raw[8..16].try_into().unwrap());
        if tv_sec < 0 || !(0..1_000_000_000).contains(&tv_nsec) {
            return Some(Err(SyscallError::EINVAL));
        }
    }
    let elem_size = core::mem::size_of::<Sembuf>();
    let total_bytes = nsops * elem_size;
    let mut raw = [0u8; ipc_sysv::FAST_SEM_MAX_OPS * core::mem::size_of::<Sembuf>()];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut raw[..total_bytes], sops).is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    let mut ops = [Sembuf::default(); ipc_sysv::FAST_SEM_MAX_OPS];
    for (i, slot) in ops.iter_mut().take(nsops).enumerate() {
        // lint-repr-c-copy: allow (Sembuf is 6B packed Linux ABI struct)
        *slot =
            unsafe { core::ptr::read_unaligned(raw.as_ptr().add(i * elem_size).cast::<Sembuf>()) };
    }
    ipc_sysv::try_sem_op_batch_nonblock(
        ipc_ns_id,
        semid,
        &ops[..nsops],
        tgid,
        euid,
        egid,
        has_cap_ipc_owner,
    )
    .map(|r| r.map(|()| 0))
}

/// Fast-leaf `msgsnd(69)` for small payloads (`<= 256B`) when non-blocking.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_msgsnd_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    ipc_ns_id: u64,
    tgid: usize,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
    msqid: i32,
    msgp: *const u8,
    msgsz: usize,
    msgflg: i32,
) -> Option<SyscallResult> {
    if msgp.is_null() || msgsz > ipc_sysv::INLINE_IPC_PAYLOAD_CAP {
        return None;
    }
    let total = 8 + msgsz;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 8 + ipc_sysv::INLINE_IPC_PAYLOAD_CAP];
    if crate::usercopy::copy_from_user_uninit_on_cpu(cpu, pid, &mut stack[..total], msgp).is_err() {
        return Some(Err(SyscallError::EFAULT));
    }
    // SAFETY: `copy_from_user_uninit_on_cpu` initialized `stack[..total]`.
    // lint-repr-c-copy: allow (raw initialized byte staging buffer)
    let raw = unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), total) };
    let mtype = i64::from_ne_bytes(raw[..8].try_into().unwrap());
    if mtype <= 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let payload_slice = &raw[8..total];
    ipc_sysv::try_msg_send_nonblock(
        ipc_ns_id,
        msqid,
        mtype,
        payload_slice,
        msgflg,
        tgid as i32,
        euid,
        egid,
        has_cap_ipc_owner,
    )
    .map(|r| r.map(|()| 0))
}

/// Fast-leaf `msgrcv(70)` when a matching message is immediately available.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_msgrcv_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    ipc_ns_id: u64,
    tgid: usize,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
    msqid: i32,
    msgp: *mut u8,
    msgsz: usize,
    msgtyp: i64,
    msgflg: i32,
) -> Option<SyscallResult> {
    if msgp.is_null() || msgsz > ipc_sysv::INLINE_IPC_PAYLOAD_CAP {
        return None;
    }
    let mut out_buf =
        [core::mem::MaybeUninit::<u8>::uninit(); 8 + ipc_sysv::INLINE_IPC_PAYLOAD_CAP];
    let res = ipc_sysv::try_msg_recv_nonblock_into(
        ipc_ns_id,
        msqid,
        &mut out_buf[8..8 + ipc_sysv::INLINE_IPC_PAYLOAD_CAP],
        msgsz,
        msgtyp,
        msgflg,
        tgid as i32,
        euid,
        egid,
        has_cap_ipc_owner,
    )?;
    match res {
        Ok((mtype, copy_len)) => {
            let mtype_bytes = mtype.to_ne_bytes();
            // SAFETY: writing 8 initialized bytes to `out_buf[..8]`.
            // lint-repr-c-copy: allow (8-byte native i64 mtype header into raw byte staging buffer)
            unsafe {
                core::ptr::copy_nonoverlapping(
                    mtype_bytes.as_ptr(),
                    out_buf.as_mut_ptr().cast::<u8>(),
                    8,
                );
            }
            let total = 8 + copy_len;
            // SAFETY: `out_buf[..total]` is fully initialized (`8` header + `copy_len` payload).
            // lint-repr-c-copy: allow (raw initialized byte staging buffer)
            let raw = unsafe { core::slice::from_raw_parts(out_buf.as_ptr().cast::<u8>(), total) };
            if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, msgp, raw).is_err() {
                return Some(Err(SyscallError::EFAULT));
            }
            Some(Ok(copy_len))
        }
        Err(e) => Some(Err(e)),
    }
}

/// Fast-leaf `mq_open(240)` (zero `Process.lock()`, single `AdmittedString`, `MQ_RECYCLE_POOL`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_mq_open_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    ipc_ns_id: u64,
    files_ptr: usize,
    fs_ptr: usize,
    rlim_nofile_cur: u32,
    euid: u32,
    egid: u32,
    has_cap_dac_override: bool,
    name: *const u8,
    oflag: i32,
    mode: u32,
    attr: *const u8,
) -> Option<SyscallResult> {
    // Queue creation must enforce live `RLIMIT_MSGQUEUE`, `CAP_SYS_RESOURCE`,
    // and child-namespace retirement pinning through the full `sys_mq_open` path.
    if (oflag as u32 & O_CREAT_MQ) != 0 {
        return None;
    }
    if files_ptr == 0 || fs_ptr == 0 || name.is_null() {
        return None;
    }
    let oflag_u32 = oflag as u32;
    let accmode = oflag_u32 & O_ACCMODE_MQ;
    if accmode > O_RDWR_MQ {
        return Some(Err(SyscallError::EINVAL));
    }
    let parsed_attr: Option<MqAttr> = if (oflag_u32 & O_CREAT_MQ) != 0 && !attr.is_null() {
        let mut raw = [0u8; core::mem::size_of::<MqAttr>()];
        if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut raw, attr).is_err() {
            return Some(Err(SyscallError::EFAULT));
        }
        // lint-repr-c-copy: allow (MqAttr is 64B Linux ABI struct)
        Some(unsafe { core::ptr::read_unaligned(raw.as_ptr().cast::<MqAttr>()) })
    } else {
        None
    };
    let addr = name as usize;
    let probe_len = (4096 - (addr & 0xfff)).min(128);
    let mut name_buf = [0u8; 128];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut name_buf[..probe_len], name)
        .is_err()
    {
        return None;
    }
    let nul = name_buf[..probe_len].iter().position(|&b| b == 0)?;
    let name_str = core::str::from_utf8(&name_buf[..nul]).ok()?;
    let readable = accmode == O_RDONLY_MQ || accmode == O_RDWR_MQ;
    let writable = accmode == O_WRONLY_MQ || accmode == O_RDWR_MQ;
    let nonblock = (oflag_u32 & O_NONBLOCK_MQ) != 0;
    let cloexec = (oflag_u32 & O_CLOEXEC_MQ) != 0;
    let umask = unsafe { (*(fs_ptr as *const crate::fs_context::FsContextHandle)).umask() as u32 };
    let descriptor = match crate::process::FileDescriptor::try_prepare(mm::HeapClass::CoreProcess) {
        Ok(d) => d,
        Err(_) => return Some(Err(SyscallError::ENOMEM)),
    };
    let open_desc = match super::abi::MqOpenDesc::try_prepare() {
        Ok(d) => d,
        Err(e) => return Some(Err(e)),
    };
    let (mq_id, mq_arc) = match ipc_sysv::mq_open_arc(
        ipc_ns_id,
        name_str,
        oflag_u32,
        mode,
        umask,
        parsed_attr,
        euid,
        egid,
        has_cap_dac_override,
    ) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let desc = descriptor.finalize(MqFile::from_arc_with_desc(
        mq_id, mq_arc, open_desc, readable, writable, nonblock,
    ));
    let limit = (rlim_nofile_cur.min(crate::process::MAX_FD as u32)) as i32;
    let res = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            files.allocate_fd_from_with_cloexec(desc, 0, cloexec, limit)
        })
    };
    match res {
        Ok(fd) => Some(Ok(fd as usize)),
        Err(desc) => {
            drop(desc);
            Some(Err(SyscallError::EMFILE))
        }
    }
}

/// Fast-leaf `mq_unlink(241)` (zero `Process.lock()`, single `AdmittedString`, `MQ_RECYCLE_POOL`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_mq_unlink_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    ipc_ns_id: u64,
    euid: u32,
    has_cap_sys_admin: bool,
    name: *const u8,
) -> Option<SyscallResult> {
    if name.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let addr = name as usize;
    let probe_len = (4096 - (addr & 0xfff)).min(128);
    let mut name_buf = [0u8; 128];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut name_buf[..probe_len], name)
        .is_err()
    {
        return None;
    }
    let nul = name_buf[..probe_len].iter().position(|&b| b == 0)?;
    let name_str = core::str::from_utf8(&name_buf[..nul]).ok()?;
    Some(ipc_sysv::mq_unlink(ipc_ns_id, name_str, euid, has_cap_sys_admin).map(|()| 0))
}

/// Fast-leaf `mq_timedsend(242)` via `files_ptr` (zero `Arc` clone when uncontended).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_mq_timedsend_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    mqdes: i32,
    msg_ptr: *const u8,
    msg_len: usize,
    msg_prio: u32,
    abs_timeout: *const u8,
) -> Option<SyscallResult> {
    if files_ptr == 0 || mqdes < 0 || msg_len > ipc_sysv::INLINE_IPC_PAYLOAD_CAP {
        return None;
    }
    if msg_len > 0 && msg_ptr.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    if !abs_timeout.is_null() && copy_user_timespec_abs_ns(abs_timeout).is_err() {
        return None;
    }
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); ipc_sysv::INLINE_IPC_PAYLOAD_CAP];
    let payload_slice: &[u8] = if msg_len > 0 {
        if crate::usercopy::copy_from_user_uninit_on_cpu(cpu, pid, &mut stack[..msg_len], msg_ptr)
            .is_err()
        {
            return Some(Err(SyscallError::EFAULT));
        }
        // SAFETY: `copy_from_user_uninit_on_cpu` initialized `stack[..msg_len]`.
        // lint-repr-c-copy: allow (raw initialized byte buffer)
        unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), msg_len) }
    } else {
        &[]
    };
    enum FastMqSend {
        Done(SyscallResult),
        NeedArc(alloc::sync::Arc<ipc_sysv::PosixMq>, bool),
    }
    let step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let desc = files.get_fd_direct(mqdes)?;
            let mq_file = desc.as_any().downcast_ref::<MqFile>()?;
            if !mq_file.writable {
                return Some(FastMqSend::Done(Err(SyscallError::EBADF)));
            }
            let mq = mq_file.mq.as_ref()?;
            let nonblock = mq_file.is_nonblock();
            if let Some(res) = mq.try_send_fast_in_fd_lock(payload_slice, msg_prio, nonblock) {
                Some(FastMqSend::Done(res.map(|()| 0)))
            } else {
                Some(FastMqSend::NeedArc(alloc::sync::Arc::clone(mq), nonblock))
            }
        })
    }?;
    match step {
        FastMqSend::Done(r) => Some(r),
        FastMqSend::NeedArc(mq, nonblock) => mq
            .try_send_nonblock(payload_slice, msg_prio, nonblock)
            .map(|r| r.map(|()| 0)),
    }
}

/// Fast-leaf `mq_timedreceive(243)` via `files_ptr` (zero `Arc` clone & zero 272B copy).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_mq_timedreceive_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    mqdes: i32,
    msg_ptr: *mut u8,
    msg_len: usize,
    msg_prio: *mut u32,
    abs_timeout: *const u8,
) -> Option<SyscallResult> {
    if files_ptr == 0 || mqdes < 0 {
        return None;
    }
    if msg_len > 0 && msg_ptr.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    if !abs_timeout.is_null() && copy_user_timespec_abs_ns(abs_timeout).is_err() {
        return None;
    }
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); ipc_sysv::INLINE_IPC_PAYLOAD_CAP];
    enum FastMqRecv {
        Inline(Result<(u32, usize), SyscallError>),
        NeedArc(alloc::sync::Arc<ipc_sysv::PosixMq>, bool),
    }
    let step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let desc = files.get_fd_direct(mqdes)?;
            let mq_file = desc.as_any().downcast_ref::<MqFile>()?;
            if !mq_file.readable {
                return Some(FastMqRecv::Inline(Err(SyscallError::EBADF)));
            }
            let mq = mq_file.mq.as_ref()?;
            let nonblock = mq_file.is_nonblock();
            if let Some(res) = mq.try_receive_fast_into_in_fd_lock(&mut stack, msg_len, nonblock) {
                Some(FastMqRecv::Inline(res))
            } else {
                Some(FastMqRecv::NeedArc(alloc::sync::Arc::clone(mq), nonblock))
            }
        })
    }?;
    match step {
        FastMqRecv::Inline(Ok((prio, n))) => {
            if n > 0 && !msg_prio.is_null() {
                // SAFETY: `try_receive_fast_into_in_fd_lock` initialized `stack[..n]`.
                // lint-repr-c-copy: allow (raw initialized byte staging buffer)
                let slice = unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), n) };
                let prio_bytes = prio.to_ne_bytes();
                let segs: [(*mut u8, &[u8]); 2] =
                    [(msg_ptr, slice), (msg_prio as *mut u8, &prio_bytes)];
                if crate::usercopy::copy_to_user_segs_on_cpu(cpu, pid, &segs).is_err() {
                    return Some(Err(SyscallError::EFAULT));
                }
            } else {
                if n > 0 {
                    // SAFETY: `try_receive_fast_into_in_fd_lock` initialized `stack[..n]`.
                    // lint-repr-c-copy: allow (raw initialized byte staging buffer)
                    let slice =
                        unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), n) };
                    if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, msg_ptr, slice).is_err()
                    {
                        return Some(Err(SyscallError::EFAULT));
                    }
                }
                if !msg_prio.is_null()
                    && crate::usercopy::copy_to_user_safe_on_cpu(
                        cpu,
                        pid,
                        msg_prio as *mut u8,
                        &prio.to_ne_bytes(),
                    )
                    .is_err()
                {
                    return Some(Err(SyscallError::EFAULT));
                }
            }
            Some(Ok(n))
        }
        FastMqRecv::Inline(Err(e)) => Some(Err(e)),
        FastMqRecv::NeedArc(mq, nonblock) => {
            let res = mq.try_receive_nonblock(msg_len, nonblock)?;
            match res {
                Ok((prio, data)) => {
                    if !data.is_empty()
                        && crate::usercopy::copy_to_user_safe_on_cpu(
                            cpu,
                            pid,
                            msg_ptr,
                            data.as_slice(),
                        )
                        .is_err()
                    {
                        return Some(Err(SyscallError::EFAULT));
                    }
                    if !msg_prio.is_null()
                        && crate::usercopy::copy_to_user_safe_on_cpu(
                            cpu,
                            pid,
                            msg_prio as *mut u8,
                            &prio.to_ne_bytes(),
                        )
                        .is_err()
                    {
                        return Some(Err(SyscallError::EFAULT));
                    }
                    Some(Ok(data.len()))
                }
                Err(e) => Some(Err(e)),
            }
        }
    }
}

/// Fast-leaf `mq_getsetattr(245)` via `files_ptr` (zero `Arc` clone/drop + `on_cpu` usercopy).
#[inline(never)]
pub(super) fn sys_mq_getsetattr_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    mqdes: i32,
    newattr: *const u8,
    oldattr: *mut u8,
) -> Option<SyscallResult> {
    if files_ptr == 0 || mqdes < 0 || !newattr.is_null() {
        return None;
    }
    let attr = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let desc = files.get_fd_direct(mqdes)?;
            let mq_file = desc.as_any().downcast_ref::<MqFile>()?;
            let mq = mq_file.mq.as_ref()?;
            Some(mq.getattr(mq_file.is_nonblock()))
        })
    }?;
    if !oldattr.is_null() {
        // lint-repr-c-copy: allow (MqAttr is 64B Linux ABI struct with explicit zeroed _pad)
        let raw = unsafe {
            core::slice::from_raw_parts(
                &attr as *const MqAttr as *const u8,
                core::mem::size_of::<MqAttr>(),
            )
        };
        if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, oldattr, raw).is_err() {
            return Some(Err(SyscallError::EFAULT));
        }
    }
    Some(Ok(0))
}

/// Fast-leaf `mq_notify(244)` via `files_ptr` (zero `PROCESS_TABLE` / `Arc` clone / `MmLock`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_mq_notify_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    tg_ptr: usize,
    proc_ptr: usize,
    tgid: usize,
    mqdes: i32,
    sevp: *const u8,
) -> Option<SyscallResult> {
    if files_ptr == 0 || tg_ptr == 0 || proc_ptr == 0 || mqdes < 0 {
        return None;
    }
    let ev: Option<SigEvent> = if sevp.is_null() {
        None
    } else {
        let mut raw = [0u8; core::mem::size_of::<SigEvent>()];
        if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut raw, sevp).is_err() {
            return Some(Err(SyscallError::EFAULT));
        }
        // lint-repr-c-copy: allow (SigEvent is 64B Linux ABI struct)
        Some(unsafe { core::ptr::read_unaligned(raw.as_ptr().cast::<SigEvent>()) })
    };
    // Lock-free ThreadGroup::id() read; only touch proc_ptr (without PROCESS_TABLE
    // or MmLock) when registering a new notification (`ev.is_some()`).
    let group_id = unsafe { crate::process::thread_group_id_from_ptr(tg_ptr) };
    let mm_exec_gen = if ev.is_some() {
        unsafe { crate::process::mm_exec_gen_from_proc_ptr(proc_ptr) }
    } else {
        0
    };
    let res = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let desc = files.get_fd_direct(mqdes)?;
            let mq_file = desc.as_any().downcast_ref::<MqFile>()?;
            let mq = mq_file.mq.as_ref()?;
            Some(mq.set_notify(tgid, group_id, mm_exec_gen, ev).map(|()| 0))
        })
    }?;
    Some(res)
}

/// Fast-leaf `semget(64)` under root user_ns + permissive LSM (zero `Process.lock()`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_semget_fast_on_cpu(
    ipc_ns_id: u64,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
    key: i32,
    nsems: i32,
    semflg: i32,
) -> Option<SyscallResult> {
    // Child namespace creation needs a strong pin and a retirement slot.
    if ipc_ns_id != 0 && (key == ipc_sysv::IPC_PRIVATE || semflg & ipc_sysv::IPC_CREAT != 0) {
        return None;
    }
    Some(
        ipc_sysv::sem_get(ipc_ns_id, key, nsems, semflg, euid, egid, has_cap_ipc_owner)
            .map(|id| id as usize),
    )
}

/// Fast-leaf `semctl(66)` for common single-sem / stat / rmid operations (zero `Process.lock()`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_semctl_fast_on_cpu(
    ipc_ns_id: u64,
    tgid: usize,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
    has_cap_sys_admin: bool,
    semid: i32,
    semnum: i32,
    cmd: i32,
    arg: usize,
) -> Option<SyscallResult> {
    let raw_cmd = cmd & !0x100;
    if !matches!(
        raw_cmd,
        GETVAL | GETPID | GETNCNT | GETZCNT | SETVAL | IPC_RMID
    ) {
        return None;
    }
    let res = match raw_cmd {
        IPC_RMID => ipc_sysv::sem_ctl_rmid(ipc_ns_id, semid, euid, has_cap_sys_admin).map(|()| 0),
        _ => ipc_sysv::sem_ctl_single(
            ipc_ns_id,
            semid,
            semnum,
            raw_cmd,
            arg as i32,
            tgid as i32,
            euid,
            egid,
            has_cap_ipc_owner,
        ),
    };
    Some(res)
}

/// Fast-leaf `shmctl(31)` for `IPC_STAT` / `IPC_RMID` (zero `Process.lock()`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_shmctl_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    ipc_ns_id: u64,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
    has_cap_sys_admin: bool,
    shmid: i32,
    cmd: i32,
    buf: *mut u8,
) -> Option<SyscallResult> {
    let raw_cmd = cmd & !0x100;
    if !matches!(raw_cmd, IPC_STAT | IPC_RMID) {
        return None;
    }
    let res = match raw_cmd {
        IPC_STAT => {
            if buf.is_null() {
                Err(SyscallError::EFAULT)
            } else {
                match ipc_sysv::shm_stat(ipc_ns_id, shmid, euid, egid, has_cap_ipc_owner) {
                    Ok(ds) => {
                        // lint-repr-c-copy: allow (ShmidDs is dense Linux ABI struct)
                        let raw = unsafe {
                            core::slice::from_raw_parts(
                                &ds as *const _ as *const u8,
                                core::mem::size_of_val(&ds),
                            )
                        };
                        crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, raw)
                            .map(|()| 0)
                            .map_err(|_| SyscallError::EFAULT)
                    }
                    Err(e) => Err(e),
                }
            }
        }
        IPC_RMID => ipc_sysv::shm_rmid(ipc_ns_id, shmid, euid, has_cap_sys_admin).map(|()| 0),
        _ => unreachable!(),
    };
    Some(res)
}

/// Fast-leaf `msgget(68)` (zero `Process.lock()`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_msgget_fast_on_cpu(
    ipc_ns_id: u64,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
    key: i32,
    msgflg: i32,
) -> Option<SyscallResult> {
    // Child namespace creation needs a strong pin and a retirement slot.
    if ipc_ns_id != 0 && (key == ipc_sysv::IPC_PRIVATE || msgflg & ipc_sysv::IPC_CREAT != 0) {
        return None;
    }
    Some(
        ipc_sysv::msg_get(ipc_ns_id, key, msgflg, euid, egid, has_cap_ipc_owner)
            .map(|id| id as usize),
    )
}

/// Fast-leaf `msgctl(71)` for `IPC_STAT` / `IPC_RMID` (zero `Process.lock()`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_msgctl_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    ipc_ns_id: u64,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
    has_cap_sys_admin: bool,
    msqid: i32,
    cmd: i32,
    buf: *mut u8,
) -> Option<SyscallResult> {
    let raw_cmd = cmd & !0x100;
    if !matches!(raw_cmd, IPC_STAT | IPC_RMID) {
        return None;
    }
    let res = match raw_cmd {
        IPC_STAT => {
            if buf.is_null() {
                Err(SyscallError::EFAULT)
            } else {
                match ipc_sysv::msg_ctl_stat(ipc_ns_id, msqid, euid, egid, has_cap_ipc_owner) {
                    Ok(ds) => {
                        // lint-repr-c-copy: allow (MsqidDs is dense Linux ABI struct)
                        let raw = unsafe {
                            core::slice::from_raw_parts(
                                &ds as *const _ as *const u8,
                                core::mem::size_of_val(&ds),
                            )
                        };
                        crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, raw)
                            .map(|()| 0)
                            .map_err(|_| SyscallError::EFAULT)
                    }
                    Err(e) => Err(e),
                }
            }
        }
        IPC_RMID => ipc_sysv::msg_ctl_rmid(ipc_ns_id, msqid, euid, has_cap_sys_admin).map(|()| 0),
        _ => unreachable!(),
    };
    Some(res)
}

/// mq_getsetattr(245) - get and/or set POSIX message queue attributes.
pub(super) fn sys_mq_getsetattr(mqdes: i32, newattr: *const u8, oldattr: *mut u8) -> SyscallResult {
    let auth = current_ipc_auth()?;
    let (mq_id, _readable, _writable, old_nonblock) = lookup_mq_handle(mqdes)?;
    let ipc_ctx = lsm::IpcCtx::new(mq_id, 0);
    lsm::hook_ipc_send(&auth.lsm_ctx, &ipc_ctx).map_err(lsm_error_to_syscall)?;

    let mq = ipc_sysv::get_mq(mq_id).ok_or(SyscallError::EBADF)?;
    let old = mq.getattr(old_nonblock);

    if !newattr.is_null() {
        // lint-repr-c-copy: allow (MqAttr is 64B Linux ABI struct)
        let new: MqAttr = copy_from_user_struct(newattr)?;
        if (new.mq_flags as u64 & !(O_NONBLOCK_MQ as u64)) != 0 {
            return Err(SyscallError::EINVAL);
        }
        let new_nb = (new.mq_flags as u32 & O_NONBLOCK_MQ) != 0;
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        crate::process::with_process_ref(pid, |process| -> Result<(), SyscallError> {
            let proc = process.lock();
            let fd_obj = proc.get_fd(mqdes).ok_or(SyscallError::EBADF)?;
            let mq_file = fd_obj
                .as_any()
                .downcast_ref::<MqFile>()
                .ok_or(SyscallError::EBADF)?;
            mq_file.set_nonblock(new_nb);
            Ok(())
        })
        .ok_or(SyscallError::ESRCH)??;
    }

    if !oldattr.is_null() {
        // lint-repr-c-copy: allow (MqAttr is 64B Linux ABI struct)
        copy_to_user_struct(oldattr, &old)?;
    }
    Ok(0)
}
