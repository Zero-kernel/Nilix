//! Syscall family module: `sys` (split from monolithic `syscall.rs`, N2.0a).

use super::*;

// ============================================================================
// POSIX resource limits (getrlimit/setrlimit/prlimit64)
// ============================================================================

/// Validate a proposed rlimit change (pure, unit-testable).
/// `cur > max` => EINVAL; RAISING the hard limit requires host-root (Linux
/// CAP_SYS_RESOURCE). `RLIMIT_NPROC` is enforced on fork/clone/execve; other
/// limits remain mostly advisory.
pub(super) fn validate_rlimit_change(
    old: crate::process::RLimit,
    nv: crate::process::RLimit,
    is_host_root: bool,
) -> Result<crate::process::RLimit, SyscallError> {
    if nv.rlim_cur > nv.rlim_max {
        return Err(SyscallError::EINVAL);
    }
    if nv.rlim_max > old.rlim_max && !is_host_root {
        return Err(SyscallError::EPERM);
    }
    Ok(nv)
}

/// getrlimit(resource, *rlimit) — read the current task's limit.
pub(super) fn sys_getrlimit(
    resource: u32,
    rlim_ptr: *mut u8,
    entry_proc: Option<&ProcessArc>,
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    if resource as usize >= crate::process::RLIMIT_NLIMITS {
        return Err(SyscallError::EINVAL);
    }
    if rlim_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let rl = if resource as usize == crate::process::RLIMIT_NOFILE {
        if let Some(cache) = fast_cache {
            if cache.rlim_nofile_cur != u32::MAX && cache.rlim_nofile_max != u32::MAX {
                Some(crate::process::RLimit {
                    rlim_cur: cache.rlim_nofile_cur as u64,
                    rlim_max: cache.rlim_nofile_max as u64,
                })
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    let rl = match rl {
        Some(cached) => cached,
        None => match entry_proc {
            Some(p) => p.lock().effective_rlimit(resource as usize),
            None => {
                let pid = current_pid().ok_or(SyscallError::ESRCH)?;
                crate::process::with_process_ref(pid, |p| {
                    p.lock().effective_rlimit(resource as usize)
                })
                .ok_or(SyscallError::ESRCH)?
            }
        },
    };
    let mut buf = [0u8; 16];
    buf[0..8].copy_from_slice(&rl.rlim_cur.to_le_bytes());
    buf[8..16].copy_from_slice(&rl.rlim_max.to_le_bytes());
    copy_to_user(rlim_ptr, &buf)?;
    Ok(0)
}

/// setrlimit(resource, *rlimit) — self-only; routes through prlimit64.
pub(super) fn sys_setrlimit(
    resource: u32,
    rlim_ptr: *const u8,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    sys_prlimit64(
        0,
        resource,
        rlim_ptr,
        core::ptr::null_mut(),
        entry_proc,
        None,
    )
}

/// Check whether `pid` refers to the calling task/process itself in its
/// owning PID namespace (matching `sys_getpid()` semantics: `pid == 0`, the
/// namespace-visible TGID for both leaders and non-leader threads, or the
/// caller's own namespace-visible TID). Never locks a foreign PCB.
fn prlimit64_pid_matches_self_locked(
    proc: &crate::process::Process,
    pid: ProcessId,
) -> Result<bool, SyscallError> {
    if pid == 0 {
        return Ok(true);
    }
    let ns_tid = crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain)
        .ok_or(SyscallError::EFAULT)?;
    if proc.tgid != proc.pid {
        if proc.ns_tgid == 0 {
            return Err(SyscallError::EFAULT);
        }
        Ok(pid == proc.ns_tgid || pid == ns_tid)
    } else {
        Ok(pid == ns_tid)
    }
}

/// prlimit64(pid, resource, *new, *old) — the modern interface musl/glibc route
/// get/setrlimit through. SELF-ONLY (never locks a foreign PCB).
pub(super) fn sys_prlimit64(
    raw_pid: i32,
    resource: u32,
    new_ptr: *const u8,
    old_ptr: *mut u8,
    entry_proc: Option<&ProcessArc>,
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    if resource as usize >= crate::process::RLIMIT_NLIMITS {
        return Err(SyscallError::EINVAL);
    }
    if raw_pid < 0 {
        return Err(SyscallError::ESRCH);
    }
    let pid = raw_pid as ProcessId;

    // Zero-lock fast path for read-only self `prlimit64(0, RLIMIT_NOFILE, NULL, old_ptr)`.
    if pid == 0 && new_ptr.is_null() && resource as usize == crate::process::RLIMIT_NOFILE {
        if let Some(cache) = fast_cache {
            if cache.rlim_nofile_cur != u32::MAX && cache.rlim_nofile_max != u32::MAX {
                if !old_ptr.is_null() {
                    let mut buf = [0u8; 16];
                    buf[0..8].copy_from_slice(&(cache.rlim_nofile_cur as u64).to_le_bytes());
                    buf[8..16].copy_from_slice(&(cache.rlim_nofile_max as u64).to_le_bytes());
                    copy_to_user(old_ptr, &buf)?;
                }
                return Ok(0);
            }
        }
    }

    let fallback;
    let self_proc = match entry_proc {
        Some(arc) => arc,
        None => {
            let self_pid = current_pid().ok_or(SyscallError::ESRCH)?;
            fallback = get_process(self_pid).ok_or(SyscallError::ESRCH)?;
            &fallback
        }
    };

    // SELF-GROUP ONLY: accept pid==0 (self), pid == caller's namespace-visible
    // TGID (what getpid() returns for both leaders and non-leader threads),
    // caller's own namespace-visible TID, or a live sibling TID in the same
    // thread group. Nonexistent PID => ESRCH; foreign live PID => EPERM.
    if pid != 0 {
        let (is_self, self_tgid, owning_pid_ns) = {
            let proc = self_proc.lock();
            let matched = prlimit64_pid_matches_self_locked(&proc, pid)?;
            (
                matched,
                proc.tgid,
                if matched {
                    None
                } else {
                    crate::pid_namespace::owning_namespace(&proc.pid_ns_chain)
                },
            )
        };
        if !is_self {
            let global_target_pid = match owning_pid_ns {
                Some(ns) => crate::pid_namespace::resolve_pid_in_namespace(&ns, pid),
                None => Some(pid),
            };
            let Some(global_pid) = global_target_pid else {
                return Err(SyscallError::ESRCH);
            };
            let Some(target_arc) = get_process(global_pid) else {
                return Err(SyscallError::ESRCH);
            };
            let same_group = target_arc.lock().tgid == self_tgid;
            if !same_group {
                return Err(SyscallError::EPERM);
            }
        }
    }

    // Read-only fast path (`new_ptr.is_null()`): no state mutation occurs, so
    // skip the redundant `verify_user_memory` page-table walk and
    // `current_is_host_root()` lock acquisition; `copy_to_user` handles faults
    // directly via the hardware exception table.
    if new_ptr.is_null() {
        let old = self_proc.lock().effective_rlimit(resource as usize);
        if !old_ptr.is_null() {
            let mut buf = [0u8; 16];
            buf[0..8].copy_from_slice(&old.rlim_cur.to_le_bytes());
            buf[8..16].copy_from_slice(&old.rlim_max.to_le_bytes());
            copy_to_user(old_ptr, &buf)?;
        }
        return Ok(0);
    }

    // Pre-validate the OLD-out destination up front when mutating: a genuine
    // mapped+writable preflight (validate_user_ptr_mut is bounds-only;
    // verify_user_memory(.., true) is the real check, mirroring sys_pipe/sys_clone)
    // so the install runs only after the destination is known-writable.
    if !old_ptr.is_null() {
        validate_user_ptr_mut(old_ptr, 16)?;
        verify_user_memory(old_ptr as *const u8, 16, true)?;
    }

    // Read NEW before the lock (copy_from_user can fault — BEFORE any mutation).
    let nv = {
        let mut b = [0u8; 16];
        copy_from_user(&mut b, new_ptr)?;
        let mut cur = [0u8; 8];
        cur.copy_from_slice(&b[0..8]);
        let mut max = [0u8; 8];
        max.copy_from_slice(&b[8..16]);
        crate::process::RLimit {
            rlim_cur: u64::from_le_bytes(cur),
            rlim_max: u64::from_le_bytes(max),
        }
    };

    let idx = resource as usize;
    let old = if idx == crate::process::RLIMIT_NPROC {
        prlimit64_update_nproc_authorized(self_proc, nv)?
    } else {
        prlimit64_update_shared_rlimit_authorized(self_proc, idx, nv)?
    };

    if !old_ptr.is_null() {
        let mut buf = [0u8; 16];
        buf[0..8].copy_from_slice(&old.rlim_cur.to_le_bytes());
        buf[8..16].copy_from_slice(&old.rlim_max.to_le_bytes());
        copy_to_user(old_ptr, &buf)?;
    }
    Ok(0)
}

/// Authorized thread-group-shared `RLIMIT_NPROC` update for `prlimit64`/`setrlimit`.
///
/// Acquires `CredentialAuthorization` BEFORE locking `self_proc` and holds it
/// across BOTH the `CAP_SYS_RESOURCE` check and the serialized `group.nproc`
/// validation/installation transaction, preventing a concurrent sibling from
/// revoking `CAP_SYS_RESOURCE` and lowering the hard limit between capability
/// evaluation and limit installation (canonical order: `CredentialAuthorization`
/// -> PCB -> `ThreadGroup::nproc`).
pub(crate) fn prlimit64_update_nproc_authorized(
    self_proc: &ProcessArc,
    nv: crate::process::RLimit,
) -> Result<crate::process::RLimit, SyscallError> {
    const MAX_CRED_SWAP_RETRIES: usize = 4;
    for _ in 0..MAX_CRED_SWAP_RETRIES {
        let creds_arc = self_proc.lock().shared_credentials();
        let cred_auth = creds_arc.begin_authorization();
        let mut proc = self_proc.lock();
        if !Arc::ptr_eq(&creds_arc, &proc.shared_credentials()) {
            drop(proc);
            drop(cred_auth);
            continue;
        }
        let can_raise_max =
            proc.user_ns.is_root() && cred_auth.read().has_cap(crate::process::CAP_SYS_RESOURCE);
        let res = proc.try_update_rlimit_nproc_locked(nv, can_raise_max);
        let changed = matches!(res, Ok((_, true)));
        if let Ok((old, _)) = res {
            if can_raise_max && nv.rlim_max > old.rlim_max {
                proc.thread_group.mark_acct_su();
            }
        }
        drop(proc);
        drop(cred_auth);
        let (old, _) = res?;
        if changed {
            crate::process::bump_syscall_slow_event_seq();
        }
        return Ok(old);
    }
    Err(SyscallError::EAGAIN)
}

/// Authorized thread-group-shared POSIX rlimit update for all non-`RLIMIT_NPROC`
/// resources (`kc-syscall-core-9`).
///
/// Acquires `CredentialAuthorization` BEFORE locking `self_proc`, validates and
/// installs atomically in `ThreadGroup` (`RLIMIT_GROUP_SLOTS`), and invalidates
/// sibling fast-path caches via `thread_group.bump_slow_event_seq()`.
fn prlimit64_update_shared_rlimit_authorized(
    self_proc: &ProcessArc,
    idx: usize,
    nv: crate::process::RLimit,
) -> Result<crate::process::RLimit, SyscallError> {
    const MAX_CRED_SWAP_RETRIES: usize = 4;
    for _ in 0..MAX_CRED_SWAP_RETRIES {
        let creds_arc = self_proc.lock().shared_credentials();
        let cred_auth = creds_arc.begin_authorization();
        let proc = self_proc.lock();
        if !Arc::ptr_eq(&creds_arc, &proc.shared_credentials()) {
            drop(proc);
            drop(cred_auth);
            continue;
        }
        let can_raise_max =
            proc.user_ns.is_root() && cred_auth.read().has_cap(crate::process::CAP_SYS_RESOURCE);
        let res = proc.thread_group.try_update_rlimit(idx, nv, can_raise_max);
        if let Ok((old, changed)) = res {
            if can_raise_max && nv.rlim_max > old.rlim_max {
                proc.thread_group.mark_acct_su();
            }
            if changed {
                proc.thread_group.bump_slow_event_seq();
            }
        }
        drop(proc);
        drop(cred_auth);
        let (old, _) = res?;
        return Ok(old);
    }
    Err(SyscallError::EAGAIN)
}

// ============================================================================
// 其他系统调用
// ============================================================================

/// A voluntary process-context yield in a kernel retry/wait loop is
/// also a safe deferred-work progress point, and MUST force a reschedule even
/// when `need_resched` is clear. IRQ-return scheduling remains deliberately
/// nonblocking.
#[inline]
pub(super) fn yield_with_deferred_work() {
    if crate::scheduler_hook::process_deferred_work_ready() {
        crate::scheduler_hook::drain_and_force_reschedule();
    } else {
        crate::force_reschedule();
    }
}

/// sys_yield - 主动让出CPU
pub(super) fn sys_yield() -> SyscallResult {
    // The combined U10-3 deferred-work drain and `ReschedOrigin::VoluntaryYield`
    // dispatch run once in `finish_syscall_tail()` right before returning to
    // user mode. This avoids pre-locking `PROCESS_TABLE` + PCB to flip
    // `Running -> Ready` (`prepare_switch()` already marks `old` Ready on an
    // actual switch) and eliminates the duplicate drain/reschedule while still
    // guaranteeing deferred work drains before any context switch away.
    Ok(0)
}

// ============================================================================
// CPU Affinity Syscalls (E.5 SMP Scheduler)
// ============================================================================

/// Debug macro for scheduler-related syscalls (defined early for use in functions below)
macro_rules! sched_affinity_debug {
    ($($arg:tt)*) => {
        #[cfg(feature = "sched_debug")]
        {
            kprintln!($($arg)*);
        }
    };
}

/// Check whether the calling task may SET another task's CPU affinity.
///
/// Self is always allowed. Foreign targets require an initial-namespace
/// CAP_SYS_NICE or ADMIN grant.
///
/// # Returns
/// - Ok(true) if allowed
/// - Ok(false) if not allowed (caller should return EPERM)
/// - Err if process lookup fails
#[inline]
pub(super) fn can_set_affinity(target_pid: ProcessId) -> Result<bool, SyscallError> {
    let caller = current_pid().ok_or(SyscallError::ESRCH)?;
    if caller == target_pid {
        return Ok(true);
    }

    crate::process::current_host_operation_check(crate::process::HostOperation::SetForeignAffinity)
        .map_err(crate::process::HostAuthError::to_syscall_error)
}

/// Check whether the calling task may GET another task's CPU affinity.
///
/// Per Linux semantics, sched_getaffinity is permissive (no EPERM for
/// cross-UID reads). However, PID namespace isolation MUST be enforced:
/// a container process must not be able to probe host processes by global PID.
///
/// Added PID namespace visibility check. Processes not visible
/// from the caller's namespace are treated as ESRCH.
#[inline]
pub(super) fn can_get_affinity(target_pid: ProcessId) -> Result<bool, SyscallError> {
    let target_arc = get_process(target_pid).ok_or(SyscallError::ESRCH)?;

    // Enforce PID namespace visibility.
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let caller_ns = {
        let proc_arc = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;
        let proc = proc_arc.lock();
        crate::pid_namespace::owning_namespace(&proc.pid_ns_chain)
    };
    if let Some(ns) = caller_ns {
        let visible = {
            let proc = target_arc.lock();
            crate::pid_namespace::is_visible_in_namespace(&ns, &proc.pid_ns_chain)
        };
        if !visible {
            return Err(SyscallError::ESRCH);
        }
    }

    Ok(true)
}

/// Get the authoritative mask of usable online CPUs.
///
/// This returns a bitmask where bit N is set if CPU N is available.
/// Used for normalizing affinity masks and for returning "all CPUs"
/// when allowed_cpus == 0.
#[inline]
pub(super) fn usable_cpu_mask() -> u64 {
    // Capacity is not topology. Returning capacity bits allowed
    // affinity to target registered-but-offline CPUs and misrepresented holes.
    cpu_local::online_cpu_mask()
}

/// Normalize affinity mask: mask off offline CPU IDs and reject empty masks.
///
/// # Returns
/// - Ok(mask) - Normalized mask with only valid CPU bits set
/// - Err(EINVAL) - If the normalized mask is empty (no valid CPUs)
#[inline]
pub(super) fn normalize_affinity_mask(mask: u64) -> Result<u64, SyscallError> {
    let normalized = mask & usable_cpu_mask();
    if normalized == 0 {
        return Err(SyscallError::EINVAL);
    }
    Ok(normalized)
}

/// sys_sched_setaffinity - Set CPU affinity mask for a process
///
/// # Arguments
/// * `pid` - Target process ID (0 = calling process)
/// * `cpusetsize` - Size of the CPU mask in bytes (must be >= 8)
/// * `mask` - User pointer to the affinity mask (u64 bitmask, bit N = CPU N)
///
/// # Returns
/// * `Ok(0)` - Success
/// * `Err(ESRCH)` - No process with the given PID
/// * `Err(EPERM)` - Caller lacks permission to modify target's affinity
/// * `Err(EINVAL)` - Invalid cpusetsize or empty mask after normalization
/// * `Err(EFAULT)` - Invalid user pointer
///
/// # E.5 Implementation Notes
/// If the target process is currently running on a CPU not in the new mask,
/// a reschedule is triggered to migrate it to an allowed CPU.
/// Tier-1 fast-leaf `sched_setaffinity(203)` for self no-op mask updates
/// (`pid == 0 || pid == ns_tgid || pid == ns_tid` and normalized mask equals
/// cached `slot.allowed_cpus()`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_sched_setaffinity_self_fast_on_cpu(
    cpu: usize,
    cur_pid: ProcessId,
    ns_tgid: u64,
    ns_tid: u64,
    cached_allowed_cpus: u64,
    target_pid: i32,
    cpusetsize: usize,
    mask: *const u8,
) -> Option<SyscallResult> {
    if mask.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    if cpusetsize < core::mem::size_of::<u64>() {
        return Some(Err(SyscallError::EINVAL));
    }
    if crate::cgroup::has_active_cpuset_overrides() {
        return None;
    }
    let is_self = target_pid == 0
        || (target_pid > 0
            && (target_pid as u64 == ns_tid || (ns_tgid != 0 && target_pid as u64 == ns_tgid)));
    if !is_self {
        return None;
    }
    let mut mask_bytes = [0u8; 8];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, cur_pid, &mut mask_bytes, mask).is_err() {
        return Some(Err(SyscallError::EFAULT));
    }
    let new_mask = match normalize_affinity_mask(u64::from_ne_bytes(mask_bytes)) {
        Ok(m) => m,
        Err(e) => return Some(Err(e)),
    };
    if new_mask == cached_allowed_cpus {
        Some(Ok(0))
    } else {
        None
    }
}

pub(super) fn sys_sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> SyscallResult {
    use core::mem::size_of;

    // Validate parameters
    if mask.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if cpusetsize < size_of::<u64>() {
        return Err(SyscallError::EINVAL);
    }

    // Resolve target PID through namespace translation.
    // The user-provided pid is namespace-local; translate to global.
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let target_pid = if pid == 0 {
        caller_pid
    } else {
        let caller_ns = {
            let proc_arc = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;
            let proc = proc_arc.lock();
            crate::pid_namespace::owning_namespace(&proc.pid_ns_chain)
        };
        if let Some(ns) = caller_ns {
            crate::pid_namespace::resolve_pid_in_namespace(&ns, pid as ProcessId)
                .ok_or(SyscallError::ESRCH)?
        } else {
            pid as ProcessId
        }
    };

    // Permission check (uses can_set_affinity which requires privilege for other processes)
    if !can_set_affinity(target_pid)? {
        return Err(SyscallError::EPERM);
    }

    // Copy mask from userspace
    // Removed redundant outer UserAccessGuard — copy_from_user_safe
    // creates its own guard internally.
    let mut mask_bytes = [0u8; 8];
    crate::usercopy::copy_from_user_safe(&mut mask_bytes, mask)
        .map_err(|_| SyscallError::EFAULT)?;
    let new_mask = normalize_affinity_mask(u64::from_ne_bytes(mask_bytes))?;

    // Update PCB and get info needed for reschedule decision
    let proc_arc = get_process(target_pid).ok_or(SyscallError::ESRCH)?;
    let mut proc = proc_arc.lock();
    // Protect PF_KTHREAD (Linux PF_NO_SETAFFINITY) and tasks holding a live
    // scheduler admission reservation (`Provisioning`) from affinity mutation.
    if proc.is_kthread || proc.state == ProcessState::Provisioning {
        return Err(SyscallError::EINVAL);
    }
    // Global CBS admission covers all online CPUs; disallow narrowing a
    // SCHED_DEADLINE task's affinity below the online CPU set (matching Linux).
    let online_mask = crate::process::sched_online_cpu_mask();
    let cg_cpus = crate::cgroup::effective_cpuset_cpus(proc.cgroup_id, online_mask);
    if cg_cpus == 0 || (new_mask & cg_cpus) == 0 {
        return Err(SyscallError::EINVAL);
    }
    if proc.sched_policy == SCHED_DEADLINE
        && !crate::sched_policy::dl_covers_root_domain(&proc, new_mask, online_mask)
    {
        return Err(SyscallError::EBUSY);
    }
    let old_mask = proc.allowed_cpus;
    proc.allowed_cpus = new_mask;
    if old_mask != new_mask {
        // C3 (#90): a CPU that the old mask excluded has ruled this task out
        // and may now have to steal it. Publish under the PCB lock, after
        // the mask is written.
        crate::process::note_publication(target_pid);
        proc.bump_task_slow_event_seq();
    }
    let is_on_cpu = proc.on_cpu.load(core::sync::atomic::Ordering::Acquire);
    drop(proc);

    // If the caller changed its own affinity and current CPU is now disallowed,
    // trigger immediate reschedule so this CPU switches off (handing off to
    // idle if no local peer exists) and pushes the task to an allowed CPU.
    if target_pid == caller_pid && is_on_cpu {
        let cpu_id = current_cpu_id();
        let effective_mask = new_mask & cg_cpus;
        let cpu_still_allowed = cpu_id < 64 && (effective_mask & (1u64 << cpu_id)) != 0;
        if !cpu_still_allowed {
            // Persist mandatory descheduling across any transient Phase-1/2 PCB
            // or cpuset lock contention so `sched_setaffinity` cannot return to
            // userspace while still executing on an excluded CPU (R7-02).
            crate::scheduler_hook::mark_mandatory_desched_retry();
        }
    } else if target_pid != caller_pid && old_mask != new_mask {
        // Another task may be running, or queued, on a CPU it may no
        // longer use. Kick every CPU so that CPU re-selects now (its pick skips
        // the disallowed task) and an allowed CPU steals it, rather than both
        // waiting for the next tick. Only a privileged caller reaches here.
        let _ = crate::signal::kernel_kick_reschedule();
    }

    // Log if mask changed (for debugging)
    if old_mask != new_mask {
        sched_affinity_debug!(
            "[AFFINITY] pid={} mask changed: 0x{:016x} -> 0x{:016x}",
            target_pid,
            old_mask,
            new_mask
        );
    }

    Ok(0)
}

/// Lock-free `sched_getaffinity(0, cpusetsize, mask)` fast path using the
/// cached `allowed_cpus` from `SYSCALL_ENTRY_CACHE`.
#[inline]
pub(super) fn sys_sched_getaffinity_self_fast(
    cpusetsize: usize,
    mask: *mut u8,
    allowed_cpus: u64,
    cgroup_id: u64,
) -> SyscallResult {
    use core::mem::size_of;
    if mask.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if cpusetsize < size_of::<u64>() {
        return Err(SyscallError::EINVAL);
    }
    let usable = usable_cpu_mask();
    let mut affinity = if allowed_cpus == 0 {
        usable
    } else {
        allowed_cpus & usable
    };
    if crate::cgroup::has_active_cpuset_overrides() {
        let cg_cpus = crate::cgroup::effective_cpuset_cpus(cgroup_id, usable);
        if cg_cpus != 0 {
            let eff = affinity & cg_cpus;
            affinity = if eff != 0 { eff } else { cg_cpus };
        }
    }
    crate::usercopy::copy_to_user_safe(mask, &affinity.to_ne_bytes())
        .map_err(|_| SyscallError::EFAULT)?;
    Ok(size_of::<u64>())
}

/// sys_sched_getaffinity - Get CPU affinity mask for a process
///
/// # Arguments
/// * `pid` - Target process ID (0 = calling process)
/// * `cpusetsize` - Size of the CPU mask buffer in bytes (must be >= 8)
/// * `mask` - User pointer to receive the affinity mask
///
/// # Returns
/// * `Ok(8)` - Success, returns number of bytes written
/// * `Err(ESRCH)` - No process with the given PID
/// * `Err(EINVAL)` - Invalid cpusetsize
/// * `Err(EFAULT)` - Invalid user pointer
///
/// # Notes
/// - If allowed_cpus == 0 in the PCB, this means "no restriction" (all CPUs).
///   In that case, we return a mask with all usable CPUs set.
/// - The returned mask is always normalized to the system's CPU count.
/// - Linux is permissive about reading affinity (no EPERM for other processes).
pub(super) fn sys_sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut u8) -> SyscallResult {
    use core::mem::size_of;

    // Validate parameters
    if mask.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if cpusetsize < size_of::<u64>() {
        return Err(SyscallError::EINVAL);
    }

    // Resolve target PID through namespace translation.
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (mut affinity, target_cgroup_id) = if pid == 0 {
        // Self query: always permitted, single lock via `with_process_ref` (zero Arc clone).
        crate::process::with_process_ref(caller_pid, |proc_arc| {
            let proc = proc_arc.lock();
            (proc.allowed_cpus, proc.cgroup_id)
        })
        .ok_or(SyscallError::ESRCH)?
    } else {
        let caller_ns = {
            let proc_arc = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;
            let proc = proc_arc.lock();
            crate::pid_namespace::owning_namespace(&proc.pid_ns_chain)
        };
        let target_pid = if let Some(ns) = caller_ns {
            crate::pid_namespace::resolve_pid_in_namespace(&ns, pid as ProcessId)
                .ok_or(SyscallError::ESRCH)?
        } else {
            pid as ProcessId
        };
        // Permission check (permissive - just verify process exists + namespace visibility)
        can_get_affinity(target_pid)?;
        let proc_arc = get_process(target_pid).ok_or(SyscallError::ESRCH)?;
        let proc = proc_arc.lock();
        (proc.allowed_cpus, proc.cgroup_id)
    };

    // Normalize the mask to the system's usable CPUs
    let usable = usable_cpu_mask();

    // If allowed_cpus == 0, it means "all CPUs allowed"
    // Return a mask with all usable CPUs set
    if affinity == 0 {
        affinity = usable;
    } else {
        // Normalize: mask off every currently offline CPU ID.
        affinity &= usable;
    }
    if crate::cgroup::has_active_cpuset_overrides() {
        let cg_cpus = crate::cgroup::effective_cpuset_cpus(target_cgroup_id, usable);
        if cg_cpus != 0 {
            let eff = affinity & cg_cpus;
            affinity = if eff != 0 { eff } else { cg_cpus };
        }
    }

    // Copy mask to userspace
    // Removed redundant outer UserAccessGuard — copy_to_user_safe
    // creates its own guard internally.
    let mask_bytes = affinity.to_ne_bytes();
    crate::usercopy::copy_to_user_safe(mask, &mask_bytes).map_err(|_| SyscallError::EFAULT)?;

    // Return number of bytes written (Linux returns the cpumask size)
    Ok(size_of::<u64>())
}

/// sys_getrandom - 获取随机字节
///
/// 为 musl libc 提供随机数生成支持。
/// 使用 RDRAND 指令（如果 CPU 支持）混合时间戳生成随机数。
///
/// # Arguments
/// * `buf` - 用户空间缓冲区指针
/// * `len` - 请求的字节数
/// * `flags` - 标志位 (GRND_NONBLOCK=0x1, GRND_RANDOM=0x2)
///
/// # Returns
/// 成功返回写入的字节数，失败返回错误码
pub(super) fn sys_getrandom(buf: *mut u8, len: usize, flags: u32) -> SyscallResult {
    /// GRND_NONBLOCK - 非阻塞模式
    const GRND_NONBLOCK: u32 = 0x1;
    /// GRND_RANDOM - 使用 /dev/random 语义（当前忽略）
    const GRND_RANDOM: u32 = 0x2;

    // 验证 flags 有效性
    if flags & !(GRND_NONBLOCK | GRND_RANDOM) != 0 {
        return Err(SyscallError::EINVAL);
    }

    // 处理边界情况
    let count = match len {
        0 => return Ok(0),
        c if c > MAX_RW_SIZE => return Err(SyscallError::E2BIG),
        c => c,
    };

    // Validate user pointer bounds; fault-tolerant `copy_to_user` catches
    // unmapped/read-only pages via the hardware exception table without a
    // redundant 4-level software page-table walk.
    validate_user_ptr_mut(buf, count)?;

    // 使用 CSPRNG (ChaCha20) 生成随机数据
    //
    // 之前的实现使用时间戳混合 RDRAND，在启动早期可能是可预测的。
    // 现在使用 security::rng 模块的 ChaCha20 CSPRNG，它：
    // - 由 RDRAND/RDSEED 播种
    // - 定期重新播种
    // - 提供密码学安全的随机数
    // Fast small-stack path (<= 64 bytes, e.g. UUID/cookie/32B key reads):
    // avoids reserving a 4 KiB `IoScratchBuffer` stack frame.
    if count <= 64 {
        let mut small_words = [0u64; 8];
        // SAFETY: `[u64; 8]` is 64 initialized bytes, 8-byte aligned.
        // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
        let small =
            unsafe { core::slice::from_raw_parts_mut(small_words.as_mut_ptr().cast::<u8>(), 64) };
        let slice = &mut small[..count];
        match rng::fill_random(slice) {
            Ok(()) => {}
            Err(rng::RngError::FipsBlocked) => return Err(SyscallError::EPERM),
            Err(rng::RngError::NotInitialized) => {
                if flags & GRND_NONBLOCK != 0 {
                    return Err(SyscallError::EAGAIN);
                }
                rng::init_global().map_err(|_| SyscallError::EAGAIN)?;
                rng::fill_random(slice).map_err(|_| SyscallError::EIO)?
            }
            Err(_) if flags & GRND_NONBLOCK != 0 => return Err(SyscallError::EAGAIN),
            Err(_) => return Err(SyscallError::EIO),
        }
        let copy_res = copy_to_user(buf, slice);
        let words_to_wipe = (count + 7) / 8;
        for w in &mut small_words[..words_to_wipe] {
            unsafe { core::ptr::write_volatile(w, 0) };
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        copy_res?;
        return Ok(count);
    }

    // defense in depth: `IoScratchBuffer` uses a zero-heap 4 KiB stack
    // buffer for common <=4 KiB requests and falls back to the admitted heap
    // buffer for larger requests up to MAX_RW_SIZE.
    let mut tmp = IoScratchBuffer::try_zeroed(count)?;
    match rng::fill_random(tmp.as_mut_slice()) {
        Ok(()) => {}
        // FIPS state failed/corrupted — deny all crypto.
        Err(rng::RngError::FipsBlocked) => return Err(SyscallError::EPERM),
        Err(rng::RngError::NotInitialized) => {
            // 懒初始化 CSPRNG；非阻塞模式遵循 Linux 语义返回 EAGAIN
            if flags & GRND_NONBLOCK != 0 {
                return Err(SyscallError::EAGAIN);
            }
            // 尝试初始化 CSPRNG
            rng::init_global().map_err(|_| SyscallError::EAGAIN)?;
            rng::fill_random(tmp.as_mut_slice()).map_err(|_| SyscallError::EIO)?
        }
        Err(_) if flags & GRND_NONBLOCK != 0 => return Err(SyscallError::EAGAIN),
        Err(_) => return Err(SyscallError::EIO),
    }

    // 复制到用户空间并在返回前清除内核栈上的 CSPRNG 残余字节
    let copy_res = copy_to_user(buf, tmp.as_slice());
    tmp.as_mut_slice().fill(0);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    copy_res?;

    Ok(count)
}

// ============================================================================
// 系统信息系统调用 (UTS / syslog / reboot)
// ============================================================================

/// Set once `sethostname(2)` or `setdomainname(2)` mutates any UTS namespace.
/// While `false`, every UTS namespace (including child namespaces that copied
/// untouched defaults) still carries `DEFAULT_UTS_BYTES`.
static UTS_MODIFIED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

const fn build_default_uts_bytes() -> [u8; 390] {
    const fn put_field(buf: &mut [u8; 390], offset: usize, src: &[u8]) {
        let mut i = 0;
        let len = if src.len() < 64 { src.len() } else { 64 };
        while i < len {
            buf[offset + i] = src[i];
            i += 1;
        }
    }
    let mut out = [0u8; 390];
    put_field(&mut out, 0, crate::uts_namespace::NILIX_UTS_SYSNAME);
    put_field(&mut out, 65, crate::uts_namespace::NILIX_UTS_NODENAME);
    put_field(&mut out, 130, crate::uts_namespace::NILIX_UTS_RELEASE);
    put_field(&mut out, 195, crate::uts_namespace::NILIX_UTS_VERSION);
    put_field(&mut out, 260, b"x86_64");
    put_field(&mut out, 325, crate::uts_namespace::NILIX_UTS_DOMAINNAME);
    out
}

/// Pre-baked wire representation of the default `UtsName` (6 × 65 bytes = 390 bytes).
pub(super) static DEFAULT_UTS_BYTES: [u8; 390] = build_default_uts_bytes();

#[inline(always)]
pub(super) fn is_uts_modified() -> bool {
    UTS_MODIFIED.load(core::sync::atomic::Ordering::Acquire)
        || crate::uts_namespace::uts_identity_modified()
}

/// Linux `CAP_SYS_ADMIN` / `CAP_SYS_BOOT` / `CAP_SYSLOG` numbers.
const CAP_SYS_ADMIN_NUM: u32 = 21;
const CAP_SYS_BOOT_NUM: u32 = 22;
const CAP_SYSLOG_NUM: u32 = 34;

/// Whether Ctrl-Alt-Del triggers immediate reboot (`LINUX_REBOOT_CMD_CAD_ON/OFF`).
static REBOOT_CAD_ENABLED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(true);

#[inline]
fn caller_has_root_cap_any(caps: &[u32]) -> Result<bool, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let proc = proc_arc.lock();
    if !proc.user_ns.is_root() {
        return Ok(false);
    }
    let creds_arc = proc.shared_credentials();
    let creds = creds_arc.try_read().ok_or(SyscallError::EAGAIN)?;
    let ok = caps.iter().any(|&c| creds.has_cap(c));
    if ok {
        proc.thread_group.mark_acct_su();
    }
    Ok(ok)
}

/// sys_uname - 获取系统信息
pub(super) fn sys_uname(buf: *mut UtsName) -> SyscallResult {
    #[cfg(feature = "kcov")]
    coverage::trace_pc(1300); // uname entry (including invalid output pointers)
    if buf.is_null() {
        #[cfg(feature = "kcov")]
        coverage::trace_pc(1301); // null destination rejection
        return Err(SyscallError::EFAULT);
    }

    if !is_uts_modified() {
        crate::usercopy::copy_to_user_safe(buf as *mut u8, &DEFAULT_UTS_BYTES)
            .map_err(|_| SyscallError::EFAULT)?;
        #[cfg(feature = "kcov")]
        coverage::trace_pc(1302); // complete UTS copyout
        return Ok(0);
    }

    fn fill_field(target: &mut [u8; 65], src: &str) {
        let bytes = src.as_bytes();
        let len = bytes.len().min(64);
        target[..len].copy_from_slice(&bytes[..len]);
        target[len] = 0;
    }

    let mut uts = UtsName::default();
    fill_field(&mut uts.machine, "x86_64");
    {
        let uts_ns =
            crate::current_uts_ns().unwrap_or_else(crate::uts_namespace::root_uts_namespace);
        let strings = uts_ns.read_strings();
        uts.sysname = strings.sysname;
        uts.release = strings.release;
        uts.version = strings.version;
        uts.nodename = strings.nodename;
        uts.domainname = strings.domainname;
    }

    // lint-repr-c-copy: allow (no-padding: UtsName {[u8;65]×6} = 390 bytes, alignment=1)
    let uts_bytes = unsafe {
        core::slice::from_raw_parts(
            &uts as *const UtsName as *const u8,
            core::mem::size_of::<UtsName>(),
        )
    };
    crate::usercopy::copy_to_user_safe(buf as *mut u8, uts_bytes)
        .map_err(|_| SyscallError::EFAULT)?;

    #[cfg(feature = "kcov")]
    coverage::trace_pc(1302); // complete UTS copyout

    Ok(0)
}

/// Shared implementation for `sethostname(170)` and `setdomainname(171)`.
fn set_uts_string(name: *const u8, len: usize, set_domain: bool) -> SyscallResult {
    if !caller_has_root_cap_any(&[CAP_SYS_ADMIN_NUM])? {
        return Err(SyscallError::EPERM);
    }
    // Linux `__NEW_UTS_LEN == 64`; negative `int` lengths wrap to huge `usize > 64`.
    if len > 64 {
        return Err(SyscallError::EINVAL);
    }
    let mut buf = [0u8; 65];
    if len > 0 {
        if name.is_null() {
            return Err(SyscallError::EFAULT);
        }
        crate::usercopy::copy_from_user_safe(&mut buf[..len], name)
            .map_err(|_| SyscallError::EFAULT)?;
    }
    let uts_ns = crate::current_uts_ns().ok_or(SyscallError::ESRCH)?;
    if set_domain {
        uts_ns.set_domainname(buf);
    } else {
        uts_ns.set_nodename(buf);
    }
    UTS_MODIFIED.store(true, core::sync::atomic::Ordering::Release);
    Ok(0)
}

/// sys_sethostname - set UTS nodename (syscall 170).
pub(super) fn sys_sethostname(name: *const u8, len: usize) -> SyscallResult {
    set_uts_string(name, len, false)
}

/// sys_setdomainname - set UTS NIS domainname (syscall 171).
pub(super) fn sys_setdomainname(name: *const u8, len: usize) -> SyscallResult {
    set_uts_string(name, len, true)
}

/// sys_syslog - read and/or control the kernel log ring buffer (`dmesg`, syscall 103).
pub(super) fn sys_syslog(action: i32, bufp: *mut u8, len: i32) -> SyscallResult {
    const SYSLOG_ACTION_CLOSE: i32 = 0;
    const SYSLOG_ACTION_OPEN: i32 = 1;
    const SYSLOG_ACTION_READ: i32 = 2;
    const SYSLOG_ACTION_READ_ALL: i32 = 3;
    const SYSLOG_ACTION_READ_CLEAR: i32 = 4;
    const SYSLOG_ACTION_CLEAR: i32 = 5;
    const SYSLOG_ACTION_CONSOLE_OFF: i32 = 6;
    const SYSLOG_ACTION_CONSOLE_ON: i32 = 7;
    const SYSLOG_ACTION_CONSOLE_LEVEL: i32 = 8;
    const SYSLOG_ACTION_SIZE_UNREAD: i32 = 9;
    const SYSLOG_ACTION_SIZE_BUFFER: i32 = 10;

    if !caller_has_root_cap_any(&[CAP_SYSLOG_NUM, CAP_SYS_ADMIN_NUM])? {
        return Err(SyscallError::EPERM);
    }

    match action {
        SYSLOG_ACTION_CLOSE | SYSLOG_ACTION_OPEN => Ok(0),
        SYSLOG_ACTION_READ | SYSLOG_ACTION_READ_ALL | SYSLOG_ACTION_READ_CLEAR => {
            if len < 0 {
                return Err(SyscallError::EINVAL);
            }
            if len == 0 {
                return Ok(0);
            }
            if bufp.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let cap = (len as usize).min(klog::KLOG_RING_CAP);
            let mut tmp = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, cap)
                .map_err(|_| SyscallError::ENOMEM)?;
            let n = match action {
                SYSLOG_ACTION_READ => klog::syslog_read_unread(tmp.as_mut_slice()),
                SYSLOG_ACTION_READ_ALL => klog::syslog_read_all(tmp.as_mut_slice(), false),
                SYSLOG_ACTION_READ_CLEAR => klog::syslog_read_all(tmp.as_mut_slice(), true),
                _ => unreachable!(),
            };
            if n > 0 {
                crate::usercopy::copy_to_user_safe(bufp, &tmp.as_slice()[..n])
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            Ok(n)
        }
        SYSLOG_ACTION_CLEAR => {
            klog::syslog_clear();
            Ok(0)
        }
        SYSLOG_ACTION_CONSOLE_OFF => {
            klog::syslog_console_off();
            Ok(0)
        }
        SYSLOG_ACTION_CONSOLE_ON => {
            klog::syslog_console_on();
            Ok(0)
        }
        SYSLOG_ACTION_CONSOLE_LEVEL => {
            if !klog::syslog_set_console_level(len) {
                return Err(SyscallError::EINVAL);
            }
            Ok(0)
        }
        SYSLOG_ACTION_SIZE_UNREAD => Ok(klog::syslog_size_unread()),
        SYSLOG_ACTION_SIZE_BUFFER => Ok(klog::KLOG_RING_CAP),
        _ => Err(SyscallError::EINVAL),
    }
}

/// sys_reboot - reboot, halt, power off, or toggle Ctrl-Alt-Del (syscall 169).
pub(super) fn sys_reboot(magic: u32, magic2: u32, cmd: u32, _arg: usize) -> SyscallResult {
    const LINUX_REBOOT_MAGIC1: u32 = 0xfee1_dead;
    const LINUX_REBOOT_MAGIC2: u32 = 0x2812_1969;
    const LINUX_REBOOT_MAGIC2A: u32 = 0x0512_1996;
    const LINUX_REBOOT_MAGIC2B: u32 = 0x1604_1998;
    const LINUX_REBOOT_MAGIC2C: u32 = 0x2011_2000;

    const LINUX_REBOOT_CMD_RESTART: u32 = 0x0123_4567;
    const LINUX_REBOOT_CMD_HALT: u32 = 0xcdef_0123;
    const LINUX_REBOOT_CMD_CAD_ON: u32 = 0x89ab_cdef;
    const LINUX_REBOOT_CMD_CAD_OFF: u32 = 0x0000_0000;
    const LINUX_REBOOT_CMD_POWER_OFF: u32 = 0x4321_fedc;
    const LINUX_REBOOT_CMD_RESTART2: u32 = 0xa1b2_c3d4;
    const LINUX_REBOOT_CMD_SW_SUSPEND: u32 = 0xd000_fce2;
    const LINUX_REBOOT_CMD_KEXEC: u32 = 0x4558_4543;

    // Linux checks CAP_SYS_BOOT before validating reboot magics.
    if !caller_has_root_cap_any(&[CAP_SYS_BOOT_NUM])? {
        return Err(SyscallError::EPERM);
    }
    if magic != LINUX_REBOOT_MAGIC1
        || !matches!(
            magic2,
            LINUX_REBOOT_MAGIC2
                | LINUX_REBOOT_MAGIC2A
                | LINUX_REBOOT_MAGIC2B
                | LINUX_REBOOT_MAGIC2C
        )
    {
        return Err(SyscallError::EINVAL);
    }

    match cmd {
        LINUX_REBOOT_CMD_CAD_ON => {
            REBOOT_CAD_ENABLED.store(true, core::sync::atomic::Ordering::Release);
            Ok(0)
        }
        LINUX_REBOOT_CMD_CAD_OFF => {
            REBOOT_CAD_ENABLED.store(false, core::sync::atomic::Ordering::Release);
            Ok(0)
        }
        LINUX_REBOOT_CMD_RESTART | LINUX_REBOOT_CMD_RESTART2 => {
            crate::acct::shutdown_acct();
            super::invoke_vfs_shutdown_sync();
            #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
            {
                super::invoke_power_reboot();
                drivers::vga_buffer::flush_serial_for_shutdown();
                unsafe {
                    core::arch::asm!("cli", options(nostack, nomem));
                    core::arch::asm!("mov al, 0xFE", "out 0x64, al", options(nostack, nomem));
                    core::arch::asm!("cli");
                    #[repr(C, packed)]
                    struct IdtPtr {
                        limit: u16,
                        base: u64,
                    }
                    let invalid_idt = IdtPtr { limit: 0, base: 0 };
                    core::arch::asm!("lidt [{}]", "int3", in(reg) &invalid_idt, options(nostack));
                }
                loop {
                    unsafe { core::arch::asm!("hlt") }
                }
            }
            #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
            Ok(0)
        }
        LINUX_REBOOT_CMD_POWER_OFF | LINUX_REBOOT_CMD_HALT => {
            crate::acct::shutdown_acct();
            super::invoke_vfs_shutdown_sync();
            #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
            {
                super::invoke_power_off();
                drivers::vga_buffer::flush_serial_for_shutdown();
                unsafe {
                    core::arch::asm!("cli", options(nostack, nomem));
                    core::arch::asm!(
                        "mov dx, 0x604",
                        "mov ax, 0x2000",
                        "out dx, ax",
                        options(nostack, nomem)
                    );
                    core::arch::asm!(
                        "mov dx, 0xB004",
                        "mov ax, 0x3400",
                        "out dx, ax",
                        options(nostack, nomem)
                    );
                }
                loop {
                    unsafe { core::arch::asm!("cli; hlt") }
                }
            }
            #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
            Ok(0)
        }
        LINUX_REBOOT_CMD_KEXEC => {
            if !crate::kexec::has_loaded_image(false) {
                return Err(SyscallError::EINVAL);
            }
            if let Some((entry, segs, bytes)) = crate::kexec::loaded_image_summary(false) {
                klog_always!(
                    "kexec: executing staged kernel image via machine_kexec (entry={:#x}, segments={}, bytes={})",
                    entry,
                    segs,
                    bytes
                );
            }
            fn kexec_pre_handoff_sync() {
                crate::acct::shutdown_acct();
                super::invoke_vfs_shutdown_sync();
            }
            // Finish all fallible preparation before invoking accounting + VFS
            // shutdown sync so an ENOMEM/EINVAL error leaves live mounts intact.
            crate::kexec::machine_kexec_with_pre_handoff(false, Some(kexec_pre_handoff_sync))?;
            Ok(0)
        }
        LINUX_REBOOT_CMD_SW_SUSPEND => Err(SyscallError::EOPNOTSUPP),
        _ => Err(SyscallError::EINVAL),
    }
}

// ============================================================================
// Resource Usage, System Info, Process Times, Priority & CPU Query
// ============================================================================

/// Linux x86_64 `RUSAGE_*` selectors for `getrusage(2)`.
pub(super) const RUSAGE_SELF: i32 = 0;
pub(super) const RUSAGE_CHILDREN: i32 = -1;
pub(super) const RUSAGE_THREAD: i32 = 1;

/// Linux x86_64 `PRIO_*` selectors for `getpriority(2)` / `setpriority(2)`.
pub(super) const PRIO_PROCESS: i32 = 0;
pub(super) const PRIO_PGRP: i32 = 1;
pub(super) const PRIO_USER: i32 = 2;

/// POSIX `CAP_SYS_NICE` capability bit (Linux `include/uapi/linux/capability.h`).
const POSIX_CAP_SYS_NICE_BIT: u64 = 1u64 << 23;

/// Linux x86_64 `struct rusage` (144 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Rusage {
    pub ru_utime_sec: i64,
    pub ru_utime_usec: i64,
    pub ru_stime_sec: i64,
    pub ru_stime_usec: i64,
    pub ru_maxrss: i64,
    pub ru_ixrss: i64,
    pub ru_idrss: i64,
    pub ru_isrss: i64,
    pub ru_minflt: i64,
    pub ru_majflt: i64,
    pub ru_nswap: i64,
    pub ru_inblock: i64,
    pub ru_oublock: i64,
    pub ru_msgsnd: i64,
    pub ru_msgrcv: i64,
    pub ru_nsignals: i64,
    pub ru_nvcsw: i64,
    pub ru_nivcsw: i64,
}

const _: () = assert!(core::mem::size_of::<Rusage>() == 144);
const _: () = assert!(core::mem::offset_of!(Rusage, ru_stime_sec) == 16);
const _: () = assert!(core::mem::offset_of!(Rusage, ru_maxrss) == 32);
const _: () = assert!(core::mem::offset_of!(Rusage, ru_minflt) == 64);
const _: () = assert!(core::mem::offset_of!(Rusage, ru_majflt) == 72);
const _: () = assert!(core::mem::offset_of!(Rusage, ru_nvcsw) == 128);
const _: () = assert!(core::mem::offset_of!(Rusage, ru_nivcsw) == 136);

impl Rusage {
    pub(super) fn to_le_bytes(self) -> [u8; 144] {
        let mut out = [0u8; 144];
        let fields = [
            self.ru_utime_sec,
            self.ru_utime_usec,
            self.ru_stime_sec,
            self.ru_stime_usec,
            self.ru_maxrss,
            self.ru_ixrss,
            self.ru_idrss,
            self.ru_isrss,
            self.ru_minflt,
            self.ru_majflt,
            self.ru_nswap,
            self.ru_inblock,
            self.ru_oublock,
            self.ru_msgsnd,
            self.ru_msgrcv,
            self.ru_nsignals,
            self.ru_nvcsw,
            self.ru_nivcsw,
        ];
        for (i, val) in fields.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&val.to_le_bytes());
        }
        out
    }
}

/// Linux x86_64 `struct tms` (32 bytes) for `times(2)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Tms {
    pub tms_utime: i64,
    pub tms_stime: i64,
    pub tms_cutime: i64,
    pub tms_cstime: i64,
}

const _: () = assert!(core::mem::size_of::<Tms>() == 32);
const _: () = assert!(core::mem::offset_of!(Tms, tms_stime) == 8);
const _: () = assert!(core::mem::offset_of!(Tms, tms_cutime) == 16);
const _: () = assert!(core::mem::offset_of!(Tms, tms_cstime) == 24);

impl Tms {
    fn to_le_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&self.tms_utime.to_le_bytes());
        out[8..16].copy_from_slice(&self.tms_stime.to_le_bytes());
        out[16..24].copy_from_slice(&self.tms_cutime.to_le_bytes());
        out[24..32].copy_from_slice(&self.tms_cstime.to_le_bytes());
        out
    }
}

/// Linux x86_64 `struct sysinfo` (112 bytes) for `sysinfo(2)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct SysInfo {
    pub uptime: i64,
    pub loads: [u64; 3],
    pub totalram: u64,
    pub freeram: u64,
    pub sharedram: u64,
    pub bufferram: u64,
    pub totalswap: u64,
    pub freeswap: u64,
    pub procs: u16,
    pub pad: u16,
    pub _pad2: u32,
    pub totalhigh: u64,
    pub freehigh: u64,
    pub mem_unit: u32,
    pub _pad3: u32,
}

const _: () = assert!(core::mem::size_of::<SysInfo>() == 112);
const _: () = assert!(core::mem::offset_of!(SysInfo, uptime) == 0);
const _: () = assert!(core::mem::offset_of!(SysInfo, loads) == 8);
const _: () = assert!(core::mem::offset_of!(SysInfo, totalram) == 32);
const _: () = assert!(core::mem::offset_of!(SysInfo, freeram) == 40);
const _: () = assert!(core::mem::offset_of!(SysInfo, sharedram) == 48);
const _: () = assert!(core::mem::offset_of!(SysInfo, bufferram) == 56);
const _: () = assert!(core::mem::offset_of!(SysInfo, totalswap) == 64);
const _: () = assert!(core::mem::offset_of!(SysInfo, freeswap) == 72);
const _: () = assert!(core::mem::offset_of!(SysInfo, procs) == 80);
const _: () = assert!(core::mem::offset_of!(SysInfo, totalhigh) == 88);
const _: () = assert!(core::mem::offset_of!(SysInfo, freehigh) == 96);
const _: () = assert!(core::mem::offset_of!(SysInfo, mem_unit) == 104);

impl SysInfo {
    fn to_le_bytes(self) -> [u8; 112] {
        let mut out = [0u8; 112];
        out[0..8].copy_from_slice(&self.uptime.to_le_bytes());
        out[8..16].copy_from_slice(&self.loads[0].to_le_bytes());
        out[16..24].copy_from_slice(&self.loads[1].to_le_bytes());
        out[24..32].copy_from_slice(&self.loads[2].to_le_bytes());
        out[32..40].copy_from_slice(&self.totalram.to_le_bytes());
        out[40..48].copy_from_slice(&self.freeram.to_le_bytes());
        out[48..56].copy_from_slice(&self.sharedram.to_le_bytes());
        out[56..64].copy_from_slice(&self.bufferram.to_le_bytes());
        out[64..72].copy_from_slice(&self.totalswap.to_le_bytes());
        out[72..80].copy_from_slice(&self.freeswap.to_le_bytes());
        out[80..82].copy_from_slice(&self.procs.to_le_bytes());
        // Bytes 82..88 are pad (zero).
        out[88..96].copy_from_slice(&self.totalhigh.to_le_bytes());
        out[96..104].copy_from_slice(&self.freehigh.to_le_bytes());
        out[104..108].copy_from_slice(&self.mem_unit.to_le_bytes());
        // Bytes 108..112 are trailing alignment padding (zero).
        out
    }
}

/// Convert kernel ticks (1 tick = 1 ms, matching `AUXV_CLK_TCK = 1000`) to
/// `(tv_sec, tv_usec)`.
#[inline]
pub(super) const fn ticks_to_timeval(ticks: u64) -> (i64, i64) {
    let sec = (ticks / 1000) as i64;
    let usec = ((ticks % 1000) * 1000) as i64;
    (sec, usec)
}

/// Clamp a Linux nice value to `[-20, 19]`.
#[inline]
pub(super) const fn clamp_nice(prio: i32) -> i32 {
    if prio < -20 {
        -20
    } else if prio > 19 {
        19
    } else {
        prio
    }
}

/// Convert a nice value `[-20, 19]` to Linux `getpriority(2)` raw return value
/// (`20 - nice`, in `[1, 40]`) so negative nice values never collide with `-errno`.
#[inline]
pub(super) const fn nice_to_getpriority(nice: i32) -> usize {
    (20 - clamp_nice(nice)) as usize
}

/// Convert a nice value `[-20, 19]` to Zero-OS static scheduler priority (`[100, 139]`).
#[inline]
pub(super) const fn nice_to_sched_priority(nice: i32) -> crate::process::Priority {
    (120 + clamp_nice(nice)) as crate::process::Priority
}

/// Pure permission check for `setpriority(2)` on one target process.
///
/// Mirrors Linux `set_one_prio` (`kernel/sys.c`):
/// - Non-privileged callers must match target's host real or effective UID (`EPERM`).
/// - Lowering nice (raising priority) requires privilege (`CAP_SYS_NICE` / host root), else `EACCES`.
#[inline]
pub(super) fn check_setpriority_permission(
    caller_host_euid: u32,
    privileged: bool,
    target_host_uid: Option<u32>,
    target_host_euid: Option<u32>,
    current_nice: i32,
    new_nice: i32,
) -> Result<(), SyscallError> {
    if !privileged {
        let owns_target =
            target_host_uid == Some(caller_host_euid) || target_host_euid == Some(caller_host_euid);
        if !owns_target {
            return Err(SyscallError::EPERM);
        }
        if new_nice < clamp_nice(current_nice) {
            return Err(SyscallError::EACCES);
        }
    }
    Ok(())
}

/// Sum `(user_ticks, sys_ticks)` across all live tasks belonging to `tgid` PLUS
/// already-reaped sibling ticks in `group`, under a shared `PROCESS_TABLE.read()`
/// hold (`kc-syscall-core-7`) walking ONLY the group's tracked members in O(M)
/// so unrelated processes are neither scanned nor locked while keeping exact
/// mutual exclusion against `cleanup_zombie_inner` (`PROCESS_TABLE.lock()`).
pub(super) fn thread_group_user_sys_ticks_total(
    tgid: ProcessId,
    group: &crate::process::ThreadGroup,
) -> (u64, u64) {
    let mut heap_pids: Vec<ProcessId> = Vec::new();
    if let crate::process::MemberPidSnapshot::NeedHeap(n) = group.try_snapshot_member_pids_inline()
    {
        let _ = heap_pids.try_reserve_exact(n.saturating_add(4));
    }

    let table = crate::process::PROCESS_TABLE.read();
    let expected_members = group.members();
    if expected_members == 0 {
        return group.exited_member_ticks();
    }

    let mut user_total = 0u64;
    let mut sys_total = 0u64;
    let mut matched = 0usize;

    let fast_complete = match group.try_snapshot_member_pids_inline() {
        crate::process::MemberPidSnapshot::Inline { pids, len } => {
            for &mpid in &pids[..len] {
                if let Some(Some(proc_arc)) = table.get(mpid) {
                    let p = proc_arc.lock();
                    if p.tgid == tgid && core::ptr::eq(p.thread_group.as_ref(), group) {
                        let s = p.sys_ticks_u64();
                        let u = p.user_ticks();
                        user_total = user_total.saturating_add(u);
                        sys_total = sys_total.saturating_add(s);
                        matched += 1;
                    }
                }
            }
            matched == expected_members
        }
        crate::process::MemberPidSnapshot::NeedHeap(_)
            if group.copy_member_pids_into(&mut heap_pids) =>
        {
            for &mpid in &heap_pids {
                if let Some(Some(proc_arc)) = table.get(mpid) {
                    let p = proc_arc.lock();
                    if p.tgid == tgid && core::ptr::eq(p.thread_group.as_ref(), group) {
                        let s = p.sys_ticks_u64();
                        let u = p.user_ticks();
                        user_total = user_total.saturating_add(u);
                        sys_total = sys_total.saturating_add(s);
                        matched += 1;
                    }
                }
            }
            matched == expected_members
        }
        _ => false,
    };

    if !fast_complete {
        #[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
        sysinfo_rusage_priority_tests::TICKS_FALLBACK_SCANS.with(|n| n.set(n.get() + 1));
        user_total = 0;
        sys_total = 0;
        for slot in table.iter() {
            if let Some(proc_arc) = slot {
                let p = proc_arc.lock();
                if p.tgid == tgid {
                    let s = p.sys_ticks_u64();
                    let u = p.user_ticks();
                    user_total = user_total.saturating_add(u);
                    sys_total = sys_total.saturating_add(s);
                }
            }
        }
    }
    let (exited_u, exited_s) = group.exited_member_ticks();
    (
        user_total.saturating_add(exited_u),
        sys_total.saturating_add(exited_s),
    )
}

/// `getrusage(who, usage)` (Linux x86_64 syscall 98).
pub(super) fn sys_getrusage(
    who: i32,
    usage_ptr: *mut u8,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    if !matches!(who, RUSAGE_SELF | RUSAGE_CHILDREN | RUSAGE_THREAD) {
        return Err(SyscallError::EINVAL);
    }
    if usage_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }

    let (tgid, self_u, self_s, exited_u, exited_s, maxrss_kb, single_member, group) =
        match entry_proc {
            Some(proc_arc) => {
                let p = proc_arc.lock();
                let mm_peak = p.mm.lock().sample_hiwater_rss();
                p.thread_group.record_exit_maxrss_kb(mm_peak);
                let maxrss = p.thread_group.exit_maxrss_kb() as i64;
                let s = p.sys_ticks_u64();
                let u = p.user_ticks();
                // Load `members()` (Acquire) BEFORE reading `exited_member_ticks()` so
                // any worker that finished `cleanup_zombie_inner` (which adds its ticks
                // before `leave_locked()` decrements `members` to 1) is guaranteed visible.
                let single_member = p.thread_group.members() <= 1;
                let (eu, es) = p.thread_group.exited_member_ticks();
                (
                    p.tgid,
                    u,
                    s,
                    eu,
                    es,
                    maxrss,
                    single_member,
                    Arc::clone(&p.thread_group),
                )
            }
            None => {
                let pid = current_pid().ok_or(SyscallError::ESRCH)?;
                crate::process::with_process_ref(pid, |proc_arc| {
                    let p = proc_arc.lock();
                    let mm_peak = p.mm.lock().sample_hiwater_rss();
                    p.thread_group.record_exit_maxrss_kb(mm_peak);
                    let maxrss = p.thread_group.exit_maxrss_kb() as i64;
                    let s = p.sys_ticks_u64();
                    let u = p.user_ticks();
                    let single_member = p.thread_group.members() <= 1;
                    let (eu, es) = p.thread_group.exited_member_ticks();
                    (
                        p.tgid,
                        u,
                        s,
                        eu,
                        es,
                        maxrss,
                        single_member,
                        Arc::clone(&p.thread_group),
                    )
                })
                .ok_or(SyscallError::ESRCH)?
            }
        };

    let mut rusage = Rusage::default();
    match who {
        RUSAGE_SELF => {
            let (total_u, total_s) = if single_member {
                (
                    self_u.saturating_add(exited_u),
                    self_s.saturating_add(exited_s),
                )
            } else {
                thread_group_user_sys_ticks_total(tgid, &group)
            };
            let (u_sec, u_usec) = ticks_to_timeval(total_u);
            let (s_sec, s_usec) = ticks_to_timeval(total_s);
            rusage.ru_utime_sec = u_sec;
            rusage.ru_utime_usec = u_usec;
            rusage.ru_stime_sec = s_sec;
            rusage.ru_stime_usec = s_usec;
            rusage.ru_maxrss = maxrss_kb;
        }
        RUSAGE_THREAD => {
            let (u_sec, u_usec) = ticks_to_timeval(self_u);
            let (s_sec, s_usec) = ticks_to_timeval(self_s);
            rusage.ru_utime_sec = u_sec;
            rusage.ru_utime_usec = u_usec;
            rusage.ru_stime_sec = s_sec;
            rusage.ru_stime_usec = s_usec;
            rusage.ru_maxrss = maxrss_kb;
        }
        RUSAGE_CHILDREN => {
            let (cu, cs, cmaxrss) = group.children_rusage();
            let (u_sec, u_usec) = ticks_to_timeval(cu);
            let (s_sec, s_usec) = ticks_to_timeval(cs);
            rusage.ru_utime_sec = u_sec;
            rusage.ru_utime_usec = u_usec;
            rusage.ru_stime_sec = s_sec;
            rusage.ru_stime_usec = s_usec;
            rusage.ru_maxrss = cmaxrss;
        }
        _ => unreachable!(),
    }

    let bytes = rusage.to_le_bytes();
    crate::usercopy::copy_to_user_safe(usage_ptr, &bytes).map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

/// Build a `SysInfo` snapshot (respecting cgroup memory virtualization as in `/proc/meminfo`).
fn build_sysinfo(cached_cgroup_id: Option<crate::cgroup::CgroupId>) -> SysInfo {
    let uptime_secs = crate::time::current_boottime_ns().div_ceil(1_000_000_000) as i64;
    let procs = crate::process::live_process_count().min(u16::MAX as usize) as u16;

    // parity: if the caller is inside a non-root cgroup with a finite
    // memory.max limit, expose cgroup-scoped RAM totals rather than host RAM.
    let cgroup_id_opt = cached_cgroup_id.or_else(crate::process::current_cgroup_id);
    if let Some(cgroup_id) = cgroup_id_opt {
        if cgroup_id != 0 {
            if let Some(cgroup) = crate::cgroup::lookup_cgroup(cgroup_id) {
                let limits = cgroup.limits();
                if let Some(memory_max) = limits.memory_max {
                    if memory_max != u64::MAX {
                        let snap = cgroup.get_stats();
                        let freeram = memory_max.saturating_sub(snap.memory_current);
                        return SysInfo {
                            uptime: uptime_secs,
                            loads: [0, 0, 0],
                            totalram: memory_max,
                            freeram,
                            sharedram: 0,
                            bufferram: 0,
                            totalswap: 0,
                            freeswap: 0,
                            procs,
                            pad: 0,
                            _pad2: 0,
                            totalhigh: 0,
                            freehigh: 0,
                            mem_unit: 1,
                            _pad3: 0,
                        };
                    }
                }
            }
        }
    }

    let (free_pages, total_pages) = mm::buddy_allocator::free_and_total_pages_fast()
        .or_else(mm::buddy_allocator::free_and_total_pages)
        .unwrap_or((0, 0));
    let totalram = (total_pages as u64).saturating_mul(4096);
    let freeram = (free_pages as u64).saturating_mul(4096);
    let bufferram = mm::page_cache::PAGE_CACHE.nr_pages().saturating_mul(4096);
    let (total_kb, used_kb) = crate::swap::swap_stats_kb();

    SysInfo {
        uptime: uptime_secs,
        loads: [0, 0, 0],
        totalram,
        freeram,
        sharedram: 0,
        bufferram,
        totalswap: (total_kb as u64).saturating_mul(1024),
        freeswap: (total_kb.saturating_sub(used_kb) as u64).saturating_mul(1024),
        procs,
        pad: 0,
        _pad2: 0,
        totalhigh: 0,
        freehigh: 0,
        mem_unit: 1,
        _pad3: 0,
    }
}

/// `sysinfo(info)` (Linux x86_64 syscall 99) fast `on_cpu` variant.
pub(super) fn sys_sysinfo_on_cpu(
    cpu: usize,
    pid: ProcessId,
    info_ptr: *mut u8,
    cgroup_id: crate::cgroup::CgroupId,
) -> SyscallResult {
    if info_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let info = build_sysinfo(Some(cgroup_id));
    let bytes = info.to_le_bytes();
    crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, info_ptr, &bytes)
        .map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

/// `sysinfo(info)` (Linux x86_64 syscall 99).
pub(super) fn sys_sysinfo(
    info_ptr: *mut u8,
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    if info_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let info = build_sysinfo(fast_cache.map(|c| c.cgroup_id));
    let bytes = info.to_le_bytes();
    crate::usercopy::copy_to_user_safe(info_ptr, &bytes).map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

/// `times(buf)` (Linux x86_64 syscall 100) fast `on_cpu` variant.
///
/// Returns monotonic clock ticks since boot scaled to `USER_HZ = 100` Hz
/// (`AT_CLKTCK = 100`, dividing internal 1 ms kernel ticks by 10).
pub(super) fn sys_times_on_cpu(cpu: usize, pid: ProcessId, buf_ptr: *mut u8) -> SyscallResult {
    const MS_PER_USER_TICK: u64 = 10;
    let now_ticks = crate::time::get_ticks() / MS_PER_USER_TICK;
    if !buf_ptr.is_null() {
        let (tgid, self_u, self_s, single_member, exited_u, exited_s, cu, cs, group) =
            crate::process::with_current_process_locked_on_cpu(cpu, pid, |p| {
                let s = p.sys_ticks_u64();
                let u = p.user_ticks();
                let single_member = p.thread_group.members() <= 1;
                let (eu, es) = p.thread_group.exited_member_ticks();
                let (cu, cs, _) = p.thread_group.children_rusage();
                (
                    p.tgid,
                    u,
                    s,
                    single_member,
                    eu,
                    es,
                    cu,
                    cs,
                    Arc::clone(&p.thread_group),
                )
            })
            .or_else(|| {
                crate::process::with_process_ref(pid, |proc_arc| {
                    let p = proc_arc.lock();
                    let s = p.sys_ticks_u64();
                    let u = p.user_ticks();
                    let single_member = p.thread_group.members() <= 1;
                    let (eu, es) = p.thread_group.exited_member_ticks();
                    let (cu, cs, _) = p.thread_group.children_rusage();
                    (
                        p.tgid,
                        u,
                        s,
                        single_member,
                        eu,
                        es,
                        cu,
                        cs,
                        Arc::clone(&p.thread_group),
                    )
                })
            })
            .ok_or(SyscallError::ESRCH)?;
        let (total_u, total_s) = if single_member {
            (
                self_u.saturating_add(exited_u),
                self_s.saturating_add(exited_s),
            )
        } else {
            thread_group_user_sys_ticks_total(tgid, &group)
        };
        let tms = Tms {
            tms_utime: (total_u / MS_PER_USER_TICK) as i64,
            tms_stime: (total_s / MS_PER_USER_TICK) as i64,
            tms_cutime: (cu / MS_PER_USER_TICK) as i64,
            tms_cstime: (cs / MS_PER_USER_TICK) as i64,
        };
        let bytes = tms.to_le_bytes();
        crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf_ptr, &bytes)
            .map_err(|_| SyscallError::EFAULT)?;
    }
    Ok(now_ticks as usize)
}

/// `times(buf)` (Linux x86_64 syscall 100).
///
/// Returns monotonic clock ticks since boot scaled to `USER_HZ = 100` Hz
/// (`AT_CLKTCK = 100`, dividing internal 1 ms kernel ticks by 10).
/// Linux permits `buf == NULL` to query the monotonic tick count without writing `tms`.
pub(super) fn sys_times(buf_ptr: *mut u8) -> SyscallResult {
    const MS_PER_USER_TICK: u64 = 10;
    let now_ticks = crate::time::get_ticks() / MS_PER_USER_TICK;
    if !buf_ptr.is_null() {
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let (tgid, self_u, self_s, single_member, exited_u, exited_s, cu, cs, group) =
            crate::process::with_process_ref(pid, |proc_arc| {
                let p = proc_arc.lock();
                let s = p.sys_ticks_u64();
                let u = p.user_ticks();
                let single_member = p.thread_group.members() <= 1;
                let (eu, es) = p.thread_group.exited_member_ticks();
                let (cu, cs, _) = p.thread_group.children_rusage();
                (
                    p.tgid,
                    u,
                    s,
                    single_member,
                    eu,
                    es,
                    cu,
                    cs,
                    Arc::clone(&p.thread_group),
                )
            })
            .ok_or(SyscallError::ESRCH)?;
        let (total_u, total_s) = if single_member {
            (
                self_u.saturating_add(exited_u),
                self_s.saturating_add(exited_s),
            )
        } else {
            thread_group_user_sys_ticks_total(tgid, &group)
        };
        let tms = Tms {
            tms_utime: (total_u / MS_PER_USER_TICK) as i64,
            tms_stime: (total_s / MS_PER_USER_TICK) as i64,
            tms_cutime: (cu / MS_PER_USER_TICK) as i64,
            tms_cstime: (cs / MS_PER_USER_TICK) as i64,
        };
        let bytes = tms.to_le_bytes();
        crate::usercopy::copy_to_user_safe(buf_ptr, &bytes).map_err(|_| SyscallError::EFAULT)?;
    }
    Ok(now_ticks as usize)
}

/// Resolve caller context needed for `getpriority` / `setpriority` without
/// holding any PCB lock across `PROCESS_TABLE`.
struct PriorityCallerContext {
    caller_pid: ProcessId,
    caller_pgid: ProcessId,
    caller_host_euid: u32,
    privileged: bool,
    caller_pid_ns: Option<crate::PidNamespaceArc>,
    caller_user_ns: alloc::sync::Arc<crate::user_namespace::UserNamespace>,
}

fn capture_priority_caller_context() -> Result<PriorityCallerContext, SyscallError> {
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let caller_arc = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;
    let (caller_pgid, caller_pid_ns, caller_user_ns, creds_arc, has_admin_cap_right) = {
        let p = caller_arc.lock();
        (
            p.thread_group.pgid(),
            crate::pid_namespace::owning_namespace(&p.pid_ns_chain),
            p.user_ns.clone(),
            p.shared_credentials(),
            p.has_cap_rights(cap::CapRights::ADMIN),
        )
    };
    let (ns_euid, cap_effective) = {
        let creds = creds_arc.try_read().ok_or(SyscallError::EAGAIN)?;
        (creds.euid, creds.cap_effective)
    };
    let caller_host_euid = caller_user_ns
        .map_uid_from_ns(ns_euid)
        .ok_or(SyscallError::EPERM)?;
    // P-6: Lowering nice / reprioritizing foreign tasks requires root-ns
    // CAP_SYS_NICE or root-ns CapRights::ADMIN (never bare euid == 0).
    let privileged = caller_user_ns.is_root()
        && ((cap_effective & POSIX_CAP_SYS_NICE_BIT) != 0 || has_admin_cap_right);

    Ok(PriorityCallerContext {
        caller_pid,
        caller_pgid,
        caller_host_euid,
        privileged,
        caller_pid_ns,
        caller_user_ns,
    })
}

/// Target selector resolved once for `getpriority` / `setpriority`.
enum PriorityTarget {
    Process(ProcessId),
    PgrpGlobal(ProcessId),
    PgrpNs(ProcessId),
    HostUid(u32),
}

fn resolve_priority_target(
    ctx: &PriorityCallerContext,
    which: i32,
    who: u32,
) -> Result<PriorityTarget, SyscallError> {
    match which {
        PRIO_PROCESS => {
            if who == 0 {
                Ok(PriorityTarget::Process(ctx.caller_pid))
            } else {
                let global_pid = match &ctx.caller_pid_ns {
                    Some(ns) => crate::pid_namespace::resolve_pid_in_namespace(ns, who as usize)
                        .ok_or(SyscallError::ESRCH)?,
                    None => who as ProcessId,
                };
                Ok(PriorityTarget::Process(global_pid))
            }
        }
        PRIO_PGRP => {
            if who == 0 {
                Ok(PriorityTarget::PgrpGlobal(ctx.caller_pgid))
            } else if let Some(ns) = &ctx.caller_pid_ns {
                if let Some(global_pgid) =
                    crate::pid_namespace::resolve_pid_in_namespace(ns, who as usize)
                {
                    Ok(PriorityTarget::PgrpGlobal(global_pgid))
                } else {
                    Ok(PriorityTarget::PgrpNs(who as ProcessId))
                }
            } else {
                Ok(PriorityTarget::PgrpGlobal(who as ProcessId))
            }
        }
        PRIO_USER => {
            let host_uid = if who == 0 {
                ctx.caller_host_euid
            } else {
                ctx.caller_user_ns
                    .map_uid_from_ns(who)
                    .ok_or(SyscallError::ESRCH)?
            };
            Ok(PriorityTarget::HostUid(host_uid))
        }
        _ => Err(SyscallError::EINVAL),
    }
}

fn process_matches_priority_target(
    proc: &crate::process::Process,
    ctx: &PriorityCallerContext,
    target: &PriorityTarget,
) -> bool {
    // Enforce PID namespace visibility for every target scan.
    if let Some(ns) = &ctx.caller_pid_ns {
        if !crate::pid_namespace::is_visible_in_namespace(ns, &proc.pid_ns_chain) {
            return false;
        }
    }
    match target {
        PriorityTarget::Process(global_pid) => proc.pid == *global_pid,
        PriorityTarget::PgrpGlobal(global_pgid) => proc.thread_group.pgid() == *global_pgid,
        PriorityTarget::PgrpNs(ns_pgid) => match &ctx.caller_pid_ns {
            Some(ns) => ns.lookup_ns_pid(proc.thread_group.pgid()) == Some(*ns_pgid),
            None => proc.thread_group.pgid() == *ns_pgid,
        },
        PriorityTarget::HostUid(target_host_uid) => {
            let creds = proc.shared_credentials();
            let Some(c) = creds.try_read() else {
                return false;
            };
            proc.user_ns.map_uid_from_ns(c.uid) == Some(*target_host_uid)
        }
    }
}

/// `getpriority(which, who)` (Linux x86_64 syscall 140).
///
/// Returns `20 - nice` (`1..=40`) of the highest-priority (lowest nice) matching process.
pub(super) fn sys_getpriority(
    which: i32,
    who: u32,
    entry_proc: Option<&ProcessArc>,
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    if !matches!(which, PRIO_PROCESS | PRIO_PGRP | PRIO_USER) {
        return Err(SyscallError::EINVAL);
    }
    // O(1) self fast path for `getpriority(PRIO_PROCESS, 0)`: `process_matches_priority_target`
    // only ever matches `proc.pid == caller_pid` (always visible in caller's own PID ns),
    // avoiding the global `PROCESS_TABLE` scan and locking every PCB on the system.
    if which == PRIO_PROCESS && who == 0 {
        if let Some(cache) = fast_cache {
            return Ok(nice_to_getpriority(clamp_nice(cache.nice as i32)));
        }
        let nice = match entry_proc {
            Some(p) => p.lock().nice,
            None => {
                let pid = current_pid().ok_or(SyscallError::ESRCH)?;
                crate::process::with_process_ref(pid, |p| p.lock().nice)
                    .ok_or(SyscallError::ESRCH)?
            }
        };
        return Ok(nice_to_getpriority(clamp_nice(nice)));
    }
    let ctx = capture_priority_caller_context()?;
    let target = resolve_priority_target(&ctx, which, who)?;

    // O(1) direct lookup for `PRIO_PROCESS` (`kc-syscall-core-7`): never scan
    // `PROCESS_TABLE` or take the exclusive writer lock for a single-PID query.
    if let PriorityTarget::Process(global_pid) = target {
        let nice = crate::process::with_process_ref(global_pid, |proc_arc| {
            let p = proc_arc.lock();
            process_matches_priority_target(&p, &ctx, &target).then(|| clamp_nice(p.nice))
        })
        .flatten()
        .ok_or(SyscallError::ESRCH)?;
        return Ok(nice_to_getpriority(nice));
    }

    let table = crate::process::PROCESS_TABLE.read();
    let mut best_nice: Option<i32> = None;
    for slot in table.iter() {
        let Some(proc_arc) = slot else {
            continue;
        };
        let p = proc_arc.lock();
        if process_matches_priority_target(&p, &ctx, &target) {
            let n = clamp_nice(p.nice);
            best_nice = Some(match best_nice {
                Some(prev) => prev.min(n),
                None => n,
            });
        }
    }

    match best_nice {
        Some(nice) => Ok(nice_to_getpriority(nice)),
        None => Err(SyscallError::ESRCH),
    }
}

/// `setpriority(which, who, prio)` (Linux x86_64 syscall 141).
pub(super) fn sys_setpriority(which: i32, who: u32, prio: i32) -> SyscallResult {
    if !matches!(which, PRIO_PROCESS | PRIO_PGRP | PRIO_USER) {
        return Err(SyscallError::EINVAL);
    }
    let new_nice = clamp_nice(prio);

    // Fast path: setting the caller's own nice value (`PRIO_PROCESS, who == 0`)
    // never needs a full `PROCESS_TABLE` scan.
    if which == PRIO_PROCESS && who == 0 {
        let caller = current_pid().ok_or(SyscallError::ESRCH)?;
        let changed =
            crate::process::with_process_ref(caller, |proc_arc| -> Result<bool, SyscallError> {
                let mut p = proc_arc.lock();
                if new_nice < p.nice {
                    let creds = p.shared_credentials();
                    let c = creds.try_read().ok_or(SyscallError::EAGAIN)?;
                    // P-6: Lowering nice requires root-ns CAP_SYS_NICE or
                    // root-ns CapRights::ADMIN (never bare euid == 0).
                    let privileged = p.user_ns.is_root()
                        && ((c.cap_effective & POSIX_CAP_SYS_NICE_BIT) != 0
                            || p.has_cap_rights(cap::CapRights::ADMIN));
                    if !privileged {
                        return Err(SyscallError::EACCES);
                    }
                }
                let mut changed = false;
                if p.nice != new_nice {
                    let _ = crate::process::settle_exec_for_sched_param_locked(&mut p);
                    p.nice = new_nice;
                    let sched_prio = sched_compute_effective_priority(
                        p.sched_policy,
                        p.sched_rt_priority,
                        new_nice,
                    );
                    p.priority = sched_prio;
                    p.base_dynamic_priority = sched_prio;
                    p.recompute_effective_priority();
                    p.refresh_eevdf_weight();
                    if matches!(
                        crate::sched_policy::classify_task(p.sched_policy, false),
                        crate::sched_policy::SchedClass::Fair
                            | crate::sched_policy::SchedClass::Idle
                    ) && !p.eevdf.needs_vruntime_place
                    {
                        p.eevdf.recompute_vdeadline_for_remaining();
                    }
                    p.bump_task_slow_event_seq();
                    changed = true;
                }
                Ok(changed)
            })
            .ok_or(SyscallError::ESRCH)??;
        // Strictly outside `with_process_ref` (`PROCESS_TABLE.read()`, Level 5)
        // so `on_sched_param_changed` can acquire `READY_QUEUE` (Level 3) -> `PCB` (Level 5).
        if changed {
            crate::scheduler_hook::notify_sched_param_changed(caller);
        }
        return Ok(0);
    }

    let ctx = capture_priority_caller_context()?;
    let target = resolve_priority_target(&ctx, which, who)?;

    // O(1) direct lookup for `PRIO_PROCESS` (`kc-syscall-core-7`): never scan
    // `PROCESS_TABLE` or take the exclusive writer lock for a single-PID update.
    if let PriorityTarget::Process(global_pid) = target {
        let (changed, kick_mask) = crate::process::with_process_ref(
            global_pid,
            |proc_arc| -> Result<(bool, u64), SyscallError> {
                let mut p = proc_arc.lock();
                if !process_matches_priority_target(&p, &ctx, &target) {
                    return Err(SyscallError::ESRCH);
                }
                let (t_uid, t_euid) = {
                    let creds = p.shared_credentials();
                    let c = creds.try_read().ok_or(SyscallError::EAGAIN)?;
                    (
                        p.user_ns.map_uid_from_ns(c.uid),
                        p.user_ns.map_uid_from_ns(c.euid),
                    )
                };
                check_setpriority_permission(
                    ctx.caller_host_euid,
                    ctx.privileged,
                    t_uid,
                    t_euid,
                    p.nice,
                    new_nice,
                )?;
                let mut changed = false;
                let mut kick_mask = 0u64;
                if p.nice != new_nice {
                    let now_mono_ns = crate::time::monotonic_ns();
                    let now_budget_ns = crate::time::get_ticks().saturating_mul(1_000_000);
                    if let Some(outcome) =
                        crate::process::settle_exec_for_sched_param_locked_at_with_outcome(
                            &mut p,
                            now_mono_ns,
                            now_budget_ns,
                        )
                    {
                        if outcome.need_kick && outcome.owner_cpu < 64 {
                            kick_mask |= 1u64 << outcome.owner_cpu;
                        }
                    }
                    p.nice = new_nice;
                    let sched_prio = sched_compute_effective_priority(
                        p.sched_policy,
                        p.sched_rt_priority,
                        new_nice,
                    );
                    p.priority = sched_prio;
                    p.base_dynamic_priority = sched_prio;
                    p.recompute_effective_priority();
                    p.refresh_eevdf_weight();
                    if matches!(
                        crate::sched_policy::classify_task(p.sched_policy, false),
                        crate::sched_policy::SchedClass::Fair
                            | crate::sched_policy::SchedClass::Idle
                    ) && !p.eevdf.needs_vruntime_place
                    {
                        p.eevdf.recompute_vdeadline_for_remaining();
                    }
                    p.bump_task_slow_event_seq();
                    changed = true;
                }
                Ok((changed, kick_mask))
            },
        )
        .ok_or(SyscallError::ESRCH)??;
        if kick_mask != 0 {
            crate::process::notify_cpuset_kick_cpus(kick_mask);
        }
        if changed {
            crate::scheduler_hook::notify_sched_param_changed(global_pid);
        }
        return Ok(0);
    }

    let table = crate::process::PROCESS_TABLE.read();

    // Pass 1: validate existence and permissions across all matching targets
    // before mutating any task (canonical PROCESS_TABLE -> PCB order, zero alloc).
    let mut matched = 0usize;
    for slot in table.iter() {
        let Some(proc_arc) = slot else {
            continue;
        };
        let p = proc_arc.lock();
        if !process_matches_priority_target(&p, &ctx, &target) {
            continue;
        }
        matched += 1;
        let (t_uid, t_euid) = {
            let creds = p.shared_credentials();
            let c = creds.try_read().ok_or(SyscallError::EAGAIN)?;
            (
                p.user_ns.map_uid_from_ns(c.uid),
                p.user_ns.map_uid_from_ns(c.euid),
            )
        };
        check_setpriority_permission(
            ctx.caller_host_euid,
            ctx.privileged,
            t_uid,
            t_euid,
            p.nice,
            new_nice,
        )?;
    }
    if matched == 0 {
        return Err(SyscallError::ESRCH);
    }

    // Pass 2: apply new nice value and recompute scheduler priority while
    // preserving RT / SCHED_IDLE / SCHED_DEADLINE scheduling policies.
    // Batch notifications in 64-PID slices (dropping `PROCESS_TABLE` between
    // batches) so bulk `setpriority` over >64 matching tasks never drops
    // `notify_sched_param_changed` or remote settlement reschedule kicks
    // (A8-MAJOR-06).
    let mut any_changed = false;
    let mut next_slot = 0usize;
    let mut table_opt = Some(table);
    while let Some(table) = table_opt.take() {
        let mut changed_pids = [0usize; 64];
        let mut changed_len = 0usize;
        let mut kick_mask = 0u64;
        let mut hit_batch_limit = false;
        for (slot_idx, slot) in table.iter().enumerate().skip(next_slot) {
            let Some(proc_arc) = slot else {
                continue;
            };
            let mut p = proc_arc.lock();
            if !process_matches_priority_target(&p, &ctx, &target) {
                continue;
            }
            // Re-validate credentials and nice-lowering authorization under the
            // target's PCB lock because `PROCESS_TABLE.read()` allows concurrent
            // setuid/exec/setpriority transitions between Pass 1 and Pass 2.
            let (t_uid, t_euid) = {
                let creds = p.shared_credentials();
                let ids = match creds.try_read() {
                    Some(c) => (
                        p.user_ns.map_uid_from_ns(c.uid),
                        p.user_ns.map_uid_from_ns(c.euid),
                    ),
                    None => {
                        if any_changed {
                            continue;
                        }
                        return Err(SyscallError::EAGAIN);
                    }
                };
                ids
            };
            if let Err(e) = check_setpriority_permission(
                ctx.caller_host_euid,
                ctx.privileged,
                t_uid,
                t_euid,
                p.nice,
                new_nice,
            ) {
                if any_changed {
                    continue;
                }
                return Err(e);
            }
            if p.nice != new_nice {
                // Sample both clocks INSIDE each changed task's PCB guard
                // immediately before settlement so earlier tasks in the batch
                // never leave a stale settlement timestamp (A9-MAJOR-07).
                let now_mono_ns = crate::time::monotonic_ns();
                let now_budget_ns = crate::time::get_ticks().saturating_mul(1_000_000);
                if let Some(outcome) =
                    crate::process::settle_exec_for_sched_param_locked_at_with_outcome(
                        &mut p,
                        now_mono_ns,
                        now_budget_ns,
                    )
                {
                    if outcome.need_kick && outcome.owner_cpu < 64 {
                        kick_mask |= 1u64 << outcome.owner_cpu;
                    }
                }
                any_changed = true;
                p.nice = new_nice;
                let sched_prio =
                    sched_compute_effective_priority(p.sched_policy, p.sched_rt_priority, new_nice);
                p.priority = sched_prio;
                p.base_dynamic_priority = sched_prio;
                p.recompute_effective_priority();
                p.refresh_eevdf_weight();
                if matches!(
                    crate::sched_policy::classify_task(p.sched_policy, false),
                    crate::sched_policy::SchedClass::Fair | crate::sched_policy::SchedClass::Idle
                ) && !p.eevdf.needs_vruntime_place
                {
                    p.eevdf.recompute_vdeadline_for_remaining();
                }
                changed_pids[changed_len] = p.pid;
                changed_len += 1;
                if changed_len == changed_pids.len() {
                    next_slot = slot_idx + 1;
                    hit_batch_limit = true;
                    break;
                }
            }
        }
        drop(table);
        if kick_mask != 0 {
            crate::process::notify_cpuset_kick_cpus(kick_mask);
        }
        for &pid in &changed_pids[..changed_len] {
            crate::scheduler_hook::notify_sched_param_changed(pid);
        }
        if hit_batch_limit {
            table_opt = Some(crate::process::PROCESS_TABLE.read());
        }
    }
    if any_changed {
        crate::process::bump_syscall_slow_event_seq();
    }

    Ok(0)
}

/// `getcpu(cpu, node, tcache)` (Linux x86_64 syscall 309).
///
/// Writes the current logical CPU ID to `*cpu` (if non-NULL) and its NUMA node
/// to `*node` (if non-NULL). `tcache` is deprecated and ignored per Linux ABI.
#[inline]
pub(super) fn sys_getcpu_on_cpu(
    cpu: usize,
    pid: ProcessId,
    cpu_ptr: *mut u32,
    node_ptr: *mut u32,
) -> SyscallResult {
    let cpu_id = cpu as u32;
    let node_id = u32::from(mm::numa::node_for_cpu(cpu_id as usize));

    if !cpu_ptr.is_null() && !node_ptr.is_null() {
        crate::usercopy::copy_to_user_u32_pair_on_cpu(cpu, pid, cpu_ptr, cpu_id, node_ptr, node_id)
            .map_err(|_| SyscallError::EFAULT)?;
        return Ok(0);
    }
    if !cpu_ptr.is_null() {
        crate::usercopy::copy_to_user_safe_on_cpu(
            cpu,
            pid,
            cpu_ptr as *mut u8,
            &cpu_id.to_le_bytes(),
        )
        .map_err(|_| SyscallError::EFAULT)?;
    }
    if !node_ptr.is_null() {
        crate::usercopy::copy_to_user_safe_on_cpu(
            cpu,
            pid,
            node_ptr as *mut u8,
            &node_id.to_le_bytes(),
        )
        .map_err(|_| SyscallError::EFAULT)?;
    }
    Ok(0)
}

pub(super) fn sys_getcpu(cpu_ptr: *mut u32, node_ptr: *mut u32, _tcache: usize) -> SyscallResult {
    let cpu_id = cpu_local::current_cpu_id() as u32;
    let node_id = u32::from(mm::numa::node_for_cpu(cpu_id as usize));

    if !cpu_ptr.is_null() && !node_ptr.is_null() {
        crate::usercopy::copy_to_user_u32_pair(cpu_ptr, cpu_id, node_ptr, node_id)
            .map_err(|_| SyscallError::EFAULT)?;
        return Ok(0);
    }
    if !cpu_ptr.is_null() {
        crate::usercopy::copy_to_user_safe(cpu_ptr as *mut u8, &cpu_id.to_le_bytes())
            .map_err(|_| SyscallError::EFAULT)?;
    }
    if !node_ptr.is_null() {
        crate::usercopy::copy_to_user_safe(node_ptr as *mut u8, &node_id.to_le_bytes())
            .map_err(|_| SyscallError::EFAULT)?;
    }
    Ok(0)
}

// ============================================================================
// POSIX & Extended Scheduling Syscalls (142-148, 314-315)
// ============================================================================

/// Linux x86-64 scheduling policies.
pub(super) const SCHED_OTHER: u32 = 0;
pub(super) const SCHED_FIFO: u32 = 1;
pub(super) const SCHED_RR: u32 = 2;
pub(super) const SCHED_BATCH: u32 = 3;
pub(super) const SCHED_IDLE: u32 = 5;
pub(super) const SCHED_DEADLINE: u32 = 6;

/// `sched_setscheduler(2)` OR-ed policy flag: reset to `SCHED_OTHER` on fork.
pub(super) const SCHED_RESET_ON_FORK: u32 = 0x4000_0000;

/// `sched_setattr(2)` / `sched_getattr(2)` flags.
pub(super) const SCHED_FLAG_RESET_ON_FORK: u64 = 0x01;
pub(super) const SCHED_FLAG_KEEP_POLICY: u64 = 0x08;
pub(super) const SCHED_FLAG_KEEP_PARAMS: u64 = 0x10;
pub(super) const SCHED_FLAG_UTIL_CLAMP_MIN: u64 = 0x20;
pub(super) const SCHED_FLAG_UTIL_CLAMP_MAX: u64 = 0x40;
const SCHED_FLAG_ALL_SUPPORTED: u64 = SCHED_FLAG_RESET_ON_FORK
    | SCHED_FLAG_KEEP_POLICY
    | SCHED_FLAG_KEEP_PARAMS
    | SCHED_FLAG_UTIL_CLAMP_MIN
    | SCHED_FLAG_UTIL_CLAMP_MAX;

/// Upper bound on `SCHED_DEADLINE` runtime/deadline/period values (`2^63 - 1`,
/// matching Linux `__checkparam_dl`).
const SCHED_DL_MAX_NS: u64 = i64::MAX as u64;
/// Minimum accepted `SCHED_DEADLINE` runtime (`1024` ns).
const SCHED_DL_MIN_RUNTIME_NS: u64 = 1024;

/// Linux `struct sched_attr` wire sizes (VER0 = 48 bytes, VER1 = 56 bytes).
const SCHED_ATTR_SIZE_VER0: usize = 48;
const SCHED_ATTR_SIZE_VER1: usize = 56;
const SCHED_UTIL_CLAMP_MAX: u32 = 1024;
/// Default `SCHED_RR` time quantum (100 ms, derived from `RR_TIMESLICE_TICKS`).
const SCHED_RR_DEFAULT_QUANTUM_NS: i64 =
    (crate::sched_policy::RR_TIMESLICE_TICKS as i64) * 1_000_000;

#[inline]
pub(super) const fn sched_policy_is_rt(policy: u32) -> bool {
    matches!(policy, SCHED_FIFO | SCHED_RR)
}

#[inline]
pub(super) const fn sched_policy_is_valid_legacy(policy: u32) -> bool {
    matches!(
        policy,
        SCHED_OTHER | SCHED_FIFO | SCHED_RR | SCHED_BATCH | SCHED_IDLE
    )
}

#[inline]
pub(super) const fn sched_policy_is_valid_attr(policy: u32) -> bool {
    sched_policy_is_valid_legacy(policy) || policy == SCHED_DEADLINE
}

#[inline]
pub(super) const fn sched_priority_range(policy: u32) -> Option<(u32, u32)> {
    match policy {
        SCHED_FIFO | SCHED_RR => Some((1, 99)),
        SCHED_OTHER | SCHED_BATCH | SCHED_IDLE | SCHED_DEADLINE => Some((0, 0)),
        _ => None,
    }
}

#[inline]
pub(super) const fn sched_compute_effective_priority(
    policy: u32,
    rt_prio: u32,
    nice: i32,
) -> crate::process::Priority {
    match policy {
        SCHED_DEADLINE => 0,
        SCHED_FIFO | SCHED_RR => {
            let clamped = if rt_prio < 1 {
                1
            } else if rt_prio > 99 {
                99
            } else {
                rt_prio
            };
            (99 - clamped) as crate::process::Priority
        }
        SCHED_IDLE => 139,
        _ => nice_to_sched_priority(nice),
    }
}

/// Resolve a `sched_*` `pid` argument in the caller's PID namespace.
fn sched_resolve_target(pid: i32) -> Result<(ProcessId, ProcessArc), SyscallError> {
    if pid < 0 {
        return Err(SyscallError::EINVAL);
    }
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    if pid == 0 {
        let proc_arc = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;
        return Ok((caller_pid, proc_arc));
    }
    let caller_ns = {
        let caller_arc = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;
        let caller = caller_arc.lock();
        crate::pid_namespace::owning_namespace(&caller.pid_ns_chain)
    };
    let global_pid = match caller_ns {
        Some(ns) => crate::pid_namespace::resolve_pid_in_namespace(&ns, pid as ProcessId)
            .ok_or(SyscallError::ESRCH)?,
        None => pid as ProcessId,
    };
    let target_arc = get_process(global_pid).ok_or(SyscallError::ESRCH)?;
    {
        let t = target_arc.lock();
        if matches!(
            t.state,
            crate::process::ProcessState::Provisioning
                | crate::process::ProcessState::Zombie
                | crate::process::ProcessState::Terminated
        ) {
            return Err(SyscallError::ESRCH);
        }
    }
    Ok((global_pid, target_arc))
}

/// Snapshot caller's host EUID and privilege status (must be called BEFORE
/// locking the target PCB to avoid any PCB->PCB lock ordering hazard).
fn sched_caller_privilege() -> Result<(u32, bool), SyscallError> {
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let caller_arc = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;
    let (host_euid, cap_effective, is_root_ns) = {
        let caller = caller_arc.lock();
        let creds = caller.shared_credentials();
        let c = creds.try_read().ok_or(SyscallError::EAGAIN)?;
        (
            caller.user_ns.map_uid_from_ns(c.euid),
            c.cap_effective,
            caller.user_ns.is_root(),
        )
    };
    // P-6: Honor POSIX CAP_SYS_NICE or CapRights::ADMIN in root user_ns (never bare euid == 0).
    let privileged = is_root_ns
        && ((cap_effective & POSIX_CAP_SYS_NICE_BIT) != 0
            || current_has_cap_rights(cap::CapRights::ADMIN));
    Ok((host_euid.unwrap_or(u32::MAX), privileged))
}

/// Check Linux `CAP_SYS_NICE` / ownership rules before mutating `target`'s
/// scheduling policy or parameters.
#[allow(clippy::too_many_arguments)]
fn sched_check_set_permission(
    caller_host_euid: u32,
    privileged: bool,
    target: &crate::process::Process,
    new_policy: u32,
    new_rt_prio: u32,
    new_nice: i32,
    new_reset_on_fork: bool,
    uclamp_requested: bool,
) -> Result<(), SyscallError> {
    if privileged {
        return Ok(());
    }
    let (t_uid, t_euid) = {
        let creds = target.shared_credentials();
        let c = creds.try_read().ok_or(SyscallError::EAGAIN)?;
        (
            target.user_ns.map_uid_from_ns(c.uid),
            target.user_ns.map_uid_from_ns(c.euid),
        )
    };
    let owns_target = caller_host_euid != u32::MAX
        && (t_uid == Some(caller_host_euid) || t_euid == Some(caller_host_euid));
    if !owns_target {
        return Err(SyscallError::EPERM);
    }
    if uclamp_requested {
        return Err(SyscallError::EPERM);
    }
    // Unprivileged callers cannot clear SCHED_RESET_ON_FORK once set.
    if target.sched_reset_on_fork && !new_reset_on_fork {
        return Err(SyscallError::EPERM);
    }
    // Unprivileged callers cannot switch into SCHED_DEADLINE, leave SCHED_IDLE,
    // switch RT policy (e.g. SCHED_RR -> SCHED_FIFO), raise RT priority, or lower nice.
    if new_policy == SCHED_DEADLINE {
        return Err(SyscallError::EPERM);
    }
    if target.sched_policy == SCHED_IDLE && new_policy != SCHED_IDLE {
        return Err(SyscallError::EPERM);
    }
    if sched_policy_is_rt(new_policy) {
        let rlim_rtprio = target
            .effective_rlimit(crate::process::RLIMIT_RTPRIO)
            .rlim_cur;
        let allowed_by_rlimit = rlim_rtprio > 0 && (new_rt_prio as u64) <= rlim_rtprio;
        if !allowed_by_rlimit
            && (target.sched_policy != new_policy || new_rt_prio > target.sched_rt_priority)
        {
            return Err(SyscallError::EPERM);
        }
    } else if new_nice < clamp_nice(target.nice) {
        return Err(SyscallError::EPERM);
    }
    Ok(())
}

/// `sched_get_priority_max(policy)` (Linux x86_64 syscall 146).
pub(super) fn sys_sched_get_priority_max(policy: i32) -> SyscallResult {
    if policy < 0 {
        return Err(SyscallError::EINVAL);
    }
    let (_min, max) = sched_priority_range(policy as u32).ok_or(SyscallError::EINVAL)?;
    Ok(max as usize)
}

/// `sched_get_priority_min(policy)` (Linux x86_64 syscall 147).
pub(super) fn sys_sched_get_priority_min(policy: i32) -> SyscallResult {
    if policy < 0 {
        return Err(SyscallError::EINVAL);
    }
    let (min, _max) = sched_priority_range(policy as u32).ok_or(SyscallError::EINVAL)?;
    Ok(min as usize)
}

/// `sched_getscheduler(pid)` (Linux x86_64 syscall 145).
pub(super) fn sys_sched_getscheduler(pid: i32) -> SyscallResult {
    let (_gid, target_arc) = sched_resolve_target(pid)?;
    let (policy, reset_on_fork) = {
        let t = target_arc.lock();
        (t.sched_policy, t.sched_reset_on_fork)
    };
    let raw = policy
        | if reset_on_fork {
            SCHED_RESET_ON_FORK
        } else {
            0
        };
    Ok(raw as usize)
}

/// `sched_getparam(pid, param)` (Linux x86_64 syscall 143).
pub(super) fn sys_sched_getparam(pid: i32, param: *mut i32) -> SyscallResult {
    if pid < 0 || param.is_null() {
        return Err(SyscallError::EINVAL);
    }
    let (_gid, target_arc) = sched_resolve_target(pid)?;
    let prio = {
        let t = target_arc.lock();
        if sched_policy_is_rt(t.sched_policy) {
            t.sched_rt_priority as i32
        } else {
            0
        }
    };
    crate::usercopy::copy_to_user_safe(param as *mut u8, &prio.to_ne_bytes())
        .map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

/// Deterministic-timestamp core of `sys_sched_setparam` PCB mutation (used
/// directly by `sys_sched_setparam` and behavioral regressions — C-m4).
fn apply_sched_setparam_locked_at(
    t: &mut crate::process::Process,
    u_prio: u32,
    now_mono_ns: u64,
    now_budget_ns: u64,
) -> bool {
    let changed = t.sched_rt_priority != u_prio;
    if changed {
        let _ =
            crate::process::settle_exec_for_sched_param_locked_at(t, now_mono_ns, now_budget_ns);
    }
    t.sched_rt_priority = u_prio;
    let eff = sched_compute_effective_priority(t.sched_policy, u_prio, t.nice);
    t.priority = eff;
    t.base_dynamic_priority = eff;
    t.recompute_effective_priority();
    t.reset_time_slice();
    if changed && sched_policy_is_rt(t.sched_policy) {
        t.eevdf.rt_enqueue_seq = 0;
    }
    if changed {
        t.bump_task_slow_event_seq();
    }
    changed
}

/// `sched_setparam(pid, param)` (Linux x86_64 syscall 142).
pub(super) fn sys_sched_setparam(pid: i32, param: *const i32) -> SyscallResult {
    if pid < 0 || param.is_null() {
        return Err(SyscallError::EINVAL);
    }
    let mut raw = [0u8; 4];
    crate::usercopy::copy_from_user_safe(&mut raw, param as *const u8)
        .map_err(|_| SyscallError::EFAULT)?;
    let req_prio = i32::from_ne_bytes(raw);
    if req_prio < 0 {
        return Err(SyscallError::EINVAL);
    }

    let (caller_euid, privileged) = sched_caller_privilege()?;
    let (target_pid, target_arc) = sched_resolve_target(pid)?;
    let changed = {
        let mut t = target_arc.lock();
        if matches!(
            t.state,
            crate::process::ProcessState::Provisioning
                | crate::process::ProcessState::Zombie
                | crate::process::ProcessState::Terminated
        ) {
            return Err(SyscallError::ESRCH);
        }
        if t.sched_policy == SCHED_DEADLINE {
            return Err(SyscallError::EINVAL);
        }
        let (min_p, max_p) = sched_priority_range(t.sched_policy).ok_or(SyscallError::EINVAL)?;
        let u_prio = req_prio as u32;
        if u_prio < min_p || u_prio > max_p {
            return Err(SyscallError::EINVAL);
        }
        sched_check_set_permission(
            caller_euid,
            privileged,
            &t,
            t.sched_policy,
            u_prio,
            t.nice,
            t.sched_reset_on_fork,
            false,
        )?;
        apply_sched_setparam_locked_at(
            &mut t,
            u_prio,
            crate::time::monotonic_ns(),
            crate::time::get_ticks().saturating_mul(1_000_000),
        )
    };
    if changed {
        crate::scheduler_hook::notify_sched_param_changed(target_pid);
    }
    Ok(0)
}

/// `sched_setscheduler(pid, policy, param)` (Linux x86_64 syscall 144).
pub(super) fn sys_sched_setscheduler(pid: i32, policy: i32, param: *const i32) -> SyscallResult {
    if pid < 0 || param.is_null() {
        return Err(SyscallError::EINVAL);
    }
    let raw_policy = policy as u32;
    let reset_on_fork = (raw_policy & SCHED_RESET_ON_FORK) != 0;
    let base_policy = raw_policy & !SCHED_RESET_ON_FORK;
    if !sched_policy_is_valid_legacy(base_policy) {
        return Err(SyscallError::EINVAL);
    }
    let mut raw = [0u8; 4];
    crate::usercopy::copy_from_user_safe(&mut raw, param as *const u8)
        .map_err(|_| SyscallError::EFAULT)?;
    let req_prio = i32::from_ne_bytes(raw);
    if req_prio < 0 {
        return Err(SyscallError::EINVAL);
    }
    let (min_p, max_p) = sched_priority_range(base_policy).ok_or(SyscallError::EINVAL)?;
    let u_prio = req_prio as u32;
    if u_prio < min_p || u_prio > max_p {
        return Err(SyscallError::EINVAL);
    }

    let (caller_euid, privileged) = sched_caller_privilege()?;
    let (target_pid, target_arc) = sched_resolve_target(pid)?;
    let changed = {
        let mut t = target_arc.lock();
        if matches!(
            t.state,
            crate::process::ProcessState::Provisioning
                | crate::process::ProcessState::Zombie
                | crate::process::ProcessState::Terminated
        ) {
            return Err(SyscallError::ESRCH);
        }
        sched_check_set_permission(
            caller_euid,
            privileged,
            &t,
            base_policy,
            u_prio,
            t.nice,
            reset_on_fork,
            false,
        )?;
        let old_policy = t.sched_policy;
        let was_rt = crate::sched_policy::is_rt_class_policy(old_policy);
        let changed = old_policy != base_policy
            || t.sched_rt_priority != u_prio
            || t.sched_reset_on_fork != reset_on_fork;
        let policy_or_prio_changed = old_policy != base_policy || t.sched_rt_priority != u_prio;
        let mut settle_rt_ns = 0u64;
        if policy_or_prio_changed {
            let now_mono_ns = crate::time::monotonic_ns();
            let now_budget_ns = crate::time::get_ticks().saturating_mul(1_000_000);
            settle_rt_ns = crate::sched_policy::rt_clock_now_ns(now_mono_ns, now_budget_ns);
            let _ = crate::process::settle_exec_for_sched_param_locked_at(
                &mut t,
                now_mono_ns,
                now_budget_ns,
            );
        }
        t.sched_policy = base_policy;
        t.sched_rt_priority = u_prio;
        t.sched_reset_on_fork = reset_on_fork;
        t.sched_runtime = 0;
        t.sched_deadline = 0;
        t.sched_period = 0;
        t.dl.release_bandwidth();
        let eff = sched_compute_effective_priority(base_policy, u_prio, t.nice);
        t.priority = eff;
        t.base_dynamic_priority = eff;
        t.recompute_effective_priority();
        if base_policy == SCHED_RR && old_policy != SCHED_RR {
            t.init_rr_quantum();
        } else {
            t.reset_time_slice();
        }
        if policy_or_prio_changed {
            t.refresh_eevdf_weight();
            let old_base_class = crate::sched_policy::classify_task(old_policy, false);
            let new_base_class = crate::sched_policy::classify_task(base_policy, false);
            let is_active_on_cpu =
                t.eevdf.is_exec_active() && t.on_cpu.load(core::sync::atomic::Ordering::Acquire);
            if crate::sched_policy::is_rt_class_policy(base_policy) {
                t.eevdf.rt_enqueue_seq = 0;
                {
                    let ext = t.exec_ext_mut();
                    ext.unplaced_fair_exec_ns = 0;
                    ext.unplaced_fair_vruntime_ns = 0;
                }
                crate::sched_policy::clear_pi_fallback_exec_state(&mut t);
            } else if was_rt || old_base_class != new_base_class {
                if was_rt {
                    t.eevdf.vlag = 0;
                }
                let preserve_pi_fallback = is_active_on_cpu
                    && !was_rt
                    && matches!(
                        old_base_class,
                        crate::sched_policy::SchedClass::Fair
                            | crate::sched_policy::SchedClass::Idle
                    )
                    && matches!(
                        new_base_class,
                        crate::sched_policy::SchedClass::Fair
                            | crate::sched_policy::SchedClass::Idle
                    );
                {
                    let ext = t.exec_ext_mut();
                    ext.unplaced_fair_exec_ns = 0;
                    ext.unplaced_fair_vruntime_ns = 0;
                }
                if !preserve_pi_fallback {
                    crate::sched_policy::clear_pi_fallback_exec_state(&mut t);
                }
                t.eevdf.needs_vruntime_place = true;
            } else if !t.eevdf.needs_vruntime_place {
                // Class-preserving Fair-to-Fair transition (SCHED_OTHER <-> SCHED_BATCH):
                // preserve accumulated `vruntime` and residual slice, matching `sched_setattr`.
                t.eevdf.slice_remaining_ns = t.eevdf.slice_remaining_ns.min(t.eevdf.slice_ns);
                t.eevdf.recompute_vdeadline_for_remaining();
                t.time_slice = (t.eevdf.slice_remaining_ns / 1_000_000).max(1) as u32;
            }
            // Rebuild PI-fallback throttle snapshot if this active task retains
            // an RT PI donation across a base-class transition (A6-MAJOR-05 /
            // B6-M01 / A8-MAJOR-04).
            if is_active_on_cpu {
                let owner_cpu = if crate::process::current_pid() == Some(t.pid) {
                    cpu_local::current_cpu_id()
                } else {
                    (t.last_cpu as usize).min(cpu_local::MAX_CPUS - 1)
                };
                crate::sched_policy::refresh_pi_fallback_exec_state(
                    &mut t,
                    owner_cpu,
                    settle_rt_ns,
                );
            }
        }
        if changed {
            t.bump_task_slow_event_seq();
        }
        changed
    };
    if changed {
        if crate::process::current_pid() == Some(target_pid)
            && crate::sched_policy::is_rt_class_policy(base_policy)
        {
            crate::scheduler_hook::mark_mandatory_desched_retry();
        }
        crate::scheduler_hook::notify_sched_param_changed(target_pid);
    }
    Ok(0)
}

/// Compute the Linux 6.12-equivalent `sched_rr_get_interval(2)` timespec
/// `(tv_sec, tv_nsec)` for a Fair-class task given its effective EEVDF slice
/// (`fair_slice_ns`) and a coherent snapshot of its target runqueue's runnable
/// fair load (`rq_fair_load`).
///
/// Mirrors Linux `get_rr_interval_fair()` + `sched_rr_get_interval()`:
/// returns `(0, 0)` when the target runqueue has zero fair load, and otherwise
/// quantizes `fair_slice_ns` through scheduler jiffies (`HZ = 1000` => 1 ms
/// jiffies via `NS_TO_JIFFIES` truncating division) before converting to
/// `(tv_sec, tv_nsec)`.
#[inline]
pub(crate) const fn fair_rr_interval_timespec(fair_slice_ns: u64, rq_fair_load: u64) -> (i64, i64) {
    if rq_fair_load == 0 {
        return (0, 0);
    }
    const JIFFY_NS: u64 = 1_000_000; // HZ = 1000
    let jiffies = fair_slice_ns / JIFFY_NS;
    let ns_quantized = jiffies.saturating_mul(JIFFY_NS);
    (
        (ns_quantized / 1_000_000_000) as i64,
        (ns_quantized % 1_000_000_000) as i64,
    )
}

/// `sched_rr_get_interval(pid, tp)` (Linux x86_64 syscall 148).
pub(super) fn sys_sched_rr_get_interval(pid: i32, tp: *mut u8) -> SyscallResult {
    if pid < 0 {
        return Err(SyscallError::EINVAL);
    }
    if tp.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let (target_pid, target_arc) = sched_resolve_target(pid)?;
    let (policy, fair_slice_ns, target_cpu, self_fair_load, self_on_cpu) = {
        let t = target_arc.lock();
        let slice = if t.eevdf.slice_ns > 0 {
            t.eevdf.slice_ns
        } else {
            crate::sched_policy::uclamp_adjusted_slice_ns(
                crate::sched_policy::DEFAULT_SLICE_NS,
                t.sched_util_min,
                t.sched_util_max,
            )
        };
        let now_tick = crate::time::get_ticks();
        let rt_now_ns = crate::sched_policy::rt_clock_now_ns(
            crate::time::monotonic_ns(),
            now_tick.saturating_mul(1_000_000),
        );
        let target_cpu = t.last_cpu as usize;
        let on_cpu = t.on_cpu.load(core::sync::atomic::Ordering::Acquire);
        // Linux 6.12 includes `SCHED_IDLE` in `fair_sched_class` (weight = 3)
        // and active PI-boosted Fair/Idle tasks running in Fair fallback during
        // RT throttling; exclude parked/sleeping/stopped/blocked tasks even
        // while `on_cpu` remains set across an in-place `hlt` wait (A5-MINOR-04).
        let self_load =
            if t.is_runnable_fair_load_contributor_on_cpu(target_cpu, now_tick, rt_now_ns) {
                t.eevdf.weight.max(1)
            } else {
                0
            };
        (t.sched_policy, slice, target_cpu, self_load, on_cpu)
    };
    let (tv_sec, tv_nsec): (i64, i64) = match policy {
        SCHED_FIFO | SCHED_DEADLINE => (0, 0),
        SCHED_RR => (0, SCHED_RR_DEFAULT_QUANTUM_NS),
        _ => {
            // Use a coherent runqueue result directly for off-CPU queued tasks
            // so stale `last_cpu` PI-fallback classification can never override
            // a migrated target's coherent new-queue load (A6-MINOR-05).
            let rq_fair_load =
                match crate::scheduler_hook::query_task_rq_fair_load(target_pid, target_cpu) {
                    Some(rq_load) => {
                        if self_on_cpu {
                            rq_load.max(self_fair_load)
                        } else {
                            rq_load
                        }
                    }
                    None => self_fair_load,
                };
            fair_rr_interval_timespec(fair_slice_ns, rq_fair_load)
        }
    };
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&tv_sec.to_ne_bytes());
    out[8..16].copy_from_slice(&tv_nsec.to_ne_bytes());
    crate::usercopy::copy_to_user_safe(tp, &out).map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

/// Apply post-parameter-mutation queue-order and EEVDF state transitions for
/// `sched_setattr(2)` on `t` under its held PCB lock.
///
/// Crucially distinguishes `rt_order_changed` (policy or RT priority changed)
/// from clamp-only updates so equal-priority `SCHED_FIFO` / `SCHED_RR` tasks
/// preserve their `rt_enqueue_seq` queue order on utilization-clamp-only updates
/// (A-MAJOR-06 / B2-08) while Fair tasks recompute residual `vdeadline`.
#[inline]
fn apply_sched_setattr_queue_transition(
    t: &mut crate::process::Process,
    old_policy: u32,
    new_policy: u32,
    rt_order_changed: bool,
    was_rt: bool,
    rt_now_ns: u64,
) {
    let old_base_class = crate::sched_policy::classify_task(old_policy, false);
    let new_base_class = crate::sched_policy::classify_task(new_policy, false);
    let is_active_on_cpu =
        t.eevdf.is_exec_active() && t.on_cpu.load(core::sync::atomic::Ordering::Acquire);
    if crate::sched_policy::is_rt_class_policy(new_policy) {
        if rt_order_changed {
            t.eevdf.rt_enqueue_seq = 0;
        }
        {
            let ext = t.exec_ext_mut();
            ext.unplaced_fair_exec_ns = 0;
            ext.unplaced_fair_vruntime_ns = 0;
        }
        crate::sched_policy::clear_pi_fallback_exec_state(t);
    } else if new_policy == SCHED_DEADLINE {
        {
            let ext = t.exec_ext_mut();
            ext.unplaced_fair_exec_ns = 0;
            ext.unplaced_fair_vruntime_ns = 0;
        }
        crate::sched_policy::clear_pi_fallback_exec_state(t);
    } else if was_rt || old_base_class != new_base_class {
        if was_rt {
            t.eevdf.vlag = 0;
        }
        let preserve_pi_fallback = is_active_on_cpu
            && !was_rt
            && matches!(
                old_base_class,
                crate::sched_policy::SchedClass::Fair | crate::sched_policy::SchedClass::Idle
            )
            && matches!(
                new_base_class,
                crate::sched_policy::SchedClass::Fair | crate::sched_policy::SchedClass::Idle
            );
        {
            let ext = t.exec_ext_mut();
            ext.unplaced_fair_exec_ns = 0;
            ext.unplaced_fair_vruntime_ns = 0;
        }
        if !preserve_pi_fallback {
            crate::sched_policy::clear_pi_fallback_exec_state(t);
        }
        t.eevdf.needs_vruntime_place = true;
    } else if !t.eevdf.needs_vruntime_place {
        // Class-preserving Fair-to-Fair transition (nice/uclamp or
        // SCHED_OTHER <-> SCHED_BATCH): preserve accumulated `vruntime` and
        // residual slice, recomputing `vdeadline` from the actual residual
        // duration without a 1 ms floor.
        t.eevdf.slice_remaining_ns = t.eevdf.slice_remaining_ns.min(t.eevdf.slice_ns);
        t.eevdf.recompute_vdeadline_for_remaining();
        t.time_slice = (t.eevdf.slice_remaining_ns / 1_000_000).max(1) as u32;
    }
    // Rebuild PI-fallback throttle snapshot using the SAME settlement timestamp
    // (`rt_now_ns`) so a replenishment boundary between settlement and queue
    // transition can never erase an outstanding pre-replenishment Fair prefix
    // (A6-MAJOR-05 / B6-M01 / A7-MAJOR-04 / B7-M01 / C7-M4 / A8-MAJOR-04).
    if is_active_on_cpu {
        let owner_cpu = if crate::process::current_pid() == Some(t.pid) {
            cpu_local::current_cpu_id()
        } else {
            (t.last_cpu as usize).min(cpu_local::MAX_CPUS - 1)
        };
        crate::sched_policy::refresh_pi_fallback_exec_state(t, owner_cpu, rt_now_ns);
    }
}

/// Fast-leaf `sched_getscheduler(0)` (145) using `with_current_process_locked_on_cpu`.
#[inline(never)]
pub(super) fn sys_sched_getscheduler_self_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
) -> Option<SyscallResult> {
    let val = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        let mut p = proc.sched_policy;
        if proc.sched_reset_on_fork {
            p |= SCHED_RESET_ON_FORK;
        }
        p as usize
    })?;
    Some(Ok(val))
}

/// Fast-leaf `sched_getparam(0, param)` (143) using `with_current_process_locked_on_cpu`.
#[inline(never)]
pub(super) fn sys_sched_getparam_self_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    param: *mut i32,
) -> Option<SyscallResult> {
    if param.is_null() {
        return Some(Err(SyscallError::EINVAL));
    }
    let prio = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        proc.sched_rt_priority as i32
    })?;
    Some(
        crate::usercopy::copy_to_user_safe(param as *mut u8, &prio.to_ne_bytes())
            .map(|()| 0)
            .map_err(|_| SyscallError::EFAULT),
    )
}

/// Both setattr paths hold the PCB through policy publication. Serialize
/// validation and reservation with cpuset changes so neither can miss the
/// other. Use the very same online snapshot for the capacity calculation.
fn admit_deadline_locked(
    task: &mut crate::process::Process,
    runtime: u64,
    period: u64,
) -> Result<(), SyscallError> {
    let _config = crate::cgroup::lock_cpuset_config();
    let online = crate::process::sched_online_cpu_mask();
    if !crate::sched_policy::dl_covers_root_domain(task, task.allowed_cpus, online) {
        return Err(SyscallError::EPERM);
    }
    let new_bw = crate::sched_policy::dl_task_bw_units(runtime, period);
    let old_bw = task.dl.reserved_bw_units;
    if new_bw != old_bw {
        crate::sched_policy::dl_admission_update(old_bw, new_bw, online.count_ones() as usize)
            .map_err(|()| SyscallError::EBUSY)?;
        task.dl.reserved_bw_units = new_bw;
    }
    Ok(())
}

/// Fast-leaf `sched_setattr(0, attr, 0)` (314) for self-target without `PROCESS_TABLE` lookup.
#[inline(never)]
pub(super) fn sys_sched_setattr_self_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    attr_ptr: *mut u8,
    flags: u32,
) -> Option<SyscallResult> {
    if flags != 0 || attr_ptr.is_null() {
        return Some(Err(SyscallError::EINVAL));
    }
    let mut buf = [0u8; SCHED_ATTR_SIZE_VER1];
    // Read minimum v0 struct (48B) in one shot; fall back if larger than v1 or invalid.
    if crate::usercopy::copy_from_user_safe_on_cpu(
        cpu,
        pid,
        &mut buf[..SCHED_ATTR_SIZE_VER0],
        attr_ptr as *const u8,
    )
    .is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    let mut user_size = u32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if user_size == 0 {
        user_size = SCHED_ATTR_SIZE_VER0;
    }
    if user_size < SCHED_ATTR_SIZE_VER0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if user_size > SCHED_ATTR_SIZE_VER1 {
        return None;
    }
    if user_size > SCHED_ATTR_SIZE_VER0 {
        let ptr = (attr_ptr as usize).checked_add(SCHED_ATTR_SIZE_VER0)? as *const u8;
        if crate::usercopy::copy_from_user_safe_on_cpu(
            cpu,
            pid,
            &mut buf[SCHED_ATTR_SIZE_VER0..user_size],
            ptr,
        )
        .is_err()
        {
            return Some(Err(SyscallError::EFAULT));
        }
    }

    let rd_u32 = |o: usize| u32::from_ne_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
    let rd_i32 = |o: usize| i32::from_ne_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
    let rd_u64 = |o: usize| {
        u64::from_ne_bytes([
            buf[o],
            buf[o + 1],
            buf[o + 2],
            buf[o + 3],
            buf[o + 4],
            buf[o + 5],
            buf[o + 6],
            buf[o + 7],
        ])
    };
    let req_policy_raw = rd_u32(4);
    let sched_flags = rd_u64(8);
    let req_nice = rd_i32(16);
    let req_priority = rd_u32(20);
    let req_runtime = rd_u64(24);
    let req_deadline = rd_u64(32);
    let req_period = rd_u64(40);
    let req_util_min = rd_u32(48);
    let req_util_max = rd_u32(52);

    if (sched_flags & !SCHED_FLAG_ALL_SUPPORTED) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let keep_policy = (sched_flags & SCHED_FLAG_KEEP_POLICY) != 0;
    let keep_params = (sched_flags & SCHED_FLAG_KEEP_PARAMS) != 0;
    if !keep_policy && (req_policy_raw & SCHED_RESET_ON_FORK) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let reset_on_fork = (sched_flags & SCHED_FLAG_RESET_ON_FORK) != 0;
    let uclamp_min_flag = (sched_flags & SCHED_FLAG_UTIL_CLAMP_MIN) != 0;
    let uclamp_max_flag = (sched_flags & SCHED_FLAG_UTIL_CLAMP_MAX) != 0;
    if (uclamp_min_flag || uclamp_max_flag) && user_size < SCHED_ATTR_SIZE_VER1 {
        return Some(Err(SyscallError::EINVAL));
    }
    if (uclamp_min_flag && req_util_min > SCHED_UTIL_CLAMP_MAX)
        || (uclamp_max_flag && req_util_max > SCHED_UTIL_CLAMP_MAX)
    {
        return Some(Err(SyscallError::EINVAL));
    }

    let nice_changed = crate::process::with_current_process_locked_on_cpu(
        cpu,
        pid,
        |t| -> Result<(bool, bool, bool), SyscallError> {
            if matches!(
                t.state,
                crate::process::ProcessState::Provisioning
                    | crate::process::ProcessState::Zombie
                    | crate::process::ProcessState::Terminated
            ) {
                return Err(SyscallError::ESRCH);
            }
            let old_nice = t.nice;
            let new_policy = if keep_policy {
                t.sched_policy
            } else {
                req_policy_raw
            };
            if !sched_policy_is_valid_attr(new_policy) {
                return Err(SyscallError::EINVAL);
            }
            let (new_rt_prio, new_nice, new_runtime, new_deadline, new_period) = if keep_params {
                let (min_p, max_p) =
                    sched_priority_range(new_policy).ok_or(SyscallError::EINVAL)?;
                if t.sched_rt_priority < min_p || t.sched_rt_priority > max_p {
                    return Err(SyscallError::EINVAL);
                }
                if new_policy == SCHED_DEADLINE {
                    if t.sched_runtime < SCHED_DL_MIN_RUNTIME_NS
                        || t.sched_deadline < 1024
                        || t.sched_runtime > t.sched_deadline
                        || t.sched_deadline > t.sched_period
                        || t.sched_period > SCHED_DL_MAX_NS
                    {
                        return Err(SyscallError::EINVAL);
                    }
                    (
                        t.sched_rt_priority,
                        t.nice,
                        t.sched_runtime,
                        t.sched_deadline,
                        t.sched_period,
                    )
                } else {
                    (t.sched_rt_priority, t.nice, 0, 0, 0)
                }
            } else {
                let (min_p, max_p) =
                    sched_priority_range(new_policy).ok_or(SyscallError::EINVAL)?;
                if req_priority < min_p || req_priority > max_p {
                    return Err(SyscallError::EINVAL);
                }
                if matches!(new_policy, SCHED_OTHER | SCHED_BATCH)
                    && !(-20..=19).contains(&req_nice)
                {
                    return Err(SyscallError::EINVAL);
                }
                if new_policy == SCHED_DEADLINE {
                    let period = if req_period == 0 {
                        req_deadline
                    } else {
                        req_period
                    };
                    if req_runtime < SCHED_DL_MIN_RUNTIME_NS
                        || req_deadline < 1024
                        || req_runtime > req_deadline
                        || req_deadline > period
                        || period > SCHED_DL_MAX_NS
                    {
                        return Err(SyscallError::EINVAL);
                    }
                    (0, t.nice, req_runtime, req_deadline, period)
                } else {
                    let nice_val = if matches!(new_policy, SCHED_OTHER | SCHED_BATCH) {
                        req_nice
                    } else {
                        t.nice
                    };
                    (req_priority, nice_val, 0, 0, 0)
                }
            };
            let new_util_min = if uclamp_min_flag {
                req_util_min
            } else {
                t.sched_util_min
            };
            let new_util_max = if uclamp_max_flag {
                req_util_max
            } else {
                t.sched_util_max
            };
            if new_util_min > new_util_max {
                return Err(SyscallError::EINVAL);
            }
            // Derive caller identity and privilege strictly AFTER `copy_from_user`
            // directly from `t` under the PCB lock (prevents userns EUID mismatch,
            // CapRights::ADMIN omission, and sibling-thread privilege TOCTOU).
            let (caller_host_euid, privileged) = {
                let creds = t.shared_credentials();
                let c = creds.try_read().ok_or(SyscallError::EAGAIN)?;
                let host_euid = t.user_ns.map_uid_from_ns(c.euid);
                let is_root_ns = t.user_ns.is_root();
                // P-6: Require root-ns CAP_SYS_NICE or root-ns CapRights::ADMIN (never bare euid == 0).
                let priv_ok = is_root_ns
                    && ((c.cap_effective & POSIX_CAP_SYS_NICE_BIT) != 0
                        || t.has_cap_rights(cap::CapRights::ADMIN));
                (host_euid.unwrap_or(u32::MAX), priv_ok)
            };
            sched_check_set_permission(
                caller_host_euid,
                privileged,
                t,
                new_policy,
                new_rt_prio,
                new_nice,
                reset_on_fork,
                uclamp_min_flag || uclamp_max_flag,
            )?;
            let was_dl = t.sched_policy == SCHED_DEADLINE;
            let was_rt = crate::sched_policy::is_rt_class_policy(t.sched_policy);
            let dl_params_changed = t.sched_policy != new_policy
                || t.sched_runtime != new_runtime
                || t.sched_deadline != new_deadline
                || t.sched_period != new_period;
            let rt_order_changed =
                t.sched_policy != new_policy || t.sched_rt_priority != new_rt_prio;
            let uclamp_changed =
                t.sched_util_min != new_util_min || t.sched_util_max != new_util_max;
            let policy_or_prio_changed =
                rt_order_changed || old_nice != new_nice || dl_params_changed || uclamp_changed;
            let old_policy = t.sched_policy;
            let old_deadline = t.sched_deadline;
            // Capture ONE coherent timestamp pair for settlement, CBS rebase,
            // and PI-fallback reconstruction (A7-MAJOR-04 / B7-M01 / C7-M4).
            let now_mono_ns = crate::time::monotonic_ns();
            let now_budget_ns = crate::time::get_ticks().saturating_mul(1_000_000);
            let rt_now_ns = crate::sched_policy::rt_clock_now_ns(now_mono_ns, now_budget_ns);
            if new_policy == SCHED_DEADLINE {
                admit_deadline_locked(t, new_runtime, new_period)?;
                if policy_or_prio_changed {
                    let _ = crate::process::settle_exec_for_sched_param_locked_at(
                        t,
                        now_mono_ns,
                        now_budget_ns,
                    );
                }
                if !was_dl {
                    t.dl.init_cbs(now_budget_ns, new_runtime, new_deadline);
                } else if dl_params_changed {
                    // Already SCHED_DEADLINE: rebase `abs_deadline_ns` against
                    // the existing period anchor and clamp remaining runtime
                    // without unthrottling or refilling early (A7-MAJOR-05).
                    t.dl.update_cbs_params(now_budget_ns, old_deadline, new_runtime, new_deadline);
                }
            } else {
                if policy_or_prio_changed {
                    let _ = crate::process::settle_exec_for_sched_param_locked_at(
                        t,
                        now_mono_ns,
                        now_budget_ns,
                    );
                }
                t.dl.release_bandwidth();
            }
            t.sched_policy = new_policy;
            t.sched_rt_priority = new_rt_prio;
            t.sched_reset_on_fork = reset_on_fork;
            t.nice = new_nice;
            t.sched_runtime = new_runtime;
            t.sched_deadline = new_deadline;
            t.sched_period = new_period;
            t.sched_util_min = new_util_min;
            t.sched_util_max = new_util_max;
            let eff = sched_compute_effective_priority(new_policy, new_rt_prio, new_nice);
            t.priority = eff;
            t.base_dynamic_priority = eff;
            t.recompute_effective_priority();
            if new_policy == SCHED_RR && old_policy != SCHED_RR {
                t.init_rr_quantum();
            } else {
                t.reset_time_slice();
            }
            if policy_or_prio_changed || old_nice != new_nice {
                t.refresh_eevdf_weight();
            }
            if policy_or_prio_changed {
                apply_sched_setattr_queue_transition(
                    t,
                    old_policy,
                    new_policy,
                    rt_order_changed,
                    was_rt,
                    rt_now_ns,
                );
            }
            Ok((
                old_nice != new_nice,
                policy_or_prio_changed,
                crate::sched_policy::is_rt_class_policy(new_policy) || new_policy == SCHED_DEADLINE,
            ))
        },
    )?;
    match nice_changed {
        Ok((nice_delta, sched_delta, entered_rt_or_dl)) => {
            if nice_delta || sched_delta {
                crate::process::bump_current_task_slow_event_seq();
            }
            if sched_delta {
                if entered_rt_or_dl {
                    crate::scheduler_hook::mark_mandatory_desched_retry();
                }
                crate::scheduler_hook::notify_sched_param_changed(pid);
            }
            Some(Ok(0))
        }
        Err(e) => Some(Err(e)),
    }
}

/// `sched_setattr(pid, attr, flags)` (Linux x86_64 syscall 314).
#[inline(never)]
pub(super) fn sys_sched_setattr(pid: i32, attr_ptr: *mut u8, flags: u32) -> SyscallResult {
    if pid < 0 || flags != 0 || attr_ptr.is_null() {
        return Err(SyscallError::EINVAL);
    }
    let mut size_raw = [0u8; 4];
    crate::usercopy::copy_from_user_safe(&mut size_raw, attr_ptr as *const u8)
        .map_err(|_| SyscallError::EFAULT)?;
    let mut user_size = u32::from_ne_bytes(size_raw) as usize;
    if user_size == 0 {
        user_size = SCHED_ATTR_SIZE_VER0;
    }
    if user_size < SCHED_ATTR_SIZE_VER0 {
        return Err(SyscallError::EINVAL);
    }
    if user_size > 4096 {
        let _ = crate::usercopy::copy_to_user_safe(
            attr_ptr,
            &(SCHED_ATTR_SIZE_VER1 as u32).to_ne_bytes(),
        );
        return Err(SyscallError::E2BIG);
    }

    let copy_len = user_size.min(SCHED_ATTR_SIZE_VER1);
    let mut buf = [0u8; SCHED_ATTR_SIZE_VER1];
    crate::usercopy::copy_from_user_safe(&mut buf[..copy_len], attr_ptr as *const u8)
        .map_err(|_| SyscallError::EFAULT)?;

    // Linux contract: any trailing bytes beyond kernel's struct size must be zero.
    if user_size > SCHED_ATTR_SIZE_VER1 {
        let mut off = SCHED_ATTR_SIZE_VER1;
        let mut tail = [0u8; 64];
        while off < user_size {
            let chunk = (user_size - off).min(tail.len());
            let ptr = (attr_ptr as usize)
                .checked_add(off)
                .ok_or(SyscallError::EFAULT)? as *const u8;
            crate::usercopy::copy_from_user_safe(&mut tail[..chunk], ptr)
                .map_err(|_| SyscallError::EFAULT)?;
            if tail[..chunk].iter().any(|&b| b != 0) {
                let _ = crate::usercopy::copy_to_user_safe(
                    attr_ptr,
                    &(SCHED_ATTR_SIZE_VER1 as u32).to_ne_bytes(),
                );
                return Err(SyscallError::E2BIG);
            }
            off += chunk;
        }
    }

    let rd_u32 = |o: usize| u32::from_ne_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
    let rd_i32 = |o: usize| i32::from_ne_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
    let rd_u64 = |o: usize| {
        u64::from_ne_bytes([
            buf[o],
            buf[o + 1],
            buf[o + 2],
            buf[o + 3],
            buf[o + 4],
            buf[o + 5],
            buf[o + 6],
            buf[o + 7],
        ])
    };

    let req_policy_raw = rd_u32(4);
    let sched_flags = rd_u64(8);
    let req_nice = rd_i32(16);
    let req_priority = rd_u32(20);
    let req_runtime = rd_u64(24);
    let req_deadline = rd_u64(32);
    let req_period = rd_u64(40);
    let req_util_min = rd_u32(48);
    let req_util_max = rd_u32(52);

    if (sched_flags & !SCHED_FLAG_ALL_SUPPORTED) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let keep_policy = (sched_flags & SCHED_FLAG_KEEP_POLICY) != 0;
    let keep_params = (sched_flags & SCHED_FLAG_KEEP_PARAMS) != 0;
    // Linux sched_setattr rejects SCHED_RESET_ON_FORK OR'd into attr.sched_policy
    // (must use SCHED_FLAG_RESET_ON_FORK in attr.sched_flags).
    if !keep_policy && (req_policy_raw & SCHED_RESET_ON_FORK) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let reset_on_fork = (sched_flags & SCHED_FLAG_RESET_ON_FORK) != 0;
    let uclamp_min_flag = (sched_flags & SCHED_FLAG_UTIL_CLAMP_MIN) != 0;
    let uclamp_max_flag = (sched_flags & SCHED_FLAG_UTIL_CLAMP_MAX) != 0;

    if (uclamp_min_flag || uclamp_max_flag) && user_size < SCHED_ATTR_SIZE_VER1 {
        return Err(SyscallError::EINVAL);
    }
    if uclamp_min_flag && req_util_min > SCHED_UTIL_CLAMP_MAX {
        return Err(SyscallError::EINVAL);
    }
    if uclamp_max_flag && req_util_max > SCHED_UTIL_CLAMP_MAX {
        return Err(SyscallError::EINVAL);
    }

    let (caller_euid, privileged) = sched_caller_privilege()?;
    let (target_pid, target_arc) = sched_resolve_target(pid)?;
    let nice_changed = {
        let mut t = target_arc.lock();
        if matches!(
            t.state,
            crate::process::ProcessState::Provisioning
                | crate::process::ProcessState::Zombie
                | crate::process::ProcessState::Terminated
        ) {
            return Err(SyscallError::ESRCH);
        }
        let old_nice = t.nice;
        let new_policy = if keep_policy {
            t.sched_policy
        } else {
            req_policy_raw
        };
        if !sched_policy_is_valid_attr(new_policy) {
            return Err(SyscallError::EINVAL);
        }

        let (new_rt_prio, new_nice, new_runtime, new_deadline, new_period) = if keep_params {
            let (min_p, max_p) = sched_priority_range(new_policy).ok_or(SyscallError::EINVAL)?;
            if t.sched_rt_priority < min_p || t.sched_rt_priority > max_p {
                return Err(SyscallError::EINVAL);
            }
            if new_policy == SCHED_DEADLINE {
                if t.sched_runtime < SCHED_DL_MIN_RUNTIME_NS
                    || t.sched_deadline < 1024
                    || t.sched_runtime > t.sched_deadline
                    || t.sched_deadline > t.sched_period
                    || t.sched_period > SCHED_DL_MAX_NS
                {
                    return Err(SyscallError::EINVAL);
                }
                (
                    t.sched_rt_priority,
                    t.nice,
                    t.sched_runtime,
                    t.sched_deadline,
                    t.sched_period,
                )
            } else {
                (t.sched_rt_priority, t.nice, 0, 0, 0)
            }
        } else {
            let (min_p, max_p) = sched_priority_range(new_policy).ok_or(SyscallError::EINVAL)?;
            if req_priority < min_p || req_priority > max_p {
                return Err(SyscallError::EINVAL);
            }
            if matches!(new_policy, SCHED_OTHER | SCHED_BATCH) && !(-20..=19).contains(&req_nice) {
                return Err(SyscallError::EINVAL);
            }
            if new_policy == SCHED_DEADLINE {
                let period = if req_period == 0 {
                    req_deadline
                } else {
                    req_period
                };
                if req_runtime < SCHED_DL_MIN_RUNTIME_NS
                    || req_deadline < 1024
                    || req_runtime > req_deadline
                    || req_deadline > period
                    || period > SCHED_DL_MAX_NS
                {
                    return Err(SyscallError::EINVAL);
                }
                (0, t.nice, req_runtime, req_deadline, period)
            } else {
                let nice_val = if matches!(new_policy, SCHED_OTHER | SCHED_BATCH) {
                    req_nice
                } else {
                    t.nice
                };
                (req_priority, nice_val, 0, 0, 0)
            }
        };

        let new_util_min = if uclamp_min_flag {
            req_util_min
        } else {
            t.sched_util_min
        };
        let new_util_max = if uclamp_max_flag {
            req_util_max
        } else {
            t.sched_util_max
        };
        if new_util_min > new_util_max {
            return Err(SyscallError::EINVAL);
        }

        sched_check_set_permission(
            caller_euid,
            privileged,
            &t,
            new_policy,
            new_rt_prio,
            new_nice,
            reset_on_fork,
            uclamp_min_flag || uclamp_max_flag,
        )?;

        let was_dl = t.sched_policy == SCHED_DEADLINE;
        let was_rt = crate::sched_policy::is_rt_class_policy(t.sched_policy);
        let dl_params_changed = t.sched_policy != new_policy
            || t.sched_runtime != new_runtime
            || t.sched_deadline != new_deadline
            || t.sched_period != new_period;
        let rt_order_changed = t.sched_policy != new_policy || t.sched_rt_priority != new_rt_prio;
        let uclamp_changed = t.sched_util_min != new_util_min || t.sched_util_max != new_util_max;
        let policy_or_prio_changed =
            rt_order_changed || old_nice != new_nice || dl_params_changed || uclamp_changed;
        let old_policy = t.sched_policy;
        let old_deadline = t.sched_deadline;
        // Capture ONE coherent timestamp pair for settlement, CBS rebase, and
        // PI-fallback reconstruction (A7-MAJOR-04 / B7-M01 / C7-M4).
        let now_mono_ns = crate::time::monotonic_ns();
        let now_budget_ns = crate::time::get_ticks().saturating_mul(1_000_000);
        let rt_now_ns = crate::sched_policy::rt_clock_now_ns(now_mono_ns, now_budget_ns);
        if new_policy == SCHED_DEADLINE {
            admit_deadline_locked(&mut t, new_runtime, new_period)?;
            if policy_or_prio_changed {
                let _ = crate::process::settle_exec_for_sched_param_locked_at(
                    &mut t,
                    now_mono_ns,
                    now_budget_ns,
                );
            }
            if !was_dl {
                t.dl.init_cbs(now_budget_ns, new_runtime, new_deadline);
            } else if dl_params_changed {
                // Already SCHED_DEADLINE: rebase `abs_deadline_ns` against the
                // existing period anchor and clamp remaining runtime without
                // unthrottling or refilling early (A7-MAJOR-05).
                t.dl.update_cbs_params(now_budget_ns, old_deadline, new_runtime, new_deadline);
            }
        } else {
            if policy_or_prio_changed {
                let _ = crate::process::settle_exec_for_sched_param_locked_at(
                    &mut t,
                    now_mono_ns,
                    now_budget_ns,
                );
            }
            t.dl.release_bandwidth();
        }
        t.sched_policy = new_policy;
        t.sched_rt_priority = new_rt_prio;
        t.sched_reset_on_fork = reset_on_fork;
        t.nice = new_nice;
        t.sched_runtime = new_runtime;
        t.sched_deadline = new_deadline;
        t.sched_period = new_period;
        t.sched_util_min = new_util_min;
        t.sched_util_max = new_util_max;
        let eff = sched_compute_effective_priority(new_policy, new_rt_prio, new_nice);
        t.priority = eff;
        t.base_dynamic_priority = eff;
        t.recompute_effective_priority();
        if new_policy == SCHED_RR && old_policy != SCHED_RR {
            t.init_rr_quantum();
        } else {
            t.reset_time_slice();
        }
        if policy_or_prio_changed || old_nice != new_nice {
            t.refresh_eevdf_weight();
        }
        if policy_or_prio_changed {
            apply_sched_setattr_queue_transition(
                &mut t,
                old_policy,
                new_policy,
                rt_order_changed,
                was_rt,
                rt_now_ns,
            );
        }
        let nice_changed = (
            old_nice != new_nice,
            policy_or_prio_changed,
            crate::sched_policy::is_rt_class_policy(new_policy) || new_policy == SCHED_DEADLINE,
        );
        if nice_changed.0 || nice_changed.1 {
            t.bump_task_slow_event_seq();
        }
        nice_changed
    };
    if nice_changed.1 {
        if crate::process::current_pid() == Some(target_pid) && nice_changed.2 {
            crate::scheduler_hook::mark_mandatory_desched_retry();
        }
        crate::scheduler_hook::notify_sched_param_changed(target_pid);
    }
    Ok(0)
}

/// Fast-leaf `sched_getattr(0, attr, size, 0)` (315) without `PROCESS_TABLE` lookup.
#[inline(never)]
pub(super) fn sys_sched_getattr_self_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    attr_ptr: *mut u8,
    size: u32,
    flags: u32,
) -> Option<SyscallResult> {
    let usize_len = size as usize;
    if flags != 0 || attr_ptr.is_null() || usize_len < SCHED_ATTR_SIZE_VER0 || usize_len > 4096 {
        return Some(Err(SyscallError::EINVAL));
    }
    if usize_len > SCHED_ATTR_SIZE_VER1 {
        return None;
    }
    let (policy, reset_on_fork, nice, rt_prio, runtime, deadline, period, util_min, util_max) =
        crate::process::with_current_process_locked_on_cpu(cpu, pid, |t| {
            (
                t.sched_policy,
                t.sched_reset_on_fork,
                t.nice,
                t.sched_rt_priority,
                t.sched_runtime,
                t.sched_deadline,
                t.sched_period,
                t.sched_util_min,
                t.sched_util_max,
            )
        })?;
    let mut out = [0u8; SCHED_ATTR_SIZE_VER1];
    let sched_flags: u64 = if reset_on_fork {
        SCHED_FLAG_RESET_ON_FORK
    } else {
        0
    };
    out[0..4].copy_from_slice(&(usize_len as u32).to_ne_bytes());
    out[4..8].copy_from_slice(&policy.to_ne_bytes());
    out[8..16].copy_from_slice(&sched_flags.to_ne_bytes());
    out[16..20].copy_from_slice(&nice.to_ne_bytes());
    out[20..24].copy_from_slice(&rt_prio.to_ne_bytes());
    out[24..32].copy_from_slice(&runtime.to_ne_bytes());
    out[32..40].copy_from_slice(&deadline.to_ne_bytes());
    out[40..48].copy_from_slice(&period.to_ne_bytes());
    out[48..52].copy_from_slice(&util_min.to_ne_bytes());
    out[52..56].copy_from_slice(&util_max.to_ne_bytes());
    match crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, attr_ptr, &out[..usize_len]) {
        Ok(()) => Some(Ok(0)),
        Err(_) => Some(Err(SyscallError::EFAULT)),
    }
}

/// `sched_getattr(pid, attr, size, flags)` (Linux x86_64 syscall 315).
#[inline(never)]
pub(super) fn sys_sched_getattr(
    pid: i32,
    attr_ptr: *mut u8,
    size: u32,
    flags: u32,
) -> SyscallResult {
    let usize_len = size as usize;
    if pid < 0
        || flags != 0
        || attr_ptr.is_null()
        || usize_len < SCHED_ATTR_SIZE_VER0
        || usize_len > 4096
    {
        return Err(SyscallError::EINVAL);
    }
    let (_gid, target_arc) = sched_resolve_target(pid)?;
    let (policy, reset_on_fork, nice, rt_prio, runtime, deadline, period, util_min, util_max) = {
        let t = target_arc.lock();
        (
            t.sched_policy,
            t.sched_reset_on_fork,
            t.nice,
            t.sched_rt_priority,
            t.sched_runtime,
            t.sched_deadline,
            t.sched_period,
            t.sched_util_min,
            t.sched_util_max,
        )
    };

    let written_size = usize_len.min(SCHED_ATTR_SIZE_VER1);
    let mut out = [0u8; SCHED_ATTR_SIZE_VER1];
    let sched_flags: u64 = if reset_on_fork {
        SCHED_FLAG_RESET_ON_FORK
    } else {
        0
    };
    out[0..4].copy_from_slice(&(written_size as u32).to_ne_bytes());
    out[4..8].copy_from_slice(&policy.to_ne_bytes());
    out[8..16].copy_from_slice(&sched_flags.to_ne_bytes());
    out[16..20].copy_from_slice(&nice.to_ne_bytes());
    out[20..24].copy_from_slice(&rt_prio.to_ne_bytes());
    out[24..32].copy_from_slice(&runtime.to_ne_bytes());
    out[32..40].copy_from_slice(&deadline.to_ne_bytes());
    out[40..48].copy_from_slice(&period.to_ne_bytes());
    out[48..52].copy_from_slice(&util_min.to_ne_bytes());
    out[52..56].copy_from_slice(&util_max.to_ne_bytes());

    crate::usercopy::copy_to_user_safe(attr_ptr, &out[..written_size])
        .map_err(|_| SyscallError::EFAULT)?;

    if usize_len > written_size {
        let zeros = [0u8; 64];
        let mut off = written_size;
        while off < usize_len {
            let chunk = (usize_len - off).min(zeros.len());
            let ptr = (attr_ptr as usize)
                .checked_add(off)
                .ok_or(SyscallError::EFAULT)? as *mut u8;
            crate::usercopy::copy_to_user_safe(ptr, &zeros[..chunk])
                .map_err(|_| SyscallError::EFAULT)?;
            off += chunk;
        }
    }
    Ok(0)
}

// ============================================================================
// Compliance Syscalls
// ============================================================================

/// Buffer for returning compliance status to userspace.
///
/// Must match the layout expected by userspace compliance tools.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ComplianceStatusBuf {
    /// Hardening profile: 0=Secure, 1=Balanced, 2=Performance
    pub profile: u8,
    /// Whether the profile is locked (cannot be changed until reboot)
    pub profile_locked: u8,
    /// FIPS state: 0=Disabled, 1=Enabled, 2=Failed
    pub fips_state: u8,
    /// Padding for alignment
    _padding: [u8; 5],
}

// Compile-time ABI size assertion (8 bytes, alignment 1, no implicit padding).
const _: [(); 8] = [(); core::mem::size_of::<ComplianceStatusBuf>()];

/// Copy ComplianceStatusBuf to userspace via a zeroed byte buffer.
/// All fields are u8 (alignment 1, no implicit gaps), but explicit _padding
/// is guaranteed zero by the zeroed buffer pattern for defense-in-depth.
#[inline]
pub(super) fn copy_compliance_status_to_user(
    user_dst: *mut ComplianceStatusBuf,
    status: &ComplianceStatusBuf,
) -> Result<(), SyscallError> {
    let mut buf = [0u8; mem::size_of::<ComplianceStatusBuf>()];
    buf[mem::offset_of!(ComplianceStatusBuf, profile)] = status.profile;
    buf[mem::offset_of!(ComplianceStatusBuf, profile_locked)] = status.profile_locked;
    buf[mem::offset_of!(ComplianceStatusBuf, fips_state)] = status.fips_state;
    // `_padding` intentionally left as zeroes in the buffer.
    copy_to_user(user_dst as *mut u8, &buf)
}

/// sys_compliance_status - Get current compliance status
///
/// # Arguments
/// * `buf` - Pointer to ComplianceStatusBuf in userspace
///
/// # Returns
/// * On success: 0
/// * On error: Negative errno (EFAULT if pointer invalid)
pub(super) fn sys_compliance_status(buf: *mut ComplianceStatusBuf) -> Result<usize, SyscallError> {
    // Validate user pointer
    if buf.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let buf_addr = buf as usize;
    if buf_addr < crate::usercopy::MMAP_MIN_ADDR || buf_addr >= USER_SPACE_TOP {
        return Err(SyscallError::EFAULT);
    }

    // Get compliance status from the compliance module
    let status = compliance::status();

    let result = ComplianceStatusBuf {
        profile: status.profile as u8,
        profile_locked: if status.profile_locked { 1 } else { 0 },
        fips_state: status.fips_state as u8,
        _padding: [0; 5],
    };

    // Copy via zeroed byte buffer so padding bytes are guaranteed zero.
    copy_compliance_status_to_user(buf, &result)?;

    Ok(0)
}

/// sys_fips_enable - Enable FIPS mode (sticky until reboot)
///
/// Requires initial-namespace CAP_SYS_ADMIN or ADMIN. Once enabled, FIPS mode cannot be
/// disabled until the next reboot.
///
/// # Returns
/// * On success: 0
/// * On error: Negative errno
///   - EPERM: Not privileged (requires CAP_SYS_ADMIN)
///   - EALREADY: FIPS mode already enabled
///   - EIO: FIPS self-test failed
pub(super) fn sys_fips_enable() -> Result<usize, SyscallError> {
    let grant =
        crate::process::current_host_authorization(crate::process::HostOperation::EnableFips)
            .map_err(crate::process::HostAuthError::to_syscall_error)?;
    match compliance::enable_fips_mode_for(grant.subject) {
        Ok(()) => Ok(0),
        Err(compliance::FipsError::AlreadyEnabled) => Err(SyscallError::EALREADY),
        Err(compliance::FipsError::EnableFailed) => Err(SyscallError::EIO),
        Err(compliance::FipsError::SelfTestFailed) => Err(SyscallError::EIO),
        Err(compliance::FipsError::Busy) => Err(SyscallError::EBUSY),
        Err(_) => Err(SyscallError::EPERM),
    }
}

/// sys_compliance_query_algo - Check if a cryptographic algorithm is permitted
///
/// # Arguments
/// * `algo_id` - Algorithm identifier (matches compliance::CryptoAlgorithm repr)
///
/// # Returns
/// * 1: Algorithm is permitted under current policy
/// * 0: Algorithm is not permitted (blocked by FIPS)
/// * Negative errno on error
pub(super) fn sys_compliance_query_algo(algo_id: u32) -> Result<usize, SyscallError> {
    // Convert algo_id to CryptoAlgorithm
    let algo = match algo_id {
        0 => compliance::CryptoAlgorithm::Sha256,
        1 => compliance::CryptoAlgorithm::Sha384,
        2 => compliance::CryptoAlgorithm::Sha512,
        3 => compliance::CryptoAlgorithm::Blake2b,
        4 => compliance::CryptoAlgorithm::HmacSha256,
        5 => compliance::CryptoAlgorithm::EcdsaP256,
        6 => compliance::CryptoAlgorithm::EcdsaP384,
        7 => compliance::CryptoAlgorithm::Ed25519,
        8 => compliance::CryptoAlgorithm::Aes128Gcm,
        9 => compliance::CryptoAlgorithm::Aes256Gcm,
        10 => compliance::CryptoAlgorithm::ChaCha20,
        11 => compliance::CryptoAlgorithm::ChaCha20Poly1305,
        _ => return Err(SyscallError::EINVAL),
    };

    if compliance::is_algorithm_permitted(algo) {
        Ok(1)
    } else {
        Ok(0)
    }
}

// ============================================================================
// Audit Export — G.fin.2 (cursor-based, non-draining)
// ============================================================================

/// Token-bucket rate limiter for `sys_audit_export`.
///
/// Prevents audit export from becoming a DoS vector: each exported event
/// consumes one token. Tokens refill at a fixed rate per timer tick.
///
/// - Capacity (burst): 1000 records
/// - Refill: 10 records per tick
pub(super) struct AuditExportTokenBucket {
    tokens: u64,
    last_tick: u64,
}

impl AuditExportTokenBucket {
    const CAPACITY: u64 = 1000;
    const REFILL_PER_TICK: u64 = 10;

    const fn new() -> Self {
        Self {
            tokens: Self::CAPACITY,
            last_tick: 0,
        }
    }

    fn refill(&mut self, now_tick: u64) {
        if self.last_tick == 0 {
            self.last_tick = now_tick;
            return;
        }
        // Monotonic time expected; if time goes backwards, skip refill (fail-closed).
        if now_tick <= self.last_tick {
            self.last_tick = now_tick;
            return;
        }
        let elapsed = now_tick - self.last_tick;
        let added = elapsed.saturating_mul(Self::REFILL_PER_TICK);
        self.tokens = core::cmp::min(Self::CAPACITY, self.tokens.saturating_add(added));
        self.last_tick = now_tick;
    }

    fn take(&mut self, now_tick: u64, want: u64) -> u64 {
        self.refill(now_tick);
        let grant = core::cmp::min(self.tokens, want);
        self.tokens -= grant;
        grant
    }

    fn refund(&mut self, n: u64) {
        self.tokens = core::cmp::min(Self::CAPACITY, self.tokens.saturating_add(n));
    }
}

pub(super) static AUDIT_EXPORT_LIMITER: spin::Mutex<AuditExportTokenBucket> =
    spin::Mutex::new(AuditExportTokenBucket::new());

/// sys_audit_export — Export audit events to userspace buffer (cursor-based, non-draining)
///
/// Requires CAP_AUDIT_READ or AUDIT_READ in the initial user namespace.
///
/// # Arguments
/// * `buf`        — Pointer to destination buffer in userspace
/// * `buf_len`    — Size of the buffer in bytes
/// * `cursor`     — Starting event ID (inclusive); pass 0 to start from the oldest
/// * `max_events` — Maximum number of records to export
///
/// # ABI
///
/// The buffer is filled with:
/// - [`audit::AuditExportHeader`] (96 bytes): magic `"ZAUD"`, version 5, record_count, next cursor,
///   tail_hash, dropped_since_cursor, ring_usage, backpressure_high_water_bps, batch_first_prev_hash
/// - [`audit::AuditExportRecord`] array (136 bytes each): fixed-size per-event records (includes `user_ns_id`)
///
/// The header's `cursor` field is the next cursor to use (`last_id + 1`).
///
/// # Returns
/// * On success: number of events exported (≥ 0)
/// * On error: Negative errno
///   - EPERM: Not privileged
///   - EFAULT: Invalid pointer
///   - ENOSPC: Buffer too small for header + ≥1 record
///   - EINVAL: `max_events == 0`
///   - EAGAIN: Rate limited or concurrent audit contention
///   - ENOMEM: Out of memory reserving capture storage
///   - ENOSYS: Audit subsystem not initialized
pub(super) fn sys_audit_export(
    buf: *mut u8,
    buf_len: usize,
    cursor: u64,
    max_events: usize,
) -> Result<usize, SyscallError> {
    use crate::usercopy::copy_to_user_safe;

    let grant =
        crate::process::current_host_authorization(crate::process::HostOperation::ReadAudit)
            .map_err(crate::process::HostAuthError::to_syscall_error)?;

    if buf.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if max_events == 0 {
        return Err(SyscallError::EINVAL);
    }

    let buf_addr = buf as usize;
    // Validate both buffer start AND end against user-space boundaries.
    // Without end-of-buffer check, a malicious caller could pass buf near USER_SPACE_TOP
    // with a large buf_len, causing wrapping_add to produce kernel-space addresses.
    if buf_addr < crate::usercopy::MMAP_MIN_ADDR || buf_addr >= USER_SPACE_TOP {
        return Err(SyscallError::EFAULT);
    }
    if buf_len > USER_SPACE_TOP - buf_addr {
        return Err(SyscallError::EFAULT);
    }

    const HEADER_SIZE: usize = audit::AuditExportHeader::SIZE;
    const RECORD_SIZE: usize = audit::AuditExportRecord::SIZE;

    // Require space for at least the header + one record.
    if buf_len < HEADER_SIZE + RECORD_SIZE {
        return Err(SyscallError::ENOSPC);
    }

    // How many records physically fit in the buffer?
    let max_fit = (buf_len - HEADER_SIZE) / RECORD_SIZE;
    let requested = core::cmp::min(max_events, core::cmp::min(max_fit, u16::MAX as usize));
    if requested == 0 {
        return Err(SyscallError::ENOSPC);
    }

    // Token-bucket rate limiting: reserve up to `requested` event exports.
    let now_tick = crate::time::get_ticks();
    let reserved = {
        let mut limiter = AUDIT_EXPORT_LIMITER.lock();
        limiter.take(now_tick, requested as u64)
    };
    if reserved == 0 {
        return Err(SyscallError::EAGAIN);
    }

    // Perform the non-draining export.
    let batch = match audit::export(cursor, reserved as usize) {
        Ok(b) => b,
        Err(audit::AuditError::Contended) => {
            AUDIT_EXPORT_LIMITER.lock().refund(reserved);
            return Err(SyscallError::EAGAIN);
        }
        Err(audit::AuditError::AccessDenied) => {
            AUDIT_EXPORT_LIMITER.lock().refund(reserved);
            return Err(SyscallError::EPERM);
        }
        Err(audit::AuditError::Uninitialized) => {
            AUDIT_EXPORT_LIMITER.lock().refund(reserved);
            return Err(SyscallError::ENOSYS);
        }
        Err(audit::AuditError::OutOfMemory | audit::AuditError::NoMemory) => {
            AUDIT_EXPORT_LIMITER.lock().refund(reserved);
            return Err(SyscallError::ENOMEM);
        }
        Err(_) => {
            AUDIT_EXPORT_LIMITER.lock().refund(reserved);
            return Err(SyscallError::EIO);
        }
    };

    let exported = batch.events.len();
    let record_count = core::cmp::min(exported, u16::MAX as usize) as u16;

    // Write header.
    let header = audit::AuditExportHeader::new(
        record_count,
        batch.next_cursor,
        batch.tail_hash,
        batch.ring_usage,
        batch.dropped_since_cursor,
        batch.batch_first_prev_hash,
    );
    let header_bytes = header.to_bytes();
    if copy_to_user_safe(buf, &header_bytes).is_err() {
        AUDIT_EXPORT_LIMITER.lock().refund(reserved);
        return Err(SyscallError::EFAULT);
    }

    // Use the same credential snapshot that admitted this export.
    let redact_syscall_args = !grant.unredacted_args;
    for (i, event) in batch.events.iter().enumerate() {
        let record = audit::AuditExportRecord::from_event(event, redact_syscall_args);
        let record_bytes = record.to_bytes();

        let offset = HEADER_SIZE + i * RECORD_SIZE;
        // Use checked_add for defense-in-depth. The upfront buf_len boundary
        // check guarantees this cannot overflow, but checked_add makes the intent explicit.
        let dst_addr = match (buf as usize).checked_add(offset) {
            Some(addr) => addr,
            None => {
                AUDIT_EXPORT_LIMITER.lock().refund(reserved);
                return Err(SyscallError::EFAULT);
            }
        };
        let dst = dst_addr as *mut u8;
        if copy_to_user_safe(dst, &record_bytes).is_err() {
            AUDIT_EXPORT_LIMITER.lock().refund(reserved);
            return Err(SyscallError::EFAULT);
        }
    }

    // Refund any unused tokens (reserved > exported if ring had fewer events).
    let unused = reserved.saturating_sub(exported as u64);
    if unused > 0 {
        AUDIT_EXPORT_LIMITER.lock().refund(unused);
    }

    Ok(exported)
}

// ============================================================================
// Live Patching syscalls (509-511)
// ============================================================================

/// sys_kpatch_load (509): Load a patch image from userspace.
///
/// Arguments:
/// - user_ptr: Pointer to patch image buffer in userspace
/// - len: Length of patch image in bytes
///
/// Returns:
/// - Positive patch_id on success (as usize)
/// - Negative errno on failure (EPERM, EFAULT, E2BIG, EINVAL, EACCES, etc.)
pub(super) fn sys_kpatch_load(user_ptr: usize, len: usize) -> Result<usize, SyscallError> {
    // Delegate to livepatch crate which handles privilege check via KernelOps
    let result = livepatch::sys_kpatch_load(user_ptr, len);
    if result < 0 {
        // Convert livepatch errno to SyscallError
        match result {
            -1 => Err(SyscallError::EPERM),
            -2 => Err(SyscallError::ENOENT),
            -7 => Err(SyscallError::E2BIG),
            -12 => Err(SyscallError::ENOMEM),
            -13 => Err(SyscallError::EACCES),
            -14 => Err(SyscallError::EFAULT),
            -16 => Err(SyscallError::EBUSY),
            -17 => Err(SyscallError::EEXIST),
            -22 => Err(SyscallError::EINVAL),
            -38 => Err(SyscallError::ENOSYS),
            _ => Err(SyscallError::EINVAL),
        }
    } else {
        Ok(result as usize)
    }
}

/// sys_kpatch_enable (510): Enable a previously loaded patch.
///
/// Arguments:
/// - patch_id: Patch identifier returned by sys_kpatch_load
///
/// Returns:
/// - 0 on success
/// - Negative errno on failure
pub(super) fn sys_kpatch_enable(patch_id: u64) -> Result<usize, SyscallError> {
    let result = livepatch::sys_kpatch_enable(patch_id);
    if result < 0 {
        match result {
            -1 => Err(SyscallError::EPERM),
            -2 => Err(SyscallError::ENOENT),
            -13 => Err(SyscallError::EACCES),
            -16 => Err(SyscallError::EBUSY),
            -22 => Err(SyscallError::EINVAL),
            -38 => Err(SyscallError::ENOSYS),
            _ => Err(SyscallError::EINVAL),
        }
    } else {
        Ok(0)
    }
}

/// sys_kpatch_disable (511): Disable (rollback) a previously enabled patch.
///
/// Arguments:
/// - patch_id: Patch identifier returned by sys_kpatch_load
///
/// Returns:
/// - 0 on success
/// - Negative errno on failure
pub(super) fn sys_kpatch_disable(patch_id: u64) -> Result<usize, SyscallError> {
    let result = livepatch::sys_kpatch_disable(patch_id);
    if result < 0 {
        match result {
            -1 => Err(SyscallError::EPERM),
            -2 => Err(SyscallError::ENOENT),
            -16 => Err(SyscallError::EBUSY),
            -22 => Err(SyscallError::EINVAL),
            -38 => Err(SyscallError::ENOSYS),
            _ => Err(SyscallError::EINVAL),
        }
    } else {
        Ok(0)
    }
}

/// sys_kpatch_unload — Unload a disabled livepatch module and free its memory.
///
/// This wrapper was missing from the syscall layer, leaving
/// syscall 512 dispatching to the default ENOSYS path.
///
/// # Arguments
/// * `patch_id` - The patch identifier returned by `sys_kpatch_load`.
///
/// # Errors
/// - `EPERM`   — caller lacks privileges
/// - `ENOENT`  — no patch with the given id
/// - `EBUSY`   — patch is still enabled
/// - `EINVAL`  — invalid patch_id or internal error
/// - `ENOSYS`  — livepatch subsystem not available
pub(super) fn sys_kpatch_unload(patch_id: u64) -> Result<usize, SyscallError> {
    let result = livepatch::sys_kpatch_unload(patch_id);
    if result < 0 {
        match result {
            -1 => Err(SyscallError::EPERM),
            -2 => Err(SyscallError::ENOENT),
            -16 => Err(SyscallError::EBUSY),
            -22 => Err(SyscallError::EINVAL),
            -38 => Err(SyscallError::ENOSYS),
            _ => Err(SyscallError::EINVAL),
        }
    } else {
        Ok(0)
    }
}

/// sys_kpatch_enable_all (514) — Enable all loaded patches in topological
/// dependency order.
///
/// Patches already in `Enabled` state are skipped. On failure, all patches
/// enabled by this batch are rolled back (disabled) in reverse order.
///
/// # Arguments
///
/// Takes no arguments (operates on all loaded patches).
///
/// # Errors
///
/// - `EPERM`   — caller lacks privileges
/// - `ENOENT`  — a dependency UID is not loaded, or a patch disappeared
/// - `EBUSY`   — a patch is in a transitional state
/// - `EINVAL`  — dependency cycle detected
/// - `ENOSYS`  — livepatch subsystem not available
pub(super) fn sys_kpatch_enable_all() -> Result<usize, SyscallError> {
    let result = livepatch::sys_kpatch_enable_all();
    if result < 0 {
        match result {
            -1 => Err(SyscallError::EPERM),
            -2 => Err(SyscallError::ENOENT),
            -12 => Err(SyscallError::ENOMEM),
            -13 => Err(SyscallError::EACCES),
            -16 => Err(SyscallError::EBUSY),
            -22 => Err(SyscallError::EINVAL),
            -38 => Err(SyscallError::ENOSYS),
            _ => Err(SyscallError::EINVAL),
        }
    } else {
        Ok(0)
    }
}

/// sys_kpatch_disable_all (515) — Disable all enabled patches in reverse
/// topological dependency order.
///
/// Patches not in `Enabled` state are skipped. On failure, all patches
/// disabled by this batch are re-enabled in reverse order.
///
/// # Arguments
///
/// Takes no arguments (operates on all enabled patches).
///
/// # Errors
///
/// - `EPERM`   — caller lacks privileges
/// - `ENOENT`  — a patch disappeared during iteration
/// - `EBUSY`   — a patch is in a transitional state
/// - `EINVAL`  — dependency cycle detected
/// - `ENOSYS`  — livepatch subsystem not available
pub(super) fn sys_kpatch_disable_all() -> Result<usize, SyscallError> {
    let result = livepatch::sys_kpatch_disable_all();
    if result < 0 {
        match result {
            -1 => Err(SyscallError::EPERM),
            -2 => Err(SyscallError::ENOENT),
            -12 => Err(SyscallError::ENOMEM),
            -16 => Err(SyscallError::EBUSY),
            -22 => Err(SyscallError::EINVAL),
            -38 => Err(SyscallError::ENOSYS),
            _ => Err(SyscallError::EINVAL),
        }
    } else {
        Ok(0)
    }
}

// ============================================================================
// KCOV (Kernel Code Coverage) Syscalls - Fuzzing Infrastructure
// ============================================================================

/// Return whether a caller may access the KCOV control and export surface.
///
/// KCOV exposes kernel control-flow observations and consumes a bounded kernel
/// allocation.  It is therefore a host-global debugging surface: namespace-root
/// credentials cannot authorize it.  The R187 authority-policy repair makes the
/// surface explicitly host-root-only until a reviewed, identity-bound grant
/// protocol exists.  Keeping the policy narrow is safer than treating an
/// unissuable capability bit as if it were a usable delegation mechanism.
#[cfg(feature = "kcov")]
#[inline]
pub(super) fn kcov_access_allowed(is_host_root: bool, _has_reserved_kcov_right: bool) -> bool {
    is_host_root
}

/// KCOV is deliberately host-root-only until a production
/// identity-bound issuance protocol is reviewed and implemented.  Every
/// operation, including state-only operations, shares this single fail-closed
/// gate so no direct or future caller can allocate, enable, reset, or export
/// coverage without host-global authority.
#[cfg(feature = "kcov")]
#[inline]
pub(super) fn require_kcov_access() -> Result<(), SyscallError> {
    if kcov_access_allowed(crate::current_is_host_root(), false) {
        Ok(())
    } else {
        Err(SyscallError::EPERM)
    }
}

/// Initialize KCOV for current task
///
/// Allocates a coverage buffer and prepares the task for coverage collection.
/// Must be called before sys_kcov_enable.
///
/// # Arguments
/// - `buf_size`: Size of coverage buffer in bytes (must be <= 4096)
///
/// # Returns
/// - Success: 0
/// - Error: EINVAL (invalid size), ENOMEM (allocation failed), EEXIST (already initialized)
#[cfg(feature = "kcov")]
pub(super) fn sys_kcov_init(buf_size: usize) -> Result<usize, SyscallError> {
    require_kcov_access()?;

    if buf_size == 0 || buf_size > coverage::KCOV_BUFFER_SIZE {
        return Err(SyscallError::EINVAL);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;

    // Cheap duplicate precheck. Allocation remains outside the PCB lock.
    {
        let proc = proc_arc.lock();
        if proc.task_kcov_initialized() {
            return Err(SyscallError::EEXIST);
        }
    }

    let candidate = match crate::process::TaskKcovState::try_new(buf_size) {
        Ok(candidate) => candidate,
        Err(coverage::CoverageAllocError::InvalidSize) => return Err(SyscallError::EINVAL),
        Err(coverage::CoverageAllocError::AllocationFailed) => return Err(SyscallError::ENOMEM),
    };

    // Recheck under the PCB lock before the one-time publication. A rejected
    // candidate is returned to this scope and dropped only after unlocking.
    let installed = {
        let mut proc = proc_arc.lock();
        proc.install_task_kcov(candidate)
    };
    let token = match installed {
        Ok(token) => token,
        Err(rejected) => {
            drop(rejected);
            return Err(SyscallError::EEXIST);
        }
    };

    crate::process::publish_current_kcov_token(token);
    Ok(0)
}

#[cfg(not(feature = "kcov"))]
pub(super) fn sys_kcov_init(_buf_size: usize) -> Result<usize, SyscallError> {
    Err(SyscallError::ENOSYS)
}

/// Enable coverage collection for current task
#[cfg(feature = "kcov")]
pub(super) fn sys_kcov_enable() -> Result<usize, SyscallError> {
    require_kcov_access()?;

    crate::process::try_with_current_kcov(coverage::CoverageBuffer::enable)
        .map_err(kcov_access_error)?;
    Ok(0)
}

#[cfg(not(feature = "kcov"))]
pub(super) fn sys_kcov_enable() -> Result<usize, SyscallError> {
    Err(SyscallError::ENOSYS)
}

/// Disable coverage collection for current task
#[cfg(feature = "kcov")]
pub(super) fn sys_kcov_disable() -> Result<usize, SyscallError> {
    require_kcov_access()?;

    crate::process::try_with_current_kcov(coverage::CoverageBuffer::disable)
        .map_err(kcov_access_error)?;
    Ok(0)
}

#[cfg(not(feature = "kcov"))]
pub(super) fn sys_kcov_disable() -> Result<usize, SyscallError> {
    Err(SyscallError::ENOSYS)
}

/// Dump coverage data to userspace
#[cfg(feature = "kcov")]
pub(super) fn sys_kcov_dump(user_buf: usize, len: usize) -> Result<usize, SyscallError> {
    require_kcov_access()?;

    if user_buf == 0 {
        return Err(SyscallError::EINVAL);
    }

    if len > coverage::KCOV_BUFFER_SIZE {
        return Err(SyscallError::EINVAL);
    }

    let configured_len = crate::process::try_with_current_kcov(|buffer| buffer.bitmap_len())
        .map_err(kcov_access_error)?;
    if len != configured_len {
        return Err(SyscallError::EINVAL);
    }

    // Reject malformed user ranges before consuming transient heap admission.
    validate_user_ptr(user_buf as *const u8, len)?;
    let mut kernel_buf = try_admitted_zeroed_buffer(mm::HeapClass::Coverage, len)?;

    // Snapshot only while owning the KCOV mutex. Allocation and usercopy stay
    // outside it so faults and allocator paths cannot recurse into the lock.
    let edge_count = crate::process::try_with_current_kcov(|buffer| {
        // exact-copy is an independent invariant check.  It
        // rejects both a shortened and an oversized staging slice before any
        // bytes move, so refactors cannot silently turn this snapshot partial.
        buffer
            .copy_to_slice_exact(&mut kernel_buf)
            .map_err(|_| SyscallError::EIO)?;
        Ok::<usize, SyscallError>(buffer.edge_count())
    })
    .map_err(kcov_access_error)??;

    // Copy to userspace via SMAP-compliant path
    crate::usercopy::copy_to_user_safe(user_buf as *mut u8, &kernel_buf)
        .map_err(|_| SyscallError::EFAULT)?;

    Ok(edge_count)
}

#[cfg(not(feature = "kcov"))]
pub(super) fn sys_kcov_dump(_user_buf: usize, _len: usize) -> Result<usize, SyscallError> {
    Err(SyscallError::ENOSYS)
}

/// Reset coverage data
#[cfg(feature = "kcov")]
pub(super) fn sys_kcov_reset() -> Result<usize, SyscallError> {
    require_kcov_access()?;

    crate::process::try_with_current_kcov(coverage::CoverageBuffer::reset)
        .map_err(kcov_access_error)?;
    Ok(0)
}

#[cfg(not(feature = "kcov"))]
pub(super) fn sys_kcov_reset() -> Result<usize, SyscallError> {
    Err(SyscallError::ENOSYS)
}

#[cfg(feature = "kcov")]
#[inline]
pub(super) fn kcov_access_error(error: crate::process::KcovAccessError) -> SyscallError {
    match error {
        crate::process::KcovAccessError::NotInitialized => SyscallError::EINVAL,
        crate::process::KcovAccessError::Contended
        | crate::process::KcovAccessError::InterruptContext
        | crate::process::KcovAccessError::CpuUnavailable => SyscallError::EBUSY,
    }
}

#[cfg(all(test, feature = "kcov"))]
mod kcov_authorization_tests {
    use super::*;

    #[test]
    fn only_host_root_can_authorize_kcov() {
        assert!(!kcov_access_allowed(false, false));
        assert!(!kcov_access_allowed(false, true));
        assert!(kcov_access_allowed(true, false));
        assert!(kcov_access_allowed(true, true));
    }
}

#[cfg(test)]
mod sysinfo_rusage_priority_tests {
    use super::*;

    #[test]
    fn deadline_admission_cpuset_narrowing_and_migration_share_one_root_domain() {
        use crate::cgroup::{self, CgroupControllers, CgroupError};
        use crate::process::{self, Process, ProcessNameSnapshot};
        use crate::sched_policy::{dl_total_bw_units, SCHED_DEADLINE, SCHED_OTHER};

        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let _registry = cgroup::THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        struct RestoreOnline;
        impl Drop for RestoreOnline {
            fn drop(&mut self) {
                process::set_test_online_cpu_mask_override(0);
            }
        }
        let _restore = RestoreOnline;
        let online = 0b101;
        process::set_test_online_cpu_mask_override(online);
        let parent = cgroup::create_cgroup(0, CgroupControllers::all()).unwrap();
        let src = cgroup::create_cgroup(parent.id(), CgroupControllers::all()).unwrap();
        let dst = cgroup::create_cgroup(0, CgroupControllers::all()).unwrap();
        let [pid] = process::reserve_test_pids::<1>();
        let pcb = Process::try_new_pcb(pid, 0, ProcessNameSnapshot::from_parts("dl-mask", ""), 120)
            .unwrap();
        process::insert_process_for_test(pid, pcb.clone());
        src.attach_task(pid as u64).unwrap();
        cgroup::set_cpuset_cpus(parent.id(), 1, online).unwrap();
        {
            let mut task = pcb.lock();
            task.cgroup_id = src.id();
            task.allowed_cpus = online;
            assert_eq!(
                admit_deadline_locked(&mut task, 60, 100),
                Err(SyscallError::EPERM)
            );
            assert_eq!(dl_total_bw_units(), 0);
            cgroup::set_cpuset_cpus(parent.id(), 0, online).unwrap();
            task.allowed_cpus = 1;
            assert!(crate::sched_policy::dl_covers_root_domain(
                &task, online, online
            ));
            assert_eq!(
                admit_deadline_locked(&mut task, 60, 100),
                Err(SyscallError::EPERM)
            );
            task.allowed_cpus = online;
            task.cpuset_id = 1; // Unknown legacy set must fail closed.
            assert_eq!(
                admit_deadline_locked(&mut task, 60, 100),
                Err(SyscallError::EPERM)
            );
            task.cpuset_id = 0;
            admit_deadline_locked(&mut task, 60, 100).unwrap();
            task.sched_policy = SCHED_DEADLINE;
            assert!(!crate::sched_policy::dl_covers_root_domain(
                &task, 1, online
            ));
        }
        let reserved = dl_total_bw_units();
        assert!(reserved > 0);
        for id in [parent.id(), src.id()] {
            assert_eq!(
                cgroup::set_cpuset_cpus(id, 1, online),
                Err(CgroupError::Busy)
            );
            assert_eq!(src.effective_cpuset_cpus_mask(online), online);
        }
        cgroup::set_cpuset_cpus(dst.id(), 1, online).unwrap();
        {
            let mut task = pcb.lock();
            assert_eq!(
                cgroup::migrate_locked_task(&task, dst.id(), false),
                Err(CgroupError::Busy)
            );
            assert!(src.has_task(pid as u64));
            assert!(!dst.has_task(pid as u64));
            assert_eq!(dl_total_bw_units(), reserved);
            task.sched_policy = SCHED_OTHER;
            task.dl.release_bandwidth();
            cgroup::migrate_locked_task(&task, dst.id(), false).unwrap();
            task.cgroup_id = dst.id();
        }
        assert_eq!(dl_total_bw_units(), 0);
        dst.detach_task(pid as u64).unwrap();
        process::remove_process_for_test(pid, &pcb);
        for node in [src, parent, dst] {
            let id = node.id();
            drop(node);
            cgroup::delete_cgroup(id).unwrap();
        }
    }

    #[test]
    fn abi_struct_layouts_match_linux_x86_64() {
        assert_eq!(core::mem::size_of::<Rusage>(), 144);
        assert_eq!(core::mem::size_of::<Tms>(), 32);
        assert_eq!(core::mem::size_of::<SysInfo>(), 112);

        let ru = Rusage {
            ru_utime_sec: 12,
            ru_utime_usec: 345_000,
            ru_maxrss: 4096,
            ru_nvcsw: 7,
            ru_nivcsw: 9,
            ..Rusage::default()
        };
        let ru_bytes = ru.to_le_bytes();
        assert_eq!(i64::from_le_bytes(ru_bytes[0..8].try_into().unwrap()), 12);
        assert_eq!(
            i64::from_le_bytes(ru_bytes[8..16].try_into().unwrap()),
            345_000
        );
        assert_eq!(
            i64::from_le_bytes(ru_bytes[32..40].try_into().unwrap()),
            4096
        );
        assert_eq!(
            i64::from_le_bytes(ru_bytes[128..136].try_into().unwrap()),
            7
        );
        assert_eq!(
            i64::from_le_bytes(ru_bytes[136..144].try_into().unwrap()),
            9
        );

        let tms = Tms {
            tms_utime: 111,
            tms_stime: 222,
            tms_cutime: 333,
            tms_cstime: 444,
        };
        let tms_bytes = tms.to_le_bytes();
        assert_eq!(i64::from_le_bytes(tms_bytes[0..8].try_into().unwrap()), 111);
        assert_eq!(
            i64::from_le_bytes(tms_bytes[8..16].try_into().unwrap()),
            222
        );
        assert_eq!(
            i64::from_le_bytes(tms_bytes[16..24].try_into().unwrap()),
            333
        );
        assert_eq!(
            i64::from_le_bytes(tms_bytes[24..32].try_into().unwrap()),
            444
        );

        let info = SysInfo {
            uptime: 42,
            totalram: 64 * 1024 * 1024,
            freeram: 32 * 1024 * 1024,
            procs: 5,
            mem_unit: 1,
            ..SysInfo::default()
        };
        let info_bytes = info.to_le_bytes();
        assert_eq!(i64::from_le_bytes(info_bytes[0..8].try_into().unwrap()), 42);
        assert_eq!(
            u64::from_le_bytes(info_bytes[32..40].try_into().unwrap()),
            64 * 1024 * 1024
        );
        assert_eq!(
            u64::from_le_bytes(info_bytes[40..48].try_into().unwrap()),
            32 * 1024 * 1024
        );
        assert_eq!(
            u16::from_le_bytes(info_bytes[80..82].try_into().unwrap()),
            5
        );
        assert_eq!(
            u32::from_le_bytes(info_bytes[104..108].try_into().unwrap()),
            1
        );
    }

    #[test]
    fn nice_priority_conversion_and_clamping() {
        assert_eq!(clamp_nice(-99), -20);
        assert_eq!(clamp_nice(-20), -20);
        assert_eq!(clamp_nice(0), 0);
        assert_eq!(clamp_nice(19), 19);
        assert_eq!(clamp_nice(99), 19);

        assert_eq!(nice_to_getpriority(-20), 40);
        assert_eq!(nice_to_getpriority(0), 20);
        assert_eq!(nice_to_getpriority(19), 1);

        assert_eq!(nice_to_sched_priority(-20), 100);
        assert_eq!(nice_to_sched_priority(0), 120);
        assert_eq!(nice_to_sched_priority(19), 139);
    }

    #[test]
    fn setpriority_permission_rules() {
        // Unprivileged caller raising own nice (lowering priority) is allowed.
        assert_eq!(
            check_setpriority_permission(1000, false, Some(1000), Some(1000), 0, 5),
            Ok(())
        );
        // Unprivileged caller lowering own nice (raising priority) fails EACCES.
        assert_eq!(
            check_setpriority_permission(1000, false, Some(1000), Some(1000), 5, 4),
            Err(SyscallError::EACCES)
        );
        // Unprivileged caller targeting another UID fails EPERM even when raising nice.
        assert_eq!(
            check_setpriority_permission(1000, false, Some(2000), Some(2000), 0, 10),
            Err(SyscallError::EPERM)
        );
        // Privileged caller (root / CAP_SYS_NICE) can lower nice on any UID.
        assert_eq!(
            check_setpriority_permission(0, true, Some(2000), Some(2000), 10, -20),
            Ok(())
        );
    }

    #[test]
    fn ticks_to_timeval_conversion() {
        assert_eq!(ticks_to_timeval(0), (0, 0));
        assert_eq!(ticks_to_timeval(1), (0, 1_000));
        assert_eq!(ticks_to_timeval(999), (0, 999_000));
        assert_eq!(ticks_to_timeval(1000), (1, 0));
        assert_eq!(ticks_to_timeval(2507), (2, 507_000));
    }

    #[test]
    fn invalid_selectors_and_null_pointers_rejected() {
        assert_eq!(
            sys_getrusage(42, 0x1000 as *mut u8, None),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            sys_getrusage(RUSAGE_SELF, core::ptr::null_mut(), None),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(
            sys_sysinfo(core::ptr::null_mut(), None),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(
            sys_getpriority(99, 0, None, None),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(sys_setpriority(99, 0, 0), Err(SyscallError::EINVAL));
    }

    #[test]
    fn sched_policy_priority_and_validation_contract() {
        assert_eq!(sys_sched_get_priority_max(SCHED_FIFO as i32), Ok(99));
        assert_eq!(sys_sched_get_priority_min(SCHED_FIFO as i32), Ok(1));
        assert_eq!(sys_sched_get_priority_max(SCHED_RR as i32), Ok(99));
        assert_eq!(sys_sched_get_priority_min(SCHED_RR as i32), Ok(1));
        assert_eq!(sys_sched_get_priority_max(SCHED_OTHER as i32), Ok(0));
        assert_eq!(sys_sched_get_priority_min(SCHED_OTHER as i32), Ok(0));
        assert_eq!(sys_sched_get_priority_max(SCHED_BATCH as i32), Ok(0));
        assert_eq!(sys_sched_get_priority_max(SCHED_IDLE as i32), Ok(0));
        assert_eq!(sys_sched_get_priority_max(SCHED_DEADLINE as i32), Ok(0));
        assert_eq!(sys_sched_get_priority_max(-1), Err(SyscallError::EINVAL));
        assert_eq!(sys_sched_get_priority_min(99), Err(SyscallError::EINVAL));

        // RT priority 99 maps to 0 (highest); RT 1 maps to 98; OTHER nice 0 maps to 120.
        assert_eq!(sched_compute_effective_priority(SCHED_DEADLINE, 0, 0), 0);
        assert_eq!(sched_compute_effective_priority(SCHED_FIFO, 99, 0), 0);
        assert_eq!(sched_compute_effective_priority(SCHED_RR, 1, 0), 98);
        assert_eq!(sched_compute_effective_priority(SCHED_OTHER, 0, 0), 120);
        assert_eq!(sched_compute_effective_priority(SCHED_IDLE, 0, -20), 139);

        // Negative PID / NULL ptr / bad flags rejected immediately with EINVAL/EFAULT.
        assert_eq!(sys_sched_getscheduler(-1), Err(SyscallError::EINVAL));
        assert_eq!(
            sys_sched_getparam(-1, 0x1000 as *mut i32),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            sys_sched_getparam(0, core::ptr::null_mut()),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            sys_sched_setscheduler(0, SCHED_DEADLINE as i32, 0x1000 as *const i32),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            sys_sched_rr_get_interval(0, core::ptr::null_mut()),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(
            sys_sched_getattr(0, 0x1000 as *mut u8, 16, 0),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            sys_sched_setattr(0, 0x1000 as *mut u8, 1),
            Err(SyscallError::EINVAL)
        );
    }

    #[test]
    fn fair_rr_interval_matches_linux_jiffies_and_zero_load_semantics() {
        // Zero fair load on target runqueue (e.g. sleeping fair task on idle rq) -> (0, 0).
        assert_eq!(fair_rr_interval_timespec(4_000_000, 0), (0, 0));
        assert_eq!(fair_rr_interval_timespec(3_500_000, 0), (0, 0));

        // Nonzero fair load: quantizes via NS_TO_JIFFIES at HZ=1000 (1 ms jiffies).
        assert_eq!(fair_rr_interval_timespec(4_000_000, 1024), (0, 4_000_000));
        // 4 ms base slice with uclamp_min=640 produces 3.5 ms raw slice -> 3 jiffies (3 ms).
        let raw_3_5ms = crate::sched_policy::uclamp_adjusted_slice_ns(4_000_000, 640, 1024);
        assert_eq!(fair_rr_interval_timespec(raw_3_5ms, 1024), (0, 3_000_000));
        assert_eq!(
            fair_rr_interval_timespec(1_250_500_000, 1024),
            (1, 250_000_000)
        );
    }

    #[test]
    fn rt_clamp_only_update_preserves_fifo_and_rr_enqueue_seq() {
        use crate::process::{Process, ProcessNameSnapshot};

        let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let pcb = Process::try_new_pcb(
            910_301,
            0,
            ProcessNameSnapshot::from_parts("rt_clamp", ""),
            10,
        )
        .expect("rt clamp pcb");
        let mut proc = pcb.lock();

        // Parameterize across BOTH `SCHED_FIFO` and `SCHED_RR` (C-m4).
        for policy in [SCHED_FIFO, SCHED_RR] {
            proc.sched_policy = policy;
            proc.sched_rt_priority = 50;
            proc.eevdf.rt_enqueue_seq = 10;
            if policy == SCHED_RR {
                proc.init_rr_quantum();
                proc.eevdf.slice_remaining_ns = 37_000_000;
            }

            // Clamp-only update (`rt_order_changed == false`): MUST preserve
            // `rt_enqueue_seq = 10` (and partially consumed RR quantum!).
            proc.sched_util_min = 512;
            apply_sched_setattr_queue_transition(&mut proc, policy, policy, false, true, 0);
            assert_eq!(
                proc.eevdf.rt_enqueue_seq, 10,
                "policy {policy} queue position must not rotate on clamp-only update"
            );
            if policy == SCHED_RR {
                assert_eq!(
                    proc.eevdf.slice_remaining_ns, 37_000_000,
                    "SCHED_RR partially consumed quantum must be preserved on clamp-only update"
                );
            }

            // Actual RT priority change (`rt_order_changed == true`): resets `rt_enqueue_seq = 0`.
            proc.sched_rt_priority = 60;
            apply_sched_setattr_queue_transition(&mut proc, policy, policy, true, true, 0);
            assert_eq!(proc.eevdf.rt_enqueue_seq, 0);
        }

        // A7-MAJOR-04 / B7-M01 / C7-M4: Passing the single settlement timestamp
        // `rt_now_ns = 99.9 ms` into `apply_sched_setattr_queue_transition`
        // preserves `exec_pi_fallback_until_ns = 100 ms` across a base-policy
        // / clamp tweak even if RT replenishment subsequently elapses before
        // the next settlement at `100.4 ms` (splitting 100 us Fair + 400 us RT).
        {
            let _rt_guard = crate::sched_policy::RT_BW_TEST_LOCK.lock();
            crate::sched_policy::reset_rt_bandwidth_for_test();
            crate::sched_policy::set_rt_runtime_us(50_000).expect("50 ms runtime");
            crate::sched_policy::set_rt_period_us(100_000).expect("100 ms period");
            const CPU: usize = 2;
            assert!(crate::sched_policy::rt_bandwidth_account(
                CPU,
                50_000_000,
                crate::sched_policy::SchedClass::RealTime,
                50_000_000,
            ));
            assert_eq!(
                crate::sched_policy::rt_bandwidth_throttled_until_ns(CPU),
                Some(100_000_000)
            );
            let pi_pcb = Process::try_new_pcb(
                910_305,
                0,
                ProcessNameSnapshot::from_parts("pi_setattr", ""),
                120,
            )
            .expect("pi setattr pcb");
            let mut pi_proc = pi_pcb.lock();
            pi_proc.sched_policy = SCHED_OTHER;
            pi_proc.nice = 0;
            pi_proc.last_cpu = CPU as u8;
            pi_proc
                .on_cpu
                .store(true, core::sync::atomic::Ordering::Release);
            pi_proc.refresh_eevdf_weight();
            pi_proc.eevdf.place(50_000_000, false);
            assert!(pi_proc
                .try_update_pi_boost_at(
                    (77, 0x7700),
                    Some(crate::sched_policy::PiPriority::new(
                        crate::sched_policy::SchedClass::RealTime,
                        20,
                    )),
                    99_000_000,
                    99_000_000,
                )
                .expect("install RT PI donation"));
            crate::sched_policy::arm_task_exec(&mut pi_proc, CPU, 99_000_000, 99_000_000);
            assert_eq!(pi_proc.exec_ext().exec_pi_fallback_until_ns, 100_000_000);

            // Settle at 99.9 ms and transition base policy (`SCHED_OTHER` -> `SCHED_BATCH`
            // / uclamp) using the SAME `rt_now_ns = 99_900_000` (not a later clock!).
            let settle_mono = 99_900_000u64;
            let settle_budget = 99_000_000u64;
            let settle_rt = crate::sched_policy::rt_clock_now_ns(settle_mono, settle_budget);
            let _ = crate::process::settle_exec_for_sched_param_locked_at(
                &mut pi_proc,
                settle_mono,
                settle_budget,
            );
            pi_proc.sched_policy = SCHED_BATCH;
            pi_proc.sched_util_min = 256;
            pi_proc.refresh_eevdf_weight();
            apply_sched_setattr_queue_transition(
                &mut pi_proc,
                SCHED_OTHER,
                SCHED_BATCH,
                true,
                false,
                settle_rt,
            );
            assert_eq!(
                pi_proc.exec_ext().exec_pi_fallback_until_ns,
                100_000_000,
                "same-timestamp PI fallback refresh must preserve pre-replenishment fallback deadline (A7-MAJOR-04 / C7-M4)"
            );
            let vr_before_split = pi_proc.eevdf.vruntime;
            // Next settlement at 100.4 ms MUST split exact 100 us Fair + 400 us RT!
            let _ = crate::sched_policy::settle_remote_exec_locked(
                &mut pi_proc,
                100_400_000,
                100_000_000,
                1_000_000,
                false,
            );
            assert_eq!(
                pi_proc.eevdf.vruntime,
                vr_before_split + 100_000,
                "pre-replenishment 100 us prefix must remain Fair (not charged as RT)"
            );
            assert!(
                crate::sched_policy::rt_bandwidth_account(
                    CPU,
                    150_000_000,
                    crate::sched_policy::SchedClass::RealTime,
                    49_600_000,
                ),
                "only post-replenishment 400 us may consume the new RT window"
            );
            let _ = pi_proc.try_update_pi_boost_at((77, 0x7700), None, 100_400_000, 100_000_000);
            crate::sched_policy::reset_rt_bandwidth_for_test();
        }

        // Behavioral regression for `sys_sched_setparam` (`apply_sched_setparam_locked_at`):
        // settles active remote RT execution BEFORE mutating priority and resets `rt_enqueue_seq` (C-m4).
        struct RtBwResetGuard;
        impl Drop for RtBwResetGuard {
            fn drop(&mut self) {
                crate::sched_policy::reset_rt_bandwidth_for_test();
                crate::sched_policy::reset_deferred_cgroup_debt_for_test();
            }
        }
        let _throttle_guard = crate::cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = crate::sched_policy::RT_BW_TEST_LOCK.lock();
        let _rt_reset = RtBwResetGuard;
        crate::cgroup::init();
        crate::sched_policy::reset_rt_bandwidth_for_test();
        let cg = crate::cgroup::create_cgroup(0, crate::cgroup::CgroupControllers::CPU)
            .expect("setparam cg");
        proc.cgroup_id = cg.id();
        proc.sched_policy = SCHED_RR;
        proc.sched_rt_priority = 40;
        proc.init_rr_quantum();
        proc.eevdf.rt_enqueue_seq = 19;
        proc.last_cpu = 2;
        proc.on_cpu
            .store(true, core::sync::atomic::Ordering::Release);
        proc.eevdf.arm_exec(20_000_000);
        assert!(apply_sched_setparam_locked_at(
            &mut proc, 55, 20_750_000, 20_000_000
        ));
        assert_eq!(proc.sched_rt_priority, 55);
        assert_eq!(proc.eevdf.rt_enqueue_seq, 0);
        // Drain any transient hosted CGROUP_REGISTRY contention from parallel non-CPU cgroup tests.
        let pending = crate::process::take_cgroup_debts_locked(&mut proc);
        crate::process::flush_cgroup_debt_snapshot(pending, 20_000_000);
        assert_eq!(
            cg.get_stats().cpu_time_ns,
            750_000,
            "sched_setparam must settle active execution before mutating RT priority"
        );
        drop(proc);
        let _ = crate::cgroup::delete_cgroup(cg.id());
    }

    #[test]
    fn prlimit64_self_pid_accepts_nonleader_tgid_and_rejects_foreign() {
        let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let root_pid_ns = crate::pid_namespace::ROOT_PID_NAMESPACE.clone();
        let leader = crate::process::Process::try_new_pcb(
            9971,
            1,
            crate::process::ProcessNameSnapshot::from_parts("prlim-leader", ""),
            120,
        )
        .expect("leader pcb");
        {
            let mut p = leader.lock();
            p.pid_ns_chain
                .try_push(crate::pid_namespace::PidNamespaceMembership {
                    ns: Arc::clone(&root_pid_ns),
                    pid: 9971,
                })
                .expect("leader pid_ns_chain");
            assert_eq!(prlimit64_pid_matches_self_locked(&p, 0), Ok(true));
            assert_eq!(prlimit64_pid_matches_self_locked(&p, 9971), Ok(true));
            assert_eq!(prlimit64_pid_matches_self_locked(&p, 9972), Ok(false));
        }

        let thread = crate::process::Process::try_new_pcb(
            9972,
            0,
            crate::process::ProcessNameSnapshot::from_parts("prlim-thread", ""),
            120,
        )
        .expect("thread pcb");
        {
            let mut t = thread.lock();
            t.tgid = 9971;
            t.is_thread = true;
            t.pid_ns_chain
                .try_push(crate::pid_namespace::PidNamespaceMembership {
                    ns: Arc::clone(&root_pid_ns),
                    pid: 9972,
                })
                .expect("thread pid_ns_chain");
            // Missing ns_tgid translation fails closed with EFAULT (matching sys_getpid).
            t.ns_tgid = 0;
            assert_eq!(
                prlimit64_pid_matches_self_locked(&t, 9971),
                Err(SyscallError::EFAULT)
            );
            // Once ns_tgid is populated, both getpid() (ns_tgid) and gettid() (ns_tid)
            // match self while foreign PIDs are rejected.
            t.ns_tgid = 42;
            assert_eq!(prlimit64_pid_matches_self_locked(&t, 0), Ok(true));
            assert_eq!(prlimit64_pid_matches_self_locked(&t, 42), Ok(true));
            assert_eq!(prlimit64_pid_matches_self_locked(&t, 9972), Ok(true));
            assert_eq!(prlimit64_pid_matches_self_locked(&t, 9971), Ok(false));
            assert_eq!(prlimit64_pid_matches_self_locked(&t, 12345), Ok(false));
        }
    }

    #[test]
    fn rlimit_nproc_prlimit64_serializes_cap_revocation_and_hard_limit_raise() {
        extern crate std;
        use std::sync::{Arc as StdArc, Barrier};
        use std::thread;

        let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let t1 = crate::process::Process::try_new_pcb(
            9961,
            1,
            crate::process::ProcessNameSnapshot::from_parts("prlim-cap1", ""),
            120,
        )
        .expect("t1");
        let t2 = crate::process::Process::try_new_pcb(
            9962,
            1,
            crate::process::ProcessNameSnapshot::from_parts("prlim-cap2", ""),
            120,
        )
        .expect("t2");
        let (group, creds) = {
            let p = t1.lock();
            (Arc::clone(&p.thread_group), p.shared_credentials())
        };
        let old_p2_creds = {
            let mut p2 = t2.lock();
            p2.thread_group = Arc::clone(&group);
            p2.replace_credentials_arc(Arc::clone(&creds))
        };
        drop(old_p2_creds);

        // Deterministic positive & negative controls before the race loop:
        // 1. With CAP_SYS_RESOURCE, raising the hard limit 50 -> 200 MUST succeed.
        // 2. After revoking CAP_SYS_RESOURCE, raising 200 -> 300 MUST fail with EPERM.
        creds
            .mutate(|c| {
                c.cap_effective = 1u64 << crate::process::CAP_SYS_RESOURCE;
                c.cap_permitted = 1u64 << crate::process::CAP_SYS_RESOURCE;
                Ok(crate::process::CredentialMutation::Changed(()))
            })
            .expect("grant cap for control");
        group.set_rlimit_nproc(crate::process::RLimit {
            rlim_cur: 50,
            rlim_max: 50,
        });
        assert_eq!(
            prlimit64_update_nproc_authorized(
                &t1,
                crate::process::RLimit {
                    rlim_cur: 100,
                    rlim_max: 200,
                },
            ),
            Ok(crate::process::RLimit {
                rlim_cur: 50,
                rlim_max: 50,
            }),
            "positive control: authorized CAP_SYS_RESOURCE hard-limit raise must succeed"
        );
        assert_eq!(
            group.rlimit_nproc(),
            crate::process::RLimit {
                rlim_cur: 100,
                rlim_max: 200,
            }
        );
        creds
            .mutate(|c| {
                c.cap_effective = 0;
                c.cap_permitted = 0;
                Ok(crate::process::CredentialMutation::Changed(()))
            })
            .expect("revoke cap for control");
        assert_eq!(
            prlimit64_update_nproc_authorized(
                &t1,
                crate::process::RLimit {
                    rlim_cur: 100,
                    rlim_max: 300,
                },
            ),
            Err(SyscallError::EPERM),
            "negative control: revoked CAP_SYS_RESOURCE hard-limit raise must fail with EPERM"
        );
        assert_eq!(
            group.rlimit_nproc(),
            crate::process::RLimit {
                rlim_cur: 100,
                rlim_max: 200,
            }
        );

        // Across repeated races between:
        // - Thread 1: `prlimit64_update_nproc_authorized` raising hard limit 50 -> 200
        // - Thread 2: `creds.mutate` revoking CAP_SYS_RESOURCE and lowering hard limit to 20
        // holding `CredentialAuthorization` across the entire NPROC update
        // guarantees strict linearizability:
        // - Either Thread 1 linearized BEFORE revocation (succeeded with old=50/50,
        //   then Thread 2 lowered to 20/20 -> final == 20/20)
        // - Or Thread 2 linearized FIRST (revoked cap + lowered to 20/20), so
        //   Thread 1 MUST see cap revoked and return Err(EPERM) (final == 20/20).
        // Under NO interleaving can the final hard limit end up raised to 200
        // after CAP_SYS_RESOURCE was revoked and lowered to 20!
        for _ in 0..32 {
            creds
                .mutate(|c| {
                    c.cap_effective = 1u64 << crate::process::CAP_SYS_RESOURCE;
                    c.cap_permitted = 1u64 << crate::process::CAP_SYS_RESOURCE;
                    Ok(crate::process::CredentialMutation::Changed(()))
                })
                .expect("grant cap");
            group.set_rlimit_nproc(crate::process::RLimit {
                rlim_cur: 50,
                rlim_max: 50,
            });

            let start = StdArc::new(Barrier::new(2));
            let (raise_res, lower_res) = thread::scope(|s| {
                let b1 = StdArc::clone(&start);
                let t1_ref = Arc::clone(&t1);
                let h1 = s.spawn(move || {
                    b1.wait();
                    prlimit64_update_nproc_authorized(
                        &t1_ref,
                        crate::process::RLimit {
                            rlim_cur: 100,
                            rlim_max: 200,
                        },
                    )
                });
                start.wait();
                creds
                    .mutate(|c| {
                        c.cap_effective = 0;
                        c.cap_permitted = 0;
                        Ok(crate::process::CredentialMutation::Changed(()))
                    })
                    .expect("revoke cap");
                let lr = prlimit64_update_nproc_authorized(
                    &t2,
                    crate::process::RLimit {
                        rlim_cur: 10,
                        rlim_max: 20,
                    },
                );
                (h1.join().expect("h1 join"), lr)
            });

            let final_lim = group.rlimit_nproc();
            assert_eq!(
                final_lim,
                crate::process::RLimit {
                    rlim_cur: 10,
                    rlim_max: 20,
                },
                "revoked CAP_SYS_RESOURCE must never leave hard limit raised to 200"
            );
            match (raise_res, lower_res) {
                (Err(SyscallError::EPERM), Ok(old_l)) => {
                    assert_eq!(
                        old_l,
                        crate::process::RLimit {
                            rlim_cur: 50,
                            rlim_max: 50,
                        }
                    );
                }
                (Ok(old_r), Ok(old_l)) => {
                    assert_eq!(
                        old_r,
                        crate::process::RLimit {
                            rlim_cur: 50,
                            rlim_max: 50,
                        }
                    );
                    assert_eq!(
                        old_l,
                        crate::process::RLimit {
                            rlim_cur: 100,
                            rlim_max: 200,
                        }
                    );
                }
                other => panic!(
                    "non-linearizable prlimit64 vs CAP_SYS_RESOURCE drop outcome: {:?}",
                    other
                ),
            }
        }
    }

    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    extern crate std;

    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    std::thread_local! {
        pub(super) static TICKS_FALLBACK_SCANS: std::cell::Cell<usize> =
            const { std::cell::Cell::new(0) };
    }

    /// Regression test for `kc-syscall-core-9`: all POSIX resource limits live
    /// in shared `ThreadGroup` state so lowering `RLIMIT_NOFILE`, `RLIMIT_AS`,
    /// and `RLIMIT_FSIZE` in thread A via `setrlimit`/`prlimit64` immediately
    /// applies to and binds sibling thread B, while a forked child gets an
    /// independent copy.
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    #[test]
    fn kc_syscall_core_9_shared_thread_group_rlimits_and_fork_copy() {
        use crate::process::{
            Process, ProcessNameSnapshot, RLimit, RLIMIT_AS, RLIMIT_FSIZE, RLIMIT_NOFILE,
        };

        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        struct UsercopyCr3Guard {
            prev_boot: u64,
        }
        impl Drop for UsercopyCr3Guard {
            fn drop(&mut self) {
                mm::tlb_shootdown::track_cr3_switch(0);
                let _ = crate::process::swap_boot_cr3_phys_for_test(self.prev_boot);
                crate::process::set_current_pid(None);
            }
        }
        let prev_boot = crate::process::swap_boot_cr3_phys_for_test(0x1000_0000);
        mm::tlb_shootdown::track_cr3_switch(0x2000_0000);
        let _cr3_guard = UsercopyCr3Guard { prev_boot };

        let pid_a = 760usize;
        let pid_b = 761usize;
        let pid_child = 762usize;

        struct TableCleanup([usize; 3]);
        impl Drop for TableCleanup {
            fn drop(&mut self) {
                let mut taken = alloc::vec::Vec::new();
                {
                    let mut table = crate::process::PROCESS_TABLE.lock();
                    for pid in self.0 {
                        if let Some(slot) = table.get_mut(pid) {
                            if let Some(arc) = slot.take() {
                                taken.push(arc);
                            }
                        }
                    }
                }
                drop(taken);
            }
        }
        let _cleanup = TableCleanup([pid_a, pid_b, pid_child]);

        let thread_a =
            Process::try_new_pcb(pid_a, 1, ProcessNameSnapshot::from_parts("rlim-a", ""), 10)
                .expect("thread A pcb");
        let thread_b =
            Process::try_new_pcb(pid_b, 1, ProcessNameSnapshot::from_parts("rlim-b", ""), 10)
                .expect("thread B pcb");
        let child = Process::try_new_pcb(
            pid_child,
            pid_a,
            ProcessNameSnapshot::from_parts("rlim-child", ""),
            10,
        )
        .expect("child pcb");

        let (group, shared_files, shared_creds) = {
            let mut a = thread_a.lock();
            a.tgid = pid_a;
            let g = Arc::clone(&a.thread_group);
            let f = Arc::clone(&a.files);
            let c = a.shared_credentials();
            c.hosted_mutate_credentials(|creds| {
                creds.uid = 1000;
                creds.euid = 1000;
                creds.suid = 1000;
                creds.fsuid = 1000;
                creds.cap_effective = 0;
                creds.cap_permitted = 0;
            });
            (g, f, c)
        };
        {
            let mut b = thread_b.lock();
            b.tgid = pid_a;
            b.is_thread = true;
            let displaced_tg = core::mem::replace(&mut b.thread_group, Arc::clone(&group));
            let displaced_files = core::mem::replace(&mut b.files, Arc::clone(&shared_files));
            let _ = b.replace_credentials_arc(Arc::clone(&shared_creds));
            drop(b);
            drop(displaced_tg);
            drop(displaced_files);
        }
        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let need = pid_child + 1;
            if table.len() < need {
                let missing = need - table.len();
                table.try_reserve_exact(missing).unwrap();
                while table.len() < need {
                    table.push_reserved(None).unwrap();
                }
            }
            table[pid_a] = Some(Arc::clone(&thread_a));
            table[pid_b] = Some(Arc::clone(&thread_b));
            table[pid_child] = Some(Arc::clone(&child));
            group.join_member_locked(pid_b);
        }

        let encode_rlim = |cur: u64, max: u64| -> [u8; 16] {
            let mut b = [0u8; 16];
            b[0..8].copy_from_slice(&cur.to_le_bytes());
            b[8..16].copy_from_slice(&max.to_le_bytes());
            b
        };
        let decode_rlim = |b: &[u8; 16]| -> RLimit {
            RLimit {
                rlim_cur: u64::from_le_bytes(b[0..8].try_into().unwrap()),
                rlim_max: u64::from_le_bytes(b[8..16].try_into().unwrap()),
            }
        };

        // Thread A lowers RLIMIT_NOFILE, RLIMIT_AS, and RLIMIT_FSIZE via
        // `setrlimit` / `prlimit64`.
        crate::process::set_current_pid(Some(pid_a));
        let new_nofile = encode_rlim(4, 8);
        assert_eq!(
            sys_setrlimit(RLIMIT_NOFILE as u32, new_nofile.as_ptr(), Some(&thread_a)),
            Ok(0)
        );
        let new_as = encode_rlim(64 * 1024 * 1024, 128 * 1024 * 1024);
        assert_eq!(
            sys_prlimit64(
                0,
                RLIMIT_AS as u32,
                new_as.as_ptr(),
                core::ptr::null_mut(),
                Some(&thread_a),
                None,
            ),
            Ok(0)
        );
        let new_fsize = encode_rlim(4096, 8192);
        assert_eq!(
            sys_prlimit64(
                0,
                RLIMIT_FSIZE as u32,
                new_fsize.as_ptr(),
                core::ptr::null_mut(),
                Some(&thread_a),
                None,
            ),
            Ok(0)
        );

        // Thread B immediately observes ALL THREE lowered limits via `getrlimit`
        // and is actively bound by them (FD limit, hard-limit ceiling, RLIMIT_AS/FSIZE).
        crate::process::set_current_pid(Some(pid_b));
        let mut out = [0u8; 16];
        assert_eq!(
            sys_getrlimit(
                RLIMIT_NOFILE as u32,
                out.as_mut_ptr(),
                Some(&thread_b),
                None
            ),
            Ok(0)
        );
        assert_eq!(
            decode_rlim(&out),
            RLimit {
                rlim_cur: 4,
                rlim_max: 8,
            }
        );
        assert_eq!(
            sys_getrlimit(RLIMIT_AS as u32, out.as_mut_ptr(), Some(&thread_b), None),
            Ok(0)
        );
        assert_eq!(
            decode_rlim(&out),
            RLimit {
                rlim_cur: 64 * 1024 * 1024,
                rlim_max: 128 * 1024 * 1024,
            }
        );
        assert_eq!(
            sys_getrlimit(RLIMIT_FSIZE as u32, out.as_mut_ptr(), Some(&thread_b), None),
            Ok(0)
        );
        assert_eq!(
            decode_rlim(&out),
            RLimit {
                rlim_cur: 4096,
                rlim_max: 8192,
            }
        );
        {
            let mut b = thread_b.lock();
            assert_eq!(b.effective_fd_limit(), 4);
            assert!(
                b.reserve_fd_from_with_cloexec(4, false).is_none(),
                "sibling thread B must be bound by lowered RLIMIT_NOFILE"
            );
        }
        // Unprivileged sibling B cannot raise the hard limit lowered by A.
        let raise_nofile = encode_rlim(4, 16);
        assert_eq!(
            sys_prlimit64(
                0,
                RLIMIT_NOFILE as u32,
                raise_nofile.as_ptr(),
                core::ptr::null_mut(),
                Some(&thread_b),
                None,
            ),
            Err(SyscallError::EPERM)
        );

        // Forked child inherits a snapshot copy into its own independent ThreadGroup.
        let parent_snapshot = thread_b.lock().effective_rlimits();
        child.lock().thread_group.set_rlimits(parent_snapshot);
        assert_eq!(
            child.lock().effective_rlimit(RLIMIT_NOFILE),
            RLimit {
                rlim_cur: 4,
                rlim_max: 8,
            }
        );
        assert_eq!(
            child.lock().effective_rlimit(RLIMIT_FSIZE),
            RLimit {
                rlim_cur: 4096,
                rlim_max: 8192,
            }
        );

        // Child mutating its own limits must NOT affect parent thread group.
        crate::process::set_current_pid(Some(pid_child));
        let child_nofile = encode_rlim(2, 2);
        assert_eq!(
            sys_setrlimit(RLIMIT_NOFILE as u32, child_nofile.as_ptr(), Some(&child)),
            Ok(0)
        );
        assert_eq!(child.lock().effective_fd_limit(), 2);
        assert_eq!(thread_a.lock().effective_fd_limit(), 4);
        assert_eq!(thread_b.lock().effective_fd_limit(), 4);

        // Parent thread A mutating RLIMIT_AS updates sibling B immediately but
        // leaves the forked child's independent copy untouched.
        crate::process::set_current_pid(Some(pid_a));
        let tighter_as = encode_rlim(32 * 1024 * 1024, 64 * 1024 * 1024);
        assert_eq!(
            sys_setrlimit(RLIMIT_AS as u32, tighter_as.as_ptr(), Some(&thread_a)),
            Ok(0)
        );
        assert_eq!(
            thread_b.lock().effective_rlimit(RLIMIT_AS),
            RLimit {
                rlim_cur: 32 * 1024 * 1024,
                rlim_max: 64 * 1024 * 1024,
            }
        );
        assert_eq!(
            child.lock().effective_rlimit(RLIMIT_AS),
            RLimit {
                rlim_cur: 64 * 1024 * 1024,
                rlim_max: 128 * 1024 * 1024,
            }
        );
    }

    /// Regression test for `kc-syscall-core-7`: `getrusage`, `times`,
    /// `CLOCK_PROCESS_CPUTIME_ID`, multi-threaded `wait4(..., NULL)` /
    /// `wait4(..., &rusage)`, and `getpriority(PRIO_PROCESS, ...)` all run
    /// under `PROCESS_TABLE.read()` (never taking `PROCESS_TABLE.lock()`) and
    /// walk only tracked thread-group members / direct children without
    /// scanning unrelated processes; `wait4(..., NULL)` skips
    /// `refresh_live_group` completely.
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    #[test]
    fn kc_syscall_core_7_rusage_times_cputime_wait4_and_priority_avoid_global_scans_and_write_lock()
    {
        use crate::process::{Process, ProcessNameSnapshot, ProcessState};

        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        struct UsercopyCr3Guard {
            prev_boot: u64,
        }
        impl Drop for UsercopyCr3Guard {
            fn drop(&mut self) {
                mm::tlb_shootdown::track_cr3_switch(0);
                let _ = crate::process::swap_boot_cr3_phys_for_test(self.prev_boot);
                crate::process::set_current_pid(None);
            }
        }
        let prev_boot = crate::process::swap_boot_cr3_phys_for_test(0x1000_0000);
        mm::tlb_shootdown::track_cr3_switch(0x2000_0000);
        let _cr3_guard = UsercopyCr3Guard { prev_boot };

        // Reserve a clean range of PIDs:
        // - 6-thread parent group (exercises multi-thread TG_MEMBER_INDEX traversal)
        // - 2-thread stopped child group
        // - 1 target process for PRIO_PROCESS getpriority/setpriority
        // - 20 unrelated bystander processes
        let pids = crate::process::reserve_test_pids::<29>();
        let leader_pid = pids[0];
        let worker_pids: [usize; 5] = [pids[1], pids[2], pids[3], pids[4], pids[5]];
        let child_leader_pid = pids[6];
        let child_worker_pid = pids[7];
        let prio_target_pid = pids[8];
        let bystander_pids = &pids[9..29];

        struct RangeCleanup {
            pids: [usize; 29],
        }
        impl Drop for RangeCleanup {
            fn drop(&mut self) {
                let mut taken = alloc::vec::Vec::new();
                {
                    let mut table = crate::process::PROCESS_TABLE.lock();
                    for &pid in &self.pids {
                        if let Some(slot) = table.get_mut(pid) {
                            if let Some(arc) = slot.take() {
                                taken.push(arc);
                            }
                        }
                    }
                }
                drop(taken);
            }
        }
        let _cleanup = RangeCleanup { pids };

        let leader = Process::try_new_pcb(
            leader_pid,
            1,
            ProcessNameSnapshot::from_parts("kc7-l", ""),
            10,
        )
        .expect("leader");
        let parent_group = {
            let mut l = leader.lock();
            l.tgid = leader_pid;
            l.cpu_time = 120;
            l.sys_ticks = 20; // user=100, sys=20
            l.thread_group.record_exited_member_ticks(50, 10);
            l.shared_credentials().hosted_mutate_credentials(|c| {
                c.uid = 1000;
                c.euid = 1000;
            });
            l.children.try_reserve(1).unwrap();
            l.children.push_reserved(child_leader_pid).unwrap();
            Arc::clone(&l.thread_group)
        };

        let mut workers = alloc::vec::Vec::new();
        for (i, &wpid) in worker_pids.iter().enumerate() {
            let w = Process::try_new_pcb(wpid, 1, ProcessNameSnapshot::from_parts("kc7-w", ""), 10)
                .expect("worker");
            {
                let mut wg = w.lock();
                wg.tgid = leader_pid;
                wg.is_thread = true;
                // Each worker: user = 30 + 10*i, sys = 10 -> total workers user = 250, sys = 50
                let user_i = 30 + 10 * (i as u64);
                let sys_i = 10u64;
                wg.cpu_time = user_i + sys_i;
                wg.sys_ticks = sys_i as u32;
                let displaced = core::mem::replace(&mut wg.thread_group, Arc::clone(&parent_group));
                drop(wg);
                drop(displaced);
            }
            workers.push(w);
        }

        // 2-thread stopped child of leader
        let child_leader = Process::try_new_pcb(
            child_leader_pid,
            leader_pid,
            ProcessNameSnapshot::from_parts("kc7-cl", ""),
            10,
        )
        .expect("child leader");
        let child_group = {
            let mut cl = child_leader.lock();
            cl.tgid = child_leader_pid;
            cl.state = ProcessState::Stopped;
            cl.pid_ns_chain.try_reserve(1).unwrap();
            cl.pid_ns_chain
                .push_reserved(crate::pid_namespace::PidNamespaceMembership {
                    ns: crate::pid_namespace::ROOT_PID_NAMESPACE.clone(),
                    pid: child_leader_pid,
                })
                .unwrap();
            cl.cpu_time = 90;
            cl.sys_ticks = 15; // user=75, sys=15
            cl.thread_group
                .record_stop_event(crate::signal::Signal::SIGSTOP.as_u8());
            Arc::clone(&cl.thread_group)
        };
        let child_worker = Process::try_new_pcb(
            child_worker_pid,
            leader_pid,
            ProcessNameSnapshot::from_parts("kc7-cw", ""),
            10,
        )
        .expect("child worker");
        {
            let mut cw = child_worker.lock();
            cw.tgid = child_leader_pid;
            cw.is_thread = true;
            cw.state = ProcessState::Stopped;
            cw.cpu_time = 45;
            cw.sys_ticks = 5; // user=40, sys=5
            let displaced = core::mem::replace(&mut cw.thread_group, Arc::clone(&child_group));
            drop(cw);
            drop(displaced);
        }

        let prio_target = Process::try_new_pcb(
            prio_target_pid,
            1,
            ProcessNameSnapshot::from_parts("kc7-p", ""),
            10,
        )
        .expect("prio target");
        {
            let mut pt = prio_target.lock();
            pt.tgid = prio_target_pid;
            pt.nice = 4;
            pt.shared_credentials().hosted_mutate_credentials(|c| {
                c.uid = 1000;
                c.euid = 1000;
            });
        }

        let mut bystanders = alloc::vec::Vec::new();
        for &bpid in bystander_pids {
            let b = Process::try_new_pcb(bpid, 1, ProcessNameSnapshot::from_parts("kc7-b", ""), 10)
                .expect("bystander");
            {
                let mut bg = b.lock();
                bg.tgid = bpid;
                bg.cpu_time = 9999;
                bg.sys_ticks = 999;
            }
            bystanders.push((bpid, b));
        }

        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let need = pids.iter().copied().max().unwrap_or(0) + 1;
            if table.len() < need {
                let missing = need - table.len();
                table.try_reserve_exact(missing).unwrap();
                while table.len() < need {
                    table.push_reserved(None).unwrap();
                }
            }
            table[leader_pid] = Some(Arc::clone(&leader));
            for (&wpid, w) in worker_pids.iter().zip(workers.iter()) {
                table[wpid] = Some(Arc::clone(w));
                parent_group.join_member_locked(wpid);
            }
            table[child_leader_pid] = Some(Arc::clone(&child_leader));
            table[child_worker_pid] = Some(Arc::clone(&child_worker));
            child_group.join_member_locked(child_worker_pid);
            table[prio_target_pid] = Some(Arc::clone(&prio_target));
            for (bpid, b) in &bystanders {
                table[*bpid] = Some(Arc::clone(b));
            }
        }

        crate::process::set_current_pid(Some(leader_pid));
        TICKS_FALLBACK_SCANS.with(|n| n.set(0));
        super::proc::selective_wait_tests::reset_kc7_wait_telemetry();
        crate::owner_lock::reset_rwlock_write_lock_count_for_test();

        // Expected parent group totals:
        // leader(u=100,s=20) + 5 workers(u=250,s=50) + exited(u=50,s=10) = (u=400, s=80)
        // Verify NONE of the 7 operations below acquire exclusive
        // `PROCESS_TABLE.lock()` (write-lock counter stays 0) or perform a
        // full-table fallback scan across the 24 unrelated bystander PCBs.

        // 1. `sys_getrusage(RUSAGE_SELF)`
        let mut ru_buf = [0u8; core::mem::size_of::<Rusage>()];
        assert_eq!(
            sys_getrusage(RUSAGE_SELF, ru_buf.as_mut_ptr(), Some(&leader)),
            Ok(0)
        );
        assert_eq!(
            crate::owner_lock::rwlock_write_lock_count_for_test(),
            0,
            "sys_getrusage must not take PROCESS_TABLE.lock()"
        );
        let u_sec = i64::from_le_bytes(ru_buf[0..8].try_into().unwrap());
        let u_usec = i64::from_le_bytes(ru_buf[8..16].try_into().unwrap());
        let s_sec = i64::from_le_bytes(ru_buf[16..24].try_into().unwrap());
        let s_usec = i64::from_le_bytes(ru_buf[24..32].try_into().unwrap());
        assert_eq!((u_sec, u_usec), (0, 400_000));
        assert_eq!((s_sec, s_usec), (0, 80_000));

        // 2. `sys_times`
        let mut tms_buf = [0u8; core::mem::size_of::<Tms>()];
        assert!(sys_times(tms_buf.as_mut_ptr()).is_ok());
        assert_eq!(
            crate::owner_lock::rwlock_write_lock_count_for_test(),
            0,
            "sys_times must not take PROCESS_TABLE.lock()"
        );
        let tms_utime = i64::from_le_bytes(tms_buf[0..8].try_into().unwrap());
        let tms_stime = i64::from_le_bytes(tms_buf[8..16].try_into().unwrap());
        assert_eq!((tms_utime, tms_stime), (40, 8));

        // 3. `CLOCK_PROCESS_CPUTIME_ID`
        assert_eq!(
            super::time::read_clock_ns(super::time::CLOCK_PROCESS_CPUTIME_ID),
            Ok(480_000_000)
        );
        assert_eq!(
            crate::owner_lock::rwlock_write_lock_count_for_test(),
            0,
            "CLOCK_PROCESS_CPUTIME_ID must not take PROCESS_TABLE.lock()"
        );

        // 4. `sys_getpriority(PRIO_PROCESS, prio_target_pid)`
        assert_eq!(
            sys_getpriority(PRIO_PROCESS, prio_target_pid as u32, None, None),
            Ok(nice_to_getpriority(4))
        );
        assert_eq!(
            crate::owner_lock::rwlock_write_lock_count_for_test(),
            0,
            "sys_getpriority(PRIO_PROCESS, ...) must not take PROCESS_TABLE.lock()"
        );

        // 5. Multi-threaded `wait4(..., NULL)` on stopped child skips
        // `refresh_live_group` and avoids full table scans.
        let mut wstatus: i32 = 0;
        let got = super::proc::sys_wait4(
            -1,
            &mut wstatus as *mut i32,
            super::proc::WNOHANG | super::proc::WUNTRACED,
            core::ptr::null_mut(),
            Some(Arc::clone(&leader)),
        );
        assert_eq!(got, Ok(child_leader_pid));
        assert_eq!(
            wstatus,
            ((crate::signal::Signal::SIGSTOP.as_i32()) << 8) | 0x7f
        );
        assert_eq!(
            super::proc::selective_wait_tests::kc7_wait_telemetry(),
            (0, 0),
            "wait4(..., NULL) must skip refresh_live_group and avoid global table scans"
        );
        assert_eq!(
            crate::owner_lock::rwlock_write_lock_count_for_test(),
            0,
            "wait4(..., NULL) must not take PROCESS_TABLE.lock()"
        );

        // 6. Re-arm stop event and call `wait4(..., &mut rusage)`:
        // `refresh_live_group` runs exactly once, sums BOTH child threads
        // (u=75+40=115, s=15+5=20), and STILL performs 0 global table scans.
        child_group.record_stop_event(crate::signal::Signal::SIGSTOP.as_u8());
        let mut child_ru = [0u8; core::mem::size_of::<Rusage>()];
        let got2 = super::proc::sys_wait4(
            -1,
            &mut wstatus as *mut i32,
            super::proc::WNOHANG | super::proc::WUNTRACED,
            child_ru.as_mut_ptr(),
            Some(Arc::clone(&leader)),
        );
        assert_eq!(got2, Ok(child_leader_pid));
        let cu_usec = i64::from_le_bytes(child_ru[8..16].try_into().unwrap());
        let cs_usec = i64::from_le_bytes(child_ru[24..32].try_into().unwrap());
        assert_eq!((cu_usec, cs_usec), (115_000, 20_000));
        assert_eq!(
            super::proc::selective_wait_tests::kc7_wait_telemetry(),
            (1, 0),
            "wait4(..., &rusage) must refresh child group in O(M) without global table scan"
        );
        assert_eq!(
            crate::owner_lock::rwlock_write_lock_count_for_test(),
            0,
            "wait4(..., &rusage) must not take PROCESS_TABLE.lock()"
        );

        // 7. `sys_setpriority(PRIO_PROCESS, prio_target_pid, 9)` updates directly in O(1).
        assert_eq!(
            sys_setpriority(PRIO_PROCESS, prio_target_pid as u32, 9),
            Ok(0)
        );
        assert_eq!(prio_target.lock().nice, 9);

        assert_eq!(
            TICKS_FALLBACK_SCANS.with(|n| n.get()),
            0,
            "getrusage/times/CLOCK_PROCESS_CPUTIME_ID must not scan PROCESS_TABLE"
        );
        assert_eq!(
            crate::owner_lock::rwlock_write_lock_count_for_test(),
            0,
            "none of getrusage/times/CLOCK_PROCESS_CPUTIME_ID/wait4/getpriority/setpriority may take PROCESS_TABLE.lock()"
        );
    }

    /// Regression test for `kc-syscall-core-7`: `PRIO_PGRP` and `PRIO_USER`
    /// paths of both `sys_getpriority` and `sys_setpriority` scan under
    /// `PROCESS_TABLE.read()` and never take exclusive `PROCESS_TABLE.lock()`.
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    #[test]
    fn kc_syscall_core_7_prio_pgrp_and_prio_user_use_read_lock_only() {
        use crate::process::{
            current_pid, insert_process_for_test, remove_process_for_test, reserve_test_pids,
            set_current_pid, Process, ProcessArc, ProcessId, ProcessNameSnapshot,
        };

        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let [caller_pid, pgrp_a_pid, pgrp_b_pid, user_only_pid, other_pid] =
            reserve_test_pids::<5>();
        let target_pgid = caller_pid;
        let other_pgid = user_only_pid;
        const TARGET_UID: u32 = 450_071;
        const OTHER_UID: u32 = 450_072;

        let make_proc = |pid: ProcessId, pgid: ProcessId, uid: u32, nice: i32| -> ProcessArc {
            let arc =
                Process::try_new_pcb(pid, 1, ProcessNameSnapshot::from_parts("kc7-pr", ""), 10)
                    .expect("test PCB");
            {
                let mut p = arc.lock();
                p.tgid = pid;
                p.nice = nice;
                p.thread_group.set_pgid(pgid);
                p.shared_credentials().hosted_mutate_credentials(|c| {
                    c.uid = uid;
                    c.euid = uid;
                });
            }
            arc
        };

        let caller = make_proc(caller_pid, target_pgid, TARGET_UID, 5);
        let pgrp_a = make_proc(pgrp_a_pid, target_pgid, TARGET_UID, 2);
        let pgrp_b = make_proc(pgrp_b_pid, target_pgid, TARGET_UID, 7);
        let user_only = make_proc(user_only_pid, other_pgid, TARGET_UID, 1);
        let other = make_proc(other_pid, other_pgid, OTHER_UID, -5);

        struct Cleanup {
            prev_pid: Option<ProcessId>,
            entries: [(ProcessId, ProcessArc); 5],
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                set_current_pid(self.prev_pid);
                for (pid, arc) in &self.entries {
                    remove_process_for_test(*pid, arc);
                }
            }
        }

        insert_process_for_test(caller_pid, Arc::clone(&caller));
        insert_process_for_test(pgrp_a_pid, Arc::clone(&pgrp_a));
        insert_process_for_test(pgrp_b_pid, Arc::clone(&pgrp_b));
        insert_process_for_test(user_only_pid, Arc::clone(&user_only));
        insert_process_for_test(other_pid, Arc::clone(&other));

        let _cleanup = Cleanup {
            prev_pid: current_pid(),
            entries: [
                (caller_pid, Arc::clone(&caller)),
                (pgrp_a_pid, Arc::clone(&pgrp_a)),
                (pgrp_b_pid, Arc::clone(&pgrp_b)),
                (user_only_pid, Arc::clone(&user_only)),
                (other_pid, Arc::clone(&other)),
            ],
        };
        set_current_pid(Some(caller_pid));
        crate::owner_lock::reset_rwlock_write_lock_count_for_test();

        // 1. `sys_getpriority(PRIO_PGRP, 0)` and explicit `target_pgid` return
        //    the lowest nice in `target_pgid` (2), ignoring `user_only` (1) and
        //    `other` (-5), without taking `PROCESS_TABLE.lock()`.
        assert_eq!(
            sys_getpriority(PRIO_PGRP, 0, None, None),
            Ok(nice_to_getpriority(2))
        );
        assert_eq!(
            crate::owner_lock::rwlock_write_lock_count_for_test(),
            0,
            "sys_getpriority(PRIO_PGRP, 0) must not take PROCESS_TABLE.lock()"
        );
        assert_eq!(
            sys_getpriority(PRIO_PGRP, target_pgid as u32, None, None),
            Ok(nice_to_getpriority(2))
        );
        assert_eq!(
            crate::owner_lock::rwlock_write_lock_count_for_test(),
            0,
            "sys_getpriority(PRIO_PGRP, pgid) must not take PROCESS_TABLE.lock()"
        );

        // 2. `sys_setpriority(PRIO_PGRP, target_pgid, 8)` updates only members
        //    of `target_pgid` while taking only `PROCESS_TABLE.read()`.
        assert_eq!(sys_setpriority(PRIO_PGRP, target_pgid as u32, 8), Ok(0));
        assert_eq!(
            crate::owner_lock::rwlock_write_lock_count_for_test(),
            0,
            "sys_setpriority(PRIO_PGRP, ...) must not take PROCESS_TABLE.lock()"
        );
        assert_eq!(caller.lock().nice, 8);
        assert_eq!(pgrp_a.lock().nice, 8);
        assert_eq!(pgrp_b.lock().nice, 8);
        assert_eq!(user_only.lock().nice, 1);
        assert_eq!(other.lock().nice, -5);

        // 3. `sys_getpriority(PRIO_USER, 0)` and explicit `TARGET_UID` return
        //    the lowest nice owned by `TARGET_UID` (`user_only`, nice=1),
        //    ignoring `other` (-5), without taking `PROCESS_TABLE.lock()`.
        assert_eq!(
            sys_getpriority(PRIO_USER, 0, None, None),
            Ok(nice_to_getpriority(1))
        );
        assert_eq!(
            crate::owner_lock::rwlock_write_lock_count_for_test(),
            0,
            "sys_getpriority(PRIO_USER, 0) must not take PROCESS_TABLE.lock()"
        );
        assert_eq!(
            sys_getpriority(PRIO_USER, TARGET_UID, None, None),
            Ok(nice_to_getpriority(1))
        );
        assert_eq!(
            crate::owner_lock::rwlock_write_lock_count_for_test(),
            0,
            "sys_getpriority(PRIO_USER, uid) must not take PROCESS_TABLE.lock()"
        );

        // 4. `sys_setpriority(PRIO_USER, TARGET_UID, 11)` updates all tasks
        //    owned by `TARGET_UID` (including `user_only` in `other_pgid`),
        //    leaves `other` untouched, and never takes `PROCESS_TABLE.lock()`.
        assert_eq!(sys_setpriority(PRIO_USER, TARGET_UID, 11), Ok(0));
        assert_eq!(
            crate::owner_lock::rwlock_write_lock_count_for_test(),
            0,
            "sys_setpriority(PRIO_USER, ...) must not take PROCESS_TABLE.lock()"
        );
        assert_eq!(caller.lock().nice, 11);
        assert_eq!(pgrp_a.lock().nice, 11);
        assert_eq!(pgrp_b.lock().nice, 11);
        assert_eq!(user_only.lock().nice, 11);
        assert_eq!(other.lock().nice, -5);

        assert_eq!(
            sys_getpriority(PRIO_USER, TARGET_UID, None, None),
            Ok(nice_to_getpriority(11))
        );
        assert_eq!(
            crate::owner_lock::rwlock_write_lock_count_for_test(),
            0,
            "final sys_getpriority(PRIO_USER, ...) must not take PROCESS_TABLE.lock()"
        );
    }
}
