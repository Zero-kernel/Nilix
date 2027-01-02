//! Syscall family module: `proc` (split from monolithic `syscall.rs`, N2.0a).

use super::*;

// ============================================================================
// 进程管理系统调用
// ============================================================================

/// sys_exit - 终止当前进程
pub(super) fn sys_exit(exit_code: i32) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1090); // sys_exit entry
    }

    if let Some(pid) = current_pid() {
        // Removed duplicate hook_task_exit() call.
        // terminate_process() is the sole call site for the LSM exit hook,
        // preventing double-fire in audit logs.
        // Keep abnormal exits always logged; downgrade routine non-init clean
        // exits to Debug to eliminate IRQ-masked global serial spinlock
        // contention on thread-churn bursts.
        // For PID 1, always use a non-canonical diagnostic here so
        // `terminate_process()`'s last-live `is_pid1_group_exit` branch is the
        // sole emitter of `Process 1 terminated with exit code <N>` matching
        // `CI-EXIT pid=1 code=<N>` regardless of multithreaded SMP exit order.
        if pid == 1 {
            klog!(Debug, "Thread group 1 leader called exit({})", exit_code);
        } else if crate::process::should_klog_process_exit_always(pid, exit_code) {
            klog_always!("Process {} exited with code {}", pid, exit_code);
        } else {
            klog!(Debug, "Process {} exited with code {}", pid, exit_code);
        }

        // Use centralized terminate_self_and_halt() which disables
        // interrupts and switches to boot CR3 before halting.
        terminate_self_and_halt(pid, exit_code);
    } else {
        Err(SyscallError::ESRCH)
    }
}

/// sys_exit_group - 终止进程组
///
/// Properly terminates all threads sharing the same tgid.
///
/// Cross-CPU safe termination. Sibling threads that may be running
/// on other CPUs are NOT terminated directly (which would cause UAF on their
/// kernel stack, FPU state, and cgroup accounting). Instead, a pending-kill
/// flag is set and the sibling self-terminates at the next syscall return.
/// The calling thread terminates itself directly (same-CPU, always safe).
pub(super) fn sys_exit_group(exit_code: i32) -> SyscallResult {
    if let Some(pid) = current_pid() {
        // Determine our thread group ID and publish the group-exiting flag.
        let (tgid, group_exit_token) = {
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let proc = proc_arc.lock();
            // Publish thread-group "exiting" flag before marking
            // siblings. This prevents concurrent sys_clone(CLONE_THREAD) from
            // slipping in between this point and the atomic marking scan below.
            proc.thread_group
                .exiting
                .store(true, core::sync::atomic::Ordering::Release);
            (proc.tgid, Arc::clone(&proc.thread_group))
        };

        // Atomically mark all siblings under PROCESS_TABLE lock.
        // This prevents a concurrent sys_clone(CLONE_THREAD) from creating a
        // new thread that escapes the exit_group scan. The old snapshot-then-mark
        // pattern had a TOCTOU window where new threads could be created between
        // the snapshot and the marking loop.
        let marked = crate::process::request_exit_group_atomic(pid, &group_exit_token, exit_code);

        // Removed duplicate hook_task_exit() call.
        // terminate_process() is the sole call site for the LSM exit hook.
        // Now terminate ourselves directly (same CPU, always safe).
        kprintln!(
            "Process {} (tgid={}) exit_group with code {} ({} sibling task(s) marked for exit)",
            pid,
            tgid,
            exit_code,
            marked
        );

        // The no-return tail does not run stack-local destructors.
        drop(group_exit_token);

        // Use centralized terminate_self_and_halt().
        terminate_self_and_halt(pid, exit_code);
    } else {
        Err(SyscallError::ESRCH)
    }
}

/// sys_fork - 创建子进程
///
/// Warns (debug) when fork is called from a multi-threaded process.
/// POSIX specifies that fork() in a multi-threaded process only duplicates the
/// calling thread, but shared resources (mutexes, file locks) may be in
/// inconsistent states in the child.
pub(super) fn sys_fork(entry_proc: Option<&ProcessArc>) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1070); // sys_fork entry
    }

    // Warn (debug builds only) when fork is called from a
    // multi-threaded process. Uses the O(1) thread_group member count instead
    // of snapshotting PROCESS_TABLE and locking every foreign PCB.
    #[cfg(debug_assertions)]
    {
        // On-demand syscall FPU materialization BEFORE acquiring any PCB lock.
        materialize_current_syscall_fpu();

        let parent_pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let parent_arc = match entry_proc {
            Some(arc) => arc.clone(),
            None => get_process(parent_pid).ok_or(SyscallError::ESRCH)?,
        };
        let sibling_count = {
            let parent = parent_arc.lock();
            if parent.pid == parent.tgid {
                parent.thread_group.members().saturating_sub(1)
            } else {
                0
            }
        };
        if sibling_count > 0 {
            kprintln!(
                "WARNING: fork() called from multi-threaded process (pid={}, {} active threads). \
                 Child may deadlock on inherited locked mutexes.",
                parent_pid,
                sibling_count
            );
        }
    }

    // Linux sched_fork rejects fork() by a SCHED_DEADLINE task without
    // SCHED_RESET_ON_FORK with EAGAIN.
    {
        let parent_arc = match entry_proc {
            Some(arc) => Some(arc.clone()),
            None => current_pid().and_then(get_process),
        };
        if let Some(parent_arc) = parent_arc {
            let p = parent_arc.lock();
            if p.sched_policy == 6 && !p.sched_reset_on_fork {
                return Err(SyscallError::EAGAIN);
            }
            if p.seccomp_installing || p.thread_group.is_seccomp_installing() {
                return Err(SyscallError::EAGAIN);
            }
        }
    }

    // 调用真正的 fork 实现（包含 COW 支持），复用 syscall 入口已持有的父进程 Arc
    let fork_res = match entry_proc {
        Some(parent_arc) => crate::fork::sys_fork_with_parent_ex(parent_arc.clone()),
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let parent_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            crate::fork::sys_fork_with_parent_ex(parent_arc)
        }
    };
    match fork_res {
        Ok((_child_pid, parent_view_pid, ptrace_plan)) => {
            // LSM authorization and namespace-local PID translation
            // were completed during fork PREPARE, before parent PTE commit.  The
            // low-level transaction has already published the runnable child;
            // deliver any parent-side `PTRACE_EVENT_FORK` stop outside all locks.
            if let Some(parent_pid) = current_pid() {
                super::ptrace::deliver_ptrace_clone_event(parent_pid, ptrace_plan.clone());
            }
            Ok(parent_view_pid)
        }
        Err(e) => {
            // Map ForkError to appropriate syscall error
            use crate::fork::ForkError;
            match e {
                ForkError::ParentKilled => Err(SyscallError::EINTR),
                ForkError::CgroupPidsLimitExceeded
                | ForkError::NprocLimitExceeded
                | ForkError::CgroupFilesLimitExceeded
                | ForkError::CgroupKilled
                | ForkError::MmapTransientState
                | ForkError::CredentialBusy
                | ForkError::SchedulerAdmissionFailed => Err(SyscallError::EAGAIN),
                ForkError::SecurityDenied => Err(SyscallError::EPERM),
                ForkError::NamespaceTranslationFailed
                | ForkError::InvalidUserFrame
                | ForkError::InvalidChildTid => Err(SyscallError::EFAULT),
                _ => Err(SyscallError::ENOMEM),
            }
        }
    }
}

// ============================================================================
// Clone Flags (Linux x86_64 ABI)
// ============================================================================

/// 共享虚拟内存空间
pub(super) const CLONE_VM: u64 = 0x0000_0100;
/// 共享文件系统信息
pub(super) const CLONE_FS: u64 = 0x0000_0200;
/// 共享文件描述符表
pub(super) const CLONE_FILES: u64 = 0x0000_0400;
/// 共享信号处理器
pub(super) const CLONE_SIGHAND: u64 = 0x0000_0800;
/// N4: Parent suspends until child calls `execve` or exits (required by glibc `posix_spawn`).
pub(super) const CLONE_VFORK: u64 = 0x0000_4000;
/// Low 8 bits of `clone(2)` flags: exit signal sent to parent (`0` or `SIGCHLD = 17`).
pub(super) const CLONE_CSIGNAL_MASK: u64 = 0x0000_00FF;
pub(super) const CLONE_EXIT_SIGCHLD: u64 = 17;
/// 加入同一线程组
pub(super) const CLONE_THREAD: u64 = 0x0001_0000;
/// Share System V semaphore undo state. This kernel has no SysV semaphores,
/// so there is no undo list to share; accepted for musl's pthread_create.
pub(super) const CLONE_SYSVSEM: u64 = 0x0004_0000;
/// Legacy flag, ignored by Linux since 2.6; musl still passes it.
pub(super) const CLONE_DETACHED: u64 = 0x0040_0000;
/// 设置 TLS
pub(super) const CLONE_SETTLS: u64 = 0x0008_0000;
/// 在父进程写入子 TID
pub(super) const CLONE_PARENT_SETTID: u64 = 0x0010_0000;
/// 子进程退出时清除 TID 并唤醒 futex
pub(super) const CLONE_CHILD_CLEARTID: u64 = 0x0020_0000;
/// 在子进程写入 TID
pub(super) const CLONE_CHILD_SETTID: u64 = 0x0100_0000;
/// Create a new PID namespace for the child
pub(super) const CLONE_NEWPID: u64 = 0x2000_0000;
/// Create a new mount namespace for the child
pub(super) const CLONE_NEWNS: u64 = 0x0002_0000;
/// Create a new IPC namespace for the child
pub(super) const CLONE_NEWIPC: u64 = crate::CLONE_NEWIPC;
/// Create a new network namespace for the child
pub(super) const CLONE_NEWNET: u64 = crate::CLONE_NEWNET;
/// Create a new user namespace for the child
/// NOTE: Unlike other namespaces, CLONE_NEWUSER does NOT require CAP_SYS_ADMIN or root.
/// This is intentional to enable unprivileged container creation.
pub(super) const CLONE_NEWUSER: u64 = crate::CLONE_NEWUSER;
/// Create a new UTS namespace for the child
pub(super) const CLONE_NEWUTS: u64 = crate::CLONE_NEWUTS;
/// Create a new cgroup namespace for the child
pub(super) const CLONE_NEWCGROUP: u64 = crate::CLONE_NEWCGROUP;

// Bitmask of flags incompatible with non-CLONE_VM fork path.
// Fork creates an independent child with COW address space, independent
// fd_table/TLS state, optional `CLONE_CHILD_SETTID`/`CLONE_CHILD_CLEARTID`
// (glibc `_Fork()`), optional `CLONE_PARENT_SETTID`, optional alternate stack,
// and full `CLONE_NEW*` namespace isolation (container runtimes `crun`/`runc`/
// `unshare -f`). Sharing flags (`CLONE_FS`/`FILES`/`SIGHAND`), `CLONE_SETTLS`,
// `CLONE_VFORK`, and `CLONE_THREAD` remain rejected with `EINVAL`.
pub(super) const NON_VM_INCOMPATIBLE: u64 =
    CLONE_SETTLS | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_VFORK | CLONE_THREAD;

const CLONE_NEW_ALL: u64 = CLONE_NEWNS
    | CLONE_NEWUTS
    | CLONE_NEWCGROUP
    | CLONE_NEWIPC
    | CLONE_NEWNET
    | CLONE_NEWUSER
    | CLONE_NEWPID;

/// step 7: thread groups (CLONE_SIGHAND|CLONE_THREAD, which
/// sys_clone requires to come with CLONE_VM) plus CLONE_FS and, inside a thread
/// group only, CLONE_FILES sharing. Enabled by default on 2026-10-20 once every
/// known thread-group gap was closed (design: gap-5-slice4-thread-group-design.md).
pub(super) const SUPPORTED_CLONE_FLAGS: u64 = BASE_CLONE_FLAGS
    | CLONE_SIGHAND
    | CLONE_THREAD
    | CLONE_FS
    | CLONE_FILES
    | CLONE_SYSVSEM
    | CLONE_DETACHED;

pub(super) const CLONE_PIDFD: u64 = 0x0000_1000;
/// Continue tracing the child under the parent's ptrace tracer.
pub(super) const CLONE_PTRACE: u64 = 0x0000_2000;
pub(super) const CLONE_PARENT: u64 = 0x0000_8000;
/// Prevent a tracer from forcing `CLONE_PTRACE` or `PTRACE_EVENT_{FORK,VFORK,CLONE}` on this child.
pub(super) const CLONE_UNTRACED: u64 = 0x0080_0000;
/// Reset all caught signal handlers to `SIG_DFL` in the child while preserving `SIG_IGN`.
pub(super) const CLONE_CLEAR_SIGHAND: u64 = 0x1_0000_0000;
/// Create the child directly inside the cgroup v2 referenced by `CloneArgs::cgroup`.
pub(super) const CLONE_INTO_CGROUP: u64 = 0x2_0000_0000;

const CAP_CHECKPOINT_RESTORE: u32 = 40;
const MAX_SET_TID_DEPTH: usize = crate::pid_namespace::MAX_PID_NS_LEVEL as usize + 1;

pub(super) const BASE_CLONE_FLAGS: u64 = CLONE_VM
    | CLONE_PIDFD
    | CLONE_PTRACE
    | CLONE_VFORK
    | CLONE_PARENT
    | CLONE_UNTRACED
    | CLONE_SETTLS
    | CLONE_PARENT_SETTID
    | CLONE_CHILD_CLEARTID
    | CLONE_CHILD_SETTID
    | CLONE_NEWPID
    | CLONE_NEWNS
    | CLONE_NEWUTS
    | CLONE_NEWCGROUP
    | CLONE_NEWIPC
    | CLONE_NEWNET
    | CLONE_NEWUSER;

#[inline]
pub(super) fn clone_flags_supported(flags: u64) -> bool {
    let exit_sig = flags & CLONE_CSIGNAL_MASK;
    let sig_ok = exit_sig == 0 || exit_sig == CLONE_EXIT_SIGCHLD;
    let high_flags = flags & !CLONE_CSIGNAL_MASK;
    sig_ok && (high_flags & !SUPPORTED_CLONE_FLAGS == 0)
}

#[inline]
fn clone3_flags_supported(flags: u64) -> bool {
    let exit_sig = flags & CLONE_CSIGNAL_MASK;
    let sig_ok = exit_sig == 0 || exit_sig == CLONE_EXIT_SIGCHLD;
    let high_flags = flags & !CLONE_CSIGNAL_MASK;
    sig_ok && (high_flags & !(SUPPORTED_CLONE_FLAGS | CLONE_CLEAR_SIGHAND | CLONE_INTO_CGROUP) == 0)
}

/// N4: Linux `copy_process` rule for `sigaltstack` inheritance across `clone(2)`:
/// `CLONE_VM` without `CLONE_VFORK` disables the child's alternate signal stack,
/// whereas `CLONE_VM | CLONE_VFORK` (and non-`CLONE_VM` fork) inherits it.
#[inline]
pub(super) const fn child_sigaltstack_for_clone(
    flags: u64,
    parent_sigaltstack: crate::signal::SigAltStack,
) -> crate::signal::SigAltStack {
    if flags & CLONE_VM != 0 && flags & CLONE_VFORK == 0 {
        crate::signal::SigAltStack::disabled()
    } else {
        parent_sigaltstack
    }
}

/// Check the pair actually restored by switch_to_user, including vfork's
/// inherited stack and any ptrace overlay on the syscall return address.
fn clone_user_return(rip: u64, inherited_rsp: u64, stack: u64) -> Result<u64, SyscallError> {
    let rsp = if stack == 0 { inherited_rsp } else { stack };
    if rip >= USER_SPACE_TOP as u64 || rsp >= USER_SPACE_TOP as u64 {
        return Err(SyscallError::EFAULT);
    }
    Ok(rsp)
}

#[cfg(test)]
mod clone_contract_tests {
    use super::*;

    #[test]
    fn clone_checks_effective_user_return_before_publication() {
        let top = USER_SPACE_TOP as u64;
        assert_eq!(clone_user_return(top - 1, top - 1, 0), Ok(top - 1));
        assert_eq!(clone_user_return(1, top, 0), Err(SyscallError::EFAULT));
        assert_eq!(clone_user_return(1, top, 4096), Ok(4096));
        assert_eq!(clone_user_return(top, 1, 4096), Err(SyscallError::EFAULT));
        assert_eq!(clone_user_return(1, 1, u64::MAX), Err(SyscallError::EFAULT));
    }

    #[test]
    fn thread_sharing_flags_are_supported_and_others_fail_closed() {
        assert!(clone_flags_supported(
            CLONE_VM | CLONE_SIGHAND | CLONE_THREAD | CLONE_FS | CLONE_FILES
        ));
        assert!(clone_flags_supported(CLONE_VM | CLONE_SETTLS));
        assert!(clone_flags_supported(
            CLONE_VM | CLONE_VFORK | CLONE_EXIT_SIGCHLD
        ));
        assert!(clone_flags_supported(CLONE_EXIT_SIGCHLD));
        assert!(clone_flags_supported(CLONE_PARENT | CLONE_EXIT_SIGCHLD));
        assert!(clone_flags_supported(CLONE_PTRACE | CLONE_EXIT_SIGCHLD));
        assert!(clone_flags_supported(CLONE_UNTRACED | CLONE_EXIT_SIGCHLD));
        // Unsupported flags (e.g. CLONE_IO) and unsupported exit signals stay outside the set.
        for flag in [0x8000_0000, 9] {
            assert!(!clone_flags_supported(CLONE_VM | flag));
        }
    }

    #[test]
    fn clone_vfork_inherits_sigaltstack_while_plain_clone_vm_disables() {
        let active = crate::signal::SigAltStack {
            sp: 0x0000_7000_1000,
            size: 16 * 1024,
            flags: 0,
        };
        assert_eq!(
            child_sigaltstack_for_clone(CLONE_VM | CLONE_VFORK | CLONE_EXIT_SIGCHLD, active),
            active
        );
        assert_eq!(
            child_sigaltstack_for_clone(CLONE_EXIT_SIGCHLD, active),
            active
        );
        assert_eq!(
            child_sigaltstack_for_clone(CLONE_VM | CLONE_EXIT_SIGCHLD, active),
            crate::signal::SigAltStack::disabled()
        );
        assert_eq!(
            child_sigaltstack_for_clone(CLONE_VM | CLONE_THREAD | CLONE_SIGHAND, active),
            crate::signal::SigAltStack::disabled()
        );
    }

    #[test]
    fn clone3_args_validation_contract() {
        // Basic fork-like clone3 with SIGCHLD.
        let fork_args = CloneArgs {
            flags: 0,
            exit_signal: CLONE_EXIT_SIGCHLD,
            ..Default::default()
        };
        assert_eq!(
            validate_clone3_args(&fork_args),
            Ok((CLONE_EXIT_SIGCHLD, 0))
        );

        // Threaded clone3 with explicit stack base + size computes stack top.
        let thread_args = CloneArgs {
            flags: CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD | CLONE_SETTLS,
            exit_signal: 0,
            stack: 0x0000_7000_0000,
            stack_size: 0x1_0000,
            tls: 0x0000_7001_0000,
            ..Default::default()
        };
        assert_eq!(
            validate_clone3_args(&thread_args),
            Ok((thread_args.flags, 0x0000_7001_0000))
        );

        // CSIGNAL in flags is forbidden in clone3.
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                flags: CLONE_EXIT_SIGCHLD,
                ..Default::default()
            }),
            Err(SyscallError::EINVAL)
        );
        // CLONE_DETACHED is forbidden in clone3 (unlike legacy clone).
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                flags: CLONE_VM | CLONE_DETACHED,
                ..Default::default()
            }),
            Err(SyscallError::EINVAL)
        );
        // exit_signal != 0 with CLONE_THREAD is forbidden.
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                flags: CLONE_VM | CLONE_SIGHAND | CLONE_THREAD,
                exit_signal: CLONE_EXIT_SIGCHLD,
                ..Default::default()
            }),
            Err(SyscallError::EINVAL)
        );
        // Mismatched stack / stack_size is forbidden.
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                stack: 0x0000_7000_0000,
                stack_size: 0,
                ..Default::default()
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                stack: 0,
                stack_size: 4096,
                ..Default::default()
            }),
            Err(SyscallError::EINVAL)
        );
        // glibc 2.34+ pthread_create populates `pidfd` even when CLONE_PIDFD is
        // clear; Linux ignores `pidfd`/`cgroup` unless their flag bit is set.
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                flags: CLONE_VM
                    | CLONE_FS
                    | CLONE_FILES
                    | CLONE_SIGHAND
                    | CLONE_THREAD
                    | CLONE_SYSVSEM
                    | CLONE_SETTLS
                    | CLONE_PARENT_SETTID
                    | CLONE_CHILD_CLEARTID,
                pidfd: 0x0000_7000_02d0,
                child_tid: 0x0000_7000_0628,
                parent_tid: 0x0000_7000_02d0,
                stack: 0x0000_7000_0000,
                stack_size: 0x10_0000,
                tls: 0x0000_7000_0000,
                ..Default::default()
            }),
            Ok((
                CLONE_VM
                    | CLONE_FS
                    | CLONE_FILES
                    | CLONE_SIGHAND
                    | CLONE_THREAD
                    | CLONE_SYSVSEM
                    | CLONE_SETTLS
                    | CLONE_PARENT_SETTID
                    | CLONE_CHILD_CLEARTID,
                0x0000_7010_0000
            ))
        );
        // Unsupported exit_signal > 64 or set_tid fails closed.
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                exit_signal: 65,
                ..Default::default()
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                set_tid_size: 1,
                ..Default::default()
            }),
            Err(SyscallError::EINVAL)
        );
    }

    #[test]
    fn non_vm_fork_allows_glibc_child_tid_flags_and_rejects_others() {
        // glibc `_Fork()` invokes clone(CLONE_CHILD_SETTID | CLONE_CHILD_CLEARTID | SIGCHLD).
        let glibc_fork_flags = CLONE_CHILD_SETTID | CLONE_CHILD_CLEARTID | CLONE_EXIT_SIGCHLD;
        assert!(clone_flags_supported(glibc_fork_flags));
        assert_eq!(glibc_fork_flags & NON_VM_INCOMPATIBLE, 0);
        // Container runtimes (`crun`/`runc`/`unshare -f`) pass `CLONE_NEW*` without `CLONE_VM`.
        for flag in [
            CLONE_NEWNS,
            CLONE_NEWPID,
            CLONE_NEWUSER,
            CLONE_NEWIPC,
            CLONE_NEWUTS,
            CLONE_NEWNET,
            CLONE_NEWCGROUP,
            CLONE_PARENT_SETTID,
        ] {
            assert_eq!(flag & NON_VM_INCOMPATIBLE, 0);
        }
        // Unsupported non-VM flags must remain rejected.
        for flag in [
            CLONE_SETTLS,
            CLONE_FS,
            CLONE_FILES,
            CLONE_SIGHAND,
            CLONE_VFORK,
            CLONE_THREAD,
        ] {
            assert_ne!(flag & NON_VM_INCOMPATIBLE, 0);
        }
    }

    #[test]
    fn clone_parent_supported_without_vm_and_rejected_with_exit_signal_in_clone3() {
        assert!(clone_flags_supported(CLONE_PARENT | CLONE_EXIT_SIGCHLD));
        assert_eq!(CLONE_PARENT & NON_VM_INCOMPATIBLE, 0);
        // clone3 forbids exit_signal != 0 alongside CLONE_PARENT (Linux kernel/fork.c).
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                flags: CLONE_PARENT,
                exit_signal: 17,
                ..Default::default()
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                flags: CLONE_PARENT,
                exit_signal: 0,
                ..Default::default()
            }),
            Ok((CLONE_PARENT, 0))
        );
    }

    #[test]
    fn clone3_pidfd_clear_sighand_into_cgroup_and_set_tid_contract() {
        // 1. CLONE_PIDFD: valid with non-null canonical ptr; forbidden with CLONE_THREAD or null ptr.
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                flags: CLONE_PIDFD,
                pidfd: 0x0000_7000_1000,
                exit_signal: CLONE_EXIT_SIGCHLD,
                ..Default::default()
            }),
            Ok((CLONE_PIDFD | CLONE_EXIT_SIGCHLD, 0))
        );
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                flags: CLONE_PIDFD,
                pidfd: 0,
                ..Default::default()
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                flags: CLONE_PIDFD | CLONE_VM | CLONE_SIGHAND | CLONE_THREAD,
                pidfd: 0x0000_7000_1000,
                stack: 0x0000_7000_0000,
                stack_size: 4096,
                ..Default::default()
            }),
            Err(SyscallError::EINVAL)
        );

        // 2. CLONE_CLEAR_SIGHAND: allowed without CLONE_SIGHAND; forbidden with CLONE_SIGHAND/THREAD.
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                flags: CLONE_CLEAR_SIGHAND,
                exit_signal: CLONE_EXIT_SIGCHLD,
                ..Default::default()
            }),
            Ok((CLONE_CLEAR_SIGHAND | CLONE_EXIT_SIGCHLD, 0))
        );
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                flags: CLONE_CLEAR_SIGHAND | CLONE_VM | CLONE_SIGHAND,
                ..Default::default()
            }),
            Err(SyscallError::EINVAL)
        );

        // 3. CLONE_INTO_CGROUP: accepts valid FD <= i32::MAX, rejects overflow.
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                flags: CLONE_INTO_CGROUP,
                cgroup: 5,
                exit_signal: CLONE_EXIT_SIGCHLD,
                ..Default::default()
            }),
            Ok((CLONE_INTO_CGROUP | CLONE_EXIT_SIGCHLD, 0))
        );
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                flags: CLONE_INTO_CGROUP,
                cgroup: (i32::MAX as u64) + 1,
                ..Default::default()
            }),
            Err(SyscallError::EINVAL)
        );

        // 4. set_tid / set_tid_size validation.
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                set_tid: 0x0000_7000_2000,
                set_tid_size: 2,
                exit_signal: CLONE_EXIT_SIGCHLD,
                ..Default::default()
            }),
            Ok((CLONE_EXIT_SIGCHLD, 0))
        );
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                set_tid: 0x0000_7000_2000,
                set_tid_size: 0,
                ..Default::default()
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_clone3_args(&CloneArgs {
                set_tid: 0x0000_7000_2000,
                set_tid_size: (MAX_SET_TID_DEPTH + 1) as u64,
                ..Default::default()
            }),
            Err(SyscallError::EINVAL)
        );

        // 5. SignalTable::copy_from_clearing_handlers resets custom handlers to SIG_DFL
        //    and clears flags/restorer/mask on ALL signals while preserving SIG_IGN.
        let src = crate::signal::SignalTable::new();
        let dst = crate::signal::SignalTable::new();
        let sigint_idx = 1usize; // SIGINT (2) - 1
        let sigterm_idx = 14usize; // SIGTERM (15) - 1
        let sigchld_idx = 16usize; // SIGCHLD (17) - 1
        let ign_act = crate::signal::SigAction {
            handler: crate::signal::SIG_IGN,
            flags: 0x1000,
            restorer: 0x0000_4000_9999,
            mask: 0x55,
        };
        let _ = src.replace(
            sigint_idx,
            crate::signal::SigAction {
                handler: 0x0000_4000_1234,
                flags: 0x4,
                restorer: 0x0000_4000_8888,
                mask: 0xAA,
            },
        );
        let _ = src.replace(sigterm_idx, ign_act);
        let _ = src.replace(
            sigchld_idx,
            crate::signal::SigAction {
                handler: crate::signal::SIG_DFL,
                flags: 0x1, // SA_NOCLDSTOP
                restorer: 0,
                mask: 0x3,
            },
        );
        dst.copy_from_clearing_handlers(&src, false);
        assert_eq!(
            dst.get(sigint_idx),
            crate::signal::SigAction::default_action()
        );
        assert_eq!(dst.get(sigterm_idx).handler, crate::signal::SIG_IGN);
        assert_eq!(dst.get(sigterm_idx).flags, 0);
        assert_eq!(dst.get(sigterm_idx).restorer, 0);
        assert_eq!(dst.get(sigterm_idx).mask, 0);
        assert_eq!(
            dst.get(sigchld_idx),
            crate::signal::SigAction::default_action()
        );
        assert!(!dst.has_custom_handler());

        // 6. PidNamespace::assign_pid_chain_with_requested enforces init PID 1 on a
        //    brand-new PID namespace, rejects explicit 0, honors explicit set_tid,
        //    rejects duplicate slots with PidAlreadyExists, and auto-alloc skips reserved PIDs.
        assert_eq!(MAX_SET_TID_DEPTH, 33);
        mm::publish_heap_budgets();
        let child_ns = crate::pid_namespace::PidNamespace::new_child(
            crate::pid_namespace::ROOT_PID_NAMESPACE.clone(),
        )
        .expect("child pid ns");
        assert_eq!(
            crate::pid_namespace::assign_pid_chain_with_requested(
                Arc::clone(&child_ns),
                12_000,
                &[5],
            )
            .err(),
            Some(crate::pid_namespace::PidNamespaceError::InvalidPid)
        );
        assert_eq!(
            crate::pid_namespace::assign_pid_chain_with_requested(
                Arc::clone(&child_ns),
                12_000,
                &[0],
            )
            .err(),
            Some(crate::pid_namespace::PidNamespaceError::InvalidPid)
        );
        assert_eq!(
            crate::pid_namespace::assign_pid_chain_with_requested(
                crate::pid_namespace::ROOT_PID_NAMESPACE.clone(),
                12_000,
                &[0],
            )
            .err(),
            Some(crate::pid_namespace::PidNamespaceError::InvalidPid)
        );
        let chain1 = crate::pid_namespace::assign_pid_chain_with_requested(
            Arc::clone(&child_ns),
            12_001,
            &[1],
        )
        .expect("assign init pid 1");
        assert_eq!(chain1.last().unwrap().pid, 1);
        let chain2 = crate::pid_namespace::assign_pid_chain_with_requested(
            Arc::clone(&child_ns),
            12_002,
            &[2],
        )
        .expect("assign explicit pid 2");
        assert_eq!(chain2.last().unwrap().pid, 2);
        // Duplicate requested PID must fail with PidAlreadyExists.
        assert_eq!(
            crate::pid_namespace::assign_pid_chain_with_requested(
                Arc::clone(&child_ns),
                12_003,
                &[2],
            )
            .err(),
            Some(crate::pid_namespace::PidNamespaceError::PidAlreadyExists)
        );
        // Reserve PID 3 explicitly, then verify normal auto-alloc skips 3 and assigns 4!
        let chain3 = crate::pid_namespace::assign_pid_chain_with_requested(
            Arc::clone(&child_ns),
            12_003,
            &[3],
        )
        .expect("assign explicit pid 3");
        assert_eq!(chain3.last().unwrap().pid, 3);
        let chain4 =
            crate::pid_namespace::assign_pid_chain(Arc::clone(&child_ns), 12_004).expect("auto");
        assert_eq!(chain4.last().unwrap().pid, 4);
        crate::pid_namespace::detach_pid_chain(&chain4, 12_004);
        crate::pid_namespace::detach_pid_chain(&chain3, 12_003);
        crate::pid_namespace::detach_pid_chain(&chain2, 12_002);
        crate::pid_namespace::detach_pid_chain(&chain1, 12_001);
    }

    #[test]
    fn clone_with_extra_unpriv_child_userns_namespace_permission_gates() {
        let _cpu_ctx = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let [pid] = crate::process::reserve_test_pids::<1>();
        let proc_arc = crate::process::Process::try_new_pcb(
            pid,
            1,
            crate::process::ProcessNameSnapshot::from_parts("clone-userns", ""),
            120,
        )
        .expect("caller pcb");
        let child_user_ns = crate::user_namespace::UserNamespace::new_child(
            crate::user_namespace::ROOT_USER_NAMESPACE.clone(),
        )
        .expect("child user_ns");
        let creds_arc = {
            let mut p = proc_arc.lock();
            p.user_ns = Arc::clone(&child_user_ns);
            p.shared_credentials()
        };
        crate::process::insert_process_for_test(pid, Arc::clone(&proc_arc));
        struct Cleanup {
            pid: ProcessId,
            saved_pid: Option<ProcessId>,
            proc_arc: ProcessArc,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.saved_pid);
                crate::process::remove_process_for_test(self.pid, &self.proc_arc);
            }
        }
        let _cleanup = Cleanup {
            pid,
            saved_pid: current_pid(),
            proc_arc: Arc::clone(&proc_arc),
        };
        crate::process::set_current_pid(Some(pid));

        let set_caps = |cap_eff: u64| {
            creds_arc.hosted_mutate_credentials(|c| {
                c.uid = 1000;
                c.euid = 1000;
                c.suid = 1000;
                c.fsuid = 1000;
                c.gid = 1000;
                c.egid = 1000;
                c.sgid = 1000;
                c.fsgid = 1000;
                c.cap_effective = cap_eff;
                c.cap_permitted = cap_eff;
            });
        };

        let ns_flags = [
            CLONE_NEWPID,
            CLONE_NEWNS,
            CLONE_NEWIPC,
            CLONE_NEWNET,
            CLONE_NEWUTS,
            CLONE_NEWCGROUP,
            CLONE_NEWPID
                | CLONE_NEWNS
                | CLONE_NEWIPC
                | CLONE_NEWNET
                | CLONE_NEWUTS
                | CLONE_NEWCGROUP,
        ];

        // 1. Unprivileged caller in child user_ns WITH CAP_SYS_ADMIN passes all
        //    six namespace permission gates (reaches post-gate CLONE_PIDFD null-ptr EINVAL).
        set_caps(1u64 << crate::process::CAP_SYS_ADMIN);
        assert!(!ns::caller_has_root_ns_admin());
        assert!(ns::caller_has_current_ns_admin());
        for &flag in &ns_flags {
            assert_eq!(
                sys_clone_with_extra(
                    flag | CLONE_PIDFD,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    0,
                    Some(&proc_arc),
                    CloneExtraArgs::default(),
                ),
                Err(SyscallError::EINVAL),
                "child userns with CAP_SYS_ADMIN must pass permission gate for flags={flag:#x}"
            );
        }

        // 2. Dropping CAP_SYS_ADMIN causes EVERY namespace flag to fail with EPERM.
        set_caps(0);
        assert!(!ns::caller_has_current_ns_admin());
        for &flag in &ns_flags {
            assert_eq!(
                sys_clone_with_extra(
                    flag | CLONE_PIDFD,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    0,
                    Some(&proc_arc),
                    CloneExtraArgs::default(),
                ),
                Err(SyscallError::EPERM),
                "child userns without CAP_SYS_ADMIN must fail EPERM for flags={flag:#x}"
            );
            // Combining with CLONE_NEWUSER defers the check (passes gate -> EINVAL).
            assert_eq!(
                sys_clone_with_extra(
                    CLONE_NEWUSER | flag | CLONE_PIDFD,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    0,
                    Some(&proc_arc),
                    CloneExtraArgs::default(),
                ),
                Err(SyscallError::EINVAL),
                "CLONE_NEWUSER | {flag:#x} must pass permission gate without CAP_SYS_ADMIN"
            );
        }
    }
}

/// Validate Linux `clone3(2)` `CloneArgs` and lower into `(combined_flags, stack_top)`.
pub(super) fn validate_clone3_args(args: &CloneArgs) -> Result<(u64, u64), SyscallError> {
    // clone3 forbids encoding exit_signal in the low CSIGNAL byte of `flags`.
    if (args.flags & CLONE_CSIGNAL_MASK) != 0 {
        return Err(SyscallError::EINVAL);
    }
    // Linux rejects legacy CLONE_DETACHED in clone3.
    if (args.flags & CLONE_DETACHED) != 0 {
        return Err(SyscallError::EINVAL);
    }
    // Linux `copy_process`: CLONE_PIDFD cannot be combined with CLONE_THREAD.
    if (args.flags & CLONE_PIDFD) != 0 {
        if (args.flags & CLONE_THREAD) != 0 {
            return Err(SyscallError::EINVAL);
        }
        if args.pidfd == 0 {
            return Err(SyscallError::EINVAL);
        }
        if !crate::signal_frame::is_canonical_user_addr(args.pidfd) {
            return Err(SyscallError::EFAULT);
        }
    }
    // Linux `copy_process`: CLONE_CLEAR_SIGHAND cannot be combined with CLONE_SIGHAND or CLONE_THREAD.
    if (args.flags & CLONE_CLEAR_SIGHAND) != 0 && (args.flags & (CLONE_SIGHAND | CLONE_THREAD)) != 0
    {
        return Err(SyscallError::EINVAL);
    }
    // Linux `copy_clone_args_from_user`: `args.cgroup` must fit in a non-negative `i32` fd.
    if (args.flags & CLONE_INTO_CGROUP) != 0 && args.cgroup > i32::MAX as u64 {
        return Err(SyscallError::EINVAL);
    }
    // Linux `copy_clone_args_from_user`: `set_tid` and `set_tid_size` must either both be 0
    // or both be non-zero, with `set_tid_size <= MAX_SET_TID_DEPTH`.
    if (args.set_tid == 0) != (args.set_tid_size == 0) {
        return Err(SyscallError::EINVAL);
    }
    if args.set_tid_size > MAX_SET_TID_DEPTH as u64 {
        return Err(SyscallError::EINVAL);
    }
    if args.set_tid != 0 && !crate::signal_frame::is_canonical_user_addr(args.set_tid) {
        return Err(SyscallError::EFAULT);
    }
    if args.exit_signal > 64 {
        return Err(SyscallError::EINVAL);
    }
    if (args.flags & (CLONE_THREAD | CLONE_PARENT)) != 0 && args.exit_signal != 0 {
        return Err(SyscallError::EINVAL);
    }

    // Stack validation (Linux `clone3_stack_valid`): stack and stack_size must
    // either both be 0 or both be non-zero with a valid canonical top address.
    let stack_top = if (args.stack == 0) != (args.stack_size == 0) {
        return Err(SyscallError::EINVAL);
    } else if args.stack != 0 {
        let top = args
            .stack
            .checked_add(args.stack_size)
            .ok_or(SyscallError::EINVAL)?;
        if !crate::signal_frame::is_canonical_user_addr(args.stack)
            || !crate::signal_frame::is_canonical_user_addr(top - 1)
        {
            return Err(SyscallError::EINVAL);
        }
        top
    } else {
        0
    };

    let combined_flags = args.flags | (args.exit_signal & CLONE_CSIGNAL_MASK);
    if !clone3_flags_supported(combined_flags) {
        return Err(SyscallError::EINVAL);
    }
    Ok((combined_flags, stack_top))
}

struct CloneExtraArgs {
    pidfd_ptr: u64,
    clear_sighand: bool,
    into_cgroup_fd: Option<i32>,
    set_tid: [ProcessId; MAX_SET_TID_DEPTH],
    set_tid_len: usize,
}

impl Default for CloneExtraArgs {
    fn default() -> Self {
        Self {
            pidfd_ptr: 0,
            clear_sighand: false,
            into_cgroup_fd: None,
            set_tid: [0; MAX_SET_TID_DEPTH],
            set_tid_len: 0,
        }
    }
}

fn caller_has_root_ns_checkpoint_restore_or_admin() -> bool {
    if ns::caller_has_root_ns_admin() {
        return true;
    }
    let Some(pid) = current_pid() else {
        return false;
    };
    let Some(proc_arc) = get_process(pid) else {
        return false;
    };
    let creds_arc = {
        let proc = proc_arc.lock();
        if !proc.user_ns.is_root() {
            return false;
        }
        proc.shared_credentials()
    };
    let auth = creds_arc.begin_authorization();
    let creds = auth.read();
    creds.has_cap(CAP_CHECKPOINT_RESTORE) || creds.has_cap(crate::process::CAP_SYS_ADMIN)
}

/// `clone3(2)` (Linux x86-64 syscall 435) — extensible process/thread creation.
///
/// Follows Linux `copy_clone_args_from_user`: requires `size >= CLONE_ARGS_SIZE_VER0 (64)`
/// and `size <= PAGE_SIZE (4096)`, zero-extends shorter structs, rejects non-zero
/// trailing bytes beyond `sizeof(CloneArgs)` (88) with `E2BIG`, validates all fields,
/// and delegates to `sys_clone`.
pub(super) fn sys_clone3(
    uargs: *const u8,
    size: usize,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    const CLONE_ARGS_SIZE_VER0: usize = 64;
    const CLONE_ARGS_SIZE_VER1: usize = 80;
    const CLONE_ARGS_SIZE_VER2: usize = 88;
    const CLONE_ARGS_MAX_SIZE: usize = 4096;
    const KNOWN_SIZE: usize = core::mem::size_of::<CloneArgs>();

    if size < CLONE_ARGS_SIZE_VER0 {
        return Err(SyscallError::EINVAL);
    }
    if size > CLONE_ARGS_MAX_SIZE {
        return Err(SyscallError::E2BIG);
    }
    if uargs.is_null() {
        return Err(SyscallError::EFAULT);
    }

    let mut raw = [0u8; KNOWN_SIZE];
    let copy_len = size.min(KNOWN_SIZE);
    crate::usercopy::copy_from_user_safe(&mut raw[..copy_len], uargs)
        .map_err(|_| SyscallError::EFAULT)?;

    // Linux `copy_struct_from_user`: any trailing bytes beyond KNOWN_SIZE must be zero.
    if size > KNOWN_SIZE {
        let mut tail_off = KNOWN_SIZE;
        let mut chunk = [0u8; 64];
        while tail_off < size {
            let n = (size - tail_off).min(chunk.len());
            let tail_ptr = (uargs as usize)
                .checked_add(tail_off)
                .ok_or(SyscallError::EFAULT)? as *const u8;
            crate::usercopy::copy_from_user_safe(&mut chunk[..n], tail_ptr)
                .map_err(|_| SyscallError::EFAULT)?;
            if chunk[..n].iter().any(|&b| b != 0) {
                return Err(SyscallError::E2BIG);
            }
            tail_off += n;
        }
    }

    let rd = |off: usize| -> u64 {
        u64::from_ne_bytes([
            raw[off],
            raw[off + 1],
            raw[off + 2],
            raw[off + 3],
            raw[off + 4],
            raw[off + 5],
            raw[off + 6],
            raw[off + 7],
        ])
    };
    let args = CloneArgs {
        flags: rd(0),
        pidfd: rd(8),
        child_tid: rd(16),
        parent_tid: rd(24),
        exit_signal: rd(32),
        stack: rd(40),
        stack_size: rd(48),
        tls: rd(56),
        set_tid: rd(64),
        set_tid_size: rd(72),
        cgroup: rd(80),
    };

    if (args.flags & CLONE_INTO_CGROUP) != 0 && size < CLONE_ARGS_SIZE_VER2 {
        return Err(SyscallError::EINVAL);
    }
    if (args.set_tid != 0 || args.set_tid_size != 0) && size < CLONE_ARGS_SIZE_VER1 {
        return Err(SyscallError::EINVAL);
    }

    let (combined_flags, stack_top) = validate_clone3_args(&args)?;
    let mut extra = CloneExtraArgs {
        pidfd_ptr: if (args.flags & CLONE_PIDFD) != 0 {
            args.pidfd
        } else {
            0
        },
        clear_sighand: (args.flags & CLONE_CLEAR_SIGHAND) != 0,
        into_cgroup_fd: if (args.flags & CLONE_INTO_CGROUP) != 0 {
            Some(args.cgroup as i32)
        } else {
            None
        },
        set_tid: [0; MAX_SET_TID_DEPTH],
        set_tid_len: args.set_tid_size as usize,
    };
    if extra.set_tid_len > 0 {
        let pid_max = crate::process::PID_MAX.min(crate::process::MAX_PID);
        for i in 0..extra.set_tid_len {
            let mut raw_tid = [0u8; 4];
            let elem_ptr = (args.set_tid as usize)
                .checked_add(i * 4)
                .ok_or(SyscallError::EFAULT)? as *const u8;
            crate::usercopy::copy_from_user_safe(&mut raw_tid, elem_ptr)
                .map_err(|_| SyscallError::EFAULT)?;
            let tid = i32::from_ne_bytes(raw_tid);
            if tid <= 0 || (tid as usize) > pid_max {
                return Err(SyscallError::EINVAL);
            }
            extra.set_tid[i] = tid as ProcessId;
        }
    }
    // Strip clone3-only high bits before delegating to `sys_clone_with_extra`.
    let legacy_flags = combined_flags & !(CLONE_CLEAR_SIGHAND | CLONE_INTO_CGROUP);
    sys_clone_with_extra(
        legacy_flags,
        stack_top as *mut u8,
        args.parent_tid as *mut i32,
        args.child_tid as *mut i32,
        args.tls,
        entry_proc,
        extra,
    )
}

/// sys_clone - 创建线程/轻量级进程
///
/// 根据 flags 创建新的执行上下文，支持共享地址空间（线程）或独立地址空间（进程）。
///
/// # Arguments (Linux x86_64 ABI)
///
/// * `flags` - clone 标志位组合
/// * `stack` - 子进程/线程的用户栈指针（可为 NULL 使用父栈）
/// * `parent_tid` - CLONE_PARENT_SETTID 时写入子 TID 的地址
/// * `child_tid` - CLONE_CHILD_SETTID/CLONE_CHILD_CLEARTID 时使用的地址
/// * `tls` - CLONE_SETTLS 时设置的 TLS base 地址
///
/// # Returns
///
/// * 父进程：返回子进程/线程的 TID
/// * 子进程/线程：返回 0（通过设置 context.rax = 0）
pub(super) fn sys_vfork(entry_proc: Option<&ProcessArc>) -> SyscallResult {
    // invariant (b): route through `sys_clone(CLONE_VFORK | CLONE_VM | SIGCHLD)`
    // so the child borrows the parent's `MmState` without double-charging cgroup memory
    // and suspends the parent until `execve` or `_exit`.
    sys_clone(
        CLONE_VFORK | CLONE_VM | CLONE_EXIT_SIGCHLD,
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        0,
        entry_proc,
    )
}

pub(super) fn sys_clone(
    flags: u64,
    stack: *mut u8,
    parent_tid: *mut i32,
    child_tid: *mut i32,
    tls: u64,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    // Legacy `clone(2)` aliases `CLONE_PIDFD` onto `parent_tid` and therefore
    // forbids combining `CLONE_PIDFD` with `CLONE_PARENT_SETTID`, `CLONE_THREAD`,
    // or `CLONE_DETACHED`.
    let pidfd_ptr = if flags & CLONE_PIDFD != 0 {
        if flags & (CLONE_PARENT_SETTID | CLONE_THREAD | CLONE_DETACHED) != 0 {
            return Err(SyscallError::EINVAL);
        }
        parent_tid as u64
    } else {
        0
    };
    sys_clone_with_extra(
        flags,
        stack,
        parent_tid,
        child_tid,
        tls,
        entry_proc,
        CloneExtraArgs {
            pidfd_ptr,
            ..Default::default()
        },
    )
}

fn sys_clone_with_extra(
    flags: u64,
    stack: *mut u8,
    parent_tid: *mut i32,
    child_tid: *mut i32,
    tls: u64,
    entry_proc: Option<&ProcessArc>,
    extra: CloneExtraArgs,
) -> SyscallResult {
    // Gate clone debug prints behind debug_assertions to prevent
    // leaking user stack/instruction pointers and TLS base addresses.
    kprintln!(
        "[sys_clone] entry: flags=0x{:x}, stack=0x{:x}, tls=0x{:x}",
        flags,
        stack as u64,
        tls
    );

    // On-demand syscall FPU materialization BEFORE acquiring any PCB lock.
    materialize_current_syscall_fpu();

    let (parent_pid, parent_arc) = match entry_proc {
        Some(arc) => (current_pid().ok_or(SyscallError::ESRCH)?, Arc::clone(arc)),
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            (pid, arc)
        }
    };

    // 支持的 flags
    // review-fix: CLONE_FS/FILES/SIGHAND are not accepted until their
    // state is carried by true shared ownership objects. The former VM path
    // deep-copied descriptor and signal tables and copied umask while returning
    // success, silently violating the caller's isolation contract. CLONE_THREAD
    // necessarily depends on CLONE_SIGHAND (and real pthread callers also use
    // FILES/FS), so advertising it while those semantics are absent is equally
    // unsafe. Plain CLONE_VM remains supported with explicitly independent
    // non-VM state.
    let supported_flags = SUPPORTED_CLONE_FLAGS;

    // 检查不支持的 flags
    // 返回 EINVAL 而不是 ENOSYS，因为这是参数验证失败而非功能未实现
    if !clone_flags_supported(flags) {
        // Gate diagnostic println behind debug_assertions.
        kprintln!(
            "sys_clone: unsupported flags 0x{:x}",
            flags & !supported_flags
        );
        return Err(SyscallError::EINVAL);
    }

    // A shared fd table must come with the shared capability
    // table its descriptors' cap ids refer to, which only CLONE_THREAD gives.
    if flags & CLONE_FILES != 0 && flags & CLONE_THREAD == 0 {
        return Err(SyscallError::EINVAL);
    }
    // N4: CLONE_VFORK suspends the parent until the child replaces its VM or exits;
    // combining it with CLONE_THREAD is disallowed.
    if flags & CLONE_VFORK != 0 && flags & CLONE_THREAD != 0 {
        return Err(SyscallError::EINVAL);
    }
    let share_files = flags & CLONE_FILES != 0;

    // CLONE_THREAD 要求必须同时设置 CLONE_VM 和 CLONE_SIGHAND
    if flags & CLONE_THREAD != 0 {
        if flags & CLONE_VM == 0 || flags & CLONE_SIGHAND == 0 {
            return Err(SyscallError::EINVAL);
        }
        // CLONE_THREAD requires a separate stack for the new thread.
        // Sharing the parent's stack leads to data races and corruption.
        if stack.is_null() {
            kprintln!(
                "[sys_clone] CLONE_THREAD rejected: NULL stack would share parent's user stack"
            );
            return Err(SyscallError::EINVAL);
        }
    }

    // CLONE_NEWPID cannot be combined with CLONE_THREAD
    // Creating a thread in a new PID namespace makes no sense - threads share PID space
    if flags & CLONE_NEWPID != 0 && flags & CLONE_THREAD != 0 {
        kprintln!("[sys_clone] CLONE_NEWPID cannot be combined with CLONE_THREAD");
        return Err(SyscallError::EINVAL);
    }

    // Linux `copy_process`: CLONE_PARENT cannot be combined with CLONE_NEWUSER or CLONE_NEWPID.
    if flags & CLONE_PARENT != 0 && flags & (CLONE_NEWUSER | CLONE_NEWPID) != 0 {
        return Err(SyscallError::EINVAL);
    }
    // Currently CLONE_PARENT is supported on the non-CLONE_VM fork path (used by `runc` nsexec).
    if flags & CLONE_PARENT != 0 && flags & CLONE_VM != 0 {
        return Err(SyscallError::EINVAL);
    }

    // When CLONE_NEWUSER is present alongside other namespace flags,
    // skip privilege checks for those flags. Linux processes CLONE_NEWUSER first,
    // granting capabilities within the new user namespace. We match this behavior
    // by deferring the check — the new user namespace grants CAP_SYS_ADMIN within it.
    let creating_user_ns = flags & CLONE_NEWUSER != 0;

    // CLONE_NEWPID requires CAP_SYS_ADMIN in the caller's current user namespace
    // (Linux `create_new_namespaces`: `ns_capable(user_ns, CAP_SYS_ADMIN)`).
    if flags & CLONE_NEWPID != 0 && !creating_user_ns && !ns::caller_has_current_ns_admin() {
        kprintln!("[sys_clone] CLONE_NEWPID denied: requires CAP_SYS_ADMIN in current userns");
        return Err(SyscallError::EPERM);
    }

    // CLONE_NEWNS cannot be combined with CLONE_THREAD or CLONE_FS
    if flags & CLONE_NEWNS != 0 && (flags & CLONE_THREAD != 0 || flags & CLONE_FS != 0) {
        kprintln!("[sys_clone] CLONE_NEWNS cannot be combined with CLONE_THREAD or CLONE_FS");
        return Err(SyscallError::EINVAL);
    }

    // Security: CLONE_NEWNS requires CAP_SYS_ADMIN in the caller's current user namespace
    if flags & CLONE_NEWNS != 0 && !creating_user_ns && !ns::caller_has_current_ns_admin() {
        kprintln!("[sys_clone] CLONE_NEWNS denied: requires CAP_SYS_ADMIN in current userns");
        return Err(SyscallError::EPERM);
    }

    // CLONE_NEWIPC cannot be combined with CLONE_THREAD
    if flags & CLONE_NEWIPC != 0 && flags & CLONE_THREAD != 0 {
        kprintln!("[sys_clone] CLONE_NEWIPC cannot be combined with CLONE_THREAD");
        return Err(SyscallError::EINVAL);
    }

    // Security: CLONE_NEWIPC requires CAP_SYS_ADMIN in the caller's current user namespace
    if flags & CLONE_NEWIPC != 0 && !creating_user_ns && !ns::caller_has_current_ns_admin() {
        kprintln!("[sys_clone] CLONE_NEWIPC denied: requires CAP_SYS_ADMIN in current userns");
        return Err(SyscallError::EPERM);
    }

    // CLONE_NEWNET cannot be combined with CLONE_THREAD
    if flags & CLONE_NEWNET != 0 && flags & CLONE_THREAD != 0 {
        kprintln!("[sys_clone] CLONE_NEWNET cannot be combined with CLONE_THREAD");
        return Err(SyscallError::EINVAL);
    }

    // Security: CLONE_NEWNET requires CAP_SYS_ADMIN in the caller's current user namespace
    if flags & CLONE_NEWNET != 0 && !creating_user_ns && !ns::caller_has_current_ns_admin() {
        kprintln!("[sys_clone] CLONE_NEWNET denied: requires CAP_SYS_ADMIN in current userns");
        return Err(SyscallError::EPERM);
    }

    // CLONE_NEWUSER cannot be combined with CLONE_THREAD or CLONE_FS
    // (Linux `copy_process`: prevents sharing root/cwd with an unprivileged child userns).
    if flags & CLONE_NEWUSER != 0 && (flags & CLONE_THREAD != 0 || flags & CLONE_FS != 0) {
        kprintln!("[sys_clone] CLONE_NEWUSER cannot be combined with CLONE_THREAD or CLONE_FS");
        return Err(SyscallError::EINVAL);
    }

    // CLONE_NEWUTS / CLONE_NEWCGROUP cannot be combined with CLONE_THREAD
    if (flags & (CLONE_NEWUTS | CLONE_NEWCGROUP)) != 0 && flags & CLONE_THREAD != 0 {
        kprintln!("[sys_clone] CLONE_NEWUTS/CLONE_NEWCGROUP cannot be combined with CLONE_THREAD");
        return Err(SyscallError::EINVAL);
    }

    // Security: CLONE_NEWUTS and CLONE_NEWCGROUP require CAP_SYS_ADMIN in current userns
    if (flags & (CLONE_NEWUTS | CLONE_NEWCGROUP)) != 0
        && !creating_user_ns
        && !ns::caller_has_current_ns_admin()
    {
        kprintln!(
            "[sys_clone] CLONE_NEWUTS/CLONE_NEWCGROUP denied: requires CAP_SYS_ADMIN in current userns"
        );
        return Err(SyscallError::EPERM);
    }

    // Security: CLONE_NEWUSER does NOT require CAP_SYS_ADMIN or root.
    // This is intentional - user namespaces enable unprivileged container creation.
    // The only restriction is the system-wide namespace count limit.
    // Namespace depth is enforced by user_namespace::new_child().

    // CLONE_PIDFD cannot be combined with CLONE_THREAD or CLONE_DETACHED.
    if flags & CLONE_PIDFD != 0 {
        if flags & (CLONE_THREAD | CLONE_DETACHED) != 0 || extra.pidfd_ptr == 0 {
            return Err(SyscallError::EINVAL);
        }
        validate_user_ptr_mut(extra.pidfd_ptr as *mut u8, mem::size_of::<i32>())?;
    }
    if extra.clear_sighand && (flags & (CLONE_SIGHAND | CLONE_THREAD)) != 0 {
        return Err(SyscallError::EINVAL);
    }

    // Validate `clone3(set_tid)` depth & privilege up front (before creating any
    // namespaces or child PCB).
    if extra.set_tid_len > 0 {
        let parent_pid_ns_level = parent_arc.lock().pid_ns_for_children.level() as usize;
        let child_pid_ns_depth = parent_pid_ns_level + 1 + usize::from(flags & CLONE_NEWPID != 0);
        if extra.set_tid_len > child_pid_ns_depth {
            return Err(SyscallError::EINVAL);
        }
        for level_idx in 0..extra.set_tid_len {
            if extra.set_tid[level_idx] == 0 {
                return Err(SyscallError::EINVAL);
            }
            // In a brand-new PID+user namespace, level 0 is owned by the new user_ns.
            if level_idx == 0 && (flags & CLONE_NEWPID) != 0 && creating_user_ns {
                continue;
            }
            if !caller_has_root_ns_checkpoint_restore_or_admin() {
                return Err(SyscallError::EPERM);
            }
        }
    }

    // Resolve and authorize `CLONE_INTO_CGROUP` target cgroup FD up front.
    let (resolved_into_cgroup_id, into_cgroup_auth): (
        Option<crate::cgroup::CgroupId>,
        (Option<u32>, bool, bool),
    ) = if let Some(cg_fd) = extra.into_cgroup_fd {
        let cb = crate::syscall::helpers::get_vfs_bpf_callbacks()?;
        let target_cg_id = (cb.cgroup_id_from_fd)(cg_fd).map_err(|e| match e {
            SyscallError::EINVAL => SyscallError::EBADF,
            other => other,
        })?;
        let target_cg = crate::cgroup::lookup_cgroup(target_cg_id).ok_or(SyscallError::ENOENT)?;
        if target_cg.is_deleted() {
            return Err(SyscallError::ENOENT);
        }
        let (caller_cg_id, caller_cg_ns_root, caller_user_ns_is_root, creds_arc) = {
            let p = parent_arc.lock();
            (
                p.cgroup_id,
                p.cgroup_ns.root_cgroup_id(),
                p.user_ns.is_root(),
                p.shared_credentials(),
            )
        };
        if (flags & CLONE_VM) != 0 && target_cg_id != caller_cg_id {
            return Err(SyscallError::EINVAL);
        }
        if caller_cg_ns_root != 0 {
            let mut chain = [0u64; crate::cgroup::MAX_CGROUP_DEPTH as usize + 1];
            let len = crate::cgroup::cgroup_ancestor_chain_leaf(target_cg_id, &mut chain);
            if !chain[..len].contains(&caller_cg_ns_root) {
                return Err(SyscallError::EPERM);
            }
        }
        let (is_host_root, has_cap_admin, host_euid) =
            match crate::process::current_cgroup_governance_auth_with_proc(
                cap::CapRights::ADMIN,
                Some(&parent_arc),
            ) {
                Some(auth) => {
                    let has_posix_sys_admin = if caller_user_ns_is_root {
                        let cred_auth = creds_arc.begin_authorization();
                        let has = cred_auth.read().has_cap(crate::process::CAP_SYS_ADMIN);
                        has
                    } else {
                        false
                    };
                    (
                        auth.is_host_root,
                        auth.has_cap_rights || has_posix_sys_admin,
                        auth.host_euid,
                    )
                }
                None => (false, false, None),
            };
        if target_cg_id != caller_cg_id {
            crate::cgroup::authorize_cgroup_migrate(
                caller_cg_id,
                target_cg_id,
                host_euid,
                is_host_root,
                has_cap_admin,
            )
            .map_err(|e| match e {
                crate::cgroup::CgroupError::OutOfMemory => SyscallError::ENOMEM,
                crate::cgroup::CgroupError::NotFound => SyscallError::ENOENT,
                _ => SyscallError::EPERM,
            })?;
        }
        (Some(target_cg_id), (host_euid, is_host_root, has_cap_admin))
    } else {
        (None, (None, false, false))
    };

    // 验证 parent_tid 指针 (`store_user_tid` below handles fault-tolerant write + rollback)
    if flags & CLONE_PARENT_SETTID != 0 {
        if parent_tid.is_null() {
            return Err(SyscallError::EINVAL);
        }
        validate_user_ptr_mut(parent_tid as *mut u8, mem::size_of::<i32>())?;
    }

    // 验证 child_tid 指针:
    // - On the `CLONE_VM | CLONE_CHILD_SETTID` path, `store_user_tid` below
    //   fault-tolerantly writes + rolls back, so skip the software PT walk.
    // - On `CLONE_CHILD_CLEARTID`-only OR non-`CLONE_VM` `CLONE_CHILD_SETTID`,
    //   verify & fault-in the writable user page(s) up front so COW fork sees
    //   resident writable PTEs before committing parent COW.
    if flags & (CLONE_CHILD_SETTID | CLONE_CHILD_CLEARTID) != 0 {
        if child_tid.is_null() {
            return Err(SyscallError::EINVAL);
        }
        validate_user_ptr_mut(child_tid as *mut u8, mem::size_of::<i32>())?;
        if flags & CLONE_CHILD_SETTID == 0 || flags & CLONE_VM == 0 {
            let (p_mm, p_root) = {
                let p = parent_arc.lock();
                (Arc::clone(&p.mm), p.memory_space)
            };
            crate::fork::PreparedUserWordWrites::preflight_writable(
                &p_mm,
                p_root,
                child_tid as usize,
            )?;
        }
    }

    // 验证栈指针（如果提供）
    if !stack.is_null() {
        validate_user_ptr(stack as *const u8, 1)?;
    }
    if flags & CLONE_VM != 0 {
        let overlay = parent_arc.lock().ptrace_irq_rip_rflags.rip_rflags();
        with_current_syscall_frame(|frame| {
            let rip = overlay.map_or(frame.rcx, |(rip, _)| rip);
            clone_user_return(rip, frame.rsp, stack as u64)
        })
        .ok_or(SyscallError::EBUSY)??;
    }

    // 从 MSR 读取当前 FS_BASE（TLS 基址），当 CLONE_SETTLS 已指定子线程 TLS 时跳过 rdmsr。
    let current_fs_base = if flags & CLONE_SETTLS == 0 {
        use x86_64::registers::model_specific::Msr;
        const MSR_FS_BASE: u32 = 0xC000_0100;
        unsafe { Msr::new(MSR_FS_BASE).read() }
    } else {
        0
    };

    // Non-CLONE_VM fork / container-clone delegation:
    // Fast path for plain `fork()` / glibc `_Fork()` (no `CLONE_NEW*`, no alternate
    // stack, no `CLONE_PARENT_SETTID`) skips namespace construction; container
    // `clone(CLONE_NEW* | SIGCHLD, stack)` prepares requested namespaces and
    // delegates to `sys_fork_with_parent_and_clone_config`.
    if flags & CLONE_VM == 0 {
        if (flags & NON_VM_INCOMPATIBLE) != 0 {
            return Err(SyscallError::EINVAL);
        }
        let needs_ns_or_stack = (flags & CLONE_NEW_ALL) != 0
            || (flags & CLONE_PARENT) != 0
            || (flags & CLONE_PIDFD) != 0
            || extra.clear_sighand
            || resolved_into_cgroup_id.is_some()
            || extra.set_tid_len > 0
            || !stack.is_null()
            || (flags & CLONE_PARENT_SETTID) != 0;
        if !needs_ns_or_stack {
            {
                let mut parent = parent_arc.lock();
                if parent.sched_policy == 6 && !parent.sched_reset_on_fork {
                    return Err(SyscallError::EAGAIN);
                }
                if parent.seccomp_installing || parent.thread_group.is_seccomp_installing() {
                    return Err(SyscallError::EAGAIN);
                }
                if current_fs_base != 0 {
                    parent.fs_base = current_fs_base;
                }
            }
            let tid_config = crate::fork::ForkChildTidConfig {
                set_child_tid: if flags & CLONE_CHILD_SETTID != 0 {
                    child_tid as u64
                } else {
                    0
                },
                clear_child_tid: if flags & CLONE_CHILD_CLEARTID != 0 {
                    child_tid as u64
                } else {
                    0
                },
                exit_signal: (flags & CLONE_CSIGNAL_MASK) as u8,
            };
            match crate::fork::sys_fork_with_parent_and_tid_ex(parent_arc, tid_config, flags) {
                Ok((_child_pid, parent_view_pid, ptrace_plan)) => {
                    super::ptrace::deliver_ptrace_clone_event(parent_pid, ptrace_plan.clone());
                    return Ok(parent_view_pid);
                }
                Err(e) => {
                    use crate::fork::ForkError;
                    return Err(match e {
                        ForkError::ParentKilled => SyscallError::EINTR,
                        ForkError::CgroupPidsLimitExceeded
                        | ForkError::NprocLimitExceeded
                        | ForkError::CgroupFilesLimitExceeded
                        | ForkError::CgroupKilled
                        | ForkError::MmapTransientState
                        | ForkError::CredentialBusy
                        | ForkError::SchedulerAdmissionFailed => SyscallError::EAGAIN,
                        ForkError::SecurityDenied => SyscallError::EPERM,
                        ForkError::NamespaceTranslationFailed
                        | ForkError::InvalidUserFrame
                        | ForkError::InvalidChildTid => SyscallError::EFAULT,
                        _ => SyscallError::ENOMEM,
                    });
                }
            }
        }

        let (
            p_cgroup_id,
            p_fs,
            p_pid_ns_for_children,
            p_mount_ns,
            p_ipc_ns_for_children,
            p_net_ns_for_children,
            p_user_ns_for_children,
            p_uts_ns,
            p_cgroup_ns,
            p_thread_group,
        ) = {
            let mut parent = parent_arc.lock();
            if creating_user_ns && parent.fs.is_chrooted() {
                return Err(SyscallError::EPERM);
            }
            if parent.sched_policy == 6 && !parent.sched_reset_on_fork {
                return Err(SyscallError::EAGAIN);
            }
            if current_fs_base != 0 {
                parent.fs_base = current_fs_base;
            }
            (
                parent.cgroup_id,
                Arc::clone(&parent.fs),
                parent.pid_ns_for_children.clone(),
                parent.mount_ns.clone(),
                parent.ipc_ns_for_children.clone(),
                parent.net_ns_for_children.clone(),
                parent.user_ns_for_children.clone(),
                parent.uts_ns.clone(),
                parent.cgroup_ns.clone(),
                Arc::clone(&parent.thread_group),
            )
        };

        let (creator_host_uid, user_ns_prep) = {
            let creds_arc = parent_arc.lock().shared_credentials();
            let auth = creds_arc.begin_authorization();
            let c = auth.read();
            if flags & CLONE_NEWUSER != 0 {
                let (p_rlim_nproc, p_limit_epoch) = p_thread_group.rlimit_nproc_with_epoch();
                let owner = c
                    .namespace_owner(&p_user_ns_for_children)
                    .ok_or(SyscallError::EPERM)?;
                let host_euid = p_user_ns_for_children
                    .map_uid_from_ns(owner.0)
                    .ok_or(SyscallError::EPERM)?;
                let host_ruid = c
                    .host_real_ids(&p_user_ns_for_children)
                    .0
                    .ok_or(SyscallError::EPERM)?;
                let nproc_limit = crate::process::enforced_nproc_rlimit(
                    &c,
                    &p_user_ns_for_children,
                    p_rlim_nproc.rlim_cur,
                );
                (
                    host_euid,
                    Some((
                        owner,
                        host_ruid,
                        nproc_limit,
                        creds_arc.generation(),
                        p_limit_epoch,
                    )),
                )
            } else {
                let host_uid = c
                    .host_effective_ids(&p_user_ns_for_children)
                    .0
                    .unwrap_or(u32::MAX);
                (host_uid, None)
            }
        };
        let (new_user_ns, new_user_ns_cred_gen, new_user_ns_limit_epoch) = if let Some((
            (owner_euid, owner_egid),
            host_ruid,
            parent_nproc_limit,
            cred_gen,
            limit_epoch,
        )) = user_ns_prep
        {
            (
                Some(
                    crate::user_namespace::clone_user_namespace_with_owner_and_nproc(
                        p_user_ns_for_children.clone(),
                        Some((owner_euid, owner_egid)),
                        Some(creator_host_uid),
                        Some(host_ruid),
                        parent_nproc_limit,
                    )
                    .map_err(|e| match e {
                        crate::user_namespace::UserNsError::MaxDepthExceeded
                        | crate::user_namespace::UserNsError::MaxNamespaces
                        | crate::user_namespace::UserNsError::NamespaceIdOverflow => {
                            SyscallError::ENOSPC
                        }
                        _ => SyscallError::ENOMEM,
                    })?,
                ),
                Some(cred_gen),
                Some(limit_epoch),
            )
        } else {
            (None, None, None)
        };

        let (new_mount_ns, mut new_mount_table_guard, new_mount_fs_state, new_mount_fs_permit) =
            if flags & CLONE_NEWNS != 0 {
                let owner_user_ns = new_user_ns
                    .as_ref()
                    .unwrap_or(&p_user_ns_for_children)
                    .clone();
                let ns = crate::mount_namespace::clone_namespace_with_owner_and_creator(
                    p_mount_ns.clone(),
                    owner_user_ns,
                    creator_host_uid,
                )
                .map_err(|e| match e {
                    crate::mount_namespace::MountNsError::MaxDepthExceeded
                    | crate::mount_namespace::MountNsError::MaxCountExceeded => {
                        SyscallError::ENOSPC
                    }
                    crate::mount_namespace::MountNsError::NamespaceShuttingDown => {
                        SyscallError::EAGAIN
                    }
                    _ => SyscallError::ENOMEM,
                })?;
                materialize_namespace(&p_mount_ns)?;
                materialize_namespace(&ns)?;
                let guard = PreparedMountTableGuard {
                    ns: Arc::clone(&ns),
                    armed: true,
                };
                let (parent_fs_state, parent_fs_umask) = p_fs.snapshot();
                let bindings = (crate::fs_context::callbacks()?.namespace_bindings)(
                    &p_mount_ns,
                    &ns,
                    &parent_fs_state,
                )?;
                (
                    Some(ns),
                    Some(guard),
                    Some((bindings.state, parent_fs_umask)),
                    Some(bindings.permit),
                )
            } else {
                (None, None, None, None)
            };

        let effective_owner_user_ns = new_user_ns.as_ref().unwrap_or(&p_user_ns_for_children);

        let new_ipc_ns = if flags & CLONE_NEWIPC != 0 {
            Some(
                crate::ipc_namespace::clone_ipc_namespace_in_user_ns(
                    p_ipc_ns_for_children.clone(),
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

        let new_uts_ns = if flags & CLONE_NEWUTS != 0 {
            Some(
                crate::uts_namespace::clone_uts_namespace_in_user_ns(
                    p_uts_ns.clone(),
                    effective_owner_user_ns,
                    creator_host_uid,
                )
                .map_err(|e| match e {
                    crate::uts_namespace::UtsNsError::MaxDepthExceeded
                    | crate::uts_namespace::UtsNsError::MaxNamespaces
                    | crate::uts_namespace::UtsNsError::NamespaceIdOverflow => SyscallError::ENOSPC,
                    _ => SyscallError::ENOMEM,
                })?,
            )
        } else {
            None
        };

        let new_cgroup_ns = if flags & CLONE_NEWCGROUP != 0 {
            let cgroup_ns_root = resolved_into_cgroup_id.unwrap_or(p_cgroup_id);
            Some(
                crate::cgroup_namespace::clone_cgroup_namespace_in_user_ns(
                    p_cgroup_ns.clone(),
                    cgroup_ns_root,
                    effective_owner_user_ns,
                    creator_host_uid,
                )
                .map_err(|e| match e {
                    crate::cgroup_namespace::CgroupNsError::MaxDepthExceeded
                    | crate::cgroup_namespace::CgroupNsError::MaxNamespaces
                    | crate::cgroup_namespace::CgroupNsError::NamespaceIdOverflow => {
                        SyscallError::ENOSPC
                    }
                    _ => SyscallError::ENOMEM,
                })?,
            )
        } else {
            None
        };

        let new_net_ns = if flags & CLONE_NEWNET != 0 {
            let owner_user_ns = effective_owner_user_ns.clone();
            Some(
                crate::net_namespace::clone_net_namespace_in_user_ns_with_creator(
                    p_net_ns_for_children.clone(),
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

        let new_pid_ns = if flags & CLONE_NEWPID != 0 {
            Some(
                crate::pid_namespace::PidNamespace::new_child_in_user_ns(
                    Arc::clone(&p_pid_ns_for_children),
                    effective_owner_user_ns,
                    creator_host_uid,
                )
                .map_err(|e| match e {
                    crate::pid_namespace::PidNamespaceError::MaxDepthExceeded
                    | crate::pid_namespace::PidNamespaceError::MaxNamespaces
                    | crate::pid_namespace::PidNamespaceError::NamespaceIdOverflow => {
                        SyscallError::ENOSPC
                    }
                    crate::pid_namespace::PidNamespaceError::NamespaceShuttingDown => {
                        SyscallError::EAGAIN
                    }
                    _ => SyscallError::ENOMEM,
                })?,
            )
        } else {
            None
        };

        let clone_config = crate::fork::ForkCloneConfig {
            tid: crate::fork::ForkChildTidConfig {
                set_child_tid: if flags & CLONE_CHILD_SETTID != 0 {
                    child_tid as u64
                } else {
                    0
                },
                clear_child_tid: if flags & CLONE_CHILD_CLEARTID != 0 {
                    child_tid as u64
                } else {
                    0
                },
                exit_signal: (flags & CLONE_CSIGNAL_MASK) as u8,
            },
            clone_flags: flags,
            stack_top: stack as u64,
            clone_parent: (flags & CLONE_PARENT) != 0,
            clear_sighand: extra.clear_sighand,
            into_cgroup_id: resolved_into_cgroup_id,
            into_cgroup_auth,
            pidfd_user_ptr: extra.pidfd_ptr,
            set_tid: extra.set_tid,
            set_tid_len: extra.set_tid_len,
            parent_set_tid: if flags & CLONE_PARENT_SETTID != 0 {
                parent_tid as u64
            } else {
                0
            },
            new_pid_ns: new_pid_ns.clone(),
            new_mount_ns: new_mount_ns.clone(),
            new_mount_fs_state,
            new_ipc_ns: new_ipc_ns.clone(),
            new_uts_ns: new_uts_ns.clone(),
            new_cgroup_ns: new_cgroup_ns.clone(),
            new_net_ns: new_net_ns.clone(),
            new_user_ns: new_user_ns.clone(),
            new_user_ns_cred_gen,
            new_user_ns_limit_epoch,
        };

        match crate::fork::sys_fork_with_parent_and_clone_config_ex(parent_arc, clone_config) {
            Ok((_child_pid, parent_view_pid, ptrace_plan)) => {
                if let Some(ref mut guard) = new_mount_table_guard {
                    guard.commit();
                }
                drop(new_mount_fs_permit);
                super::ptrace::deliver_ptrace_clone_event(parent_pid, ptrace_plan.clone());
                return Ok(parent_view_pid);
            }
            Err(e) => {
                use crate::fork::ForkError;
                return Err(match e {
                    ForkError::ParentKilled => SyscallError::EINTR,
                    ForkError::CgroupPidsLimitExceeded
                    | ForkError::NprocLimitExceeded
                    | ForkError::CgroupFilesLimitExceeded
                    | ForkError::CgroupKilled
                    | ForkError::MmapTransientState
                    | ForkError::CredentialBusy
                    | ForkError::SchedulerAdmissionFailed => SyscallError::EAGAIN,
                    ForkError::SecurityDenied => SyscallError::EPERM,
                    ForkError::NamespaceTranslationFailed
                    | ForkError::InvalidUserFrame
                    | ForkError::InvalidChildTid => SyscallError::EFAULT,
                    ForkError::InvalidCloneParent | ForkError::InvalidPid => SyscallError::EINVAL,
                    ForkError::CgroupNotFound => SyscallError::ENOENT,
                    ForkError::PidAlreadyExists => SyscallError::EEXIST,
                    ForkError::FdTableFull => SyscallError::EMFILE,
                    _ => SyscallError::ENOMEM,
                });
            }
        }
    }

    // CLONE_THREAD requires a fresh stack. A process sharing the VM
    // (including vfork) can instead resume the caller's signal handler.
    let child_signal_frames = if flags & CLONE_THREAD == 0 {
        crate::signal_frame::SignalFrameTracker::try_clone(&parent_arc, stack as u64)
            .ok_or(SyscallError::ENOMEM)?
    } else {
        crate::signal_frame::SignalFrameTracker::new()
    };

    // 从父进程收集必要信息 (single consolidated parent PCB lock)
    let (
        parent_space,
        parent_user_memory_space, // KPTI: user CR3 root for CLONE_VM sharing
        parent_mm_snapshot, // Pre-shared mm for CLONE_THREAD (revalidated under parent lock below)
        parent_tgid,
        parent_thread_group,     // shared thread-group state
        parent_exec_in_progress, // mid-exec gate for CLONE_VM (authoritative recheck below)
        parent_name,
        parent_priority,
        parent_cgroup_id,    // for cgroup attachment after create_process
        parent_cpuset_id,    // for cpuset inheritance
        parent_allowed_cpus, // for cpuset CPU mask inheritance
        parent_user_stack,
        parent_fs_base,
        parent_gs_base,
        parent_credentials_arc, // 共享凭证 Arc
        parent_fs,              // root/cwd/umask handle (shared or copied below)
        parent_rlimits,         // Inherit rlimits on the CLONE_VM/THREAD manual path
        parent_sigactions,      // parent's disposition handle (shared or copied below)
        parent_blocked,         // M0 item 5: inherit blocked mask
        parent_sigaltstack,     // N4: inherit sigaltstack on CLONE_VM | CLONE_VFORK
        parent_seccomp_state,
        parent_seccomp_generation,
        parent_pledge_state,
        parent_seccomp_installing,
        parent_pid_ns_for_children,   // PID namespace for children
        parent_mount_ns,              // Mount namespace
        parent_mount_ns_for_children, // Mount namespace for children
        parent_ipc_ns,                // IPC namespace
        parent_ipc_ns_for_children,   // IPC namespace for children
        parent_net_ns,                // Network namespace
        parent_net_ns_for_children,   // Network namespace for children
        parent_user_ns,               // User namespace
        parent_user_ns_for_children,  // User namespace for children
        parent_uts_ns,                // UTS namespace
        parent_cgroup_ns,             // Cgroup namespace
        parent_time_ns,               // Time namespace
        parent_time_ns_for_children,  // Time namespace for children
        parent_fd_table_snapshot,     // fd_table snapshot under parent lock
        parent_cloexec_snapshot,      // cloexec_fds snapshot under parent lock
        parent_cap_table_clone,       // cap_table clone under parent lock
        mut thread_clone_cap_refs, // RAII rollback guard for CLONE_THREAD && !CLONE_FILES cap bumps
        parent_files_table,        // Shared under CLONE_FILES
        parent_environ_snapshot,   // /proc/<pid>/environ snapshot under parent lock
        parent_cmdline_snapshot,   // /proc/<pid>/cmdline snapshot under parent lock
    ) = {
        let mut parent = parent_arc.lock();
        if creating_user_ns && parent.fs.is_chrooted() {
            return Err(SyscallError::EPERM);
        }
        // Linux sched_fork rejects clone() by a SCHED_DEADLINE task without
        // SCHED_RESET_ON_FORK with EAGAIN.
        if parent.sched_policy == 6 && !parent.sched_reset_on_fork {
            return Err(SyscallError::EAGAIN);
        }
        // Reject CLONE_THREAD if the thread group is
        // exiting/draining or pid_ns_for_children diverged via unshare(CLONE_NEWPID).
        if flags & CLONE_THREAD != 0 {
            if parent.thread_group.closed()
                || parent
                    .pending_kill
                    .load(core::sync::atomic::Ordering::Acquire)
            {
                return Err(SyscallError::EINVAL);
            }
            let same_ns = crate::pid_namespace::owning_namespace(&parent.pid_ns_chain)
                .is_some_and(|ns| Arc::ptr_eq(&ns, &parent.pid_ns_for_children));
            if !same_ns {
                return Err(SyscallError::EINVAL);
            }
        }
        // 始终从 MSR 同步 fs_base 到 PCB
        // 这确保即使进程通过 wrfsbase 指令修改了 TLS（绕过 arch_prctl），
        // 子进程也能继承正确的 TLS 基址
        if current_fs_base != 0 {
            parent.fs_base = current_fs_base;
        }

        // Snapshot fd_table and clone/share cap_table under the parent lock.
        // For non-`CLONE_THREAD` clones (such as `vfork` / `posix_spawn`), hold
        // `parent.files.lock()` across `clone_capability_table_for_non_thread_clone`
        // (`FilesTable -> CapTable` lock order) and reconcile shared capability
        // refcounts to the exact child FD histogram so concurrent sibling
        // `dup`/`close` cannot leave undercounted or leaked slots (#434 cap-2).
        /// RAII guard for shared capability refcounts acquired under
        /// `parent.files.lock()` for `CLONE_THREAD && !CLONE_FILES`. Rolls back
        /// all acquired refcounts on any early error before `child.files` and
        /// `child.cap_table` take ownership.
        struct ThreadCloneCapRefs {
            table: Option<Arc<cap::CapTable>>,
            caps: Vec<cap::CapId>,
        }
        impl ThreadCloneCapRefs {
            fn empty() -> Self {
                Self {
                    table: None,
                    caps: Vec::new(),
                }
            }
            fn disarm(&mut self) {
                self.caps.clear();
                self.table = None;
            }
        }
        impl Drop for ThreadCloneCapRefs {
            fn drop(&mut self) {
                if let Some(ref table) = self.table {
                    for cid in self.caps.drain(..) {
                        let _ = table.decrement_refcount_or_revoke(cid);
                    }
                }
            }
        }

        let is_thread = (flags & CLONE_THREAD) != 0;
        let (fd_snapshot, cloexec_snapshot, cap_clone, thread_cap_refs): (
            Vec<(i32, crate::process::FileDescriptor, bool)>,
            Vec<i32>,
            crate::process::CapabilityTableInheritance,
            ThreadCloneCapRefs,
        ) = if share_files {
            let cap_clone = if is_thread {
                parent.share_capability_table()
            } else {
                let parent_files = parent.files.lock();
                let res =
                    parent.clone_capability_table_for_non_thread_clone(&[], true, &parent_files);
                drop(parent_files);
                match res {
                    Ok(cloned) => cloned,
                    Err(_) => {
                        drop(parent);
                        return Err(SyscallError::ENOMEM);
                    }
                }
            };
            (
                Vec::new(),
                Vec::new(),
                cap_clone,
                ThreadCloneCapRefs::empty(),
            )
        } else {
            let parent_files = parent.files.lock();
            let fd_snapshot = {
                let mut snap = Vec::new();
                let source_len = parent_files.fd_table.len();
                if snap.try_reserve_exact(source_len).is_err() {
                    drop(parent_files);
                    drop(parent);
                    return Err(SyscallError::ENOMEM);
                }
                let mut clone_failed = false;
                for (&fd, desc) in parent_files.fd_table.iter().take(source_len) {
                    let cloned = match desc.try_clone_box() {
                        Ok(cloned) => cloned,
                        Err(()) => {
                            clone_failed = true;
                            break;
                        }
                    };
                    let is_appraised = parent_files.is_appraised_script_fd(fd);
                    snap.push((fd, cloned, is_appraised));
                }
                if clone_failed {
                    // Socket/FileOps destructors may acquire foreign locks; never
                    // drop already-cloned descriptors under the parent PCB lock.
                    drop(parent_files);
                    drop(parent);
                    drop(snap);
                    return Err(SyscallError::ENOMEM);
                }
                snap
            };
            let cloexec_snapshot = {
                let mut snap = Vec::new();
                let source_len = parent_files.cloexec_fds.len();
                if snap.try_reserve_exact(source_len).is_err() {
                    drop(parent_files);
                    drop(parent);
                    drop(fd_snapshot);
                    return Err(SyscallError::ENOMEM);
                }
                snap.extend(parent_files.cloexec_fds.iter().take(source_len));
                snap
            };
            let (cap_res, thread_cap_refs) = if is_thread {
                // For `CLONE_THREAD` without `CLONE_FILES`, acquire every
                // copied FD's shared capability refcount while STILL holding
                // `parent_files` (`FilesTable -> CapTable` lock order) so a
                // concurrent sibling `close()` cannot revoke a snapshotted
                // capability before the child publishes its FD table.
                let shared = parent.share_capability_table();
                let mut refs = ThreadCloneCapRefs {
                    table: Some(shared.clone_table()),
                    caps: Vec::new(),
                };
                if refs.caps.try_reserve_exact(fd_snapshot.len()).is_err() {
                    drop(parent_files);
                    drop(parent);
                    drop(refs);
                    drop(fd_snapshot);
                    drop(cloexec_snapshot);
                    return Err(SyscallError::ENOMEM);
                }
                let mut bump_err: Option<SyscallError> = None;
                for (_, desc, _) in &fd_snapshot {
                    if let Some(cid) = desc.cap_id() {
                        match parent.capability_increment_refcount(cid) {
                            Ok(()) => refs.caps.push(cid),
                            Err(cap::CapError::OutOfMemory) => {
                                bump_err = Some(SyscallError::EMFILE);
                                break;
                            }
                            Err(_) => {
                                bump_err = Some(SyscallError::EBADF);
                                break;
                            }
                        }
                    }
                }
                if let Some(err) = bump_err {
                    drop(parent_files);
                    drop(parent);
                    drop(refs);
                    drop(fd_snapshot);
                    drop(cloexec_snapshot);
                    return Err(err);
                }
                (Ok(shared), refs)
            } else {
                (
                    parent.clone_capability_table_for_non_thread_clone(
                        &fd_snapshot,
                        false,
                        &parent_files,
                    ),
                    ThreadCloneCapRefs::empty(),
                )
            };
            drop(parent_files);
            let cap_clone = match cap_res {
                Ok(cloned) => cloned,
                Err(_) => {
                    drop(parent);
                    drop(thread_cap_refs);
                    drop(fd_snapshot);
                    drop(cloexec_snapshot);
                    return Err(SyscallError::ENOMEM);
                }
            };
            (fd_snapshot, cloexec_snapshot, cap_clone, thread_cap_refs)
        };

        // Do NOT Arc::clone(parent.mm) here for later
        // publication. The early snapshot is only used for the CLONE_VM decision
        // surface; the authoritative mm Arc is re-cloned under a re-validated
        // parent lock immediately before installing child.memory_space (below).
        // An early clone alone was insufficient: exec_from_bytes mutates the
        // same MmState Arc in place after its share_count gate, so a sibling
        // that attached to a mid-exec AS would observe rewritten bookkeeping
        // and/or a freed CR3.
        //
        // Snapshot exec_in_progress so CLONE_VM can fail-closed
        // before create_process when the parent is mid-exec (mutual exclusion
        // with the exec share_count→load_elf→commit window).
        let parent_exec_in_progress = parent.exec_in_progress;
        let environ_snapshot = if !parent.environ.is_empty() {
            mm::AdmittedVec::try_copy_from_slice(
                mm::HeapClass::CoreProcess,
                parent.environ.as_slice(),
            )
            .unwrap_or_else(|_| mm::AdmittedVec::new(mm::HeapClass::CoreProcess))
        } else {
            mm::AdmittedVec::new(mm::HeapClass::CoreProcess)
        };
        let cmdline_snapshot = if !parent.cmdline.is_empty() {
            mm::AdmittedVec::try_copy_from_slice(
                mm::HeapClass::CoreProcess,
                parent.cmdline.as_slice(),
            )
            .unwrap_or_else(|_| mm::AdmittedVec::new(mm::HeapClass::CoreProcess))
        } else {
            mm::AdmittedVec::new(mm::HeapClass::CoreProcess)
        };

        (
            parent.memory_space,
            parent.user_memory_space, // KPTI
            (flags & CLONE_THREAD != 0).then(|| Arc::clone(&parent.mm)),
            parent.tgid,
            parent.thread_group.clone(),
            parent_exec_in_progress, // mid-exec gate for CLONE_VM
            crate::process::ProcessNameSnapshot::from_parts(
                &parent.name,
                if flags & CLONE_THREAD != 0 {
                    "-thread"
                } else {
                    "-clone"
                },
            ),
            parent.priority,
            parent.cgroup_id,
            parent.cpuset_id,
            parent.allowed_cpus,
            parent.user_stack,
            parent.fs_base,
            parent.gs_base,
            parent.shared_credentials(),    // 获取凭证 Arc
            Arc::clone(&parent.fs),         // Handle; shared under CLONE_FS
            parent.effective_rlimits(), // [RLimit; N] is Copy — snapshot from shared ThreadGroup
            Arc::clone(&parent.sigactions), // Handle; shared under CLONE_SIGHAND
            parent.blocked,             // M0 item 5: u64 mask
            parent.sigaltstack,         // N4: inherit sigaltstack on CLONE_VM | CLONE_VFORK
            parent
                .seccomp_state
                .try_clone()
                .map_err(|_| SyscallError::ENOMEM)?,
            parent.seccomp_generation,
            parent.pledge_state.clone(),
            parent.seccomp_installing || parent.thread_group.is_seccomp_installing(),
            parent.pid_ns_for_children.clone(),   // PID namespace
            parent.mount_ns.clone(),              // Mount namespace
            parent.mount_ns_for_children.clone(), // Mount namespace for children
            parent.ipc_ns.clone(),                // IPC namespace
            parent.ipc_ns_for_children.clone(),   // IPC namespace for children
            parent.net_ns.clone(),                // Network namespace
            parent.net_ns_for_children.clone(),   // Network namespace for children
            parent.user_ns.clone(),               // User namespace
            parent.user_ns_for_children.clone(),  // User namespace for children
            parent.uts_ns.clone(),                // UTS namespace
            parent.cgroup_ns.clone(),             // Cgroup namespace
            parent.time_ns.clone(),               // Time namespace
            parent.time_ns_for_children.clone(),  // Time namespace for children
            fd_snapshot,                          // fd_table snapshot
            cloexec_snapshot,                     // cloexec_fds snapshot
            cap_clone,                            // cap_table clone
            thread_cap_refs,                      // CLONE_THREAD && !CLONE_FILES cap ref guard
            Arc::clone(&parent.files),            // fd table handle
            environ_snapshot,                     // /proc/<pid>/environ snapshot
            cmdline_snapshot,                     // /proc/<pid>/cmdline snapshot
        )
    };

    // Fail-closed validation for non-CLONE_VM + incompatible flags.
    // Fork (non-CLONE_VM path below at line 4618) creates an independent child with
    // inherited namespaces and cannot honor isolation/sharing/pointer-setup flags.
    // Reject the combination here (after capability checks and namespace snapshots
    // have passed, before any child creation) to prevent silent semantic bypass.
    // This makes the isolation bypass structurally impossible by blocking delegation
    // to sys_fork when incompatible flags are present.
    if flags & CLONE_VM == 0 && (flags & NON_VM_INCOMPATIBLE != 0 || !stack.is_null()) {
        return Err(SyscallError::EINVAL);
    }

    // 决定使用的地址空间
    let (child_space, is_shared_space) = if flags & CLONE_VM != 0 {
        // CLONE_VM: 共享父进程的地址空间
        //
        // fail-closed if the parent is mid-exec. exec_from_bytes
        // rewrites the live MmState Arc in place after its share_count gate
        // (with Process lock dropped for load_elf). Attaching a sibling to
        // that mid-exec AS yields stale-mm bookkeeping and can free the old
        // CR3 while the child still maps it. Early reject avoids create_process
        // work; the install site re-checks under the parent lock.
        if parent_exec_in_progress {
            return Err(SyscallError::EBUSY);
        }
        // Linux copy_process: a CLONE_VM child (non-thread) cannot enter a
        // different time namespace while sharing the parent's mm/vDSO.
        if flags & CLONE_THREAD == 0 && !Arc::ptr_eq(&parent_time_ns, &parent_time_ns_for_children)
        {
            return Err(SyscallError::EINVAL);
        }
        (parent_space, true)
    } else {
        // 不共享地址空间：使用 COW fork
        match crate::fork::sys_fork() {
            Ok((_child_pid, parent_view_pid)) => {
                // Policy and PID translation were prepared before COW
                // commit, and fork::sys_fork already published the child.
                return Ok(parent_view_pid);
            }
            Err(e) => {
                // Map MmapTransientState to EAGAIN (retriable)
                // to keep behavior consistent with the sys_fork() path.
                use crate::fork::ForkError;
                return Err(match e {
                    ForkError::ParentKilled => SyscallError::EINTR,
                    ForkError::CgroupPidsLimitExceeded
                    | ForkError::NprocLimitExceeded
                    | ForkError::CgroupFilesLimitExceeded
                    | ForkError::CgroupKilled
                    | ForkError::MmapTransientState
                    | ForkError::CredentialBusy
                    | ForkError::SchedulerAdmissionFailed => SyscallError::EAGAIN,
                    ForkError::SecurityDenied => SyscallError::EPERM,
                    ForkError::NamespaceTranslationFailed
                    | ForkError::InvalidUserFrame
                    | ForkError::InvalidChildTid => SyscallError::EFAULT,
                    ForkError::InvalidCloneParent => SyscallError::EINVAL,
                    _ => SyscallError::ENOMEM,
                });
            }
        }
    };

    // Truncate child name to prevent unbounded growth from
    // deeply nested clone chains. The old infallible format!() could
    // accumulate ~230KB names and panic under OOM.
    // parent_name is already a bounded stack snapshot; String
    // allocation happens only inside the admitted PCB constructor.
    let child_name = parent_name;

    // Snapshot the caller's effective host UID ONCE before creating any
    // namespaces so a multi-flag `clone` charges every namespace kind against
    // the exact same creator UID. Handle CLONE_NEWUSER first so any accompanying
    // CLONE_NEWNS records the newly created user namespace as its owner.
    let mut parent_rlimits = parent_rlimits;
    let (clone_creator_host_uid, clone_user_ns_prep) = {
        let auth = parent_credentials_arc.begin_authorization();
        let c = auth.read();
        if flags & CLONE_NEWUSER != 0 {
            let (parent_rlim_nproc_pair, parent_limit_epoch) =
                parent_thread_group.rlimit_nproc_with_epoch();
            let owner = c
                .namespace_owner(&parent_user_ns_for_children)
                .ok_or(SyscallError::EPERM)?;
            let host_euid = parent_user_ns_for_children
                .map_uid_from_ns(owner.0)
                .ok_or(SyscallError::EPERM)?;
            let host_ruid = c
                .host_real_ids(&parent_user_ns_for_children)
                .0
                .ok_or(SyscallError::EPERM)?;
            let nproc_limit = crate::process::enforced_nproc_rlimit(
                &c,
                &parent_user_ns_for_children,
                parent_rlim_nproc_pair.rlim_cur,
            );
            (
                host_euid,
                Some((
                    owner,
                    host_ruid,
                    nproc_limit,
                    parent_credentials_arc.generation(),
                    parent_limit_epoch,
                )),
            )
        } else {
            let host_uid = c
                .host_effective_ids(&parent_user_ns_for_children)
                .0
                .unwrap_or(u32::MAX);
            (host_uid, None)
        }
    };
    let (new_user_ns, new_user_ns_cred_gen, new_user_ns_limit_epoch) = if let Some((
        (owner_euid, owner_egid),
        host_ruid,
        parent_nproc_limit,
        cred_gen,
        limit_epoch,
    )) = clone_user_ns_prep
    {
        match crate::user_namespace::clone_user_namespace_with_owner_and_nproc(
            parent_user_ns_for_children.clone(),
            Some((owner_euid, owner_egid)),
            Some(clone_creator_host_uid),
            Some(host_ruid),
            parent_nproc_limit,
        ) {
            Ok(ns) => {
                // Audit emission moved to post-commit (after scheduler_permit.commit()).
                // Namespace creation succeeds here, but the audit SUCCESS record must reflect
                // the final committed state, not the prepare phase. Early emission causes audit
                // truth violation: a namespace that rolls back on later error still emitted SUCCESS.
                klog!(
                    Info,
                    "[sys_clone] Created new user namespace: id={}, level={}",
                    ns.id().raw(),
                    ns.level()
                );

                (Some(ns), Some(cred_gen), Some(limit_epoch))
            }
            Err(
                crate::user_namespace::UserNsError::MaxDepthExceeded
                | crate::user_namespace::UserNsError::MaxNamespaces
                | crate::user_namespace::UserNsError::NamespaceIdOverflow,
            ) => {
                klog_ratelimited!(
                    Error,
                    "[sys_clone] Failed to create user namespace: max depth/namespaces exceeded"
                );
                return Err(SyscallError::ENOSPC);
            }
            Err(e) => {
                klog!(
                    Error,
                    "[sys_clone] Failed to create user namespace: {:?}",
                    e
                );
                return Err(SyscallError::ENOMEM);
            }
        }
    } else {
        (None, None, None)
    };

    // Handle CLONE_NEWNS - create new mount namespace
    let (new_mount_ns, mut new_mount_table_guard, mut new_mount_fs_state, new_mount_fs_permit) =
        if flags & CLONE_NEWNS != 0 {
            let owner_user_ns = new_user_ns
                .as_ref()
                .unwrap_or(&parent_user_ns_for_children)
                .clone();
            match crate::mount_namespace::clone_namespace_with_owner_and_creator(
                parent_mount_ns.clone(),
                owner_user_ns,
                clone_creator_host_uid,
            ) {
                Ok(ns) => {
                    // Eagerly materialize mount namespace tables.
                    //
                    // Without eager materialization, the child namespace's mount table
                    // is created lazily on first VFS access. This creates a race where
                    // mounts added to the parent AFTER clone() but BEFORE the child's
                    // first VFS access would leak into the child, bypassing namespace
                    // isolation.
                    //
                    // Fix: Materialize both parent and child mount tables NOW to
                    // snapshot the parent's mount state at clone time.
                    materialize_namespace(&parent_mount_ns)?;
                    materialize_namespace(&ns)?;
                    // The VFS mount-table registry is a second
                    // publication surface.  Own the exact new namespace table
                    // until the child is scheduler-visible; every intervening
                    // clone error removes it by globally-unique namespace ID.
                    let guard = PreparedMountTableGuard {
                        ns: Arc::clone(&ns),
                        armed: true,
                    };
                    // Rebind child's root/cwd handles onto the cloned mount namespace
                    // so the child pins its own namespace mounts (preventing unmount of
                    // its own cwd leaf mount and detaching from parent namespace mounts).
                    let (parent_fs_state, parent_fs_umask) = parent_fs.snapshot();
                    let bindings = (crate::fs_context::callbacks()?.namespace_bindings)(
                        &parent_mount_ns,
                        &ns,
                        &parent_fs_state,
                    )?;

                    (
                        Some(ns),
                        Some(guard),
                        Some((bindings.state, parent_fs_umask)),
                        Some(bindings.permit),
                    )
                }
                Err(
                    crate::mount_namespace::MountNsError::MaxDepthExceeded
                    | crate::mount_namespace::MountNsError::MaxCountExceeded,
                ) => {
                    klog!(
                        Error,
                        "[sys_clone] Failed to create mount namespace: limit exceeded"
                    );
                    return Err(SyscallError::ENOSPC);
                }
                Err(crate::mount_namespace::MountNsError::NamespaceShuttingDown) => {
                    return Err(SyscallError::EAGAIN);
                }
                Err(e) => {
                    klog!(
                        Error,
                        "[sys_clone] Failed to create mount namespace: {:?}",
                        e
                    );
                    return Err(SyscallError::ENOMEM);
                }
            }
        } else {
            (None, None, None, None)
        };

    let effective_owner_user_ns = new_user_ns.as_ref().unwrap_or(&parent_user_ns_for_children);

    // Handle CLONE_NEWIPC - create new IPC namespace
    let new_ipc_ns = if flags & CLONE_NEWIPC != 0 {
        match crate::ipc_namespace::clone_ipc_namespace_in_user_ns(
            parent_ipc_ns_for_children.clone(),
            effective_owner_user_ns,
            clone_creator_host_uid,
        ) {
            Ok(ns) => {
                // Audit emission moved to post-commit (after scheduler_permit.commit()).
                // Namespace creation succeeds here, but the audit SUCCESS record must reflect
                // the final committed state, not the prepare phase. Early emission causes audit
                // truth violation: a namespace that rolls back on later error still emitted SUCCESS.
                klog!(
                    Info,
                    "[sys_clone] Created new IPC namespace: id={}, level={}",
                    ns.id().raw(),
                    ns.level()
                );

                Some(ns)
            }
            Err(crate::ipc_namespace::IpcNsError::MaxDepthExceeded) => {
                klog!(
                    Error,
                    "[sys_clone] Failed to create IPC namespace: max depth exceeded"
                );
                return Err(SyscallError::ENOSPC);
            }
            Err(
                crate::ipc_namespace::IpcNsError::MaxNamespaces
                | crate::ipc_namespace::IpcNsError::NamespaceIdOverflow,
            ) => {
                klog!(
                    Error,
                    "[sys_clone] Failed to create IPC namespace: max namespaces exceeded"
                );
                return Err(SyscallError::ENOSPC);
            }
            Err(e) => {
                klog!(Error, "[sys_clone] Failed to create IPC namespace: {:?}", e);
                return Err(SyscallError::ENOMEM);
            }
        }
    } else {
        None
    };

    // Handle CLONE_NEWUTS - create new UTS namespace
    let new_uts_ns = if flags & CLONE_NEWUTS != 0 {
        match crate::uts_namespace::clone_uts_namespace_in_user_ns(
            parent_uts_ns.clone(),
            effective_owner_user_ns,
            clone_creator_host_uid,
        ) {
            Ok(ns) => Some(ns),
            Err(
                crate::uts_namespace::UtsNsError::MaxDepthExceeded
                | crate::uts_namespace::UtsNsError::MaxNamespaces
                | crate::uts_namespace::UtsNsError::NamespaceIdOverflow,
            ) => return Err(SyscallError::ENOSPC),
            Err(_) => return Err(SyscallError::ENOMEM),
        }
    } else {
        None
    };

    // Handle CLONE_NEWCGROUP - create new cgroup namespace rooted at target/caller's cgroup
    let new_cgroup_ns = if flags & CLONE_NEWCGROUP != 0 {
        let cgroup_ns_root = resolved_into_cgroup_id.unwrap_or(parent_cgroup_id);
        match crate::cgroup_namespace::clone_cgroup_namespace_in_user_ns(
            parent_cgroup_ns.clone(),
            cgroup_ns_root,
            effective_owner_user_ns,
            clone_creator_host_uid,
        ) {
            Ok(ns) => Some(ns),
            Err(
                crate::cgroup_namespace::CgroupNsError::MaxDepthExceeded
                | crate::cgroup_namespace::CgroupNsError::MaxNamespaces
                | crate::cgroup_namespace::CgroupNsError::NamespaceIdOverflow,
            ) => return Err(SyscallError::ENOSPC),
            Err(_) => return Err(SyscallError::ENOMEM),
        }
    } else {
        None
    };

    // Handle CLONE_NEWNET - create new network namespace
    let new_net_ns = if flags & CLONE_NEWNET != 0 {
        let owner_user_ns = effective_owner_user_ns.clone();
        match crate::net_namespace::clone_net_namespace_in_user_ns_with_creator(
            parent_net_ns_for_children.clone(),
            owner_user_ns,
            clone_creator_host_uid,
        ) {
            Ok(ns) => {
                // Audit emission moved to post-commit (after scheduler_permit.commit()).
                // Namespace creation succeeds here, but the audit SUCCESS record must reflect
                // the final committed state, not the prepare phase. Early emission causes audit
                // truth violation: a namespace that rolls back on later error still emitted SUCCESS.
                klog!(
                    Info,
                    "[sys_clone] Created new network namespace: id={}, level={}, has_loopback={}",
                    ns.id().raw(),
                    ns.level(),
                    ns.has_loopback()
                );

                Some(ns)
            }
            Err(crate::net_namespace::NetNsError::MaxDepthExceeded) => {
                klog!(
                    Error,
                    "[sys_clone] Failed to create network namespace: max depth exceeded"
                );
                return Err(SyscallError::ENOSPC);
            }
            Err(
                crate::net_namespace::NetNsError::MaxNamespaces
                | crate::net_namespace::NetNsError::NamespaceIdOverflow,
            ) => {
                klog!(
                    Error,
                    "[sys_clone] Failed to create network namespace: max namespaces exceeded"
                );
                return Err(SyscallError::ENOSPC);
            }
            Err(e) => {
                klog!(
                    Error,
                    "[sys_clone] Failed to create network namespace: {:?}",
                    e
                );
                return Err(SyscallError::ENOMEM);
            }
        }
    } else {
        None
    };

    // Enforce hierarchical per-(user_ns, host_real_uid) RLIMIT_NPROC strictly
    // BEFORE PID / PID-namespace allocation, derived from one short-lived
    // nonblocking credential snapshot so private child credentials, heap
    // principal, and NPROC identity never diverge.
    let thread_shared_preinstalled = (flags
        & (CLONE_THREAD | CLONE_FS | CLONE_FILES | CLONE_SIGHAND))
        == (CLONE_THREAD | CLONE_FS | CLONE_FILES | CLONE_SIGHAND)
        && (flags & (CLONE_NEWPID | CLONE_NEWNS)) == 0;
    let (
        nproc_admission,
        mut deferred_thread_nproc,
        thread_admission_limit_epoch,
        prepared_private_credentials,
        private_child_host_uid,
    ) = if flags & CLONE_THREAD != 0 {
        // Hold the short-lived credential read across `try_acquire_for_group`
        // so concurrent `set*uid` cannot interleave between reading parent's
        // UID/capabilities and acquiring the group's provisional reservation.
        // `try_acquire_for_group` reads the authoritative shared `rlimit_nproc`
        // directly under `parent_thread_group.nproc` and returns its
        // `limit_epoch` so final revalidation catches concurrent limit lowers.
        let (res, admission_epoch, admission_limit_epoch) = {
            let parent_creds = parent_credentials_arc
                .try_read()
                .ok_or(SyscallError::EAGAIN)?;
            let uid = parent_creds
                .host_real_ids(&parent_user_ns)
                .0
                .ok_or(SyscallError::EAGAIN)?;
            let bypass = crate::process::nproc_bypass_allowed(&parent_creds, &parent_user_ns);
            let fallback_id = crate::process::NprocIdentity::new(Arc::clone(&parent_user_ns), uid);
            crate::process::NprocReservation::try_acquire_for_group(
                &parent_thread_group,
                fallback_id,
                bypass,
            )?
        };
        parent_arc
            .lock()
            .clear_nproc_exceeded_if_epoch_matches_locked(admission_epoch);
        if thread_shared_preinstalled {
            (
                crate::process::NprocAdmission::Reserved(res, admission_epoch),
                None,
                admission_limit_epoch,
                None,
                None,
            )
        } else {
            (
                crate::process::NprocAdmission::DeferredPendingThread,
                Some((res, admission_epoch)),
                admission_limit_epoch,
                None,
                None,
            )
        }
    } else {
        // Hold the short-lived credential read across `new_user_ns_cred_gen`,
        // synchronized shared-limit/epoch capture, standalone NPROC reservation,
        // and credential clone. Acquire NPROC FIRST so an `EAGAIN` rejection
        // performs zero heap allocation/deallocation under the read guard;
        // declare `nproc_slot` before `parent_creds` so OOM on `try_clone_from`
        // releases the read guard BEFORE dropping the reservation.
        let (credentials, host_uid, nproc_res, inherited_rlimit_nproc, parent_admission_epoch) = {
            let nproc_slot: crate::process::NprocReservation;
            let parent_creds = parent_credentials_arc
                .try_read()
                .ok_or(SyscallError::EAGAIN)?;
            if new_user_ns_cred_gen
                .is_some_and(|expected| expected != parent_credentials_arc.generation())
            {
                return Err(SyscallError::EAGAIN);
            }
            let uid = parent_creds
                .host_real_ids(&parent_user_ns)
                .0
                .ok_or(SyscallError::EAGAIN)?;
            let bypass = crate::process::nproc_bypass_allowed(&parent_creds, &parent_user_ns);
            let child_nproc_ns = new_user_ns
                .as_ref()
                .map(Arc::clone)
                .unwrap_or_else(|| Arc::clone(&parent_user_ns));
            let (slot, inherited_rlimit, admission_epoch) =
                crate::process::NprocReservation::try_acquire_standalone_from_group(
                    &parent_thread_group,
                    crate::process::NprocIdentity::new(child_nproc_ns, uid),
                    new_user_ns_limit_epoch,
                    bypass,
                )?;
            nproc_slot = slot;
            let mut credentials = crate::process::Credentials::try_clone_from(&parent_creds)
                .map_err(|_| SyscallError::ENOMEM)?;
            if new_user_ns.is_some() {
                credentials.inherit_dac_ids(&parent_user_ns);
                credentials.grant_new_user_ns_caps();
            }
            drop(parent_creds);
            (
                credentials,
                uid,
                nproc_slot,
                inherited_rlimit,
                admission_epoch,
            )
        };
        parent_rlimits[crate::process::RLIMIT_NPROC] = inherited_rlimit_nproc;
        parent_arc
            .lock()
            .clear_nproc_exceeded_if_epoch_matches_locked(parent_admission_epoch);
        let reservation = mm::try_reserve_heap(
            mm::HeapClass::CoreProcess,
            mm::arc_charge_bytes::<crate::process::SharedCredentials>()
                .map_err(|_| SyscallError::ENOMEM)?,
        )
        .map_err(|_| SyscallError::ENOMEM)?;
        let shared_creds = Arc::try_new(crate::process::SharedCredentials::new(credentials))
            .map_err(|_| SyscallError::ENOMEM)?;
        (
            crate::process::NprocAdmission::Reserved(nproc_res, 0),
            None,
            0,
            Some((shared_creds, reservation)),
            Some(host_uid),
        )
    };

    // Handle CLONE_NEWPID - create child in new PID namespace
    let mut parent_cap_table_clone = Some(parent_cap_table_clone);
    let (child_pid, child_arc, new_pid_ns) = if flags & CLONE_NEWPID != 0 {
        // Create a new child PID namespace
        let new_ns = crate::pid_namespace::PidNamespace::new_child_in_user_ns(
            Arc::clone(&parent_pid_ns_for_children),
            effective_owner_user_ns,
            clone_creator_host_uid,
        )
        .map_err(|e| {
            // Gate diagnostic println behind debug_assertions.
            kprintln!("[sys_clone] Failed to create PID namespace: {:?}", e);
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
        // Gate diagnostic println behind debug_assertions.
        kprintln!(
            "[sys_clone] Created new PID namespace: id={}, level={}",
            new_ns.id().raw(),
            new_ns.level()
        );
        // Create process in the new namespace (honoring `clone3(set_tid)`).
        let (child_pid, child_arc) = crate::process::create_process_for_clone_with_set_tid(
            child_name,
            parent_pid,
            parent_priority,
            &parent_arc,
            (
                Arc::clone(&new_ns),
                Arc::clone(&parent_mount_ns_for_children),
            ),
            &extra.set_tid[..extra.set_tid_len],
            nproc_admission,
        )
        .map_err(|e| match e {
            crate::process::ProcessCreateError::PidAlreadyExists => SyscallError::EEXIST,
            crate::process::ProcessCreateError::InvalidPid => SyscallError::EINVAL,
            _ => SyscallError::ENOMEM,
        })?;
        (child_pid, child_arc, Some(new_ns))
    } else if thread_shared_preinstalled {
        // Thread creation (`pthread_create`): install shared `cap_table`, `files`,
        // `sigactions`, and `fs` directly on PCB construction (skipping 4 discarded
        // heap Arc alloc/free/admission cycles including the 2 KiB `SignalTable`).
        let (child_pid, child_arc) = crate::process::create_process_arc_for_thread_with_set_tid(
            child_name,
            parent_pid,
            parent_priority,
            &parent_arc,
            (
                Arc::clone(&parent_pid_ns_for_children),
                Arc::clone(&parent_mount_ns_for_children),
            ),
            crate::process::ThreadSharedSubArcs {
                mm: parent_mm_snapshot.expect("CLONE_THREAD mm present"),
                thread_group: Arc::clone(&parent_thread_group),
                cap_table: parent_cap_table_clone
                    .take()
                    .expect("CLONE_THREAD cap_table inheritance present"),
                files: Arc::clone(&parent_files_table),
                sigactions: Arc::clone(&parent_sigactions),
                fs: Arc::clone(&parent_fs),
            },
            &extra.set_tid[..extra.set_tid_len],
            nproc_admission,
        )
        .map_err(|e| match e {
            crate::process::ProcessCreateError::PidAlreadyExists => SyscallError::EEXIST,
            crate::process::ProcessCreateError::InvalidPid => SyscallError::EINVAL,
            _ => SyscallError::ENOMEM,
        })?;
        (child_pid, child_arc, None)
    } else {
        // Regular process/thread creation: pass parent_arc + snapshotted namespaces
        // directly to skip 3 redundant PROCESS_TABLE + parent PCB lock acquisitions.
        let (child_pid, child_arc) = crate::process::create_process_arc_for_fork_with_set_tid(
            child_name,
            parent_pid,
            parent_priority,
            &parent_arc,
            (
                Arc::clone(&parent_pid_ns_for_children),
                Arc::clone(&parent_mount_ns_for_children),
            ),
            &extra.set_tid[..extra.set_tid_len],
            nproc_admission,
        )
        .map_err(|e| match e {
            crate::process::ProcessCreateError::PidAlreadyExists => SyscallError::EEXIST,
            crate::process::ProcessCreateError::InvalidPid => SyscallError::EINVAL,
            _ => SyscallError::ENOMEM,
        })?;
        (child_pid, child_arc, None)
    };

    // NEVER re-enter PROCESS_TABLE via get_process while
    // holding a published child's PCB lock — live scanners take PROCESS_TABLE then
    // each PCB (process.rs thread-group / table walks). Child → table is ABBA.
    //
    // All parent rechecks that need the table (live seccomp_installing, abort
    // retain on parent.children) run with the child lock DROPPED, then the child
    // is re-locked. parent_arc is already held as Arc so parent.lock() alone is
    // fine (does not touch PROCESS_TABLE).

    // Pre-child-lock: revalidate parent seccomp / group-exit flags without any
    // child PCB held. For CLONE_THREAD, the PROCESS_TABLE -> parent lock block
    // immediately below checks `parent.seccomp_installing` and `parent_thread_group.closed()`
    // atomically, so skip the redundant extra `parent_arc.lock()` here.
    let live_seccomp_installing = if flags & CLONE_THREAD != 0 {
        parent_seccomp_installing || parent_thread_group.is_seccomp_installing()
    } else {
        let parent = parent_arc.lock();
        parent.seccomp_installing || parent_thread_group.is_seccomp_installing()
    };
    // leader exec: a group draining for exec is closed like an exiting one.
    let live_group_exiting = parent_thread_group.closed();

    if (is_shared_space && (parent_seccomp_installing || live_seccomp_installing))
        || ((flags & CLONE_THREAD) != 0 && (parent_seccomp_installing || live_seccomp_installing))
    {
        // Never scheduled — drop Arc then cleanup (unlinks + wakes parent).
        drop(child_arc);
        cleanup_unscheduled_process(child_pid);
        kprintln!(
            "sys_clone: rejecting CLONE_VM/CLONE_THREAD during seccomp installation (pid={})",
            parent_pid
        );
        return Err(SyscallError::EBUSY);
    }
    if (flags & CLONE_THREAD) != 0 && live_group_exiting {
        drop(child_arc);
        cleanup_unscheduled_process(child_pid);
        return Err(SyscallError::EINTR);
    }

    // CLONE_THREAD identity publication linearizes under
    // PROCESS_TABLE with unshare(CLONE_NEWNS). Revalidate the exact namespace
    // sources before tgid becomes visible: clone-first makes unshare observe a
    // second member; unshare-first makes this stale clone abort.
    if flags & CLONE_THREAD != 0 {
        let mut disarmed_pending_group = None;
        let mut displaced_private_group = None;
        let stale_source = {
            let table = crate::process::PROCESS_TABLE.lock();
            let parent_in_table = table
                .get(parent_pid)
                .and_then(Option::as_ref)
                .is_some_and(|entry| Arc::ptr_eq(entry, &parent_arc));
            let child_in_table = table
                .get(child_pid)
                .and_then(Option::as_ref)
                .is_some_and(|entry| Arc::ptr_eq(entry, &child_arc));
            if !parent_in_table || !child_in_table {
                true
            } else {
                let parent = parent_arc.lock();
                let stale = !Arc::ptr_eq(&parent.mount_ns, &parent_mount_ns)
                    || !Arc::ptr_eq(&parent.pid_ns_for_children, &parent_pid_ns_for_children)
                    || parent.tgid != parent_tgid
                    || parent.seccomp_installing
                    || parent_thread_group.is_seccomp_installing()
                    || parent_thread_group.closed();
                if !stale {
                    // Cache the group's namespace-local id;
                    // the leader's own mapping disappears when it exits.
                    let ns_tgid = if parent.ns_tgid != 0 {
                        parent.ns_tgid
                    } else {
                        crate::pid_namespace::pid_in_owning_namespace(&parent.pid_ns_chain)
                            .unwrap_or(0)
                    };
                    let mut child = child_arc.lock();
                    child.tgid = parent_tgid;
                    child.ns_tgid = ns_tgid;
                    child.is_thread = true;
                    child.exit_signal = 0;
                    if !thread_shared_preinstalled {
                        let displaced = core::mem::replace(
                            &mut child.thread_group,
                            Arc::clone(&parent_thread_group),
                        );
                        if let Some((pending_res, admission_epoch)) = deferred_thread_nproc.take() {
                            disarmed_pending_group =
                                pending_res.attach_to_pcb_locked(&mut child, admission_epoch);
                        }
                        displaced_private_group = Some(displaced);
                        // PROCESS_TABLE is held here.
                        parent_thread_group.join_member_locked(child_pid);
                    }
                }
                stale
            }
        };
        drop(disarmed_pending_group);
        if let Some(displaced) = displaced_private_group {
            // Destroy the displaced temporary `ThreadGroup` strictly outside
            // `PROCESS_TABLE`, `parent`, and `child` locks so its destructor
            // (including `release_lingering_nproc_on_drop` and heap dealloc)
            // never runs inside an outer critical section.
            let freed = crate::process::drop_displaced(displaced);
            child_arc.lock().release_displaced_charge(freed);
        }
        if stale_source {
            drop(deferred_thread_nproc);
            cleanup_unscheduled_process(child_pid);
            return Err(SyscallError::EAGAIN);
        }
    }

    if let Some(uid) = private_child_host_uid {
        let child_owner = Arc::clone(&child_arc.lock().thread_group.heap_owner);
        if child_owner.try_rebind_host_uid(uid).is_err() {
            cleanup_unscheduled_process(child_pid);
            return Err(SyscallError::EAGAIN);
        }
    }

    {
        // for CLONE_VM, acquire `parent -> child` in canonical order
        // directly (avoiding an extra parent lock for `ptrace_irq_rip_rflags`
        // and an extra child lock/unlock before `parent -> child`).
        let (parent_overlay, parent_forced_tf, mut child) = if is_shared_space {
            let parent = parent_arc.lock();
            let overlay = parent.ptrace_irq_rip_rflags.rip_rflags();
            let forced_tf = parent.ptrace_forced_tf;
            let mut child = child_arc.lock();
            child.tid = child_pid;
            if flags & CLONE_THREAD != 0 {
                if parent_thread_group.closed() {
                    child.state = ProcessState::Terminated;
                    drop(child);
                    drop(parent);
                    drop(child_arc);
                    cleanup_unscheduled_process(child_pid);
                    return Err(SyscallError::EINTR);
                }
            } else {
                child.tgid = child_pid;
                child.is_thread = false;
                child.exit_signal = (flags & CLONE_CSIGNAL_MASK) as u8;
                // POSIX/Linux clone(2) without CLONE_THREAD inherits parent's
                // process group, session, and controlling terminal (same as fork).
                child.thread_group.inherit_job_control(&parent_thread_group);
            }
            if parent.exec_in_progress
                || parent.seccomp_installing
                || parent_thread_group.is_seccomp_installing()
                || (flags & CLONE_THREAD == 0 && parent.thread_group.exec_draining())
                || parent.memory_space != parent_space
                || parent.user_memory_space != parent_user_memory_space
                || parent.memory_space == 0
            {
                drop(child);
                drop(parent);
                drop(child_arc);
                cleanup_unscheduled_process(child_pid);
                kprintln!(
                    "sys_clone: rejecting CLONE_VM — parent mid-exec or address space changed (parent={})",
                    parent_pid
                );
                return Err(SyscallError::EBUSY);
            }
            mm::tlb_shootdown::clear_current_cpu_single_mm();
            child.memory_space = parent_space;
            child.user_memory_space = parent_user_memory_space;
            crate::process::share_parent_mm_locked(
                &parent,
                &mut child,
                (flags & CLONE_THREAD) == 0,
            );
            drop(parent);
            (overlay, forced_tf, child)
        } else {
            let (overlay, forced_tf) = {
                let p = parent_arc.lock();
                (p.ptrace_irq_rip_rflags.rip_rflags(), p.ptrace_forced_tf)
            };
            let mut child = child_arc.lock();
            child.tid = child_pid;
            if flags & CLONE_THREAD != 0 {
                if parent_thread_group.closed() {
                    child.state = ProcessState::Terminated;
                    drop(child);
                    drop(child_arc);
                    cleanup_unscheduled_process(child_pid);
                    return Err(SyscallError::EINTR);
                }
            } else {
                child.tgid = child_pid;
                child.is_thread = false;
                child.exit_signal = (flags & CLONE_CSIGNAL_MASK) as u8;
                // POSIX/Linux clone(2) without CLONE_THREAD inherits parent's
                // process group, session, and controlling terminal (same as fork).
                child.thread_group.inherit_job_control(&parent_thread_group);
            }
            child.memory_space = child_space;
            (overlay, forced_tf, child)
        };

        // 从当前 syscall 帧构建子进程上下文
        // 使用 syscall 帧而非 parent.context，因为后者是上次调度时的状态
        // + N3.5: Use closure-based API and inherit live FPU/SIMD/XSAVE state.
        let frame_applied = with_current_syscall_frame_and_fpu(|frame, fx| {
            let (parent_rip, parent_rflags) = parent_overlay.unwrap_or((frame.rcx, frame.r11));
            // Recheck the exact snapshot used for publication after any sleeps.
            let sp = clone_user_return(parent_rip, frame.rsp, stack as u64)?;
            child.fpu_used =
                crate::fpu::copy_fpu_state_into_default(&mut child.context.fx.data, fx);

            // 从 syscall 帧复制寄存器状态
            child.context.rax = 0; // 子进程 clone 返回值 = 0
            child.context.rbx = frame.rbx;
            child.context.rcx = frame.rcx;
            child.context.rdx = frame.rdx;
            child.context.rsi = frame.rsi;
            child.context.rdi = frame.rdi;
            child.context.rbp = frame.rbp;
            child.context.r8 = frame.r8;
            child.context.r9 = frame.r9;
            child.context.r10 = frame.r10;
            child.context.r11 = frame.r11;
            child.context.r12 = frame.r12;
            child.context.r13 = frame.r13;
            child.context.r14 = frame.r14;
            child.context.r15 = frame.r15;
            child.context.rip = parent_rip;
            // Clear kernel-forced single-step TF inherited from parent (`TIF_FORCED_TF`).
            child.context.rflags = if parent_forced_tf {
                parent_rflags & !0x0100
            } else {
                parent_rflags
            };
            // 用户态段选择子
            child.context.cs = 0x23; // USER_CODE_SELECTOR
            child.context.ss = 0x1b; // USER_DATA_SELECTOR

            // 设置栈指针
            child.context.rsp = sp;
            if !stack.is_null() {
                child.context.rbp = sp; // 子线程清空 frame pointer
                child.user_stack = Some(VirtAddr::new(sp));
            } else {
                child.user_stack = parent_user_stack;
            }
            Ok::<(), SyscallError>(())
        });

        // If the syscall frame is unavailable (cleared by
        // a preemptive context switch racing switch_context's gs:[frame_ptr]=0 reset),
        // we MUST NOT fall back to `parent.context`.  That snapshot may contain ring-0
        // CS/SS, a stale kernel RSP, or state from a different scheduling epoch — any
        // of which would crash or escalate privilege once the child is scheduled.
        //
        // Instead, terminate the child and return EBUSY so the caller can retry.
        if let Err(error) = frame_applied.unwrap_or(Err(SyscallError::EBUSY)) {
            child.state = ProcessState::Terminated;
            child.memory_space = 0; // Do not free shared address space
            drop(child);
            kprintln!(
                "sys_clone: ABORT - unavailable or invalid user frame (pid={})",
                child_pid
            );
            // Child was never scheduled — use cleanup_unscheduled_process
            // (which atomically unlinks from parent under PROCESS_TABLE).
            cleanup_unscheduled_process(child_pid);
            return Err(error);
        }

        // 设置 TLS
        // 验证 TLS 基址是 canonical 且在用户空间范围内
        // 避免非法地址导致后续 WRMSR 时 #GP 内核崩溃
        if flags & CLONE_SETTLS != 0 {
            if !is_canonical(tls) || tls >= USER_SPACE_TOP as u64 {
                // 非法 TLS 地址：先释放child锁再清理，避免死锁
                // 标记进程为终止状态并清零共享地址空间引用
                child.state = ProcessState::Terminated;
                child.memory_space = 0; // 不释放共享地址空间
                drop(child);
                // Child was never scheduled — use cleanup_unscheduled_process
                // (which atomically unlinks from parent under PROCESS_TABLE).
                cleanup_unscheduled_process(child_pid);
                return Err(SyscallError::EINVAL);
            }
            child.fs_base = tls;
        } else {
            child.fs_base = parent_fs_base;
        }
        child.gs_base = parent_gs_base;

        // 设置 tid 指针
        if flags & CLONE_CHILD_SETTID != 0 {
            child.set_child_tid = child_tid as u64;
        }
        if flags & CLONE_CHILD_CLEARTID != 0 {
            child.clear_child_tid = child_tid as u64;
        }

        // Credential identity stays prepared until scheduler admission below
        // establishes Provisioning; the LSM check uses that same prepared Arc.
        // CLONE_FS shares the root/cwd/umask handle; otherwise the
        // child's own admitted handle receives either namespace-rebound root/cwd
        // bindings (CLONE_NEWNS) or a copy of the parent's handle. Displaced handles
        // are dropped with `displaced_sigactions`, after the child guard.
        let (displaced_fs, displaced_fs_state) = if thread_shared_preinstalled {
            (None, None)
        } else if flags & CLONE_FS != 0 {
            (
                Some(core::mem::replace(&mut child.fs, Arc::clone(&parent_fs))),
                None,
            )
        } else if let Some((rebound_state, rebound_umask)) = new_mount_fs_state.take() {
            child.fs.set_umask(rebound_umask);
            (None, Some(child.fs.replace(rebound_state)))
        } else {
            child.fs.copy_from(&parent_fs);
            (None, None)
        };
        // Inherit rlimits on the CLONE_VM/THREAD manual-construction path
        // (the non-CLONE_VM path goes through fork_inner, which copies them too).
        // All POSIX rlimits are thread-group-shared (`kc-syscall-core-9`):
        // `CLONE_THREAD` children already share `parent_thread_group` (so we
        // must not overwrite concurrent sibling updates with a stale snapshot),
        // while non-`CLONE_THREAD` children copy the parent's snapshot into
        // their own independent `ThreadGroup`.
        if flags & CLONE_THREAD == 0 {
            child.thread_group.set_rlimits(parent_rlimits);
        }

        // CLONE_SIGHAND shares the parent's disposition table;
        // otherwise the child's own (already admitted) table receives a copy.
        // Only dispositions are shared. The mask and any inherited live
        // signal frames are private to this task. The displaced
        // private table is held in `displaced_sigactions` and dropped right
        // after the child guard below (no final Arc drop under a PCB lock).
        let displaced_sigactions = if thread_shared_preinstalled {
            None
        } else if flags & CLONE_SIGHAND != 0 {
            Some(core::mem::replace(
                &mut child.sigactions,
                Arc::clone(&parent_sigactions),
            ))
        } else if extra.clear_sighand {
            child
                .sigactions
                .copy_from_clearing_handlers(&parent_sigactions, false);
            None
        } else {
            child.sigactions.copy_from(&parent_sigactions);
            None
        };
        child.blocked = parent_blocked;
        child.signal_frames = child_signal_frames;
        // + N4: Linux clone(2) disables sigaltstack when CLONE_VM is set
        // without CLONE_VFORK, while CLONE_VM | CLONE_VFORK inherits it (execve
        // still clears it on image replacement).
        child.sigaltstack = child_sigaltstack_for_clone(flags, parent_sigaltstack);

        // Publish the snapshotted sandbox state only while holding
        // parent -> child in canonical order and only if the committed seccomp
        // revision is unchanged.  The old post-create boolean sample missed an
        // install that completed between the initial snapshot and that sample:
        // `seccomp_installing` was false again while the child still received
        // the stale pre-install filter stack.
        drop(child);
        drop(displaced_fs_state);
        // Release the VFS topology read permit immediately after installing the
        // child's rebound root/cwd handles so CLONE_VM|CLONE_NEWNS|CLONE_VFORK
        // never parks the parent while holding the topology read lock.
        drop(new_mount_fs_permit);
        // (review D4): return the displaced tables' charge to the child.
        let freed = displaced_sigactions.map_or(0, crate::process::drop_displaced)
            + displaced_fs.map_or(0, crate::process::drop_displaced);
        if freed != 0 {
            child_arc.lock().release_displaced_charge(freed);
        }
        let parent = parent_arc.lock();
        let dl_fork_forbidden = parent.sched_policy == crate::sched_policy::SCHED_DEADLINE
            && !parent.sched_reset_on_fork;
        if parent.seccomp_installing
            || parent_thread_group.is_seccomp_installing()
            || parent.seccomp_generation != parent_seccomp_generation
            || dl_fork_forbidden
        {
            let err = if dl_fork_forbidden {
                SyscallError::EAGAIN
            } else {
                SyscallError::EBUSY
            };
            drop(parent);
            let mut child = child_arc.lock();
            child.state = ProcessState::Terminated;
            // This manual clone path shares the parent's address space.  The
            // unscheduled-child cleanup must not free either shared CR3.
            child.memory_space = 0;
            child.user_memory_space = 0;
            drop(child);
            drop(child_arc);
            cleanup_unscheduled_process(child_pid);
            return Err(err);
        }
        let mut child = child_arc.lock();
        child.inherit_sched_from(&parent);
        child.oom_score_adj = parent.oom_score_adj;
        child.pdeathsig = 0;
        child.is_child_subreaper = false;
        child.has_child_subreaper = parent.has_child_subreaper || parent.is_child_subreaper;
        child.environ = parent_environ_snapshot;
        child.cmdline = parent_cmdline_snapshot;
        child.seccomp_state = parent_seccomp_state;
        child.pledge_state = parent_pledge_state;
        child.landlock_domain = parent.landlock_domain.clone();
        child.lsm_attrs = parent.lsm_attrs.clone();
        child.personality = parent.personality;
        child.ioprio = parent.ioprio;
        child.numa_mempolicy = parent.numa_mempolicy;
        child.numa_nodemask = parent.numa_nodemask;
        child.numa_home_node = parent.numa_home_node;
        child.numa_interleave_cursor.store(
            parent
                .numa_interleave_cursor
                .load(core::sync::atomic::Ordering::Relaxed),
            core::sync::atomic::Ordering::Relaxed,
        );
        child.session_keyring = if new_user_ns.is_some()
            || !Arc::ptr_eq(&parent.user_ns, &parent_user_ns_for_children)
        {
            0
        } else {
            parent.session_keyring
        };
        child.spec_ctrl_flags.store(
            parent
                .spec_ctrl_flags
                .load(core::sync::atomic::Ordering::Acquire),
            core::sync::atomic::Ordering::Release,
        );
        child.sync_seccomp_or_pledge_flag();
        // Keep the parent locked until both assignments are visible.  A new
        // installation therefore cannot commit in the snapshot->publish gap.
        drop(parent);

        // step 3: CLONE_FILES (inside a thread group) shares the
        // creator's table; the owner count makes the last exit close it. The
        // child's own table being displaced is empty and was never published,
        // so dropping it (at the end of this block) runs no descriptor drop.
        let displaced_files = if thread_shared_preinstalled {
            None
        } else if share_files {
            parent_files_table.lock().add_owner();
            Some(core::mem::replace(
                &mut child.files,
                Arc::clone(&parent_files_table),
            ))
        } else {
            None
        };
        drop(parent_files_table);
        // (review D4): the empty displaced table is freed here.
        if let Some(displaced) = displaced_files {
            let freed = crate::process::drop_displaced(displaced);
            child.release_displaced_charge(freed);
        }

        // Use pre-captured fd_table snapshot instead of re-acquiring
        // parent lock (which would create child→parent lock order inversion).
        if !share_files {
            // Admit both retained containers before consuming
            // any descriptor clone. Publication below is allocation-free; on
            // refusal the snapshots are dropped only after the PCB lock.
            let child_files = Arc::clone(&child.files);
            let mut child_files = child_files.lock();
            let max_cloexec_fd = parent_cloexec_snapshot.iter().copied().max().unwrap_or(-1);
            let max_appraised_fd = parent_fd_table_snapshot
                .iter()
                .filter(|(_, _, is_appraised)| *is_appraised)
                .map(|(fd, _, _)| *fd)
                .max()
                .unwrap_or(-1);
            let storage_ready = child_files
                .fd_table
                .ensure_capacity_for(parent_fd_table_snapshot.len())
                .and_then(|()| {
                    child_files
                        .cloexec_fds
                        .ensure_capacity_for(parent_cloexec_snapshot.len())
                })
                .and_then(|()| {
                    if max_cloexec_fd >= 128 {
                        child_files
                            .cloexec_fds
                            .ensure_capacity_for_fd(max_cloexec_fd)
                    } else {
                        Ok(())
                    }
                })
                .is_ok()
                && (max_appraised_fd < 128
                    || child_files
                        .ensure_high_reservations_for_fd(max_appraised_fd)
                        .is_ok());
            if !storage_ready {
                drop(child_files);
                child.state = ProcessState::Terminated;
                child.memory_space = 0;
                child.user_memory_space = 0;
                drop(child);
                drop(parent_fd_table_snapshot);
                drop(parent_cloexec_snapshot);
                cleanup_unscheduled_process(child_pid);
                return Err(SyscallError::ENOMEM);
            }
            for (fd, desc, is_appraised) in parent_fd_table_snapshot {
                if child_files
                    .fd_table
                    .insert_unique_reserved(fd, desc)
                    .is_err()
                {
                    panic!("prepared CLONE_FILES descriptor slot disappeared");
                }
                if is_appraised {
                    let _ = child_files.set_appraised_script_fd(fd, true);
                }
            }
            // Inherit the close-on-exec marks captured under the
            // parent lock. The rebuild is bounded by MAX_FD and runs OUTSIDE the
            // parent lock, so the infallible BTreeSet insert cannot panic while a
            // foreign lock is held. Matches fork.rs, closing the CLOEXEC-bypass
            // parity gap (VD-03) where a CLONE_FILES child silently lost CLOEXEC.
            for fd in parent_cloexec_snapshot {
                if child_files.cloexec_fds.insert_reserved(fd).is_err() {
                    panic!("prepared CLONE_FILES CLOEXEC slot disappeared");
                }
            }
        }

        // Use pre-captured cap_table clone instead of re-acquiring
        // parent lock. See snapshot above (under parent lock block).
        if let Some(cap_inheritance) = parent_cap_table_clone.take() {
            child.install_capability_table(cap_inheritance);
        }

        // Ownership of any `CLONE_THREAD && !CLONE_FILES` capability refcounts
        // pre-acquired under `parent.files.lock()` now transfers to `child`
        // (both `child.files` and `child.cap_table` are installed; subsequent
        // abort or exit cleans them up via `cleanup_unscheduled_process` /
        // `free_process_resources`).
        thread_clone_cap_refs.disarm();

        // Mount Namespace: Assign mount namespace to child
        if let Some(ref ns) = new_mount_ns {
            child.mount_ns = Arc::clone(ns);
            child.mount_ns_for_children = Arc::clone(ns);
        } else {
            if !Arc::ptr_eq(&child.mount_ns, &parent_mount_ns_for_children) {
                child.mount_ns = Arc::clone(&parent_mount_ns_for_children);
            }
            if !Arc::ptr_eq(&child.mount_ns_for_children, &parent_mount_ns_for_children) {
                child.mount_ns_for_children = Arc::clone(&parent_mount_ns_for_children);
            }
        }

        // IPC Namespace: Assign IPC namespace to child
        if let Some(ref ns) = new_ipc_ns {
            child.ipc_ns = Arc::clone(ns);
            child.ipc_ns_for_children = Arc::clone(ns);
        } else {
            if !Arc::ptr_eq(&child.ipc_ns, &parent_ipc_ns_for_children) {
                child.ipc_ns = Arc::clone(&parent_ipc_ns_for_children);
            }
            if !Arc::ptr_eq(&child.ipc_ns_for_children, &parent_ipc_ns_for_children) {
                child.ipc_ns_for_children = Arc::clone(&parent_ipc_ns_for_children);
            }
        }

        // Network Namespace: Assign network namespace to child
        if let Some(ref ns) = new_net_ns {
            child.net_ns = Arc::clone(ns);
            child.net_ns_for_children = Arc::clone(ns);
        } else {
            if !Arc::ptr_eq(&child.net_ns, &parent_net_ns_for_children) {
                child.net_ns = Arc::clone(&parent_net_ns_for_children);
            }
            if !Arc::ptr_eq(&child.net_ns_for_children, &parent_net_ns_for_children) {
                child.net_ns_for_children = Arc::clone(&parent_net_ns_for_children);
            }
        }

        // User Namespace: Assign user namespace to child
        if let Some(ref ns) = new_user_ns {
            child.user_ns = Arc::clone(ns);
            child.user_ns_for_children = Arc::clone(ns);
        } else {
            if !Arc::ptr_eq(&child.user_ns, &parent_user_ns_for_children) {
                child.user_ns = Arc::clone(&parent_user_ns_for_children);
            }
            if !Arc::ptr_eq(&child.user_ns_for_children, &parent_user_ns_for_children) {
                child.user_ns_for_children = Arc::clone(&parent_user_ns_for_children);
            }
        }
        // UTS Namespace: Assign UTS namespace to child
        if let Some(ref ns) = new_uts_ns {
            child.uts_ns = Arc::clone(ns);
        } else if !Arc::ptr_eq(&child.uts_ns, &parent_uts_ns) {
            child.uts_ns = Arc::clone(&parent_uts_ns);
        }
        // Cgroup Namespace: Assign cgroup namespace to child
        if let Some(ref ns) = new_cgroup_ns {
            child.cgroup_ns = Arc::clone(ns);
        } else if !Arc::ptr_eq(&child.cgroup_ns, &parent_cgroup_ns) {
            child.cgroup_ns = Arc::clone(&parent_cgroup_ns);
        }
        // Time Namespace: CLONE_VM child stays in parent's active time_ns.
        if !Arc::ptr_eq(&child.time_ns, &parent_time_ns) {
            child.time_ns = Arc::clone(&parent_time_ns);
        }
        if !Arc::ptr_eq(&child.time_ns_for_children, &parent_time_ns_for_children) {
            child.time_ns_for_children = Arc::clone(&parent_time_ns_for_children);
        }
        // Pre-populate cgroup/cpuset fields under this existing child lock.
        child.set_cgroup_id(parent_cgroup_id);
        child.cpuset_id = parent_cpuset_id;
        child.allowed_cpus = parent_allowed_cpus;
        // This CLONE_VM path keeps the parent's mm.user_ns. Non-CLONE_VM
        // creation returns through sys_fork above, which copies the mm owner.

        // 设置进程状态为就绪
        child.enter_ready_at(crate::get_ticks());
    }

    // reconcile_clone_vm_mmap_regions is no longer needed.
    // CLONE_VM children share the same Arc<Mutex<MmState>> as the parent,
    // so all updates are automatically visible to all siblings.

    // PID Namespace: Translate child's global PID to parent's namespace view
    //
    // Linux semantics: clone() returns the child's PID as seen from the parent's
    // namespace. This is the same PID the parent will use for kill(), waitpid(), etc.
    //
    // For processes in the root namespace, this is the same as the global PID.
    // For processes in child namespaces, the parent sees a different PID.
    //
    // Translation failure returns EFAULT instead of leaking global PID.
    // Translation failure must clean up the unscheduled child.
    let (parent_view_pid, child_view_pid) =
        if flags & CLONE_NEWPID == 0 && parent_pid_ns_for_children.is_root() {
            (child_pid, child_pid)
        } else {
            let parent_view_pid = {
                let parent = parent_arc.lock();
                let owning_ns = crate::pid_namespace::owning_namespace(&parent.pid_ns_chain);
                if let Some(ns) = owning_ns {
                    crate::pid_namespace::pid_in_namespace(&ns, child_pid)
                } else {
                    Some(child_pid)
                }
            };
            let parent_view_pid = match parent_view_pid {
                Some(pid) => pid,
                None => {
                    cleanup_unscheduled_process(child_pid);
                    return Err(SyscallError::EFAULT);
                }
            };
            let child_view_pid = {
                let child = child_arc.lock();
                crate::pid_namespace::pid_in_owning_namespace(&child.pid_ns_chain)
            };
            let child_view_pid = match child_view_pid {
                Some(pid) => pid,
                None => {
                    cleanup_unscheduled_process(child_pid);
                    return Err(SyscallError::EFAULT);
                }
            };
            (parent_view_pid, child_view_pid)
        };

    // Move LSM check BEFORE user memory writes to prevent observable
    // side effects when policy denies the clone. Previously, copy_to_user wrote the
    // child TID to user memory before the LSM gate, creating a side channel. Also,
    // copy_to_user failure (EFAULT) returned immediately without cleaning up the
    // fully-constructed child process, leaking PID/kernel-stack/address-space.
    //
    // LSM hook: check if policy allows this fork/clone
    // Must be BEFORE user memory writes and scheduler notification
    // Keep the prepared (Arc, reservation) owner intact across every fallible
    // step. Tuple fields drop in order: the allocation must be released before
    // its temporary credit on error. A separately bound reservation would drop
    // before the earlier Arc local. Installation consumes only this Arc clone.
    let child_credentials = prepared_private_credentials
        .as_ref()
        .map(|(credentials, _reservation)| Arc::clone(credentials))
        .unwrap_or_else(|| Arc::clone(&parent_credentials_arc));
    enforce_lsm_task_fork_arcs(
        &parent_arc,
        &child_arc,
        parent_pid,
        child_pid,
        &child_credentials,
    )?;

    // Propagate cgroup + cpuset membership for sys_clone tasks.
    //
    // create_process() initializes cgroup_id=0 (root). Without explicit
    // attachment, CLONE_THREAD tasks bypass pids.max, memory.max, and cpu.max
    // — a container escape via resource exhaustion. The fork path (fork.rs:73-148)
    // handles this correctly; this brings sys_clone to parity.
    //
    // Must be AFTER enforce_lsm_task_fork() because that helper uses
    // cleanup_unscheduled_process() which skips cgroup/cpuset teardown.
    // We attach here so rollback paths below can detach symmetrically.
    //
    // For CLONE_VM, the early parent_cgroup_id snapshot (captured
    // under parent lock at line ~2802) may be stale — cgroup migration could
    // have changed the parent's cgroup_id between snapshot and here.  By this
    // point, child.memory_space is set (line ~3195), making share_count > 1,
    // which blocks further migration via R148-5.  Re-read the parent's
    // cgroup_id now to get the stable, post-migration value.
    let live_parent_cgroup_id = if is_shared_space {
        let live_cg = parent_arc.lock().cgroup_id;
        if let Some(target_cg) = resolved_into_cgroup_id {
            if target_cg != live_cg {
                cleanup_unscheduled_process(child_pid);
                return Err(SyscallError::EINVAL);
            }
        }
        live_cg
    } else {
        resolved_into_cgroup_id.unwrap_or(parent_cgroup_id)
    };
    if !crate::cgroup::check_fork_allowed(live_parent_cgroup_id) {
        cleanup_unscheduled_process(child_pid);
        return Err(SyscallError::EAGAIN);
    }

    if live_parent_cgroup_id != parent_cgroup_id {
        child_arc.lock().set_cgroup_id(live_parent_cgroup_id);
    }
    let parent_cgroup_id = live_parent_cgroup_id;

    // Centralized post-publication rollback helper: never frees parent child-list
    // backing under the parent PCB lock and ALWAYS wakes parent + tracer-group
    // waiters so no concurrent `wait*` caller can sleep indefinitely.
    let cleanup_clone_child_and_wake =
        |detach_cgroup: bool,
         leave_cpuset: bool,
         rolled_back_tracer_group: Option<Arc<crate::process::ThreadGroup>>| {
            if detach_cgroup {
                if let Some(cg) = crate::cgroup::lookup_cgroup(parent_cgroup_id) {
                    let _ = cg.detach_task(child_pid as u64);
                }
            }
            if leave_cpuset {
                crate::process::notify_cpuset_task_left(parent_cpuset_id);
            }
            let retired_parent_children = get_process(parent_pid)
                .and_then(|p| p.lock().remove_child_defer_reclaim(child_pid));
            drop(retired_parent_children);
            cleanup_unscheduled_process(child_pid);
            crate::process::wake_parent_for_restored_wait_event(parent_pid, child_pid);
            if let Some(ref tracer_group) = rolled_back_tracer_group {
                crate::process::wake_thread_group_for_restored_wait_event(tracer_group, child_pid);
            }
        };

    // Attach child to target cgroup serialized against any concurrent
    // `cgroup.kill` covering the target subtree (#440 kc-cgroup-ns-3).
    // Once this succeeds, `child_pid` is in `target_node.processes` ahead of
    // every overlapping/future kill snapshot so any subsequent `kill_subtree()`
    // delivers `SIGKILL` to `child_pid` exactly once.
    if let Err(attach_err) = crate::cgroup::attach_task_serialized_against_kill(
        parent_cgroup_id,
        child_pid as u64,
        resolved_into_cgroup_id.is_some(),
        || {
            parent_arc
                .lock()
                .pending_kill
                .load(core::sync::atomic::Ordering::Acquire)
        },
    ) {
        cleanup_clone_child_and_wake(false, false, None);
        return Err(match attach_err {
            crate::cgroup::KillSafeAttachError::ParentKilled => SyscallError::EINTR,
            crate::cgroup::KillSafeAttachError::CgroupNotFound => SyscallError::ENOENT,
            crate::cgroup::KillSafeAttachError::PidsLimitExceeded
            | crate::cgroup::KillSafeAttachError::KillActive => SyscallError::EAGAIN,
        });
    }

    // Reserve scheduler storage before user-visible TID writes and
    // before the final FD charge. The child remains Provisioning in the queue;
    // all later failures cancel the exact slot before tearing the PCB down.
    let scheduler_permit = match crate::process::prepare_clone_scheduler_add_process(
        Arc::clone(&child_arc),
        child_credentials,
    ) {
        Ok(permit) => permit,
        Err(_) => {
            cleanup_clone_child_and_wake(true, false, None);
            return Err(SyscallError::EAGAIN);
        }
    };
    // The PCB's admitted fixed charge now owns the installed credential Arc;
    // its temporary preparation reservation can be returned after installation.
    drop(prepared_private_credentials);

    // Cpuset: update task count after successful cgroup attach.
    crate::process::notify_cpuset_task_joined(parent_cpuset_id);

    // Stage ALL non-usercopy fallible resources (pidfd reservations, ptrace
    // auto-attach, and cgroup FD budget charge via RAII guard) BEFORE acquiring
    // `thread_nproc_auth` and BEFORE any user-visible TID/pidfd copyout so
    // ptrace/pidfd credential reads never contend with `thread_nproc_auth` and
    // no resource/kill/NPROC abort ever leaves stale TIDs or uninstalled FD
    // numbers in user memory.
    let pidfd_cap_authority = if extra.pidfd_ptr != 0 {
        Some(parent_arc.lock().capability_table_authority())
    } else {
        None
    };
    let pidfd_staged = if extra.pidfd_ptr != 0 {
        let (child_gen, child_group) = {
            let task = child_arc.lock();
            (task.generation, Arc::downgrade(&task.thread_group))
        };
        let creds = parent_arc.lock().shared_credentials();
        let stage_res: Result<_, SyscallError> = (|| {
            let descriptor =
                crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)
                    .map_err(|_| SyscallError::ENOMEM)?;
            let fd_res = FdPublicationReservation::try_new(Arc::clone(&parent_arc), true)?;
            let auth = creds.begin_authorization();
            let cap_res = {
                let p = parent_arc.lock();
                prepare_cap_allocation_authorized(&p, pidfd_cap_authority.as_ref().unwrap(), auth)?
            };
            let pfd = crate::event_fd::create_pidfd(child_pid, child_gen, child_group, false)?;
            Ok((descriptor, fd_res, cap_res, pfd))
        })();
        match stage_res {
            Ok(staged) => Some(staged),
            Err(e) => {
                drop(scheduler_permit);
                cleanup_clone_child_and_wake(true, true, None);
                return Err(e);
            }
        }
    } else {
        None
    };

    let ptrace_plan = match super::ptrace::prepare_child_ptrace_auto_attach(
        &parent_arc,
        &child_arc,
        child_pid,
        flags,
    ) {
        Ok(plan) => plan,
        Err(e) => {
            if let Some((_desc, _fd_res, _cap_res, pfd)) = pidfd_staged {
                crate::event_fd::close_pidfd(pfd.id);
            }
            drop(scheduler_permit);
            cleanup_clone_child_and_wake(true, true, None);
            return Err(e);
        }
    };

    // RAII guard for per-cgroup FD budget: charges before user-visible copyouts
    // while keeping `fds_charged_count == 0` until the final infallible commit
    // (preserving FD-CHARGE-LAST so `cleanup_unscheduled_process` never double-uncharges).
    struct CloneFdChargeGuard {
        cgroup_id: u64,
        fd_count: u64,
        committed: bool,
    }
    impl CloneFdChargeGuard {
        fn commit(&mut self) {
            self.committed = true;
        }
    }
    impl Drop for CloneFdChargeGuard {
        fn drop(&mut self) {
            if !self.committed && self.fd_count > 0 {
                crate::cgroup::uncharge_fds(self.cgroup_id, self.fd_count);
            }
        }
    }
    let child_fd_count = if share_files {
        0
    } else {
        let child = child_arc.lock();
        let count = child.files.lock().fd_table.len() as u64;
        count
    };
    let mut fd_charge_guard = CloneFdChargeGuard {
        cgroup_id: parent_cgroup_id,
        fd_count: 0,
        committed: false,
    };
    if child_fd_count > 0 {
        if crate::cgroup::try_charge_fds(parent_cgroup_id, child_fd_count).is_err() {
            let rolled_back_tracer_group =
                super::ptrace::rollback_child_ptrace_auto_attach(&child_arc, ptrace_plan);
            if let Some((_desc, _fd_res, _cap_res, pfd)) = pidfd_staged {
                crate::event_fd::close_pidfd(pfd.id);
            }
            drop(scheduler_permit);
            cleanup_clone_child_and_wake(true, true, rolled_back_tracer_group);
            return Err(SyscallError::EAGAIN);
        }
        fd_charge_guard.fd_count = child_fd_count;
    }

    // Mid-clone fatal-signal check BEFORE any user-visible TID/pidfd copyout:
    // if the parent received a fatal kill while constructing the child, roll
    // back cleanly and return `EINTR`. Any `cgroup.kill` starting after our
    // serialized cgroup attachment above already snapshots `child_pid` directly
    // and delivers `SIGKILL` exactly once.
    if parent_arc
        .lock()
        .pending_kill
        .load(core::sync::atomic::Ordering::Acquire)
    {
        let rolled_back_tracer_group =
            super::ptrace::rollback_child_ptrace_auto_attach(&child_arc, ptrace_plan);
        if let Some((_desc, _fd_res, _cap_res, pfd)) = pidfd_staged {
            crate::event_fd::close_pidfd(pfd.id);
        }
        drop(fd_charge_guard);
        drop(scheduler_permit);
        cleanup_clone_child_and_wake(true, true, rolled_back_tracer_group);
        return Err(SyscallError::EINTR);
    }

    // Stage and pin ALL user-visible outputs (`CLONE_PARENT_SETTID`,
    // `CLONE_CHILD_SETTID`, `CLONE_PIDFD`) under `ForkMmReservation` BEFORE
    // acquiring `thread_nproc_auth` and BEFORE writing a single byte to user
    // memory:
    // 1. All faultable demand/swap/COW page-in and reclaim finishes strictly
    //    outside `CredentialAuthorization` so credential writers are never
    //    stalled behind memory reclaim.
    // 2. Any faulting destination fails cleanly with ZERO stale TID/pidfd
    //    stores left visible in user memory.
    let (clone_mm_arc, clone_root_phys) = {
        let c = child_arc.lock();
        let root = if c.memory_space != 0 {
            c.memory_space
        } else {
            parent_space
        };
        (Arc::clone(&c.mm), root)
    };
    let clone_outputs_spec = [
        (
            if flags & CLONE_PARENT_SETTID != 0 {
                parent_tid as usize
            } else {
                0
            },
            parent_view_pid as u32,
        ),
        (
            if flags & CLONE_CHILD_SETTID != 0 {
                child_tid as usize
            } else {
                0
            },
            child_view_pid as u32,
        ),
        (
            pidfd_staged
                .as_ref()
                .map_or(0, |_| extra.pidfd_ptr as usize),
            pidfd_staged
                .as_ref()
                .map_or(0, |(_, fd_res, _, _)| fd_res.fd() as u32),
        ),
    ];
    let prepared_clone_outputs = match crate::fork::PreparedUserWordWrites::prepare(
        &clone_mm_arc,
        clone_root_phys,
        &clone_outputs_spec,
    ) {
        Ok(plan) => plan,
        Err(e) => {
            let rolled_back_tracer_group =
                super::ptrace::rollback_child_ptrace_auto_attach(&child_arc, ptrace_plan);
            if let Some((_desc, _fd_res, _cap_res, pfd)) = pidfd_staged {
                crate::event_fd::close_pidfd(pfd.id);
            }
            drop(fd_charge_guard);
            drop(scheduler_permit);
            cleanup_clone_child_and_wake(true, true, rolled_back_tracer_group);
            return Err(e);
        }
    };

    // For `CLONE_THREAD`, establish final post-migration NPROC admission
    // AFTER all faultable output preparation and BEFORE committing any
    // user-visible store. Holding `CredentialAuthorization` only across
    // guaranteed-infallible direct-map stores + `commit_pending_nproc_locked()`
    // freezes `uid_epoch` without ever spanning faultable usercopy or reclaim.
    let thread_nproc_auth = if flags & CLONE_THREAD != 0 {
        debug_assert_eq!(
            extra.pidfd_ptr, 0,
            "CLONE_PIDFD is forbidden with CLONE_THREAD"
        );
        match begin_clone_thread_nproc_commit_gate(
            &parent_credentials_arc,
            &child_arc,
            thread_admission_limit_epoch,
        ) {
            Ok(auth) => Some(auth),
            Err(e) => {
                drop(prepared_clone_outputs);
                let rolled_back_tracer_group =
                    super::ptrace::rollback_child_ptrace_auto_attach(&child_arc, ptrace_plan);
                drop(fd_charge_guard);
                drop(scheduler_permit);
                cleanup_clone_child_and_wake(true, true, rolled_back_tracer_group);
                return Err(e);
            }
        }
    } else {
        None
    };

    // All fallible operations have succeeded. Infallibly publish all pinned
    // user-visible outputs (`parent_tid`, `child_tid`, `pidfd`), promote the
    // child's provisional NPROC reservation (`reserved` -> `committed`) while
    // `thread_nproc_auth` still freezes `uid_epoch`, then release
    // `thread_nproc_auth` and `prepared_clone_outputs` before committing FD
    // charge, publishing staged `CLONE_PIDFD`, and scheduler runnability.
    prepared_clone_outputs.commit_infallible();
    child_arc.lock().commit_pending_nproc_locked();
    drop(thread_nproc_auth);
    drop(prepared_clone_outputs);
    fd_charge_guard.commit();
    if child_fd_count > 0 {
        child_arc.lock().files.lock().fds_charged_count = child_fd_count;
    }
    if let Some((descriptor, fd_res, cap_res, pfd)) = pidfd_staged {
        let cap_id = cap_res.cap_id();
        let cap_entry = cap::CapEntry::with_flags(
            cap::CapObject::PidFd(pfd.id),
            cap::CapRights::READ | cap::CapRights::WRITE,
            cap::CapFlags::empty(),
        );
        let grant = cap_res.install(cap_entry);
        let desc = descriptor.finalize(PidFdFile::new(cap_id, pfd.id, child_pid));
        let _fd = fd_res
            .install(desc)
            .expect("CLONE_PIDFD prepared FD publication invariant failed");
        let _ = grant.audit();
    }

    // A thread is not its creator's child. No rollback path
    // remains (cleanup_unscheduled_process reads `ppid == 0` as "joined a
    // cpuset", so this must follow the last one), and the child is not yet
    // runnable. `ppid == 0` keeps it out of SIGCHLD, parent wakes and wait*;
    // getppid reads the group leader instead.
    if flags & CLONE_THREAD != 0 {
        let retired = parent_arc.lock().remove_child_defer_reclaim(child_pid);
        drop(retired);
        child_arc.lock().ppid = 0;
        crate::process::bump_syscall_slow_event_seq();
    }

    // N4: Share parent's immutable `/proc/[pid]/exe` Arc into the cloned child
    // with zero per-clone heap allocation.
    let parent_exe = parent_arc.lock().exe_path.clone();
    if parent_exe.is_some() {
        child_arc.lock().exe_path = parent_exe;
    }

    // N4: Arm CLONE_VFORK parent/child handoff BEFORE publishing the child to
    // the scheduler so an immediate child execve/exit on another CPU cannot
    // race ahead of `vfork_waiting_child` / `vfork_parent` setup.
    let is_vfork = flags & CLONE_VFORK != 0;
    if is_vfork {
        parent_arc.lock().vfork_waiting_child = Some(child_pid);
        child_arc.lock().vfork_parent = Some(parent_pid);
    }

    // Allocation-free publication of the already-reserved queue entry.
    scheduler_permit.commit();
    if let Some(guard) = new_mount_table_guard.as_mut() {
        guard.commit();
    }

    // Post-commit audit emission for every namespace type.
    // Audit SUCCESS records must only be emitted after the child is committed to the scheduler.
    // Early emission (pre-commit) creates audit truth violations: if a later error causes rollback,
    // the audit log claims SUCCESS for a namespace that was never finalized.
    // This mirrors the mount namespace audit pattern.

    if let Some(ref new_ipc_ns) = new_ipc_ns {
        let parent_id = new_ipc_ns.parent().map(|p| p.id().raw()).unwrap_or(0);
        let _ = audit::emit(
            AuditKind::Process,
            AuditOutcome::Success,
            get_audit_subject(),
            AuditObject::Namespace {
                ns_id: new_ipc_ns.id().raw(),
                ns_type: CLONE_NEWIPC as u32,
                parent_id,
            },
            &[56, flags, CLONE_NEWIPC],
            0,
            crate::time::current_timestamp_ms(),
        );
    }

    if let Some(ref new_net_ns) = new_net_ns {
        let parent_id = new_net_ns.parent().map(|p| p.id().raw()).unwrap_or(0);
        let _ = audit::emit(
            AuditKind::Process,
            AuditOutcome::Success,
            get_audit_subject(),
            AuditObject::Namespace {
                ns_id: new_net_ns.id().raw(),
                ns_type: CLONE_NEWNET as u32,
                parent_id,
            },
            &[56, flags, CLONE_NEWNET],
            0,
            crate::time::current_timestamp_ms(),
        );
    }

    if let Some(ref new_user_ns) = new_user_ns {
        let parent_id = new_user_ns.parent().map(|p| p.id().raw()).unwrap_or(0);
        let _ = audit::emit(
            AuditKind::Process,
            AuditOutcome::Success,
            get_audit_subject(),
            AuditObject::Namespace {
                ns_id: new_user_ns.id().raw(),
                ns_type: CLONE_NEWUSER as u32,
                parent_id,
            },
            &[56, flags, CLONE_NEWUSER],
            0,
            crate::time::current_timestamp_ms(),
        );
    }

    if let Some(ref new_uts_ns) = new_uts_ns {
        let parent_id = new_uts_ns.parent().map(|p| p.id().raw()).unwrap_or(0);
        let _ = audit::emit(
            AuditKind::Process,
            AuditOutcome::Success,
            get_audit_subject(),
            AuditObject::Namespace {
                ns_id: new_uts_ns.id().raw(),
                ns_type: CLONE_NEWUTS as u32,
                parent_id,
            },
            &[56, flags, CLONE_NEWUTS],
            0,
            crate::time::current_timestamp_ms(),
        );
    }

    if let Some(ref new_cgroup_ns) = new_cgroup_ns {
        let parent_id = new_cgroup_ns.parent().map(|p| p.id().raw()).unwrap_or(0);
        let _ = audit::emit(
            AuditKind::Process,
            AuditOutcome::Success,
            get_audit_subject(),
            AuditObject::Namespace {
                ns_id: new_cgroup_ns.id().raw(),
                ns_type: CLONE_NEWCGROUP as u32,
                parent_id,
            },
            &[56, flags, CLONE_NEWCGROUP],
            0,
            crate::time::current_timestamp_ms(),
        );
    }

    if let Some(ref new_pid_ns) = new_pid_ns {
        let parent_id = new_pid_ns
            .parent()
            .map(|parent| parent.id().raw())
            .unwrap_or(0);
        let _ = audit::emit(
            AuditKind::Process,
            AuditOutcome::Success,
            get_audit_subject(),
            AuditObject::Namespace {
                ns_id: new_pid_ns.id().raw(),
                ns_type: CLONE_NEWPID as u32,
                parent_id,
            },
            &[56, flags, CLONE_NEWPID],
            0,
            crate::time::current_timestamp_ms(),
        );
    }

    // audit SUCCESS belongs to COMMIT, never PREPARE. Every clone
    // failure above leaves the guard armed, rolls the VFS table back, and emits
    // no success record for a namespace that was never published.
    if let Some(ns) = new_mount_ns.as_ref() {
        klog!(
            Info,
            "[sys_clone] Created new mount namespace: id={}, level={} (eagerly materialized)",
            ns.id().raw(),
            ns.level()
        );
        let parent_id = ns.parent().map(|p| p.id().raw()).unwrap_or(0);
        let _ = audit::emit(
            AuditKind::Process,
            AuditOutcome::Success,
            get_audit_subject(),
            AuditObject::Namespace {
                ns_id: ns.id().raw(),
                ns_type: CLONE_NEWNS as u32,
                parent_id,
            },
            &[56, flags, CLONE_NEWNS],
            0,
            crate::time::current_timestamp_ms(),
        );
    }

    // Gate clone completion debug print behind debug_assertions.
    // Leaks global child PID and clone flags.
    kprintln!(
        "sys_clone: parent={}, child={} (parent_view={}, child_view={}), flags=0x{:x}, is_thread={}",
        parent_pid,
        child_pid,
        parent_view_pid,
        child_view_pid,
        flags,
        flags & CLONE_THREAD != 0
    );

    // Drop the local child Arc before parking in parent-side ptrace event stops
    // or the CLONE_VFORK wait so an exiting child can be reaped cleanly.
    drop(child_arc);

    // Deliver parent-side `PTRACE_EVENT_{VFORK,CLONE,FORK}` stop after the child
    // is runnable and BEFORE the `CLONE_VFORK` wait loop (matching Linux).
    super::ptrace::deliver_ptrace_clone_event(parent_pid, ptrace_plan.clone());

    // N4: For CLONE_VFORK, suspend the calling parent thread until the child
    // detaches via execve() or completes exit teardown (Linux TASK_KILLABLE).
    if is_vfork {
        loop {
            let snapshot = crate::wait_kick::snapshot();
            {
                let mut parent = parent_arc.lock();
                if parent.vfork_waiting_child != Some(child_pid) {
                    if parent.state == ProcessState::Blocked {
                        parent.enter_ready_at(crate::get_ticks());
                    }
                    break;
                }
                if crate::process::wait_abort_locked(&parent) {
                    parent.vfork_waiting_child = None;
                    if parent.state == ProcessState::Blocked {
                        parent.enter_ready_at(crate::get_ticks());
                    }
                    break;
                }
                parent.enter_blocked_at(crate::get_ticks());
            }
            crate::drain_and_force_reschedule();
            if parent_arc.lock().state == ProcessState::Blocked {
                crate::wait_kick::halt_blocked_wait(snapshot);
            }
        }
        // Deliver `PTRACE_EVENT_VFORK_DONE` once the child exits or execs.
        super::ptrace::deliver_ptrace_vforkdone_event(parent_pid, ptrace_plan);
    }

    // Return namespace-local PID to parent (Linux semantics)
    Ok(parent_view_pid)
}

/// sys_wait - 等待子进程
///
/// 阻塞当前进程直到一个子进程终止，然后收割该僵尸进程并返回其 PID 和退出码。
///
/// # Arguments
///
/// * `status` - 指向用户态 i32 的指针，用于存储子进程的退出码。可为 NULL。
///
/// # Returns
///
/// * 成功：返回已终止子进程的 PID
/// * ECHILD：当前进程没有子进程
/// * EFAULT：status 指针无效
/// sys_wait4 - Linux-ABI wait4(pid, wstatus, options, rusage)
///
/// Formerly `sys_wait(status)` with any-child-only
/// semantics and the RAW exit code written to *status. Now:
/// - `pid_sel > 0`  → reap only that child (ECHILD if it is not a child);
/// - `pid_sel == -1` → reap any child (the historical behavior);
/// - `pid_sel == 0` / `< -1` (process-group selectors) → EINVAL, fail-closed:
///   the PCB tracks no process groups (D2-ABI census row);
/// - `WNOHANG` → returns 0 instead of blocking when nothing is reapable;
///   `WUNTRACED`/`WCONTINUED` are accepted and ignored (no job-control stop
///   reporting), unknown option bits → EINVAL;
/// - *wstatus gets the Linux encoding for a normal exit: (code & 0xff) << 8
///   (WIFEXITED true, WEXITSTATUS = code). Signal deaths surface as this
///   kernel's unified 128+sig exit code, i.e. as an "exited" status — the
///   single-exit-code model predates signaled-death wstatus encoding.
pub(super) fn sys_wait4(
    pid_sel: i64,
    status: *mut i32,
    options: i32,
    rusage: *mut u8,
    entry_proc: Option<ProcessArc>,
) -> SyscallResult {
    let mut opts = wait4_validate_options(options)?;
    opts.need_rusage = !rusage.is_null();
    let target = if pid_sel > 0 {
        WaitTarget::Pid(pid_sel as ProcessId)
    } else if pid_sel == -1 {
        WaitTarget::Any
    } else if pid_sel == 0 {
        let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let caller = entry_proc
            .as_ref()
            .cloned()
            .or_else(|| get_process(caller_pid))
            .ok_or(SyscallError::ESRCH)?;
        let pgid = caller.lock().thread_group.pgid();
        WaitTarget::GlobalPgid(pgid)
    } else {
        // pid_sel < -1: wait for any child whose PGID equals `-pid_sel`
        // in the caller's PID namespace (resolved directly during candidate
        // scanning so reaped leaders, >32 children, and sibling-thread waits
        // all work without misidentifying non-leader PIDs).
        WaitTarget::LocalPgid((-pid_sel) as ProcessId)
    };

    // The wstatus + rusage store is the core's `publish` step: it runs after a
    // child event is chosen and before the child is unlinked/cleaned up, so an
    // EFAULT leaves the event reportable and restores the parent to Ready.
    let publish = |outcome: &WaitOutcome| -> Result<(), SyscallError> {
        if !rusage.is_null() {
            let bytes = outcome.rusage.to_rusage().to_le_bytes();
            copy_to_user(rusage, &bytes)?;
        }
        if !status.is_null() {
            let wstatus: i32 = outcome.event.encode_wstatus();
            copy_to_user(status as *mut u8, &wstatus.to_ne_bytes())?;
        }
        Ok(())
    };

    match wait_reap_core_opts(target, opts, publish, entry_proc)? {
        Some(outcome) => Ok(outcome.view_pid),
        // WNOHANG with nothing reportable.
        None => Ok(0),
    }
}

pub(super) const WNOHANG: i32 = 0x1;
pub(super) const WUNTRACED: i32 = 0x2;
pub(super) const WCONTINUED: i32 = 0x8;
/// Linux `__WNOTHREAD` (`0x20000000`): wait only on direct children of the
/// calling thread, not on children of sibling threads in the same thread group.
pub(super) const __WNOTHREAD: i32 = 0x2000_0000;
/// Linux `__WALL` (`0x40000000`): wait on all children regardless of clone type,
/// including traced threads.
pub(super) const __WALL: i32 = 0x4000_0000;
/// Linux `__WCLONE` (`0x80000000`): wait only on clone children (`exit_signal != SIGCHLD`).
pub(super) const __WCLONE: i32 = 0x8000_0000u32 as i32;

/// Filter controlling which children match a wait call based on `exit_signal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WaitCloneFilter {
    /// Default (`0`): only children whose `exit_signal == SIGCHLD`.
    NonCloneOnly,
    /// `__WCLONE`: only children whose `exit_signal != SIGCHLD`.
    CloneOnly,
    /// `__WALL`: all children regardless of `exit_signal`.
    All,
}

#[inline]
pub(super) const fn matches_clone_filter(filter: WaitCloneFilter, exit_signal: u8) -> bool {
    match filter {
        WaitCloneFilter::All => true,
        WaitCloneFilter::NonCloneOnly => exit_signal == crate::signal::Signal::SIGCHLD.as_u8(),
        WaitCloneFilter::CloneOnly => exit_signal != crate::signal::Signal::SIGCHLD.as_u8(),
    }
}

/// Validate `wait4(2)` options mask, accepting
/// `WNOHANG | WUNTRACED | WCONTINUED | __WNOTHREAD | __WALL | __WCLONE`.
pub(super) fn wait4_validate_options(options: i32) -> Result<WaitOptions, SyscallError> {
    if options & !(WNOHANG | WUNTRACED | WCONTINUED | __WNOTHREAD | __WALL | __WCLONE) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let clone_filter = if options & __WALL != 0 {
        WaitCloneFilter::All
    } else if options & __WCLONE != 0 {
        WaitCloneFilter::CloneOnly
    } else {
        WaitCloneFilter::NonCloneOnly
    };
    Ok(WaitOptions {
        nohang: options & WNOHANG != 0,
        nowait: false,
        exited: true,
        stopped: options & WUNTRACED != 0,
        continued: options & WCONTINUED != 0,
        clone_filter,
        no_thread: options & __WNOTHREAD != 0,
        need_rusage: false,
    })
}

/// Which children a wait call will accept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WaitTarget {
    /// Any child (`wait4(-1, ..)`, `waitid(P_ALL, ..)`).
    Any,
    /// Exactly this child, named in the caller's PID namespace.
    Pid(ProcessId),
    /// Any child whose process group ID equals this global PGID
    /// (`wait4(0, ..)`, `waitid(P_PGID, 0, ..)`).
    GlobalPgid(ProcessId),
    /// Any child whose process group ID in the caller's PID namespace equals
    /// this local PGID (`wait4(-pgid, ..)`, `waitid(P_PGID, pgid, ..)`).
    LocalPgid(ProcessId),
    /// Exactly this child pinned by `(global_tgid, generation)` (`waitid(P_PIDFD, ..)`).
    PidFd {
        global_tgid: ProcessId,
        generation: u64,
    },
}

/// Which state transitions a wait call is willing to observe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WaitOptions {
    pub(super) nohang: bool,
    pub(super) nowait: bool,
    pub(super) exited: bool,
    pub(super) stopped: bool,
    pub(super) continued: bool,
    pub(super) clone_filter: WaitCloneFilter,
    pub(super) no_thread: bool,
    pub(super) need_rusage: bool,
}

/// State transition reported by `wait4` / `waitid`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WaitEventKind {
    Exited(i32),
    Signaled { sig: u8, dumped: bool },
    Stopped(u8),
    PtraceEvent { sig: u8, event: u8 },
    Continued,
}

impl WaitEventKind {
    /// Encode as Linux x86_64 `wait4` packed `wstatus`.
    #[inline]
    pub(super) const fn encode_wstatus(self) -> i32 {
        match self {
            Self::Exited(code) => (code & 0xff) << 8,
            Self::Signaled { sig, dumped } => ((sig as i32) & 0x7f) | if dumped { 0x80 } else { 0 },
            Self::Stopped(sig) => ((sig as i32) << 8) | 0x7f,
            Self::PtraceEvent { sig, event } => ((event as i32) << 16) | ((sig as i32) << 8) | 0x7f,
            Self::Continued => 0xffff,
        }
    }

    /// Encode as Linux x86_64 `waitid` `(si_code, si_status)`.
    #[inline]
    pub(super) const fn encode_waitid_code_status(self) -> (i32, i32) {
        match self {
            Self::Exited(code) => (CLD_EXITED, code & 0xff),
            Self::Signaled { sig, dumped } => {
                (if dumped { CLD_DUMPED } else { CLD_KILLED }, sig as i32)
            }
            Self::Stopped(sig) => (CLD_STOPPED, sig as i32),
            Self::PtraceEvent { sig, event } => (CLD_TRAPPED, ((event as i32) << 8) | (sig as i32)),
            Self::Continued => (CLD_CONTINUED, crate::signal::Signal::SIGCONT.as_i32()),
        }
    }
}

/// Compute the wait event for a reapable zombie leader under its PCB lock,
/// consulting the thread group's recorded fatal signal if a non-leader died
/// after the leader exited (closing any race window between `leave_locked` and
/// `claim_group_exit_report_locked`).
#[inline]
fn zombie_wait_event_locked(child: &crate::process::Process) -> WaitEventKind {
    // Prefer an established group-fatal outcome (from any member's fatal signal
    // or core dump) over an earlier non-group-fatal thread-only leader signal
    // (e.g. `SECCOMP_RET_KILL_THREAD` followed by a sibling's group-fatal SIGSEGV).
    let (grp_sig, grp_dumped) = child.thread_group.coredump_outcome();
    if grp_sig != 0 {
        return WaitEventKind::Signaled {
            sig: grp_sig as u8,
            dumped: grp_dumped,
        };
    }
    if child.term_sig != 0 {
        return WaitEventKind::Signaled {
            sig: child.term_sig,
            dumped: child.core_dumped,
        };
    }
    WaitEventKind::Exited(child.exit_code.unwrap_or(0))
}

#[cfg(test)]
pub(crate) fn zombie_wait_event_wstatus_for_test(child: &crate::process::Process) -> i32 {
    zombie_wait_event_locked(child).encode_wstatus()
}

/// Resource-usage snapshot captured from a waited-for child before cleanup.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct WaitChildRusage {
    pub(super) utime_ticks: u64,
    pub(super) stime_ticks: u64,
    pub(super) maxrss_kb: i64,
}

impl WaitChildRusage {
    #[inline]
    pub(super) fn from_child_locked(child: &crate::process::Process) -> Self {
        let self_s = child.sys_ticks_u64();
        let self_u = child.user_ticks();
        let (exited_u, exited_s) = child.thread_group.exited_member_ticks();
        let (cu, cs, cmaxrss) = child.thread_group.children_rusage();
        let self_rss = if !matches!(child.state, ProcessState::Zombie | ProcessState::Terminated) {
            let mm_peak = child.mm.lock().sample_hiwater_rss();
            child.thread_group.record_exit_maxrss_kb(mm_peak);
            child.thread_group.exit_maxrss_kb()
        } else {
            let recorded_rss = child.thread_group.exit_maxrss_kb();
            if recorded_rss > 0 {
                recorded_rss
            } else {
                (crate::process::compute_cgroup_charged_bytes(child) / 1024) as i64
            }
        };
        Self {
            utime_ticks: self_u.saturating_add(exited_u).saturating_add(cu),
            stime_ticks: self_s.saturating_add(exited_s).saturating_add(cs),
            maxrss_kb: self_rss.max(cmaxrss),
        }
    }

    /// Snapshot the entire live child thread group's CPU ticks (all live
    /// members + already-reaped members + reaped grandchildren) and refreshed
    /// resident high-water mark for `WUNTRACED`/`WCONTINUED`/ptrace-stop reports.
    /// Must be called with NO `PROCESS_TABLE` or PCB lock held.
    ///
    /// Uses `PROCESS_TABLE.read()` and the child group's tracked member list
    /// (`kc-syscall-core-7`) so unrelated processes are neither scanned nor
    /// locked.
    pub(super) fn refresh_live_group(child_pid: ProcessId, child_gen: u64, fallback: Self) -> Self {
        #[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
        selective_wait_tests::REFRESH_LIVE_GROUP_CALLS.with(|n| n.set(n.get() + 1));
        // First capture target's `(tgid, group, self_rss)` and check whether
        // the group has >16 members so any heap buffer is allocated outside
        // `PROCESS_TABLE.read()`.
        let (child_tgid, group, self_rss, single_member, single_u, single_s, need_heap) = {
            let table = crate::process::PROCESS_TABLE.read();
            let Some(target_arc) = table.get(child_pid).and_then(|s| s.as_ref()) else {
                return fallback;
            };
            let child = target_arc.lock();
            if child.generation != child_gen {
                return fallback;
            }
            let mm_peak = child.mm.lock().sample_hiwater_rss();
            child.thread_group.record_exit_maxrss_kb(mm_peak);
            let rss = child.thread_group.exit_maxrss_kb();
            let single = child.thread_group.members() <= 1;
            let need_heap = if single {
                0
            } else {
                match child.thread_group.try_snapshot_member_pids_inline() {
                    crate::process::MemberPidSnapshot::NeedHeap(n) => n,
                    _ => 0,
                }
            };
            (
                child.tgid,
                Arc::clone(&child.thread_group),
                rss,
                single,
                child.user_ticks(),
                child.sys_ticks_u64(),
                need_heap,
            )
        };

        if single_member {
            let (exited_u, exited_s) = group.exited_member_ticks();
            let (cu, cs, cmaxrss) = group.children_rusage();
            return Self {
                utime_ticks: single_u.saturating_add(exited_u).saturating_add(cu),
                stime_ticks: single_s.saturating_add(exited_s).saturating_add(cs),
                maxrss_kb: self_rss.max(cmaxrss),
            };
        }

        let mut heap_pids: Vec<ProcessId> = Vec::new();
        if need_heap > 0 {
            let _ = heap_pids.try_reserve_exact(need_heap.saturating_add(4));
        }

        let table = crate::process::PROCESS_TABLE.read();
        let expected_members = group.members();
        let mut live_u = 0u64;
        let mut live_s = 0u64;
        let mut matched = 0usize;

        let fast_complete = match group.try_snapshot_member_pids_inline() {
            crate::process::MemberPidSnapshot::Inline { pids, len } => {
                for &mpid in &pids[..len] {
                    if let Some(Some(arc)) = table.get(mpid) {
                        let p = arc.lock();
                        if p.tgid == child_tgid && Arc::ptr_eq(&p.thread_group, &group) {
                            live_u = live_u.saturating_add(p.user_ticks());
                            live_s = live_s.saturating_add(p.sys_ticks_u64());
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
                    if let Some(Some(arc)) = table.get(mpid) {
                        let p = arc.lock();
                        if p.tgid == child_tgid && Arc::ptr_eq(&p.thread_group, &group) {
                            live_u = live_u.saturating_add(p.user_ticks());
                            live_s = live_s.saturating_add(p.sys_ticks_u64());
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
            selective_wait_tests::GROUP_WAIT_FALLBACK_SCANS.with(|n| n.set(n.get() + 1));
            live_u = 0;
            live_s = 0;
            for slot in table.iter() {
                if let Some(arc) = slot {
                    let p = arc.lock();
                    if p.tgid == child_tgid && Arc::ptr_eq(&p.thread_group, &group) {
                        live_u = live_u.saturating_add(p.user_ticks());
                        live_s = live_s.saturating_add(p.sys_ticks_u64());
                    }
                }
            }
        }
        let (exited_u, exited_s) = group.exited_member_ticks();
        let (cu, cs, cmaxrss) = group.children_rusage();
        Self {
            utime_ticks: live_u.saturating_add(exited_u).saturating_add(cu),
            stime_ticks: live_s.saturating_add(exited_s).saturating_add(cs),
            maxrss_kb: self_rss.max(cmaxrss),
        }
    }

    #[inline]
    pub(super) fn to_rusage(self) -> super::sys::Rusage {
        let (u_sec, u_usec) = super::sys::ticks_to_timeval(self.utime_ticks);
        let (s_sec, s_usec) = super::sys::ticks_to_timeval(self.stime_ticks);
        super::sys::Rusage {
            ru_utime_sec: u_sec,
            ru_utime_usec: u_usec,
            ru_stime_sec: s_sec,
            ru_stime_usec: s_usec,
            ru_maxrss: self.maxrss_kb,
            ..Default::default()
        }
    }
}

/// A reported child event, described both globally and as the caller sees it.
pub(super) struct WaitOutcome {
    pub(super) global_pid: ProcessId,
    pub(super) view_pid: ProcessId,
    pub(super) event: WaitEventKind,
    /// Optional host-mapped KUID captured at exit (translated into the waiting
    /// caller's user namespace by `sys_waitid` for `si_uid` even after a non-child
    /// tracee is reaped by its natural parent).
    pub(super) host_uid: Option<Option<u32>>,
    /// Child's accumulated CPU + peak-RSS usage snapshot for `wait4`/`waitid` `rusage`.
    pub(super) rusage: WaitChildRusage,
}

/// Resolve the wake filter before publishing Blocked. A PID selector must
/// never temporarily admit sibling exits. Use the child's retained identity:
/// live namespace maps may already have been detached by exit.
///
/// No parent PCB guard is held while looking up or locking a child. The caller
/// MUST scan for reapable children after this returns: an exit during identity
/// resolution either precedes that scan or sees the published wait and wakes it.
/// False leaves the caller runnable so stale/incomplete child-list recovery can
/// run without ever falling back to an any-child wait for an unresolved PID.
pub(super) fn prepare_child_wait(
    parent: &crate::process::ProcessArc,
    pid: ProcessId,
    target: WaitTarget,
    children: &[ProcessId],
    namespace: &crate::pid_namespace::PidNamespaceArc,
    lookup: impl FnMut(ProcessId) -> Option<crate::process::ProcessArc>,
) -> Result<bool, SyscallError> {
    prepare_child_wait_checked(parent, pid, target, children, namespace, None, lookup)
}

pub(super) fn prepare_child_wait_checked(
    parent: &crate::process::ProcessArc,
    pid: ProcessId,
    target: WaitTarget,
    children: &[ProcessId],
    namespace: &crate::pid_namespace::PidNamespaceArc,
    expected_child_events: Option<u64>,
    lookup: impl FnMut(ProcessId) -> Option<crate::process::ProcessArc>,
) -> Result<bool, SyscallError> {
    prepare_child_wait_checked_inner(
        parent,
        pid,
        target,
        children,
        namespace,
        expected_child_events,
        true,
        lookup,
    )
}

fn prepare_child_wait_checked_inner(
    parent: &crate::process::ProcessArc,
    pid: ProcessId,
    target: WaitTarget,
    children: &[ProcessId],
    namespace: &crate::pid_namespace::PidNamespaceArc,
    expected_child_events: Option<u64>,
    allow_nonfatal_signal_eintr: bool,
    mut lookup: impl FnMut(ProcessId) -> Option<crate::process::ProcessArc>,
) -> Result<bool, SyscallError> {
    let parent_gen = if crate::process::active_ptrace_count() > 0 {
        Some(parent.lock().generation)
    } else {
        None
    };
    let wake_pid = match target {
        WaitTarget::Any | WaitTarget::GlobalPgid(_) | WaitTarget::LocalPgid(_) => Some(0),
        WaitTarget::Pid(want) => children.iter().find_map(|&global| {
            let child = lookup(global)?;
            let child = child.lock();
            if child.autoreap {
                return None;
            }
            let owned = child.ppid == pid
                || (child.tracer_pid == Some(pid)
                    && parent_gen.is_some_and(|g| child.tracer_generation == g));
            (owned && child.wait_pid_in_namespace(namespace) == Some(want)).then_some(global)
        }),
        WaitTarget::PidFd {
            global_tgid,
            generation,
        } => children.iter().find_map(|&global| {
            if global != global_tgid {
                return None;
            }
            let child = lookup(global)?;
            let child = child.lock();
            if child.autoreap || child.generation != generation {
                return None;
            }
            let owned = child.ppid == pid
                || (child.tracer_pid == Some(pid)
                    && parent_gen.is_some_and(|g| child.tracer_generation == g));
            owned.then_some(global)
        }),
    };
    let mut proc = parent.lock();
    // Signal/kill publishers take this same lock. Recheck immediately before
    // committing Blocked so an interrupt racing with identity resolution wins.
    // Under WNOHANG (`!allow_nonfatal_signal_eintr`), only fatal kills or exec
    // handoffs abort with `EINTR`; non-fatal signals still permit publishing
    // `Blocked` + `waiting_child` so an in-flight switch-out zombie settles via
    // `wake_reaper_after_switch()` instead of busy-spinning in `Ready` state.
    let abort_pending = if allow_nonfatal_signal_eintr {
        crate::signal::should_abort_pending_block(&proc)
    } else {
        crate::process::wait_abort_locked(&proc)
    };
    if abort_pending {
        proc.enter_ready_at(crate::get_ticks());
        proc.waiting_child = None;
        return Err(SyscallError::EINTR);
    }
    // If an already-reapable zombie was adopted (or a child exited) after
    // `children` was snapshotted, decline to publish Blocked on the stale
    // snapshot so the wait loop re-snapshots `proc.children` before halting.
    let stale_snapshot =
        expected_child_events.is_some_and(|seen| proc.thread_group.child_events() != seen);
    if let Some(global) = wake_pid.filter(|_| !stale_snapshot) {
        proc.enter_blocked_at(crate::get_ticks());
        proc.waiting_child = Some(global);
        Ok(true)
    } else {
        proc.enter_ready_at(crate::get_ticks());
        proc.waiting_child = None;
        Ok(false)
    }
}

#[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
pub(in crate::syscall) mod selective_wait_tests {
    extern crate std;

    use super::*;
    use crate::pid_namespace::{PidNamespace, PidNamespaceArc, PidNamespaceMembership};
    use crate::process::{Process, ProcessArc, ProcessNameSnapshot, ThreadGroup};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum GroupWaitPhase {
        Scanned,
        Checked,
        Blocked,
    }

    std::thread_local! {
        // Only the waiter under test sees these hooks. Parallel hosted tests
        // and the production kernel never acquire a test callback or barrier.
        static GROUP_WAIT_HOOK: std::cell::RefCell<Option<std::boxed::Box<dyn FnMut(GroupWaitPhase)>>> =
            const { std::cell::RefCell::new(None) };
        pub(super) static MEMBER_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        pub(super) static REFRESH_LIVE_GROUP_CALLS: std::cell::Cell<usize> =
            const { std::cell::Cell::new(0) };
        pub(super) static GROUP_WAIT_FALLBACK_SCANS: std::cell::Cell<usize> =
            const { std::cell::Cell::new(0) };
    }

    pub(in crate::syscall) fn reset_kc7_wait_telemetry() {
        REFRESH_LIVE_GROUP_CALLS.with(|n| n.set(0));
        GROUP_WAIT_FALLBACK_SCANS.with(|n| n.set(0));
    }

    pub(in crate::syscall) fn kc7_wait_telemetry() -> (usize, usize) {
        (
            REFRESH_LIVE_GROUP_CALLS.with(|n| n.get()),
            GROUP_WAIT_FALLBACK_SCANS.with(|n| n.get()),
        )
    }

    pub(super) fn group_wait_phase(phase: GroupWaitPhase) {
        GROUP_WAIT_HOOK.with_borrow_mut(|hook| {
            if let Some(hook) = hook {
                hook(phase);
            }
        });
    }

    struct GroupWaitHook;

    impl Drop for GroupWaitHook {
        fn drop(&mut self) {
            GROUP_WAIT_HOOK.with_borrow_mut(|hook| *hook = None);
        }
    }

    const HANDOFF_TIMEOUT: Duration = Duration::from_secs(10);

    fn pause_group_wait(
        phase: GroupWaitPhase,
        reached: &mpsc::Sender<GroupWaitPhase>,
        resume: &mpsc::Receiver<()>,
    ) {
        reached.send(phase).unwrap();
        resume
            .recv_timeout(HANDOFF_TIMEOUT)
            .expect("group wait interleaving did not finish");
    }

    fn fixture(pid: usize, ppid: usize, view_pid: usize, ns: &PidNamespaceArc) -> ProcessArc {
        mm::publish_heap_budgets();
        let process = Process::try_new_pcb(
            pid,
            ppid,
            ProcessNameSnapshot::from_parts("selective-wait", ""),
            120,
        )
        .unwrap();
        {
            let mut proc = process.lock();
            proc.pid_ns_chain.try_reserve(1).unwrap();
            proc.pid_ns_chain
                .push_reserved(PidNamespaceMembership {
                    ns: ns.clone(),
                    pid: view_pid,
                })
                .unwrap();
        }
        process
    }

    fn namespace() -> PidNamespaceArc {
        mm::publish_heap_budgets();
        PidNamespace::new_child(crate::pid_namespace::ROOT_PID_NAMESPACE.clone()).unwrap()
    }

    static GROUP_FIXTURE_SERIAL: spin::Mutex<()> = spin::Mutex::new(());

    /// Run the actual group scan/block loop and group notifier on published
    /// PCBs, without installing a scheduler callback or physical stacks. The
    /// caller is a non-leader waiting for another thread's children. WNOWAIT
    /// keeps synthetic zombies out of physical-resource teardown.
    struct GroupFixture {
        owner: ProcessArc,
        caller: ProcessArc,
        sibling: ProcessArc,
        target: ProcessArc,
        outsider: ProcessArc,
        group: Arc<ThreadGroup>,
        base: ProcessId,
        _serial: spin::MutexGuard<'static, ()>,
    }

    impl GroupFixture {
        fn new() -> Self {
            let serial = GROUP_FIXTURE_SERIAL.lock();
            let ns = namespace();
            // Reserve 5 contiguous, guaranteed-unique PID slots atomically under
            // `PROCESS_TABLE.write()` so parallel `process::` tests never race on
            // the same PID range between discovery and insertion.
            let pids = crate::process::reserve_test_pids::<5>();
            let base = pids[0];
            debug_assert_eq!(pids, [base, base + 1, base + 2, base + 3, base + 4]);
            let owner = fixture(base, 0, 1, &ns);
            let caller = fixture(base + 1, 0, 2, &ns);
            let sibling = fixture(base + 2, base, 3, &ns);
            let target = fixture(base + 3, base, 4, &ns);
            let outsider = fixture(base + 4, 0, 5, &ns);
            let group = owner.lock().thread_group.clone();
            {
                let mut proc = caller.lock();
                proc.thread_group = group.clone();
                proc.tgid = base;
                proc.ns_tgid = 1;
            }
            {
                let mut proc = owner.lock();
                proc.children.try_reserve_exact(2).unwrap();
                proc.children.push_reserved(base + 2).unwrap();
                proc.children.push_reserved(base + 3).unwrap();
            }
            // Matching PID alone must not wake a task outside the parent group.
            {
                let mut proc = outsider.lock();
                proc.enter_blocked_at(0);
                proc.waiting_child = Some(base + 3);
            }
            for (offset, proc) in [&owner, &caller, &sibling, &target, &outsider]
                .into_iter()
                .enumerate()
            {
                crate::process::insert_process_for_test(base + offset, proc.clone());
            }
            {
                let _table = crate::process::PROCESS_TABLE.lock();
                group.join_locked();
            }
            Self {
                owner,
                caller,
                sibling,
                target,
                outsider,
                group,
                base,
                _serial: serial,
            }
        }

        fn wait(
            &self,
            hook: impl FnMut(GroupWaitPhase) + 'static,
        ) -> Result<Option<WaitOutcome>, SyscallError> {
            GROUP_WAIT_HOOK.with_borrow_mut(|slot| {
                assert!(slot.is_none());
                *slot = Some(std::boxed::Box::new(hook));
            });
            let _hook = GroupWaitHook;
            assert_eq!(self.group.members(), 2);
            wait_reap_group(
                WaitTarget::Pid(4),
                false,
                true,
                |_| Ok(()),
                self.base + 1,
                &self.caller,
                &self.group,
            )
        }

        fn exit(&self, child: &ProcessArc, code: i32) -> bool {
            let pid = {
                let mut proc = child.lock();
                proc.state = ProcessState::Zombie;
                proc.exit_code = Some(code);
                proc.teardown_done
                    .store(true, core::sync::atomic::Ordering::Release);
                proc.pid
            };
            crate::process::wake_group_child_waiters(&self.group, pid)
        }

        fn assert_target(&self, result: Result<Option<WaitOutcome>, SyscallError>) {
            let outcome = result.unwrap().expect("target must be reported");
            assert_eq!(
                (outcome.global_pid, outcome.view_pid, outcome.event),
                (self.base + 3, 4, WaitEventKind::Exited(22))
            );
            let caller = self.caller.lock();
            assert_eq!(caller.state, ProcessState::Ready);
            assert_eq!(caller.waiting_child, None);
            assert_eq!(self.target.lock().state, ProcessState::Zombie);
            assert_eq!(self.outsider.lock().state, ProcessState::Blocked);
        }
    }

    impl Drop for GroupFixture {
        fn drop(&mut self) {
            let mut table = crate::process::PROCESS_TABLE.lock();
            for (offset, proc) in [
                &self.owner,
                &self.caller,
                &self.sibling,
                &self.target,
                &self.outsider,
            ]
            .into_iter()
            .enumerate()
            {
                let slot = &mut table[self.base + offset];
                if slot.as_ref().is_some_and(|entry| Arc::ptr_eq(entry, proc)) {
                    *slot = None;
                }
            }
            // Fixture fields retain the PCBs until after the table is unlocked.
        }
    }

    #[test]
    fn group_member_lookup_matches_linear_scan_with_logarithmic_probes() {
        assert_eq!(wait_member_generation(&[], 0), None);
        let members: Vec<_> = (0..1024).map(|i| (3 * i + 1, (i as u64) ^ 127)).collect();
        let queries = 3 * members.len() + 1;
        let mut linear_probes = 0;
        MEMBER_PROBES.set(0);
        for pid in 0..queries {
            let expected = members
                .iter()
                .find(|&&(member, _)| {
                    linear_probes += 1;
                    member == pid
                })
                .map(|&(_, generation)| generation);
            assert_eq!(wait_member_generation(&members, pid), expected);
        }
        let probes = MEMBER_PROBES.get();
        assert!(probes > 0 && probes <= queries * (members.len().ilog2() as usize + 2));
        assert!(probes < linear_probes);
    }

    #[test]
    fn group_wait_preserves_table_order_and_tracer_generations() {
        let fx = GroupFixture::new();
        let poll = |target| {
            wait_reap_group(
                target,
                true,
                true,
                |_| Ok(()),
                fx.base + 1,
                &fx.caller,
                &fx.group,
            )
        };
        let _cpu_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        fx.caller.lock().ppid = fx.base;
        fx.target.lock().ppid = fx.base + 1;
        fx.target.lock().thread_group.set_pgid(fx.base + 3);
        fx.exit(&fx.target, 22);
        fx.exit(&fx.sibling, 11);
        // A member is excluded even when its parent is also in the group.
        assert_eq!(poll(WaitTarget::Pid(2)).err(), Some(SyscallError::ECHILD));
        assert_eq!(poll(WaitTarget::Any).unwrap().unwrap().view_pid, 3);
        for target in [WaitTarget::Pid(4), WaitTarget::GlobalPgid(fx.base + 3)] {
            assert_eq!(poll(target).unwrap().unwrap().view_pid, 4);
        }

        struct ActiveTracer;
        impl Drop for ActiveTracer {
            fn drop(&mut self) {
                crate::process::dec_active_ptrace_count();
            }
        }
        crate::process::inc_active_ptrace_count();
        let _tracer = ActiveTracer;
        let generation = fx.owner.lock().generation;
        let stale = fx.caller.lock().generation;
        let tracee = WaitTarget::Pid(5);
        {
            let mut proc = fx.outsider.lock();
            proc.state = ProcessState::Stopped;
            proc.tracer_pid = Some(fx.base);
            proc.tracer_generation = stale;
            proc.ptrace_stopped = true;
            proc.ptrace_stop_pending = true;
        }
        assert_eq!(poll(tracee).err(), Some(SyscallError::ECHILD));
        fx.outsider.lock().tracer_generation = generation;
        assert!(matches!(
            poll(tracee).unwrap().unwrap().event,
            WaitEventKind::PtraceEvent { .. }
        ));
        {
            let mut proc = fx.outsider.lock();
            proc.state = ProcessState::Zombie;
            proc.tracer_pid = None;
            proc.ptrace_exit_tracer = Some((fx.base, core::num::NonZeroU64::new(stale).unwrap()));
        }
        assert_eq!(poll(tracee).err(), Some(SyscallError::ECHILD));
        fx.outsider.lock().ptrace_exit_tracer =
            Some((fx.base, core::num::NonZeroU64::new(generation).unwrap()));
        // A matching exit owner keeps a pending report waitable under WNOHANG.
        assert!(poll(tracee).unwrap().is_none());
    }

    #[test]
    fn incomplete_parent_table_scan_includes_unlisted_zombie_and_live_child() {
        let fx = GroupFixture::new();
        {
            let mut owner = fx.owner.lock();
            owner.remove_child(fx.base + 3);
            owner.children_incomplete = true;
            assert_eq!(owner.children.as_slice(), &[fx.base + 2]);
        }
        fx.exit(&fx.target, 22);
        let mut found = Vec::new();
        crate::process::for_each_child_batch(fx.base, |children| found.extend_from_slice(children));
        assert_eq!(found, [fx.base + 2, fx.base + 3]);
    }

    #[test]
    fn group_pid_wait_sibling_exit_does_not_wake_another_threads_waiter() {
        let fixture = GroupFixture::new();
        let (reached, phases) = mpsc::channel();
        let (resume, proceed) = mpsc::channel();
        std::thread::scope(|threads| {
            let waiter = threads.spawn(|| {
                fixture.wait(move |phase| {
                    if phase == GroupWaitPhase::Blocked {
                        pause_group_wait(phase, &reached, &proceed);
                    }
                })
            });
            assert_eq!(
                phases.recv_timeout(HANDOFF_TIMEOUT).unwrap(),
                GroupWaitPhase::Blocked
            );
            assert_eq!(fixture.caller.lock().state, ProcessState::Blocked);
            assert!(!fixture.exit(&fixture.sibling, 11));
            assert_eq!(fixture.caller.lock().state, ProcessState::Blocked);
            assert_eq!(fixture.caller.lock().waiting_child, Some(fixture.base + 3));
            assert!(fixture.exit(&fixture.target, 22));
            assert_eq!(fixture.caller.lock().state, ProcessState::Ready);
            resume.send(()).unwrap();
            fixture.assert_target(waiter.join().unwrap());
            assert_eq!(fixture.sibling.lock().state, ProcessState::Zombie);
        });
    }

    #[test]
    fn group_pid_wait_exit_after_scan_prevents_stale_block_publication() {
        let fixture = GroupFixture::new();
        let (reached, phases) = mpsc::channel();
        let (resume, proceed) = mpsc::channel();
        std::thread::scope(|threads| {
            let waiter = threads.spawn(|| {
                let mut first_scan = true;
                fixture.wait(move |phase| {
                    assert_ne!(phase, GroupWaitPhase::Blocked, "lost child event");
                    if phase == GroupWaitPhase::Scanned && first_scan {
                        first_scan = false;
                        pause_group_wait(phase, &reached, &proceed);
                    }
                })
            });
            assert_eq!(
                phases.recv_timeout(HANDOFF_TIMEOUT).unwrap(),
                GroupWaitPhase::Scanned
            );
            assert_eq!(fixture.group.child_events(), 0);
            assert!(!fixture.exit(&fixture.target, 22));
            assert_eq!(fixture.group.child_events(), 1);
            resume.send(()).unwrap();
            fixture.assert_target(waiter.join().unwrap());
        });
    }

    #[test]
    fn group_pid_wait_exit_after_event_check_wakes_the_published_wait() {
        let fixture = GroupFixture::new();
        let (reached, phases) = mpsc::channel();
        let (resume, proceed) = mpsc::channel();
        std::thread::scope(|threads| {
            let waiter = threads.spawn(|| {
                fixture.wait(move |phase| {
                    if phase != GroupWaitPhase::Scanned {
                        pause_group_wait(phase, &reached, &proceed);
                    }
                })
            });
            assert_eq!(
                phases.recv_timeout(HANDOFF_TIMEOUT).unwrap(),
                GroupWaitPhase::Checked
            );
            // The waiter still holds its PCB lock after reading child_events.
            // The notifier publishes the event, then must wait for that lock.
            assert!(fixture.caller.try_lock().is_none());
            let notifier = threads.spawn(|| fixture.exit(&fixture.target, 22));
            let deadline = Instant::now() + HANDOFF_TIMEOUT;
            while fixture.group.child_events() == 0 {
                assert!(Instant::now() < deadline, "child event was not published");
                std::thread::yield_now();
            }
            assert!(!notifier.is_finished());
            resume.send(()).unwrap();
            assert_eq!(
                phases.recv_timeout(HANDOFF_TIMEOUT).unwrap(),
                GroupWaitPhase::Blocked
            );
            assert!(notifier.join().unwrap(), "target exit must wake the waiter");
            assert_eq!(fixture.caller.lock().state, ProcessState::Ready);
            assert_eq!(fixture.caller.lock().waiting_child, None);
            resume.send(()).unwrap();
            fixture.assert_target(waiter.join().unwrap());
        });
    }

    #[test]
    fn selective_wait_sibling_exit_cannot_wake_between_publication_and_scan() {
        let ns = namespace();
        let parent = fixture(100, 1, 1, &ns);
        let fast = fixture(200, 100, 2, &ns);
        let slow = fixture(300, 100, 3, &ns);
        assert!(
            prepare_child_wait(&parent, 100, WaitTarget::Pid(3), &[200, 300], &ns, |pid| {
                assert!(
                    parent.try_lock().is_some(),
                    "parent/child locks must not nest"
                );
                Some(if pid == 200 {
                    fast.clone()
                } else {
                    slow.clone()
                })
            })
            .unwrap()
        );
        // Force the exact old race: a sibling exit arrives after publication,
        // before the first reapability scan. Exercise the production waker
        // shared by notification and the final switch-out handoff.
        let mut proc = parent.lock();
        assert!(!proc.wake_for_child_exit(200, 1));
        assert_eq!(proc.state, ProcessState::Blocked);
        assert_eq!(proc.waiting_child, Some(300));
        assert!(proc.wake_for_child_exit(300, 2));
        assert_eq!(proc.state, ProcessState::Ready);
        assert_eq!(proc.waiting_child, None);
        assert!(!proc.wake_for_child_exit(300, 3));
    }

    #[test]
    fn selective_wait_target_exit_during_resolution_is_visible_to_the_rescan() {
        let ns = namespace();
        let parent = fixture(100, 1, 1, &ns);
        let child = fixture(200, 100, 2, &ns);
        assert!(
            prepare_child_wait(&parent, 100, WaitTarget::Pid(2), &[200], &ns, |_| {
                // Exit before publication cannot wake a runnable parent. Its
                // zombie remains visible to the required post-publication scan.
                child.lock().state = ProcessState::Zombie;
                assert!(!parent.lock().wake_for_child_exit(200, 1));
                Some(child.clone())
            })
            .unwrap()
        );
        assert_eq!(child.lock().state, ProcessState::Zombie);
        assert_eq!(child.lock().wait_pid_in_namespace(&ns), Some(2));
        assert_eq!(parent.lock().waiting_child, Some(200));
        // Teardown/switch-out completing after publication still wakes it.
        assert!(parent.lock().wake_for_child_exit(200, 2));
    }

    #[test]
    fn selective_wait_missing_or_reparented_target_never_arms_any_child() {
        let ns = namespace();
        let parent = fixture(100, 1, 1, &ns);
        let stranger = fixture(200, 999, 2, &ns);
        // A scheduler may have declined the preceding switch; clear that old
        // wait when the identity is no longer a child of this parent.
        {
            let mut proc = parent.lock();
            proc.enter_blocked_at(0);
            proc.waiting_child = Some(200);
        }
        assert!(
            !prepare_child_wait(&parent, 100, WaitTarget::Pid(2), &[200, 300], &ns, |pid| {
                (pid == 200).then(|| stranger.clone())
            })
            .unwrap()
        );
        let mut proc = parent.lock();
        assert_eq!(proc.state, ProcessState::Ready);
        assert_eq!(proc.waiting_child, None);
        assert!(!proc.wake_for_child_exit(300, 1));
    }

    #[test]
    fn selective_wait_kill_during_resolution_prevents_blocking() {
        let ns = namespace();
        let parent = fixture(100, 1, 1, &ns);
        let child = fixture(200, 100, 2, &ns);
        assert_eq!(
            prepare_child_wait(&parent, 100, WaitTarget::Pid(2), &[200], &ns, |_| {
                parent
                    .lock()
                    .pending_kill
                    .store(true, core::sync::atomic::Ordering::Release);
                Some(child.clone())
            }),
            Err(SyscallError::EINTR)
        );
        assert_eq!(parent.lock().state, ProcessState::Ready);
        assert_eq!(parent.lock().waiting_child, None);
    }

    #[test]
    fn selective_wait_any_child_keeps_its_broad_wake_contract() {
        let ns = namespace();
        let parent = fixture(100, 1, 1, &ns);
        assert!(
            prepare_child_wait(&parent, 100, WaitTarget::Any, &[200], &ns, |_| {
                panic!("any-child wait needs no PID translation")
            })
            .unwrap()
        );
        let mut proc = parent.lock();
        assert_eq!(proc.waiting_child, Some(0));
        assert!(proc.wake_for_child_exit(200, 1));
        assert_eq!(proc.waiting_child, None);
    }

    #[test]
    fn wnohang_single_thread_settles_inflight_exiting_zombie_and_ignores_nonfatal_signals() {
        let _serial = GROUP_FIXTURE_SERIAL.lock();
        let _cpu_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let base = {
            let table = crate::process::PROCESS_TABLE.lock();
            (2048..4096)
                .step_by(2)
                .find(|base| {
                    (*base..*base + 2).all(|pid| table.get(pid).is_none_or(Option::is_none))
                })
                .expect("unused single-thread WNOHANG fixture slots")
        };
        let parent_pid = base;
        let child_pid = base + 1;

        let root_ns = crate::pid_namespace::ROOT_PID_NAMESPACE.clone();
        let parent = Process::try_new_pcb(
            parent_pid,
            0,
            ProcessNameSnapshot::from_parts("wnohang-parent", ""),
            120,
        )
        .unwrap();
        let child = Process::try_new_pcb(
            child_pid,
            parent_pid,
            ProcessNameSnapshot::from_parts("wnohang-child", ""),
            120,
        )
        .unwrap();
        let (child_gen, child_group) = {
            let task = child.lock();
            (task.generation, Arc::downgrade(&task.thread_group))
        };
        {
            let mut p = parent.lock();
            p.pid_ns_chain.try_reserve(1).unwrap();
            p.pid_ns_chain
                .push_reserved(PidNamespaceMembership {
                    ns: root_ns.clone(),
                    pid: parent_pid,
                })
                .unwrap();
            p.children.try_reserve_exact(1).unwrap();
            p.children.push_reserved(child_pid).unwrap();
        }
        {
            let mut c = child.lock();
            c.pid_ns_chain.try_reserve(1).unwrap();
            c.pid_ns_chain
                .push_reserved(PidNamespaceMembership {
                    ns: root_ns,
                    pid: child_pid,
                })
                .unwrap();
        }
        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            if table.len() < base + 2 {
                let missing = base + 2 - table.len();
                table.try_reserve_exact(missing).unwrap();
                while table.len() < base + 2 {
                    table.push_reserved(None).unwrap();
                }
            }
            table[parent_pid] = Some(parent.clone());
            table[child_pid] = Some(child.clone());
        }

        let pfd =
            crate::event_fd::create_pidfd(child_pid, child_gen, child_group, true).expect("pidfd");

        struct CleanupGuard {
            prev_pid: Option<ProcessId>,
            parent_pid: ProcessId,
            child_pid: ProcessId,
            pfd_id: u64,
            parent: ProcessArc,
            child: ProcessArc,
        }
        impl Drop for CleanupGuard {
            fn drop(&mut self) {
                crate::event_fd::close_pidfd(self.pfd_id);
                crate::process::set_current_pid(self.prev_pid);
                let mut table = crate::process::PROCESS_TABLE.lock();
                if table[self.parent_pid]
                    .as_ref()
                    .is_some_and(|e| Arc::ptr_eq(e, &self.parent))
                {
                    table[self.parent_pid] = None;
                }
                if table[self.child_pid]
                    .as_ref()
                    .is_some_and(|e| Arc::ptr_eq(e, &self.child))
                {
                    table[self.child_pid] = None;
                }
            }
        }
        let prev_pid = crate::process::current_pid();
        crate::process::set_current_pid(Some(parent_pid));
        let _cleanup = CleanupGuard {
            prev_pid,
            parent_pid,
            child_pid,
            pfd_id: pfd.id,
            parent: parent.clone(),
            child: child.clone(),
        };

        // Case 1 (`leave_live()` -> `publish_zombie_locked()` -> `teardown_done`
        // contract for BOTH `pidfd` and `WNOHANG`):
        // (a) `Running` with `live() == 0` (mid `cleanup_uprobes_for_tgid`),
        // (b) `Zombie` with `teardown_done == false` (mid post-Zombie teardown).
        // Neither may expose `pidfd` `POLLIN` nor block `WNOHANG`.
        {
            let mut c = child.lock();
            c.state = ProcessState::Running;
            assert!(c.thread_group.leave_live());
            assert!(!is_exiting_zombie_in_flight(&c, child_pid));
        }
        assert!(!pfd.poll_readiness().readable);
        assert!(wait_reap_core_with_parent(
            WaitTarget::PidFd {
                global_tgid: child_pid,
                generation: child_gen,
            },
            true,
            true,
            |_| Ok(()),
            Some(parent.clone()),
        )
        .unwrap()
        .is_none());

        {
            let mut c = child.lock();
            c.state = ProcessState::Zombie;
            c.exit_code = Some(0);
            c.teardown_done
                .store(false, core::sync::atomic::Ordering::Release);
            c.on_cpu.store(true, core::sync::atomic::Ordering::Release);
            assert!(!is_exiting_zombie_in_flight(&c, child_pid));
        }
        assert!(!pfd.poll_readiness().readable);
        assert!(wait_reap_core_with_parent(
            WaitTarget::PidFd {
                global_tgid: child_pid,
                generation: child_gen,
            },
            true,
            true,
            |_| Ok(()),
            Some(parent.clone()),
        )
        .unwrap()
        .is_none());

        // Case 2 (exact GNU `timeout` SIGCHLD / `poll(pidfd)` + `WNOHANG` race):
        // Child published `Zombie && teardown_done && members()==1` (so both
        // `SIGCHLD` and `pidfd` `POLLIN` are now observable) while `on_cpu=true`.
        // `WNOHANG` must settle the post-switch handoff and report the child.
        child
            .lock()
            .teardown_done
            .store(true, core::sync::atomic::Ordering::Release);
        assert!(pfd.poll_readiness().readable);
        assert!(!pfd.poll_readiness().hup);
        std::thread::scope(|threads| {
            let parent_ref = &parent;
            let child_ref = &child;
            let finisher = threads.spawn(move || {
                let deadline = Instant::now() + HANDOFF_TIMEOUT;
                while {
                    let p = parent_ref.lock();
                    !(p.state == ProcessState::Blocked && p.waiting_child == Some(child_pid))
                } {
                    assert!(
                        Instant::now() < deadline,
                        "WNOHANG must wait for in-flight on_cpu zombie instead of returning 0"
                    );
                    std::thread::yield_now();
                }
                // Mirror `finish_pending_prev()` -> `wake_reaper_after_switch()`:
                // hold parent and child locks together across clearing
                // `switch_reap_pending` and waking the parent.
                {
                    let c = child_ref.lock();
                    c.switch_reap_pending
                        .store(true, core::sync::atomic::Ordering::Release);
                    c.on_cpu.store(false, core::sync::atomic::Ordering::Release);
                }
                let mut p = parent_ref.lock();
                let c = child_ref.lock();
                c.switch_reap_pending
                    .store(false, core::sync::atomic::Ordering::Release);
                let _ = p.wake_for_child_exit(child_pid, 1);
            });
            let outcome = wait_reap_core_with_parent(
                WaitTarget::PidFd {
                    global_tgid: child_pid,
                    generation: child_gen,
                },
                true,
                true,
                |_| Ok(()),
                Some(parent.clone()),
            )
            .expect("WNOHANG must not fail")
            .expect("WNOHANG must report exited child once on_cpu clears");
            finisher.join().unwrap();
            assert_eq!(outcome.global_pid, child_pid);
            assert_eq!(outcome.event, WaitEventKind::Exited(0));
            assert_eq!(parent.lock().state, ProcessState::Ready);
            assert_eq!(parent.lock().waiting_child, None);
        });

        // Case 3: `switch_reap_pending=true` with an unmasked non-fatal signal
        // (`SIGUSR1` handler) pending on parent. WNOHANG must still publish
        // `Blocked` + `waiting_child` (never busy-spinning or failing `EINTR`)
        // and settle via `wake_for_child_exit`.
        {
            let mut p = parent.lock();
            let idx = (crate::signal::Signal::SIGUSR1.as_u8() - 1) as usize;
            p.sigactions.lock()[idx].handler = 0x40_1000;
            p.pending_signals.set(crate::signal::Signal::SIGUSR1);
            p.bump_task_slow_event_seq();
            assert!(crate::signal::has_deliverable_signal_locked(&p));
        }
        child
            .lock()
            .switch_reap_pending
            .store(true, core::sync::atomic::Ordering::Release);
        std::thread::scope(|threads| {
            let parent_ref = &parent;
            let child_ref = &child;
            let finisher = threads.spawn(move || {
                let deadline = Instant::now() + HANDOFF_TIMEOUT;
                while {
                    let p = parent_ref.lock();
                    !(p.state == ProcessState::Blocked && p.waiting_child == Some(0))
                } {
                    assert!(
                        Instant::now() < deadline,
                        "WNOHANG with pending non-fatal signal must enter Blocked while settling"
                    );
                    std::thread::yield_now();
                }
                let mut p = parent_ref.lock();
                let c = child_ref.lock();
                c.switch_reap_pending
                    .store(false, core::sync::atomic::Ordering::Release);
                let _ = p.wake_for_child_exit(child_pid, 2);
            });
            let outcome = wait_reap_core_with_parent(
                WaitTarget::Any,
                true,
                true,
                |_| Ok(()),
                Some(parent.clone()),
            )
            .expect("WNOHANG must not return EINTR for non-fatal pending signal")
            .expect("WNOHANG must settle switch_reap_pending and report child");
            finisher.join().unwrap();
            assert_eq!(outcome.global_pid, child_pid);
            assert_eq!(outcome.event, WaitEventKind::Exited(0));
            assert_eq!(parent.lock().state, ProcessState::Ready);
            assert_eq!(parent.lock().waiting_child, None);
        });
        {
            let mut p = parent.lock();
            p.pending_signals.clear(crate::signal::Signal::SIGUSR1);
            p.bump_task_slow_event_seq();
        }

        // Case 4: Consuming (`nowait = false`) slow-path WNOHANG skips a
        // sibling-claimed zombie (`wait_claimed == true`) without spinning,
        // and rolls back `wait_claimed` cleanly on `publish` `EFAULT`.
        child
            .lock()
            .wait_claimed
            .store(true, core::sync::atomic::Ordering::Release);
        assert!(wait_reap_core_with_parent(
            WaitTarget::Any,
            true,
            false,
            |_| Ok(()),
            Some(parent.clone()),
        )
        .unwrap()
        .is_none());
        child
            .lock()
            .wait_claimed
            .store(false, core::sync::atomic::Ordering::Release);
        assert_eq!(
            wait_reap_core_with_parent(
                WaitTarget::Any,
                true,
                false,
                |_| Err(SyscallError::EFAULT),
                Some(parent.clone()),
            )
            .err(),
            Some(SyscallError::EFAULT)
        );
        assert!(!child
            .lock()
            .wait_claimed
            .load(core::sync::atomic::Ordering::Acquire));

        // Case 5: Fatal `pending_kill` while settling an in-flight zombie
        // aborts with `EINTR` and leaves parent `Ready` with no `waiting_child`.
        child
            .lock()
            .on_cpu
            .store(true, core::sync::atomic::Ordering::Release);
        std::thread::scope(|threads| {
            let parent_ref = &parent;
            let killer = threads.spawn(move || {
                let deadline = Instant::now() + HANDOFF_TIMEOUT;
                while parent_ref.lock().state != ProcessState::Blocked {
                    assert!(Instant::now() < deadline);
                    std::thread::yield_now();
                }
                let mut p = parent_ref.lock();
                p.pending_kill
                    .store(true, core::sync::atomic::Ordering::Release);
                p.enter_ready_at(3);
                p.waiting_child = None;
            });
            assert_eq!(
                wait_reap_core_with_parent(
                    WaitTarget::Pid(child_pid),
                    true,
                    true,
                    |_| Ok(()),
                    Some(parent.clone()),
                )
                .err(),
                Some(SyscallError::EINTR)
            );
            killer.join().unwrap();
            assert_eq!(parent.lock().state, ProcessState::Ready);
            assert_eq!(parent.lock().waiting_child, None);
        });
        parent
            .lock()
            .pending_kill
            .store(false, core::sync::atomic::Ordering::Release);
        child
            .lock()
            .on_cpu
            .store(false, core::sync::atomic::Ordering::Release);

        // Case 6: `WSTOPPED | WNOHANG` (`opts.exited == false`),
        // `ptrace_exit_pending_reap=true`, or `members()==2` (whether
        // `live()==1` or `live()==0` while a non-leader is still tearing down)
        // must return `Ok(None)` immediately under WNOHANG, and both
        // `ptrace_exit_pending_reap=true` and `members()==2` keep `pidfd`
        // non-readable until the group leader is waitable.
        {
            let c = child.lock();
            c.on_cpu.store(true, core::sync::atomic::Ordering::Release);
            assert!(is_exiting_zombie_in_flight(&c, child_pid));
        }
        assert!(wait_reap_core_opts(
            WaitTarget::Pid(child_pid),
            WaitOptions {
                nohang: true,
                nowait: true,
                exited: false,
                stopped: true,
                continued: false,
                clone_filter: WaitCloneFilter::NonCloneOnly,
                no_thread: false,
                need_rusage: false,
            },
            |_| Ok(()),
            Some(parent.clone()),
        )
        .unwrap()
        .is_none());
        child
            .lock()
            .on_cpu
            .store(false, core::sync::atomic::Ordering::Release);

        {
            let mut c = child.lock();
            c.ptrace_exit_pending_reap = true;
            assert!(!is_exiting_zombie_in_flight(&c, child_pid));
        }
        assert!(!pfd.poll_readiness().readable);
        assert!(wait_reap_core_with_parent(
            WaitTarget::Pid(child_pid),
            true,
            true,
            |_| Ok(()),
            Some(parent.clone()),
        )
        .unwrap()
        .is_none());
        {
            let mut c = child.lock();
            c.ptrace_exit_pending_reap = false;
            c.thread_group.join_locked();
            assert_eq!(c.thread_group.members(), 2);
            assert_eq!(c.thread_group.live(), 1);
            assert!(!is_exiting_zombie_in_flight(&c, child_pid));
        }
        assert!(!pfd.poll_readiness().readable);
        assert!(wait_reap_core_with_parent(
            WaitTarget::Pid(child_pid),
            true,
            true,
            |_| Ok(()),
            Some(parent.clone()),
        )
        .unwrap()
        .is_none());
        // Drop live to 0 while `members()` is still 2 (non-leader tearing down):
        // both `pidfd` and `WNOHANG` must remain non-ready / non-blocking.
        assert!(child.lock().thread_group.leave_live());
        assert!(!is_exiting_zombie_in_flight(&child.lock(), child_pid));
        assert!(!pfd.poll_readiness().readable);
        assert!(wait_reap_core_with_parent(
            WaitTarget::Pid(child_pid),
            true,
            true,
            |_| Ok(()),
            Some(parent.clone()),
        )
        .unwrap()
        .is_none());
    }

    #[test]
    fn wnohang_group_wait_settles_inflight_exiting_zombie_and_waitid_all_dispatches_group() {
        let fx = GroupFixture::new();
        let _cpu_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let prev_pid = crate::process::current_pid();
        struct RestorePid(Option<ProcessId>);
        impl Drop for RestorePid {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.0);
            }
        }
        let _restore = RestorePid(prev_pid);

        // 1. Multi-threaded WNOHANG settles an in-flight post-teardown zombie
        // (even with a non-fatal SIGUSR1 pending on caller), synchronized
        // deterministically via `GroupWaitPhase::Scanned` (zero sleep).
        {
            let mut t = fx.target.lock();
            t.state = ProcessState::Zombie;
            t.exit_code = Some(22);
            t.teardown_done
                .store(true, core::sync::atomic::Ordering::Release);
            t.on_cpu.store(true, core::sync::atomic::Ordering::Release);
            t.switch_reap_pending
                .store(true, core::sync::atomic::Ordering::Release);
            assert!(t.thread_group.leave_live());
        }
        {
            let mut c = fx.caller.lock();
            let idx = (crate::signal::Signal::SIGUSR1.as_u8() - 1) as usize;
            c.sigactions.lock()[idx].handler = 0x40_1000;
            c.pending_signals.set(crate::signal::Signal::SIGUSR1);
            c.bump_task_slow_event_seq();
        }
        let (scanned_tx, scanned_rx) = mpsc::channel();
        let (cleared_tx, cleared_rx) = mpsc::channel();
        std::thread::scope(|threads| {
            let target_ref = &fx.target;
            let finisher = threads.spawn(move || {
                assert_eq!(
                    scanned_rx.recv_timeout(HANDOFF_TIMEOUT).unwrap(),
                    GroupWaitPhase::Scanned
                );
                let t = target_ref.lock();
                t.on_cpu.store(false, core::sync::atomic::Ordering::Release);
                t.switch_reap_pending
                    .store(false, core::sync::atomic::Ordering::Release);
                cleared_tx.send(()).unwrap();
            });
            let mut first_scan = true;
            GROUP_WAIT_HOOK.with_borrow_mut(|slot| {
                assert!(slot.is_none());
                *slot = Some(std::boxed::Box::new(move |phase| {
                    if phase == GroupWaitPhase::Scanned && first_scan {
                        first_scan = false;
                        pause_group_wait(phase, &scanned_tx, &cleared_rx);
                    }
                }));
            });
            let _hook = GroupWaitHook;
            let res = wait_reap_group(
                WaitTarget::Pid(4),
                true,
                true,
                |_| Ok(()),
                fx.base + 1,
                &fx.caller,
                &fx.group,
            );
            finisher.join().unwrap();
            fx.assert_target(res);
        });
        {
            let mut c = fx.caller.lock();
            c.pending_signals.clear(crate::signal::Signal::SIGUSR1);
            c.bump_task_slow_event_seq();
        }

        // 2. `sys_waitid(P_ALL, ..., WEXITED | WNOHANG | WNOWAIT)` invoked by
        // sibling `caller` (whose own `children` list is empty while `owner`
        // owns the zombie child) must dispatch to group wait rather than
        // returning a spurious `ECHILD` from the single-thread shortcut.
        crate::process::set_current_pid(Some(fx.base + 1));
        assert!(fx.caller.lock().children.is_empty());
        assert_eq!(
            sys_waitid(
                P_ALL,
                0,
                core::ptr::null_mut(),
                WEXITED | WNOHANG | WNOWAIT,
                core::ptr::null_mut(),
            ),
            Ok(0)
        );

        // 3. `teardown_done == false` and `members() == 2` must return
        // `Ok(None)` immediately under multi-threaded WNOHANG.
        fx.target
            .lock()
            .teardown_done
            .store(false, core::sync::atomic::Ordering::Release);
        assert!(wait_reap_group(
            WaitTarget::Pid(4),
            true,
            true,
            |_| Ok(()),
            fx.base + 1,
            &fx.caller,
            &fx.group,
        )
        .unwrap()
        .is_none());
        {
            let t = fx.target.lock();
            t.teardown_done
                .store(true, core::sync::atomic::Ordering::Release);
            t.thread_group.join_locked();
        }
        assert!(wait_reap_group(
            WaitTarget::Pid(4),
            true,
            true,
            |_| Ok(()),
            fx.base + 1,
            &fx.caller,
            &fx.group,
        )
        .unwrap()
        .is_none());
    }
}

/// Shared blocking reap loop behind `wait4(2)` and `waitid(2)`.
///
/// This is the lost-wakeup-critical path: `Blocked` + `waiting_child` are
/// published BEFORE the child scan so a child exiting in the gap still wakes
/// the parent, and every exit edge must restore `Ready` and clear
/// `waiting_child`. Both callers share it so those invariants have one home.
///
/// `publish` runs once a reapable zombie is selected and before it is unlinked;
/// returning `Err` aborts the reap with the child still reapable.
///
/// `nowait` implements `WNOWAIT`: the child is reported but left as a reapable
/// zombie (not unlinked, not cleaned up), so a later wait sees it again.
///
/// Returns `Ok(None)` only when `nohang` is set and nothing is reapable yet.
pub(super) fn wait_reap_core<W>(
    target: WaitTarget,
    nohang: bool,
    nowait: bool,
    publish: W,
) -> Result<Option<WaitOutcome>, SyscallError>
where
    W: FnMut(&WaitOutcome) -> Result<(), SyscallError>,
{
    wait_reap_core_with_parent(target, nohang, nowait, publish, None)
}

pub(super) fn wait_reap_core_with_parent<W>(
    target: WaitTarget,
    nohang: bool,
    nowait: bool,
    publish: W,
    entry_proc: Option<ProcessArc>,
) -> Result<Option<WaitOutcome>, SyscallError>
where
    W: FnMut(&WaitOutcome) -> Result<(), SyscallError>,
{
    wait_reap_core_opts(
        target,
        WaitOptions {
            nohang,
            nowait,
            exited: true,
            stopped: false,
            continued: false,
            clone_filter: WaitCloneFilter::NonCloneOnly,
            no_thread: false,
            need_rusage: false,
        },
        publish,
        entry_proc,
    )
}

/// True when `proc.ptrace_exit_reports` holds at least one unclaimed exit
/// report matching this wait request's `target` and event mask (`opts.exited`).
#[inline]
fn has_matching_ptrace_exit_report(
    proc: &crate::process::Process,
    target: WaitTarget,
    opts: WaitOptions,
) -> bool {
    if !opts.exited {
        return false;
    }
    proc.ptrace_exit_reports.iter().any(|rep| {
        !rep.claimed
            && match target {
                WaitTarget::Any => true,
                WaitTarget::Pid(want) => rep.view_pid == want,
                WaitTarget::GlobalPgid(want_pgid) => rep.pgid == want_pgid,
                WaitTarget::LocalPgid(want_pgid) => rep.view_pgid == want_pgid,
                WaitTarget::PidFd {
                    global_tgid,
                    generation,
                } => rep.global_pid == global_tgid && rep.tracee_generation == generation,
            }
    })
}

/// Returns `true` when a matched Zombie group leader has already published
/// full exit teardown (`teardown_done == true`, `members() == 1`, not
/// `autoreap`, not reserved for a non-child tracer) and is only awaiting the
/// bounded post-switch handoff (`finish_pending_prev()` ->
/// `wake_reaper_after_switch()` clearing `on_cpu` / `switch_reap_pending`)
/// before becoming reapable.
///
/// Nilix publishes `SIGCHLD` and `pidfd` `POLLIN` strictly once
/// `state == Zombie && teardown_done && members() == 1` (while `on_cpu` may
/// still be clearing until the exiting task switches off CPU). Settling this
/// bounded post-teardown switch-out window under `WNOHANG` guarantees that a
/// parent woken by `SIGCHLD` or `pidfd` `POLLIN` (e.g., GNU `timeout`'s
/// `waitpid(WNOHANG)` + `sigsuspend` loop) never observes a spurious `0` /
/// `EAGAIN`, while never blocking on running user threads, in-progress
/// teardown, or sleeping locks.
#[inline]
fn is_exiting_zombie_in_flight(child: &crate::process::Process, child_pid: ProcessId) -> bool {
    child.state == ProcessState::Zombie
        && child.tgid == child_pid
        && !child.autoreap
        && !child.ptrace_exit_pending_reap
        && child.thread_group.members() == 1
        && child
            .teardown_done
            .load(core::sync::atomic::Ordering::Acquire)
}

pub(super) fn wait_reap_core_opts<W>(
    target: WaitTarget,
    opts: WaitOptions,
    mut publish: W,
    entry_proc: Option<ProcessArc>,
) -> Result<Option<WaitOutcome>, SyscallError>
where
    W: FnMut(&WaitOutcome) -> Result<(), SyscallError>,
{
    let nohang = opts.nohang;
    let nowait = opts.nowait;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let parent = entry_proc
        .or_else(|| get_process(pid))
        .ok_or(SyscallError::ESRCH)?;
    let mut resumed_from_block = false;

    // G8: a thread of a multi-threaded process waits for the children of
    // every thread in its group. Also check for the O(1) direct already-zombie
    // reap fast path (single-threaded root-namespace `waitpid(child_pid)`):
    // avoids heap Vec snapshot, sibling PCB scans, and Ready->Blocked->Ready
    // transitions when the requested child is already a reapable zombie.
    enum FastWaitCheck {
        MultiThread(Arc<crate::process::ThreadGroup>),
        DirectCandidate(ProcessId, crate::pid_namespace::PidNamespaceArc),
        AbortEintr,
        SlowPath,
    }
    let fast_check = {
        let proc = parent.lock();
        if proc.thread_group.members() > 1 && !opts.no_thread {
            FastWaitCheck::MultiThread(Arc::clone(&proc.thread_group))
        } else if (!nohang && crate::signal::should_abort_pending_block(&proc))
            || (nohang && crate::process::wait_abort_locked(&proc))
        {
            FastWaitCheck::AbortEintr
        } else if opts.exited {
            if let WaitTarget::Pid(want) = target {
                let ns = crate::pid_namespace::owning_namespace(&proc.pid_ns_chain)
                    .unwrap_or_else(|| crate::pid_namespace::ROOT_PID_NAMESPACE.clone());
                if Arc::ptr_eq(&ns, &crate::pid_namespace::ROOT_PID_NAMESPACE)
                    && proc.children.contains(&want)
                {
                    FastWaitCheck::DirectCandidate(want, ns)
                } else {
                    FastWaitCheck::SlowPath
                }
            } else {
                FastWaitCheck::SlowPath
            }
        } else {
            FastWaitCheck::SlowPath
        }
    };
    match fast_check {
        FastWaitCheck::MultiThread(group) => {
            return wait_reap_group_opts(target, opts, publish, pid, &parent, &group);
        }
        FastWaitCheck::AbortEintr => {
            if crate::process::active_ptrace_count() == 0 || wait_should_abort(pid) {
                return Err(SyscallError::EINTR);
            }
        }
        FastWaitCheck::DirectCandidate(want, parent_namespace) => {
            let direct_zombie = get_process(want).and_then(|child_proc| {
                let child = child_proc.lock();
                if child.ppid == pid
                    && !child.autoreap
                    && (child.ptrace_exited_to_parent
                        || matches_clone_filter(opts.clone_filter, child.exit_signal))
                    && child.wait_pid_in_namespace(&parent_namespace) == Some(want)
                    && child.state == ProcessState::Zombie
                    && child
                        .teardown_done
                        .load(core::sync::atomic::Ordering::Acquire)
                    && !child.on_cpu.load(core::sync::atomic::Ordering::Acquire)
                    && !child
                        .switch_reap_pending
                        .load(core::sync::atomic::Ordering::Acquire)
                    && child.tgid == want
                    && child.thread_group.members() == 1
                    && !child.ptrace_exit_pending_reap
                {
                    if !nowait
                        && child
                            .wait_claimed
                            .compare_exchange(
                                false,
                                true,
                                core::sync::atomic::Ordering::AcqRel,
                                core::sync::atomic::Ordering::Acquire,
                            )
                            .is_err()
                    {
                        return None;
                    }
                    let event = zombie_wait_event_locked(&child);
                    let rusage = WaitChildRusage::from_child_locked(&child);
                    let child_gen = child.generation;
                    let outcome = WaitOutcome {
                        global_pid: want,
                        view_pid: want,
                        event,
                        host_uid: Some(child.user_ns.map_uid_from_ns(child.exit_uid)),
                        rusage,
                    };
                    drop(child);
                    Some((child_proc, child_gen, outcome))
                } else {
                    None
                }
            });
            if let Some((child_proc, child_gen, outcome)) = direct_zombie {
                if let Err(e) = publish(&outcome) {
                    if !nowait {
                        child_proc
                            .lock()
                            .wait_claimed
                            .store(false, core::sync::atomic::Ordering::Release);
                    }
                    return Err(e);
                }
                if nowait {
                    return Ok(Some(outcome));
                }
                drop(child_proc);
                {
                    let mut proc = parent.lock();
                    proc.thread_group.accumulate_reaped_child_rusage(
                        outcome.rusage.utime_ticks,
                        outcome.rusage.stime_ticks,
                        outcome.rusage.maxrss_kb,
                    );
                    proc.remove_child(want);
                }
                crate::process::cleanup_zombie_with_generation(want, child_gen);
                return Ok(Some(outcome));
            }
        }
        FastWaitCheck::SlowPath => {}
    }

    let mut unprepped_inflight_spins: u32 = 0;
    loop {
        // C3 repair 3 (#90): this CPU's wait sequence before the pass, for the
        // halt at the end of it.
        let snapshot = crate::wait_kick::snapshot();
        // A pending kill interrupts wait() with EINTR instead of
        // re-blocking on children. Restore Ready + clear the waiting_child marker
        // so the scheduler/teardown sees a runnable task (not a stuck Blocked one).
        if wait_should_abort(pid) {
            let mut proc = parent.lock();
            proc.enter_ready_at(crate::get_ticks());
            proc.waiting_child = None;
            return Err(SyscallError::EINTR);
        }
        // sub-slice 1b: same EINTR cleanup for a deliverable handler signal — restore
        // Ready AND clear the waiting_child marker (the load-bearing cleanup; dropping it
        // strands a confused parent). SEPARATE from the kill gate (kill-first).
        if !nohang && crate::process::active_ptrace_count() > 0 {
            let needs_ptrace_in_wait = {
                let proc = parent.lock();
                proc.tracer_pid.is_some()
                    && (proc.ptrace_request_stop_sig != 0
                        || crate::signal::has_ptrace_stop_signal_locked(&proc))
            };
            if needs_ptrace_in_wait {
                {
                    let mut proc = parent.lock();
                    proc.enter_ready_at(crate::get_ticks());
                    proc.waiting_child = None;
                }
                match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
                    super::ptrace::WaitPtraceAction::None => {}
                    super::ptrace::WaitPtraceAction::ContinueWait => continue,
                    super::ptrace::WaitPtraceAction::AbortToSyscallExit => {
                        return Err(SyscallError::EINTR);
                    }
                }
            }
        }
        if !nohang && crate::signal::has_deliverable_signal(pid) {
            let mut proc = parent.lock();
            proc.enter_ready_at(crate::get_ticks());
            proc.waiting_child = None;
            return Err(SyscallError::EINTR);
        }
        // Reap exited non-leader threads before the scan. A
        // group is reportable only once its last thread is reaped, and on a
        // busy-waiting single CPU this loop may be the only process context left
        // to run the drain (it already calls cleanup_zombie, so the context is
        // the same). The same holds for a child killed at a timer interrupt: it
        // stays non-runnable until the deferred IRQ-kill drain ends it. The
        // Blocked recheck below still runs before the scan, so a SIGCHLD with a
        // handler that this drain posts ends the wait with EINTR (pre-existing;
        // Linux scans first and reports the child).
        crate::process::run_blocked_wait_drains();
        // Snapshot the children and owning PID namespace in ONE parent lock.
        // For `WaitTarget::Pid(want)` in the root PID namespace where `want`
        // is already listed in `proc.children`, avoid heap-allocating the full
        // sibling list and avoid locking unrelated sibling PCBs during
        // `prepare_child_wait` and the reapability scan.
        enum WaitChildList {
            Single([ProcessId; 1]),
            Many(Vec<ProcessId>),
        }
        impl WaitChildList {
            #[inline]
            fn as_slice(&self) -> &[ProcessId] {
                match self {
                    Self::Single(one) => one,
                    Self::Many(many) => many.as_slice(),
                }
            }
        }
        let (
            child_list,
            parent_namespace,
            events_before_snapshot,
            parent_generation,
            has_ptrace_attachments,
            has_ptrace_reports,
        ) = {
            let mut proc = parent.lock();
            let parent_gen = proc.generation;
            let events_before = proc.thread_group.child_events();
            let attached = proc.ptrace_attached_count > 0;
            let has_reports = !proc.ptrace_exit_reports.is_empty();
            if proc.children.is_empty() || proc.children_incomplete {
                if !proc.children_incomplete {
                    if !attached && !has_reports {
                        // On iteration >= 2 a
                        // PREVIOUS iteration published Blocked and
                        // `force_reschedule` can return WITHOUT switching
                        // (`reschedule_now` bails on drain/finish_pending_prev
                        // try_lock contention or !preemptible), so this bail-out
                        // can run with Blocked still live. Restoring is idempotent
                        // and unconditionally safe on iteration 1.
                        proc.enter_ready_at(crate::get_ticks());
                        proc.waiting_child = None;
                        return Err(SyscallError::ECHILD);
                    }
                    let parent_ns = crate::pid_namespace::owning_namespace(&proc.pid_ns_chain)
                        .unwrap_or_else(|| crate::pid_namespace::ROOT_PID_NAMESPACE.clone());
                    (
                        WaitChildList::Many(Vec::new()),
                        parent_ns,
                        events_before,
                        parent_gen,
                        attached,
                        has_reports,
                    )
                } else {
                    // Phase 2: children_incomplete is set — run PROCESS_TABLE
                    // fallback orphan scan independently of ptrace activity so
                    // adopted orphans are never lost when any tracer is active.
                    let parent_ns = crate::pid_namespace::owning_namespace(&proc.pid_ns_chain)
                        .unwrap_or_else(|| crate::pid_namespace::ROOT_PID_NAMESPACE.clone());
                    drop(proc);
                    let mut found = Vec::new();
                    // Track whether a matching child was seen but skipped
                    // because try_reserve failed. Clearing children_incomplete on an
                    // empty `found` when that happens permanently loses the recovery
                    // path (ECHILD despite live orphans → unreapable zombies / PID pin).
                    let mut reserve_failed = false;
                    // Keep the table locked from the orphan scan through
                    // any `children_incomplete` clear. Reparenting publishes children
                    // under this same lock, so dropping it after the empty proof let a
                    // child arrive before the flag clear and permanently lose the
                    // fallback-scan marker. No PCB is held on entry; the clear below
                    // follows the canonical PROCESS_TABLE -> parent PCB order.
                    let table = crate::process::PROCESS_TABLE.lock();
                    for (idx, slot) in table.iter().enumerate() {
                        if let Some(proc_arc) = slot {
                            let p = proc_arc.lock();
                            if p.ppid == pid && idx != pid {
                                if found.try_reserve(1).is_ok() {
                                    found.push(idx);
                                } else {
                                    reserve_failed = true;
                                    // Keep scanning so we know whether any match
                                    // exists even if we cannot snapshot it.
                                }
                            }
                        }
                    }
                    if found.is_empty() {
                        if reserve_failed {
                            // Live children may exist; surface ENOMEM and leave the
                            // incomplete flag set so a later wait rescans.
                            // Restore Ready — a prior iteration may
                            // have left Blocked published (PROCESS_TABLE -> parent
                            // PCB is the canonical order; the table is held here).
                            let mut proc = parent.lock();
                            proc.enter_ready_at(crate::get_ticks());
                            proc.waiting_child = None;
                            return Err(SyscallError::ENOMEM);
                        }
                        // Complete allocation-free scan proved no orphans. The table
                        // remains held until this clear commits, closing the lost-clear
                        // race with concurrent reparenting.
                        let mut proc = parent.lock();
                        proc.children_incomplete = false;
                        let now_attached = proc.ptrace_attached_count > 0;
                        let now_reports = !proc.ptrace_exit_reports.is_empty();
                        if !now_attached && !now_reports {
                            // This path MUTATES children_incomplete, so
                            // leaving Blocked set would strand the task with the rescan
                            // marker already cleared.
                            proc.enter_ready_at(crate::get_ticks());
                            proc.waiting_child = None;
                            return Err(SyscallError::ECHILD);
                        }
                        drop(proc);
                        drop(table);
                        (
                            WaitChildList::Many(Vec::new()),
                            parent_ns,
                            events_before,
                            parent_gen,
                            now_attached,
                            now_reports,
                        )
                    } else if reserve_failed {
                        // (iteration-2): any reserve failure means the snapshot is
                        // incomplete. Do NOT publish Blocked on a partial list — that can
                        // strand the waiter if the only zombies were among the skipped
                        // matches. Fail closed with ENOMEM; flag stays set for rescan.
                        // Same restore — see above.
                        let mut proc = parent.lock();
                        proc.enter_ready_at(crate::get_ticks());
                        proc.waiting_child = None;
                        return Err(SyscallError::ENOMEM);
                    } else {
                        drop(table);
                        (
                            WaitChildList::Many(found),
                            parent_ns,
                            events_before,
                            parent_gen,
                            attached,
                            has_reports,
                        )
                    }
                }
            } else {
                let parent_ns = crate::pid_namespace::owning_namespace(&proc.pid_ns_chain)
                    .unwrap_or_else(|| crate::pid_namespace::ROOT_PID_NAMESPACE.clone());
                if let WaitTarget::Pid(want) = target {
                    if !attached
                        && !has_reports
                        && Arc::ptr_eq(&parent_ns, &crate::pid_namespace::ROOT_PID_NAMESPACE)
                        && proc.children.contains(&want)
                    {
                        (
                            WaitChildList::Single([want]),
                            parent_ns,
                            events_before,
                            parent_gen,
                            false,
                            false,
                        )
                    } else {
                        let mut snapshot = Vec::new();
                        if snapshot.try_reserve_exact(proc.children.len()).is_err() {
                            proc.enter_ready_at(crate::get_ticks());
                            proc.waiting_child = None;
                            return Err(SyscallError::ENOMEM);
                        }
                        snapshot.extend_from_slice(&proc.children);
                        (
                            WaitChildList::Many(snapshot),
                            parent_ns,
                            events_before,
                            parent_gen,
                            attached,
                            has_reports,
                        )
                    }
                } else {
                    // Normal fast path: snapshot first; prepare_child_wait will
                    // recheck signals under the PCB lock before publishing Blocked.
                    let mut snapshot = Vec::new();
                    if snapshot.try_reserve_exact(proc.children.len()).is_err() {
                        // The "nothing is committed yet" rationale
                        // holds only on iteration 1; on a re-loop a prior iteration's
                        // Blocked is still published. Restore before failing.
                        proc.enter_ready_at(crate::get_ticks());
                        proc.waiting_child = None;
                        return Err(SyscallError::ENOMEM);
                    }
                    snapshot.extend_from_slice(&proc.children);
                    (
                        WaitChildList::Many(snapshot),
                        parent_ns,
                        events_before,
                        parent_gen,
                        attached,
                        has_reports,
                    )
                }
            }
        };

        // Check queued exit reports for non-child tracees whose
        // natural parent already reaped their zombie before this tracer waited.
        if opts.exited && has_ptrace_reports {
            let cached_match = {
                let mut proc = parent.lock();
                let found = proc.ptrace_exit_reports.iter_mut().find_map(|rep| {
                    if rep.claimed {
                        return None;
                    }
                    let matched = match target {
                        WaitTarget::Any => true,
                        WaitTarget::Pid(want) => rep.view_pid == want,
                        WaitTarget::GlobalPgid(want_pgid) => rep.pgid == want_pgid,
                        WaitTarget::LocalPgid(want_pgid) => rep.view_pgid == want_pgid,
                        WaitTarget::PidFd {
                            global_tgid,
                            generation,
                        } => rep.global_pid == global_tgid && rep.tracee_generation == generation,
                    };
                    if matched {
                        if !nowait {
                            rep.claimed = true;
                        }
                        Some(*rep)
                    } else {
                        None
                    }
                });
                if found.is_some() {
                    // Restore Ready and clear waiting_child strictly BEFORE
                    // `publish(&outcome)` copies to user memory (which can fault
                    // and reschedule under memory pressure or CoW/demand-ELF).
                    proc.waiting_child = None;
                    proc.enter_ready_at(crate::get_ticks());
                }
                found
            };
            if let Some(rep) = cached_match {
                let event = if rep.term_sig != 0 {
                    WaitEventKind::Signaled {
                        sig: rep.term_sig,
                        dumped: rep.core_dumped,
                    }
                } else {
                    WaitEventKind::Exited(rep.exit_code)
                };
                let outcome = WaitOutcome {
                    global_pid: rep.global_pid,
                    view_pid: rep.view_pid,
                    event,
                    host_uid: Some(rep.host_uid),
                    rusage: WaitChildRusage {
                        utime_ticks: rep.user_ticks,
                        stime_ticks: rep.sys_ticks,
                        maxrss_kb: rep.maxrss_kb,
                    },
                };
                if let Err(e) = publish(&outcome) {
                    if !nowait {
                        let mut proc = parent.lock();
                        if let Some(slot) = proc.ptrace_exit_reports.iter_mut().find(|r| {
                            r.claimed
                                && r.global_pid == rep.global_pid
                                && r.tracee_generation == rep.tracee_generation
                        }) {
                            slot.claimed = false;
                        }
                    }
                    return Err(e);
                }
                let mut released = false;
                if !nowait {
                    let mut proc = parent.lock();
                    if let Some(pos) = proc.ptrace_exit_reports.iter().position(|r| {
                        r.claimed
                            && r.global_pid == rep.global_pid
                            && r.tracee_generation == rep.tracee_generation
                    }) {
                        if proc.ptrace_attached_count > 0 {
                            proc.ptrace_exit_reports.remove_retaining_capacity(pos);
                        } else {
                            proc.ptrace_exit_reports.remove(pos);
                        }
                        crate::process::dec_active_ptrace_count();
                        released = true;
                    }
                }
                if released {
                    crate::process::release_ptrace_exit_reservation(
                        rep.global_pid,
                        rep.tracee_generation,
                    );
                }
                return Ok(Some(outcome));
            }
        }

        // Only when THIS caller owns ptrace attachments or exit reports,
        // merge any non-child tracees into the candidate list so unrelated
        // single-threaded waiters never scan `PROCESS_TABLE`.
        let child_list = if has_ptrace_attachments || has_ptrace_reports {
            let extra = if has_ptrace_attachments {
                match crate::process::collect_ptrace_tracees(
                    pid,
                    parent_generation,
                    child_list.as_slice(),
                ) {
                    Ok(extra) => extra,
                    Err(()) => {
                        let mut proc = parent.lock();
                        proc.enter_ready_at(crate::get_ticks());
                        proc.waiting_child = None;
                        return Err(SyscallError::ENOMEM);
                    }
                }
            } else {
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess)
            };
            if extra.is_empty() && child_list.as_slice().is_empty() {
                let mut proc = parent.lock();
                // Recheck `ptrace_exit_reports` under lock before returning ECHILD:
                // only retry when an unclaimed exit report matches this request's
                // target and event filter (`opts.exited`).
                if has_matching_ptrace_exit_report(&proc, target, opts) {
                    drop(proc);
                    continue;
                }
                proc.enter_ready_at(crate::get_ticks());
                proc.waiting_child = None;
                return Err(SyscallError::ECHILD);
            }
            if extra.is_empty() {
                child_list
            } else {
                let mut merged = Vec::new();
                if merged
                    .try_reserve_exact(child_list.as_slice().len() + extra.len())
                    .is_err()
                {
                    let mut proc = parent.lock();
                    proc.enter_ready_at(crate::get_ticks());
                    proc.waiting_child = None;
                    return Err(SyscallError::ENOMEM);
                }
                merged.extend_from_slice(child_list.as_slice());
                merged.extend_from_slice(extra.as_slice());
                WaitChildList::Many(merged)
            }
        } else {
            child_list
        };

        let prepared = match prepare_child_wait_checked_inner(
            &parent,
            pid,
            target,
            child_list.as_slice(),
            &parent_namespace,
            Some(events_before_snapshot),
            !nohang,
            get_process,
        ) {
            Ok(v) => v,
            Err(SyscallError::EINTR)
                if !nohang
                    && crate::process::active_ptrace_count() > 0
                    && !wait_should_abort(pid) =>
            {
                match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
                    super::ptrace::WaitPtraceAction::ContinueWait => continue,
                    super::ptrace::WaitPtraceAction::AbortToSyscallExit => {
                        return Err(SyscallError::EINTR);
                    }
                    super::ptrace::WaitPtraceAction::None => {
                        if wait_should_abort(pid) || crate::signal::has_deliverable_signal(pid) {
                            return Err(SyscallError::EINTR);
                        }
                        continue;
                    }
                }
            }
            Err(e) => return Err(e),
        };
        let mut selected_exists = false;
        // A selected zombie whose teardown/switch-out is still in flight: the
        // wake was genuine, only early (wake_reaper_after_switch follows).
        let mut selected_zombie_pending = false;
        // Subset of `selected_zombie_pending` strictly bounded to a fully torn-down
        // sole-member zombie awaiting post-switch `on_cpu`/`switch_reap_pending`
        // handoff, which `WNOHANG` settles rather than returning `0` after
        // `SIGCHLD` / `pidfd` `POLLIN`.
        let mut nohang_zombie_in_flight = false;
        // True if a reapable zombie was already claimed by a sibling waiter
        // (possible under `__WNOTHREAD` from a multi-threaded parent).
        let mut wait_claimed_contended = false;
        // `(child_pid, event, view_pid, is_ptrace_only, child_gen, uid)` —
        // `is_ptrace_only` is true for ptrace stops AND non-child ptrace exit reports (never reap).
        let mut claimed_ptrace_stop: Option<(ProcessId, u64, u64)> = None;
        let mut claimed_job_seq: Option<u64> = None;
        let mut reported_child: Option<(
            ProcessId,
            WaitEventKind,
            ProcessId,
            bool,
            u64,
            Option<u32>,
            WaitChildRusage,
        )> = None;
        let mut stale_pids: vec::Vec<ProcessId> = vec::Vec::new();

        for child_pid in child_list.as_slice().iter() {
            match get_process(*child_pid) {
                Some(child_proc) => {
                    let mut child = child_proc.lock();
                    let is_ptraced_by_me = child.tracer_pid == Some(pid)
                        && child.tracer_generation == parent_generation;
                    let is_ptrace_exited_for_me = child
                        .ptrace_exit_tracer
                        .is_some_and(|(tp, tg)| tp == pid && tg.get() == parent_generation);
                    // G8 (review D2): an entry whose child now has another
                    // parent (or whose pid was reused) is stale unless traced by us.
                    if child.ppid != pid && !is_ptraced_by_me && !is_ptrace_exited_for_me {
                        if stale_pids.try_reserve(1).is_ok() {
                            stale_pids.push(*child_pid);
                        }
                        continue;
                    }
                    // Auto-reaped children (`SIGCHLD = SIG_IGN` / `SA_NOCLDWAIT`) are
                    // invisible to `wait4`/`waitid` even before `drain_thread_autoreap` runs.
                    if child.autoreap && !is_ptraced_by_me && !is_ptrace_exited_for_me {
                        continue;
                    }
                    if !is_ptraced_by_me
                        && !is_ptrace_exited_for_me
                        && !(child.ppid == pid && child.ptrace_exited_to_parent)
                        && !matches_clone_filter(opts.clone_filter, child.exit_signal)
                    {
                        continue;
                    }
                    let Some(view_pid) = child.wait_pid_in_namespace(&parent_namespace) else {
                        continue;
                    };
                    match target {
                        WaitTarget::Any => {}
                        WaitTarget::Pid(want) => {
                            if view_pid != want {
                                continue;
                            }
                        }
                        WaitTarget::GlobalPgid(want_pgid) => {
                            if child.thread_group.pgid() != want_pgid {
                                continue;
                            }
                        }
                        WaitTarget::LocalPgid(want_pgid) => {
                            if !child.matches_wait_local_pgid(&parent_namespace, want_pgid) {
                                continue;
                            }
                        }
                        WaitTarget::PidFd {
                            global_tgid,
                            generation,
                        } => {
                            if *child_pid != global_tgid || child.generation != generation {
                                continue;
                            }
                        }
                    }

                    selected_exists = true;
                    // `ptrace_exit_tracer` is set only while `terminate_process`
                    // is enqueuing the non-child `PtraceExitReport` into `parent.ptrace_exit_reports`
                    // (before `teardown_done` is published). Treat it as pending so the next
                    // iteration consumes the single authoritative report from `ptrace_exit_reports`.
                    if opts.exited
                        && is_ptrace_exited_for_me
                        && child.ppid != pid
                        && child.state == ProcessState::Zombie
                    {
                        selected_zombie_pending = true;
                    }
                    // Only reap a Zombie whose teardown has been published
                    // (teardown_done) — never before its cgroup/ns/futex teardown ran.
                    // wait reaps only group leaders (non-leader
                    // threads are auto-reaped), and a zombie leader only once it
                    // is the last member. A lone zombie leader cannot gain
                    // members, so this stays true through cleanup_zombie.
                    if opts.exited
                        && child.ppid == pid
                        && child.state == ProcessState::Zombie
                        && !child.ptrace_exit_pending_reap
                        && child
                            .teardown_done
                            .load(core::sync::atomic::Ordering::Acquire)
                        && !child.on_cpu.load(core::sync::atomic::Ordering::Acquire)
                        && !child
                            .switch_reap_pending
                            .load(core::sync::atomic::Ordering::Acquire)
                        && child.tgid == *child_pid
                        && child.thread_group.members() == 1
                    {
                        // Claim atomically under the child PCB lock (matching
                        // `DirectCandidate` and `wait_reap_group_opts`) so a
                        // recycled PID can never be claimed after lock drop and
                        // `WNOHANG | __WNOTHREAD` skips sibling-claimed zombies
                        // without spinning.
                        if !nowait
                            && child
                                .wait_claimed
                                .compare_exchange(
                                    false,
                                    true,
                                    core::sync::atomic::Ordering::AcqRel,
                                    core::sync::atomic::Ordering::Acquire,
                                )
                                .is_err()
                        {
                            selected_zombie_pending = true;
                            wait_claimed_contended = true;
                            continue;
                        }
                        let event = zombie_wait_event_locked(&child);
                        let rusage = WaitChildRusage::from_child_locked(&child);
                        reported_child = Some((
                            *child_pid,
                            event,
                            view_pid,
                            false,
                            child.generation,
                            Some(child.exit_uid),
                            rusage,
                        ));
                        break;
                    }
                    if opts.exited
                        && child.ppid == pid
                        && child.state == ProcessState::Zombie
                        && !child.ptrace_exit_pending_reap
                    {
                        selected_zombie_pending = true;
                        if is_exiting_zombie_in_flight(&child, *child_pid) {
                            nohang_zombie_in_flight = true;
                        }
                    }
                    // Always report ptrace stops to the tracer even without WUNTRACED.
                    if !matches!(child.state, ProcessState::Zombie | ProcessState::Terminated)
                        && is_ptraced_by_me
                        && child.ptrace_stop_pending
                    {
                        let sig = if child.ptrace_stop_sig != 0 {
                            child.ptrace_stop_sig
                        } else {
                            crate::signal::Signal::SIGTRAP.as_u8()
                        };
                        let ev_code = child.ptrace_stop_event_code;
                        if !nowait {
                            child.ptrace_stop_pending = false;
                            claimed_ptrace_stop =
                                Some((pid, parent_generation, child.ptrace_stop_seq));
                        }
                        let kind = WaitEventKind::PtraceEvent {
                            sig,
                            event: ev_code,
                        };
                        let rusage = WaitChildRusage::from_child_locked(&child);
                        reported_child = Some((
                            *child_pid,
                            kind,
                            view_pid,
                            true,
                            child.generation,
                            None,
                            rusage,
                        ));
                        break;
                    }
                    // Report WUNTRACED / WSTOPPED and WCONTINUED on live child
                    // thread groups, including groups whose leader called `SYS_exit`
                    // (Zombie leader with `thread_group.live() > 0`).
                    if child.state != ProcessState::Terminated
                        && (child.state != ProcessState::Zombie || child.thread_group.live() > 0)
                        && child.ppid == pid
                        && child.tgid == *child_pid
                    {
                        if opts.stopped {
                            let stop_ev = if nowait {
                                child.thread_group.peek_stop_event().map(|sig| (sig, None))
                            } else {
                                child
                                    .thread_group
                                    .take_stop_event_with_seq()
                                    .map(|(sig, seq)| (sig, Some(seq)))
                            };
                            if let Some((sig, wait_seq)) = stop_ev {
                                claimed_job_seq = wait_seq;
                                let rusage = WaitChildRusage::from_child_locked(&child);
                                reported_child = Some((
                                    *child_pid,
                                    WaitEventKind::Stopped(sig),
                                    view_pid,
                                    false,
                                    child.generation,
                                    None,
                                    rusage,
                                ));
                                break;
                            }
                        }
                        if opts.continued {
                            let cont_ev = if nowait {
                                child.thread_group.peek_continue_event().then_some(None)
                            } else {
                                child.thread_group.take_continue_event_with_seq().map(Some)
                            };
                            if let Some(wait_seq) = cont_ev {
                                claimed_job_seq = wait_seq;
                                let rusage = WaitChildRusage::from_child_locked(&child);
                                reported_child = Some((
                                    *child_pid,
                                    WaitEventKind::Continued,
                                    view_pid,
                                    false,
                                    child.generation,
                                    None,
                                    rusage,
                                ));
                                break;
                            }
                        }
                    }
                }
                None => {
                    // 子进程已被清理但仍在父进程列表中，标记为过期
                    // Fallible push — skip stale entry on OOM
                    // (it will be cleaned up on the next wait call).
                    if stale_pids.try_reserve(1).is_ok() {
                        stale_pids.push(*child_pid);
                    }
                }
            }
        }

        if let Some((
            child_pid,
            event,
            parent_view_pid,
            is_ptrace_stop,
            child_gen,
            cached_uid,
            rusage,
        )) = reported_child
        {
            // Restore Ready and clear waiting_child strictly BEFORE calling
            // `publish(&outcome)` (which runs `copy_to_user` and may fault and
            // reschedule under memory pressure or demand-paged buffers).
            {
                let mut proc = parent.lock();
                proc.waiting_child = None;
                proc.enter_ready_at(crate::get_ticks());
            }

            let rusage = if opts.need_rusage
                && matches!(
                    event,
                    WaitEventKind::Stopped(_)
                        | WaitEventKind::Continued
                        | WaitEventKind::PtraceEvent { .. }
                ) {
                WaitChildRusage::refresh_live_group(child_pid, child_gen, rusage)
            } else {
                rusage
            };
            let outcome = WaitOutcome {
                global_pid: child_pid,
                view_pid: parent_view_pid,
                event,
                host_uid: None,
                rusage,
            };

            match event {
                WaitEventKind::Stopped(sig) => {
                    if let Err(e) = publish(&outcome) {
                        if !nowait {
                            if let Some(c) = get_process(child_pid) {
                                let mut cg = c.lock();
                                if is_ptrace_stop {
                                    if let Some((tpid, tgen, stop_seq)) = claimed_ptrace_stop {
                                        if cg.generation == child_gen
                                            && cg.ptrace_stopped
                                            && cg.tracer_pid == Some(tpid)
                                            && cg.tracer_generation == tgen
                                            && cg.ptrace_stop_seq == stop_seq
                                        {
                                            cg.ptrace_stop_pending = true;
                                            cg.ptrace_stop_sig = sig;
                                        }
                                    }
                                } else if cg.generation == child_gen {
                                    if let Some(seq) = claimed_job_seq {
                                        if cg.thread_group.restore_stop_event_if_seq(sig, seq) {
                                            drop(cg);
                                            crate::process::wake_parent_for_restored_wait_event(
                                                pid, child_pid,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        return Err(e);
                    }
                    return Ok(Some(outcome));
                }
                WaitEventKind::PtraceEvent {
                    sig,
                    event: ev_code,
                } => {
                    if let Err(e) = publish(&outcome) {
                        if !nowait {
                            if let Some((tpid, tgen, stop_seq)) = claimed_ptrace_stop {
                                if let Some(c) = get_process(child_pid) {
                                    let mut cg = c.lock();
                                    if cg.generation == child_gen
                                        && cg.ptrace_stopped
                                        && cg.tracer_pid == Some(tpid)
                                        && cg.tracer_generation == tgen
                                        && cg.ptrace_stop_seq == stop_seq
                                    {
                                        cg.ptrace_stop_pending = true;
                                        cg.ptrace_stop_sig = sig;
                                        cg.ptrace_stop_event_code = ev_code;
                                    }
                                }
                            }
                        }
                        return Err(e);
                    }
                    return Ok(Some(outcome));
                }
                WaitEventKind::Continued => {
                    if let Err(e) = publish(&outcome) {
                        if !nowait {
                            if let Some(c) = get_process(child_pid) {
                                let cg = c.lock();
                                if cg.generation == child_gen {
                                    if let Some(seq) = claimed_job_seq {
                                        if cg.thread_group.restore_continue_event_if_seq(seq) {
                                            drop(cg);
                                            crate::process::wake_parent_for_restored_wait_event(
                                                pid, child_pid,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        return Err(e);
                    }
                    return Ok(Some(outcome));
                }
                WaitEventKind::Exited(_) | WaitEventKind::Signaled { .. } => {
                    let exit_code = match event {
                        WaitEventKind::Exited(code) => code,
                        WaitEventKind::Signaled { sig, .. } => 128 + sig as i32,
                        _ => 0,
                    };
                    // Report to the caller before committing the reap. Parent is
                    // already Ready with `waiting_child == None`, and `wait_claimed`
                    // was atomically acquired under the child PCB lock during the
                    // scan; a failure here releases the exact generation so the
                    // zombie stays reapable (Linux EFAULT semantics).
                    if let Err(e) = publish(&outcome) {
                        if !nowait {
                            crate::process::release_wait_reap_with_generation(child_pid, child_gen);
                        }
                        return Err(e);
                    }

                    if nowait {
                        // WNOWAIT: leave the child linked and un-cleaned so a later
                        // wait can reap it.
                        return Ok(Some(outcome));
                    }

                    {
                        let mut proc = parent.lock();
                        proc.thread_group.accumulate_reaped_child_rusage(
                            outcome.rusage.utime_ticks,
                            outcome.rusage.stime_ticks,
                            outcome.rusage.maxrss_kb,
                        );
                        proc.remove_child(child_pid);
                    }

                    // 清理僵尸进程资源 (generation-checked against PID reuse)
                    crate::process::cleanup_zombie_with_generation(child_pid, child_gen);

                    kprintln!(
                        "sys_wait: reaped child {} (ns_pid={}) with exit code {}",
                        child_pid,
                        parent_view_pid,
                        exit_code
                    );
                    // Return namespace-local PID to parent (Linux semantics)
                    return Ok(Some(outcome));
                }
            }
        }

        // 清理过期的子进程 PID
        if !stale_pids.is_empty() {
            let mut proc = parent.lock();
            if proc.prune_stale_wait_children(&stale_pids) {
                proc.enter_ready_at(crate::get_ticks());
                proc.waiting_child = None;
                drop(proc);
                continue; // Recover fallibly unlisted children from PROCESS_TABLE.
            }
        }
        if !selected_exists {
            let mut proc = parent.lock();
            if has_matching_ptrace_exit_report(&proc, target, opts) {
                drop(proc);
                continue;
            }
            proc.enter_ready_at(crate::get_ticks());
            proc.waiting_child = None;
            return Err(SyscallError::ECHILD);
        }

        // WNOHANG — nothing reapable right now, so undo the published Blocked
        // state and report "nothing yet" instead of blocking, EXCEPT when a
        // matched torn-down sole-member zombie is still finishing its bounded
        // post-switch handoff (`!on_cpu && !switch_reap_pending`). Returning 0
        // after `SIGCHLD` or `pidfd` `POLLIN` was already delivered violates
        // POSIX and strands `waitpid(..., WNOHANG)` + `sigsuspend` loops such
        // as GNU `timeout`.
        if nohang && !nohang_zombie_in_flight {
            let mut proc = parent.lock();
            proc.enter_ready_at(crate::get_ticks());
            proc.waiting_child = None;
            return Ok(None);
        }

        if !nohang && wait_claimed_contended {
            let mut proc = parent.lock();
            proc.enter_ready_at(crate::get_ticks());
            proc.waiting_child = None;
            drop(proc);
            crate::force_reschedule();
            continue;
        }

        if !prepared {
            // A child may have been adopted or `child_events` advanced between
            // snapshot and `prepare_child_wait_checked_inner`; bound retries
            // before halting so an un-prepared WNOHANG settle can never spin
            // indefinitely on a single CPU.
            if nohang && nohang_zombie_in_flight {
                unprepped_inflight_spins = unprepped_inflight_spins.saturating_add(1);
                if unprepped_inflight_spins <= 16 {
                    crate::force_reschedule();
                    for _ in 0..16 {
                        core::hint::spin_loop();
                    }
                } else {
                    yield_and_halt();
                }
            }
            continue;
        }
        // A real resume with no reportable target is an over-wake. Preserve
        // this oracle; an in-flight target zombie is only an early valid wake.
        if resumed_from_block && !selected_zombie_pending {
            crate::process::note_wait_over_wake();
        }

        // 没有找到僵尸子进程，让出 CPU 等待被唤醒
        // 状态已在循环开始时设为 Blocked，子进程退出时会将其设为 Ready
        crate::force_reschedule();
        // A reschedule that bailed (contention / non-preemptible) returns with
        // Blocked still published: that spin is not a wake, so don't count it.
        resumed_from_block = parent.lock().state != ProcessState::Blocked;
        if !resumed_from_block {
            // C3 repair 3 (#90): nothing woke this task and nothing else can
            // run here; halt until an interrupt instead of polling. A child's
            // exit after the snapshot moves it or kicks this CPU.
            crate::wait_kick::halt_blocked_wait(snapshot);
            #[cfg(not(target_os = "none"))]
            core::hint::spin_loop();
            // Capture whether an external wake already transitioned us out of
            // Blocked, then restore Ready + clear waiting_child BEFORE running
            // `reschedule_if_needed()` or looping back into
            // `run_blocked_wait_drains()` (whose preemptible zombie teardown
            // must never switch this task off-CPU while still `Blocked`).
            {
                let mut proc = parent.lock();
                resumed_from_block = proc.state != ProcessState::Blocked;
                if !resumed_from_block {
                    proc.enter_ready_at(crate::get_ticks());
                }
                proc.waiting_child = None;
            }
            if crate::process::blocked_wait_work_pending()
                || (cpu_local::deferred_work_bits_raw()
                    & (crate::scheduler_hook::DEFERRED_BIT_STDIN_WAKES
                        | crate::scheduler_hook::DEFERRED_BIT_PROCESS_TIMERS
                        | crate::scheduler_hook::DEFERRED_BIT_SOFT_PROGRESS))
                    != 0
            {
                crate::reschedule_if_needed();
            }
        }

        // 被唤醒后继续循环，检查是否有僵尸子进程
        // 如果是被子进程退出唤醒的，循环会找到 zombie 并返回
        // 如果是误唤醒，循环会重新设置 Blocked 状态并继续等待
    }
}

/// G8: `wait_reap_core` for a caller whose thread group has more than one
/// member. Children of every member are candidates (a full table scan, which
/// also needs no `children_incomplete` fallback). One waiter claims a zombie
/// atomically under the child PCB lock (`wait_claimed`) before reporting it.
///
/// Sleeping (review D3; it polled once per tick before): the caller counts
/// itself as a group child waiter, reads the group's child-report count before
/// its scan and re-reads it under its PCB lock before it publishes `Blocked`.
/// A report bumps the count first and then wakes every sleeping member
/// (`wake_group_child_waiters`), so a report either lands before the re-read
/// (the caller rescans) or finds the caller `Blocked`. A candidate that is a
/// zombie still finishing its exit, or one another waiter claimed, makes the
/// caller poll instead, since those transitions send no report.
pub(super) fn wait_reap_group<W>(
    target: WaitTarget,
    nohang: bool,
    nowait: bool,
    publish: W,
    pid: ProcessId,
    caller: &crate::process::ProcessArc,
    group: &Arc<crate::process::ThreadGroup>,
) -> Result<Option<WaitOutcome>, SyscallError>
where
    W: FnMut(&WaitOutcome) -> Result<(), SyscallError>,
{
    wait_reap_group_opts(
        target,
        WaitOptions {
            nohang,
            nowait,
            exited: true,
            stopped: false,
            continued: false,
            clone_filter: WaitCloneFilter::NonCloneOnly,
            no_thread: false,
            need_rusage: false,
        },
        publish,
        pid,
        caller,
        group,
    )
}

/// The first table pass emits unique slots in ascending PID order. Parents
/// need only a slot match, while tracer identities also pin its generation.
fn wait_member_generation(members: &[(ProcessId, u64)], pid: ProcessId) -> Option<u64> {
    let index = members
        .binary_search_by_key(&pid, |&(member, _)| {
            #[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
            selective_wait_tests::MEMBER_PROBES.with(|n| n.set(n.get() + 1));
            member
        })
        .ok()?;
    Some(members[index].1)
}

pub(super) fn wait_reap_group_opts<W>(
    target: WaitTarget,
    opts: WaitOptions,
    mut publish: W,
    pid: ProcessId,
    caller: &crate::process::ProcessArc,
    group: &Arc<crate::process::ThreadGroup>,
) -> Result<Option<WaitOutcome>, SyscallError>
where
    W: FnMut(&WaitOutcome) -> Result<(), SyscallError>,
{
    let nohang = opts.nohang;
    let nowait = opts.nowait;
    struct ChildWaiter<'a>(&'a crate::process::ThreadGroup);
    impl Drop for ChildWaiter<'_> {
        fn drop(&mut self) {
            self.0.note_child_waiter(false);
        }
    }

    let parent_namespace = {
        let proc = caller.lock();
        crate::pid_namespace::owning_namespace(&proc.pid_ns_chain)
            .unwrap_or_else(|| crate::pid_namespace::ROOT_PID_NAMESPACE.clone())
    };
    group.note_child_waiter(true);
    let _waiter = ChildWaiter(group);
    let mut child_cap_hint: usize = 16;
    let mut inflight_spins: u32 = 0;
    loop {
        // C3 repair 3 (#90): this CPU's wait sequence before the pass.
        let snapshot = crate::wait_kick::snapshot();
        if wait_should_abort(pid) {
            return Err(SyscallError::EINTR);
        }
        if !nohang && crate::process::active_ptrace_count() > 0 {
            match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
                super::ptrace::WaitPtraceAction::None => {}
                super::ptrace::WaitPtraceAction::ContinueWait => continue,
                super::ptrace::WaitPtraceAction::AbortToSyscallExit => {
                    return Err(SyscallError::EINTR);
                }
            }
        }
        if !nohang && crate::signal::has_deliverable_signal(pid) {
            return Err(SyscallError::EINTR);
        }
        // After the signal checks, so the scan reports a child this pass ends.
        crate::process::run_blocked_wait_drains();
        let events = group.child_events();

        let mut members: Vec<(ProcessId, u64)> = Vec::new();
        members
            .try_reserve_exact(group.members().saturating_add(1))
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut heap_member_pids: Vec<ProcessId> = Vec::new();
        if let crate::process::MemberPidSnapshot::NeedHeap(n) =
            group.try_snapshot_member_pids_inline()
        {
            // Fall back to the zero-allocation `PROCESS_TABLE.read()` scan if
            // the temporary PID scratch buffer cannot be reserved under memory
            // pressure rather than failing `wait4`/`waitid` with `ENOMEM`.
            let _ = heap_member_pids.try_reserve_exact(n.saturating_add(4));
        }
        let mut candidate_children: Vec<ProcessId> = Vec::new();
        candidate_children
            .try_reserve_exact(child_cap_hint)
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut selected_exists = false;
        let mut wake_pid = 0;
        let mut grew = false;
        // A candidate that becomes reapable without a report: poll for it.
        let mut transient = false;
        // Unclaimed torn-down sole-member zombie awaiting post-switch
        // `on_cpu`/`switch_reap_pending` clear, which `WNOHANG` settles
        // rather than returning `0`.
        let mut nohang_zombie_in_flight = false;
        // (child, event, view pid, ptrace_owner, child_gen, cached_uid)
        let mut claimed_ptrace_stop: Option<(ProcessId, u64, u64)> = None;
        let mut claimed_job_seq: Option<u64> = None;
        let mut found: Option<(
            ProcessId,
            WaitEventKind,
            ProcessId,
            Option<(ProcessId, u64)>,
            u64,
            Option<u32>,
            WaitChildRusage,
        )> = None;
        // Cached non-child ptrace exit report claimed from a member PCB.
        let mut cached_report: Option<(ProcessId, crate::process::PtraceExitReport)> = None;
        let ptrace_active = crate::process::active_ptrace_count() > 0;
        'scan: {
            let table = crate::process::PROCESS_TABLE.read();
            let expected_members = group.members();
            let mut any_children_incomplete = false;

            // Collect members from the group's tracked member list (`kc-syscall-core-7`)
            // in O(M), avoiding locking every PCB on the system. Fall back to a
            // table scan under `PROCESS_TABLE.read()` only if the tracked list is
            // incomplete (e.g. legacy synthetic test or OOM on member reserve).
            let mut inspect_member = |slot_pid: ProcessId,
                                      arc: &ProcessArc,
                                      collect_children: bool,
                                      members: &mut Vec<(ProcessId, u64)>,
                                      candidate_children: &mut Vec<ProcessId>,
                                      any_children_incomplete: &mut bool|
             -> Result<bool, ()> {
                let mut p = arc.lock();
                if !Arc::ptr_eq(&p.thread_group, group) {
                    return Ok(false);
                }
                if opts.exited && ptrace_active && cached_report.is_none() {
                    for rep in p.ptrace_exit_reports.iter_mut() {
                        let matched = match target {
                            WaitTarget::Any => true,
                            WaitTarget::Pid(want) => rep.view_pid == want,
                            WaitTarget::GlobalPgid(want_pgid) => rep.pgid == want_pgid,
                            WaitTarget::LocalPgid(want_pgid) => rep.view_pgid == want_pgid,
                            WaitTarget::PidFd {
                                global_tgid,
                                generation,
                            } => {
                                rep.global_pid == global_tgid && rep.tracee_generation == generation
                            }
                        };
                        if !matched {
                            continue;
                        }
                        if rep.claimed {
                            // Sibling waiter is mid-copyout; keep waiting in case it rolls back.
                            selected_exists = true;
                            transient = true;
                            continue;
                        }
                        if !nowait {
                            rep.claimed = true;
                        }
                        cached_report = Some((slot_pid, *rep));
                        return Err(());
                    }
                }
                if members.len() == members.capacity() {
                    // The group grew since the reserve; size again.
                    grew = true;
                    return Err(());
                }
                // lint-fallible: PREALLOCATED(checked members.len() < members.capacity() above)
                members.push((slot_pid, p.generation));
                if collect_children {
                    if p.children_incomplete {
                        *any_children_incomplete = true;
                    } else if !*any_children_incomplete && !ptrace_active {
                        for &cpid in p.children.as_slice() {
                            if candidate_children.len() == candidate_children.capacity() {
                                child_cap_hint = child_cap_hint
                                    .saturating_mul(2)
                                    .max(candidate_children.len().saturating_add(p.children.len()));
                                grew = true;
                                return Err(());
                            }
                            // lint-fallible: PREALLOCATED(checked candidate_children.len() < capacity above)
                            candidate_children.push(cpid);
                        }
                    }
                }
                Ok(true)
            };

            let fast_members_ok = match group.try_snapshot_member_pids_inline() {
                crate::process::MemberPidSnapshot::Inline { pids, len } => {
                    for &slot_pid in &pids[..len] {
                        let Some(Some(arc)) = table.get(slot_pid) else {
                            continue;
                        };
                        if inspect_member(
                            slot_pid,
                            arc,
                            true,
                            &mut members,
                            &mut candidate_children,
                            &mut any_children_incomplete,
                        )
                        .is_err()
                        {
                            break 'scan;
                        }
                    }
                    members.len() == expected_members
                }
                crate::process::MemberPidSnapshot::NeedHeap(_)
                    if group.copy_member_pids_into(&mut heap_member_pids) =>
                {
                    for &slot_pid in &heap_member_pids {
                        let Some(Some(arc)) = table.get(slot_pid) else {
                            continue;
                        };
                        if inspect_member(
                            slot_pid,
                            arc,
                            true,
                            &mut members,
                            &mut candidate_children,
                            &mut any_children_incomplete,
                        )
                        .is_err()
                        {
                            break 'scan;
                        }
                    }
                    members.len() == expected_members
                }
                _ => false,
            };

            if !fast_members_ok {
                #[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
                selective_wait_tests::GROUP_WAIT_FALLBACK_SCANS.with(|n| n.set(n.get() + 1));
                members.clear();
                candidate_children.clear();
                any_children_incomplete = true;
                for (slot_pid, slot) in table.iter().enumerate() {
                    let Some(arc) = slot else { continue };
                    if inspect_member(
                        slot_pid,
                        arc,
                        false,
                        &mut members,
                        &mut candidate_children,
                        &mut any_children_incomplete,
                    )
                    .is_err()
                    {
                        break 'scan;
                    }
                }
            }

            let mut evaluate_candidate = |child_pid: ProcessId, arc: &ProcessArc| -> bool {
                let mut child = arc.lock();
                let is_natural_child = wait_member_generation(&members, child.ppid).is_some();
                let ptrace_live_owner = if ptrace_active {
                    child.tracer_pid.and_then(|tp| {
                        let tg = child.tracer_generation;
                        (wait_member_generation(&members, tp) == Some(tg)).then_some((tp, tg))
                    })
                } else {
                    None
                };
                let ptrace_exit_owner = if ptrace_active {
                    child
                        .ptrace_exit_tracer
                        .filter(|&(tp, tg)| wait_member_generation(&members, tp) == Some(tg.get()))
                } else {
                    None
                };
                if !is_natural_child && ptrace_live_owner.is_none() && ptrace_exit_owner.is_none() {
                    return false;
                }
                if child.autoreap && ptrace_live_owner.is_none() && ptrace_exit_owner.is_none() {
                    return false;
                }
                if ptrace_live_owner.is_none()
                    && ptrace_exit_owner.is_none()
                    && !(is_natural_child && child.ptrace_exited_to_parent)
                    && !matches_clone_filter(opts.clone_filter, child.exit_signal)
                {
                    return false;
                }
                let Some(view_pid) = child.wait_pid_in_namespace(&parent_namespace) else {
                    return false;
                };
                match target {
                    WaitTarget::Any => {}
                    WaitTarget::Pid(want) => {
                        if view_pid != want {
                            return false;
                        }
                        wake_pid = child_pid;
                    }
                    WaitTarget::GlobalPgid(want_pgid) => {
                        if child.thread_group.pgid() != want_pgid {
                            return false;
                        }
                    }
                    WaitTarget::LocalPgid(want_pgid) => {
                        if !child.matches_wait_local_pgid(&parent_namespace, want_pgid) {
                            return false;
                        }
                    }
                    WaitTarget::PidFd {
                        global_tgid,
                        generation,
                    } => {
                        if child_pid != global_tgid || child.generation != generation {
                            return false;
                        }
                        wake_pid = child_pid;
                    }
                }
                selected_exists = true;
                // `ptrace_exit_tracer` is set only while `terminate_process`
                // is enqueuing the non-child `PtraceExitReport` into the tracer's
                // `ptrace_exit_reports`. Treat as transient so the next scan consumes
                // the single authoritative report under the owner's PCB lock.
                if opts.exited
                    && !is_natural_child
                    && ptrace_exit_owner.is_some()
                    && child.state == ProcessState::Zombie
                {
                    transient = true;
                    return false;
                }
                // A zombie leader whose group is empty is reported once its
                // teardown is published and it has switched out for good.
                if opts.exited && is_natural_child && child.state == ProcessState::Zombie {
                    let reportable = child.tgid == child_pid
                        && child.thread_group.members() == 1
                        && !child.ptrace_exit_pending_reap;
                    let in_flight = is_exiting_zombie_in_flight(&child, child_pid);
                    let reapable = reportable
                        && child
                            .teardown_done
                            .load(core::sync::atomic::Ordering::Acquire)
                        && !child.on_cpu.load(core::sync::atomic::Ordering::Acquire)
                        && !child
                            .switch_reap_pending
                            .load(core::sync::atomic::Ordering::Acquire);
                    if !reapable {
                        transient |= reportable;
                        nohang_zombie_in_flight |= in_flight;
                        if child.thread_group.live() == 0 {
                            return false;
                        }
                    } else {
                        if !nowait
                            && child
                                .wait_claimed
                                .compare_exchange(
                                    false,
                                    true,
                                    core::sync::atomic::Ordering::AcqRel,
                                    core::sync::atomic::Ordering::Acquire,
                                )
                                .is_err()
                        {
                            transient = true;
                            return false;
                        }
                        let event = zombie_wait_event_locked(&child);
                        let rusage = WaitChildRusage::from_child_locked(&child);
                        found = Some((
                            child_pid,
                            event,
                            view_pid,
                            None,
                            child.generation,
                            Some(child.exit_uid),
                            rusage,
                        ));
                        return true;
                    }
                }
                // Report ptrace stops on any tracee owned by this thread group.
                if !matches!(child.state, ProcessState::Zombie | ProcessState::Terminated)
                    && child.ptrace_stop_pending
                {
                    if let Some(owner) = ptrace_live_owner {
                        let sig = if child.ptrace_stop_sig != 0 {
                            child.ptrace_stop_sig
                        } else {
                            crate::signal::Signal::SIGTRAP.as_u8()
                        };
                        let ev_code = child.ptrace_stop_event_code;
                        if !nowait {
                            child.ptrace_stop_pending = false;
                            claimed_ptrace_stop = Some((owner.0, owner.1, child.ptrace_stop_seq));
                        }
                        let kind = WaitEventKind::PtraceEvent {
                            sig,
                            event: ev_code,
                        };
                        let rusage = WaitChildRusage::from_child_locked(&child);
                        found = Some((
                            child_pid,
                            kind,
                            view_pid,
                            Some(owner),
                            child.generation,
                            None,
                            rusage,
                        ));
                        return true;
                    }
                }
                if child.state != ProcessState::Terminated
                    && (child.state != ProcessState::Zombie || child.thread_group.live() > 0)
                    && is_natural_child
                    && child.tgid == child_pid
                {
                    if opts.stopped {
                        let stop_ev = if nowait {
                            child.thread_group.peek_stop_event().map(|sig| (sig, None))
                        } else {
                            child
                                .thread_group
                                .take_stop_event_with_seq()
                                .map(|(sig, seq)| (sig, Some(seq)))
                        };
                        if let Some((sig, wait_seq)) = stop_ev {
                            claimed_job_seq = wait_seq;
                            let rusage = WaitChildRusage::from_child_locked(&child);
                            found = Some((
                                child_pid,
                                WaitEventKind::Stopped(sig),
                                view_pid,
                                None,
                                child.generation,
                                None,
                                rusage,
                            ));
                            return true;
                        }
                    }
                    if opts.continued {
                        let cont_ev = if nowait {
                            child.thread_group.peek_continue_event().then_some(None)
                        } else {
                            child.thread_group.take_continue_event_with_seq().map(Some)
                        };
                        if let Some(wait_seq) = cont_ev {
                            claimed_job_seq = wait_seq;
                            let rusage = WaitChildRusage::from_child_locked(&child);
                            found = Some((
                                child_pid,
                                WaitEventKind::Continued,
                                view_pid,
                                None,
                                child.generation,
                                None,
                                rusage,
                            ));
                            return true;
                        }
                    }
                }
                false
            };

            if fast_members_ok && !any_children_incomplete && !ptrace_active {
                candidate_children.sort_unstable();
                candidate_children.dedup();
                for &child_pid in &candidate_children {
                    if wait_member_generation(&members, child_pid).is_some() {
                        continue;
                    }
                    let Some(Some(arc)) = table.get(child_pid) else {
                        continue;
                    };
                    if evaluate_candidate(child_pid, arc) {
                        break;
                    }
                }
            } else {
                #[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
                selective_wait_tests::GROUP_WAIT_FALLBACK_SCANS.with(|n| n.set(n.get() + 1));
                // Both passes walk the same locked table in slot order. Skip
                // members with a single forward cursor. Parent and tracer PIDs
                // are unordered, so look them up in the full snapshot.
                let mut remaining = members.iter().peekable();
                for (child_pid, slot) in table.iter().enumerate() {
                    let Some(arc) = slot else { continue };
                    if remaining.next_if(|&&(pid, _)| pid == child_pid).is_some() {
                        continue;
                    }
                    if evaluate_candidate(child_pid, arc) {
                        break;
                    }
                }
            }
        }
        if grew {
            continue;
        }
        if let Some((owner_pid, rep)) = cached_report {
            let event = if rep.term_sig != 0 {
                WaitEventKind::Signaled {
                    sig: rep.term_sig,
                    dumped: rep.core_dumped,
                }
            } else {
                WaitEventKind::Exited(rep.exit_code)
            };
            let outcome = WaitOutcome {
                global_pid: rep.global_pid,
                view_pid: rep.view_pid,
                event,
                host_uid: Some(rep.host_uid),
                rusage: WaitChildRusage {
                    utime_ticks: rep.user_ticks,
                    stime_ticks: rep.sys_ticks,
                    maxrss_kb: rep.maxrss_kb,
                },
            };
            if let Err(e) = publish(&outcome) {
                if !nowait {
                    if let Some(owner_arc) = get_process(owner_pid) {
                        let mut owner = owner_arc.lock();
                        if let Some(slot) = owner.ptrace_exit_reports.iter_mut().find(|r| {
                            r.claimed
                                && r.global_pid == rep.global_pid
                                && r.tracee_generation == rep.tracee_generation
                        }) {
                            slot.claimed = false;
                        }
                    }
                }
                return Err(e);
            }
            if !nowait {
                let mut released = false;
                if let Some(owner_arc) = get_process(owner_pid) {
                    let mut owner = owner_arc.lock();
                    if let Some(pos) = owner.ptrace_exit_reports.iter().position(|r| {
                        r.claimed
                            && r.global_pid == rep.global_pid
                            && r.tracee_generation == rep.tracee_generation
                    }) {
                        if owner.ptrace_attached_count > 0 {
                            owner.ptrace_exit_reports.remove_retaining_capacity(pos);
                        } else {
                            owner.ptrace_exit_reports.remove(pos);
                        }
                        crate::process::dec_active_ptrace_count();
                        released = true;
                    }
                }
                if released {
                    crate::process::release_ptrace_exit_reservation(
                        rep.global_pid,
                        rep.tracee_generation,
                    );
                }
            }
            return Ok(Some(outcome));
        }

        #[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
        selective_wait_tests::group_wait_phase(selective_wait_tests::GroupWaitPhase::Scanned);

        if let Some((child_pid, event, view_pid, ptrace_owner, child_gen, _cached_uid, rusage)) =
            found
        {
            let rusage = if opts.need_rusage
                && matches!(
                    event,
                    WaitEventKind::Stopped(_)
                        | WaitEventKind::Continued
                        | WaitEventKind::PtraceEvent { .. }
                ) {
                WaitChildRusage::refresh_live_group(child_pid, child_gen, rusage)
            } else {
                rusage
            };
            let outcome = WaitOutcome {
                global_pid: child_pid,
                view_pid,
                event,
                host_uid: None,
                rusage,
            };
            match event {
                WaitEventKind::Stopped(sig) => {
                    if let Err(e) = publish(&outcome) {
                        if !nowait {
                            if let Some(c) = get_process(child_pid) {
                                let mut cg = c.lock();
                                if ptrace_owner.is_some() {
                                    if let Some((tpid, tgen, stop_seq)) = claimed_ptrace_stop {
                                        if cg.generation == child_gen
                                            && cg.ptrace_stopped
                                            && cg.tracer_pid == Some(tpid)
                                            && cg.tracer_generation == tgen
                                            && cg.ptrace_stop_seq == stop_seq
                                        {
                                            cg.ptrace_stop_pending = true;
                                            cg.ptrace_stop_sig = sig;
                                        }
                                    }
                                } else if cg.generation == child_gen {
                                    if let Some(seq) = claimed_job_seq {
                                        if cg.thread_group.restore_stop_event_if_seq(sig, seq) {
                                            drop(cg);
                                            crate::process::wake_parent_for_restored_wait_event(
                                                pid, child_pid,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        return Err(e);
                    }
                    return Ok(Some(outcome));
                }
                WaitEventKind::PtraceEvent {
                    sig,
                    event: ev_code,
                } => {
                    if let Err(e) = publish(&outcome) {
                        if !nowait {
                            if let Some((tpid, tgen, stop_seq)) = claimed_ptrace_stop {
                                if let Some(c) = get_process(child_pid) {
                                    let mut cg = c.lock();
                                    if cg.generation == child_gen
                                        && cg.ptrace_stopped
                                        && cg.tracer_pid == Some(tpid)
                                        && cg.tracer_generation == tgen
                                        && cg.ptrace_stop_seq == stop_seq
                                    {
                                        cg.ptrace_stop_pending = true;
                                        cg.ptrace_stop_sig = sig;
                                        cg.ptrace_stop_event_code = ev_code;
                                    }
                                }
                            }
                        }
                        return Err(e);
                    }
                    return Ok(Some(outcome));
                }
                WaitEventKind::Continued => {
                    if let Err(e) = publish(&outcome) {
                        if !nowait {
                            if let Some(c) = get_process(child_pid) {
                                let cg = c.lock();
                                if cg.generation == child_gen {
                                    if let Some(seq) = claimed_job_seq {
                                        if cg.thread_group.restore_continue_event_if_seq(seq) {
                                            drop(cg);
                                            crate::process::wake_parent_for_restored_wait_event(
                                                pid, child_pid,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        return Err(e);
                    }
                    return Ok(Some(outcome));
                }
                WaitEventKind::Exited(_) | WaitEventKind::Signaled { .. } => {
                    if let Err(e) = publish(&outcome) {
                        if !nowait {
                            crate::process::release_wait_reap_with_generation(child_pid, child_gen);
                        }
                        return Err(e);
                    }
                    if nowait {
                        return Ok(Some(outcome));
                    }
                    group.accumulate_reaped_child_rusage(
                        outcome.rusage.utime_ticks,
                        outcome.rusage.stime_ticks,
                        outcome.rusage.maxrss_kb,
                    );
                    // G8 (review D2): the child may have been reparented since
                    // the scan (its parent thread exited). Unlink it from its current
                    // parent; reparenting runs under the same table lock.
                    {
                        let table = crate::process::PROCESS_TABLE.lock();
                        let parent_pid =
                            table
                                .get(child_pid)
                                .and_then(Option::as_ref)
                                .and_then(|child| {
                                    let g = child.lock();
                                    (g.generation == child_gen).then_some(g.ppid)
                                });
                        if let Some(parent) =
                            parent_pid.and_then(|p| table.get(p).and_then(Option::as_ref))
                        {
                            parent.lock().remove_child(child_pid);
                        }
                    }
                    crate::process::cleanup_zombie_with_generation(child_pid, child_gen);
                    return Ok(Some(outcome));
                }
            }
        }
        if !selected_exists {
            return Err(SyscallError::ECHILD);
        }
        if nohang && !nohang_zombie_in_flight {
            return Ok(None);
        }
        if transient || nohang_zombie_in_flight {
            if nohang && nohang_zombie_in_flight && inflight_spins < 16 {
                inflight_spins += 1;
                crate::force_reschedule();
                for _ in 0..16 {
                    core::hint::spin_loop();
                }
            } else {
                yield_and_halt();
            }
            continue;
        }
        let mut pre_block_abort = false;
        let mut pre_block_ptrace = false;
        {
            let mut proc = caller.lock();
            if crate::signal::should_abort_pending_block(&proc) {
                if proc.tracer_pid.is_some() && !crate::process::wait_abort_locked(&proc) {
                    pre_block_ptrace = true;
                } else {
                    pre_block_abort = true;
                }
            } else if group.child_events() != events {
                continue;
            } else {
                // The hosted interleaving pauses here with the caller PCB locked.
                #[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
                selective_wait_tests::group_wait_phase(
                    selective_wait_tests::GroupWaitPhase::Checked,
                );

                proc.enter_blocked_at(crate::get_ticks());
                proc.waiting_child = Some(wake_pid);
            }
        }
        if pre_block_abort {
            return Err(SyscallError::EINTR);
        }
        if pre_block_ptrace {
            match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
                super::ptrace::WaitPtraceAction::ContinueWait => continue,
                super::ptrace::WaitPtraceAction::AbortToSyscallExit => {
                    return Err(SyscallError::EINTR);
                }
                super::ptrace::WaitPtraceAction::None => {
                    if wait_should_abort(pid) || crate::signal::has_deliverable_signal(pid) {
                        return Err(SyscallError::EINTR);
                    }
                    continue;
                }
            }
        }
        #[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
        selective_wait_tests::group_wait_phase(selective_wait_tests::GroupWaitPhase::Blocked);

        crate::force_reschedule();
        // C3 repair 3 (#90): still Blocked, so nothing woke it and nothing else
        // runs here. Halt while still Blocked, so that a report wakes and kicks
        // this CPU, and only then make the task Ready for the next pass.
        if caller.lock().state == ProcessState::Blocked {
            crate::wait_kick::halt_blocked_wait(snapshot);
        }
        // Ready again, whether woken or not switched out at all.
        {
            let mut proc = caller.lock();
            if proc.state == ProcessState::Blocked {
                proc.enter_ready_at(crate::get_ticks());
            }
            proc.waiting_child = None;
        }
        // Drain deferred IRQ work (e.g. serial Ctrl+C/Ctrl+Z stdin wakes targeting
        // a sleeping foreground child) before looping back to wait4.
        crate::reschedule_if_needed();
    }
}

/// Issue #109 §4.1: Read-only `getpid` fast path reusing the namespace ID
/// already resolved under the single syscall-entry PCB lock.
#[inline]
pub(super) fn sys_getpid_fast(fast_ns_id: Option<Result<usize, ()>>) -> SyscallResult {
    match fast_ns_id {
        Some(Ok(ns_pid)) => {
            #[cfg(feature = "kcov")]
            {
                coverage::trace_pc(1110);
                coverage::trace_pc(1111);
                coverage::trace_pc(1112);
            }
            Ok(ns_pid)
        }
        Some(Err(())) => {
            #[cfg(feature = "kcov")]
            {
                coverage::trace_pc(1110);
                coverage::trace_pc(1111);
            }
            Err(SyscallError::EFAULT)
        }
        None => sys_getpid(),
    }
}

/// sys_getpid - 获取当前进程ID
///
/// PID Namespace: Returns the PID as seen from the process's owning namespace,
/// not the global (kernel internal) PID. For processes in the root namespace,
/// these are the same.
pub(super) fn sys_getpid() -> SyscallResult {
    #[cfg(feature = "kcov")]
    coverage::trace_pc(1110); // sys_getpid entry

    let global_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(global_pid).ok_or(SyscallError::ESRCH)?;

    #[cfg(feature = "kcov")]
    coverage::trace_pc(1111); // sys_getpid process resolved

    let ns_pid = {
        let proc = proc_arc.lock();
        if proc.tgid != proc.pid {
            // A thread reports its group's id, cached at
            // creation in the shared namespace (0 = translation failed).
            if proc.ns_tgid == 0 {
                return Err(SyscallError::EFAULT);
            }
            proc.ns_tgid
        } else {
            // Return the PID from the owning (leaf) namespace
            // The last entry in pid_ns_chain is the owning namespace
            // Translation failure returns EFAULT instead of leaking global PID.
            crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain)
                .ok_or(SyscallError::EFAULT)?
        }
    };

    #[cfg(feature = "kcov")]
    coverage::trace_pc(1112); // sys_getpid namespace translation succeeded

    Ok(ns_pid)
}

/// sys_getppid - 获取父进程ID
///
/// PID Namespace: Returns the parent's PID as seen from the current process's
/// owning namespace. If the parent is not visible in the namespace (e.g., parent
/// is in an ancestor namespace), returns 0 (orphan/adopted by namespace init).
pub(super) fn sys_getppid(
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    if let Some(cache) = fast_cache {
        if cache.ns_ppid != u32::MAX {
            #[cfg(feature = "kcov")]
            coverage::trace_pc(1124); // sys_getppid cached fast path
            return Ok(cache.ns_ppid as usize);
        }
    }
    let global_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(global_pid).ok_or(SyscallError::ESRCH)?;

    #[cfg(feature = "kcov")]
    coverage::trace_pc(1120); // sys_getppid process resolved

    // SMP TOCTOU fix: If our parent exits, reparents us, and is reaped
    // between dropping `proc.lock()` and `ns.lookup_ns_pid(parent_global_pid)`,
    // the stale PID lookup returns `None`. Re-check `proc.ppid` before
    // concluding ancestor-namespace orphan (`0`) so SMP callers never observe a
    // spurious `ppid == 0` during reparenting.
    for _ in 0..4 {
        let proc = proc_arc.lock();
        let own_ppid = proc.ppid;
        let tgid = proc.tgid;
        let is_group_member = tgid != proc.pid;

        // Get owning namespace for translation
        let owning_ns = crate::pid_namespace::owning_namespace(&proc.pid_ns_chain);
        drop(proc); // Release lock before looking up parent

        // A thread's parent is its group leader's parent, read
        // from the leader so a later reparent of the group is visible to every
        // thread. G1 keeps the leader PCB until the group is empty; if it is
        // already gone the thread falls back to its own recorded parent.
        let parent_global_pid = if is_group_member {
            get_process(tgid).map_or(own_ppid, |leader| leader.lock().ppid)
        } else {
            own_ppid
        };

        // If parent_pid is 0, the process has no parent (init)
        if parent_global_pid == 0 {
            #[cfg(feature = "kcov")]
            coverage::trace_pc(1121); // sys_getppid init/no-parent path
            return Ok(0);
        }

        // G8: a parent that is a non-leader thread (it forked this task, or
        // took it over from an exiting sibling) is reported as its process, as
        // Linux reports real_parent->tgid. The group's cached id in its own
        // namespace covers a leader whose mapping is already gone.
        let (parent_global_pid, parent_group) = match get_process(parent_global_pid) {
            Some(parent) => {
                let parent = parent.lock();
                if parent.tgid != parent.pid {
                    let parent_ns = crate::pid_namespace::owning_namespace(&parent.pid_ns_chain);
                    (parent.tgid, Some((parent.ns_tgid, parent_ns)))
                } else {
                    (parent_global_pid, None)
                }
            }
            None => (parent_global_pid, None),
        };

        // Try to translate parent's global PID to namespace-local PID
        if let Some(ns) = owning_ns {
            if ns.is_root() {
                #[cfg(feature = "kcov")]
                coverage::trace_pc(1124); // sys_getppid root namespace path
                return Ok(parent_global_pid);
            }
            // Look up parent's PID in our namespace
            if let Some(ns_ppid) = ns.lookup_ns_pid(parent_global_pid) {
                #[cfg(feature = "kcov")]
                coverage::trace_pc(1122); // sys_getppid parent visible
                return Ok(ns_ppid);
            }
            if let Some((ns_tgid, Some(parent_ns))) = parent_group {
                if ns_tgid != 0 && Arc::ptr_eq(&parent_ns, &ns) {
                    return Ok(ns_tgid);
                }
            }
            // Retry if we were reparented concurrently while unlocked.
            let latest_ppid = if is_group_member {
                get_process(tgid).map_or_else(|| proc_arc.lock().ppid, |leader| leader.lock().ppid)
            } else {
                proc_arc.lock().ppid
            };
            if latest_ppid != own_ppid {
                continue;
            }
            // Parent not visible in our namespace - return 0 (orphan semantics)
            // This happens when parent is in an ancestor namespace
            #[cfg(feature = "kcov")]
            coverage::trace_pc(1123); // sys_getppid orphaned namespace path
            return Ok(0);
        } else {
            // No namespace chain - return global PID (root namespace)
            #[cfg(feature = "kcov")]
            coverage::trace_pc(1124); // sys_getppid root namespace path
            return Ok(parent_global_pid);
        }
    }
    Ok(0)
}

/// Issue #109 §4.1: Read-only `gettid` fast path reusing the namespace TID
/// already resolved under the single syscall-entry PCB lock.
#[inline]
pub(super) fn sys_gettid_fast(fast_ns_id: Option<Result<usize, ()>>) -> SyscallResult {
    match fast_ns_id {
        Some(Ok(ns_tid)) => Ok(ns_tid),
        Some(Err(())) => Err(SyscallError::EFAULT),
        None => sys_gettid(),
    }
}

/// sys_gettid - 获取当前线程ID
///
/// 返回当前线程的 TID。对于主线程，TID == PID == TGID。
/// 对于子线程，TID 是线程的唯一标识，TGID 是所属进程组。
///
/// PID Namespace: Returns the TID as seen from the thread's owning namespace.
pub(super) fn sys_gettid() -> SyscallResult {
    let global_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(global_pid).ok_or(SyscallError::ESRCH)?;
    let proc = process.lock();

    // Return the TID from the owning namespace (TID == namespace-local PID)
    // Translation failure returns EFAULT instead of leaking global TID.
    let ns_tid = crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain)
        .ok_or(SyscallError::EFAULT)?;
    Ok(ns_tid)
}

/// sys_set_tid_address - 设置 clear_child_tid 指针
///
/// musl libc 在启动时调用此函数来注册 TID 清理指针。
/// 当线程退出时，内核应将 0 写入此地址并执行 futex_wake。
///
/// # Arguments
///
/// * `tidptr` - 指向用户空间 i32 的指针，可为 NULL
///
/// # Returns
///
/// 返回调用进程的 TID（当前等于 PID）
///
/// PID Namespace: Returns the namespace-local TID.
pub(super) fn sys_set_tid_address_on_cpu(
    cpu: usize,
    pid: ProcessId,
    tidptr: *mut i32,
    cached_ns_tid: u64,
) -> SyscallResult {
    if !tidptr.is_null() {
        validate_user_ptr_mut(tidptr as *mut u8, mem::size_of::<i32>())?;
    }
    if let Some(ns_tid) = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        proc.clear_child_tid = tidptr as u64;
        if cached_ns_tid != 0 {
            Some(cached_ns_tid as ProcessId)
        } else {
            crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain)
        }
    }) {
        return ns_tid.ok_or(SyscallError::EFAULT);
    }
    sys_set_tid_address(tidptr, None)
}

pub(super) fn sys_set_tid_address(
    tidptr: *mut i32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    // 验证用户指针（如果非空）— Linux set_tid_address stores the pointer
    // without faulting the page; write happens on thread exit.
    if !tidptr.is_null() {
        validate_user_ptr_mut(tidptr as *mut u8, mem::size_of::<i32>())?;
    }

    let ns_tid = if let Some(process) = entry_proc {
        let mut proc = process.lock();
        proc.clear_child_tid = tidptr as u64;
        crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain)
            .ok_or(SyscallError::EFAULT)?
    } else {
        let global_pid = current_pid().ok_or(SyscallError::ESRCH)?;
        crate::process::with_process_ref(global_pid, |process| -> Result<ProcessId, SyscallError> {
            let mut proc = process.lock();
            proc.clear_child_tid = tidptr as u64;
            crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain)
                .ok_or(SyscallError::EFAULT)
        })
        .ok_or(SyscallError::ESRCH)??
    };

    // 返回当前 TID (namespace-local)
    Ok(ns_tid)
}

/// sys_get_robust_list - GAP-5 G8: report a task's robust-list registration.
///
/// `pid` 0 names the caller. Another task must belong to the caller's thread
/// group, or the caller must hold ADMIN or be host root (a conservative stand-in
/// for Linux's ptrace-read check) and pass the LSM ptrace-access hook. `pid` is
/// namespace-local. Writes the length (24 when registered, else 0) to `len_ptr`
/// and the head address to `head_ptr`.
pub(super) fn sys_get_robust_list(
    pid: i32,
    head_ptr: *mut u64,
    len_ptr: *mut u64,
) -> SyscallResult {
    if pid < 0 {
        return Err(SyscallError::ESRCH);
    }
    let caller = current_pid().ok_or(SyscallError::ESRCH)?;
    // Fast path for self-query (`pid == 0`): single lock, zero Arc clones.
    if pid == 0 {
        let head =
            crate::process::with_process_ref(caller, |proc_arc| -> Result<u64, SyscallError> {
                let t = proc_arc.lock();
                if matches!(t.state, ProcessState::Zombie | ProcessState::Terminated) {
                    return Err(SyscallError::ESRCH);
                }
                Ok(t.robust_list_head)
            })
            .ok_or(SyscallError::ESRCH)??;
        if head_ptr.is_null() || len_ptr.is_null() {
            return Err(SyscallError::EFAULT);
        }
        let len: u64 = 24;
        crate::usercopy::copy_to_user_safe(len_ptr as *mut u8, &len.to_ne_bytes())
            .map_err(|_| SyscallError::EFAULT)?;
        crate::usercopy::copy_to_user_safe(head_ptr as *mut u8, &head.to_ne_bytes())
            .map_err(|_| SyscallError::EFAULT)?;
        return Ok(0);
    }
    let (caller_group, caller_ns, caller_domain) = {
        let proc_arc = get_process(caller).ok_or(SyscallError::ESRCH)?;
        let proc = proc_arc.lock();
        (
            Arc::clone(&proc.thread_group),
            crate::pid_namespace::owning_namespace(&proc.pid_ns_chain),
            proc.landlock_domain.clone(),
        )
    };
    let target = if pid == 0 {
        caller
    } else if let Some(ns) = caller_ns {
        crate::pid_namespace::resolve_pid_in_namespace(&ns, pid as ProcessId)
            .ok_or(SyscallError::ESRCH)?
    } else {
        pid as ProcessId
    };
    let (head, len, foreign_target) = {
        let target_arc = get_process(target).ok_or(SyscallError::ESRCH)?;
        let t = target_arc.lock();
        if matches!(t.state, ProcessState::Zombie | ProcessState::Terminated) {
            return Err(SyscallError::ESRCH);
        }
        if !LandlockDomain::is_same_or_ancestor(caller_domain.as_ref(), t.landlock_domain.as_ref())
        {
            return Err(SyscallError::EPERM);
        }
        // The hook's object, a snapshot of the target's current
        // credentials taken under its PCB lock; none for a group member,
        // which Linux's ptrace_may_access admits before the LSM check. A busy
        // credential lock (EAGAIN) is reported only after the DAC check.
        let foreign_target = if Arc::ptr_eq(&t.thread_group, &caller_group) {
            None
        } else {
            Some(lsm_process_ctx_from(&t))
        };
        (
            t.robust_list_head,
            // Linux always reports sizeof(struct robust_list_head), 24.
            24u64,
            foreign_target,
        )
    };
    if let Some(target_ctx) = foreign_target {
        // P-5: Cross-process get_robust_list requires root-ns CAP_SYS_PTRACE or
        // root-ns CapRights::ADMIN (never bare euid == 0).
        if !crate::process::current_has_root_cap_or_admin(crate::process::CAP_SYS_PTRACE) {
            return Err(SyscallError::EPERM);
        }
        let target_ctx = target_ctx?;
        // A cross-group read is a ptrace-read access,
        // mediated by the LSM after the DAC check, as Linux's
        // `ptrace_may_access` calls `security_ptrace_access_check`. Fail
        // closed when the subject cannot be described. No PCB lock is held.
        let tracer_ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        lsm::hook_ptrace(&tracer_ctx, &target_ctx, lsm::ptrace_op::READ)
            .map_err(lsm_error_to_syscall)?;
    }
    if head_ptr.is_null() || len_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    crate::usercopy::copy_to_user_safe(len_ptr as *mut u8, &len.to_ne_bytes())
        .map_err(|_| SyscallError::EFAULT)?;
    crate::usercopy::copy_to_user_safe(head_ptr as *mut u8, &head.to_ne_bytes())
        .map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

/// sys_set_robust_list - 注册 robust_list 头指针
///
/// robust_list 用于跟踪进程持有的 robust futex，以便在进程异常退出时
/// 内核能够自动释放这些锁，防止死锁。
///
/// # Arguments
///
/// * `head` - 指向 robust_list_head 结构的用户空间指针
/// * `len` - robust_list_head 结构的大小（必须为 24）
///
/// # Returns
///
/// 成功返回 0
pub(super) fn sys_set_robust_list_on_cpu(
    cpu: usize,
    pid: ProcessId,
    head: *const u8,
    len: usize,
) -> SyscallResult {
    const ROBUST_LIST_HEAD_SIZE: usize = 24;
    if head.is_null() {
        if crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
            proc.robust_list_head = 0;
            proc.robust_list_len = 0;
        })
        .is_some()
        {
            return Ok(0);
        }
        return sys_set_robust_list(head, len);
    }
    if len != ROBUST_LIST_HEAD_SIZE {
        return Err(SyscallError::EINVAL);
    }
    validate_user_ptr(head, len)?;
    if crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        proc.robust_list_head = head as u64;
        proc.robust_list_len = len;
    })
    .is_some()
    {
        return Ok(0);
    }
    sys_set_robust_list(head, len)
}

pub(super) fn sys_set_robust_list(head: *const u8, len: usize) -> SyscallResult {
    /// Linux robust_list_head 结构大小
    /// struct robust_list_head {
    ///     struct robust_list *list;         // 8 bytes
    ///     long futex_offset;                // 8 bytes
    ///     struct robust_list *list_op_pending; // 8 bytes
    /// }
    const ROBUST_LIST_HEAD_SIZE: usize = 24;

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;

    // 允许 NULL 指针（用于清除）
    if head.is_null() {
        crate::process::with_process_ref(pid, |process| {
            let mut proc = process.lock();
            proc.robust_list_head = 0;
            proc.robust_list_len = 0;
        })
        .ok_or(SyscallError::ESRCH)?;
        return Ok(0);
    }

    // Linux 要求 len 必须等于 sizeof(struct robust_list_head) == 24
    if len != ROBUST_LIST_HEAD_SIZE {
        return Err(SyscallError::EINVAL);
    }

    // 验证用户内存范围（Linux set_robust_list 仅校验地址合法性，退出时再安全读取）
    validate_user_ptr(head, len)?;
    crate::process::with_process_ref(pid, |process| {
        let mut proc = process.lock();
        proc.robust_list_head = head as u64;
        proc.robust_list_len = len;
    })
    .ok_or(SyscallError::ESRCH)?;

    Ok(0)
}

// ============================================================================
// 用户/组ID系统调用
// ============================================================================

/// sys_getuid - 获取真实用户ID
pub(super) fn sys_getuid(entry_creds: Option<crate::process::CredentialIds>) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1100); // sys_getuid entry
    }
    let creds = entry_creds
        .or_else(crate::process::current_credentials)
        .ok_or(SyscallError::EPERM)?;
    Ok(creds.uid as usize)
}

/// sys_geteuid - 获取有效用户ID
pub(super) fn sys_geteuid(entry_creds: Option<crate::process::CredentialIds>) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1101); // sys_geteuid entry
    }
    let creds = entry_creds
        .or_else(crate::process::current_credentials)
        .ok_or(SyscallError::EPERM)?;
    Ok(creds.euid as usize)
}

/// sys_getgid - 获取真实组ID
pub(super) fn sys_getgid(entry_creds: Option<crate::process::CredentialIds>) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1102); // sys_getgid entry
    }
    let creds = entry_creds
        .or_else(crate::process::current_credentials)
        .ok_or(SyscallError::EPERM)?;
    Ok(creds.gid as usize)
}

/// sys_getegid - 获取有效组ID
pub(super) fn sys_getegid(entry_creds: Option<crate::process::CredentialIds>) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1103); // sys_getegid entry
    }
    let creds = entry_creds
        .or_else(crate::process::current_credentials)
        .ok_or(SyscallError::EPERM)?;
    Ok(creds.egid as usize)
}

// ============================================================================
// POSIX/Linux Credentials (`set*id`), Supplementary Groups & Capabilities
// ============================================================================

/// Linux x86_64 `_LINUX_CAPABILITY_VERSION_*` constants (verified via `<linux/capability.h>`).
pub(super) const LINUX_CAPABILITY_VERSION_1: u32 = 0x1998_0330;
pub(super) const LINUX_CAPABILITY_VERSION_2: u32 = 0x2007_1026;
pub(super) const LINUX_CAPABILITY_VERSION_3: u32 = 0x2008_0522;
const CAP_HEADER_SIZE: usize = 8;
const CAP_DATA_SIZE: usize = 12;

fn creds_err_to_syscall(err: crate::process::CredentialsError) -> SyscallError {
    match err {
        crate::process::CredentialsError::NoCurrentProcess => SyscallError::ESRCH,
        crate::process::CredentialsError::PermissionDenied => SyscallError::EPERM,
        crate::process::CredentialsError::TooManyGroups
        | crate::process::CredentialsError::UnmappedGroup => SyscallError::EINVAL,
        crate::process::CredentialsError::OutOfMemory => SyscallError::ENOMEM,
    }
}

/// Pure POSIX/Linux `setuid(2)` transition on `Credentials`.
pub(super) fn apply_setuid_locked(
    creds: &mut crate::process::Credentials,
    ns: &crate::UserNamespace,
    uid: u32,
) -> Result<bool, SyscallError> {
    if uid == u32::MAX {
        return Err(SyscallError::EINVAL);
    }
    let old_local = creds.local_uids(ns);
    let [real, _, saved, _] = old_local;
    let old_uid = creds.uid;
    let old_euid = creds.euid;
    let old_suid = creds.suid;
    let old_fsuid = creds.fsuid;

    let privileged = creds.has_cap(crate::process::CAP_SETUID);
    if privileged {
        creds.uid = uid;
        creds.euid = uid;
        creds.suid = uid;
        creds.fsuid = uid;
    } else if uid == real || uid == saved {
        creds.euid = uid;
        creds.fsuid = uid;
    } else {
        return Err(SyscallError::EPERM);
    }
    let origin_changed = creds.dac_origins.assign_uid(
        privileged,
        true,
        if privileged {
            crate::process::SavedId::Local
        } else {
            crate::process::SavedId::Keep
        },
    );
    creds.apply_uid_caps(old_local, creds.local_uids(ns));
    Ok(origin_changed
        || creds.uid != old_uid
        || creds.euid != old_euid
        || creds.suid != old_suid
        || creds.fsuid != old_fsuid)
}

/// Pure POSIX/Linux `setgid(2)` transition on `Credentials`.
pub(super) fn apply_setgid_locked(
    creds: &mut crate::process::Credentials,
    ns: &crate::UserNamespace,
    gid: u32,
) -> Result<bool, SyscallError> {
    if gid == u32::MAX {
        return Err(SyscallError::EINVAL);
    }
    let [real, _, saved, _] = creds.local_gids(ns);
    let old_gid = creds.gid;
    let old_egid = creds.egid;
    let old_sgid = creds.sgid;
    let old_fsgid = creds.fsgid;

    let privileged = creds.has_cap(crate::process::CAP_SETGID);
    if privileged {
        creds.gid = gid;
        creds.egid = gid;
        creds.sgid = gid;
        creds.fsgid = gid;
    } else if gid == real || gid == saved {
        creds.egid = gid;
        creds.fsgid = gid;
    } else {
        return Err(SyscallError::EPERM);
    }
    let origin_changed = creds.dac_origins.assign_gid(
        privileged,
        true,
        if privileged {
            crate::process::SavedId::Local
        } else {
            crate::process::SavedId::Keep
        },
    );
    Ok(origin_changed
        || creds.gid != old_gid
        || creds.egid != old_egid
        || creds.sgid != old_sgid
        || creds.fsgid != old_fsgid)
}

/// Pure POSIX/Linux `setreuid(2)` transition on `Credentials`.
pub(super) fn apply_setreuid_locked(
    creds: &mut crate::process::Credentials,
    ns: &crate::UserNamespace,
    ruid: u32,
    euid: u32,
) -> Result<bool, SyscallError> {
    let old_local = creds.local_uids(ns);
    let [real, effective, saved, _] = old_local;
    let old_uid = creds.uid;
    let old_euid = creds.euid;
    let old_suid = creds.suid;
    let old_fsuid = creds.fsuid;
    let privileged = creds.has_cap(crate::process::CAP_SETUID);

    let new_uid = if ruid == u32::MAX {
        old_uid
    } else {
        if !privileged && ruid != real && ruid != effective {
            return Err(SyscallError::EPERM);
        }
        ruid
    };
    let new_euid = if euid == u32::MAX {
        old_euid
    } else {
        if !privileged && euid != real && euid != effective && euid != saved {
            return Err(SyscallError::EPERM);
        }
        euid
    };
    let copy_saved = ruid != u32::MAX || (euid != u32::MAX && new_euid != real);
    let new_suid = if copy_saved { new_euid } else { old_suid };
    creds.uid = new_uid;
    creds.euid = new_euid;
    creds.suid = new_suid;
    creds.fsuid = new_euid;
    let origin_changed = creds.dac_origins.assign_uid(
        ruid != u32::MAX,
        euid != u32::MAX,
        if copy_saved {
            crate::process::SavedId::Effective
        } else {
            crate::process::SavedId::Keep
        },
    );
    creds.apply_uid_caps(old_local, creds.local_uids(ns));
    Ok(origin_changed
        || creds.uid != old_uid
        || creds.euid != old_euid
        || creds.suid != old_suid
        || creds.fsuid != old_fsuid)
}

/// Pure POSIX/Linux `setregid(2)` transition on `Credentials`.
pub(super) fn apply_setregid_locked(
    creds: &mut crate::process::Credentials,
    ns: &crate::UserNamespace,
    rgid: u32,
    egid: u32,
) -> Result<bool, SyscallError> {
    let [real, effective, saved, _] = creds.local_gids(ns);
    let old_gid = creds.gid;
    let old_egid = creds.egid;
    let old_sgid = creds.sgid;
    let old_fsgid = creds.fsgid;
    let privileged = creds.has_cap(crate::process::CAP_SETGID);

    let new_gid = if rgid == u32::MAX {
        old_gid
    } else {
        if !privileged && rgid != real && rgid != effective {
            return Err(SyscallError::EPERM);
        }
        rgid
    };
    let new_egid = if egid == u32::MAX {
        old_egid
    } else {
        if !privileged && egid != real && egid != effective && egid != saved {
            return Err(SyscallError::EPERM);
        }
        egid
    };
    let copy_saved = rgid != u32::MAX || (egid != u32::MAX && new_egid != real);
    let new_sgid = if copy_saved { new_egid } else { old_sgid };
    creds.gid = new_gid;
    creds.egid = new_egid;
    creds.sgid = new_sgid;
    creds.fsgid = new_egid;
    let origin_changed = creds.dac_origins.assign_gid(
        rgid != u32::MAX,
        egid != u32::MAX,
        if copy_saved {
            crate::process::SavedId::Effective
        } else {
            crate::process::SavedId::Keep
        },
    );
    Ok(origin_changed
        || creds.gid != old_gid
        || creds.egid != old_egid
        || creds.sgid != old_sgid
        || creds.fsgid != old_fsgid)
}

/// Pure Linux `setresuid(2)` transition on `Credentials`.
pub(super) fn apply_setresuid_locked(
    creds: &mut crate::process::Credentials,
    ns: &crate::UserNamespace,
    ruid: u32,
    euid: u32,
    suid: u32,
) -> Result<bool, SyscallError> {
    let old_local = creds.local_uids(ns);
    let [real, effective, saved, _] = old_local;
    let old_uid = creds.uid;
    let old_euid = creds.euid;
    let old_suid = creds.suid;
    let old_fsuid = creds.fsuid;
    let privileged = creds.has_cap(crate::process::CAP_SETUID);

    let check = |v: u32| -> Result<(), SyscallError> {
        if v != u32::MAX && !privileged && v != real && v != effective && v != saved {
            Err(SyscallError::EPERM)
        } else {
            Ok(())
        }
    };
    check(ruid)?;
    check(euid)?;
    check(suid)?;

    if ruid != u32::MAX {
        creds.uid = ruid;
    }
    if euid != u32::MAX {
        creds.euid = euid;
    }
    if suid != u32::MAX {
        creds.suid = suid;
    }
    creds.fsuid = creds.euid;
    let origin_changed = creds.dac_origins.assign_uid(
        ruid != u32::MAX,
        euid != u32::MAX,
        if suid != u32::MAX {
            crate::process::SavedId::Local
        } else {
            crate::process::SavedId::Keep
        },
    );
    creds.apply_uid_caps(old_local, creds.local_uids(ns));
    Ok(origin_changed
        || creds.uid != old_uid
        || creds.euid != old_euid
        || creds.suid != old_suid
        || creds.fsuid != old_fsuid)
}

/// Pure Linux `setresgid(2)` transition on `Credentials`.
pub(super) fn apply_setresgid_locked(
    creds: &mut crate::process::Credentials,
    ns: &crate::UserNamespace,
    rgid: u32,
    egid: u32,
    sgid: u32,
) -> Result<bool, SyscallError> {
    let [real, effective, saved, _] = creds.local_gids(ns);
    let old_gid = creds.gid;
    let old_egid = creds.egid;
    let old_sgid = creds.sgid;
    let old_fsgid = creds.fsgid;
    let privileged = creds.has_cap(crate::process::CAP_SETGID);

    let check = |v: u32| -> Result<(), SyscallError> {
        if v != u32::MAX && !privileged && v != real && v != effective && v != saved {
            Err(SyscallError::EPERM)
        } else {
            Ok(())
        }
    };
    check(rgid)?;
    check(egid)?;
    check(sgid)?;

    if rgid != u32::MAX {
        creds.gid = rgid;
    }
    if egid != u32::MAX {
        creds.egid = egid;
    }
    if sgid != u32::MAX {
        creds.sgid = sgid;
    }
    creds.fsgid = creds.egid;
    let origin_changed = creds.dac_origins.assign_gid(
        rgid != u32::MAX,
        egid != u32::MAX,
        if sgid != u32::MAX {
            crate::process::SavedId::Local
        } else {
            crate::process::SavedId::Keep
        },
    );
    Ok(origin_changed
        || creds.gid != old_gid
        || creds.egid != old_egid
        || creds.sgid != old_sgid
        || creds.fsgid != old_fsgid)
}

/// Pure Linux `setfsuid(2)` transition: returns `(old_fsuid, changed)`.
/// Applies Linux `cap_task_fix_setuid(LSM_SETID_FS)` effective capability
/// adjustments for `CAP_FS_MASK` when transitioning `fsuid` across `0`.
pub(super) fn apply_setfsuid_locked(
    creds: &mut crate::process::Credentials,
    ns: &crate::UserNamespace,
    fsuid: u32,
    lsm_allowed: bool,
) -> (u32, bool) {
    const CAP_FS_MASK: u64 = (1u64 << crate::process::CAP_CHOWN)
        | (1u64 << crate::process::CAP_DAC_OVERRIDE)
        | (1u64 << crate::process::CAP_DAC_READ_SEARCH)
        | (1u64 << crate::process::CAP_FOWNER)
        | (1u64 << crate::process::CAP_FSETID)
        | (1u64 << crate::process::CAP_MKNOD)
        | (1u64 << crate::process::CAP_MAC_OVERRIDE);
    let [real, effective, saved, fs] = creds.local_uids(ns);
    let old = if fs == u32::MAX { 65534 } else { fs };
    if fsuid == u32::MAX || !lsm_allowed {
        return (old, false);
    }
    let allowed = creds.has_cap(crate::process::CAP_SETUID)
        || fsuid == real
        || fsuid == effective
        || fsuid == saved
        || fsuid == fs;
    if allowed && fsuid != fs {
        creds.dac_origins.assign_fsuid();
        creds.fsuid = fsuid;
        if old == 0 && fsuid != 0 {
            creds.cap_effective &= !CAP_FS_MASK;
        } else if old != 0 && fsuid == 0 {
            creds.cap_effective |= creds.cap_permitted & CAP_FS_MASK;
        }
        return (old, true);
    }
    (old, false)
}

/// Pure Linux `setfsgid(2)` transition: returns `(old_fsgid, changed)`.
pub(super) fn apply_setfsgid_locked(
    creds: &mut crate::process::Credentials,
    ns: &crate::UserNamespace,
    fsgid: u32,
    lsm_allowed: bool,
) -> (u32, bool) {
    let [real, effective, saved, fs] = creds.local_gids(ns);
    let old = if fs == u32::MAX { 65534 } else { fs };
    if fsgid == u32::MAX || !lsm_allowed {
        return (old, false);
    }
    let allowed = creds.has_cap(crate::process::CAP_SETGID)
        || fsgid == real
        || fsgid == effective
        || fsgid == saved
        || fsgid == fs;
    if allowed && fsgid != fs {
        creds.dac_origins.assign_fsgid();
        creds.fsgid = fsgid;
        return (old, true);
    }
    (old, false)
}

/// Pure Linux `capset(2)` validation and mutation on `Credentials`.
pub(super) fn apply_capset_locked(
    creds: &mut crate::process::Credentials,
    new_eff: u64,
    new_perm: u64,
    new_inh: u64,
) -> Result<bool, SyscallError> {
    let mask = crate::process::CAP_VALID_MASK;
    let eff = new_eff & mask;
    let perm = new_perm & mask;
    let inh = new_inh & mask;

    // Linux `cap_capset`:
    // 1. new permitted must be a subset of old permitted.
    if (perm & !creds.cap_permitted) != 0 {
        return Err(SyscallError::EPERM);
    }
    // 2. new effective must be a subset of new permitted.
    if (eff & !perm) != 0 {
        return Err(SyscallError::EPERM);
    }
    // 3. new inheritable cannot add bits outside (old_inh | old_perm) unless
    //    CAP_SETPCAP is currently effective, and with CAP_SETPCAP cannot exceed
    //    (old_inh | cap_bounding).
    let has_setpcap = creds.has_cap(crate::process::CAP_SETPCAP);
    if !has_setpcap && (inh & !(creds.cap_inheritable | creds.cap_permitted)) != 0 {
        return Err(SyscallError::EPERM);
    }
    if has_setpcap
        && (inh & !(creds.cap_inheritable | creds.cap_permitted | creds.cap_bounding)) != 0
    {
        return Err(SyscallError::EPERM);
    }

    let new_amb = creds.cap_ambient & perm & inh;
    let changed = creds.cap_effective != eff
        || creds.cap_permitted != perm
        || creds.cap_inheritable != inh
        || creds.cap_ambient != new_amb;
    creds.cap_effective = eff;
    creds.cap_permitted = perm;
    creds.cap_inheritable = inh;
    creds.cap_ambient = new_amb;
    Ok(changed)
}

/// `setuid(105)`
/// Snapshot the current process's shared credentials and accounting domain
/// before a credential mutation so effective/fs ID changes atomically mark the
/// address space nondumpable while `CredentialMutationGuard` blocks foreign
/// `try_credentials_read()` observers.
fn current_creds_and_mm() -> Result<
    (
        Arc<crate::process::SharedCredentials>,
        Arc<crate::process::MmLock>,
        Arc<crate::user_namespace::UserNamespace>,
        Arc<crate::process::ThreadGroup>,
    ),
    SyscallError,
> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let proc = proc_arc.lock();
    Ok((
        proc.shared_credentials(),
        Arc::clone(&proc.mm),
        Arc::clone(&proc.user_ns),
        Arc::clone(&proc.thread_group),
    ))
}

/// Final pre-TID-store NPROC revalidation gate for `CLONE_THREAD`.
///
/// Acquires `CredentialAuthorization` and validates the migrated thread's
/// pending NPROC reservation against `live_rlim_nproc`, ensuring the child PCB
/// guard is explicitly dropped BEFORE returning `Err(EAGAIN)` so rollback
/// (`rollback_child_ptrace_auto_attach`, `cleanup_unscheduled_process`) can
/// safely re-lock the child PCB without self-deadlock.
pub(crate) fn begin_clone_thread_nproc_commit_gate(
    parent_credentials_arc: &Arc<crate::process::SharedCredentials>,
    child_arc: &ProcessArc,
    admission_limit_epoch: u64,
) -> Result<crate::process::CredentialAuthorization, SyscallError> {
    let auth = parent_credentials_arc.begin_authorization();
    let has_bypass_cap = {
        let creds = auth.read();
        creds.has_cap(crate::process::CAP_SYS_RESOURCE)
            || creds.has_cap(crate::process::CAP_SYS_ADMIN)
    };
    let revalidation_result = {
        let mut child = child_arc.lock();
        child.revalidate_pending_nproc_thread_locked(admission_limit_epoch, has_bypass_cap)
    };
    if let Err(e) = revalidation_result {
        drop(auth);
        return Err(e);
    }
    Ok(auth)
}

/// Run under SharedCredentials::mutate. The UID helpers touch only these
/// scalar IDs and capability masks. Stage them without copying group storage.
/// A failed aggregate transfer (either `NPROC` slot reservation/exec freeze or
/// `HeapOwner` rebind) must leave credentials, their generation, accounting,
/// and dumpability untouched, including the capability side of a root drop.
///
/// Returns `(changed, displaced_nproc)` on success and stashes any armed
/// `NprocRebindPlan` into `aborted_plan` if `try_rebind_host_uid` fails, so
/// BOTH displaced and aborted `Arc` references drop strictly OUTSIDE
/// `SharedCredentials::mutate` (zero `Arc` drops under credential mutation lock).
fn apply_accounted_uid(
    creds: &mut crate::process::Credentials,
    user_ns: &Arc<crate::user_namespace::UserNamespace>,
    owner: &mm::heap_admission::HeapOwner,
    nproc_group: Option<&Arc<crate::process::ThreadGroup>>,
    aborted_plan: &mut Option<crate::process::NprocRebindPlan>,
    apply: impl FnOnce(&mut crate::process::Credentials) -> Result<bool, SyscallError>,
) -> Result<(bool, Option<crate::process::NprocDisplaced>), SyscallError> {
    let old = crate::process::FullCredentialsSnapshot::from_creds(creds);
    let old_origins = creds.dac_origins.uid();
    let old_host = creds.host_real_ids(user_ns).0;
    let result = apply(creds).and_then(|changed| {
        let new_host = creds.host_real_ids(user_ns).0;
        let mut displaced = None;
        if creds.uid != old.uid || old_host != new_host {
            let host = user_ns
                .map_uid_from_ns(creds.uid)
                .ok_or(SyscallError::EINVAL)?;
            // Phase 1: Prepare & pin NPROC destination buckets (and verify
            // no exec accounting freeze is active) strictly BEFORE mutating
            // HeapOwner so a failure never requires rolling back HeapOwner.
            let nproc_plan = if old_host != Some(host) {
                match nproc_group {
                    Some(group) => Some(crate::process::NprocRebindPlan::prepare_uid_change(
                        group, user_ns, host,
                    )?),
                    None => None,
                }
            } else {
                None
            };
            // Phase 2: Rebind HeapOwner outside accounting locks. On failure,
            // transfer `nproc_plan` into `aborted_plan` so unpinning and `Arc`
            // drops execute strictly after `SharedCredentials::mutate` returns.
            if owner.try_rebind_host_uid(host).is_err() {
                *aborted_plan = nproc_plan;
                return Err(SyscallError::EAGAIN);
            }
            // Phase 3: Infallibly commit the aggregate NPROC transfer atomically
            // and advance the group's real-UID epoch for lazy per-task flags,
            // deferring `NprocDisplaced` drop until outside `mutate`.
            if let Some(plan) = nproc_plan {
                displaced = Some(plan.commit_uid_change());
            }
        }
        Ok((changed, displaced))
    });
    if result.is_err() {
        creds.dac_origins.set_uid(old_origins);
        creds.uid = old.uid;
        creds.euid = old.euid;
        creds.suid = old.suid;
        creds.fsuid = old.fsuid;
        creds.cap_effective = old.cap_effective;
        creds.cap_permitted = old.cap_permitted;
        creds.cap_ambient = old.cap_ambient;
    }
    result
}

#[inline]
pub(super) fn validate_mapped_uid(
    user_ns: &crate::user_namespace::UserNamespace,
    uid: u32,
) -> Result<(), SyscallError> {
    if uid != u32::MAX && user_ns.map_uid_from_ns(uid).is_none() {
        return Err(SyscallError::EINVAL);
    }
    Ok(())
}

#[inline]
pub(super) fn validate_mapped_gid(
    user_ns: &crate::user_namespace::UserNamespace,
    gid: u32,
) -> Result<(), SyscallError> {
    if gid != u32::MAX && user_ns.map_gid_from_ns(gid).is_none() {
        return Err(SyscallError::EINVAL);
    }
    Ok(())
}

/// `setuid(105)`
pub(super) fn sys_setuid(uid: u32) -> SyscallResult {
    if uid == u32::MAX {
        return Err(SyscallError::EINVAL);
    }
    if !lsm::is_permissive_noop() {
        let ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        lsm::hook_task_setuid(&ctx, uid, u32::MAX).map_err(lsm_error_to_syscall)?;
    }
    let (shared, mm_arc, user_ns, group) = current_creds_and_mm()?;
    validate_mapped_uid(&user_ns, uid)?;
    let mut inner_err = None;
    let mut aborted_plan = None;
    let mut changed = false;
    let mut used_priv = false;
    let res = shared.mutate(|creds| {
        let old = creds.local_uids(&user_ns);
        let had_cap = creds.has_cap(crate::process::CAP_SETUID);
        match apply_accounted_uid(
            creds,
            &user_ns,
            &group.heap_owner,
            Some(&group),
            &mut aborted_plan,
            |c| apply_setuid_locked(c, &user_ns, uid),
        ) {
            Ok((true, displaced)) => {
                changed = true;
                used_priv = had_cap;
                let new = creds.local_uids(&user_ns);
                if (new[1], new[3]) != (old[1], old[3]) {
                    mm_arc.lock().dumpable = false;
                }
                Ok(crate::process::CredentialMutation::Changed(displaced))
            }
            Ok((false, displaced)) => {
                used_priv = had_cap;
                Ok(crate::process::CredentialMutation::Unchanged(displaced))
            }
            Err(e) => {
                inner_err = Some(e);
                Err(crate::process::CredentialsError::PermissionDenied)
            }
        }
    });
    drop(aborted_plan);
    match res {
        Ok(displaced) => {
            drop(displaced);
            if used_priv {
                crate::process::mark_current_acct_su();
            }
            if changed {
                crate::process::bump_syscall_slow_event_seq();
            }
            Ok(0)
        }
        Err(e) => Err(inner_err.unwrap_or_else(|| creds_err_to_syscall(e))),
    }
}

/// `setgid(106)`
pub(super) fn sys_setgid(gid: u32) -> SyscallResult {
    if gid == u32::MAX {
        return Err(SyscallError::EINVAL);
    }
    if !lsm::is_permissive_noop() {
        let ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        lsm::hook_task_setuid(&ctx, u32::MAX, gid).map_err(lsm_error_to_syscall)?;
    }
    let (shared, mm_arc, user_ns, _) = current_creds_and_mm()?;
    validate_mapped_gid(&user_ns, gid)?;
    let mut inner_err = None;
    let mut changed = false;
    let mut used_priv = false;
    let res = shared.mutate(|creds| {
        let old = creds.local_gids(&user_ns);
        let had_cap = creds.has_cap(crate::process::CAP_SETGID);
        match apply_setgid_locked(creds, &user_ns, gid) {
            Ok(true) => {
                changed = true;
                used_priv = had_cap;
                let new = creds.local_gids(&user_ns);
                if (new[1], new[3]) != (old[1], old[3]) {
                    mm_arc.lock().dumpable = false;
                }
                Ok(crate::process::CredentialMutation::Changed(()))
            }
            Ok(false) => {
                used_priv = had_cap;
                Ok(crate::process::CredentialMutation::Unchanged(()))
            }
            Err(e) => {
                inner_err = Some(e);
                Err(crate::process::CredentialsError::PermissionDenied)
            }
        }
    });
    match res {
        Ok(()) => {
            if used_priv {
                crate::process::mark_current_acct_su();
            }
            if changed {
                crate::process::bump_syscall_slow_event_seq();
            }
            Ok(0)
        }
        Err(e) => Err(inner_err.unwrap_or_else(|| creds_err_to_syscall(e))),
    }
}

/// `setreuid(113)`
pub(super) fn sys_setreuid(ruid: u32, euid: u32) -> SyscallResult {
    if !lsm::is_permissive_noop() {
        let ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        lsm::hook_task_setresuid(&ctx, ruid, euid, u32::MAX).map_err(lsm_error_to_syscall)?;
    }
    let (shared, mm_arc, user_ns, group) = current_creds_and_mm()?;
    validate_mapped_uid(&user_ns, ruid)?;
    validate_mapped_uid(&user_ns, euid)?;
    let mut inner_err = None;
    let mut aborted_plan = None;
    let mut changed = false;
    let mut used_priv = false;
    let res = shared.mutate(|creds| {
        let old = creds.local_uids(&user_ns);
        let unpriv_ok = (ruid == u32::MAX || ruid == old[0] || ruid == old[1])
            && (euid == u32::MAX || euid == old[0] || euid == old[1] || euid == old[2]);
        let needs_priv = !unpriv_ok && creds.has_cap(crate::process::CAP_SETUID);
        match apply_accounted_uid(
            creds,
            &user_ns,
            &group.heap_owner,
            Some(&group),
            &mut aborted_plan,
            |c| apply_setreuid_locked(c, &user_ns, ruid, euid),
        ) {
            Ok((true, displaced)) => {
                changed = true;
                used_priv = needs_priv;
                let new = creds.local_uids(&user_ns);
                if (new[1], new[3]) != (old[1], old[3]) {
                    mm_arc.lock().dumpable = false;
                }
                Ok(crate::process::CredentialMutation::Changed(displaced))
            }
            Ok((false, displaced)) => {
                used_priv = needs_priv;
                Ok(crate::process::CredentialMutation::Unchanged(displaced))
            }
            Err(e) => {
                inner_err = Some(e);
                Err(crate::process::CredentialsError::PermissionDenied)
            }
        }
    });
    drop(aborted_plan);
    match res {
        Ok(displaced) => {
            drop(displaced);
            if used_priv {
                crate::process::mark_current_acct_su();
            }
            if changed {
                crate::process::bump_syscall_slow_event_seq();
            }
            Ok(0)
        }
        Err(e) => Err(inner_err.unwrap_or_else(|| creds_err_to_syscall(e))),
    }
}

/// `setregid(114)`
pub(super) fn sys_setregid(rgid: u32, egid: u32) -> SyscallResult {
    if !lsm::is_permissive_noop() {
        let ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        lsm::hook_task_setresgid(&ctx, rgid, egid, u32::MAX).map_err(lsm_error_to_syscall)?;
    }
    let (shared, mm_arc, user_ns, _) = current_creds_and_mm()?;
    validate_mapped_gid(&user_ns, rgid)?;
    validate_mapped_gid(&user_ns, egid)?;
    let mut inner_err = None;
    let mut changed = false;
    let mut used_priv = false;
    let res = shared.mutate(|creds| {
        let old = creds.local_gids(&user_ns);
        let unpriv_ok = (rgid == u32::MAX || rgid == old[0] || rgid == old[1])
            && (egid == u32::MAX || egid == old[0] || egid == old[1] || egid == old[2]);
        let needs_priv = !unpriv_ok && creds.has_cap(crate::process::CAP_SETGID);
        match apply_setregid_locked(creds, &user_ns, rgid, egid) {
            Ok(true) => {
                changed = true;
                used_priv = needs_priv;
                let new = creds.local_gids(&user_ns);
                if (new[1], new[3]) != (old[1], old[3]) {
                    mm_arc.lock().dumpable = false;
                }
                Ok(crate::process::CredentialMutation::Changed(()))
            }
            Ok(false) => {
                used_priv = needs_priv;
                Ok(crate::process::CredentialMutation::Unchanged(()))
            }
            Err(e) => {
                inner_err = Some(e);
                Err(crate::process::CredentialsError::PermissionDenied)
            }
        }
    });
    match res {
        Ok(()) => {
            if used_priv {
                crate::process::mark_current_acct_su();
            }
            if changed {
                crate::process::bump_syscall_slow_event_seq();
            }
            Ok(0)
        }
        Err(e) => Err(inner_err.unwrap_or_else(|| creds_err_to_syscall(e))),
    }
}

/// `setresuid(117)`
pub(super) fn sys_setresuid(ruid: u32, euid: u32, suid: u32) -> SyscallResult {
    if !lsm::is_permissive_noop() {
        let ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        lsm::hook_task_setresuid(&ctx, ruid, euid, suid).map_err(lsm_error_to_syscall)?;
    }
    if ruid == u32::MAX && euid == u32::MAX && suid == u32::MAX {
        return Ok(0);
    }
    let (shared, mm_arc, user_ns, group) = current_creds_and_mm()?;
    validate_mapped_uid(&user_ns, ruid)?;
    validate_mapped_uid(&user_ns, euid)?;
    validate_mapped_uid(&user_ns, suid)?;
    let mut inner_err = None;
    let mut aborted_plan = None;
    let mut changed = false;
    let mut used_priv = false;
    let res = shared.mutate(|creds| {
        let old = creds.local_uids(&user_ns);
        let unpriv_ok = [ruid, euid, suid]
            .iter()
            .all(|&v| v == u32::MAX || v == old[0] || v == old[1] || v == old[2]);
        let needs_priv = !unpriv_ok && creds.has_cap(crate::process::CAP_SETUID);
        match apply_accounted_uid(
            creds,
            &user_ns,
            &group.heap_owner,
            Some(&group),
            &mut aborted_plan,
            |c| apply_setresuid_locked(c, &user_ns, ruid, euid, suid),
        ) {
            Ok((true, displaced)) => {
                changed = true;
                used_priv = needs_priv;
                let new = creds.local_uids(&user_ns);
                if (new[1], new[3]) != (old[1], old[3]) {
                    mm_arc.lock().dumpable = false;
                }
                Ok(crate::process::CredentialMutation::Changed(displaced))
            }
            Ok((false, displaced)) => {
                used_priv = needs_priv;
                Ok(crate::process::CredentialMutation::Unchanged(displaced))
            }
            Err(e) => {
                inner_err = Some(e);
                Err(crate::process::CredentialsError::PermissionDenied)
            }
        }
    });
    drop(aborted_plan);
    match res {
        Ok(displaced) => {
            drop(displaced);
            if used_priv {
                crate::process::mark_current_acct_su();
            }
            if changed {
                crate::process::bump_syscall_slow_event_seq();
            }
            Ok(0)
        }
        Err(e) => Err(inner_err.unwrap_or_else(|| creds_err_to_syscall(e))),
    }
}

/// `getresuid(118)`
pub(super) fn sys_getresuid(
    ruid: *mut u32,
    euid: *mut u32,
    suid: *mut u32,
    entry_creds: Option<crate::process::CredentialIds>,
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    if ruid.is_null() || euid.is_null() || suid.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let (u_real, u_eff, u_saved) = match (entry_creds, fast_cache) {
        (Some(c), Some(cache)) => (c.uid, c.euid, cache.suid),
        _ => {
            let creds = crate::process::current_full_credentials().ok_or(SyscallError::EPERM)?;
            (creds.uid, creds.euid, creds.suid)
        }
    };
    crate::usercopy::copy_to_user_u32_triple(ruid, u_real, euid, u_eff, suid, u_saved)
        .map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

/// `setresgid(119)`
pub(super) fn sys_setresgid(rgid: u32, egid: u32, sgid: u32) -> SyscallResult {
    if !lsm::is_permissive_noop() {
        let ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        lsm::hook_task_setresgid(&ctx, rgid, egid, sgid).map_err(lsm_error_to_syscall)?;
    }
    if rgid == u32::MAX && egid == u32::MAX && sgid == u32::MAX {
        return Ok(0);
    }
    let (shared, mm_arc, user_ns, _) = current_creds_and_mm()?;
    validate_mapped_gid(&user_ns, rgid)?;
    validate_mapped_gid(&user_ns, egid)?;
    validate_mapped_gid(&user_ns, sgid)?;
    let mut inner_err = None;
    let mut changed = false;
    let mut used_priv = false;
    let res = shared.mutate(|creds| {
        let old = creds.local_gids(&user_ns);
        let unpriv_ok = [rgid, egid, sgid]
            .iter()
            .all(|&v| v == u32::MAX || v == old[0] || v == old[1] || v == old[2]);
        let needs_priv = !unpriv_ok && creds.has_cap(crate::process::CAP_SETGID);
        match apply_setresgid_locked(creds, &user_ns, rgid, egid, sgid) {
            Ok(true) => {
                changed = true;
                used_priv = needs_priv;
                let new = creds.local_gids(&user_ns);
                if (new[1], new[3]) != (old[1], old[3]) {
                    mm_arc.lock().dumpable = false;
                }
                Ok(crate::process::CredentialMutation::Changed(()))
            }
            Ok(false) => {
                used_priv = needs_priv;
                Ok(crate::process::CredentialMutation::Unchanged(()))
            }
            Err(e) => {
                inner_err = Some(e);
                Err(crate::process::CredentialsError::PermissionDenied)
            }
        }
    });
    match res {
        Ok(()) => {
            if used_priv {
                crate::process::mark_current_acct_su();
            }
            if changed {
                crate::process::bump_syscall_slow_event_seq();
            }
            Ok(0)
        }
        Err(e) => Err(inner_err.unwrap_or_else(|| creds_err_to_syscall(e))),
    }
}

/// `getresgid(120)`
pub(super) fn sys_getresgid(
    rgid: *mut u32,
    egid: *mut u32,
    sgid: *mut u32,
    entry_creds: Option<crate::process::CredentialIds>,
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    if rgid.is_null() || egid.is_null() || sgid.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let (g_real, g_eff, g_saved) = match (entry_creds, fast_cache) {
        (Some(c), Some(cache)) => (c.gid, c.egid, cache.sgid),
        _ => {
            let creds = crate::process::current_full_credentials().ok_or(SyscallError::EPERM)?;
            (creds.gid, creds.egid, creds.sgid)
        }
    };
    crate::usercopy::copy_to_user_u32_triple(rgid, g_real, egid, g_eff, sgid, g_saved)
        .map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

/// `setfsuid(122)` — Linux always returns the previous `fsuid`.
pub(super) fn sys_setfsuid(fsuid: u32) -> SyscallResult {
    if fsuid == u32::MAX {
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let prev = crate::process::with_process_ref(pid, |proc_arc| -> Result<u32, SyscallError> {
            let proc = proc_arc.lock();
            let creds = proc.try_credentials_read().ok_or(SyscallError::EPERM)?;
            let id = creds.local_uids(&proc.user_ns)[3];
            Ok(if id == u32::MAX { 65534 } else { id })
        })
        .ok_or(SyscallError::ESRCH)??;
        return Ok(prev as usize);
    }
    let lsm_allowed = if lsm::is_permissive_noop() {
        true
    } else {
        let ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        lsm::hook_task_setuid(&ctx, fsuid, u32::MAX).is_ok()
    };
    let (shared, mm_arc, user_ns, _) = current_creds_and_mm()?;
    let effective_allowed = lsm_allowed && user_ns.map_uid_from_ns(fsuid).is_some();
    let mut did_change = false;
    let mut used_priv = false;
    let prev = shared
        .mutate(|creds| {
            let had_cap = effective_allowed && creds.has_cap(crate::process::CAP_SETUID);
            let (old, changed) = apply_setfsuid_locked(creds, &user_ns, fsuid, effective_allowed);
            if changed {
                did_change = true;
                used_priv = had_cap;
                mm_arc.lock().dumpable = false;
            }
            Ok(if changed {
                crate::process::CredentialMutation::Changed(old)
            } else {
                crate::process::CredentialMutation::Unchanged(old)
            })
        })
        .map_err(creds_err_to_syscall)?;
    if used_priv {
        crate::process::mark_current_acct_su();
    }
    if did_change {
        crate::process::bump_syscall_slow_event_seq();
    }
    Ok(prev as usize)
}

/// `setfsgid(123)` — Linux always returns the previous `fsgid`.
pub(super) fn sys_setfsgid(fsgid: u32) -> SyscallResult {
    if fsgid == u32::MAX {
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let prev = crate::process::with_process_ref(pid, |proc_arc| -> Result<u32, SyscallError> {
            let proc = proc_arc.lock();
            let creds = proc.try_credentials_read().ok_or(SyscallError::EPERM)?;
            let id = creds.local_gids(&proc.user_ns)[3];
            Ok(if id == u32::MAX { 65534 } else { id })
        })
        .ok_or(SyscallError::ESRCH)??;
        return Ok(prev as usize);
    }
    let lsm_allowed = if lsm::is_permissive_noop() {
        true
    } else {
        let ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        lsm::hook_task_setuid(&ctx, u32::MAX, fsgid).is_ok()
    };
    let (shared, mm_arc, user_ns, _) = current_creds_and_mm()?;
    let effective_allowed = lsm_allowed && user_ns.map_gid_from_ns(fsgid).is_some();
    let mut did_change = false;
    let mut used_priv = false;
    let prev = shared
        .mutate(|creds| {
            let had_cap = effective_allowed && creds.has_cap(crate::process::CAP_SETGID);
            let (old, changed) = apply_setfsgid_locked(creds, &user_ns, fsgid, effective_allowed);
            if changed {
                did_change = true;
                used_priv = had_cap;
                mm_arc.lock().dumpable = false;
            }
            Ok(if changed {
                crate::process::CredentialMutation::Changed(old)
            } else {
                crate::process::CredentialMutation::Unchanged(old)
            })
        })
        .map_err(creds_err_to_syscall)?;
    if used_priv {
        crate::process::mark_current_acct_su();
    }
    if did_change {
        crate::process::bump_syscall_slow_event_seq();
    }
    Ok(prev as usize)
}

/// `getgroups(115)`
pub(super) fn sys_getgroups(
    size: i32,
    list: *mut u32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    const INLINE_GROUPS: usize = 64;
    if size < 0 {
        return Err(SyscallError::EINVAL);
    }
    let mut inline_gids = [0u32; INLINE_GROUPS];

    let mut read_count_or_inline = |proc_arc: &ProcessArc| -> Result<usize, SyscallError> {
        let proc = proc_arc.lock();
        let creds = proc.try_credentials_read().ok_or(SyscallError::EPERM)?;
        let count = creds
            .supplementary_groups
            .len()
            .min(crate::process::NGROUPS_MAX);
        if size != 0 && (size as usize) >= count && count > 0 && count <= INLINE_GROUPS {
            for (out, &gid) in inline_gids[..count]
                .iter_mut()
                .zip(&creds.supplementary_groups[..count])
            {
                *out = creds.visible_group(&proc.user_ns, gid);
            }
        }
        Ok(count)
    };
    let count = if let Some(proc_arc) = entry_proc {
        read_count_or_inline(proc_arc)?
    } else {
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        crate::process::with_process_ref(pid, read_count_or_inline).ok_or(SyscallError::ESRCH)??
    };
    if size == 0 {
        return Ok(count);
    }
    if (size as usize) < count {
        return Err(SyscallError::EINVAL);
    }
    if count > INLINE_GROUPS {
        let mut needed = count;
        let mut staged = mm::AdmittedVec::new(mm::HeapClass::BlockingIo);
        let actual = loop {
            staged.clear();
            if staged.capacity() < needed {
                staged
                    .try_reserve_exact(needed - staged.len())
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
            enum FillOutcome {
                Done(usize),
                Grow(usize),
            }
            let mut fill_heap = |proc_arc: &ProcessArc| -> Result<FillOutcome, SyscallError> {
                let proc = proc_arc.lock();
                let creds = proc.try_credentials_read().ok_or(SyscallError::EPERM)?;
                let cur = creds
                    .supplementary_groups
                    .len()
                    .min(crate::process::NGROUPS_MAX);
                if (size as usize) < cur {
                    return Err(SyscallError::EINVAL);
                }
                if cur > staged.capacity() {
                    return Ok(FillOutcome::Grow(cur));
                }
                for &gid in &creds.supplementary_groups[..cur] {
                    staged
                        .push_reserved(creds.visible_group(&proc.user_ns, gid))
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
                Ok(FillOutcome::Done(cur))
            };
            let outcome = if let Some(proc_arc) = entry_proc {
                fill_heap(proc_arc)?
            } else {
                let pid = current_pid().ok_or(SyscallError::ESRCH)?;
                crate::process::with_process_ref(pid, fill_heap).ok_or(SyscallError::ESRCH)??
            };
            match outcome {
                FillOutcome::Done(n) => break n,
                FillOutcome::Grow(new_len) => needed = new_len,
            }
        };
        if actual > 0 {
            if list.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let slice = staged.as_slice();
            // lint-repr-c-copy: allow (u32 array, zero padding)
            let raw =
                unsafe { core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), actual * 4) };
            copy_to_user(list as *mut u8, raw)?;
        }
        return Ok(actual);
    }
    if count > 0 {
        if list.is_null() {
            return Err(SyscallError::EFAULT);
        }
        // lint-repr-c-copy: allow (u32 array, zero padding)
        let raw =
            unsafe { core::slice::from_raw_parts(inline_gids.as_ptr().cast::<u8>(), count * 4) };
        copy_to_user(list as *mut u8, raw)?;
    }
    Ok(count)
}

/// `setgroups(116)`
pub(super) fn sys_setgroups(size: usize, list: *const u32) -> SyscallResult {
    const INLINE_GROUPS: usize = 64;
    if size > crate::process::NGROUPS_MAX {
        return Err(SyscallError::EINVAL);
    }
    let mut inline_gids = [0u32; INLINE_GROUPS];
    let heap_gids: Option<mm::AdmittedVec<u32>>;
    let gids_slice: &[u32] = if size == 0 {
        &[]
    } else {
        if list.is_null() {
            return Err(SyscallError::EFAULT);
        }
        let byte_len = size.checked_mul(4).ok_or(SyscallError::EINVAL)?;
        if size <= INLINE_GROUPS {
            // lint-repr-c-copy: allow (u32 array, zero padding)
            let raw = unsafe {
                core::slice::from_raw_parts_mut(inline_gids.as_mut_ptr().cast::<u8>(), byte_len)
            };
            copy_from_user(raw, list as *const u8)?;
            &inline_gids[..size]
        } else {
            let mut staged = mm::AdmittedVec::new(mm::HeapClass::BlockingIo);
            staged
                .try_reserve_exact(size)
                .map_err(|_| SyscallError::ENOMEM)?;
            for _ in 0..size {
                staged.push_reserved(0).map_err(|_| SyscallError::ENOMEM)?;
            }
            // lint-repr-c-copy: allow (u32 array, zero padding)
            let raw = unsafe {
                core::slice::from_raw_parts_mut(
                    staged.as_mut_slice().as_mut_ptr().cast::<u8>(),
                    byte_len,
                )
            };
            copy_from_user(raw, list as *const u8)?;
            heap_gids = Some(staged);
            heap_gids.as_ref().unwrap().as_slice()
        }
    };
    if !lsm::is_permissive_noop() {
        let ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        lsm::hook_task_setgroups(&ctx, gids_slice).map_err(lsm_error_to_syscall)?;
    }
    // Fast no-op path when setting empty groups on a privileged caller whose
    // supplementary group list is already empty (avoids global fast-cache flush).
    if size == 0 {
        if let Some(pid) = current_pid() {
            if let Some(fast) = crate::process::with_process_ref(pid, |proc_arc| {
                let proc = proc_arc.lock();
                if let Some(c) = proc.try_credentials_read() {
                    let has_cap_setgid = (c.cap_effective & (1u64 << 6)) != 0;
                    if proc.user_ns.is_setgroups_allowed()
                        && has_cap_setgid
                        && c.supplementary_groups.is_empty()
                    {
                        proc.thread_group.mark_acct_su();
                        return Some(Ok(0));
                    }
                }
                None
            }) {
                if let Some(res) = fast {
                    return res;
                }
            }
        }
    }
    crate::process::set_current_supplementary_groups(gids_slice).map_err(creds_err_to_syscall)?;
    crate::process::mark_current_acct_su();
    crate::process::bump_syscall_slow_event_seq();
    Ok(0)
}

/// Validate Linux `cap_user_header_t.version` and return the number of
/// `cap_user_data_t` entries (`1` for V1, `2` for V2/V3).
#[inline]
pub(super) const fn cap_version_entries(version: u32) -> Option<usize> {
    match version {
        LINUX_CAPABILITY_VERSION_1 => Some(1),
        LINUX_CAPABILITY_VERSION_2 | LINUX_CAPABILITY_VERSION_3 => Some(2),
        _ => None,
    }
}

/// Lock-free `capget(125)` fast path for clean cached self queries (`pid == 0`).
/// Returns `None` ONLY before any user write when `pid_arg != 0` requires the
/// namespace-aware slow path.
#[inline]
pub(super) fn sys_capget_fast(
    hdrp: *mut u8,
    datap: *mut u8,
    cap_effective: u64,
    cap_permitted: u64,
    cap_inheritable: u64,
) -> Option<SyscallResult> {
    if hdrp.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let mut hdr_buf = [0u8; CAP_HEADER_SIZE];
    if let Err(e) = copy_from_user(&mut hdr_buf, hdrp as *const u8) {
        return Some(Err(e));
    }
    let version = u32::from_ne_bytes([hdr_buf[0], hdr_buf[1], hdr_buf[2], hdr_buf[3]]);
    let pid_arg = i32::from_ne_bytes([hdr_buf[4], hdr_buf[5], hdr_buf[6], hdr_buf[7]]);
    let Some(entries) = cap_version_entries(version) else {
        if let Err(e) = copy_to_user(hdrp, &LINUX_CAPABILITY_VERSION_3.to_ne_bytes()) {
            return Some(Err(e));
        }
        return Some(if datap.is_null() {
            Ok(0)
        } else {
            Err(SyscallError::EINVAL)
        });
    };
    if pid_arg < 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if datap.is_null() {
        return Some(Ok(0));
    }
    if pid_arg != 0 {
        return None;
    }
    let mut out = [0u8; CAP_DATA_SIZE * 2];
    let eff = cap_effective & crate::process::CAP_VALID_MASK;
    let perm = cap_permitted & crate::process::CAP_VALID_MASK;
    let inh = cap_inheritable & crate::process::CAP_VALID_MASK;
    out[0..4].copy_from_slice(&(eff as u32).to_ne_bytes());
    out[4..8].copy_from_slice(&(perm as u32).to_ne_bytes());
    out[8..12].copy_from_slice(&(inh as u32).to_ne_bytes());
    if entries == 2 {
        out[12..16].copy_from_slice(&((eff >> 32) as u32).to_ne_bytes());
        out[16..20].copy_from_slice(&((perm >> 32) as u32).to_ne_bytes());
        out[20..24].copy_from_slice(&((inh >> 32) as u32).to_ne_bytes());
    }
    Some(copy_to_user(datap, &out[..entries * CAP_DATA_SIZE]).map(|()| 0))
}

/// `capget(125)`
pub(super) fn sys_capget(
    hdrp: *mut u8,
    datap: *mut u8,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    if hdrp.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut hdr_buf = [0u8; CAP_HEADER_SIZE];
    copy_from_user(&mut hdr_buf, hdrp as *const u8)?;
    let version = u32::from_ne_bytes([hdr_buf[0], hdr_buf[1], hdr_buf[2], hdr_buf[3]]);
    let pid_arg = i32::from_ne_bytes([hdr_buf[4], hdr_buf[5], hdr_buf[6], hdr_buf[7]]);

    let Some(entries) = cap_version_entries(version) else {
        // Linux version probe: write preferred V3 back into header.
        copy_to_user(hdrp, &LINUX_CAPABILITY_VERSION_3.to_ne_bytes())?;
        return if datap.is_null() {
            Ok(0)
        } else {
            Err(SyscallError::EINVAL)
        };
    };

    if pid_arg < 0 {
        return Err(SyscallError::EINVAL);
    }
    if datap.is_null() {
        return Ok(0);
    }

    let read_caps_from_proc =
        |proc_arc: &ProcessArc| -> Result<crate::process::FullCredentialsSnapshot, SyscallError> {
            let tp = proc_arc.lock();
            let guard = tp.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
            Ok(crate::process::FullCredentialsSnapshot::from_creds(&guard))
        };
    let target_creds = if pid_arg == 0 {
        if let Some(proc_arc) = entry_proc {
            read_caps_from_proc(proc_arc)?
        } else {
            let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
            crate::process::with_process_ref(caller_pid, read_caps_from_proc)
                .ok_or(SyscallError::ESRCH)??
        }
    } else {
        let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let caller = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;
        let target_global = {
            let p = caller.lock();
            match crate::pid_namespace::owning_namespace(&p.pid_ns_chain) {
                Some(ns) if !ns.is_root() => {
                    if crate::pid_namespace::pid_in_owning_namespace(&p.pid_ns_chain)
                        == Some(pid_arg as usize)
                    {
                        caller_pid
                    } else {
                        crate::pid_namespace::resolve_pid_in_namespace(&ns, pid_arg as usize)
                            .ok_or(SyscallError::ESRCH)?
                    }
                }
                _ => {
                    if p.pid == pid_arg as usize {
                        caller_pid
                    } else {
                        pid_arg as usize
                    }
                }
            }
        };
        let target_proc = get_process(target_global).ok_or(SyscallError::ESRCH)?;
        let tp = target_proc.lock();
        let guard = tp.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
        crate::process::FullCredentialsSnapshot::from_creds(&guard)
    };

    let mut out = [0u8; CAP_DATA_SIZE * 2];
    let eff = target_creds.cap_effective & crate::process::CAP_VALID_MASK;
    let perm = target_creds.cap_permitted & crate::process::CAP_VALID_MASK;
    let inh = target_creds.cap_inheritable & crate::process::CAP_VALID_MASK;
    out[0..4].copy_from_slice(&(eff as u32).to_ne_bytes());
    out[4..8].copy_from_slice(&(perm as u32).to_ne_bytes());
    out[8..12].copy_from_slice(&(inh as u32).to_ne_bytes());
    if entries == 2 {
        out[12..16].copy_from_slice(&((eff >> 32) as u32).to_ne_bytes());
        out[16..20].copy_from_slice(&((perm >> 32) as u32).to_ne_bytes());
        out[20..24].copy_from_slice(&((inh >> 32) as u32).to_ne_bytes());
    }
    copy_to_user(datap, &out[..entries * CAP_DATA_SIZE])?;
    Ok(0)
}

/// `capset(126)`
pub(super) fn sys_capset(hdrp: *const u8, datap: *const u8) -> SyscallResult {
    if hdrp.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut hdr_buf = [0u8; CAP_HEADER_SIZE];
    copy_from_user(&mut hdr_buf, hdrp)?;
    let version = u32::from_ne_bytes([hdr_buf[0], hdr_buf[1], hdr_buf[2], hdr_buf[3]]);
    let pid_arg = i32::from_ne_bytes([hdr_buf[4], hdr_buf[5], hdr_buf[6], hdr_buf[7]]);

    let Some(entries) = cap_version_entries(version) else {
        let _ = copy_to_user(hdrp as *mut u8, &LINUX_CAPABILITY_VERSION_3.to_ne_bytes());
        return Err(SyscallError::EINVAL);
    };
    if datap.is_null() {
        return Err(SyscallError::EFAULT);
    }

    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    if pid_arg != 0 {
        let caller = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;
        let caller_view_pid = {
            let p = caller.lock();
            p.pid_ns_chain.last().map(|m| m.pid).unwrap_or(caller_pid)
        };
        if pid_arg < 0 || (pid_arg as usize) != caller_view_pid {
            return Err(SyscallError::EPERM);
        }
    }

    let mut data_buf = [0u8; CAP_DATA_SIZE * 2];
    copy_from_user(&mut data_buf[..entries * CAP_DATA_SIZE], datap)?;
    let eff_lo = u32::from_ne_bytes([data_buf[0], data_buf[1], data_buf[2], data_buf[3]]) as u64;
    let perm_lo = u32::from_ne_bytes([data_buf[4], data_buf[5], data_buf[6], data_buf[7]]) as u64;
    let inh_lo = u32::from_ne_bytes([data_buf[8], data_buf[9], data_buf[10], data_buf[11]]) as u64;
    let (eff_hi, perm_hi, inh_hi) = if entries == 2 {
        (
            u32::from_ne_bytes([data_buf[12], data_buf[13], data_buf[14], data_buf[15]]) as u64,
            u32::from_ne_bytes([data_buf[16], data_buf[17], data_buf[18], data_buf[19]]) as u64,
            u32::from_ne_bytes([data_buf[20], data_buf[21], data_buf[22], data_buf[23]]) as u64,
        )
    } else {
        (0, 0, 0)
    };
    let new_eff = eff_lo | (eff_hi << 32);
    let new_perm = perm_lo | (perm_hi << 32);
    let new_inh = inh_lo | (inh_hi << 32);

    if !lsm::is_permissive_noop() {
        let ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        lsm::hook_task_capset(&ctx, new_eff, new_perm, new_inh).map_err(lsm_error_to_syscall)?;
    }

    let shared = crate::process::current_shared_credentials().ok_or(SyscallError::ESRCH)?;
    let mut inner_err = None;
    let mut changed = false;
    let res = shared.mutate(
        |creds| match apply_capset_locked(creds, new_eff, new_perm, new_inh) {
            Ok(true) => {
                changed = true;
                Ok(crate::process::CredentialMutation::Changed(()))
            }
            Ok(false) => Ok(crate::process::CredentialMutation::Unchanged(())),
            Err(e) => {
                inner_err = Some(e);
                Err(crate::process::CredentialsError::PermissionDenied)
            }
        },
    );
    match res {
        Ok(()) => {
            if changed {
                crate::process::bump_syscall_slow_event_seq();
            }
            Ok(0)
        }
        Err(e) => Err(inner_err.unwrap_or_else(|| creds_err_to_syscall(e))),
    }
}

/// `waitid(2)` idtype: wait for any child.
pub(super) const P_ALL: i32 = 0;
/// `waitid(2)` idtype: wait for one child by PID.
pub(super) const P_PID: i32 = 1;
/// `waitid(2)` idtype: wait for any child in a process group.
pub(super) const P_PGID: i32 = 2;
/// `waitid(2)` idtype: wait for one child referenced by a pidfd (`pidfd_open` / `CLONE_PIDFD`).
pub(super) const P_PIDFD: i32 = 3;

/// `waitid(2)` option: report children that have exited.
pub(super) const WEXITED: i32 = 0x4;
/// `waitid(2)` option: report without reaping — the child stays reapable.
pub(super) const WNOWAIT: i32 = 0x0100_0000;

/// `si_code` for a child that exited normally.
pub(super) const CLD_EXITED: i32 = crate::signal::CLD_EXITED;
/// `si_code` for a child killed by a signal (`CLD_KILLED`).
pub(super) const CLD_KILLED: i32 = crate::signal::CLD_KILLED;
/// `si_code` for a child killed by a signal with a core dump (`CLD_DUMPED`).
pub(super) const CLD_DUMPED: i32 = crate::signal::CLD_DUMPED;
/// `si_code` for a traced child that hit a ptrace trap/event (`CLD_TRAPPED`).
pub(super) const CLD_TRAPPED: i32 = crate::signal::CLD_TRAPPED;
/// `si_code` for a child that stopped (N2.5 `WUNTRACED`/`WSTOPPED`).
pub(super) const CLD_STOPPED: i32 = crate::signal::CLD_STOPPED;
/// `si_code` for a stopped child that resumed via `SIGCONT` (N2.5 `WCONTINUED`).
pub(super) const CLD_CONTINUED: i32 = crate::signal::CLD_CONTINUED;

// ============================================================================
// Process Group & Session Syscalls (`setpgid`, `getpgid`, `getpgrp`,
// `setsid`, `getsid`)
// ============================================================================

/// Snapshot `(pgid, sid)` of `pid` (0 = caller) translated into the caller's
/// PID namespace using the thread group's preserved `JobPidSnapshot` paths
/// (matching Linux `pid_vnr(task_pgrp/session)` and `/proc/<pid>/status`
/// `NSpgid`/`NSsid` even after leader reap and PID reuse).
fn lookup_job_ids_for_caller(pid: i32) -> Result<(ProcessId, ProcessId), SyscallError> {
    let caller = current_pid().ok_or(SyscallError::ESRCH)?;
    let (caller_job, owning_ns) = crate::process::with_process_ref(caller, |arc| {
        let p = arc.lock();
        let job = (pid == 0).then(|| p.thread_group.job_pid_snapshot());
        (job, crate::pid_namespace::owning_namespace(&p.pid_ns_chain))
    })
    .ok_or(SyscallError::ESRCH)?;
    let target_job = if let Some(job) = caller_job {
        job
    } else {
        let target_global = match &owning_ns {
            Some(ns) => crate::pid_namespace::resolve_pid_in_namespace(ns, pid as ProcessId)
                .ok_or(SyscallError::ESRCH)?,
            None => pid as ProcessId,
        };
        crate::process::with_process_ref(target_global, |target| {
            let t = target.lock();
            if matches!(t.state, ProcessState::Zombie | ProcessState::Terminated) {
                return Err(SyscallError::ESRCH);
            }
            // Re-verify under the target PCB lock that `target_global` still
            // maps to the queried PID in `owning_ns` so a concurrent reap and
            // global PID reuse between namespace lookup and lock acquisition
            // fails closed with `ESRCH` rather than reading a recycled task.
            if let Some(ns) = owning_ns.as_ref().filter(|ns| !ns.is_root()) {
                if !t
                    .pid_ns_chain
                    .iter()
                    .any(|m| Arc::ptr_eq(&m.ns, ns) && m.pid == pid as ProcessId)
                {
                    return Err(SyscallError::ESRCH);
                }
            } else if t.pid != pid as ProcessId {
                return Err(SyscallError::ESRCH);
            }
            Ok(t.thread_group.job_pid_snapshot())
        })
        .ok_or(SyscallError::ESRCH)??
    };
    Ok(target_job.ids_in(owning_ns.as_ref()))
}

/// sys_getpgrp - get process group ID of calling process (syscall 111, N2.5).
pub(super) fn sys_getpgrp(
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    sys_getpgid(0, fast_cache)
}

/// sys_getpgid - get process group ID of `pid` (0 = caller) (syscall 121, N2.5).
pub(super) fn sys_getpgid(
    pid: i32,
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    if pid < 0 {
        return Err(SyscallError::ESRCH);
    }
    if pid == 0 {
        if let Some(cache) = fast_cache {
            if cache.ns_pgid != u32::MAX {
                return Ok(cache.ns_pgid as usize);
            }
        }
    }
    lookup_job_ids_for_caller(pid).map(|(pgid, _)| pgid)
}

/// sys_getsid - get session ID of `pid` (0 = caller) (syscall 124, N2.5).
pub(super) fn sys_getsid(
    pid: i32,
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    if pid < 0 {
        return Err(SyscallError::ESRCH);
    }
    if pid == 0 {
        if let Some(cache) = fast_cache {
            if cache.ns_sid != u32::MAX {
                return Ok(cache.ns_sid as usize);
            }
        }
    }
    lookup_job_ids_for_caller(pid).map(|(_, sid)| sid)
}

/// A worker's job uses its thread-group leader's PID path, including a
/// detached zombie's exit identity. A reused numeric TGID is not that leader.
/// The caller holds PROCESS_TABLE and no PCB lock.
fn with_job_leader<T>(
    slot: Option<&ProcessArc>,
    tgid: ProcessId,
    group: &Arc<crate::process::ThreadGroup>,
    read: impl FnOnce(&crate::process::Process) -> T,
) -> Option<T> {
    let leader = slot?.lock();
    (leader.pid == tgid && leader.tgid == tgid && Arc::ptr_eq(&leader.thread_group, group))
        .then(|| read(&leader))
}

/// sys_setsid - create a new session and process group (syscall 112, N2.5).
///
/// Fails with `EPERM` if any live process already belongs to a process group
/// whose PGID equals the caller's TGID (including the caller itself).
pub(super) fn sys_setsid() -> SyscallResult {
    let caller = current_pid().ok_or(SyscallError::ESRCH)?;
    let (caller_tgid, owning_ns, group) = crate::process::with_process_ref(caller, |arc| {
        let p = arc.lock();
        // Fast reject: if the caller itself is already a process group leader,
        // `setsid()` always returns `EPERM` without scanning `PROCESS_TABLE`.
        if p.thread_group.pgid() == p.tgid {
            return Err(SyscallError::EPERM);
        }
        Ok((
            p.tgid,
            crate::pid_namespace::owning_namespace(&p.pid_ns_chain),
            Arc::clone(&p.thread_group),
        ))
    })
    .ok_or(SyscallError::ESRCH)??;

    let result_sid = {
        let table = crate::process::PROCESS_TABLE.lock();
        for slot in table.iter() {
            let Some(arc) = slot else { continue };
            let p = arc.lock();
            if matches!(p.state, ProcessState::Zombie | ProcessState::Terminated) {
                continue;
            }
            if p.thread_group.pgid() == caller_tgid {
                return Err(SyscallError::EPERM);
            }
        }
        let Some(caller_arc) = table.get(caller).and_then(Option::as_ref) else {
            return Err(SyscallError::ESRCH);
        };
        let leader_identity = with_job_leader(
            table.get(caller_tgid).and_then(Option::as_ref),
            caller_tgid,
            &group,
            crate::process::Process::try_capture_pid_ns_identity,
        )
        .transpose()?
        .unwrap_or_default();
        let result_sid = match &owning_ns {
            Some(ns) if !ns.is_root() => leader_identity.pid_in(ns.id().raw()).unwrap_or(0),
            _ => caller_tgid,
        };
        let caller_proc = caller_arc.lock();
        let tg = &caller_proc.thread_group;
        if caller_proc.tgid != caller_tgid || !Arc::ptr_eq(tg, &group) {
            return Err(SyscallError::ESRCH);
        }
        tg.set_job_with_pgid_identity(
            crate::process::JobGroup::new_session(caller_tgid),
            leader_identity,
        );
        tg.set_has_ctty(false);
        crate::process::bump_syscall_slow_event_seq();
        result_sid
    };

    Ok(result_sid)
}

/// Pure POSIX `setpgid(2)` rule check (factored for hosted unit tests).
#[allow(clippy::too_many_arguments)]
pub(super) fn validate_setpgid_rules(
    caller_tgid: ProcessId,
    caller_sid: ProcessId,
    target_tgid: ProcessId,
    target_ppid: ProcessId,
    target_sid: ProcessId,
    target_has_execed: bool,
    new_pgid: ProcessId,
    new_pgid_exists_in_session: bool,
) -> Result<(), SyscallError> {
    let is_self = target_tgid == caller_tgid;
    let is_child = target_ppid == caller_tgid;
    if !is_self && !is_child {
        return Err(SyscallError::ESRCH);
    }
    if is_child && target_has_execed {
        return Err(SyscallError::EACCES);
    }
    if target_sid != caller_sid {
        return Err(SyscallError::EPERM);
    }
    // A session leader cannot change its own process group.
    if target_tgid == target_sid {
        return Err(SyscallError::EPERM);
    }
    if new_pgid != target_tgid && !new_pgid_exists_in_session {
        return Err(SyscallError::EPERM);
    }
    Ok(())
}

/// sys_setpgid - set process group ID of self or an un-exec'd child (syscall 109, N2.5).
pub(super) fn sys_setpgid(pid: i32, pgid: i32) -> SyscallResult {
    if pid < 0 || pgid < 0 {
        return Err(SyscallError::EINVAL);
    }
    setpgid_for_caller(current_pid().ok_or(SyscallError::ESRCH)?, pid, pgid)
}

fn setpgid_for_caller(caller: ProcessId, pid: i32, pgid: i32) -> SyscallResult {
    // Group creation and joins must agree on a single generation, even
    // for setpgid(0, 0) if members of the old group outlive the leader.
    let (caller_tgid, caller_job, owning_ns) = {
        let arc = get_process(caller).ok_or(SyscallError::ESRCH)?;
        let p = arc.lock();
        (
            p.tgid,
            p.thread_group.job(),
            crate::pid_namespace::owning_namespace(&p.pid_ns_chain),
        )
    };
    let caller_sid = caller_job.sid;

    let target_global = if pid == 0 {
        // The leader can already be a zombie while this thread is live.
        // Resolve self through its own PCB, retaining the shared TGID.
        caller
    } else {
        match &owning_ns {
            Some(ns) => crate::pid_namespace::resolve_pid_in_namespace(ns, pid as ProcessId)
                .ok_or(SyscallError::ESRCH)?,
            None => pid as ProcessId,
        }
    };

    let table = crate::process::PROCESS_TABLE.lock();
    let target_arc = table
        .get(target_global)
        .and_then(Option::as_ref)
        .ok_or(SyscallError::ESRCH)?;
    let (
        target_pid,
        target_tgid,
        target_ppid,
        target_sid,
        target_execed,
        target_group,
        target_self_local,
    ) = {
        let t = target_arc.lock();
        if matches!(t.state, ProcessState::Zombie | ProcessState::Terminated) {
            return Err(SyscallError::ESRCH);
        }
        let self_local = owning_ns
            .as_ref()
            .filter(|ns| !ns.is_root())
            .and_then(|ns| t.wait_pid_in_namespace(ns));
        (
            t.pid,
            t.tgid,
            t.ppid,
            t.thread_group.sid(),
            t.thread_group.has_execed(),
            Arc::clone(&t.thread_group),
            self_local,
        )
    };
    let target_local_tgid = owning_ns
        .as_ref()
        .filter(|ns| !ns.is_root())
        .and_then(|ns| {
            if target_pid == target_tgid {
                target_self_local
            } else {
                with_job_leader(
                    table.get(target_tgid).and_then(Option::as_ref),
                    target_tgid,
                    &target_group,
                    |leader| leader.wait_pid_in_namespace(ns),
                )
                .flatten()
            }
        });

    let (current, current_identity) = target_group.job_and_pgid_ns_identity();
    let mut existing = None;
    let mut cross_session_collision = false;
    let new_pgid = match &owning_ns {
        Some(ns) if !ns.is_root() => {
            let local_pgid = if pgid == 0 {
                target_local_tgid
            } else {
                Some(pgid as ProcessId)
            };
            if let Some(local_pgid) = local_pgid {
                // Check surviving process groups via their preserved
                // `PgidNsIdentity` BEFORE live PID lookup / self-group creation
                // for BOTH explicit `pgid > 0` and implicit `pgid == 0` so a
                // reused local PID held by an unrelated non-leader after leader
                // reap can neither shadow nor collide with a surviving group.
                // Defer cross-session EPERM until after `validate_setpgid_rules`
                // so POSIX ESRCH / EACCES precedence is strictly preserved.
                if current_identity.pid_in(ns.id().raw()) == Some(local_pgid) {
                    if !current.same_session(caller_job) {
                        cross_session_collision = true;
                    } else {
                        existing = Some((current, current_identity.clone()));
                    }
                    current.pgid
                } else {
                    let mut found_pgid = None;
                    for arc in table.iter().flatten() {
                        let p = arc.lock();
                        if matches!(p.state, ProcessState::Zombie | ProcessState::Terminated) {
                            continue;
                        }
                        let (job, id) = p.thread_group.job_and_pgid_ns_identity();
                        if id.pid_in(ns.id().raw()) == Some(local_pgid) {
                            if !job.same_session(caller_job) {
                                cross_session_collision = true;
                            } else {
                                existing = Some((job, id));
                            }
                            found_pgid = Some(job.pgid);
                            break;
                        }
                    }
                    if let Some(pg) = found_pgid {
                        pg
                    } else if pgid == 0 {
                        target_tgid
                    } else {
                        crate::pid_namespace::resolve_pid_in_namespace(ns, local_pgid)
                            .ok_or(SyscallError::EPERM)?
                    }
                }
            } else if pgid == 0 {
                target_tgid
            } else {
                return Err(SyscallError::EPERM);
            }
        }
        _ => {
            if pgid == 0 {
                target_tgid
            } else {
                pgid as ProcessId
            }
        }
    };

    if existing.is_none() && !cross_session_collision {
        if current.pgid == new_pgid {
            existing = Some((current, current_identity));
        } else {
            existing = crate::process::find_job_in_session_locked(&table, new_pgid, caller_job)?;
        }
    }

    validate_setpgid_rules(
        caller_tgid,
        caller_sid,
        target_tgid,
        target_ppid,
        target_sid,
        target_execed,
        new_pgid,
        existing.is_some(),
    )?;

    // Preserve ESRCH / EACCES precedence above. Equal numbers alone
    // cannot authorize a join after the session leader's PID is reused, nor
    // may a target collide with a surviving group in another session.
    if !current.same_session(caller_job) || cross_session_collision {
        return Err(SyscallError::EPERM);
    }
    let (next_job, next_identity) = match existing {
        Some(found) => found,
        None => {
            // When a non-leader thread invokes `setpgid(0, 0)`, the new process
            // group's ID is `target_tgid` (the thread-group leader), so capture
            // the leader's namespace identity only now that all validation
            // succeeded and a new group actually requires it.
            let target_identity = with_job_leader(
                table.get(target_tgid).and_then(Option::as_ref),
                target_tgid,
                &target_group,
                crate::process::Process::try_capture_pid_ns_identity,
            )
            .transpose()?
            .unwrap_or_default();
            (current.new_group(new_pgid), target_identity)
        }
    };
    target_group.set_job_with_pgid_identity(next_job, next_identity);
    Ok(0)
}

/// Byte offsets into the x86_64 `siginfo_t` fields `waitid` fills.
/// Layout: si_signo(0) si_errno(4) si_code(8) __pad(12) then the _sigchld
/// union at 16: si_pid(16) si_uid(20) si_status(24).
pub(super) const SI_OFF_SIGNO: usize = 0;
pub(super) const SI_OFF_ERRNO: usize = 4;
pub(super) const SI_OFF_CODE: usize = 8;
pub(super) const SI_OFF_PID: usize = 16;
pub(super) const SI_OFF_UID: usize = 20;
pub(super) const SI_OFF_STATUS: usize = 24;
/// Size of `siginfo_t` on x86_64. The whole struct is written so no stale user
/// bytes remain visible in the padding or the unused union tail.
pub(super) const SIGINFO_SIZE: usize = 128;

/// waitid(2) - wait for a child process to change state
///
/// Shares the blocking reap loop with [`sys_wait4`] via [`wait_reap_core`], so
/// the lost-wakeup and `Blocked`-restore invariants have a single home. The
/// differences from `wait4` are the reporting format and `WNOWAIT`:
/// - the result is a `siginfo_t` at `infop` rather than a packed wstatus, and
///   the return value is 0 on success (the PID travels in `si_pid`);
/// - `WNOWAIT` reports the child but leaves it reapable for a later wait;
/// - `WEXITED` is required. `WSTOPPED`/`WCONTINUED` are rejected with EINVAL
///   rather than silently ignored as `wait4` does: this kernel records no
///   parent-visible stop/continue event, so accepting them would promise
///   notifications that can never arrive and hang the caller. `wait4` keeps
///   ignoring them only for backward compatibility.
/// - `P_PGID` is refused (EINVAL, fail-closed) on the same grounds `wait4`
///   refuses its process-group selectors: no process-group wait tracking.
///
/// A zeroed `siginfo_t` plus a 0 return is the `WNOHANG`-nothing-ready answer,
/// matching Linux: callers distinguish it by `si_pid == 0`.
/// Pure `waitid(2)` argument contract: the whole fail-closed decision with no
/// process state touched, so the hosted oracle can execute the production path
/// rather than a copy of it.
pub(super) fn waitid_validate_args(
    idtype: i32,
    id: i32,
    options: i32,
) -> Result<(WaitTarget, WaitOptions), SyscallError> {
    const KNOWN: i32 = WNOHANG | WUNTRACED | WEXITED | WCONTINUED | WNOWAIT | __WALL;
    if options & !KNOWN != 0 {
        return Err(SyscallError::EINVAL);
    }
    // POSIX/Linux: at least one of WEXITED, WSTOPPED(==WUNTRACED), WCONTINUED
    // must be specified in `options`.
    if options & (WEXITED | WUNTRACED | WCONTINUED) == 0 {
        return Err(SyscallError::EINVAL);
    }

    let target = match idtype {
        P_ALL => WaitTarget::Any,
        P_PID => {
            if id <= 0 {
                return Err(SyscallError::EINVAL);
            }
            WaitTarget::Pid(id as ProcessId)
        }
        P_PGID => {
            if id < 0 {
                return Err(SyscallError::EINVAL);
            }
            // id == 0 means caller's own PGID (resolved by sys_waitid before scan).
            WaitTarget::LocalPgid(id as ProcessId)
        }
        P_PIDFD => {
            if id < 0 {
                return Err(SyscallError::EBADF);
            }
            // Raw fd placeholder until `sys_waitid` resolves `(target_tgid, target_generation)`.
            WaitTarget::PidFd {
                global_tgid: id as ProcessId,
                generation: 0,
            }
        }
        _ => return Err(SyscallError::EINVAL),
    };

    let clone_filter = if options & __WALL != 0 {
        WaitCloneFilter::All
    } else {
        WaitCloneFilter::NonCloneOnly
    };
    let opts = WaitOptions {
        nohang: options & WNOHANG != 0,
        nowait: options & WNOWAIT != 0,
        exited: options & WEXITED != 0,
        stopped: options & WUNTRACED != 0,
        continued: options & WCONTINUED != 0,
        clone_filter,
        no_thread: false,
        need_rusage: false,
    };
    Ok((target, opts))
}

/// Pure `siginfo_t` encoder for `waitid`. Always returns the full 128 bytes so
/// no stale user bytes survive in the padding or the unused union tail; `pid == 0`
/// is the `WNOHANG`-nothing-ready shape and stays fully zeroed.
pub(super) fn waitid_encode_siginfo(
    pid: ProcessId,
    uid: u32,
    code: i32,
    status: i32,
) -> [u8; SIGINFO_SIZE] {
    let mut buf = [0u8; SIGINFO_SIZE];
    if pid != 0 {
        buf[SI_OFF_SIGNO..SI_OFF_SIGNO + 4]
            .copy_from_slice(&crate::signal::Signal::SIGCHLD.as_i32().to_ne_bytes());
        buf[SI_OFF_ERRNO..SI_OFF_ERRNO + 4].copy_from_slice(&0i32.to_ne_bytes());
        buf[SI_OFF_CODE..SI_OFF_CODE + 4].copy_from_slice(&code.to_ne_bytes());
        buf[SI_OFF_PID..SI_OFF_PID + 4].copy_from_slice(&(pid as i32).to_ne_bytes());
        buf[SI_OFF_UID..SI_OFF_UID + 4].copy_from_slice(&uid.to_ne_bytes());
        buf[SI_OFF_STATUS..SI_OFF_STATUS + 4].copy_from_slice(&status.to_ne_bytes());
    }
    buf
}

pub(super) fn sys_waitid(
    idtype: i32,
    id: i32,
    infop: *mut u8,
    options: i32,
    rusage: *mut u8,
) -> Result<usize, SyscallError> {
    let (mut target, mut opts) = waitid_validate_args(idtype, id, options)?;
    opts.need_rusage = !rusage.is_null();
    let mut pidfd_nonblock = false;
    if idtype == P_PIDFD {
        let pfd = super::event_fd::resolve_pidfd(id)?;
        pidfd_nonblock = pfd.is_nonblock();
        target = WaitTarget::PidFd {
            global_tgid: pfd.target_tgid,
            generation: pfd.target_generation,
        };
    }
    // Fast path: `waitid(P_ALL, ..., WNOHANG)` when a single-threaded caller
    // (or `__WNOTHREAD`) has a complete empty child list and zero ptrace
    // tracees immediately returns `ECHILD` without locking `PROCESS_TABLE`.
    if matches!(target, WaitTarget::Any) && opts.nohang {
        if let Some(caller_pid) = current_pid() {
            if let Some(no_children) = crate::process::with_process_ref(caller_pid, |p| {
                let g = p.lock();
                g.children.is_empty()
                    && !g.children_incomplete
                    && (g.thread_group.members() <= 1 || opts.no_thread)
                    && g.ptrace_attached_count == 0
                    && g.ptrace_exit_reports.is_empty()
            }) {
                if no_children {
                    return Err(SyscallError::ECHILD);
                }
            }
        }
    }
    if let WaitTarget::LocalPgid(0) = target {
        let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let caller = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;
        let caller_pgid = caller.lock().thread_group.pgid();
        target = WaitTarget::GlobalPgid(caller_pgid);
    }

    let caller_user_ns = current_pid()
        .and_then(get_process)
        .map(|p| Arc::clone(&p.lock().user_ns));

    let write_siginfo = |pid: ProcessId, uid: u32, code: i32, status: i32| {
        copy_to_user(infop, &waitid_encode_siginfo(pid, uid, code, status))
    };

    // Resolved while the child is still selected and before cleanup_zombie runs.
    let publish = |outcome: &WaitOutcome| -> Result<(), SyscallError> {
        if !rusage.is_null() {
            let bytes = outcome.rusage.to_rusage().to_le_bytes();
            copy_to_user(rusage, &bytes)?;
        }
        if infop.is_null() {
            // Linux accepts a NULL infop and reports only via the return value.
            return Ok(());
        }
        // Translate the child's host-mapped KUID into the waiting caller's user
        // namespace (overflow UID 65534 if unmapped). Fall back to reading live
        // credentials via try_read when no cached KUID was provided.
        let uid = if let Some(host_uid_opt) = outcome.host_uid {
            match (host_uid_opt, &caller_user_ns) {
                (Some(kuid), Some(uns)) => uns.map_uid_to_ns(kuid).unwrap_or(65534),
                (Some(kuid), None) => kuid,
                (None, _) => 65534,
            }
        } else {
            get_process(outcome.global_pid)
                .map(|p| {
                    let (child_user_ns, creds_arc) = {
                        let g = p.lock();
                        (Arc::clone(&g.user_ns), g.shared_credentials())
                    };
                    let raw = creds_arc.begin_authorization().read().uid;
                    child_user_ns.map_uid_from_ns(raw)
                })
                .and_then(|kuid_opt| match (kuid_opt, &caller_user_ns) {
                    (Some(kuid), Some(uns)) => Some(uns.map_uid_to_ns(kuid).unwrap_or(65534)),
                    (Some(kuid), None) => Some(kuid),
                    (None, _) => Some(65534),
                })
                .unwrap_or(65534)
        };
        let (si_code, si_status) = outcome.event.encode_waitid_code_status();
        write_siginfo(outcome.view_pid, uid, si_code, si_status)
    };

    let effective_opts = if pidfd_nonblock && !opts.nohang {
        WaitOptions {
            nohang: true,
            ..opts
        }
    } else {
        opts
    };

    match wait_reap_core_opts(target, effective_opts, publish, None)? {
        Some(_) => Ok(0),
        None => {
            // Linux `kernel_waitid`: when `P_PIDFD` has `PIDFD_NONBLOCK` and
            // `WNOHANG` was NOT explicitly requested, return `EAGAIN` without
            // zeroing `infop`. When `WNOHANG` IS set, zero `infop` and return 0.
            if pidfd_nonblock && !opts.nohang {
                return Err(SyscallError::EAGAIN);
            }
            if !infop.is_null() {
                write_siginfo(0, 0, 0, 0)?;
            }
            Ok(0)
        }
    }
}

/// Hosted oracle: executes the production `waitid(2)`,
/// `setpgid(2)`, `ThreadGroup` job-control ledger, and `ConsoleTty` state
/// machines on the host target.
#[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
mod waitid_oracle_tests {
    use super::*;

    #[test]
    fn job_leader_path_rejects_recycled_tgid() {
        use crate::process::{Process, ProcessNameSnapshot};
        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let name = || ProcessNameSnapshot::from_parts("job-leader", "");
        let leader = Process::try_new_pcb(740, 0, name(), 120).unwrap();
        let replacement = Process::try_new_pcb(740, 0, name(), 120).unwrap();
        let group = leader.lock().thread_group.clone();
        let saved = crate::pid_namespace::ExitPidIdentity::capture([(0, 740), (42, 17)]);
        {
            let mut p = leader.lock();
            p.state = ProcessState::Zombie;
            p.set_exit_pid_identity_for_test(saved);
        }
        let capture = |slot| {
            with_job_leader(slot, 740, &group, |p| {
                p.try_capture_pid_ns_identity().unwrap().pid_in(42)
            })
        };
        assert_eq!(capture(Some(&leader)), Some(Some(17)));
        assert_eq!(capture(Some(&replacement)), None);
        assert_eq!(capture(None), None);
    }

    #[test]
    fn waitid_selectors_resolve_or_fail_closed() {
        assert!(matches!(
            waitid_validate_args(P_ALL, 0, WEXITED),
            Ok((WaitTarget::Any, _))
        ));
        assert!(matches!(
            waitid_validate_args(P_PID, 7, WEXITED),
            Ok((WaitTarget::Pid(7), _))
        ));
        // P_PGID is now supported (0 = caller's PGID, >0 = explicit PGID, <0 = EINVAL).
        assert!(matches!(
            waitid_validate_args(P_PGID, 0, WEXITED),
            Ok((WaitTarget::LocalPgid(0), _))
        ));
        assert!(matches!(
            waitid_validate_args(P_PGID, 7, WEXITED),
            Ok((WaitTarget::LocalPgid(7), _))
        ));
        assert_eq!(
            waitid_validate_args(P_PGID, -1, WEXITED),
            Err(SyscallError::EINVAL)
        );
        for bad_id in [0, -1] {
            assert_eq!(
                waitid_validate_args(P_PID, bad_id, WEXITED),
                Err(SyscallError::EINVAL)
            );
        }
        assert_eq!(
            waitid_validate_args(99, 1, WEXITED),
            Err(SyscallError::EINVAL)
        );
    }

    #[test]
    fn waitid_options_are_validated_before_any_state_change() {
        // At least one of WEXITED | WSTOPPED(WUNTRACED) | WCONTINUED is required.
        assert_eq!(waitid_validate_args(P_ALL, 0, 0), Err(SyscallError::EINVAL));
        assert_eq!(
            waitid_validate_args(P_ALL, 0, WNOHANG),
            Err(SyscallError::EINVAL)
        );
        // WSTOPPED (WUNTRACED) and WCONTINUED are valid alone or combined.
        let (_, stop_opts) = waitid_validate_args(P_ALL, 0, WUNTRACED).unwrap();
        assert!(stop_opts.stopped && !stop_opts.exited && !stop_opts.continued);
        let (_, cont_opts) = waitid_validate_args(P_ALL, 0, WCONTINUED).unwrap();
        assert!(cont_opts.continued && !cont_opts.exited && !cont_opts.stopped);
        let (_, all_opts) = waitid_validate_args(
            P_ALL,
            0,
            WEXITED | WUNTRACED | WCONTINUED | WNOHANG | WNOWAIT,
        )
        .unwrap();
        assert!(
            all_opts.exited
                && all_opts.stopped
                && all_opts.continued
                && all_opts.nohang
                && all_opts.nowait
        );
        // Unknown bits are rejected, so future flags cannot be silently dropped.
        assert_eq!(
            waitid_validate_args(P_ALL, 0, WEXITED | 1 << 20),
            Err(SyscallError::EINVAL)
        );
        // Linux accepts `__WALL` in both `wait4(2)` and `waitid(2)` (still
        // requiring at least one of WEXITED | WSTOPPED | WCONTINUED for waitid).
        let (_, waitid_wall) =
            waitid_validate_args(P_PID, 1, WUNTRACED | __WALL).expect("waitid accepts __WALL");
        assert!(waitid_wall.stopped && !waitid_wall.exited && !waitid_wall.continued);
        let (_, waitid_wall_exit) =
            waitid_validate_args(P_ALL, 0, WEXITED | __WALL).expect("waitid WEXITED | __WALL");
        assert!(waitid_wall_exit.exited);
        assert_eq!(
            waitid_validate_args(P_ALL, 0, __WALL),
            Err(SyscallError::EINVAL)
        );
        let wall_opts = wait4_validate_options(__WALL).expect("wait4 accepts __WALL");
        assert!(
            wall_opts.exited && !wall_opts.nohang && !wall_opts.stopped && !wall_opts.continued
        );
        let combo_opts = wait4_validate_options(__WALL | WNOHANG | WUNTRACED | WCONTINUED)
            .expect("wait4 accepts __WALL combined with standard flags");
        assert!(
            combo_opts.exited && combo_opts.nohang && combo_opts.stopped && combo_opts.continued
        );
        assert_eq!(
            wait4_validate_options(__WALL | (1 << 20)),
            Err(SyscallError::EINVAL)
        );
    }

    #[test]
    fn wstatus_and_waitid_job_control_encoding() {
        assert_eq!(WaitEventKind::Exited(42).encode_wstatus(), 42 << 8);
        assert_eq!(
            WaitEventKind::Stopped(19).encode_wstatus(),
            (19 << 8) | 0x7f
        );
        assert_eq!(WaitEventKind::Continued.encode_wstatus(), 0xffff);
        assert_eq!(
            WaitEventKind::Exited(42).encode_waitid_code_status(),
            (CLD_EXITED, 42)
        );
        assert_eq!(
            WaitEventKind::Stopped(20).encode_waitid_code_status(),
            (CLD_STOPPED, 20)
        );
        assert_eq!(
            WaitEventKind::Continued.encode_waitid_code_status(),
            (CLD_CONTINUED, 18)
        );
    }

    #[test]
    fn setpgid_posix_rules() {
        // The OOM test must not see the dying process of this test.
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        // Self creating its own PGID succeeds when not a session leader.
        assert!(validate_setpgid_rules(10, 1, 10, 1, 1, false, 10, true).is_ok());
        // Session leader cannot change its own PGID -> EPERM.
        assert_eq!(
            validate_setpgid_rules(10, 10, 10, 1, 10, false, 20, true),
            Err(SyscallError::EPERM)
        );
        // Non-child, non-self target -> ESRCH.
        assert_eq!(
            validate_setpgid_rules(10, 1, 99, 2, 1, false, 99, true),
            Err(SyscallError::ESRCH)
        );
        // Child that already called execve -> EACCES.
        assert_eq!(
            validate_setpgid_rules(10, 1, 20, 10, 1, true, 20, true),
            Err(SyscallError::EACCES)
        );
        // Child in another session -> EPERM.
        assert_eq!(
            validate_setpgid_rules(10, 1, 20, 10, 20, false, 10, true),
            Err(SyscallError::EPERM)
        );
        // Moving into non-existent PGID in session -> EPERM.
        assert_eq!(
            validate_setpgid_rules(10, 1, 20, 10, 1, false, 777, false),
            Err(SyscallError::EPERM)
        );
        // Moving un-exec'd child into existing PGID in same session succeeds.
        assert!(validate_setpgid_rules(10, 1, 20, 10, 1, false, 10, true).is_ok());

        // setpgid(0, 0) from a surviving worker must not look up the
        // zombie leader as its target. Repeating it preserves the job.
        use crate::process::{JobGroup, Process, ProcessNameSnapshot, PROCESS_TABLE};
        mm::publish_heap_budgets();
        let leader = 918;
        let worker = 919;
        let name = || ProcessNameSnapshot::from_parts("jc-worker", "");
        let main = Process::try_new_pcb(leader, 1, name(), 120).unwrap();
        let thread = Process::try_new_pcb(worker, 0, name(), 120).unwrap();
        let session = JobGroup::new_session(1);
        let group = {
            let mut p = main.lock();
            p.state = ProcessState::Zombie;
            p.thread_group.set_job(session);
            Arc::clone(&p.thread_group)
        };
        {
            let mut p = thread.lock();
            p.tgid = leader;
            p.thread_group = Arc::clone(&group);
        }
        {
            let mut table = PROCESS_TABLE.lock();
            while table.len() <= worker {
                table.try_push(None).expect("grow table");
            }
            assert!(table[leader].is_none() && table[worker].is_none());
            *table.get_mut(leader).unwrap() = Some(main);
            *table.get_mut(worker).unwrap() = Some(thread);
        }
        assert_eq!(setpgid_for_caller(worker, 0, 0), Ok(0));
        let created = group.job();
        assert!(created.same_session(session));
        assert_eq!(created.pgid, leader);
        assert_eq!(setpgid_for_caller(worker, 0, 0), Ok(0));
        assert_eq!(group.job(), created);
        // Model a selected worker being reaped between the signal's
        // locked transition and propagation. The sole survivor still
        // needs the resume, even though members() is now one.
        let (main, thread) = {
            let mut table = PROCESS_TABLE.lock();
            (
                table[leader].as_ref().unwrap().clone(),
                table.get_mut(worker).unwrap().take().unwrap(),
            )
        };
        {
            let mut p = main.lock();
            p.state = ProcessState::Stopped;
            p.stopped = true;
        }
        assert_eq!(group.members(), 1);
        crate::process::propagate_pinned_job_control(&thread, &group, true, None);
        assert!(!main.lock().stopped);
        *PROCESS_TABLE.lock().get_mut(leader).unwrap() = None;
        drop((main, thread));
    }

    #[test]
    fn thread_group_job_wait_ledger_and_ctty_state() {
        let tg = crate::process::ThreadGroup::new();
        tg.init_job_control(50);
        assert_eq!(
            (tg.pgid(), tg.sid(), tg.has_execed(), tg.has_ctty()),
            (50, 50, false, false)
        );

        // Stop event reported once; peek preserves it for WNOWAIT.
        tg.record_stop_event(19);
        assert_eq!(tg.peek_stop_event(), Some(19));
        assert!(!tg.peek_continue_event());
        assert_eq!(tg.take_stop_event(), Some(19));
        assert_eq!(tg.take_stop_event(), None);

        // Continue cancels stale stop and reports once.
        tg.record_stop_event(20);
        tg.record_continue_event();
        assert_eq!(tg.peek_stop_event(), None);
        assert!(tg.peek_continue_event());
        assert!(tg.take_continue_event());
        assert!(!tg.take_continue_event());

        // Inheritance on fork copies pgid/sid/ctty and clears execed/wait events.
        tg.set_pgid(40);
        tg.set_sid(30);
        tg.set_has_ctty(true);
        tg.mark_execed();
        tg.record_stop_event(19);
        let child_tg = crate::process::ThreadGroup::new();
        child_tg.inherit_job_control(&tg);
        assert_eq!(
            (
                child_tg.pgid(),
                child_tg.sid(),
                child_tg.has_ctty(),
                child_tg.has_execed(),
                child_tg.peek_stop_event()
            ),
            (40, 30, true, false, None)
        );
    }

    #[test]
    fn console_tty_attach_fg_pgid_and_steal_rules() {
        mm::publish_heap_budgets();
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        // Exercise console_tty transitions using an isolated high session ID.
        let sid_a = 880_001;
        let sid_b = 880_002;
        let a = crate::process::JobGroup::new_session(sid_a);
        let b = crate::process::JobGroup::new_session(sid_b);
        let group = a.new_group(880_010);

        // Steal (privileged) establishes sid_a as owner with fg_pgid = sid_a.
        assert!(crate::process::console_tty_attach(a, true, true).is_ok());
        assert_eq!(crate::process::console_tty_get_fg_pgid(a, true), Ok(sid_a));
        assert_eq!(
            crate::process::console_tty_get_fg_pgid(a, false),
            Err(SyscallError::ENOTTY)
        );
        // Unprivileged foreign session cannot steal.
        assert_eq!(
            crate::process::console_tty_attach(b, true, false),
            Err(SyscallError::EPERM)
        );
        assert_eq!(
            crate::process::console_tty_get_fg_pgid(b, true),
            Err(SyscallError::ENOTTY)
        );
        // Foreground PGID update succeeds for owning session.
        assert!(crate::process::console_tty_set_fg_pgid(a, true, group).is_ok());
        assert_eq!(
            crate::process::console_tty_get_fg_pgid(a, true),
            Ok(880_010)
        );
        let recycled = crate::process::JobGroup::new_session(sid_a).new_group(880_010);
        assert_eq!(
            crate::process::console_tty_get_fg_pgid(recycled, true),
            Err(SyscallError::ENOTTY)
        );
        assert_eq!(
            crate::process::console_tty_get_sid(recycled, true),
            Err(SyscallError::ENOTTY)
        );
        assert_eq!(
            crate::process::console_tty_set_fg_pgid(a, true, recycled),
            Err(SyscallError::EPERM)
        );
        assert_eq!(crate::process::console_tty_release_session(recycled), None);
        assert_eq!(crate::process::console_tty_release_session(a), Some(group));
        assert_eq!(
            crate::process::console_tty_get_sid(a, true),
            Err(SyscallError::ENOTTY)
        );

        // Regression 1: Ctrl-C latched before TIOCSPGRP must be delivered to
        // the outgoing foreground job rather than dropped or misdirected to
        // the new foreground job.
        let [pid_old, pid_new, pid_parent, pid_leader, pid_worker] =
            crate::process::reserve_test_pids();
        let make_pcb =
            |pid: usize, ppid: usize, tgid: usize, tg: Arc<crate::process::ThreadGroup>| {
                let pcb = crate::process::Process::try_new_pcb(
                    pid,
                    ppid,
                    crate::process::ProcessNameSnapshot::from_parts("tty-test", ""),
                    120,
                )
                .expect("create pcb");
                {
                    let mut p = pcb.lock();
                    p.tgid = tgid;
                    p.thread_group = tg;
                    p.state = crate::process::ProcessState::Ready;
                }
                pcb
            };

        let old_job = crate::process::JobGroup::new_session(pid_old);
        let new_job = old_job.new_group(pid_new);
        let tg_old = Arc::new(crate::process::ThreadGroup::new());
        tg_old.set_job(old_job);
        let tg_new = Arc::new(crate::process::ThreadGroup::new());
        tg_new.set_job(new_job);
        let p_old = make_pcb(pid_old, 1, pid_old, Arc::clone(&tg_old));
        let p_new = make_pcb(pid_new, 1, pid_new, Arc::clone(&tg_new));
        // Catch SIGINT on both processes so deferred delivery sets pending bit
        // without terminating the host test thread.
        let sigint = crate::signal::Signal::SIGINT;
        let mut catch_action = crate::signal::SigAction::default_action();
        catch_action.handler = 0x1000;
        p_old
            .lock()
            .sigactions
            .replace((sigint.as_u8() - 1) as usize, catch_action);
        p_new
            .lock()
            .sigactions
            .replace((sigint.as_u8() - 1) as usize, catch_action);
        {
            let mut table = crate::process::PROCESS_TABLE.write();
            table[pid_old] = Some(Arc::clone(&p_old));
            table[pid_new] = Some(Arc::clone(&p_new));
        }
        assert!(crate::process::console_tty_attach(old_job, true, true).is_ok());
        let saved_termios = crate::tty::get_termios_bytes();
        let _ = crate::tty::take_latched_signals();
        assert_eq!(
            crate::tty::on_rx_byte_irq(0x03),
            crate::tty::RxAction::Signal
        );
        assert!(crate::process::console_tty_set_fg_pgid(old_job, true, new_job).is_ok());
        assert!(
            p_old.lock().pending_signals.is_pending(sigint)
                || (tg_old.shared_pending() & sigint.bit() != 0),
            "SIGINT latched before TIOCSPGRP must be delivered to outgoing fg job"
        );
        assert!(
            !p_new.lock().pending_signals.is_pending(sigint)
                && (tg_new.shared_pending() & sigint.bit() == 0),
            "SIGINT latched before TIOCSPGRP must not leak to incoming fg job"
        );
        assert_eq!(crate::tty::take_latched_signals(), 0);
        let _ = crate::process::console_tty_release_session(old_job);
        crate::tty::set_termios_bytes(&saved_termios, false);

        // Regression 2: If a non-leader worker selected for SIGSTOP is reaped
        // before `notify_job_parent_if_current` runs, the surviving thread
        // group's parent must still receive SIGCHLD / child_events wakeup.
        let tg_parent = Arc::new(crate::process::ThreadGroup::new());
        let tg_child = Arc::new(crate::process::ThreadGroup::new());
        tg_child.set_job(crate::process::JobGroup::new_session(pid_leader));
        let p_parent = make_pcb(pid_parent, 1, pid_parent, Arc::clone(&tg_parent));
        let p_leader = make_pcb(pid_leader, pid_parent, pid_leader, Arc::clone(&tg_child));
        let p_worker = make_pcb(pid_worker, 0, pid_leader, Arc::clone(&tg_child));
        // Simulate worker already removed from PROCESS_TABLE while leader survives.
        {
            let mut table = crate::process::PROCESS_TABLE.write();
            table[pid_parent] = Some(Arc::clone(&p_parent));
            table[pid_leader] = Some(Arc::clone(&p_leader));
            table[pid_worker] = None;
        }
        let events_before = tg_parent.child_events();
        crate::process::notify_job_parent_if_current(
            pid_worker,
            Some(&p_worker),
            true,
            crate::signal::Signal::SIGSTOP.as_u8(),
        );
        assert!(
            tg_parent.child_events() > events_before,
            "parent must still be notified when selected worker is reaped before notification"
        );
        // If the entire group is gone (leader slot recycled to a different group),
        // notification must NOT fire on the replacement group's parent.
        let tg_other = Arc::new(crate::process::ThreadGroup::new());
        let p_other = make_pcb(pid_leader, pid_parent, pid_leader, Arc::clone(&tg_other));
        {
            let mut table = crate::process::PROCESS_TABLE.write();
            table[pid_leader] = Some(Arc::clone(&p_other));
        }
        let events_after_first = tg_parent.child_events();
        crate::process::notify_job_parent_if_current(
            pid_worker,
            Some(&p_worker),
            true,
            crate::signal::Signal::SIGSTOP.as_u8(),
        );
        assert_eq!(
            tg_parent.child_events(),
            events_after_first,
            "recycled leader slot belonging to another thread group must not notify parent"
        );

        {
            let mut table = crate::process::PROCESS_TABLE.write();
            for pid in [pid_old, pid_new, pid_parent, pid_leader, pid_worker] {
                table[pid] = None;
            }
        }
    }

    #[test]
    fn waitid_siginfo_encodes_the_x86_64_layout() {
        let buf = waitid_encode_siginfo(4321, 1000, CLD_EXITED, 42);
        assert_eq!(buf.len(), SIGINFO_SIZE);

        let field = |off: usize| i32::from_ne_bytes(buf[off..off + 4].try_into().unwrap());
        assert_eq!(field(SI_OFF_SIGNO), crate::signal::Signal::SIGCHLD.as_i32());
        assert_eq!(field(SI_OFF_ERRNO), 0);
        assert_eq!(field(SI_OFF_CODE), CLD_EXITED);
        assert_eq!(field(SI_OFF_PID), 4321);
        assert_eq!(field(SI_OFF_UID), 1000);
        assert_eq!(field(SI_OFF_STATUS), 42);

        // The union tail past si_status must stay zero: user memory is
        // overwritten in full, so no stale bytes leak back to the caller.
        assert!(buf[SI_OFF_STATUS + 4..].iter().all(|&b| b == 0));
    }

    #[test]
    fn waitid_nothing_ready_is_a_fully_zeroed_siginfo() {
        // The WNOHANG-nothing-ready answer. Callers distinguish it by si_pid == 0,
        // so every other field must be zero too.
        let buf = waitid_encode_siginfo(0, 1000, CLD_EXITED, 42);
        assert!(buf.iter().all(|&b| b == 0));
    }

    #[test]
    fn setuid_setgid_and_cap_emulation_rules() {
        let mut root = crate::process::Credentials::with_ids(0, 0, 0, 0);
        assert!(root.has_cap(crate::process::CAP_SETUID));
        assert!(root.has_cap(crate::process::CAP_SETGID));

        let ns = crate::user_namespace::root_user_namespace();
        // Root setgid updates all four group IDs.
        assert_eq!(apply_setgid_locked(&mut root, &ns, 2000), Ok(true));
        assert_eq!(
            (root.gid, root.egid, root.sgid, root.fsgid),
            (2000, 2000, 2000, 2000)
        );

        // Effective-only changes retain the original principal. A real UID
        // change updates the same owner shared by CLONE_THREAD siblings.
        let owner = mm::heap_admission::HeapOwner::try_new_for_uid(0).unwrap();
        let sibling = Arc::clone(&owner);
        let mut aborted = None;
        assert_eq!(
            apply_accounted_uid(&mut root, &ns, &owner, None, &mut aborted, |c| {
                apply_setresuid_locked(c, &ns, u32::MAX, 1000, u32::MAX)
            })
            .map(|(changed, _)| changed),
            Ok(true)
        );
        assert_eq!(sibling.host_uid(), Some(0));
        assert_eq!(
            apply_accounted_uid(&mut root, &ns, &owner, None, &mut aborted, |c| {
                apply_setreuid_locked(c, &ns, u32::MAX, 0)
            })
            .map(|(changed, _)| changed),
            Ok(true)
        );
        assert_eq!(sibling.host_uid(), Some(0));
        assert_eq!(
            apply_accounted_uid(&mut root, &ns, &owner, None, &mut aborted, |c| {
                apply_setuid_locked(c, &ns, 1000)
            })
            .map(|(changed, _)| changed),
            Ok(true)
        );
        assert_eq!(sibling.host_uid(), Some(1000));
        assert_eq!(
            (root.uid, root.euid, root.suid, root.fsuid),
            (1000, 1000, 1000, 1000)
        );
        assert_eq!(root.cap_effective, 0);
        assert_eq!(root.cap_permitted, 0);

        // Unprivileged setuid(0) and setgid(0) fail with EPERM; u32::MAX fails EINVAL.
        assert_eq!(
            apply_setuid_locked(&mut root, &ns, 0),
            Err(SyscallError::EPERM)
        );
        assert_eq!(
            apply_setgid_locked(&mut root, &ns, 0),
            Err(SyscallError::EPERM)
        );
        assert_eq!(
            apply_setuid_locked(&mut root, &ns, u32::MAX),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            apply_setgid_locked(&mut root, &ns, u32::MAX),
            Err(SyscallError::EINVAL)
        );
    }

    #[test]
    fn setreuid_setresuid_and_fsuid_rules() {
        let mut c = crate::process::Credentials::with_ids(0, 0, 0, 0);

        // Temporarily drop euid to 1000 while retaining uid=0, suid=0.
        assert_eq!(
            apply_setresuid_locked(
                &mut c,
                &crate::ROOT_USER_NAMESPACE,
                u32::MAX,
                1000,
                u32::MAX
            ),
            Ok(true)
        );
        assert_eq!((c.uid, c.euid, c.suid, c.fsuid), (0, 1000, 0, 1000));
        assert_eq!(c.cap_effective, 0);
        assert_eq!(c.cap_permitted, crate::process::CAP_VALID_MASK);

        // Unprivileged swap back to saved/real 0 restores effective caps.
        assert_eq!(
            apply_setresuid_locked(&mut c, &crate::ROOT_USER_NAMESPACE, u32::MAX, 0, u32::MAX),
            Ok(true)
        );
        assert_eq!(c.euid, 0);
        assert_eq!(c.cap_effective, crate::process::CAP_VALID_MASK);

        // setreuid(1000, 1000) updates saved UID too and drops capabilities.
        assert_eq!(
            apply_setreuid_locked(&mut c, &crate::ROOT_USER_NAMESPACE, 1000, 1000),
            Ok(true)
        );
        assert_eq!((c.uid, c.euid, c.suid), (1000, 1000, 1000));
        assert_eq!(c.cap_permitted, 0);

        // setfsuid returns previous fsuid and ignores disallowed changes.
        assert_eq!(
            apply_setfsuid_locked(&mut c, &crate::ROOT_USER_NAMESPACE, 0, true),
            (1000, false)
        );
        assert_eq!(
            apply_setfsuid_locked(&mut c, &crate::ROOT_USER_NAMESPACE, u32::MAX, true),
            (1000, false)
        );
        assert_eq!(c.fsuid, 1000);

        // A child may map the old numbers to different host IDs. Neither
        // an unprivileged setter nor a nested clone can reinterpret them.
        mm::publish_heap_budgets();
        let root = crate::user_namespace::root_user_namespace();
        let ns = crate::UserNamespace::new_child(root.clone()).unwrap();
        let mapping = |ns_id, host_id| crate::UidGidMapping {
            ns_id,
            host_id,
            count: 1,
        };
        let mut c = crate::process::Credentials::with_ids(1000, 2000, 1000, 2000);
        c.supplementary_groups.try_push(3000).unwrap();
        c.inherit_dac_ids(&root);
        assert_eq!(c.namespace_owner(&ns), None);
        assert_eq!(c.visible_group(&ns, 3000), 65534);
        ns.set_uid_map_from_parent(
            // lint-fallible: INFALLIBLE-OK(hosted unit test)
            alloc::vec![mapping(10, 1000), mapping(1000, 5000)],
            &root,
            0,
            true,
            true,
        )
        .unwrap();
        ns.set_gid_map_from_parent(
            // lint-fallible: INFALLIBLE-OK(hosted unit test)
            alloc::vec![mapping(20, 2000), mapping(30, 3000), mapping(2000, 4000)],
            &root,
            0,
            true,
            true,
        )
        .unwrap();
        assert_eq!(c.namespace_owner(&ns), Some((10, 20)));
        let mut exec = crate::process::Credentials::try_clone_from(&c).unwrap();
        let [uid, euid, _, _] = exec.local_uids(&ns);
        let [gid, egid, _, _] = exec.local_gids(&ns);
        let (stack, transition) =
            super::compute_exec_setid_transition(uid, euid, gid, egid, None, Some(2000), false);
        assert!(stack.at_secure);
        assert_eq!((stack.euid, stack.egid), (10, 2000));
        let transition = transition.unwrap();
        super::apply_exec_ids(&mut exec, transition.new_euid, transition.new_egid);
        assert_eq!(exec.host_fs_ids(&ns), (Some(1000), Some(4000)));
        assert_eq!(c.visible_group(&ns, 3000), 30);
        assert_eq!(
            apply_setgid_locked(&mut c, &ns, 2000),
            Err(SyscallError::EPERM)
        );
        assert_eq!(apply_setfsuid_locked(&mut c, &ns, 1000, true), (10, false));
        assert_eq!(apply_setfsgid_locked(&mut c, &ns, 2000, true), (20, false));
        c.cap_effective = (1 << crate::process::CAP_SETGID) | (1 << crate::process::CAP_SETUID);
        assert_eq!(apply_setfsuid_locked(&mut c, &ns, 1000, true), (10, true));
        assert_eq!(apply_setfsgid_locked(&mut c, &ns, 2000, true), (20, true));
        assert_eq!(c.host_fs_ids(&ns), (Some(5000), Some(4000)));
        let nested = crate::UserNamespace::new_child(ns.clone()).unwrap();
        let mut child = crate::process::Credentials::try_clone_from(&c).unwrap();
        child.inherit_dac_ids(&ns);
        assert_eq!(child.host_fs_ids(&nested), (Some(5000), Some(4000)));
        assert_eq!(child.host_group(&nested, 3000), Some(3000));
        let owner = mm::heap_admission::HeapOwner::try_new_for_uid(1000).unwrap();
        let mut aborted = None;
        assert_eq!(
            apply_accounted_uid(&mut c, &ns, &owner, None, &mut aborted, |c| {
                apply_setuid_locked(c, &ns, 1111)
            })
            .map(|(changed, _)| changed),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(c.host_real_ids(&ns).0, Some(1000));
        assert_eq!(c.host_fs_ids(&ns).0, Some(5000));
        assert_eq!(
            apply_accounted_uid(&mut c, &ns, &owner, None, &mut aborted, |c| {
                apply_setuid_locked(c, &ns, 1000)
            })
            .map(|(changed, _)| changed),
            Ok(true)
        );
        assert_eq!(owner.host_uid(), Some(5000));
        // Raw fs and effective IDs match but refer to different hosts.
        assert_eq!(child.fsuid, child.euid);
        assert!(child.needs_exec_id_reset());
        super::apply_post_exec_caps_locked(&mut child, &nested);
        assert!(!child.needs_exec_id_reset());
        assert_eq!(child.host_fs_ids(&nested), (Some(1000), Some(2000)));

        // Reasserting a mapped local zero must not raise a permitted capability.
        let zero = crate::UserNamespace::new_child(root.clone()).unwrap();
        zero.set_uid_map_from_parent(
            // lint-fallible: INFALLIBLE-OK(hosted unit test)
            alloc::vec![mapping(0, 1000)],
            &root,
            0,
            true,
            true,
        )
        .unwrap();
        let mut inherited = crate::process::Credentials::with_ids(1000, 2000, 1000, 2000);
        inherited.cap_permitted = 1 << crate::process::CAP_SETUID;
        inherited.inherit_dac_ids(&root);
        // Before `setuid(0)` in `zero`, host UID 1000 maps to local UID 0 while
        // unmapped host GID 2000 is visible as overflow GID 65534 (matching AT_UID/AT_GID).
        assert_eq!(inherited.visible_uids(&zero), [0, 0, 0, 0]);
        assert_eq!(inherited.visible_gids(&zero), [65534, 65534, 65534, 65534]);
        let snap = crate::process::FullCredentialsSnapshot::from_creds_in_ns(&inherited, &zero);
        assert_eq!((snap.uid, snap.euid, snap.suid, snap.fsuid), (0, 0, 0, 0));
        assert_eq!(
            (snap.gid, snap.egid, snap.sgid, snap.fsgid),
            (65534, 65534, 65534, 65534)
        );
        apply_setuid_locked(&mut inherited, &zero, 0).unwrap();
        assert_eq!(inherited.cap_effective, 0);
        assert_eq!(inherited.host_fs_ids(&zero).0, Some(1000));
    }

    #[test]
    fn capget_capset_version_and_subset_rules() {
        assert_eq!(cap_version_entries(LINUX_CAPABILITY_VERSION_1), Some(1));
        assert_eq!(cap_version_entries(LINUX_CAPABILITY_VERSION_2), Some(2));
        assert_eq!(cap_version_entries(LINUX_CAPABILITY_VERSION_3), Some(2));
        assert_eq!(cap_version_entries(0xdead_beef), None);

        let mut c = crate::process::Credentials::with_ids(0, 0, 0, 0);
        let admin_bit = 1u64 << crate::process::CAP_SYS_ADMIN;
        let reduced = crate::process::CAP_VALID_MASK & !admin_bit;

        // Dropping CAP_SYS_ADMIN from effective+permitted succeeds.
        assert_eq!(apply_capset_locked(&mut c, reduced, reduced, 0), Ok(true));
        assert_eq!(c.cap_effective & admin_bit, 0);
        assert_eq!(c.cap_permitted & admin_bit, 0);

        // Re-raising a dropped permitted cap fails with EPERM.
        assert_eq!(
            apply_capset_locked(&mut c, reduced | admin_bit, reduced | admin_bit, 0),
            Err(SyscallError::EPERM)
        );
        // Setting effective outside permitted fails with EPERM.
        assert_eq!(
            apply_capset_locked(&mut c, reduced | admin_bit, reduced, 0),
            Err(SyscallError::EPERM)
        );
    }

    #[test]
    fn exec_setid_respects_no_new_privs_and_sets_at_secure() {
        // Without no_new_privs: setuid=0 elevates euid and sets AT_SECURE=1.
        let (sc, tr) = super::exec::compute_exec_setid_transition(
            1000,
            1000,
            1000,
            1000,
            Some(0),
            Some(42),
            false,
        );
        assert_eq!(
            (sc.uid, sc.euid, sc.gid, sc.egid, sc.at_secure),
            (1000, 0, 1000, 42, true)
        );
        assert_eq!(
            tr,
            Some(super::exec::ExecSetidTransition {
                new_euid: Some(0),
                new_egid: Some(42)
            })
        );

        // With no_new_privs: S_ISUID / S_ISGID are suppressed completely.
        let (sc_nnp, tr_nnp) = super::exec::compute_exec_setid_transition(
            1000,
            1000,
            1000,
            1000,
            Some(0),
            Some(42),
            true,
        );
        assert_eq!(
            (
                sc_nnp.uid,
                sc_nnp.euid,
                sc_nnp.gid,
                sc_nnp.egid,
                sc_nnp.at_secure
            ),
            (1000, 1000, 1000, 1000, false)
        );
        assert_eq!(tr_nnp, None);

        // CLONE_FS alone shares the mutable root, cwd and umask. The same
        // decision must govern the stack's IDs and the credential commit.
        use super::exec::suppress_exec_setid;
        use crate::fs_context::{FsContextHandle, FsContextState};
        let fs = Arc::try_new(FsContextHandle::new(FsContextState::default(), 0o022))
            .expect("fs handle");
        let parent = Arc::clone(&fs);
        let transition = |real_uid| {
            super::exec::compute_exec_setid_transition(
                real_uid,
                1000,
                1000,
                1000,
                Some(0),
                Some(42),
                suppress_exec_setid(&fs, false, false),
            )
        };
        let (shared, change) = transition(1000);
        assert_eq!(parent.set_umask(0o077), 0o022);
        assert_eq!(fs.umask(), 0o077);
        assert_eq!(
            (shared.euid, shared.egid, shared.at_secure),
            (1000, 1000, false)
        );
        assert_eq!(change, None);
        // A preexisting real/effective mismatch still requires secure mode.
        assert!(transition(1001).0.at_secure);

        drop(parent);
        let (private, change) = transition(1000);
        assert_eq!(
            (private.euid, private.egid, private.at_secure),
            (0, 42, true)
        );
        assert_eq!(change, tr);
        assert!(suppress_exec_setid(&fs, true, false));
        assert!(suppress_exec_setid(&fs, false, true));

        // An unreaped CLONE_FS zombie child must detach its shared `proc.fs`
        // during `terminate_process` so the surviving parent's setuid/setgid
        // exec is no longer suppressed while waiting to reap the zombie.
        {
            let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
            mm::publish_heap_budgets();
            let parent_pcb = crate::process::Process::try_new_pcb(
                8801,
                0,
                crate::process::ProcessNameSnapshot::from_parts("clfs-parent", ""),
                10,
            )
            .expect("parent PCB");
            let child_pcb = crate::process::Process::try_new_pcb(
                8802,
                8801,
                crate::process::ProcessNameSnapshot::from_parts("clfs-child", ""),
                10,
            )
            .expect("child PCB");
            let private_child = crate::process::Process::try_new_pcb(
                8803,
                8801,
                crate::process::ProcessNameSnapshot::from_parts("priv-child", ""),
                10,
            )
            .expect("private child PCB");
            {
                let shared_fs = Arc::clone(&parent_pcb.lock().fs);
                child_pcb.lock().fs = shared_fs;
            }
            assert!(suppress_exec_setid(&parent_pcb.lock().fs, false, false));

            // Simulate child exit into unreaped Zombie (child PCB stays alive).
            crate::process::release_fs_on_exit_for_test(&child_pcb);
            assert!(!suppress_exec_setid(&parent_pcb.lock().fs, false, false));

            // Private-fs child keeps unique `Arc` ownership for PCB recycling.
            crate::process::release_fs_on_exit_for_test(&private_child);
            {
                let mut priv_c = private_child.lock();
                assert!(Arc::get_mut(&mut priv_c.fs).is_some());
                let st = priv_c.fs.state();
                assert!(st.root.is_none() && st.cwd.is_none());
            }
        }
    }

    #[test]
    fn wait4_and_waitid_pidfd_clone_and_nothread_validation() {
        let default_w4 = wait4_validate_options(0).expect("default wait4");
        assert_eq!(default_w4.clone_filter, WaitCloneFilter::NonCloneOnly);
        assert!(!default_w4.no_thread);

        let clone_w4 =
            wait4_validate_options(__WCLONE | __WNOTHREAD).expect("__WCLONE|__WNOTHREAD");
        assert_eq!(clone_w4.clone_filter, WaitCloneFilter::CloneOnly);
        assert!(clone_w4.no_thread);

        // Linux: `__WALL` overrides `__WCLONE` when both are specified.
        let both_w4 = wait4_validate_options(__WALL | __WCLONE).expect("__WALL|__WCLONE");
        assert_eq!(both_w4.clone_filter, WaitCloneFilter::All);

        assert!(matches_clone_filter(
            WaitCloneFilter::NonCloneOnly,
            crate::signal::Signal::SIGCHLD.as_u8()
        ));
        assert!(!matches_clone_filter(WaitCloneFilter::NonCloneOnly, 0));
        assert!(matches_clone_filter(WaitCloneFilter::CloneOnly, 0));
        assert!(!matches_clone_filter(
            WaitCloneFilter::CloneOnly,
            crate::signal::Signal::SIGCHLD.as_u8()
        ));
        assert!(matches_clone_filter(WaitCloneFilter::All, 0));
        assert!(matches_clone_filter(
            WaitCloneFilter::All,
            crate::signal::Signal::SIGCHLD.as_u8()
        ));

        // waitid P_PIDFD validation: negative fd -> EBADF; non-negative fd -> WaitTarget::PidFd.
        assert_eq!(
            waitid_validate_args(P_PIDFD, -1, WEXITED),
            Err(SyscallError::EBADF)
        );
        let (target, opts) =
            waitid_validate_args(P_PIDFD, 5, WEXITED | WNOHANG).expect("P_PIDFD valid");
        assert_eq!(
            target,
            WaitTarget::PidFd {
                global_tgid: 5,
                generation: 0
            }
        );
        assert!(opts.exited && opts.nohang);
        // waitid still rejects wait4-only `__WCLONE` and `__WNOTHREAD`.
        assert_eq!(
            waitid_validate_args(P_ALL, 0, WEXITED | __WCLONE),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            waitid_validate_args(P_ALL, 0, WEXITED | __WNOTHREAD),
            Err(SyscallError::EINVAL)
        );
    }

    #[test]
    fn wait_child_rusage_captures_ticks_and_children_maxrss() {
        mm::publish_heap_budgets();
        let child = crate::process::Process::try_new_pcb(
            910,
            1,
            crate::process::ProcessNameSnapshot::from_parts("rusage-child", ""),
            120,
        )
        .expect("child pcb");
        {
            let mut c = child.lock();
            c.cpu_time = 1750;
            c.sys_ticks = 250;
            c.thread_group.record_exit_maxrss_kb(4096);
            c.thread_group.record_exited_member_ticks(500, 50);
            c.thread_group
                .accumulate_reaped_child_rusage(1000, 200, 8192);
        }
        let snap = WaitChildRusage::from_child_locked(&child.lock());
        assert_eq!(snap.utime_ticks, 3000);
        assert_eq!(snap.stime_ticks, 500);
        assert_eq!(snap.maxrss_kb, 8192);
        let ru = snap.to_rusage();
        assert_eq!((ru.ru_utime_sec, ru.ru_utime_usec), (3, 0));
        assert_eq!((ru.ru_stime_sec, ru.ru_stime_usec), (0, 500_000));
        assert_eq!(ru.ru_maxrss, 8192);
    }

    #[test]
    fn apply_accounted_uid_nproc_atomicity_and_exec_freeze_rollback() {
        mm::publish_heap_budgets();
        let root = crate::user_namespace::root_user_namespace();
        let iso_ns = crate::UserNamespace::new_child(Arc::clone(&root)).expect("iso ns");
        let ns_id = iso_ns.id().raw();
        iso_ns
            .set_uid_map_from_parent(
                // lint-fallible: INFALLIBLE-OK(hosted unit test)
                alloc::vec![
                    crate::UidGidMapping {
                        ns_id: 0,
                        host_id: 460_000,
                        count: 1,
                    },
                    crate::UidGidMapping {
                        ns_id: 1000,
                        host_id: 460_001,
                        count: 1,
                    },
                    crate::UidGidMapping {
                        ns_id: 2000,
                        host_id: 460_002,
                        count: 1,
                    },
                ],
                &root,
                0,
                true,
                true,
            )
            .expect("uid_map");

        let pcb = crate::process::Process::try_new_pcb(
            9998,
            0,
            crate::process::ProcessNameSnapshot::from_parts("nproc-uid-tx", ""),
            120,
        )
        .expect("pcb");
        let res = crate::process::NprocReservation::try_acquire_standalone(
            crate::process::NprocIdentity::new(Arc::clone(&iso_ns), 460_000),
            crate::process::RLIM_INFINITY,
            false,
        )
        .expect("initial nproc");
        let group = {
            let mut p = pcb.lock();
            p.user_ns = Arc::clone(&iso_ns);
            p.update_rlimit_nproc_locked(crate::process::RLimit {
                rlim_cur: 1,
                rlim_max: 10,
            });
            p.thread_group
                .heap_owner
                .try_rebind_host_uid(460_000)
                .expect("rebind initial heap uid");
            // Attach reservation directly through NprocAdmission path and commit.
            let disarmed = crate::process::NprocAdmission::Reserved(res, 0)
                .install_unpublished_locked(&mut p)
                .expect("install");
            drop(disarmed);
            p.commit_pending_nproc_locked();
            Arc::clone(&p.thread_group)
        };
        assert_eq!(crate::process::nproc_count_for((ns_id, 460_000)), 1);

        let mut creds = crate::process::Credentials::with_ids(0, 0, 0, 0);
        creds.cap_effective = 1 << crate::process::CAP_SETUID;
        creds.cap_permitted = 1 << crate::process::CAP_SETUID;
        creds.keepcaps = true;

        let mut aborted = None;
        // Effective-only change must NOT move NPROC charge or advance uid_epoch.
        assert_eq!(
            apply_accounted_uid(
                &mut creds,
                &iso_ns,
                &group.heap_owner,
                Some(&group),
                &mut aborted,
                |c| apply_setresuid_locked(c, &iso_ns, u32::MAX, 1000, u32::MAX),
            )
            .map(|(changed, _)| changed),
            Ok(true)
        );
        // Restore effective CAP_SETUID (keepcaps kept it in cap_permitted) for subsequent transitions.
        creds.cap_effective = 1 << crate::process::CAP_SETUID;
        assert_eq!(crate::process::nproc_count_for((ns_id, 460_000)), 1);
        assert_eq!(crate::process::nproc_count_for((ns_id, 460_001)), 0);
        assert_eq!(group.heap_owner.host_uid(), Some(460_000));

        // While exec accounting freeze is active, real-UID change must fail with EAGAIN
        // and leave credentials, HeapOwner, and NPROC_COUNTS completely untouched!
        assert_eq!(
            crate::process::check_and_freeze_exec_nproc(&pcb, &group),
            Ok(())
        );
        let freeze_guard = crate::process::ExecNprocFreezeGuard::new(Arc::clone(&group));
        assert_eq!(
            apply_accounted_uid(
                &mut creds,
                &iso_ns,
                &group.heap_owner,
                Some(&group),
                &mut aborted,
                |c| apply_setresuid_locked(c, &iso_ns, 1000, 1000, 1000),
            )
            .map(|(changed, _)| changed),
            Err(SyscallError::EAGAIN)
        );
        drop(aborted.take());
        assert_eq!(creds.uid, 0);
        assert_eq!(creds.euid, 1000);
        assert_eq!(group.heap_owner.host_uid(), Some(460_000));
        assert_eq!(crate::process::nproc_count_for((ns_id, 460_000)), 1);
        assert_eq!(crate::process::nproc_count_for((ns_id, 460_001)), 0);
        drop(freeze_guard);

        // Once freeze drops, real-UID transition into an already-occupied bucket succeeds
        // atomically for creds + HeapOwner + NPROC_COUNTS, and sets execve EAGAIN.
        let bystander = crate::process::NprocCharge::acquire_unconditional((ns_id, 460_002));
        let (changed, displaced) = apply_accounted_uid(
            &mut creds,
            &iso_ns,
            &group.heap_owner,
            Some(&group),
            &mut aborted,
            |c| apply_setresuid_locked(c, &iso_ns, 2000, 2000, 2000),
        )
        .expect("uid transition");
        assert!(changed);
        drop(displaced);
        assert_eq!(creds.uid, 2000);
        assert_eq!(group.heap_owner.host_uid(), Some(460_002));
        assert_eq!(crate::process::nproc_count_for((ns_id, 460_000)), 0);
        assert_eq!(crate::process::nproc_count_for((ns_id, 460_002)), 2);
        assert_eq!(
            crate::process::check_execve_nproc_exceeded(&pcb),
            Err(SyscallError::EAGAIN)
        );
        drop(bystander);
        assert_eq!(crate::process::check_execve_nproc_exceeded(&pcb), Ok(()));
        drop(pcb);
        assert_eq!(crate::process::nproc_count_for((ns_id, 460_002)), 0);
    }

    #[test]
    fn clone_thread_nproc_revalidation_failure_releases_child_lock_and_cleans_up() {
        mm::publish_heap_budgets();
        let _cpu_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let fixture = crate::process::child_creation_test_support::Fixture::new();
        let (_, child_pid) = fixture.pids();
        let root_ns = crate::user_namespace::ROOT_USER_NAMESPACE.clone();
        let iso_ns = crate::user_namespace::UserNamespace::new_child(Arc::clone(&root_ns))
            .expect("iso user_ns");
        let ns_id = iso_ns.id().raw();

        // Install committed leader charge on parent under UID 470_001.
        let r_parent = crate::process::NprocReservation::try_acquire_standalone(
            crate::process::NprocIdentity::new(Arc::clone(&iso_ns), 470_001),
            crate::process::RLIM_INFINITY,
            false,
        )
        .expect("parent nproc");
        let (parent_creds_arc, group) = {
            let mut p = fixture.parent.lock();
            p.user_ns = Arc::clone(&iso_ns);
            p.update_rlimit_nproc_locked(crate::process::RLimit {
                rlim_cur: 10,
                rlim_max: 10,
            });
            let disarmed = r_parent.attach_to_pcb_locked(&mut p, 0);
            drop(disarmed);
            p.commit_pending_nproc_locked();
            (p.shared_credentials(), Arc::clone(&p.thread_group))
        };

        // Attach pending CLONE_THREAD child to the same thread group under UID 470_001.
        let (r_child, ep_child, lim_ep_child) =
            crate::process::NprocReservation::try_acquire_for_group(
                &group,
                crate::process::NprocIdentity::new(Arc::clone(&iso_ns), 470_001),
                false,
            )
            .expect("child pending nproc");
        {
            let mut c = fixture.child.lock();
            c.user_ns = Arc::clone(&iso_ns);
            c.thread_group = Arc::clone(&group);
            group.join_locked();
            let disarmed = r_child.attach_to_pcb_locked(&mut c, ep_child);
            drop(disarmed);
        }
        assert_eq!(crate::process::nproc_committed_for((ns_id, 470_001)), 1);
        assert_eq!(crate::process::nproc_count_for((ns_id, 470_001)), 2);

        // Lower shared limit to 1 and migrate group to UID 470_002 (committed = 1, reserved = 1).
        group.set_rlimit_nproc(crate::process::RLimit {
            rlim_cur: 1,
            rlim_max: 10,
        });
        let plan = crate::process::NprocRebindPlan::prepare_uid_change(&group, &iso_ns, 470_002)
            .expect("prepare rebind");
        let displaced = plan.commit_uid_change();
        drop(displaced);
        assert_eq!(crate::process::nproc_count_for((ns_id, 470_001)), 0);
        assert_eq!(crate::process::nproc_committed_for((ns_id, 470_002)), 1);
        assert_eq!(crate::process::nproc_count_for((ns_id, 470_002)), 2);

        // Exercise the real production commit gate against the authoritative
        // lowered limit 1 (committed = 1 >= 1 -> EAGAIN).
        // Crucially, both child PCB lock and CredentialAuthorization MUST be released
        // before returning Err so rollback (ptrace + cleanup_unscheduled_process) never deadlocks.
        let gate_res =
            begin_clone_thread_nproc_commit_gate(&parent_creds_arc, &fixture.child, lim_ep_child);
        assert_eq!(gate_res.err(), Some(SyscallError::EAGAIN));
        crate::retry_hosted_contention(|| fixture.child.try_lock().is_some().then_some(()));
        // Rollback sequence identical to sys_clone_with_extra.
        let _ = super::ptrace::rollback_child_ptrace_auto_attach(&fixture.child, None);
        let retired = fixture.parent.lock().remove_child_defer_reclaim(child_pid);
        drop(retired);
        crate::process::cleanup_unscheduled_process(child_pid);
        fixture.assert_child_removed();
        assert_eq!(crate::process::nproc_committed_for((ns_id, 470_002)), 1);
        assert_eq!(crate::process::nproc_count_for((ns_id, 470_002)), 1);
        drop(fixture);
        assert_eq!(crate::process::nproc_count_for((ns_id, 470_002)), 0);
        assert_eq!(crate::process::nproc_committed_for((ns_id, 470_002)), 0);
    }

    #[test]
    fn cgroup_kill_overlap_rollback_releases_nproc_reservations_immediately() {
        mm::publish_heap_budgets();
        let _cpu_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        // Serialize global cgroup registry mutations with `cgroup_limit_tests`
        // (including nonblocking cpuset lookups) so parallel hosted runs never race.
        let _cg_registry_guard = crate::cgroup::HOSTED_CGROUP_REGISTRY_TEST_LOCK.lock();
        crate::cgroup::init();
        let root_ns = crate::user_namespace::ROOT_USER_NAMESPACE.clone();
        let iso_ns = crate::user_namespace::UserNamespace::new_child(Arc::clone(&root_ns))
            .expect("iso user_ns");
        let ns_id = iso_ns.id().raw();

        /// Panic-safe RAII cgroup fixture modeled on `cgroup::TestCgroupScope`:
        /// detaches every tracked task and deletes every created cgroup on
        /// unwinding, and verifies clean deletion on normal completion.
        struct CgroupRollbackScope {
            cgroups: alloc::vec::Vec<crate::cgroup::CgroupId>,
            attached: alloc::vec::Vec<(crate::cgroup::CgroupId, u64)>,
        }
        impl CgroupRollbackScope {
            fn new() -> Self {
                Self {
                    cgroups: alloc::vec::Vec::new(),
                    attached: alloc::vec::Vec::new(),
                }
            }
            fn create(&mut self, parent_id: crate::cgroup::CgroupId) -> crate::cgroup::CgroupArc {
                let cg = crate::cgroup::create_cgroup(
                    parent_id,
                    crate::cgroup::CgroupControllers::all(),
                )
                .expect("create cgroup");
                self.cgroups.push(cg.id());
                cg
            }
            fn attach(&mut self, cg: &crate::cgroup::CgroupArc, tid: u64) {
                cg.attach_task(tid).expect("attach task");
                self.attached.push((cg.id(), tid));
            }
            fn track_tentative_attach(&mut self, cg_id: crate::cgroup::CgroupId, tid: u64) {
                self.attached.push((cg_id, tid));
            }
            fn finish_checked(mut self) {
                for &(cg_id, tid) in self.attached.iter().rev() {
                    crate::cgroup::detach_task_by_id(cg_id, tid);
                }
                self.attached.clear();
                for &cg_id in self.cgroups.iter().rev() {
                    crate::cgroup::delete_cgroup(cg_id).expect("clean cgroup deletion");
                }
                self.cgroups.clear();
            }
        }
        impl Drop for CgroupRollbackScope {
            fn drop(&mut self) {
                for &(cg_id, tid) in self.attached.iter().rev() {
                    crate::cgroup::detach_task_by_id(cg_id, tid);
                }
                for &cg_id in self.cgroups.iter().rev() {
                    let _ = crate::cgroup::delete_cgroup(cg_id);
                }
            }
        }

        // Test BOTH standalone reservation (fork/non-thread clone) and
        // pending-group reservation (CLONE_THREAD) across a real mid-attach
        // ancestor `kill_subtree()` overlap (`try_attach_once_against_kill_with_hook`
        // detaching the child and returning `NeedWaitAndRetry`, followed by
        // `ParentKilled` and centralized rollback).
        for is_thread in [false, true] {
            let mut cg_scope = CgroupRollbackScope::new();
            let parent_cg = cg_scope.create(0);
            let child_cg = cg_scope.create(parent_cg.id());
            let child_cg_id = child_cg.id();

            let fixture = crate::process::child_creation_test_support::Fixture::new();
            let (parent_pid, child_pid) = fixture.pids();
            cg_scope.attach(&child_cg, parent_pid as u64);

            let r_parent = crate::process::NprocReservation::try_acquire_standalone(
                crate::process::NprocIdentity::new(Arc::clone(&iso_ns), 471_001),
                crate::process::RLIM_INFINITY,
                false,
            )
            .expect("parent nproc");
            let group = {
                let mut p = fixture.parent.lock();
                p.user_ns = Arc::clone(&iso_ns);
                p.set_cgroup_id(child_cg_id);
                p.update_rlimit_nproc_locked(crate::process::RLimit {
                    rlim_cur: 10,
                    rlim_max: 10,
                });
                let disarmed = r_parent.attach_to_pcb_locked(&mut p, 0);
                drop(disarmed);
                p.commit_pending_nproc_locked();
                Arc::clone(&p.thread_group)
            };

            if is_thread {
                let (r_child, ep, _) = crate::process::NprocReservation::try_acquire_for_group(
                    &group,
                    crate::process::NprocIdentity::new(Arc::clone(&iso_ns), 471_001),
                    false,
                )
                .expect("thread nproc");
                let mut c = fixture.child.lock();
                c.user_ns = Arc::clone(&iso_ns);
                c.thread_group = Arc::clone(&group);
                group.join_locked();
                let disarmed = r_child.attach_to_pcb_locked(&mut c, ep);
                drop(disarmed);
            } else {
                let r_child = crate::process::NprocReservation::try_acquire_standalone(
                    crate::process::NprocIdentity::new(Arc::clone(&iso_ns), 471_001),
                    10,
                    false,
                )
                .expect("standalone nproc");
                let mut c = fixture.child.lock();
                c.user_ns = Arc::clone(&iso_ns);
                let disarmed = r_child.attach_to_pcb_locked(&mut c, 0);
                drop(disarmed);
            }
            assert_eq!(crate::process::nproc_committed_for((ns_id, 471_001)), 1);
            assert_eq!(crate::process::nproc_count_for((ns_id, 471_001)), 2);

            // Real mid-attach overlap: track tentative child attachment BEFORE
            // entering the production helper so even a panic inside the hook
            // cleanly detaches both child and parent on unwind (R2-C5).
            // `child_pid` enters `child_cg`, then an overlapping ancestor
            // `kill_subtree()` fires before verification — delivering real
            // SIGKILL (`parent.pending_kill`) without any synthetic store,
            // bumping `kill_seq`, forcing detachment of `child_pid`, and
            // returning `NeedWaitAndRetry`.
            cg_scope.track_tentative_attach(child_cg_id, child_pid as u64);
            let seq_before = parent_cg.kill_seq();
            let mut saw_child_attached = false;
            let step = crate::cgroup::try_attach_once_against_kill_with_hook(
                child_cg_id,
                child_pid as u64,
                true,
                || {
                    saw_child_attached = child_cg.has_task(child_pid as u64);
                    parent_cg.kill_subtree().expect("ancestor kill_subtree");
                },
            )
            .expect("overlap step");
            assert!(
                saw_child_attached,
                "child must actually enter cgroup before overlapping kill_subtree fires"
            );
            assert!(
                fixture
                    .parent
                    .lock()
                    .pending_kill
                    .load(core::sync::atomic::Ordering::Acquire),
                "production kill_subtree() itself must set parent.pending_kill"
            );
            assert_eq!(step, crate::cgroup::KillSafeAttachStep::NeedWaitAndRetry);
            assert_eq!(parent_cg.kill_seq(), seq_before + 1);
            assert!(
                !child_cg.has_task(child_pid as u64),
                "overlapping kill_subtree must detach child immediately"
            );
            assert_eq!(child_cg.task_count(), 1);

            // Subsequent retry observes `parent.pending_kill` armed by the kill
            // and aborts with `ParentKilled`.
            let retry_res = crate::cgroup::attach_task_serialized_against_kill(
                child_cg_id,
                child_pid as u64,
                true,
                || {
                    fixture
                        .parent
                        .lock()
                        .pending_kill
                        .load(core::sync::atomic::Ordering::Acquire)
                },
            );
            assert_eq!(
                retry_res,
                Err(crate::cgroup::KillSafeAttachError::ParentKilled)
            );
            assert!(!child_cg.has_task(child_pid as u64));

            // Retain an external Arc to the child across rollback to prove the
            // NPROC reservation is released immediately during cleanup, not
            // delayed until the last external Arc drops.
            let retained_child = Arc::clone(&fixture.child);
            crate::process::cleanup_unscheduled_process(child_pid);
            fixture.assert_child_removed();
            assert!(!child_cg.has_task(child_pid as u64));
            assert_eq!(child_cg.task_count(), 1);
            assert_eq!(crate::process::nproc_committed_for((ns_id, 471_001)), 1);
            assert_eq!(
                crate::process::nproc_count_for((ns_id, 471_001)),
                1,
                "cgroup.kill overlap rollback (is_thread={}) must release child NPROC immediately even with retained Arc",
                is_thread
            );
            drop(retained_child);

            drop(fixture);
            cg_scope.finish_checked();
            assert_eq!(crate::process::nproc_count_for((ns_id, 471_001)), 0);
            assert_eq!(crate::process::nproc_committed_for((ns_id, 471_001)), 0);
        }

        // R2-C5: Injected-panic regression proving `CgroupRollbackScope` detaches
        // a tentatively attached child and cleanly deletes BOTH cgroups if the
        // hook panics mid-attachment.
        extern crate std;
        let mut leaked_ids = (0u64, 0u64);
        let unwind_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut cg_scope = CgroupRollbackScope::new();
            let parent_cg = cg_scope.create(0);
            let child_cg = cg_scope.create(parent_cg.id());
            leaked_ids = (parent_cg.id(), child_cg.id());
            let fixture = crate::process::child_creation_test_support::Fixture::new();
            let (parent_pid, child_pid) = fixture.pids();
            cg_scope.attach(&child_cg, parent_pid as u64);
            cg_scope.track_tentative_attach(child_cg.id(), child_pid as u64);
            let _ = crate::cgroup::try_attach_once_against_kill_with_hook(
                child_cg.id(),
                child_pid as u64,
                true,
                || {
                    assert!(child_cg.has_task(child_pid as u64));
                    panic!("injected mid-attach panic");
                },
            );
        }));
        let err = unwind_res.expect_err("injected panic must unwind");
        let msg = err.downcast_ref::<&str>().copied().or_else(|| {
            err.downcast_ref::<alloc::string::String>()
                .map(|s| s.as_str())
        });
        if msg != Some("injected mid-attach panic") {
            std::panic::resume_unwind(err);
        }
        assert!(
            crate::cgroup::lookup_cgroup(leaked_ids.1).is_none(),
            "child cgroup must be cleanly removed on mid-attach panic unwind"
        );
        assert!(
            crate::cgroup::lookup_cgroup(leaked_ids.0).is_none(),
            "parent cgroup must be cleanly removed on mid-attach panic unwind"
        );
    }

    #[test]
    fn wait_reap_core_restores_ready_before_publish_for_all_events() {
        mm::publish_heap_budgets();
        let _cpu_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();

        let (parent_pid, child_pid, parent, child) = {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let base = (4096..6144)
                .step_by(2)
                .find(|base| (*base..*base + 2).all(|p| table.get(p).is_none_or(Option::is_none)))
                .expect("unused wait-publish fixture slots");
            let parent = crate::process::Process::try_new_pcb(
                base,
                0,
                crate::process::ProcessNameSnapshot::from_parts("wait-pub-p", ""),
                120,
            )
            .expect("parent pcb");
            let child = crate::process::Process::try_new_pcb(
                base + 1,
                base,
                crate::process::ProcessNameSnapshot::from_parts("wait-pub-c", ""),
                120,
            )
            .expect("child pcb");
            {
                let root_ns = crate::pid_namespace::ROOT_PID_NAMESPACE.clone();
                let mut p = parent.lock();
                p.pid_ns_chain.try_reserve(1).unwrap();
                p.pid_ns_chain
                    .push_reserved(crate::pid_namespace::PidNamespaceMembership {
                        ns: root_ns.clone(),
                        pid: base,
                    })
                    .unwrap();
                p.children.try_reserve_exact(1).unwrap();
                p.children.push_reserved(base + 1).unwrap();
                p.enter_running_at(0);
                drop(p);
                let mut c = child.lock();
                c.pid_ns_chain.try_reserve(1).unwrap();
                c.pid_ns_chain
                    .push_reserved(crate::pid_namespace::PidNamespaceMembership {
                        ns: root_ns,
                        pid: base + 1,
                    })
                    .unwrap();
            }
            if table.len() < base + 2 {
                let missing = base + 2 - table.len();
                table.try_reserve_exact(missing).unwrap();
                while table.len() < base + 2 {
                    table.push_reserved(None).unwrap();
                }
            }
            table[base] = Some(parent.clone());
            table[base + 1] = Some(child.clone());
            (base, base + 1, parent, child)
        };

        struct Cleanup {
            prev_pid: Option<ProcessId>,
            parent_pid: ProcessId,
            child_pid: ProcessId,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.prev_pid);
                let mut table = crate::process::PROCESS_TABLE.lock();
                if let Some(slot) = table.get_mut(self.parent_pid) {
                    *slot = None;
                }
                if let Some(slot) = table.get_mut(self.child_pid) {
                    *slot = None;
                }
            }
        }
        let _cleanup = Cleanup {
            prev_pid: current_pid(),
            parent_pid,
            child_pid,
        };
        crate::process::set_current_pid(Some(parent_pid));

        let assert_not_blocked_in_publish = |parent_arc: &ProcessArc| {
            let p = parent_arc.lock();
            assert_ne!(
                p.state,
                ProcessState::Blocked,
                "parent must not be Blocked while publish() copies to userspace"
            );
            assert_eq!(
                p.waiting_child, None,
                "waiting_child must be cleared before publish() runs"
            );
        };

        // 1. Exit event (WaitEventKind::Exited)
        {
            let mut c = child.lock();
            c.state = ProcessState::Zombie;
            c.exit_code = Some(42);
            c.teardown_done
                .store(true, core::sync::atomic::Ordering::Release);
        }
        let mut saw_exit = false;
        let out = wait_reap_core_opts(
            WaitTarget::Any,
            WaitOptions {
                exited: true,
                stopped: false,
                continued: false,
                nohang: false,
                nowait: true,
                clone_filter: WaitCloneFilter::All,
                no_thread: false,
                need_rusage: false,
            },
            |outcome| {
                assert_not_blocked_in_publish(&parent);
                assert_eq!(outcome.event, WaitEventKind::Exited(42));
                saw_exit = true;
                Ok(())
            },
            Some(parent.clone()),
        )
        .expect("exit wait")
        .expect("exit outcome");
        assert!(saw_exit);
        assert_eq!(out.global_pid, child_pid);

        // EFAULT from publish() must also leave parent Ready with waiting_child == None.
        let err = wait_reap_core_opts(
            WaitTarget::Any,
            WaitOptions {
                exited: true,
                stopped: false,
                continued: false,
                nohang: false,
                nowait: true,
                clone_filter: WaitCloneFilter::All,
                no_thread: false,
                need_rusage: false,
            },
            |_outcome| {
                assert_not_blocked_in_publish(&parent);
                Err(SyscallError::EFAULT)
            },
            Some(parent.clone()),
        );
        assert_eq!(err.err(), Some(SyscallError::EFAULT));
        assert_not_blocked_in_publish(&parent);

        // 2. Stopped event (WaitEventKind::Stopped)
        {
            let mut c = child.lock();
            c.state = ProcessState::Stopped;
            c.exit_code = None;
            c.thread_group
                .record_stop_event(crate::signal::Signal::SIGSTOP.as_u8());
        }
        let mut saw_stop = false;
        let _ = wait_reap_core_opts(
            WaitTarget::Any,
            WaitOptions {
                exited: false,
                stopped: true,
                continued: false,
                nohang: false,
                nowait: true,
                clone_filter: WaitCloneFilter::All,
                no_thread: false,
                need_rusage: false,
            },
            |outcome| {
                assert_not_blocked_in_publish(&parent);
                assert_eq!(
                    outcome.event,
                    WaitEventKind::Stopped(crate::signal::Signal::SIGSTOP.as_u8())
                );
                saw_stop = true;
                Ok(())
            },
            Some(parent.clone()),
        )
        .expect("stop wait")
        .expect("stop outcome");
        assert!(saw_stop);

        // 3. Continued event (WaitEventKind::Continued)
        {
            let mut c = child.lock();
            c.state = ProcessState::Ready;
            c.thread_group.record_continue_event();
        }
        let mut saw_cont = false;
        let _ = wait_reap_core_opts(
            WaitTarget::Any,
            WaitOptions {
                exited: false,
                stopped: false,
                continued: true,
                nohang: false,
                nowait: true,
                clone_filter: WaitCloneFilter::All,
                no_thread: false,
                need_rusage: false,
            },
            |outcome| {
                assert_not_blocked_in_publish(&parent);
                assert_eq!(outcome.event, WaitEventKind::Continued);
                saw_cont = true;
                Ok(())
            },
            Some(parent.clone()),
        )
        .expect("continue wait")
        .expect("continue outcome");
        assert!(saw_cont);

        // 4. PtraceEvent (WaitEventKind::PtraceEvent)
        let parent_gen = parent.lock().generation;
        {
            let mut c = child.lock();
            c.state = ProcessState::Stopped;
            c.tracer_pid = Some(parent_pid);
            c.tracer_generation = parent_gen;
            c.ptrace_stopped = true;
            c.ptrace_stop_pending = true;
            c.ptrace_stop_sig = crate::signal::Signal::SIGTRAP.as_u8();
            c.ptrace_stop_event_code = 1;
        }
        let mut saw_ptrace_ev = false;
        let _ = wait_reap_core_opts(
            WaitTarget::Any,
            WaitOptions {
                exited: false,
                stopped: true,
                continued: false,
                nohang: false,
                nowait: true,
                clone_filter: WaitCloneFilter::All,
                no_thread: false,
                need_rusage: false,
            },
            |outcome| {
                assert_not_blocked_in_publish(&parent);
                assert_eq!(
                    outcome.event,
                    WaitEventKind::PtraceEvent {
                        sig: crate::signal::Signal::SIGTRAP.as_u8(),
                        event: 1,
                    }
                );
                saw_ptrace_ev = true;
                Ok(())
            },
            Some(parent.clone()),
        )
        .expect("ptrace event wait")
        .expect("ptrace event outcome");
        assert!(saw_ptrace_ev);

        // 5. Cached ptrace exit report
        {
            let mut p = parent.lock();
            p.ptrace_exit_reports.try_reserve(1).unwrap();
            p.ptrace_exit_reports
                .try_push(crate::process::PtraceExitReport {
                    global_pid: child_pid,
                    tracee_generation: child.lock().generation,
                    view_pid: child_pid,
                    pgid: parent_pid,
                    view_pgid: parent_pid,
                    exit_code: 7,
                    term_sig: 0,
                    core_dumped: false,
                    host_uid: Some(0),
                    user_ticks: 1,
                    sys_ticks: 0,
                    maxrss_kb: 0,
                    claimed: false,
                })
                .unwrap();
        }
        let mut saw_cached = false;
        let _ = wait_reap_core_opts(
            WaitTarget::Any,
            WaitOptions {
                exited: true,
                stopped: false,
                continued: false,
                nohang: false,
                nowait: true,
                clone_filter: WaitCloneFilter::All,
                no_thread: false,
                need_rusage: false,
            },
            |outcome| {
                assert_not_blocked_in_publish(&parent);
                assert_eq!(outcome.event, WaitEventKind::Exited(7));
                saw_cached = true;
                Ok(())
            },
            Some(parent.clone()),
        )
        .expect("cached ptrace exit wait")
        .expect("cached ptrace exit outcome");
        assert!(saw_cached);
    }

    #[test]
    fn failed_clone_thread_cleanup_preserves_console_and_hangup_clears_session_ctty() {
        mm::publish_heap_budgets();
        let _cpu_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();

        let (leader_pid, thread_pid, child_pid, leader, child) = {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let base = (256..512)
                .step_by(4)
                .find(|&b| (b..b + 3).all(|p| table.get(p).is_none_or(Option::is_none)))
                .expect("unused console ctty fixture slots");
            let leader = crate::process::Process::try_new_pcb(
                base,
                1,
                crate::process::ProcessNameSnapshot::from_parts("ctty-leader", ""),
                120,
            )
            .expect("leader pcb");
            let thread = crate::process::Process::try_new_pcb(
                base + 1,
                1,
                crate::process::ProcessNameSnapshot::from_parts("ctty-thread", ""),
                120,
            )
            .expect("thread pcb");
            let child = crate::process::Process::try_new_pcb(
                base + 2,
                base,
                crate::process::ProcessNameSnapshot::from_parts("ctty-child", ""),
                120,
            )
            .expect("child pcb");

            let leader_tg = Arc::clone(&leader.lock().thread_group);
            let session_job = crate::process::JobGroup::new_session(base);
            leader_tg.set_job(session_job);
            leader_tg.set_has_ctty(true);
            leader_tg.join_locked();
            {
                let mut t = thread.lock();
                t.tgid = base;
                t.thread_group = Arc::clone(&leader_tg);
                t.group_live = false;
            }
            {
                let c = child.lock();
                c.thread_group.inherit_job_control(&leader_tg);
                assert!(c.thread_group.has_console_ctty());
            }

            if table.len() < base + 3 {
                let missing = base + 3 - table.len();
                table.try_reserve_exact(missing).unwrap();
                while table.len() < base + 3 {
                    table.push_reserved(None).unwrap();
                }
            }
            table[base] = Some(leader.clone());
            table[base + 1] = Some(thread);
            table[base + 2] = Some(child.clone());
            (base, base + 1, base + 2, leader, child)
        };

        let session_job = leader.lock().thread_group.job();
        struct Cleanup {
            leader_pid: ProcessId,
            thread_pid: ProcessId,
            child_pid: ProcessId,
            session_job: crate::process::JobGroup,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = crate::process::console_tty_release_session(self.session_job);
                let mut table = crate::process::PROCESS_TABLE.lock();
                for pid in [self.leader_pid, self.thread_pid, self.child_pid] {
                    if let Some(slot) = table.get_mut(pid) {
                        *slot = None;
                    }
                }
            }
        }
        let _cleanup = Cleanup {
            leader_pid,
            thread_pid,
            child_pid,
            session_job,
        };

        assert!(crate::process::console_tty_attach(session_job, true, true).is_ok());

        // B1 regression: rolling back an unscheduled CLONE_THREAD child must
        // NOT detach CONSOLE_TTY from the surviving session leader.
        crate::process::cleanup_unscheduled_process(thread_pid);
        assert_eq!(
            crate::process::console_tty_get_sid(session_job, true),
            Ok(leader_pid)
        );
        assert!(leader.lock().thread_group.has_console_ctty());

        // B5 regression: session-leader console hangup clears CTTY_CONSOLE on
        // surviving session members, while aborting if the session concurrently
        // re-attached to CONSOLE_TTY.
        assert!(crate::process::console_tty_release_session_for_hangup(session_job).is_some());
        // Simulate concurrent TIOCSCTTY reattach before clear_session_console_ctty runs.
        assert!(crate::process::console_tty_attach(session_job, true, true).is_ok());
        crate::process::clear_session_console_ctty(session_job);
        assert!(leader.lock().thread_group.has_console_ctty());
        assert!(child.lock().thread_group.has_console_ctty());

        // When console remains detached, clear_session_console_ctty clears all members.
        assert!(crate::process::console_tty_release_session_for_hangup(session_job).is_some());
        crate::process::clear_session_console_ctty(session_job);
        assert!(!leader.lock().thread_group.has_console_ctty());
        assert!(!child.lock().thread_group.has_console_ctty());
    }

    #[test]
    fn nested_pid_ns_wait_pgid_rejects_nonleader_and_handles_reaped_gt32_and_sibling() {
        mm::publish_heap_budgets();
        let _cpu_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();

        let ns = crate::pid_namespace::PidNamespace::new_child(
            crate::pid_namespace::ROOT_PID_NAMESPACE.clone(),
        )
        .expect("nested pid namespace");
        let ns_id = ns.id().raw();

        let total_slots = 40usize;
        let base = {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let b = (512..900)
                .step_by(total_slots)
                .find(|&start| {
                    (start..start + total_slots).all(|p| table.get(p).is_none_or(Option::is_none))
                })
                .expect("unused nested-pgid wait slots");
            if table.len() < b + total_slots {
                let missing = b + total_slots - table.len();
                table.try_reserve_exact(missing).unwrap();
                while table.len() < b + total_slots {
                    table.push_reserved(None).unwrap();
                }
            }
            b
        };

        struct Cleanup {
            prev_pid: Option<ProcessId>,
            base: ProcessId,
            count: usize,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.prev_pid);
                let mut table = crate::process::PROCESS_TABLE.lock();
                for pid in self.base..self.base + self.count {
                    if let Some(slot) = table.get_mut(pid) {
                        *slot = None;
                    }
                }
            }
        }
        let _cleanup = Cleanup {
            prev_pid: current_pid(),
            base,
            count: total_slots,
        };

        let parent_pid = base;
        let sibling_pid = base + 1;
        let nonleader_pid = base + 2;
        let reaped_member_pid = base + 3;
        let filler_start = base + 4; // 32 fillers (indices 0..31)
        let child33_pid = filler_start + 32; // index 34 (> 32 children!)

        let parent = crate::process::Process::try_new_pcb(
            parent_pid,
            0,
            crate::process::ProcessNameSnapshot::from_parts("pg-parent", ""),
            120,
        )
        .expect("parent");
        let sibling = crate::process::Process::try_new_pcb(
            sibling_pid,
            0,
            crate::process::ProcessNameSnapshot::from_parts("pg-sibling", ""),
            120,
        )
        .expect("sibling");
        let parent_tg = Arc::clone(&parent.lock().thread_group);
        let parent_session = crate::process::JobGroup::new_session(parent_pid);
        let parent_ns_id = crate::pid_namespace::PgidNsIdentity::from_exit_identity(
            crate::pid_namespace::ExitPidIdentity::capture([(0, parent_pid), (ns_id, 1)]),
        );
        parent_tg.set_job_with_pgid_identity(parent_session, parent_ns_id);
        parent_tg.join_locked();

        let attach_ns = |proc: &ProcessArc, global: ProcessId, local: ProcessId, detached: bool| {
            let mut p = proc.lock();
            if detached {
                p.set_exit_pid_identity_for_test(crate::pid_namespace::ExitPidIdentity::capture([
                    (0, global),
                    (ns_id, local),
                ]));
            } else {
                p.pid_ns_chain.try_reserve(2).unwrap();
                p.pid_ns_chain
                    .push_reserved(crate::pid_namespace::PidNamespaceMembership {
                        ns: crate::pid_namespace::ROOT_PID_NAMESPACE.clone(),
                        pid: global,
                    })
                    .unwrap();
                p.pid_ns_chain
                    .push_reserved(crate::pid_namespace::PidNamespaceMembership {
                        ns: ns.clone(),
                        pid: local,
                    })
                    .unwrap();
            }
        };

        attach_ns(&parent, parent_pid, 1, false);
        attach_ns(&sibling, sibling_pid, 2, false);
        {
            let mut s = sibling.lock();
            s.tgid = parent_pid;
            s.thread_group = Arc::clone(&parent_tg);
            s.enter_running_at(0);
        }
        parent.lock().enter_running_at(0);

        // B2 fixture: child with local PID 7 belonging to group 5 (NOT group 7), detached zombie.
        let nonleader = crate::process::Process::try_new_pcb(
            nonleader_pid,
            parent_pid,
            crate::process::ProcessNameSnapshot::from_parts("pg-nonleader", ""),
            120,
        )
        .expect("nonleader");
        attach_ns(&nonleader, nonleader_pid, 7, true);
        {
            let mut c = nonleader.lock();
            let grp5_id = crate::pid_namespace::PgidNsIdentity::from_exit_identity(
                crate::pid_namespace::ExitPidIdentity::capture([(0, base + 99), (ns_id, 5)]),
            );
            c.thread_group
                .set_job_with_pgid_identity(parent_session.new_group(base + 99), grp5_id);
            c.state = ProcessState::Zombie;
            c.exit_code = Some(11);
            c.teardown_done
                .store(true, core::sync::atomic::Ordering::Release);
        }

        // B4a/B4b fixture: surviving zombie member of local PGID 50 whose leader was already reaped.
        let reaped_member = crate::process::Process::try_new_pcb(
            reaped_member_pid,
            parent_pid,
            crate::process::ProcessNameSnapshot::from_parts("pg-member", ""),
            120,
        )
        .expect("reaped_member");
        attach_ns(&reaped_member, reaped_member_pid, 51, true);
        {
            let mut c = reaped_member.lock();
            let grp50_id = crate::pid_namespace::PgidNsIdentity::from_exit_identity(
                crate::pid_namespace::ExitPidIdentity::capture([(0, base + 150), (ns_id, 50)]),
            );
            c.thread_group
                .set_job_with_pgid_identity(parent_session.new_group(base + 150), grp50_id);
            c.state = ProcessState::Zombie;
            c.exit_code = Some(22);
            c.teardown_done
                .store(true, core::sync::atomic::Ordering::Release);
        }

        // B3 fixture: 32 filler child entries in parent's group (sharing one PCB
        // to stay well within hosted CoreProcess heap budgets) + 33rd child as
        // detached zombie leader of PGID 40 past index 31.
        let filler = crate::process::Process::try_new_pcb(
            filler_start,
            parent_pid,
            crate::process::ProcessNameSnapshot::from_parts("pg-filler", ""),
            120,
        )
        .expect("filler");
        attach_ns(&filler, filler_start, 100, false);
        filler.lock().thread_group.inherit_job_control(&parent_tg);
        let child33 = crate::process::Process::try_new_pcb(
            child33_pid,
            parent_pid,
            crate::process::ProcessNameSnapshot::from_parts("pg-child33", ""),
            120,
        )
        .expect("child33");
        attach_ns(&child33, child33_pid, 40, true);
        {
            let mut c = child33.lock();
            let grp40_id = crate::pid_namespace::PgidNsIdentity::from_exit_identity(
                crate::pid_namespace::ExitPidIdentity::capture([(0, child33_pid), (ns_id, 40)]),
            );
            c.thread_group
                .set_job_with_pgid_identity(parent_session.new_group(child33_pid), grp40_id);
            c.state = ProcessState::Zombie;
            c.exit_code = Some(33);
            c.teardown_done
                .store(true, core::sync::atomic::Ordering::Release);
        }

        {
            let mut p = parent.lock();
            p.children.try_reserve_exact(35).unwrap();
            p.children.push_reserved(nonleader_pid).unwrap();
            p.children.push_reserved(reaped_member_pid).unwrap();
            for i in 0..32usize {
                p.children.push_reserved(filler_start + i).unwrap();
            }
            p.children.push_reserved(child33_pid).unwrap();
        }
        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            table[parent_pid] = Some(parent.clone());
            table[sibling_pid] = Some(sibling.clone());
            table[nonleader_pid] = Some(nonleader.clone());
            table[reaped_member_pid] = Some(reaped_member.clone());
            for i in 0..32usize {
                table[filler_start + i] = Some(filler.clone());
            }
            table[child33_pid] = Some(child33.clone());
        }

        let opts = WaitOptions {
            exited: true,
            stopped: false,
            continued: false,
            nohang: true,
            nowait: true,
            clone_filter: WaitCloneFilter::All,
            no_thread: false,
            need_rusage: false,
        };

        // B2: non-leader child with local PID 7 (in PGID 5) must NOT match LocalPgid(7).
        crate::process::set_current_pid(Some(parent_pid));
        assert_eq!(
            wait_reap_core_opts(
                WaitTarget::LocalPgid(7),
                opts,
                |_| Ok(()),
                Some(parent.clone())
            )
            .err(),
            Some(SyscallError::ECHILD)
        );

        // B3: 33rd child (>32 children) as detached zombie leader of PGID 40 MUST match.
        let out33 = wait_reap_core_opts(
            WaitTarget::LocalPgid(40),
            opts,
            |_| Ok(()),
            Some(parent.clone()),
        )
        .expect("wait 33rd child pgid")
        .expect("33rd child outcome");
        assert_eq!(out33.global_pid, child33_pid);
        assert_eq!(out33.view_pid, 40);
        assert_eq!(out33.event, WaitEventKind::Exited(33));

        // B4a: surviving zombie member of PGID 50 after leader reap MUST match.
        let out50 = wait_reap_core_opts(
            WaitTarget::LocalPgid(50),
            opts,
            |_| Ok(()),
            Some(parent.clone()),
        )
        .expect("wait reaped-leader pgid")
        .expect("reaped-leader member outcome");
        assert_eq!(out50.global_pid, reaped_member_pid);
        assert_eq!(out50.view_pid, 51);
        assert_eq!(out50.event, WaitEventKind::Exited(22));

        // B4b: sibling thread (with empty own `children`) MUST match parent's child by LocalPgid(50).
        crate::process::set_current_pid(Some(sibling_pid));
        let out_sib = wait_reap_core_opts(
            WaitTarget::LocalPgid(50),
            opts,
            |_| Ok(()),
            Some(sibling.clone()),
        )
        .expect("sibling wait pgid")
        .expect("sibling wait outcome");
        assert_eq!(out_sib.global_pid, reaped_member_pid);
        assert_eq!(out_sib.view_pid, 51);

        // B5: joining a surviving process group by namespace-local PGID after
        // its leader exited and was reaped MUST succeed via preserved identity,
        // even when local PID 60 has since been reused by an unrelated nonleader.
        let survivor_pid = filler_start + 29;
        let joiner_pid = filler_start + 30;
        let reuser_pid = filler_start + 31;
        let survivor = crate::process::Process::try_new_pcb(
            survivor_pid,
            parent_pid,
            crate::process::ProcessNameSnapshot::from_parts("pg-survivor", ""),
            120,
        )
        .expect("survivor");
        let joiner = crate::process::Process::try_new_pcb(
            joiner_pid,
            parent_pid,
            crate::process::ProcessNameSnapshot::from_parts("pg-joiner", ""),
            120,
        )
        .expect("joiner");
        let reuser = crate::process::Process::try_new_pcb(
            reuser_pid,
            parent_pid,
            crate::process::ProcessNameSnapshot::from_parts("pg-reuser", ""),
            120,
        )
        .expect("reuser");
        attach_ns(&joiner, joiner_pid, 62, false);
        // Register live PID 1 (survivor) and live reused PID 60 (reuser, an unrelated
        // non-leader) in `ns` so `resolve_pid_in_namespace(&ns, 60) == Some(reuser_pid)`.
        let survivor_chain = crate::pid_namespace::assign_pid_chain(ns.clone(), survivor_pid)
            .expect("survivor live PID 1 mapping");
        let reuser_chain =
            crate::pid_namespace::assign_pid_chain_with_requested(ns.clone(), reuser_pid, &[60])
                .expect("reuser live PID 60 mapping");
        {
            let mut r = reuser.lock();
            r.state = ProcessState::Ready;
            r.pid_ns_chain = reuser_chain;
            r.thread_group.inherit_job_control(&parent_tg);
        }
        let reaped60_global = base + 99;
        let reaped60_id = crate::pid_namespace::PgidNsIdentity::from_exit_identity(
            crate::pid_namespace::ExitPidIdentity::capture([(0, reaped60_global), (ns_id, 60)]),
        );
        {
            let mut s = survivor.lock();
            s.state = ProcessState::Ready;
            s.pid_ns_chain = survivor_chain;
            s.thread_group
                .set_job_with_pgid_identity(parent_session.new_group(reaped60_global), reaped60_id);
        }
        {
            let mut j = joiner.lock();
            j.state = ProcessState::Ready;
            j.thread_group.inherit_job_control(&parent_tg);
        }
        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            table[survivor_pid] = Some(survivor.clone());
            table[joiner_pid] = Some(joiner.clone());
            table[reuser_pid] = Some(reuser.clone());
        }
        assert_eq!(
            crate::pid_namespace::resolve_pid_in_namespace(&ns, 60),
            Some(reuser_pid),
            "reused local PID 60 is live in ns and points to unrelated non-leader"
        );
        assert_eq!(
            setpgid_for_caller(joiner_pid, 0, 60),
            Ok(0),
            "setpgid must join surviving group in nested PID ns even if local PID 60 was reused"
        );
        assert_eq!(joiner.lock().thread_group.pgid(), reaped60_global);
        assert_eq!(joiner.lock().thread_group.pgid_in_namespace(&ns), Some(60));
        // Both implicit `setpgid(reuser, 0)` and explicit `setpgid(reuser, 60)`
        // must resolve to the SAME surviving group (`reaped60_global`) rather
        // than creating a duplicate distinct group with local PGID 60.
        assert_eq!(
            setpgid_for_caller(reuser_pid, 0, 0),
            Ok(0),
            "implicit pgid=0 for reused local PID 60 must join surviving group"
        );
        assert_eq!(reuser.lock().thread_group.pgid(), reaped60_global);
        assert_eq!(reuser.lock().thread_group.pgid_in_namespace(&ns), Some(60));
        assert_eq!(
            setpgid_for_caller(reuser_pid, 0, 60),
            Ok(0),
            "explicit pgid=60 for reused local PID 60 must preserve same surviving group"
        );
        assert_eq!(reuser.lock().thread_group.pgid(), reaped60_global);
        assert_eq!(reuser.lock().thread_group.pgid_in_namespace(&ns), Some(60));
        // Non-leader worker thread whose leader is a detached zombie (local TGID 70)
        // while the worker's own local TID (60) collides with surviving group 60:
        // implicit `setpgid(0, 0)` MUST use the leader's local TGID 70, NOT worker TID 60!
        let detached_leader_pid = filler_start + 32;
        let worker_pid = filler_start + 33;
        let detached_leader = crate::process::Process::try_new_pcb(
            detached_leader_pid,
            parent_pid,
            crate::process::ProcessNameSnapshot::from_parts("pg-dleader", ""),
            120,
        )
        .expect("detached_leader");
        let worker = crate::process::Process::try_new_pcb(
            worker_pid,
            parent_pid,
            crate::process::ProcessNameSnapshot::from_parts("pg-worker", ""),
            120,
        )
        .expect("worker");
        attach_ns(&detached_leader, detached_leader_pid, 70, true);
        attach_ns(&worker, worker_pid, 60, false);
        let worker_tg = Arc::clone(&detached_leader.lock().thread_group);
        worker_tg.inherit_job_control(&parent_tg);
        {
            let mut dl = detached_leader.lock();
            dl.state = ProcessState::Zombie;
            dl.exit_code = Some(0);
            dl.teardown_done
                .store(true, core::sync::atomic::Ordering::Release);
        }
        {
            let mut w = worker.lock();
            w.state = ProcessState::Ready;
            w.tgid = detached_leader_pid;
            w.thread_group = Arc::clone(&worker_tg);
        }
        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            table[detached_leader_pid] = Some(detached_leader.clone());
            table[worker_pid] = Some(worker.clone());
        }
        assert_eq!(
            setpgid_for_caller(worker_pid, 0, 0),
            Ok(0),
            "non-leader worker setpgid(0, 0) must use detached leader's local TGID 70, not worker TID 60"
        );
        assert_eq!(worker.lock().thread_group.pgid(), detached_leader_pid);
        assert_eq!(worker.lock().thread_group.pgid_in_namespace(&ns), Some(70));
        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            table[detached_leader_pid] = None;
            table[worker_pid] = None;
        }
        let reuser_chain_detach = core::mem::replace(
            &mut reuser.lock().pid_ns_chain,
            mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
        );
        let survivor_chain_detach = core::mem::replace(
            &mut survivor.lock().pid_ns_chain,
            mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
        );
        crate::pid_namespace::detach_pid_chain(&reuser_chain_detach, reuser_pid);
        crate::pid_namespace::detach_pid_chain(&survivor_chain_detach, survivor_pid);
        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            table[survivor_pid] = None;
            table[joiner_pid] = None;
            table[reuser_pid] = None;
        }
    }

    #[test]
    fn getpgid_getsid_and_setsid_preserve_namespace_ids_across_reap_and_pid_reuse() {
        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();

        let ns = crate::pid_namespace::PidNamespace::new_child(
            crate::pid_namespace::ROOT_PID_NAMESPACE.clone(),
        )
        .expect("child pid namespace");
        let ns_id = ns.id().raw();

        let total_slots = 7usize;
        let base = {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let b = (600..900)
                .step_by(total_slots)
                .find(|&start| {
                    (start..start + total_slots).all(|p| table.get(p).is_none_or(Option::is_none))
                })
                .expect("unused getpgid/getsid test slots");
            if table.len() < b + total_slots {
                let missing = b + total_slots - table.len();
                table.try_reserve_exact(missing).unwrap();
                while table.len() < b + total_slots {
                    table.push_reserved(None).unwrap();
                }
            }
            b
        };
        let session_leader_pid = base;
        let pgrp_leader_pid = base + 1;
        let member_pid = base + 2;
        let observer_pid = base + 3;
        let ancestor_member_pid = base + 4;
        let detached_leader_pid = base + 5;
        let detached_worker_pid = base + 6;
        // Detach `observer_pid` (namespace PID 1) last so child detach never
        // races with init teardown during drop cleanup.
        let all_slots = [
            session_leader_pid,
            pgrp_leader_pid,
            member_pid,
            ancestor_member_pid,
            detached_leader_pid,
            detached_worker_pid,
            observer_pid,
        ];

        struct FixtureGuard {
            slots: [ProcessId; 7],
            prev_current: Option<ProcessId>,
        }
        impl Drop for FixtureGuard {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.prev_current);
                let mut table = crate::process::PROCESS_TABLE.lock();
                for pid in self.slots {
                    if let Some(arc) = table.get_mut(pid).and_then(Option::take) {
                        let chain = core::mem::replace(
                            &mut arc.lock().pid_ns_chain,
                            mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                        );
                        crate::pid_namespace::detach_pid_chain(&chain, pid);
                    }
                }
            }
        }
        let _guard = FixtureGuard {
            slots: all_slots,
            prev_current: crate::process::current_pid(),
        };

        let make_proc = |pid: ProcessId, ppid: ProcessId, name: &str| {
            let arc = crate::process::Process::try_new_pcb(
                pid,
                ppid,
                crate::process::ProcessNameSnapshot::from_parts(name, ""),
                120,
            )
            .expect("fixture pcb");
            arc.lock().state = ProcessState::Ready;
            arc
        };

        let session_leader = make_proc(session_leader_pid, 0, "sid-leader");
        let pgrp_leader = make_proc(pgrp_leader_pid, session_leader_pid, "pgid-leader");
        let member = make_proc(member_pid, pgrp_leader_pid, "job-member");
        let observer = make_proc(observer_pid, session_leader_pid, "job-observer");
        let ancestor_member = make_proc(ancestor_member_pid, 0, "anc-member");

        // Assign live namespace PIDs in `ns`: first task (`observer`) becomes
        // namespace init (local PID 1) so `ns` accepts requested PIDs 10..14.
        observer.lock().pid_ns_chain =
            crate::pid_namespace::assign_pid_chain(ns.clone(), observer_pid)
                .expect("assign ns init pid 1");
        for (arc, global, local) in [
            (&session_leader, session_leader_pid, 10),
            (&pgrp_leader, pgrp_leader_pid, 11),
            (&member, member_pid, 12),
            (&ancestor_member, ancestor_member_pid, 14),
        ] {
            let chain =
                crate::pid_namespace::assign_pid_chain_with_requested(ns.clone(), global, &[local])
                    .expect("assign ns pid");
            arc.lock().pid_ns_chain = chain;
        }

        // Session leader starts session 10; pgrp_leader inherits session 10 and
        // forms group 11; member inherits (pgid=11, sid=10).
        let sid_id = session_leader
            .lock()
            .try_capture_pid_ns_identity()
            .expect("sid identity");
        let session_job = crate::process::JobGroup::new_session(session_leader_pid);
        session_leader
            .lock()
            .thread_group
            .set_job_with_pgid_identity(session_job, sid_id);
        let session_tg = Arc::clone(&session_leader.lock().thread_group);

        pgrp_leader
            .lock()
            .thread_group
            .inherit_job_control(&session_tg);
        let pgid_id = pgrp_leader
            .lock()
            .try_capture_pid_ns_identity()
            .expect("pgid identity");
        pgrp_leader
            .lock()
            .thread_group
            .set_job_with_pgid_identity(session_job.new_group(pgrp_leader_pid), pgid_id);
        let pgrp_tg = Arc::clone(&pgrp_leader.lock().thread_group);

        member.lock().thread_group.inherit_job_control(&pgrp_tg);
        observer
            .lock()
            .thread_group
            .inherit_job_control(&session_tg);
        // Ancestor job originates outside `ns` (empty nested namespace paths).
        ancestor_member
            .lock()
            .thread_group
            .set_job_with_pgid_identity(
                crate::process::JobGroup::new_session(42),
                crate::pid_namespace::PgidNsIdentity::empty(),
            );

        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            table[session_leader_pid] = Some(session_leader.clone());
            table[pgrp_leader_pid] = Some(pgrp_leader.clone());
            table[member_pid] = Some(member.clone());
            table[observer_pid] = Some(observer.clone());
            table[ancestor_member_pid] = Some(ancestor_member.clone());
        }

        // 1. Live leaders: self and peer queries return (11, 10).
        crate::process::set_current_pid(Some(member_pid));
        assert_eq!(sys_getpgid(0, None), Ok(11));
        assert_eq!(sys_getpgrp(None), Ok(11));
        assert_eq!(sys_getsid(0, None), Ok(10));
        crate::process::set_current_pid(Some(observer_pid));
        assert_eq!(sys_getpgid(12, None), Ok(11));
        assert_eq!(sys_getsid(12, None), Ok(10));
        assert_eq!(sys_getpgid(14, None), Ok(0));
        assert_eq!(sys_getsid(14, None), Ok(0));

        // 2. Reap both session_leader and pgrp_leader and detach them from `ns`.
        for (arc, pid) in [
            (&session_leader, session_leader_pid),
            (&pgrp_leader, pgrp_leader_pid),
        ] {
            let chain = core::mem::replace(
                &mut arc.lock().pid_ns_chain,
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            );
            crate::pid_namespace::detach_pid_chain(&chain, pid);
            crate::process::PROCESS_TABLE.lock()[pid] = None;
        }
        assert_eq!(ns.lookup_ns_pid(session_leader_pid), None);
        assert_eq!(ns.lookup_ns_pid(pgrp_leader_pid), None);

        // Surviving member MUST still report (pgid=11, sid=10), matching #836 procfs.
        crate::process::set_current_pid(Some(member_pid));
        assert_eq!(sys_getpgid(0, None), Ok(11));
        assert_eq!(sys_getsid(0, None), Ok(10));
        crate::process::set_current_pid(Some(observer_pid));
        assert_eq!(sys_getpgid(12, None), Ok(11));
        assert_eq!(sys_getsid(12, None), Ok(10));

        // 3. Reuse BOTH global PIDs in `ns` under unrelated local PIDs (77, 88).
        let reused_sid = make_proc(session_leader_pid, 0, "reused-sid");
        let reused_pgid = make_proc(pgrp_leader_pid, 0, "reused-pgid");
        reused_sid.lock().pid_ns_chain = crate::pid_namespace::assign_pid_chain_with_requested(
            ns.clone(),
            session_leader_pid,
            &[77],
        )
        .expect("reuse global sid pid with local 77");
        reused_pgid.lock().pid_ns_chain = crate::pid_namespace::assign_pid_chain_with_requested(
            ns.clone(),
            pgrp_leader_pid,
            &[88],
        )
        .expect("reuse global pgid pid with local 88");
        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            table[session_leader_pid] = Some(reused_sid);
            table[pgrp_leader_pid] = Some(reused_pgid);
        }
        assert_eq!(ns.lookup_ns_pid(session_leader_pid), Some(77));
        assert_eq!(ns.lookup_ns_pid(pgrp_leader_pid), Some(88));

        // Reused global PIDs MUST NOT corrupt `getpgid` / `getsid`.
        crate::process::set_current_pid(Some(member_pid));
        assert_eq!(sys_getpgid(0, None), Ok(11));
        assert_eq!(sys_getsid(0, None), Ok(10));
        crate::process::set_current_pid(Some(observer_pid));
        assert_eq!(sys_getpgid(12, None), Ok(11));
        assert_eq!(sys_getsid(12, None), Ok(10));

        // 4. Non-leader worker whose leader is a detached zombie (local TGID 70)
        // calling `setsid()` must return 70 (matching `getsid(0)`), not 0.
        let detached_leader = make_proc(detached_leader_pid, 0, "det-leader");
        let detached_worker = make_proc(detached_worker_pid, 0, "det-worker");
        {
            let mut dl = detached_leader.lock();
            dl.state = ProcessState::Zombie;
            dl.exit_code = Some(0);
            dl.teardown_done
                .store(true, core::sync::atomic::Ordering::Release);
            dl.set_exit_pid_identity_for_test(crate::pid_namespace::ExitPidIdentity::capture([
                (0, detached_leader_pid),
                (ns_id, 70),
            ]));
        }
        let detached_tg = Arc::clone(&detached_leader.lock().thread_group);
        detached_tg.inherit_job_control(&session_tg);
        {
            let chain = crate::pid_namespace::assign_pid_chain_with_requested(
                ns.clone(),
                detached_worker_pid,
                &[71],
            )
            .expect("worker ns pid");
            let mut w = detached_worker.lock();
            w.tgid = detached_leader_pid;
            w.thread_group = Arc::clone(&detached_tg);
            w.pid_ns_chain = chain;
        }
        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            table[detached_leader_pid] = Some(detached_leader);
            table[detached_worker_pid] = Some(detached_worker);
        }
        assert_eq!(ns.lookup_ns_pid(detached_leader_pid), None);
        crate::process::set_current_pid(Some(detached_worker_pid));
        assert_eq!(sys_setsid(), Ok(70));
        assert_eq!(sys_getsid(0, None), Ok(70));
        assert_eq!(sys_getpgid(0, None), Ok(70));

        // 5. Simulate concurrent global PID reuse between `resolve_pid_in_namespace`
        // and locking the target PCB: `ns` maps local PID 12 -> `member_pid`, but
        // `PROCESS_TABLE[member_pid]` now holds an unrelated task not carrying
        // `(ns, 12)` in its `pid_ns_chain`. Both `getpgid(12)` and `getsid(12)`
        // must fail closed with `ESRCH`.
        let stale_member_chain = core::mem::replace(
            &mut member.lock().pid_ns_chain,
            mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
        );
        let recycled_target = make_proc(member_pid, 0, "recycled-target");
        crate::process::PROCESS_TABLE.lock()[member_pid] = Some(recycled_target);
        assert_eq!(
            crate::pid_namespace::resolve_pid_in_namespace(&ns, 12),
            Some(member_pid)
        );
        crate::process::set_current_pid(Some(observer_pid));
        assert_eq!(sys_getpgid(12, None), Err(SyscallError::ESRCH));
        assert_eq!(sys_getsid(12, None), Err(SyscallError::ESRCH));
        // Restore original chain on `member` so `FixtureGuard` detaches cleanly.
        member.lock().pid_ns_chain = stale_member_chain;
        crate::process::PROCESS_TABLE.lock()[member_pid] = Some(member);
    }

    #[test]
    fn kc_syscall_core_11_setregid_setresgid_and_capset_use_dedicated_lsm_hooks() {
        extern crate std;
        use crate::process::{Process, ProcessNameSnapshot};

        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        lsm::init();

        std::thread_local! {
            static UID_HOOK_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
            static GID_HOOK_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
            static CAPSET_HOOK_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
            static LAST_GIDS: core::cell::Cell<(u32, u32, u32)> =
                const { core::cell::Cell::new((0, 0, 0)) };
            static LAST_CAPS: core::cell::Cell<(u64, u64, u64)> =
                const { core::cell::Cell::new((0, 0, 0)) };
        }

        struct Audit450Policy;
        impl lsm::LsmPolicy for Audit450Policy {
            fn name(&self) -> &'static str {
                "audit-450-gid-capset-policy"
            }

            fn task_setresuid(
                &self,
                _task: &lsm::ProcessCtx,
                _ruid: u32,
                _euid: u32,
                _suid: u32,
            ) -> lsm::LsmResult {
                UID_HOOK_CALLS.with(|c| c.set(c.get() + 1));
                Ok(())
            }

            fn task_setresgid(
                &self,
                _task: &lsm::ProcessCtx,
                rgid: u32,
                egid: u32,
                sgid: u32,
            ) -> lsm::LsmResult {
                GID_HOOK_CALLS.with(|c| c.set(c.get() + 1));
                LAST_GIDS.with(|g| g.set((rgid, egid, sgid)));
                Err(lsm::LsmError::Denied)
            }

            fn task_capset(
                &self,
                _task: &lsm::ProcessCtx,
                effective: u64,
                permitted: u64,
                inheritable: u64,
            ) -> lsm::LsmResult {
                CAPSET_HOOK_CALLS.with(|c| c.set(c.get() + 1));
                LAST_CAPS.with(|v| v.set((effective, permitted, inheritable)));
                Err(lsm::LsmError::Denied)
            }
        }

        static AUDIT_POLICY: Audit450Policy = Audit450Policy;

        let pid = {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let slot = (920..1024)
                .find(|&p| table.get(p).is_none_or(Option::is_none))
                .expect("unused pid slot");
            if table.len() <= slot {
                let missing = slot + 1 - table.len();
                table.try_reserve_exact(missing).unwrap();
                while table.len() <= slot {
                    table.push_reserved(None).unwrap();
                }
            }
            let proc_arc = Process::try_new_pcb(
                slot,
                0,
                ProcessNameSnapshot::from_parts("lsm-gid-cap", ""),
                120,
            )
            .expect("pcb");
            {
                let p = proc_arc.lock();
                let creds = p.shared_credentials();
                creds
                    .mutate(|c| {
                        c.uid = 0;
                        c.euid = 0;
                        c.gid = 1000;
                        c.egid = 1000;
                        c.sgid = 1000;
                        c.cap_effective = 0x3;
                        c.cap_permitted = 0x3;
                        c.cap_inheritable = 0;
                        Ok(crate::process::CredentialMutation::Changed(()))
                    })
                    .unwrap();
            }
            table[slot] = Some(proc_arc);
            slot
        };

        struct Cleanup {
            prev_pid: Option<ProcessId>,
            prev_cr3: u64,
            prev_boot_cr3: u64,
            pid: ProcessId,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                lsm::init();
                mm::tlb_shootdown::track_cr3_switch(self.prev_cr3);
                crate::process::swap_boot_cr3_phys_for_test(self.prev_boot_cr3);
                crate::process::set_current_pid(self.prev_pid);
                let mut table = crate::process::PROCESS_TABLE.lock();
                if let Some(slot) = table.get_mut(self.pid) {
                    *slot = None;
                }
            }
        }
        let _cleanup = Cleanup {
            prev_pid: current_pid(),
            prev_cr3: mm::tlb_shootdown::current_cpu_cr3(),
            prev_boot_cr3: crate::process::swap_boot_cr3_phys_for_test(0x1000_0000),
            pid,
        };
        mm::tlb_shootdown::track_cr3_switch(0x2000_0000);
        crate::register_lsm_providers();

        crate::process::set_current_pid(Some(pid));
        UID_HOOK_CALLS.with(|c| c.set(0));
        GID_HOOK_CALLS.with(|c| c.set(0));
        CAPSET_HOOK_CALLS.with(|c| c.set(0));
        lsm::set_policy(&AUDIT_POLICY);

        // setregid MUST invoke task_setresgid (NOT task_setresuid) and deny.
        assert_eq!(sys_setregid(2000, 2001), Err(SyscallError::EPERM));
        assert_eq!(UID_HOOK_CALLS.with(|c| c.get()), 0);
        assert_eq!(GID_HOOK_CALLS.with(|c| c.get()), 1);
        assert_eq!(LAST_GIDS.with(|g| g.get()), (2000, 2001, u32::MAX));

        // setresgid MUST invoke task_setresgid (NOT task_setresuid) and deny.
        assert_eq!(sys_setresgid(3000, 3001, 3002), Err(SyscallError::EPERM));
        assert_eq!(UID_HOOK_CALLS.with(|c| c.get()), 0);
        assert_eq!(GID_HOOK_CALLS.with(|c| c.get()), 2);
        assert_eq!(LAST_GIDS.with(|g| g.get()), (3000, 3001, 3002));

        // capset MUST invoke task_capset and deny without altering capability sets.
        let mut hdr = [0u8; CAP_HEADER_SIZE];
        hdr[0..4].copy_from_slice(&LINUX_CAPABILITY_VERSION_3.to_ne_bytes());
        hdr[4..8].copy_from_slice(&0i32.to_ne_bytes());
        let mut data = [0u8; CAP_DATA_SIZE * 2];
        data[0..4].copy_from_slice(&1u32.to_ne_bytes()); // effective = 1
        data[4..8].copy_from_slice(&1u32.to_ne_bytes()); // permitted = 1
        data[8..12].copy_from_slice(&0u32.to_ne_bytes()); // inheritable = 0
        assert_eq!(
            sys_capset(hdr.as_ptr(), data.as_ptr()),
            Err(SyscallError::EPERM)
        );
        assert_eq!(CAPSET_HOOK_CALLS.with(|c| c.get()), 1);
        assert_eq!(LAST_CAPS.with(|v| v.get()), (1, 1, 0));
        let unchanged = crate::process::current_full_credentials().expect("creds");
        assert_eq!(unchanged.cap_effective, 0x3);
        assert_eq!(unchanged.cap_permitted, 0x3);
    }

    #[test]
    fn kc_syscall_core_12_capget_translates_pid_through_caller_pid_ns() {
        use crate::process::{Process, ProcessNameSnapshot};

        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        lsm::init();

        let ns = crate::pid_namespace::PidNamespace::new_child(
            crate::pid_namespace::ROOT_PID_NAMESPACE.clone(),
        )
        .expect("child pid ns");

        let base = {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let b = (940..1020)
                .step_by(2)
                .find(|&p| (p..p + 2).all(|s| table.get(s).is_none_or(Option::is_none)))
                .expect("two unused pid slots");
            if table.len() < b + 2 {
                let missing = b + 2 - table.len();
                table.try_reserve_exact(missing).unwrap();
                while table.len() < b + 2 {
                    table.push_reserved(None).unwrap();
                }
            }
            b
        };
        let caller_global = base;
        let peer_global = base + 1;

        let caller = Process::try_new_pcb(
            caller_global,
            0,
            ProcessNameSnapshot::from_parts("capget-caller", ""),
            120,
        )
        .expect("caller");
        let peer = Process::try_new_pcb(
            peer_global,
            caller_global,
            ProcessNameSnapshot::from_parts("capget-peer", ""),
            120,
        )
        .expect("peer");

        caller.lock().pid_ns_chain =
            crate::pid_namespace::assign_pid_chain_with_requested(ns.clone(), caller_global, &[1])
                .expect("caller ns pid 1");
        caller
            .lock()
            .shared_credentials()
            .mutate(|c| {
                c.cap_effective = 0x11;
                c.cap_permitted = 0x11;
                c.cap_inheritable = 0x01;
                Ok(crate::process::CredentialMutation::Changed(()))
            })
            .unwrap();

        peer.lock().pid_ns_chain =
            crate::pid_namespace::assign_pid_chain_with_requested(ns.clone(), peer_global, &[2])
                .expect("peer ns pid 2");
        peer.lock()
            .shared_credentials()
            .mutate(|c| {
                c.cap_effective = 0x22;
                c.cap_permitted = 0x22;
                c.cap_inheritable = 0x02;
                Ok(crate::process::CredentialMutation::Changed(()))
            })
            .unwrap();

        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            table[caller_global] = Some(caller.clone());
            table[peer_global] = Some(peer.clone());
        }

        struct Cleanup {
            prev_pid: Option<ProcessId>,
            prev_cr3: u64,
            prev_boot_cr3: u64,
            caller: ProcessArc,
            peer: ProcessArc,
            caller_global: ProcessId,
            peer_global: ProcessId,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                mm::tlb_shootdown::track_cr3_switch(self.prev_cr3);
                crate::process::swap_boot_cr3_phys_for_test(self.prev_boot_cr3);
                crate::process::set_current_pid(self.prev_pid);
                for (arc, pid) in [
                    (&self.caller, self.caller_global),
                    (&self.peer, self.peer_global),
                ] {
                    let chain = core::mem::replace(
                        &mut arc.lock().pid_ns_chain,
                        mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                    );
                    crate::pid_namespace::detach_pid_chain(&chain, pid);
                    crate::process::PROCESS_TABLE.lock()[pid] = None;
                }
            }
        }
        let _cleanup = Cleanup {
            prev_pid: current_pid(),
            prev_cr3: mm::tlb_shootdown::current_cpu_cr3(),
            prev_boot_cr3: crate::process::swap_boot_cr3_phys_for_test(0x1000_0000),
            caller: caller.clone(),
            peer: peer.clone(),
            caller_global,
            peer_global,
        };
        mm::tlb_shootdown::track_cr3_switch(0x2000_0000);

        crate::process::set_current_pid(Some(caller_global));

        let call_capget = |pid_arg: i32| -> Result<(u32, u32, u32), SyscallError> {
            let mut hdr = [0u8; CAP_HEADER_SIZE];
            hdr[0..4].copy_from_slice(&LINUX_CAPABILITY_VERSION_3.to_ne_bytes());
            hdr[4..8].copy_from_slice(&pid_arg.to_ne_bytes());
            let mut data = [0u8; CAP_DATA_SIZE * 2];
            sys_capget(hdr.as_mut_ptr(), data.as_mut_ptr(), None)?;
            Ok((
                u32::from_ne_bytes([data[0], data[1], data[2], data[3]]),
                u32::from_ne_bytes([data[4], data[5], data[6], data[7]]),
                u32::from_ne_bytes([data[8], data[9], data[10], data[11]]),
            ))
        };

        // Host/global PID is NOT visible in child PID namespace -> MUST return ESRCH.
        assert_eq!(call_capget(caller_global as i32), Err(SyscallError::ESRCH));
        assert_eq!(call_capget(peer_global as i32), Err(SyscallError::ESRCH));

        // Namespace-local PIDs 1 (self) and 2 (peer) MUST succeed with exact caps.
        assert_eq!(call_capget(1), Ok((0x11, 0x11, 0x01)));
        assert_eq!(call_capget(2), Ok((0x22, 0x22, 0x02)));
    }

    #[test]
    fn kc_syscall_core_13_setgroups_rejects_unset_gid_map_in_child_user_ns() {
        use crate::process::{Process, ProcessNameSnapshot, CAP_SETGID};
        use crate::user_namespace::{UidGidMapping, UserNamespace, ROOT_USER_NAMESPACE};

        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        lsm::init();

        let child_uns =
            UserNamespace::new_child(Arc::clone(&ROOT_USER_NAMESPACE)).expect("child user_ns");
        assert!(!child_uns.is_root());
        assert!(!child_uns.gid_map_is_set());
        assert!(!child_uns.is_setgroups_denied());

        let pid = {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let slot = (960..1024)
                .find(|&p| table.get(p).is_none_or(Option::is_none))
                .expect("unused pid slot");
            if table.len() <= slot {
                let missing = slot + 1 - table.len();
                table.try_reserve_exact(missing).unwrap();
                while table.len() <= slot {
                    table.push_reserved(None).unwrap();
                }
            }
            let proc_arc = Process::try_new_pcb(
                slot,
                0,
                ProcessNameSnapshot::from_parts("setgroups-uns", ""),
                120,
            )
            .expect("pcb");
            {
                let mut p = proc_arc.lock();
                p.user_ns = Arc::clone(&child_uns);
                let creds = p.shared_credentials();
                creds
                    .mutate(|c| {
                        c.cap_effective |= 1u64 << CAP_SETGID;
                        c.cap_permitted |= 1u64 << CAP_SETGID;
                        c.supplementary_groups.clear();
                        Ok(crate::process::CredentialMutation::Changed(()))
                    })
                    .unwrap();
            }
            table[slot] = Some(proc_arc);
            slot
        };

        struct Cleanup {
            prev_pid: Option<ProcessId>,
            prev_cr3: u64,
            prev_boot_cr3: u64,
            pid: ProcessId,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                mm::tlb_shootdown::track_cr3_switch(self.prev_cr3);
                crate::process::swap_boot_cr3_phys_for_test(self.prev_boot_cr3);
                crate::process::set_current_pid(self.prev_pid);
                let mut table = crate::process::PROCESS_TABLE.lock();
                if let Some(slot) = table.get_mut(self.pid) {
                    *slot = None;
                }
            }
        }
        let _cleanup = Cleanup {
            prev_pid: current_pid(),
            prev_cr3: mm::tlb_shootdown::current_cpu_cr3(),
            prev_boot_cr3: crate::process::swap_boot_cr3_phys_for_test(0x1000_0000),
            pid,
        };
        mm::tlb_shootdown::track_cr3_switch(0x2000_0000);

        crate::process::set_current_pid(Some(pid));

        // Before gid_map is set (even with setgroups="allow" and CAP_SETGID):
        // BOTH size==0 fast path AND size==1 MUST return EPERM.
        assert_eq!(
            sys_setgroups(0, core::ptr::null()),
            Err(SyscallError::EPERM)
        );
        let gids = [0u32];
        assert_eq!(sys_setgroups(1, gids.as_ptr()), Err(SyscallError::EPERM));

        // Once gid_map maps ns gid 0 -> host gid 1000:
        // size==0 and mapped gid 0 succeed, while unmapped gid 99 returns EINVAL.
        child_uns
            .set_gid_map_from_parent(
                alloc::vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 1,
                }],
                &ROOT_USER_NAMESPACE,
                0,
                true,
                true,
            )
            .expect("set gid_map");
        assert!(child_uns.gid_map_is_set());
        assert_eq!(sys_setgroups(0, core::ptr::null()), Ok(0));
        assert_eq!(sys_setgroups(1, gids.as_ptr()), Ok(0));
        let unmapped = [99u32];
        assert_eq!(
            sys_setgroups(1, unmapped.as_ptr()),
            Err(SyscallError::EINVAL)
        );
    }
}
