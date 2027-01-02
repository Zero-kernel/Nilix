//! 系统调用接口
//!
//! 实现类POSIX系统调用，提供用户程序与内核交互的接口
//!
//! # Audit Integration
//!
//! All syscalls are audited with entry and exit events for security monitoring.
//! Events include: syscall number, arguments, result, and process context.

use crate::cgroup;
use crate::fork::{cow_flag, cow_readonly_flag, PAGE_REF_COUNT};
use crate::process::{
    cleanup_unscheduled_process, create_process_for_clone, create_process_in_namespace_for_clone,
    current_has_cap_rights, current_net_ns_id, current_pid, get_process, terminate_self_and_halt,
    try_get_process, wait_should_abort, FileDescriptor, ProcessArc, ProcessId, ProcessState,
};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::mem;
use cpu_local::{current_cpu, current_cpu_id};
use x86_64::structures::paging::PageTableFlags;
use x86_64::VirtAddr;

// Audit integration for syscall security monitoring
use audit::{AuditKind, AuditObject, AuditOutcome, AuditSubject};

// Seccomp/Pledge syscall filtering
extern crate seccomp;

// LSM hook infrastructure
extern crate lsm;

// Network socket layer
extern crate net;

// Capability system
extern crate cap;

// Security RNG for cryptographically secure random number generation
use security::rng;

// Observability: Per-CPU counter integration
use trace::counters::{increment_counter, increment_counter_on_cpu, TraceCounter};

// Compliance: Hardening profiles and FIPS mode
extern crate compliance;
extern crate livepatch;

/// Baseline maximum argument/environment entry count on 1x (2 MiB) static heaps.
const MAX_ARG_COUNT: usize = 1024;

/// Scaled upper bound on argument/environment entry count on multi-GiB guests
/// (total bytes and per-entry metadata remain strictly admitted via `HeapClass::Exec`).
const MAX_ARG_COUNT_CEILING: usize = 32_768;

/// Runtime RAM-scaled maximum `argv` or `envp` entry count.
///
/// Preserves the 1x 1,024-entry baseline on tiny 2 MiB heaps and scales linearly
/// up to [`MAX_ARG_COUNT_CEILING`] (32,768) on multi-GiB guests.
#[inline]
pub(super) fn runtime_max_arg_count() -> usize {
    MAX_ARG_COUNT
        .saturating_mul(mm::heap_admission::admission_scale())
        .min(MAX_ARG_COUNT_CEILING)
}

mod abi;
#[cfg(test)]
pub(crate) use abi::{MqFile, MqOpenDesc};
mod aio_legacy_compat;
mod cgroups;
pub(crate) use compat_keyring_numa::{cleanup_process_keyrings, retire_user_ns_keyrings};
mod compat_keyring_numa;
mod epoll;
mod event_fd;
mod exec;
mod fs;
mod fs_notify;
mod futex;
pub(crate) mod helpers;
mod ipc_sysv;
mod memory;
pub(crate) use memory::growsdown_extra_pt_slots;
mod modern;
mod mount_vfs_modern;
mod net_ioctl;
mod netlink_sock;
mod ns;
mod packet_sock;
mod poll;
mod proc;
#[cfg(test)]
pub(crate) use proc::{begin_clone_thread_nproc_commit_gate, zombie_wait_event_wstatus_for_test};
pub(crate) mod ptrace;

/// Register core syscall entrypoints as symbolic kprobe targets.
pub(crate) fn register_syscall_kprobe_symbols() {
    trace::probes::register_kernel_symbol("sys_getpid", sys_getpid as *const () as usize as u64);
    trace::probes::register_kernel_symbol("sys_read", sys_read as *const () as usize as u64);
    trace::probes::register_kernel_symbol("sys_write", sys_write as *const () as usize as u64);
    trace::probes::register_kernel_symbol("sys_openat", sys_openat as *const () as usize as u64);
    trace::probes::register_kernel_symbol("sys_close", sys_close as *const () as usize as u64);
    trace::probes::register_kernel_symbol("sys_mmap", sys_mmap as *const () as usize as u64);
    trace::probes::register_kernel_symbol("sys_kill", sys_kill as *const () as usize as u64);
}
mod pty_ioctl;
#[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
mod regression_906;
mod sandbox;
mod signal;
mod socket;
#[cfg(test)]
pub(crate) use socket::probe_legacy_iptables_getsockopt_in_ns;
pub(crate) use socket::{wake_unix_queue_all_sync, wake_unix_queue_one_sync};
mod sys;
mod time;
mod unix_sock;
pub(crate) mod uring_security;
pub use uring_security::{perf_event_paranoid, set_perf_event_paranoid};
pub mod vsock_sock;
mod xattr;

#[allow(unused_imports)]
use abi::*;
#[allow(unused_imports)]
use aio_legacy_compat::*;
#[allow(unused_imports)]
use cgroups::*;
#[allow(unused_imports)]
use compat_keyring_numa::*;
#[allow(unused_imports)]
use epoll::*;
#[allow(unused_imports)]
use event_fd::*;
#[allow(unused_imports)]
use exec::*;
#[allow(unused_imports)]
use fs::*;
#[allow(unused_imports)]
use fs_notify::*;
#[allow(unused_imports)]
use futex::*;
#[allow(unused_imports)]
use helpers::*;
#[allow(unused_imports)]
use ipc_sysv::*;
#[allow(unused_imports)]
use memory::*;
#[allow(unused_imports)]
use modern::*;
#[allow(unused_imports)]
use mount_vfs_modern::*;
#[allow(unused_imports)]
use netlink_sock::*;
#[allow(unused_imports)]
use ns::*;
#[allow(unused_imports)]
use packet_sock::*;
#[allow(unused_imports)]
use poll::*;
#[allow(unused_imports)]
use proc::*;
#[allow(unused_imports)]
use ptrace::*;
#[allow(unused_imports)]
use sandbox::*;
#[allow(unused_imports)]
use signal::*;
#[allow(unused_imports)]
use socket::*;
#[allow(unused_imports)]
use sys::*;
#[allow(unused_imports)]
use time::*;
use unix_sock::*;
#[allow(unused_imports)]
use uring_security::*;
#[allow(unused_imports)]
use xattr::*;

pub use abi::{
    run_linux_wire_abi_self_test, EventFdFile, FanotifyFile, FsContextFile, InotifyFile,
    MountTreeFile, MountTreeState, PidFdFile, SignalFdFile, TimerFdFile,
    LINUX_DIRENT64_NAME_OFFSET,
};
pub(crate) use abi::{SocketFile, UnixSocketFile};
pub use aio_legacy_compat::AioContext;
pub use cgroups::CgroupStatsBuf;
pub use exec::run_exec_disambiguation_self_test;
pub(crate) use fs::FdPublicationReservation;
pub use futex::{FutexRequest, FutexWakeOp, FutexWakeOpCmp, FutexWakeOpKind};
pub(crate) use helpers::get_vfs_coredump_callbacks;
#[cfg(feature = "open_fault_probe")]
pub use helpers::OpenFaultProbe;
pub use helpers::{
    cap_error_to_syscall, dec_futex_active_buckets, drain_deferred_stdin_wakes,
    has_active_posix_locks, inc_futex_active_buckets, init_blocking_waiter_registries,
    invoke_power_off, invoke_power_reboot, invoke_vfs_shutdown_sync, lsm_error_to_syscall,
    lsm_process_ctx_from, lsm_process_ctx_from_credentials, materialize_current_syscall_fpu,
    prepare_process_cap_allocation_authorized, register_fd_close_callback,
    register_fd_read_callback, register_fd_write_callback, register_futex_callback,
    register_get_frame_binding_callback, register_mount_ns_materialize_callback,
    register_mount_ns_materialize_rollback_callback, register_pipe_callback,
    register_power_control_hooks, register_set_frame_binding_callback,
    register_set_frame_owner_callback, register_stage_pending_tls_bases_callback,
    register_sync_current_debug_regs_callback, register_syscall_frame_callback,
    register_syscall_frame_mut_callback, register_vfs_bpf_callbacks,
    register_vfs_coredump_callbacks, register_vfs_create_callback,
    register_vfs_device_ioctl_callback, register_vfs_durability_callbacks,
    register_vfs_extended_callbacks, register_vfs_fallocate_callback,
    register_vfs_fast_abs_callbacks, register_vfs_flock_callback,
    register_vfs_lease_handle_callbacks, register_vfs_lseek_callback,
    register_vfs_modern_mount_callbacks, register_vfs_open_callback,
    register_vfs_open_with_resolve_callback, register_vfs_posix_lock_callbacks,
    register_vfs_pread_callback, register_vfs_process_context_callbacks,
    register_vfs_pwrite_callback, register_vfs_read_file_at_callback,
    register_vfs_read_file_callback, register_vfs_readdir_callback, register_vfs_readlink_callback,
    register_vfs_rename_callback, register_vfs_shutdown_sync_callback, register_vfs_stat_callback,
    register_vfs_stat_nofollow_callback, register_vfs_symlink_callback,
    register_vfs_truncate_callback, register_vfs_unlink_callback,
    register_vfs_xattr_notify_callbacks, release_posix_locks_for_closed_fd,
    release_posix_locks_for_process, run_authorized_cap_grant_audit_self_test,
    run_fd_publication_transaction_self_test, run_fileops_cap_id_self_test,
    run_fork_reconcile_refcount_self_test, run_saved_frame_binding_self_test,
    run_transient_io_admission_self_test, set_futex_active_buckets, set_syscall_frame_owner,
    test_is_mount_ns_callback_registered, wake_stdin_waiters, with_current_syscall_frame,
    with_current_syscall_frame_and_fpu, with_current_syscall_frame_mut, AuthorizedCapGrant,
    AuthorizedCapReservation, DirEntry, ExecReadResult, FdCloseCallback, FdReadCallback,
    FdWriteCallback, FileType, FutexCallback, GetFrameBindingCallback, GetSyscallFrameCallback,
    GetSyscallFrameMutCallback, MountNsMaterializeCallback, MountNsMaterializeRollbackCallback,
    MountQueryTarget, PipeCreateCallback, PowerControlHooks, PreparedVfsOpen,
    SetFrameBindingCallback, SetFrameOwnerCallback, StagePendingTlsBasesCallback, SyscallFrame,
    VfsBpfCallbacks, VfsCoredumpCallbacks, VfsCreateCallback, VfsDirCopyout, VfsExtendedCallbacks,
    VfsFastAbsCallbacks, VfsFileAttr, VfsLeaseHandleCallbacks, VfsLseekCallback,
    VfsModernMountCallbacks, VfsOpenCallback, VfsOpenProcessSnapshot, VfsOpenWithResolveCallback,
    VfsPosixLockCallbacks, VfsPreadCallback, VfsProcessContextCallbacks, VfsPwriteCallback,
    VfsReadFileAtCallback, VfsReadFileCallback, VfsReaddirCallback, VfsReadlinkCallback,
    VfsRenameCallback, VfsStat, VfsStatCallback, VfsStatFs, VfsStatNofollowCallback,
    VfsSymlinkCallback, VfsTruncateCallback, VfsUnlinkCallback, VfsUtimeSpec,
    VfsXattrNotifyCallbacks,
};
pub use helpers::{
    current_syscall_frame_binding, is_valid_frame_binding, publish_syscall_frame_binding,
};
pub(crate) use helpers::{
    get_vfs_modern_mount_callbacks, get_vfs_xattr_notify_callbacks, stage_pending_tls_bases,
    WAITER_REGISTRY_MAX_ENTRIES,
};
#[cfg(feature = "syscall_test")]
pub use memory::{arm_populate_fault_probe, POPULATE_FAULT_PROBE_PAGES};
pub(crate) use memory::{
    copy_to_user, debug_validate_mmap_entry, decide_mremap_placement, mmap_region_len,
    mremap_byte_delta, mremap_tail_len, mremap_uncharged_reserve, verify_user_memory,
    EagerPopulator, FailedPopulate, MremapPlacement, RecordingFrameAllocator,
    MMAP_REGION_FLAG_FILE, MMAP_REGION_FLAG_LAZY_ANON, MMAP_REGION_FLAG_MASK,
    MMAP_REGION_FLAG_PENDING_MAP, MMAP_REGION_FLAG_PROT_NONE, MMAP_REGION_FLAG_SHARED,
    MMAP_REGION_FLAG_TRANSIENT_MASK, MMAP_REGION_FLAG_UNFAULTED,
};
pub use memory::{current_overcommit_policy, set_overcommit_policy, OvercommitPolicy};
pub use memory::{
    mmap_flags_to_perms, run_cow_mprotect_self_test, run_mmap_flags_self_test,
    run_mremap_flags_self_test, run_mremap_geometry_self_test,
    run_recording_frame_allocator_split_self_test, run_stack_window_exclusion_self_test,
    try_demand_grow_user_stack, try_demand_grow_user_stack_outcome, try_grow_user_stack,
    DemandStackGrowOutcome, MmapEntry, MMAP_REGION_FLAG_PROT_EXEC, MMAP_REGION_FLAG_PROT_READ,
    MMAP_REGION_FLAG_PROT_WRITE,
};
pub(crate) use memory::{
    release_contiguous_2m_huge_span, split_huge_pages_in_range, split_huge_pages_in_range_gen,
};
pub use modern::{
    any_rseq_registered_fast, refresh_current_rseq_after_syscall_resched, try_commit_rseq_last_cpu,
    try_rseq_fixup_process_ctx, try_rseq_fixup_process_ctx_forced, try_rseq_on_irq_return,
    try_rseq_on_irq_return_detailed, IrqRseqFault, IrqRseqOutcome,
};
pub use poll::run_poll_socket_arm_self_test;
pub(crate) use ptrace::read_tracee_regs;
pub use ptrace::{
    handle_ptrace_breakpoint_trap, handle_ptrace_debug_trap, handle_ptrace_fault_trap,
    handle_ptrace_first_user_entry_stop, handle_ptrace_irq_stop, has_pending_ptrace_wait_stop,
    proc_mem_open_snapshot, proc_mem_read, proc_mem_write, should_interrupt_blocking_wait,
    take_current_syscall_iretq, try_take_current_syscall_iretq, ProcMemSnapshot, PtraceTrapOutcome,
};
pub(crate) use ptrace::{
    make_ptrace_siginfo_with_code, maybe_handle_ptrace_stop_in_wait, WaitPtraceAction,
};
pub(crate) use signal::reset_sigactions_for_exec;
pub use signal::{
    default_fxsave_area, deliver_forced_page_fault_on_exception_return,
    deliver_forced_sigtrap_on_exception_return, deliver_forced_trap_signal_on_exception_return,
    deliver_ptrace_handler_on_exception_return, finish_irq_signal_delivery,
    run_exec_signal_safepoint_self_test, run_irq_signal_delivery_self_test,
    run_sigframe_stack_locator_self_test, sanitize_fxsave_for_export,
    try_deliver_signal_on_irq_return, try_has_deliverable_irq_signal, ExceptionSignalOutcome,
    IrqSignalDeliveryError, IrqSignalRedirect,
};
pub use socket::{
    check_socket_timeouts, drain_socket_waiter_cleanup, register_cgroup_port_hooks,
    register_netns_device_hooks, register_socket_hooks, run_socket_waiter_deferred_free_self_test,
    wait_queue_since_with_tick_fallback, KernelSocketWaitHooks,
};
pub(crate) use socket::{
    try_wake_all_socket_waiters, try_wake_one_socket_waiter, wait_queue_killable_since,
    wait_queue_uninterruptible_since,
};
pub use sys::ComplianceStatusBuf;
pub use time::run_startup_abi_self_test;
pub(crate) use uring_security::{detach_xdp_for_ifindex, drain_xdp_for_netns};
pub use uring_security::{
    has_active_landlock_fs_domains, perf_on_pmu_overflow_sample, perf_on_timer_tick_sample,
    register_bpf_net_hooks, register_pmu_hw_callbacks, LandlockDomain, LandlockFsEvaluator,
    PmuHwCallbacks, LANDLOCK_ACCESS_FS_EXECUTE, LANDLOCK_ACCESS_FS_MAKE_BLOCK,
    LANDLOCK_ACCESS_FS_MAKE_CHAR, LANDLOCK_ACCESS_FS_MAKE_DIR, LANDLOCK_ACCESS_FS_MAKE_FIFO,
    LANDLOCK_ACCESS_FS_MAKE_REG, LANDLOCK_ACCESS_FS_MAKE_SOCK, LANDLOCK_ACCESS_FS_MAKE_SYM,
    LANDLOCK_ACCESS_FS_READ_DIR, LANDLOCK_ACCESS_FS_READ_FILE, LANDLOCK_ACCESS_FS_REFER,
    LANDLOCK_ACCESS_FS_REMOVE_DIR, LANDLOCK_ACCESS_FS_REMOVE_FILE, LANDLOCK_ACCESS_FS_TRUNCATE,
    LANDLOCK_ACCESS_FS_WRITE_FILE,
};
#[cfg(feature = "host_harness")]
pub use uring_security::{LandlockLayer, LandlockPathRule};

/// Maximum number of mmap regions per process.
///
/// Bounds the per-process `mmap_regions` BTreeMap to prevent unbounded kernel
/// heap growth from unprivileged syscalls (e.g., millions of PROT_NONE mmaps).
///
/// Derive from general residual (~32 B/region incl. tree slack),
/// hard-capped at 4096. Linux default 65536 cannot fit in our 1 MiB heap residual.
///
/// `pub(crate)` so fork.rs can re-assert the bound before cloning the
/// parent's region map into the child (see fork::fork_inner).
pub(crate) const MAX_MAP_COUNT: usize = {
    let residual = mm::general_residual_bytes();
    let by_bytes = residual / 32;
    if by_bytes < 64 {
        64
    } else if by_bytes > 4096 {
        4096
    } else {
        by_bytes
    }
};

/// Upper ceiling aligned with Linux 7.x / Fedora `/proc/sys/vm/max_map_count`
/// (`1,048,576`) when the runtime buddy-backed dynamic heap is scaled above the
/// 2 MiB baseline.
pub const MAX_MAP_COUNT_CEILING: usize = 1_048_576;

/// Minimum allowed value for `/proc/sys/vm/max_map_count`.
pub const MIN_MAP_COUNT_SYSCTL: usize = 64;

/// Optional runtime override set via `/proc/sys/vm/max_map_count` (`0` = use
/// RAM-scaled default).
static VM_MAX_MAP_COUNT_OVERRIDE: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Pure scale -> per-process VMA cap formula.
///
/// Preserves the 1x static-heap baseline (`MAX_MAP_COUNT`, 4096) on tiny heaps
/// and scales cleanly up to [`MAX_MAP_COUNT_CEILING`] (1,048,576, matching
/// Linux 7.x / Fedora) on multi-GiB guests. Each VMA entry remains strictly
/// charged through `AdmittedMap<usize, MmapEntry>` (`HeapClass::CoreProcess`)
/// and per-owner / per-UID heap admission limits.
#[inline]
pub(crate) const fn max_map_count_for_scale(scale: usize) -> usize {
    if scale <= 1 {
        MAX_MAP_COUNT
    } else {
        let scaled = 65_536usize.saturating_mul(scale / 2);
        if scaled > MAX_MAP_COUNT_CEILING {
            MAX_MAP_COUNT_CEILING
        } else {
            scaled
        }
    }
}

/// Live value of `/proc/sys/vm/max_map_count` (sysctl override if configured,
/// otherwise the RAM-scaled runtime default).
#[inline]
pub fn vm_max_map_count() -> usize {
    let ov = VM_MAX_MAP_COUNT_OVERRIDE.load(core::sync::atomic::Ordering::Acquire);
    if ov != 0 {
        ov
    } else {
        max_map_count_for_scale(mm::heap_admission::admission_scale())
    }
}

/// Update `/proc/sys/vm/max_map_count` at runtime (root / CAP_SYS_ADMIN only).
pub fn set_vm_max_map_count(val: usize) -> Result<(), ()> {
    if !(MIN_MAP_COUNT_SYSCTL..=MAX_MAP_COUNT_CEILING).contains(&val) {
        return Err(());
    }
    VM_MAX_MAP_COUNT_OVERRIDE.store(val, core::sync::atomic::Ordering::Release);
    Ok(())
}

/// Reset `/proc/sys/vm/max_map_count` back to the RAM-scaled automatic default.
pub fn reset_vm_max_map_count_override() {
    VM_MAX_MAP_COUNT_OVERRIDE.store(0, core::sync::atomic::Ordering::Release);
}

/// Runtime per-process VMA ceiling enforced by `mmap`/`mremap`/`mprotect`/`fork`.
#[inline]
pub(crate) fn runtime_max_map_count() -> usize {
    vm_max_map_count()
}

/// 系统调用号定义（参考Linux系统调用表）
#[repr(u64)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyscallNumber {
    // 进程管理
    Exit = 60,           // 退出进程
    ExitGroup = 231,     // 退出进程组
    Fork = 57,           // 创建子进程
    Exec = 59,           // 执行程序
    Wait = 61,           // 等待子进程
    GetPid = 39,         // 获取进程ID
    GetTid = 186,        // 获取线程ID
    GetPPid = 110,       // 获取父进程ID
    SetTidAddress = 218, // 设置 clear_child_tid
    SetRobustList = 273, // 设置 robust_list
    GetRobustList = 274, // G8: 读取 robust_list
    Kill = 62,           // 发送信号

    // 文件I/O
    Read = 0,   // 读取文件
    Write = 1,  // 写入文件
    Open = 2,   // 打开文件
    Close = 3,  // 关闭文件
    Stat = 4,   // 获取文件状态
    Fstat = 5,  // 获取文件描述符状态
    Lseek = 8,  // 移动文件指针
    Ioctl = 16, // I/O 控制

    // 内存管理
    Brk = 12,      // 改变数据段大小
    Mmap = 9,      // 内存映射
    Munmap = 11,   // 取消内存映射
    Mprotect = 10, // 设置内存保护

    // 进程间通信
    Pipe = 22, // 创建管道
    Dup = 32,  // 复制文件描述符
    Dup2 = 33, // 复制文件描述符到指定位置

    // 时间相关
    Time = 201,  // 获取时间
    Sleep = 35,  // 睡眠
    Futex = 202, // 快速用户空间互斥锁

    // 其他
    Yield = 24,      // 主动让出CPU
    GetCwd = 79,     // 获取当前工作目录
    Chdir = 80,      // 改变当前工作目录
    GetRandom = 318, // 获取随机字节
}

/// 系统调用错误码
#[repr(i64)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyscallError {
    Success = 0,        // 成功
    EPERM = -1,         // 操作不允许
    ENOENT = -2,        // 文件或目录不存在
    ESRCH = -3,         // 进程不存在
    EINTR = -4,         // 系统调用被中断
    EIO = -5,           // I/O错误
    ENXIO = -6,         // 设备不存在
    E2BIG = -7,         // 参数列表过长
    ENOEXEC = -8,       // 执行格式错误
    EBADF = -9,         // 文件描述符错误
    ECHILD = -10,       // 没有子进程
    EAGAIN = -11,       // 资源暂时不可用
    ENOMEM = -12,       // 内存不足
    EACCES = -13,       // 权限不足
    EFAULT = -14,       // 地址错误
    EBUSY = -16,        // 设备或资源忙
    EEXIST = -17,       // 文件已存在
    EXDEV = -18,        // 跨设备链接 (cross-device link)
    ENODEV = -19,       // 设备不存在或不支持该操作 (no such device / mmap unsupported)
    ENOTDIR = -20,      // 不是目录
    EISDIR = -21,       // 是目录
    EINVAL = -22,       // 无效参数
    ENFILE = -23,       // 系统打开文件过多
    EMFILE = -24,       // 进程打开文件过多
    ENOTTY = -25,       // 不是终端设备
    EFBIG = -27,        // 文件过大 (file too large)
    ESPIPE = -29,       // Illegal seek (不支持seek操作，如管道/socket)
    EPIPE = -32,        // 管道破裂
    ERANGE = -34,       // 结果超出范围
    ENOSYS = -38,       // 功能未实现
    ENOTEMPTY = -39,    // 目录非空
    ELOOP = -40,        // 符号链接过多或禁止符号链接
    ENOSPC = -28,       // 设备无空间 (no space left on device)
    EROFS = -30,        // 只读文件系统 (read-only filesystem)
    ENAMETOOLONG = -36, // 文件名过长 (filename too long)
    ENOLCK = -37,       // 无可用记录锁 (no record locks available)
    EUSERS = -87,       // 用户数过多 (too many users / userns nesting depth)
    // Socket-related errors (Linux ABI)
    ENOTSOCK = -88,        // 套接字操作目标不是套接字
    EDESTADDRREQ = -89,    // 需要目标地址
    EMSGSIZE = -90,        // 消息太长
    EPROTOTYPE = -91,      // 协议类型错误
    ENOPROTOOPT = -92,     // 协议选项不可用
    EPROTONOSUPPORT = -93, // 协议不支持
    EAFNOSUPPORT = -97,    // 地址族不支持
    EADDRINUSE = -98,      // 地址已被使用
    EADDRNOTAVAIL = -99,   // 无法分配请求的地址
    ENETDOWN = -100,       // 网络不可用
    ENETUNREACH = -101,    // D3 NETNS-ROUTING: 网络不可达 (unroutable destination)
    EHOSTUNREACH = -113,   // D3 PENDING-FRAME v2: 主机不可达 (on-link neighbor unresolved)
    ECONNREFUSED = -111,   // 连接被拒绝
    EISCONN = -106,        // 套接字已连接
    ENOTCONN = -107,       // 传输端点未连接
    ETIMEDOUT = -110,      // 操作超时
    EALREADY = -114,       // 操作已经在进行
    EINPROGRESS = -115,    // 操作正在进行
    EOPNOTSUPP = -95,      // 操作不支持
    ECONNABORTED = -103,   // 连接被中止 (accept on closed listener)
    ECONNRESET = -104,     // 连接被对端重置
    ENOBUFS = -105,        // No network buffer space available
    ETOOMANYREFS = -109,   // Too many references: cannot splice / SCM_RIGHTS inflight cap
    // PI: Robust futex error
    EOWNERDEAD = -130, // PI: Robust futex - 锁持有者已退出
    EDEADLK = -35,     // PI parity: FUTEX_LOCK_PI on a lock the caller owns
    // Arithmetic overflow (POSIX value 75)
    EOVERFLOW = -75, // 值溢出 (value too large for data type)
    // Extended attributes (Linux ENODATA / ENOATTR = 61)
    ENODATA = -61, // 无可用扩展属性数据
    // SysV IPC (Linux ENOMSG = 42, EIDRM = 43)
    ENOMSG = -42, // 无所需类型的消息
    EIDRM = -43,  // IPC 标识符已删除
    // Keyring service (Linux ENOKEY = 126, EKEYEXPIRED = 127, EKEYREVOKED = 128)
    EDQUOT = -122,      // Key quota exceeded
    ENOKEY = -126,      // 所需密钥不可用
    EKEYEXPIRED = -127, // 密钥已过期
    EKEYREVOKED = -128, // 密钥已被撤销
    ESTALE = -116,      // Stale file handle
    ECANCELED = -125,   // Operation canceled
    // Kernel-internal unconditional syscall restart (Linux -ERESTARTNOINTR = -513).
    // Never exposed to Ring 3: `finish_syscall_tail_raw` rewinds RIP by 2 bytes
    // and reloads the syscall number whether or not a signal handler runs.
    ERESTARTNOINTR = -513,
}

impl SyscallError {
    pub fn as_i64(self) -> i64 {
        self as i64
    }
}

/// 系统调用结果类型
pub type SyscallResult = Result<usize, SyscallError>;

/// 初始化系统调用处理器
pub fn init() {
    klog_always!("Syscall handler initialized");
    klog_always!("  Supported syscalls: exit, fork, getpid, read, write, yield");
}

/// 系统调用分发器
///
/// 根据系统调用号和参数执行相应的系统调用
///
/// # Audit Trail
///
/// Security-relevant syscalls and permission denials (`EPERM`/`EACCES`) emit
/// an audit event after completion (or every syscall when `SyscallAuditMode::All`
/// is active) with:
/// - Syscall number and up to 6 arguments
/// - Success/Error outcome
/// - Process context (pid, uid, gid)
///
/// 在返回前检查 NEED_RESCHED 标志，如果需要则执行调度。
/// 这是 NEED_RESCHED 的主要消费点，确保时间片到期后能在返回用户态前触发调度。
/// Mask uninitialized caller argument registers beyond a syscall's actual arity
/// before audit staging so logs never carry garbage registers and trailing-zero
/// compaction can keep 0/1-arg syscalls inside 2 inner SHA-256 blocks.
const SYSCALL_ARITY: [u8; 525] = {
    const ARITY_1: &[usize] = &[
        3, 12, 22, 32, 37, 60, 63, 67, 74, 75, 80, 81, 84, 87, 95, 99, 100, 105, 106, 121, 122,
        123, 124, 135, 145, 146, 147, 151, 159, 161, 163, 168, 172, 201, 205, 207, 211, 213, 218,
        225, 226, 231, 241, 272, 284, 291, 294, 306, 323, 331, 447, 472, 501, 502, 505, 507, 510,
        511, 512, 520,
    ];
    const ARITY_2: &[usize] = &[
        4, 5, 6, 11, 21, 33, 35, 36, 48, 50, 62, 68, 73, 76, 77, 79, 82, 83, 85, 86, 88, 90, 91,
        96, 97, 98, 109, 113, 114, 115, 116, 125, 126, 127, 130, 131, 132, 136, 137, 138, 140, 142,
        143, 148, 149, 150, 155, 158, 160, 164, 166, 167, 170, 171, 176, 197, 198, 199, 200, 206,
        224, 227, 228, 229, 235, 244, 252, 255, 273, 283, 287, 290, 293, 300, 305, 308, 319, 330,
        425, 430, 434, 435, 446, 448, 500, 504, 509, 513, 518, 523,
    ];
    const ARITY_3: &[usize] = &[
        0, 1, 2, 7, 8, 10, 16, 19, 20, 26, 27, 28, 29, 30, 31, 38, 41, 42, 43, 46, 47, 49, 51, 52,
        59, 64, 65, 71, 72, 78, 89, 92, 93, 94, 103, 117, 118, 119, 120, 129, 133, 139, 141, 144,
        154, 173, 175, 187, 194, 195, 196, 203, 204, 209, 210, 217, 222, 234, 238, 245, 251, 254,
        258, 261, 263, 266, 268, 269, 274, 282, 292, 304, 309, 313, 314, 317, 318, 321, 324, 325,
        428, 432, 433, 436, 438, 444, 453, 461, 462, 503, 516,
    ];
    const ARITY_4: &[usize] = &[
        13, 14, 17, 18, 40, 53, 61, 66, 69, 101, 128, 169, 179, 191, 192, 193, 220, 221, 223, 230,
        232, 233, 240, 246, 249, 256, 257, 259, 262, 264, 267, 276, 277, 278, 280, 285, 286, 288,
        289, 297, 302, 307, 315, 329, 334, 424, 427, 437, 439, 443, 445, 450, 451, 452, 454, 456,
        457, 458, 459, 460, 466, 470, 508, 517,
    ];
    const ARITY_5: &[usize] = &[
        23, 25, 54, 55, 56, 70, 157, 165, 188, 189, 190, 208, 216, 239, 242, 243, 247, 248, 250,
        260, 265, 271, 295, 296, 298, 299, 301, 303, 312, 316, 320, 322, 332, 429, 431, 440, 442,
        449, 465, 467, 468, 469,
    ];
    const ARITY_6: &[usize] = &[
        9, 44, 45, 202, 237, 270, 275, 279, 281, 310, 311, 326, 327, 328, 333, 426, 441, 455, 463,
        464,
    ];
    let mut table = [0u8; 525];
    let mut i = 0;
    while i < ARITY_1.len() {
        table[ARITY_1[i]] = 1;
        i += 1;
    }
    i = 0;
    while i < ARITY_2.len() {
        table[ARITY_2[i]] = 2;
        i += 1;
    }
    i = 0;
    while i < ARITY_3.len() {
        table[ARITY_3[i]] = 3;
        i += 1;
    }
    i = 0;
    while i < ARITY_4.len() {
        table[ARITY_4[i]] = 4;
        i += 1;
    }
    i = 0;
    while i < ARITY_5.len() {
        table[ARITY_5[i]] = 5;
        i += 1;
    }
    i = 0;
    while i < ARITY_6.len() {
        table[ARITY_6[i]] = 6;
        i += 1;
    }
    table
};

#[inline(always)]
fn mask_audited_syscall_args(syscall_num: u64, mut args: [u64; 6]) -> [u64; 6] {
    let arity = if (syscall_num as usize) < SYSCALL_ARITY.len() {
        SYSCALL_ARITY[syscall_num as usize] as usize
    } else {
        0
    };
    let mut i = arity;
    while i < 6 {
        args[i] = 0;
        i += 1;
    }
    args
}

#[cfg(not(feature = "kcov"))]
#[inline(never)]
fn audit_fast_leaf_err(
    syscall_num: u64,
    args: [u64; 6],
    tgid: u64,
    audit_host_euid_egid: u64,
    audit_user_ns_id: u64,
    err: SyscallError,
) {
    let errno = err.as_i64() as i32;
    let outcome = match err {
        SyscallError::EPERM | SyscallError::EACCES => AuditOutcome::Denied,
        _ => AuditOutcome::Error,
    };
    if audit::is_active() {
        let clean_args = mask_audited_syscall_args(syscall_num, args);
        let _ = audit::emit_syscall_fast_in_user_ns(
            syscall_num,
            &clean_args,
            false,
            outcome,
            errno,
            tgid as u32,
            audit_host_euid_egid as u32,
            (audit_host_euid_egid >> 32) as u32,
            audit_user_ns_id,
            crate::time::get_ticks(),
        );
    }
}

/// Ultra-compact Tier-0 inline fast path for the 13 zero-call register-only leaf
/// syscalls (`getpid`, `gettid`, `getuid`, `getgid`, `geteuid`, `getegid`,
/// `getppid`, `getpgrp`, `getpgid(0)`, `getsid(0)`, `getpriority(0,0)`, `brk(0)`,
/// `getgroups` empty).
///
/// Keeping zero non-cold function calls on the hot hit path lets LLVM emit a
/// true zero-spill leaf path inside `syscall_dispatcher`.
/// Compact tag table (`0` = not Tier-0, `1..=35` = Tier-0 leaf handler) so
/// `syscall_dispatcher_bridge` decides Tier-0 vs Tier-1/full in 2 instructions
/// with zero callee-saved register spills and `try_dispatch_tier0_leaf` runs a
/// single dense `match` with zero non-tail function calls.
#[cfg(not(feature = "kcov"))]
const TIER0_TABLE_LEN: usize = 480;

#[cfg(not(feature = "kcov"))]
const TIER0_TAG: [u8; TIER0_TABLE_LEN] = {
    let mut t = [0u8; TIER0_TABLE_LEN];
    // Tag 1: unconditional ENOSYS legacy/compat stubs
    t[134] = 1;
    t[156] = 1;
    t[174] = 1;
    t[177] = 1;
    t[178] = 1;
    t[180] = 1;
    t[181] = 1;
    t[182] = 1;
    t[183] = 1;
    t[184] = 1;
    t[185] = 1;
    t[205] = 1;
    t[211] = 1;
    t[212] = 1;
    t[214] = 1;
    t[215] = 1;
    t[236] = 1;
    t[336] = 1;
    // Tag 2..4: unconditional constant returns
    t[219] = 2; // restart_syscall -> EINTR
    t[331] = 3; // pkey_free -> EINVAL
    t[471] = 4; // rseq_slice_yield -> 0
                // Tag 5..21: FastLeafSlot pure read / umask / membarrier / modify_ldt
    t[39] = 5; // getpid
    t[186] = 6; // gettid
    t[102] = 7; // getuid
    t[104] = 8; // getgid
    t[107] = 9; // geteuid
    t[108] = 10; // getegid
    t[110] = 11; // getppid
    t[111] = 12; // getpgrp
    t[121] = 13; // getpgid(0)
    t[124] = 14; // getsid(0)
    t[140] = 15; // getpriority(0, 0)
    t[12] = 16; // brk(0)
    t[115] = 17; // getgroups (empty)
                 // umask(95) mutates FsContext and routes through Tier-1 (`sys_umask_fast_on_cpu`)
                 // so a reschedule/slow-event fallback can never double-execute the mutation.
    t[324] = 19; // membarrier(QUERY, 0)
    t[135] = 20; // personality(0xffffffff)
    t[154] = 21; // modify_ldt(0|2)
                 // Tag 22..48: pure-argument validation rejects (non-security-relevant,
                 // non-EPERM/EACCES). Security-relevant syscalls must route through
                 // Tier-1/full so `audit_tier1_epilogue` / `audit_syscall_exit` runs.
    t[151] = 22;
    t[210] = 26;
    t[216] = 27;
    t[300] = 29;
    t[301] = 30;
    t[201] = 46; // time(NULL) -> realtime_ns / 1e9
    t[330] = 32;
    t[334] = 33;
    t[443] = 39;
    t[447] = 41;
    t[448] = 42;
    t[453] = 43;
    t
};

#[cfg(feature = "kcov")]
#[inline(always)]
pub fn is_tier0_candidate(_syscall_num: u64) -> bool {
    false
}

#[cfg(not(feature = "kcov"))]
#[inline(always)]
pub fn is_tier0_candidate(syscall_num: u64) -> bool {
    (syscall_num as usize) < TIER0_TABLE_LEN && TIER0_TAG[syscall_num as usize] != 0
}

#[cfg(feature = "kcov")]
#[inline(always)]
pub fn try_dispatch_tier0_leaf(
    _syscall_num: u64,
    _arg0: u64,
    _arg1: u64,
    _arg2: u64,
    _arg3: u64,
    _arg4: u64,
) -> Option<i64> {
    None
}

/// Ultra-compact zero-spill, zero-call Tier-0 inline fast path.
///
/// Checks all global fast-path blockers (GS identity, LSM permissive, audit
/// mode != All, deferred work == 0, port uncharges == 0) in ONE single 64-bit
/// load (`cpu_local::syscall_fast_blockers() == 0`), then validates per-CPU
/// periodic tick, IRETQ overlay, resched flags, and combined slow-event epoch.
#[cfg(not(feature = "kcov"))]
#[inline(always)]
pub fn try_dispatch_tier0_leaf(
    syscall_num: u64,
    arg0: u64,
    arg1: u64,
    arg2: u64,
    arg3: u64,
    arg4: u64,
) -> Option<i64> {
    if (syscall_num as usize) >= TIER0_TABLE_LEN {
        return None;
    }
    let tag = TIER0_TAG[syscall_num as usize];
    if tag == 0 || cpu_local::syscall_fast_blockers() != 0 || trace::TP_SYS_ENTER.is_enabled() {
        return None;
    }
    // SAFETY: `syscall_fast_blockers() == 0` guarantees `SYSCALL_BLOCKER_NOT_GS_IDENTITY == 0`
    // (`IdentityMethod::GsBase` active).
    let (cpu, per_cpu) = unsafe { cpu_local::try_current_cpu_id_and_data_gs_unchecked()? };
    let pid = crate::process::current_pid_on_cpu(cpu)?;
    let slot = crate::process::try_borrow_fast_leaf_slot_tier0(cpu, pid)?;
    let ret: i64 = match tag {
        1 => SyscallError::ENOSYS.as_i64(),
        2 => SyscallError::EINTR.as_i64(),
        3 => SyscallError::EINVAL.as_i64(),
        4 => 0,
        5 => {
            let v = slot.ns_tgid();
            if v == 0 {
                return None;
            }
            v as i64
        }
        6 => {
            let v = slot.ns_tid();
            if v == 0 {
                return None;
            }
            v as i64
        }
        7 => (slot.uid_gid() as u32) as i64,
        8 => ((slot.uid_gid() >> 32) as u32) as i64,
        9 => (slot.euid_egid() as u32) as i64,
        10 => ((slot.euid_egid() >> 32) as u32) as i64,
        11 => {
            let v = slot.ns_ppid();
            if v == u32::MAX {
                return None;
            }
            v as i64
        }
        12 => {
            let v = slot.ns_pgid();
            if v == u32::MAX {
                return None;
            }
            v as i64
        }
        13 if arg0 == 0 => {
            let v = slot.ns_pgid();
            if v == u32::MAX {
                return None;
            }
            v as i64
        }
        14 if arg0 == 0 => {
            let v = slot.ns_sid();
            if v == u32::MAX {
                return None;
            }
            v as i64
        }
        15 if arg0 == 0 && arg1 == 0 => (20i32 - slot.nice() as i32) as i64,
        16 if arg0 == 0 => {
            let brk = slot.brk_current();
            if brk == 0 {
                return None;
            }
            brk as i64
        }
        17 if (arg0 as i32) >= 0 && slot.groups_empty() => 0,
        19 if (arg0 as i32) == modern::MEMBARRIER_CMD_QUERY && (arg1 as u32) == 0 => {
            modern::MEMBARRIER_SUPPORTED_CMDS as i64
        }
        20 if (arg0 as u32) == u32::MAX => slot.personality() as i64,
        21 if matches!(arg0 as i32, 0 | 2) => {
            if (arg2 as usize) > 0 && arg1 == 0 {
                SyscallError::EFAULT.as_i64()
            } else {
                0
            }
        }
        22 if (arg0 as i32) == 0 || ((arg0 as i32) & !7) != 0 => SyscallError::EINVAL.as_i64(),
        26 if arg0 == 0 => SyscallError::EINVAL.as_i64(),
        27 => {
            if arg2 != 0 || (arg0 & 0xfff) != 0 || (arg1 & 0xfff) != 0 {
                SyscallError::EINVAL.as_i64()
            } else {
                SyscallError::EOPNOTSUPP.as_i64()
            }
        }
        29 if ((arg0 as u32) & !crate::fs_notify::FAN_VALID_INIT_FLAGS) != 0 => {
            SyscallError::EINVAL.as_i64()
        }
        30 if (arg0 as i32) < 0 => SyscallError::EBADF.as_i64(),
        32 => {
            if (arg0 as u32) != 0 || ((arg1 as u32) & !0x3) != 0 {
                SyscallError::EINVAL.as_i64()
            } else {
                SyscallError::ENOSPC.as_i64()
            }
        }
        33 if arg0 == 0 && (arg2 as i32) == 0 => SyscallError::EINVAL.as_i64(),
        39 if (arg0 as i32) < 0 => SyscallError::EBADF.as_i64(),
        41 if ((arg0 as u32) & !0o2000000) != 0 => SyscallError::EINVAL.as_i64(),
        42 if (arg1 as u32) != 0 => SyscallError::EINVAL.as_i64(),
        42 if (arg0 as i32) < 0 => SyscallError::EBADF.as_i64(),
        43 if ((arg2 as u32) & !1) != 0
            || (arg1 as usize) < 8
            || ((arg1 as usize) & 7) != 0
            || (arg0 != 0 && (arg0 & 0xfff) != 0) =>
        {
            SyscallError::EINVAL.as_i64()
        }
        46 if arg0 == 0 => (crate::time::realtime_ns() / 1_000_000_000) as i64,
        _ => return None,
    };
    // Post-check: `IF=0` on bare-metal Tier-0 prevents local IRQ interleaving;
    // checking `verify_seqlock`, `slow_event_seq`, and `per_cpu` flags ONCE here
    // (after the tag dispatch) keeps live register pressure low (zero spills).
    if !slot.verify_seqlock()
        || cpu_local::syscall_slow_event_seq_on_cpu(per_cpu) != slot.event_seq
        || per_cpu.has_periodic_tick_pending()
        || per_cpu.has_syscall_iretq_pending()
        || per_cpu
            .need_resched
            .load(core::sync::atomic::Ordering::Acquire)
        || crate::scheduler_hook::is_mandatory_desched_pending()
        || per_cpu
            .sched_pending_flags
            .load(core::sync::atomic::Ordering::Acquire)
            != 0
    {
        return None;
    }
    trace::increment_syscall_entry_and_exit_on_cpu(cpu);
    Some(ret)
}

/// Fast validation of a short (`<= 63` byte) NUL-terminated user string using
/// `copy_from_user_safe_on_cpu`; returns `Some(Ok(len))` on a valid short cstr,
/// `Some(Err(EFAULT))` on null/fault, or `None` to fall back to `with_user_path_str`.
#[cfg(not(feature = "kcov"))]
#[inline]
fn validate_short_user_cstr_on_cpu(
    cpu: usize,
    pid: ProcessId,
    ptr: *const u8,
) -> Option<Result<usize, SyscallError>> {
    if ptr.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let addr = ptr as usize;
    // Stay strictly within the same 4 KiB page so a 64-byte probe cannot cross
    // into an unmapped next page after the NUL terminator.
    let page_rem = 4096 - (addr & 0xfff);
    let probe_len = page_rem.min(64);
    let mut buf = [0u8; 64];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut buf[..probe_len], ptr).is_err() {
        return None;
    }
    buf[..probe_len].iter().position(|&b| b == 0).map(Ok)
}

#[cfg(not(feature = "kcov"))]
#[inline(never)]
fn emit_tier1_audit(
    syscall_num: u64,
    args: &[u64; 6],
    tgid: u64,
    audit_host_euid_egid: u64,
    audit_user_ns_id: u64,
) {
    if !audit::is_active() {
        return;
    }
    let clean_args = mask_audited_syscall_args(syscall_num, *args);
    let zero_arg = syscall_num == 112;
    let _ = audit::emit_syscall_fast_in_user_ns(
        syscall_num,
        &clean_args,
        zero_arg,
        AuditOutcome::Success,
        0,
        tgid as u32,
        audit_host_euid_egid as u32,
        (audit_host_euid_egid >> 32) as u32,
        audit_user_ns_id,
        crate::time::get_ticks(),
    );
}

#[cfg(not(feature = "kcov"))]
#[inline]
fn audit_tier1_epilogue(
    syscall_num: u64,
    args: [u64; 6],
    tgid: u64,
    audit_host_euid_egid: u64,
    audit_user_ns_id: u64,
    result: &SyscallResult,
) -> bool {
    match result {
        Ok(_) => {
            if audit::is_security_relevant_syscall(syscall_num, args[0], args[2], 0) {
                emit_tier1_audit(
                    syscall_num,
                    &args,
                    tgid,
                    audit_host_euid_egid,
                    audit_user_ns_id,
                );
                return true;
            }
            false
        }
        Err(err) => {
            let errno = err.as_i64() as i32;
            if audit::is_security_relevant_syscall(syscall_num, args[0], args[2], errno) {
                audit_fast_leaf_err(
                    syscall_num,
                    args,
                    tgid,
                    audit_host_euid_egid,
                    audit_user_ns_id,
                    *err,
                );
                return true;
            }
            false
        }
    }
}

#[cfg(not(feature = "kcov"))]
#[inline(never)]
fn tier1_epoll_pwait2_fast(
    epfd: i32,
    events: *mut u8,
    maxevents: i32,
    timeout_ptr: *const u8,
    files_ptr: usize,
    cap_ptr: usize,
) -> Option<SyscallResult> {
    let timeout_ms = if timeout_ptr.is_null() {
        -1i32
    } else {
        let mut raw = [0u8; 16];
        if crate::usercopy::copy_from_user_safe(&mut raw, timeout_ptr).is_err() {
            return Some(Err(SyscallError::EFAULT));
        }
        let tv_sec = i64::from_ne_bytes(raw[0..8].try_into().unwrap());
        let tv_nsec = i64::from_ne_bytes(raw[8..16].try_into().unwrap());
        if tv_sec < 0 || !(0..1_000_000_000).contains(&tv_nsec) {
            return Some(Err(SyscallError::EINVAL));
        }
        if tv_sec == 0 && tv_nsec == 0 {
            0i32
        } else {
            1i32
        }
    };
    sys_epoll_wait_fast_on_cpu(epfd, events, maxevents, timeout_ms, files_ptr, cap_ptr)
}

#[cfg(not(feature = "kcov"))]
#[inline(never)]
fn tier1_futex_wake_v2_fast(
    cpu: usize,
    pid: ProcessId,
    uaddr: usize,
    mask: u64,
    nr: i32,
) -> Option<SyscallResult> {
    if nr < 0 || mask == 0 || mask > u32::MAX as u64 || uaddr == 0 || (uaddr & 3) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let mut value_bytes = [0u8; 4];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut value_bytes, uaddr as *const u8)
        .is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    if !futex_has_active_buckets() {
        Some(Ok(0))
    } else {
        None
    }
}

#[cfg(not(feature = "kcov"))]
#[inline(never)]
fn tier1_futex_wait_v2_fast(
    cpu: usize,
    pid: ProcessId,
    uaddr: usize,
    val: u64,
    mask: u64,
) -> Option<SyscallResult> {
    if mask == 0
        || mask > u32::MAX as u64
        || val > u32::MAX as u64
        || uaddr == 0
        || (uaddr & 3) != 0
    {
        return Some(Err(SyscallError::EINVAL));
    }
    let mut value_bytes = [0u8; 4];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut value_bytes, uaddr as *const u8)
        .is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    if u32::from_ne_bytes(value_bytes) != val as u32 {
        Some(Err(SyscallError::EAGAIN))
    } else {
        None
    }
}

#[cfg(not(feature = "kcov"))]
#[inline(never)]
fn tier1_futex_waitv_fast(
    cpu: usize,
    pid: ProcessId,
    waiters_ptr: *const u8,
) -> Option<SyscallResult> {
    if waiters_ptr.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let mut raw = [0u8; 24];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut raw, waiters_ptr).is_err() {
        return Some(Err(SyscallError::EFAULT));
    }
    let val = u64::from_ne_bytes(raw[0..8].try_into().unwrap());
    let uaddr = u64::from_ne_bytes(raw[8..16].try_into().unwrap()) as usize;
    let wflags = u32::from_ne_bytes(raw[16..20].try_into().unwrap());
    let reserved = u32::from_ne_bytes(raw[20..24].try_into().unwrap());
    if reserved != 0
        || wflags != (2 | 128)
        || val > u32::MAX as u64
        || uaddr == 0
        || (uaddr & 3) != 0
    {
        return None;
    }
    let mut value_bytes = [0u8; 4];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut value_bytes, uaddr as *const u8)
        .is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    if u32::from_ne_bytes(value_bytes) != val as u32 {
        Some(Err(SyscallError::EAGAIN))
    } else {
        None
    }
}

#[cfg(not(feature = "kcov"))]
#[inline(never)]
fn tier1_futex_requeue_v2_fast(
    cpu: usize,
    pid: ProcessId,
    waiters_ptr: *const u8,
) -> Option<SyscallResult> {
    if waiters_ptr.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let mut raw = [0u8; 48];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut raw, waiters_ptr).is_err() {
        return Some(Err(SyscallError::EFAULT));
    }
    let val0 = u64::from_ne_bytes(raw[0..8].try_into().unwrap());
    let uaddr0 = u64::from_ne_bytes(raw[8..16].try_into().unwrap()) as usize;
    let fl0 = u32::from_ne_bytes(raw[16..20].try_into().unwrap());
    let r0 = u32::from_ne_bytes(raw[20..24].try_into().unwrap());
    let val1 = u64::from_ne_bytes(raw[24..32].try_into().unwrap());
    let uaddr1 = u64::from_ne_bytes(raw[32..40].try_into().unwrap()) as usize;
    let fl1 = u32::from_ne_bytes(raw[40..44].try_into().unwrap());
    let r1 = u32::from_ne_bytes(raw[44..48].try_into().unwrap());
    if r0 != 0
        || r1 != 0
        || fl0 != (2 | 128)
        || fl1 != (2 | 128)
        || val0 > u32::MAX as u64
        || val1 > u32::MAX as u64
        || uaddr0 == 0
        || (uaddr0 & 3) != 0
        || uaddr1 == 0
        || (uaddr1 & 3) != 0
    {
        return None;
    }
    if validate_user_ptr(uaddr1 as *const u8, core::mem::size_of::<u32>()).is_err() {
        return Some(Err(SyscallError::EFAULT));
    }
    let mut value_bytes = [0u8; 4];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut value_bytes, uaddr0 as *const u8)
        .is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    if u32::from_ne_bytes(value_bytes) != val0 as u32 {
        Some(Err(SyscallError::EAGAIN))
    } else {
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        if !futex_has_active_buckets() {
            Some(Ok(0))
        } else {
            None
        }
    }
}

/// Single-cache-line 512-bit membership bitmap for Tier-1 leaf syscalls,
/// replacing the 240-arm `if !matches!(syscall_num, ...)` pre-filter with a
/// 3-instruction `bt` check.
#[cfg(not(feature = "kcov"))]
const TIER1_BITMAP: [u64; 8] = {
    const N: &[usize] = &[
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 27,
        28, 31, 32, 33, 35, 36, 37, 38, 40, 41, 44, 45, 46, 47, 48, 50, 51, 52, 54, 55, 62, 63, 64,
        65, 66, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 89,
        90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 103, 105, 106, 109, 112, 113, 114, 116,
        117, 118, 119, 120, 122, 123, 125, 126, 127, 128, 129, 131, 132, 134, 135, 136, 137, 138,
        139, 141, 142, 143, 144, 145, 146, 147, 148, 151, 152, 153, 154, 155, 156, 157, 158, 160,
        161, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180,
        181, 182, 183, 184, 185, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199,
        200, 201, 202, 203, 204, 205, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219,
        220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 232, 233, 234, 235, 236, 237, 238,
        239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 257, 258, 260,
        261, 262, 263, 264, 265, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279,
        280, 281, 282, 283, 284, 285, 286, 287, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298,
        299, 300, 301, 302, 303, 304, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317,
        318, 320, 321, 323, 324, 326, 327, 328, 329, 330, 331, 332, 333, 334, 336, 424, 426, 427,
        428, 429, 430, 431, 432, 433, 434, 436, 437, 438, 439, 441, 442, 443, 444, 445, 446, 447,
        448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462, 463, 464, 465,
        466, 467, 468, 469, 470, 471, 472,
    ];
    let mut bm = [0u64; 8];
    let mut i = 0;
    while i < N.len() {
        let nr = N[i];
        bm[nr >> 6] |= 1u64 << (nr & 63);
        i += 1;
    }
    bm
};

/// Read CPU and task together in a non-sleeping region. A caller must reacquire
/// this pair after a handler that can block, even if it returned `None`.
#[inline(always)]
fn current_syscall_caller() -> Option<(usize, ProcessId)> {
    resolve_syscall_caller(crate::process::current_pid_on_cpu)
}

#[inline(always)]
fn resolve_syscall_caller(
    pid_on_cpu: impl FnOnce(usize) -> Option<ProcessId>,
) -> Option<(usize, ProcessId)> {
    let cpu = current_cpu_id();
    pid_on_cpu(cpu).map(|pid| (cpu, pid))
}

/// The descriptor-only leaf cannot resolve the current directory. Other
/// negative dirfds still need its pathname check before returning EBADF.
#[cfg(not(feature = "kcov"))]
#[inline]
fn tier1_fstatat_empty_path_eligible(dirfd: i32, flags: i32) -> bool {
    const AT_EMPTY_PATH: i32 = 0x1000;
    flags == AT_EMPTY_PATH && dirfd != AT_FDCWD
}

/// Tier-1 out-of-line fast path for usercopy, FD, VFS, MM, pipe,
/// poll/select/epoll, socket-meta, and timerfd leaf syscalls on clean cached tasks.
///
/// Explicitly `#[inline(never)]` so slow syscalls entering `syscall_dispatcher_full`
/// never carry this function's stack frame / register spills on the 32 KiB kernel stack.
#[cfg(not(feature = "kcov"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn try_dispatch_tier1_leaf(
    syscall_num: u64,
    arg0: u64,
    arg1: u64,
    arg2: u64,
    arg3: u64,
    arg4: u64,
    arg5: u64,
) -> Option<i64> {
    if syscall_num >= 512
        || (TIER1_BITMAP[(syscall_num as usize) >> 6] & (1u64 << (syscall_num & 63))) == 0
    {
        return None;
    }
    // Single-load entry check for `!GS_IDENTITY | !LSM_PERMISSIVE | AUDIT_ALL`.
    if (cpu_local::syscall_fast_blockers() & cpu_local::SYSCALL_BLOCKER_ENTRY_MASK) != 0 {
        return None;
    }
    let (cpu, pid) = current_syscall_caller()?;
    let slot = crate::process::try_borrow_fast_leaf_slot_on_cpu(cpu, pid)?;
    // Usercopy fault-in and some handlers can yield and migrate. Snapshot the
    // caller before any side effect, while this CPU still owns the cache slot.
    // Never re-read a possibly replaced slot or replay a completed syscall.
    let tgid = slot.tgid();
    let euid_egid = slot.euid_egid();
    let entry_is_root_user_ns = slot.is_root_user_ns();
    let (audit_host_euid_egid, audit_user_ns_id) =
        slot.audit_host_ids(euid_egid, entry_is_root_user_ns);
    let event_seq = slot.event_seq;
    if !slot.verify_seqlock() {
        return None;
    }
    let args = [arg0, arg1, arg2, arg3, arg4, arg5];
    let result: SyscallResult = match syscall_num {
        157 if arg0 == 16 => {
            let (lo, hi) = slot.comm_words();
            if !slot.verify_seqlock() {
                return None;
            }
            let mut comm = [0u8; 16];
            comm[0..8].copy_from_slice(&lo.to_ne_bytes());
            comm[8..16].copy_from_slice(&hi.to_ne_bytes());
            crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, arg1 as *mut u8, &comm)
                .map(|()| 0)
                .map_err(|_| SyscallError::EFAULT)
        }
        125 => {
            let (eff, perm, inh) = slot.caps();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_capget_fast(arg0 as *mut u8, arg1 as *mut u8, eff, perm, inh) {
                Some(r) => r,
                None => return None,
            }
        }
        204 if arg0 == 0 => {
            let allowed = slot.allowed_cpus();
            let cgroup_id = slot.cgroup_id();
            if !slot.verify_seqlock() {
                return None;
            }
            sys_sched_getaffinity_self_fast(arg1 as usize, arg2 as *mut u8, allowed, cgroup_id)
        }
        9 if arg0 == 0
            && arg1 == 0x1000
            && arg2 == 3
            && arg3 == 0x22
            && (arg4 as i32) == -1
            && arg5 == 0 =>
        {
            match sys_mmap_4k_anon_fast_on_cpu(cpu, pid) {
                Some(r) => r,
                None => return None,
            }
        }
        11 if arg1 == 0x1000 => match sys_munmap_4k_fast_on_cpu(cpu, pid, arg0 as usize) {
            Some(r) => r,
            None => return None,
        },
        13 if arg1 == 0 => {
            let non_dfl = slot.sigactions_non_dfl_mask();
            if !slot.verify_seqlock() {
                return None;
            }
            let signum = arg0 as i32;
            let sig_is_dfl = (1..=64).contains(&signum) && (non_dfl & (1u64 << (signum - 1))) == 0;
            if sig_is_dfl && arg3 == 8 && signum != 9 && signum != 19 {
                if arg2 != 0 {
                    crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, arg2 as *mut u8, &[0u8; 32])
                        .map(|()| 0)
                        .map_err(|_| SyscallError::EFAULT)
                } else {
                    Ok(0)
                }
            } else {
                sys_rt_sigaction_query_fast_on_cpu(
                    cpu,
                    pid,
                    signum,
                    arg2 as *mut u8,
                    arg3 as usize,
                    sig_is_dfl,
                )
            }
        }
        14 if arg1 == 0 && arg3 == 8 => {
            let blocked = slot.blocked();
            if !slot.verify_seqlock() {
                return None;
            }
            if arg2 != 0 {
                crate::usercopy::copy_to_user_safe_on_cpu(
                    cpu,
                    pid,
                    arg2 as *mut u8,
                    &blocked.to_ne_bytes(),
                )
                .map(|()| 0)
                .map_err(|_| SyscallError::EFAULT)
            } else {
                Ok(0)
            }
        }
        131 if arg0 == 0 => {
            let (sp, size, flags) = slot.altstack();
            if !slot.verify_seqlock() {
                return None;
            }
            let alt = crate::signal::SigAltStack { sp, size, flags };
            if alt.is_enabled() {
                // Userspace may have switched onto an enabled alternate stack
                // outside signal delivery; fall back to `sys_sigaltstack` to
                // derive `SS_ONSTACK` dynamically from the live frame RSP.
                return None;
            }
            if arg1 != 0 {
                let (out_sp, out_flags, out_size) = alt.as_stack_t_fields(0);
                let mut raw = [0u8; 24];
                raw[0..8].copy_from_slice(&out_sp.to_ne_bytes());
                raw[8..12].copy_from_slice(&out_flags.to_ne_bytes());
                raw[16..24].copy_from_slice(&out_size.to_ne_bytes());
                crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, arg1 as *mut u8, &raw)
                    .map(|()| 0)
                    .map_err(|_| SyscallError::EFAULT)
            } else {
                Ok(0)
            }
        }
        0 => {
            if uring_security::bpf_trampoline_site_active(
                uring_security::BpfTrampolineSite::VfsRead,
            ) {
                return None;
            }
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let tg_ptr = slot.thread_group_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_read_fast_on_cpu(
                cpu,
                pid,
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as usize,
                files_ptr,
                cap_ptr,
                tg_ptr,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        1 => {
            if uring_security::bpf_trampoline_site_active(
                uring_security::BpfTrampolineSite::VfsWrite,
            ) {
                return None;
            }
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let fsize_inf = slot.rlim_fsize_cur() == crate::process::RLIM_INFINITY;
            if !fsize_inf || !slot.verify_seqlock() {
                return None;
            }
            match sys_write_fast_on_cpu(
                cpu,
                pid,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as usize,
                files_ptr,
                cap_ptr,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        17 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_pread64_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as usize,
                arg3 as i64,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        18 => {
            let files_ptr = slot.files_table_ptr();
            let fsize_inf = slot.rlim_fsize_cur() == crate::process::RLIM_INFINITY;
            if !fsize_inf || !slot.verify_seqlock() {
                return None;
            }
            match sys_pwrite64_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as usize,
                arg3 as i64,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        19 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_readv_fast_on_cpu(files_ptr, arg0 as i32, arg1 as *const Iovec, arg2 as i32) {
                Some(r) => r,
                None => return None,
            }
        }
        20 => {
            let files_ptr = slot.files_table_ptr();
            let fsize_inf = slot.rlim_fsize_cur() == crate::process::RLIM_INFINITY;
            if !fsize_inf || !slot.verify_seqlock() {
                return None;
            }
            match sys_writev_fast_on_cpu(files_ptr, arg0 as i32, arg1 as *const Iovec, arg2 as i32)
            {
                Some(r) => r,
                None => return None,
            }
        }
        295 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_preadv_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                arg0 as i32,
                arg1 as *const Iovec,
                arg2 as i32,
                arg3,
                arg4,
                0,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        296 => {
            let files_ptr = slot.files_table_ptr();
            let fsize_inf = slot.rlim_fsize_cur() == crate::process::RLIM_INFINITY;
            if !fsize_inf || !slot.verify_seqlock() {
                return None;
            }
            match sys_pwritev_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                arg0 as i32,
                arg1 as *const Iovec,
                arg2 as i32,
                arg3,
                arg4,
                0,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        327 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_preadv_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                arg0 as i32,
                arg1 as *const Iovec,
                arg2 as i32,
                arg3,
                arg4,
                arg5 as u32,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        328 => {
            let files_ptr = slot.files_table_ptr();
            let fsize_inf = slot.rlim_fsize_cur() == crate::process::RLIM_INFINITY;
            if !fsize_inf || !slot.verify_seqlock() {
                return None;
            }
            match sys_pwritev_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                arg0 as i32,
                arg1 as *const Iovec,
                arg2 as i32,
                arg3,
                arg4,
                arg5 as u32,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        24 => {
            if !crate::scheduler_hook::syscall_return_is_idle()
                || crate::process::is_pending_irq_kill(pid)
                || crate::process::is_thread_autoreap_marked(pid)
                || !crate::scheduler_hook::can_fast_voluntary_yield_noop(cpu)
            {
                return None;
            }
            Ok(0)
        }
        324 if arg0 == 0 && arg1 == 0 => sys_membarrier(0, 0, arg2 as i32),
        10 if arg1 <= 4096 => sys_mprotect(arg0 as usize, arg1 as usize, arg2 as i32),
        28 if arg1 <= 4096 && arg2 == 4 => {
            sys_madvise_on_cpu(cpu, pid, arg0 as usize, arg1 as usize, arg2 as i32)
        }
        22 => sys_pipe2_on_cpu(cpu, pid, arg0 as *mut i32, 0),
        293 => sys_pipe2_on_cpu(cpu, pid, arg0 as *mut i32, arg1 as i32),
        78 => {
            let vfs_cg = slot.cgroup_id();
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_getdents_fast_on_cpu(
                cpu,
                pid,
                arg0 as i32,
                arg1 as *mut u8,
                (arg2 as u32) as usize,
                vfs_cg,
                files_ptr,
            ) {
                Some(r) => r,
                None => sys_getdents(arg0 as u32, arg1 as *mut u8, arg2 as u32),
            }
        }
        217 => {
            let vfs_cg = slot.cgroup_id();
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_getdents64_fast_on_cpu(
                cpu,
                pid,
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as usize,
                vfs_cg,
                files_ptr,
            ) {
                Some(r) => r,
                None => {
                    sys_getdents64_with_cgroup(arg0 as i32, arg1 as *mut u8, arg2 as usize, vfs_cg)
                }
            }
        }
        3 => {
            let tgid = tgid as ProcessId;
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_close_fast_on_cpu(cpu, pid, tgid, arg0 as i32, files_ptr, cap_ptr) {
                Some(r) => r,
                None => return None,
            }
        }
        32 => {
            let nofile = slot.rlim_nofile_cur();
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_dup_fast_on_cpu(cpu, pid, arg0 as i32, nofile, files_ptr, cap_ptr) {
                Some(r) => r,
                None => return None,
            }
        }
        33 => {
            let nofile = slot.rlim_nofile_cur();
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_dup_target_fast_on_cpu(
                cpu,
                pid,
                arg0 as i32,
                arg1 as i32,
                0,
                false,
                nofile,
                files_ptr,
                cap_ptr,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        292 => {
            let nofile = slot.rlim_nofile_cur();
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_dup_target_fast_on_cpu(
                cpu,
                pid,
                arg0 as i32,
                arg1 as i32,
                arg2 as i32,
                true,
                nofile,
                files_ptr,
                cap_ptr,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        5 => {
            let is_root_user_ns = slot.is_root_user_ns();
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_fstat_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                arg0 as i32,
                arg1 as *mut VfsStat,
                is_root_user_ns,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        138 => match sys_fstatfs_fast_on_cpu(cpu, pid, arg0 as i32, arg1 as *mut u8) {
            Some(r) => r,
            None => return None,
        },
        77 => {
            let fsize_inf = slot.rlim_fsize_cur() == crate::process::RLIM_INFINITY;
            if !fsize_inf || !slot.verify_seqlock() {
                return None;
            }
            match sys_ftruncate_fast_on_cpu(cpu, pid, arg0 as i32, arg1 as i64) {
                Some(r) => r,
                None => return None,
            }
        }
        41 if arg0 as u32 == AF_UNIX => {
            if !slot.is_root_user_ns() {
                return None;
            }
            let tgid = tgid as ProcessId;
            let creds = slot.creds();
            let net_ns_id = slot.net_ns_id();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_unix_socket_fast_on_cpu(
                cpu,
                pid,
                tgid,
                creds,
                net_ns_id,
                arg1 as i32,
                arg2 as i32,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        44 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let net_ns_id = cap::NamespaceId(slot.net_ns_id());
            if !slot.verify_seqlock() {
                return None;
            }
            if arg4 == 0 {
                match sys_sendto_unix_fast_on_cpu(
                    cpu,
                    pid,
                    files_ptr,
                    cap_ptr,
                    net_ns_id,
                    arg0 as i32,
                    arg1 as *const u8,
                    arg2 as usize,
                    arg3 as u32,
                ) {
                    Some(r) => r,
                    None => return None,
                }
            } else {
                match sys_sendto_udp_fast_on_cpu(
                    cpu,
                    pid,
                    files_ptr,
                    cap_ptr,
                    net_ns_id,
                    arg0 as i32,
                    arg1 as *const u8,
                    arg2 as usize,
                    arg3 as u32,
                    arg4 as *const SockAddrIn,
                    arg5 as u32,
                ) {
                    Some(r) => r,
                    None => return None,
                }
            }
        }
        45 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let net_ns_id = cap::NamespaceId(slot.net_ns_id());
            if !slot.verify_seqlock() {
                return None;
            }
            if arg4 == 0 {
                if let Some(r) = sys_recvfrom_unix_fast_on_cpu(
                    cpu,
                    pid,
                    files_ptr,
                    cap_ptr,
                    net_ns_id,
                    arg0 as i32,
                    arg1 as *mut u8,
                    arg2 as usize,
                    arg3 as u32,
                ) {
                    r
                } else if let Some(r) = sys_recvfrom_udp_fast_on_cpu(
                    cpu,
                    pid,
                    files_ptr,
                    cap_ptr,
                    net_ns_id,
                    arg0 as i32,
                    arg1 as *mut u8,
                    arg2 as usize,
                    arg3 as u32,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                ) {
                    r
                } else {
                    return None;
                }
            } else {
                match sys_recvfrom_udp_fast_on_cpu(
                    cpu,
                    pid,
                    files_ptr,
                    cap_ptr,
                    net_ns_id,
                    arg0 as i32,
                    arg1 as *mut u8,
                    arg2 as usize,
                    arg3 as u32,
                    arg4 as *mut SockAddrIn,
                    arg5 as *mut u32,
                ) {
                    Some(r) => r,
                    None => return None,
                }
            }
        }
        7 => match sys_poll_1fd_fast_on_cpu(cpu, pid, arg0, arg1, arg2, false, 0) {
            Some(r) => r,
            None => return None,
        },
        271 if arg3 == 0 => match sys_poll_1fd_fast_on_cpu(cpu, pid, arg0, arg1, arg2, true, 0) {
            Some(r) => r,
            None => return None,
        },
        23 => match sys_select_fast_on_cpu(
            cpu,
            pid,
            arg0 as i32,
            arg1 as *mut u8,
            arg2 as *mut u8,
            arg3 as *mut u8,
            arg4 as *mut u8,
            0,
            false,
        ) {
            Some(r) => r,
            None => return None,
        },
        270 => match sys_select_fast_on_cpu(
            cpu,
            pid,
            arg0 as i32,
            arg1 as *mut u8,
            arg2 as *mut u8,
            arg3 as *mut u8,
            arg4 as *mut u8,
            arg5,
            true,
        ) {
            Some(r) => r,
            None => return None,
        },
        232 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_epoll_wait_fast_on_cpu(
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as i32,
                arg3 as i32,
                files_ptr,
                cap_ptr,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        281 if arg4 == 0 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_epoll_wait_fast_on_cpu(
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as i32,
                arg3 as i32,
                files_ptr,
                cap_ptr,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        233 => {
            let tgid = tgid as ProcessId;
            let net_ns_id = slot.net_ns_id();
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_epoll_ctl_fast_on_cpu(
                arg0 as i32,
                arg1 as i32,
                arg2 as i32,
                arg3 as *const u8,
                tgid,
                net_ns_id,
                files_ptr,
                cap_ptr,
            ) {
                Some(r) => r,
                None => sys_epoll_ctl(
                    arg0 as i32,
                    arg1 as i32,
                    arg2 as i32,
                    arg3 as *const u8,
                    None,
                ),
            }
        }
        51 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let net_ns_id = cap::NamespaceId::new(slot.net_ns_id());
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_getsockname_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                cap_ptr,
                net_ns_id,
                arg0 as i32,
                arg1 as *mut SockAddrIn,
                arg2 as *mut u32,
            ) {
                Some(r) => r,
                None => {
                    sys_getsockname(arg0 as i32, arg1 as *mut SockAddrIn, arg2 as *mut u32, None)
                }
            }
        }
        54 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let net_ns_id = cap::NamespaceId::new(slot.net_ns_id());
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_setsockopt_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                cap_ptr,
                net_ns_id,
                arg0 as i32,
                arg1 as i32,
                arg2 as i32,
                arg3 as *const u8,
                arg4 as u32,
            ) {
                Some(r) => r,
                None => sys_setsockopt(
                    arg0 as i32,
                    arg1 as i32,
                    arg2 as i32,
                    arg3 as *const u8,
                    arg4 as u32,
                    None,
                ),
            }
        }
        55 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let net_ns_id = cap::NamespaceId::new(slot.net_ns_id());
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_getsockopt_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                cap_ptr,
                net_ns_id,
                arg0 as i32,
                arg1 as i32,
                arg2 as i32,
                arg3 as *mut u8,
                arg4 as *mut u32,
            ) {
                Some(r) => r,
                None => sys_getsockopt(
                    arg0 as i32,
                    arg1 as i32,
                    arg2 as i32,
                    arg3 as *mut u8,
                    arg4 as *mut u32,
                    None,
                ),
            }
        }
        286 => sys_timerfd_settime(arg0 as i32, arg1 as u32, arg2 as *const u8, arg3 as *mut u8),
        287 => sys_timerfd_gettime(arg0 as i32, arg1 as *mut u8),
        79 => match sys_getcwd_fast(arg0 as *mut u8, arg1 as usize) {
            Some(r) => r,
            None => return None,
        },
        4 | 6 => {
            if !slot.root_abs_fast() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_stat_abs_fast(
                arg0 as *const u8,
                arg1 as *mut VfsStat,
                syscall_num == 4,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        262 if tier1_fstatat_empty_path_eligible(arg0 as i32, arg3 as i32) => {
            let is_root_user_ns = slot.is_root_user_ns();
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_fstat_empty_path_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *mut VfsStat,
                is_root_user_ns,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        262 if (arg3 as i32 & !0x100) == 0 => {
            if !slot.root_abs_fast() {
                return None;
            }
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_stat_at_fast(
                files_ptr,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *mut VfsStat,
                (arg3 as i32 & 0x100) == 0,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        332 => {
            if !slot.root_abs_fast() {
                return None;
            }
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_statx_at_fast(
                files_ptr,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as i32,
                arg4 as *mut u8,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        21 => {
            if !slot.root_abs_fast() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            let euid = euid_egid as u32;
            let egid = (euid_egid >> 32) as u32;
            match sys_access_abs_fast(
                arg0 as *const u8,
                arg1 as i32,
                true,
                euid,
                egid,
                euid,
                egid,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        439 if (arg3 as i32 & !(0x100 | 0x200)) == 0 => {
            if !slot.root_abs_fast() {
                return None;
            }
            let files_ptr = slot.files_table_ptr();
            let uid_gid = slot.uid_gid();
            if !slot.verify_seqlock() {
                return None;
            }
            let euid = euid_egid as u32;
            let egid = (euid_egid >> 32) as u32;
            let use_eff = (arg3 as i32 & 0x200) != 0;
            let (check_uid, check_gid) = if use_eff {
                (euid, egid)
            } else {
                (uid_gid as u32, (uid_gid >> 32) as u32)
            };
            match sys_access_at_fast(
                files_ptr,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as i32,
                (arg3 as i32 & 0x100) == 0,
                check_uid,
                check_gid,
                euid,
                egid,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        89 => {
            if !slot.root_abs_fast() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_readlink_abs_fast(
                arg0 as *const u8,
                arg1 as *mut u8,
                arg2 as usize,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        267 => {
            if !slot.root_abs_fast() {
                return None;
            }
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_readlink_at_fast(
                files_ptr,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *mut u8,
                arg3 as usize,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        137 => {
            if !slot.root_abs_fast() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_statfs_abs_fast(
                arg0 as *const u8,
                arg1 as *mut u8,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        280 if arg1 != 0 => {
            if !slot.root_abs_fast() {
                return None;
            }
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_utimensat_at_fast(
                files_ptr,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *const u8,
                arg3 as i32,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        87 => {
            if !slot.root_abs_fast() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_unlink_abs_fast(
                arg0 as *const u8,
                Some(false),
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        263 if (arg0 as i32) == AT_FDCWD && (arg2 as i32 == 0 || arg2 as i32 == 0x200) => {
            if !slot.root_abs_fast() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            let must_dir = Some((arg2 as i32) == 0x200);
            match sys_unlink_abs_fast(
                arg1 as *const u8,
                must_dir,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        86 => {
            if !slot.root_abs_fast() || !slot.fsuid_eq_euid() || !slot.fsgid_eq_egid() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_link_abs_fast(
                arg0 as *const u8,
                arg1 as *const u8,
                false,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        265 if (arg0 as i32) == AT_FDCWD
            && (arg2 as i32) == AT_FDCWD
            && (arg4 as i32 & !0x400) == 0 =>
        {
            if !slot.root_abs_fast() || !slot.fsuid_eq_euid() || !slot.fsgid_eq_egid() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_link_abs_fast(
                arg1 as *const u8,
                arg3 as *const u8,
                (arg4 as i32 & 0x400) != 0,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        82 => {
            if !slot.root_abs_fast() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_rename_abs_fast(
                arg0 as *const u8,
                arg1 as *const u8,
                false,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        264 if (arg0 as i32) == AT_FDCWD && (arg2 as i32) == AT_FDCWD => {
            if !slot.root_abs_fast() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_rename_abs_fast(
                arg1 as *const u8,
                arg3 as *const u8,
                false,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        316 if (arg0 as i32) == AT_FDCWD
            && (arg2 as i32) == AT_FDCWD
            && (arg4 == 0 || arg4 == 1) =>
        {
            if !slot.root_abs_fast() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_rename_abs_fast(
                arg1 as *const u8,
                arg3 as *const u8,
                arg4 == 1,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        83 => {
            if !slot.root_abs_fast() {
                return None;
            }
            let fs_ptr = slot.fs_ctx_ptr();
            if fs_ptr == 0 || !slot.verify_seqlock() {
                return None;
            }
            let umask = unsafe { (*(fs_ptr as *const crate::fs_context::FsContextHandle)).umask() };
            match sys_mkdir_abs_fast(
                arg0 as *const u8,
                arg1 as u32,
                umask,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        258 if (arg0 as i32) == AT_FDCWD => {
            if !slot.root_abs_fast() {
                return None;
            }
            let fs_ptr = slot.fs_ctx_ptr();
            if fs_ptr == 0 || !slot.verify_seqlock() {
                return None;
            }
            let umask = unsafe { (*(fs_ptr as *const crate::fs_context::FsContextHandle)).umask() };
            match sys_mkdir_abs_fast(
                arg1 as *const u8,
                arg2 as u32,
                umask,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        84 => {
            if !slot.root_abs_fast() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_unlink_abs_fast(
                arg0 as *const u8,
                Some(true),
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        90 => {
            if !slot.root_abs_fast() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_chmod_abs_fast(
                arg0 as *const u8,
                arg1 as u32,
                false,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        268 if (arg0 as i32) == AT_FDCWD => {
            if !slot.root_abs_fast() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_chmod_abs_fast(
                arg1 as *const u8,
                arg2 as u32,
                false,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        452 if (arg0 as i32) == AT_FDCWD && (arg3 as i32 & !0x100) == 0 => {
            if !slot.root_abs_fast() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_chmod_abs_fast(
                arg1 as *const u8,
                arg2 as u32,
                (arg3 as i32 & 0x100) != 0,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        2 => {
            if !slot.root_abs_fast() {
                return None;
            }
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let cgroup_id = slot.cgroup_id();
            let nofile = slot.rlim_nofile_cur();
            let fs_ptr = slot.fs_ctx_ptr();
            if fs_ptr == 0 || !slot.verify_seqlock() {
                return None;
            }
            let umask = if (arg1 as u32 & 0o100) != 0 {
                unsafe { (*(fs_ptr as *const crate::fs_context::FsContextHandle)).umask() }
            } else {
                0
            };
            match sys_open_abs_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                cap_ptr,
                cgroup_id,
                arg0 as *const u8,
                arg1 as u32,
                arg2 as u32,
                umask,
                audit_host_euid_egid,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
                nofile,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        85 => {
            // creat(path, mode) == open(path, O_CREAT | O_WRONLY | O_TRUNC, mode)
            const CREAT_FLAGS: u32 = 0o100 | 0o1 | 0o1000;
            if !slot.root_abs_fast() {
                return None;
            }
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let cgroup_id = slot.cgroup_id();
            let nofile = slot.rlim_nofile_cur();
            let fs_ptr = slot.fs_ctx_ptr();
            if fs_ptr == 0 || !slot.verify_seqlock() {
                return None;
            }
            let umask = unsafe { (*(fs_ptr as *const crate::fs_context::FsContextHandle)).umask() };
            match sys_open_abs_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                cap_ptr,
                cgroup_id,
                arg0 as *const u8,
                CREAT_FLAGS,
                arg1 as u32,
                umask,
                audit_host_euid_egid,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
                nofile,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        257 => {
            if uring_security::bpf_trampoline_site_active(
                uring_security::BpfTrampolineSite::SysOpenat,
            ) {
                return None;
            }
            if !slot.root_abs_fast() {
                return None;
            }
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let cgroup_id = slot.cgroup_id();
            let nofile = slot.rlim_nofile_cur();
            let fs_ptr = slot.fs_ctx_ptr();
            if fs_ptr == 0 || !slot.verify_seqlock() {
                return None;
            }
            let umask = if (arg2 as u32 & 0o100) != 0 {
                unsafe { (*(fs_ptr as *const crate::fs_context::FsContextHandle)).umask() }
            } else {
                0
            };
            match sys_open_at_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                cap_ptr,
                cgroup_id,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as u32,
                arg3 as u32,
                umask,
                audit_host_euid_egid,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
                nofile,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        437 => {
            if !slot.root_abs_fast() {
                return None;
            }
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let cgroup_id = slot.cgroup_id();
            let nofile = slot.rlim_nofile_cur();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_openat2_rdonly_at_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                cap_ptr,
                cgroup_id,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *const OpenHow,
                arg3 as usize,
                audit_host_euid_egid,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
                nofile,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        8 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_lseek_fast_on_cpu(files_ptr, arg0 as i32, arg1 as i64, arg2 as i32) {
                Some(r) => r,
                None => return None,
            }
        }
        72 if arg1 == 1 || arg1 == 3 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_fcntl_get_fast_on_cpu(files_ptr, arg0 as i32, arg1 as i32) {
                Some(r) => r,
                None => return None,
            }
        }
        74 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_fsync_fast_on_cpu(files_ptr, arg0 as i32) {
                Some(r) => r,
                None => return None,
            }
        }
        95 => sys_umask_fast_on_cpu(cpu, pid, arg0 as u32),
        98 if arg0 == 0 => sys_getrusage(0, arg1 as *mut u8, None),
        100 => sys_times_on_cpu(cpu, pid, arg0 as *mut u8),
        202 => {
            let op_u32 = arg1 as u32;
            if op_u32 == (1 | 0x80) {
                // FUTEX_WAKE_PRIVATE: zero-bucket inline fast path. Private wakes
                // key on the virtual address without dereferencing `*uaddr`, so
                // unlock-and-munmap patterns succeed cleanly when no waiters exist.
                // Non-private wakes fall through so `resolve_futex_key` validates
                // mapping permissions consistently whether or not buckets are active.
                let uaddr = arg0 as usize;
                if uaddr == 0 {
                    Err(SyscallError::EFAULT)
                } else if (uaddr & 3) != 0 {
                    Err(SyscallError::EINVAL)
                } else if let Err(err) =
                    validate_user_ptr(uaddr as *const u8, core::mem::size_of::<u32>())
                {
                    Err(err)
                } else {
                    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
                    if !futex_has_active_buckets() {
                        Ok(0)
                    } else {
                        sys_futex(
                            uaddr,
                            arg1 as i32,
                            arg2 as u32,
                            arg3 as usize,
                            arg4 as usize,
                            arg5 as u32,
                        )
                    }
                }
            } else if op_u32 == 0x80 && arg3 == 0 {
                // FUTEX_WAIT_PRIVATE with NULL timeout:
                // fast EAGAIN check before touching wait queues or frame owner.
                let uaddr = arg0 as usize;
                if uaddr == 0 {
                    Err(SyscallError::EFAULT)
                } else if (uaddr & 3) != 0 {
                    Err(SyscallError::EINVAL)
                } else {
                    let mut value_bytes = [0u8; 4];
                    match crate::usercopy::copy_from_user_safe_on_cpu(
                        cpu,
                        pid,
                        &mut value_bytes,
                        uaddr as *const u8,
                    ) {
                        Err(()) => Err(SyscallError::EFAULT),
                        Ok(()) => {
                            let cur = u32::from_ne_bytes(value_bytes);
                            if cur != arg2 as u32 {
                                Err(SyscallError::EAGAIN)
                            } else {
                                return None;
                            }
                        }
                    }
                }
            } else {
                return None;
            }
        }
        228 => sys_clock_gettime_on_cpu(cpu, pid, arg0 as i32, arg1 as *mut TimeSpec),
        229 => sys_clock_getres_on_cpu(cpu, pid, arg0 as i32, arg1 as *mut TimeSpec),
        96 => sys_gettimeofday_on_cpu(cpu, pid, arg0 as *mut TimeVal, arg1 as usize),
        309 => sys_getcpu_on_cpu(cpu, pid, arg0 as *mut u32, arg1 as *mut u32),
        62 => {
            let non_dfl = slot.sigactions_non_dfl_mask();
            let blocked = slot.blocked();
            let ns_tid = slot.ns_tid();
            let ns_tgid = slot.ns_tgid();
            let uid_gid = slot.uid_gid();
            let tg_ptr = slot.thread_group_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            let sig_i32 = arg1 as i32;
            if sig_i32 == 0
                && lsm::is_permissive_noop()
                && tgid == pid as u64
                && ns_tgid != 0
                && (arg0 as i32) > 0
                && (arg0 as u64) == ns_tgid
            {
                Ok(0)
            } else {
                let sig_is_dfl =
                    (1..=64).contains(&sig_i32) && (non_dfl & (1u64 << (sig_i32 - 1))) == 0;
                let fast_res = if sig_is_dfl
                    && tg_ptr != 0
                    && tgid == pid as u64
                    && (arg0 as i32) > 0
                    && (arg0 as u64) == ns_tid
                {
                    let visible_pid = if ns_tgid != 0 { ns_tgid } else { tgid };
                    sys_kill_self_blocked_direct(
                        tg_ptr,
                        visible_pid,
                        uid_gid as u32,
                        sig_i32,
                        blocked,
                    )
                } else {
                    None
                };
                let fast_res = fast_res.or_else(|| {
                    sys_kill_self_blocked_fast_on_cpu(cpu, pid, arg0 as i32, sig_i32, sig_is_dfl)
                });
                match fast_res {
                    Some((r, true)) => r,
                    _ => return None,
                }
            }
        }
        63 => {
            if arg0 == 0 {
                Err(SyscallError::EFAULT)
            } else if !sys::is_uts_modified() {
                crate::usercopy::copy_to_user_safe_on_cpu(
                    cpu,
                    pid,
                    arg0 as *mut u8,
                    &sys::DEFAULT_UTS_BYTES,
                )
                .map(|()| 0)
                .map_err(|_| SyscallError::EFAULT)
            } else {
                sys_uname(arg0 as *mut UtsName)
            }
        }
        99 => {
            let cg = slot.cgroup_id();
            if !slot.verify_seqlock() {
                return None;
            }
            sys_sysinfo_on_cpu(cpu, pid, arg0 as *mut u8, cg)
        }
        127 if arg1 == 8 => {
            if slot.blocked_sig_seq() != crate::process::blocked_signal_seq()
                || !slot.verify_seqlock()
            {
                return None;
            }
            if arg0 == 0 {
                Err(SyscallError::EFAULT)
            } else {
                crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, arg0 as *mut u8, &[0u8; 8])
                    .map(|()| 0)
                    .map_err(|_| SyscallError::EFAULT)
            }
        }
        118 => {
            let uid_gid = slot.uid_gid();
            let suid_sgid = slot.suid_sgid();
            if !slot.verify_seqlock() {
                return None;
            }
            if arg0 == 0 || arg1 == 0 || arg2 == 0 {
                Err(SyscallError::EFAULT)
            } else {
                crate::usercopy::copy_to_user_u32_triple_on_cpu(
                    cpu,
                    pid,
                    arg0 as *mut u32,
                    uid_gid as u32,
                    arg1 as *mut u32,
                    euid_egid as u32,
                    arg2 as *mut u32,
                    suid_sgid as u32,
                )
                .map(|()| 0)
                .map_err(|_| SyscallError::EFAULT)
            }
        }
        120 => {
            let uid_gid = slot.uid_gid();
            let suid_sgid = slot.suid_sgid();
            if !slot.verify_seqlock() {
                return None;
            }
            if arg0 == 0 || arg1 == 0 || arg2 == 0 {
                Err(SyscallError::EFAULT)
            } else {
                crate::usercopy::copy_to_user_u32_triple_on_cpu(
                    cpu,
                    pid,
                    arg0 as *mut u32,
                    (uid_gid >> 32) as u32,
                    arg1 as *mut u32,
                    (euid_egid >> 32) as u32,
                    arg2 as *mut u32,
                    (suid_sgid >> 32) as u32,
                )
                .map(|()| 0)
                .map_err(|_| SyscallError::EFAULT)
            }
        }
        97 => {
            if arg0 as u32 == crate::process::RLIMIT_NOFILE as u32 && arg1 != 0 {
                let packed = slot.rlim_nofile_packed();
                let cur = packed as u32;
                let max = (packed >> 32) as u32;
                if cur != u32::MAX && max != u32::MAX {
                    if !slot.verify_seqlock() {
                        return None;
                    }
                    let mut raw = [0u8; 16];
                    raw[0..8].copy_from_slice(&(cur as u64).to_ne_bytes());
                    raw[8..16].copy_from_slice(&(max as u64).to_ne_bytes());
                    crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, arg1 as *mut u8, &raw)
                        .map(|()| 0)
                        .map_err(|_| SyscallError::EFAULT)
                } else {
                    let ext = slot.to_ext_cache();
                    if !slot.verify_seqlock() {
                        return None;
                    }
                    sys_getrlimit(arg0 as u32, arg1 as *mut u8, None, Some(&ext))
                }
            } else {
                let ext = slot.to_ext_cache();
                if !slot.verify_seqlock() {
                    return None;
                }
                sys_getrlimit(arg0 as u32, arg1 as *mut u8, None, Some(&ext))
            }
        }
        302 if (arg0 as i32) == 0 && arg2 == 0 => {
            if arg1 as u32 == crate::process::RLIMIT_NOFILE as u32 {
                let packed = slot.rlim_nofile_packed();
                let cur = packed as u32;
                let max = (packed >> 32) as u32;
                if cur != u32::MAX && max != u32::MAX {
                    if !slot.verify_seqlock() {
                        return None;
                    }
                    if arg3 == 0 {
                        Ok(0)
                    } else {
                        let mut raw = [0u8; 16];
                        raw[0..8].copy_from_slice(&(cur as u64).to_ne_bytes());
                        raw[8..16].copy_from_slice(&(max as u64).to_ne_bytes());
                        crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, arg3 as *mut u8, &raw)
                            .map(|()| 0)
                            .map_err(|_| SyscallError::EFAULT)
                    }
                } else {
                    let ext = slot.to_ext_cache();
                    if !slot.verify_seqlock() {
                        return None;
                    }
                    sys_prlimit64(
                        0,
                        arg1 as u32,
                        core::ptr::null(),
                        arg3 as *mut u8,
                        None,
                        Some(&ext),
                    )
                }
            } else {
                let ext = slot.to_ext_cache();
                if !slot.verify_seqlock() {
                    return None;
                }
                sys_prlimit64(
                    0,
                    arg1 as u32,
                    core::ptr::null(),
                    arg3 as *mut u8,
                    None,
                    Some(&ext),
                )
            }
        }
        302 if (arg0 as i32) == 0
            && arg2 != 0
            && arg3 == 0
            && arg1 as u32 == crate::process::RLIMIT_NOFILE as u32 =>
        {
            let packed = slot.rlim_nofile_packed();
            let cur_cached = packed as u32;
            let max_cached = (packed >> 32) as u32;
            if cur_cached == u32::MAX || max_cached == u32::MAX || !slot.verify_seqlock() {
                return None;
            }
            let mut raw = [0u8; 16];
            if crate::usercopy::copy_from_user_no_fault(&mut raw, arg2 as *const u8).is_err() {
                return None;
            }
            let new_cur = u64::from_ne_bytes(raw[0..8].try_into().unwrap());
            let new_max = u64::from_ne_bytes(raw[8..16].try_into().unwrap());
            if new_cur == cur_cached as u64 && new_max == max_cached as u64 {
                Ok(0)
            } else {
                return None;
            }
        }
        318 if arg1 <= 64 && arg2 == 0 => sys_getrandom(arg0 as *mut u8, arg1 as usize, 0),
        // Extended VFS I/O, zero-copy & FD management leaf fast paths
        40 => {
            let files_ptr = slot.files_table_ptr();
            let fsize_inf = slot.rlim_fsize_cur() == crate::process::RLIM_INFINITY;
            if !fsize_inf || !slot.verify_seqlock() {
                return None;
            }
            match sys_sendfile_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                arg0 as i32,
                arg1 as i32,
                arg2 as *mut i64,
                arg3 as usize,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        326 => {
            let files_ptr = slot.files_table_ptr();
            let fsize_inf = slot.rlim_fsize_cur() == crate::process::RLIM_INFINITY;
            if !fsize_inf || !slot.verify_seqlock() {
                return None;
            }
            match sys_copy_file_range_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                arg0 as i32,
                arg1 as *mut i64,
                arg2 as i32,
                arg3 as *mut i64,
                arg4 as usize,
                arg5 as u32,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        275 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_splice_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                arg0 as i32,
                arg1 as *mut i64,
                arg2 as i32,
                arg3 as *mut i64,
                arg4 as usize,
                arg5 as u32,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        276 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_tee_fast_on_cpu(
                files_ptr,
                arg0 as i32,
                arg1 as i32,
                arg2 as usize,
                arg3 as u32,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        278 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_vmsplice_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as usize,
                arg3 as u32,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        306 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_syncfs_fast_on_cpu(files_ptr, arg0 as i32) {
                Some(r) => r,
                None => return None,
            }
        }
        221 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_fadvise64_fast_on_cpu(
                files_ptr,
                arg0 as i32,
                arg1 as i64,
                arg2 as i64,
                arg3 as i32,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        187 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_readahead_fast_on_cpu(files_ptr, arg0 as i32, arg1 as i64) {
                Some(r) => r,
                None => return None,
            }
        }
        436 if (arg2 as u32) == 0 || (arg2 as u32) == 4 => {
            let tgid = tgid as usize;
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_close_range_fast_on_cpu(
                tgid,
                arg0 as u32,
                arg1 as u32,
                arg2 as u32,
                files_ptr,
                cap_ptr,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        285 => sys_fallocate(arg0 as i32, arg1 as i32, arg2 as i64, arg3 as i64),
        132 => {
            if !slot.root_abs_fast() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_utime_abs_fast(
                arg0 as *const u8,
                arg1 as *const u8,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        235 => {
            if !slot.root_abs_fast() {
                return None;
            }
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_utimes_abs_fast(
                arg0 as *const u8,
                arg1 as *const u8,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        261 => {
            if !slot.root_abs_fast() {
                return None;
            }
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_utimes_at_fast(
                files_ptr,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *const u8,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                event_seq,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        // Extended attributes & inotify creation
        188 => sys_setxattr(
            arg0 as *const u8,
            arg1 as *const u8,
            arg2 as *const u8,
            arg3 as usize,
            arg4 as u32,
        ),
        189 => sys_lsetxattr(
            arg0 as *const u8,
            arg1 as *const u8,
            arg2 as *const u8,
            arg3 as usize,
            arg4 as u32,
        ),
        190 => sys_fsetxattr(
            arg0 as i32,
            arg1 as *const u8,
            arg2 as *const u8,
            arg3 as usize,
            arg4 as u32,
        ),
        191 => sys_getxattr(
            arg0 as *const u8,
            arg1 as *const u8,
            arg2 as *mut u8,
            arg3 as usize,
        ),
        192 => sys_lgetxattr(
            arg0 as *const u8,
            arg1 as *const u8,
            arg2 as *mut u8,
            arg3 as usize,
        ),
        193 => sys_fgetxattr(
            arg0 as i32,
            arg1 as *const u8,
            arg2 as *mut u8,
            arg3 as usize,
        ),
        194 => sys_listxattr(arg0 as *const u8, arg1 as *mut u8, arg2 as usize),
        195 => sys_llistxattr(arg0 as *const u8, arg1 as *mut u8, arg2 as usize),
        196 => sys_flistxattr(arg0 as i32, arg1 as *mut u8, arg2 as usize),
        197 => sys_removexattr(arg0 as *const u8, arg1 as *const u8),
        198 => sys_lremovexattr(arg0 as *const u8, arg1 as *const u8),
        199 => sys_fremovexattr(arg0 as i32, arg1 as *const u8),
        463 => sys_setxattrat(
            arg0 as i32,
            arg1 as *const u8,
            arg2 as u32,
            arg3 as *const u8,
            arg4 as *const u8,
            arg5 as usize,
        ),
        464 => sys_getxattrat(
            arg0 as i32,
            arg1 as *const u8,
            arg2 as u32,
            arg3 as *const u8,
            arg4 as *mut u8,
            arg5 as usize,
        ),
        465 => sys_listxattrat(
            arg0 as i32,
            arg1 as *const u8,
            arg2 as u32,
            arg3 as *mut u8,
            arg4 as usize,
        ),
        466 => sys_removexattrat(
            arg0 as i32,
            arg1 as *const u8,
            arg2 as u32,
            arg3 as *const u8,
        ),
        253 => {
            let files_ptr = slot.files_table_ptr();
            let rlim_nofile_cur = slot.rlim_nofile_cur();
            let cgroup_id = slot.cgroup_id();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_inotify_init1_fast_on_cpu(0, files_ptr, rlim_nofile_cur, cgroup_id) {
                Some(r) => r,
                None => sys_inotify_init(),
            }
        }
        294 => {
            let files_ptr = slot.files_table_ptr();
            let rlim_nofile_cur = slot.rlim_nofile_cur();
            let cgroup_id = slot.cgroup_id();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_inotify_init1_fast_on_cpu(arg0 as i32, files_ptr, rlim_nofile_cur, cgroup_id)
            {
                Some(r) => r,
                None => sys_inotify_init1(arg0 as i32),
            }
        }
        // Scheduling queries, time, pidfd_open, epoll_pwait2, ioprio, kcmp, personality, sysfs
        142 => {
            if !slot.verify_seqlock() {
                return None;
            }
            sys_sched_setparam(arg0 as i32, arg1 as *const i32)
        }
        143 => {
            if arg0 == 0 {
                match sys_sched_getparam_self_fast_on_cpu(cpu, pid, arg1 as *mut i32) {
                    Some(r) => r,
                    None => sys_sched_getparam(0, arg1 as *mut i32),
                }
            } else {
                sys_sched_getparam(arg0 as i32, arg1 as *mut i32)
            }
        }
        144 => {
            if !slot.verify_seqlock() {
                return None;
            }
            sys_sched_setscheduler(arg0 as i32, arg1 as i32, arg2 as *const i32)
        }
        145 => {
            if arg0 == 0 {
                match sys_sched_getscheduler_self_fast_on_cpu(cpu, pid) {
                    Some(r) => r,
                    None => sys_sched_getscheduler(0),
                }
            } else {
                sys_sched_getscheduler(arg0 as i32)
            }
        }
        146 => sys_sched_get_priority_max(arg0 as i32),
        147 => sys_sched_get_priority_min(arg0 as i32),
        148 => sys_sched_rr_get_interval(arg0 as i32, arg1 as *mut u8),
        314 => {
            if !slot.verify_seqlock() {
                return None;
            }
            if arg0 == 0 {
                match sys_sched_setattr_self_fast_on_cpu(cpu, pid, arg1 as *mut u8, arg2 as u32) {
                    Some(r) => r,
                    None => sys_sched_setattr(0, arg1 as *mut u8, arg2 as u32),
                }
            } else {
                sys_sched_setattr(arg0 as i32, arg1 as *mut u8, arg2 as u32)
            }
        }
        315 => {
            if arg0 == 0 {
                match sys_sched_getattr_self_fast_on_cpu(
                    cpu,
                    pid,
                    arg1 as *mut u8,
                    arg2 as u32,
                    arg3 as u32,
                ) {
                    Some(r) => r,
                    None => sys_sched_getattr(0, arg1 as *mut u8, arg2 as u32, arg3 as u32),
                }
            } else {
                sys_sched_getattr(arg0 as i32, arg1 as *mut u8, arg2 as u32, arg3 as u32)
            }
        }
        201 => {
            let secs = (crate::time::realtime_ns() / 1_000_000_000) as i64;
            if arg0 != 0 {
                let bytes = secs.to_ne_bytes();
                crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, arg0 as *mut u8, &bytes)
                    .map(|()| secs as usize)
                    .map_err(|_| SyscallError::EFAULT)
            } else {
                Ok(secs as usize)
            }
        }
        135 => match sys_personality_fast_on_cpu(cpu, pid, arg0) {
            Some(r) => r,
            None => sys_personality(arg0),
        },
        139 => sys_sysfs(arg0 as i32, arg1 as usize, arg2 as usize),
        251 => {
            match sys_ioprio_set_self_fast_on_cpu(cpu, pid, arg0 as i32, arg1 as i32, arg2 as i32) {
                Some(r) => r,
                None => sys_ioprio_set(arg0 as i32, arg1 as i32, arg2 as i32),
            }
        }
        252 => match sys_ioprio_get_self_fast_on_cpu(cpu, pid, arg0 as i32, arg1 as i32) {
            Some(r) => r,
            None => sys_ioprio_get(arg0 as i32, arg1 as i32),
        },
        312 => {
            let ns_tgid = slot.ns_tgid();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_kcmp_self_fast(arg0 as i32, arg1 as i32, arg2 as i32, ns_tgid) {
                Some(r) => r,
                None => sys_kcmp(
                    arg0 as i32,
                    arg1 as i32,
                    arg2 as i32,
                    arg3 as usize,
                    arg4 as usize,
                ),
            }
        }
        424 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let tgid_pid = tgid as ProcessId;
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_pidfd_send_signal_self0_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                cap_ptr,
                tgid_pid,
                arg0 as i32,
                arg1 as i32,
                arg2 as *const u8,
                arg3 as u32,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        438 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let nofile = slot.rlim_nofile_cur();
            let tgid_pid = tgid as ProcessId;
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_pidfd_getfd_self_fast_on_cpu(
                cpu,
                pid,
                tgid_pid,
                arg0 as i32,
                arg1 as i32,
                arg2 as u32,
                nofile,
                files_ptr,
                cap_ptr,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        434 => {
            let ns_tgid = slot.ns_tgid();
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let rlim_nofile_cur = slot.rlim_nofile_cur();
            let cgroup_id = slot.cgroup_id();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_pidfd_open_fast_on_cpu(
                cpu,
                pid,
                arg0 as i32,
                arg1 as u32,
                ns_tgid,
                files_ptr,
                cap_ptr,
                rlim_nofile_cur,
                audit_host_euid_egid,
                audit_user_ns_id,
                cgroup_id,
            ) {
                Some(r) => r,
                None => sys_pidfd_open(arg0 as i32, arg1 as u32),
            }
        }
        307 => match sys_sendmmsg_unix_fast_on_cpu(
            cpu,
            pid,
            arg0 as i32,
            arg1 as *mut MMsgHdr,
            arg2 as u32,
            arg3 as u32,
        ) {
            Some(r) => r,
            None => return None,
        },
        299 => match sys_recvmmsg_unix_fast_on_cpu(
            cpu,
            pid,
            arg0 as i32,
            arg1 as *mut MMsgHdr,
            arg2 as u32,
            arg3 as u32,
            arg4 as *mut u8,
        ) {
            Some(r) => r,
            None => return None,
        },
        73 => match sys_try_flock_nonblock_fast(arg0 as i32, arg1 as i32) {
            Some(r) => r,
            None => return None,
        },
        285 => sys_fallocate(arg0 as i32, arg1 as i32, arg2 as i64, arg3 as i64),
        441 if arg4 == 0 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match tier1_epoll_pwait2_fast(
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as i32,
                arg3 as *const u8,
                files_ptr,
                cap_ptr,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        // Futex2 private non-blocking fast paths (empty buckets / immediate EAGAIN).
        // Non-private calls defer to slow path so `resolve_futex_key` enforces
        // mapping validation (e.g. read-only private anonymous pages) first.
        454 if (arg3 as u32) == (2 | 128) => {
            match tier1_futex_wake_v2_fast(cpu, pid, arg0 as usize, arg1, arg2 as i32) {
                Some(r) => r,
                None => return None,
            }
        }
        455 if arg4 == 0 && (arg3 as u32) == (2 | 128) => {
            match tier1_futex_wait_v2_fast(cpu, pid, arg0 as usize, arg1, arg2) {
                Some(r) => r,
                None => return None,
            }
        }
        449 if arg1 == 1 && arg2 == 0 && arg3 == 0 => {
            match tier1_futex_waitv_fast(cpu, pid, arg0 as *const u8) {
                Some(r) => r,
                None => return None,
            }
        }
        456 if arg1 == 0 && (arg2 as i32) >= 0 && (arg3 as i32) >= 0 => {
            match tier1_futex_requeue_v2_fast(cpu, pid, arg0 as *const u8) {
                Some(r) => r,
                None => return None,
            }
        }
        // Modern VFS/MM introspection, security, NUMA, keyring, AIO & SysV/MQ non-blocking leaf calls
        27 => {
            match sys_mincore_fast_on_cpu(cpu, pid, arg0 as usize, arg1 as usize, arg2 as *mut u8) {
                Some(r) => r,
                None => sys_mincore(arg0 as usize, arg1 as usize, arg2 as *mut u8),
            }
        }
        31 => {
            if !slot.is_root_user_ns() {
                return None;
            }
            let Some(ipc_ns_id) = slot.ipc_ns_id() else {
                return None;
            };
            let (cap_eff, _, _) = slot.caps();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_shmctl_fast_on_cpu(
                cpu,
                pid,
                ipc_ns_id,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                (cap_eff & (1u64 << 15)) != 0,
                (cap_eff & (1u64 << 21)) != 0,
                arg0 as i32,
                arg1 as i32,
                arg2 as *mut u8,
            ) {
                Some(r) => r,
                None => sys_shmctl(arg0 as i32, arg1 as i32, arg2 as *mut u8),
            }
        }
        64 => {
            if !slot.is_root_user_ns() {
                return None;
            }
            let Some(ipc_ns_id) = slot.ipc_ns_id() else {
                return None;
            };
            let (cap_eff, _, _) = slot.caps();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_semget_fast_on_cpu(
                ipc_ns_id,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                (cap_eff & (1u64 << 15)) != 0,
                arg0 as i32,
                arg1 as i32,
                arg2 as i32,
            ) {
                Some(r) => r,
                None => sys_semget(arg0 as i32, arg1 as i32, arg2 as i32),
            }
        }
        65 | 220 => {
            if !slot.is_root_user_ns() {
                return None;
            }
            let Some(ipc_ns_id) = slot.ipc_ns_id() else {
                return None;
            };
            let tgid = tgid as usize;
            let (cap_eff, _, _) = slot.caps();
            if !slot.verify_seqlock() {
                return None;
            }
            let timeout = if syscall_num == 220 {
                arg3 as *const u8
            } else {
                core::ptr::null()
            };
            match sys_semop_fast_on_cpu(
                cpu,
                pid,
                ipc_ns_id,
                tgid,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                (cap_eff & (1u64 << 15)) != 0,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as usize,
                timeout,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        66 => {
            if !slot.is_root_user_ns() {
                return None;
            }
            let Some(ipc_ns_id) = slot.ipc_ns_id() else {
                return None;
            };
            let tgid = tgid as usize;
            let (cap_eff, _, _) = slot.caps();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_semctl_fast_on_cpu(
                ipc_ns_id,
                tgid,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                (cap_eff & (1u64 << 15)) != 0,
                (cap_eff & (1u64 << 21)) != 0,
                arg0 as i32,
                arg1 as i32,
                arg2 as i32,
                arg3 as usize,
            ) {
                Some(r) => r,
                None => sys_semctl(arg0 as i32, arg1 as i32, arg2 as i32, arg3 as usize),
            }
        }
        68 => {
            if !slot.is_root_user_ns() {
                return None;
            }
            let Some(ipc_ns_id) = slot.ipc_ns_id() else {
                return None;
            };
            let (cap_eff, _, _) = slot.caps();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_msgget_fast_on_cpu(
                ipc_ns_id,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                (cap_eff & (1u64 << 15)) != 0,
                arg0 as i32,
                arg1 as i32,
            ) {
                Some(r) => r,
                None => sys_msgget(arg0 as i32, arg1 as i32),
            }
        }
        69 => {
            if !slot.is_root_user_ns() {
                return None;
            }
            let Some(ipc_ns_id) = slot.ipc_ns_id() else {
                return None;
            };
            let tgid = tgid as usize;
            let (cap_eff, _, _) = slot.caps();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_msgsnd_fast_on_cpu(
                cpu,
                pid,
                ipc_ns_id,
                tgid,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                (cap_eff & (1u64 << 15)) != 0,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as usize,
                arg3 as i32,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        70 => {
            if !slot.is_root_user_ns() {
                return None;
            }
            let Some(ipc_ns_id) = slot.ipc_ns_id() else {
                return None;
            };
            let tgid = tgid as usize;
            let (cap_eff, _, _) = slot.caps();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_msgrcv_fast_on_cpu(
                cpu,
                pid,
                ipc_ns_id,
                tgid,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                (cap_eff & (1u64 << 15)) != 0,
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as usize,
                arg3 as i64,
                arg4 as i32,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        71 => {
            if !slot.is_root_user_ns() {
                return None;
            }
            let Some(ipc_ns_id) = slot.ipc_ns_id() else {
                return None;
            };
            let (cap_eff, _, _) = slot.caps();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_msgctl_fast_on_cpu(
                cpu,
                pid,
                ipc_ns_id,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                (cap_eff & (1u64 << 15)) != 0,
                (cap_eff & (1u64 << 21)) != 0,
                arg0 as i32,
                arg1 as i32,
                arg2 as *mut u8,
            ) {
                Some(r) => r,
                None => sys_msgctl(arg0 as i32, arg1 as i32, arg2 as *mut u8),
            }
        }
        154 => sys_modify_ldt(arg0 as i32, arg1 as *mut u8, arg2 as usize),
        208 => match sys_io_getevents_nonblock_fast(
            cpu,
            pid,
            arg0,
            arg1 as i64,
            arg2 as i64,
            arg3 as *mut u8,
            arg4 as *const u8,
        ) {
            Some(r) => r,
            None => return None,
        },
        209 => {
            let files_ptr = slot.files_table_ptr();
            let fsize_inf = slot.rlim_fsize_cur() == crate::process::RLIM_INFINITY;
            if !slot.verify_seqlock() {
                return None;
            }
            if !fsize_inf {
                sys_io_submit(arg0, arg1 as i64, arg2 as *const usize)
            } else {
                match sys_io_submit_fast_on_cpu(
                    cpu,
                    pid,
                    files_ptr,
                    arg0,
                    arg1 as i64,
                    arg2 as *const usize,
                ) {
                    Some(r) => r,
                    None => sys_io_submit(arg0, arg1 as i64, arg2 as *const usize),
                }
            }
        }
        237 => match sys_mbind_fast_on_cpu(
            cpu,
            pid,
            arg0 as usize,
            arg1 as usize,
            arg2,
            arg3 as *const u64,
            arg4 as usize,
            arg5 as u32,
        ) {
            Some(r) => r,
            None => sys_mbind(
                arg0 as usize,
                arg1 as usize,
                arg2,
                arg3 as *const u64,
                arg4 as usize,
                arg5 as u32,
            ),
        },
        238 => match sys_set_mempolicy_fast_on_cpu(
            cpu,
            pid,
            arg0 as i32,
            arg1 as *const u64,
            arg2 as usize,
        ) {
            Some(r) => r,
            None => sys_set_mempolicy(arg0 as i32, arg1 as *const u64, arg2 as usize),
        },
        239 => {
            let cached_policy = slot.numa_mempolicy();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_get_mempolicy_fast_on_cpu(
                cpu,
                pid,
                cached_policy,
                arg0 as *mut i32,
                arg1 as *mut u64,
                arg2 as usize,
                arg3 as usize,
                arg4,
            ) {
                Some(r) => r,
                None => sys_get_mempolicy(
                    arg0 as *mut i32,
                    arg1 as *mut u64,
                    arg2 as usize,
                    arg3 as usize,
                    arg4,
                ),
            }
        }
        240 => {
            if !slot.is_root_user_ns() || slot.cgroup_id() != 0 {
                return None;
            }
            let Some(ipc_ns_id) = slot.ipc_ns_id() else {
                return None;
            };
            let files_ptr = slot.files_table_ptr();
            let fs_ptr = slot.fs_ctx_ptr();
            let rlim_nofile_cur = slot.rlim_nofile_packed() as u32;
            let (cap_eff, _, _) = slot.caps();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_mq_open_fast_on_cpu(
                cpu,
                pid,
                ipc_ns_id,
                files_ptr,
                fs_ptr,
                rlim_nofile_cur,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                (cap_eff & (1u64 << 1)) != 0,
                arg0 as *const u8,
                arg1 as i32,
                arg2 as u32,
                arg3 as *const u8,
            ) {
                Some(r) => r,
                None => sys_mq_open(
                    arg0 as *const u8,
                    arg1 as i32,
                    arg2 as u32,
                    arg3 as *const u8,
                ),
            }
        }
        241 => {
            if !slot.is_root_user_ns() {
                return None;
            }
            let Some(ipc_ns_id) = slot.ipc_ns_id() else {
                return None;
            };
            let euid = euid_egid as u32;
            let (cap_eff, _, _) = slot.caps();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_mq_unlink_fast_on_cpu(
                cpu,
                pid,
                ipc_ns_id,
                euid,
                (cap_eff & (1u64 << 21)) != 0,
                arg0 as *const u8,
            ) {
                Some(r) => r,
                None => sys_mq_unlink(arg0 as *const u8),
            }
        }
        242 => {
            if !slot.is_root_user_ns() {
                return None;
            }
            let files_ptr = slot.files_table_ptr();
            let sender_tgid = tgid as usize;
            let sender_host_uid = slot.uid_gid() as u32;
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_mq_timedsend_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                sender_tgid,
                sender_host_uid,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as usize,
                arg3 as u32,
                arg4 as *const u8,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        243 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_mq_timedreceive_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as usize,
                arg3 as *mut u32,
                arg4 as *const u8,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        244 => {
            let files_ptr = slot.files_table_ptr();
            let tg_ptr = slot.thread_group_ptr();
            let proc_ptr = slot.proc_mutex_ptr();
            let tgid = tgid as usize;
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_mq_notify_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                tg_ptr,
                proc_ptr,
                tgid,
                arg0 as i32,
                arg1 as *const u8,
            ) {
                Some(r) => r,
                None => sys_mq_notify(arg0 as i32, arg1 as *const u8),
            }
        }
        245 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_mq_getsetattr_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *mut u8,
            ) {
                Some(r) => r,
                None => sys_mq_getsetattr(arg0 as i32, arg1 as *const u8, arg2 as *mut u8),
            }
        }
        248 => {
            let tgid = tgid as ProcessId;
            let (cap_eff, _, _) = slot.caps();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_add_key_fast_on_cpu(
                cpu,
                pid,
                tgid,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                (cap_eff & (1u64 << 21)) != 0,
                arg0 as *const u8,
                arg1 as *const u8,
                arg2 as *const u8,
                arg3 as usize,
                arg4 as i32,
            ) {
                Some(r) => r,
                None => sys_add_key(
                    arg0 as *const u8,
                    arg1 as *const u8,
                    arg2 as *const u8,
                    arg3 as usize,
                    arg4 as i32,
                ),
            }
        }
        249 => {
            let tgid = tgid as ProcessId;
            let (cap_eff, _, _) = slot.caps();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_request_key_fast_on_cpu(
                cpu,
                pid,
                tgid,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                (cap_eff & (1u64 << 21)) != 0,
                arg0 as *const u8,
                arg1 as *const u8,
                arg2 as *const u8,
                arg3 as i32,
            ) {
                Some(r) => r,
                None => sys_request_key(
                    arg0 as *const u8,
                    arg1 as *const u8,
                    arg2 as *const u8,
                    arg3 as i32,
                ),
            }
        }
        250 => {
            let tgid = tgid as ProcessId;
            let (cap_eff, _, _) = slot.caps();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_keyctl_fast_on_cpu(
                cpu,
                pid,
                tgid,
                euid_egid as u32,
                (euid_egid >> 32) as u32,
                (cap_eff & (1u64 << 21)) != 0,
                arg0 as i32,
                arg1 as usize,
                arg2 as usize,
                arg3 as usize,
            ) {
                Some(r) => r,
                None => sys_keyctl(
                    arg0 as i32,
                    arg1 as usize,
                    arg2 as usize,
                    arg3 as usize,
                    arg4 as usize,
                ),
            }
        }
        279 => match sys_move_pages_self_fast_on_cpu(
            cpu,
            pid,
            arg0 as i32,
            arg1 as usize,
            arg2 as *const usize,
            arg3 as *const i32,
            arg4 as *mut i32,
            arg5 as i32,
        ) {
            Some(r) => r,
            None => sys_move_pages(
                arg0 as i32,
                arg1 as usize,
                arg2 as *const usize,
                arg3 as *const i32,
                arg4 as *mut i32,
                arg5 as i32,
            ),
        },
        310 | 311 => {
            let ns_tgid = slot.ns_tgid();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_process_vm_rw_self_fast_on_cpu(
                arg0 as i32,
                ns_tgid,
                arg1 as *const u8,
                arg2 as usize,
                arg3 as *const u8,
                arg4 as usize,
                arg5 as usize,
                syscall_num == 311,
            ) {
                Some(r) => r,
                None => {
                    if syscall_num == 311 {
                        sys_process_vm_writev(
                            arg0 as i32,
                            arg1 as *const u8,
                            arg2 as usize,
                            arg3 as *const u8,
                            arg4 as usize,
                            arg5 as usize,
                        )
                    } else {
                        sys_process_vm_readv(
                            arg0 as i32,
                            arg1 as *const u8,
                            arg2 as usize,
                            arg3 as *const u8,
                            arg4 as usize,
                            arg5 as usize,
                        )
                    }
                }
            }
        }
        329 if (arg3 as i32) != -1 => Err(SyscallError::EINVAL),
        329 if arg1 <= 4096 && (arg3 as i32) == -1 => {
            sys_mprotect(arg0 as usize, arg1 as usize, arg2 as i32)
        }
        333 if (arg1 as i64) == 0 && arg5 == 0 => match sys_io_getevents_nonblock_fast(
            cpu,
            pid,
            arg0,
            0,
            arg2 as i64,
            arg3 as *mut u8,
            arg4 as *const u8,
        ) {
            Some(r) => r,
            None => return None,
        },
        426 if (arg1 as u32) == 0 && (arg2 as u32) == 0 && (arg3 as u32) == 0 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_io_uring_enter_noop_fast_on_cpu(files_ptr, arg0 as u32) {
                Some(r) => r,
                None => sys_io_uring_enter(arg0 as u32, 0, 0, 0, arg4 as *const u8, arg5 as usize),
            }
        }
        427 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_io_uring_register_probe_fast_on_cpu(
                files_ptr,
                arg0 as u32,
                arg1 as u32,
                arg2 as *mut u8,
                arg3 as u32,
            ) {
                Some(r) => r,
                None => {
                    sys_io_uring_register(arg0 as u32, arg1 as u32, arg2 as *mut u8, arg3 as u32)
                }
            }
        }
        444 => {
            let files_ptr = slot.files_table_ptr();
            let rlim_nofile_cur = slot.rlim_nofile_cur();
            let cgroup_id = slot.cgroup_id();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_landlock_create_ruleset_fast_on_cpu(
                cpu,
                pid,
                arg0 as *const u8,
                arg1 as usize,
                arg2 as u32,
                files_ptr,
                rlim_nofile_cur,
                cgroup_id,
            ) {
                Some(r) => r,
                None => sys_landlock_create_ruleset(arg0 as *const u8, arg1 as usize, arg2 as u32),
            }
        }
        445 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_landlock_add_rule_fast_on_cpu(
                cpu,
                pid,
                arg0 as i32,
                arg1 as u32,
                arg2 as *const u8,
                arg3 as u32,
                files_ptr,
            ) {
                Some(r) => r,
                None => {
                    sys_landlock_add_rule(arg0 as i32, arg1 as u32, arg2 as *const u8, arg3 as u32)
                }
            }
        }
        451 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_cachestat_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                arg0 as u32,
                arg1 as *const u8,
                arg2 as *mut u8,
                arg3 as u32,
            ) {
                Some(r) => r,
                None => sys_cachestat(arg0 as u32, arg1 as *const u8, arg2 as *mut u8, arg3 as u32),
            }
        }
        457 => sys_statmount_fast_on_cpu(
            cpu,
            pid,
            arg0 as *const u8,
            arg1 as *mut u8,
            arg2 as usize,
            arg3 as u32,
        ),
        458 => sys_listmount_fast_on_cpu(
            cpu,
            pid,
            arg0 as *const u8,
            arg1 as *mut u64,
            arg2 as usize,
            arg3 as u32,
        ),
        459 => sys_lsm_get_self_attr(arg0 as u32, arg1 as *mut u8, arg2 as *mut u32, arg3 as u32),
        461 => sys_lsm_list_modules(arg0 as *mut u64, arg1 as *mut u32, arg2 as u32),
        462 => match sys_mseal_fast_on_cpu(cpu, pid, arg0 as usize, arg1 as usize, arg2) {
            Some(r) => r,
            None => sys_mseal(arg0 as usize, arg1 as usize, arg2),
        },
        468 => match sys_file_getattr_fast_on_cpu(
            cpu,
            pid,
            arg0 as i32,
            arg1 as *const u8,
            arg2 as *mut u8,
            arg3 as usize,
            arg4 as u32,
        ) {
            Some(r) => r,
            None => sys_file_getattr(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *mut u8,
                arg3 as usize,
                arg4 as u32,
            ),
        },
        470 => sys_listns(
            arg0 as *const u8,
            arg1 as *mut u64,
            arg2 as usize,
            arg3 as u32,
        ),
        // Full-386 Tier-1 fast paths: VFS, net, timers, process/creds, admin gates, compat stubs.
        16 if arg1 == 0x5450 || arg1 == 0x5451 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_ioctl_cloexec_fast_on_cpu(files_ptr, arg0 as i32, arg1 == 0x5451) {
                Some(r) => r,
                None => return None,
            }
        }
        16 if arg1 == 0x541B => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let caller_ns_id = cap::NamespaceId::new(slot.net_ns_id());
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_ioctl_fionread_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                cap_ptr,
                caller_ns_id,
                arg0 as i32,
                arg2,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        46 => match sys_sendmsg_unix_fast_on_cpu(
            cpu,
            pid,
            arg0 as i32,
            arg1 as *const MsgHdr,
            arg2 as u32,
        ) {
            Some(r) => r,
            None => sys_sendmsg(arg0 as i32, arg1 as *const MsgHdr, arg2 as i32),
        },
        47 => match sys_recvmsg_unix_fast_on_cpu(
            cpu,
            pid,
            arg0 as i32,
            arg1 as *mut MsgHdr,
            arg2 as u32,
        ) {
            Some(r) => r,
            None => sys_recvmsg(arg0 as i32, arg1 as *mut MsgHdr, arg2 as i32),
        },
        48 => {
            if !slot.is_root_user_ns() {
                return None;
            }
            let tgid = tgid as ProcessId;
            let uid_gid = slot.uid_gid();
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let caller_ns_id = cap::NamespaceId::new(slot.net_ns_id());
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_shutdown_fast_on_cpu(
                pid,
                tgid,
                uid_gid,
                euid_egid,
                files_ptr,
                cap_ptr,
                caller_ns_id,
                arg0 as i32,
                arg1 as i32,
            ) {
                Some(r) => r,
                None => sys_shutdown(arg0 as i32, arg1 as i32),
            }
        }
        50 => {
            if !slot.is_root_user_ns() {
                return None;
            }
            let tgid = tgid as ProcessId;
            let uid_gid = slot.uid_gid();
            let (cap_eff, _, _) = slot.caps();
            let has_root_net_bind_service =
                (cap_eff & (1u64 << crate::process::CAP_NET_BIND_SERVICE)) != 0;
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let caller_ns_id = cap::NamespaceId::new(slot.net_ns_id());
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_listen_fast_on_cpu(
                pid,
                tgid,
                uid_gid,
                euid_egid,
                has_root_net_bind_service,
                files_ptr,
                cap_ptr,
                caller_ns_id,
                arg0 as i32,
                arg1 as i32,
            ) {
                Some(r) => r,
                None => sys_listen(arg0 as i32, arg1 as i32),
            }
        }
        52 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let net_ns_id = cap::NamespaceId::new(slot.net_ns_id());
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_getpeername_fast_on_cpu(
                cpu,
                pid,
                files_ptr,
                cap_ptr,
                net_ns_id,
                arg0 as i32,
                arg1 as *mut SockAddrIn,
                arg2 as *mut u32,
            ) {
                Some(r) => r,
                None => {
                    sys_getpeername(arg0 as i32, arg1 as *mut SockAddrIn, arg2 as *mut u32, None)
                }
            }
        }
        75 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_fsync_fast_on_cpu(files_ptr, arg0 as i32) {
                Some(r) => r,
                None => return None,
            }
        }
        76 => {
            let fsize_inf = slot.rlim_fsize_cur() == crate::process::RLIM_INFINITY;
            if fsize_inf && slot.root_abs_fast() {
                if !slot.verify_seqlock() {
                    return None;
                }
                match sys_truncate_abs_fast(
                    arg0 as *const u8,
                    arg1 as i64,
                    euid_egid as u32,
                    (euid_egid >> 32) as u32,
                    event_seq,
                ) {
                    Some(r) => r,
                    None => sys_truncate(arg0 as *const u8, arg1 as i64),
                }
            } else {
                sys_truncate(arg0 as *const u8, arg1 as i64)
            }
        }
        80 => {
            if slot.root_abs_fast() {
                let fs_ptr = slot.fs_ctx_ptr();
                if !slot.verify_seqlock() {
                    return None;
                }
                match sys_chdir_abs_fast(
                    arg0 as *const u8,
                    fs_ptr,
                    euid_egid as u32,
                    (euid_egid >> 32) as u32,
                    event_seq,
                ) {
                    Some(r) => r,
                    None => sys_chdir(arg0 as *const u8),
                }
            } else {
                sys_chdir(arg0 as *const u8)
            }
        }
        81 => {
            if slot.root_abs_fast() {
                let files_ptr = slot.files_table_ptr();
                let fs_ptr = slot.fs_ctx_ptr();
                if !slot.verify_seqlock() {
                    return None;
                }
                match sys_fchdir_fast_on_cpu(
                    files_ptr,
                    fs_ptr,
                    arg0 as i32,
                    euid_egid as u32,
                    (euid_egid >> 32) as u32,
                ) {
                    Some(r) => r,
                    None => sys_fchdir(arg0 as i32),
                }
            } else {
                sys_fchdir(arg0 as i32)
            }
        }
        136 => {
            if slot.is_root_user_ns() {
                if !slot.verify_seqlock() {
                    return None;
                }
                match sys_ustat_fast_on_cpu(
                    cpu,
                    pid,
                    arg0 as u32,
                    arg1 as *mut u8,
                    euid_egid as u32,
                    (euid_egid >> 32) as u32,
                    event_seq,
                ) {
                    Some(r) => r,
                    None => sys_ustat(arg0 as u32, arg1 as *mut u8),
                }
            } else {
                sys_ustat(arg0 as u32, arg1 as *mut u8)
            }
        }
        213 => {
            if (arg0 as i32) <= 0 {
                Err(SyscallError::EINVAL)
            } else {
                let files_ptr = slot.files_table_ptr();
                let cap_ptr = slot.cap_table_ptr();
                let rlim_nofile_cur = slot.rlim_nofile_cur();
                let cgroup_id = slot.cgroup_id();
                if !slot.verify_seqlock() {
                    return None;
                }
                match sys_epoll_create1_fast_on_cpu(
                    pid,
                    0,
                    files_ptr,
                    cap_ptr,
                    rlim_nofile_cur,
                    audit_host_euid_egid,
                    audit_user_ns_id,
                    cgroup_id,
                ) {
                    Some(r) => r,
                    None => sys_epoll_create(arg0 as i32),
                }
            }
        }
        269 => {
            if slot.root_abs_fast() {
                let files_ptr = slot.files_table_ptr();
                let uid_gid = slot.uid_gid();
                if !slot.verify_seqlock() {
                    return None;
                }
                match sys_access_at_fast(
                    files_ptr,
                    arg0 as i32,
                    arg1 as *const u8,
                    arg2 as i32,
                    true,
                    uid_gid as u32,
                    (uid_gid >> 32) as u32,
                    euid_egid as u32,
                    (euid_egid >> 32) as u32,
                    event_seq,
                ) {
                    Some(r) => r,
                    None => sys_faccessat(arg0 as i32, arg1 as *const u8, arg2 as i32),
                }
            } else {
                sys_faccessat(arg0 as i32, arg1 as *const u8, arg2 as i32)
            }
        }
        277 => {
            let files_ptr = slot.files_table_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_sync_file_range_fast_on_cpu(
                files_ptr,
                arg0 as i32,
                arg1 as i64,
                arg2 as i64,
                arg3 as u32,
            ) {
                Some(r) => r,
                None => return None,
            }
        }
        282 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let rlim_nofile_cur = slot.rlim_nofile_cur();
            let cgroup_id = slot.cgroup_id();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_signalfd4_fast_on_cpu(
                cpu,
                pid,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as usize,
                0,
                files_ptr,
                cap_ptr,
                rlim_nofile_cur,
                audit_host_euid_egid,
                audit_user_ns_id,
                cgroup_id,
            ) {
                Some(r) => r,
                None => sys_signalfd(arg0 as i32, arg1 as *const u8, arg2 as usize),
            }
        }
        289 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let rlim_nofile_cur = slot.rlim_nofile_cur();
            let cgroup_id = slot.cgroup_id();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_signalfd4_fast_on_cpu(
                cpu,
                pid,
                arg0 as i32,
                arg1 as *const u8,
                arg2 as usize,
                arg3 as u32,
                files_ptr,
                cap_ptr,
                rlim_nofile_cur,
                audit_host_euid_egid,
                audit_user_ns_id,
                cgroup_id,
            ) {
                Some(r) => r,
                None => sys_signalfd4(arg0 as i32, arg1 as *const u8, arg2 as usize, arg3 as u32),
            }
        }
        283 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let rlim_nofile_cur = slot.rlim_nofile_cur();
            let cgroup_id = slot.cgroup_id();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_timerfd_create_fast_on_cpu(
                pid,
                arg0 as i32,
                arg1 as u32,
                files_ptr,
                cap_ptr,
                rlim_nofile_cur,
                audit_host_euid_egid,
                audit_user_ns_id,
                cgroup_id,
            ) {
                Some(r) => r,
                None => sys_timerfd_create(arg0 as i32, arg1 as u32),
            }
        }
        284 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let rlim_nofile_cur = slot.rlim_nofile_cur();
            let cgroup_id = slot.cgroup_id();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_eventfd2_fast_on_cpu(
                pid,
                arg0 as u32,
                0,
                files_ptr,
                cap_ptr,
                rlim_nofile_cur,
                audit_host_euid_egid,
                audit_user_ns_id,
                cgroup_id,
            ) {
                Some(r) => r,
                None => sys_eventfd(arg0 as u32),
            }
        }
        290 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let rlim_nofile_cur = slot.rlim_nofile_cur();
            let cgroup_id = slot.cgroup_id();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_eventfd2_fast_on_cpu(
                pid,
                arg0 as u32,
                arg1 as u32,
                files_ptr,
                cap_ptr,
                rlim_nofile_cur,
                audit_host_euid_egid,
                audit_user_ns_id,
                cgroup_id,
            ) {
                Some(r) => r,
                None => sys_eventfd2(arg0 as u32, arg1 as u32),
            }
        }
        291 => {
            let files_ptr = slot.files_table_ptr();
            let cap_ptr = slot.cap_table_ptr();
            let rlim_nofile_cur = slot.rlim_nofile_cur();
            let cgroup_id = slot.cgroup_id();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_epoll_create1_fast_on_cpu(
                pid,
                arg0 as u32,
                files_ptr,
                cap_ptr,
                rlim_nofile_cur,
                audit_host_euid_egid,
                audit_user_ns_id,
                cgroup_id,
            ) {
                Some(r) => r,
                None => sys_epoll_create1(arg0 as u32),
            }
        }
        469 => sys_file_setattr(
            arg0 as i32,
            arg1 as *const u8,
            arg2 as *const u8,
            arg3 as usize,
            arg4 as u32,
        ),
        26 => match sys_msync_fast_on_cpu(cpu, pid, arg0 as usize, arg1 as usize, arg2 as i32) {
            Some(r) => r,
            None => sys_msync(arg0 as usize, arg1 as usize, arg2 as i32),
        },
        36 => {
            let tgid = tgid as ProcessId;
            if !slot.verify_seqlock() {
                return None;
            }
            sys_getitimer_with_tgid(tgid, arg0 as i32, arg1 as *mut ITimerVal)
        }
        37 => {
            let tgid = tgid as ProcessId;
            let tg_ptr = slot.thread_group_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            let group_id =
                (tg_ptr != 0).then(|| unsafe { crate::process::thread_group_id_from_ptr(tg_ptr) });
            sys_alarm_with_tgid(tgid, group_id, arg0 as u32)
        }
        38 => {
            let tgid = tgid as ProcessId;
            let tg_ptr = slot.thread_group_ptr();
            if !slot.verify_seqlock() {
                return None;
            }
            let group_id =
                (tg_ptr != 0).then(|| unsafe { crate::process::thread_group_id_from_ptr(tg_ptr) });
            sys_setitimer_with_tgid(
                tgid,
                group_id,
                arg0 as i32,
                arg1 as *const ITimerVal,
                arg2 as *mut ITimerVal,
            )
        }
        128 if arg2 != 0 && (arg3 as usize) == LINUX_KERNEL_SIGSET_SIZE && arg0 != 0 => {
            let blocked_sig_seq = slot.blocked_sig_seq();
            if !slot.verify_seqlock() {
                return None;
            }
            let mut ts = [0u8; 16];
            if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut ts, arg2 as *const u8)
                .is_err()
            {
                Err(SyscallError::EFAULT)
            } else {
                let sec = i64::from_ne_bytes(ts[0..8].try_into().unwrap());
                let nsec = i64::from_ne_bytes(ts[8..16].try_into().unwrap());
                if sec == 0 && nsec == 0 {
                    let sigsetsize = arg3 as usize;
                    let uthese = arg0 as *const u8;
                    let uinfo = arg1 as *mut u8;
                    if !uinfo.is_null() && validate_user_ptr_mut(uinfo, 128).is_err() {
                        Err(SyscallError::EFAULT)
                    } else {
                        let mut mask_bytes = [0u8; LINUX_KERNEL_SIGSET_SIZE];
                        if crate::usercopy::copy_from_user_safe_on_cpu(
                            cpu,
                            pid,
                            &mut mask_bytes,
                            uthese,
                        )
                        .is_err()
                        {
                            Err(SyscallError::EFAULT)
                        } else if blocked_sig_seq == crate::process::blocked_signal_seq()
                            && event_seq == crate::process::syscall_slow_event_seq()
                        {
                            // No pending signals (not even blocked ones) in the system since
                            // the slot was populated: zero-lock EAGAIN fast path.
                            Err(SyscallError::EAGAIN)
                        } else {
                            match sys_rt_sigtimedwait_poll_fast(pid, uthese, uinfo, sigsetsize) {
                                Some(r) => r,
                                None => return None,
                            }
                        }
                    }
                } else {
                    return None;
                }
            }
        }
        151 => sys_mlockall(arg0 as i32),
        152 => sys_munlockall_on_cpu(cpu, pid),
        158 if (arg0 as i32) == 0x1003 || (arg0 as i32) == 0x1004 => {
            sys_arch_prctl_get_on_cpu(cpu, pid, arg0 as i32, arg1)
        }
        203 => {
            let ns_tgid = slot.ns_tgid();
            let ns_tid = slot.ns_tid();
            let allowed_cpus = slot.allowed_cpus();
            if !slot.verify_seqlock() {
                return None;
            }
            match sys_sched_setaffinity_self_fast_on_cpu(
                cpu,
                pid,
                ns_tgid,
                ns_tid,
                allowed_cpus,
                arg0 as i32,
                arg1 as usize,
                arg2 as *const u8,
            ) {
                Some(r) => r,
                None => sys_sched_setaffinity(arg0 as i32, arg1 as usize, arg2 as *const u8),
            }
        }
        218 => {
            let ns_tid = slot.ns_tid();
            if !slot.verify_seqlock() {
                return None;
            }
            sys_set_tid_address_on_cpu(cpu, pid, arg0 as *mut i32, ns_tid)
        }
        222 => sys_timer_create(arg0 as i32, arg1 as *const SigEvent, arg2 as *mut i32),
        223 => {
            let tgid = tgid as ProcessId;
            if !slot.verify_seqlock() {
                return None;
            }
            sys_timer_settime_with_tgid(
                tgid,
                arg0 as i32,
                arg1 as i32,
                arg2 as *const ITimerSpec,
                arg3 as *mut ITimerSpec,
            )
        }
        224 => {
            let tgid = tgid as ProcessId;
            if !slot.verify_seqlock() {
                return None;
            }
            sys_timer_gettime_on_cpu(cpu, pid, tgid, arg0 as i32, arg1 as *mut ITimerSpec)
        }
        225 => {
            let tgid = tgid as ProcessId;
            if !slot.verify_seqlock() {
                return None;
            }
            sys_timer_getoverrun_with_tgid(tgid, arg0 as i32)
        }
        226 => {
            let tgid = tgid as ProcessId;
            if !slot.verify_seqlock() {
                return None;
            }
            sys_timer_delete_with_tgid(tgid, arg0 as i32)
        }
        35 if arg1 == 0 && crate::process::active_ptrace_restart_deadlines() == 0 => {
            if arg0 == 0 {
                Err(SyscallError::EFAULT)
            } else {
                let mut raw = [0u8; 16];
                if crate::usercopy::copy_from_user_no_fault(&mut raw, arg0 as *const u8).is_err() {
                    return None;
                }
                let tv_sec = i64::from_ne_bytes(raw[0..8].try_into().unwrap());
                let tv_nsec = i64::from_ne_bytes(raw[8..16].try_into().unwrap());
                if tv_sec < 0 || !(0..1_000_000_000).contains(&tv_nsec) {
                    Err(SyscallError::EINVAL)
                } else if tv_sec == 0 && tv_nsec == 0 {
                    Ok(0)
                } else {
                    return None;
                }
            }
        }
        230 if arg1 == 0
            && arg3 == 0
            && matches!(arg0 as i32, 0 | 1 | 7)
            && crate::process::active_ptrace_restart_deadlines() == 0 =>
        {
            if arg2 == 0 {
                Err(SyscallError::EFAULT)
            } else {
                let mut raw = [0u8; 16];
                if crate::usercopy::copy_from_user_no_fault(&mut raw, arg2 as *const u8).is_err() {
                    return None;
                }
                let tv_sec = i64::from_ne_bytes(raw[0..8].try_into().unwrap());
                let tv_nsec = i64::from_ne_bytes(raw[8..16].try_into().unwrap());
                if tv_sec < 0 || !(0..1_000_000_000).contains(&tv_nsec) {
                    Err(SyscallError::EINVAL)
                } else if tv_sec == 0 && tv_nsec == 0 {
                    Ok(0)
                } else {
                    return None;
                }
            }
        }
        247 if ((arg3 as i32) & 1) != 0 => sys_waitid(
            arg0 as i32,
            arg1 as i32,
            arg2 as *mut u8,
            arg3 as i32,
            arg4 as *mut u8,
        ),
        273 => sys_set_robust_list_on_cpu(cpu, pid, arg0 as *const u8, arg1 as usize),
        274 => sys_get_robust_list(arg0 as i32, arg1 as *mut u64, arg2 as *mut u64),
        334 => sys_rseq(arg0, arg1 as u32, arg2 as i32, arg3 as u32),
        450 => {
            sys_set_mempolicy_home_node(arg0 as usize, arg1 as usize, arg2 as usize, arg3 as usize)
        }
        471 => sys_rseq_slice_yield(),
        // Audited DAC / credential / process / signal-probe / admin Tier-1 arms:
        // every `Ok` and `Err` is audited uniformly in the shared Tier-1 epilogue
        // via `audit_tier1_epilogue` (100% parity with `syscall_dispatcher_full`).
        91 | 92 | 93 | 94 | 260 | 105 | 106 | 109 | 112 | 113 | 114 | 116 | 117 | 119 | 122
        | 123 | 126 | 141 | 160 | 101 | 155 | 161 | 165 | 166 | 167 | 168 | 170 | 171 | 175
        | 176 | 308 | 313 | 321 => {
            let uid_gid = slot.uid_gid();
            let suid_sgid = slot.suid_sgid();
            let (cap_eff, _, _) = slot.caps();
            let root_ns = slot.is_root_user_ns();
            let groups_empty = slot.groups_empty();
            let setgroups_allowed = slot.setgroups_allowed();
            let fsuid_eq_euid = slot.fsuid_eq_euid();
            let fsgid_eq_egid = slot.fsgid_eq_egid();
            let ns_tgid = slot.ns_tgid();
            let ns_tid = slot.ns_tid();
            let ns_pgid = slot.ns_pgid();
            let ns_sid = slot.ns_sid();
            let nice = slot.nice();
            let files_ptr = slot.files_table_ptr();
            let root_abs = slot.root_abs_fast();
            if !slot.verify_seqlock() {
                return None;
            }
            let euid = euid_egid as u32;
            let egid = (euid_egid >> 32) as u32;
            let ruid = uid_gid as u32;
            let rgid = (uid_gid >> 32) as u32;
            let suid = suid_sgid as u32;
            let sgid = (suid_sgid >> 32) as u32;
            let r = match syscall_num {
                91 => {
                    if root_abs {
                        match sys_fchmod_fast_on_cpu(
                            files_ptr,
                            arg0 as i32,
                            arg1 as u32,
                            euid,
                            egid,
                        ) {
                            Some(res) => res,
                            None => sys_fchmod(arg0 as i32, arg1 as u32),
                        }
                    } else {
                        sys_fchmod(arg0 as i32, arg1 as u32)
                    }
                }
                92 => {
                    if root_abs {
                        match sys_chown_abs_fast(
                            arg0 as *const u8,
                            arg1 as u32,
                            arg2 as u32,
                            false,
                            euid,
                            egid,
                            event_seq,
                        ) {
                            Some(res) => res,
                            None => sys_chown(arg0 as *const u8, arg1 as u32, arg2 as u32),
                        }
                    } else {
                        sys_chown(arg0 as *const u8, arg1 as u32, arg2 as u32)
                    }
                }
                93 => {
                    if root_abs {
                        match sys_fchown_fast_on_cpu(
                            files_ptr,
                            arg0 as i32,
                            arg1 as u32,
                            arg2 as u32,
                            euid,
                            egid,
                        ) {
                            Some(res) => res,
                            None => sys_fchown(arg0 as i32, arg1 as u32, arg2 as u32),
                        }
                    } else {
                        sys_fchown(arg0 as i32, arg1 as u32, arg2 as u32)
                    }
                }
                94 => {
                    if root_abs {
                        match sys_chown_abs_fast(
                            arg0 as *const u8,
                            arg1 as u32,
                            arg2 as u32,
                            true,
                            euid,
                            egid,
                            event_seq,
                        ) {
                            Some(res) => res,
                            None => sys_lchown(arg0 as *const u8, arg1 as u32, arg2 as u32),
                        }
                    } else {
                        sys_lchown(arg0 as *const u8, arg1 as u32, arg2 as u32)
                    }
                }
                260 => {
                    if root_abs && (arg0 as i32) == AT_FDCWD && ((arg4 as i32) & !0x100) == 0 {
                        match sys_chown_abs_fast(
                            arg1 as *const u8,
                            arg2 as u32,
                            arg3 as u32,
                            ((arg4 as i32) & 0x100) != 0,
                            euid,
                            egid,
                            event_seq,
                        ) {
                            Some(res) => res,
                            None => sys_fchownat(
                                arg0 as i32,
                                arg1 as *const u8,
                                arg2 as u32,
                                arg3 as u32,
                                arg4 as i32,
                            ),
                        }
                    } else {
                        sys_fchownat(
                            arg0 as i32,
                            arg1 as *const u8,
                            arg2 as u32,
                            arg3 as u32,
                            arg4 as i32,
                        )
                    }
                }
                105 => {
                    let target = arg0 as u32;
                    if root_ns
                        && target == ruid
                        && target == euid
                        && target == suid
                        && fsuid_eq_euid
                    {
                        if (cap_eff & (1u64 << crate::process::CAP_SETUID)) != 0 {
                            crate::process::mark_current_acct_su();
                        }
                        Ok(0)
                    } else {
                        sys_setuid(target)
                    }
                }
                106 => {
                    let target = arg0 as u32;
                    if root_ns
                        && target == rgid
                        && target == egid
                        && target == sgid
                        && fsgid_eq_egid
                    {
                        if (cap_eff & (1u64 << crate::process::CAP_SETGID)) != 0 {
                            crate::process::mark_current_acct_su();
                        }
                        Ok(0)
                    } else {
                        sys_setgid(target)
                    }
                }
                109 => {
                    let p = arg0 as i32;
                    let pg = arg1 as i32;
                    // POSIX/Linux: a session leader (sid == tgid) MUST fail
                    // setpgid(0, 0) with EPERM; fall back unless ns_sid is
                    // known and strictly differs from ns_tgid. Also require
                    // `ns_tid == ns_tgid` for explicit `p == ns_tgid` so a sole
                    // surviving worker thread whose leader is a detached zombie
                    // falls through to `sys_setpgid` (returning `ESRCH`).
                    if ns_tgid != 0
                        && ns_sid != u32::MAX
                        && u64::from(ns_sid) != ns_tgid
                        && u64::from(ns_pgid) == ns_tgid
                        && (p == 0 || (p as u64 == ns_tgid && ns_tid == ns_tgid))
                        && (pg == 0 || pg as u64 == u64::from(ns_pgid))
                    {
                        Ok(0)
                    } else {
                        sys_setpgid(p, pg)
                    }
                }
                112 => {
                    if ns_tgid != 0 && u64::from(ns_pgid) == ns_tgid {
                        Err(SyscallError::EPERM)
                    } else {
                        sys_setsid()
                    }
                }
                113 => {
                    let r_u = arg0 as u32;
                    let e_u = arg1 as u32;
                    let same_r = r_u == u32::MAX || r_u == ruid;
                    let same_e = e_u == u32::MAX || e_u == euid;
                    let suid_unchanged =
                        (r_u == u32::MAX && (e_u == u32::MAX || e_u == ruid)) || suid == euid;
                    if root_ns && same_r && same_e && suid_unchanged && fsuid_eq_euid {
                        Ok(0)
                    } else {
                        sys_setreuid(r_u, e_u)
                    }
                }
                114 => {
                    let r_g = arg0 as u32;
                    let e_g = arg1 as u32;
                    let same_r = r_g == u32::MAX || r_g == rgid;
                    let same_e = e_g == u32::MAX || e_g == egid;
                    let sgid_unchanged =
                        (r_g == u32::MAX && (e_g == u32::MAX || e_g == rgid)) || sgid == egid;
                    if root_ns && same_r && same_e && sgid_unchanged && fsgid_eq_egid {
                        Ok(0)
                    } else {
                        sys_setregid(r_g, e_g)
                    }
                }
                116 => {
                    if arg0 == 0
                        && groups_empty
                        && setgroups_allowed
                        && (cap_eff & (1u64 << 6)) != 0
                    {
                        crate::process::mark_current_acct_su();
                        Ok(0)
                    } else {
                        sys_setgroups(arg0 as usize, arg1 as *const u32)
                    }
                }
                117 => {
                    let (r_u, e_u, s_u) = (arg0 as u32, arg1 as u32, arg2 as u32);
                    let all_noop = r_u == u32::MAX && e_u == u32::MAX && s_u == u32::MAX;
                    if all_noop
                        || (root_ns
                            && (r_u == u32::MAX || r_u == ruid)
                            && (e_u == u32::MAX || e_u == euid)
                            && (s_u == u32::MAX || s_u == suid)
                            && fsuid_eq_euid)
                    {
                        Ok(0)
                    } else {
                        sys_setresuid(r_u, e_u, s_u)
                    }
                }
                119 => {
                    let (r_g, e_g, s_g) = (arg0 as u32, arg1 as u32, arg2 as u32);
                    let all_noop = r_g == u32::MAX && e_g == u32::MAX && s_g == u32::MAX;
                    if all_noop
                        || (root_ns
                            && (r_g == u32::MAX || r_g == rgid)
                            && (e_g == u32::MAX || e_g == egid)
                            && (s_g == u32::MAX || s_g == sgid)
                            && fsgid_eq_egid)
                    {
                        Ok(0)
                    } else {
                        sys_setresgid(r_g, e_g, s_g)
                    }
                }
                122 => {
                    let target = arg0 as u32;
                    if root_ns && fsuid_eq_euid && (target == u32::MAX || target == euid) {
                        Ok(euid as usize)
                    } else {
                        sys_setfsuid(target)
                    }
                }
                123 => {
                    let target = arg0 as u32;
                    if root_ns && fsgid_eq_egid && (target == u32::MAX || target == egid) {
                        Ok(egid as usize)
                    } else {
                        sys_setfsgid(target)
                    }
                }
                126 => sys_capset(arg0 as *const u8, arg1 as *const u8),
                141 => {
                    let (which, who, prio) = (arg0 as i32, arg1 as u32, arg2 as i32);
                    if which == 0
                        && (who == 0 || (ns_tgid != 0 && who as u64 == ns_tgid))
                        && prio.clamp(-20, 19) == nice as i32
                    {
                        Ok(0)
                    } else {
                        sys_setpriority(which, who, prio)
                    }
                }
                160 => {
                    if arg0 as u32 == crate::process::RLIMIT_NOFILE as u32 && arg1 != 0 {
                        let packed = slot.rlim_nofile_packed();
                        let cur_cached = packed as u32;
                        let max_cached = (packed >> 32) as u32;
                        if cur_cached != u32::MAX && max_cached != u32::MAX {
                            let mut raw = [0u8; 16];
                            if crate::usercopy::copy_from_user_safe_on_cpu(
                                cpu,
                                pid,
                                &mut raw,
                                arg1 as *const u8,
                            )
                            .is_err()
                            {
                                Err(SyscallError::EFAULT)
                            } else {
                                let new_cur = u64::from_ne_bytes(raw[0..8].try_into().unwrap());
                                let new_max = u64::from_ne_bytes(raw[8..16].try_into().unwrap());
                                if new_cur == cur_cached as u64 && new_max == max_cached as u64 {
                                    Ok(0)
                                } else {
                                    sys_setrlimit(arg0 as u32, arg1 as *const u8, None)
                                }
                            }
                        } else {
                            sys_setrlimit(arg0 as u32, arg1 as *const u8, None)
                        }
                    } else {
                        sys_setrlimit(arg0 as u32, arg1 as *const u8, None)
                    }
                }
                101 => {
                    let req = arg0 as i64;
                    let target = arg1 as i32;
                    if req != 0 && target <= 0 {
                        Err(SyscallError::ESRCH)
                    } else {
                        sys_ptrace(req, target, arg2, arg3)
                    }
                }
                155 => {
                    let (new_p, old_p) = (arg0 as *const u8, arg1 as *const u8);
                    if new_p.is_null() || old_p.is_null() {
                        Err(SyscallError::EFAULT)
                    } else if root_ns && (cap_eff & (1u64 << 21)) != 0 {
                        let mut b0 = [0u8; 1];
                        let mut b1 = [0u8; 1];
                        if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut b0, new_p)
                            .is_err()
                            || crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut b1, old_p)
                                .is_err()
                        {
                            Err(SyscallError::EFAULT)
                        } else if b0[0] == 0 || b1[0] == 0 {
                            Err(SyscallError::ENOENT)
                        } else {
                            sys_pivot_root(new_p, old_p)
                        }
                    } else {
                        sys_pivot_root(new_p, old_p)
                    }
                }
                161 => {
                    let p = arg0 as *const u8;
                    if p.is_null() {
                        Err(SyscallError::EFAULT)
                    } else if root_ns && (cap_eff & (1u64 << crate::process::CAP_SYS_CHROOT)) != 0 {
                        let mut b = [0u8; 1];
                        if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut b, p).is_err()
                        {
                            Err(SyscallError::EFAULT)
                        } else if b[0] == 0 {
                            Err(SyscallError::ENOENT)
                        } else {
                            sys_chroot(p)
                        }
                    } else {
                        sys_chroot(p)
                    }
                }
                165 => sys_mount(
                    arg0 as *const u8,
                    arg1 as *const u8,
                    arg2 as *const u8,
                    arg3,
                    arg4 as *const u8,
                ),
                166 => {
                    let target_ptr = arg0 as *const u8;
                    let flags = arg1 as u32;
                    if target_ptr.is_null() {
                        Err(SyscallError::EFAULT)
                    } else if (flags & !0xf) != 0 || ((flags & 4) != 0 && (flags & 3) != 0) {
                        Err(SyscallError::EINVAL)
                    } else if root_abs
                        && root_ns
                        && (cap_eff & (1u64 << crate::process::CAP_SYS_ADMIN)) != 0
                    {
                        let addr = target_ptr as usize;
                        let probe_len = (4096 - (addr & 0xfff)).min(64);
                        let mut buf = [0u8; 64];
                        if crate::usercopy::copy_from_user_safe_on_cpu(
                            cpu,
                            pid,
                            &mut buf[..probe_len],
                            target_ptr,
                        )
                        .is_ok()
                        {
                            if let Some(nul) = buf[..probe_len].iter().position(|&b| b == 0) {
                                if nul == 0 {
                                    Err(SyscallError::ENOENT)
                                } else if buf[0] == b'/' {
                                    if let Ok(path_str) = core::str::from_utf8(&buf[..nul]) {
                                        if let Some(cb) = get_vfs_fast_abs_callbacks() {
                                            let follow = (flags & 8) == 0;
                                            match (cb.fast_stat_at)(
                                                None, path_str, follow, euid, egid, event_seq,
                                            ) {
                                                Err(e) => Err(e),
                                                Ok(_) => sys_umount2(target_ptr, flags),
                                            }
                                        } else {
                                            sys_umount2(target_ptr, flags)
                                        }
                                    } else {
                                        sys_umount2(target_ptr, flags)
                                    }
                                } else {
                                    sys_umount2(target_ptr, flags)
                                }
                            } else {
                                sys_umount2(target_ptr, flags)
                            }
                        } else {
                            sys_umount2(target_ptr, flags)
                        }
                    } else {
                        sys_umount2(target_ptr, flags)
                    }
                }
                167 | 168 => {
                    let path_ptr = arg0 as *const u8;
                    if !root_ns || (cap_eff & (1u64 << 21)) == 0 {
                        Err(SyscallError::EPERM)
                    } else if syscall_num == 167
                        && ((arg1 as i32) & !crate::swap::SWAP_VALID_FLAGS) != 0
                    {
                        Err(SyscallError::EINVAL)
                    } else if path_ptr.is_null() {
                        Err(SyscallError::EFAULT)
                    } else if root_abs && crate::swap::has_callbacks() {
                        let addr = path_ptr as usize;
                        let probe_len = (4096 - (addr & 0xfff)).min(64);
                        let mut buf = [0u8; 64];
                        if crate::usercopy::copy_from_user_no_fault(&mut buf[..probe_len], path_ptr)
                            .is_err()
                        {
                            return None;
                        }
                        let Some(nul) = buf[..probe_len].iter().position(|&b| b == 0) else {
                            return None;
                        };
                        if nul == 0 {
                            Err(SyscallError::ENOENT)
                        } else if buf[0] == b'/' {
                            let Ok(path_str) = core::str::from_utf8(&buf[..nul]) else {
                                return None;
                            };
                            let Some(cb) = get_vfs_fast_abs_callbacks() else {
                                return None;
                            };
                            match (cb.fast_stat_at)(None, path_str, true, euid, egid, event_seq) {
                                Err(e) => Err(e),
                                Ok(_) => return None,
                            }
                        } else {
                            return None;
                        }
                    } else {
                        return None;
                    }
                }
                170 | 171 => {
                    if !root_ns || (cap_eff & (1u64 << 21)) == 0 {
                        Err(SyscallError::EPERM)
                    } else if (arg1 as usize) > 64 {
                        Err(SyscallError::EINVAL)
                    } else if (arg1 as usize) > 0 && arg0 == 0 {
                        Err(SyscallError::EFAULT)
                    } else if syscall_num == 170 {
                        sys_sethostname(arg0 as *const u8, arg1 as usize)
                    } else {
                        sys_setdomainname(arg0 as *const u8, arg1 as usize)
                    }
                }
                175 => {
                    if !root_ns || (cap_eff & (1u64 << 16)) == 0 {
                        Err(SyscallError::EPERM)
                    } else if (arg1 as usize) == 0 {
                        Err(SyscallError::EINVAL)
                    } else if arg0 == 0 || arg2 == 0 {
                        Err(SyscallError::EFAULT)
                    } else {
                        match validate_short_user_cstr_on_cpu(cpu, pid, arg2 as *const u8) {
                            Some(Ok(_)) => Err(SyscallError::EOPNOTSUPP),
                            Some(Err(e)) => Err(e),
                            None => with_user_path_str(arg2 as *const u8, |_| {
                                Err(SyscallError::EOPNOTSUPP)
                            }),
                        }
                    }
                }
                176 => {
                    if !root_ns || (cap_eff & (1u64 << 16)) == 0 {
                        Err(SyscallError::EPERM)
                    } else {
                        match validate_short_user_cstr_on_cpu(cpu, pid, arg0 as *const u8) {
                            Some(Ok(0)) => Err(SyscallError::EINVAL),
                            Some(Ok(_)) => Err(SyscallError::ENOENT),
                            Some(Err(e)) => Err(e),
                            None => with_user_path_str(arg0 as *const u8, |name| {
                                if name.is_empty() {
                                    Err(SyscallError::EINVAL)
                                } else {
                                    Err(SyscallError::ENOENT)
                                }
                            }),
                        }
                    }
                }
                308 => {
                    let fd = arg0 as i32;
                    let nstype = arg1 as i32;
                    let nstype_u64 = nstype as u32 as u64;
                    let valid_nstype = nstype == 0
                        || matches!(
                            nstype_u64,
                            crate::CLONE_NEWNS
                                | crate::CLONE_NEWUTS
                                | crate::CLONE_NEWIPC
                                | crate::CLONE_NEWNET
                                | crate::CLONE_NEWPID
                                | crate::CLONE_NEWCGROUP
                                | crate::CLONE_NEWUSER
                                | crate::CLONE_NEWTIME
                        );
                    if valid_nstype && fd < 0 {
                        Err(SyscallError::EBADF)
                    } else {
                        sys_setns(fd, nstype)
                    }
                }
                313 => {
                    let fd = arg0 as i32;
                    let flags = arg2 as i32;
                    if !root_ns || (cap_eff & (1u64 << 16)) == 0 {
                        Err(SyscallError::EPERM)
                    } else if (flags & !0x7) != 0 {
                        Err(SyscallError::EINVAL)
                    } else if fd < 0 {
                        Err(SyscallError::EBADF)
                    } else {
                        sys_finit_module(fd, arg1 as *const u8, flags)
                    }
                }
                321 => {
                    let (cmd, attr_ptr, size) = (arg0 as i32, arg1 as *mut u8, arg2 as u32);
                    if !root_ns || (cap_eff & ((1u64 << 39) | (1u64 << 21))) == 0 {
                        Err(SyscallError::EPERM)
                    } else if size < 4 {
                        Err(SyscallError::EINVAL)
                    } else if attr_ptr.is_null() {
                        Err(SyscallError::EFAULT)
                    } else {
                        sys_bpf(cmd, attr_ptr, size)
                    }
                }
                _ => unreachable!(),
            };
            r
        }
        169 if (arg0 as u32) != 0xfee1_dead => {
            let (cap_eff, _, _) = slot.caps();
            let root_ns = slot.is_root_user_ns();
            if !slot.verify_seqlock() {
                return None;
            }
            if !root_ns || (cap_eff & (1u64 << 22)) == 0 {
                Err(SyscallError::EPERM)
            } else {
                Err(SyscallError::EINVAL)
            }
        }
        272 if arg0 == 0 => {
            if !slot.verify_seqlock() {
                return None;
            }
            Ok(0)
        }
        317 if (arg0 as u32) > 3 => Err(SyscallError::EINVAL),
        317 if (arg0 as u32) == 2 => {
            if !slot.verify_seqlock() {
                return None;
            }
            if (arg1 as u32) != 0 {
                Err(SyscallError::EINVAL)
            } else if arg2 == 0 {
                Err(SyscallError::EFAULT)
            } else {
                let mut raw = [0u8; 4];
                if crate::usercopy::copy_from_user_safe_on_cpu(
                    cpu,
                    pid,
                    &mut raw,
                    arg2 as *const u8,
                )
                .is_err()
                {
                    Err(SyscallError::EFAULT)
                } else {
                    match u32::from_ne_bytes(raw) {
                        seccomp::SECCOMP_RET_KILL_PROCESS
                        | seccomp::SECCOMP_RET_KILL_THREAD
                        | seccomp::SECCOMP_RET_TRAP
                        | seccomp::SECCOMP_RET_ERRNO
                        | seccomp::SECCOMP_RET_TRACE
                        | seccomp::SECCOMP_RET_LOG
                        | seccomp::SECCOMP_RET_ALLOW => Ok(0),
                        _ => Err(SyscallError::EOPNOTSUPP),
                    }
                }
            }
        }
        // Zero-signal probes (`sig == 0`): can never deliver a signal or terminate self.
        200 if (arg1 as i32) == 0 => {
            let ns_tid = slot.ns_tid();
            if !slot.verify_seqlock() {
                return None;
            }
            if (arg0 as i32) > 0 && (arg0 as u64) == ns_tid {
                Ok(0)
            } else {
                sys_tkill(arg0 as i32, 0)
            }
        }
        234 if (arg2 as i32) == 0 => {
            let ns_tid = slot.ns_tid();
            let ns_tgid = slot.ns_tgid();
            if !slot.verify_seqlock() {
                return None;
            }
            if (arg0 as i32) > 0
                && (arg1 as i32) > 0
                && (arg0 as u64) == ns_tgid
                && (arg1 as u64) == ns_tid
            {
                Ok(0)
            } else {
                sys_tgkill(arg0 as i32, arg1 as i32, 0)
            }
        }
        129 if (arg1 as i32) == 0 => {
            let ns_tgid = slot.ns_tgid();
            if !slot.verify_seqlock() {
                return None;
            }
            if (arg0 as i32) > 0 && (arg0 as u64) == ns_tgid && arg2 != 0 {
                let mut raw = [0u8; 128];
                if crate::usercopy::copy_from_user_safe_on_cpu(
                    cpu,
                    pid,
                    &mut raw,
                    arg2 as *const u8,
                )
                .is_err()
                {
                    Err(SyscallError::EFAULT)
                } else {
                    Ok(0)
                }
            } else {
                sys_rt_sigqueueinfo(arg0 as i32, 0, arg2 as *const u8)
            }
        }
        297 if (arg2 as i32) == 0 => {
            let ns_tid = slot.ns_tid();
            let ns_tgid = slot.ns_tgid();
            if !slot.verify_seqlock() {
                return None;
            }
            if (arg0 as i32) > 0
                && (arg1 as i32) > 0
                && (arg0 as u64) == ns_tgid
                && (arg1 as u64) == ns_tid
                && arg3 != 0
            {
                let mut raw = [0u8; 128];
                if crate::usercopy::copy_from_user_safe_on_cpu(
                    cpu,
                    pid,
                    &mut raw,
                    arg3 as *const u8,
                )
                .is_err()
                {
                    Err(SyscallError::EFAULT)
                } else {
                    Ok(0)
                }
            } else {
                sys_rt_tgsigqueueinfo(arg0 as i32, arg1 as i32, 0, arg3 as *const u8)
            }
        }
        // Non-audited admin/mount/compat validation & stub Tier-1 arms
        // (any `EPERM`/`EACCES` still triggers `audit_fast_leaf_err` auditing).
        103 => {
            let (cap_eff, _, _) = slot.caps();
            let root_ns = slot.is_root_user_ns();
            if !slot.verify_seqlock() {
                return None;
            }
            if !root_ns || (cap_eff & ((1u64 << 34) | (1u64 << 21))) == 0 {
                Err(SyscallError::EPERM)
            } else if (arg0 as i32) == 10 {
                Ok(klog::KLOG_RING_CAP)
            } else {
                sys_syslog(arg0 as i32, arg1 as *mut u8, arg2 as i32)
            }
        }
        153 => {
            let (cap_eff, _, _) = slot.caps();
            let root_ns = slot.is_root_user_ns();
            if !slot.verify_seqlock() {
                return None;
            }
            if !root_ns || (cap_eff & (1u64 << 26)) == 0 {
                Err(SyscallError::EPERM)
            } else {
                Err(SyscallError::EOPNOTSUPP)
            }
        }
        164 => sys_settimeofday_on_cpu(cpu, pid, arg0 as *const TimeVal, arg1 as *const u8),
        172 => sys_iopl(arg0 as u32),
        173 => sys_ioperm(arg0 as usize, arg1 as usize, arg2 as i32),
        179 => sys_quotactl(arg0 as u32, arg1 as *const u8, arg2 as u32, arg3 as *mut u8),
        227 => sys_clock_settime_on_cpu(cpu, pid, arg0 as i32, arg1 as *const TimeSpec),
        246 => {
            let (cap_eff, _, _) = slot.caps();
            let root_ns = slot.is_root_user_ns();
            if !slot.verify_seqlock() {
                return None;
            }
            if !root_ns || (cap_eff & (1u64 << 22)) == 0 {
                Err(SyscallError::EPERM)
            } else if (arg1 as usize) <= 16 {
                if arg1 > 0 && arg2 == 0 {
                    Err(SyscallError::EFAULT)
                } else {
                    Err(SyscallError::EOPNOTSUPP)
                }
            } else {
                sys_kexec_load(
                    arg0 as usize,
                    arg1 as usize,
                    arg2 as *const u8,
                    arg3 as usize,
                )
            }
        }
        303 => sys_name_to_handle_at(
            arg0 as i32,
            arg1 as *const u8,
            arg2 as *mut u8,
            arg3 as *mut i32,
            arg4 as i32,
        ),
        304 => sys_open_by_handle_at(arg0 as i32, arg1 as *const u8, arg2 as i32),
        320 => {
            let (cap_eff, _, _) = slot.caps();
            let root_ns = slot.is_root_user_ns();
            if !slot.verify_seqlock() {
                return None;
            }
            if !root_ns || (cap_eff & (1u64 << 22)) == 0 {
                Err(SyscallError::EPERM)
            } else if ((arg4 as usize) & !0x7) != 0 {
                Err(SyscallError::EINVAL)
            } else if ((arg4 as usize) & crate::kexec::KEXEC_FILE_UNLOAD) == 0 && (arg0 as i32) < 0
            {
                Err(SyscallError::EBADF)
            } else {
                sys_kexec_file_load(
                    arg0 as i32,
                    arg1 as i32,
                    arg2 as usize,
                    arg3 as *const u8,
                    arg4 as usize,
                )
            }
        }
        428 => sys_open_tree(arg0 as i32, arg1 as *const u8, arg2 as u32),
        429 => {
            let (cap_eff, _, _) = slot.caps();
            let root_ns = slot.is_root_user_ns();
            if !slot.verify_seqlock() {
                return None;
            }
            let flags = arg4 as u32;
            let from_dfd = arg0 as i32;
            let from_p = arg1 as *const u8;
            if (flags & !0x7f) != 0 {
                Err(SyscallError::EINVAL)
            } else if !root_ns || (cap_eff & (1u64 << 21)) == 0 {
                Err(SyscallError::EPERM)
            } else if from_p.is_null() && (flags & 0x4) == 0 {
                Err(SyscallError::EFAULT)
            } else if from_dfd < 0 && from_dfd != AT_FDCWD && !from_p.is_null() {
                let mut b = [0u8; 1];
                if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut b, from_p).is_err() {
                    Err(SyscallError::EFAULT)
                } else if b[0] != b'/' {
                    Err(SyscallError::EBADF)
                } else {
                    sys_move_mount(from_dfd, from_p, arg2 as i32, arg3 as *const u8, flags)
                }
            } else {
                sys_move_mount(from_dfd, from_p, arg2 as i32, arg3 as *const u8, flags)
            }
        }
        430 => {
            let (cap_eff, _, _) = slot.caps();
            let root_ns = slot.is_root_user_ns();
            if !slot.verify_seqlock() {
                return None;
            }
            let flags = arg1 as u32;
            let p = arg0 as *const u8;
            if (flags & !1) != 0 {
                Err(SyscallError::EINVAL)
            } else if !root_ns || (cap_eff & (1u64 << 21)) == 0 {
                Err(SyscallError::EPERM)
            } else if p.is_null() {
                Err(SyscallError::EFAULT)
            } else {
                let mut b = [0u8; 1];
                if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut b, p).is_err() {
                    Err(SyscallError::EFAULT)
                } else if b[0] == 0 {
                    Err(SyscallError::ENODEV)
                } else {
                    sys_fsopen(p, flags)
                }
            }
        }
        431 => sys_fsconfig(
            arg0 as i32,
            arg1 as u32,
            arg2 as *const u8,
            arg3 as *const u8,
            arg4 as i32,
        ),
        432 => sys_fsmount(arg0 as i32, arg1 as u32, arg2 as u32),
        433 => {
            let (cap_eff, _, _) = slot.caps();
            let root_ns = slot.is_root_user_ns();
            if !slot.verify_seqlock() {
                return None;
            }
            let flags = arg2 as u32;
            let dfd = arg0 as i32;
            let p = arg1 as *const u8;
            if (flags & !0xf) != 0 {
                Err(SyscallError::EINVAL)
            } else if !root_ns || (cap_eff & (1u64 << 21)) == 0 {
                Err(SyscallError::EPERM)
            } else if p.is_null() && (flags & 0x8) == 0 {
                Err(SyscallError::EFAULT)
            } else if dfd < 0 && dfd != AT_FDCWD && !p.is_null() {
                let mut b = [0u8; 1];
                if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut b, p).is_err() {
                    Err(SyscallError::EFAULT)
                } else if b[0] != b'/' {
                    Err(SyscallError::EBADF)
                } else {
                    sys_fspick(dfd, p, flags)
                }
            } else {
                sys_fspick(dfd, p, flags)
            }
        }
        442 => sys_mount_setattr(
            arg0 as i32,
            arg1 as *const u8,
            arg2 as u32,
            arg3 as *const u8,
            arg4 as usize,
        ),
        443 => sys_quotactl_fd(arg0 as u32, arg1 as u32, arg2 as u32, arg3 as *mut u8),
        467 => sys_open_tree_attr(
            arg0 as i32,
            arg1 as *const u8,
            arg2 as u32,
            arg3 as *const u8,
            arg4 as usize,
        ),
        472 => sys_fchroot(arg0 as i32),
        210 => sys_io_cancel_on_cpu(cpu, pid, arg0, arg1 as *const u8, arg2 as *mut u8),
        298 => {
            // PERF_VALID_FLAGS = 0x0f (FD_NO_GROUP|FD_OUTPUT|PID_CGROUP|FD_CLOEXEC)
            if (arg4 & !0x0f) != 0 || ((arg1 as i32) == -1 && (arg2 as i32) == -1) {
                Err(SyscallError::EINVAL)
            } else if arg0 == 0 {
                Err(SyscallError::EFAULT)
            } else {
                sys_perf_event_open(
                    arg0 as *const u8,
                    arg1 as i32,
                    arg2 as i32,
                    arg3 as i32,
                    arg4,
                )
            }
        }
        300 => sys_fanotify_init(arg0 as u32, arg1 as u32),
        301 => sys_fanotify_mark(
            arg0 as i32,
            arg1 as u32,
            arg2,
            arg3 as i32,
            arg4 as *const u8,
        ),
        323 => sys_userfaultfd(arg0 as u32),
        330 => sys_pkey_alloc(arg0 as u32, arg1 as u32),
        331 => sys_pkey_free(arg0 as i32),
        446 => sys_landlock_restrict_self(arg0 as i32, arg1 as u32),
        447 => sys_memfd_secret(arg0 as u32),
        448 => sys_process_mrelease(arg0 as i32, arg1 as u32),
        453 => sys_map_shadow_stack(arg0 as usize, arg1 as usize, arg2 as u32),
        460 => sys_lsm_set_self_attr(arg0 as u32, arg1 as *const u8, arg2 as u32, arg3 as u32),
        216 => sys_remap_file_pages(
            arg0 as usize,
            arg1 as usize,
            arg2 as usize,
            arg3 as usize,
            arg4 as usize,
        ),
        219 => sys_restart_syscall(),
        134 => sys_uselib(),
        156 => sys_sysctl(),
        174 => sys_create_module(),
        177 => sys_get_kernel_syms(),
        178 => sys_query_module(),
        180 => sys_nfsservctl(),
        181 => sys_getpmsg(),
        182 => sys_putpmsg(),
        183 => sys_afs_syscall(),
        184 => sys_tuxcall(),
        185 => sys_security(),
        205 => sys_set_thread_area(arg0 as *mut u8),
        211 => sys_get_thread_area(arg0 as *mut u8),
        212 => sys_lookup_dcookie(),
        214 => sys_epoll_ctl_old(),
        215 => sys_epoll_wait_old(),
        236 => sys_vserver(),
        336 => sys_uprobe(),
        _ => return None,
    };
    let _ = audit_tier1_epilogue(
        syscall_num,
        args,
        tgid,
        audit_host_euid_egid,
        audit_user_ns_id,
        &result,
    );
    let ret = match result {
        Ok(v) => v as i64,
        Err(err) => err.as_i64(),
    };
    if crate::process::syscall_slow_event_seq() != event_seq {
        increment_counter(TraceCounter::SyscallEntry, 1);
        let restart_nr = if ret == SyscallError::ERESTARTNOINTR.as_i64() {
            Some((syscall_num, true))
        } else if ret == SyscallError::EINTR.as_i64() && should_restart_syscall(syscall_num, &args)
        {
            Some((syscall_num, false))
        } else {
            None
        };
        return Some(finish_syscall_tail_raw(
            ret, false, restart_nr, None, false, event_seq,
        ));
    }
    let exit_idle = (cpu_local::syscall_fast_blockers()
        & (cpu_local::SYSCALL_BLOCKER_DEFERRED_MASK
            | cpu_local::SYSCALL_BLOCKER_PORT_UNCHARGE
            | cpu_local::SYSCALL_BLOCKER_NOT_GS_IDENTITY))
        == 0
        // SAFETY: `SYSCALL_BLOCKER_NOT_GS_IDENTITY == 0` verified above guarantees
        // `IdentityMethod::GsBase` is permanently active on this CPU.
        && unsafe { cpu_local::try_current_cpu_id_and_data_gs_unchecked() }.is_some_and(|(_, p)| {
            !p.has_periodic_tick_pending()
                && !p.need_resched.load(core::sync::atomic::Ordering::Acquire)
                && p.sched_pending_flags
                    .load(core::sync::atomic::Ordering::Acquire)
                    == 0
        });
    if !exit_idle {
        crate::scheduler_hook::reschedule_if_needed_syscall_return();
    }
    trace::increment_syscall_entry_and_exit_on_cpu(current_cpu_id());
    Some(ret)
}

pub fn syscall_dispatcher(
    syscall_num: u64,
    arg0: u64,
    arg1: u64,
    arg2: u64,
    arg3: u64,
    arg4: u64,
    arg5: u64,
) -> i64 {
    // KCOV builds must traverse the full syscall handlers so `coverage::trace_pc`
    // hooks (e.g. `sys_getpid_fast` edges 1110..1112) remain observable.
    #[cfg(not(feature = "kcov"))]
    if let Some(ret) = try_dispatch_tier0_leaf(syscall_num, arg0, arg1, arg2, arg3, arg4) {
        return ret;
    }

    syscall_dispatcher_tier1_or_full(syscall_num, arg0, arg1, arg2, arg3, arg4, arg5)
}

#[inline]
fn emit_sys_enter_tracepoint(syscall_num: u64, arg0: u64) {
    if trace::TP_SYS_ENTER.is_enabled() {
        emit_sys_enter_tracepoint_slow(syscall_num, arg0);
    }
}

#[cold]
#[inline(never)]
fn emit_sys_enter_tracepoint_slow(syscall_num: u64, arg0: u64) {
    let ts = crate::time::monotonic_ns();
    let _ = trace::TP_SYS_ENTER.emit(ts, &[syscall_num, arg0]);
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn syscall_dispatcher_tier1_or_full(
    syscall_num: u64,
    arg0: u64,
    arg1: u64,
    arg2: u64,
    arg3: u64,
    arg4: u64,
    arg5: u64,
) -> i64 {
    emit_sys_enter_tracepoint(syscall_num, arg0);
    #[cfg(not(feature = "kcov"))]
    if let Some(ret) = try_dispatch_tier1_leaf(syscall_num, arg0, arg1, arg2, arg3, arg4, arg5) {
        return ret;
    }
    #[cfg(not(feature = "kcov"))]
    if syscall_num == 15 {
        if let Some((cpu, pid)) = current_syscall_caller() {
            if let Some((rax, clean_post_seq)) = try_dispatch_rt_sigreturn_fast(cpu, pid) {
                if let Some(post_seq) = clean_post_seq {
                    if crate::process::syscall_slow_event_seq() == post_seq {
                        if !crate::scheduler_hook::syscall_return_is_idle_gs_fast() {
                            crate::scheduler_hook::reschedule_if_needed_syscall_return();
                        }
                        trace::increment_syscall_entry_and_exit_on_cpu(current_cpu_id());
                        return rax;
                    }
                }
                increment_counter(TraceCounter::SyscallEntry, 1);
                return finish_syscall_tail_raw(rax, false, None, None, false, 0);
            }
        }
    } else if syscall_num == 62 {
        if let Some((cpu, pid)) = current_syscall_caller() {
            let args = [arg0, arg1, arg2, arg3, arg4, arg5];
            if let Some(ret) = try_dispatch_kill_self_handler_fast(cpu, pid, &args) {
                return ret;
            }
        }
    }

    syscall_dispatcher_full(syscall_num, arg0, arg1, arg2, arg3, arg4, arg5)
}

#[cold]
fn deny_missing_syscall_context(entry_proc: Option<ProcessArc>, entry_event_seq: u64) -> i64 {
    increment_counter(TraceCounter::SyscallDenied, 1);
    let _ = audit::emit_lsm_denial(
        get_audit_subject(),
        AuditObject::None,
        "syscall_context",
        audit::AuditLsmReason::Internal,
        SyscallError::EPERM as i32,
        crate::time::get_ticks(),
    );
    finish_syscall_tail_raw(
        SyscallError::EPERM.as_i64(),
        false,
        None,
        entry_proc,
        false,
        entry_event_seq,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn syscall_dispatcher_full(
    mut syscall_num: u64,
    mut arg0: u64,
    mut arg1: u64,
    mut arg2: u64,
    mut arg3: u64,
    mut arg4: u64,
    mut arg5: u64,
) -> i64 {
    // Early-exit if this thread is marked for death by exit_group().
    // Without this, a pending_kill thread can execute one full syscall before the
    // flag is consumed at the normal syscall-return check point.
    // We use take_pending_process_exit() (which atomically clears the flag) and
    // terminate_self_and_halt() so the thread actually dies rather than looping
    // on EINTR indefinitely.
    let mut args = [arg0, arg1, arg2, arg3, arg4, arg5];
    let mut exec_handoff = false;
    let mut entry_tgid: ProcessId = 0;
    let mut entry_creds: Option<crate::process::CredentialIds> = None;
    let mut entry_audit_ids: Option<(u32, u32, u64)> = None;
    let mut fast_ns_id: Option<Result<usize, ()>> = None;
    let mut fast_cache: Option<crate::process::SyscallEntryFastCache> = None;
    let mut fast_clean_tail = false;
    let mut entry_event_seq: u64 = 0;
    let mut entry_proc: Option<ProcessArc> = None;

    // Issue #109 §4.1 + Perf Phase 6: Check the lock-free per-CPU syscall entry
    // cache BEFORE invoking per-CPU frame-owner / frame-binding callbacks. A
    // clean single-threaded cached hit has no custom signal handlers, no ptrace,
    // and is not exec/sigreturn, so clean-tail syscalls never consult
    // `frame_owner_pid` or `saved_frame_ptr`.
    // A fast path may have faulted in pages before deciding to fall back.
    // Bind the security checks and cache lookup to the task running here.
    let Some((cpu, pid)) = current_syscall_caller() else {
        increment_counter(TraceCounter::SyscallEntry, 1);
        return deny_missing_syscall_context(None, 0);
    };
    increment_counter_on_cpu(cpu, TraceCounter::SyscallEntry, 1);
    let verdict = {
        if let Some(crate::process::SyscallEntryState::Ready {
            proc_arc,
            exec_handoff: handoff,
            verdict,
            tgid,
            creds,
            audit_ids,
            fast_ns_id: ns_id,
            fast_cache: entry_fast_cache,
            fast_clean_tail: clean_tail,
            entry_event_seq: event_seq,
            is_traced: false,
        }) = crate::process::try_syscall_entry_fast_cache_on_cpu(cpu, pid, syscall_num, &args)
        {
            if !clean_tail {
                set_syscall_frame_owner(pid);
            }
            entry_proc = proc_arc;
            exec_handoff = handoff;
            entry_tgid = tgid;
            entry_creds = creds;
            entry_audit_ids = audit_ids;
            fast_ns_id = ns_id;
            fast_cache = entry_fast_cache;
            fast_clean_tail = clean_tail;
            entry_event_seq = event_seq;
            verdict
        } else {
            // M0 item 5: record this task as the owner of the current syscall frame, so
            // the MUTABLE frame accessor used by signal-handler delivery at the return
            // tail can reject a stale cross-task `frame_ptr` (defense-in-depth + the
            // invariant the future preemptive-IRQ slice relies on). Exec and raw-image
            // spawn also need this binding to redirect SYSRET into the replacement
            // image, even when no signal handler exists.
            set_syscall_frame_owner(pid);
            // Capture and validate the current CPU's syscall-frame binding BEFORE
            // any ptrace syscall-entry stop (which can switch CPUs or let the tracer
            // run on this CPU, clearing the per-CPU slot via `switch_context`).
            let (entry_fp, entry_owner) = current_syscall_frame_binding();
            let binding = is_valid_frame_binding(entry_fp, entry_owner, pid)
                .then_some((entry_fp, entry_owner));
            let want_snapshot = matches!(syscall_num, 15 | 59 | 322 | 517);
            let (prepared_verdict, was_traced) = match crate::process::syscall_entry_prepare(
                pid,
                syscall_num,
                &args,
                binding,
                want_snapshot,
            ) {
                crate::process::SyscallEntryState::Exit(exit_code) => {
                    increment_counter(TraceCounter::SyscallExit, 1);
                    let _ = crate::coredump::maybe_write_coredump(pid, exit_code);
                    terminate_self_and_halt(pid, exit_code);
                }
                crate::process::SyscallEntryState::MissingProcess => {
                    (seccomp::SeccompVerdict::kill(0), false)
                }
                crate::process::SyscallEntryState::Ready {
                    proc_arc,
                    exec_handoff: handoff,
                    verdict,
                    tgid,
                    creds,
                    audit_ids,
                    fast_ns_id: ns_id,
                    fast_cache: entry_fast_cache,
                    fast_clean_tail: clean_tail,
                    entry_event_seq: event_seq,
                    is_traced,
                } => {
                    entry_proc = proc_arc;
                    exec_handoff = handoff;
                    entry_tgid = tgid;
                    entry_creds = creds;
                    entry_audit_ids = audit_ids;
                    fast_ns_id = ns_id;
                    fast_cache = entry_fast_cache;
                    fast_clean_tail = clean_tail;
                    entry_event_seq = event_seq;
                    (verdict, is_traced)
                }
            };
            // For traced tasks only, run ptrace syscall-entry stop (and any
            // pending ATTACH/INTERRUPT stop) BEFORE seccomp, LSM, and dispatch — with
            // zero `Arc<Process>` held — and re-prepare if the tracer edited regs.
            if was_traced {
                drop(entry_proc.take());
                match ptrace::maybe_ptrace_syscall_entry_stop(pid, syscall_num) {
                    ptrace::PtraceSyscallEntryOutcome::Continue => {
                        if let Some((fp, owner)) = binding {
                            publish_syscall_frame_binding(fp, owner);
                        }
                        entry_proc = get_process(pid);
                        prepared_verdict
                    }
                    ptrace::PtraceSyscallEntryOutcome::Reload {
                        syscall_num: new_nr,
                        args: new_args,
                    } => {
                        syscall_num = new_nr;
                        args = new_args;
                        arg0 = new_args[0];
                        arg1 = new_args[1];
                        arg2 = new_args[2];
                        arg3 = new_args[3];
                        arg4 = new_args[4];
                        arg5 = new_args[5];
                        if let Some((fp, owner)) = binding {
                            publish_syscall_frame_binding(fp, owner);
                        }
                        match crate::process::syscall_entry_prepare(
                            pid,
                            syscall_num,
                            &args,
                            binding,
                            true,
                        ) {
                            crate::process::SyscallEntryState::Exit(exit_code) => {
                                increment_counter(TraceCounter::SyscallExit, 1);
                                let _ = crate::coredump::maybe_write_coredump(pid, exit_code);
                                terminate_self_and_halt(pid, exit_code);
                            }
                            crate::process::SyscallEntryState::MissingProcess => {
                                seccomp::SeccompVerdict::kill(0)
                            }
                            crate::process::SyscallEntryState::Ready {
                                proc_arc,
                                exec_handoff: handoff,
                                verdict,
                                tgid,
                                creds,
                                audit_ids,
                                fast_ns_id: ns_id,
                                fast_cache: entry_fast_cache,
                                fast_clean_tail: clean_tail,
                                entry_event_seq: event_seq,
                                ..
                            } => {
                                entry_proc = proc_arc;
                                exec_handoff = handoff;
                                entry_tgid = tgid;
                                entry_creds = creds;
                                entry_audit_ids = audit_ids;
                                fast_ns_id = ns_id;
                                fast_cache = entry_fast_cache;
                                fast_clean_tail = clean_tail;
                                entry_event_seq = event_seq;
                                verdict
                            }
                        }
                    }
                    ptrace::PtraceSyscallEntryOutcome::Skip(ret_val) => {
                        if let Some((fp, owner)) = binding {
                            publish_syscall_frame_binding(fp, owner);
                        }
                        // Route skipped syscalls through the common return safe point
                        // so pending signals, exit stops, rescheduling, and rseq run
                        // identically to dispatched syscalls with the tracer's RAX.
                        return finish_syscall_tail_raw(
                            ret_val,
                            false,
                            None,
                            None,
                            false,
                            entry_event_seq,
                        );
                    }
                    ptrace::PtraceSyscallEntryOutcome::Fatal(exit_code) => {
                        increment_counter(TraceCounter::SyscallExit, 1);
                        crate::process::terminate_pending_exit_and_halt(pid, exit_code);
                    }
                }
            } else {
                prepared_verdict
            }
        }
    };

    match verdict.action {
        seccomp::SeccompAction::Kill | seccomp::SeccompAction::KillProcess => {
            increment_counter(TraceCounter::SyscallDenied, 1);
            // Kill offending thread (Kill / SECCOMP_RET_KILL_THREAD) or entire
            // thread group (KillProcess / SECCOMP_RET_KILL_PROCESS) with SIGSYS
            // semantics and NEVER return.

            let (audit_uid, audit_gid, audit_user_ns_id) = entry_audit_ids.unwrap_or_else(|| {
                crate::process::audit_ids_for_pid(pid).unwrap_or((
                    AuditSubject::UNKNOWN_ID,
                    AuditSubject::UNKNOWN_ID,
                    AuditSubject::ROOT_USER_NS_ID,
                ))
            });
            seccomp::notify_violation_in_user_ns(
                pid as u32,
                audit_uid,
                audit_gid,
                audit_user_ns_id,
                syscall_num,
                &verdict,
                crate::time::get_ticks(),
            );

            // Release cached ProcessArc before abandoning the syscall stack so
            // reaping can reclaim the PCB allocation and its admission slot.
            drop(entry_proc);
            if matches!(verdict.action, seccomp::SeccompAction::KillProcess) {
                crate::process::terminate_group_with_signal_and_halt(pid, 31);
            } else {
                crate::process::terminate_thread_with_signal_and_halt(pid, 31);
            }
        }
        seccomp::SeccompAction::Trap(trap_data) => {
            increment_counter(TraceCounter::SyscallDenied, 1);

            if verdict.should_log {
                let (audit_uid, audit_gid, audit_user_ns_id) =
                    entry_audit_ids.unwrap_or_else(|| {
                        crate::process::audit_ids_for_pid(pid).unwrap_or((
                            AuditSubject::UNKNOWN_ID,
                            AuditSubject::UNKNOWN_ID,
                            AuditSubject::ROOT_USER_NS_ID,
                        ))
                    });
                seccomp::notify_violation_in_user_ns(
                    pid as u32,
                    audit_uid,
                    audit_gid,
                    audit_user_ns_id,
                    syscall_num,
                    &verdict,
                    crate::time::get_ticks(),
                );
            }

            return signal::deliver_seccomp_trap_signal(pid, entry_proc, trap_data, syscall_num);
        }
        seccomp::SeccompAction::UserNotif => {
            if verdict.should_log {
                let (audit_uid, audit_gid, audit_user_ns_id) =
                    entry_audit_ids.unwrap_or_else(|| {
                        crate::process::audit_ids_for_pid(pid).unwrap_or((
                            AuditSubject::UNKNOWN_ID,
                            AuditSubject::UNKNOWN_ID,
                            AuditSubject::ROOT_USER_NS_ID,
                        ))
                    });
                seccomp::notify_violation_in_user_ns(
                    pid as u32,
                    audit_uid,
                    audit_gid,
                    audit_user_ns_id,
                    syscall_num,
                    &verdict,
                    crate::time::get_ticks(),
                );
            }
            // Drop cached ProcessArc before blocking on supervisor notification.
            drop(entry_proc.take());
            match crate::seccomp_notif::handle_seccomp_user_notif(
                pid,
                verdict.notif_id,
                syscall_num,
                &args,
            ) {
                crate::seccomp_notif::UserNotifOutcome::Continue => {
                    entry_proc = get_process(pid);
                    // Fall through to normal syscall dispatch.
                }
                crate::seccomp_notif::UserNotifOutcome::Return(ret_val) => {
                    return finish_syscall_tail_raw(
                        ret_val,
                        false,
                        None,
                        get_process(pid),
                        false,
                        entry_event_seq,
                    );
                }
                crate::seccomp_notif::UserNotifOutcome::Interrupted => {
                    // Route signal / exit_group / ExecHandoff wakeups through the
                    // common syscall tail so `syscall_safe_point_locked`,
                    // `maybe_deliver_pending_signal` (`term_sig`, `WIFSIGNALED`,
                    // `group_fatal`, coredump), and `SA_RESTART` all run cleanly.
                    return finish_syscall_tail_raw(
                        SyscallError::EINTR.as_i64(),
                        false,
                        Some((syscall_num, false)),
                        get_process(pid),
                        false,
                        entry_event_seq,
                    );
                }
            }
        }
        seccomp::SeccompAction::Trace(_) => {
            // Without a `PTRACE_O_TRACESECCOMP` tracer, Linux fails SECCOMP_RET_TRACE
            // with -ENOSYS (-38).
            increment_counter(TraceCounter::SyscallDenied, 1);
            if verdict.should_log {
                let (audit_uid, audit_gid, audit_user_ns_id) =
                    entry_audit_ids.unwrap_or_else(|| {
                        crate::process::audit_ids_for_pid(pid).unwrap_or((
                            AuditSubject::UNKNOWN_ID,
                            AuditSubject::UNKNOWN_ID,
                            AuditSubject::ROOT_USER_NS_ID,
                        ))
                    });
                seccomp::notify_violation_in_user_ns(
                    pid as u32,
                    audit_uid,
                    audit_gid,
                    audit_user_ns_id,
                    syscall_num,
                    &verdict,
                    crate::time::get_ticks(),
                );
            }
            return finish_syscall_tail_raw(
                SyscallError::ENOSYS.as_i64(),
                false,
                None,
                entry_proc,
                false,
                entry_event_seq,
            );
        }
        seccomp::SeccompAction::Errno(e) => {
            increment_counter(TraceCounter::SyscallDenied, 1);
            // Return the error code - audit only if winning filter requested logging
            if verdict.should_log {
                let (audit_uid, audit_gid, audit_user_ns_id) =
                    entry_audit_ids.unwrap_or_else(|| {
                        crate::process::audit_ids_for_pid(pid).unwrap_or((
                            AuditSubject::UNKNOWN_ID,
                            AuditSubject::UNKNOWN_ID,
                            AuditSubject::ROOT_USER_NS_ID,
                        ))
                    });
                seccomp::notify_violation_in_user_ns(
                    pid as u32,
                    audit_uid,
                    audit_gid,
                    audit_user_ns_id,
                    syscall_num,
                    &verdict,
                    crate::time::get_ticks(),
                );
            }
            let ret = -(e as i64);
            return finish_syscall_tail_raw(ret, false, None, entry_proc, false, entry_event_seq);
        }
        seccomp::SeccompAction::Log => {
            // Log the violation but continue
            let (audit_uid, audit_gid, audit_user_ns_id) = entry_audit_ids.unwrap_or_else(|| {
                crate::process::audit_ids_for_pid(pid).unwrap_or((
                    AuditSubject::UNKNOWN_ID,
                    AuditSubject::UNKNOWN_ID,
                    AuditSubject::ROOT_USER_NS_ID,
                ))
            });
            seccomp::notify_violation_in_user_ns(
                pid as u32,
                audit_uid,
                audit_gid,
                audit_user_ns_id,
                syscall_num,
                &verdict,
                crate::time::get_ticks(),
            );
            // Fall through to dispatch
        }
        seccomp::SeccompAction::Allow => {
            // Continue to dispatch
        }
    }

    // Fail closed if security context credentials could not be snapshotted.
    // Defer materializing the 96-byte
    // `lsm::SyscallCtx` when LSM is in permissive-noop mode.
    let Some(audit_creds) = entry_creds else {
        return deny_missing_syscall_context(entry_proc, entry_event_seq);
    };
    let audit_pid = pid;
    let lsm_ctx = if !exec_handoff && !lsm::is_permissive_noop() {
        let lsm_ctx = lsm::SyscallCtx::from_snapshot(
            audit_pid,
            entry_tgid,
            Some(lsm::Credentials {
                uid: audit_creds.uid,
                gid: audit_creds.gid,
                euid: audit_creds.euid,
                egid: audit_creds.egid,
            }),
            syscall_num,
            &args,
        )
        .map(|ctx| match entry_audit_ids {
            Some((u, g, ns)) => ctx.with_audit_ids(u, g, ns),
            None => ctx,
        });
        let ctx = match lsm_ctx {
            Some(ctx) => ctx,
            None => {
                increment_counter(TraceCounter::SyscallDenied, 1);
                let ret = SyscallError::EPERM.as_i64();
                return finish_syscall_tail_raw(
                    ret,
                    false,
                    None,
                    entry_proc,
                    false,
                    entry_event_seq,
                );
            }
        };
        if let Err(err) = lsm::hook_syscall_enter(&ctx) {
            increment_counter(TraceCounter::SyscallDenied, 1);
            let errno = lsm_error_to_syscall(err);
            let ret = errno.as_i64();
            let _ = lsm::hook_syscall_exit(&ctx, ret as isize);
            return finish_syscall_tail_raw(ret, false, None, entry_proc, false, entry_event_seq);
        }
        Some(ctx)
    } else {
        None
    };

    // exec step 2: the exec a non-leader handed to this leader replaces
    // the call. Release `entry_proc` first because `run_exec_handoff()` can
    // terminate fatally without unwinding this frame.
    if exec_handoff {
        drop(entry_proc);
        let result = run_exec_handoff();
        return finish_syscall(
            syscall_num,
            &args,
            audit_pid,
            entry_audit_ids,
            None,
            result,
            false,
            None,
            false,
            0,
        );
    }

    // Release cached ProcessArc before any syscall whose handler may terminate
    // fatally without unwinding (`rt_sigreturn`, `execve`, `exit`, `kill`,
    // `tkill`, `exit_group`, `tgkill`, `spawn_image`) so the dying task's PCB
    // strong count never stays pinned on the abandoned syscall stack.
    if seccomp::syscall_table::drops_entry_proc(syscall_num) {
        entry_proc = None;
    }

    use seccomp::syscall_table::DispatchedSyscall as Sc;
    let result = match Sc::from_nr(syscall_num) {
        Some(sc) => match sc {
            // 进程管理
            Sc::Clone => sys_clone(
                arg0,
                arg1 as *mut u8,
                arg2 as *mut i32,
                arg3 as *mut i32,
                arg4,
                entry_proc.as_ref(),
            ),
            Sc::Exit => sys_exit(arg0 as i32),
            Sc::ExitGroup => sys_exit_group(arg0 as i32),
            // vfork(58) routed through sys_clone(CLONE_VFORK | CLONE_VM | SIGCHLD)
            // satisfying M2-1 invariant (b) (shared MmState, zero independent fork charge).
            Sc::Vfork => sys_vfork(entry_proc.as_ref()),
            Sc::Fork => sys_fork(entry_proc.as_ref()),
            // execve is now REAL path-based exec(pathname, argv, envp).
            // arg0 is a pathname pointer (NOT a raw ELF image) — the confused-deputy
            // is gone. Native raw-image spawn moved to sys_spawn_image (517).
            Sc::Execve => sys_execve(
                arg0 as *const u8,        // pathname
                arg1 as *const *const u8, // argv
                arg2 as *const *const u8, // envp
            ),
            // Linux wait4(pid, wstatus, options, rusage) —
            // the pid SELECTOR is arg0 and the status pointer is arg1. The old
            // dispatch passed arg0 (the PID) as the status pointer, so musl's
            // waitpid(pid, &status, 0) hit copy_to_user(pid) = EFAULT on the first
            // Ring-3 parent that ever reaped a real child (stress-v2 memory
            // profile, stage=cgroup_child_wait errno=14). rusage (arg3) is
            // accepted and ignored — Linux permits NULL.
            Sc::Wait4 => sys_wait4(
                (arg0 as i32) as i64,
                arg1 as *mut i32,
                arg2 as i32,
                arg3 as *mut u8,
                entry_proc.clone(),
            ),
            Sc::Getpid => sys_getpid_fast(fast_ns_id),
            Sc::Gettid => sys_gettid_fast(fast_ns_id),
            Sc::Getppid => sys_getppid(fast_cache.as_ref()),
            // Process groups & sessions.
            Sc::Setpgid => sys_setpgid(arg0 as i32, arg1 as i32),
            Sc::Getpgrp => sys_getpgrp(fast_cache.as_ref()),
            Sc::Setsid => sys_setsid(),
            Sc::Getpgid => sys_getpgid(arg0 as i32, fast_cache.as_ref()),
            Sc::Getsid => sys_getsid(arg0 as i32, fast_cache.as_ref()),
            Sc::Getuid => sys_getuid(entry_creds),
            Sc::Geteuid => sys_geteuid(entry_creds),
            Sc::Getgid => sys_getgid(entry_creds),
            Sc::Getegid => sys_getegid(entry_creds),
            // set*id, supplementary groups, and POSIX capabilities.
            Sc::Setuid => sys_setuid(arg0 as u32),
            Sc::Setgid => sys_setgid(arg0 as u32),
            Sc::Setreuid => sys_setreuid(arg0 as u32, arg1 as u32),
            Sc::Setregid => sys_setregid(arg0 as u32, arg1 as u32),
            Sc::Getgroups => sys_getgroups(arg0 as i32, arg1 as *mut u32, entry_proc.as_ref()),
            Sc::Setgroups => sys_setgroups(arg0 as usize, arg1 as *const u32),
            Sc::Setresuid => sys_setresuid(arg0 as u32, arg1 as u32, arg2 as u32),
            Sc::Getresuid => sys_getresuid(
                arg0 as *mut u32,
                arg1 as *mut u32,
                arg2 as *mut u32,
                entry_creds,
                fast_cache.as_ref(),
            ),
            Sc::Setresgid => sys_setresgid(arg0 as u32, arg1 as u32, arg2 as u32),
            Sc::Getresgid => sys_getresgid(
                arg0 as *mut u32,
                arg1 as *mut u32,
                arg2 as *mut u32,
                entry_creds,
                fast_cache.as_ref(),
            ),
            Sc::Setfsuid => sys_setfsuid(arg0 as u32),
            Sc::Setfsgid => sys_setfsgid(arg0 as u32),
            Sc::Capget => sys_capget(arg0 as *mut u8, arg1 as *mut u8, entry_proc.as_ref()),
            Sc::Capset => sys_capset(arg0 as *const u8, arg1 as *const u8),
            Sc::SetTidAddress => sys_set_tid_address(arg0 as *mut i32, entry_proc.as_ref()),
            Sc::SetRobustList => sys_set_robust_list(arg0 as *const u8, arg1 as usize),
            Sc::GetRobustList => {
                sys_get_robust_list(arg0 as i32, arg1 as *mut u64, arg2 as *mut u64)
            }
            Sc::Kill => sys_kill(arg0 as i32, arg1 as i32, entry_proc.as_ref()),
            // thread-directed signals.
            Sc::Tkill => sys_tkill(arg0 as i32, arg1 as i32),
            Sc::Tgkill => sys_tgkill(arg0 as i32, arg1 as i32, arg2 as i32),
            // M0 item 5: signal-handler delivery (sub-slice 1a).
            Sc::RtSigaction => sys_rt_sigaction(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *mut u8,
                arg3 as usize,
                entry_proc.as_ref(),
                fast_cache.as_ref(),
            ),
            Sc::RtSigprocmask => sys_rt_sigprocmask(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *mut u8,
                arg3 as usize,
                entry_proc.as_ref(),
                fast_cache.as_ref(),
            ),
            Sc::RtSigreturn => sys_rt_sigreturn(
                entry_proc.as_ref(),
                &mut fast_clean_tail,
                &mut entry_event_seq,
            ),
            // Extended POSIX/Linux RT signal syscalls + alternate signal stack.
            Sc::RtSigpending => sys_rt_sigpending(
                arg0 as *mut u8,
                arg1 as usize,
                entry_proc.as_ref(),
                fast_cache.as_ref(),
            ),
            Sc::RtSigtimedwait => sys_rt_sigtimedwait(
                arg0 as *const u8,
                arg1 as *mut u8,
                arg2 as *const u8,
                arg3 as usize,
            ),
            Sc::RtSigqueueinfo => sys_rt_sigqueueinfo(arg0 as i32, arg1 as i32, arg2 as *const u8),
            Sc::RtSigsuspend => {
                sys_rt_sigsuspend(arg0 as *const u8, arg1 as usize, entry_proc.as_ref())
            }
            Sc::Pause => sys_pause(entry_proc.as_ref()),
            Sc::Sigaltstack => sys_sigaltstack(
                arg0 as *const u8,
                arg1 as *mut u8,
                entry_proc.as_ref(),
                fast_cache.as_ref(),
            ),
            Sc::RtTgsigqueueinfo => {
                sys_rt_tgsigqueueinfo(arg0 as i32, arg1 as i32, arg2 as i32, arg3 as *const u8)
            }
            // Namespace unshare
            Sc::Unshare => sys_unshare(arg0 as u64),
            // Setns for mount namespace
            Sc::Setns => sys_setns(arg0 as i32, arg1 as i32),
            // mount, umount2, ptrace (P0)
            Sc::Mount => sys_mount(
                arg0 as *const u8,
                arg1 as *const u8,
                arg2 as *const u8,
                arg3,
                arg4 as *const u8,
            ),
            Sc::Umount2 => sys_umount2(arg0 as *const u8, arg1 as u32),
            Sc::Ptrace => sys_ptrace(arg0 as i64, arg1 as i32, arg2, arg3),
            Sc::ProcessVmReadv => sys_process_vm_readv(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as usize,
                arg3 as *const u8,
                arg4 as usize,
                arg5 as usize,
            ),
            Sc::ProcessVmWritev => sys_process_vm_writev(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as usize,
                arg3 as *const u8,
                arg4 as usize,
                arg5 as usize,
            ),

            // 文件I/O
            Sc::Read => sys_read(
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as usize,
                entry_proc.as_ref(),
            ),
            Sc::Write => sys_write(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as usize,
                entry_proc.as_ref(),
            ),
            Sc::Pread64 => sys_pread64(arg0 as i32, arg1 as *mut u8, arg2 as usize, arg3 as i64),
            Sc::Pwrite64 => {
                sys_pwrite64(arg0 as i32, arg1 as *const u8, arg2 as usize, arg3 as i64)
            }
            Sc::Preadv => sys_preadv(arg0 as i32, arg1 as *const Iovec, arg2 as usize, arg3, arg4),
            Sc::Pwritev => {
                sys_pwritev(arg0 as i32, arg1 as *const Iovec, arg2 as usize, arg3, arg4)
            }
            Sc::Preadv2 => sys_preadv2(
                arg0 as i32,
                arg1 as *const Iovec,
                arg2 as usize,
                arg3,
                arg4,
                arg5 as u32,
            ),
            Sc::Pwritev2 => sys_pwritev2(
                arg0 as i32,
                arg1 as *const Iovec,
                arg2 as usize,
                arg3,
                arg4,
                arg5 as u32,
            ),
            Sc::Open => sys_open(
                arg0 as *const u8,
                arg1 as i32,
                arg2 as u32,
                entry_proc.as_ref(),
            ),
            Sc::Openat => sys_openat(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as i32,
                arg3 as u32,
                entry_proc.as_ref(),
            ),
            Sc::Openat2 => sys_openat2(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *const OpenHow,
                arg3 as usize,
            ),
            Sc::Close => sys_close(arg0 as i32, entry_proc.as_ref()),
            Sc::CloseRange => sys_close_range(arg0 as u32, arg1 as u32, arg2 as u32),
            Sc::Stat => sys_stat(arg0 as *const u8, arg1 as *mut VfsStat, fast_cache.as_ref()),
            Sc::Fstat => sys_fstat(arg0 as i32, arg1 as *mut VfsStat, entry_proc.as_ref()),
            Sc::Lstat => sys_lstat(arg0 as *const u8, arg1 as *mut VfsStat, fast_cache.as_ref()),
            Sc::Fstatat => sys_fstatat(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *mut VfsStat,
                arg3 as i32,
                fast_cache.as_ref(),
            ),
            // Statx - modern extended stat interface
            Sc::Statx => sys_statx(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as i32,
                arg3 as u32,
                arg4 as *mut u8,
            ),
            Sc::Lseek => sys_lseek(arg0 as i32, arg1 as i64, arg2 as i32),
            Sc::Ioctl => sys_ioctl(arg0 as i32, arg1, arg2),
            Sc::Readv => sys_readv(arg0 as i32, arg1 as *const Iovec, arg2 as usize),
            Sc::Writev => sys_writev(arg0 as i32, arg1 as *const Iovec, arg2 as usize),
            Sc::Pipe => sys_pipe(arg0 as *mut i32, entry_proc.as_ref()),
            Sc::Dup => sys_dup(arg0 as i32, entry_proc.as_ref()),
            Sc::Dup2 => sys_dup2(arg0 as i32, arg1 as i32, entry_proc.as_ref()),
            Sc::Fcntl => sys_fcntl(arg0 as i32, arg1 as i32, arg2, entry_proc.as_ref()),
            Sc::Dup3 => sys_dup3(arg0 as i32, arg1 as i32, arg2 as i32, entry_proc.as_ref()),
            Sc::Truncate => sys_truncate(arg0 as *const u8, arg1 as i64),
            Sc::Ftruncate => sys_ftruncate(arg0 as i32, arg1 as i64),
            Sc::Flock => sys_flock(arg0 as i32, arg1 as i32),
            Sc::Fallocate => sys_fallocate(arg0 as i32, arg1 as i32, arg2 as i64, arg3 as i64),
            Sc::Sendfile => sys_sendfile(arg0 as i32, arg1 as i32, arg2 as *mut i64, arg3 as usize),
            Sc::CopyFileRange => sys_copy_file_range(
                arg0 as i32,
                arg1 as *mut i64,
                arg2 as i32,
                arg3 as *mut i64,
                arg4 as usize,
                arg5 as u32,
            ),
            Sc::Splice => sys_splice(
                arg0 as i32,
                arg1 as *mut i64,
                arg2 as i32,
                arg3 as *mut i64,
                arg4 as usize,
                arg5 as u32,
            ),
            Sc::Tee => sys_tee(arg0 as i32, arg1 as i32, arg2 as usize, arg3 as u32),
            Sc::Vmsplice => {
                sys_vmsplice(arg0 as i32, arg1 as *const u8, arg2 as usize, arg3 as u32)
            }
            Sc::Fsync => sys_fsync(arg0 as i32, entry_proc.as_ref()),
            Sc::Fdatasync => sys_fdatasync(arg0 as i32, entry_proc.as_ref()),
            Sc::Sync => sys_sync(),
            Sc::Syncfs => sys_syncfs(arg0 as i32),
            Sc::SyncFileRange => {
                sys_sync_file_range(arg0 as i32, arg1 as i64, arg2 as i64, arg3 as u32)
            }
            Sc::Creat => sys_creat(arg0 as *const u8, arg1 as u32, entry_proc.as_ref()),
            Sc::Fadvise64 => sys_fadvise64(arg0 as i32, arg1 as i64, arg2 as i64, arg3 as i32),
            Sc::Readahead => sys_readahead(arg0 as i32, arg1 as i64, arg2 as usize),
            // Extended attributes (188-199, 463-466)
            Sc::Setxattr => sys_setxattr(
                arg0 as *const u8,
                arg1 as *const u8,
                arg2 as *const u8,
                arg3 as usize,
                arg4 as u32,
            ),
            Sc::Lsetxattr => sys_lsetxattr(
                arg0 as *const u8,
                arg1 as *const u8,
                arg2 as *const u8,
                arg3 as usize,
                arg4 as u32,
            ),
            Sc::Fsetxattr => sys_fsetxattr(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *const u8,
                arg3 as usize,
                arg4 as u32,
            ),
            Sc::Getxattr => sys_getxattr(
                arg0 as *const u8,
                arg1 as *const u8,
                arg2 as *mut u8,
                arg3 as usize,
            ),
            Sc::Lgetxattr => sys_lgetxattr(
                arg0 as *const u8,
                arg1 as *const u8,
                arg2 as *mut u8,
                arg3 as usize,
            ),
            Sc::Fgetxattr => sys_fgetxattr(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *mut u8,
                arg3 as usize,
            ),
            Sc::Listxattr => sys_listxattr(arg0 as *const u8, arg1 as *mut u8, arg2 as usize),
            Sc::Llistxattr => sys_llistxattr(arg0 as *const u8, arg1 as *mut u8, arg2 as usize),
            Sc::Flistxattr => sys_flistxattr(arg0 as i32, arg1 as *mut u8, arg2 as usize),
            Sc::Removexattr => sys_removexattr(arg0 as *const u8, arg1 as *const u8),
            Sc::Lremovexattr => sys_lremovexattr(arg0 as *const u8, arg1 as *const u8),
            Sc::Fremovexattr => sys_fremovexattr(arg0 as i32, arg1 as *const u8),
            Sc::Setxattrat => sys_setxattrat(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as u32,
                arg3 as *const u8,
                arg4 as *const u8,
                arg5 as usize,
            ),
            Sc::Getxattrat => sys_getxattrat(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as u32,
                arg3 as *const u8,
                arg4 as *const u8,
                arg5 as usize,
            ),
            Sc::Listxattrat => sys_listxattrat(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as u32,
                arg3 as *mut u8,
                arg4 as usize,
            ),
            Sc::Removexattrat => sys_removexattrat(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as u32,
                arg3 as *const u8,
            ),
            // Inotify (253-255, 294) and fanotify (300-301)
            Sc::InotifyInit => sys_inotify_init(),
            Sc::InotifyInit1 => sys_inotify_init1(arg0 as i32),
            Sc::InotifyAddWatch => {
                sys_inotify_add_watch(arg0 as i32, arg1 as *const u8, arg2 as u32)
            }
            Sc::InotifyRmWatch => sys_inotify_rm_watch(arg0 as i32, arg1 as i32),
            Sc::FanotifyInit => sys_fanotify_init(arg0 as u32, arg1 as u32),
            Sc::FanotifyMark => sys_fanotify_mark(
                arg0 as i32,
                arg1 as u32,
                arg2,
                arg3 as i32,
                arg4 as *const u8,
            ),
            // SysV IPC (29-31, 64-71, 220) and POSIX Message Queues (240-245)
            Sc::Shmget => sys_shmget(arg0 as i32, arg1 as usize, arg2 as i32),
            Sc::Shmat => sys_shmat(arg0 as i32, arg1 as usize, arg2 as i32),
            Sc::Shmctl => sys_shmctl(arg0 as i32, arg1 as i32, arg2 as *mut u8),
            Sc::Shmdt => sys_shmdt(arg0 as usize),
            Sc::Semget => sys_semget(arg0 as i32, arg1 as i32, arg2 as i32),
            Sc::Semop => sys_semop(arg0 as i32, arg1 as *const u8, arg2 as usize),
            Sc::Semctl => sys_semctl(arg0 as i32, arg1 as i32, arg2 as i32, arg3 as usize),
            Sc::Semtimedop => sys_semtimedop(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as usize,
                arg3 as *const u8,
            ),
            Sc::Msgget => sys_msgget(arg0 as i32, arg1 as i32),
            Sc::Msgsnd => sys_msgsnd(arg0 as i32, arg1 as *const u8, arg2 as usize, arg3 as i32),
            Sc::Msgrcv => sys_msgrcv(
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as usize,
                arg3 as i64,
                arg4 as i32,
            ),
            Sc::Msgctl => sys_msgctl(arg0 as i32, arg1 as i32, arg2 as *mut u8),
            Sc::MqOpen => sys_mq_open(
                arg0 as *const u8,
                arg1 as i32,
                arg2 as u32,
                arg3 as *const u8,
            ),
            Sc::MqUnlink => sys_mq_unlink(arg0 as *const u8),
            Sc::MqTimedsend => sys_mq_timedsend(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as usize,
                arg3 as u32,
                arg4 as *const u8,
            ),
            Sc::MqTimedreceive => sys_mq_timedreceive(
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as usize,
                arg3 as *mut u32,
                arg4 as *const u8,
            ),
            Sc::MqNotify => sys_mq_notify(arg0 as i32, arg1 as *const u8),
            Sc::MqGetsetattr => sys_mq_getsetattr(arg0 as i32, arg1 as *const u8, arg2 as *mut u8),
            // New Mount API (428-433, 442, 457-458, 467), Futex2 (449, 454-456),
            // and Modern VFS/NS/MM/Sched (440, 448, 451, 468-472)
            Sc::OpenTree => sys_open_tree(arg0 as i32, arg1 as *const u8, arg2 as u32),
            Sc::MoveMount => sys_move_mount(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as i32,
                arg3 as *const u8,
                arg4 as u32,
            ),
            Sc::Fsopen => sys_fsopen(arg0 as *const u8, arg1 as u32),
            Sc::Fsconfig => sys_fsconfig(
                arg0 as i32,
                arg1 as u32,
                arg2 as *const u8,
                arg3 as *const u8,
                arg4 as i32,
            ),
            Sc::Fsmount => sys_fsmount(arg0 as i32, arg1 as u32, arg2 as u32),
            Sc::Fspick => sys_fspick(arg0 as i32, arg1 as *const u8, arg2 as u32),
            Sc::ProcessMadvise => sys_process_madvise(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as usize,
                arg3 as i32,
                arg4 as u32,
            ),
            Sc::MountSetattr => sys_mount_setattr(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as u32,
                arg3 as *const u8,
                arg4 as usize,
            ),
            Sc::ProcessMrelease => sys_process_mrelease(arg0 as i32, arg1 as u32),
            Sc::FutexWaitv => sys_futex_waitv(
                arg0 as *const u8,
                arg1 as u32,
                arg2 as u32,
                arg3 as *const u8,
                arg4 as i32,
            ),
            Sc::Cachestat => {
                sys_cachestat(arg0 as u32, arg1 as *const u8, arg2 as *mut u8, arg3 as u32)
            }
            Sc::FutexWake => sys_futex_wake(arg0 as usize, arg1, arg2 as i32, arg3 as u32),
            Sc::FutexWait => sys_futex_wait(
                arg0 as usize,
                arg1,
                arg2,
                arg3 as u32,
                arg4 as *const u8,
                arg5 as i32,
            ),
            Sc::FutexRequeue => {
                sys_futex_requeue(arg0 as *const u8, arg1 as u32, arg2 as i32, arg3 as i32)
            }
            Sc::Statmount => sys_statmount(
                arg0 as *const u8,
                arg1 as *mut u8,
                arg2 as usize,
                arg3 as u32,
            ),
            Sc::Listmount => sys_listmount(
                arg0 as *const u8,
                arg1 as *mut u64,
                arg2 as usize,
                arg3 as u32,
            ),
            Sc::OpenTreeAttr => sys_open_tree_attr(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as u32,
                arg3 as *const u8,
                arg4 as usize,
            ),
            Sc::FileGetattr => sys_file_getattr(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *mut u8,
                arg3 as usize,
                arg4 as u32,
            ),
            Sc::FileSetattr => sys_file_setattr(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *const u8,
                arg3 as usize,
                arg4 as u32,
            ),
            Sc::Listns => sys_listns(
                arg0 as *const u8,
                arg1 as *mut u64,
                arg2 as usize,
                arg3 as u32,
            ),
            Sc::RseqSliceYield => sys_rseq_slice_yield(),
            Sc::Fchroot => sys_fchroot(arg0 as i32),
            // Remaining 15 P2 syscalls (100% P2 complete -> 322/386)
            Sc::PerfEventOpen => sys_perf_event_open(
                arg0 as *const u8,
                arg1 as i32,
                arg2 as i32,
                arg3 as i32,
                arg4,
            ),
            Sc::Bpf => sys_bpf(arg0 as i32, arg1 as *mut u8, arg2 as u32),
            Sc::Userfaultfd => sys_userfaultfd(arg0 as u32),
            Sc::IoUringSetup => sys_io_uring_setup(arg0 as u32, arg1 as *mut u8),
            Sc::IoUringEnter => sys_io_uring_enter(
                arg0 as u32,
                arg1 as u32,
                arg2 as u32,
                arg3 as u32,
                arg4 as *const u8,
                arg5 as usize,
            ),
            Sc::IoUringRegister => {
                sys_io_uring_register(arg0 as u32, arg1 as u32, arg2 as *mut u8, arg3 as u32)
            }
            Sc::LandlockCreateRuleset => {
                sys_landlock_create_ruleset(arg0 as *const u8, arg1 as usize, arg2 as u32)
            }
            Sc::LandlockAddRule => {
                sys_landlock_add_rule(arg0 as i32, arg1 as u32, arg2 as *const u8, arg3 as u32)
            }
            Sc::LandlockRestrictSelf => sys_landlock_restrict_self(arg0 as i32, arg1 as u32),
            Sc::MemfdSecret => sys_memfd_secret(arg0 as u32),
            Sc::MapShadowStack => sys_map_shadow_stack(arg0 as usize, arg1 as usize, arg2 as u32),
            Sc::LsmGetSelfAttr => {
                sys_lsm_get_self_attr(arg0 as u32, arg1 as *mut u8, arg2 as *mut u32, arg3 as u32)
            }
            Sc::LsmSetSelfAttr => {
                sys_lsm_set_self_attr(arg0 as u32, arg1 as *const u8, arg2 as u32, arg3 as u32)
            }
            Sc::LsmListModules => {
                sys_lsm_list_modules(arg0 as *mut u64, arg1 as *mut u32, arg2 as u32)
            }
            Sc::Mseal => sys_mseal(arg0 as usize, arg1 as usize, arg2),
            // 33 P3 compat, Protection Keys, NUMA policy & Keyring syscalls
            Sc::Getdents => sys_getdents(arg0 as u32, arg1 as *mut u8, arg2 as u32),
            Sc::Personality => sys_personality(arg0),
            Sc::Ustat => sys_ustat(arg0 as u32, arg1 as *mut u8),
            Sc::Sysfs => sys_sysfs(arg0 as i32, arg1 as usize, arg2 as usize),
            Sc::Vhangup => sys_vhangup(),
            Sc::Adjtimex => sys_adjtimex(arg0 as *mut u8),
            Sc::ClockAdjtime => sys_clock_adjtime(arg0 as i32, arg1 as *mut u8),
            Sc::Acct => sys_acct(arg0 as *const u8),
            Sc::Swapon => sys_swapon(arg0 as *const u8, arg1 as i32),
            Sc::Swapoff => sys_swapoff(arg0 as *const u8),
            Sc::Iopl => sys_iopl(arg0 as u32),
            Sc::Ioperm => sys_ioperm(arg0 as usize, arg1 as usize, arg2 as i32),
            Sc::IoprioSet => sys_ioprio_set(arg0 as i32, arg1 as i32, arg2 as i32),
            Sc::IoprioGet => sys_ioprio_get(arg0 as i32, arg1 as i32),
            Sc::Kcmp => sys_kcmp(
                arg0 as i32,
                arg1 as i32,
                arg2 as i32,
                arg3 as usize,
                arg4 as usize,
            ),
            Sc::RestartSyscall => sys_restart_syscall(),
            Sc::NameToHandleAt => sys_name_to_handle_at(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *mut u8,
                arg3 as *mut i32,
                arg4 as i32,
            ),
            Sc::OpenByHandleAt => {
                sys_open_by_handle_at(arg0 as i32, arg1 as *const u8, arg2 as i32)
            }
            Sc::RemapFilePages => sys_remap_file_pages(
                arg0 as usize,
                arg1 as usize,
                arg2 as usize,
                arg3 as usize,
                arg4 as usize,
            ),
            Sc::EpollCtlOld => sys_epoll_ctl_old(),
            Sc::EpollWaitOld => sys_epoll_wait_old(),
            Sc::PkeyMprotect => {
                sys_pkey_mprotect(arg0 as usize, arg1 as usize, arg2 as i32, arg3 as i32)
            }
            Sc::PkeyAlloc => sys_pkey_alloc(arg0 as u32, arg1 as u32),
            Sc::PkeyFree => sys_pkey_free(arg0 as i32),
            Sc::Mbind => sys_mbind(
                arg0 as usize,
                arg1 as usize,
                arg2,
                arg3 as *const u64,
                arg4 as usize,
                arg5 as u32,
            ),
            Sc::SetMempolicy => sys_set_mempolicy(arg0 as i32, arg1 as *const u64, arg2 as usize),
            Sc::GetMempolicy => sys_get_mempolicy(
                arg0 as *mut i32,
                arg1 as *mut u64,
                arg2 as usize,
                arg3 as usize,
                arg4,
            ),
            Sc::MigratePages => sys_migrate_pages(
                arg0 as i32,
                arg1 as usize,
                arg2 as *const u64,
                arg3 as *const u64,
            ),
            Sc::MovePages => sys_move_pages(
                arg0 as i32,
                arg1 as usize,
                arg2 as *const usize,
                arg3 as *const i32,
                arg4 as *mut i32,
                arg5 as i32,
            ),
            Sc::SetMempolicyHomeNode => sys_set_mempolicy_home_node(
                arg0 as usize,
                arg1 as usize,
                arg2 as usize,
                arg3 as usize,
            ),
            Sc::AddKey => sys_add_key(
                arg0 as *const u8,
                arg1 as *const u8,
                arg2 as *const u8,
                arg3 as usize,
                arg4 as i32,
            ),
            Sc::RequestKey => sys_request_key(
                arg0 as *const u8,
                arg1 as *const u8,
                arg2 as *const u8,
                arg3 as i32,
            ),
            Sc::Keyctl => sys_keyctl(
                arg0 as i32,
                arg1 as usize,
                arg2 as usize,
                arg3 as usize,
                arg4 as usize,
            ),
            // Final 31 Linux x86-64 P3 syscalls (386/386 = 100% parity!)
            Sc::IoSetup => sys_io_setup(arg0 as u32, arg1 as *mut u64),
            Sc::IoDestroy => sys_io_destroy(arg0),
            Sc::IoGetevents => sys_io_getevents(
                arg0,
                arg1 as i64,
                arg2 as i64,
                arg3 as *mut u8,
                arg4 as *const u8,
            ),
            Sc::IoSubmit => sys_io_submit(arg0, arg1 as i64, arg2 as *const usize),
            Sc::IoCancel => sys_io_cancel(arg0, arg1 as *const u8, arg2 as *mut u8),
            Sc::IoPgetevents => sys_io_pgetevents(
                arg0,
                arg1 as i64,
                arg2 as i64,
                arg3 as *mut u8,
                arg4 as *const u8,
                arg5 as *const u8,
            ),
            Sc::ModifyLdt => sys_modify_ldt(arg0 as i32, arg1 as *mut u8, arg2 as usize),
            Sc::SetThreadArea => sys_set_thread_area(arg0 as *mut u8),
            Sc::GetThreadArea => sys_get_thread_area(arg0 as *mut u8),
            Sc::InitModule => sys_init_module(arg0 as *const u8, arg1 as usize, arg2 as *const u8),
            Sc::FinitModule => sys_finit_module(arg0 as i32, arg1 as *const u8, arg2 as i32),
            Sc::DeleteModule => sys_delete_module(arg0 as *const u8, arg1 as u32),
            Sc::KexecLoad => sys_kexec_load(
                arg0 as usize,
                arg1 as usize,
                arg2 as *const u8,
                arg3 as usize,
            ),
            Sc::KexecFileLoad => sys_kexec_file_load(
                arg0 as i32,
                arg1 as i32,
                arg2 as usize,
                arg3 as *const u8,
                arg4 as usize,
            ),
            Sc::Quotactl => {
                sys_quotactl(arg0 as u32, arg1 as *const u8, arg2 as u32, arg3 as *mut u8)
            }
            Sc::QuotactlFd => {
                sys_quotactl_fd(arg0 as u32, arg1 as u32, arg2 as u32, arg3 as *mut u8)
            }
            Sc::Uretprobe => sys_uretprobe(),
            Sc::Uprobe => sys_uprobe(),
            Sc::Uselib => sys_uselib(),
            Sc::Sysctl => sys_sysctl(),
            Sc::CreateModule => sys_create_module(),
            Sc::GetKernelSyms => sys_get_kernel_syms(),
            Sc::QueryModule => sys_query_module(),
            Sc::Nfsservctl => sys_nfsservctl(),
            Sc::Getpmsg => sys_getpmsg(),
            Sc::Putpmsg => sys_putpmsg(),
            Sc::AfsSyscall => sys_afs_syscall(),
            Sc::Tuxcall => sys_tuxcall(),
            Sc::Security => sys_security(),
            Sc::LookupDcookie => sys_lookup_dcookie(),
            Sc::Vserver => sys_vserver(),
            Sc::Getdents64 => sys_getdents64(
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as usize,
                fast_cache.as_ref(),
            ),
            Sc::Pipe2 => sys_pipe2(arg0 as *mut i32, arg1 as i32, entry_proc.as_ref()),

            // 文件系统操作
            Sc::Access => sys_access(arg0 as *const u8, arg1 as i32),
            Sc::Getcwd => sys_getcwd(arg0 as *mut u8, arg1 as usize),
            Sc::Chdir => sys_chdir(arg0 as *const u8),
            Sc::Fchdir => sys_fchdir(arg0 as i32),
            Sc::Mkdir => sys_mkdir(arg0 as *const u8, arg1 as u32),
            Sc::Rmdir => sys_rmdir(arg0 as *const u8),
            Sc::Link => sys_link(arg0 as *const u8, arg1 as *const u8),
            Sc::Unlink => sys_unlink(arg0 as *const u8),
            Sc::Symlink => sys_symlink(arg0 as *const u8, arg1 as *const u8),
            Sc::Readlink => sys_readlink(arg0 as *const u8, arg1 as *mut u8, arg2 as usize),
            Sc::Rename => sys_rename(arg0 as *const u8, arg1 as *const u8),
            Sc::Renameat => sys_renameat(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as i32,
                arg3 as *const u8,
            ),
            Sc::Renameat2 => sys_renameat2(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as i32,
                arg3 as *const u8,
                arg4 as u32,
            ),
            Sc::Chmod => sys_chmod(arg0 as *const u8, arg1 as u32),
            Sc::Fchmod => sys_fchmod(arg0 as i32, arg1 as u32),
            Sc::Umask => sys_umask(arg0 as u32, entry_proc.as_ref()),
            Sc::Mknod => sys_mknod(arg0 as *const u8, arg1 as u32, arg2),
            Sc::Statfs => sys_statfs(arg0 as *const u8, arg1 as *mut u8),
            Sc::Fstatfs => sys_fstatfs(arg0 as i32, arg1 as *mut u8),
            // General *at() VFS family
            Sc::Mkdirat => sys_mkdirat(arg0 as i32, arg1 as *const u8, arg2 as u32),
            Sc::Mknodat => sys_mknodat(arg0 as i32, arg1 as *const u8, arg2 as u32, arg3),
            Sc::Fchownat => sys_fchownat(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as u32,
                arg3 as u32,
                arg4 as i32,
            ),
            Sc::Unlinkat => sys_unlinkat(arg0 as i32, arg1 as *const u8, arg2 as i32),
            Sc::Linkat => sys_linkat(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as i32,
                arg3 as *const u8,
                arg4 as i32,
            ),
            Sc::Symlinkat => sys_symlinkat(arg0 as *const u8, arg1 as i32, arg2 as *const u8),
            Sc::Readlinkat => sys_readlinkat(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *mut u8,
                arg3 as usize,
            ),
            Sc::Fchmodat => sys_fchmodat(arg0 as i32, arg1 as *const u8, arg2 as u32),
            Sc::Fchmodat2 => {
                sys_fchmodat2(arg0 as i32, arg1 as *const u8, arg2 as u32, arg3 as i32)
            }
            Sc::Faccessat => sys_faccessat(arg0 as i32, arg1 as *const u8, arg2 as i32),
            Sc::Faccessat2 => {
                sys_faccessat2(arg0 as i32, arg1 as *const u8, arg2 as i32, arg3 as i32)
            }
            Sc::Utimensat => sys_utimensat(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *const u8,
                arg3 as i32,
            ),
            Sc::Utime => sys_utime(arg0 as *const u8, arg1 as *const u8),
            Sc::Utimes => sys_utimes(arg0 as *const u8, arg1 as *const u8),
            Sc::Futimesat => sys_futimesat(arg0 as i32, arg1 as *const u8, arg2 as *const u8),
            Sc::PivotRoot => sys_pivot_root(arg0 as *const u8, arg1 as *const u8),
            Sc::Chroot => sys_chroot(arg0 as *const u8),

            // POSIX resource limits (closes the RLIMIT allowed-but-ENOSYS seam).
            // prlimit64 arg order: (pid, resource, NEW=arg2, OLD=arg3) — keep new=arg2/old=arg3.
            Sc::Getrlimit => sys_getrlimit(
                arg0 as u32,
                arg1 as *mut u8,
                entry_proc.as_ref(),
                fast_cache.as_ref(),
            ),
            Sc::Setrlimit => sys_setrlimit(arg0 as u32, arg1 as *const u8, entry_proc.as_ref()),
            Sc::Prlimit64 => sys_prlimit64(
                arg0 as i32,
                arg1 as u32,
                arg2 as *const u8,
                arg3 as *mut u8,
                entry_proc.as_ref(),
                fast_cache.as_ref(),
            ),

            // 内存管理
            Sc::Brk => sys_brk(arg0 as usize),
            Sc::Mmap => sys_mmap(
                arg0 as usize,
                arg1 as usize,
                arg2 as i32,
                arg3 as i32,
                arg4 as i32,
                arg5 as i64,
                entry_proc.as_ref(),
            ),
            Sc::Mprotect => sys_mprotect(arg0 as usize, arg1 as usize, arg2 as i32),
            Sc::Munmap => sys_munmap(arg0 as usize, arg1 as usize, entry_proc.as_ref()),

            // 架构相关
            Sc::ArchPrctl => sys_arch_prctl(arg0 as i32, arg1 as u64),

            // Futex
            // 传递第4个参数用于超时
            Sc::Futex => sys_futex(
                arg0 as usize,
                arg1 as i32,
                arg2 as u32,
                arg3 as usize,
                arg4 as usize,
                arg5 as u32,
            ),

            // 安全/沙箱 (Seccomp/Prctl)
            Sc::Prctl => sys_prctl(arg0 as i32, arg1, arg2, arg3, arg4, entry_proc.as_ref()),
            Sc::Seccomp => sys_seccomp(arg0 as u32, arg1 as u32, arg2),

            // 时间相关
            Sc::Nanosleep => sys_nanosleep(arg0 as *const TimeSpec, arg1 as *mut TimeSpec),
            Sc::Getitimer => sys_getitimer(arg0 as i32, arg1 as *mut ITimerVal),
            Sc::Alarm => sys_alarm(arg0 as u32),
            Sc::Setitimer => sys_setitimer(
                arg0 as i32,
                arg1 as *const ITimerVal,
                arg2 as *mut ITimerVal,
            ),
            Sc::Gettimeofday => sys_gettimeofday(arg0 as *mut TimeVal, arg1 as usize),
            Sc::TimerCreate => {
                sys_timer_create(arg0 as i32, arg1 as *const SigEvent, arg2 as *mut i32)
            }
            Sc::TimerSettime => sys_timer_settime(
                arg0 as i32,
                arg1 as i32,
                arg2 as *const ITimerSpec,
                arg3 as *mut ITimerSpec,
            ),
            Sc::TimerGettime => sys_timer_gettime(arg0 as i32, arg1 as *mut ITimerSpec),
            Sc::TimerGetoverrun => sys_timer_getoverrun(arg0 as i32),
            Sc::TimerDelete => sys_timer_delete(arg0 as i32),
            Sc::ClockGettime => sys_clock_gettime(arg0 as i32, arg1 as *mut TimeSpec),
            Sc::ClockSettime => sys_clock_settime(arg0 as i32, arg1 as *const TimeSpec),
            Sc::Time => sys_time(arg0 as *mut i64),
            Sc::Settimeofday => sys_settimeofday(arg0 as *const TimeVal, arg1 as *const u8),
            Sc::ClockGetres => sys_clock_getres(arg0 as i32, arg1 as *mut TimeSpec),
            Sc::ClockNanosleep => sys_clock_nanosleep(
                arg0 as i32,
                arg1 as i32,
                arg2 as *const TimeSpec,
                arg3 as *mut TimeSpec,
            ),

            // 系统信息 & N2.7 资源使用/优先级/CPU
            Sc::Uname => sys_uname(arg0 as *mut UtsName),
            Sc::Sethostname => sys_sethostname(arg0 as *const u8, arg1 as usize),
            Sc::Setdomainname => sys_setdomainname(arg0 as *const u8, arg1 as usize),
            Sc::Syslog => sys_syslog(arg0 as i32, arg1 as *mut u8, arg2 as i32),
            Sc::Reboot => sys_reboot(arg0 as u32, arg1 as u32, arg2 as u32, arg3 as usize),
            Sc::Getrusage => sys_getrusage(arg0 as i32, arg1 as *mut u8, entry_proc.as_ref()),
            Sc::Sysinfo => sys_sysinfo(arg0 as *mut u8, fast_cache.as_ref()),
            Sc::Times => sys_times(arg0 as *mut u8),
            Sc::Getpriority => sys_getpriority(
                arg0 as i32,
                arg1 as u32,
                entry_proc.as_ref(),
                fast_cache.as_ref(),
            ),
            Sc::Setpriority => sys_setpriority(arg0 as i32, arg1 as u32, arg2 as i32),
            Sc::SchedSetparam => sys_sched_setparam(arg0 as i32, arg1 as *const i32),
            Sc::SchedGetparam => sys_sched_getparam(arg0 as i32, arg1 as *mut i32),
            Sc::SchedSetscheduler => {
                sys_sched_setscheduler(arg0 as i32, arg1 as i32, arg2 as *const i32)
            }
            Sc::SchedGetscheduler => sys_sched_getscheduler(arg0 as i32),
            Sc::SchedGetPriorityMax => sys_sched_get_priority_max(arg0 as i32),
            Sc::SchedGetPriorityMin => sys_sched_get_priority_min(arg0 as i32),
            Sc::SchedRrGetInterval => sys_sched_rr_get_interval(arg0 as i32, arg1 as *mut u8),
            Sc::SchedSetattr => sys_sched_setattr(arg0 as i32, arg1 as *mut u8, arg2 as u32),
            Sc::SchedGetattr => {
                sys_sched_getattr(arg0 as i32, arg1 as *mut u8, arg2 as u32, arg3 as u32)
            }
            Sc::Getcpu => sys_getcpu(arg0 as *mut u32, arg1 as *mut u32, arg2 as usize),

            // 其他
            Sc::SchedYield => sys_yield(),
            Sc::Getrandom => sys_getrandom(arg0 as *mut u8, arg1 as usize, arg2 as u32),

            // CPU Affinity (E.5 SMP Scheduler - syscalls 203/204)
            Sc::SchedSetaffinity => {
                sys_sched_setaffinity(arg0 as i32, arg1 as usize, arg2 as *const u8)
            }
            Sc::SchedGetaffinity => {
                sys_sched_getaffinity(arg0 as i32, arg1 as usize, arg2 as *mut u8)
            }

            // 套接字 (Socket syscalls - Linux x86_64 ABI)
            Sc::Socket => sys_socket(arg0 as i32, arg1 as i32, arg2 as i32),
            Sc::Connect => sys_connect(arg0 as i32, arg1 as *const SockAddrIn, arg2 as u32),
            Sc::Accept => sys_accept(arg0 as i32, arg1 as *mut SockAddrIn, arg2 as *mut u32),
            Sc::Accept4 => sys_accept4(
                arg0 as i32,
                arg1 as *mut SockAddrIn,
                arg2 as *mut u32,
                arg3 as i32,
            ),
            Sc::Sendto => sys_sendto(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as usize,
                arg3 as i32,
                arg4 as *const SockAddrIn,
                arg5 as u32,
                entry_proc.as_ref(),
            ),
            Sc::Recvfrom => sys_recvfrom(
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as usize,
                arg3 as i32,
                arg4 as *mut SockAddrIn,
                arg5 as *mut u32,
                entry_proc.as_ref(),
            ),
            Sc::Sendmsg => sys_sendmsg(arg0 as i32, arg1 as *const MsgHdr, arg2 as i32),
            Sc::Recvmsg => sys_recvmsg(arg0 as i32, arg1 as *mut MsgHdr, arg2 as i32),
            Sc::Sendmmsg => {
                sys_sendmmsg(arg0 as i32, arg1 as *mut MMsgHdr, arg2 as u32, arg3 as u32)
            }
            Sc::Recvmmsg => sys_recvmmsg(
                arg0 as i32,
                arg1 as *mut MMsgHdr,
                arg2 as u32,
                arg3 as u32,
                arg4 as *mut u8,
            ),
            Sc::Shutdown => sys_shutdown(arg0 as i32, arg1 as i32),
            Sc::Bind => sys_bind(arg0 as i32, arg1 as *const SockAddrIn, arg2 as u32),
            Sc::Listen => sys_listen(arg0 as i32, arg1 as i32),
            Sc::Getsockname => sys_getsockname(
                arg0 as i32,
                arg1 as *mut SockAddrIn,
                arg2 as *mut u32,
                entry_proc.as_ref(),
            ),
            Sc::Getpeername => sys_getpeername(
                arg0 as i32,
                arg1 as *mut SockAddrIn,
                arg2 as *mut u32,
                entry_proc.as_ref(),
            ),
            Sc::Socketpair => {
                sys_socketpair(arg0 as i32, arg1 as i32, arg2 as i32, arg3 as *mut i32)
            }
            Sc::Setsockopt => sys_setsockopt(
                arg0 as i32,
                arg1 as i32,
                arg2 as i32,
                arg3 as *const u8,
                arg4 as u32,
                entry_proc.as_ref(),
            ),
            Sc::Getsockopt => sys_getsockopt(
                arg0 as i32,
                arg1 as i32,
                arg2 as i32,
                arg3 as *mut u8,
                arg4 as *mut u32,
                entry_proc.as_ref(),
            ),

            // Cgroup v2 syscalls (Zero-OS specific, 500-504, 513, 516)
            Sc::CgroupCreate => sys_cgroup_create(arg0 as u64, arg1 as u32),
            Sc::CgroupDestroy => sys_cgroup_destroy(arg0 as u64),
            Sc::CgroupAttach => sys_cgroup_attach(arg0 as u64, entry_proc.as_ref()),
            Sc::CgroupSetLimit => {
                sys_cgroup_set_limit(arg0 as u64, arg1 as u32, arg2, entry_proc.as_ref())
            }
            // 504 is the FROZEN v1 stats ABI (2-arg, writes the 104-byte v1 prefix, returns 0).
            Sc::CgroupGetStats => sys_cgroup_get_stats(
                arg0 as u64,
                arg1 as *mut CgroupStatsBuf,
                entry_proc.as_ref(),
            ),
            Sc::CgroupDelegate => sys_cgroup_delegate(arg0 as u64, arg1 as u64),
            // J.2: v2 stats with statx-style size negotiation (writes min(buf_len, sizeof)).
            Sc::CgroupGetStats2 => sys_cgroup_get_stats2(
                arg0 as u64,
                arg1 as *mut CgroupStatsBuf,
                arg2 as usize,
                entry_proc.as_ref(),
            ),

            // Zero-OS-private (517) raw in-memory-image spawn — the pre-M0-4
            // execve(image, image_len, argv, envp) behavior, relocated off 59 so that
            // execve(59) can be real path-based. arg0 is ALWAYS an image pointer here.
            Sc::SpawnImage => sys_spawn_image(
                arg0 as *const u8,
                arg1 as usize,
                arg2 as *const *const u8,
                arg3 as *const *const u8,
            ),

            // D3 NETNS-DATAPLANE-CONFIG: Move network device between namespaces
            Sc::MoveNetDevice => sys_move_net_device(arg0 as u32, arg1 as i32),

            // Compliance syscalls (Zero-OS specific, 505-508)
            Sc::ComplianceStatus => sys_compliance_status(arg0 as *mut ComplianceStatusBuf),
            Sc::FipsEnable => sys_fips_enable(),
            Sc::ComplianceQuery => sys_compliance_query_algo(arg0 as u32),
            Sc::AuditExport => {
                sys_audit_export(arg0 as *mut u8, arg1 as usize, arg2 as u64, arg3 as usize)
            }

            // Live Patching syscalls (Zero-OS specific, 509-512, 514-515)
            Sc::KpatchLoad => sys_kpatch_load(arg0 as usize, arg1 as usize),
            Sc::KpatchEnable => sys_kpatch_enable(arg0 as u64),
            Sc::KpatchDisable => sys_kpatch_disable(arg0 as u64),
            // Wire kpatch_unload to complete the livepatch syscall family
            Sc::KpatchUnload => sys_kpatch_unload(arg0 as u64),
            // Batch enable/disable with topological dependency ordering
            Sc::KpatchEnableAll => sys_kpatch_enable_all(),
            Sc::KpatchDisableAll => sys_kpatch_disable_all(),

            // KCOV (Kernel Code Coverage) syscalls (Zero-OS specific, 520-524)
            // Used for coverage-guided fuzzing infrastructure
            Sc::KcovInit => sys_kcov_init(arg0 as usize),
            Sc::KcovEnable => sys_kcov_enable(),
            Sc::KcovDisable => sys_kcov_disable(),
            Sc::KcovDump => sys_kcov_dump(arg0 as usize, arg1 as usize),
            Sc::KcovReset => sys_kcov_reset(),

            // poll/select: I/O multiplexing (poll/select/pselect6/ppoll).
            // ppoll/pselect6 timeout args are *mut: raw-Linux writes remaining time
            // back (glibc hides this in a local; man ppoll/pselect6 NOTES).
            Sc::Poll => sys_poll(arg0, arg1, arg2, entry_proc.as_ref()),
            Sc::Select => sys_select(
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as *mut u8,
                arg3 as *mut u8,
                arg4 as *mut u8,
                entry_proc.as_ref(),
            ),
            Sc::Pselect6 => sys_pselect6(
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as *mut u8,
                arg3 as *mut u8,
                arg4 as *mut u8,
                arg5,
                entry_proc.as_ref(),
            ),
            Sc::Ppoll => sys_ppoll(arg0, arg1, arg2 as *mut u8, arg3, arg4, entry_proc.as_ref()),
            // epoll* (Linux x86_64 ABI)
            Sc::EpollCreate => sys_epoll_create(arg0 as i32),
            Sc::EpollCreate1 => sys_epoll_create1(arg0 as u32),
            Sc::EpollCtl => sys_epoll_ctl(
                arg0 as i32,
                arg1 as i32,
                arg2 as i32,
                arg3 as *const u8,
                entry_proc.as_ref(),
            ),
            Sc::EpollWait => sys_epoll_wait(
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as i32,
                arg3 as i32,
                entry_proc.as_ref(),
            ),
            Sc::EpollPwait => sys_epoll_pwait(
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as i32,
                arg3 as i32,
                arg4 as *const u64,
                arg5 as usize,
                entry_proc.as_ref(),
            ),
            Sc::EpollPwait2 => sys_epoll_pwait2(
                arg0 as i32,
                arg1 as *mut u8,
                arg2 as i32,
                arg3 as *const u8,
                arg4 as *const u64,
                arg5 as usize,
                entry_proc.as_ref(),
            ),
            // eventfd*, timerfd_*, signalfd* (Linux x86_64 ABI)
            Sc::Eventfd => sys_eventfd(arg0 as u32),
            Sc::Eventfd2 => sys_eventfd2(arg0 as u32, arg1 as u32),
            Sc::TimerfdCreate => sys_timerfd_create(arg0 as i32, arg1 as u32),
            Sc::TimerfdSettime => {
                sys_timerfd_settime(arg0 as i32, arg1 as u32, arg2 as *const u8, arg3 as *mut u8)
            }
            Sc::TimerfdGettime => sys_timerfd_gettime(arg0 as i32, arg1 as *mut u8),
            Sc::Signalfd => sys_signalfd(arg0 as i32, arg1 as *const u8, arg2 as usize),
            Sc::Signalfd4 => {
                sys_signalfd4(arg0 as i32, arg1 as *const u8, arg2 as usize, arg3 as u32)
            }
            // pidfd_open, pidfd_send_signal, pidfd_getfd, execveat
            Sc::PidfdOpen => sys_pidfd_open(arg0 as i32, arg1 as u32),
            Sc::PidfdSendSignal => {
                sys_pidfd_send_signal(arg0 as i32, arg1 as i32, arg2 as *const u8, arg3 as u32)
            }
            Sc::PidfdGetfd => sys_pidfd_getfd(arg0 as i32, arg1 as i32, arg2 as u32),
            Sc::Execveat => sys_execveat(
                arg0 as i32,
                arg1 as *const u8,
                arg2 as *const *const u8,
                arg3 as *const *const u8,
                arg4 as i32,
            ),
            // memfd_create, membarrier, rseq, clone3 (Linux x86_64 ABI)
            Sc::MemfdCreate => sys_memfd_create(arg0 as *const u8, arg1 as u32),
            Sc::Membarrier => sys_membarrier(arg0 as i32, arg1 as u32, arg2 as i32),
            Sc::Rseq => sys_rseq(arg0, arg1 as u32, arg2 as i32, arg3 as u32),
            Sc::Clone3 => sys_clone3(arg0 as *const u8, arg1 as usize, entry_proc.as_ref()),

            // Memory management
            Sc::Mremap => sys_mremap(
                arg0 as u64,
                arg1 as usize,
                arg2 as usize,
                arg3 as i32,
                arg4 as u64,
            ),
            Sc::Madvise => sys_madvise(arg0 as usize, arg1 as usize, arg2 as i32),
            Sc::Msync => sys_msync(arg0 as usize, arg1 as usize, arg2 as i32),
            Sc::Mlock => sys_mlock(arg0 as usize, arg1 as usize),
            Sc::Mlock2 => sys_mlock2(arg0 as usize, arg1 as usize, arg2 as i32),
            Sc::Mincore => sys_mincore(arg0 as usize, arg1 as usize, arg2 as *mut u8),
            Sc::Munlock => sys_munlock(arg0 as usize, arg1 as usize),
            Sc::Mlockall => sys_mlockall(arg0 as i32),
            Sc::Munlockall => sys_munlockall(),

            // File ownership (dispatch-or-stub per plan)
            Sc::Chown => sys_chown(arg0 as *const u8, arg1 as u32, arg2 as u32),
            Sc::Fchown => sys_fchown(arg0 as i32, arg1 as u32, arg2 as u32),
            Sc::Lchown => sys_lchown(arg0 as *const u8, arg1 as u32, arg2 as u32),

            // Process wait
            Sc::Waitid => sys_waitid(
                arg0 as i32,
                arg1 as i32,
                arg2 as *mut u8,
                arg3 as i32,
                arg4 as *mut u8,
            ),
        },
        None => Err(SyscallError::ENOSYS),
    };

    finish_syscall(
        syscall_num,
        &args,
        audit_pid,
        entry_audit_ids,
        lsm_ctx.as_ref(),
        result,
        true,
        entry_proc,
        fast_clean_tail,
        entry_event_seq,
    )
}

/// The syscall return path shared by every dispatched call: audit, the LSM
/// exit hook, the return safe point, signal delivery and rescheduling.
/// `dispatched` is false for a call skipped for a handed-over exec: its enter
/// hook did not run, and the exec audits itself (as `execve`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn finish_syscall(
    syscall_num: u64,
    args: &[u64; 6],
    audit_pid: ProcessId,
    audit_ids: Option<(u32, u32, u64)>,
    lsm_ctx: Option<&lsm::SyscallCtx>,
    result: SyscallResult,
    dispatched: bool,
    entry_proc: Option<ProcessArc>,
    fast_clean_tail: bool,
    entry_event_seq: u64,
) -> i64 {
    if dispatched {
        audit_syscall_exit(syscall_num, args, audit_pid, audit_ids, lsm_ctx, &result);
    }
    let voluntary_yield = dispatched && syscall_num == 24 && result.is_ok();
    let restart_nr = if dispatched && matches!(result, Err(SyscallError::ERESTARTNOINTR)) {
        Some((syscall_num, true))
    } else if dispatched
        && matches!(result, Err(SyscallError::EINTR))
        && should_restart_syscall(syscall_num, args)
    {
        Some((syscall_num, false))
    } else {
        None
    };
    if dispatched && crate::process::active_ptrace_count() > 0 {
        // Backfill `ptrace_orig_rax` if a tracer attached via `PTRACE_SEIZE`
        // after syscall entry so `PTRACE_INTERRUPT` can transparently restart
        // an in-progress interruptible syscall (#469).
        if let Some(ref arc) = entry_proc {
            let mut proc = arc.lock();
            if proc.tracer_pid.is_some() && !proc.ptrace_syscall_orig_valid {
                proc.ptrace_orig_rax = syscall_num;
                proc.ptrace_syscall_orig_valid = true;
            }
        } else if let Some(pid) = current_pid() {
            if let Some(arc) = get_process(pid) {
                let mut proc = arc.lock();
                if proc.tracer_pid.is_some() && !proc.ptrace_syscall_orig_valid {
                    proc.ptrace_orig_rax = syscall_num;
                    proc.ptrace_syscall_orig_valid = true;
                }
            }
        }
    }
    finish_syscall_tail(
        result,
        voluntary_yield,
        restart_nr,
        entry_proc,
        fast_clean_tail && dispatched && !voluntary_yield,
        entry_event_seq,
    )
}

/// Exercise the actual fork and job-control paths from hosted procfs tests
/// without constructing a CPU syscall frame.
#[cfg(feature = "host_harness")]
pub mod hosted_job_control {
    use crate::process::ProcessArc;

    pub fn inherit(child: &ProcessArc, parent: &ProcessArc) {
        let parent = parent.lock().thread_group.clone();
        let child = child.lock().thread_group.clone();
        child.inherit_job_control(&parent);
    }

    pub fn setsid() -> super::SyscallResult {
        super::sys_setsid()
    }

    pub fn setpgid(pid: i32, pgid: i32) -> super::SyscallResult {
        super::sys_setpgid(pid, pgid)
    }
}

/// Hosted integration-test entrypoint invoking the production `audit_syscall_exit`
/// dispatch boundary from an isolated integration binary that owns `AUDIT_RING`.
#[cfg(feature = "host_harness")]
pub fn host_test_audit_syscall_exit(
    syscall_num: u64,
    args: &[u64; 6],
    audit_pid: ProcessId,
    audit_ids: Option<(u32, u32, u64)>,
    result: &SyscallResult,
) {
    audit_syscall_exit(syscall_num, args, audit_pid, audit_ids, None, result);
}

/// Audit record and LSM exit hook for a dispatched call.
#[inline]
fn audit_syscall_exit(
    syscall_num: u64,
    args: &[u64; 6],
    audit_pid: ProcessId,
    audit_ids: Option<(u32, u32, u64)>,
    lsm_ctx: Option<&lsm::SyscallCtx>,
    result: &SyscallResult,
) {
    // Emit audit event via the in-place per-CPU fast path (single Acquire check
    // on AUDIT_ACTIVE, single CPU-ID lookup, zero intermediate stack copy,
    // and lazy `get_ticks()` only when an audit event is actually emitted).
    let (outcome, errno) = match result {
        Ok(_) => (AuditOutcome::Success, 0),
        Err(e @ (SyscallError::EPERM | SyscallError::EACCES)) => {
            (AuditOutcome::Denied, e.as_i64() as i32)
        }
        Err(e) => (AuditOutcome::Error, e.as_i64() as i32),
    };
    if audit::should_audit_syscall(syscall_num, args[0], args[2], errno) {
        let zero_arg = matches!(
            syscall_num,
            24 | 39 | 102 | 104 | 107 | 108 | 110 | 111 | 112 | 186
        );
        let clean_args = mask_audited_syscall_args(syscall_num, *args);
        let (audit_uid, audit_gid, audit_user_ns_id) = audit_ids.unwrap_or_else(|| {
            crate::process::audit_ids_for_pid(audit_pid).unwrap_or((
                AuditSubject::UNKNOWN_ID,
                AuditSubject::UNKNOWN_ID,
                AuditSubject::ROOT_USER_NS_ID,
            ))
        });
        let _ = audit::emit_syscall_fast_in_user_ns(
            syscall_num,
            &clean_args,
            zero_arg,
            outcome,
            errno,
            audit_pid as u32,
            audit_uid,
            audit_gid,
            audit_user_ns_id,
            crate::time::get_ticks(),
        );
    }

    // LSM hook: notify security policy of syscall exit
    if let Some(ctx) = lsm_ctx {
        let ret = match result {
            Ok(val) => *val as isize,
            Err(e) => e.as_i64() as isize,
        };
        let _ = lsm::hook_syscall_exit(ctx, ret);
    }
}

/// Return safe point, signal delivery and rescheduling for every syscall.
fn finish_syscall_tail(
    result: SyscallResult,
    voluntary_yield: bool,
    restart_nr: Option<(u64, bool)>,
    entry_proc: Option<ProcessArc>,
    fast_clean_tail: bool,
    entry_event_seq: u64,
) -> i64 {
    // Compute the syscall's return value (→ RAX). Captured here because signal
    // delivery saves it into the sigframe (so `rt_sigreturn` restores the
    // interrupted context's RAX — the EINTR / partial-op short-count contract: the
    // FINAL `result` is used verbatim, never recomputed).
    let ret_val: i64 = match &result {
        Ok(val) => *val as i64,
        Err(err) => err.as_i64(),
    };
    finish_syscall_tail_raw(
        ret_val,
        voluntary_yield,
        restart_nr,
        entry_proc,
        fast_clean_tail,
        entry_event_seq,
    )
}

/// Core return safe point operating directly on the raw `i64` return value so
/// tracer-skipped syscalls (`orig_rax = -1`), seccomp-errno, and LSM-denial
/// returns share the exact same exit-stop, signal-delivery, reschedule, and
/// rseq tail as normally dispatched syscalls.
fn finish_syscall_tail_raw(
    mut ret_val: i64,
    mut voluntary_yield: bool,
    mut restart_nr: Option<(u64, bool)>,
    mut entry_proc: Option<ProcessArc>,
    fast_clean_tail: bool,
    entry_event_seq: u64,
) -> i64 {
    if fast_clean_tail
        && ret_val != SyscallError::ERESTARTNOINTR.as_i64()
        && crate::process::syscall_slow_event_seq() == entry_event_seq
    {
        drop(entry_proc);
        if !crate::scheduler_hook::syscall_return_is_idle_gs_fast() {
            crate::scheduler_hook::reschedule_if_needed_syscall_return();
        }
        increment_counter(TraceCounter::SyscallExit, 1);
        return ret_val;
    }

    // Honor cross-CPU exit requests at syscall return.
    //
    // exit_group() may request sibling threads to exit while they are running on
    // other CPUs. Those threads cannot be terminated remotely (UAF risk), so they
    // check the pending-kill flag here — the earliest safe point where the thread
    // is guaranteed to not be in the middle of a kernel operation.
    //
    // exec step 2: the same gate runs an exec handed to this leader while
    // it was in this call (its wait returned EINTR for it). The exec's result
    // replaces the call's.
    //
    // Issue #109 §4.1: Consolidate syscall_return_safe_point + maybe_deliver_signal
    // + poll_restore_sigmask_tail into ONE PCB lock, reusing `entry_proc` from
    // syscall entry so normal syscalls never re-acquire `PROCESS_TABLE`.
    let mut rseq_pid: Option<ProcessId> = None;
    let orig_unconditional_restart = matches!(restart_nr, Some((_, true)));
    if let Some(pid) = current_pid() {
        // Wave 4 (Linux syscall-exit order): run tracee-side ptrace syscall-exit
        // stops (`PTRACE_EVENT_EXEC`, `ATTACH`/`INTERRUPT`, `PTRACE_SYSCALL` exit)
        // BEFORE pending signal delivery so the debugger inspects/edits the
        // interrupted syscall registers and `ret_val` before any signal handler
        // frame saves them and redirects RIP/RSP.
        if crate::process::active_ptrace_count() > 0 {
            let is_traced = if let Some(ref arc) = entry_proc {
                arc.lock().tracer_pid.is_some()
            } else {
                get_process(pid).is_some_and(|arc| arc.lock().tracer_pid.is_some())
            };
            if is_traced {
                drop(entry_proc.take());
                if let Some(exit_code) =
                    ptrace::maybe_ptrace_syscall_exit_stop(pid, &mut ret_val, &mut restart_nr)
                {
                    increment_counter(TraceCounter::SyscallExit, 1);
                    crate::process::terminate_pending_exit_and_halt(pid, exit_code);
                }
            }
        }
        let mut installed_handler_frame = false;
        let mut has_interrupt_restart = false;
        if let Some(proc_arc) = entry_proc.or_else(|| get_process(pid)) {
            let (phase1, has_rseq) = {
                let mut proc = proc_arc.lock();
                let has_rseq = proc.rseq_addr != 0;
                has_interrupt_restart = proc.ptrace_interrupt_restart;
                if !has_interrupt_restart {
                    proc.ptrace_syscall_orig_valid = false;
                    if proc.ptrace_restart_deadline.take().is_some() {
                        crate::process::dec_active_ptrace_restart_deadlines();
                    }
                }
                let frame_bound = proc.saved_frame_ptr != 0 && proc.saved_frame_owner == pid as u64;
                let step = match crate::process::syscall_safe_point_locked(&mut proc, frame_bound) {
                    crate::process::SyscallSafePoint::Exit(exit_code) => {
                        SignalTailStep::Exit(exit_code)
                    }
                    crate::process::SyscallSafePoint::ExecHandoff => SignalTailStep::ExecHandoff,
                    crate::process::SyscallSafePoint::Continue => {
                        maybe_deliver_pending_signal(pid, &proc_arc, proc)
                    }
                };
                (step, has_rseq)
            };
            if has_rseq {
                rseq_pid = Some(pid);
            }
            match phase1 {
                SignalTailStep::Done => {
                    drop(proc_arc);
                }
                SignalTailStep::Exit(exit_code) => {
                    drop(proc_arc);
                    let _ = crate::coredump::maybe_write_coredump(pid, exit_code);
                    // Use centralized terminate_self_and_halt().
                    terminate_self_and_halt(pid, exit_code);
                }
                SignalTailStep::ExecHandoff => {
                    drop(proc_arc);
                    rseq_pid = None;
                    voluntary_yield = false;
                    let handoff_result = run_exec_handoff();
                    ret_val = match &handoff_result {
                        Ok(val) => *val as i64,
                        Err(err) => err.as_i64(),
                    };
                    if crate::process::active_ptrace_count() > 0 {
                        let mut no_restart: Option<(u64, bool)> = None;
                        if let Some(exit_code) = ptrace::maybe_ptrace_syscall_exit_stop(
                            pid,
                            &mut ret_val,
                            &mut no_restart,
                        ) {
                            increment_counter(TraceCounter::SyscallExit, 1);
                            crate::process::terminate_pending_exit_and_halt(pid, exit_code);
                        }
                    }
                    if let Some(handoff_arc) = get_process(pid) {
                        let step = {
                            let handoff_proc = handoff_arc.lock();
                            maybe_deliver_pending_signal(pid, &handoff_arc, handoff_proc)
                        };
                        let mut no_restart = None;
                        installed_handler_frame = finish_signal_tail_step(
                            pid,
                            &mut ret_val,
                            &mut no_restart,
                            handoff_arc,
                            step,
                        );
                    }
                }
                other => {
                    let mut effective_restart = restart_nr.filter(|&(_, uncond)| {
                        if uncond {
                            ret_val == SyscallError::ERESTARTNOINTR.as_i64()
                        } else {
                            ret_val == SyscallError::EINTR.as_i64()
                        }
                    });
                    installed_handler_frame = finish_signal_tail_step(
                        pid,
                        &mut ret_val,
                        &mut effective_restart,
                        proc_arc,
                        other,
                    );
                    if effective_restart.is_none() {
                        restart_nr = None;
                    }
                }
            }
        }
        // Kernel-internal ERESTARTNOINTR must never leak to Ring 3 even when no
        // signal handler frame was installed (e.g. signal consumed by a sibling
        // or disposition changed to SIG_IGN before syscall return): rewind RIP
        // by 2 bytes and reload the syscall number so userspace retries cleanly.
        // If a tracer canceled restart by editing RIP without replacing RAX,
        // convert the internal `-513` to `-EINTR` without rewinding the new RIP.
        let mut committed_unconditional_restart = false;
        if orig_unconditional_restart
            && !installed_handler_frame
            && ret_val == SyscallError::ERESTARTNOINTR.as_i64()
        {
            if let Some((nr, true)) = restart_nr {
                commit_unconditional_syscall_restart(pid, nr, &mut ret_val);
                committed_unconditional_restart = true;
            } else {
                ret_val = SyscallError::EINTR.as_i64();
            }
        }
        // If `PTRACE_INTERRUPT` unwound an interruptible wait under `PTRACE_SYSCALL`
        // and no new signal handler frame was installed on this syscall return
        // (nor did the tracer alter `RAX`/`RIP`), rewind `RIP` by 2 bytes (`syscall`)
        // and restore `orig_rax` so the interrupted syscall transparently restarts
        // on return to Ring 3 — even when invoked from inside an existing handler
        // or after the last tracer detached during the syscall-exit stop.
        if has_interrupt_restart {
            ptrace::maybe_commit_ptrace_interrupt_restart(
                pid,
                &mut ret_val,
                installed_handler_frame || committed_unconditional_restart,
            );
        }
    } else {
        drop(entry_proc);
    }

    // 在返回用户态前检查是否需要调度
    // 这是定时器中断设置的 NEED_RESCHED 标志的主要消费点。
    // For `sched_yield()` (syscall 24), perform ONE combined deferred-work drain
    // + voluntary local yield here so U10-3 deferred work always runs BEFORE
    // switching away (even if the task is stopped before returning) without
    // duplicating the drain or reschedule across `sys_yield()` and this tail.
    if voluntary_yield {
        crate::scheduler_hook::drain_and_yield_reschedule();
    } else {
        crate::scheduler_hook::reschedule_if_needed_syscall_return();
    }

    // Refresh rseq CPU-ID / critical section if the thread migrated CPUs
    // during reschedule (cold path: skipped completely when rseq is unregistered).
    if let Some(pid) = rseq_pid {
        rseq_on_syscall_return(pid);
    }

    // Count successful syscall exit (after all processing complete)
    increment_counter(TraceCounter::SyscallExit, 1);

    ret_val
}

// ============================================================================
// seccomp pledge <-> dispatch DIVERGENCE-PREVENTION
//
// Dispatch, pledge BPF lists, pledge semantic evaluation, and strict-mode
// filtering all flow from the single table `seccomp::syscall_table::SYSCALL_TABLE`.
// ============================================================================

/// Upper bound on intentionally undispatched pledge-promised syscalls.
/// Every future slice wiring an exemption MUST lower this ceiling.
const MAX_EXEMPT: usize = 0;
const _: () = assert!(seccomp::syscall_table::PLEDGE_EXEMPTION_COUNT == MAX_EXEMPT);

/// The divergence-prevention parity self-test. Asserts the single
/// syscall table's pledge allowlist is partitioned into dispatched XOR
/// intentionally-exempt, fences the FastAllowSet boundary, and confirms every
/// `PrivateNeverPledged` entry is excluded from the pledge union.
pub fn run_pledge_dispatch_parity_self_test() {
    use seccomp::syscall_table::{DispatchStatus, SYSCALL_TABLE};

    let exemption_count = SYSCALL_TABLE
        .iter()
        .filter(|spec| spec.is_pledge_exemption())
        .count();
    assert!(
        exemption_count == MAX_EXEMPT,
        "M0-6: exemption set exceeded MAX_EXEMPT (a slice must LOWER it)"
    );

    let union = seccomp::pledge_full_syscall_union();
    for &nr in &union {
        assert!(
            nr < 512,
            "M0-6: pledge union member {} >= 512 (FastAllowSet boundary)",
            nr
        );
        let spec = seccomp::syscall_table::lookup(nr).unwrap_or_else(|| {
            panic!(
                "N2.0b: pledge union member {} missing from SYSCALL_TABLE",
                nr
            )
        });
        let disp = spec.is_dispatched_promised();
        let ex = spec.is_pledge_exemption();
        assert!(
            disp ^ ex,
            "M0-6 allowed-but-ENOSYS: pledge syscall {} must be dispatched XOR exempt (disp={}, exempt={})",
            nr,
            disp,
            ex
        );
    }

    for spec in SYSCALL_TABLE {
        if spec.is_dispatched_promised() {
            assert!(
                union.contains(&spec.nr),
                "N2.0b: dispatched promised syscall {} ({}) missing from pledge union",
                spec.nr,
                spec.name
            );
            assert!(
                seccomp::syscall_table::DispatchedSyscall::from_nr(spec.nr).is_some(),
                "N2.0b: dispatched promised syscall {} ({}) missing from DispatchedSyscall",
                spec.nr,
                spec.name
            );
        }
        if spec.is_pledge_exemption() {
            assert!(
                union.contains(&spec.nr),
                "N2.0b: exemption {} ({}) missing from pledge union",
                spec.nr,
                spec.name
            );
            assert!(
                !spec.exemption_reason.is_empty(),
                "N2.0b: exemption {} ({}) must document its rationale",
                spec.nr,
                spec.name
            );
        }
        // Fence EVERY private/native arm out of the pledge union.
        if spec.is_private_never_pledged() {
            assert!(
                !union.contains(&spec.nr),
                "R172-P6-F3 fail-open seccomp escape: private/native syscall {} ({}) must NEVER be pledge-able",
                spec.nr,
                spec.name
            );
            assert!(
                matches!(spec.dispatch, DispatchStatus::Dispatched),
                "R172-P6-F3: private syscall {} ({}) must remain dispatched",
                spec.nr,
                spec.name
            );
        }
    }
}

/// machine-check BPF<->semantic agreement + promise non-vacuity.
/// Every BPF-whitelisted syscall must also pass the authoritative semantic gate,
/// and every list-bearing promise must contribute >=1 syscall (catches a vacuous
/// promise like the empty UNIX/INET/DNS/PTRACE bits — tracked for a later slice).
pub fn run_pledge_semantic_parity_self_test() {
    use seccomp::types::PledgePromises;
    let all = PledgePromises::all();
    for nr in seccomp::pledge_syscall_list(all) {
        assert!(
            seccomp::types::promise_allows_syscall_probe(all, nr),
            "M0-6 R150-3 drift: BPF whitelists syscall {} but the semantic gate denies it",
            nr
        );
    }
    const LIST_BEARING: &[PledgePromises] = &[
        PledgePromises::STDIO,
        PledgePromises::RPATH,
        PledgePromises::WPATH,
        PledgePromises::CPATH,
        PledgePromises::TMPPATH,
        PledgePromises::PROC,
        PledgePromises::EXEC,
        PledgePromises::THREAD,
        PledgePromises::TIME,
        PledgePromises::SENDSIG,
        PledgePromises::FATTR,
        PledgePromises::RLIMIT,
        PledgePromises::VM,
    ];
    let base = seccomp::pledge_syscall_list(PledgePromises::empty()).len();
    for &bit in LIST_BEARING {
        assert!(
            seccomp::pledge_syscall_list(bit).len() > base,
            "M0-6: list-bearing promise contributes no syscalls (vacuous)"
        );
    }
}

#[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
mod syscall_abi_tests {
    use super::*;
    use crate::pid_namespace::{PidNamespaceMembership, ROOT_PID_NAMESPACE};
    use crate::process::{self, Process, ProcessNameSnapshot};

    struct Task(ProcessId, ProcessArc);

    impl Task {
        fn new(parent: ProcessId) -> Self {
            let [pid] = process::reserve_test_pids::<1>();
            let task = Process::try_new_pcb(
                pid,
                parent,
                ProcessNameSnapshot::from_parts("syscall-abi", ""),
                120,
            )
            .unwrap();
            task.lock()
                .pid_ns_chain
                .try_push(PidNamespaceMembership {
                    ns: ROOT_PID_NAMESPACE.clone(),
                    pid,
                })
                .unwrap();
            process::insert_process_for_test(pid, task.clone());
            Self(pid, task)
        }
    }

    impl Drop for Task {
        fn drop(&mut self) {
            process::remove_process_for_test(self.0, &self.1);
        }
    }

    fn with_caller(test: impl FnOnce(ProcessId, &ProcessArc)) {
        struct RestorePid(Option<ProcessId>);
        impl Drop for RestorePid {
            fn drop(&mut self) {
                process::set_current_pid(self.0);
            }
        }

        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        lsm::register_context_provider(
            crate::lsm_get_pid,
            crate::lsm_get_credentials,
            crate::lsm_get_ticks,
        );
        lsm::register_tgid_provider(crate::lsm_get_tgid);
        lsm::register_subject_provider(crate::lsm_get_subject);
        let caller = Task::new(1);
        caller.1.lock().state = ProcessState::Running;
        let _restore = RestorePid(current_pid());
        process::set_current_pid(Some(caller.0));
        test(caller.0, &caller.1);
    }

    #[test]
    fn wait4_and_prlimit64_decode_signed_pid_t_at_dispatch() {
        with_caller(|pid, caller| {
            let child = Task::new(pid);
            caller.lock().children.try_push(child.0).unwrap();
            let dirty = 0xdead_beef_0000_0000;
            let wait = |raw| syscall_dispatcher_full(61, raw, 0, WNOHANG as u64, 0, 0, 0);
            // A matching live child yields zero. An unrelated PID yields ECHILD.
            for raw in [0xffff_ffff, dirty | 0xffff_ffff, dirty | child.0 as u64] {
                assert_eq!(wait(raw), 0, "wait4({raw:#x})");
            }
            assert_eq!(wait(dirty | pid as u64), SyscallError::ECHILD.as_i64());

            let limit =
                |raw| syscall_dispatcher_full(302, raw, process::RLIMIT_NOFILE as u64, 0, 0, 0, 0);
            for raw in [dirty, dirty | pid as u64] {
                assert_eq!(limit(raw), 0, "prlimit64({raw:#x})");
            }
            for raw in [0xffff_ffff, dirty | 0xffff_ffff, u64::MAX, 0x8000_0000] {
                assert_eq!(limit(raw), SyscallError::ESRCH.as_i64());
            }
        });
    }

    #[test]
    fn no_new_privs_checks_every_reserved_argument_before_mutation() {
        with_caller(|_, caller| {
            let prctl =
                |option, [a, b, c, d]: [u64; 4]| sys_prctl(option, a, b, c, d, Some(caller));
            for (op, arg2) in [(PR_SET_NO_NEW_PRIVS, 1), (PR_GET_NO_NEW_PRIVS, 0)] {
                for i in 0..4 {
                    let mut args = [arg2, 0, 0, 0];
                    args[i] ^= 1;
                    assert_eq!(prctl(op, args), Err(SyscallError::EINVAL));
                }
            }
            assert_eq!(prctl(PR_GET_NO_NEW_PRIVS, [0; 4]), Ok(0));
            assert_eq!(prctl(PR_SET_NO_NEW_PRIVS, [1, 0, 0, 0]), Ok(0));
            assert_eq!(prctl(PR_GET_NO_NEW_PRIVS, [0; 4]), Ok(1));
        });
    }

    #[test]
    fn mmap_rejects_unknown_prot_and_reports_auto_exhaustion() {
        run_mmap_flags_self_test();
        with_caller(|_, caller| {
            let mm = caller.lock().mm.clone();
            // No room even after the automatic placement search wraps (PastTop).
            mm.lock().mmap_base = USER_SPACE_TOP;
            mm.lock().next_mmap_addr = USER_SPACE_TOP;
            let map = |prot| {
                sys_mmap(
                    0,
                    PAGE_SIZE,
                    prot,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                    Some(caller),
                )
            };
            assert_eq!(map(PROT_READ | 8), Err(SyscallError::EINVAL));
            assert_eq!(map(-1), Err(SyscallError::EINVAL));
            assert_eq!(map(PROT_NONE), Err(SyscallError::ENOMEM));
            assert!(mm.lock().mmap_regions.is_empty());

            // Also verify Occupied fallback on MmapArm::Auto returns ENOMEM.
            let last_page = USER_SPACE_TOP - 2 * PAGE_SIZE;
            mm.lock().mmap_base = last_page;
            mm.lock().next_mmap_addr = last_page;
            mm.lock()
                .mmap_regions
                .try_insert(last_page, MmapEntry::prot_none(PAGE_SIZE))
                .unwrap();
            assert_eq!(map(PROT_NONE), Err(SyscallError::ENOMEM));
        });
    }

    #[test]
    fn mprotect_rejection_preserves_both_boundary_vmas() {
        with_caller(|_, caller| {
            let mm = caller.lock().mm.clone();
            let base = 0x1000_0000;
            let edge = MmapEntry::prot_none(2 * PAGE_SIZE);
            let middle = base + 2 * PAGE_SIZE;
            let last = middle + PAGE_SIZE;
            let snapshot = || {
                mm.lock()
                    .mmap_regions
                    .iter()
                    .map(|(&b, &v)| (b, v))
                    .collect::<Vec<_>>()
            };
            for at in [base, last] {
                mm.lock().mmap_regions.try_insert(at, edge).unwrap();
            }
            let protect = || sys_mprotect(base + PAGE_SIZE, 3 * PAGE_SIZE, PROT_READ);
            let before = snapshot();
            assert_eq!(protect(), Err(SyscallError::ENOMEM));
            assert_eq!(snapshot(), before);

            let pending = MmapEntry::from_len_flags(PAGE_SIZE, MMAP_REGION_FLAG_PENDING_MAP);
            mm.lock().mmap_regions.try_insert(middle, pending).unwrap();
            let before = snapshot();
            assert_eq!(protect(), Err(SyscallError::EBUSY));
            assert_eq!(snapshot(), before);

            // Committed brk heap mprotect (no VMA in mmap_regions) still succeeds.
            let brk_base = 0x2000_0000;
            {
                let mut m = mm.lock();
                m.brk_start = brk_base;
                m.brk = brk_base + 2 * PAGE_SIZE;
            }
            assert_eq!(sys_mprotect(brk_base, PAGE_SIZE, PROT_READ), Ok(0));
            assert_eq!(snapshot(), before);
        });
    }

    #[test]
    fn private_futex_wake_and_requeue_key_on_unmapped_va_and_wait_requeue_pi_checks_uaddr2() {
        with_caller(|_, _| {
            const PRIVATE: i32 = 128;
            let wake = |addr| sys_futex(addr, 1 | PRIVATE, 1, 0, 0, 0);
            let addr = USER_SPACE_TOP - 4;
            let addr2 = USER_SPACE_TOP - 8;
            assert_eq!(wake(addr), Ok(0));
            assert_eq!(sys_futex(addr, 10 | PRIVATE, 1, 0, 0, 1), Ok(0));
            assert_eq!(sys_futex_wake(addr, 1, 1, 2 | 128), Ok(0));
            // Private non-comparing FUTEX_REQUEUE also avoids reading *uaddr / *uaddr2.
            assert_eq!(sys_futex(addr, 3 | PRIVATE, 1, 1, addr2, 0), Ok(0));
            assert_eq!(wake(0), Err(SyscallError::EFAULT));
            assert_eq!(wake(addr + 1), Err(SyscallError::EINVAL));
            assert_eq!(wake(USER_SPACE_TOP), Err(SyscallError::EFAULT));

            // FUTEX_WAIT_REQUEUE_PI (11) requires distinct words (EINVAL) and validates uaddr2.
            let word1 = 0u32;
            let word2 = 0u32;
            let uaddr1 = (&word1 as *const u32) as usize;
            let uaddr2 = (&word2 as *const u32) as usize;
            assert_eq!(
                sys_futex(uaddr1, 11 | PRIVATE, 0, 0, uaddr1, 0),
                Err(SyscallError::EINVAL)
            );
            assert_eq!(
                sys_futex(uaddr1, 11 | PRIVATE, 0, 0, 0, 0),
                Err(SyscallError::EFAULT)
            );
            assert_eq!(
                sys_futex(uaddr1, 11 | PRIVATE, 0, 0, uaddr2 + 1, 0),
                Err(SyscallError::EINVAL)
            );
            assert_eq!(
                sys_futex(uaddr1, 11 | PRIVATE, 0, 0, USER_SPACE_TOP, 0),
                Err(SyscallError::EFAULT)
            );
        });
    }
}

/// bind `seccomp::syscall_table::SYSCALL_TABLE` to the real
/// exhaustive `DispatchedSyscall` match in `syscall_dispatcher`, fixed-errno
/// stub probes, and the LSM hook census fences.
#[cfg(test)]
mod dispatch_parity_tests {
    use super::*;
    use alloc::string::String;
    use alloc::vec::Vec;
    use seccomp::syscall_table::{DispatchStatus, DispatchedSyscall, SYSCALL_TABLE};

    #[cfg(not(feature = "kcov"))]
    #[test]
    fn fstatat_empty_path_leaf_defers_cwd_to_full_dispatch() {
        const AT_EMPTY_PATH: i32 = 0x1000;
        assert!(!tier1_fstatat_empty_path_eligible(AT_FDCWD, AT_EMPTY_PATH));
        for fd in [0, 7, -1] {
            assert!(tier1_fstatat_empty_path_eligible(fd, AT_EMPTY_PATH));
            for flags in [0, AT_EMPTY_PATH | 0x100, AT_EMPTY_PATH | 0x800] {
                assert!(!tier1_fstatat_empty_path_eligible(fd, flags));
            }
        }
    }

    #[test]
    fn syscall_fallback_uses_only_the_running_cpu_for_caller_lookup() {
        let here = current_cpu_id();
        let previous = (here + 1) % cpu_local::MAX_CPUS;
        // The prior CPU may be idle or already executing another task.
        for old_owner in [None, Some(73)] {
            let lookup = |cpu| if cpu == previous { old_owner } else { Some(42) };
            assert_eq!(resolve_syscall_caller(lookup), Some((here, 42)));
        }
        // No current task must never be replaced with the previous owner.
        assert_eq!(
            resolve_syscall_caller(|cpu| (cpu == previous).then_some(73)),
            None
        );
    }

    /// `(number, handler)` for every `Sc::<Variant> => handler(...)` arm of the
    /// exhaustive `syscall_dispatcher` match, parsed from `mod.rs` and resolved
    /// through `DispatchedSyscall::from_variant_name`. Any unexpected arm form
    /// (wildcard, or-pattern, guard, block) fails the parse.
    fn dispatcher_arms() -> Vec<(u64, String)> {
        let source = include_str!("mod.rs");
        let start_marker = "        Some(sc) => match sc {";
        let end_marker = "        None => Err(SyscallError::ENOSYS),";
        let start = source
            .find(start_marker)
            .expect("syscall_dispatcher exhaustive match not found");
        let body = &source[start + start_marker.len()..];
        let end = body
            .find(end_marker)
            .expect("syscall_dispatcher None arm not found");
        let mut arms = Vec::new();
        let mut lines = body[..end].lines().peekable();
        while let Some(raw_line) = lines.next() {
            let line = raw_line.trim();
            if line.starts_with("//") || !line.contains("=>") {
                continue;
            }
            let (pattern, rest) = line
                .split_once(" => ")
                .unwrap_or_else(|| panic!("unparsable dispatcher arm: {line}"));
            let variant_name = pattern
                .strip_prefix("Sc::")
                .unwrap_or_else(|| panic!("dispatcher arm must be one Sc::<Variant>: {line}"));
            let variant = DispatchedSyscall::from_variant_name(variant_name)
                .unwrap_or_else(|| panic!("unknown DispatchedSyscall variant: {variant_name}"));
            // rustfmt wraps single-call arms >100 cols as `Sc::Foo => {\n sys_foo(...)\n }`.
            let call_expr = if rest == "{" {
                let inner = lines
                    .next()
                    .unwrap_or_else(|| panic!("unclosed block arm: {line}"))
                    .trim();
                let close = lines
                    .next()
                    .unwrap_or_else(|| panic!("missing closing brace for single-call arm: {line}"))
                    .trim();
                assert!(
                    close == "}" || close == "},",
                    "dispatcher arm block must contain only one sys_ call: {line} -> {inner} / {close}"
                );
                inner
            } else {
                rest
            };
            let handler = call_expr
                .split(|c: char| c == '(' || c.is_whitespace())
                .next()
                .unwrap_or_default();
            assert!(
                handler.starts_with("sys_"),
                "dispatcher arm must call a sys_ handler: {line}"
            );
            arms.push((variant.as_u64(), String::from(handler)));
        }
        arms
    }

    /// Whether the body of `fn handler` in the syscall modules calls
    /// `lsm::hook(` on a line that is not a `//` comment. A top-level item's
    /// body ends at the first line that is just its closing brace. A text
    /// match: a call in dead code still counts (review's job, as in the
    /// census).
    fn handler_calls(handler: &str, hook: &str) -> bool {
        const SOURCES: &[&str] = &[
            include_str!("mod.rs"),
            include_str!("proc.rs"),
            include_str!("exec.rs"),
            include_str!("signal.rs"),
            include_str!("ns.rs"),
            include_str!("fs.rs"),
            include_str!("poll.rs"),
            include_str!("memory.rs"),
            include_str!("socket.rs"),
            include_str!("sandbox.rs"),
            include_str!("futex.rs"),
            include_str!("time.rs"),
            include_str!("cgroups.rs"),
            include_str!("sys.rs"),
            include_str!("event_fd.rs"),
            include_str!("epoll.rs"),
            include_str!("modern.rs"),
            include_str!("unix_sock.rs"),
            include_str!("ptrace.rs"),
            include_str!("compat_keyring_numa.rs"),
            include_str!("aio_legacy_compat.rs"),
        ];
        let sig_priv = alloc::format!("\nfn {}(", handler);
        let sig_pub_super = alloc::format!("\npub(super) fn {}(", handler);
        let mut found_body = None;
        for source in SOURCES {
            if let Some(start) = source.find(&sig_pub_super) {
                found_body = Some(&source[start + sig_pub_super.len()..]);
                break;
            }
            if let Some(start) = source.find(&sig_priv) {
                found_body = Some(&source[start + sig_priv.len()..]);
                break;
            }
        }
        let Some(body) = found_body else {
            panic!("handler {} not found as a top-level fn", handler);
        };
        let end = body.find("\n}").expect("handler body not closed");
        let call = alloc::format!("lsm::{}(", hook);
        body[..end]
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .any(|line| line.contains(&call))
    }

    /// Call a known fixed-errno stub handler with inert arguments and return
    /// `(result, pinned errno)`. None of these touches process state or user
    /// memory. The errno is pinned: a stub that gains a real body returns
    /// something else for these inputs (EBADF for fd -1, EFAULT for pointer 1),
    /// which fails the checks below.
    fn probe_fixed_errno_stub(handler: &str) -> Option<(SyscallResult, SyscallError)> {
        let _ = handler;
        None
    }

    #[test]
    fn pledge_partition_matches_dispatch_table() {
        let arms = dispatcher_arms();
        assert!(
            arms.len() > 100,
            "dispatcher parse found only {} arms",
            arms.len()
        );
        let handler_of = |nr: u64| {
            arms.iter()
                .find(|(number, _)| *number == nr)
                .map(|(_, handler)| handler.as_str())
        };
        for (index, (nr, _)) in arms.iter().enumerate() {
            assert!(
                !arms[..index].iter().any(|(other, _)| other == nr),
                "duplicate dispatcher arm {}",
                nr
            );
        }

        // Every SYSCALL_TABLE row must match its real dispatcher arm and
        // stub behavior.
        for spec in SYSCALL_TABLE {
            match (spec.dispatch, handler_of(spec.nr)) {
                (DispatchStatus::Dispatched, Some(handler)) => {
                    if let Some((result, pinned)) = probe_fixed_errno_stub(handler) {
                        assert_eq!(result, Err(pinned), "{} stub errno drifted", handler);
                        assert_ne!(
                            pinned,
                            SyscallError::ENOSYS,
                            "SYSCALL_TABLE {} ({}) marked Dispatched but is an ENOSYS stub ({})",
                            spec.nr,
                            spec.name,
                            handler
                        );
                    }
                }
                (DispatchStatus::Dispatched, None) => {
                    panic!(
                        "SYSCALL_TABLE {} ({}) marked Dispatched but has no dispatcher arm",
                        spec.nr, spec.name
                    );
                }
                (DispatchStatus::IntentionalNoArm, None) => {}
                (DispatchStatus::IntentionalNoArm, Some(handler)) => {
                    panic!(
                        "SYSCALL_TABLE {} ({}) marked IntentionalNoArm but dispatches to {}",
                        spec.nr, spec.name, handler
                    );
                }
                (DispatchStatus::IntentionalEnosysStub, None) => {
                    panic!(
                        "SYSCALL_TABLE {} ({}) marked IntentionalEnosysStub but has no arm",
                        spec.nr, spec.name
                    );
                }
                (DispatchStatus::IntentionalEnosysStub, Some(handler)) => {
                    let (result, _) = probe_fixed_errno_stub(handler).unwrap_or_else(|| {
                        panic!("exemption {}: no stub probe for {}", spec.nr, handler)
                    });
                    assert_eq!(
                        result,
                        Err(SyscallError::ENOSYS),
                        "{} must be ENOSYS",
                        handler
                    );
                }
            }
        }

        // A syscall that would expose a feature-absent LSM hook family
        // has no arm, or only a fixed-errno stub. Wiring it for real requires
        // removing the census entry, which then requires a hook caller.
        let fence_absent = |nr: u64, hook: &str| {
            if let Some(handler) = handler_of(nr) {
                let (result, pinned) = probe_fixed_errno_stub(handler).unwrap_or_else(|| {
                    panic!(
                        "syscall {} ({}) reaches feature-absent {}: wire the hook \
                             and drop the FEATURE_ABSENT_HOOKS entry",
                        nr, handler, hook
                    )
                });
                assert_eq!(
                    result,
                    Err(pinned),
                    "{} is no longer its fixed-errno stub but {} is still \
                     feature-absent: wire the hook and drop the entry",
                    handler,
                    hook
                );
            }
        };
        for entry in lsm::FEATURE_ABSENT_HOOKS {
            for &nr in entry.syscalls {
                fence_absent(nr, entry.hook);
            }
        }

        // Pin the partially wired families independently of the
        // table that drives the loop below, so deleting or narrowing an entry
        // fails here instead of silently lifting its fence (the census pins the
        // same family from the source text).
        let pinned: &[(&str, &[u64], &[u64])] =
            &[("hook_ptrace", &[101, 274, 310, 311, 312, 438], &[])];
        assert_eq!(
            lsm::PARTIALLY_WIRED_HOOKS.len(),
            pinned.len(),
            "PARTIALLY_WIRED_HOOKS changed: update the R192-7 pin deliberately"
        );
        for &(hook, wired, absent) in pinned {
            let entry = lsm::PARTIALLY_WIRED_HOOKS
                .iter()
                .find(|entry| entry.hook == hook)
                .unwrap_or_else(|| panic!("{} left PARTIALLY_WIRED_HOOKS", hook));
            assert_eq!(entry.wired, wired, "{} wired set changed", hook);
            assert_eq!(entry.absent, absent, "{} fenced set changed", hook);
        }

        // A partially wired family. Its wired syscalls' handlers call
        // the hook; its other syscalls are fenced as above.
        for entry in lsm::PARTIALLY_WIRED_HOOKS {
            assert!(
                !lsm::FEATURE_ABSENT_HOOKS
                    .iter()
                    .any(|absent| absent.hook == entry.hook),
                "{} is both partially wired and feature-absent",
                entry.hook
            );
            assert!(
                !entry.wired.is_empty(),
                "{} lists no wired syscall",
                entry.hook
            );
            for &nr in entry.wired {
                let handler = handler_of(nr).unwrap_or_else(|| {
                    panic!("{} wired syscall {} has no dispatcher arm", entry.hook, nr)
                });
                assert!(
                    handler_calls(handler, entry.hook),
                    "{} (syscall {}) does not call {}",
                    handler,
                    nr,
                    entry.hook
                );
            }
            for &nr in entry.absent {
                assert!(
                    !entry.wired.contains(&nr),
                    "{} lists syscall {} as wired and absent",
                    entry.hook,
                    nr
                );
                fence_absent(nr, entry.hook);
            }
        }

        // The boot self-test itself must also hold on the single table.
        run_pledge_dispatch_parity_self_test();
    }
}

/// Rlimit data-model + validator self-test (pure).
pub fn run_rlimit_self_test() {
    use crate::process::{default_rlimits, RLimit, RLIMIT_NOFILE, RLIMIT_STACK, RLIM_INFINITY};
    let d = default_rlimits();
    assert_eq!(d[RLIMIT_NOFILE].rlim_cur, 1024);
    assert_eq!(d[RLIMIT_NOFILE].rlim_max, crate::process::MAX_FD as u64);
    assert_eq!(d[0].rlim_cur, RLIM_INFINITY); // CPU index = infinity
                                              // STACK soft limit matches Linux x86_64 default 8 MiB and fits well within
                                              // the architectural writable stack window (`USER_STACK_SIZE - USER_STACK_GUARD_SIZE`).
    assert_eq!(
        d[RLIMIT_STACK].rlim_cur,
        crate::elf_loader::DEFAULT_RLIMIT_STACK_BYTES
    );
    assert!(
        d[RLIMIT_STACK].rlim_cur
            <= crate::elf_loader::USER_STACK_TOP - crate::elf_loader::user_stack_usable_floor()
    );
    assert_eq!(d[RLIMIT_STACK].rlim_max, RLIM_INFINITY);
    let old = RLimit {
        rlim_cur: 100,
        rlim_max: 200,
    };
    assert!(validate_rlimit_change(
        old,
        RLimit {
            rlim_cur: 10,
            rlim_max: 5
        },
        false
    )
    .is_err()); // cur>max
    assert!(validate_rlimit_change(
        old,
        RLimit {
            rlim_cur: 100,
            rlim_max: 300
        },
        false
    )
    .is_err()); // raise w/o root
    assert!(validate_rlimit_change(
        old,
        RLimit {
            rlim_cur: 100,
            rlim_max: 300
        },
        true
    )
    .is_ok()); // raise w/ root
    assert!(validate_rlimit_change(
        old,
        RLimit {
            rlim_cur: 50,
            rlim_max: 150
        },
        false
    )
    .is_ok()); // lower
}

// ============================================================================
// Syscall Statistics
// ============================================================================

/// 系统调用统计
pub struct SyscallStats {
    pub total_calls: u64,
    pub exit_calls: u64,
    pub fork_calls: u64,
    pub read_calls: u64,
    pub write_calls: u64,
    pub failed_calls: u64,
}

impl SyscallStats {
    pub fn new() -> Self {
        SyscallStats {
            total_calls: 0,
            exit_calls: 0,
            fork_calls: 0,
            read_calls: 0,
            write_calls: 0,
            failed_calls: 0,
        }
    }

    pub fn print(&self) {
        klog!(Info, "=== Syscall Statistics ===");
        klog!(Info, "Total calls:  {}", self.total_calls);
        klog!(Info, "Exit calls:   {}", self.exit_calls);
        klog!(Info, "Fork calls:   {}", self.fork_calls);
        klog!(Info, "Read calls:   {}", self.read_calls);
        klog!(Info, "Write calls:  {}", self.write_calls);
        klog!(Info, "Failed calls: {}", self.failed_calls);
    }
}

#[cfg(test)]
mod extended_syscall_tests {
    use super::*;

    #[test]
    fn extended_syscalls_dispatched_and_zero_pledge_exemptions() {
        use seccomp::syscall_table::{
            lookup, DispatchStatus, DispatchedSyscall, PLEDGE_EXEMPTION_COUNT,
        };
        assert_eq!(PLEDGE_EXEMPTION_COUNT, 0);
        let expected: &[(u64, &str)] = &[
            (27, "mincore"),
            (34, "pause"),
            (58, "vfork"),
            (85, "creat"),
            (103, "syslog"),
            (132, "utime"),
            (164, "settimeofday"),
            (169, "reboot"),
            (170, "sethostname"),
            (171, "setdomainname"),
            (187, "readahead"),
            (201, "time"),
            (221, "fadvise64"),
            (227, "clock_settime"),
            (235, "utimes"),
            (261, "futimesat"),
            (306, "syncfs"),
            (310, "process_vm_readv"),
            (311, "process_vm_writev"),
            (325, "mlock2"),
        ];
        for &(nr, name) in expected {
            let spec = lookup(nr).unwrap_or_else(|| panic!("missing syscall {nr} ({name})"));
            assert_eq!(spec.name, name);
            assert_eq!(spec.dispatch, DispatchStatus::Dispatched);
            assert!(
                DispatchedSyscall::from_nr(nr).is_some(),
                "DispatchedSyscall missing {nr} ({name})"
            );
        }
    }

    #[test]
    fn klog_ring_read_clear_and_wraparound() {
        // Drain streaming cursor and snapshot clear cursor independently.
        let mut drain = [0u8; 1024];
        while klog::syslog_read_unread(&mut drain) > 0 {}
        klog::syslog_clear();
        assert_eq!(klog::syslog_size_unread(), 0);
        assert_eq!(klog::syslog_read_all(&mut drain, false), 0);

        klog::ring_write_bytes(b"wave5-hello");
        assert!(klog::syslog_size_unread() >= b"wave5-hello".len());
        let mut buf = [0u8; 64];
        // CLEAR hides snapshot reads without disturbing streaming unread cursor.
        klog::syslog_clear();
        assert_eq!(klog::syslog_read_all(&mut buf, false), 0);
        assert!(klog::syslog_size_unread() >= b"wave5-hello".len());
        let n = klog::syslog_read_unread(&mut buf);
        assert!(n >= b"wave5-hello".len());
        assert!(buf[..n].ends_with(b"wave5-hello"));
        assert_eq!(klog::syslog_size_unread(), 0);

        // Verify wraparound preserves the newest KLOG_RING_CAP bytes and READ_CLEAR
        // clears subsequent READ_ALL snapshots.
        let chunk = [b'X'; 512];
        for _ in 0..((klog::KLOG_RING_CAP / 512) + 4) {
            klog::ring_write_bytes(&chunk);
        }
        klog::ring_write_bytes(b"TAIL");
        assert_eq!(klog::syslog_size_unread(), klog::KLOG_RING_CAP);
        let mut tail = [0u8; 4];
        assert_eq!(klog::syslog_read_all(&mut tail, true), 4);
        assert_eq!(&tail, b"TAIL");
        assert_eq!(klog::syslog_read_all(&mut tail, false), 0);
        assert!(!klog::syslog_set_console_level(0));
        assert!(!klog::syslog_set_console_level(9));
    }

    #[test]
    fn process_vm_span_validation() {
        assert!(ptrace::validate_remote_user_span(0x1000, 4096).is_ok());
        assert!(ptrace::validate_remote_user_span(0x1000, 0).is_ok());
        // Live user stack and vDSO addresses must be accepted by span validation
        // so `process_vm_readv`/`writev` and `/proc/<pid>/mem` can inspect stack
        // variables and read vDSO (#469).
        let stack_top = crate::elf_loader::USER_STACK_TOP as usize;
        assert!(ptrace::validate_remote_user_span(stack_top - 0x2000, 4096).is_ok());
        assert!(ptrace::validate_remote_user_span(stack_top - 16, 16).is_ok());
        let (vdso_start, _vdso_end) = crate::elf_loader::vdso_reserved_window();
        assert!(ptrace::validate_remote_user_span(vdso_start, 4096).is_ok());
        // The internal exec trampoline page at `USER_STACK_TOP` remains rejected.
        assert_eq!(
            ptrace::validate_remote_user_span(stack_top, 4096),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(
            ptrace::validate_remote_user_span(stack_top - 16, 32),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(
            ptrace::validate_remote_user_span(usize::MAX - 8, 16),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(
            ptrace::validate_remote_user_span(USER_SPACE_TOP, 4096),
            Err(SyscallError::EFAULT)
        );
    }

    #[test]
    fn time_helpers_validate_bounds() {
        assert_eq!(
            time::timespec_to_ns(&TimeSpec {
                tv_sec: 10,
                tv_nsec: 500
            }),
            Ok(10_000_000_500)
        );
        assert_eq!(
            time::timespec_to_ns(&TimeSpec {
                tv_sec: -1,
                tv_nsec: 0
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            time::timespec_to_ns(&TimeSpec {
                tv_sec: 0,
                tv_nsec: 1_000_000_000
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(time::timeval_pair_to_ns(2, 500_000), Ok(2_500_000_000));
        assert_eq!(
            time::timeval_pair_to_ns(0, 1_000_000),
            Err(SyscallError::EINVAL)
        );
    }

    #[test]
    fn xattr_notify_syscalls_dispatched_in_table() {
        use seccomp::syscall_table::{lookup, DispatchStatus, DispatchedSyscall};
        let expected: &[(u64, &str)] = &[
            (188, "setxattr"),
            (189, "lsetxattr"),
            (190, "fsetxattr"),
            (191, "getxattr"),
            (192, "lgetxattr"),
            (193, "fgetxattr"),
            (194, "listxattr"),
            (195, "llistxattr"),
            (196, "flistxattr"),
            (197, "removexattr"),
            (198, "lremovexattr"),
            (199, "fremovexattr"),
            (253, "inotify_init"),
            (254, "inotify_add_watch"),
            (255, "inotify_rm_watch"),
            (294, "inotify_init1"),
            (300, "fanotify_init"),
            (301, "fanotify_mark"),
            (463, "setxattrat"),
            (464, "getxattrat"),
            (465, "listxattrat"),
            (466, "removexattrat"),
        ];
        for &(nr, name) in expected {
            let spec = lookup(nr).unwrap_or_else(|| panic!("missing syscall {nr} ({name})"));
            assert_eq!(spec.name, name);
            assert_eq!(spec.dispatch, DispatchStatus::Dispatched);
            assert!(DispatchedSyscall::from_nr(nr).is_some());
        }
    }

    #[test]
    fn inotify_watch_event_read_and_rm_ignored() {
        use crate::fs_notify;
        let id = fs_notify::create_inotify(fs_notify::IN_NONBLOCK).expect("create inotify");
        let inst = fs_notify::get_inotify(id).expect("lookup inotify");
        let wd = inst
            .add_watch(77, 100, fs_notify::IN_CREATE | fs_notify::IN_MODIFY)
            .expect("add watch");
        assert!(wd > 0);
        // Duplicate with IN_MASK_CREATE fails with EEXIST.
        assert_eq!(
            inst.add_watch(77, 100, fs_notify::IN_CREATE | fs_notify::IN_MASK_CREATE),
            Err(SyscallError::EEXIST)
        );
        // Emit create event under watched parent directory inode 100.
        fs_notify::emit_vfs_event(77, 101, Some(100), fs_notify::IN_CREATE, 0, Some("hi.txt"));
        assert!(inst.poll_status().readable);
        let mut received = [0u8; 64];
        let mut got_len = 0usize;
        let n = inst
            .read_with_commit(received.len(), |bytes| {
                got_len = bytes.len();
                received[..bytes.len()].copy_from_slice(bytes);
                Ok(())
            })
            .expect("read inotify event");
        assert_eq!(n, got_len);
        assert!(n >= 24);
        assert_eq!(i32::from_ne_bytes(received[0..4].try_into().unwrap()), wd);
        assert_eq!(
            u32::from_ne_bytes(received[4..8].try_into().unwrap()),
            fs_notify::IN_CREATE
        );
        let name_len = u32::from_ne_bytes(received[12..16].try_into().unwrap()) as usize;
        assert!(name_len >= 7 && name_len % 4 == 0);
        assert_eq!(&received[16..22], b"hi.txt");
        assert_eq!(received[22], 0);

        // rm_watch emits IN_IGNORED.
        inst.rm_watch(wd).expect("rm watch");
        let mut ign = [0u8; 32];
        let n2 = inst
            .read_with_commit(ign.len(), |bytes| {
                ign[..bytes.len()].copy_from_slice(bytes);
                Ok(())
            })
            .expect("read IN_IGNORED");
        assert_eq!(n2, fs_notify::INOTIFY_EVENT_HDR_SIZE);
        assert_eq!(
            u32::from_ne_bytes(ign[4..8].try_into().unwrap()),
            fs_notify::IN_IGNORED
        );
        fs_notify::close_inotify(id);
    }

    #[test]
    fn fanotify_mark_event_read_and_flush() {
        use crate::fs_notify;
        // 1. Privileged FD-mode instance + mount vs filesystem mark isolation.
        let id =
            fs_notify::create_fanotify(fs_notify::FAN_NONBLOCK, 0, false).expect("create fanotify");
        let inst = fs_notify::get_fanotify(id).expect("lookup fanotify");
        inst.apply_mark(
            fs_notify::FAN_MARK_ADD | fs_notify::FAN_MARK_MOUNT,
            fs_notify::FAN_MODIFY,
            88,
            1001,
            200,
        )
        .expect("add mount mark");
        // Different bind mount of the same fs_id must NOT trigger mount mark 1001.
        fs_notify::emit_vfs_event_with_object(
            88,
            1002,
            200,
            None,
            fs_notify::IN_MODIFY,
            0,
            None,
            None,
        );
        assert!(!inst.poll_status().readable);
        // Matching mount_id 1001 DOES trigger the mount mark.
        fs_notify::emit_vfs_event_with_object(
            88,
            1001,
            200,
            None,
            fs_notify::IN_MODIFY,
            0,
            None,
            None,
        );
        assert!(inst.poll_status().readable);
        let mut raw = [0u8; 64];
        let n = inst
            .read_with_commit(raw.len(), |bytes| {
                raw[..bytes.len()].copy_from_slice(bytes);
                Ok(())
            })
            .expect("read fanotify");
        assert_eq!(n, fs_notify::FANOTIFY_METADATA_SIZE);
        assert_eq!(u32::from_ne_bytes(raw[0..4].try_into().unwrap()), 24);
        assert_eq!(raw[4], fs_notify::FANOTIFY_METADATA_VERSION);
        assert_eq!(
            u64::from_ne_bytes(raw[8..16].try_into().unwrap()),
            fs_notify::FAN_MODIFY
        );
        inst.apply_mark(
            fs_notify::FAN_MARK_FLUSH | fs_notify::FAN_MARK_MOUNT,
            0,
            0,
            0,
            0,
        )
        .expect("flush mount marks");
        fs_notify::close_fanotify(id);

        // 2. Unprivileged FAN_REPORT_FID group rejects mount/fs marks and emits 56B FID records.
        let fid_id = fs_notify::create_fanotify(
            fs_notify::FAN_NONBLOCK | fs_notify::FAN_REPORT_FID_BIT,
            0,
            true,
        )
        .expect("create unprivileged fid fanotify");
        let fid_inst = fs_notify::get_fanotify(fid_id).expect("lookup fid fanotify");
        assert_eq!(
            fid_inst.apply_mark(
                fs_notify::FAN_MARK_ADD | fs_notify::FAN_MARK_MOUNT,
                fs_notify::FAN_OPEN,
                88,
                1001,
                200,
            ),
            Err(SyscallError::EPERM)
        );
        assert_eq!(
            fid_inst.apply_mark(
                fs_notify::FAN_MARK_ADD | fs_notify::FAN_MARK_FILESYSTEM,
                fs_notify::FAN_OPEN,
                88,
                1001,
                200,
            ),
            Err(SyscallError::EPERM)
        );
        fid_inst
            .apply_mark(fs_notify::FAN_MARK_ADD, fs_notify::FAN_OPEN, 88, 1001, 200)
            .expect("unprivileged inode mark");
        fs_notify::emit_vfs_event_with_object(
            88,
            1001,
            200,
            None,
            fs_notify::IN_OPEN,
            0,
            None,
            None,
        );
        let mut fid_buf = [0u8; 64];
        let fn_len = fid_inst
            .read_with_commit(fid_buf.len(), |bytes| {
                fid_buf[..bytes.len()].copy_from_slice(bytes);
                Ok(())
            })
            .expect("read fid event");
        assert_eq!(fn_len, fs_notify::FANOTIFY_FID_RECORD_SIZE);
        assert_eq!(
            u32::from_ne_bytes(fid_buf[0..4].try_into().unwrap()) as usize,
            fs_notify::FANOTIFY_FID_RECORD_SIZE
        );
        assert_eq!(fid_buf[24], fs_notify::FAN_EVENT_INFO_TYPE_FID);
        assert_eq!(u64::from_ne_bytes(fid_buf[44..52].try_into().unwrap()), 200);
        fs_notify::close_fanotify(fid_id);
    }

    #[test]
    fn inotify_efault_rollback_preserves_events() {
        use crate::fs_notify;
        fs_notify::check_notification_overflow_and_rollback();
        let id = fs_notify::create_inotify(fs_notify::IN_NONBLOCK).expect("create inotify");
        let inst = fs_notify::get_inotify(id).expect("lookup inotify");
        let wd = inst
            .add_watch(99, 300, fs_notify::IN_ATTRIB)
            .expect("watch");
        fs_notify::emit_vfs_event(99, 300, None, fs_notify::IN_ATTRIB, 0, None);
        assert_eq!(
            inst.read_with_commit(64, |_| {
                // An emitter can enqueue during copyout. Rollback must
                // keep its reserved slot and put the old event first.
                fs_notify::emit_vfs_event(99, 300, None, fs_notify::IN_ATTRIB, 42, None);
                Err(SyscallError::EFAULT)
            }),
            Err(SyscallError::EFAULT)
        );
        // Event must still be queued after EFAULT rollback.
        let mut out = [0u8; 32];
        let n = inst
            .read_with_commit(out.len(), |bytes| {
                out[..bytes.len()].copy_from_slice(bytes);
                Ok(())
            })
            .expect("retry after rollback");
        assert_eq!(n, 2 * fs_notify::INOTIFY_EVENT_HDR_SIZE);
        assert_eq!(i32::from_ne_bytes(out[0..4].try_into().unwrap()), wd);
        assert_eq!(u32::from_ne_bytes(out[8..12].try_into().unwrap()), 0);
        assert_eq!(u32::from_ne_bytes(out[24..28].try_into().unwrap()), 42);

        // Destroying inode (99, 300) must retire the watch with IN_IGNORED even
        // though IN_DELETE_SELF was NOT selected.
        fs_notify::notify_inode_destroyed(99, 300);
        let n2 = inst
            .read_with_commit(out.len(), |bytes| {
                out[..bytes.len()].copy_from_slice(bytes);
                Ok(())
            })
            .expect("read IN_IGNORED");
        assert_eq!(n2, fs_notify::INOTIFY_EVENT_HDR_SIZE);
        assert_eq!(i32::from_ne_bytes(out[0..4].try_into().unwrap()), wd);
        assert_eq!(
            u32::from_ne_bytes(out[4..8].try_into().unwrap()),
            fs_notify::IN_IGNORED
        );
        // Reused inode number must not trigger the retired watch.
        fs_notify::emit_vfs_event(99, 300, None, fs_notify::IN_ATTRIB, 0, None);
        assert!(!inst.poll_status().readable);
        fs_notify::close_inotify(id);
    }

    #[test]
    fn all_18_ipc_syscalls_dispatched_in_table() {
        use seccomp::syscall_table::{lookup, DispatchStatus, DispatchedSyscall};
        let expected: &[(u64, &str)] = &[
            (29, "shmget"),
            (30, "shmat"),
            (31, "shmctl"),
            (64, "semget"),
            (65, "semop"),
            (66, "semctl"),
            (67, "shmdt"),
            (68, "msgget"),
            (69, "msgsnd"),
            (70, "msgrcv"),
            (71, "msgctl"),
            (220, "semtimedop"),
            (240, "mq_open"),
            (241, "mq_unlink"),
            (242, "mq_timedsend"),
            (243, "mq_timedreceive"),
            (244, "mq_notify"),
            (245, "mq_getsetattr"),
        ];
        for &(nr, name) in expected {
            let spec = lookup(nr).unwrap_or_else(|| panic!("missing syscall {nr} ({name})"));
            assert_eq!(spec.name, name);
            assert_eq!(spec.dispatch, DispatchStatus::Dispatched);
            assert!(DispatchedSyscall::from_nr(nr).is_some());
        }
    }

    #[test]
    fn sysv_shm_create_stat_set_rmid_and_attach_refcount() {
        use crate::ipc_sysv;
        let ns = 7001u64;
        let id = ipc_sysv::shm_get(
            ns,
            0x7101,
            4096,
            ipc_sysv::IPC_CREAT | ipc_sysv::IPC_EXCL | 0o600,
            100,
            1000,
            1000,
            false,
        )
        .expect("shm_get create");
        assert_eq!(
            ipc_sysv::shm_get(
                ns,
                0x7101,
                4096,
                ipc_sysv::IPC_CREAT | ipc_sysv::IPC_EXCL | 0o600,
                100,
                1000,
                1000,
                false,
            ),
            Err(SyscallError::EEXIST)
        );
        // Unprivileged foreign UID (even numeric 0 without CAP_IPC_OWNER) must fail DAC.
        assert_eq!(
            ipc_sysv::shm_stat(ns, id, 0, 0, false).err(),
            Some(SyscallError::EACCES)
        );
        // W^X: writable + executable attachment must be rejected.
        assert_eq!(
            ipc_sysv::shm_prepare_attach(ns, id, false, true, 100, 1000, 1000, false).err(),
            Some(SyscallError::EACCES)
        );
        // Read-only executable attachment without exec bit on mode 0600 must be rejected.
        assert_eq!(
            ipc_sysv::shm_prepare_attach(ns, id, true, true, 100, 1000, 1000, false).err(),
            Some(SyscallError::EACCES)
        );
        let (len, _backing, attach_token) =
            ipc_sysv::shm_prepare_attach(ns, id, false, false, 100, 1000, 1000, false)
                .expect("prepare attach");
        assert_eq!(len, 4096);
        let ds = ipc_sysv::shm_stat(ns, id, 1000, 1000, false).expect("shm_stat");
        assert_eq!(ds.shm_nattch, 1);
        assert_eq!(ds.shm_segsz, 4096);
        // Mark RMID while attached: segment stays alive until detach.
        ipc_sysv::shm_rmid(ns, id, 1000, false).expect("shm_rmid");
        assert!(ipc_sysv::shm_stat(ns, id, 1000, 1000, false).is_ok());
        // Dropping the RAII attach_token decrements nattch exactly once and reaps.
        drop(attach_token);
        assert_eq!(
            ipc_sysv::shm_stat(ns, id, 1000, 1000, false).err(),
            Some(SyscallError::EINVAL)
        );
    }

    #[test]
    fn sysv_sem_atomic_multiop_and_undo_exit_reversal() {
        use crate::ipc_sysv;
        let ns = 7002u64;
        let semid = ipc_sysv::sem_get(
            ns,
            0x7202,
            2,
            ipc_sysv::IPC_CREAT | ipc_sysv::IPC_EXCL | 0o660,
            1000,
            1000,
            false,
        )
        .expect("sem_get");
        ipc_sysv::sem_ctl_setall(ns, semid, &[2, 1], 42, 1000, 1000, false).expect("SETALL");
        // Atomic multi-op that fails on second op with IPC_NOWAIT must NOT mutate sem 0!
        let bad_ops = [
            ipc_sysv::Sembuf {
                sem_num: 0,
                sem_op: -1,
                sem_flg: ipc_sysv::IPC_NOWAIT as i16,
            },
            ipc_sysv::Sembuf {
                sem_num: 1,
                sem_op: -5,
                sem_flg: ipc_sysv::IPC_NOWAIT as i16,
            },
        ];
        assert_eq!(
            ipc_sysv::sem_timedop(ns, semid, &bad_ops, None, 42, 1000, 1000, false),
            Err(SyscallError::EAGAIN)
        );
        assert_eq!(
            ipc_sysv::sem_ctl_single(ns, semid, 0, ipc_sysv::GETVAL, 0, 42, 1000, 1000, false),
            Ok(2)
        );

        // SEM_UNDO decrement by tgid 9999 must revert when tgid 9999 exits.
        let undo_ops = [ipc_sysv::Sembuf {
            sem_num: 0,
            sem_op: -2,
            sem_flg: ipc_sysv::SEM_UNDO,
        }];
        ipc_sysv::sem_timedop(ns, semid, &undo_ops, None, 9999, 1000, 1000, false)
            .expect("semop undo");
        assert_eq!(
            ipc_sysv::sem_ctl_single(ns, semid, 0, ipc_sysv::GETVAL, 0, 42, 1000, 1000, false),
            Ok(0)
        );
        ipc_sysv::exit_sem_undo(9999);
        assert_eq!(
            ipc_sysv::sem_ctl_single(ns, semid, 0, ipc_sysv::GETVAL, 0, 42, 1000, 1000, false),
            Ok(2)
        );
        // SETVAL must clear pending SEM_UNDO so a subsequent exit does not mutate the reset value.
        ipc_sysv::sem_timedop(ns, semid, &undo_ops, None, 9998, 1000, 1000, false)
            .expect("semop undo 2");
        ipc_sysv::sem_ctl_single(ns, semid, 0, ipc_sysv::SETVAL, 5, 42, 1000, 1000, false)
            .expect("SETVAL reset");
        ipc_sysv::exit_sem_undo(9998);
        assert_eq!(
            ipc_sysv::sem_ctl_single(ns, semid, 0, ipc_sysv::GETVAL, 0, 42, 1000, 1000, false),
            Ok(5)
        );
        ipc_sysv::sem_ctl_rmid(ns, semid, 1000, false).expect("sem_rmid");
    }

    #[test]
    fn sysv_msg_typed_receive_and_noerror() {
        use crate::ipc_sysv;
        let ns = 7003u64;
        let qid = ipc_sysv::msg_get(
            ns,
            0x7303,
            ipc_sysv::IPC_CREAT | ipc_sysv::IPC_EXCL | 0o600,
            1000,
            1000,
            false,
        )
        .expect("msg_get");
        ipc_sysv::msg_send(
            ns,
            qid,
            10,
            b"ten",
            ipc_sysv::IPC_NOWAIT,
            50,
            1000,
            1000,
            false,
        )
        .expect("send 10");
        ipc_sysv::msg_send(
            ns,
            qid,
            5,
            b"five!",
            ipc_sysv::IPC_NOWAIT,
            50,
            1000,
            1000,
            false,
        )
        .expect("send 5");
        // msgtyp = -10 selects lowest mtype <= 10 (mtype 5).
        let (t, data) = ipc_sysv::msg_recv(
            ns,
            qid,
            16,
            -10,
            ipc_sysv::IPC_NOWAIT,
            50,
            1000,
            1000,
            false,
        )
        .expect("recv lowest <= 10");
        assert_eq!(t, 5);
        assert_eq!(data.as_slice(), b"five!");
        // Without MSG_NOERROR, short buffer returns E2BIG and preserves message.
        assert_eq!(
            ipc_sysv::msg_recv(ns, qid, 2, 10, ipc_sysv::IPC_NOWAIT, 50, 1000, 1000, false).err(),
            Some(SyscallError::E2BIG)
        );
        // With MSG_NOERROR, truncates cleanly to 2 bytes.
        let (t2, data2) = ipc_sysv::msg_recv(
            ns,
            qid,
            2,
            10,
            ipc_sysv::IPC_NOWAIT | ipc_sysv::MSG_NOERROR,
            50,
            1000,
            1000,
            false,
        )
        .expect("recv truncated");
        assert_eq!(t2, 10);
        assert_eq!(data2.as_slice(), b"te");
        ipc_sysv::msg_ctl_rmid(ns, qid, 1000, false).expect("msg_rmid");
    }

    #[test]
    fn posix_mq_priority_ordering_and_unlink_lifetime() {
        use crate::ipc_sysv;
        let ns = 7004u64;
        let id = ipc_sysv::mq_open(
            ns,
            "/wave7_test_mq",
            ipc_sysv::O_RDWR_MQ | ipc_sysv::O_CREAT_MQ | ipc_sysv::O_EXCL_MQ,
            0o666,
            0o077, // umask strips group/other bits -> effective 0600
            Some(ipc_sysv::MqAttr {
                mq_flags: 0,
                mq_maxmsg: 4,
                mq_msgsize: 64,
                mq_curmsgs: 0,
                _pad: [0; 4],
            }),
            1000,
            1000,
            false,
        )
        .expect("mq_open");
        // Foreign user (even numeric 0 without CAP_DAC_OVERRIDE/CAP_SYS_ADMIN) is rejected.
        assert_eq!(
            ipc_sysv::mq_open(
                ns,
                "/wave7_test_mq",
                ipc_sysv::O_RDONLY_MQ,
                0,
                0,
                None,
                0,
                0,
                false,
            ),
            Err(SyscallError::EACCES)
        );
        assert_eq!(
            ipc_sysv::mq_unlink(ns, "/wave7_test_mq", 2000, false),
            Err(SyscallError::EPERM)
        );
        let mq = ipc_sysv::get_mq(id).expect("get_mq");
        mq.timedsend(b"low", 1, true, None).expect("send low");
        mq.timedsend(b"high", 10, true, None).expect("send high");
        mq.timedsend(b"mid", 5, true, None).expect("send mid");
        assert!(mq.poll_status(true, true).readable);

        // Unlink by owner removes name lookup while existing open handle still works.
        ipc_sysv::mq_unlink(ns, "/wave7_test_mq", 1000, false).expect("mq_unlink");
        assert_eq!(
            ipc_sysv::mq_open(
                ns,
                "/wave7_test_mq",
                ipc_sysv::O_RDONLY_MQ,
                0,
                0,
                None,
                1000,
                1000,
                false,
            ),
            Err(SyscallError::ENOENT)
        );
        let (p1, d1) = mq.timedreceive(64, true, None).expect("recv 1");
        let (p2, d2) = mq.timedreceive(64, true, None).expect("recv 2");
        let (p3, d3) = mq.timedreceive(64, true, None).expect("recv 3");
        assert_eq!((p1, d1.as_slice()), (10, &b"high"[..]));
        assert_eq!((p2, d2.as_slice()), (5, &b"mid"[..]));
        assert_eq!((p3, d3.as_slice()), (1, &b"low"[..]));
        assert_eq!(
            mq.timedreceive(64, true, None).err(),
            Some(SyscallError::EAGAIN)
        );

        ipc_sysv::mq_release_handle(id);
        assert!(ipc_sysv::get_mq(id).is_none());
    }

    #[test]
    fn syscall_table_and_abi_layouts() {
        let wave8_nrs = [
            428u64, 429, 430, 431, 432, 433, 440, 442, 448, 449, 451, 454, 455, 456, 457, 458, 467,
            468, 469, 470, 471, 472,
        ];
        for nr in wave8_nrs {
            let spec = seccomp::syscall_table::lookup(nr).expect("wave8 syscall registered");
            assert_eq!(
                spec.dispatch,
                seccomp::syscall_table::DispatchStatus::Dispatched
            );
        }
        assert_eq!(core::mem::size_of::<mount_vfs_modern::MountAttr>(), 32);
        assert_eq!(core::mem::size_of::<mount_vfs_modern::MntIdReq>(), 32);
        assert_eq!(core::mem::size_of::<mount_vfs_modern::CachestatRange>(), 16);
        assert_eq!(core::mem::size_of::<mount_vfs_modern::Cachestat>(), 40);
        assert_eq!(core::mem::size_of::<mount_vfs_modern::NsIdReq>(), 32);
        assert_eq!(core::mem::size_of::<VfsFileAttr>(), 24);
    }

    #[test]
    fn futex2_flags_and_fs_context_fileops() {
        use crate::process::FileOps;

        let u32_priv = futex::decode_futex2_flags(0x82).expect("u32 private");
        assert_eq!(u32_priv.size_bytes, 4);
        assert!(u32_priv.private);
        let u32_shared = futex::decode_futex2_flags(0x02).expect("u32 shared");
        assert_eq!(u32_shared.size_bytes, 4);
        assert!(!u32_shared.private);
        // Linux x86-64 rejects U8/U16/U64 and unknown futex2 flags with EINVAL.
        assert_eq!(futex::decode_futex2_flags(0x00), Err(SyscallError::EINVAL));
        assert_eq!(futex::decode_futex2_flags(0x01), Err(SyscallError::EINVAL));
        assert_eq!(futex::decode_futex2_flags(0x03), Err(SyscallError::EINVAL));
        assert_eq!(futex::decode_futex2_flags(0x04), Err(SyscallError::EINVAL));
        assert_eq!(futex::decode_futex2_flags(0x10), Err(SyscallError::EINVAL));

        let fsc = FsContextFile::try_new("tmpfs", None).expect("FsContextFile");
        assert_eq!(fsc.type_name(), "fs_context");
        assert!(fsc.try_clone_box().is_ok());
        let mt = MountTreeFile::try_new("tmpfs", "tmpfs", "", 0, false).expect("MountTreeFile");
        assert_eq!(mt.type_name(), "mount_tree");
        assert!(mt.try_clone_box().is_ok());
    }

    #[test]
    fn uring_security_syscall_table_and_abi_layouts() {
        let wave9_nrs = [
            298u64, 321, 323, 425, 426, 427, 444, 445, 446, 447, 453, 459, 460, 461, 462,
        ];
        for nr in wave9_nrs {
            let spec = seccomp::syscall_table::lookup(nr).expect("wave9 syscall registered");
            assert_eq!(
                spec.dispatch,
                seccomp::syscall_table::DispatchStatus::Dispatched
            );
        }
        assert_eq!(core::mem::size_of::<uring_security::IoUringParams>(), 120);
        assert_eq!(core::mem::size_of::<uring_security::IoUringSqe>(), 64);
        assert_eq!(core::mem::size_of::<uring_security::IoUringCqe>(), 16);
        assert_eq!(core::mem::size_of::<uring_security::LsmCtx>(), 32);
        assert_eq!(core::mem::size_of::<uring_security::UffdioApi>(), 24);
        assert_eq!(core::mem::size_of::<uring_security::UffdioRegister>(), 32);
        assert_eq!(core::mem::size_of::<uring_security::UffdioCopy>(), 40);
        assert_eq!(core::mem::size_of::<uring_security::BpfAttrBuf>(), 168);
    }

    #[test]
    fn mseal_interval_coalescing_and_overlap_checks() {
        let mut mm = crate::process::MmState::new(0x1000_0000);
        assert!(!mm.is_range_sealed(0x2000, 0x4000));
        mm.seal_range(0x2000, 0x4000)
            .expect("seal [0x2000, 0x4000)");
        assert!(mm.is_range_sealed(0x2000, 0x3000));
        assert!(mm.is_range_sealed(0x1000, 0x2001));
        assert!(mm.is_range_sealed(0x3fff, 0x5000));
        assert!(!mm.is_range_sealed(0x1000, 0x2000));
        assert!(!mm.is_range_sealed(0x4000, 0x5000));
        // Coalesce adjacent interval [0x4000, 0x6000) into [0x2000, 0x6000)
        mm.seal_range(0x4000, 0x6000).expect("coalesce adjacent");
        assert_eq!(mm.sealed_ranges.len(), 1);
        assert!(mm.is_range_sealed(0x5000, 0x6000));
    }

    #[test]
    fn ebpf_verifier_and_landlock_domain_rules() {
        // Valid 2-insn program: mov64 r0, 0; exit
        let valid_prog = [
            [0xb7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
            [0x95, 0, 0, 0, 0, 0, 0, 0],
        ];
        assert_eq!(uring_security::verify_ebpf_program(&valid_prog), Ok(()));
        // Reject missing exit
        assert_eq!(
            uring_security::verify_ebpf_program(&valid_prog[..1]),
            Err(SyscallError::EACCES)
        );
        // Reject backward jump (potential infinite loop)
        let loop_prog = [
            [0x05, 0x00, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00],
            [0x95, 0, 0, 0, 0, 0, 0, 0],
        ];
        assert_eq!(
            uring_security::verify_ebpf_program(&loop_prog),
            Err(SyscallError::EACCES)
        );

        let mut net_rules = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        net_rules
            .try_push(uring_security::LandlockNetRule {
                port: 443,
                allowed_access: 2,
            })
            .unwrap();
        let pin = Arc::try_new(()).unwrap();
        let lifetime = Arc::downgrade(&pin);
        let rule = uring_security::LandlockPathRule {
            dev: 7,
            ino: 42,
            generation: 5,
            allowed_access: LANDLOCK_ACCESS_FS_READ_FILE,
            _inode: pin,
        };
        let dom = LandlockDomain::try_new(
            None,
            1,
            uring_security::LandlockLayer {
                handled_access_fs: LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_WRITE_FILE,
                handled_access_net: 2,
                path_rules: {
                    let mut pr = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
                    pr.try_push(rule.clone()).unwrap();
                    pr
                },
                net_rules,
            },
        )
        .unwrap();
        drop(rule);
        assert!(lifetime.upgrade().is_some());
        assert!(dom.permits_net_port(443, 2));
        assert!(!dom.permits_net_port(80, 2));
        assert!(dom.permits_fs_access(LANDLOCK_ACCESS_FS_READ_FILE, &[(7, 99, 0), (7, 42, 5)]));
        assert!(!dom.permits_fs_access(LANDLOCK_ACCESS_FS_READ_FILE, &[(7, 99, 0), (7, 42, 6)]));
        assert!(!dom.permits_fs_access(LANDLOCK_ACCESS_FS_WRITE_FILE, &[(7, 99, 0), (7, 42, 5)]));
        assert!(!dom.permits_fs_access(LANDLOCK_ACCESS_FS_READ_FILE, &[(7, 99, 0), (7, 1, 0)]));
        let inherited = dom.clone();
        drop(dom);
        assert!(lifetime.upgrade().is_some());
        drop(inherited);
        assert!(lifetime.upgrade().is_none());
    }

    #[test]
    fn compat_keyring_numa_syscall_table_registered_and_dispatched() {
        let wave10_nrs = [
            78u64, 135, 136, 139, 153, 159, 163, 167, 168, 172, 173, 214, 215, 216, 219, 237, 238,
            239, 248, 249, 250, 251, 252, 256, 279, 303, 304, 305, 312, 329, 330, 331, 450,
        ];
        assert_eq!(wave10_nrs.len(), 33);
        for nr in wave10_nrs {
            let spec = seccomp::syscall_table::lookup(nr).expect("wave10 syscall registered");
            assert_eq!(
                spec.dispatch,
                seccomp::syscall_table::DispatchStatus::Dispatched
            );
            assert!(seccomp::syscall_table::DispatchedSyscall::from_nr(nr).is_some());
        }
        // Regression guard: `acct(163)` must never be short-circuited by the
        // Tier-1 fast-leaf dispatcher (which previously stubbed it with
        // `EOPNOTSUPP` / no-op `Ok(0)`).
        #[cfg(not(feature = "kcov"))]
        assert_eq!(TIER1_BITMAP[163 >> 6] & (1u64 << (163 & 63)), 0);
    }

    #[test]
    fn kcmp_obfuscation_and_mpol_validation() {
        assert_eq!(compat_keyring_numa::kcmp_order(0x1000, 0x1000), 0);
        let o12 = compat_keyring_numa::kcmp_order(0x1000, 0x2000);
        let o21 = compat_keyring_numa::kcmp_order(0x2000, 0x1000);
        assert!(matches!((o12, o21), (1, 2) | (2, 1)));
        assert_eq!(compat_keyring_numa::validate_mpol_mode(0), Ok(0));
        assert_eq!(
            compat_keyring_numa::validate_mpol_mode(2 | (1 << 15)),
            Ok(2)
        );
        assert_eq!(
            compat_keyring_numa::validate_mpol_mode(99),
            Err(SyscallError::EINVAL)
        );
    }

    #[test]
    fn full_386_syscall_parity_and_abi_layouts() {
        let wave11_nrs = [
            134u64, 154, 156, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 205, 206,
            207, 208, 209, 210, 211, 212, 236, 246, 313, 320, 333, 335, 336, 443,
        ];
        assert_eq!(wave11_nrs.len(), 31);
        for nr in wave11_nrs {
            let spec = seccomp::syscall_table::lookup(nr).expect("wave11 syscall registered");
            assert_eq!(
                spec.dispatch,
                seccomp::syscall_table::DispatchStatus::Dispatched
            );
            assert!(seccomp::syscall_table::DispatchedSyscall::from_nr(nr).is_some());
        }
        // Verify all 386 Linux x86-64 syscalls (0..=336 and 424..=472) are registered!
        for nr in (0u64..=336).chain(424u64..=472) {
            assert!(
                seccomp::syscall_table::lookup(nr).is_some(),
                "Linux x86-64 syscall {} missing from SYSCALL_TABLE",
                nr
            );
        }
        assert_eq!(core::mem::size_of::<aio_legacy_compat::IoCb>(), 64);
        assert_eq!(core::mem::size_of::<aio_legacy_compat::IoEvent>(), 32);
    }

    #[test]
    fn aio_context_queue_and_destroy_semantics() {
        let ctx = aio_legacy_compat::AioContext::try_new(2).unwrap();
        let e1 = aio_legacy_compat::IoEvent {
            data: 0xaa,
            obj: 0x1000,
            res: 16,
            res2: 0,
        };
        let e2 = aio_legacy_compat::IoEvent {
            data: 0xbb,
            obj: 0x2000,
            res: -9,
            res2: 0,
        };
        assert_eq!(ctx.try_push_event(e1), Ok(()));
        // Reserve second slot in-flight: third submitter must observe EAGAIN immediately.
        assert_eq!(ctx.try_reserve_slot(), Ok(()));
        assert_eq!(ctx.try_reserve_slot(), Err(SyscallError::EAGAIN));
        ctx.complete_slot(Some(e2));
        // Pop first event, simulate EFAULT rollback with zero allocation, verify FIFO order.
        let p1 = ctx.pop_front().unwrap();
        assert_eq!(p1, e1);
        ctx.push_front_infallible(p1);
        assert_eq!(ctx.pop_front(), Some(e1));
        ctx.commit_popped();
        assert_eq!(ctx.pop_front(), Some(e2));
        ctx.commit_popped();
        assert_eq!(ctx.pop_front(), None);
        ctx.mark_destroyed();
        assert_eq!(ctx.try_reserve_slot(), Err(SyscallError::EINVAL));
    }

    #[test]
    fn runtime_max_map_count_scales_with_heap_and_caps_at_linux_default() {
        assert_eq!(max_map_count_for_scale(0), MAX_MAP_COUNT);
        assert_eq!(max_map_count_for_scale(1), MAX_MAP_COUNT);
        assert_eq!(max_map_count_for_scale(2), 65_536);
        assert_eq!(max_map_count_for_scale(16), 524_288);
        assert_eq!(max_map_count_for_scale(32), MAX_MAP_COUNT_CEILING);
        assert_eq!(max_map_count_for_scale(usize::MAX), MAX_MAP_COUNT_CEILING);
        assert!(runtime_max_map_count() >= MAX_MAP_COUNT);
        assert!(runtime_max_map_count() <= MAX_MAP_COUNT_CEILING);
        // Sysctl override round-trip.
        assert!(set_vm_max_map_count(0).is_err());
        assert!(set_vm_max_map_count(MAX_MAP_COUNT_CEILING + 1).is_err());
        assert!(set_vm_max_map_count(262_144).is_ok());
        assert_eq!(runtime_max_map_count(), 262_144);
        reset_vm_max_map_count_override();
        assert_eq!(
            runtime_max_map_count(),
            max_map_count_for_scale(mm::heap_admission::admission_scale())
        );
    }

    #[test]
    fn batch11b_non_setid_exec_resets_suid_fsuid_sgid_fsgid() {
        let mut creds = crate::process::Credentials {
            uid: 1000,
            euid: 1000,
            suid: 0,
            fsuid: 0,
            gid: 1000,
            egid: 1000,
            sgid: 0,
            fsgid: 0,
            keepcaps: true,
            ..crate::process::Credentials::with_ids(0, 0, 0, 0)
        };
        apply_post_exec_caps_locked(&mut creds, &crate::ROOT_USER_NAMESPACE);
        assert_eq!(creds.suid, 1000);
        assert_eq!(creds.fsuid, 1000);
        assert_eq!(creds.sgid, 1000);
        assert_eq!(creds.fsgid, 1000);
        assert!(!creds.keepcaps);
        // Post-exec unprivileged task MUST NOT be able to regain root via stale suid=0.
        assert_eq!(
            apply_setuid_locked(&mut creds, &crate::ROOT_USER_NAMESPACE, 0),
            Err(SyscallError::EPERM)
        );
    }

    #[test]
    fn batch11b_reconcile_cow_mprotect_preserves_swap_wp() {
        let read =
            PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PageTableFlags::NO_EXECUTE;
        let write = read | PageTableFlags::WRITABLE;
        let swap_wp_page = read | mm::page_table::PTE_SWAP_WP;
        let reconciled = reconcile_cow_mprotect_flags(swap_wp_page, write);
        assert!(reconciled.contains(mm::page_table::PTE_SWAP_WP));
        assert!(!reconciled.contains(PageTableFlags::WRITABLE));

        let cow_swap_wp = read | cow_readonly_flag() | mm::page_table::PTE_SWAP_WP;
        let reconciled_cow = reconcile_cow_mprotect_flags(cow_swap_wp, write);
        assert!(reconciled_cow.contains(mm::page_table::PTE_SWAP_WP));
        assert!(reconciled_cow.contains(cow_flag()));
        assert!(!reconciled_cow.contains(PageTableFlags::WRITABLE));
    }

    #[test]
    fn batch11b_setfsuid_cap_fs_mask_and_userns_id_validation() {
        mm::publish_heap_budgets();
        let mut creds = crate::process::Credentials::with_ids(0, 0, 0, 0);
        let dac_bit = 1u64 << crate::process::CAP_DAC_OVERRIDE;
        let net_bit = 1u64 << crate::process::CAP_NET_ADMIN;
        assert_ne!(creds.cap_effective & dac_bit, 0);
        assert_ne!(creds.cap_effective & net_bit, 0);

        let (old, changed) =
            apply_setfsuid_locked(&mut creds, &crate::ROOT_USER_NAMESPACE, 1000, true);
        assert_eq!((old, changed), (0, true));
        assert_eq!(creds.fsuid, 1000);
        assert_eq!(creds.cap_effective & dac_bit, 0);
        assert_ne!(creds.cap_effective & net_bit, 0);

        let (old2, changed2) =
            apply_setfsuid_locked(&mut creds, &crate::ROOT_USER_NAMESPACE, 0, true);
        assert_eq!((old2, changed2), (1000, true));
        assert_ne!(creds.cap_effective & dac_bit, 0);

        // Child user namespace without uid_map/gid_map rejects unmapped IDs with EINVAL.
        let child_ns = crate::user_namespace::UserNamespace::new_child(
            crate::user_namespace::root_user_namespace(),
        )
        .expect("child user_ns");
        assert_eq!(validate_mapped_uid(&child_ns, 0), Err(SyscallError::EINVAL));
        assert_eq!(validate_mapped_gid(&child_ns, 0), Err(SyscallError::EINVAL));
        assert_eq!(validate_mapped_uid(&child_ns, u32::MAX), Ok(()));
        assert_eq!(validate_mapped_gid(&child_ns, u32::MAX), Ok(()));
    }

    #[test]
    fn batch11b_pidfd_getfd_dac_requires_cap_subset_and_same_ns() {
        let cap_net_raw = 1u64 << crate::process::CAP_NET_RAW;
        // Same UID/GID, dumpable, same user_ns, but target holds higher cap_permitted -> deny.
        assert!(
            !ptrace::ptrace_dac_permits(
                false,
                true,
                true,
                true,
                Some(1000),
                Some(1000),
                0,
                Some(1000),
                Some(1000),
                Some(1000),
                Some(1000),
                Some(1000),
                Some(1000),
                cap_net_raw,
            )
            .0
        );
        // Same UID/GID, dumpable, ancestor (not same) user_ns without CAP_SYS_PTRACE -> deny.
        assert!(
            !ptrace::ptrace_dac_permits(
                false,
                true,
                false,
                true,
                Some(1000),
                Some(1000),
                0,
                Some(1000),
                Some(1000),
                Some(1000),
                Some(1000),
                Some(1000),
                Some(1000),
                0,
            )
            .0
        );
        // Same user_ns with matching caps -> allow.
        assert!(
            ptrace::ptrace_dac_permits(
                false,
                true,
                true,
                true,
                Some(1000),
                Some(1000),
                cap_net_raw,
                Some(1000),
                Some(1000),
                Some(1000),
                Some(1000),
                Some(1000),
                Some(1000),
                cap_net_raw,
            )
            .0
        );
    }

    #[cfg(not(feature = "kcov"))]
    #[test]
    fn tier1_shared_epilogue_audits_all_security_relevant_syscalls_on_success_and_error() {
        // Table-driven parity check (#431 audit-2): every syscall in TIER1_BITMAP
        // that `is_security_relevant_syscall` classifies as security-relevant MUST
        // emit an audit record in the Tier-1 shared epilogue on both `Ok(0)` and `Err`,
        // matching the slow path (`syscall_dispatcher_full`).
        let mut checked_relevant = 0usize;
        let must_audit_on_success = [
            164u64, 167, 168, 172, 173, 227, 246, 248, 250, 298, 304, 310, 311, 320, 323, 428, 429,
            430, 431, 432, 433, 442, 444, 446, 460, 463, 466, 467, 469, 472,
        ];
        for nr in 0..512u64 {
            let in_tier1 = (TIER1_BITMAP[(nr as usize) >> 6] & (1u64 << (nr & 63))) != 0;
            if !in_tier1 {
                continue;
            }
            let args = if nr == 302 {
                [0, 0, 0x1000, 0, 0, 0] // mutating prlimit64 (new_limit != NULL)
            } else if nr == 157 {
                [15, 0, 0, 0, 0, 0] // mutating prctl(PR_SET_NAME)
            } else {
                [0; 6]
            };
            let expected_ok = audit::is_security_relevant_syscall(nr, args[0], args[2], 0);
            let emitted_ok = audit_tier1_epilogue(
                nr,
                args,
                1234,
                (1000u64 << 32) | 1000,
                AuditSubject::ROOT_USER_NS_ID,
                &Ok(0),
            );
            assert_eq!(
                emitted_ok, expected_ok,
                "Tier-1 Ok audit mismatch for syscall nr={nr}"
            );
            if expected_ok {
                checked_relevant += 1;
            }
            // Any EPERM/EACCES denial on ANY Tier-1 syscall must be audited.
            assert!(
                audit_tier1_epilogue(
                    nr,
                    [0; 6],
                    1234,
                    (1000u64 << 32) | 1000,
                    AuditSubject::ROOT_USER_NS_ID,
                    &Err(SyscallError::EPERM),
                ),
                "Tier-1 EPERM denial must be audited for syscall nr={nr}"
            );
        }
        assert!(checked_relevant >= must_audit_on_success.len());
        for nr in must_audit_on_success {
            let in_tier1 = (TIER1_BITMAP[(nr as usize) >> 6] & (1u64 << (nr & 63))) != 0;
            assert!(in_tier1, "expected nr={nr} in TIER1_BITMAP");
            assert!(
                audit_tier1_epilogue(nr, [0; 6], 1234, 0, AuditSubject::ROOT_USER_NS_ID, &Ok(0)),
                "previously silent Tier-1 nr={nr} must now audit on Ok(0)"
            );
        }
        // Read-only PR_GET_NAME (157, arg0=16) and read-only prlimit64 (302, arg2=0) remain quiet on Ok(0).
        assert!(!audit_tier1_epilogue(
            157,
            [16, 0, 0, 0, 0, 0],
            1234,
            0,
            AuditSubject::ROOT_USER_NS_ID,
            &Ok(0)
        ));
        assert!(!audit_tier1_epilogue(
            302,
            [0; 6],
            1234,
            0,
            AuditSubject::ROOT_USER_NS_ID,
            &Ok(0)
        ));
        // Tier-0 must never short-circuit any security-relevant syscall before
        // Tier-1 / full-path audit emission runs.
        for nr in 0..TIER0_TABLE_LEN as u64 {
            if TIER0_TAG[nr as usize] != 0 {
                assert!(
                    !audit::is_security_relevant_syscall(nr, 0, 0, 0),
                    "Tier-0 must not bypass auditing for security-relevant syscall nr={nr}"
                );
            }
        }
        // Newly audited Tier-1 and full-path syscalls mask unused caller registers.
        let dirty = [1, 2, 3, 4, 5, 6];
        assert_eq!(mask_audited_syscall_args(57, dirty), [0, 0, 0, 0, 0, 0]); // fork
        assert_eq!(mask_audited_syscall_args(58, dirty), [0, 0, 0, 0, 0, 0]); // vfork
        assert_eq!(mask_audited_syscall_args(59, dirty), [1, 2, 3, 0, 0, 0]); // execve
        assert_eq!(mask_audited_syscall_args(103, dirty), [1, 2, 3, 0, 0, 0]); // syslog
        assert_eq!(mask_audited_syscall_args(172, dirty), [1, 0, 0, 0, 0, 0]); // iopl
        assert_eq!(mask_audited_syscall_args(173, dirty), [1, 2, 3, 0, 0, 0]); // ioperm
        assert_eq!(mask_audited_syscall_args(168, dirty), [1, 0, 0, 0, 0, 0]); // swapoff
        assert_eq!(mask_audited_syscall_args(62, dirty), [1, 2, 0, 0, 0, 0]); // kill
        assert_eq!(mask_audited_syscall_args(90, dirty), [1, 2, 0, 0, 0, 0]); // chmod
        assert_eq!(mask_audited_syscall_args(268, dirty), [1, 2, 3, 0, 0, 0]); // fchmodat
        assert_eq!(mask_audited_syscall_args(452, dirty), [1, 2, 3, 4, 0, 0]); // fchmodat2
        assert_eq!(mask_audited_syscall_args(472, dirty), [1, 0, 0, 0, 0, 0]); // fchroot
        assert_eq!(mask_audited_syscall_args(429, dirty), [1, 2, 3, 4, 5, 0]); // move_mount
        assert_eq!(mask_audited_syscall_args(300, dirty), [1, 2, 0, 0, 0, 0]); // fanotify_init
        assert_eq!(mask_audited_syscall_args(521, dirty), [0, 0, 0, 0, 0, 0]); // kcov_enable
    }

    /// Regression test for #463 (`trace-klog-coverage-6`): enabling built-in
    /// `syscall:sys_enter` (`TP_SYS_ENTER`) must bypass Tier-0 and emit real
    /// `[nr, arg0]` trace records on syscall entry.
    #[test]
    fn sys_enter_tracepoint_emits_on_syscall_entry_and_bypasses_tier0() {
        use core::sync::atomic::{AtomicU64, Ordering};

        static HITS: AtomicU64 = AtomicU64::new(0);
        static LAST_NR: AtomicU64 = AtomicU64::new(u64::MAX);
        static LAST_ARG0: AtomicU64 = AtomicU64::new(u64::MAX);

        fn on_sys_enter(rec: &trace::TraceRecord) {
            LAST_NR.store(rec.args[0], Ordering::Release);
            LAST_ARG0.store(rec.args[1], Ordering::Release);
            // lint-fetch-add: allow (test-only hit counter)
            HITS.fetch_add(1, Ordering::AcqRel);
        }

        let _cpu_ctx = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        HITS.store(0, Ordering::Release);
        LAST_NR.store(u64::MAX, Ordering::Release);
        LAST_ARG0.store(u64::MAX, Ordering::Release);

        struct TpGuard;
        impl Drop for TpGuard {
            fn drop(&mut self) {
                trace::TP_SYS_ENTER.disable();
                trace::TP_SYS_ENTER.clear_callback();
            }
        }
        trace::TP_SYS_ENTER.clear_callback();
        trace::TP_SYS_ENTER
            .install_callback(on_sys_enter)
            .expect("install sys_enter callback");
        let _guard = TpGuard;

        // Disabled by default: helper emits nothing.
        emit_sys_enter_tracepoint(39, 0x1234);
        assert_eq!(HITS.load(Ordering::Acquire), 0);

        // Once enabled, Tier-0 must bail out and syscall dispatch emits [nr, arg0].
        trace::TP_SYS_ENTER.enable();
        #[cfg(not(feature = "kcov"))]
        assert_eq!(try_dispatch_tier0_leaf(219, 0x55aa, 0, 0, 0, 0), None);

        let _ = syscall_dispatcher(219, 0x55aa, 0, 0, 0, 0, 0);
        assert_eq!(HITS.load(Ordering::Acquire), 1);
        assert_eq!(LAST_NR.load(Ordering::Acquire), 219);
        assert_eq!(LAST_ARG0.load(Ordering::Acquire), 0x55aa);
    }

    #[test]
    fn finish_syscall_backfills_ptrace_orig_rax_when_attached_mid_syscall() {
        use crate::process::set_current_pid;

        let _cpu_ctx = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        struct Cleanup {
            saved_pid: Option<ProcessId>,
            pid: ProcessId,
            arc: ProcessArc,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                set_current_pid(self.saved_pid);
                crate::process::dec_active_ptrace_count();
                crate::process::remove_process_for_test(self.pid, &self.arc);
            }
        }

        let [pid] = crate::process::reserve_test_pids::<1>();
        let task = crate::process::Process::try_new_pcb(
            pid,
            1,
            crate::process::ProcessNameSnapshot::from_parts("seize-backfill", ""),
            120,
        )
        .expect("test pcb");
        {
            let mut p = task.lock();
            p.state = ProcessState::Running;
            p.tracer_pid = Some(999);
            p.ptrace_seized = true;
            p.ptrace_orig_rax = 0;
            p.ptrace_syscall_orig_valid = false;
        }
        crate::process::insert_process_for_test(pid, Arc::clone(&task));
        crate::process::inc_active_ptrace_count();
        let _cleanup = Cleanup {
            saved_pid: current_pid(),
            pid,
            arc: Arc::clone(&task),
        };
        set_current_pid(Some(pid));

        // 1. With `entry_proc = Some(...)`: `finish_syscall` backfills
        //    `ptrace_orig_rax` and sets `ptrace_syscall_orig_valid = true`.
        let seq = crate::process::syscall_slow_event_seq();
        let ret = finish_syscall(
            35, // SYS_nanosleep
            &[0; 6],
            pid,
            None,
            None,
            Ok(0),
            true,
            Some(Arc::clone(&task)),
            true,
            seq,
        );
        assert_eq!(ret, 0);
        {
            let p = task.lock();
            assert_eq!(p.ptrace_orig_rax, 35);
            assert!(p.ptrace_syscall_orig_valid);
        }

        // 2. When already valid, `finish_syscall` preserves the existing `ptrace_orig_rax`.
        let seq2 = crate::process::syscall_slow_event_seq();
        let _ = finish_syscall(
            39,
            &[0; 6],
            pid,
            None,
            None,
            Ok(0),
            true,
            Some(Arc::clone(&task)),
            true,
            seq2,
        );
        assert_eq!(task.lock().ptrace_orig_rax, 35);

        // 3. With `entry_proc = None` (fallback via `current_pid()`): backfills too.
        {
            let mut p = task.lock();
            p.ptrace_orig_rax = 0;
            p.ptrace_syscall_orig_valid = false;
        }
        let seq3 = crate::process::syscall_slow_event_seq();
        let _ = finish_syscall(
            34, // SYS_pause
            &[0; 6],
            pid,
            None,
            None,
            Ok(0),
            true,
            None,
            true,
            seq3,
        );
        {
            let p = task.lock();
            assert_eq!(p.ptrace_orig_rax, 34);
            assert!(p.ptrace_syscall_orig_valid);
        }
    }
}
