#![no_std]
#![allow(unused_imports)]
#![allow(clippy::collapsible_if)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::empty_line_after_doc_comments)]
#![allow(unused_variables)]
#![allow(unused_unsafe)]
#![allow(unused_mut)]
#![allow(unreachable_patterns)]
#![allow(dead_code)]
#![allow(clippy::unnecessary_cast)]
#![allow(clippy::doc_lazy_continuation)]
#![allow(clippy::result_unit_err)]
#![allow(clippy::redundant_pattern_matching)]
#![allow(clippy::manual_range_contains)]
#![allow(clippy::manual_div_ceil)]
#![allow(clippy::manual_is_multiple_of)]
#![allow(clippy::question_mark)]
#![allow(clippy::new_without_default)]
#![allow(clippy::manual_flatten)]
#![allow(clippy::field_reassign_with_default)]
#![allow(clippy::unwrap_or_default)]
#![allow(clippy::unnecessary_map_or)]
#![allow(clippy::type_complexity)]
#![allow(clippy::nonminimal_bool)]
#![allow(clippy::needless_borrow)]
#![allow(clippy::match_overlapping_arm)]
#![allow(clippy::manual_saturating_arithmetic)]
#![allow(clippy::manual_range_patterns)]
#![allow(clippy::let_unit_value)]
#![allow(unused_doc_comments)]
#![allow(clippy::explicit_counter_loop)]
#![allow(clippy::doc_overindented_list_items)]
#![allow(clippy::collapsible_else_if)]
#![allow(clippy::assertions_on_constants)]
#![allow(clippy::get_first)]
#![allow(clippy::collapsible_match)]
#![allow(unused_macros)]
#![allow(clippy::string_lit_as_bytes)]
#![feature(abi_x86_interrupt)]
#![feature(negative_impls)]
#![feature(allocator_api)]
extern crate alloc;

// Hosted tests all observe the same simulated CPU 0. Tests that mutate its
// IRQ/soft-progress state and tests that require ordinary task attribution
// must share this lock; the heap-owner slot itself is thread-local.
#[cfg(test)]
pub(crate) static HOSTED_CPU_CONTEXT_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

// The IMA mode is global. The test that changes it and the tests that resolve
// an exec chain, which `Enforce` refuses, take turns.
#[cfg(test)]
pub(crate) static HOSTED_IMA_MODE_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

/// Repeats `attempt` until it returns a value. Hosted tests share the global
/// tables, and code that must not wait gives up when another test holds a lock.
/// A preflight check cannot rule that out, because a writer may come in between.
///
/// Retry only explicit deferrals and attempts that another test has disturbed,
/// never an unexpected result. A defect must still fail every attempt.
#[cfg(test)]
pub(crate) fn retry_hosted_contention<T>(mut attempt: impl FnMut() -> Option<T>) -> T {
    extern crate std;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        if let Some(result) = attempt() {
            return result;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "persistent lock contention in hosted test"
        );
        std::thread::yield_now();
    }
}

// Hosted tests in `wait_key` and `epoll` share global `EPOLL_TABLE`,
// `EPOLL_SUBSCRIBERS`, `POLL_SLOTS_META`, and `NESTED_EPOLL_USED` state,
// including non-blocking `try_read`/`try_lock` contention assertions.
#[cfg(test)]
pub(crate) static HOSTED_WAIT_KEY_EPOLL_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

// 导入 drivers crate，这会自动导入其导出的宏
#[macro_use]
extern crate drivers;

// 导入 klog crate，提供 kprintln!, klog!, klog_always! 宏
#[macro_use]
extern crate klog;

// 导出 vga_buffer 模块中的其他公共函数
pub use drivers::vga_buffer;

// Defense-in-depth: Fail-closed syscall stub generator (R173 Layer 3)
#[macro_use]
pub mod syscall_macros;

pub mod acct;
pub mod binfmt_misc;
pub mod cgroup;
pub mod cgroup_namespace;
pub mod coredump;
pub mod ebpf;
pub mod elf_loader;
pub mod exception_table;
// `fallible_map` was relocated to the `mm` crate (so `net` can use it
// without a `net -> kernel_core` cycle). Re-exported here so existing
// `crate::fallible_map::…` and `kernel_core::fallible_map::…` references keep
// resolving unchanged.
pub use mm::fallible_map;
/// S7: Shared resource accounting ledger (re-exported from `mm`).
pub use mm::resource_ledger;
pub mod bdi_flush;
pub mod epoll;
pub mod evdev;
pub mod event_fd;
pub mod fork;
pub mod fpu;
pub mod fs_context;
pub mod fs_notify;
pub mod fuse_channel;
pub mod hrtimer;
pub mod ipc_namespace;
pub mod ipc_sysv;
pub mod kcompactd;
pub mod kexec;
pub mod khugepaged;
pub mod kstack_flush;
pub mod kswapd;
pub mod kthread;
pub mod livepatch_ops;
#[cfg(feature = "mitigation_probe")]
mod mitigation_probe;
pub mod mount_namespace;
pub mod resource_owner;
pub use mount_namespace::namespace_accounting;
#[cfg(feature = "namespace_probe")]
pub mod namespace_probe;
pub mod net_namespace;
pub mod netlink;
pub mod owner_lock;
pub mod packet_sock;
pub mod pid_namespace;
pub mod poll;
pub mod populate;
pub mod probes;
pub mod process;
pub mod pty;
pub mod quota;
pub mod rcu;
pub mod sched_domain;
pub mod sched_policy;
pub mod scheduler_hook;
pub mod seccomp_notif;
#[cfg(feature = "shared_fault_reentry_probe")]
pub mod shared_fault_reentry_probe;
pub mod signal;
pub mod signal_frame;
pub mod softirq;
pub mod steal_hint;
pub mod swap;
pub mod syscall;
pub mod time;
pub mod time_namespace;
pub mod tty;
pub mod tuntap;
pub mod unix_socket;
pub mod user_namespace;
pub mod user_stack;
pub mod usercopy;
pub mod userfaultfd;
pub mod uts_namespace;
pub mod vdso;
pub mod vma_lock;
pub mod wait_key;
pub mod wait_kick;
pub mod workqueue;

pub use elf_loader::{
    compute_load_bias, load_elf, load_elf_image, load_elf_image_with_interp, parse_elf_interp,
    validate_elf_image, validate_exec_image, vdso_reserved_window, ElfLoadError, ElfLoadResult,
    ExecImage, ExecSetid, INTERP_LOAD_BASE, MAX_DEMAND_ELF_SEGMENT_PAGES,
    MAX_DEMAND_ELF_TOTAL_PAGES, MAX_ELF_INTERP_PATH_LEN, MAX_ELF_SEGMENT_PAGES,
    MAX_ELF_TOTAL_PAGES, MAX_EXEC_IMAGE_BYTES, MAX_FILE_BACKED_EXEC_IMAGE_BYTES, PIE_LOAD_BASE,
    USER_STACK_SIZE, USER_STACK_TOP, VDSO_REGION_SIZE,
};
// M0 #1 (auxv): shared SysV AMD64 initial-user-stack builder, used by both sys_exec
// and the usermode_test boot diagnostic (the real M0 musl gate path).
pub use fork::{
    create_fresh_address_space, create_kpti_user_pml4, free_kpti_user_pml4, sys_fork, ForkError,
    ForkResult, SharedAnonPages, SharedAnonRegion, SharedFaultResult, SharedPage, PAGE_REF_COUNT,
};
pub use process::{
    add_supplementary_group,
    // CLONE_VM sibling detection
    address_space_share_count,
    allocate_kernel_stack,
    // PID Namespace: create process in specific namespace
    create_process_in_namespace,
    current_cgroup_id, // Cgroup ID for resource accounting
    current_cgroup_ns, // Cgroup namespace
    current_credentials,
    current_egid,
    current_euid,
    current_has_cap_rights,
    current_host_egid,                 // host-mapped egid for DAC
    current_host_euid,                 // host-mapped euid for privilege gates
    current_host_supplementary_groups, // host-mapped supplementary groups for DAC
    current_in_host_supplementary_group,
    current_ipc_ns,       // IPC namespace
    current_ipc_ns_id,    // IPC namespace ID for partitioning
    current_is_host_root, // Host identity check
    current_mount_ns,     // Mount namespace
    current_net_ns,       // Network namespace
    current_net_ns_id,    // Network namespace ID for partitioning
    current_pid,
    current_supplementary_groups,
    current_time_ns, // Time namespace
    current_umask,
    current_uts_ns, // UTS namespace
    // Seccomp/Pledge support
    evaluate_seccomp,
    free_address_space,
    free_kernel_stack,
    get_process,
    has_no_new_privs,
    has_seccomp_enabled,
    kernel_stack_slot,
    non_thread_group_vm_share_count,
    // Cpuset callback registration
    register_cpuset_kick_cpus,
    register_cpuset_task_joined,
    register_cpuset_task_left,
    register_ipc_cleanup,
    // KPTI: Per-CPU CR3 update callback registration
    register_kpti_cr3_callback,
    // OOM killer support
    register_oom_callbacks,
    register_robust_futex_cleanup,
    remove_supplementary_group,
    set_current_supplementary_groups,
    set_current_umask,
    // KPTI: Re-sync per-CPU KPTI state after PCB user_memory_space update
    sync_kpti_cr3,
    // Thread group support
    thread_group_size,
    CpusetKickCpusCallback,
    CpusetTaskJoinedCallback,
    CpusetTaskLeftCallback,
    // DAC support
    Credentials,
    FileDescriptor,
    FileOps,
    // Priority Inheritance support
    FutexKey,
    KernelStackError,
    KptiCr3UpdateCallback,
    PreparedFileDescriptor,
    Priority,
    ProcessArc,
    ProcessArcAllocator,
    // Process ID type
    ProcessId,
    ProcessWeak,
    KSTACK_BASE,
    KSTACK_STRIDE,
    MAX_FD,
    NGROUPS_MAX,
};
pub use security::{
    record_bsp_ist_stack_top, register_kpti_bss_guard_predicate, KPTI_USER_ENTRY_STACK_SLOT_BYTES,
    KPTI_USER_ENTRY_STACK_VA_BASE,
};
pub use user_stack::{build_initial_user_stack, StackCreds, UserStackLayout};
// Re-export capability types for convenience
pub use cap::{
    CapEntry, CapError, CapFlags, CapId, CapObject, CapRights, CapTable, EndpointId, NamespaceId,
    Shm, Socket, Timer, DEFAULT_CAP_SLOTS,
};
pub use cpu_local::{current_cpu_id, num_online_cpus, online_cpu_mask, present_cpu_mask, MAX_CPUS};

/// Lock-free check of the current CPU's `need_resched` flag for bounded SMP
/// pre-park adaptive polling in sibling crates (e.g., `ipc::pipe`).
#[inline]
pub fn current_cpu_need_resched() -> bool {
    cpu_local::current_cpu()
        .need_resched
        .load(core::sync::atomic::Ordering::Relaxed)
}
pub use process::{VMA_FLAG_GROWSDOWN, VMA_MADV_DONTDUMP, VMA_MADV_DONTFORK, VMA_MADV_WIPEONFORK};
pub use scheduler_hook::{
    cond_resched, cond_resched_switches, current_tick_delta, current_tick_in_user_mode,
    drain_and_force_reschedule, drain_and_yield_reschedule, drain_requested_soft_progress,
    flush_wake_kicks_or_preempt, force_init_resched_locals, force_reschedule,
    force_reschedule_from_irq, mark_process_deferred_work_ready, on_scheduler_tick,
    on_scheduler_tick_with_mode, on_scheduler_tick_with_mode_and_delta,
    process_deferred_work_ready, register_kernel_gs_assert, register_resched_callback,
    register_soft_progress_callback, register_timer_callback, request_resched_from_irq,
    request_soft_progress_from_irq, request_wake_preempt, reschedule_if_needed,
    reschedule_if_needed_with_post_drain, yield_reschedule, CallbackRegistrationError,
    PreemptDisableGuard, ReschedOrigin,
};
pub use signal::{
    default_action, register_kick_callback, register_resume_callback, send_signal, signal_name,
    PendingSignals, Signal, SignalAction, SignalError,
};
pub use syscall::{
    // U.S2-SLICE-3: canonical LSM-gated cap allocator, error mappers, and LSM
    // subject constructor, shared with the out-of-crate pipe cap-install site
    // (ipc::pipe_create_callback).
    cap_error_to_syscall,
    drain_deferred_stdin_wakes,
    lsm_error_to_syscall,
    lsm_process_ctx_from,
    lsm_process_ctx_from_credentials,
    // Decode mmap region flags to permission string for procfs
    mmap_flags_to_perms,
    prepare_process_cap_allocation_authorized,
    register_fd_close_callback,
    register_fd_read_callback,
    register_fd_write_callback,
    register_futex_callback,
    register_mount_ns_materialize_callback,
    register_mount_ns_materialize_rollback_callback,
    register_pipe_callback,
    register_syscall_frame_callback,
    register_vfs_create_callback,
    register_vfs_lseek_callback,
    register_vfs_open_callback,
    register_vfs_open_with_resolve_callback,
    register_vfs_pread_callback,
    register_vfs_pwrite_callback,
    register_vfs_read_file_at_callback,
    register_vfs_read_file_callback,
    register_vfs_readdir_callback,
    register_vfs_rename_callback,
    register_vfs_stat_callback,
    register_vfs_truncate_callback,
    register_vfs_unlink_callback,
    // test helper
    test_is_mount_ns_callback_registered,
    wake_stdin_waiters,
    AuthorizedCapGrant,
    AuthorizedCapReservation,
    DirEntry,
    FileType,
    SyscallError,
    SyscallFrame,
    VfsStat,
};
pub use time::{current_timestamp_ms, get_ticks, on_timer_tick};
pub use usercopy::{
    compare_exchange_user_u32,
    // Type-safe user pointer API (A.1 Security Hardening)
    copy_from_user,
    // Legacy API (for backward compatibility)
    copy_from_user_safe,
    copy_from_user_slice,
    copy_to_user,
    copy_to_user_safe,
    copy_to_user_slice,
    copy_user_cstring,
    // Export for BSP/AP init to call before interrupts enabled.
    force_init_usercopy_locals,
    is_in_usercopy,
    publish_smap_enabled,
    read_user_u32_atomic,
    read_user_u64_atomic,
    smap_enabled_cached,
    strncpy_from_user,
    try_handle_usercopy_fault,
    write_user_u32_atomic,
    UserAccessGuard,
    UserPtr,
    UserSlice,
    UsercopyError,
    MAX_CSTRING_LEN,
    USER_SPACE_TOP,
};
// RCU (Read-Copy-Update) synchronization primitive
pub use rcu::{
    call_rcu, rcu_quiescent_state, rcu_read_lock, rcu_read_lock_held, rcu_read_unlock,
    synchronize_rcu, try_reserve_callback, RcuBackpressure, RcuCallbackPermit, RcuReadGuard,
    RCU_CALLBACK_CAPACITY, RCU_GENERAL_CALLBACK_CAPACITY, RCU_STACK_CALLBACK_CAPACITY,
};
// PID namespace support
pub use pid_namespace::{
    assign_pid_chain, detach_pid_chain, get_cascade_kill_pids, is_visible_in_namespace,
    owning_namespace, pid_in_namespace, pid_in_owning_namespace, resolve_pid_in_namespace,
    PidNamespace, PidNamespaceArc, PidNamespaceArcAllocator, PidNamespaceError, PidNamespaceFd,
    PidNamespaceMembership, PidNamespaceWeak, MAX_PID_NS_LEVEL, ROOT_PID_NAMESPACE,
};
// Mount namespace support
pub use mount_namespace::{
    clone_namespace as clone_mount_namespace,
    clone_namespace_with_owner as clone_mount_namespace_with_owner, init as init_mount_namespace,
    print_namespace_info as print_mount_namespace_info, MountFlags, MountNamespace,
    MountNamespaceFd, MountNsError, MAX_MNT_NS_LEVEL, ROOT_MNT_NAMESPACE,
};
// UTS namespace support
pub use uts_namespace::{
    clone_uts_namespace, init as init_uts_namespace, root_uts_namespace, UtsNamespace,
    UtsNamespaceFd, UtsNsError, UtsStrings, CLONE_NEWUTS, MAX_UTS_NS_LEVEL, ROOT_UTS_NAMESPACE,
};
// Cgroup namespace support
pub use cgroup_namespace::{
    clone_cgroup_namespace, init as init_cgroup_namespace, root_cgroup_namespace, CgroupNamespace,
    CgroupNamespaceFd, CgroupNsError, CLONE_NEWCGROUP, MAX_CGROUP_NS_LEVEL, ROOT_CGROUP_NAMESPACE,
};
// Time namespace support
pub use time_namespace::{
    clone_time_namespace, init as init_time_namespace, root_time_namespace, TimeNamespace,
    TimeNamespaceFd, TimeNsError, TimeNsOffsets, CLONE_NEWTIME, MAX_TIME_NS_LEVEL,
    ROOT_TIME_NAMESPACE,
};

/// `CLONE_NEWNS` flag for mount namespaces.
pub const CLONE_NEWNS: u64 = 0x0002_0000;
/// `CLONE_NEWPID` flag for PID namespaces.
pub const CLONE_NEWPID: u64 = 0x2000_0000;
/// Canonical synthetic device ID shared by `/proc/<pid>/ns/*` `stat(2)` and
/// `*NamespaceFd::stat()` (`fstat(2)`) so `(st_dev, st_ino)` identity checks
/// match across path-based and fd-based queries.
pub const NSFS_DEV_ID: u64 = 0x6e73_6673;

/// Canonical Linux-style nsfs inode number for `/proc/<pid>/ns/<type>` and
/// `*NamespaceFd::stat()`. Guarantees non-colliding inode numbers across all
/// namespace types and IDs.
pub const fn namespace_proc_ino(ns_type: u64, ns_id: u64) -> u64 {
    const NS_INO_BASE: u64 = 0xF000_0000;
    const NS_INO_STRIDE: u64 = 0x0010_0000;
    let band: u64 = match ns_type {
        CLONE_NEWNS => 0,
        CLONE_NEWUTS => 1,
        CLONE_NEWIPC => 2,
        CLONE_NEWNET => 3,
        CLONE_NEWPID => 4,
        CLONE_NEWCGROUP => 5,
        CLONE_NEWUSER => 6,
        CLONE_NEWTIME => 7,
        _ => 8,
    };
    if ns_id < NS_INO_STRIDE {
        NS_INO_BASE + band * NS_INO_STRIDE + ns_id
    } else {
        (1u64 << 60) | (band << 56) | (ns_id & 0x00FF_FFFF_FFFF_FFFF)
    }
}

/// Shared `VfsStat` builder for open namespace file descriptors (`S_IFREG | 0o444`).
pub const fn namespace_fd_stat(ns_type: u64, ns_id: u64) -> VfsStat {
    VfsStat {
        dev: NSFS_DEV_ID,
        ino: namespace_proc_ino(ns_type, ns_id),
        nlink: 1,
        mode: 0o100444,
        uid: 0,
        gid: 0,
        pad0: 0,
        rdev: 0,
        size: 0,
        blksize: 4096,
        blocks: 0,
        atime_sec: 0,
        atime_nsec: 0,
        mtime_sec: 0,
        mtime_nsec: 0,
        ctime_sec: 0,
        ctime_nsec: 0,
        unused0: 0,
        unused1: 0,
        unused2: 0,
    }
}
// IPC namespace support
pub use ipc_namespace::{
    clone_ipc_namespace, init as init_ipc_namespace, print_ipc_namespace_info,
    test_is_ipc_ns_initialized, IpcNamespace, IpcNamespaceFd, IpcNsError, CLONE_NEWIPC,
    MAX_IPC_NS_LEVEL, ROOT_IPC_NAMESPACE,
};
// Network namespace support
pub use net_namespace::{
    clone_net_namespace, init as init_net_namespace, move_device as move_net_device,
    net_ns_owns_device, print_net_namespace_info, test_is_net_ns_initialized, NetConfigError,
    NetNamespace, NetNamespaceFd, NetNsError, CLONE_NEWNET, MAX_NET_NS_LEVEL, ROOT_NET_NAMESPACE,
};
// User namespace support
pub use user_namespace::{
    clone_user_namespace, clone_user_namespace_with_owner,
    clone_user_namespace_with_owner_and_nproc, init as init_user_namespace,
    print_user_namespace_info, root_user_namespace, user_ns_count, UidGidMapping, UserNamespace,
    UserNamespaceFd, UserNsError, CLONE_NEWUSER, MAX_MAPPINGS, MAX_USER_NS_LEVEL,
    ROOT_USER_NAMESPACE,
};

// Cgroup v2 support
pub use cgroup::{
    account_cpu_time,
    // IO throttling (io.max) enforcement
    acquire_io_lease,
    acquire_io_lease_current,
    acquire_io_lease_current_for_device,
    cgroup_count,
    // CPU quota (cpu.max) + cpuacct enforcement
    charge_cgroup_exec,
    charge_cpu_quota,
    charge_io,
    charge_io_for_device,
    check_cpu_quota_eligibility_for_cpu,
    check_fork_allowed,
    check_memory_allowed,
    cpu_quota_is_throttled,
    create_cgroup,
    delegate_cgroup,
    delete_cgroup,
    effective_cpu_weight_scale,
    get_effective_cpu_weight,
    // Replaced update_memory_usage with read-only get_memory_usage
    get_memory_usage,
    has_deferred_nonblocking_io_throttle,
    in_nonblocking_io_throttle_scope,
    init as init_cgroup,
    lookup_cgroup,
    migrate_task,
    note_nonblocking_io_throttle_user_range,
    poll_throttle_replenishment,
    record_io_completion,
    record_io_discard,
    root_cgroup,
    sleep_deferred_io_throttle_outside_locks,
    try_acquire_io_lease_nonblocking,
    try_acquire_io_lease_nonblocking_current_for_device,
    try_acquire_io_lease_nonblocking_for_device,
    try_charge_memory,
    uncharge_memory,
    wait_for_io_window,
    AsyncIoReservation,
    AsyncIoStep,
    CgroupArc,
    CgroupArcAllocator,
    CgroupControllers,
    CgroupError,
    CgroupId,
    CgroupLimits,
    CgroupNode,
    CgroupStats,
    CgroupStatsSnapshot,
    CgroupWeak,
    CpuQuotaEligibility,
    CpuQuotaStatus,
    DeferredNestedIoThrottle,
    IoChargeLease,
    IoDeviceKey,
    IoDeviceLimitSnapshot,
    IoDeviceStatEntry,
    IoDirection,
    IoThrottleStatus,
    NonBlockingIoThrottleGuard,
    PreAdmittedIoScopeGuard,
    SuspendPreAdmittedIoGuard,
    CGROUP_REGISTRY,
    MAX_CGROUPS,
    MAX_CGROUP_DEPTH,
    ROOT_CGROUP,
};

// ============================================================================
// LSM Context Provider Adapters
// ============================================================================

/// Adapter: Get current PID for LSM
fn lsm_get_pid() -> Option<lsm::ProcessId> {
    current_pid()
}

/// G8: Adapter: current thread-group id for LSM subjects
fn lsm_get_tgid() -> Option<lsm::ProcessId> {
    process::current_tgid()
}

/// Adapter: Get current credentials for LSM
fn lsm_get_credentials() -> Option<lsm::Credentials> {
    current_credentials().map(|c| lsm::Credentials {
        uid: c.uid,
        gid: c.gid,
        euid: c.euid,
        egid: c.egid,
    })
}

/// Adapter: Get current subject (pid, tgid, credentials, host audit IDs) in one PCB lock for LSM
fn lsm_get_subject() -> Option<lsm::SubjectSnapshot> {
    process::current_subject_snapshot().map(|s| lsm::SubjectSnapshot {
        pid: s.pid,
        tgid: s.tgid,
        uid: s.creds.uid,
        gid: s.creds.gid,
        euid: s.creds.euid,
        egid: s.creds.egid,
        audit_uid: s.audit_uid,
        audit_gid: s.audit_gid,
        user_ns_id: s.user_ns_id,
    })
}

/// Adapter: Get current ticks for LSM
fn lsm_get_ticks() -> u64 {
    get_ticks()
}

pub(crate) fn register_lsm_providers() {
    lsm::register_context_provider(lsm_get_pid, lsm_get_credentials, lsm_get_ticks);
    lsm::register_tgid_provider(lsm_get_tgid);
    lsm::register_subject_provider(lsm_get_subject);
    lsm::register_audit_subject_provider(process::audit_ids_for_pid);
}

pub fn init() {
    process::init(); // 必须最先初始化，确保 BOOT_CR3 被缓存
    time::init();

    // Register LSM context providers (must be after process::init)
    register_lsm_providers();

    // Register seccomp current-process evaluation callbacks
    // This bridges the seccomp module to the process module for filter evaluation
    seccomp::register_current_hooks(evaluate_seccomp, has_seccomp_enabled);

    // Register socket wait hooks for blocking recv support
    // Must be after process::init since it needs process management
    syscall::register_socket_hooks();

    // Register the per-cgroup ephemeral-port budget hooks (net -> cgroup
    // upcall). Must be after process::init + cgroup registry init; precedes
    // userspace, so any non-zero cgroup charge always sees a registered hook.
    syscall::register_cgroup_port_hooks();
    syscall::register_bpf_net_hooks();

    // Register the TX device-ownership hooks (net ->
    // net_namespace upcall). Must precede userspace so no child netns can ever
    // transmit against an unregistered gate (which admits only the root ns).
    syscall::register_netns_device_hooks();

    // Register built-in Linux-compatible softirq vectors before enabling deferred work.
    softirq::register_default_softirqs();

    // Register socket timeout checker as timer callback
    scheduler_hook::register_timer_callback(syscall::check_socket_timeouts)
        .expect("socket timeout timer callback slots exhausted");

    // Both registrations use the same initial-namespace read policy.
    audit::register_snapshot_authorizer(|| {
        process::current_audit_authorization(process::HostOperation::ReadAudit)
    });

    // Register OOM killer callbacks (must be after mm initialization)
    process::register_oom_callbacks();

    // Initialize cgroup v2 subsystem
    cgroup::init();

    klog_always!("Kernel core module initialized");
}

// ============================================================================
// Platform Sysfs Callback Registry (arch::power, arch::hotplug, arch::cet)
// ============================================================================

/// Cross-crate platform callbacks registered at boot by the top-level `kernel` crate
/// so `vfs::sysfs` can query/control `arch::power` and `arch::hotplug` without cyclic deps.
#[derive(Clone, Copy)]
pub struct PlatformSysfsHooks {
    pub get_pstate_governor: fn() -> &'static str,
    pub set_pstate_governor: fn(&str) -> Result<(), ()>,
    pub current_freq_khz: fn() -> u32,
    pub s3_supported: fn() -> bool,
    pub cpu_is_online: fn(usize) -> bool,
    pub cpu_up: fn(usize) -> Result<(), ()>,
    pub cpu_down: fn(usize) -> Result<(), ()>,
    pub cet_summary: fn() -> (bool, bool, bool),
}

static PLATFORM_SYSFS_HOOKS: spin::RwLock<Option<PlatformSysfsHooks>> = spin::RwLock::new(None);

/// Register arch-backed power/hotplug/CET hooks for `sysfs` & `procfs`.
pub fn register_platform_sysfs_hooks(hooks: PlatformSysfsHooks) {
    *PLATFORM_SYSFS_HOOKS.write() = Some(hooks);
}

/// Snapshot registered platform sysfs hooks (or `None` in early boot / standalone tests).
pub fn platform_sysfs_hooks() -> Option<PlatformSysfsHooks> {
    *PLATFORM_SYSFS_HOOKS.read()
}

/// Re-export durable audit sink read error so `vfs::sysfs` can map rotation
/// eviction (`Evicted` -> `FsError::Overflow`) without a direct `audit` crate dep.
pub use audit::durable_sink::AuditSinkReadError;

/// Snapshot global durable audit sink telemetry for `sysfs` (`/sys/kernel/audit_sink`).
pub fn durable_audit_sink_stats() -> Option<audit::durable_sink::AuditSinkStats> {
    audit::durable_sink::global_durable_sink_stats()
}

/// Snapshot the monotonic starting byte offset of the global staged audit
/// sink's oldest retained segment for `/sys/kernel/audit_sink_log` open handles.
pub fn durable_audit_sink_base_offset() -> Option<u64> {
    audit::durable_sink::global_durable_sink_base_offset()
}

/// Read retained 256-byte `AUDT`/`AGAP` frames from the global staged audit
/// sink at monotonic stream offset `abs_offset` for `/sys/kernel/audit_sink_log`
/// (gated on initial-user-namespace root + `CAP_AUDIT_READ` + `CAP_AUDIT_CONTROL` in `sysfs`).
pub fn read_durable_audit_sink_at(
    abs_offset: u64,
    dst: &mut [u8],
) -> Result<usize, AuditSinkReadError> {
    audit::durable_sink::read_global_durable_sink(abs_offset, dst)
}

/// Test-only helper enabling the default rotating global durable audit sink
/// so hosted VFS `sysfs` tests can exercise `/sys/kernel/audit_sink_log`.
#[cfg(feature = "host_harness")]
pub fn enable_durable_audit_sink_for_test() {
    audit::durable_sink::enable_default_durable_sink();
}

/// Test-only helper writing one authenticated 256-byte `AGAP` frame into the
/// global durable audit sink for rotation/overflow tests in hosted `vfs`.
#[cfg(feature = "host_harness")]
pub fn record_durable_audit_gap_for_test(first_missing_id: u64, last_missing_id: u64) -> bool {
    audit::durable_sink::record_gap_if_enabled(first_missing_id, last_missing_id, [0xA5; 32])
        == audit::durable_sink::DurableExportOutcome::Exported
}
