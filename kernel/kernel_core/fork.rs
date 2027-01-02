//! Fork系统调用实现
//!
//! 实现完整的进程复制功能，包含写时复制(COW)机制

use crate::process::{
    current_pid, free_address_space, free_kernel_stack, get_process, FileDescriptor, ProcessArc,
    ProcessId,
};
use alloc::sync::Arc;
use alloc::vec::Vec;
#[cfg(feature = "syscall_test")]
use core::sync::atomic::AtomicBool;
use core::sync::atomic::{AtomicU32, Ordering};
use mm::memory::FrameAllocator;
use mm::page_table::{with_as_pt_lock, with_kernel_pt_lock};
use mm::{try_reserve_heap, vec_charge_bytes, AdmittedMap, HeapClass};
use spin::Mutex;
// Observability: Watchdog handle type for cleanup_partial_child
use trace::watchdog::{unregister_watchdog, WatchdogHandle};
use x86_64::{
    registers::control::Cr3,
    structures::paging::{
        page_table::PageTableEntry, Page, PageTable, PageTableFlags, PhysFrame, Size4KiB,
    },
    PhysAddr, VirtAddr,
};

/// Fork系统调用的结果
pub enum ForkResult {
    /// 父进程返回值：子进程的PID
    Parent(ProcessId),
    /// 子进程返回值：0
    Child,
    /// 错误
    Error(ForkError),
}

/// Fork错误类型
#[derive(Debug, Clone, Copy)]
pub enum ForkError {
    /// 没有当前进程
    NoCurrentProcess,
    /// 无法获取进程信息
    ProcessNotFound,
    /// 内存分配失败
    MemoryAllocationFailed,
    /// 页表复制失败
    PageTableCopyFailed,
    /// 子进程创建失败（内核栈分配等）
    ProcessCreationFailed,
    /// Cgroup pids.max limit exceeded
    CgroupPidsLimitExceeded,
    /// Per-(user_ns, uid) RLIMIT_NPROC limit exceeded (`EAGAIN`)
    NprocLimitExceeded,
    /// Cgroup files.max limit exceeded — the child's inherited fd count
    /// would exceed the cgroup's FD budget. Mapped to EAGAIN (fork(2) must never
    /// return EMFILE), matching the pids.max behavior.
    CgroupFilesLimitExceeded,
    /// mmap_regions contains in-flight PENDING_MAP/PENDING_UNMAP entries;
    /// fork must be retried after the concurrent mmap/munmap completes.
    MmapTransientState,
    /// The forking task's live user frame carries a
    /// non-user-canonical rsp/rip, so the child context it would seed cannot
    /// pass `switch_to_user`'s canonicality guard. Building it anyway would let
    /// unprivileged code turn `fork()` into a Ring-0 `#UD` kernel panic, so the
    /// fork fails closed instead (mapped to EFAULT — the user supplied the bad
    /// address). Mirrors the `sys_clone` fail-closed precedent for an
    /// unusable parent frame.
    InvalidUserFrame,
    /// A credential writer has closed reader admission; retry after it commits.
    CredentialBusy,
    /// LSM rejected the prospective child during PREPARE.
    SecurityDenied,
    /// The child's PID namespace membership cannot be represented to
    /// the parent; fail before parent PTE commit.
    NamespaceTranslationFailed,
    /// The scheduler could not reserve an exact pre-COW queue slot.
    SchedulerAdmissionFailed,
    /// `CLONE_CHILD_SETTID` target address is unmapped, read-only, or
    /// ineligible for child-space TID publication.
    InvalidChildTid,
    /// `CLONE_PARENT` invoked by init (PID 1) or with no valid parent process.
    InvalidCloneParent,
    /// `CLONE_INTO_CGROUP` target cgroup was deleted or does not exist.
    CgroupNotFound,
    /// Calling parent received a fatal kill signal before child commit (`EINTR`).
    ParentKilled,
    /// Target cgroup had an active `cgroup.kill` that did not drain within the
    /// bounded attach-serialization spin budget (`EAGAIN`).
    CgroupKilled,
    /// `clone3(set_tid)` requested a PID that is already in use.
    PidAlreadyExists,
    /// `clone3(set_tid)` requested an invalid or out-of-range PID.
    InvalidPid,
    /// `CLONE_PIDFD` could not allocate an FD slot in the parent (`EMFILE`).
    FdTableFull,
}

/// Full optional clone configuration for non-`CLONE_VM` `clone(2)` / `clone3(2)`
/// callers (container runtimes such as `crun` / `runc` / `unshare -f` creating
/// isolated namespaces with an independent COW address space and optional stack).
pub(crate) struct ForkCloneConfig {
    pub tid: ForkChildTidConfig,
    /// Full raw `clone(2)`/`clone3(2)` flags word (default `SIGCHLD = 17` for `fork()`),
    /// used to classify `PTRACE_EVENT_{FORK,CLONE}`, `CLONE_PTRACE`, and `CLONE_UNTRACED`.
    pub clone_flags: u64,
    /// Optional non-zero alternate user stack top (`clone(..., stack)`).
    pub stack_top: u64,
    /// When `CLONE_PARENT` is set, make the child a sibling of the caller
    /// (sharing `parent.ppid`) instead of a direct child of the caller.
    pub clone_parent: bool,
    /// When `CLONE_CLEAR_SIGHAND` is set, reset all caught signal handlers to
    /// `SIG_DFL` in the child while preserving `SIG_IGN`.
    pub clear_sighand: bool,
    /// When `CLONE_INTO_CGROUP` is set, attach the child directly into this
    /// target cgroup (instead of inheriting `parent.cgroup_id`).
    pub into_cgroup_id: Option<crate::cgroup::CgroupId>,
    /// Authorization snapshot `(host_euid, is_host_root, has_cap_admin)` used to
    /// re-validate `authorize_cgroup_migrate` under the held `parent` PCB lock.
    pub into_cgroup_auth: (Option<u32>, bool, bool),
    /// When `CLONE_PIDFD` is set, write a newly allocated `O_CLOEXEC` pidfd
    /// referencing the child to this user address before scheduling the child.
    pub pidfd_user_ptr: u64,
    /// Optional `clone3(set_tid)` requested PIDs ordered from innermost
    /// namespace (`set_tid[0]`) to outermost (`set_tid[set_tid_len - 1]`).
    pub set_tid: [ProcessId; crate::pid_namespace::MAX_PID_NS_LEVEL as usize + 1],
    pub set_tid_len: usize,
    /// When `CLONE_PARENT_SETTID` is set on a non-`CLONE_VM` clone, write the
    /// child's parent-view TID to this user address BEFORE making the child
    /// runnable, rolling back with `EFAULT` on copy failure.
    pub parent_set_tid: u64,
    pub new_pid_ns: Option<crate::pid_namespace::PidNamespaceArc>,
    pub new_mount_ns: Option<Arc<crate::mount_namespace::MountNamespace>>,
    pub new_mount_fs_state: Option<(crate::fs_context::FsContextState, u16)>,
    pub new_ipc_ns: Option<Arc<crate::ipc_namespace::IpcNamespace>>,
    pub new_uts_ns: Option<Arc<crate::uts_namespace::UtsNamespace>>,
    pub new_cgroup_ns: Option<Arc<crate::cgroup_namespace::CgroupNamespace>>,
    pub new_net_ns: Option<Arc<crate::net_namespace::NetNamespace>>,
    pub new_user_ns: Option<Arc<crate::user_namespace::UserNamespace>>,
    /// Parent credential generation observed when `new_user_ns` was created,
    /// so `fork` verifies creator metadata and child credentials match.
    pub new_user_ns_cred_gen: Option<u64>,
    /// Parent `ThreadGroup::nproc.limit_epoch` observed when `new_user_ns`
    /// recorded `parent_nproc_limit`, so `fork` rejects with `EAGAIN` if a
    /// sibling updated `RLIMIT_NPROC` before standalone admission.
    pub new_user_ns_limit_epoch: Option<u64>,
}

impl Default for ForkCloneConfig {
    fn default() -> Self {
        Self {
            tid: ForkChildTidConfig::default(),
            clone_flags: crate::signal::Signal::SIGCHLD.as_u8() as u64,
            stack_top: 0,
            clone_parent: false,
            clear_sighand: false,
            into_cgroup_id: None,
            into_cgroup_auth: (None, false, false),
            pidfd_user_ptr: 0,
            set_tid: [0; crate::pid_namespace::MAX_PID_NS_LEVEL as usize + 1],
            set_tid_len: 0,
            parent_set_tid: 0,
            new_pid_ns: None,
            new_mount_ns: None,
            new_mount_fs_state: None,
            new_ipc_ns: None,
            new_uts_ns: None,
            new_cgroup_ns: None,
            new_net_ns: None,
            new_user_ns: None,
            new_user_ns_cred_gen: None,
            new_user_ns_limit_epoch: None,
        }
    }
}

/// Optional TID-address setup for non-`CLONE_VM` `clone(2)` / `clone3(2)` calls
/// (notably glibc `_Fork()` / `fork()`, which passes
/// `CLONE_CHILD_SETTID | CLONE_CHILD_CLEARTID | SIGCHLD`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ForkChildTidConfig {
    /// Non-zero when `CLONE_CHILD_SETTID` is set: write the child's own
    /// namespace-local TID into the child's address space before scheduling it.
    pub set_child_tid: u64,
    /// Non-zero when `CLONE_CHILD_CLEARTID` is set: record `clear_child_tid`
    /// on the child PCB so exit clears the word and wakes a futex waiter.
    pub clear_child_tid: u64,
    /// Signal sent to parent when this child exits (`clone` flags low byte;
    /// default `SIGCHLD = 17`, `0` = no exit signal / `__WCLONE` child).
    pub exit_signal: u8,
}

impl Default for ForkChildTidConfig {
    fn default() -> Self {
        Self {
            set_child_tid: 0,
            clear_child_tid: 0,
            exit_signal: crate::signal::Signal::SIGCHLD.as_u8(),
        }
    }
}

/// shared-MM transaction reservation spanning metadata snapshot
/// through the parent-PTE COW commit.  Mutators observe `fork_in_progress`
/// before arming their own transient state; Drop closes every error path.
struct ForkMmReservation {
    mm: Arc<crate::process::MmLock>,
}

impl ForkMmReservation {
    fn try_acquire(mm: &Arc<crate::process::MmLock>) -> Result<Self, ForkError> {
        {
            let mut state = mm.lock();
            if state.fork_in_progress
                || state.fork_inhibit > 0
                || state.swap_out_in_progress
                || state
                    .mmap_regions
                    .values()
                    .any(|entry: &crate::syscall::MmapEntry| entry.has_transient())
                || state.brk_in_progress
                || state.stack_grow_in_progress
            {
                return Err(ForkError::MmapTransientState);
            }
            state.fork_in_progress = true;
        }
        Ok(Self { mm: Arc::clone(mm) })
    }

    fn acquire_waiting(mm: Arc<crate::process::MmLock>) -> Result<Self, ForkError> {
        // Fast path: uncontended fork avoids raising/clearing `fork_waiters`.
        match Self::try_acquire(&mm) {
            Ok(resv) => return Ok(resv),
            Err(ForkError::MmapTransientState) => {}
            Err(err) => return Err(err),
        }

        // Writer-preference waiter guard: while armed, new top-level
        // `ForkInhibitGuard` acquisitions yield so sustained concurrent MM
        // syscalls cannot starve `fork()` into `EAGAIN`.
        struct ForkWaiterGuard(Arc<crate::process::MmLock>);
        impl Drop for ForkWaiterGuard {
            fn drop(&mut self) {
                let mut state = self.0.lock();
                state.fork_waiters = state.fork_waiters.saturating_sub(1);
            }
        }
        {
            let mut state = mm.lock();
            state.fork_waiters = state.fork_waiters.saturating_add(1);
        }
        let _waiter_guard = ForkWaiterGuard(Arc::clone(&mm));

        // Yield outside `parent_process` / `mm` locks so concurrent `CLONE_VM`
        // MM syscalls holding `fork_inhibit` or transient VMA state can drain
        // cleanly without failing `fork()` with spurious `EAGAIN`.
        const MAX_WAIT_MS: u64 = 1_000;
        const FALLBACK_MAX_SPINS: usize = 200_000;
        let start_ms = crate::time::current_timestamp_ms();
        #[cfg(test)]
        let start_instant = {
            extern crate std;
            std::time::Instant::now()
        };
        let mut spins: usize = 0;
        loop {
            match Self::try_acquire(&mm) {
                Ok(resv) => return Ok(resv),
                Err(ForkError::MmapTransientState) => {
                    if let Some(pid) = crate::process::current_pid() {
                        if crate::process::is_pending_irq_kill(pid) {
                            return Err(ForkError::MmapTransientState);
                        }
                    }
                    let now_ms = crate::time::current_timestamp_ms();
                    let timed_out = if now_ms != start_ms {
                        now_ms.saturating_sub(start_ms) >= MAX_WAIT_MS
                    } else {
                        #[cfg(test)]
                        {
                            extern crate std;
                            start_instant.elapsed() >= std::time::Duration::from_millis(MAX_WAIT_MS)
                        }
                        #[cfg(not(test))]
                        {
                            spins >= FALLBACK_MAX_SPINS
                        }
                    };
                    if timed_out {
                        return Err(ForkError::MmapTransientState);
                    }
                    spins = spins.saturating_add(1);
                    crate::scheduler_hook::force_reschedule();
                    #[cfg(test)]
                    {
                        extern crate std;
                        std::thread::yield_now();
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }
}

// An overflow fallback cannot prove absence using a PID snapshot if a
// child inherited an alias and its parent unmapped it during the walk.
static FILE_FORK_EPOCH: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

const FAULT_SHARED_SHARDS: usize = 64;
struct FaultSharedShard {
    compact_gen: u64,
    entries: alloc::vec::Vec<(u64, crate::process::SharedFilePagesWeak)>,
}

impl FaultSharedShard {
    const fn new() -> Self {
        Self {
            compact_gen: 0,
            entries: alloc::vec::Vec::new(),
        }
    }

    fn prune_dead(&mut self) {
        let before = self.entries.len();
        self.entries.retain(|(_, w)| w.strong_count() > 0);
        if self.entries.len() != before {
            self.compact_gen = self.compact_gen.wrapping_add(1);
        }
    }
}

static FAULT_SHARED_MAPPINGS: [spin::Mutex<FaultSharedShard>; FAULT_SHARED_SHARDS] =
    [const { spin::Mutex::new(FaultSharedShard::new()) }; FAULT_SHARED_SHARDS];

pub(crate) fn register_fault_shared_pages(
    pages: &crate::process::SharedFilePagesArc,
    cache_id: u64,
) -> Result<(), ()> {
    if cache_id == 0 {
        return Ok(());
    }
    if pages.registered_cache_id.load(Ordering::Acquire) == cache_id {
        return Ok(());
    }
    let shard = &FAULT_SHARED_MAPPINGS[(cache_id as usize) & (FAULT_SHARED_SHARDS - 1)];
    let mut state = shard.lock();
    state.prune_dead();
    let weak = Arc::downgrade(pages);
    if !state
        .entries
        .iter()
        .any(|(id, w)| *id == cache_id && alloc::sync::Weak::ptr_eq(w, &weak))
    {
        state.entries.try_reserve(1).map_err(|_| ())?;
        state.entries.push((cache_id, weak));
    }
    pages.registered_cache_id.store(cache_id, Ordering::Release);
    Ok(())
}

pub(crate) fn unregister_fault_shared_pages(cache_id: u64) {
    if cache_id == 0 {
        return;
    }
    let shard = &FAULT_SHARED_MAPPINGS[(cache_id as usize) & (FAULT_SHARED_SHARDS - 1)];
    shard.lock().prune_dead();
}

/// Visit every live `SharedFilePages` registered for `cache_id` using a
/// fixed stack batch so Phase-2 discard never requires heap allocation.
/// Returns `false` if the shard compacted concurrently so the caller restarts
/// without skipping shifted entries.
fn for_each_fault_shared_pages(
    cache_id: u64,
    mut f: impl FnMut(&crate::process::SharedFilePagesArc),
) -> bool {
    if cache_id == 0 {
        return true;
    }
    let shard = &FAULT_SHARED_MAPPINGS[(cache_id as usize) & (FAULT_SHARED_SHARDS - 1)];
    let mut cursor = 0usize;
    let mut walk_gen = 0u64;
    loop {
        let mut batch: [Option<crate::process::SharedFilePagesArc>; 8] =
            core::array::from_fn(|_| None);
        let mut batch_len = 0usize;
        {
            let mut state = shard.lock();
            if cursor == 0 {
                state.prune_dead();
                walk_gen = state.compact_gen;
            } else if state.compact_gen != walk_gen {
                return false;
            }
            while cursor < state.entries.len() && batch_len < batch.len() {
                let (id, w) = &state.entries[cursor];
                cursor += 1;
                if *id == cache_id {
                    if let Some(strong) = w.upgrade() {
                        batch[batch_len] = Some(strong);
                        batch_len += 1;
                    }
                }
            }
        }
        if batch_len == 0 {
            break;
        }
        for sfp in batch[..batch_len].iter().flatten() {
            f(sfp);
        }
    }
    true
}

impl Drop for ForkMmReservation {
    fn drop(&mut self) {
        let mut mm = self.mm.lock();
        if !mm.file_regions.is_empty() {
            // lint-fetch-add: allow (snapshot invalidation sequence)
            FILE_FORK_EPOCH.fetch_add(1, Ordering::Release);
        }
        mm.fork_in_progress = false;
    }
}

/// PREPARE-phase cgroup reservations.  Until `commit`, dropping the guard
/// returns every acquired charge, including errors from later page-table/KPTI
/// preparation.  The type makes it impossible to add a new `?` before COW
/// commit without also inheriting exact rollback.
struct ForkChargeGuard {
    cgroup_id: crate::cgroup::CgroupId,
    fd_count: u64,
    memory_bytes: u64,
    swap_bytes: u64,
    committed: bool,
}

impl ForkChargeGuard {
    fn new(cgroup_id: crate::cgroup::CgroupId) -> Self {
        Self {
            cgroup_id,
            fd_count: 0,
            memory_bytes: 0,
            swap_bytes: 0,
            committed: false,
        }
    }

    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for ForkChargeGuard {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        crate::cgroup::uncharge_swap(self.cgroup_id, self.swap_bytes);
        if self.memory_bytes != 0 {
            crate::cgroup::uncharge_memory(self.cgroup_id, self.memory_bytes);
        }
        if self.fd_count != 0 {
            crate::cgroup::uncharge_fds(self.cgroup_id, self.fd_count);
        }
    }
}

/// 执行fork系统调用
///
/// 创建当前进程的完整副本，包括：
/// - 进程控制块（PCB）
/// - CPU上下文
/// - 内存空间（使用写时复制COW）
/// - 文件描述符表
///
/// # 返回值
///
/// - 成功：返回 `(全局子 PID, 父命名空间可见 PID)`
/// - 子进程：返回0
/// - 错误：返回错误码
pub fn sys_fork() -> Result<(ProcessId, ProcessId), ForkError> {
    let current = current_pid().ok_or(ForkError::NoCurrentProcess)?;
    let parent_process = get_process(current).ok_or(ForkError::ProcessNotFound)?;
    sys_fork_with_parent(parent_process)
}

/// Fast path for `syscall_dispatcher` which already resolved `parent_process`
/// at syscall entry, avoiding a second `PROCESS_TABLE` lock acquisition.
pub(crate) fn sys_fork_with_parent(
    parent_process: ProcessArc,
) -> Result<(ProcessId, ProcessId), ForkError> {
    sys_fork_with_parent_and_tid(parent_process, ForkChildTidConfig::default())
}

pub(crate) fn sys_fork_with_parent_ex(
    parent_process: ProcessArc,
) -> Result<
    (
        ProcessId,
        ProcessId,
        Option<crate::syscall::ptrace::ClonePtracePlan>,
    ),
    ForkError,
> {
    sys_fork_with_parent_and_clone_config_ex(parent_process, ForkCloneConfig::default())
}

/// Fork with optional `CLONE_CHILD_SETTID` / `CLONE_CHILD_CLEARTID` setup for
/// non-`CLONE_VM` `clone(2)` / `clone3(2)` callers (e.g. glibc `fork()`).
pub(crate) fn sys_fork_with_parent_and_tid(
    parent_process: ProcessArc,
    tid_config: ForkChildTidConfig,
) -> Result<(ProcessId, ProcessId), ForkError> {
    sys_fork_with_parent_and_clone_config(
        parent_process,
        ForkCloneConfig {
            tid: tid_config,
            clone_flags: tid_config.exit_signal as u64,
            ..Default::default()
        },
    )
}

pub(crate) fn sys_fork_with_parent_and_tid_ex(
    parent_process: ProcessArc,
    tid_config: ForkChildTidConfig,
    clone_flags: u64,
) -> Result<
    (
        ProcessId,
        ProcessId,
        Option<crate::syscall::ptrace::ClonePtracePlan>,
    ),
    ForkError,
> {
    sys_fork_with_parent_and_clone_config_ex(
        parent_process,
        ForkCloneConfig {
            tid: tid_config,
            clone_flags,
            ..Default::default()
        },
    )
}

/// Apply `CLONE_NEWUSER` DAC inheritance and full child-namespace capability
/// grants to `child_credentials` before `create_child_process` publishes them.
fn prepare_fork_child_credentials_for_user_ns(
    child_credentials: &mut crate::process::Credentials,
    parent_user_ns: &Arc<crate::user_namespace::UserNamespace>,
    creating_new_user_ns: bool,
) {
    if creating_new_user_ns {
        child_credentials.inherit_dac_ids(parent_user_ns);
        child_credentials.grant_new_user_ns_caps();
    }
}

/// Fork with optional namespace creation (`CLONE_NEW*`), alternate user stack,
/// and child TID publication for non-`CLONE_VM` `clone(2)` / `clone3(2)`.
pub(crate) fn sys_fork_with_parent_and_clone_config(
    parent_process: ProcessArc,
    clone_config: ForkCloneConfig,
) -> Result<(ProcessId, ProcessId), ForkError> {
    sys_fork_with_parent_and_clone_config_ex(parent_process, clone_config)
        .map(|(child_pid, parent_view_pid, _plan)| (child_pid, parent_view_pid))
}

pub(crate) fn sys_fork_with_parent_and_clone_config_ex(
    parent_process: ProcessArc,
    mut clone_config: ForkCloneConfig,
) -> Result<
    (
        ProcessId,
        ProcessId,
        Option<crate::syscall::ptrace::ClonePtracePlan>,
    ),
    ForkError,
> {
    // On-demand syscall FPU materialization: snapshot live hardware FPU into
    // this task's syscall stack slot BEFORE acquiring any PCB lock so `#NM`
    // lazy FPU) can settle ownership cleanly without lock contention.
    crate::syscall::materialize_current_syscall_fpu();

    // Check cgroup pids.max limit and capture parent metadata + namespaces in ONE lock
    // acquisition before creating any resources, then release before create_child_process.
    let (
        parent_root,
        parent_pid,
        parent_tgid,
        parent_prio,
        child_name,
        parent_ns,
        parent_exe,
        parent_mm,
        parent_creds_arc,
        parent_thread_group,
        parent_user_ns,
        child_allowed_cpus,
        child_cpuset_id,
    ) = {
        let parent = parent_process.lock();
        // N-2: Reject fork() / non-CLONE_VM clone() while a seccomp TSYNC
        // installation is in progress on this thread group so a sibling cannot
        // spawn an unfiltered child inside the install window.
        if parent.seccomp_installing || parent.thread_group.is_seccomp_installing() {
            return Err(ForkError::CredentialBusy);
        }
        if clone_config.clone_parent {
            let owning_entry = parent.pid_ns_chain.last();
            let is_ns_init = owning_entry.is_some_and(|m| m.pid == 1);
            let pid_ns_unshared =
                !owning_entry.is_some_and(|m| Arc::ptr_eq(&m.ns, &parent.pid_ns_for_children));
            if parent.pid == 1 || parent.ppid == 0 || is_ns_init || pid_ns_unshared {
                return Err(ForkError::InvalidCloneParent);
            }
        }
        let check_cg = clone_config.into_cgroup_id.unwrap_or(parent.cgroup_id);
        if !crate::cgroup::check_fork_allowed(check_cg) {
            return Err(ForkError::CgroupPidsLimitExceeded);
        }
        let root = if parent.memory_space == 0 {
            let (cr3, _) = Cr3::read();
            cr3.start_address().as_u64() as usize
        } else {
            parent.memory_space
        };
        let child_pid_ns = clone_config
            .new_pid_ns
            .take()
            .unwrap_or_else(|| parent.pid_ns_for_children.clone());
        let child_mount_ns = clone_config
            .new_mount_ns
            .take()
            .unwrap_or_else(|| parent.mount_ns_for_children.clone());
        (
            root,
            parent.pid,
            parent.tgid,
            parent.priority,
            crate::process::ProcessNameSnapshot::from_parts(&parent.name, "-child"),
            (child_pid_ns, child_mount_ns),
            parent.exe_path.clone(),
            Arc::clone(&parent.mm),
            parent.shared_credentials(),
            Arc::clone(&parent.thread_group),
            Arc::clone(&parent.user_ns),
            parent.allowed_cpus,
            parent.cpuset_id,
        )
    };

    // Only this thread changes its active frames, and it cannot return to
    // userspace during fork. Prepare their independent storage before taking
    // the parent/child locks or committing any parent COW changes.
    let child_signal_frames =
        crate::signal_frame::SignalFrameTracker::try_clone(&parent_process, clone_config.stack_top)
            .ok_or(ForkError::MemoryAllocationFailed)?;

    // Single-snapshot credential preparation + hierarchical RLIMIT_NPROC
    // admission strictly BEFORE PID allocation. Holds the short-lived
    // nonblocking credential read guard across `new_user_ns_cred_gen`,
    // credential clone, host real UID / capability check, epoch capture, and
    // NPROC reservation so concurrent `set*uid` cannot interleave between
    // credential snapshot and accounting reservation, then drops it before
    // PCB allocation and PIDFD preparation.
    let child_nproc_user_ns = clone_config
        .new_user_ns
        .as_ref()
        .map(Arc::clone)
        .unwrap_or_else(|| Arc::clone(&parent_user_ns));
    let PreparedForkIdentity {
        mut child_credentials,
        child_host_uid,
        parent_ctx_ids,
        nproc_reservation,
        inherited_rlimit_nproc,
        parent_admission_epoch,
    } = prepare_fork_credentials_and_nproc(
        &parent_creds_arc,
        &parent_thread_group,
        &parent_user_ns,
        Arc::clone(&child_nproc_user_ns),
        clone_config.new_user_ns_cred_gen,
        clone_config.new_user_ns_limit_epoch,
    )?;
    // Clear caller's `PF_NPROC_EXCEEDED` on every passing admission (including
    // capability-exempt ones, matching Linux `copy_process`), guarded by
    // `parent_admission_epoch` so a concurrent newer `set*uid` is never clobbered.
    parent_process
        .lock()
        .clear_nproc_exceeded_if_epoch_matches_locked(parent_admission_epoch);

    // 创建子进程（此时未持有父进程锁，避免死锁），复用父进程 Arc 与命名空间快照
    let set_tid_slice = &clone_config.set_tid[..clone_config.set_tid_len];
    prepare_fork_child_credentials_for_user_ns(
        &mut child_credentials,
        &parent_user_ns,
        clone_config.new_user_ns.is_some(),
    );
    let (child_pid, child_process) = crate::process::create_child_process(
        child_name,
        parent_pid,
        parent_prio,
        &parent_process,
        parent_ns,
        crate::process::ChildIdentity {
            credentials: crate::process::ChildCredentials::Private(child_credentials),
            user_ns: child_nproc_user_ns,
        },
        None,
        set_tid_slice,
        crate::process::NprocAdmission::Reserved(nproc_reservation, 0),
    )
    .map_err(|e| match e {
        crate::process::ProcessCreateError::PidAlreadyExists => ForkError::PidAlreadyExists,
        crate::process::ProcessCreateError::InvalidPid => ForkError::InvalidPid,
        _ => ForkError::ProcessCreationFailed,
    })?;

    // Helper to clean up an unscheduled child after publication with zero
    // deallocation under parent PCB locks and complete waiter notifications
    // for the original, reparented, final, and auto-attached tracer groups.
    let cleanup_and_wake_parents =
        |actual_parent_pid: ProcessId,
         target_cgroup_id: Option<u64>,
         rolled_back_tracer_group: Option<Arc<crate::process::ThreadGroup>>| {
            if let Some(cg_id) = target_cgroup_id {
                crate::cgroup::detach_task_by_id(cg_id, child_pid as u64);
            }
            // `cleanup_partial_child` atomically unlinks `child_pid` from its final
            // live parent under `PROCESS_TABLE.lock()` via `remove_child_defer_reclaim`
            // (dropping any retired backing outside locks).
            let final_ppid = cleanup_partial_child(child_pid);
            if final_ppid == 0 {
                let retired_actual = if actual_parent_pid == parent_pid {
                    parent_process.lock().remove_child_defer_reclaim(child_pid)
                } else {
                    get_process(actual_parent_pid)
                        .and_then(|p| p.lock().remove_child_defer_reclaim(child_pid))
                };
                drop(retired_actual);
                if actual_parent_pid != parent_pid {
                    let retired_orig = parent_process.lock().remove_child_defer_reclaim(child_pid);
                    drop(retired_orig);
                }
            }
            if final_ppid != 0 {
                crate::process::wake_parent_for_restored_wait_event(final_ppid, child_pid);
            }
            if actual_parent_pid != 0 && actual_parent_pid != final_ppid {
                crate::process::wake_parent_for_restored_wait_event(actual_parent_pid, child_pid);
            }
            if parent_pid != 0 && parent_pid != final_ppid && parent_pid != actual_parent_pid {
                crate::process::wake_parent_for_restored_wait_event(parent_pid, child_pid);
            }
            if let Some(ref tracer_group) = rolled_back_tracer_group {
                crate::process::wake_thread_group_for_restored_wait_event(tracer_group, child_pid);
            }
        };

    // Align the child's heap principal with the exact snapshotted host UID used
    // for credentials and NPROC admission.
    {
        let owner = Arc::clone(&child_process.lock().thread_group.heap_owner);
        if owner.try_rebind_host_uid(child_host_uid).is_err() {
            cleanup_and_wake_parents(parent_pid, None, None);
            return Err(ForkError::CredentialBusy);
        }
    }
    let parent_ctx = lsm::ProcessCtx::new(
        parent_pid,
        parent_tgid,
        parent_ctx_ids.0,
        parent_ctx_ids.1,
        parent_ctx_ids.2,
        parent_ctx_ids.3,
    );
    let child_ctx = lsm::ProcessCtx::new(
        child_pid,
        child_pid,
        // Both contexts come from the same locked credential snapshot.
        parent_ctx_ids.0,
        parent_ctx_ids.1,
        parent_ctx_ids.2,
        parent_ctx_ids.3,
    );
    let parent_view_pid = {
        let parent = parent_process.lock();
        crate::pid_namespace::owning_namespace(&parent.pid_ns_chain)
            .map(|ns| crate::pid_namespace::pid_in_namespace(&ns, child_pid))
            .unwrap_or(Some(child_pid))
    };
    let Some(parent_view_pid) = parent_view_pid else {
        cleanup_and_wake_parents(parent_pid, None, None);
        return Err(ForkError::NamespaceTranslationFailed);
    };
    if lsm::hook_task_fork(&parent_ctx, &child_ctx).is_err() {
        cleanup_and_wake_parents(parent_pid, None, None);
        return Err(ForkError::SecurityDenied);
    }

    // Initialize unpublished child placement fields before scheduler admission
    // (preserving canonical READY_QUEUE -> PCB order). Share parent's immutable
    // `/proc/[pid]/exe` Arc captured above with zero extra parent lock.
    {
        let mut child = child_process.lock();
        child.allowed_cpus = child_allowed_cpus;
        child.cpuset_id = child_cpuset_id;
        child.exe_path = parent_exe;
    }

    // Reserve before taking the parent PCB lock.
    // Scheduler operations use READY_QUEUE -> PCB; doing this from inside
    // fork_inner while the parent PCB was held inverted that order against a
    // scheduler scan of the queued parent.  The permit remains non-runnable
    // and owns exact rollback across every later PREPARE failure.
    let scheduler_permit =
        match crate::process::prepare_scheduler_add_process(Arc::clone(&child_process)) {
            Ok(permit) => permit,
            Err(_) => {
                cleanup_and_wake_parents(parent_pid, None, None);
                return Err(ForkError::SchedulerAdmissionFailed);
            }
        };

    // Acquire the shared-MM fork reservation BEFORE taking the parent PCB lock
    // so concurrent `CLONE_VM` MM syscalls holding `mm.fork_inhibit` can drain
    // cleanly without lock inversion or spurious `EAGAIN`.
    let mm_fork_reservation = match ForkMmReservation::acquire_waiting(Arc::clone(&parent_mm)) {
        Ok(resv) => resv,
        Err(error) => {
            drop(scheduler_permit);
            cleanup_and_wake_parents(parent_pid, None, None);
            return Err(error);
        }
    };

    // Acquire the parent PCB lock and attach the child to the target cgroup
    // serialized against any concurrent `cgroup.kill` covering the target
    // subtree (#440 kc-cgroup-ns-3) using the shared production primitive
    // `try_attach_once_against_kill` + `wait_for_active_kills_to_drain`.
    let (mut parent, target_cgroup_id) = {
        const MAX_WAIT_MS: u64 = 1_000;
        const MAX_ATTACH_ATTEMPTS: usize = 1024;
        let strict_cgroup = clone_config.into_cgroup_id.is_some();
        let start_ms = crate::time::current_timestamp_ms();
        #[cfg(test)]
        let start_instant = {
            extern crate std;
            std::time::Instant::now()
        };
        let mut attempt = 0usize;
        loop {
            let mut parent = parent_process.lock();
            if parent.pending_kill.load(Ordering::Acquire) {
                drop(parent);
                drop(scheduler_permit);
                cleanup_and_wake_parents(parent_pid, None, None);
                return Err(ForkError::ParentKilled);
            }
            let target_cgroup_id = clone_config.into_cgroup_id.unwrap_or(parent.cgroup_id);
            if let Some(target_cg) = clone_config.into_cgroup_id {
                if target_cg != parent.cgroup_id {
                    let (host_euid, is_host_root, has_cap_admin) = clone_config.into_cgroup_auth;
                    if let Err(auth_err) = crate::cgroup::authorize_cgroup_migrate(
                        parent.cgroup_id,
                        target_cg,
                        host_euid,
                        is_host_root,
                        has_cap_admin,
                    ) {
                        drop(parent);
                        drop(scheduler_permit);
                        cleanup_and_wake_parents(parent_pid, None, None);
                        return Err(match auth_err {
                            crate::cgroup::CgroupError::NotFound => ForkError::CgroupNotFound,
                            crate::cgroup::CgroupError::OutOfMemory => {
                                ForkError::MemoryAllocationFailed
                            }
                            _ => ForkError::SecurityDenied,
                        });
                    }
                }
            }
            match crate::cgroup::try_attach_once_against_kill(
                target_cgroup_id,
                child_pid as u64,
                strict_cgroup,
            ) {
                Ok(crate::cgroup::KillSafeAttachStep::Attached) => {
                    break (parent, target_cgroup_id);
                }
                Ok(crate::cgroup::KillSafeAttachStep::NeedWaitAndRetry) => {
                    drop(parent);
                    let wait_res = crate::cgroup::wait_for_active_kills_to_drain(
                        target_cgroup_id,
                        strict_cgroup,
                        || parent_process.lock().pending_kill.load(Ordering::Acquire),
                    );
                    if let Err(wait_err) = wait_res {
                        drop(scheduler_permit);
                        cleanup_and_wake_parents(parent_pid, None, None);
                        return Err(match wait_err {
                            crate::cgroup::KillSafeAttachError::ParentKilled => {
                                ForkError::ParentKilled
                            }
                            crate::cgroup::KillSafeAttachError::CgroupNotFound => {
                                ForkError::CgroupNotFound
                            }
                            crate::cgroup::KillSafeAttachError::PidsLimitExceeded => {
                                ForkError::CgroupPidsLimitExceeded
                            }
                            crate::cgroup::KillSafeAttachError::KillActive => {
                                ForkError::CgroupKilled
                            }
                        });
                    }
                    let now_ms = crate::time::current_timestamp_ms();
                    let timed_out = if now_ms != start_ms {
                        now_ms.saturating_sub(start_ms) >= MAX_WAIT_MS
                    } else {
                        #[cfg(test)]
                        {
                            extern crate std;
                            start_instant.elapsed() >= std::time::Duration::from_millis(MAX_WAIT_MS)
                        }
                        #[cfg(not(test))]
                        {
                            attempt + 1 >= MAX_ATTACH_ATTEMPTS
                        }
                    };
                    if timed_out {
                        drop(scheduler_permit);
                        cleanup_and_wake_parents(parent_pid, None, None);
                        return Err(
                            if parent_process.lock().pending_kill.load(Ordering::Acquire) {
                                ForkError::ParentKilled
                            } else {
                                ForkError::CgroupKilled
                            },
                        );
                    }
                    attempt = attempt.saturating_add(1);
                }
                Err(attach_err) => {
                    drop(parent);
                    drop(scheduler_permit);
                    cleanup_and_wake_parents(parent_pid, None, None);
                    return Err(match attach_err {
                        crate::cgroup::KillSafeAttachError::ParentKilled => ForkError::ParentKilled,
                        crate::cgroup::KillSafeAttachError::CgroupNotFound => {
                            ForkError::CgroupNotFound
                        }
                        crate::cgroup::KillSafeAttachError::PidsLimitExceeded => {
                            ForkError::CgroupPidsLimitExceeded
                        }
                        crate::cgroup::KillSafeAttachError::KillActive => ForkError::CgroupKilled,
                    });
                }
            }
        }
    };

    let (
        displaced_fs_state,
        mut charge_guard,
        child_fd_count,
        child_cpuset_id,
        fork_uprobe_snapshot,
        mut child_set_tid_plan,
        mut timens_vdso_guard,
        child_mm_publish_guard,
        child_vdso_va,
        child_memory_space,
        child_user_memory_space,
        child_view_pid,
    ) = match fork_inner(
        &mut parent,
        &child_process,
        parent_root,
        inherited_rlimit_nproc,
        child_signal_frames,
        &mut clone_config,
        mm_fork_reservation,
    ) {
        Ok(res) => res,
        Err(error) => {
            drop(parent);
            drop(scheduler_permit);
            cleanup_and_wake_parents(parent_pid, Some(target_cgroup_id), None);
            // P0-1 / Round-5 P0-3: Clear any `cow_readonly_flag()` left on parent's
            // uprobe PTEs if `fork_inner` failed after `copy_page_table_cow`.
            crate::probes::reclaim_parent_uprobe_cow_for_as(parent_tgid, parent_root as u64);
            return Err(error);
        }
    };

    // Publication is infallible and centralized here so syscall wrappers have
    // no post-COW lookup/failure window.  Drop the parent PCB lock first; the
    // scheduler may inspect process state through independent locks.
    drop(parent);
    drop(displaced_fs_state);

    // P0-1 / P0-5 / P1-1 / Round-6 P0-1: Immediately break CoW and restore `orig_byte`
    // in the child for every uprobe captured in `fork_uprobe_snapshot` (while
    // `fork_in_progress == true` froze slot add/retire), AND reclaim uniqueness
    // (clearing `cow_readonly_flag()`) on the parent's uprobe PTEs right after
    // `fork_inner` releases the parent lock. On OOM, roll back cleanly before
    // `CLONE_PARENT_SETTID`/`CLONE_PIDFD`/`CLONE_PARENT` and reclaim parent CoW.
    if crate::probes::cleanup_uprobes_on_fork_child(
        parent_tgid,
        parent_root as u64,
        child_pid,
        &fork_uprobe_snapshot,
    )
    .is_err()
    {
        drop(child_mm_publish_guard);
        drop(timens_vdso_guard);
        drop(child_set_tid_plan);
        drop(charge_guard);
        drop(scheduler_permit);
        cleanup_and_wake_parents(parent_pid, Some(target_cgroup_id), None);
        crate::probes::reclaim_parent_uprobe_cow_for_as(parent_tgid, parent_root as u64);
        return Err(ForkError::MemoryAllocationFailed);
    }

    // CLONE_PARENT: atomically re-parent the newly created child under
    // `PROCESS_TABLE` (one PCB lock at a time) BEFORE user-visible TID/pidfd
    // copyouts or making it runnable, reading live `parent.ppid`, respecting
    // `PR_SET_CHILD_SUBREAPER` and PID namespace init, and rolling back cleanly.
    let mut actual_parent_pid = parent_pid;
    if clone_config.clone_parent {
        let reparent_res: Result<ProcessId, ForkError> = {
            let table = crate::process::PROCESS_TABLE.read();
            let (live_ppid, leaf_ns_id, leaf_init_pid, caller_exit_signal) = {
                let p = parent_process.lock();
                let leaf = p.pid_ns_chain.last();
                (
                    p.ppid,
                    leaf.map(|m| m.ns.id()),
                    leaf.and_then(|m| m.ns.init_global_pid()),
                    p.exit_signal,
                )
            };
            // Linux `copy_process`: CLONE_PARENT inherits the calling thread-group
            // leader's exit_signal (clone3 requires args.exit_signal == 0).
            let inherited_exit_signal = if parent_tgid == parent_pid {
                caller_exit_signal
            } else {
                table
                    .get(parent_tgid)
                    .and_then(|s| s.as_ref())
                    .map(|leader_arc| leader_arc.lock().exit_signal)
                    .unwrap_or(caller_exit_signal)
            };
            // Build prioritized candidate list: live grandparent -> nearest alive
            // same-ns subreaper -> leaf namespace init -> root init.
            let mut cands = [0usize; 4];
            let mut cand_count = 0usize;
            if live_ppid != 0 {
                cands[cand_count] = live_ppid;
                cand_count += 1;
            }
            let mut cur_anc = live_ppid;
            for _ in 0..64 {
                if cur_anc == 0 || cur_anc == child_pid || cur_anc == parent_pid {
                    break;
                }
                if Some(cur_anc) == leaf_init_pid {
                    break;
                }
                let Some(anc_arc) = table.get(cur_anc).and_then(|s| s.as_ref()) else {
                    break;
                };
                let (is_sr, next_ppid, same_ns, alive) = {
                    let anc = anc_arc.lock();
                    (
                        anc.is_child_subreaper,
                        anc.ppid,
                        anc.pid_ns_chain.last().map(|m| m.ns.id()) == leaf_ns_id,
                        !matches!(
                            anc.state,
                            crate::process::ProcessState::Zombie
                                | crate::process::ProcessState::Terminated
                        ),
                    )
                };
                if !same_ns {
                    break;
                }
                if is_sr && alive && cur_anc != live_ppid {
                    cands[cand_count] = cur_anc;
                    cand_count += 1;
                    break;
                }
                if next_ppid == cur_anc {
                    break;
                }
                cur_anc = next_ppid;
            }
            if let Some(init_pid) = leaf_init_pid {
                if !cands[..cand_count].contains(&init_pid) {
                    cands[cand_count] = init_pid;
                    cand_count += 1;
                }
            }
            let root_init = crate::pid_namespace::ROOT_PID_NAMESPACE
                .init_global_pid()
                .unwrap_or(1);
            if !cands[..cand_count].contains(&root_init) {
                cands[cand_count] = root_init;
                cand_count += 1;
            }

            let mut chosen: Option<ProcessId> = None;
            let mut oom = false;
            for &cand in &cands[..cand_count] {
                if cand == 0 || cand == child_pid || cand == parent_pid {
                    continue;
                }
                let Some(cand_arc) = table.get(cand).and_then(|s| s.as_ref()) else {
                    continue;
                };
                let mut target = cand_arc.lock();
                if target.procfs_unpublished
                    || matches!(
                        target.state,
                        crate::process::ProcessState::Provisioning
                            | crate::process::ProcessState::Zombie
                            | crate::process::ProcessState::Terminated
                    )
                {
                    continue;
                }
                if target.try_add_child(child_pid).is_err() {
                    oom = true;
                    break;
                }
                chosen = Some(cand);
                break;
            }
            let retired_parent_children = if oom {
                None
            } else if let Some(final_ppid) = chosen {
                let retired = parent_process.lock().remove_child_defer_reclaim(child_pid);
                {
                    let mut child = child_process.lock();
                    child.ppid = final_ppid;
                    child.exit_signal = inherited_exit_signal;
                }
                retired
            } else {
                None
            };
            drop(table);
            drop(retired_parent_children);
            if oom {
                Err(ForkError::MemoryAllocationFailed)
            } else if let Some(final_ppid) = chosen {
                Ok(final_ppid)
            } else {
                Err(ForkError::InvalidCloneParent)
            }
        };
        match reparent_res {
            Ok(final_ppid) => {
                actual_parent_pid = final_ppid;
                // Wake any waiter in the original parent's thread group that
                // observed the provisional child before CLONE_PARENT moved it.
                crate::process::wake_parent_for_restored_wait_event(parent_pid, child_pid);
            }
            Err(err) => {
                drop(child_mm_publish_guard);
                drop(timens_vdso_guard);
                drop(child_set_tid_plan);
                drop(charge_guard);
                drop(scheduler_permit);
                cleanup_and_wake_parents(parent_pid, Some(target_cgroup_id), None);
                return Err(err);
            }
        }
    }

    // CLONE_PIDFD: reserve parent O_CLOEXEC FD slot + capability + PidFdInstance
    // BEFORE user-visible TID/pidfd copyouts and BEFORE committing scheduler
    // runnability so EMFILE/ENOMEM/EPERM never leaves stale TIDs in user memory.
    let pidfd_cap_authority = if clone_config.pidfd_user_ptr != 0 {
        Some(parent_process.lock().capability_table_authority())
    } else {
        None
    };
    let pidfd_staged = if clone_config.pidfd_user_ptr != 0 {
        let (child_gen, child_group) = {
            let task = child_process.lock();
            (task.generation, Arc::downgrade(&task.thread_group))
        };
        let creds = parent_process.lock().shared_credentials();
        let stage_res: Result<_, ForkError> = (|| {
            let descriptor = crate::process::FileDescriptor::try_prepare(HeapClass::SocketObject)
                .map_err(|_| ForkError::MemoryAllocationFailed)?;
            let fd_res = crate::syscall::FdPublicationReservation::try_new(
                Arc::clone(&parent_process),
                true,
            )
            .map_err(|e| match e {
                crate::syscall::SyscallError::EMFILE => ForkError::FdTableFull,
                _ => ForkError::MemoryAllocationFailed,
            })?;
            let auth = creds.begin_authorization();
            let cap_res = {
                let p = parent_process.lock();
                crate::syscall::prepare_process_cap_allocation_authorized(
                    &p,
                    pidfd_cap_authority.as_ref().unwrap(),
                    auth,
                )
                .map_err(|e| match e {
                    crate::syscall::SyscallError::EMFILE => ForkError::FdTableFull,
                    crate::syscall::SyscallError::EPERM => ForkError::SecurityDenied,
                    _ => ForkError::MemoryAllocationFailed,
                })?
            };
            let pfd = crate::event_fd::create_pidfd(child_pid, child_gen, child_group, false)
                .map_err(|e| match e {
                    crate::syscall::SyscallError::EMFILE => ForkError::FdTableFull,
                    _ => ForkError::MemoryAllocationFailed,
                })?;
            Ok((descriptor, fd_res, cap_res, pfd))
        })();
        match stage_res {
            Ok(staged) => Some(staged),
            Err(err) => {
                drop(child_mm_publish_guard);
                drop(timens_vdso_guard);
                drop(child_set_tid_plan);
                drop(charge_guard);
                drop(scheduler_permit);
                cleanup_and_wake_parents(actual_parent_pid, Some(target_cgroup_id), None);
                return Err(err);
            }
        }
    } else {
        None
    };

    // Prepare ptrace child auto-attachment (PTRACE_O_TRACEFORK/CLONE or
    // CLONE_PTRACE) and strip parent-forced TF BEFORE user-visible copyouts and
    // irreversible commits so any tracer exit-report OOM rolls back cleanly.
    let ptrace_plan = match crate::syscall::ptrace::prepare_child_ptrace_auto_attach(
        &parent_process,
        &child_process,
        child_pid,
        clone_config.clone_flags,
    ) {
        Ok(plan) => plan,
        Err(_) => {
            if let Some((_desc, _fd_res, _cap_res, pfd)) = pidfd_staged {
                crate::event_fd::close_pidfd(pfd.id);
            }
            drop(child_mm_publish_guard);
            drop(timens_vdso_guard);
            drop(child_set_tid_plan);
            drop(charge_guard);
            drop(scheduler_permit);
            cleanup_and_wake_parents(actual_parent_pid, Some(target_cgroup_id), None);
            return Err(ForkError::MemoryAllocationFailed);
        }
    };

    // Mid-fork fatal-signal check BEFORE any user-visible TID/pidfd copyout and
    // BEFORE freezing `time_ns`: if the parent received a fatal kill while
    // constructing the child, roll back cleanly and return `EINTR` (matching
    // Linux `copy_process`). Any `cgroup.kill` starting after our serialized
    // cgroup attachment above already snapshots `child_pid` directly and
    // delivers `SIGKILL` exactly once.
    if parent_process.lock().pending_kill.load(Ordering::Acquire) {
        let rolled_back_tracer_group =
            crate::syscall::ptrace::rollback_child_ptrace_auto_attach(&child_process, ptrace_plan);
        if let Some((_desc, _fd_res, _cap_res, pfd)) = pidfd_staged {
            crate::event_fd::close_pidfd(pfd.id);
        }
        drop(child_mm_publish_guard);
        drop(timens_vdso_guard);
        drop(child_set_tid_plan);
        drop(charge_guard);
        drop(scheduler_permit);
        cleanup_and_wake_parents(
            actual_parent_pid,
            Some(target_cgroup_id),
            rolled_back_tracer_group,
        );
        return Err(ForkError::ParentKilled);
    }

    // Stage and pin ALL parent user-visible outputs (`CLONE_PARENT_SETTID`,
    // `CLONE_PIDFD`) BEFORE writing a single byte to user memory so a faulting
    // `CLONE_PIDFD` destination can never leave a stale `CLONE_PARENT_SETTID`
    // store behind.
    let parent_outputs_spec = [
        (clone_config.parent_set_tid as usize, parent_view_pid as u32),
        (
            pidfd_staged
                .as_ref()
                .map_or(0, |_| clone_config.pidfd_user_ptr as usize),
            pidfd_staged
                .as_ref()
                .map_or(0, |(_, fd_res, _, _)| fd_res.fd() as u32),
        ),
    ];
    let prepared_parent_outputs =
        match PreparedUserWordWrites::prepare(&parent_mm, parent_root, &parent_outputs_spec) {
            Ok(plan) => plan,
            Err(err) => {
                let rolled_back_tracer_group =
                    crate::syscall::ptrace::rollback_child_ptrace_auto_attach(
                        &child_process,
                        ptrace_plan,
                    );
                if let Some((_desc, _fd_res, _cap_res, pfd)) = pidfd_staged {
                    crate::event_fd::close_pidfd(pfd.id);
                }
                drop(child_mm_publish_guard);
                drop(timens_vdso_guard);
                drop(child_set_tid_plan);
                drop(charge_guard);
                drop(scheduler_permit);
                cleanup_and_wake_parents(
                    actual_parent_pid,
                    Some(target_cgroup_id),
                    rolled_back_tracer_group,
                );
                return Err(map_prepared_parent_output_err(err));
            }
        };

    // All fallible operations have succeeded. Commit parent user-visible outputs
    // infallibly (all destinations verified writable and pinned under
    // `ForkMmReservation`), then commit child TID publication, time-namespace
    // freeze + vDSO swap, pidfd FD/cap, cgroup memory/FD ownership, cpuset
    // membership, and scheduler runnability atomically.
    prepared_parent_outputs.commit_infallible();
    drop(prepared_parent_outputs);
    apply_child_set_tid_plan(
        child_memory_space,
        child_user_memory_space,
        child_view_pid,
        &mut child_set_tid_plan,
    );
    drop(child_set_tid_plan);
    drop(child_mm_publish_guard);
    {
        let child = child_process.lock();
        // Freeze the child's time namespace only once rollback is impossible so
        // an aborted first fork after `unshare(CLONE_NEWTIME)` never freezes
        // offsets permanently.
        child.time_ns.freeze();
        if child.time_ns.has_nonzero_offsets() {
            if let Some(frame) = timens_vdso_guard.take() {
                let swapped = unsafe {
                    crate::vdso::switch_vdso_to_timens_in_as(
                        child_memory_space,
                        child_vdso_va,
                        frame,
                    )
                };
                if !swapped {
                    let _ = PAGE_REF_COUNT.release(frame.start_address().as_u64() as usize);
                }
            }
        }
    }
    drop(timens_vdso_guard);
    if let Some((descriptor, fd_res, cap_res, pfd)) = pidfd_staged {
        let cap_id = cap_res.cap_id();
        let cap_entry = cap::CapEntry::with_flags(
            cap::CapObject::PidFd(pfd.id),
            cap::CapRights::READ | cap::CapRights::WRITE,
            cap::CapFlags::empty(),
        );
        let grant = cap_res.install(cap_entry);
        let desc = descriptor.finalize(crate::syscall::PidFdFile::new(cap_id, pfd.id, child_pid));
        let _fd = fd_res
            .install(desc)
            .expect("CLONE_PIDFD prepared FD publication invariant failed");
        let _ = grant.audit();
    }
    {
        let mut child = child_process.lock();
        child.files.lock().fds_charged_count = child_fd_count;
        child.commit_pending_nproc_locked();
    }
    charge_guard.commit();
    crate::process::notify_cpuset_task_joined(child_cpuset_id);
    scheduler_permit.commit();
    Ok((child_pid, parent_view_pid, ptrace_plan))
}

struct PreparedForkIdentity {
    child_credentials: crate::process::Credentials,
    child_host_uid: u32,
    parent_ctx_ids: (u32, u32, u32, u32),
    nproc_reservation: crate::process::NprocReservation,
    inherited_rlimit_nproc: crate::process::RLimit,
    parent_admission_epoch: u32,
}

/// Snapshot parent credentials and acquire the child's standalone NPROC
/// reservation atomically under one short-lived nonblocking credential read.
///
/// Reads `parent_thread_group.nproc`'s authoritative `rlimit_nproc` and
/// `uid_epoch` inside the same critical section as `NPROC_COUNTS` reservation
/// (eliminating stale-limit races against concurrent sibling `prlimit64`), and
/// reserves NPROC BEFORE cloning supplementary-group storage so an `EAGAIN`
/// rejection performs zero heap allocation or deallocation under the read
/// guard; if credential cloning subsequently fails with OOM, `parent_creds`
/// drops BEFORE `nproc_reservation` releases outside the read guard.
fn prepare_fork_credentials_and_nproc(
    parent_creds_arc: &Arc<crate::process::SharedCredentials>,
    parent_thread_group: &Arc<crate::process::ThreadGroup>,
    parent_user_ns: &Arc<crate::user_namespace::UserNamespace>,
    child_nproc_user_ns: Arc<crate::user_namespace::UserNamespace>,
    new_user_ns_cred_gen: Option<u64>,
    new_user_ns_limit_epoch: Option<u64>,
) -> Result<PreparedForkIdentity, ForkError> {
    // Declared BEFORE `parent_creds` so on any early return (such as OOM in
    // `Credentials::try_clone_from`), `parent_creds` releases FIRST and
    // `nproc_slot` releases its reservation strictly outside the read guard.
    let nproc_slot: crate::process::NprocReservation;
    let parent_creds = parent_creds_arc
        .try_read()
        .ok_or(ForkError::CredentialBusy)?;
    if new_user_ns_cred_gen.is_some_and(|expected| expected != parent_creds_arc.generation()) {
        return Err(ForkError::CredentialBusy);
    }
    let child_host_uid = parent_creds
        .host_real_ids(parent_user_ns)
        .0
        .ok_or(ForkError::CredentialBusy)?;
    let bypass = crate::process::nproc_bypass_allowed(&parent_creds, parent_user_ns);
    let parent_ctx_ids = (
        parent_creds.uid,
        parent_creds.gid,
        parent_creds.euid,
        parent_creds.egid,
    );
    let nproc_identity = crate::process::NprocIdentity::new(child_nproc_user_ns, child_host_uid);
    let (slot, inherited_rlimit_nproc, parent_admission_epoch) =
        crate::process::NprocReservation::try_acquire_standalone_from_group(
            parent_thread_group,
            nproc_identity,
            new_user_ns_limit_epoch,
            bypass,
        )
        .map_err(|_| ForkError::NprocLimitExceeded)?;
    nproc_slot = slot;
    let child_credentials = crate::process::Credentials::try_clone_from(&parent_creds)
        .map_err(|_| ForkError::MemoryAllocationFailed)?;
    drop(parent_creds);
    Ok(PreparedForkIdentity {
        child_credentials,
        child_host_uid,
        parent_ctx_ids,
        nproc_reservation: nproc_slot,
        inherited_rlimit_nproc,
        parent_admission_epoch,
    })
}

#[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
mod shared_anon_region_tests {
    use super::*;

    /// shared-anonymous metadata admission. The page cap is the bound
    /// that keeps a region's side-table metadata inside the CoreProcess class,
    /// and it must be enforced BEFORE the backing reservation so a hostile
    /// length cannot force a large allocation.
    #[test]
    fn shared_region_rejects_lengths_outside_the_page_cap() {
        assert!(
            SharedAnonRegion::try_new(0x1000, 0, 0x3).is_err(),
            "a zero-length region must fail closed"
        );
        assert!(
            SharedAnonRegion::try_new(0x1000, 0x1000 - 1, 0x3).is_err(),
            "a sub-page length is not a whole number of slots"
        );
        assert!(
            SharedAnonRegion::try_new(0x1000, ((1 << 20) + 1) * 0x1000, 0x3).is_err(),
            "a region above the page cap must be refused before reserving"
        );
        // The static page cap is an UPPER bound, not a reachable size: the
        // CoreProcess heap admission (512 KiB soft) refuses the ~16 MiB
        // side table needed at the cap. If a future budget change makes the
        // cap reachable, this assertion flips and should be revisited.
        assert!(
            SharedAnonRegion::try_new(0x1000, (1 << 20) * 0x1000, 0x3).is_err(),
            "admission must bound the side table before the static cap is reached"
        );
        assert!(
            SharedAnonRegion::try_new(0x1000, 4 * 0x1000, 0x3).is_ok(),
            "an ordinary bounded region must be admissible"
        );
    }

    /// Every page of the `MAP_SHARED|MAP_ANONYMOUS` region starts non-resident:
    /// the metadata exists at map time but no frame is charged until first
    /// touch, which is the whole point of the demand-paged shared model.
    #[test]
    fn shared_region_starts_unpopulated_and_bounds_its_slots() {
        let page_count = 4usize;
        let region = SharedAnonRegion::try_new(0x40_0000, page_count * 0x1000, 0x3)
            .expect("a bounded region must be admissible");

        assert_eq!(region.page_count, page_count);
        assert_eq!(
            region.resident_pages(),
            0,
            "no shared page may be resident before the first fault"
        );
        for index in 0..page_count {
            assert!(
                region.slot(index).is_none(),
                "slot {index} must start empty (uncharged, no frame)"
            );
        }
        assert!(
            region.slot(page_count).is_none(),
            "an out-of-range index must read as empty, not panic"
        );

        // The slot view used by the first-touch path exposes exactly the
        // admitted window and nothing beyond it.
        let observed = region
            .with_slots_ref_try(|slots| (slots.len(), slots.iter().all(|slot| slot.is_none())))
            .expect("an uncontended region must lend its slots");
        assert_eq!(observed, (page_count, true));
    }
}

#[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
mod credential_preparation_tests {
    use super::*;
    use crate::process::child_creation_test_support::Fixture;

    #[test]
    fn credential_lifecycle_fork_contention_cleanup() {
        let fixture = Fixture::new();
        let (_, child_pid) = fixture.pids();
        let root_ns = crate::user_namespace::ROOT_USER_NAMESPACE.clone();
        let iso_ns = crate::user_namespace::UserNamespace::new_child(Arc::clone(&root_ns))
            .expect("isolated child user_ns");
        let iso_ns_id = iso_ns.id().raw();
        let (credentials, parent_group) = {
            let p = fixture.parent.lock();
            (p.shared_credentials(), Arc::clone(&p.thread_group))
        };
        // 1. Exercise the real production pre-PID fork credential+NPROC gate under
        //    pending-writer contention: rejects with CredentialBusy and leaks zero NPROC.
        let result = credentials.with_hosted_pending_writer(|| {
            prepare_fork_credentials_and_nproc(
                &credentials,
                &parent_group,
                &root_ns,
                Arc::clone(&iso_ns),
                None,
                None,
            )
        });
        assert!(matches!(result, Err(ForkError::CredentialBusy)));
        assert_eq!(crate::process::nproc_count_for((iso_ns_id, 0)), 0);

        // 2. Exercise late rollback of a published child holding an attached
        //    provisional standalone NPROC reservation (`cleanup_partial_child`).
        let pending_res = crate::process::NprocReservation::try_acquire_standalone(
            crate::process::NprocIdentity::new(Arc::clone(&iso_ns), 0),
            crate::process::RLIM_INFINITY,
            false,
        )
        .expect("standalone pending reservation");
        {
            let mut c = fixture.child.lock();
            c.user_ns = Arc::clone(&iso_ns);
            let disarmed = pending_res.attach_to_pcb_locked(&mut c, 0);
            drop(disarmed);
        }
        assert_eq!(crate::process::nproc_count_for((iso_ns_id, 0)), 1);
        assert_eq!(crate::process::nproc_committed_for((iso_ns_id, 0)), 0);
        fixture.parent.lock().remove_child(child_pid);
        cleanup_partial_child(child_pid);
        fixture.assert_child_removed();
        assert_eq!(crate::process::nproc_count_for((iso_ns_id, 0)), 0);
        assert_eq!(crate::process::nproc_committed_for((iso_ns_id, 0)), 0);
    }

    #[test]
    fn prepared_user_word_writes_rejects_faulting_second_or_third_without_mutating_earlier() {
        mm::publish_heap_budgets();
        let mm = Arc::new(crate::process::MmLock::new(crate::process::MmState::new(0)));
        let mut word1: u32 = 0xDEAD_BEEF;
        let mut word2: u32 = 0xCAFE_BABE;
        let ptr1 = (&mut word1 as *mut u32) as usize;
        let ptr2 = (&mut word2 as *mut u32) as usize;
        // In-range address (passes `validate_mappings_allowed`) rejected by the
        // verifier so late verifier failure and exact probe ordering are tested.
        let late_bad_ptr = ptr2.wrapping_add(0x1000);
        assert!(
            late_bad_ptr >= crate::usercopy::MMAP_MIN_ADDR
                && late_bad_ptr + core::mem::size_of::<i32>() <= crate::usercopy::USER_SPACE_TOP
        );

        fn make_verifier<'a>(
            mm_ref: &'a Arc<crate::process::MmLock>,
            probed: &'a mut alloc::vec::Vec<usize>,
            ptr1: usize,
            ptr2: usize,
        ) -> impl FnMut(usize) -> Result<(), crate::syscall::SyscallError> + 'a {
            move |va: usize| -> Result<(), crate::syscall::SyscallError> {
                assert!(
                    !mm_ref.lock().fork_in_progress,
                    "faultable resolution MUST NOT run while ForkMmReservation is held (deadlocks demand-fault Busy retries)"
                );
                probed.push(va);
                if va == ptr1 || va == ptr2 {
                    Ok(())
                } else {
                    Err(crate::syscall::SyscallError::EFAULT)
                }
            }
        }
        let mut probed_addrs = alloc::vec::Vec::new();

        // 1. Late faulting 2nd destination (in-range): probes [ptr1, late_bad_ptr],
        //    1st destination MUST remain untouched and `fork_in_progress` MUST be clear!
        probed_addrs.clear();
        let res2 = PreparedUserWordWrites::prepare_with_verifier(
            &mm,
            0,
            &[(ptr1, 111), (late_bad_ptr, 222)],
            make_verifier(&mm, &mut probed_addrs, ptr1, ptr2),
        );
        assert_eq!(res2.err(), Some(crate::syscall::SyscallError::EFAULT));
        assert_eq!(probed_addrs.as_slice(), &[ptr1, late_bad_ptr]);
        assert_eq!(word1, 0xDEAD_BEEF);
        assert!(!mm.lock().fork_in_progress);

        // 2. Late faulting 3rd destination (e.g. CLONE_PIDFD after valid parent_tid & child_tid):
        //    probes [ptr1, ptr2, late_bad_ptr] and BOTH earlier destinations remain untouched!
        probed_addrs.clear();
        let res3 = PreparedUserWordWrites::prepare_with_verifier(
            &mm,
            0,
            &[(ptr1, 111), (ptr2, 222), (late_bad_ptr, 333)],
            make_verifier(&mm, &mut probed_addrs, ptr1, ptr2),
        );
        assert_eq!(res3.err(), Some(crate::syscall::SyscallError::EFAULT));
        assert_eq!(probed_addrs.as_slice(), &[ptr1, ptr2, late_bad_ptr]);
        assert_eq!(word1, 0xDEAD_BEEF);
        assert_eq!(word2, 0xCAFE_BABE);
        assert!(!mm.lock().fork_in_progress);

        // 3. Valid multi-word preparation holds `fork_in_progress` until drop,
        //    leaves words untouched before commit, and releases the MM pin on drop.
        probed_addrs.clear();
        let plan = PreparedUserWordWrites::prepare_with_verifier(
            &mm,
            0,
            &[(ptr1, 111), (ptr2, 222)],
            make_verifier(&mm, &mut probed_addrs, ptr1, ptr2),
        )
        .expect("valid multi-word plan");
        assert_eq!(probed_addrs.as_slice(), &[ptr1, ptr2]);
        assert!(mm.lock().fork_in_progress);
        assert_eq!(word1, 0xDEAD_BEEF);
        assert_eq!(word2, 0xCAFE_BABE);
        assert_eq!(plan.len, 2);
        drop(plan);
        assert!(!mm.lock().fork_in_progress);

        // 4. R4: Disallowed mappings (vvar/vDSO/secret/MMIO) MUST be rejected
        //    BEFORE `verify_word` probes memory (zero probe invocations).
        let page1 = ptr1 & !0xfff;
        mm.lock().vvar_va = page1;
        let mut probed = 0usize;
        let res_vvar =
            PreparedUserWordWrites::prepare_with_verifier(&mm, 0, &[(ptr1, 444)], |_va| {
                probed += 1;
                Ok(())
            });
        assert_eq!(res_vvar.err(), Some(crate::syscall::SyscallError::EFAULT));
        assert_eq!(
            probed, 0,
            "excluded mapping must fail before verify_word probes memory"
        );
        assert!(!mm.lock().fork_in_progress);
        mm.lock().vvar_va = 0;

        // 5. Shared-file demand fault OOM classification and non-CLONE_VM
        //    PreparedUserWordWrites error mapping preserve ENOMEM / EINTR / EAGAIN
        //    instead of collapsing them into EFAULT.
        assert_eq!(
            classify_shared_file_fault_err(crate::syscall::SyscallError::ENOMEM),
            ElfDemandFaultError::OutOfMemory
        );
        assert_eq!(
            classify_shared_file_fault_err(crate::syscall::SyscallError::EAGAIN),
            ElfDemandFaultError::Retry
        );
        assert_eq!(
            classify_shared_file_fault_err(crate::syscall::SyscallError::EIO),
            ElfDemandFaultError::Bus
        );
        assert_eq!(
            classify_shared_file_map_err(mm::page_table::MapError::FrameAllocationFailed),
            ElfDemandFaultError::OutOfMemory
        );
        assert_eq!(
            classify_shared_file_map_err(mm::page_table::MapError::PageAlreadyMapped),
            ElfDemandFaultError::Fatal
        );
        assert!(matches!(
            map_prepared_parent_output_err(crate::syscall::SyscallError::ENOMEM),
            ForkError::MemoryAllocationFailed
        ));
        assert!(matches!(
            map_prepared_parent_output_err(crate::syscall::SyscallError::EINTR),
            ForkError::ParentKilled
        ));
        assert!(matches!(
            map_prepared_parent_output_err(crate::syscall::SyscallError::EAGAIN),
            ForkError::MmapTransientState
        ));
        assert!(matches!(
            map_prepared_parent_output_err(crate::syscall::SyscallError::EFAULT),
            ForkError::InvalidChildTid
        ));
    }

    #[test]
    fn reclaim_streak_guard_clears_first_attempt_reclaim_failure() {
        // Use a dedicated PID + page VA so parallel tests never collide.
        let pid: ProcessId = 98_450;
        let page_va: usize = 0x7123_4000;
        clear_pf_reclaim_streak(pid, page_va);

        // Drive the exact production `resolve_page_with_reclaim_guard` helper
        // with an injected resolver that consumes the first reclaim attempt
        // (`pf_reclaim_streak_allow` increments streak -> 1) and returns
        // `SwPageResolve::Failed(ENOMEM)`. Reverting the production tracking
        // order would leave the streak uncleared and fail the loop below.
        let failed_attempt = || -> Result<(), crate::syscall::SyscallError> {
            let mut guard = ReclaimStreakGuard::new(pid);
            resolve_page_with_reclaim_guard(&mut guard, page_va, || {
                assert!(
                    pf_reclaim_streak_allow(pid, page_va),
                    "first reclaim attempt must be permitted"
                );
                SwPageResolve::Failed(crate::syscall::SyscallError::ENOMEM)
            })
        };
        assert_eq!(failed_attempt(), Err(crate::syscall::SyscallError::ENOMEM));

        // Guard drop MUST have cleared the streak so a subsequent independent
        // operation gets the full `MAX_CONSECUTIVE_PF_RECLAIM_RETRIES` budget.
        for attempt in 0..MAX_CONSECUTIVE_PF_RECLAIM_RETRIES {
            assert!(
                pf_reclaim_streak_allow(pid, page_va),
                "subsequent independent reclaim attempt {attempt} must not lose budget"
            );
        }
        assert!(
            !pf_reclaim_streak_allow(pid, page_va),
            "budget ceiling must still engage after full retry allowance"
        );
        clear_pf_reclaim_streak(pid, page_va);
    }
}

/// F2: the no-current-user-frame fork discriminator. The reap/publication
/// ordering itself needs live process state, so it stays a guest-gate leg; what
/// is decidable here is that the choice between "rebase the parent kernel stack"
/// and "refuse with EFAULT" is keyed on address-space ownership alone.
#[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
mod frameless_fork_tests {
    extern crate std;
    use super::*;

    #[test]
    fn only_a_kernel_parent_may_resume_from_a_copied_kernel_stack() {
        assert!(
            kernel_stack_resume_is_admissible(0),
            "a kernel thread (memory_space == 0) has no user frame by construction \
             and must keep the copy/rebase resume model"
        );
        assert!(
            !kernel_stack_resume_is_admissible(0x1000),
            "a Ring-3 parent with no active syscall frame must be refused, not \
             resumed from a stale parent.context"
        );
        assert!(
            !kernel_stack_resume_is_admissible(usize::MAX),
            "the predicate is fail-closed for every non-zero address space, not \
             a check against one sentinel"
        );
    }

    #[test]
    fn the_frameless_user_fork_refusal_is_efault_shaped() {
        // ForkError must carry a distinct variant for this: the syscall layer
        // maps InvalidUserFrame to EFAULT, and reusing an allocation//state
        // error here would surface as ENOMEM/EAGAIN and invite a retry loop
        // over a condition no retry can clear.
        let refusal = ForkError::InvalidUserFrame;
        assert!(matches!(refusal, ForkError::InvalidUserFrame));
        assert!(
            !matches!(
                refusal,
                ForkError::MemoryAllocationFailed | ForkError::MmapTransientState
            ),
            "a frameless user fork is not a transient failure"
        );
    }

    #[test]
    fn child_set_tid_span_splitting_handles_aligned_straddling_and_invalid() {
        let base = crate::usercopy::MMAP_MIN_ADDR;
        // Aligned intra-page word touches one 4-byte span.
        let spans = compute_child_set_tid_spans((base + 0x2d0) as u64).unwrap();
        assert_eq!(spans[0], (base, 0x2d0, 0, 4));
        assert_eq!(spans[1], (0, 0, 0, 0));

        // Page-boundary straddling word splits cleanly across two consecutive pages.
        let spans = compute_child_set_tid_spans((base + 0xffe) as u64).unwrap();
        assert_eq!(spans[0], (base, 0xffe, 0, 2));
        assert_eq!(spans[1], (base + 0x1000, 0, 2, 2));

        // Addresses below MMAP_MIN_ADDR or straddling USER_SPACE_TOP fail closed.
        assert!(matches!(
            compute_child_set_tid_spans((base - 4) as u64),
            Err(ForkError::InvalidChildTid)
        ));
        assert!(matches!(
            compute_child_set_tid_spans((crate::usercopy::USER_SPACE_TOP - 2) as u64),
            Err(ForkError::InvalidChildTid)
        ));
    }
}

/// F2: may the child inherit a *rebased copy of the parent's kernel stack* as
/// its resume state?
///
/// Only for a kernel-context parent. `memory_space == 0` is this kernel's
/// kernel-thread discriminator, and it is deliberately read from the PCB rather
/// than inferred from the syscall-frame window: the caller reaches this path
/// precisely because that window was absent, so the window cannot also be the
/// evidence. A Ring-3 parent here is refused (`EFAULT`) instead of resuming from
/// a stale `parent.context`.
fn kernel_stack_resume_is_admissible(parent_memory_space: usize) -> bool {
    parent_memory_space == 0
}

const INLINE_SHARED_RANGES: usize = 4;

/// Small-buffer-optimized shared-range list for `fork_prepare_child_state`.
/// Every process with N3.4 vDSO carries at least 1 shared range `[vvar, vdso]`;
/// storing up to 4 ranges inline eliminates a heap allocation, admission charge,
/// and deallocation on every single `fork()`.
enum InlineSharedRanges {
    Inline {
        buf: [(usize, usize); INLINE_SHARED_RANGES],
        len: usize,
    },
    Heap(mm::AdmittedVec<(usize, usize)>),
}

impl InlineSharedRanges {
    #[inline]
    fn new() -> Self {
        Self::Inline {
            buf: [(0, 0); INLINE_SHARED_RANGES],
            len: 0,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[(usize, usize)] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn insert_vdso(&mut self, range: (usize, usize)) -> Result<(), ForkError> {
        // mmap_regions yields sorted starts. The extra vDSO pair can be
        // below an existing mapping and is the only out-of-order entry.
        let at = self
            .as_slice()
            .partition_point(|&(start, _)| start < range.0);
        self.try_push(range)?;
        let all = match self {
            Self::Inline { buf, len } => &mut buf[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        };
        all[at..].rotate_right(1);
        Ok(())
    }

    #[inline]
    fn try_push(&mut self, range: (usize, usize)) -> Result<(), ForkError> {
        match self {
            Self::Inline { buf, len } => {
                if *len < INLINE_SHARED_RANGES {
                    buf[*len] = range;
                    *len += 1;
                    return Ok(());
                }
                let mut vec = mm::AdmittedVec::new(HeapClass::CoreProcess);
                vec.try_reserve(INLINE_SHARED_RANGES * 2)
                    .map_err(|_| ForkError::MemoryAllocationFailed)?;
                for &existing in &buf[..*len] {
                    vec.try_push(existing)
                        .map_err(|_| ForkError::MemoryAllocationFailed)?;
                }
                vec.try_push(range)
                    .map_err(|_| ForkError::MemoryAllocationFailed)?;
                *self = Self::Heap(vec);
                Ok(())
            }
            Self::Heap(v) => v
                .try_push(range)
                .map_err(|_| ForkError::MemoryAllocationFailed),
        }
    }
}

/// Prepared child metadata returned by `fork_prepare_child_state` after its
/// stack frame has unwound and before the recursive COW page-table clone runs.
/// RAII guard for a pre-acquired `VDSO_TIMENS_FRAME` shared mapping refcount.
/// Automatically releases `PAGE_REF_COUNT` on every error path or if the frozen
/// child time namespace ultimately has zero clock offsets.
struct TimensVdsoGuard {
    frame: Option<PhysFrame<Size4KiB>>,
}

impl TimensVdsoGuard {
    #[inline]
    fn none() -> Self {
        Self { frame: None }
    }

    #[inline]
    fn take(&mut self) -> Option<PhysFrame<Size4KiB>> {
        self.frame.take()
    }
}

impl Drop for TimensVdsoGuard {
    fn drop(&mut self) {
        if let Some(frame) = self.frame.take() {
            let _ = PAGE_REF_COUNT.release(frame.start_address().as_u64() as usize);
        }
    }
}

/// One 4 KiB page slice of a `CLONE_CHILD_SETTID` 4-byte `pid_t` write
/// prepared before the parent-PTE COW commit point.
struct ChildSetTidPagePlan {
    page_va: usize,
    page_off: usize,
    byte_start: usize,
    byte_len: usize,
    /// Pre-allocated private 4 KiB frame used to break COW in the child's
    /// address space (`None` when the page is `MAP_SHARED` and writable in place).
    cow_frame: Option<PhysFrame<Size4KiB>>,
    /// Pre-allocated zeroed 4 KiB PT frame used to split a private 2 MiB huge
    /// page in the child's address space before breaking COW on `page_va`.
    split_pt_frame: Option<PhysFrame<Size4KiB>>,
}

/// Pre-validated, pre-allocated plan for `CLONE_CHILD_SETTID` on a non-`CLONE_VM`
/// fork. All validation and frame allocations happen BEFORE the COW commit point;
/// `Drop` releases any unconsumed frames on error paths.
/// RAII guard pinning a newly forked child's `MmState` against swap-out,
/// THP collapse, and shared-alias revocation from address-space publication
/// until deferred `CLONE_CHILD_SETTID` completes (or fork rolls back).
///
/// Uses `swap_out_inhibit` (NOT `fork_in_progress`) so fork-owned
/// `cleanup_uprobes_on_fork_child()` -> `patch_user_uprobe_byte_cow()` runs
/// cleanly on bare metal without self-deadlocking on `RetryFork`.
struct ChildMmPublishGuard {
    mm: Arc<crate::process::MmLock>,
}

impl Drop for ChildMmPublishGuard {
    fn drop(&mut self) {
        let mut state = self.mm.lock();
        state.swap_out_inhibit = state.swap_out_inhibit.saturating_sub(1);
    }
}

struct ChildSetTidPlan {
    pages: [Option<ChildSetTidPagePlan>; 2],
    /// Extra kmem bytes (4096 per `split_pt_frame`) folded into the child's
    /// `pt_charged_bytes` / `pt_inherited_bytes` and `fork_charge_bytes`.
    extra_pt_bytes: u64,
}

impl ChildSetTidPlan {
    #[inline]
    fn none() -> Self {
        Self {
            pages: [None, None],
            extra_pt_bytes: 0,
        }
    }
}

impl Drop for ChildSetTidPlan {
    fn drop(&mut self) {
        let mut frame_alloc = FrameAllocator::new();
        for slot in self.pages.iter_mut() {
            if let Some(plan) = slot.take() {
                if let Some(frame) = plan.cow_frame {
                    frame_alloc.deallocate_frame(frame);
                }
                if let Some(pt_frame) = plan.split_pt_frame {
                    frame_alloc.deallocate_frame(pt_frame);
                }
            }
        }
    }
}

/// Split a 4-byte user `child_tid` virtual address into 1 (aligned or intra-page)
/// or 2 (page-straddling) `(page_va, page_off, byte_start, byte_len)` spans.
fn compute_child_set_tid_spans(
    set_child_tid: u64,
) -> Result<[(usize, usize, usize, usize); 2], ForkError> {
    let tid_va = usize::try_from(set_child_tid).map_err(|_| ForkError::InvalidChildTid)?;
    let tid_end = tid_va
        .checked_add(core::mem::size_of::<i32>())
        .ok_or(ForkError::InvalidChildTid)?;
    if tid_va < crate::usercopy::MMAP_MIN_ADDR || tid_end > crate::usercopy::USER_SPACE_TOP {
        return Err(ForkError::InvalidChildTid);
    }
    let page0_va = tid_va & !0xfff;
    let page0_off = tid_va & 0xfff;
    let page0_len = (4096 - page0_off).min(core::mem::size_of::<i32>());
    let span0 = (page0_va, page0_off, 0, page0_len);
    let span1 = if page0_len < core::mem::size_of::<i32>() {
        (
            page0_va + 0x1000,
            0,
            page0_len,
            core::mem::size_of::<i32>() - page0_len,
        )
    } else {
        (0, 0, 0, 0)
    };
    Ok([span0, span1])
}

/// Validate `set_child_tid` against `parent_mm` / `parent_root` and pre-allocate
/// any private COW replacement frames (and 2 MiB split PT frames) BEFORE the
/// parent-PTE COW commit point.
fn prepare_child_set_tid_plan(
    set_child_tid: u64,
    parent_root: usize,
    parent_mm: &crate::process::MmState,
    shared_ranges: &[(usize, usize)],
    mmio_ranges: &[(usize, usize)],
) -> Result<ChildSetTidPlan, ForkError> {
    use mm::page_table::UserLeafEntry;

    if set_child_tid == 0 {
        return Ok(ChildSetTidPlan::none());
    }
    let spans = compute_child_set_tid_spans(set_child_tid)?;

    #[derive(Clone, Copy)]
    enum PageNeed {
        SharedInPlace,
        Private4K,
        PrivateHuge2M { huge_base: usize },
    }

    let mut needs = [None; 2];
    for (idx, &(page_va, _page_off, _byte_start, byte_len)) in spans.iter().enumerate() {
        if byte_len == 0 {
            continue;
        }
        if parent_mm.is_secret_page(page_va)
            || (parent_mm.vvar_va != 0 && page_va == parent_mm.vvar_va)
            || (parent_mm.vdso_va != 0 && page_va == parent_mm.vdso_va)
            || (parent_mm.query_madv_flags(page_va)
                & (crate::process::VMA_MADV_DONTFORK | crate::process::VMA_MADV_WIPEONFORK))
                != 0
            || mmio_ranges
                .iter()
                .any(|&(start, end)| page_va >= start && page_va < end)
        {
            return Err(ForkError::InvalidChildTid);
        }
        let leaf = unsafe {
            mm::page_table::with_user_root_manager(parent_root as u64, |mgr| {
                mgr.inspect_user_leaf(VirtAddr::new(page_va as u64))
            })
        }
        .flatten()
        .ok_or(ForkError::InvalidChildTid)?;

        let is_shared_range = shared_ranges
            .iter()
            .any(|&(start, end)| page_va >= start && page_va < end);

        let need = match leaf {
            UserLeafEntry::Leaf4K { frame, flags } => {
                if !flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
                    || flags.contains(mm::page_table::PTE_UFFD_WP)
                    || crate::vdso::is_shared_frame(frame)
                {
                    return Err(ForkError::InvalidChildTid);
                }
                if is_shared_range {
                    if !flags.contains(PageTableFlags::WRITABLE) {
                        return Err(ForkError::InvalidChildTid);
                    }
                    PageNeed::SharedInPlace
                } else {
                    if !flags.contains(PageTableFlags::WRITABLE) && !flags.contains(cow_flag()) {
                        return Err(ForkError::InvalidChildTid);
                    }
                    PageNeed::Private4K
                }
            }
            UserLeafEntry::Huge2M { flags, .. } => {
                if !flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
                    || flags.contains(mm::page_table::PTE_UFFD_WP)
                {
                    return Err(ForkError::InvalidChildTid);
                }
                if is_shared_range {
                    if !flags.contains(PageTableFlags::WRITABLE) {
                        return Err(ForkError::InvalidChildTid);
                    }
                    PageNeed::SharedInPlace
                } else {
                    if !flags.contains(PageTableFlags::WRITABLE) && !flags.contains(cow_flag()) {
                        return Err(ForkError::InvalidChildTid);
                    }
                    PageNeed::PrivateHuge2M {
                        huge_base: page_va & !(mm::HUGE_PAGE_2M_SIZE - 1),
                    }
                }
            }
        };
        needs[idx] = Some(need);
    }

    // Allocate replacement frames strictly outside `PT_LOCK`.
    let mut plan = ChildSetTidPlan::none();
    let mut frame_alloc = FrameAllocator::new();
    let mut first_split_huge_base: Option<usize> = None;

    for (idx, &(page_va, page_off, byte_start, byte_len)) in spans.iter().enumerate() {
        let Some(need) = needs[idx] else {
            continue;
        };
        let (cow_frame, split_pt_frame) = match need {
            PageNeed::SharedInPlace => (None, None),
            PageNeed::Private4K => {
                let frame = frame_alloc
                    .allocate_frame()
                    .ok_or(ForkError::MemoryAllocationFailed)?;
                (Some(frame), None)
            }
            PageNeed::PrivateHuge2M { huge_base } => {
                let cow_frame = frame_alloc
                    .allocate_frame()
                    .ok_or(ForkError::MemoryAllocationFailed)?;
                let split_pt_frame = if first_split_huge_base == Some(huge_base) {
                    None
                } else {
                    let Some(pt_frame) = frame_alloc.allocate_frame() else {
                        frame_alloc.deallocate_frame(cow_frame);
                        return Err(ForkError::MemoryAllocationFailed);
                    };
                    first_split_huge_base = Some(huge_base);
                    plan.extra_pt_bytes = plan.extra_pt_bytes.saturating_add(4096);
                    Some(pt_frame)
                };
                (Some(cow_frame), split_pt_frame)
            }
        };
        plan.pages[idx] = Some(ChildSetTidPagePlan {
            page_va,
            page_off,
            byte_start,
            byte_len,
            cow_frame,
            split_pt_frame,
        });
    }

    Ok(plan)
}

/// Write `bytes` at `page_off` inside physical frame `frame_base_phys`, using a
/// single atomic 32-bit `Release` store when writing a 4-byte aligned word.
unsafe fn write_tid_slice_to_frame(frame_base_phys: PhysAddr, page_off: usize, bytes: &[u8]) {
    let phys = frame_base_phys + page_off as u64;
    let Some(direct) = mm::try_phys_to_virt(phys, bytes.len() as u64) else {
        debug_assert!(false, "child_tid physical frame outside direct map");
        return;
    };
    if bytes.len() == 4 && (page_off & 3) == 0 {
        let val = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let slot = &*(direct.as_ptr::<AtomicU32>());
        slot.store(val, Ordering::Release);
    } else {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), direct.as_mut_ptr::<u8>(), bytes.len());
    }
}

#[derive(Clone, Copy)]
struct PreparedWordSpan {
    page_va: usize,
    phys_base: PhysAddr,
    page_off: usize,
    byte_start: usize,
    byte_len: usize,
}

#[derive(Clone, Copy)]
struct PreparedUserWord {
    user_va: usize,
    value: u32,
    spans: [Option<PreparedWordSpan>; 2],
}

/// Atomic, pinned multi-word (`i32`) user-memory publication plan for
/// `CLONE_PARENT_SETTID`, `CLONE_CHILD_SETTID`, and `CLONE_PIDFD`.
///
/// Validates mappings under `ForkMmReservation`, resolves any nonresident or
/// read-only COW pages strictly via pure-software fault handlers OUTSIDE
/// `ForkMmReservation` (so demand fault handlers never see `fork_in_progress`
/// and MMIO mappings never receive a hardware compare-exchange probe), then
/// pins every destination under `ForkMmReservation` BEFORE any
/// `CredentialAuthorization` gate or user-memory write occurs. Once all
/// fallible checks pass, [`Self::commit_infallible`] publishes all words
/// directly via physical direct map and marks their user PTEs dirty so
/// `MAP_SHARED` file writeback preserves every store.
pub(crate) struct PreparedUserWordWrites {
    root_phys: usize,
    words: [Option<PreparedUserWord>; 3],
    len: usize,
    _mm_pin: Option<ForkMmReservation>,
}

/// RAII guard clearing bounded page-fault reclaim streaks for tracked output
/// pages on every exit path (including first-attempt reclaim failure, early
/// validation errors, and fast-path success).
#[cfg_attr(not(target_os = "none"), allow(dead_code))]
struct ReclaimStreakGuard {
    pid: ProcessId,
    pages: [usize; 6],
    len: usize,
}

#[cfg_attr(not(target_os = "none"), allow(dead_code))]
impl ReclaimStreakGuard {
    fn new(pid: ProcessId) -> Self {
        Self {
            pid,
            pages: [0usize; 6],
            len: 0,
        }
    }

    fn track(&mut self, page_va: usize) {
        let page_base = page_va & !0xfff;
        if self.len < self.pages.len() && !self.pages[..self.len].contains(&page_base) {
            self.pages[self.len] = page_base;
            self.len += 1;
        }
    }

    fn clear_page(&mut self, page_va: usize) {
        let page_base = page_va & !0xfff;
        if let Some(pos) = self.pages[..self.len].iter().position(|&p| p == page_base) {
            clear_pf_reclaim_streak(self.pid, page_base);
            self.len -= 1;
            self.pages[pos] = self.pages[self.len];
        }
    }
}

impl Drop for ReclaimStreakGuard {
    fn drop(&mut self) {
        for &page_base in &self.pages[..self.len] {
            clear_pf_reclaim_streak(self.pid, page_base);
        }
    }
}

#[cfg_attr(not(target_os = "none"), allow(dead_code))]
enum SwPageResolve {
    Progressed,
    Retry,
    Failed(crate::syscall::SyscallError),
}

/// Production tracking-and-resolution step shared by `PreparedUserWordWrites`
/// and hosted unit tests: tracks `page_va` in `reclaim_guard` *before* invoking
/// `resolve` so even a first-attempt reclaim failure clears its streak on exit.
#[cfg_attr(not(target_os = "none"), allow(dead_code))]
fn resolve_page_with_reclaim_guard<F>(
    reclaim_guard: &mut ReclaimStreakGuard,
    page_va: usize,
    resolve: F,
) -> Result<(), crate::syscall::SyscallError>
where
    F: FnOnce() -> SwPageResolve,
{
    reclaim_guard.track(page_va);
    match resolve() {
        SwPageResolve::Progressed => {
            clear_pf_reclaim_streak(reclaim_guard.pid, page_va);
            reclaim_guard.clear_page(page_va);
            Ok(())
        }
        SwPageResolve::Retry => Ok(()),
        SwPageResolve::Failed(err) => Err(err),
    }
}

impl PreparedUserWordWrites {
    /// Stage up to 3 `(user_va, value)` 32-bit writes (`user_va == 0` entries
    /// are skipped). Performs all faultable demand/COW page-in and MM pinning
    /// up front before returning.
    pub(crate) fn prepare(
        mm: &Arc<crate::process::MmLock>,
        root_phys: usize,
        entries: &[(usize, u32)],
    ) -> Result<Self, crate::syscall::SyscallError> {
        Self::prepare_with_verifier(mm, root_phys, entries, |va| {
            crate::syscall::verify_user_memory(va as *const u8, core::mem::size_of::<i32>(), true)
        })
    }

    /// Verify every requested destination lies within valid user bounds and
    /// does not target a secret page, vvar/vDSO mapping, or device-backed MMIO
    /// VMA. Invoked BEFORE `verify_word` (so MMIO mappings never receive an
    /// atomic compare-exchange probe) and re-verified under `ForkMmReservation`.
    fn validate_mappings_allowed(
        mm: &Arc<crate::process::MmLock>,
        active: &[(usize, u32)],
    ) -> Result<(), crate::syscall::SyscallError> {
        let state = mm.lock();
        for &(va, _) in active {
            let Ok(spans) = compute_child_set_tid_spans(va as u64) else {
                return Err(crate::syscall::SyscallError::EFAULT);
            };
            for &(page_va, _, _, byte_len) in &spans {
                if byte_len == 0 {
                    continue;
                }
                if state.is_secret_page(page_va)
                    || (state.vvar_va != 0 && page_va == state.vvar_va)
                    || (state.vdso_va != 0 && page_va == state.vdso_va)
                    || state.file_regions.iter().any(|(&base, fr)| {
                        fr.backing.mmio_phys_range().is_some()
                            && state.mmap_regions.get(&base).is_some_and(|entry| {
                                let end =
                                    base.saturating_add(crate::syscall::mmap_region_len(*entry));
                                page_va >= base && page_va < end
                            })
                    })
                {
                    return Err(crate::syscall::SyscallError::EFAULT);
                }
            }
        }
        Ok(())
    }

    fn prepare_with_verifier(
        mm: &Arc<crate::process::MmLock>,
        root_phys: usize,
        entries: &[(usize, u32)],
        mut verify_word: impl FnMut(usize) -> Result<(), crate::syscall::SyscallError>,
    ) -> Result<Self, crate::syscall::SyscallError> {
        let mut active = [(0usize, 0u32); 3];
        let mut count = 0usize;
        for &(va, val) in entries {
            if va != 0 {
                debug_assert!(
                    count < 3,
                    "PreparedUserWordWrites supports at most 3 outputs"
                );
                active[count] = (va, val);
                count += 1;
            }
        }
        if count == 0 {
            return Ok(Self {
                root_phys,
                words: [None; 3],
                len: 0,
                _mm_pin: None,
            });
        }

        #[cfg(target_os = "none")]
        let _ = &mut verify_word;

        #[cfg(target_os = "none")]
        #[derive(Clone, Copy)]
        enum UnresolvedKind {
            NonPresent,
            UffdWp,
            Cow,
        }

        #[cfg(target_os = "none")]
        fn resolve_unresolved_page_sw(
            mm: &Arc<crate::process::MmLock>,
            root_phys: usize,
            pid: ProcessId,
            page_va: usize,
            kind: UnresolvedKind,
        ) -> SwPageResolve {
            let page_base = page_va & !0xfff;
            let resolve_uffd_block = |uffd: Arc<crate::userfaultfd::UserfaultfdState>,
                                      uffd_va: usize,
                                      is_write: bool,
                                      is_wp: bool|
             -> SwPageResolve {
                let uffd_check = Arc::clone(&uffd);
                let mode = if is_wp {
                    crate::userfaultfd::UFFDIO_REGISTER_MODE_WP
                } else {
                    crate::userfaultfd::UFFDIO_REGISTER_MODE_MISSING
                };
                match crate::userfaultfd::handle_userfault_block_interruptible(
                    pid,
                    uffd,
                    uffd_va,
                    is_write,
                    is_wp,
                    || {
                        let mm_guard = mm.lock();
                        let registered = mm_guard
                            .lookup_uffd_for_fault(uffd_va, mode)
                            .is_some_and(|live| Arc::ptr_eq(&live, &uffd_check));
                        if !registered {
                            return false;
                        }
                        let leaf = unsafe {
                            mm::page_table::with_user_root_manager(root_phys as u64, |mgr| {
                                mgr.inspect_user_leaf(VirtAddr::new((uffd_va & !0xfff) as u64))
                            })
                        }
                        .flatten();
                        if is_wp {
                            matches!(
                                leaf,
                                Some(
                                    mm::page_table::UserLeafEntry::Leaf4K { flags, .. }
                                        | mm::page_table::UserLeafEntry::Huge2M { flags, .. }
                                ) if flags.contains(
                                    PageTableFlags::PRESENT
                                        | PageTableFlags::USER_ACCESSIBLE
                                        | mm::page_table::PTE_UFFD_WP
                                ) && !flags.contains(PageTableFlags::WRITABLE)
                            )
                        } else {
                            leaf.is_none()
                        }
                    },
                ) {
                    Ok(()) => SwPageResolve::Progressed,
                    Err(err) => SwPageResolve::Failed(err),
                }
            };
            match kind {
                UnresolvedKind::UffdWp => {
                    let uffd_opt = {
                        let mm_guard = mm.lock();
                        mm_guard.lookup_uffd_for_fault(
                            page_base,
                            crate::userfaultfd::UFFDIO_REGISTER_MODE_WP,
                        )
                    };
                    let Some(uffd) = uffd_opt else {
                        // Registration may have just been removed concurrently;
                        // restart PTE inspection instead of spuriously faulting.
                        return SwPageResolve::Retry;
                    };
                    resolve_uffd_block(uffd, page_base, true, true)
                }
                UnresolvedKind::NonPresent => {
                    match unsafe { handle_demand_page_fault(pid, page_base, true, false, true) } {
                        SharedFaultResult::Handled => SwPageResolve::Progressed,
                        SharedFaultResult::Busy | SharedFaultResult::Reentry(_) => {
                            crate::scheduler_hook::force_reschedule();
                            SwPageResolve::Retry
                        }
                        SharedFaultResult::NeedsSwapIn(swap_pte) => {
                            match crate::swap::handle_swap_in_fault_for_syscall(
                                pid, page_base, swap_pte,
                            ) {
                                Ok(()) => SwPageResolve::Progressed,
                                Err(crate::swap::SwapInSyscallError::Retry) => {
                                    crate::scheduler_hook::force_reschedule();
                                    SwPageResolve::Retry
                                }
                                Err(crate::swap::SwapInSyscallError::OutOfMemory) => {
                                    SwPageResolve::Failed(crate::syscall::SyscallError::ENOMEM)
                                }
                                Err(crate::swap::SwapInSyscallError::Fatal) => {
                                    SwPageResolve::Failed(crate::syscall::SyscallError::EFAULT)
                                }
                            }
                        }
                        SharedFaultResult::NeedsElfDemand {
                            page_base: elf_page_base,
                            mm_exec_gen,
                        } => match handle_elf_demand_page_fault(
                            pid,
                            elf_page_base,
                            mm_exec_gen,
                            true,
                            false,
                        ) {
                            Ok(_) => SwPageResolve::Progressed,
                            Err(ElfDemandFaultError::DeferredIoThrottle) => {
                                SwPageResolve::Failed(crate::syscall::SyscallError::EAGAIN)
                            }
                            Err(ElfDemandFaultError::Interrupted) => {
                                SwPageResolve::Failed(crate::syscall::SyscallError::EINTR)
                            }
                            Err(ElfDemandFaultError::Retry) => {
                                crate::scheduler_hook::force_reschedule();
                                SwPageResolve::Retry
                            }
                            Err(ElfDemandFaultError::OutOfMemory) => {
                                SwPageResolve::Failed(crate::syscall::SyscallError::ENOMEM)
                            }
                            Err(ElfDemandFaultError::Fatal | ElfDemandFaultError::Bus) => {
                                SwPageResolve::Failed(crate::syscall::SyscallError::EFAULT)
                            }
                        },
                        SharedFaultResult::NeedsUserfault {
                            uffd,
                            page_va: uffd_va,
                            is_write: uw,
                            is_wp,
                        } => resolve_uffd_block(uffd, uffd_va, uw, is_wp),
                        SharedFaultResult::NeedsReclaim => {
                            if reclaim_for_page_fault_bounded(pid, page_base) {
                                SwPageResolve::Retry
                            } else {
                                SwPageResolve::Failed(crate::syscall::SyscallError::ENOMEM)
                            }
                        }
                        SharedFaultResult::NotShared => {
                            let (_, usable, eager, _) = crate::elf_loader::user_stack_layout();
                            if !(usable..eager).contains(&page_base) {
                                return SwPageResolve::Failed(crate::syscall::SyscallError::EFAULT);
                            }
                            let Some(proc_arc) = crate::process::get_process(pid) else {
                                return SwPageResolve::Failed(crate::syscall::SyscallError::EFAULT);
                            };
                            let below_rlimit = {
                                let proc = proc_arc.lock();
                                let rlim_cur =
                                    proc.effective_rlimit(crate::process::RLIMIT_STACK).rlim_cur;
                                let stack_top = proc.mm.lock().stack_top;
                                page_base
                                    < crate::elf_loader::stack_grow_floor_from(stack_top, rlim_cur)
                            };
                            if below_rlimit {
                                return SwPageResolve::Failed(crate::syscall::SyscallError::EFAULT);
                            }
                            match crate::syscall::try_grow_user_stack(&proc_arc, page_base) {
                                Ok(()) => SwPageResolve::Progressed,
                                Err(crate::syscall::SyscallError::EAGAIN) => {
                                    crate::scheduler_hook::force_reschedule();
                                    SwPageResolve::Retry
                                }
                                Err(crate::syscall::SyscallError::ENOMEM) => {
                                    if reclaim_for_page_fault_bounded(pid, page_base) {
                                        SwPageResolve::Retry
                                    } else {
                                        SwPageResolve::Failed(crate::syscall::SyscallError::ENOMEM)
                                    }
                                }
                                Err(crate::syscall::SyscallError::EINVAL)
                                    if mm.lock().stack_floor_committed <= page_base =>
                                {
                                    SwPageResolve::Progressed
                                }
                                Err(_) => {
                                    SwPageResolve::Failed(crate::syscall::SyscallError::EFAULT)
                                }
                            }
                        }
                        SharedFaultResult::Fatal(CowFaultFailure::OutOfMemory) => {
                            SwPageResolve::Failed(crate::syscall::SyscallError::ENOMEM)
                        }
                        SharedFaultResult::Fatal(_) => {
                            SwPageResolve::Failed(crate::syscall::SyscallError::EFAULT)
                        }
                    }
                }
                UnresolvedKind::Cow => match unsafe { handle_cow_page_fault(pid, page_base) } {
                    CowFaultResult::Handled => SwPageResolve::Progressed,
                    CowFaultResult::Busy | CowFaultResult::SwapOutInProgress => {
                        crate::scheduler_hook::force_reschedule();
                        SwPageResolve::Retry
                    }
                    CowFaultResult::NeedsReclaim => {
                        if reclaim_for_page_fault_bounded(pid, page_base) {
                            SwPageResolve::Retry
                        } else {
                            SwPageResolve::Failed(crate::syscall::SyscallError::ENOMEM)
                        }
                    }
                    CowFaultResult::Fatal(CowFaultFailure::OutOfMemory) => {
                        SwPageResolve::Failed(crate::syscall::SyscallError::ENOMEM)
                    }
                    CowFaultResult::NotCow | CowFaultResult::Fatal(_) => {
                        SwPageResolve::Failed(crate::syscall::SyscallError::EFAULT)
                    }
                },
            }
        }

        const MAX_PIN_RETRIES: usize = 32;
        #[cfg(target_os = "none")]
        let mut saw_transient = false;
        #[cfg(target_os = "none")]
        let current_pid =
            crate::process::current_pid().ok_or(crate::syscall::SyscallError::EFAULT)?;
        #[cfg(target_os = "none")]
        let mut reclaim_guard = ReclaimStreakGuard::new(current_pid);
        for _ in 0..MAX_PIN_RETRIES {
            // Phase 1: Acquire `ForkMmReservation` to check exclusions and
            // inspect leaf PTEs against a stable VMA layout.
            let mm_pin = ForkMmReservation::acquire_waiting(Arc::clone(mm))
                .map_err(|_| crate::syscall::SyscallError::EAGAIN)?;

            Self::validate_mappings_allowed(mm, &active[..count])?;

            #[cfg(target_os = "none")]
            {
                use mm::page_table::UserLeafEntry;

                let mut words: [Option<PreparedUserWord>; 3] = [None; 3];
                let mut unresolved: [(usize, UnresolvedKind); 6] =
                    [(0, UnresolvedKind::NonPresent); 6];
                let mut unresolved_len = 0usize;

                for (slot_idx, &(va, val)) in active[..count].iter().enumerate() {
                    let spans = compute_child_set_tid_spans(va as u64)
                        .map_err(|_| crate::syscall::SyscallError::EFAULT)?;
                    let mut resolved: [Option<PreparedWordSpan>; 2] = [None; 2];
                    let mut slot_ok = true;
                    for (span_idx, &(page_va, page_off, byte_start, byte_len)) in
                        spans.iter().enumerate()
                    {
                        if byte_len == 0 {
                            continue;
                        }
                        let leaf = unsafe {
                            mm::page_table::with_user_root_manager(root_phys as u64, |mgr| {
                                mgr.inspect_user_leaf(VirtAddr::new(page_va as u64))
                            })
                        }
                        .flatten();
                        let phys_base = match leaf {
                            Some(UserLeafEntry::Leaf4K { frame, flags })
                                if flags.contains(
                                    PageTableFlags::PRESENT
                                        | PageTableFlags::USER_ACCESSIBLE
                                        | PageTableFlags::WRITABLE,
                                ) && !flags.contains(mm::page_table::PTE_UFFD_WP)
                                    && !crate::vdso::is_shared_frame(frame) =>
                            {
                                Some(frame.start_address())
                            }
                            Some(UserLeafEntry::Huge2M { frame, flags })
                                if flags.contains(
                                    PageTableFlags::PRESENT
                                        | PageTableFlags::USER_ACCESSIBLE
                                        | PageTableFlags::WRITABLE,
                                ) && !flags.contains(mm::page_table::PTE_UFFD_WP) =>
                            {
                                let offset_in_2m = (page_va & (mm::HUGE_PAGE_2M_SIZE - 1)) as u64;
                                Some(frame.start_address() + offset_in_2m)
                            }
                            Some(
                                UserLeafEntry::Leaf4K { flags, .. }
                                | UserLeafEntry::Huge2M { flags, .. },
                            ) if !flags.contains(PageTableFlags::USER_ACCESSIBLE) => {
                                return Err(crate::syscall::SyscallError::EFAULT);
                            }
                            Some(UserLeafEntry::Leaf4K { frame, .. })
                                if crate::vdso::is_shared_frame(frame) =>
                            {
                                return Err(crate::syscall::SyscallError::EFAULT);
                            }
                            other => {
                                slot_ok = false;
                                let kind = match other {
                                    None => UnresolvedKind::NonPresent,
                                    Some(
                                        UserLeafEntry::Leaf4K { flags, .. }
                                        | UserLeafEntry::Huge2M { flags, .. },
                                    ) if flags.contains(mm::page_table::PTE_UFFD_WP) => {
                                        UnresolvedKind::UffdWp
                                    }
                                    Some(_) => UnresolvedKind::Cow,
                                };
                                if unresolved_len < unresolved.len()
                                    && !unresolved[..unresolved_len]
                                        .iter()
                                        .any(|&(p, _)| p == page_va)
                                {
                                    unresolved[unresolved_len] = (page_va, kind);
                                    unresolved_len += 1;
                                }
                                None
                            }
                        };
                        if let Some(phys_base) = phys_base {
                            // Clear any bounded reclaim streak for this page as
                            // soon as Phase 1 confirms it is resolved.
                            reclaim_guard.clear_page(page_va);
                            resolved[span_idx] = Some(PreparedWordSpan {
                                page_va,
                                phys_base,
                                page_off,
                                byte_start,
                                byte_len,
                            });
                        }
                    }
                    if slot_ok {
                        words[slot_idx] = Some(PreparedUserWord {
                            user_va: va,
                            value: val,
                            spans: resolved,
                        });
                    }
                }

                // Fast path: all destinations are already mapped writable
                // non-MMIO/non-vDSO/non-secret under `mm_pin`.
                // (`reclaim_guard` clears any remaining tracked streaks on drop.)
                if unresolved_len == 0 {
                    return Ok(Self {
                        root_phys,
                        words,
                        len: count,
                        _mm_pin: Some(mm_pin),
                    });
                }

                // Slow path: drop `ForkMmReservation` BEFORE pure-software
                // fault resolution so demand-page and swap-in handlers never
                // see `fork_in_progress == true` and never deadlock, while
                // keeping ZERO hardware probes on MMIO mappings.
                // Resolve ONLY the first unresolved page and immediately
                // restart Phase 1 PTE inspection so any concurrent change
                // (e.g., UFFD unprotecting multiple pages during a blocking
                // wait) is observed live rather than acting on a stale snapshot.
                drop(mm_pin);
                let (page_va, kind) = unresolved[0];
                resolve_page_with_reclaim_guard(&mut reclaim_guard, page_va, || {
                    resolve_unresolved_page_sw(mm, root_phys, current_pid, page_va, kind)
                })?;
                saw_transient = true;
                continue;
            }

            #[cfg(not(target_os = "none"))]
            {
                let _ = root_phys;
                // Release `ForkMmReservation` BEFORE invoking faultable
                // `verify_word` (mirroring bare-metal demand-fault safety),
                // then re-acquire and re-validate exclusions before returning.
                drop(mm_pin);
                for &(va, _) in &active[..count] {
                    verify_word(va)?;
                }
                let mm_pin = ForkMmReservation::acquire_waiting(Arc::clone(mm))
                    .map_err(|_| crate::syscall::SyscallError::EAGAIN)?;
                Self::validate_mappings_allowed(mm, &active[..count])?;
                let mut words: [Option<PreparedUserWord>; 3] = [None; 3];
                for (slot_idx, &(va, val)) in active[..count].iter().enumerate() {
                    words[slot_idx] = Some(PreparedUserWord {
                        user_va: va,
                        value: val,
                        spans: [None, None],
                    });
                }
                return Ok(Self {
                    root_phys,
                    words,
                    len: count,
                    _mm_pin: Some(mm_pin),
                });
            }
        }

        #[cfg(target_os = "none")]
        if saw_transient {
            return Err(crate::syscall::SyscallError::EAGAIN);
        }
        Err(crate::syscall::SyscallError::EFAULT)
    }

    /// Mapping-stable writable preflight for a single 4-byte user word (used by
    /// non-`CLONE_VM` `CLONE_CHILD_SETTID` / `CLONE_CHILD_CLEARTID` preflight)
    /// so MMIO/secret/vvar/vDSO exclusions are enforced under `ForkMmReservation`
    /// without ever issuing a hardware compare-exchange probe on MMIO mappings.
    pub(crate) fn preflight_writable(
        mm: &Arc<crate::process::MmLock>,
        root_phys: usize,
        va: usize,
    ) -> Result<(), crate::syscall::SyscallError> {
        let plan = Self::prepare(mm, root_phys, &[(va, 0)])?;
        drop(plan);
        Ok(())
    }

    /// Infallibly write every prepared user word while `ForkMmReservation` pins
    /// the target mappings, marking each modified user leaf PTE dirty so
    /// `MAP_SHARED` file writeback (`msync`/unmap) observes every store.
    /// Never faults, allocates, or blocks.
    pub(crate) fn commit_infallible(&self) {
        for word in self.words[..self.len].iter().flatten() {
            let bytes = word.value.to_ne_bytes();
            #[cfg(target_os = "none")]
            {
                for span in word.spans.iter().flatten() {
                    unsafe {
                        write_tid_slice_to_frame(
                            span.phys_base,
                            span.page_off,
                            &bytes[span.byte_start..span.byte_start + span.byte_len],
                        );
                        let _ =
                            mm::page_table::with_user_root_manager(self.root_phys as u64, |mgr| {
                                mgr.mark_present_leaf_dirty(VirtAddr::new(span.page_va as u64))
                            });
                    }
                }
            }
            #[cfg(not(target_os = "none"))]
            {
                let _ = (bytes, self.root_phys);
                let _ = crate::process::store_user_tid_word(word.user_va, word.value);
            }
        }
    }
}

/// Publish `child_view_pid` to the child's own address space after COW cloning
/// completes and before the child becomes runnable.
///
/// Infallible by construction: `prepare_child_set_tid_plan` already verified
/// every target PTE under `ForkMmReservation` and pre-allocated every needed
/// replacement / split-PT frame before the COW commit point.
fn apply_child_set_tid_plan(
    child_memory_space: usize,
    child_user_memory_space: usize,
    child_view_pid: ProcessId,
    plan: &mut ChildSetTidPlan,
) {
    use mm::page_table::UserLeafEntry;

    if plan.pages[0].is_none() && plan.pages[1].is_none() {
        return;
    }
    let tid_bytes = (child_view_pid as i32).to_ne_bytes();
    let mut deferred_free: [Option<PhysFrame<Size4KiB>>; 2] = [None, None];

    unsafe {
        let _ = mm::page_table::with_user_root_manager_sync(
            child_memory_space as u64,
            child_user_memory_space as u64,
            |mgr| {
                // Pre-validate every prepared span is still present (guaranteed
                // by `ChildMmPublishGuard`) before mutating either span.
                for slot in plan.pages.iter() {
                    let Some(page_plan) = slot.as_ref() else {
                        continue;
                    };
                    let virt = VirtAddr::new(page_plan.page_va as u64);
                    let page = Page::containing_address(virt);
                    let present = mgr.lookup_present_leaf_mut(page).is_ok()
                        || matches!(
                            mgr.inspect_user_leaf(virt),
                            Some(UserLeafEntry::Huge2M { flags, .. })
                                if flags.contains(PageTableFlags::WRITABLE)
                                    || flags.contains(cow_flag())
                        );
                    if !present {
                        debug_assert!(
                            false,
                            "prepared CLONE_CHILD_SETTID destination evicted despite ChildMmPublishGuard"
                        );
                        return ((), false);
                    }
                }
                for (idx, slot) in plan.pages.iter_mut().enumerate() {
                    let Some(page_plan) = slot.as_mut() else {
                        continue;
                    };
                    let virt = VirtAddr::new(page_plan.page_va as u64);
                    if let Some(pt_frame) = page_plan.split_pt_frame.take() {
                        let mut slots = [Some(pt_frame)];
                        let mut used = [None; 3];
                        let mut alloc = PreallocTableSlice {
                            slots: &mut slots,
                            used: &mut used,
                            used_len: 0,
                        };
                        let _ = mgr.split_user_2m_to_4k_no_flush(virt, &mut alloc);
                        if let Some(unused) = slots[0].take() {
                            page_plan.split_pt_frame = Some(unused);
                        }
                    }

                    let page = Page::containing_address(virt);
                    let slice =
                        &tid_bytes[page_plan.byte_start..page_plan.byte_start + page_plan.byte_len];
                    let mark_dirty = match mgr.lookup_present_leaf_mut(page) {
                        Ok(mut leaf) => {
                            let flags = leaf.flags();
                            let old_frame = leaf.frame();
                            if flags.contains(cow_flag()) {
                                let Some(new_frame) = page_plan.cow_frame.take() else {
                                    debug_assert!(
                                        false,
                                        "missing pre-allocated COW frame for child_tid"
                                    );
                                    continue;
                                };
                                let old_v = mm::try_phys_to_virt(old_frame.start_address(), 4096);
                                let new_v = mm::try_phys_to_virt(new_frame.start_address(), 4096);
                                let (Some(old_v), Some(new_v)) = (old_v, new_v) else {
                                    page_plan.cow_frame = Some(new_frame);
                                    debug_assert!(false, "child_tid COW frame outside direct map");
                                    continue;
                                };
                                core::ptr::copy_nonoverlapping(
                                    old_v.as_ptr::<u8>(),
                                    new_v.as_mut_ptr::<u8>(),
                                    4096,
                                );
                                write_tid_slice_to_frame(
                                    new_frame.start_address(),
                                    page_plan.page_off,
                                    slice,
                                );
                                core::sync::atomic::compiler_fence(Ordering::Release);
                                let mut new_flags = flags;
                                new_flags.remove(cow_flag());
                                new_flags.remove(cow_readonly_flag());
                                new_flags.insert(PageTableFlags::WRITABLE | PageTableFlags::DIRTY);
                                if leaf.replace(old_frame, new_frame, new_flags).is_ok() {
                                    let old_phys = old_frame.start_address().as_u64() as usize;
                                    if PAGE_REF_COUNT.release(old_phys) == CowPageRelease::Last {
                                        deferred_free[idx] = Some(old_frame);
                                    }
                                } else {
                                    page_plan.cow_frame = Some(new_frame);
                                    debug_assert!(false, "child_tid leaf.replace failed");
                                }
                                false
                            } else if flags.contains(PageTableFlags::WRITABLE) {
                                write_tid_slice_to_frame(
                                    old_frame.start_address(),
                                    page_plan.page_off,
                                    slice,
                                );
                                true
                            } else {
                                false
                            }
                        }
                        Err(_) => {
                            if let Some(UserLeafEntry::Huge2M { frame, flags }) =
                                mgr.inspect_user_leaf(virt)
                            {
                                if flags.contains(PageTableFlags::WRITABLE)
                                    && !flags.contains(cow_flag())
                                {
                                    let sub_base = frame.start_address()
                                        + (page_plan.page_va & (mm::HUGE_PAGE_2M_SIZE - 1)) as u64;
                                    write_tid_slice_to_frame(sub_base, page_plan.page_off, slice);
                                    true
                                } else {
                                    false
                                }
                            } else {
                                debug_assert!(
                                    false,
                                    "prepared CLONE_CHILD_SETTID page missing during apply"
                                );
                                false
                            }
                        }
                    };
                    if mark_dirty {
                        // Direct-map writes bypass hardware page-table walking;
                        // mark the child leaf DIRTY so MAP_SHARED file pages
                        // preserve dirty state for writeback/unmap.
                        let _ = mgr.mark_present_leaf_dirty(virt);
                    }
                }
                ((), false)
            },
        );
    }

    let mut frame_alloc = FrameAllocator::new();
    for frame in deferred_free.into_iter().flatten() {
        frame_alloc.deallocate_frame(frame);
    }
}

struct PreparedForkState {
    shared_ranges: InlineSharedRanges,
    mmio_ranges: InlineSharedRanges,
    file_ranges: InlineSharedRanges,
    skip_ranges: InlineSharedRanges,
    skip_lazy_ranges: InlineSharedRanges,
    child_fd_count: u64,
    charge_guard: ForkChargeGuard,
    child_cpuset_id: u32,
    child_vdso_va: usize,
    /// Pre-acquired shared mapping refcount for `VDSO_TIMENS_FRAME` whenever the
    /// child enters a non-root `TimeNamespace` that is unfrozen or already has
    /// non-zero clock offsets.
    timens_vdso_guard: TimensVdsoGuard,
    /// Pre-validated, pre-allocated `CLONE_CHILD_SETTID` publication plan.
    child_set_tid_plan: ChildSetTidPlan,
}

/// Phase 1 of `fork_inner`: copy context, FDs, capabilities, VFS,
/// MmState, and reserve cgroup charges. Marked `#[inline(never)]` so its large
/// debug stack frame (including the 4 KiB shared-capability histogram) unwinds
/// completely before `copy_page_table_cow_with_shared` descends into page-table
/// cloning and buddy allocation.
#[inline(never)]
fn fork_prepare_child_state(
    parent: &mut crate::process::Process,
    child_process: &ProcessArc,
    parent_root: usize,
    inherited_rlimit_nproc: crate::process::RLimit,
    child_signal_frames: crate::signal_frame::SignalFrameTracker,
    clone_config: &mut ForkCloneConfig,
) -> Result<(PreparedForkState, Option<crate::fs_context::FsContextState>), ForkError> {
    // Snapshot shared-anonymous ranges while the parent MmState is
    // already locked below. The admitted temporary vector lives through the
    // PT transaction and is dropped only after the child view is prepared.
    let mut shared_ranges = InlineSharedRanges::new();
    let mut mmio_ranges = InlineSharedRanges::new();
    let mut file_ranges = InlineSharedRanges::new();
    let mut skip_ranges = InlineSharedRanges::new();
    let mut skip_lazy_ranges = InlineSharedRanges::new();
    // fork-DF diagnosis: coarse stage tags (debug builds only).
    #[cfg(debug_assertions)]
    kprintln!("[FORKDIAG] FD1 reservation");

    // stress fix: the caller passes the child it already holds. Looking it
    // up here took PROCESS_TABLE under the parent PCB guard (PCB -> PROCESS_TABLE,
    // the reverse of the canonical order) and deadlocked against a path that
    // holds the table while it locks this parent: a child's group-exit report
    // (`notify_parent_of_group_exit`) while the parent forks the next child.
    let mut child = child_process.lock();
    // Install before any fallible operation so rollback releases the
    // tracker's heap charge with the unpublished child, outside PCB locks.
    child.signal_frames = child_signal_frames;

    // For a Ring-3 fork, capture the parent's LIVE FPU/SIMD/XSAVE state
    // saved on the active syscall kernel stack (`arch/syscall.rs` xsave64/fxsave64)
    // instead of stale `parent.context.fx` so the child inherits exact live x87,
    // SSE, and AVX register state across `fork()`.
    let mut inherited_fpu = false;
    let ring3_user_frame = crate::syscall::with_current_syscall_frame_and_fpu(|frame, fx| {
        inherited_fpu = crate::fpu::copy_fpu_state_into_default(&mut child.context.fx.data, fx);
        *frame
    });
    if ring3_user_frame.is_some() {
        child.fpu_used = inherited_fpu;
    } else {
        child.context = parent.context;
        child.fpu_used = parent.fpu_used;
    }
    child.user_stack = parent.user_stack;
    // SMP affinity and cpuset were snapshotted before scheduler admission.
    // Defer notify_cpuset_task_joined until after all fallible
    // operations complete. If fork_inner fails after the notification,
    // the counter is incremented but never decremented (cpuset DoS).

    // entry-state-keyed child resume model.
    //
    // A Ring-3 parent forks from INSIDE a syscall. The child must resume at
    // the SYSCALL RETURN POINT with the parent's CURRENT user frame and
    // rax = 0; forcing context.cs/ss to the user selectors below makes the
    // scheduler's `next_cs & 3 == 3` check select switch_to_user, whose
    // user-canonical rip/rsp validation the frame now satisfies.
    //
    // The previous code built a CHIMERA for this case: user CS from the
    // STALE parent.context, plus — because `used = kernel_top - user_rsp`
    // overflowed the copy guard — a KERNEL rsp from the fallback rebase
    // below. switch_to_user's canonicality guard then executed its ud2 arm
    // on the child's first dispatch (#UD at switch_to_user+0x18e; observed
    // on the first Ring-3 fork this kernel ever ran, stress-v2 memory
    // profile). The kernel-stack copy/rebase model below is retained for
    // KERNEL-context parents only (their context.cs is a kernel selector,
    // dispatched via switch_context; with_current_syscall_frame returns
    // None outside an active syscall window, which is exactly the
    // entry-state discriminator D1-ARC-ENTRY-STATE prescribes).
    if let Some(frame) = ring3_user_frame {
        // Validate BEFORE seeding the child. `frame.rsp` and
        // `frame.rcx` come straight from the SYSCALL entry stub with no
        // validation, and the child's first dispatch runs
        // `switch_to_user`'s canonicality guard, whose failure arm is a
        // Ring-0 `ud2` -> kernel panic. Unprivileged code could therefore
        // weaponize `mov rsp, <non-canonical>; syscall` into a kernel kill.
        // `< USER_SPACE_TOP` (0x0000_8000_0000_0000) is exactly the guard's
        // condition: below 2^47 implies both canonical and bit47 == 0. A
        // merely-unmapped (but canonical) user rsp/rip stays allowed — that
        // faults in Ring 3 and terminates the child with SIGSEGV, which is
        // correct Linux behavior, not a kernel bug.
        const USER_ADDR_LIMIT: u64 = crate::usercopy::USER_SPACE_TOP as u64;
        let (parent_rip, parent_rflags) = parent
            .ptrace_irq_rip_rflags
            .rip_rflags()
            .unwrap_or((frame.rcx, frame.r11));
        let child_rsp = if clone_config.stack_top != 0 {
            clone_config.stack_top
        } else {
            frame.rsp
        };
        if child_rsp >= USER_ADDR_LIMIT || parent_rip >= USER_ADDR_LIMIT {
            return Err(ForkError::InvalidUserFrame);
        }
        // SYSCALL entry saved: rcx = user RIP, r11 = user RFLAGS (or separated
        // by a ptrace overlay). switch_to_user returns via IRETQ so independent
        // RCX/R11 and RIP/RFLAGS are preserved verbatim, and sanitizes RFLAGS.
        child.context.rax = 0; // fork() returns 0 in the child
        child.context.rbx = frame.rbx;
        child.context.rcx = frame.rcx;
        child.context.rdx = frame.rdx;
        child.context.rsi = frame.rsi;
        child.context.rdi = frame.rdi;
        child.context.rbp = frame.rbp;
        child.context.rsp = child_rsp; // user RSP (or caller-provided clone stack)
        if clone_config.stack_top != 0 {
            child.user_stack = Some(VirtAddr::new(child_rsp));
        }
        child.context.r8 = frame.r8;
        child.context.r9 = frame.r9;
        child.context.r10 = frame.r10;
        child.context.r11 = frame.r11;
        child.context.r12 = frame.r12;
        child.context.r13 = frame.r13;
        child.context.r14 = frame.r14;
        child.context.r15 = frame.r15;
        child.context.rip = parent_rip; // user return RIP
                                        // Clear kernel-forced single-step TF inherited from parent (`TIF_FORCED_TF`).
        child.context.rflags = if parent.ptrace_forced_tf {
            parent_rflags & !0x0100
        } else {
            parent_rflags
        };
        // cs/ss MUST be forced: the parent's saved context.cs is a KERNEL
        // selector (both switch_context and switch_to_user save-halves
        // store the live `mov ax, cs` — i.e. the kernel CS active at
        // save time), so inheriting it routes the child through the
        // scheduler's `next_cs & 3 == 3` check into switch_context, which
        // `ret`s into the USER rsp set above (#PF at RIP=user-stack
        // garbage; observed addr=0x1). Same idiom as the CLONE_VM child
        // path (syscall.rs).
        child.context.cs = 0x23; // USER_CODE_SELECTOR
        child.context.ss = 0x1b; // USER_DATA_SELECTOR
    } else {
        // F2 FIX (no-current-user-frame fork): the kernel-stack copy/rebase
        // model below is valid ONLY for a kernel-context parent. Reaching it
        // with a Ring-3 parent means the syscall-frame window was absent or
        // disowned while a user task was mid-fork; seeding the child from
        // `parent.context` would then rebuild exactly the chimera the ST-K3
        // fix above removed (kernel rsp under user selectors -> ud2 in
        // switch_to_user), so refuse instead of guessing a resume state.
        //
        // `memory_space == 0` is this kernel's kernel-thread discriminator
        // (same idiom as the OOM candidate's `is_kernel_thread`, process.rs),
        // and it is independent of the frame window rather than derived from
        // it — a disowned frame cannot forge a user parent into a kernel one.
        //
        // The refusal precedes publication: `sys_fork` maps every
        // `fork_inner` error through `cleanup_partial_child` plus the
        // scheduler-permit drop, so no child PCB, PID chain entry, or cgroup
        // charge survives. `InvalidUserFrame` surfaces as EFAULT.
        if !kernel_stack_resume_is_admissible(parent.memory_space) {
            return Err(ForkError::InvalidUserFrame);
        }
        // 子进程使用自己的内核栈（由 create_process -> allocate_kernel_stack 分配）
        // 复制父进程内核栈内容以保持返回路径一致
        let parent_top = parent.kernel_stack_top.as_u64();
        let parent_rsp = parent.context.rsp;
        let child_top = child.kernel_stack_top.as_u64();

        // 计算父进程已使用的栈空间
        let used = parent_top.saturating_sub(parent_rsp);
        let parent_stack_size = parent_top.saturating_sub(parent.kernel_stack.as_u64());

        if child_top != 0 && used > 0 && used <= parent_stack_size {
            // 子进程栈顶减去相同使用量 = 子进程 RSP
            let child_rsp = child_top - used;

            // 复制父栈内容到子栈
            unsafe {
                core::ptr::copy_nonoverlapping(
                    parent_rsp as *const u8,
                    child_rsp as *mut u8,
                    used as usize,
                );
            }

            child.context.rsp = child_rsp;

            // 调整 RBP（如果它指向父栈范围内）
            if parent.context.rbp >= parent_rsp && parent.context.rbp <= parent_top {
                // RBP 相对偏移保持不变
                let rbp_offset = parent.context.rbp - parent_rsp;
                child.context.rbp = child_rsp + rbp_offset;
            } else {
                // RBP 不在栈范围内，直接使用子栈顶
                child.context.rbp = child_rsp;
            }
        } else if child_top != 0 {
            // 无法复制栈，使用子栈顶作为起点
            child.context.rsp = child_top;
            child.context.rbp = child_top;
        }
        // 如果 child_top == 0，保持父进程的 rsp/rbp（回退到共享栈）
    }

    // Clone fd_table with bounded fallibility.
    // clone_box() is still infallible (Box::new), but we pre-validate
    // the fd count fits in memory. With MAX_FD=256, total alloc is ~128KB.
    // If fd_table is excessively large, fail early.
    // Both tables are locked for the copy (parent then
    // child; the child is not yet visible to any other path).
    {
        let parent_files = parent.files.lock();
        let mut child_files = child.files.lock();
        if parent_files.fd_table.len() > crate::process::MAX_FD as usize {
            return Err(ForkError::MemoryAllocationFailed);
        }
        child_files
            .fd_table
            .ensure_capacity_for(parent_files.fd_table.len())
            .map_err(|_| ForkError::MemoryAllocationFailed)?;
        child_files
            .cloexec_fds
            .ensure_capacity_for(parent_files.cloexec_fds.len())
            .map_err(|_| ForkError::MemoryAllocationFailed)?;
        if parent_files.cloexec_fds.has_high_words() {
            child_files
                .cloexec_fds
                .ensure_high_words_len(parent_files.cloexec_fds.high_words_len())
                .map_err(|_| ForkError::MemoryAllocationFailed)?;
        }
        for (&fd, desc) in parent_files.fd_table.iter() {
            let cloned = desc
                .try_clone_box()
                .map_err(|_| ForkError::MemoryAllocationFailed)?;
            if child_files
                .fd_table
                .insert_unique_reserved(fd, cloned)
                .is_err()
            {
                panic!("fork FD snapshot violated unique reserved publication");
            }
        }

        // 克隆 close-on-exec 标记集合
        // BTreeSet::clone() is infallible but bounded by MAX_FD=256
        // (~12KB worst case). Accepted risk documented.
        for fd in parent_files.cloexec_fds.iter() {
            if child_files.cloexec_fds.insert_reserved(fd).is_err() {
                panic!("fork CLOEXEC snapshot exceeded prepared capacity");
            }
        }
        child_files.appraised_script_fds = parent_files.appraised_script_fds;
        if parent_files.has_high_appraised_script_fds() {
            child_files
                .ensure_high_reservations_stride(parent_files.high_reservations_stride())
                .map_err(|_| ForkError::MemoryAllocationFailed)?;
            child_files.copy_high_appraised_script_fds_from(&parent_files);
        }

        // 克隆能力表（尊重 CLOFORK 标志），在仍持有 `parent_files` 的情况下完成
        // (`FilesTable -> CapTable` 既定锁序)，避免兄弟线程在拷贝 FD 与克隆能力表之间
        // 并发关闭 FD 并撤销对应槽位；并在共享能力表时将子进程引用计数对账为子进程
        // 实际继承的 FD 数量 (#434 cap-2)。
        let child_cap_counts = if parent.capability_table_is_shared() {
            Some(
                crate::process::build_cap_refcount_histogram(
                    child_files.fd_table.values(),
                    child_files.fd_table.len(),
                )
                .map_err(|_| ForkError::MemoryAllocationFailed)?,
            )
        } else {
            None
        };
        drop(child_files);
        parent
            .try_populate_capability_table_for_fork(&child, child_cap_counts.as_deref())
            .map_err(|_| ForkError::MemoryAllocationFailed)?;
    }

    // Inherit POSIX resource limits across fork (POSIX: child inherits
    // the parent's rlimits, using the exact authoritative `RLIMIT_NPROC` pair
    // synchronized with standalone admission so concurrent `prlimit64` cannot
    // cause admission/inheritance skew).
    let mut inherited_rlimits = parent.effective_rlimits();
    inherited_rlimits[crate::process::RLIMIT_NPROC] = inherited_rlimit_nproc;
    child.thread_group.set_rlimits(inherited_rlimits);

    // M0 item 5: inherit signal dispositions + blocked mask across fork (POSIX).
    // Child is unpublished, so use `copy_from_unpublished` (or reset caught
    // handlers to `SIG_DFL` while preserving `SIG_IGN` when `CLONE_CLEAR_SIGHAND`).
    if clone_config.clear_sighand {
        child
            .sigactions
            .copy_from_clearing_handlers(&parent.sigactions, false);
    } else {
        child.sigactions.copy_from_unpublished(&parent.sigactions);
    }
    child.blocked = parent.blocked;
    // POSIX/Linux fork(2) inherits the parent's alternate signal stack.
    child.sigaltstack = parent.sigaltstack;
    // POSIX/Linux fork(2) inherits process group, session, and
    // controlling terminal; child starts with has_execed = false.
    child.thread_group.inherit_job_control(&parent.thread_group);

    child.time_slice = parent.time_slice;
    child.cpu_time = 0;

    // Reject SCHED_DEADLINE fork without SCHED_FLAG_RESET_ON_FORK under the
    // held parent PCB lock so a concurrent `sched_setattr(parent, SCHED_DEADLINE)`
    // after the pre-fork check can never spawn an unadmitted DL child.
    if parent.sched_policy == crate::sched_policy::SCHED_DEADLINE && !parent.sched_reset_on_fork {
        return Err(ForkError::SchedulerAdmissionFailed);
    }

    // Priority Inheritance + Wave 3: inherit scheduling policy, nice,
    // RT/deadline params (honoring SCHED_RESET_ON_FORK), and base priority.
    // pi_boosts and waiting_on_futex remain empty for the child.
    child.inherit_sched_from(parent);
    child.oom_score_adj = parent.oom_score_adj;
    child.pdeathsig = 0;
    child.is_child_subreaper = false;
    child.has_child_subreaper = parent.has_child_subreaper || parent.is_child_subreaper;
    if !parent.environ.is_empty() {
        if let Ok(env_copy) = mm::AdmittedVec::try_copy_from_slice(
            mm::HeapClass::CoreProcess,
            parent.environ.as_slice(),
        ) {
            child.environ = env_copy;
        }
    }
    if !parent.cmdline.is_empty() {
        if let Ok(cmd_copy) = mm::AdmittedVec::try_copy_from_slice(
            mm::HeapClass::CoreProcess,
            parent.cmdline.as_slice(),
        ) {
            child.cmdline = cmd_copy;
        }
    }

    // Re-check `CLONE_NEWUSER` chroot restriction under `parent` lock BEFORE
    // mutating `child.fs` so `displaced_fs_state` is never dropped under PCB locks.
    if clone_config.new_user_ns.is_some() && parent.fs.is_chrooted() {
        return Err(ForkError::SecurityDenied);
    }

    // fork deep-copies root/cwd/umask into the child's own
    // (already admitted) handle; when `CLONE_NEWNS` rebound the mount
    // namespace, install the rebound root/cwd instead.
    let displaced_fs_state =
        if let Some((rebound_state, rebound_umask)) = clone_config.new_mount_fs_state.take() {
            child.fs.set_umask(rebound_umask);
            Some(child.fs.replace(rebound_state))
        } else {
            child.fs.copy_from(&parent.fs);
            None
        };

    // Build the child's independent MmState from the
    // parent's shared mm. This replaces the old per-field copies of
    // brk_start, brk, elf_charged_bytes, mmap_regions, and next_mmap_addr.
    //
    // Inherit parent's ELF loader charges so the child's cgroup
    // accounting is complete under worst-case COW semantics.  The exact
    // charge is derived from this same locked snapshot and reserved below,
    // before the parent-PTE commit.
    //
    // Strip transient PENDING_* flags when cloning committed
    // regions into the child, preserving persistent per-region flags (e.g.
    // PROT_NONE) so the child inherits correct region metadata.
    //
    // Fallible pre-allocation — BTreeMap::collect() uses
    // infallible allocation; 65536 entries can exhaust the 1 MiB kernel heap.
    // We pre-allocate into a Vec first to detect OOM early.
    //
    // Lock ordering: Process (held) → MmState — never reverse.
    let (fork_charge_bytes, fork_swap_bytes, child_vdso_va, child_set_tid_plan) = {
        let parent_mm = parent.mm.lock();

        // Re-check every transient at the actual snapshot point.  The early
        // check rejects quickly; this one prevents a CLONE_VM sibling from
        // opening a prepare window before the metadata/charge snapshot.
        if parent_mm.brk_in_progress || parent_mm.stack_grow_in_progress {
            return Err(ForkError::MmapTransientState);
        }
        debug_assert!(
            parent_mm.fork_in_progress,
            "fork snapshot must own the shared-MM reservation"
        );

        let mut charge_bytes = 0u64;
        let mut inherited_count = 0usize;
        let mut dontfork_vm_charged = 0u64;
        let mut dontfork_ranges = InlineSharedRanges::new();
        let has_madv_flags = !parent_mm.madv_flags.is_empty();
        for (&base, entry) in parent_mm.mmap_regions.iter() {
            let entry: &crate::syscall::MmapEntry = entry;
            if entry.has_transient() {
                return Err(ForkError::MmapTransientState);
            }
            let rlen = crate::syscall::mmap_region_len(*entry);
            let end = base
                .checked_add(rlen)
                .ok_or(ForkError::MemoryAllocationFailed)?;
            let madv = if has_madv_flags {
                parent_mm.query_madv_flags(base)
            } else {
                0
            };
            if (madv & crate::process::VMA_MADV_DONTFORK) != 0 {
                skip_ranges
                    .try_push((base, end))
                    .map_err(|_| ForkError::MemoryAllocationFailed)?;
                if entry.is_lazy_anon() && !entry.is_shared() && !entry.is_prot_none() {
                    skip_lazy_ranges
                        .try_push((base, end))
                        .map_err(|_| ForkError::MemoryAllocationFailed)?;
                } else if entry.is_file()
                    && !entry.is_shared()
                    && !entry.is_prot_none()
                    && parent_mm
                        .file_regions
                        .get(&base)
                        .is_some_and(|fr| !fr.shared && fr.is_demand_paged())
                {
                    // Tag bit 0 on page-aligned `end` to distinguish demand-paged
                    // private-file skips from lazy-anon skips without growing `PreparedForkState`.
                    skip_lazy_ranges
                        .try_push((base, end | 1))
                        .map_err(|_| ForkError::MemoryAllocationFailed)?;
                } else if entry.is_file()
                    && entry.is_shared()
                    && !entry.is_prot_none()
                    && parent_mm.file_regions.get(&base).is_some_and(|fr| {
                        fr.shared && fr.shared_pages.as_ref().is_some_and(|s| s.fault_on_access)
                    })
                {
                    // Tag bit 1 on page-aligned `end` for fault-on-access shared
                    // file VMAs skipped by DONTFORK.
                    skip_lazy_ranges
                        .try_push((base, end | 2))
                        .map_err(|_| ForkError::MemoryAllocationFailed)?;
                }
                dontfork_ranges
                    .try_push((base, end))
                    .map_err(|_| ForkError::MemoryAllocationFailed)?;
                if !entry.is_shared() && !entry.is_prot_none() {
                    dontfork_vm_charged = dontfork_vm_charged.saturating_add(rlen as u64);
                }
                continue;
            }
            inherited_count += 1;
            if (madv & crate::process::VMA_MADV_WIPEONFORK) != 0 {
                skip_ranges
                    .try_push((base, end))
                    .map_err(|_| ForkError::MemoryAllocationFailed)?;
                if entry.is_lazy_anon() && !entry.is_shared() && !entry.is_prot_none() {
                    skip_lazy_ranges
                        .try_push((base, end))
                        .map_err(|_| ForkError::MemoryAllocationFailed)?;
                } else if entry.is_file()
                    && !entry.is_shared()
                    && !entry.is_prot_none()
                    && parent_mm
                        .file_regions
                        .get(&base)
                        .is_some_and(|fr| !fr.shared && fr.is_demand_paged())
                {
                    // Tag bit 0 on page-aligned `end` to distinguish demand-paged
                    // private-file skips from lazy-anon skips without growing `PreparedForkState`.
                    skip_lazy_ranges
                        .try_push((base, end | 1))
                        .map_err(|_| ForkError::MemoryAllocationFailed)?;
                } else if entry.is_file()
                    && entry.is_shared()
                    && !entry.is_prot_none()
                    && parent_mm.file_regions.get(&base).is_some_and(|fr| {
                        fr.shared && fr.shared_pages.as_ref().is_some_and(|s| s.fault_on_access)
                    })
                {
                    // Tag bit 1 on page-aligned `end` for fault-on-access shared
                    // file VMAs skipped by DONTFORK.
                    skip_lazy_ranges
                        .try_push((base, end | 2))
                        .map_err(|_| ForkError::MemoryAllocationFailed)?;
                }
                if !entry.is_prot_none() {
                    charge_bytes = charge_bytes.saturating_add(rlen as u64);
                }
                continue;
            }
            let is_mmio = entry.is_file()
                && parent_mm
                    .file_regions
                    .get(&base)
                    .is_some_and(|fr| fr.backing.mmio_phys_range().is_some());
            if entry.is_file() && !is_mmio {
                file_ranges
                    .try_push((base, end))
                    .map_err(|_| ForkError::MemoryAllocationFailed)?;
            }
            if entry.is_shared() {
                shared_ranges
                    .try_push((base, end))
                    .map_err(|_| ForkError::MemoryAllocationFailed)?;
                if is_mmio {
                    mmio_ranges
                        .try_push((base, end))
                        .map_err(|_| ForkError::MemoryAllocationFailed)?;
                }
            } else if !entry.is_prot_none() {
                charge_bytes = charge_bytes.saturating_add(rlen as u64);
            }
        }
        // Treat the global read-only [vvar, vdso] pair as shared mappings
        // during COW page-table cloning so child address spaces inherit their
        // exact read-only flags and PAGE_REF_COUNT mapping references cleanly.
        if parent_mm.vvar_va != 0 {
            let vdso_pair_end = parent_mm
                .vvar_va
                .checked_add(2 * 0x1000)
                .ok_or(ForkError::MemoryAllocationFailed)?;
            shared_ranges
                .insert_vdso((parent_mm.vvar_va, vdso_pair_end))
                .map_err(|_| ForkError::MemoryAllocationFailed)?;
        }
        let child_set_tid_plan = prepare_child_set_tid_plan(
            clone_config.tid.set_child_tid,
            parent_root,
            &parent_mm,
            shared_ranges.as_slice(),
            mmio_ranges.as_slice(),
        )?;
        const PAGE_SIZE: usize = 0x1000;
        let brk_aligned = parent_mm.brk.saturating_add(PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        let brk_start_aligned =
            parent_mm.brk_start.saturating_add(PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        charge_bytes = charge_bytes
            .saturating_add(brk_aligned.saturating_sub(brk_start_aligned) as u64)
            .saturating_add(parent_mm.elf_charged_bytes)
            .saturating_add(parent_mm.pt_charged_bytes)
            .saturating_add(child_set_tid_plan.extra_pt_bytes);

        // The shared-MM fork reservation freezes swap PTEs. A normal
        // fork copies the count in O(1). DONTFORK and WIPEONFORK ranges
        // contribute no swap references to the child.
        let mut swapped_anon_pages = parent_mm.swapped_anon_pages;
        for &(start, end) in skip_ranges.as_slice() {
            if swapped_anon_pages == 0 {
                break;
            }
            let omitted = crate::swap::count_swap_ptes(parent, start, end)
                .ok_or(ForkError::MmapTransientState)?;
            swapped_anon_pages = swapped_anon_pages
                .checked_sub(omitted)
                .ok_or(ForkError::MmapTransientState)?;
        }
        let swap_bytes = u64::from(swapped_anon_pages) * PAGE_SIZE as u64;
        charge_bytes = charge_bytes
            .checked_sub(swap_bytes)
            .ok_or(ForkError::MmapTransientState)?;

        let region_count = inherited_count;
        // Re-assert the MAX_MAP_COUNT bound before cloning. mmap()
        // already enforces it on insert, but checking here keeps the child's
        // infallible BTreeMap build (below) bounded even if a future path
        // grows mmap_regions past the limit.
        let max_maps = crate::syscall::runtime_max_map_count();
        if region_count > max_maps {
            return Err(ForkError::MemoryAllocationFailed);
        }
        let map_child_entry = |base: usize, entry: &crate::syscall::MmapEntry| {
            let madv = if has_madv_flags {
                parent_mm.query_madv_flags(base)
            } else {
                0
            };
            if (madv & crate::process::VMA_MADV_DONTFORK) != 0 {
                return None;
            }
            let stripped = entry.fork_stripped();
            if (madv & crate::process::VMA_MADV_WIPEONFORK) != 0 && !stripped.is_prot_none() {
                let prot_bits = stripped.flags()
                    & (crate::syscall::MMAP_REGION_FLAG_PROT_READ
                        | crate::syscall::MMAP_REGION_FLAG_PROT_WRITE
                        | crate::syscall::MMAP_REGION_FLAG_PROT_EXEC);
                // Only preserve `UNFAULTED` if the parent VMA was already `UNFAULTED`
                // (so the strict `UNFAULTED => zero intermediate PT frames` invariant holds).
                let unfaulted_bit = if stripped.is_unfaulted() {
                    crate::syscall::MMAP_REGION_FLAG_UNFAULTED
                } else {
                    0
                };
                return Some(crate::syscall::MmapEntry::from_len_flags(
                    stripped.len(),
                    prot_bits | crate::syscall::MMAP_REGION_FLAG_LAZY_ANON | unfaulted_bit,
                ));
            }
            Some(stripped)
        };
        // Reserve the exact snapshot backing before asking the
        // allocator for it. The reservation is handed to the map constructor
        // after population, so this path cannot double-reserve or allocate
        // outside the CoreProcess admission ledger.
        // Reuse pre-retained empty `mmap_regions` backing on recycled child PCBs
        // when capacity already fits `region_count` (zero heap alloc / admission
        // reserve on steady-state fork/reap loops).
        let mut child_mm_guard = child.mm.lock();
        let reused_mmap = if region_count > 0
            && child_mm_guard.mmap_regions.is_empty()
            && child_mm_guard.mmap_regions.capacity() >= region_count
        {
            let mut map = core::mem::replace(
                &mut child_mm_guard.mmap_regions,
                mm::admitted::BatchedRemovalMap::new(mm::HeapClass::CoreProcess),
            );
            for (&base, len_with_flags) in parent_mm.mmap_regions.iter() {
                let Some(child_entry) = map_child_entry(base, len_with_flags) else {
                    continue;
                };
                if map.insert_unique_reserved(base, child_entry).is_err() {
                    panic!("fork mmap_regions reuse violated reserved capacity");
                }
            }
            Some(map)
        } else {
            None
        };
        let child_mmap_regions = if let Some(reused) = reused_mmap {
            reused
        } else if region_count == 0 {
            // Avoid the published-ledger precondition for a zero-sized map.
            mm::admitted::BatchedRemovalMap::new(mm::HeapClass::CoreProcess)
        } else {
            let snapshot_bytes =
                vec_charge_bytes::<(usize, crate::syscall::MmapEntry)>(region_count)
                    .map_err(|_| ForkError::MemoryAllocationFailed)?;
            let reservation = try_reserve_heap(HeapClass::CoreProcess, snapshot_bytes)
                .map_err(|_| ForkError::MemoryAllocationFailed)?;
            let mut snap: Vec<(usize, crate::syscall::MmapEntry)> = Vec::new();
            if snap.try_reserve_exact(region_count).is_err() {
                // Dropping the armed reservation rolls back both ledger lanes.
                return Err(ForkError::MemoryAllocationFailed);
            }
            // D2 Phase 2: strip transient flags via the typed accessor (clears
            // PENDING_*, preserves PROT_NONE + prot bits, which are load-bearing
            // for the child's cgroup-charge skip), omitting DONTFORK VMAs and
            // converting WIPEONFORK VMAs into demand-zeroed LAZY_ANON | UNFAULTED.
            snap.extend(parent_mm.mmap_regions.iter().filter_map(
                |(&base, len_with_flags): (&usize, &crate::syscall::MmapEntry)| {
                    map_child_entry(base, len_with_flags).map(|e| (base, e))
                },
            ));
            match mm::AdmittedMap::from_sorted_vec_with_reservation(snap, reservation) {
                Ok(map) => map.into(),
                Err(error) => {
                    let (snap, reservation, _error) = error.into_parts();
                    // Release the backing reservation only after the
                    // returned Vec has been destroyed.
                    drop(snap);
                    drop(reservation);
                    return Err(ForkError::MemoryAllocationFailed);
                }
            }
        };

        let child_shared_regions =
            clone_shared_regions_for_fork(&parent_mm, max_maps, has_madv_flags)?;

        // clone file-backed VMA metadata fallibly into the fork child.
        let child_peer_mm_id = child_mm_guard.peer_mm_id();
        let mut child_file_regions = mm::AdmittedMap::new(mm::HeapClass::CoreProcess);
        if parent_mm.file_regions.len() > max_maps {
            return Err(ForkError::MemoryAllocationFailed);
        }
        if child_file_regions
            .try_reserve(parent_mm.file_regions.len())
            .is_err()
        {
            return Err(ForkError::MemoryAllocationFailed);
        }
        for (&base, region) in parent_mm.file_regions.iter() {
            if has_madv_flags
                && (parent_mm.query_madv_flags(base)
                    & (crate::process::VMA_MADV_DONTFORK | crate::process::VMA_MADV_WIPEONFORK))
                    != 0
            {
                continue;
            }
            let mut child_region = region.clone_for_fork();
            if child_region.shared {
                let vma_writable = parent_mm
                    .mmap_regions
                    .get(&base)
                    .is_some_and(|e| e.prot_write());
                if vma_writable {
                    if let Some(ref sfp) = region.shared_pages {
                        if sfp.is_writable()
                            && child_region
                                .register_writable_peer(child_peer_mm_id, sfp)
                                .is_err()
                        {
                            return Err(ForkError::MemoryAllocationFailed);
                        }
                    }
                }
            }
            if child_file_regions.try_insert(base, child_region).is_err() {
                return Err(ForkError::MemoryAllocationFailed);
            }
        }

        // Share immutable loaded ELF PT_LOAD spans via Arc::clone
        // (zero heap allocation/deallocation per fork/reap).
        let child_elf_segments = parent_mm.elf_segments.clone();
        let child_elf_demand_segments = parent_mm.elf_demand_segments.clone();

        let mut child_sealed_ranges = mm::AdmittedMap::new(mm::HeapClass::CoreProcess);
        let sealed_ok = {
            let mut ok = true;
            for (&s, &e) in parent_mm.sealed_ranges.iter() {
                if child_sealed_ranges.try_insert(s, e).is_err() {
                    ok = false;
                    break;
                }
            }
            ok
        };
        if !sealed_ok {
            drop(parent_mm);
            return Err(ForkError::MemoryAllocationFailed);
        }
        let mut child_huge_ranges = mm::AdmittedMap::new(mm::HeapClass::CoreProcess);
        let huge_ok = {
            let mut ok = true;
            for (&s, &v) in parent_mm.huge_ranges.iter() {
                if child_huge_ranges.try_insert(s, v).is_err() {
                    ok = false;
                    break;
                }
            }
            ok
        };
        if !huge_ok {
            drop(parent_mm);
            return Err(ForkError::MemoryAllocationFailed);
        }
        let mut child_madv_flags = mm::AdmittedMap::new(mm::HeapClass::CoreProcess);
        let madv_ok = {
            let mut ok = true;
            for (&s, &v) in parent_mm.madv_flags.iter() {
                if child_madv_flags.try_insert(s, v).is_err() {
                    ok = false;
                    break;
                }
            }
            ok
        };
        if !madv_ok {
            drop(parent_mm);
            return Err(ForkError::MemoryAllocationFailed);
        }
        let child_mbind_policies = mm::AdmittedVec::try_copy_from_slice(
            mm::HeapClass::CoreProcess,
            parent_mm.mbind_policies.as_slice(),
        )
        .map_err(|_| ForkError::MemoryAllocationFailed)?;
        let child_has_demand_private_file = child_file_regions
            .values()
            .any(|fr| !fr.shared && fr.is_demand_paged());
        let child_has_shared_fault_file = child_file_regions
            .values()
            .any(|fr| fr.shared && fr.shared_pages.as_ref().is_some_and(|s| s.fault_on_access));
        let mut child_mm = crate::process::MmState {
            // next-phase #11 / R165-14 (CLOSED, was AD-02 tech-debt): the
            // child's region map is now a `FallibleOrderedMap`, adopted in
            // O(1) with NO allocation from the already-sorted, admission-
            // reserved `snap` Vec. The prior infallible
            // `BTreeMap::collect()` (which could abort under OOM with up to
            // MAX_MAP_COUNT entries) is eliminated: every allocation on this
            // path is now the fallible `try_reserve_exact` on `snap` above,
            // and `from_sorted_vec` consumes that Vec verbatim. `snap` is
            // strictly key-sorted because it is built from the parent's
            // ordered `mmap_regions.iter()` (debug-asserted by from_sorted_vec).
            //
            // Migrated to AdmittedMap with the reservation handoff,
            // which charges the Vec capacity to CoreProcess before adoption.
            mmap_regions: child_mmap_regions,
            shared_regions: child_shared_regions,
            file_regions: child_file_regions,
            sealed_ranges: child_sealed_ranges,
            huge_ranges: child_huge_ranges,
            thp_huge_pages_count: parent_mm.thp_huge_pages_count,
            khugepaged_sweep_gen: 0,
            madv_flags: child_madv_flags,
            mbind_policies: child_mbind_policies,
            // Linux io_setup(2): AIO contexts are NOT inherited across fork().
            aio_contexts: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            uffd_ranges: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            mm_exec_gen: 0,
            swap_out_in_progress: false,
            swap_out_inhibit: 0,
            elf_segments: child_elf_segments,
            elf_demand_segments: child_elf_demand_segments,
            saved_auxv: parent_mm.saved_auxv.clone(),

            brk_start: parent_mm.brk_start,
            brk: parent_mm.brk,
            mmap_base: parent_mm.mmap_base,
            next_mmap_addr: parent_mm.next_mmap_addr,
            vm_charged_bytes: parent_mm
                .vm_charged_bytes
                .saturating_sub(dontfork_vm_charged),
            lazy_anon_resident_bytes: parent_mm.lazy_anon_resident_bytes,
            hiwater_rss_kb: 0,
            private_file_resident_pages: if child_has_demand_private_file {
                parent_mm.private_file_resident_pages
            } else {
                0
            },
            shared_fault_resident_pages: if child_has_shared_fault_file {
                parent_mm.shared_fault_resident_pages
            } else {
                0
            },
            // POSIX mlock(2): memory locks are not inherited across fork().
            // Inherited `memfd_secret` VMAs share existing physical frames already
            // charged to the allocating `MmState`'s `secret_locked_vm_bytes` counter,
            // so the child starts with 0 newly allocated secretmem backings.
            locked_vm_bytes: 0,
            secret_locked_vm_bytes: None,
            mlockall_flags: 0,
            membarrier_state: parent_mm.membarrier_state,
            dumpable: parent_mm.dumpable,
            user_ns: clone_config
                .new_user_ns
                .as_ref()
                .map(Arc::clone)
                .unwrap_or_else(|| Arc::clone(&parent_mm.user_ns)),
            elf_charged_bytes: parent_mm.elf_charged_bytes,
            elf_unfaulted_pages: parent_mm.elf_unfaulted_pages,
            // Inherit the page-table-frame kmem charge. The child
            // builds its OWN page tables (so the value, like elf, is a copy of
            // the parent's) and its last-exit uncharges this; the matching
            // charge to the parent cgroup is folded into fork_charge_bytes.
            pt_charged_bytes: parent_mm
                .pt_charged_bytes
                .saturating_add(child_set_tid_plan.extra_pt_bytes),
            // The child's whole inherited PT
            // basis lives in `pt_inherited_bytes` with an EMPTY frame ledger —
            // the child's page tables are freshly built at DIFFERENT physical
            // addresses, so cloning the parent's frame keys would risk a
            // cross-AS uncharge. Non-authoritative until the child's first own
            // mmap. INVARIANT I' holds at birth: pt_charged_bytes(=P) ==
            // pt_inherited_bytes(=P) + 0. The child's munmap of an inherited
            // region therefore uncharges 0 (the basis rides to last-exit,
            // over-count-safe), preserving today's +P(parent)/-P(child exit)
            // fork balance with zero new fork PT-recording surface.
            //
            // Migrated to AdmittedMap; child starts with empty ledger
            // (AdmittedMap::new charges nothing for zero capacity).
            pt_charged_frames: mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
            shared_fault_pt_frames: mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
            pt_inherited_bytes: parent_mm
                .pt_charged_bytes
                .saturating_add(child_set_tid_plan.extra_pt_bytes),
            pt_ledger_authoritative: false,
            // Transient pending counters reset for child — no in-flight
            // operations can be inherited across fork.
            brk_pending_growth: 0,
            mprotect_pending_bytes: 0,
            mremap_uncharged_reserve_bytes: 0,
            mremap_lazy_uncharged_reserve_bytes: 0,
            exec_pending_bytes: 0,
            // Child starts with no brk reservation (fork is
            // rejected above while a brk is in flight).
            brk_in_progress: false,
            // Child inherits no brk-grow VA reservation — fork EAGAINs while
            // brk_in_progress, so this path is never reached mid-grow; zero defensively.
            brk_grow_resv_lo: 0,
            brk_grow_resv_hi: 0,
            // item7 SLICE 4: the child inherits no in-flight stack grow nor its
            // reservation — fork EAGAINs while stack_grow_in_progress, so this path is
            // never reached mid-grow; zero defensively. The COMMITTED watermark IS
            // copied: the grown stack region is COW-inherited (this is an independent
            // address space built by copying the parent's page tables), so the child's
            // committed floor matches the parent's, and the inherited grow DATA already
            // rides in elf_charged_bytes (copied above + charged to the parent cgroup
            // via fork_charge_bytes), so the child's last-exit uncharges it symmetrically.
            stack_grow_pending_bytes: 0,
            stack_floor_committed: parent_mm.stack_floor_committed,
            stack_top: parent_mm.stack_top,
            vvar_va: parent_mm.vvar_va,
            vdso_va: parent_mm.vdso_va,
            stack_grow_in_progress: false,
            fork_in_progress: false,
            fork_inhibit: 0,
            fork_waiters: 0,
            uffd_inhibit: 0,
            swapped_anon_pages,
            lazy_pt_bound_slots: crate::process::LAZY_ANON_CACHE_INVALID,
            mdwe_flags: crate::process::inherit_mdwe_flags(u64::from(parent_mm.mdwe_flags)) as u8,
        };
        for &(df_start, df_end) in dontfork_ranges.as_slice() {
            child_mm
                .trim_sealed_range(df_start, df_end)
                .map_err(|_| ForkError::MemoryAllocationFailed)?;
            child_mm.clear_huge_policy_range(df_start, df_end);
            child_mm.clear_madv_flags_range(df_start, df_end);
            child_mm.clear_mbind_policies_range(df_start, df_end);
        }
        let child_vdso_va = parent_mm.vdso_va;
        let mut growsdown_extra_pt = 0usize;
        let mut non_lazy_growsdown = 0usize;
        if child_mm.has_growsdown_regions() {
            let rlim_stack = parent
                .effective_rlimit(crate::process::RLIMIT_STACK)
                .rlim_cur;
            for (&base, &entry) in child_mm.mmap_regions.iter() {
                if !entry.is_shared()
                    && !entry.is_file()
                    && !entry.is_prot_none()
                    && (child_mm.query_madv_flags(base) & crate::process::VMA_FLAG_GROWSDOWN) != 0
                {
                    let coalesces = entry.is_lazy_anon() && !entry.is_mlocked();
                    if !coalesces {
                        non_lazy_growsdown = non_lazy_growsdown.saturating_add(1);
                    }
                    growsdown_extra_pt = growsdown_extra_pt.saturating_add(
                        crate::syscall::growsdown_extra_pt_slots(
                            base,
                            entry.len(),
                            rlim_stack,
                            coalesces,
                        ),
                    );
                }
            }
            if non_lazy_growsdown > 0 {
                child_mm
                    .mmap_regions
                    .try_reserve(non_lazy_growsdown)
                    .map_err(|_| ForkError::MemoryAllocationFailed)?;
            }
        }
        child_mm
            .reserve_shared_fault_pt_extra(None, growsdown_extra_pt)
            .map_err(|_| ForkError::MemoryAllocationFailed)?;
        // `child` is unpublished and owns a freshly admitted, unshared
        // `Arc<OwnerCpuMutex<MmState>>` from `try_new_pcb`; populate it in place
        // instead of allocating and dropping a second `Arc`.
        *child_mm_guard = child_mm;
        drop(child_mm_guard);
        (charge_bytes, swap_bytes, child_vdso_va, child_set_tid_plan)
    };

    // 复制 TLS 状态（FS/GS base）
    child.fs_base = parent.fs_base;
    child.gs_base = parent.gs_base;

    // 继承或指定 Cgroup 成员关系 (`CLONE_INTO_CGROUP` 覆盖父进程 cgroup)
    let target_cgroup_id = clone_config.into_cgroup_id.unwrap_or(parent.cgroup_id);
    child.set_cgroup_id(target_cgroup_id);
    // Note: cgroup task tracking is done after process is fully created

    // 继承 IPC/Network/User 命名空间（以及 for_children 默认值）
    // 防止 fork() 产生的子进程意外回落到 root namespace 造成隔离逃逸
    // 注：PID namespace 和 Mount namespace 已在 create_process() 中继承
    // Skip Arc clone/drop RMW bounces when recycled/new child already shares root ns.
    if let Some(ref ns) = clone_config.new_ipc_ns {
        child.ipc_ns = Arc::clone(ns);
        child.ipc_ns_for_children = Arc::clone(ns);
    } else {
        if !Arc::ptr_eq(&child.ipc_ns, &parent.ipc_ns) {
            child.ipc_ns = parent.ipc_ns.clone();
        }
        if !Arc::ptr_eq(&child.ipc_ns_for_children, &parent.ipc_ns_for_children) {
            child.ipc_ns_for_children = parent.ipc_ns_for_children.clone();
        }
    }
    if let Some(ref ns) = clone_config.new_net_ns {
        child.net_ns = Arc::clone(ns);
        child.net_ns_for_children = Arc::clone(ns);
    } else {
        if !Arc::ptr_eq(&child.net_ns, &parent.net_ns) {
            child.net_ns = parent.net_ns.clone();
        }
        if !Arc::ptr_eq(&child.net_ns_for_children, &parent.net_ns_for_children) {
            child.net_ns_for_children = parent.net_ns_for_children.clone();
        }
    }
    // The active user namespace was installed with the credential snapshot.
    if clone_config.new_user_ns.is_none()
        && !Arc::ptr_eq(&child.user_ns_for_children, &parent.user_ns_for_children)
    {
        child.user_ns_for_children = parent.user_ns_for_children.clone();
    }
    if let Some(ref ns) = clone_config.new_uts_ns {
        child.uts_ns = Arc::clone(ns);
    } else if !Arc::ptr_eq(&child.uts_ns, &parent.uts_ns) {
        child.uts_ns = parent.uts_ns.clone();
    }
    if let Some(ref ns) = clone_config.new_cgroup_ns {
        child.cgroup_ns = Arc::clone(ns);
    } else if !Arc::ptr_eq(&child.cgroup_ns, &parent.cgroup_ns) {
        child.cgroup_ns = parent.cgroup_ns.clone();
    }
    // Time Namespace: child enters `parent.time_ns_for_children` (frozen at fork commit).
    // Pre-pin `VDSO_TIMENS_FRAME` whenever the namespace is non-root and either
    // already has non-zero offsets OR is still unfrozen (a concurrent writer could
    // install non-zero offsets before `child.time_ns.freeze()` at commit time).
    // `TimensVdsoGuard` automatically releases the refcount on every error path
    // or if the frozen namespace ends up with zero offsets.
    let child_time_ns = parent.time_ns_for_children.clone();
    if !Arc::ptr_eq(&child.time_ns, &child_time_ns) {
        child.time_ns = Arc::clone(&child_time_ns);
    }
    if !Arc::ptr_eq(&child.time_ns_for_children, &child_time_ns) {
        child.time_ns_for_children = Arc::clone(&child_time_ns);
    }
    let timens_vdso_guard = if child_vdso_va != 0
        && !child_time_ns.is_root()
        && (!child_time_ns.is_frozen() || child_time_ns.has_nonzero_offsets())
    {
        let frame = crate::vdso::ensure_timens_vdso_frame()
            .map_err(|_| ForkError::MemoryAllocationFailed)?;
        let phys = frame.start_address().as_u64() as usize;
        PAGE_REF_COUNT
            .acquire_shared_mapping(phys)
            .map_err(|_| ForkError::MemoryAllocationFailed)?;
        TimensVdsoGuard { frame: Some(frame) }
    } else {
        TimensVdsoGuard::none()
    };

    // 继承 Seccomp/Pledge 沙箱状态
    // - SeccompState.filters: Vec<Arc<SeccompFilter>> 通过 Arc 共享，避免深拷贝
    // - no_new_privs: 粘滞标志，一旦设置不可清除，必须继承
    // - pledge_state: 包含 promises 和 exec_promises（exec 后生效）
    // N-2: Re-check thread-group seccomp installation under `parent` lock right
    // before cloning `seccomp_state` so TSYNC cannot race with sibling fork().
    if parent.seccomp_installing || parent.thread_group.is_seccomp_installing() {
        return Err(ForkError::CredentialBusy);
    }
    // Use fallible try_clone to avoid OOM panic (R161-3 regression)
    child.seccomp_state = parent
        .seccomp_state
        .try_clone()
        .map_err(|_| ForkError::MemoryAllocationFailed)?;
    child.pledge_state = parent.pledge_state.clone();
    child.landlock_domain = parent.landlock_domain.clone();
    child.lsm_attrs = parent.lsm_attrs.clone();
    child.personality = parent.personality;
    child.ioprio = parent.ioprio;
    child.numa_mempolicy = parent.numa_mempolicy;
    child.numa_nodemask = parent.numa_nodemask;
    child.numa_home_node = parent.numa_home_node;
    child.numa_interleave_cursor.store(
        parent.numa_interleave_cursor.load(Ordering::Relaxed),
        Ordering::Relaxed,
    );
    child.session_keyring =
        if clone_config.new_user_ns.is_some() || !Arc::ptr_eq(&child.user_ns, &parent.user_ns) {
            0
        } else {
            parent.session_keyring
        };
    child.spec_ctrl_flags.store(
        parent.spec_ctrl_flags.load(Ordering::Acquire),
        Ordering::Release,
    );
    child.sync_seccomp_or_pledge_flag();

    // Finish every infallible PCB field before scheduler admission. The
    // reserved queue entry is non-runnable until its permit is committed.
    child.clear_child_tid = clone_config.tid.clear_child_tid;
    child.set_child_tid = clone_config.tid.set_child_tid;
    child.exit_signal = clone_config.tid.exit_signal;
    child.robust_list_head = 0;
    child.robust_list_len = 0;
    child.rseq_addr = 0;
    child.rseq_len = 0;
    child.rseq_sig = 0;
    child.rseq_last_cpu = u32::MAX;
    child.rseq_preempt_seq = 0;
    child.rseq_handled_preempt_seq = 0;
    child.socket_timeout_marker.store(0, Ordering::Relaxed);
    child.wq_timeout_marker.store(0, Ordering::Relaxed);
    child.active_wait_seq.store(0, Ordering::Relaxed);
    child.context.rax = 0;

    // PREPARE: reserve the exact resources represented by the
    // already-built child state.  The RAII guard rolls both controllers back
    // on root-frame, KPTI, or COW-plan failure; after this point there is no
    // unguarded charge and no mismatch between the cloned MmState and its
    // memory.max amount.
    let child_fd_count = child.files.lock().fd_table.len() as u64;
    let mut charge_guard = ForkChargeGuard::new(target_cgroup_id);
    if child_fd_count != 0 || fork_charge_bytes != 0 {
        if let Err(err) = crate::cgroup::try_charge_fork_resources(
            target_cgroup_id,
            child_fd_count,
            fork_charge_bytes,
        ) {
            return Err(match err {
                crate::cgroup::CgroupError::FdsLimitExceeded => ForkError::CgroupFilesLimitExceeded,
                _ => ForkError::MemoryAllocationFailed,
            });
        }
        charge_guard.fd_count = child_fd_count;
        charge_guard.memory_bytes = fork_charge_bytes;
    }
    crate::cgroup::charge_swap(target_cgroup_id, fork_swap_bytes);
    charge_guard.swap_bytes = fork_swap_bytes;

    let child_cpuset_id = child.cpuset_id;
    drop(child);
    #[cfg(debug_assertions)]
    kprintln!("[FORKDIAG] FD3 charged");

    Ok((
        PreparedForkState {
            shared_ranges,
            mmio_ranges,
            file_ranges,
            skip_ranges,
            skip_lazy_ranges,
            child_fd_count,
            charge_guard,
            child_cpuset_id,
            child_vdso_va,
            timens_vdso_guard,
            child_set_tid_plan,
        },
        displaced_fs_state,
    ))
}

/// Fork 的内部实现，便于错误处理和回滚
fn fork_inner(
    parent: &mut crate::process::Process,
    child_process: &ProcessArc,
    parent_root: usize,
    inherited_rlimit_nproc: crate::process::RLimit,
    child_signal_frames: crate::signal_frame::SignalFrameTracker,
    clone_config: &mut ForkCloneConfig,
    _mm_fork_reservation: ForkMmReservation,
) -> Result<
    (
        Option<crate::fs_context::FsContextState>,
        ForkChargeGuard,
        u64,
        u32,
        crate::probes::ForkUprobeSnapshot,
        ChildSetTidPlan,
        TimensVdsoGuard,
        ChildMmPublishGuard,
        usize,
        usize,
        usize,
        ProcessId,
    ),
    ForkError,
> {
    // Shared-MM fork reservation was acquired before taking `parent`'s PCB lock
    // and stays held until `fork_inner` exits (dropping before `parent` and
    // before post-fork uprobe cleanup).
    debug_assert!(Arc::ptr_eq(&parent.mm, &_mm_fork_reservation.mm));
    let (
        PreparedForkState {
            shared_ranges,
            mmio_ranges,
            file_ranges,
            skip_ranges,
            skip_lazy_ranges,
            child_fd_count,
            charge_guard,
            child_cpuset_id,
            child_vdso_va,
            timens_vdso_guard,
            child_set_tid_plan,
        },
        displaced_fs_state,
    ) = fork_prepare_child_state(
        parent,
        child_process,
        parent_root,
        inherited_rlimit_nproc,
        child_signal_frames,
        clone_config,
    )?;

    // N-2: Final recheck before the parent-PTE COW commit point: if a sibling
    // began seccomp TSYNC while we prepared child state, abort cleanly so the
    // child cannot escape the filter.
    if parent.seccomp_installing || parent.thread_group.is_seccomp_installing() {
        return Err(ForkError::CredentialBusy);
    }

    // The parent-PTE COW transition is the COMMIT point.
    // Every heap allocation, namespace/capability/credential clone, cgroup
    // charge, and child metadata build above has already succeeded.  The
    // page-table transaction also prepares KPTI before touching the parent,
    // so nothing below this call can return an error after parent PTEs have
    // become read-only.
    let mut table_pool = CowTableFramePool::new_for_fork();
    let child_root_frame = match table_pool.alloc() {
        Some(f) => f,
        None => {
            return Err(ForkError::MemoryAllocationFailed);
        }
    };
    // Buddy order-0 Invariant S2 guarantees every allocated frame is zeroed.
    unsafe {
        debug_assert_table_zeroed(child_root_frame);
    }
    let child_memory_space = child_root_frame.start_address().as_u64() as usize;
    let (
        child_user_memory_space,
        skipped_lazy_bytes,
        skipped_private_file_pages,
        skipped_shared_fault_pages,
    ) = unsafe {
        match copy_page_table_cow_with_shared_and_pool(
            parent_root,
            child_memory_space,
            shared_ranges.as_slice(),
            mmio_ranges.as_slice(),
            file_ranges.as_slice(),
            skip_ranges.as_slice(),
            skip_lazy_ranges.as_slice(),
            &mut table_pool,
        ) {
            Ok(res) => res,
            Err(error) => {
                drop(table_pool);
                // copy_page_table_cow guarantees the root's user half is
                // empty on failure, so the generic teardown releases only
                // the private root and never touches parent-owned leaves.
                free_address_space(child_memory_space);
                return Err(error);
            }
        }
    };
    drop(table_pool);
    let mut child = child_process.lock();
    let child_mm_publish_guard = {
        let mut child_mm = child.mm.lock();
        if skipped_lazy_bytes > 0 {
            child_mm.lazy_anon_resident_bytes = child_mm
                .lazy_anon_resident_bytes
                .saturating_sub(skipped_lazy_bytes);
        }
        if skipped_private_file_pages > 0 {
            child_mm.private_file_resident_pages = child_mm
                .private_file_resident_pages
                .saturating_sub(skipped_private_file_pages);
        }
        if skipped_shared_fault_pages > 0 {
            child_mm.shared_fault_resident_pages = child_mm
                .shared_fault_resident_pages
                .saturating_sub(skipped_shared_fault_pages);
        }
        let init_rss = child_mm.sample_hiwater_rss();
        child.thread_group.record_exit_maxrss_kb(init_rss);
        // Pin the child's address space against swap-out, THP collapse, and
        // shared-alias revocation BEFORE publishing `child.memory_space` so the
        // deferred `CLONE_CHILD_SETTID` plan keeps its residency guarantee
        // without setting `fork_in_progress` (which would block child uprobe
        // restoration in `cleanup_uprobes_on_fork_child`).
        child_mm.swap_out_inhibit = child_mm.swap_out_inhibit.saturating_add(1);
        ChildMmPublishGuard {
            mm: Arc::clone(&child.mm),
        }
    };
    child.memory_space = child_memory_space;
    child.user_memory_space = child_user_memory_space;
    // Defer `apply_child_set_tid_plan`, `child.time_ns.freeze()` + vDSO swap,
    // `charge_guard`, `fds_charged_count`, and `notify_cpuset_task_joined` to
    // `sys_fork_with_parent_and_clone_config_ex` so no aborted fork ever writes
    // to shared mappings or permanently freezes a time namespace.
    let child_view_pid =
        crate::pid_namespace::pid_in_owning_namespace(&child.pid_ns_chain).unwrap_or(child.pid);
    let committed_child_pid = child.pid;
    drop(child);
    // Round-6 P0-1: Capture armed/disarming uprobes for `(parent.tgid, parent_root)`
    // lock-free BEFORE `_mm_fork_reservation` drops and clears `mm.fork_in_progress`,
    // so a concurrent `remove_int3_uprobe` cannot retire a slot before the child is stripped.
    let fork_uprobe_snapshot =
        crate::probes::snapshot_uprobes_for_fork_as(parent.tgid, parent_root as u64);
    kprintln!(
        "Fork: parent={}, child={}, COW enabled",
        parent.pid,
        committed_child_pid
    );
    Ok((
        displaced_fs_state,
        charge_guard,
        child_fd_count,
        child_cpuset_id,
        fork_uprobe_snapshot,
        child_set_tid_plan,
        timens_vdso_guard,
        child_mm_publish_guard,
        child_vdso_va,
        child_memory_space,
        child_user_memory_space,
        child_view_pid,
    ))
}

/// 清理失败的 fork 创建的部分子进程
fn cleanup_partial_child(child_pid: ProcessId) -> ProcessId {
    use crate::process::PROCESS_TABLE;

    // 预先收集需要释放的资源，避免长时间持有 PROCESS_TABLE 锁
    // Also extract watchdog handle for unregistration
    // Also extract PID namespace chain for detachment outside lock
    let (
        final_ppid,
        kstack,
        addr_space,
        user_addr_space,
        watchdog_handle,
        pid_ns_chain,
        fds_to_drop,
        process_to_drop,
        nproc_release,
        retired_parent_children,
    ): (
        ProcessId,
        Option<(VirtAddr, PhysFrame<Size4KiB>, crate::rcu::RcuCallbackPermit)>,
        usize,
        usize,
        Option<WatchdogHandle>,
        mm::AdmittedVec<crate::pid_namespace::PidNamespaceMembership>,
        AdmittedMap<i32, FileDescriptor>,
        Option<ProcessArc>,
        Option<crate::process::NprocReleaseGuard>,
        Option<mm::RetiredAdmittedVecCapacity<ProcessId>>,
    ) = {
        let mut table = PROCESS_TABLE.lock();
        if let Some(slot) = table.get_mut(child_pid) {
            if let Some(process) = slot.take() {
                crate::process::note_process_table_remove_locked();
                let extracted = {
                    let mut proc = process.lock();
                    // Mark Terminated and clear any emergency-alloc privilege under
                    // PROCESS_TABLE + PCB locks before the PID can be recycled,
                    // serializing against any concurrent init-death cascade.
                    proc.state = crate::process::ProcessState::Terminated;
                    crate::process::unregister_emergency_alloc_pid(child_pid);
                    let nproc_release = proc.detach_nproc_for_release_locked();
                    let final_ppid = proc.ppid;
                    // Take the table contents under its own lock.
                    let extracted_fds = core::mem::replace(
                        &mut proc.files.lock().fd_table,
                        AdmittedMap::new(HeapClass::CoreProcess),
                    );
                    (
                        final_ppid,
                        if proc.kernel_stack.as_u64() != 0 {
                            Some((
                                proc.kernel_stack,
                                proc.kernel_stack_phys
                                    .take()
                                    .expect("live kernel stack missing physical block identity"),
                                proc.kernel_stack_rcu
                                    .take()
                                    .expect("live kernel stack missing RCU reclaim permit"),
                            ))
                        } else {
                            None
                        },
                        proc.memory_space,
                        proc.user_memory_space, // KPTI: capture for cleanup
                        // Take watchdog handle to unregister outside lock
                        proc.watchdog_handle.take(),
                        // Capture PID namespace chain for detachment outside lock.
                        // create_process() calls assign_pid_chain(), so the chain is populated
                        // even for partially-constructed children. Without detachment, the
                        // namespace PID slots leak and are never reclaimed.
                        // Cleanup is itself an OOM path. Transfer the
                        // already-owned chain instead of cloning/allocating while
                        // rolling back a failed fork.
                        core::mem::replace(
                            &mut proc.pid_ns_chain,
                            mm::AdmittedVec::new(HeapClass::CoreProcess),
                        ),
                        // Take the fd_table OUT so FileDescriptor
                        // destructors run explicitly after PROCESS_TABLE is released.
                        extracted_fds,
                        // defense-in-depth: retain the whole PCB across the
                        // table unlock. Process field destructors include namespace
                        // Arcs whose final Drop may take lifecycle/parent locks; PID
                        // publication takes those locks before PROCESS_TABLE, so the
                        // final PCB drop must never occur under PROCESS_TABLE.
                        Some(Arc::clone(&process)),
                        Some(nproc_release),
                    )
                };
                // Atomically unlink `child_pid` from its final live parent while
                // `PROCESS_TABLE.lock()` is still held without deallocating under
                // either `PROCESS_TABLE` or the parent PCB lock.
                let retired_parent_children = if extracted.0 != 0 {
                    table
                        .get(extracted.0)
                        .and_then(|s| s.as_ref())
                        .and_then(|parent_arc| {
                            parent_arc.lock().remove_child_defer_reclaim(child_pid)
                        })
                } else {
                    None
                };
                (
                    extracted.0,
                    extracted.1,
                    extracted.2,
                    extracted.3,
                    extracted.4,
                    extracted.5,
                    extracted.6,
                    extracted.7,
                    extracted.8,
                    retired_parent_children,
                )
            } else {
                (
                    0,
                    None,
                    0,
                    0,
                    None,
                    mm::AdmittedVec::new(HeapClass::CoreProcess),
                    AdmittedMap::new(HeapClass::CoreProcess),
                    None,
                    None,
                    None,
                )
            }
        } else {
            (
                0,
                None,
                0,
                0,
                None,
                mm::AdmittedVec::new(HeapClass::CoreProcess),
                AdmittedMap::new(HeapClass::CoreProcess),
                None,
                None,
                None,
            )
        }
    };
    // Release the rolled-back child's RLIMIT_NPROC charge and retired parent
    // child-list backing immediately outside PROCESS_TABLE and PCB locks,
    // independent of any surviving ProcessArc.
    drop(nproc_release);
    drop(retired_parent_children);
    let retired_process_table = {
        let mut table = PROCESS_TABLE.lock();
        crate::process::reclaim_empty_process_table(&mut table)
    };
    // The detached allocation and its admission charge must outlive
    // the PROCESS_TABLE guard and be destroyed only after the global lock drops.
    drop(retired_process_table);

    // Observability: Unregister watchdog before releasing other resources
    // This prevents false hung-task alerts for the partially-created process
    if let Some(handle) = watchdog_handle {
        if unregister_watchdog(&handle).is_err() {
            debug_assert!(false, "partial child carried a stale watchdog handle");
        }
    }

    // Detach PID namespace chain to reclaim namespace PID slots.
    // Must be done outside PROCESS_TABLE lock to avoid lock ordering violation.
    if !pid_ns_chain.is_empty() {
        crate::pid_namespace::detach_pid_chain(&pid_ns_chain, child_pid);
    }

    // 在 PROCESS_TABLE 锁外释放资源
    if let Some((stack_base, stack_phys, permit)) = kstack {
        free_kernel_stack(child_pid, stack_base, stack_phys, permit);
    }
    // KPTI: Free user PML4 root BEFORE kernel PML4.
    // User-half entries are shared pointers into the kernel PML4's sub-tables,
    // so the root must be deallocated before those sub-tables are freed.
    if user_addr_space != 0 {
        free_kpti_user_pml4(user_addr_space);
    }
    if addr_space != 0 {
        free_address_space(addr_space);
    }

    // Drop the taken fd_table now — PROCESS_TABLE is released, so
    // each FileDescriptor close (socket/pipe wake_all -> get_process ->
    // PROCESS_TABLE) runs lock-free. (No-op when the table was already empty.)
    drop(fds_to_drop);
    // Drop all remaining PCB-owned resources only after every global/table lock
    // and the explicitly ordered cleanup above have completed.
    drop(process_to_drop);

    kprintln!("Fork failed: cleaned up partial child PID {}", child_pid);
    final_ppid
}

/// 实现写时复制(Copy-On-Write)的页表复制
///
/// 这是fork的关键优化：
/// 1. 将父进程的所有可写页标记为只读
/// 2. 子进程共享这些页
/// 3. 当任一进程尝试写入时，触发页错误
/// 4. 页错误处理程序复制该页并更新页表
///
/// # Z-8 fix: 两阶段 COW 实现
///
/// 为防止内存分配失败时父进程 PTE 残留 COW 修改，采用两阶段处理：
/// 1. **规划阶段**：遍历页表收集叶子修改计划和所需中间页表帧数量
/// 2. **预分配阶段**：预分配所有中间页表帧（若失败，父进程未被修改）
/// 3. **应用阶段**：使用预分配帧应用所有 COW 修改（保证不会失败）
///
/// # R67-6 FIX: Cross-CPU Serialization
///
/// Acquires the global page table lock (PT_LOCK) to prevent concurrent
/// mmap/munmap/pagefault operations from racing with COW setup. This ensures
/// no parent thread can modify the address space while fork is flipping flags.
///
/// # Safety
///
/// 此函数直接操作页表，必须确保：
/// - 页表结构有效
/// - 有足够的物理内存
pub unsafe fn copy_page_table_cow(
    parent_page_table: usize,
    child_page_table: usize,
) -> Result<usize, ForkError> {
    copy_page_table_cow_with_shared(parent_page_table, child_page_table, &[])
}

/// COW clone with a pre-snapshotted set of shared-anonymous virtual ranges.
/// Shared leaves are copied with their original writable flags and consume one
/// additional `PAGE_REF_COUNT` mapping reference; all other leaves use private
/// COW semantics.
pub unsafe fn copy_page_table_cow_with_shared(
    parent_page_table: usize,
    child_page_table: usize,
    shared_ranges: &[(usize, usize)],
) -> Result<usize, ForkError> {
    // This public helper also accepts unsorted caller-provided ranges.
    // Normalize them before acquiring the page-table lock.
    let mut sorted;
    let shared_ranges = if shared_ranges.windows(2).any(|w| w[0].0 > w[1].0) {
        sorted = mm::AdmittedVec::try_copy_from_slice(HeapClass::CoreProcess, shared_ranges)
            .map_err(|_| ForkError::MemoryAllocationFailed)?;
        sorted.as_mut_slice().sort_unstable();
        sorted.as_slice()
    } else {
        shared_ranges
    };
    let mut table_pool = CowTableFramePool::new();
    copy_page_table_cow_with_shared_and_pool(
        parent_page_table,
        child_page_table,
        shared_ranges,
        &[],
        &[],
        &[],
        &[],
        &mut table_pool,
    )
    .map(|(user_root, _, _, _)| user_root)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn copy_page_table_cow_with_shared_and_pool(
    parent_page_table: usize,
    child_page_table: usize,
    shared_ranges: &[(usize, usize)],
    mmio_ranges: &[(usize, usize)],
    file_ranges: &[(usize, usize)],
    skip_ranges: &[(usize, usize)],
    skip_lazy_ranges: &[(usize, usize)],
    table_pool: &mut CowTableFramePool,
) -> Result<(usize, u64, u32, u32), ForkError> {
    // + Issue #109 §1.1: Hold only the parent address space's PT lock shard
    // during COW cloning so unrelated processes fork concurrently. The child PML4
    // is unpublished until this function returns. High-half PML4[256..512] copy
    // briefly nests KERNEL_PT_LOCK (strict order: AS_PT_LOCKS -> KERNEL_PT_LOCK).
    with_as_pt_lock(parent_page_table as u64, || {
        let mut frame_alloc = FrameAllocator::new();
        let parent_root: PhysFrame<Size4KiB> =
            PhysFrame::containing_address(PhysAddr::new(parent_page_table as u64));
        let child_root: PhysFrame<Size4KiB> =
            PhysFrame::containing_address(PhysAddr::new(child_page_table as u64));

        let parent_pml4 = phys_to_virt_table(parent_root.start_address());
        let child_pml4 = phys_to_virt_table(child_root.start_address());

        // Issue #109 §1.1 (H4): snapshot shared kernel high-half (256..512) under KERNEL_PT_LOCK.
        // `child_pml4` is pre-zeroed (Buddy Invariant S2), so sparse 8x-u64
        // (cache-line) copy writes only the ~5 non-zero kernel high-half slots.
        with_kernel_pt_lock(|| {
            const _: () = assert!(core::mem::size_of::<PageTableEntry>() == 8);
            const _: () = assert!(core::mem::size_of::<PageTable>() == 512 * 8);
            let src_raw = &*(parent_pml4 as *const PageTable).cast::<[u64; 512]>();
            let dst_raw = &mut *(child_pml4 as *mut PageTable).cast::<[u64; 512]>();
            let mut base = 256usize;
            while base < 512 {
                let w0 = src_raw[base];
                let w1 = src_raw[base + 1];
                let w2 = src_raw[base + 2];
                let w3 = src_raw[base + 3];
                let w4 = src_raw[base + 4];
                let w5 = src_raw[base + 5];
                let w6 = src_raw[base + 6];
                let w7 = src_raw[base + 7];
                if (w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) != 0 {
                    if w0 != 0 {
                        dst_raw[base] = w0;
                    }
                    if w1 != 0 {
                        dst_raw[base + 1] = w1;
                    }
                    if w2 != 0 {
                        dst_raw[base + 2] = w2;
                    }
                    if w3 != 0 {
                        dst_raw[base + 3] = w3;
                    }
                    if w4 != 0 {
                        dst_raw[base + 4] = w4;
                    }
                    if w5 != 0 {
                        dst_raw[base + 5] = w5;
                    }
                    if w6 != 0 {
                        dst_raw[base + 6] = w6;
                    }
                    if w7 != 0 {
                        dst_raw[base + 7] = w7;
                    }
                }
                base += 8;
            }
        });
        // The recursive slot names its own root, as in
        // `create_fresh_address_space`; the copy above named the parent's root,
        // a frame freed and reused once the parent exits or execs.
        const RECURSIVE_INDEX: usize = 510;
        if !child_pml4[RECURSIVE_INDEX].is_unused() {
            child_pml4[RECURSIVE_INDEX].set_frame(
                child_root,
                PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE,
            );
        }

        // PREPARE: single-pass child tree build without modifying the
        // parent. Every private intermediate table frame is recorded in the
        // inline-backed rollback ledger before descending; any allocation error
        // clears child PML4[0..256] and returns all private frames cleanly.
        let mut plan = CowClonePlan::new();
        let mut table_frames = InlineTableFrames::new();
        if let Err(error) = clone_child_level(
            parent_pml4,
            child_pml4,
            table_pool,
            &mut table_frames,
            &mut plan,
            4,
            0,
            shared_ranges,
            mmio_ranges,
            skip_ranges,
            skip_lazy_ranges,
        ) {
            rollback_prepared_child_clone(
                child_pml4,
                &mut table_frames,
                &mut plan,
                &mut frame_alloc,
            );
            return Err(error);
        }
        #[cfg(debug_assertions)]
        kprintln!(
            "[FORKDIAG] FD5 child-built leaves={} tables={}",
            plan.leaf_updates.len(),
            table_frames.len()
        );

        // PREPARE: KPTI construction used to happen after parent PTEs
        // were committed.  Build it over the unpublished child tree now, reusing
        // the same pre-zeroed `table_pool` so `fork()` needs only one PCP batch pop.
        // Any failure clears the child root and returns every private table frame;
        // the parent and COW refcount table are still byte-for-byte unchanged.
        let user_memory_space = if security::is_kpti_enabled() {
            match create_kpti_user_pml4_with_pool(child_page_table, Some(table_pool)) {
                Ok((_user_frame, user_phys)) => user_phys,
                Err(error) => {
                    rollback_prepared_child_clone(
                        child_pml4,
                        &mut table_frames,
                        &mut plan,
                        &mut frame_alloc,
                    );
                    return Err(error);
                }
            }
        } else {
            0
        };
        #[cfg(debug_assertions)]
        kprintln!("[FORKDIAG] FD6 kpti-built");

        // Refcount metadata is staged only after the child
        // and KPTI roots are complete, but still before parent mutation.  The
        // staging helper rolls back its exact prefix on failure; we then discard
        // the unpublished child structures without releasing shared leaf frames.
        if let Err(error) = PAGE_REF_COUNT.stage_clone_refs(&mut plan) {
            if user_memory_space != 0 {
                free_kpti_user_pml4(user_memory_space);
            }
            rollback_prepared_child_clone(
                child_pml4,
                &mut table_frames,
                &mut plan,
                &mut frame_alloc,
            );
            return Err(error);
        }
        #[cfg(debug_assertions)]
        kprintln!("[FORKDIAG] FD7 refs-staged");

        // COMMIT: no allocation or fallible operation remains.  Parent
        // leaves are changed from their locked plan in one bounded pass.
        unsafe {
            commit_parent_cow(&plan);
        }
        // Record every committed child user mapping in the global reverse-mapping
        // table (strict leaf lock, zero heap allocation, after all rollbacks are past),
        // preserving file/shared backing classification from the parent mapping.
        // Batching resolves parent flags + inserts child mappings in one shard-lock
        // acquisition per leaf and avoids redundant GLOBAL_LRU access-promotion locks.
        let mut rmap_batch = [mm::rmap::RmapCloneItem::default(); 32];
        let mut rmap_batch_len = 0usize;
        // The ledger preserves the ascending page-table traversal order.
        let mut files = file_ranges;
        plan.leaf_updates.for_each(|leaf| {
            if !leaf.mmio
                && leaf
                    .original_flags
                    .contains(PageTableFlags::USER_ACCESSIBLE)
            {
                let in_file_vma =
                    first_fork_overlap(&mut files, leaf.virt_addr, leaf.virt_addr + 1, false)
                        .is_some();
                let mut extra_flags = 0u8;
                if leaf.shared {
                    extra_flags |= mm::rmap::RMAP_FLAG_SHARED;
                }
                if leaf.is_huge_2m {
                    extra_flags |= mm::rmap::RMAP_FLAG_HUGE_2M;
                }
                rmap_batch[rmap_batch_len] = mm::rmap::RmapCloneItem {
                    phys_addr: leaf.phys_addr.as_u64(),
                    va: leaf.virt_addr,
                    extra_flags,
                    fallback_backing: if in_file_vma {
                        mm::rmap::RMAP_FLAG_FILE
                    } else {
                        mm::rmap::RMAP_FLAG_ANON
                    },
                    check_anon_fallback: in_file_vma && !leaf.shared,
                };
                rmap_batch_len += 1;
                if rmap_batch_len == rmap_batch.len() {
                    mm::rmap::rmap_clone_from_parent_batch(
                        parent_page_table as u64,
                        child_page_table as u64,
                        &rmap_batch[..rmap_batch_len],
                    );
                    rmap_batch_len = 0;
                }
            }
        });
        if rmap_batch_len > 0 {
            mm::rmap::rmap_clone_from_parent_batch(
                parent_page_table as u64,
                child_page_table as u64,
                &rmap_batch[..rmap_batch_len],
            );
        }
        #[cfg(debug_assertions)]
        kprintln!("[FORKDIAG] FD8 committed");

        // Invalidate parent TLB entries for leaves whose WRITABLE bit
        // actually transitioned 1 -> 0. When 0 leaves lost WRITABLE (all writable
        // pages were already COW-marked), no hardware permission narrowed; when
        // 1..=COW_MAX_TARGETED_FLUSH_PAGES narrowed, invalidate only those pages
        // instead of flushing the entire parent TLB.
        if plan.write_protected_count == 0 {
            // No parent hardware permission narrowed.
        } else if plan.write_protected_count <= COW_MAX_TARGETED_FLUSH_PAGES {
            mm::flush_current_as_pages(&plan.write_protected_addrs[..plan.write_protected_count]);
        } else {
            mm::flush_current_as_all();
        }

        kprintln!(
            "COW page table copy: parent=0x{:x}, child=0x{:x}, leaves={}, tables={}",
            parent_page_table,
            child_page_table,
            plan.leaf_updates.len(),
            table_frames.len()
        );

        let total_pt_frames = 1usize
            .saturating_add(table_frames.len())
            .saturating_add(usize::from(user_memory_space != 0));
        record_fork_pt_frame_hint(total_pt_frames);

        Ok((
            user_memory_space,
            plan.skipped_lazy_bytes,
            plan.skipped_private_file_pages,
            plan.skipped_shared_fault_pages,
        ))
    })
}

/// 处理写时复制的页错误
///
/// 当进程尝试写入COW页时调用
///
/// # R186-10 FIX: remove the redundant global lock; classify the outcome exactly
///
/// Two defects were fixed here.
///
/// **1. Contention killed valid tasks.** `COW_FAULT_LOCK.try_lock()` failure
/// returned `Err(ProcessNotFound)`, and the sole `#PF` caller treats every `Err`
/// as fatal — so any process able to create global COW contention could terminate
/// unrelated, entirely valid writers.
///
/// The repair is not to translate that error better but to delete its cause.
/// `COW_FAULT_LOCK` was **strictly redundant**: every mutation below runs inside
/// `with_current_manager`, which holds the single global `PT_LOCK`
/// (`mm/page_table.rs`) across the whole closure — translate, refcount claim,
/// frame allocation, copy, atomic replacement, shootdown and release. Two concurrent
/// COW faults were therefore already serialized by `PT_LOCK` before this lock was
/// ever consulted; it added a second contention point and no ordering. It is gone,
/// which eliminates the DoS class rather than mitigating it.
///
/// **2. Spinning on `PT_LOCK` from `#PF` can deadlock.** `#PF` is an interrupt
/// gate (IF=0), and the `PT_LOCK` holder issues cross-CPU TLB shootdown IPIs and
/// waits for acknowledgement. A faulting CPU that blocks on `PT_LOCK` with
/// interrupts disabled can never acknowledge, so the holder waits on us while we
/// wait on the holder. This now uses the non-blocking `try_with_current_manager`
/// (whose own contract states an exception path must never spin on that lock) and
/// reports `Busy`.
///
/// Retrying on `Busy` is safe *because* it goes through `IRETQ`, which restores
/// `IF=1`: the shootdown IPI is serviced between attempts, so the holder always
/// makes progress and the retry terminates. This is a genuine progress argument,
/// not an optimistic one. There is no user-fatal contention budget: the handler
/// uses PT-lock owner identity to panic only on true same-CPU re-entry, which is a
/// kernel invariant violation rather than ordinary cross-CPU contention.
///
/// # Disposition taxonomy
///
/// The previous shape collapsed every `Err` into `NotCow`, so an out-of-memory or
/// corrupt-metadata failure on a page that genuinely *is* COW was reported as "not
/// a COW page" — indistinguishable from a real protection violation, and therefore
/// undiagnosable in the field. Each outcome is now distinct:
///
/// - `Handled` — resolved (or already resolved by another CPU); resume.
/// - `Busy` — `PT_LOCK` contended; re-execute the faulting instruction.
/// - `NotCow` — genuinely not a COW page; fall through to normal fault handling.
/// - `Fatal` — a COW page that could not be resolved; the task cannot continue,
///   but the reason is recorded rather than disguised as `NotCow`.
///
/// # Arguments
///
/// * `pid` - 触发页错误的进程ID
/// * `fault_addr` - 导致错误的虚拟地址
///
/// # Safety
///
/// 此函数分配新的物理页并更新页表
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CowFaultResult {
    /// COW fault successfully handled, resume execution
    Handled,
    /// Page-table lock contended; re-execute the faulting instruction
    Busy,
    /// Target page is transiently write-protected by in-flight swap-out
    /// (`PTE_SWAP_WP`) or just transitioned to a non-present Swap PTE.
    ///
    /// Ring-3 / `IF=1` callers may retry through `IRETQ` so interrupts and
    /// scheduling allow swap-out to finish; Ring-0 `IF=0` guarded usercopy must
    /// unwind through the exception table and retry from schedulable context.
    SwapOutInProgress,
    /// Not a COW fault (page absent, or present and not COW-marked)
    NotCow,
    /// Genuine physical frame exhaustion inside `#PF`; caller must drop all
    /// locks, enable interrupts (`sti`), run synchronous direct reclaim, and
    /// retry the faulting instruction if pages were freed.
    NeedsReclaim,
    /// A COW page that could not be resolved. Not recoverable for this task.
    Fatal(CowFaultFailure),
}

/// Why an otherwise-valid COW resolution could not complete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CowFaultFailure {
    /// No physical frame available for the private copy.
    OutOfMemory,
    /// COW marker present without consistent refcount metadata, or the
    /// ownership ledger could not be advanced. Never guess at ownership.
    MetadataCorrupt,
    /// The page-table replacement/flag change failed; the previous mapping
    /// remains installed.
    MappingFailed,
}

// The deterministic sibling-reader oracle is absent from production kernels.
#[cfg(feature = "syscall_test")]
#[path = "cow_test.rs"]
pub(crate) mod cow_test;
// race oracles, likewise absent from production kernels.
#[cfg(feature = "syscall_test")]
#[path = "shared_fault_test.rs"]
pub mod shared_fault_test;
#[cfg(feature = "syscall_test")]
#[path = "shared_release_test.rs"]
pub mod shared_release_test;

/// Minimal pre-allocated frame source for page-table splits/mappings under `PT_LOCK`.
struct PreallocTableSlice<'a> {
    slots: &'a mut [Option<PhysFrame<Size4KiB>>],
    used: &'a mut [Option<PhysFrame<Size4KiB>>],
    used_len: usize,
}

unsafe impl x86_64::structures::paging::FrameAllocator<Size4KiB> for PreallocTableSlice<'_> {
    fn allocate_frame(&mut self) -> Option<PhysFrame<Size4KiB>> {
        for slot in self.slots.iter_mut() {
            if let Some(frame) = slot.take() {
                if self.used_len < self.used.len() {
                    self.used[self.used_len] = Some(frame);
                    self.used_len += 1;
                }
                return Some(frame);
            }
        }
        None
    }
}

/// Lock-free / bounded deferred-free ring for untouched pre-zeroed 2 MiB huge-page
/// spans aborted inside `#PF` (`IF=0`), drained in safe process context (`IF=1`)
/// so page-fault handlers never acquire blocking `GLOBAL_BUDDY.buddy.lock()`.
static DEFERRED_HUGE_FREES: [core::sync::atomic::AtomicU64; 16] =
    [const { core::sync::atomic::AtomicU64::new(0) }; 16];
/// Fallback ring for single pre-zeroed 4 KiB frames when `try_return_unused_zeroed_pcp_frame`
/// encounters both a full PCP magazine and a contended buddy lock inside `#PF`.
static DEFERRED_4K_FREES: [core::sync::atomic::AtomicU64; 32] =
    [const { core::sync::atomic::AtomicU64::new(0) }; 32];

/// Sentinel stored in `DEFERRED_HUGE_FREES` while an in-flight `#PF` huge-page
/// fault has reserved rollback capacity prior to checking out a 2 MiB frame.
/// Distinct from `0` (empty) and any valid 2 MiB-aligned physical address (`>= 2 MiB`).
const DEFERRED_HUGE_SLOT_RESERVED: u64 = 1;

/// RAII reservation of one slot in `DEFERRED_HUGE_FREES` claimed BEFORE checking
/// out a 2 MiB huge page inside `#PF` (`IF=0`), guaranteeing rollback never spins
/// or blocks even if `POOL_2M` is transiently contended.
struct DeferredHugeSlotGuard {
    slot_idx: Option<usize>,
}

impl DeferredHugeSlotGuard {
    #[inline]
    fn try_reserve() -> Option<Self> {
        for (idx, slot) in DEFERRED_HUGE_FREES.iter().enumerate() {
            if slot
                .compare_exchange(
                    0,
                    DEFERRED_HUGE_SLOT_RESERVED,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                return Some(Self {
                    slot_idx: Some(idx),
                });
            }
        }
        None
    }

    /// Return an untouched pre-zeroed 2 MiB span aborted inside `#PF` without
    /// ever spinning, blocking, or leaving a buddy-freed address in `checked_out`:
    /// tries one nonblocking direct return to `POOL_2M`, and otherwise hands the
    /// span into the pre-reserved `DEFERRED_HUGE_FREES` slot for process-context
    /// drain.
    ///
    /// # Safety
    ///
    /// Caller must transfer exclusive ownership of an untouched, pre-zeroed 2 MiB
    /// span with zero page-table mappings.
    unsafe fn rollback_span(mut self, base_frame: PhysFrame<Size4KiB>) {
        let idx = match self.slot_idx.take() {
            Some(i) => i,
            None => return,
        };
        if let Ok(true) = mm::hugetlb::try_return_prezeroed_2m_hugepage_nonblocking(base_frame) {
            DEFERRED_HUGE_FREES[idx].store(0, Ordering::Release);
            return;
        }
        let phys = base_frame.start_address().as_u64();
        debug_assert!(phys >= mm::HUGE_PAGE_2M_SIZE as u64);
        DEFERRED_HUGE_FREES[idx].store(phys, Ordering::Release);
    }
}

impl Drop for DeferredHugeSlotGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(idx) = self.slot_idx.take() {
            DEFERRED_HUGE_FREES[idx].store(0, Ordering::Release);
        }
    }
}

/// Return an unused pre-zeroed 4 KiB frame from `#PF` without ever blocking or leaking.
fn return_unused_zeroed_4k_in_pf(frame: PhysFrame<Size4KiB>) {
    if mm::buddy_allocator::try_return_unused_zeroed_pcp_frame(frame) {
        return;
    }
    let phys = frame.start_address().as_u64();
    if phys != 0 {
        for slot in DEFERRED_4K_FREES.iter() {
            if slot
                .compare_exchange(0, phys, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                return;
            }
        }
    }
    // Last-resort fallback if 32 simultaneous CPUs saturated both PCP and ring.
    // SAFETY: `frame` came from `try_alloc_zeroed_order0_nonblocking` and was unused.
    unsafe { mm::buddy_allocator::free_prezeroed_pages_batch(&[frame]) };
}

/// Drain any pre-zeroed 2 MiB / 4 KiB frames deferred by `#PF` in safe process
/// context (`IF=1`, no locks held).
pub(crate) fn drain_deferred_huge_frees() {
    for slot in DEFERRED_HUGE_FREES.iter() {
        let phys = slot.load(Ordering::Acquire);
        if phys >= mm::HUGE_PAGE_2M_SIZE as u64
            && slot
                .compare_exchange(phys, 0, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        {
            let frame = PhysFrame::containing_address(PhysAddr::new(phys));
            // SAFETY: only exclusively owned, untouched pre-zeroed 2 MiB spans are enqueued.
            if !unsafe { mm::hugetlb::try_return_prezeroed_2m_hugepage(frame) } {
                unsafe { free_prezeroed_2m_huge_span(frame) };
            }
        }
    }
    let mut batch = [PhysFrame::containing_address(PhysAddr::new(0)); 16];
    let mut n = 0usize;
    for slot in DEFERRED_4K_FREES.iter() {
        let phys = slot.swap(0, Ordering::AcqRel);
        if phys != 0 {
            batch[n] = PhysFrame::containing_address(PhysAddr::new(phys));
            n += 1;
            if n == batch.len() {
                // SAFETY: only untouched pre-zeroed 4 KiB frames are enqueued.
                unsafe { mm::buddy_allocator::free_prezeroed_pages_batch(&batch[..n]) };
                n = 0;
            }
        }
    }
    if n > 0 {
        // SAFETY: only untouched pre-zeroed 4 KiB frames are enqueued.
        unsafe { mm::buddy_allocator::free_prezeroed_pages_batch(&batch[..n]) };
    }
}

/// Free all 512 order-0 subpages of an untouched zeroed 2 MiB huge-page span
/// in small stack chunks without bloating kernel stack frames.
pub(crate) unsafe fn free_prezeroed_2m_huge_span(base_frame: PhysFrame<Size4KiB>) {
    let base_phys = base_frame.start_address().as_u64();
    let mut chunk = [base_frame; 64];
    let mut offset = 0usize;
    while offset < mm::HUGE_PAGE_2M_PAGES {
        let count = (mm::HUGE_PAGE_2M_PAGES - offset).min(chunk.len());
        for (i, slot) in chunk.iter_mut().take(count).enumerate() {
            *slot = PhysFrame::containing_address(PhysAddr::new(
                base_phys + ((offset + i) as u64) * 4096,
            ));
        }
        mm::buddy_allocator::free_prezeroed_pages_batch(&chunk[..count]);
        offset += count;
    }
}

/// Split a present user 2 MiB CoW huge page into 512 4 KiB PTEs while preserving
/// strict `Process -> MmState -> PT_LOCK` lock ordering and cgroup PT accounting
/// without blocking any lock inside `#PF` (`IF=0`).
unsafe fn split_huge_cow_page_for_fault(proc_arc: &ProcessArc, virt: VirtAddr) -> CowFaultResult {
    use crate::cgroup::FaultMemoryCharge;
    use mm::buddy_allocator::{try_alloc_zeroed_order0_nonblocking, AllocError};
    use mm::page_table::try_with_current_manager;

    let Some(proc) = proc_arc.try_lock() else {
        return CowFaultResult::Busy;
    };
    let Some(mut mm_state) = proc.mm.try_lock_mut_for_fault() else {
        return CowFaultResult::Busy;
    };
    let cgroup_id = proc.cgroup_id;
    let pt_frame = match try_alloc_zeroed_order0_nonblocking() {
        Ok(frame) => frame,
        Err(AllocError::Busy) => return CowFaultResult::Busy,
        Err(AllocError::Exhausted) => return CowFaultResult::NeedsReclaim,
        Err(_) => return CowFaultResult::Fatal(CowFaultFailure::MetadataCorrupt),
    };
    let mut charge = match FaultMemoryCharge::try_new_soft_deferred(cgroup_id) {
        Ok(c) => c,
        Err(_) => {
            return_unused_zeroed_4k_in_pf(pt_frame);
            return CowFaultResult::Busy;
        }
    };

    let mut pt_slot = Some(pt_frame);
    let mut used = [None; 3];
    let split_outcome = try_with_current_manager(VirtAddr::new(0), |manager| {
        // SAFETY: `pt_frame` was freshly allocated exclusively for this split by
        // `try_alloc_zeroed_order0_nonblocking()` and has no other references.
        let res = manager.try_split_user_2m_to_4k_no_flush(virt, &mut pt_slot);
        if let Ok(mm::page_table::Split2mNonblockingOutcome::Split(pt)) = res {
            used[0] = Some(pt);
            let huge_base = VirtAddr::new(virt.as_u64() & !(mm::HUGE_PAGE_2M_SIZE as u64 - 1));
            mm::flush_current_as_range(huge_base, mm::HUGE_PAGE_2M_SIZE);
        }
        res
    });

    if let Some(unused) = pt_slot.take() {
        return_unused_zeroed_4k_in_pf(unused);
    }

    match split_outcome {
        None => CowFaultResult::Busy,
        Some(Ok(mm::page_table::Split2mNonblockingOutcome::Split(_))) => {
            if charge.try_add_soft(SHARED_FAULT_PAGE_SIZE).is_ok() {
                let committed_pt_bytes = charge.charged_bytes();
                mm_state.record_shared_fault_pt_charge(&used, committed_pt_bytes);
                charge.commit();
            }
            // Retry the faulting store immediately through IRETQ so the normal
            // 4 KiB CoW path handles the now-split leaf.
            CowFaultResult::Busy
        }
        Some(Ok(
            mm::page_table::Split2mNonblockingOutcome::NotHuge
            | mm::page_table::Split2mNonblockingOutcome::Busy,
        )) => CowFaultResult::Busy,
        Some(Err(_)) => CowFaultResult::Fatal(CowFaultFailure::MappingFailed),
    }
}

pub unsafe fn handle_cow_page_fault(pid: ProcessId, fault_addr: usize) -> CowFaultResult {
    use mm::page_table::{try_with_current_manager, UserLeafEntry};

    let virt = VirtAddr::new(fault_addr as u64);
    let page = Page::containing_address(virt);

    // ALL PTE flag reads are now performed under PT_LOCK inside
    // `with_current_manager()`. Previously, `find_pte()` read flags outside the lock,
    // creating a TOCTOU race on SMP with CLONE_THREAD|CLONE_VM: another thread
    // could `munmap`/`mprotect` the page between the unlocked `find_pte()` read and
    // the locked `with_current_manager()` use, leading to stale-flags decisions
    // and potential use-after-free or wrong-frame deallocation.

    // 使用基于当前 CR3 的页表管理器，确保操作正确的地址空间
    let mut frame_alloc = FrameAllocator::new();
    let mut need_huge_split = false;
    let mut accessed_phys = None;

    // non-blocking acquisition (see the deadlock rationale above).
    // `None` means PT_LOCK is contended, which is transient and retryable — it is
    // NOT a property of the faulting page and must never terminate the task.
    let outcome = try_with_current_manager(VirtAddr::new(0), |manager| -> CowFaultResult {
        // Resolve the present 4 KiB leaf ONCE under PT_LOCK.
        // Eliminates both the pre-R114 TOCTOU window and the duplicate 4-level
        // walk + duplicate local invlpg on unique-owner and copy-on-write paths.
        let leaf = match manager.lookup_present_leaf_mut(page) {
            Ok(leaf) => leaf,
            Err(_) => {
                // Check whether a present 2 MiB huge-page CoW leaf covers `virt`.
                if let Some(UserLeafEntry::Huge2M { flags, .. }) = manager.inspect_user_leaf(virt) {
                    if flags.contains(cow_flag()) {
                        need_huge_split = true;
                        return CowFaultResult::Busy;
                    }
                    if flags.contains(PageTableFlags::WRITABLE) {
                        mm::flush_current_as_page(virt);
                        return CowFaultResult::Handled;
                    }
                }
                // If a concurrent swap-out already committed a non-present Swap
                // PTE between the hardware write fault on `PTE_SWAP_WP` and our
                // PT_LOCK acquisition, do not return `NotCow` (the saved fault
                // code still carries PROTECTION_VIOLATION, which would skip the
                // not-present swap-in path and terminate a valid writer). Retry
                // the instruction (or unwind IF=0 usercopy) so the access traps
                // cleanly into swap-in.
                if let Some(raw) = manager.read_raw_user_pte(virt) {
                    if mm::page_table::is_swap_pte(raw) {
                        return CowFaultResult::SwapOutInProgress;
                    }
                }
                // Nothing mapped here as a mutable user CoW leaf: ordinary
                // access violation, not a COW resolution failure.
                return CowFaultResult::NotCow;
            }
        };
        let old_frame = leaf.frame();
        let flags = leaf.flags();

        // Transient swap-out write-protection: quiesce writers until swap-out
        // commits the Swap PTE (which will then fault cleanly into swap-in) or
        // rolls back and restores writability.
        if flags.contains(mm::page_table::PTE_SWAP_WP) {
            return CowFaultResult::SwapOutInProgress;
        }

        // After acquiring the lock, re-check if the page is still COW.
        // Another thread may have resolved this COW fault while we were waiting for the lock.
        // If COW flag is no longer set, check if the page is now writable:
        // - If writable: another thread resolved it, flush TLB and return Ok
        // - If not writable: this was never a COW page, return error to let caller handle it
        if !flags.contains(cow_flag()) {
            if flags.contains(PageTableFlags::WRITABLE) {
                // COW already resolved by another thread, just ensure TLB is consistent
                // Use cross-CPU shootdown to ensure all CPUs see the resolution.
                // On SMP, other CPUs sharing this address space may have stale TLB entries.
                mm::flush_current_as_page(virt);
                return CowFaultResult::Handled;
            } else {
                // Page is not COW and not writable - this is NOT a COW fault
                // Let the caller handle it appropriately (e.g., SIGSEGV)
                return CowFaultResult::NotCow;
            }
        }

        // defense in depth: a failed/denied fork (and the ordinary
        // "child exited first" case) can leave this process as the sole COW
        // owner.  Requiring a fresh frame in that state turns recoverable memory
        // pressure into SIGSEGV.  Atomically consume refcount==1 and restore
        // writability in place; PT_LOCK excludes a concurrent fork publication.
        match PAGE_REF_COUNT.claim_unique(old_frame.start_address().as_u64() as usize) {
            CowUniqueClaim::Claimed => {
                let mut unique_flags = flags;
                unique_flags.remove(cow_flag());
                unique_flags.remove(cow_readonly_flag());
                if !unique_flags.contains(mm::page_table::PTE_UFFD_WP) {
                    unique_flags.insert(PageTableFlags::WRITABLE);
                }
                if leaf.replace(old_frame, old_frame, unique_flags).is_err() {
                    let restored = PAGE_REF_COUNT
                        .restore_unique_claim(old_frame.start_address().as_u64() as usize);
                    debug_assert!(restored, "failed to restore unique COW claim");
                    return CowFaultResult::Fatal(CowFaultFailure::MappingFailed);
                }
                if !PAGE_REF_COUNT.finish_unique_claim(old_frame.start_address().as_u64() as usize)
                {
                    // Metadata corruption: restore the read-only PTE and the
                    // tracking reference if possible.  Never leave a writable
                    // mapping paired with an ambiguous ownership count.
                    let _ = manager.replace_page(page, old_frame, old_frame, flags);
                    let restored = PAGE_REF_COUNT
                        .restore_unique_claim(old_frame.start_address().as_u64() as usize);
                    debug_assert!(restored, "failed to unwind unique COW finalization");
                    mm::flush_current_as_page(virt);
                    return CowFaultResult::Fatal(CowFaultFailure::MetadataCorrupt);
                }
                mm::flush_current_as_page(virt);
                accessed_phys = Some(old_frame.start_address().as_u64());
                return CowFaultResult::Handled;
            }
            CowUniqueClaim::Shared => {}
            CowUniqueClaim::Invalid => {
                // A COW marker without tracking metadata cannot be repaired
                // safely: do not allocate/copy and then guess at ownership.
                return CowFaultResult::Fatal(CowFaultFailure::MetadataCorrupt);
            }
        }

        // 分配新物理页 (strictly non-blocking inside #PF so contended PCP/buddy/
        // transient-cache locks surface as retryable `CowFaultResult::Busy` via
        // `IRETQ` instead of fatal `OutOfMemory`).
        let new_frame = match mm::buddy_allocator::try_alloc_order0_nonblocking() {
            Ok(frame) => frame,
            Err(mm::buddy_allocator::AllocError::Busy) => {
                return CowFaultResult::Busy;
            }
            Err(
                mm::buddy_allocator::AllocError::MetadataCorrupt
                | mm::buddy_allocator::AllocError::AllocatorPoisoned,
            ) => {
                return CowFaultResult::Fatal(CowFaultFailure::MetadataCorrupt);
            }
            Err(mm::buddy_allocator::AllocError::Exhausted) => {
                // Genuine physical buddy exhaustion (buddy, PCP, and transient
                // caches all empty without contention). Defer synchronous
                // clean page-cache reclaim to lock-free IF=1 context.
                return CowFaultResult::NeedsReclaim;
            }
            Err(_) => {
                return CowFaultResult::Fatal(CowFaultFailure::OutOfMemory);
            }
        };

        // 复制页内容（使用高半区直映访问物理内存）
        let old_virt = mm::phys_to_virt(old_frame.start_address());
        let new_virt = mm::phys_to_virt(new_frame.start_address());
        core::ptr::copy_nonoverlapping(old_virt.as_ptr::<u8>(), new_virt.as_mut_ptr::<u8>(), 4096);

        // 设置新标志：移除 COW，添加 WRITABLE
        // `flags` is guaranteed fresh — read under PT_LOCK above.
        let mut new_flags = flags;
        new_flags.remove(cow_flag());
        new_flags.remove(cow_readonly_flag());
        if !new_flags.contains(mm::page_table::PTE_UFFD_WP) {
            new_flags.insert(PageTableFlags::WRITABLE);
        }

        #[cfg(feature = "syscall_test")]
        cow_test::before_replace(pid, page.start_address().as_u64() as usize);

        // LEAD-G8-CHILDREN-SEGV-1: keep PRESENT set throughout the replacement.
        // A sibling's hardware page walk sees either complete mapping. Failure
        // leaves the old leaf untouched; no remap/rollback allocation is needed.
        if leaf.replace(old_frame, new_frame, new_flags).is_err() {
            frame_alloc.deallocate_frame(new_frame);
            return CowFaultResult::Fatal(CowFaultFailure::MappingFailed);
        }

        // Flush TLB on ALL CPUs to ensure the new writable mapping is effective.
        //
        // On SMP, other CPUs in the same address space may have the old COW (read-only) TLB
        // entry cached. Without cross-CPU shootdown, they would continue to trigger COW faults
        // or write to the old frame, causing memory corruption or use-after-free.
        mm::flush_current_as_page(virt);

        // 减少原页引用计数
        // Use page-aligned frame address for refcount key,
        // not the offset-adjusted `old_phys`. `translate_with_flags()` returns
        // `frame.start_address() + offset`, but refcount keys are page-aligned
        // (staged transactionally by `PhysicalPageRefCount::stage_clone_refs` in fork).
        // Using unaligned `old_phys` would miss the entry and return 0, causing
        // premature frame deallocation.
        // Assert alignment to catch future misuse of the refcount API.
        debug_assert!(
            old_frame.start_address().as_u64() % 4096 == 0,
            "COW refcount key must be page-aligned"
        );
        // A COW PTE must already be tracked. Missing/invalid metadata
        // fails leak-safe; only a confirmed tracked last reference may be freed.
        let release = PAGE_REF_COUNT.release(old_frame.start_address().as_u64() as usize);
        if release == CowPageRelease::Last {
            frame_alloc.deallocate_frame(old_frame);
        }

        kprintln!(
            "COW page fault: pid={}, addr=0x{:x} resolved",
            pid,
            fault_addr
        );
        CowFaultResult::Handled
    });

    if let Some(phys) = accessed_phys {
        let _ = mm::reclaim::lru_mark_accessed(phys);
    }
    if need_huge_split {
        // A signal-frame usercopy can nest this fault inside an IRQ return.
        // Keep the table as the owner through the try-only split.
        return match crate::process::try_with_process_ref_irq(pid, |arc| {
            // SAFETY: the same current address space and faulting VA are still active.
            unsafe { split_huge_cow_page_for_fault(arc, virt) }
        }) {
            Some(Some(result)) => result,
            Some(None) => CowFaultResult::NotCow,
            None => CowFaultResult::Busy,
        };
    }

    // `None` is PT_LOCK contention only — transient, and a property
    // of the system rather than of this page or this task. It must never be
    // conflated with a resolution failure.
    outcome.unwrap_or(CowFaultResult::Busy)
}

// COW refcount storage is a boot-reserved physical-frame table
// sized from the discovered managed window (see mm::memory::publish_cow_refcount_table).
// It is NOT a static array sized by an artificial 256 MiB RAM cap, and it is NOT
// allocated from the 1 MiB heap. Lookups remain O(1) and allocation-free.

/// Result of atomically releasing one leaf mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CowPageRelease {
    /// This frame never entered COW tracking; the removed leaf owned it directly.
    Untracked,
    /// Other tracked mappings still own the frame.
    Remaining(u32),
    /// This was the last tracked mapping.
    Last,
    /// The address is malformed or outside the buddy-owned window. Never free it.
    Invalid,
}

/// Result of trying to convert the only tracked COW mapping back to ordinary
/// writable ownership without allocating a replacement frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CowUniqueClaim {
    Claimed,
    Shared,
    Invalid,
}

/// Transient refcount value owned by the PT_LOCK-held unique-upgrade path.
/// Teardown treats it as invalid/leak-safe rather than as an untracked frame.
const COW_UNIQUE_CLAIMED: u32 = u32::MAX;

/// One shared-anonymous mapping's demand-paged ownership state.
///
/// The region owns one PAGE_REF_COUNT pin for every materialized frame.  Each
/// PTE adds one mapping reference; the region pin is released only when the
/// final address-space metadata Arc is dropped.  Slots are preallocated at
/// mmap time so the page-fault path never grows a collection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedPage {
    pub phys_addr: usize,
    pub owner: crate::cgroup::CgroupId,
    /// Bitmask of additional kernel linear aliases (`SECRET_ALIAS_LOW`,
    /// `SECRET_ALIAS_BOOT_ID`) unmapped for `memfd_secret(447)` pages.
    pub secret_aliases: u8,
    /// True when this slot mirrors an earlier physical frame in the same
    /// `SharedAnonPages` (e.g. eBPF `BPF_MAP_TYPE_RINGBUF` double-mapped data ring):
    /// holds its own `PAGE_REF_COUNT` pin without a duplicate cgroup charge.
    pub is_alias: bool,
}

/// Result of attempting to resolve a non-present shared-anonymous or demand page.
pub enum SharedFaultResult {
    Handled,
    Busy,
    NotShared,
    /// Fault hit a swapped-out page PTE; caller must drop all spinlocks,
    /// enable interrupts (`sti`), and invoke `crate::swap::handle_swap_in_fault`.
    NeedsSwapIn(u64),
    /// Fault hit a `userfaultfd(323)` registered range; caller must drop all spinlocks,
    /// enable interrupts (`sti`), and invoke `crate::userfaultfd::handle_userfault_block`.
    NeedsUserfault {
        uffd: Arc<crate::userfaultfd::UserfaultfdState>,
        page_va: usize,
        is_write: bool,
        is_wp: bool,
    },
    /// Fault hit an unfaulted demand-paged ELF `PT_LOAD` page; caller must drop
    /// all spinlocks, enable interrupts (`sti`), and invoke
    /// `crate::fork::handle_elf_demand_page_fault`.
    NeedsElfDemand {
        page_base: usize,
        mm_exec_gen: u64,
    },
    /// Genuine physical frame exhaustion inside `#PF`; caller must drop all
    /// locks, enable interrupts (`sti`), invoke [`reclaim_for_page_fault`],
    /// and retry the faulting instruction if pages were freed.
    NeedsReclaim,
    Fatal(CowFaultFailure),
    /// The named lock is held by the context this fault
    /// interrupted on the same CPU. Retrying could never succeed.
    Reentry(SharedFaultLock),
}

/// The locks `handle_shared_page_fault` try-locks before
/// `PT_LOCK`, each of which records its holding CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharedFaultLock {
    ProcessTable,
    Pcb,
    MmState,
}

impl SharedFaultLock {
    pub const fn name(self) -> &'static str {
        match self {
            Self::ProcessTable => "PROCESS_TABLE",
            Self::Pcb => "PCB",
            Self::MmState => "MmState",
        }
    }
}

/// A failed fault-path try-lock is ordinary contention, unless this CPU is the
/// holder: the interrupted context cannot release it before the fault returns.
fn shared_fault_contended(
    lock: &impl crate::owner_lock::OwnerCpuLock,
    which: SharedFaultLock,
) -> SharedFaultResult {
    if lock.held_by_current_cpu() {
        SharedFaultResult::Reentry(which)
    } else {
        SharedFaultResult::Busy
    }
}

/// Fixed-storage frame allocator for the shared #PF path.  Mapping one 4 KiB
/// leaf can allocate at most three intermediate tables (PDPT/PD/PT), so no
/// heap-backed bookkeeping is needed while interrupts are disabled.
/// Maximum consecutive `#PF` direct-reclaim retries permitted on the same
/// `(pid, fault_page)` before failing closed (prevents cross-node `MPOL_BIND`
/// or concurrent-stealer livelock).
const MAX_CONSECUTIVE_PF_RECLAIM_RETRIES: u64 = 8;

/// Fast-path gate so resolved `#PF` handlers skip hashing/atomic touches unless
/// at least one `#PF` reclaim retry has occurred since boot.
static PF_RECLAIM_STREAK_USED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Lock-free `.bss` streak table tracking consecutive `#PF` direct-reclaim retries
/// per `(pid, fault_page)` SplitMix64 hash (`non_zero_tag56 << 8 | count8`).
static PF_RECLAIM_STREAK: [core::sync::atomic::AtomicU64; 64] =
    [const { core::sync::atomic::AtomicU64::new(0) }; 64];

#[inline]
fn pf_reclaim_streak_bucket_tag(pid: ProcessId, fault_addr: usize) -> (usize, u64) {
    let page = (fault_addr as u64) >> 12;
    let mut h = (pid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ page;
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    let bucket = (h as usize) & 63;
    let tag = (h & !0xFFu64).max(0x100);
    (bucket, tag)
}

#[inline]
fn pf_reclaim_streak_allow(pid: ProcessId, fault_addr: usize) -> bool {
    PF_RECLAIM_STREAK_USED.store(true, Ordering::Relaxed);
    let (bucket, tag) = pf_reclaim_streak_bucket_tag(pid, fault_addr);
    let slot = &PF_RECLAIM_STREAK[bucket];
    let prev = slot.load(Ordering::Relaxed);
    let next_count = if (prev & !0xFFu64) == tag {
        (prev & 0xFFu64).saturating_add(1)
    } else {
        1
    };
    if next_count > MAX_CONSECUTIVE_PF_RECLAIM_RETRIES {
        // Clear tripped slot so a caught SIGSEGV or later PID reuse is never poisoned.
        let _ = slot.compare_exchange(prev, 0, Ordering::Relaxed, Ordering::Relaxed);
        return false;
    }
    slot.store(tag | next_count, Ordering::Relaxed);
    true
}

/// Clear any consecutive `#PF` direct-reclaim streak for `(pid, fault_addr)` once
/// the fault resolves (`Handled`). Zero-overhead fast path when no `#PF` reclaim
/// has occurred.
#[inline]
pub fn clear_pf_reclaim_streak(pid: ProcessId, fault_addr: usize) {
    if !PF_RECLAIM_STREAK_USED.load(Ordering::Relaxed) {
        return;
    }
    let (bucket, tag) = pf_reclaim_streak_bucket_tag(pid, fault_addr);
    let slot = &PF_RECLAIM_STREAK[bucket];
    let prev = slot.load(Ordering::Relaxed);
    if (prev & !0xFFu64) == tag {
        let _ = slot.compare_exchange(prev, 0, Ordering::Relaxed, Ordering::Relaxed);
    }
}

/// Bounded variant of [`reclaim_for_page_fault`] for Ring-3 `#PF` retries:
/// caps consecutive reclaim retries at the exact same `(pid, fault_page)` so
/// multi-node `MPOL_BIND` exhaustion or concurrent allocators cannot livelock.
pub fn reclaim_for_page_fault_bounded(pid: ProcessId, fault_addr: usize) -> bool {
    if !pf_reclaim_streak_allow(pid, fault_addr) {
        return false;
    }
    reclaim_for_page_fault()
}

/// Synchronous page-cache, slab and swap reclaim invoked strictly outside
/// all spinlocks (`PROCESS_TABLE`, `Process`, `MmState`, `VmaReadLock`, `PT_LOCK`,
/// `GLOBAL_BUDDY`) with interrupts enabled (`IF=1`) after a `#PF` physical frame
/// allocation returned `AllocError::Exhausted`.
///
/// Returns `true` after reclaim or when the allocator observes that memory
/// pressure has cleared. Waiting for a deferred exit is bounded independently
/// of the instruction retry limit.
pub fn reclaim_for_page_fault() -> bool {
    const MAX_PF_RECLAIM_ROUNDS: usize = 6;

    let _priority = crate::swap::prioritize_fault_reclaim();
    crate::kswapd::kick_kswapd_now();
    let min_wm = mm::buddy_allocator::min_watermark_pages();
    let free_before = mm::buddy_allocator::free_and_total_pages_fast()
        .map(|(free, _)| free)
        .unwrap_or(0);
    let user_resume_floor = free_before.max(min_wm);

    for _ in 0..MAX_PF_RECLAIM_ROUNDS {
        let out = mm::reclaim::direct_reclaim_with_status(64);
        let free_now = mm::buddy_allocator::free_and_total_pages_fast()
            .map(|(free, _)| free)
            .unwrap_or(0);
        if free_now > user_resume_floor || (out.reclaimed_pages > 0 && free_now > min_wm) {
            return true;
        }
        if out.contended || out.has_dirty_pages || crate::swap::has_active_swap() {
            crate::kswapd::kick_kswapd_now();
            crate::scheduler_hook::force_reschedule();
        } else {
            break;
        }
    }

    // The allocator only posts a fatal exit. On this lock-free path we
    // can give it CPU time without burning additional fault retry slots.
    // Request `min_wm + 1` free pages so OOM killer recognizes pressure when
    // user faults are blocked at `free_pages <= min_wm` (and returns `Freed`
    // without killing if global free memory already exceeds `min_wm`).
    let Some(pid) = current_pid() else {
        return false;
    };
    let tgid = crate::process::current_tgid().unwrap_or(pid);
    let start = crate::time::monotonic_ns();
    mm::oom_killer::wait_for_progress(
        tgid,
        || {
            mm::oom_killer::on_allocation_failure(min_wm.saturating_add(1));
            mm::oom_killer::poll_and_handle_oom()
        },
        || {
            mm::buddy_allocator::free_and_total_pages_fast()
                .is_some_and(|(free, _)| free > user_resume_floor)
        },
        || {
            crate::process::is_pending_irq_kill(pid)
                || crate::process::is_emergency_alloc_pid(pid)
                || crate::process::try_with_process_ref(pid, |arc| {
                    arc.try_lock()
                        .is_some_and(|p| p.needs_exit_progress() || p.thread_group.is_oom_killed())
                })
                .flatten()
                .unwrap_or(false)
        },
        || crate::time::monotonic_ns().saturating_sub(start),
        crate::scheduler_hook::force_reschedule,
    )
}

struct SharedFaultFrameAllocator<'a> {
    buddy: &'a mut mm::buddy_allocator::BuddyAllocator,
    reserves: mm::buddy_allocator::ZoneReserves,
    /// Set once the fault's first frame clears the `User` (`min_wm`) floor;
    /// subsequent companion page-table frames draw against `Kernel` (`min_wm / 2`).
    admitted_user_floor: bool,
    pt_frames: [Option<PhysFrame>; 3],
    pt_len: usize,
    pt_limit: usize,
    exhausted_physical: bool,
}

const SHARED_FAULT_PT_PAGES: usize = 3;
const SHARED_FAULT_PAGE_SIZE: u64 = 0x1000;

impl<'a> SharedFaultFrameAllocator<'a> {
    fn new(
        buddy: &'a mut mm::buddy_allocator::BuddyAllocator,
        pt_spare: usize,
        reserves: mm::buddy_allocator::ZoneReserves,
    ) -> Self {
        Self {
            buddy,
            reserves,
            admitted_user_floor: false,
            pt_frames: [None, None, None],
            pt_len: 0,
            pt_limit: pt_spare.min(SHARED_FAULT_PT_PAGES),
            exhausted_physical: false,
        }
    }

    fn allocate_data_frame(&mut self) -> Option<PhysFrame> {
        let frame = self.buddy.alloc_pages_with_reserve(0, self.reserves.user)?;
        self.admitted_user_floor = true;
        Some(frame)
    }

    fn deallocate_frame(&mut self, frame: PhysFrame) {
        self.buddy.free_pages(frame, 0);
    }

    fn pt_bytes(&self) -> u64 {
        (self.pt_len as u64) * SHARED_FAULT_PAGE_SIZE
    }

    fn tracked_pt_frames(&self) -> &[Option<PhysFrame>; SHARED_FAULT_PT_PAGES] {
        &self.pt_frames
    }

    /// Detach empty page-table frames created by a failed `map_page` call.
    ///
    /// `map_to` can publish intermediate tables before it discovers that the
    /// leaf cannot be installed.  The rollback helper clears only tables that
    /// are proven empty and leaves upper tables reachable when a peer root may
    /// alias them.  Any retained frames remain charged in the inherited PT
    /// basis and are reclaimed with the address space.
    unsafe fn rollback_pt_tables(
        &mut self,
        manager: &mut mm::page_table::PageTableManager,
        virt: VirtAddr,
    ) -> usize {
        let mut reclaimed = [None; SHARED_FAULT_PT_PAGES];
        let rollback = manager.rollback_tracked_leaf_tables(
            virt,
            SHARED_FAULT_PAGE_SIZE as usize,
            self.tracked_pt_frames(),
            self.pt_len,
            &mut reclaimed,
            false,
        );
        if !rollback.all_accounted {
            // Unknown ownership is quarantined.  Keeping every frame live is
            // over-accounting, while freeing an unproven frame risks UAF.
            return self.pt_len;
        }
        let mut reclaimed_count = 0;
        for frame in reclaimed.into_iter().flatten() {
            for tracked in self.pt_frames.iter_mut() {
                if *tracked == Some(frame) {
                    *tracked = None;
                }
            }
            self.deallocate_frame(frame);
            reclaimed_count += 1;
        }
        self.pt_len.saturating_sub(reclaimed_count)
    }
}

unsafe impl x86_64::structures::paging::FrameAllocator<Size4KiB> for SharedFaultFrameAllocator<'_> {
    fn allocate_frame(&mut self) -> Option<PhysFrame<Size4KiB>> {
        if self.pt_len == self.pt_limit {
            return None;
        }
        let reserve = if self.admitted_user_floor {
            self.reserves.kernel
        } else {
            self.reserves.user
        };
        let Some(frame) = self.buddy.alloc_pages_with_reserve(0, reserve) else {
            self.exhausted_physical = true;
            return None;
        };
        self.admitted_user_floor = true;
        self.pt_frames[self.pt_len] = Some(frame);
        self.pt_len += 1;
        Some(frame)
    }
}

/// A deferred exit or a remote copy may have temporarily switched CR3.
/// Never populate that root using the current task's VM metadata or charges.
#[inline]
pub(crate) fn owns_active_user_root(proc: &crate::process::Process) -> bool {
    let active = Cr3::read().0.start_address().as_u64() as usize;
    proc.memory_space != 0
        && (active == proc.memory_space
            || (proc.user_memory_space != 0 && active == proc.user_memory_space))
}

/// Resolve one demand fault in a shared-anonymous region.  The Process and
/// MmState guards remain held while the region slot and page table transaction
/// complete; every lower lock is try-only so contention returns `Busy` and the
/// faulting instruction is retried by the exception path. A failed try-lock of
/// `PROCESS_TABLE`, the PCB or `MmState` that this CPU itself holds returns
/// `Reentry` instead.
/// Unified non-present demand page-fault resolver for Ring-3 and guarded
/// usercopy faults: acquires `PROCESS_TABLE`, PCB, `Cr3`, and `MmState` ONCE,
/// checking shared-anonymous regions first (O(1) skip when empty) and then
/// lazy private-anonymous regions if `allow_private_demand` is true.
pub unsafe fn handle_demand_page_fault(
    pid: ProcessId,
    fault_addr: usize,
    is_write: bool,
    is_exec: bool,
    allow_private_demand: bool,
) -> SharedFaultResult {
    #[cfg(target_os = "none")]
    {
        let cpu = cpu_local::try_current_cpu_id_gs_fast().unwrap_or_else(cpu_local::current_cpu_id);
        if let Ok(Some(res)) =
            crate::process::with_current_task_proc_try_locked_on_cpu(cpu, pid, |proc| {
                if proc.pid != pid {
                    return SharedFaultResult::NotShared;
                }
                if !owns_active_user_root(proc) {
                    return SharedFaultResult::NotShared;
                }
                if allow_private_demand {
                    if let Some(res) = handle_private_anon_page_fault_vma_locked(
                        proc, fault_addr, is_write, is_exec,
                    ) {
                        return res;
                    }
                }
                let Some(mut mm_state) = proc.mm.try_lock_mut_for_fault() else {
                    return shared_fault_contended(&*proc.mm, SharedFaultLock::MmState);
                };

                if !mm_state.shared_regions.is_empty() {
                    let shared_res =
                        handle_shared_page_fault_locked(proc, &mut mm_state, fault_addr);
                    if !matches!(shared_res, SharedFaultResult::NotShared) {
                        return shared_res;
                    }
                }

                if crate::swap::has_active_swap() {
                    let swap_res =
                        probe_swap_pte_fault_locked(&mm_state, fault_addr, is_write, is_exec);
                    if !matches!(swap_res, SharedFaultResult::NotShared) {
                        return swap_res;
                    }
                }

                if allow_private_demand && !mm_state.uffd_ranges.is_empty() {
                    let uffd_res =
                        probe_uffd_missing_fault_locked(&mm_state, fault_addr, is_write, is_exec);
                    if !matches!(uffd_res, SharedFaultResult::NotShared) {
                        return uffd_res;
                    }
                }

                if allow_private_demand
                    && (mm_state.elf_demand_segments.is_some() || !mm_state.file_regions.is_empty())
                {
                    let elf_res =
                        probe_elf_demand_fault_locked(&mm_state, fault_addr, is_write, is_exec);
                    if !matches!(elf_res, SharedFaultResult::NotShared) {
                        return elf_res;
                    }
                }

                if allow_private_demand {
                    handle_private_anon_page_fault_locked(
                        proc,
                        &mut mm_state,
                        fault_addr,
                        is_write,
                        is_exec,
                    )
                } else {
                    SharedFaultResult::NotShared
                }
            })
        {
            return res;
        }
    }
    let Some(res) = crate::process::try_with_process_ref(pid, |process_arc| {
        let Some(proc) = process_arc.try_lock() else {
            return shared_fault_contended(&**process_arc, SharedFaultLock::Pcb);
        };
        if proc.pid != pid {
            return SharedFaultResult::NotShared;
        }
        if !owns_active_user_root(&proc) {
            return SharedFaultResult::NotShared;
        }
        if allow_private_demand {
            if let Some(res) =
                handle_private_anon_page_fault_vma_locked(&proc, fault_addr, is_write, is_exec)
            {
                return res;
            }
        }
        let Some(mut mm_state) = proc.mm.try_lock_mut_for_fault() else {
            return shared_fault_contended(&*proc.mm, SharedFaultLock::MmState);
        };

        if !mm_state.shared_regions.is_empty() {
            let shared_res = handle_shared_page_fault_locked(&proc, &mut mm_state, fault_addr);
            if !matches!(shared_res, SharedFaultResult::NotShared) {
                return shared_res;
            }
        }

        if crate::swap::has_active_swap() {
            let swap_res = probe_swap_pte_fault_locked(&mm_state, fault_addr, is_write, is_exec);
            if !matches!(swap_res, SharedFaultResult::NotShared) {
                return swap_res;
            }
        }

        if allow_private_demand && !mm_state.uffd_ranges.is_empty() {
            let uffd_res =
                probe_uffd_missing_fault_locked(&mm_state, fault_addr, is_write, is_exec);
            if !matches!(uffd_res, SharedFaultResult::NotShared) {
                return uffd_res;
            }
        }

        if allow_private_demand
            && (mm_state.elf_demand_segments.is_some() || !mm_state.file_regions.is_empty())
        {
            let elf_res = probe_elf_demand_fault_locked(&mm_state, fault_addr, is_write, is_exec);
            if !matches!(elf_res, SharedFaultResult::NotShared) {
                return elf_res;
            }
        }

        if allow_private_demand {
            handle_private_anon_page_fault_locked(
                &proc,
                &mut mm_state,
                fault_addr,
                is_write,
                is_exec,
            )
        } else {
            SharedFaultResult::NotShared
        }
    }) else {
        return shared_fault_contended(
            &*crate::process::PROCESS_TABLE,
            SharedFaultLock::ProcessTable,
        );
    };
    res.unwrap_or(SharedFaultResult::NotShared)
}

pub unsafe fn handle_shared_page_fault(pid: ProcessId, fault_addr: usize) -> SharedFaultResult {
    handle_demand_page_fault(pid, fault_addr, false, false, false)
}

/// Inspect the current leaf PTE for a swapped-out entry while holding
/// `Process -> MmState`. Never allocates or acquires `SWAP_AREAS`.
unsafe fn probe_swap_pte_fault_locked(
    mm_state: &crate::process::MmState,
    fault_addr: usize,
    is_write: bool,
    is_exec: bool,
) -> SharedFaultResult {
    let page_base = fault_addr & !0xfff;
    let virt = VirtAddr::new(page_base as u64);
    let Some(raw_opt) =
        mm::page_table::try_with_current_manager_opt_sync(VirtAddr::new(0), |mgr| {
            (mgr.read_raw_user_pte(virt), false)
        })
    else {
        return SharedFaultResult::Busy;
    };
    let Some(raw) = raw_opt else {
        return SharedFaultResult::NotShared;
    };
    let Some((_, _, mut prot_r, mut prot_w, mut prot_x)) = mm::page_table::decode_swap_pte(raw)
    else {
        return SharedFaultResult::NotShared;
    };
    if mm_state.fork_in_progress {
        return SharedFaultResult::Busy;
    }
    if let Some((&vma_base, &entry)) = mm_state.mmap_regions.range(..=page_base).next_back() {
        if page_base < vma_base.saturating_add(entry.len()) {
            if entry.has_transient() {
                return SharedFaultResult::Busy;
            }
            if entry.is_prot_none() {
                return SharedFaultResult::NotShared;
            }
            prot_r = prot_r && entry.prot_read();
            prot_w = prot_w && entry.prot_write();
            prot_x = prot_x && entry.prot_exec();
        }
    }
    if (is_write && !prot_w) || (is_exec && !prot_x) || (!prot_r && !prot_w && !prot_x) {
        return SharedFaultResult::NotShared;
    }
    SharedFaultResult::NeedsSwapIn(raw)
}

/// Check if a non-present private-anonymous fault falls inside a `userfaultfd(323)`
/// `UFFDIO_REGISTER_MODE_MISSING` range while holding `Process -> MmState`.
unsafe fn probe_uffd_missing_fault_locked(
    mm_state: &crate::process::MmState,
    fault_addr: usize,
    is_write: bool,
    is_exec: bool,
) -> SharedFaultResult {
    let page_base = fault_addr & !0xfff;
    let Some(uffd) =
        mm_state.lookup_uffd_for_fault(page_base, crate::userfaultfd::UFFDIO_REGISTER_MODE_MISSING)
    else {
        return SharedFaultResult::NotShared;
    };
    let Some((&vma_base, &entry)) = mm_state.mmap_regions.range(..=page_base).next_back() else {
        return SharedFaultResult::NotShared;
    };
    if page_base >= vma_base.saturating_add(entry.len())
        || entry.is_shared()
        || entry.is_file()
        || entry.is_prot_none()
        || mm_state.is_secret_page(page_base)
    {
        return SharedFaultResult::NotShared;
    }
    if mm_state.fork_in_progress || entry.has_transient() {
        return SharedFaultResult::Busy;
    }
    if (is_write && !entry.prot_write())
        || (is_exec && !entry.prot_exec())
        || (!entry.prot_read() && !entry.prot_write() && !entry.prot_exec())
    {
        return SharedFaultResult::NotShared;
    }
    // If a concurrent `UFFDIO_COPY` / `UFFDIO_ZEROPAGE` already installed the
    // page while we were entering `#PF`, flush local TLB and retry cleanly.
    let virt = VirtAddr::new(page_base as u64);
    match mm::page_table::try_with_current_manager(VirtAddr::new(0), |mgr| {
        mgr.translate_with_flags(virt).is_some()
    }) {
        None => return SharedFaultResult::Busy,
        Some(true) => {
            mm::tlb_shootdown::flush_page_local(virt);
            return SharedFaultResult::Handled;
        }
        Some(false) => {}
    }
    SharedFaultResult::NeedsUserfault {
        uffd,
        page_va: page_base,
        is_write,
        is_wp: false,
    }
}

/// Revalidate process cgroup membership and address-space generation while
/// holding `Process -> MmState` after potentially sleeping backing I/O (e.g.
/// `io.max` throttling) and before charging a demand-faulted page. If a
/// concurrent migration or exec occurred, returns `Retry` instead of
/// misclassifying the fault as `Fatal`.
fn charge_demand_fault_page_locked(
    proc: &crate::process::Process,
    mm: &crate::process::MmState,
    cgroup_id: u64,
    expected_exec_gen: u64,
    bytes: u64,
) -> Result<(), ElfDemandFaultError> {
    if proc.state == crate::process::ProcessState::Terminated || proc.memory_space == 0 {
        return Err(ElfDemandFaultError::Fatal);
    }
    if proc.cgroup_id != cgroup_id {
        return Err(ElfDemandFaultError::Retry);
    }
    if mm.mm_exec_gen != expected_exec_gen || mm.fork_in_progress {
        return Err(ElfDemandFaultError::Retry);
    }
    crate::cgroup::try_charge_memory(cgroup_id, bytes).map_err(|_| ElfDemandFaultError::OutOfMemory)
}

/// Inspect `MmState::elf_demand_segments` while holding `Process -> MmState`
/// inside `#PF` (`IF=0`). Never allocates or invokes VFS I/O.
unsafe fn probe_elf_demand_fault_locked(
    mm_state: &crate::process::MmState,
    fault_addr: usize,
    is_write: bool,
    is_exec: bool,
) -> SharedFaultResult {
    let page_base = fault_addr & !0xfff;
    let perm_ok = if let Some(seg) = mm_state.elf_demand_segments.as_deref().and_then(|segs| {
        segs.iter()
            .find(|s| page_base >= s.page_base && page_base < s.page_end)
    }) {
        !(is_write && !seg.prot_write) && !(is_exec && !seg.prot_exec)
    } else if let Some((&vma_base, fr)) = mm_state.file_regions.range(..=page_base).next_back() {
        let vma_end = vma_base.saturating_add(fr.len);
        let demand_eligible = page_base < vma_end
            && fr.backing.mmio_phys_range().is_none()
            && fr.can_fault_file(is_write);
        if demand_eligible {
            match mm_state.mmap_regions.range(..=page_base).next_back() {
                Some((&mb, &entry)) if page_base < mb.saturating_add(entry.len()) => {
                    if entry.has_transient() {
                        return SharedFaultResult::Busy;
                    }
                    if entry.is_prot_none()
                        || (is_write && !entry.prot_write())
                        || (is_exec && !entry.prot_exec())
                        || (!entry.prot_read() && !entry.prot_write() && !entry.prot_exec())
                    {
                        return SharedFaultResult::NotShared;
                    }
                    // Defer live EOF resolution to `handle_elf_demand_page_fault`
                    // (which calls `backing.file_size()` outside spinlocks so
                    // grown files fault in cleanly and truncated files raise SIGBUS).
                    true
                }
                _ => return SharedFaultResult::NotShared,
            }
        } else {
            return SharedFaultResult::NotShared;
        }
    } else {
        return SharedFaultResult::NotShared;
    };
    if mm_state.fork_in_progress {
        return SharedFaultResult::Busy;
    }
    if !perm_ok {
        return SharedFaultResult::NotShared;
    }
    // If a racing sibling thread already mapped this ELF page before we
    // entered `#PF`, flush the local TLB and resume without blocking I/O.
    let virt = VirtAddr::new(page_base as u64);
    match mm::page_table::try_with_current_manager(VirtAddr::new(0), |mgr| {
        mgr.translate_with_flags(virt).is_some()
    }) {
        None => return SharedFaultResult::Busy,
        Some(true) => {
            mm::tlb_shootdown::flush_page_local(virt);
            return SharedFaultResult::Handled;
        }
        Some(false) => {}
    }
    SharedFaultResult::NeedsElfDemand {
        page_base,
        mm_exec_gen: mm_state.mm_exec_gen,
    }
}

/// Error returned by [`handle_elf_demand_page_fault`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElfDemandFaultError {
    /// Concurrent `fork`, `execve`, cgroup migration, or PT contention;
    /// caller should retry cleanly.
    Retry,
    /// Non-blocking cgroup `io.max` admission deferred sleeping under an outer
    /// [`crate::cgroup::NonBlockingIoThrottleGuard`]; caller MUST unwind
    /// immediately without retrying so the outer lock holder can release locks
    /// and wait outside.
    DeferredIoThrottle,
    /// Blocking backing I/O (e.g. cgroup `io.max` throttle wait) was interrupted
    /// by a pending fatal signal (`SIGKILL`) or `exec_handoff`.
    Interrupted,
    /// Access landed past current backing EOF (e.g. post-`mmap` truncation) or
    /// hit a backing I/O error; Ring-3 faults should receive `SIGBUS`.
    Bus,
    /// Physical frame, page-table, or cgroup memory allocation failed after
    /// bounded reclaim; syscall callers should propagate `ENOMEM`.
    OutOfMemory,
    /// Non-OOM fatal error (invalid permission/access, corrupt metadata, etc.).
    Fatal,
}

/// Frame allocator wrapper recording up to 3 intermediate page-table frames
/// allocated while installing one demand-paged ELF leaf page.
struct ElfDemandPtRecorder {
    inner: FrameAllocator,
    used: [Option<PhysFrame<Size4KiB>>; 3],
    count: usize,
}

impl ElfDemandPtRecorder {
    fn new() -> Self {
        Self {
            inner: FrameAllocator::new(),
            used: [None; 3],
            count: 0,
        }
    }
}

unsafe impl x86_64::structures::paging::FrameAllocator<Size4KiB> for ElfDemandPtRecorder {
    fn allocate_frame(&mut self) -> Option<PhysFrame<Size4KiB>> {
        let frame = self.inner.allocate_frame()?;
        if self.count < self.used.len() {
            self.used[self.count] = Some(frame);
            self.count += 1;
        }
        Some(frame)
    }
}

enum SharedCacheAccess {
    Fault { write: bool, exec: bool },
    Mlock,
}

/// mlock has already claimed the VMA with PENDING_MPROTECT. Use the
/// shared cache fault path without relaxing transient checks for user faults.
pub(crate) fn populate_locked_shared_file(
    process: &ProcessArc,
    base: usize,
    fr: &crate::process::FileMmapRegion,
) -> Result<(), crate::syscall::SyscallError> {
    use crate::syscall::SyscallError;
    let pages = fr.shared_pages.as_ref().ok_or(SyscallError::EFAULT)?;
    pages
        .backing
        .check_shared_fault_range(fr.file_offset / 4096, fr.len / 4096)
        .map_err(|_| SyscallError::ENOMEM)?;
    let (exec_gen, cgroup) = {
        let proc = process.lock();
        let gen = proc.mm.lock().mm_exec_gen;
        (gen, proc.cgroup_id)
    };
    const MAX_LOCKED_FAULT_RETRIES: usize = 64;
    for offset in (0..fr.len).step_by(4096) {
        let va = base + offset;
        let index = (fr.file_offset + offset as u64) / 4096;
        let mut last_err = ElfDemandFaultError::Retry;
        let mut ok = false;
        for _ in 0..MAX_LOCKED_FAULT_RETRIES {
            match fault_shared_file_page(
                process,
                pages,
                va,
                index,
                exec_gen,
                cgroup,
                SharedCacheAccess::Mlock,
            ) {
                Ok(_) => {
                    ok = true;
                    break;
                }
                Err(ElfDemandFaultError::Retry) => {
                    last_err = ElfDemandFaultError::Retry;
                    crate::scheduler_hook::cond_resched();
                }
                Err(err) => {
                    last_err = err;
                    break;
                }
            }
        }
        if !ok {
            return Err(match last_err {
                ElfDemandFaultError::Retry | ElfDemandFaultError::DeferredIoThrottle => {
                    SyscallError::EAGAIN
                }
                ElfDemandFaultError::Interrupted => SyscallError::EINTR,
                _ => SyscallError::ENOMEM,
            });
        }
        if offset % (64 * 4096) == 63 * 4096 {
            crate::scheduler_hook::cond_resched();
        }
    }
    Ok(())
}

#[inline]
fn map_prepared_parent_output_err(err: crate::syscall::SyscallError) -> ForkError {
    match err {
        crate::syscall::SyscallError::EAGAIN => ForkError::MmapTransientState,
        crate::syscall::SyscallError::ENOMEM => ForkError::MemoryAllocationFailed,
        crate::syscall::SyscallError::EINTR => ForkError::ParentKilled,
        _ => ForkError::InvalidChildTid,
    }
}

#[inline]
fn classify_shared_file_fault_err(err: crate::syscall::SyscallError) -> ElfDemandFaultError {
    match err {
        crate::syscall::SyscallError::ENOMEM => ElfDemandFaultError::OutOfMemory,
        crate::syscall::SyscallError::EINTR => ElfDemandFaultError::Interrupted,
        crate::syscall::SyscallError::EAGAIN => {
            if crate::cgroup::has_deferred_nonblocking_io_throttle() {
                ElfDemandFaultError::DeferredIoThrottle
            } else {
                ElfDemandFaultError::Retry
            }
        }
        _ => ElfDemandFaultError::Bus,
    }
}

#[inline]
fn classify_shared_file_map_err(err: mm::page_table::MapError) -> ElfDemandFaultError {
    match err {
        mm::page_table::MapError::FrameAllocationFailed => ElfDemandFaultError::OutOfMemory,
        _ => ElfDemandFaultError::Fatal,
    }
}

/// Resolve a shared cache fault. The caller owns a snapshot of the mapping,
/// never a process or MM guard. Loading the page can enter reclaim or swap I/O.
fn fault_shared_file_page(
    process: &ProcessArc,
    pages: &crate::process::SharedFilePagesArc,
    va: usize,
    index: u64,
    exec_gen: u64,
    cgroup: u64,
    access: SharedCacheAccess,
) -> Result<bool, ElfDemandFaultError> {
    use ElfDemandFaultError::{Bus, Fatal, OutOfMemory, Retry};
    let slot_idx = index
        .checked_sub(pages.base_file_page)
        .map(|i| i as usize)
        .filter(|&i| i < pages.pages.len())
        .ok_or(Fatal)?;
    let backing = &pages.backing;
    let candidate = match pages.slot_get(slot_idx) {
        Some(page) => page,
        None => {
            if index >= backing.file_size().map_err(|_| Bus)?.div_ceil(4096) {
                return Err(Bus);
            }
            pages
                .get_or_load_page(index)
                .map_err(classify_shared_file_fault_err)?
        }
    };
    let _guard = backing
        .shared_fault_lock()
        .ok_or(Fatal)?
        .try_lock()
        .ok_or(Retry)?;
    register_fault_shared_pages(pages, candidate.inode_id).map_err(|_| OutOfMemory)?;
    // Even a populated slot may have lost its storage to a hole punch.
    let newly_allocated = backing
        .prepare_shared_fault(index)
        .map_err(classify_shared_file_fault_err)?;

    let outcome: Result<bool, ElfDemandFaultError> = (|| {
        let proc = process.try_lock().ok_or(Retry)?;
        if proc.memory_space == 0 || proc.state == crate::process::ProcessState::Terminated {
            return Err(Fatal);
        }
        let mut mm = proc.mm.try_lock_mut_for_fault().ok_or(Retry)?;
        if mm.fork_in_progress || mm.mm_exec_gen != exec_gen || proc.cgroup_id != cgroup {
            return Err(Retry);
        }
        let (&base, fr) = mm.file_regions.range(..=va).next_back().ok_or(Retry)?;
        let (&start, &entry) = mm.mmap_regions.range(..=va).next_back().ok_or(Retry)?;
        if va - base >= fr.len
            || va - start >= entry.len()
            || !fr.shared
            || !fr
                .shared_pages
                .as_ref()
                .is_some_and(|s| Arc::ptr_eq(s, pages))
            || fr.file_offset / 4096 + ((va - base) / 4096) as u64 != index
            || entry.is_prot_none()
            || (entry.prot_write() && !pages.is_writable())
            || match access {
                SharedCacheAccess::Fault { write, exec } => {
                    entry.has_transient()
                        || (write && !entry.prot_write())
                        || (exec && !entry.prot_exec())
                }
                SharedCacheAccess::Mlock => !entry.is_pending_mprotect(),
            }
        {
            return Err(Retry);
        }

        let (page, inserted_slot) = pages.try_pin_slot(slot_idx, &candidate, || {
            let phys = candidate.physical_address() as usize;
            PAGE_REF_COUNT
                .acquire_external_shared_pair(phys)
                .map_err(|_| Fatal)?;
            // Keep one owner reference in the slot. Each mapping below obtains
            // its own reference, including a refault after invalidation.
            let _ = PAGE_REF_COUNT.release(phys);
            Ok::<(), ElfDemandFaultError>(())
        })?;
        let phys = page.physical_address() as usize;
        let virt = VirtAddr::new(va as u64);
        let mut flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
        if entry.prot_write() {
            flags |= PageTableFlags::WRITABLE;
        }
        if !entry.prot_exec() {
            flags |= PageTableFlags::NO_EXECUTE;
        }
        let mut pt = ElfDemandPtRecorder::new();
        let result = unsafe {
            mm::page_table::with_user_root_manager_sync(
                proc.memory_space as u64,
                proc.user_memory_space as u64,
                |mgr| {
                    if mgr.translate_with_flags(virt).is_some() {
                        return (Ok(false), false);
                    }
                    if PAGE_REF_COUNT.acquire_shared_mapping(phys).is_err() {
                        return (Err(Fatal), false);
                    }
                    if let Err(err) = mgr.map_page_with_rmap_flags(
                        Page::<Size4KiB>::containing_address(virt),
                        PhysFrame::containing_address(PhysAddr::new(phys as u64)),
                        flags,
                        mm::RMAP_FLAG_FILE | mm::RMAP_FLAG_SHARED,
                        &mut pt,
                    ) {
                        let _ = PAGE_REF_COUNT.release(phys);
                        return (Err(classify_shared_file_map_err(err)), false);
                    }
                    (Ok(true), true)
                },
            )
        };
        if pt.count > 0 {
            let bytes = pt.count as u64 * 4096;
            crate::cgroup::charge_memory_forced(cgroup, bytes);
            mm.record_shared_fault_pt_charge(&pt.used, bytes);
        }
        if result == Some(Ok(true)) {
            mm.shared_fault_resident_pages = mm.shared_fault_resident_pages.saturating_add(1);
            mm::tlb_shootdown::flush_page_local(virt);
        } else if inserted_slot {
            // PTE was not installed; release the owner pin we just created so
            // failed faults never leak a cache pin.
            let _ = pages.evict_pinned_page(&page);
        }
        result.unwrap_or(Err(Retry))
    })();

    if newly_allocated {
        backing.finish_shared_fault(index, outcome == Ok(true));
    }
    outcome
}

/// Phase 1 of discard: revoke PTE aliases before the backing inode refunds a
/// whole page. Keeps `SharedFilePages` owner pins intact so an `EAGAIN` midway
/// through a multi-page discard never drops a dirty detached cache entry.
pub fn invalidate_shared_file_page(page: &Arc<mm::PageCacheEntry>) -> bool {
    let phys = page.physical_address();
    let mut aliases = [mm::RmapEntry::default(); 8];
    let mut removed = 0;
    let complete = 'scan: loop {
        let found = mm::rmap_collect_for_frame_checked(phys, &mut aliases);
        let count = if found.entries != 0 {
            found.entries
        } else if found.incomplete {
            // A past overflow makes the entire shard suspect even if all
            // recorded aliases have gone. Only a full walk can prove absence.
            match untracked_shared_alias(page) {
                Ok(Some(alias)) => {
                    aliases[0] = alias;
                    1
                }
                Ok(None) => break true,
                Err(()) => break false,
            }
        } else {
            break true;
        };
        for alias in &aliases[..count] {
            if !revoke_shared_alias(page, alias) {
                break 'scan false;
            }
            removed += 1;
        }
    };
    // A concurrent munmap may have removed its reverse map but not yet
    // completed its shootdown. Flush even when the scan started empty.
    mm::tlb_shootdown::flush_all_address_spaces();
    if removed != 0 {
        // A partial failure must preserve data written up to shootdown.
        mm::PAGE_CACHE.mark_dirty(page);
        for _ in 0..removed {
            let _ = PAGE_REF_COUNT.release(phys as usize);
        }
    }
    complete
}

/// Phase 2 of discard: called AFTER the backing inode has committed its
/// truncate/hole-punch and zeroed discarded pages (still holding
/// `shared_fault_lock`). Releases `SharedFilePages` owner pins once no
/// in-flight `munmap` PTE release remains so discarded frames are reclaimable.
pub fn release_discarded_shared_file_page(page: &Arc<mm::PageCacheEntry>) -> bool {
    let phys = page.physical_address();
    let mut pinned_count = 0usize;
    if !for_each_fault_shared_pages(page.inode_id, |sfp| {
        if sfp.pins_page(page) {
            pinned_count += 1;
        }
    }) {
        return false;
    }
    if PAGE_REF_COUNT.count(phys as usize) as usize > pinned_count {
        // A concurrent munmap/mremap/exit unmapped its PTE before our rmap
        // scan and has not yet called `PAGE_REF_COUNT.release`; retry after it
        // finishes so releasing our owner pins never drives a racing release
        // from 1 -> 0.
        return false;
    }
    loop {
        let mut evicted_any = false;
        if !for_each_fault_shared_pages(page.inode_id, |sfp| {
            if sfp.evict_pinned_page(page) {
                evicted_any = true;
            }
        }) {
            return false;
        }
        if !evicted_any {
            break;
        }
    }
    true
}

fn untracked_shared_alias(page: &Arc<mm::PageCacheEntry>) -> Result<Option<mm::RmapEntry>, ()> {
    let epoch = FILE_FORK_EPOCH.load(Ordering::Acquire);
    for pid in crate::process::process_table_snapshot().ok_or(())? {
        let Some(task) = get_process(pid) else {
            continue;
        };
        let proc = task.try_lock().ok_or(())?;
        if proc.memory_space == 0 {
            continue;
        }
        let mm = proc.mm.try_lock().ok_or(())?;
        if mm.fork_in_progress {
            return Err(());
        }
        for (&base, fr) in mm.file_regions.iter() {
            let Some(pages) = fr.shared_pages.as_ref().filter(|s| s.fault_on_access) else {
                continue;
            };
            let (start, end) = fr.file_page_range();
            if !(start..end).contains(&page.index) || !pages.pins_page(page) {
                continue;
            }
            let va = base + ((page.index - start) as usize) * 4096;
            let as_id = proc.memory_space as u64;
            let present = unsafe {
                mm::page_table::with_user_root_manager(as_id, |mgr| {
                    mgr.translate_with_flags(VirtAddr::new(va as u64))
                        .is_some_and(|(pa, _)| pa.as_u64() == page.physical_address())
                })
            }
            .ok_or(())?;
            if present {
                return Ok(Some(mm::RmapEntry {
                    as_id,
                    va,
                    phys_addr: page.physical_address(),
                    flags: mm::RMAP_FLAG_SHARED | mm::RMAP_FLAG_FILE,
                }));
            }
        }
    }
    if FILE_FORK_EPOCH.load(Ordering::Acquire) != epoch {
        return Err(());
    }
    Ok(None)
}

fn revoke_shared_alias(page: &Arc<mm::PageCacheEntry>, alias: &mm::RmapEntry) -> bool {
    let Some(process) = crate::process::find_live_process_by_memory_space(alias.as_id as usize)
    else {
        return false;
    };
    let Some(proc) = process.try_lock() else {
        return false;
    };
    if proc.memory_space as u64 != alias.as_id {
        return false;
    }
    let Some(mut mm) = proc.mm.try_lock_mut_for_fault() else {
        return false;
    };
    let va = alias.va;
    let Some((&base, fr)) = mm.file_regions.range(..=va).next_back() else {
        return false;
    };
    let Some(pages) = &fr.shared_pages else {
        return false;
    };
    if mm.fork_in_progress
        || mm.swap_out_inhibit > 0
        || !fr.shared
        || !pages.fault_on_access
        || va - base >= fr.len
        || fr.file_offset / 4096 + ((va - base) / 4096) as u64 != page.index
        || !mm
            .mmap_regions
            .range(..=va)
            .next_back()
            .is_some_and(|(&start, entry)| va - start < entry.len() && !entry.has_transient())
        || !pages.pins_page(page)
    {
        return false;
    }
    let virt = VirtAddr::new(va as u64);
    let removed = (unsafe {
        mm::page_table::with_user_root_manager_sync(
            alias.as_id,
            proc.user_memory_space as u64,
            |mgr| {
                if !mgr
                    .translate_with_flags(virt)
                    .is_some_and(|(pa, _)| pa.as_u64() == page.physical_address())
                {
                    return (false, false);
                }
                let removed = mgr.unmap_single_user_page_no_flush(virt).is_some();
                (removed, removed)
            },
        )
    }) == Some(true);
    if removed {
        let _ = mm.sample_hiwater_rss();
        mm.shared_fault_resident_pages = mm.shared_fault_resident_pages.saturating_sub(1);
    }
    removed
}

/// Resolve one demand-paged ELF `PT_LOAD` page fault for `pid` at `page_base`.
///
/// MUST be invoked outside all `Process`/`MmState`/`PT_LOCK` locks with
/// interrupts enabled (`IF=1`), as it performs blocking VFS `read_at` I/O.
/// Returns `Ok(true)` if a new 4 KiB frame was mapped, `Ok(false)` if a
/// sibling thread already mapped the page.
pub fn handle_elf_demand_page_fault(
    pid: ProcessId,
    page_base: usize,
    expected_exec_gen: u64,
    is_write: bool,
    is_exec: bool,
) -> Result<bool, ElfDemandFaultError> {
    handle_elf_demand_page_fault_inner(pid, None, page_base, expected_exec_gen, is_write, is_exec)
}

/// Generation-pinned variant of [`handle_elf_demand_page_fault`] for remote
/// callers (`ptrace`, `process_vm_readv`/`writev`) so PID recycling cannot
/// fault into an unrelated process.
pub fn handle_elf_demand_page_fault_checked(
    pid: ProcessId,
    expected_target_gen: u64,
    page_base: usize,
    expected_exec_gen: u64,
    is_write: bool,
    is_exec: bool,
) -> Result<bool, ElfDemandFaultError> {
    handle_elf_demand_page_fault_inner(
        pid,
        Some(expected_target_gen),
        page_base,
        expected_exec_gen,
        is_write,
        is_exec,
    )
}

fn handle_elf_demand_page_fault_inner(
    pid: ProcessId,
    expected_target_gen: Option<u64>,
    page_base: usize,
    expected_exec_gen: u64,
    is_write: bool,
    is_exec: bool,
) -> Result<bool, ElfDemandFaultError> {
    let page_base = page_base & !0xfff;
    let virt = VirtAddr::new(page_base as u64);
    let process = get_process(pid).ok_or(ElfDemandFaultError::Fatal)?;

    // Step 1: Validate segment metadata and fast-check if already mapped.
    #[derive(Clone, Copy)]
    enum DemandSource {
        Elf,
        SharedFile { vma_base: usize, mapped_eof: u64 },
        PrivateFile { vma_base: usize, mapped_eof: u64 },
    }
    let (demand_source, backing, seg_vaddr, file_offset, filesz, prot_write, prot_exec, cgroup_id) = {
        let proc = process.lock();
        if proc.state == crate::process::ProcessState::Terminated
            || proc.memory_space == 0
            || expected_target_gen.is_some_and(|g| proc.generation != g)
        {
            return Err(ElfDemandFaultError::Fatal);
        }
        let root_phys = proc.memory_space as u64;
        let user_root_phys = proc.user_memory_space as u64;
        let mm = proc.mm.lock();
        if mm.mm_exec_gen != expected_exec_gen || mm.fork_in_progress {
            return Err(ElfDemandFaultError::Retry);
        }
        let file_region = mm.file_regions.range(..=page_base).next_back();
        let (demand_source, backing, seg_vaddr, file_offset, filesz, prot_write, prot_exec) =
            if let Some(seg) = mm.elf_demand_segments.as_deref().and_then(|segs| {
                segs.iter()
                    .find(|s| page_base >= s.page_base && page_base < s.page_end)
            }) {
                if (is_write && !seg.prot_write) || (is_exec && !seg.prot_exec) {
                    return Err(ElfDemandFaultError::Fatal);
                }
                (
                    DemandSource::Elf,
                    Arc::clone(&seg.backing),
                    seg.seg_vaddr,
                    seg.file_offset,
                    seg.filesz,
                    seg.prot_write,
                    seg.prot_exec,
                )
            } else if let Some((&vma_base, fr)) = file_region {
                let vma_end = vma_base.saturating_add(fr.len);
                let demand_eligible = page_base < vma_end
                    && fr.backing.mmio_phys_range().is_none()
                    && fr.can_fault_file(is_write);
                if !demand_eligible {
                    return Err(ElfDemandFaultError::Fatal);
                }
                let entry = mm
                    .mmap_regions
                    .range(..=page_base)
                    .next_back()
                    .and_then(|(&mb, &e)| (page_base < mb.saturating_add(e.len())).then_some(e))
                    .ok_or(ElfDemandFaultError::Fatal)?;
                if entry.has_transient() {
                    return Err(ElfDemandFaultError::Retry);
                }
                // Check VMA permissions before EOF so write/exec violations past
                // EOF deliver SIGSEGV (`Fatal`) rather than SIGBUS (`Bus`).
                if entry.is_prot_none()
                    || (is_write && !entry.prot_write())
                    || (is_exec && !entry.prot_exec())
                    || (!entry.prot_read() && !entry.prot_write() && !entry.prot_exec())
                {
                    return Err(ElfDemandFaultError::Fatal);
                }
                if let Some(pages) = fr.shared_pages.as_ref().filter(|s| s.fault_on_access) {
                    let pages = Arc::clone(pages);
                    let index = fr.file_offset / 4096 + ((page_base - vma_base) / 4096) as u64;
                    let cgroup = proc.cgroup_id;
                    drop(mm);
                    drop(proc);
                    return fault_shared_file_page(
                        &process,
                        &pages,
                        page_base,
                        index,
                        expected_exec_gen,
                        cgroup,
                        SharedCacheAccess::Fault {
                            write: is_write,
                            exec: is_exec,
                        },
                    );
                }
                let source = if fr.shared {
                    DemandSource::SharedFile {
                        vma_base,
                        mapped_eof: fr.mapped_eof,
                    }
                } else {
                    DemandSource::PrivateFile {
                        vma_base,
                        mapped_eof: fr.mapped_eof,
                    }
                };
                (
                    source,
                    Arc::clone(&fr.backing),
                    vma_base,
                    fr.file_offset,
                    fr.len,
                    !fr.shared && entry.prot_write(),
                    entry.prot_exec(),
                )
            } else {
                return Err(ElfDemandFaultError::Fatal);
            };
        let already_mapped = unsafe {
            mm::page_table::with_user_root_manager_sync(root_phys, user_root_phys, |mgr| {
                (mgr.translate_with_flags(virt).is_some(), false)
            })
        };
        if already_mapped == Some(true) {
            return Ok(false);
        }
        (
            demand_source,
            backing,
            seg_vaddr,
            file_offset,
            filesz,
            prot_write,
            prot_exec,
            proc.cgroup_id,
        )
    };

    // For file-backed VMAs, resolve live EOF outside Process/MmState locks so
    // files grown after `mmap` fault in cleanly and files truncated past
    // `page_base` raise `SIGBUS` consistently with `is_file_mmap_sigbus_fault`.
    let effective_filesz = match demand_source {
        DemandSource::Elf => filesz,
        DemandSource::SharedFile { .. } | DemandSource::PrivateFile { .. } => {
            let live_eof = backing.file_size().map_err(|_| ElfDemandFaultError::Bus)?;
            let page_file_off = file_offset.saturating_add((page_base - seg_vaddr) as u64);
            if page_file_off >= live_eof {
                return Err(ElfDemandFaultError::Bus);
            }
            usize::try_from(live_eof.saturating_sub(file_offset))
                .unwrap_or(usize::MAX)
                .min(filesz)
        }
    };

    // Step 2: Allocate one zeroed 4 KiB physical frame and populate file bytes
    // strictly outside all Process/MmState/PT locks.
    let mut frame_alloc = FrameAllocator::new();
    let frame = match frame_alloc.allocate_frame() {
        Some(f) => f,
        None => {
            if reclaim_for_page_fault() {
                return Err(ElfDemandFaultError::Retry);
            }
            return Err(ElfDemandFaultError::OutOfMemory);
        }
    };
    let Some(frame_virt) = mm::try_phys_to_virt(frame.start_address(), 4096) else {
        frame_alloc.deallocate_frame(frame);
        return Err(ElfDemandFaultError::Fatal);
    };
    unsafe {
        core::ptr::write_bytes(frame_virt.as_mut_ptr::<u8>(), 0, 4096);
    }

    if let Some((dst_off, file_off, copy_len)) = crate::elf_loader::compute_elf_page_slice(
        seg_vaddr,
        file_offset,
        effective_filesz,
        page_base,
    ) {
        // SAFETY: `compute_elf_page_slice` guarantees `dst_off + copy_len <= 4096`,
        // and `frame` is freshly allocated and exclusively owned by this thread.
        let dst_slice = unsafe {
            core::slice::from_raw_parts_mut(frame_virt.as_mut_ptr::<u8>().add(dst_off), copy_len)
        };
        let mut done = 0usize;
        while done < copy_len {
            let read_off = match file_off.checked_add(done as u64) {
                Some(o) => o,
                None => {
                    frame_alloc.deallocate_frame(frame);
                    return Err(ElfDemandFaultError::Fatal);
                }
            };
            match backing.read_at(read_off, &mut dst_slice[done..]) {
                Ok(0) => {
                    if done > 0 && !matches!(demand_source, DemandSource::Elf) {
                        // Partial tail page after concurrent file shrink: leave tail zeroed.
                        break;
                    }
                    frame_alloc.deallocate_frame(frame);
                    return Err(if matches!(demand_source, DemandSource::Elf) {
                        ElfDemandFaultError::Fatal
                    } else {
                        ElfDemandFaultError::Bus
                    });
                }
                Ok(n) if n <= copy_len - done => {
                    done += n;
                }
                Err(crate::syscall::SyscallError::EINTR) => {
                    frame_alloc.deallocate_frame(frame);
                    return Err(ElfDemandFaultError::Interrupted);
                }
                Err(crate::syscall::SyscallError::ENOMEM) => {
                    frame_alloc.deallocate_frame(frame);
                    return Err(ElfDemandFaultError::OutOfMemory);
                }
                Err(crate::syscall::SyscallError::EAGAIN) => {
                    frame_alloc.deallocate_frame(frame);
                    return Err(if crate::cgroup::has_deferred_nonblocking_io_throttle() {
                        ElfDemandFaultError::DeferredIoThrottle
                    } else {
                        ElfDemandFaultError::Retry
                    });
                }
                _ => {
                    frame_alloc.deallocate_frame(frame);
                    return Err(if matches!(demand_source, DemandSource::Elf) {
                        ElfDemandFaultError::Fatal
                    } else {
                        ElfDemandFaultError::Bus
                    });
                }
            }
        }
    }
    core::sync::atomic::compiler_fence(Ordering::Release);

    // Private file VMAs (`DemandSource::PrivateFile`) already charged their full
    // VMA length upfront into `mm.vm_charged_bytes` during `sys_mmap` / `mprotect`
    // Path A (matching `LAZY_ANON`), so they must not double-charge per faulted page.
    let needs_per_page_charge = !matches!(demand_source, DemandSource::PrivateFile { .. });
    let frame_phys = frame.start_address().as_u64() as usize;
    let tracked_shared = matches!(demand_source, DemandSource::SharedFile { .. });

    // Step 3: Re-lock Process -> MmState -> AS_PT_LOCK and install the leaf PTE.
    // Charge admission and shared-frame tracking run inside Step 3 *after*
    // confirming the page is still absent so concurrent first faults on the
    // same page at the exact cgroup limit serialize into `AlreadyMapped`
    // instead of returning a spurious `Fatal`.
    enum InstallOutcome {
        Mapped(bool),
        AlreadyMapped,
        Retry,
        NeedsReclaim,
        OutOfMemory,
        Fatal,
    }
    let outcome = {
        let mut charged_data = false;
        let mut tracked_shared_ref = false;
        let proc = process.lock();
        if proc.state == crate::process::ProcessState::Terminated
            || proc.memory_space == 0
            || expected_target_gen.is_some_and(|g| proc.generation != g)
        {
            InstallOutcome::Fatal
        } else if proc.cgroup_id != cgroup_id {
            InstallOutcome::Retry
        } else {
            let root_phys = proc.memory_space as u64;
            let user_root_phys = proc.user_memory_space as u64;
            let active_cr3 = Cr3::read().0.start_address().as_u64() as usize;
            let is_current_as = active_cr3 == proc.memory_space
                || (proc.user_memory_space != 0 && active_cr3 == proc.user_memory_space);
            let mut mm = proc.mm.lock();
            // Re-validate the exact demand-page VMA / ELF segment under `mm` lock
            // to prevent SMP TOCTOU ghost-PTE installation across concurrent
            // `munmap` / `mprotect` / `MAP_FIXED` / `mremap` mutations.
            let still_valid = if mm.mm_exec_gen != expected_exec_gen || mm.fork_in_progress {
                false
            } else {
                match demand_source {
                    DemandSource::Elf => mm.elf_demand_segments.as_deref().is_some_and(|segs| {
                        segs.iter().any(|s| {
                            page_base >= s.page_base
                                && page_base < s.page_end
                                && Arc::ptr_eq(&s.backing, &backing)
                                && s.seg_vaddr == seg_vaddr
                                && s.file_offset == file_offset
                                && s.filesz == filesz
                                && s.prot_write == prot_write
                                && s.prot_exec == prot_exec
                        })
                    }),
                    DemandSource::SharedFile {
                        vma_base,
                        mapped_eof,
                    } => {
                        let fr_ok = mm.file_regions.get(&vma_base).is_some_and(|fr| {
                            page_base < vma_base.saturating_add(fr.len)
                                && fr.shared
                                && fr.shared_pages.is_none()
                                && fr.backing.mmio_phys_range().is_none()
                                && Arc::ptr_eq(&fr.backing, &backing)
                                && fr.file_offset == file_offset
                                && fr.mapped_eof == mapped_eof
                        });
                        let vma_ok = mm.mmap_regions.range(..=page_base).next_back().is_some_and(
                            |(&mb, &e)| {
                                page_base < mb.saturating_add(e.len())
                                    && !e.is_prot_none()
                                    && !e.has_transient()
                                    && e.prot_exec() == prot_exec
                            },
                        );
                        fr_ok && vma_ok
                    }
                    DemandSource::PrivateFile {
                        vma_base,
                        mapped_eof,
                    } => {
                        let fr_ok = mm.file_regions.get(&vma_base).is_some_and(|fr| {
                            page_base < vma_base.saturating_add(fr.len)
                                && !fr.shared
                                && fr.is_demand_paged()
                                && fr.backing.mmio_phys_range().is_none()
                                && Arc::ptr_eq(&fr.backing, &backing)
                                && fr.file_offset == file_offset
                                && fr.mapped_eof == mapped_eof
                        });
                        let vma_ok = mm.mmap_regions.range(..=page_base).next_back().is_some_and(
                            |(&mb, &e)| {
                                page_base < mb.saturating_add(e.len())
                                    && !e.is_prot_none()
                                    && !e.has_transient()
                                    && e.prot_write() == prot_write
                                    && e.prot_exec() == prot_exec
                            },
                        );
                        fr_ok && vma_ok
                    }
                }
            };
            let res = if !still_valid {
                InstallOutcome::Retry
            } else {
                let already_mapped = unsafe {
                    mm::page_table::with_user_root_manager_sync(root_phys, user_root_phys, |mgr| {
                        (mgr.translate_with_flags(virt).is_some(), false)
                    })
                };
                if already_mapped == Some(true) {
                    InstallOutcome::AlreadyMapped
                } else if already_mapped.is_none() {
                    InstallOutcome::Retry
                } else if let Err(err) = if needs_per_page_charge {
                    charge_demand_fault_page_locked(&proc, &mm, cgroup_id, expected_exec_gen, 4096)
                } else {
                    Ok(())
                } {
                    match err {
                        ElfDemandFaultError::Retry => InstallOutcome::Retry,
                        ElfDemandFaultError::OutOfMemory => InstallOutcome::OutOfMemory,
                        _ => InstallOutcome::Fatal,
                    }
                } else {
                    charged_data = needs_per_page_charge;
                    // Demand-paged read-only `MAP_SHARED` file frames are classified as shared
                    // leaves during `fork()` (`stage_shared_slot` requires `PAGE_REF_COUNT >= 1`).
                    // Admit the initial refcount `0 -> 1` before publishing the PTE so concurrent
                    // `fork()` increments it cleanly (`1 -> 2`) and teardown frees the frame only
                    // when the final process unmaps it.
                    if tracked_shared && PAGE_REF_COUNT.track_shared_frame(frame_phys).is_err() {
                        InstallOutcome::OutOfMemory
                    } else {
                        tracked_shared_ref = tracked_shared;
                        // Clear UNFAULTED before installing any demand-file PTE while
                        // `mm` is held so munmap/mprotect/IMA always observe resident pages.
                        if matches!(
                            demand_source,
                            DemandSource::PrivateFile { .. } | DemandSource::SharedFile { .. }
                        ) {
                            let mut cleared_unfaulted = false;
                            if let Some((&mb, slot)) =
                                mm.mmap_regions.range_mut(..=page_base).next_back()
                            {
                                if page_base < mb.saturating_add(slot.len()) && slot.is_unfaulted()
                                {
                                    slot.clear_unfaulted();
                                    cleared_unfaulted = true;
                                }
                            }
                            if cleared_unfaulted {
                                mm.mark_vma_dirty();
                            }
                        }
                        let mut flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
                        if prot_write {
                            flags |= PageTableFlags::WRITABLE;
                        }
                        if !prot_exec {
                            flags |= PageTableFlags::NO_EXECUTE;
                        }
                        let page = Page::<Size4KiB>::containing_address(virt);
                        let mut pt_rec = ElfDemandPtRecorder::new();
                        enum MapStep {
                            Ok,
                            AlreadyMapped,
                            OutOfMemory,
                            Failed,
                        }
                        let rmap_flags = match demand_source {
                            DemandSource::SharedFile { .. } => {
                                mm::RMAP_FLAG_FILE | mm::RMAP_FLAG_SHARED
                            }
                            // Demand-loaded ELF and private file frames are private buddy copies
                            // (matching eager `populate_file_private_pages`), not shared file pages.
                            DemandSource::Elf | DemandSource::PrivateFile { .. } => {
                                mm::RMAP_FLAG_ANON
                            }
                        };
                        let map_res = unsafe {
                            mm::page_table::with_user_root_manager_sync(
                                root_phys,
                                user_root_phys,
                                |mgr| -> (MapStep, bool) {
                                    if mgr.translate_with_flags(virt).is_some() {
                                        return (MapStep::AlreadyMapped, false);
                                    }
                                    match mgr.map_page_with_rmap_flags(
                                        page,
                                        frame,
                                        flags,
                                        rmap_flags,
                                        &mut pt_rec,
                                    ) {
                                        Ok(()) => (MapStep::Ok, true),
                                        Err(mm::page_table::MapError::FrameAllocationFailed) => {
                                            (MapStep::OutOfMemory, false)
                                        }
                                        Err(_) => (MapStep::Failed, false),
                                    }
                                },
                            )
                        };
                        if pt_rec.count > 0 {
                            let pt_bytes = (pt_rec.count as u64).saturating_mul(4096);
                            crate::cgroup::charge_memory_forced(cgroup_id, pt_bytes);
                            mm.record_shared_fault_pt_charge(&pt_rec.used, pt_bytes);
                        }
                        match map_res {
                            Some(MapStep::Ok) => {
                                if needs_per_page_charge {
                                    mm.commit_elf_demand_page_charge(matches!(
                                        demand_source,
                                        DemandSource::Elf
                                    ));
                                } else if matches!(demand_source, DemandSource::PrivateFile { .. })
                                {
                                    mm.private_file_resident_pages =
                                        mm.private_file_resident_pages.saturating_add(1);
                                }
                                InstallOutcome::Mapped(is_current_as)
                            }
                            Some(MapStep::AlreadyMapped) => InstallOutcome::AlreadyMapped,
                            Some(MapStep::OutOfMemory) => InstallOutcome::NeedsReclaim,
                            Some(MapStep::Failed) => InstallOutcome::Fatal,
                            None => InstallOutcome::Retry,
                        }
                    }
                }
            };
            // Roll back any provisional refcount / cgroup data charge BEFORE
            // releasing `mm` so a racing fault cannot observe an absent PTE
            // while this failed attempt's charge is still outstanding.
            if !matches!(res, InstallOutcome::Mapped(_)) {
                if tracked_shared_ref {
                    let _ = PAGE_REF_COUNT.release(frame_phys);
                }
                if charged_data {
                    crate::cgroup::uncharge_memory(cgroup_id, 4096);
                }
            }
            res
        }
    };

    match outcome {
        InstallOutcome::Mapped(is_current_as) => {
            if is_current_as {
                mm::tlb_shootdown::flush_page_local(virt);
            }
            Ok(true)
        }
        InstallOutcome::AlreadyMapped => {
            frame_alloc.deallocate_frame(frame);
            Ok(false)
        }
        InstallOutcome::Retry => {
            frame_alloc.deallocate_frame(frame);
            Err(ElfDemandFaultError::Retry)
        }
        InstallOutcome::NeedsReclaim => {
            frame_alloc.deallocate_frame(frame);
            if reclaim_for_page_fault() {
                Err(ElfDemandFaultError::Retry)
            } else {
                Err(ElfDemandFaultError::OutOfMemory)
            }
        }
        InstallOutcome::OutOfMemory => {
            frame_alloc.deallocate_frame(frame);
            Err(ElfDemandFaultError::OutOfMemory)
        }
        InstallOutcome::Fatal => {
            frame_alloc.deallocate_frame(frame);
            Err(ElfDemandFaultError::Fatal)
        }
    }
}

/// Fault in unfaulted demand-paged ELF pages covering `[base, base + len)` for
/// `pid` (called from Ring-0 `usercopy` retry slow paths strictly outside
/// `UserCopyScope` with `IF=1`). Returns the number of pages newly faulted in
/// (up to 64 per call).
pub fn try_fault_in_elf_demand_range_for_pid(
    pid: ProcessId,
    base: usize,
    len: usize,
    is_write: bool,
) -> usize {
    try_fault_in_elf_demand_range_inner(pid, None, None, base, len, is_write, 1)
}

/// Generation- and `mm_exec_gen`-pinned variant of
/// [`try_fault_in_elf_demand_range_for_pid`] for `/proc/[pid]/mem` (`CVE-2012-0056`),
/// looping across arbitrary ranges in 64-page batches so transfers > 256 KiB do not
/// prematurely truncate.
pub fn try_fault_in_elf_demand_range_checked(
    pid: ProcessId,
    expected_target_gen: u64,
    expected_mm_exec_gen: u64,
    base: usize,
    len: usize,
    is_write: bool,
) -> usize {
    try_fault_in_elf_demand_range_inner(
        pid,
        Some(expected_target_gen),
        Some(expected_mm_exec_gen),
        base,
        len,
        is_write,
        usize::MAX,
    )
}

fn try_fault_in_elf_demand_range_inner(
    pid: ProcessId,
    expected_target_gen: Option<u64>,
    expected_mm_exec_gen: Option<u64>,
    base: usize,
    len: usize,
    is_write: bool,
    max_batches: usize,
) -> usize {
    if pid == 0 || len == 0 {
        return 0;
    }
    let Some(end) = base.checked_add(len) else {
        return 0;
    };
    if end > crate::usercopy::USER_SPACE_TOP {
        return 0;
    }
    let Some(process) = get_process(pid) else {
        return 0;
    };
    let page_start = base & !0xfff;
    let page_end = (end + 0xfff) & !0xfff;
    let mut total_faulted = 0usize;
    let mut scan_va = page_start;
    let mut batches_run = 0usize;

    'outer: while scan_va < page_end && batches_run < max_batches {
        batches_run += 1;
        let mut batch = [0usize; 64];
        let mut batch_len = 0usize;
        let exec_gen: u64;
        let next_scan_va: usize;
        {
            let proc = process.lock();
            if proc.state == crate::process::ProcessState::Terminated || proc.memory_space == 0 {
                return total_faulted;
            }
            if let Some(exp_gen) = expected_target_gen {
                if proc.generation != exp_gen {
                    return total_faulted;
                }
            }
            let root_phys = proc.memory_space as u64;
            let user_root_phys = proc.user_memory_space as u64;
            let mm = proc.mm.lock();
            if let Some(exp_exec_gen) = expected_mm_exec_gen {
                if mm.mm_exec_gen != exp_exec_gen {
                    return total_faulted;
                }
            }
            let segs = mm.elf_demand_segments.as_deref();
            if segs.is_none() && mm.file_regions.is_empty() {
                return total_faulted;
            }
            exec_gen = mm.mm_exec_gen;
            let single_page_retry = page_end.saturating_sub(page_start) == 4096;
            let mut single_already_mapped = false;
            let mut va = scan_va;
            unsafe {
                mm::page_table::with_user_root_manager_sync(root_phys, user_root_phys, |mgr| {
                    while va < page_end && batch_len < batch.len() {
                        let elf_eligible = segs.is_some_and(|s| {
                            s.iter()
                                .find(|seg| va >= seg.page_base && va < seg.page_end)
                                .is_some_and(|seg| !is_write || seg.prot_write)
                        });
                        let file_eligible =
                            !elf_eligible
                                && mm.file_regions.range(..=va).next_back().is_some_and(
                                    |(&vb, fr)| {
                                        va < vb.saturating_add(fr.len)
                                            && fr.backing.mmio_phys_range().is_none()
                                            && fr.can_fault_file(is_write)
                                    },
                                )
                                && mm.mmap_regions.range(..=va).next_back().is_some_and(
                                    |(&mb, &e)| {
                                        va < mb.saturating_add(e.len())
                                            && !e.is_prot_none()
                                            && !e.has_transient()
                                            && (!is_write || e.prot_write())
                                    },
                                );
                        if elf_eligible || file_eligible {
                            match mgr.translate_with_flags(VirtAddr::new(va as u64)) {
                                None => {
                                    batch[batch_len] = va;
                                    batch_len += 1;
                                }
                                Some((_, flags))
                                    if single_page_retry
                                        && (!is_write
                                            || flags.contains(PageTableFlags::WRITABLE)) =>
                                {
                                    // A sibling thread materialized this exact fault page
                                    // between `UserCopyScope` and our scan; signal progress
                                    // so usercopy retries instead of returning spurious EFAULT.
                                    single_already_mapped = true;
                                }
                                _ => {}
                            }
                        }
                        va += 4096;
                    }
                    ((), false)
                });
            }
            if batch_len == 0 && single_already_mapped {
                return total_faulted.saturating_add(1);
            }
            next_scan_va = va;
        }
        if batch_len == 0 {
            break;
        }
        for &va in &batch[..batch_len] {
            let mut retries = 0usize;
            loop {
                match handle_elf_demand_page_fault(pid, va, exec_gen, is_write, false) {
                    Ok(true) | Ok(false) => {
                        total_faulted += 1;
                        break;
                    }
                    Err(ElfDemandFaultError::DeferredIoThrottle) => {
                        crate::cgroup::note_nonblocking_io_throttle_user_range(va, 4096, is_write);
                        break 'outer;
                    }
                    Err(ElfDemandFaultError::Retry) if retries < 512 => {
                        retries += 1;
                        crate::scheduler_hook::force_reschedule();
                    }
                    Err(_) => break,
                }
            }
        }
        scan_va = next_scan_va;
    }
    total_faulted
}

/// Materialize all unfaulted demand-paged ELF pages intersecting
/// `[start, start + len)` before in-place `mprotect(PT_GNU_RELRO)` updates
/// their PTE flags.
pub fn materialize_elf_demand_range(
    pid: ProcessId,
    start: usize,
    len: usize,
) -> Result<(), crate::syscall::SyscallError> {
    if !crate::elf_loader::has_active_demand_elf() || len == 0 {
        return Ok(());
    }
    let end = start
        .checked_add(len)
        .ok_or(crate::syscall::SyscallError::ENOMEM)?;
    let process = get_process(pid).ok_or(crate::syscall::SyscallError::ESRCH)?;

    let mut cur = start & !0xfff;
    while cur < end {
        let mut batch = [0usize; 32];
        let mut batch_len = 0usize;
        let scan_end = end.min(cur.saturating_add(32 * 4096));
        let exec_gen: u64;
        {
            let proc = process.lock();
            if proc.state == crate::process::ProcessState::Terminated || proc.memory_space == 0 {
                return Err(crate::syscall::SyscallError::ESRCH);
            }
            let mm = proc.mm.lock();
            let Some(segs) = mm.elf_demand_segments.as_deref() else {
                return Ok(());
            };
            exec_gen = mm.mm_exec_gen;
            let mut va = cur;
            while va < scan_end && batch_len < batch.len() {
                if segs.iter().any(|s| va >= s.page_base && va < s.page_end) {
                    batch[batch_len] = va;
                    batch_len += 1;
                }
                va += 4096;
            }
        }
        for &va in &batch[..batch_len] {
            let mut retries = 0usize;
            loop {
                match handle_elf_demand_page_fault(pid, va, exec_gen, false, false) {
                    Ok(_) => break,
                    Err(ElfDemandFaultError::Retry) if retries < 256 => {
                        retries += 1;
                        crate::scheduler_hook::force_reschedule();
                    }
                    Err(ElfDemandFaultError::Retry | ElfDemandFaultError::DeferredIoThrottle) => {
                        return Err(crate::syscall::SyscallError::EAGAIN);
                    }
                    Err(ElfDemandFaultError::Interrupted) => {
                        return Err(crate::syscall::SyscallError::EINTR);
                    }
                    Err(ElfDemandFaultError::Bus) => {
                        return Err(crate::syscall::SyscallError::EFAULT);
                    }
                    Err(ElfDemandFaultError::OutOfMemory | ElfDemandFaultError::Fatal) => {
                        return Err(crate::syscall::SyscallError::ENOMEM);
                    }
                }
            }
        }
        cur = scan_end;
    }
    Ok(())
}

unsafe fn handle_shared_page_fault_locked(
    proc: &crate::process::Process,
    mm_state: &mut crate::process::MmState,
    fault_addr: usize,
) -> SharedFaultResult {
    use crate::cgroup::{FaultChargeError, FaultMemoryCharge};
    use mm::page_table::try_with_current_manager;
    use x86_64::structures::paging::{Page, PageTableFlags};

    let page_base = fault_addr & !0xfff;
    let (region_base, region) = match mm_state
        .shared_regions
        .range(..=page_base)
        .next_back()
        .and_then(|(&base, region)| {
            let end = base.saturating_add(region.page_count.saturating_mul(0x1000));
            if page_base < end {
                Some((base, Arc::clone(region)))
            } else {
                None
            }
        }) {
        Some(found) => found,
        None => return SharedFaultResult::NotShared,
    };

    #[cfg(feature = "syscall_test")]
    if crate::usercopy::is_in_usercopy() && FORCE_SHARED_USERCOPY_BUSY.swap(false, Ordering::AcqRel)
    {
        // Record only the consuming CPU here. The #PF caller checks saved IF
        // and reports via its bounded, lock-free serial writer after release
        // of Process/MmState. Another CPU's ordinary Busy must not steal it.
        FORCED_SHARED_USERCOPY_BUSY_CPU
            .store(cpu_local::current_cpu_id() as u32, Ordering::Release);
        return SharedFaultResult::Busy;
    }

    let index = (page_base - region_base) / 0x1000;
    if index >= region.page_count {
        return SharedFaultResult::NotShared;
    }

    // Serialize first-touch with the complete fork/unmap transaction, not just
    // its PT phase. The side-map outlives PENDING_UNMAP until Phase 3.
    let Some(entry) = mm_state.mmap_regions.get(&region_base).copied() else {
        return SharedFaultResult::NotShared;
    };
    if mm_state.fork_in_progress || entry.has_transient() {
        return SharedFaultResult::Busy;
    }
    let region_prot = region.prot();
    if !entry.is_shared()
        || entry.is_prot_none()
        || entry.len() != region.page_count * SHARED_FAULT_PAGE_SIZE as usize
        || entry.prot_read() != (region_prot & 1 != 0)
        || entry.prot_write() != (region_prot & 2 != 0)
        || entry.prot_exec() != (region_prot & 4 != 0)
    {
        return SharedFaultResult::NotShared;
    }

    if index >= region.page_count {
        return SharedFaultResult::Fatal(CowFaultFailure::MetadataCorrupt);
    }
    let Some(result) = region.with_slot_mut_try(index, |slot| {
        let existing = *slot;
        if existing.is_none() && region.is_secret() {
            // `memfd_secret` pages are eagerly materialized and direct-map
            // unmapped in process context; never allocate inside `#PF`.
            return SharedFaultResult::Fatal(CowFaultFailure::MappingFailed);
        }
        let virt = VirtAddr::new(page_base as u64);
        // A peer may have resolved this same not-present fault while this CPU
        // waited. Check before reservation: memory.max may now be exactly full.
        let resident = try_with_current_manager(VirtAddr::new(0), |manager| {
            manager.translate_with_flags(virt)
        });
        match resident {
            None => return SharedFaultResult::Busy,
            Some(Some((phys, flags))) => {
                let matches = existing.is_some_and(|page| page.phys_addr == phys.as_u64() as usize)
                    && flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
                    && flags.contains(PageTableFlags::WRITABLE) == (region_prot & 2 != 0)
                    && flags.contains(PageTableFlags::NO_EXECUTE) == (region_prot & 4 == 0);
                if matches {
                    mm::tlb_shootdown::flush_page_local(virt);
                    return SharedFaultResult::Handled;
                }
                return SharedFaultResult::Fatal(CowFaultFailure::MetadataCorrupt);
            }
            Some(None) => {}
        }
        // Reserve the bounded DATA + PT upper bound before taking PT_LOCK.
        // `FaultMemoryCharge` updates only the captured atomics in the fault
        // critical section; no registry or blocking lock is reached below.
        let data_bytes = if existing.is_none() {
            SHARED_FAULT_PAGE_SIZE
        } else {
            0
        };
        let Some(initial_charge) =
            data_bytes.checked_add((SHARED_FAULT_PT_PAGES as u64) * SHARED_FAULT_PAGE_SIZE)
        else {
            return SharedFaultResult::Fatal(CowFaultFailure::MetadataCorrupt);
        };
        let mut charge = match FaultMemoryCharge::try_new(proc.cgroup_id, initial_charge) {
            Ok(receipt) => receipt,
            Err(FaultChargeError::Contended) => return SharedFaultResult::Busy,
            Err(FaultChargeError::NotFound) => {
                return SharedFaultResult::Fatal(CowFaultFailure::MetadataCorrupt)
            }
            Err(
                FaultChargeError::LimitExceeded
                | FaultChargeError::Overflow
                | FaultChargeError::Invariant,
            ) => return SharedFaultResult::Fatal(CowFaultFailure::OutOfMemory),
            Err(FaultChargeError::Invalid) => {
                return SharedFaultResult::Fatal(CowFaultFailure::MetadataCorrupt)
            }
        };

        let flags = {
            let mut flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
            if region_prot & 0x2 != 0 {
                flags.insert(PageTableFlags::WRITABLE);
            }
            if region_prot & 0x4 == 0 {
                flags.insert(PageTableFlags::NO_EXECUTE);
            }
            flags
        };

        let mapped = try_with_current_manager(VirtAddr::new(0), |manager| {
            mm::buddy_allocator::try_with_allocator_with_reserves(
                mm::buddy_allocator::AllocClass::User,
                |buddy, reserves| {
                    let spare = mm_state
                        .shared_fault_pt_frames
                        .capacity()
                        .saturating_sub(mm_state.shared_fault_pt_frames.len());
                    let mut allocator = SharedFaultFrameAllocator::new(buddy, spare, reserves);
                    let (frame, owns_new_frame) = if let Some(shared) = existing {
                        let frame =
                            PhysFrame::containing_address(PhysAddr::new(shared.phys_addr as u64));
                        if PAGE_REF_COUNT
                            .acquire_shared_mapping(shared.phys_addr)
                            .is_err()
                        {
                            return SharedFaultResult::Fatal(CowFaultFailure::MetadataCorrupt);
                        }
                        (frame, false)
                    } else {
                        let Some(frame) = allocator.allocate_data_frame() else {
                            return SharedFaultResult::NeedsReclaim;
                        };
                        let direct = mm::phys_to_virt(frame.start_address());
                        core::ptr::write_bytes(direct.as_mut_ptr::<u8>(), 0, 0x1000);
                        let phys_addr = frame.start_address().as_u64() as usize;
                        if PAGE_REF_COUNT.track_shared_frame(phys_addr).is_err() {
                            allocator.deallocate_frame(frame);
                            return SharedFaultResult::Fatal(CowFaultFailure::MetadataCorrupt);
                        }
                        if PAGE_REF_COUNT.acquire_shared_mapping(phys_addr).is_err() {
                            let _ = PAGE_REF_COUNT.release(phys_addr);
                            allocator.deallocate_frame(frame);
                            return SharedFaultResult::Fatal(CowFaultFailure::MetadataCorrupt);
                        }
                        (frame, true)
                    };

                    if manager.translate_addr(virt).is_some() {
                        let _ = PAGE_REF_COUNT.release(frame.start_address().as_u64() as usize);
                        if owns_new_frame {
                            let _ = PAGE_REF_COUNT.release(frame.start_address().as_u64() as usize);
                            allocator.deallocate_frame(frame);
                        }
                        return SharedFaultResult::Fatal(CowFaultFailure::MappingFailed);
                    }
                    if manager
                        .map_page_with_rmap_flags(
                            Page::containing_address(virt),
                            frame,
                            flags,
                            mm::RMAP_FLAG_ANON | mm::RMAP_FLAG_SHARED,
                            &mut allocator,
                        )
                        .is_err()
                    {
                        // `map_page` may have allocated and linked intermediate
                        // tables before failing.  Detach only proven-empty tables;
                        // the returned count is the retained PT charge.
                        let retained_pt_pages = allocator.rollback_pt_tables(manager, virt);
                        let retained_pt_bytes = (retained_pt_pages as u64) * SHARED_FAULT_PAGE_SIZE;
                        let _ = PAGE_REF_COUNT.release(frame.start_address().as_u64() as usize);
                        if owns_new_frame {
                            let _ = PAGE_REF_COUNT.release(frame.start_address().as_u64() as usize);
                            allocator.deallocate_frame(frame);
                        }
                        let refund = charge.charged_bytes().saturating_sub(retained_pt_bytes);
                        if charge.refund(refund).is_err() {
                            // Retain the full reservation on an accounting
                            // invariant failure; this is conservative and leaves
                            // no newly linked table uncharged.
                        }
                        let committed_pt_bytes = charge.charged_bytes();
                        mm_state.record_shared_fault_pt_charge(
                            allocator.tracked_pt_frames(),
                            committed_pt_bytes,
                        );
                        charge.commit();
                        if allocator.exhausted_physical {
                            return SharedFaultResult::NeedsReclaim;
                        }
                        return SharedFaultResult::Fatal(CowFaultFailure::MappingFailed);
                    }

                    let pt_bytes = allocator.pt_bytes();
                    let mapped_data_bytes = if owns_new_frame {
                        SHARED_FAULT_PAGE_SIZE
                    } else {
                        0
                    };
                    let actual_charge = mapped_data_bytes.saturating_add(pt_bytes);
                    let refund = charge.charged_bytes().saturating_sub(actual_charge);
                    if charge.refund(refund).is_err() {
                        // Keep the full pre-charge on an invariant failure.  The
                        // retained accounting is deliberately conservative.
                    }
                    let committed_pt_bytes =
                        charge.charged_bytes().saturating_sub(mapped_data_bytes);
                    mm_state.record_shared_fault_pt_charge(
                        allocator.tracked_pt_frames(),
                        committed_pt_bytes,
                    );
                    if owns_new_frame {
                        *slot = Some(SharedPage {
                            phys_addr: frame.start_address().as_u64() as usize,
                            owner: proc.cgroup_id,
                            secret_aliases: 0,
                            is_alias: false,
                        });
                    }
                    charge.commit();
                    SharedFaultResult::Handled
                },
            )
        });

        match mapped {
            Some(Some(result)) => result,
            Some(None) | None => SharedFaultResult::Busy,
        }
    }) else {
        return SharedFaultResult::Busy;
    };
    result
}

/// Resolve one demand fault in a lazy private-anonymous mapping (`MAP_PRIVATE |
/// MAP_ANONYMOUS` created without `MAP_POPULATE`).
///
/// Mirrors [`handle_shared_page_fault`]'s strict try-only lock discipline so
/// `#PF` never blocks or inverts lock ordering (`PROCESS_TABLE -> PCB ->
/// MmState -> PT_LOCK -> Buddy`). DATA bytes were already hard-charged at
/// `sys_mmap` time; only newly created intermediate PT/PD/PDPT frames are
/// soft-charged via [`crate::cgroup::FaultMemoryCharge::try_new_soft_deferred`]
/// and recorded by frame identity in `mm_state.shared_fault_pt_frames`.
/// Non-blocking, IRQ-safe check whether a user not-present `#PF` at
/// `fault_addr` landed on a wholly-past-EOF page of a file-backed VMA (which
/// POSIX `mmap(2)` classifies as `SIGBUS` rather than `SIGSEGV`).
///
/// Returns `None` strictly on transient lock contention (`PROCESS_TABLE`, PCB,
/// or `MmState`) so the `#PF` handler can retry via `IRETQ` instead of
/// misclassifying a contended `SIGBUS` as `SIGSEGV`.
pub fn is_file_mmap_sigbus_fault(
    pid: ProcessId,
    fault_addr: usize,
    is_write: bool,
    is_exec: bool,
) -> Option<bool> {
    crate::process::try_with_process_ref_irq(pid, |process_arc| {
        let proc = process_arc.try_lock()?;
        if proc.pid != pid {
            return Some(false);
        }
        let mm_state = proc.mm.try_lock()?;
        let page_base = fault_addr & !0xfff;
        let Some((&region_base, &entry)) = mm_state.mmap_regions.range(..=page_base).next_back()
        else {
            return Some(false);
        };
        let region_len = entry.len();
        if region_len == 0 || page_base >= region_base.saturating_add(region_len) {
            return Some(false);
        }
        if !entry.is_file()
            || entry.is_prot_none()
            || entry.has_transient()
            || (is_write && !entry.prot_write())
            || (is_exec && !entry.prot_exec())
            || (!entry.prot_read() && !entry.prot_write() && !entry.prot_exec())
        {
            return Some(false);
        }
        let Some(file_region) = mm_state.file_regions.get(&region_base) else {
            return Some(false);
        };
        let page_in_vma = (page_base - region_base) as u64;
        let page_file_off = file_region.file_offset.saturating_add(page_in_vma);
        let eof = file_region
            .backing
            .try_file_size()
            .unwrap_or(file_region.mapped_eof);
        Some(page_file_off >= eof)
    })?
    .unwrap_or(Some(false))
}

pub unsafe fn handle_private_anon_page_fault(
    pid: ProcessId,
    fault_addr: usize,
    is_write: bool,
    is_exec: bool,
) -> SharedFaultResult {
    #[cfg(target_os = "none")]
    {
        let cpu = cpu_local::try_current_cpu_id_gs_fast().unwrap_or_else(cpu_local::current_cpu_id);
        if let Ok(Some(res)) =
            crate::process::with_current_task_proc_try_locked_on_cpu(cpu, pid, |proc| {
                if proc.pid != pid {
                    return SharedFaultResult::NotShared;
                }
                if !owns_active_user_root(proc) {
                    return SharedFaultResult::NotShared;
                }
                if let Some(res) =
                    handle_private_anon_page_fault_vma_locked(proc, fault_addr, is_write, is_exec)
                {
                    return res;
                }
                let Some(mut mm_state) = proc.mm.try_lock_mut_for_fault() else {
                    return shared_fault_contended(&*proc.mm, SharedFaultLock::MmState);
                };
                handle_private_anon_page_fault_locked(
                    proc,
                    &mut mm_state,
                    fault_addr,
                    is_write,
                    is_exec,
                )
            })
        {
            return res;
        }
    }
    let Some(res) = crate::process::try_with_process_ref_irq(pid, |process_arc| {
        let Some(proc) = process_arc.try_lock() else {
            return shared_fault_contended(&**process_arc, SharedFaultLock::Pcb);
        };
        if proc.pid != pid {
            return SharedFaultResult::NotShared;
        }
        if !owns_active_user_root(&proc) {
            return SharedFaultResult::NotShared;
        }
        if let Some(res) =
            handle_private_anon_page_fault_vma_locked(&proc, fault_addr, is_write, is_exec)
        {
            return res;
        }
        let Some(mut mm_state) = proc.mm.try_lock_mut_for_fault() else {
            return shared_fault_contended(&*proc.mm, SharedFaultLock::MmState);
        };

        handle_private_anon_page_fault_locked(&proc, &mut mm_state, fault_addr, is_write, is_exec)
    }) else {
        return shared_fault_contended(
            &*crate::process::PROCESS_TABLE,
            SharedFaultLock::ProcessTable,
        );
    };
    res.unwrap_or(SharedFaultResult::NotShared)
}

/// Lockless per-VMA demand-fault fast path for already-faulted private-anonymous
/// VMAs (`vma_start_read` without acquiring `MmLock::inner`).
///
/// Allows multiple `CLONE_VM` threads to resolve 4 KiB lazy-anon page faults
/// concurrently across the same VMA or different VMAs with zero shared `MmState`
/// mutex contention. Falls back (`None`) whenever a new page-table level must be
/// linked and charged, a Swap PTE is encountered, or the VMA carries huge-page,
/// `userfaultfd`, `mbind` (multi-node), `UNFAULTED`, or transient flags.
unsafe fn handle_private_anon_page_fault_vma_locked(
    proc: &crate::process::Process,
    fault_addr: usize,
    is_write: bool,
    is_exec: bool,
) -> Option<SharedFaultResult> {
    use crate::vma_lock::{record_vma_lock_abort, record_vma_lock_success, VmaReadTry};
    use mm::buddy_allocator::{try_alloc_zeroed_order0_nonblocking, AllocError};
    use mm::page_table::{try_with_current_manager_opt_sync, SingleMapExistingError};
    use x86_64::structures::paging::{Page, PageTableFlags};

    let page_base = fault_addr & !0xfff;
    let vma_guard = match proc.mm.try_lock_vma_read(page_base) {
        VmaReadTry::Locked(g) => g,
        VmaReadTry::Contended => return Some(SharedFaultResult::Busy),
        VmaReadTry::Fallback => return None,
    };
    let snap = vma_guard.snapshot();
    let entry = snap.entry;
    if entry.is_shared()
        || entry.is_prot_none()
        || !entry.is_lazy_anon()
        || entry.has_transient()
        || entry.is_unfaulted()
        || snap.has_huge_policy()
        || snap.has_uffd()
        || (mm::numa::online_nodes_mask() != 1
            && (snap.has_mbind() || proc.numa_mempolicy == mm::numa::MPOL_INTERLEAVE))
    {
        drop(vma_guard);
        record_vma_lock_abort();
        return None;
    }

    if (is_write && !entry.prot_write())
        || (is_exec && !entry.prot_exec())
        || (!entry.prot_read() && !entry.prot_write() && !entry.prot_exec())
    {
        return Some(SharedFaultResult::NotShared);
    }

    // Allocate one pre-zeroed order-0 frame strictly outside both `PT_LOCK`
    // and `MmLock`.
    let data_frame = if mm::numa::online_nodes_mask() == 1 {
        match try_alloc_zeroed_order0_nonblocking() {
            Ok(frame) => frame,
            Err(AllocError::Busy) => return Some(SharedFaultResult::Busy),
            Err(AllocError::Exhausted) => {
                if crate::swap::has_active_swap() {
                    drop(vma_guard);
                    record_vma_lock_abort();
                    return None;
                }
                return Some(SharedFaultResult::NeedsReclaim);
            }
            Err(_) => return Some(SharedFaultResult::Fatal(CowFaultFailure::MetadataCorrupt)),
        }
    } else {
        let local_node = mm::numa::current_cpu_numa_node();
        match mm::buddy_allocator::try_alloc_zeroed_order0_numa_nonblocking(
            proc.numa_mempolicy,
            proc.numa_nodemask,
            local_node,
            proc.numa_home_node,
            0,
        ) {
            Ok(frame) => frame,
            Err(AllocError::Busy) => return Some(SharedFaultResult::Busy),
            Err(AllocError::Exhausted) => {
                if crate::swap::has_active_swap() {
                    drop(vma_guard);
                    record_vma_lock_abort();
                    return None;
                }
                return Some(SharedFaultResult::NeedsReclaim);
            }
            Err(_) => return Some(SharedFaultResult::Fatal(CowFaultFailure::MetadataCorrupt)),
        }
    };

    let virt = VirtAddr::new(page_base as u64);
    let page = Page::containing_address(virt);
    let mut flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
    if entry.prot_write() {
        flags.insert(PageTableFlags::WRITABLE);
    }
    if !entry.prot_exec() {
        flags.insert(PageTableFlags::NO_EXECUTE);
    }

    enum VmaFastMap {
        Mapped,
        NeedTables,
        AlreadyMappedHandled,
        AlreadyMappedNotShared,
        SwapPteFallback,
        SwapWpBusy,
        MappingFailed,
    }

    let mapped = try_with_current_manager_opt_sync(VirtAddr::new(0), |manager| {
        match manager.map_single_user_page_existing_pt_no_flush(page, data_frame, flags) {
            Ok(pml4_mod) => (VmaFastMap::Mapped, pml4_mod),
            Err(SingleMapExistingError::NeedTables(_)) => (VmaFastMap::NeedTables, false),
            Err(SingleMapExistingError::PageAlreadyMapped) => {
                if let Some(raw) = manager.read_raw_user_pte(virt) {
                    if mm::page_table::is_swap_pte(raw) {
                        return (VmaFastMap::SwapPteFallback, false);
                    }
                }
                if let Some(leaf) = manager.inspect_user_leaf(virt) {
                    let existing_flags = match leaf {
                        mm::page_table::UserLeafEntry::Leaf4K { flags, .. }
                        | mm::page_table::UserLeafEntry::Huge2M { flags, .. } => flags,
                    };
                    if existing_flags.contains(mm::page_table::PTE_SWAP_WP) {
                        return (VmaFastMap::SwapWpBusy, false);
                    }
                    let present_user = existing_flags
                        .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE);
                    let write_ok = !is_write
                        || existing_flags.contains(PageTableFlags::WRITABLE)
                        || existing_flags.contains(cow_flag());
                    let exec_ok = !is_exec || !existing_flags.contains(PageTableFlags::NO_EXECUTE);
                    if present_user && write_ok && exec_ok {
                        mm::tlb_shootdown::flush_page_local(virt);
                        return (VmaFastMap::AlreadyMappedHandled, false);
                    }
                }
                (VmaFastMap::AlreadyMappedNotShared, false)
            }
            Err(SingleMapExistingError::Invalid) => (VmaFastMap::MappingFailed, false),
        }
    });

    match mapped {
        Some(VmaFastMap::Mapped) => {
            proc.mm
                .record_vma_locked_resident_bytes(SHARED_FAULT_PAGE_SIZE);
            record_vma_lock_success();
            Some(SharedFaultResult::Handled)
        }
        Some(VmaFastMap::AlreadyMappedHandled) => {
            return_unused_zeroed_4k_in_pf(data_frame);
            record_vma_lock_success();
            Some(SharedFaultResult::Handled)
        }
        Some(VmaFastMap::AlreadyMappedNotShared) => {
            return_unused_zeroed_4k_in_pf(data_frame);
            Some(SharedFaultResult::NotShared)
        }
        Some(VmaFastMap::SwapWpBusy) => {
            return_unused_zeroed_4k_in_pf(data_frame);
            Some(SharedFaultResult::Busy)
        }
        Some(VmaFastMap::SwapPteFallback) | Some(VmaFastMap::NeedTables) => {
            return_unused_zeroed_4k_in_pf(data_frame);
            drop(vma_guard);
            record_vma_lock_abort();
            None
        }
        Some(VmaFastMap::MappingFailed) => {
            return_unused_zeroed_4k_in_pf(data_frame);
            Some(SharedFaultResult::Fatal(CowFaultFailure::MappingFailed))
        }
        None => {
            return_unused_zeroed_4k_in_pf(data_frame);
            Some(SharedFaultResult::Busy)
        }
    }
}

unsafe fn handle_private_anon_page_fault_locked(
    proc: &crate::process::Process,
    mm_state: &mut crate::process::MmLockGuard<'_>,
    fault_addr: usize,
    is_write: bool,
    is_exec: bool,
) -> SharedFaultResult {
    use crate::cgroup::{FaultChargeError, FaultMemoryCharge};
    use mm::buddy_allocator::{
        try_alloc_zeroed_order0_nonblocking, try_return_unused_zeroed_pcp_frame, AllocError,
    };
    use mm::page_table::{try_with_current_manager_opt_sync, MapError, SingleMapExistingError};
    use x86_64::structures::paging::{Page, PageTableFlags};

    let page_base = fault_addr & !0xfff;
    let Some((region_base, entry)) = mm_state
        .mmap_regions
        .range(..=page_base)
        .next_back()
        .map(|(&base, &entry)| (base, entry))
    else {
        return SharedFaultResult::NotShared;
    };
    let region_len = entry.len();
    if region_len == 0 || page_base >= region_base.saturating_add(region_len) {
        return SharedFaultResult::NotShared;
    }
    if entry.is_shared() || entry.is_prot_none() || !entry.is_lazy_anon() {
        return SharedFaultResult::NotShared;
    }
    // Serialize first-touch with concurrent fork / munmap / mprotect / mremap.
    if mm_state.fork_in_progress || entry.has_transient() {
        return SharedFaultResult::Busy;
    }
    // Enforce VMA permissions before materializing any page.
    if (is_write && !entry.prot_write())
        || (is_exec && !entry.prot_exec())
        || (!entry.prot_read() && !entry.prot_write() && !entry.prot_exec())
    {
        return SharedFaultResult::NotShared;
    }

    let virt = VirtAddr::new(page_base as u64);
    let page = Page::containing_address(virt);
    let mut flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
    if entry.prot_write() {
        flags.insert(PageTableFlags::WRITABLE);
    }
    if !entry.prot_exec() {
        flags.insert(PageTableFlags::NO_EXECUTE);
    }

    // 2 MiB huge-page demand-fault promotion (`MAP_HUGETLB` re-faults and
    // `MADV_HUGEPAGE` transparent huge pages). Only fires when the enclosing
    // lazy-anon VMA covers the entire 2 MiB aligned span and carries a huge
    // policy; THP transparently falls back to 4 KiB on exhaustion or when a
    // 4 KiB PT already occupies the PDE.
    let va_2m = page_base & !(mm::HUGE_PAGE_2M_SIZE - 1);
    let end_2m = va_2m.saturating_add(mm::HUGE_PAGE_2M_SIZE);
    let huge_policy = mm_state.huge_policy_for_2m_span(va_2m);
    let thp_eligible = mm_state.swap_out_inhibit == 0
        && !mm_state.range_has_uffd(va_2m, end_2m)
        && !mm_state.range_has_restrictive_numa_policy(
            va_2m,
            end_2m,
            proc.numa_mempolicy,
            proc.numa_nodemask,
        )
        && match mm::thp::thp_enabled_mode() {
            mm::thp::ThpEnabledMode::Always => !mm_state.range_has_nohuge_or_hugetlb(va_2m, end_2m),
            mm::thp::ThpEnabledMode::Madvise => huge_policy == crate::process::HUGE_POLICY_THP,
            mm::thp::ThpEnabledMode::Never => false,
        };
    if (huge_policy == crate::process::HUGE_POLICY_HUGETLB || thp_eligible)
        && region_base <= va_2m
        && region_base.saturating_add(region_len) >= end_2m
    {
        // Pre-check current page-table state under non-blocking PT_LOCK BEFORE
        // allocating a 2 MiB physical span so PT contention or an existing
        // sibling mapping / 4 KiB PT never allocates and frees 512 frames.
        let precheck = try_with_current_manager_opt_sync(VirtAddr::new(0), |manager| {
            let leaf = manager.inspect_user_leaf(virt);
            let pde_has_pt =
                leaf.is_none() && manager.user_pde_has_table(VirtAddr::new(va_2m as u64));
            ((leaf, pde_has_pt), false)
        });
        let Some((existing_leaf, pde_has_pt)) = precheck else {
            return SharedFaultResult::Busy;
        };
        if let Some(leaf) = existing_leaf {
            let leaf_flags = match leaf {
                mm::page_table::UserLeafEntry::Leaf4K { flags, .. }
                | mm::page_table::UserLeafEntry::Huge2M { flags, .. } => flags,
            };
            let write_ok = !is_write || leaf_flags.contains(PageTableFlags::WRITABLE);
            let exec_ok = !is_exec || !leaf_flags.contains(PageTableFlags::NO_EXECUTE);
            if write_ok && exec_ok {
                mm::tlb_shootdown::flush_page_local(virt);
                return SharedFaultResult::Handled;
            }
            return SharedFaultResult::NotShared;
        }
        // If the PDE already holds a 4 KiB page table (e.g., partial 4 KiB
        // residency before THP was enabled), skip 2 MiB allocation and go
        // straight to the 4 KiB demand-fault path below.
        if !pde_has_pt {
            // Acquire deferred cgroup PT charge BEFORE allocating huge/table frames
            // so contended cgroup locks retry cleanly and INVARIANT I' always holds.
            let maybe_charge = match FaultMemoryCharge::try_new_soft_deferred(proc.cgroup_id) {
                Ok(c) => Some(c),
                Err(FaultChargeError::Contended) => return SharedFaultResult::Busy,
                Err(_) => {
                    if huge_policy == crate::process::HUGE_POLICY_HUGETLB {
                        return SharedFaultResult::Fatal(CowFaultFailure::OutOfMemory);
                    }
                    None
                }
            };
            if let Some(mut charge) = maybe_charge {
                // Claim a deferred rollback slot BEFORE checking out a 2 MiB frame so
                // any rollback under `#PF` (`IF=0`) completes in O(1) without ever
                // spinning on `POOL_2M`.
                let Some(rollback_slot) = DeferredHugeSlotGuard::try_reserve() else {
                    return SharedFaultResult::Busy;
                };
                let alloc_huge = if huge_policy == crate::process::HUGE_POLICY_HUGETLB {
                    mm::hugetlb::try_alloc_2m_hugepage_nonblocking()
                } else {
                    mm::buddy_allocator::try_alloc_2m_huge_frame_as_order0_nonblocking()
                };
                match alloc_huge {
                    Ok(huge_frame) => {
                        if entry.is_unfaulted() {
                            if let Some(slot) = mm_state.mmap_regions.get_mut(&region_base) {
                                slot.clear_unfaulted();
                                mm_state.mark_vma_dirty();
                            }
                        }
                        let mut table_pool: [Option<PhysFrame<Size4KiB>>; 2] = [None; 2];
                        for slot in table_pool.iter_mut() {
                            if let Ok(frame) = try_alloc_zeroed_order0_nonblocking() {
                                *slot = Some(frame);
                            } else {
                                break;
                            }
                        }
                        let mut used_tables: [Option<PhysFrame<Size4KiB>>; 2] = [None; 2];
                        let mapped =
                            try_with_current_manager_opt_sync(VirtAddr::new(0), |manager| {
                                match manager.map_user_huge_2m_no_flush(
                                    VirtAddr::new(va_2m as u64),
                                    huge_frame,
                                    flags,
                                    &mut table_pool,
                                    &mut used_tables,
                                ) {
                                    Ok((pml4_mod, used_count)) => (Ok(used_count), pml4_mod),
                                    Err(err) => (Err(err), false),
                                }
                            });
                        for slot in table_pool.iter_mut() {
                            if let Some(unused) = slot.take() {
                                return_unused_zeroed_4k_in_pf(unused);
                            }
                        }
                        match mapped {
                            Some(Ok(used_count)) => {
                                drop(rollback_slot);
                                mm_state.record_thp_2m_span(va_2m);
                                mm_state.lazy_anon_resident_bytes = mm_state
                                    .lazy_anon_resident_bytes
                                    .saturating_add(mm::HUGE_PAGE_2M_SIZE as u64);
                                let pt_bytes =
                                    (used_count as u64).saturating_mul(SHARED_FAULT_PAGE_SIZE);
                                if pt_bytes > 0 && charge.try_add_soft(pt_bytes).is_ok() {
                                    let committed = charge.charged_bytes();
                                    let used3 = [used_tables[0], used_tables[1], None];
                                    mm_state.record_shared_fault_pt_charge(&used3, committed);
                                    charge.commit();
                                }
                                return SharedFaultResult::Handled;
                            }
                            None => {
                                rollback_slot.rollback_span(huge_frame);
                                return SharedFaultResult::Busy;
                            }
                            Some(Err(MapError::PageAlreadyMapped)) => {
                                rollback_slot.rollback_span(huge_frame);
                                // Either a sibling already populated this 2 MiB span or
                                // a 4 KiB PT already exists in this PDE; verify leaf
                                // permissions and otherwise fall through to the 4 KiB path.
                                let existing = try_with_current_manager_opt_sync(
                                    VirtAddr::new(0),
                                    |manager| (manager.inspect_user_leaf(virt), false),
                                );
                                if let Some(Some(leaf)) = existing {
                                    let leaf_flags = match leaf {
                                        mm::page_table::UserLeafEntry::Leaf4K { flags, .. }
                                        | mm::page_table::UserLeafEntry::Huge2M { flags, .. } => {
                                            flags
                                        }
                                    };
                                    let write_ok =
                                        !is_write || leaf_flags.contains(PageTableFlags::WRITABLE);
                                    let exec_ok = !is_exec
                                        || !leaf_flags.contains(PageTableFlags::NO_EXECUTE);
                                    if write_ok && exec_ok {
                                        mm::tlb_shootdown::flush_page_local(virt);
                                        return SharedFaultResult::Handled;
                                    }
                                    return SharedFaultResult::NotShared;
                                }
                            }
                            Some(Err(_)) => {
                                rollback_slot.rollback_span(huge_frame);
                                if huge_policy == crate::process::HUGE_POLICY_HUGETLB {
                                    return SharedFaultResult::Fatal(CowFaultFailure::OutOfMemory);
                                }
                            }
                        }
                    }
                    Err(AllocError::Busy) => return SharedFaultResult::Busy,
                    Err(AllocError::Exhausted) => {
                        if huge_policy == crate::process::HUGE_POLICY_HUGETLB {
                            return SharedFaultResult::Fatal(CowFaultFailure::OutOfMemory);
                        }
                        // Honor `defrag` mode: mark `khugepaged` wake pending when
                        // background collapse is requested, then fall back to 4 KiB.
                        if mm::thp::thp_defrag_mode().should_wake_background_on_fault(
                            huge_policy == crate::process::HUGE_POLICY_THP,
                        ) {
                            crate::khugepaged::mark_khugepaged_wake_pending();
                        }
                    }
                    Err(_) => {
                        return SharedFaultResult::Fatal(CowFaultFailure::MetadataCorrupt);
                    }
                }
            }
        }
    }

    // Allocate one pre-zeroed order-0 data frame strictly OUTSIDE `PT_LOCK`.
    // Single-node fast path hits this CPU's PCP magazine directly; multi-node
    // topologies follow the VMA `mbind` / process NUMA policy zonelist.
    let data_frame = if mm::numa::online_nodes_mask() == 1 {
        match try_alloc_zeroed_order0_nonblocking() {
            Ok(frame) => frame,
            Err(AllocError::Busy) => return SharedFaultResult::Busy,
            Err(AllocError::Exhausted) => {
                return SharedFaultResult::NeedsReclaim;
            }
            Err(_) => return SharedFaultResult::Fatal(CowFaultFailure::MetadataCorrupt),
        }
    } else {
        let (pol_mode, pol_mask, pol_home) = mm_state.numa_policy_for_addr(
            page_base,
            proc.numa_mempolicy,
            proc.numa_nodemask,
            proc.numa_home_node,
        );
        let local_node = mm::numa::current_cpu_numa_node();
        let cursor = if pol_mode == mm::numa::MPOL_INTERLEAVE {
            // lint-fetch-add: allow (NUMA interleave round-robin cursor)
            proc.numa_interleave_cursor.fetch_add(1, Ordering::Relaxed)
        } else {
            0
        };
        match mm::buddy_allocator::try_alloc_zeroed_order0_numa_nonblocking(
            pol_mode, pol_mask, local_node, pol_home, cursor,
        ) {
            Ok(frame) => frame,
            Err(AllocError::Busy) => return SharedFaultResult::Busy,
            Err(AllocError::Exhausted) => {
                return SharedFaultResult::NeedsReclaim;
            }
            Err(_) => return SharedFaultResult::Fatal(CowFaultFailure::MetadataCorrupt),
        }
    };

    // Clear UNFAULTED BEFORE installing any PTE while `mm_state` is held,
    // so any subsequent `sys_munmap` is guaranteed to run the full PT-unmap path.
    let was_unfaulted = entry.is_unfaulted();
    if was_unfaulted {
        if let Some(slot) = mm_state.mmap_regions.get_mut(&region_base) {
            slot.clear_unfaulted();
            mm_state.mark_vma_dirty();
        }
    }

    // Single-PT_LOCK fast path for a fresh 4 KiB VMA's first fault: when a
    // single-page mapping is created and faulted immediately after a prior
    // munmap pruned its leaf PT (and potentially its empty PD in an isolated
    // 1 GiB slot), pre-popping up to 2 pre-zeroed table frames lets us link
    // PD + PT + data leaf in ONE `PT_LOCK` acquisition instead of falling back
    // through three locks/walks. Any unused table frame returns directly to
    // this CPU's PCP magazine without re-zeroing. Multi-page VMAs skip this
    // branch so their 511/512 existing-PT fast path pays zero extra work.
    if was_unfaulted && region_len == SHARED_FAULT_PAGE_SIZE as usize {
        let spare_ledger = mm_state
            .shared_fault_pt_frames
            .capacity()
            .saturating_sub(mm_state.shared_fault_pt_frames.len());
        let pre_pop_count = spare_ledger.min(2);
        if pre_pop_count >= 1 {
            if let Ok(mut charge) = FaultMemoryCharge::try_new_soft_deferred(proc.cgroup_id) {
                let mut table_pool: [Option<PhysFrame<Size4KiB>>; 3] = [None; 3];
                let mut popped = 0usize;
                for slot in table_pool.iter_mut().take(pre_pop_count) {
                    if let Ok(frame) = try_alloc_zeroed_order0_nonblocking() {
                        *slot = Some(frame);
                        popped += 1;
                    } else {
                        break;
                    }
                }
                if popped >= 1 {
                    let mut used_tables: [Option<PhysFrame<Size4KiB>>; 3] = [None; 3];
                    let mapped = try_with_current_manager_opt_sync(VirtAddr::new(0), |manager| {
                        // SAFETY: every frame in `table_pool` came from `try_alloc_zeroed_order0_nonblocking`.
                        match manager.map_single_user_page_with_prezeroed_tables_no_flush(
                            page,
                            data_frame,
                            flags,
                            &mut table_pool,
                            &mut used_tables,
                        ) {
                            Ok((used, pml4_mod)) => (Ok(used), pml4_mod),
                            Err(e) => (Err(e), false),
                        }
                    });
                    for slot in table_pool.iter_mut() {
                        if let Some(unused) = slot.take() {
                            let _ = try_return_unused_zeroed_pcp_frame(unused);
                        }
                    }
                    match mapped {
                        Some(Ok(used_count)) => {
                            mm_state.lazy_anon_resident_bytes = mm_state
                                .lazy_anon_resident_bytes
                                .saturating_add(SHARED_FAULT_PAGE_SIZE);
                            let pt_bytes =
                                (used_count as u64).saturating_mul(SHARED_FAULT_PAGE_SIZE);
                            if pt_bytes > 0 {
                                let _ = charge.try_add_soft(pt_bytes);
                                let committed_pt_bytes = charge.charged_bytes();
                                mm_state.record_shared_fault_pt_charge(
                                    &used_tables,
                                    committed_pt_bytes,
                                );
                            }
                            charge.commit();
                            return SharedFaultResult::Handled;
                        }
                        None => {
                            let _ = try_return_unused_zeroed_pcp_frame(data_frame);
                            return SharedFaultResult::Busy;
                        }
                        Some(Err(MapError::FrameAllocationFailed))
                        | Some(Err(MapError::PageAlreadyMapped)) => {
                            // Fall through to the general path (e.g., 3 missing
                            // upper tables or concurrent sibling mapping).
                        }
                        Some(Err(_)) => {
                            let _ = try_return_unused_zeroed_pcp_frame(data_frame);
                            return SharedFaultResult::Fatal(CowFaultFailure::MappingFailed);
                        }
                    }
                }
            }
        }
    }

    // Fast path (511/512 faults): single-pass 4-level walk directly into an
    // existing leaf PT without allocating intermediate tables, without `invlpg`
    // (non-present PTEs are never cached in TLB), and without touching
    // `CGROUP_REGISTRY` or `BUDDY_ALLOCATOR`.
    enum FastMapOutcome {
        Mapped,
        NeedTables(u8),
        AlreadyMappedHandled,
        AlreadyMappedNotShared,
        MappingFailed,
    }

    let fast = try_with_current_manager_opt_sync(VirtAddr::new(0), |manager| {
        match manager.map_single_user_page_existing_pt_no_flush(page, data_frame, flags) {
            Ok(pml4_mod) => (FastMapOutcome::Mapped, pml4_mod),
            Err(SingleMapExistingError::NeedTables(missing)) => {
                (FastMapOutcome::NeedTables(missing), false)
            }
            Err(SingleMapExistingError::PageAlreadyMapped) => {
                if let Some((_phys, existing_flags)) = manager.translate_with_flags(virt) {
                    let present_user = existing_flags
                        .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE);
                    let write_ok = !is_write
                        || existing_flags.contains(PageTableFlags::WRITABLE)
                        || existing_flags.contains(cow_flag());
                    let exec_ok = !is_exec || !existing_flags.contains(PageTableFlags::NO_EXECUTE);
                    if present_user && write_ok && exec_ok {
                        mm::tlb_shootdown::flush_page_local(virt);
                        return (FastMapOutcome::AlreadyMappedHandled, false);
                    }
                }
                (FastMapOutcome::AlreadyMappedNotShared, false)
            }
            Err(SingleMapExistingError::Invalid) => (FastMapOutcome::MappingFailed, false),
        }
    });

    let missing_levels = match fast {
        Some(FastMapOutcome::Mapped) => {
            mm_state.lazy_anon_resident_bytes = mm_state
                .lazy_anon_resident_bytes
                .saturating_add(SHARED_FAULT_PAGE_SIZE);
            return SharedFaultResult::Handled;
        }
        Some(FastMapOutcome::AlreadyMappedHandled) => {
            let _ = try_return_unused_zeroed_pcp_frame(data_frame);
            return SharedFaultResult::Handled;
        }
        Some(FastMapOutcome::AlreadyMappedNotShared) => {
            let _ = try_return_unused_zeroed_pcp_frame(data_frame);
            return SharedFaultResult::NotShared;
        }
        Some(FastMapOutcome::MappingFailed) => {
            let _ = try_return_unused_zeroed_pcp_frame(data_frame);
            return SharedFaultResult::Fatal(CowFaultFailure::MappingFailed);
        }
        None => {
            let _ = try_return_unused_zeroed_pcp_frame(data_frame);
            return SharedFaultResult::Busy;
        }
        Some(FastMapOutcome::NeedTables(missing)) => {
            // Intermediate PT/PD/PDPT table frames must be linked and
            // soft-charged to the cgroup. Keep our already-zeroed `data_frame`
            // and pull only the exact missing table count (1..=3) from this
            // CPU's PCP magazine (zero buddy lock, zero re-zero).
            (missing as usize).clamp(1, SHARED_FAULT_PT_PAGES)
        }
    };

    // If a CLONE_VM sibling has an in-flight munmap/mprotect/mremap that has
    // detached page tables not yet reconciled out of `shared_fault_pt_frames`,
    // temporarily low ledger headroom is retryable rather than fatal.
    let spare_ledger = mm_state
        .shared_fault_pt_frames
        .capacity()
        .saturating_sub(mm_state.shared_fault_pt_frames.len());
    if spare_ledger < SHARED_FAULT_PT_PAGES
        && mm_state
            .mmap_regions
            .values()
            .any(|other| other.has_transient())
    {
        let _ = try_return_unused_zeroed_pcp_frame(data_frame);
        return SharedFaultResult::Busy;
    }

    // Capture cgroup chain non-blockingly OUTSIDE PT_LOCK so any intermediate
    // PT frames allocated by `map_page` can be soft-charged without blocking.
    let mut charge = match FaultMemoryCharge::try_new_soft_deferred(proc.cgroup_id) {
        Ok(receipt) => receipt,
        Err(FaultChargeError::Contended) => {
            let _ = try_return_unused_zeroed_pcp_frame(data_frame);
            return SharedFaultResult::Busy;
        }
        Err(
            FaultChargeError::NotFound | FaultChargeError::Invalid | FaultChargeError::Invariant,
        ) => {
            let _ = try_return_unused_zeroed_pcp_frame(data_frame);
            return SharedFaultResult::Fatal(CowFaultFailure::MetadataCorrupt);
        }
        Err(FaultChargeError::LimitExceeded | FaultChargeError::Overflow) => {
            let _ = try_return_unused_zeroed_pcp_frame(data_frame);
            return SharedFaultResult::Fatal(CowFaultFailure::OutOfMemory);
        }
    };

    // Pre-allocate up to `min(spare_ledger, missing_levels)` already-zeroed table
    // frames from this CPU's PCP magazine strictly OUTSIDE `PT_LOCK`.
    let want_tables = spare_ledger.min(missing_levels);
    let mut table_pool: [Option<PhysFrame<Size4KiB>>; 3] = [None; 3];
    let mut pt_alloc_exhausted = false;
    for slot in table_pool.iter_mut().take(want_tables) {
        match try_alloc_zeroed_order0_nonblocking() {
            Ok(f) => *slot = Some(f),
            Err(AllocError::Busy) => {
                for used in table_pool.iter_mut() {
                    if let Some(f) = used.take() {
                        let _ = try_return_unused_zeroed_pcp_frame(f);
                    }
                }
                let _ = try_return_unused_zeroed_pcp_frame(data_frame);
                return SharedFaultResult::Busy;
            }
            Err(AllocError::Exhausted) => {
                pt_alloc_exhausted = true;
                break;
            }
            Err(_) => {
                for used in table_pool.iter_mut() {
                    if let Some(f) = used.take() {
                        let _ = try_return_unused_zeroed_pcp_frame(f);
                    }
                }
                let _ = try_return_unused_zeroed_pcp_frame(data_frame);
                return SharedFaultResult::Fatal(CowFaultFailure::MetadataCorrupt);
            }
        }
    }

    let mut used_tables: [Option<PhysFrame<Size4KiB>>; 3] = [None; 3];
    let mapped = try_with_current_manager_opt_sync(VirtAddr::new(0), |manager| {
        match manager.map_single_user_page_with_prezeroed_tables_no_flush(
            page,
            data_frame,
            flags,
            &mut table_pool,
            &mut used_tables,
        ) {
            Ok((used, pml4_mod)) => (Ok(used), pml4_mod),
            Err(e) => (Err(e), false),
        }
    });

    // Return any unused pre-zeroed table frames straight back to the PCP magazine.
    for slot in table_pool.iter_mut() {
        if let Some(f) = slot.take() {
            let _ = try_return_unused_zeroed_pcp_frame(f);
        }
    }

    match mapped {
        Some(Ok(used_count)) => {
            mm_state.lazy_anon_resident_bytes = mm_state
                .lazy_anon_resident_bytes
                .saturating_add(SHARED_FAULT_PAGE_SIZE);
            let pt_bytes = (used_count as u64).saturating_mul(SHARED_FAULT_PAGE_SIZE);
            if pt_bytes > 0 {
                let _ = charge.try_add_soft(pt_bytes);
                let committed_pt_bytes = charge.charged_bytes();
                mm_state.record_shared_fault_pt_charge(&used_tables, committed_pt_bytes);
            }
            charge.commit();
            SharedFaultResult::Handled
        }
        Some(Err(MapError::FrameAllocationFailed)) => {
            let _ = try_return_unused_zeroed_pcp_frame(data_frame);
            if pt_alloc_exhausted {
                SharedFaultResult::NeedsReclaim
            } else {
                SharedFaultResult::Fatal(CowFaultFailure::OutOfMemory)
            }
        }
        Some(Err(_)) => {
            let _ = try_return_unused_zeroed_pcp_frame(data_frame);
            SharedFaultResult::Fatal(CowFaultFailure::MappingFailed)
        }
        None => {
            let _ = try_return_unused_zeroed_pcp_frame(data_frame);
            SharedFaultResult::Busy
        }
    }
}

/// Shared-anonymous physical page slot table shared across `MAP_SHARED | MAP_ANONYMOUS`
/// forks, SysV SHM (`shmget`/`shmat`), `io_uring`/`perf_event` rings, and
/// `memfd_secret(447)` direct-map-unmapped secret memory.
static ACTIVE_SECRETMEM_COUNT: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Fast lock-free check indicating whether any `memfd_secret(447)` backing is live.
#[inline]
pub fn has_active_secretmem() -> bool {
    ACTIVE_SECRETMEM_COUNT.load(Ordering::Acquire) != 0
}

/// Monotonic allocator for unique odd `FutexSpace` IDs for `SharedAnonPages`
/// backings (`id & 0b11 == 0b01`, starting at `5`, incrementing by `4`).
/// Disjoint from 8-byte-aligned `Arc<MmLock>` pointers (`id & 0b11 == 0b00`),
/// `SHARED_FUTEX_SPACE_ID` (`1`), and file-backed shared futex spaces
/// (`id & 0b11 == 0b11`).
static NEXT_SHARED_ANON_FUTEX_ID: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(5);

#[inline]
fn alloc_shared_anon_futex_id() -> usize {
    // lint-fetch-add: allow (monotonic 64-bit shared anon futex space ID, +4 step)
    NEXT_SHARED_ANON_FUTEX_ID.fetch_add(4, Ordering::Relaxed)
}

enum SharedAnonRegistryEntry {
    Live(alloc::sync::Weak<SharedAnonPages>),
    Free { next_free: Option<usize> },
}

struct SharedAnonCgroupRegistry {
    slots: mm::AdmittedVec<SharedAnonRegistryEntry>,
    free_head: Option<usize>,
}

impl SharedAnonCgroupRegistry {
    const fn new() -> Self {
        Self {
            slots: mm::AdmittedVec::new(HeapClass::CoreProcess),
            free_head: None,
        }
    }

    fn insert(&mut self, weak: alloc::sync::Weak<SharedAnonPages>) -> Option<usize> {
        if let Some(idx) = self.free_head {
            let next_free = match self.slots.as_slice()[idx] {
                SharedAnonRegistryEntry::Free { next_free } => next_free,
                SharedAnonRegistryEntry::Live(_) => unreachable!("free list pointed at live slot"),
            };
            self.free_head = next_free;
            self.slots.as_mut_slice()[idx] = SharedAnonRegistryEntry::Live(weak);
            return Some(idx);
        }
        let idx = self.slots.len();
        self.slots
            .try_push(SharedAnonRegistryEntry::Live(weak))
            .ok()?;
        Some(idx)
    }

    fn remove(&mut self, idx: usize) {
        if idx < self.slots.len() {
            let next_free = self.free_head;
            self.slots.as_mut_slice()[idx] = SharedAnonRegistryEntry::Free { next_free };
            self.free_head = Some(idx);
        }
    }
}

static SHARED_ANON_CGROUP_REGISTRY: Mutex<SharedAnonCgroupRegistry> =
    Mutex::new(SharedAnonCgroupRegistry::new());

const UNREGISTERED_SHARED_ANON_SLOT: usize = usize::MAX;

fn register_shared_anon_for_cgroup_reparent(arc: &Arc<SharedAnonPages>) -> bool {
    let mut reg = SHARED_ANON_CGROUP_REGISTRY.lock();
    if let Some(idx) = reg.insert(Arc::downgrade(arc)) {
        arc.registry_slot.store(idx, Ordering::Release);
        true
    } else {
        false
    }
}

fn unregister_shared_anon_for_cgroup_reparent(slot: usize) {
    if slot != UNREGISTERED_SHARED_ANON_SLOT {
        SHARED_ANON_CGROUP_REGISTRY.lock().remove(slot);
    }
}

/// Reparent every materialized `SharedAnonPages` frame currently owned by
/// `from_id` to `to_parent_id`. Runs strictly outside `CGROUP_REGISTRY` and
/// holds each `Arc<SharedAnonPages>` alive across `reparent_memory_charge` so
/// `SharedAnonPages::drop` cannot race the charge transfer.
pub(crate) fn reparent_shared_anon_cgroup_pages(
    from_id: crate::cgroup::CgroupId,
    to_parent_id: crate::cgroup::CgroupId,
) -> u64 {
    const BATCH: usize = 16;
    if from_id == 0 || from_id == to_parent_id {
        return 0;
    }
    let mut reparented_bytes = 0u64;
    let mut cursor = 0usize;
    loop {
        let mut batch: [Option<Arc<SharedAnonPages>>; BATCH] = [const { None }; BATCH];
        let mut batch_len = 0usize;
        {
            let reg = SHARED_ANON_CGROUP_REGISTRY.lock();
            let slots = reg.slots.as_slice();
            while cursor < slots.len() && batch_len < BATCH {
                if let SharedAnonRegistryEntry::Live(ref weak) = slots[cursor] {
                    if let Some(shared) = weak.upgrade() {
                        batch[batch_len] = Some(shared);
                        batch_len += 1;
                    }
                }
                cursor += 1;
            }
        }
        if batch_len == 0 {
            break;
        }
        for shared in batch[..batch_len].iter().flatten() {
            let mut bytes = 0u64;
            {
                let mut pages = shared.pages.lock();
                for slot in pages.iter_mut() {
                    if let Some(page) = slot.as_mut() {
                        if page.owner == from_id {
                            page.owner = to_parent_id;
                            if !page.is_alias {
                                bytes = bytes.saturating_add(0x1000);
                            }
                        }
                    }
                }
            }
            if bytes > 0 {
                crate::cgroup::reparent_memory_charge(from_id, to_parent_id, bytes);
                reparented_bytes = reparented_bytes.saturating_add(bytes);
            }
        }
    }
    reparented_bytes
}

/// RAII `RLIMIT_MEMLOCK` charge owned by a live `memfd_secret(447)` backing.
///
/// Bound to the allocating `MmState`'s `secret_locked_vm_bytes` atomic counter
/// before any physical frame is allocated, and released lock-free in `Drop` when
/// the last mapping and file descriptor referencing the backing are destroyed.
#[derive(Debug)]
pub struct SecretMemlockCharge {
    counter: Arc<core::sync::atomic::AtomicU64>,
    bytes: u64,
}

impl SecretMemlockCharge {
    /// Atomically charge `bytes` to `counter` and arm an RAII refund receipt.
    pub fn try_new(counter: Arc<core::sync::atomic::AtomicU64>, bytes: u64) -> Result<Self, ()> {
        if bytes > 0 {
            counter
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    cur.checked_add(bytes)
                })
                .map_err(|_| ())?;
        }
        Ok(Self { counter, bytes })
    }

    #[inline]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    #[inline]
    pub fn is_same_counter(&self, other: &Arc<core::sync::atomic::AtomicU64>) -> bool {
        Arc::ptr_eq(&self.counter, other)
    }
}

impl Drop for SecretMemlockCharge {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let _ = self
                .counter
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    Some(cur.saturating_sub(self.bytes))
                });
        }
    }
}

#[derive(Debug)]
pub struct SharedAnonPages {
    futex_space_id: usize,
    page_count: usize,
    /// `true` for `memfd_secret(447)` backing whose physical frames are unmapped
    /// from the kernel direct map until final teardown + zero-scrub.
    is_secret: bool,
    /// Atomic O(1) count of materialized (`Some`) slots in `pages` so `SHM_INFO`
    /// and stats never walk all page slots under `SHM_TABLE.read()`.
    resident_count: core::sync::atomic::AtomicUsize,
    /// Slot index in `SHARED_ANON_CGROUP_REGISTRY` (`UNREGISTERED_SHARED_ANON_SLOT`
    /// before registration) so `Drop` returns the slot to the O(1) free list.
    registry_slot: core::sync::atomic::AtomicUsize,
    pages: Mutex<Vec<Option<SharedPage>>>,
    #[cfg(feature = "host_harness")]
    hosted_buf: Option<Mutex<Vec<u8>>>,
    memlock_charge: Option<SecretMemlockCharge>,
    _metadata_charge: mm::HeapCharge,
}

impl SharedAnonPages {
    pub fn try_new(length: usize) -> Result<Arc<Self>, ()> {
        Self::try_new_inner(length, false, None)
    }

    #[cfg(feature = "host_harness")]
    pub fn try_new_hosted_for_test(length: usize) -> Result<Arc<Self>, ()> {
        let page_count = length.checked_div(0x1000).ok_or(())?;
        if page_count == 0 || page_count > 1 << 16 {
            return Err(());
        }
        let charge = mm::try_reserve_heap(mm::HeapClass::CoreProcess, 0)
            .map_err(|_| ())?
            .commit()
            .map_err(|_| ())?;
        let arc = Arc::try_new(Self {
            futex_space_id: alloc_shared_anon_futex_id(),
            page_count,
            is_secret: false,
            resident_count: core::sync::atomic::AtomicUsize::new(0),
            registry_slot: core::sync::atomic::AtomicUsize::new(UNREGISTERED_SHARED_ANON_SLOT),
            pages: Mutex::new(Vec::new()),
            hosted_buf: Some(Mutex::new(alloc::vec![0u8; page_count * 0x1000])),
            memlock_charge: None,
            _metadata_charge: charge,
        })
        .map_err(|_| ())?;
        if !register_shared_anon_for_cgroup_reparent(&arc) {
            return Err(());
        }
        Ok(arc)
    }

    pub fn try_new_secret(length: usize) -> Result<Arc<Self>, ()> {
        Self::try_new_inner(length, true, None)
    }

    pub fn try_new_secret_charged(
        length: usize,
        memlock_charge: SecretMemlockCharge,
    ) -> Result<Arc<Self>, ()> {
        Self::try_new_inner(length, true, Some(memlock_charge))
    }

    fn try_new_inner(
        length: usize,
        is_secret: bool,
        memlock_charge: Option<SecretMemlockCharge>,
    ) -> Result<Arc<Self>, ()> {
        let page_count = length.checked_div(0x1000).ok_or(())?;
        if page_count == 0 || page_count > 1 << 20 {
            return Err(());
        }

        // Reserve the complete slot backing before allocation.  The charge is
        // retained until the backing Arc is finally destroyed.
        let bytes = mm::vec_charge_bytes::<Option<SharedPage>>(page_count).map_err(|_| ())?;
        let reservation =
            mm::try_reserve_heap(mm::HeapClass::CoreProcess, bytes).map_err(|_| ())?;
        let mut pages = Vec::new();
        if pages.try_reserve_exact(page_count).is_err() {
            drop(reservation);
            return Err(());
        }
        pages.resize(page_count, None);
        let mut reservation = reservation;
        let actual =
            mm::vec_charge_bytes::<Option<SharedPage>>(pages.capacity()).map_err(|_| ())?;
        if reservation.resize(actual).is_err() {
            drop(pages);
            drop(reservation);
            return Err(());
        }
        let charge = reservation.commit().map_err(|_| ())?;
        // Increment ACTIVE_SECRETMEM_COUNT BEFORE constructing `Self` so Drop
        // always pairs 1:1 even if `Arc::try_new` fails with OOM.
        if is_secret {
            // Bounded by live secretmem backing count; decremented symmetrically in Drop.
            // lint-fetch-add: allow
            ACTIVE_SECRETMEM_COUNT.fetch_add(1, Ordering::AcqRel);
        }
        let arc = Arc::try_new(Self {
            futex_space_id: alloc_shared_anon_futex_id(),
            page_count,
            is_secret,
            resident_count: core::sync::atomic::AtomicUsize::new(0),
            registry_slot: core::sync::atomic::AtomicUsize::new(UNREGISTERED_SHARED_ANON_SLOT),
            pages: Mutex::new(pages),
            #[cfg(feature = "host_harness")]
            hosted_buf: None,
            memlock_charge,
            _metadata_charge: charge,
        })
        .map_err(|_| ())?;
        if !register_shared_anon_for_cgroup_reparent(&arc) {
            return Err(());
        }
        Ok(arc)
    }

    #[inline]
    pub fn futex_space_id(&self) -> usize {
        self.futex_space_id
    }

    #[inline]
    pub fn is_secret(&self) -> bool {
        self.is_secret
    }

    /// Return the mandatory `RLIMIT_MEMLOCK` byte charge owned by this backing
    /// if it is currently charged to `counter`.
    #[inline]
    pub fn memlock_bytes_for_counter(&self, counter: &Arc<core::sync::atomic::AtomicU64>) -> u64 {
        match self.memlock_charge.as_ref() {
            Some(charge) if charge.is_same_counter(counter) => charge.bytes(),
            _ => 0,
        }
    }

    #[inline]
    pub fn page_count(&self) -> usize {
        self.page_count
    }

    #[inline]
    pub fn resident_pages(&self) -> usize {
        self.resident_count.load(Ordering::Acquire)
    }

    /// Eagerly materialize, zero-fill, pin, and direct-map-unmap every backing
    /// page for a `memfd_secret(447)` region in process context.
    ///
    /// Processes frames in chunks of [`mm::page_table::SECRETMEM_DIRECT_MAP_CHUNK_PAGES`]
    /// so each chunk issues ONE global TLB shootdown rather than one per 4 KiB
    /// page, using ONE aggregate `FaultMemoryCharge` per chunk (keeping kernel
    /// stack usage < 4 KiB) and calling `cond_resched()` between chunks with
    /// zero spinlocks held.
    pub fn ensure_all_secret_pages_allocated(
        &self,
        owner: crate::cgroup::CgroupId,
    ) -> Result<(), ()> {
        if !self.is_secret {
            return Err(());
        }
        const CHUNK: usize = mm::page_table::SECRETMEM_DIRECT_MAP_CHUNK_PAGES;
        let mut allocator = FrameAllocator::new();
        let mut cursor = 0usize;

        while cursor < self.page_count {
            let chunk_end = (cursor + CHUNK).min(self.page_count);
            // Identify which slots in `[cursor, chunk_end)` still need backing.
            let mut missing_slots = [0usize; CHUNK];
            let mut missing_len = 0usize;
            {
                let pages = self.pages.lock();
                for (slot_idx, slot) in pages[cursor..chunk_end].iter().enumerate() {
                    if slot.is_none() {
                        missing_slots[missing_len] = cursor + slot_idx;
                        missing_len += 1;
                    }
                }
            }

            if missing_len > 0 {
                // Single aggregate cgroup receipt for the entire chunk (~1 KiB on
                // stack instead of `[Option<FaultMemoryCharge>; CHUNK]` > 132 KiB).
                let chunk_bytes = (missing_len as u64).checked_mul(0x1000).ok_or(())?;
                let mut chunk_charge =
                    crate::cgroup::FaultMemoryCharge::try_new(owner, chunk_bytes)
                        .map_err(|_| ())?;

                let mut phys_addrs = [PhysAddr::new(0); CHUNK];
                let mut alias_masks = [0u8; CHUNK];
                let mut alloc_len = 0usize;

                let alloc_ok = (|| -> Result<(), ()> {
                    for i in 0..missing_len {
                        let frame = allocator.allocate_frame().ok_or(())?;
                        let phys = frame.start_address();
                        let phys_usize = phys.as_u64() as usize;
                        if PAGE_REF_COUNT.track_shared_frame(phys_usize).is_err() {
                            allocator.deallocate_frame(frame);
                            return Err(());
                        }
                        // Zero the page while still mapped in the direct map.
                        #[cfg(target_os = "none")]
                        {
                            let virt = mm::page_table::phys_to_virt(phys);
                            // lint-repr-c-copy: allow (zero-fill freshly allocated 4 KiB secretmem frame)
                            let page_slice = unsafe {
                                core::slice::from_raw_parts_mut(virt.as_mut_ptr::<u8>(), 4096)
                            };
                            page_slice.fill(0);
                        }
                        phys_addrs[i] = phys;
                        alloc_len += 1;
                    }
                    Ok(())
                })();

                if alloc_ok.is_err() {
                    for &phys in &phys_addrs[..alloc_len] {
                        let _ = PAGE_REF_COUNT.release(phys.as_u64() as usize);
                        allocator.deallocate_frame(PhysFrame::containing_address(phys));
                    }
                    // `chunk_charge` drops armed and refunds all `chunk_bytes`.
                    return Err(());
                }

                // Batch-unmap all `alloc_len` frames from direct map with ONE shootdown.
                if mm::page_table::unmap_direct_map_pages(
                    &phys_addrs[..alloc_len],
                    &mut alias_masks[..alloc_len],
                )
                .is_err()
                {
                    for &phys in &phys_addrs[..alloc_len] {
                        let _ = PAGE_REF_COUNT.release(phys.as_u64() as usize);
                        allocator.deallocate_frame(PhysFrame::containing_address(phys));
                    }
                    return Err(());
                }

                // Install the chunk into `self.pages`, compacting any racing
                // duplicates in place into `phys_addrs[..dup_len]` / `alias_masks[..dup_len]`.
                let mut dup_len = 0usize;
                {
                    let mut pages = self.pages.lock();
                    for i in 0..alloc_len {
                        let slot_idx = missing_slots[i];
                        if pages[slot_idx].is_none() {
                            pages[slot_idx] = Some(SharedPage {
                                phys_addr: phys_addrs[i].as_u64() as usize,
                                owner,
                                secret_aliases: alias_masks[i],
                                is_alias: false,
                            });
                            // Bounded by `page_count <= 1 << 20`; paired symmetrically with teardown.
                            // lint-fetch-add: allow
                            self.resident_count.fetch_add(1, Ordering::Release);
                        } else {
                            phys_addrs[dup_len] = phys_addrs[i];
                            alias_masks[dup_len] = alias_masks[i];
                            dup_len += 1;
                        }
                    }
                }
                if dup_len > 0 {
                    let _ = chunk_charge.refund((dup_len as u64).saturating_mul(0x1000));
                }
                chunk_charge.commit();

                if dup_len > 0 {
                    let mut ok = [false; CHUNK];
                    let _ = mm::page_table::remap_direct_map_pages(
                        &phys_addrs[..dup_len],
                        &alias_masks[..dup_len],
                        &mut ok[..dup_len],
                    );
                    for i in 0..dup_len {
                        let _ = PAGE_REF_COUNT.release(phys_addrs[i].as_u64() as usize);
                        if ok[i] {
                            allocator
                                .deallocate_frame(PhysFrame::containing_address(phys_addrs[i]));
                        }
                    }
                }
            }

            cursor = chunk_end;
            if cursor < self.page_count {
                crate::scheduler_hook::cond_resched();
            }
        }
        Ok(())
    }

    /// Remap, zero-scrub, uncharge, and release all materialized secretmem frames
    /// in bounded chunks of [`mm::page_table::SECRETMEM_DIRECT_MAP_CHUNK_PAGES`].
    ///
    /// `allow_resched` MUST ONLY be `true` when invoked from explicit preemptible
    /// teardown paths holding zero spinlocks; [`Drop`] always passes `false`.
    pub(crate) fn drain_secret_pages(&self, allow_resched: bool) {
        if !self.is_secret {
            return;
        }
        const CHUNK: usize = mm::page_table::SECRETMEM_DIRECT_MAP_CHUNK_PAGES;
        let mut allocator = FrameAllocator::new();
        let mut cursor = 0usize;
        while cursor < self.page_count {
            let chunk_end = (cursor + CHUNK).min(self.page_count);
            let mut phys_batch = [PhysAddr::new(0); CHUNK];
            let mut mask_batch = [0u8; CHUNK];
            let mut batch_len = 0usize;
            {
                let mut pages = self.pages.lock();
                for slot in pages[cursor..chunk_end].iter_mut() {
                    let Some(page) = slot.take() else { continue };
                    let did_free = PAGE_REF_COUNT
                        .release(page.phys_addr)
                        .should_free_unmapped();
                    if did_free {
                        phys_batch[batch_len] = PhysAddr::new(page.phys_addr as u64);
                        mask_batch[batch_len] = page.secret_aliases;
                        batch_len += 1;
                    }
                    if !page.is_alias {
                        crate::cgroup::uncharge_memory(page.owner, 0x1000);
                    }
                }
            }
            if batch_len > 0 {
                let mut ok_batch = [false; CHUNK];
                let restored = mm::page_table::remap_direct_map_pages(
                    &phys_batch[..batch_len],
                    &mask_batch[..batch_len],
                    &mut ok_batch[..batch_len],
                );
                if restored > 0 {
                    for i in 0..batch_len {
                        if !ok_batch[i] {
                            continue;
                        }
                        #[cfg(target_os = "none")]
                        unsafe {
                            let ptr =
                                mm::page_table::phys_to_virt(phys_batch[i]).as_mut_ptr::<u8>();
                            for off in 0..4096usize {
                                core::ptr::write_volatile(ptr.add(off), 0);
                            }
                        }
                    }
                    #[cfg(target_os = "none")]
                    core::sync::atomic::compiler_fence(Ordering::SeqCst);
                    for i in 0..batch_len {
                        if ok_batch[i] {
                            allocator
                                .deallocate_frame(PhysFrame::containing_address(phys_batch[i]));
                        }
                    }
                }
            }
            cursor = chunk_end;
            if allow_resched && cursor < self.page_count {
                crate::scheduler_hook::cond_resched();
            }
        }
    }

    /// Eagerly materialize and zero-fill every backing page of a
    /// `SharedAnonPages` object (used by `io_uring` SQ/CQ rings and SQE arrays).
    pub fn ensure_all_pages_allocated(&self, owner: crate::cgroup::CgroupId) -> Result<(), ()> {
        if self.is_secret {
            return self.ensure_all_secret_pages_allocated(owner);
        }
        let mut pages = self.pages.lock();
        let mut allocator = FrameAllocator::new();
        for slot in pages.iter_mut() {
            if slot.is_some() {
                continue;
            }
            let charge =
                crate::cgroup::FaultMemoryCharge::try_new(owner, 0x1000).map_err(|_| ())?;
            let frame = allocator.allocate_frame().ok_or(())?;
            let phys_addr = frame.start_address().as_u64() as usize;
            if PAGE_REF_COUNT.track_shared_frame(phys_addr).is_err() {
                allocator.deallocate_frame(frame);
                return Err(());
            }
            let virt = mm::page_table::phys_to_virt(frame.start_address());
            // lint-repr-c-copy: allow (zero-fill freshly allocated 4 KiB shared anon frame)
            let page_slice =
                unsafe { core::slice::from_raw_parts_mut(virt.as_mut_ptr::<u8>(), 4096) };
            page_slice.fill(0);
            *slot = Some(SharedPage {
                phys_addr,
                owner,
                secret_aliases: 0,
                is_alias: false,
            });
            // Bounded by `page_count <= 1 << 20`; paired symmetrically with teardown.
            // lint-fetch-add: allow
            self.resident_count.fetch_add(1, Ordering::Release);
            charge.commit();
        }
        Ok(())
    }

    /// Allocate a double-mapped ring-buffer `SharedAnonPages` object containing
    /// `prefix_pages` metadata pages followed by `data_pages` physical data frames
    /// mapped twice consecutively (`prefix_pages + 2 * data_pages` total virtual pages),
    /// matching Linux `BPF_MAP_TYPE_RINGBUF`'s contiguous wraparound `mmap` layout.
    pub fn try_new_ringbuf_double_mapped(
        prefix_pages: usize,
        data_pages: usize,
        owner: crate::cgroup::CgroupId,
    ) -> Result<Arc<Self>, ()> {
        if data_pages == 0 || !data_pages.is_power_of_two() {
            return Err(());
        }
        let primary_pages = prefix_pages.checked_add(data_pages).ok_or(())?;
        let total_pages = primary_pages.checked_add(data_pages).ok_or(())?;
        let total_bytes = total_pages.checked_mul(0x1000).ok_or(())?;
        let backing = Self::try_new(total_bytes)?;
        {
            let mut pages = backing.pages.lock();
            let mut allocator = FrameAllocator::new();
            // 1. Allocate primary physical frames for `[0 .. prefix_pages + data_pages)`.
            for idx in 0..primary_pages {
                let charge =
                    crate::cgroup::FaultMemoryCharge::try_new(owner, 0x1000).map_err(|_| ())?;
                let frame = allocator.allocate_frame().ok_or(())?;
                let phys_addr = frame.start_address().as_u64() as usize;
                if PAGE_REF_COUNT.track_shared_frame(phys_addr).is_err() {
                    allocator.deallocate_frame(frame);
                    return Err(());
                }
                let virt = mm::page_table::phys_to_virt(frame.start_address());
                // lint-repr-c-copy: allow (zero-fill freshly allocated 4 KiB shared ringbuf frame)
                let page_slice =
                    unsafe { core::slice::from_raw_parts_mut(virt.as_mut_ptr::<u8>(), 4096) };
                page_slice.fill(0);
                pages[idx] = Some(SharedPage {
                    phys_addr,
                    owner,
                    secret_aliases: 0,
                    is_alias: false,
                });
                // lint-fetch-add: allow (bounded by ringbuf page_count)
                backing.resident_count.fetch_add(1, Ordering::Release);
                charge.commit();
            }
            // 2. Populate mirror slots `[prefix_pages + data_pages .. prefix_pages + 2*data_pages)`
            //    aliasing the exact same physical data frames with an extra `PAGE_REF_COUNT` pin.
            for i in 0..data_pages {
                let primary_phys = pages[prefix_pages + i].as_ref().ok_or(())?.phys_addr;
                PAGE_REF_COUNT
                    .acquire_shared_mapping(primary_phys)
                    .map_err(|_| ())?;
                pages[primary_pages + i] = Some(SharedPage {
                    phys_addr: primary_phys,
                    owner,
                    secret_aliases: 0,
                    is_alias: true,
                });
                // lint-fetch-add: allow (bounded by ringbuf page_count)
                backing.resident_count.fetch_add(1, Ordering::Release);
            }
        }
        Ok(backing)
    }

    /// Read bytes from materialized shared backing pages at `offset`.
    pub fn read_bytes(&self, offset: usize, dst: &mut [u8]) -> Result<(), ()> {
        if self.is_secret {
            return Err(());
        }
        let total = self.page_count.checked_mul(0x1000).ok_or(())?;
        let end = offset.checked_add(dst.len()).ok_or(())?;
        if end > total {
            return Err(());
        }
        #[cfg(feature = "host_harness")]
        if let Some(ref buf) = self.hosted_buf {
            let guard = buf.lock();
            dst.copy_from_slice(&guard[offset..end]);
            return Ok(());
        }
        let pages = self.pages.lock();
        let mut done = 0usize;
        while done < dst.len() {
            let pos = offset + done;
            let pg_idx = pos / 0x1000;
            let pg_off = pos % 0x1000;
            let chunk = (0x1000 - pg_off).min(dst.len() - done);
            let Some(page) = pages.get(pg_idx).copied().flatten() else {
                return Err(());
            };
            let virt = mm::page_table::phys_to_virt(PhysAddr::new(page.phys_addr as u64));
            // lint-repr-c-copy: allow (reading byte slice from pinned 4 KiB shared frame)
            let src =
                unsafe { core::slice::from_raw_parts(virt.as_ptr::<u8>().add(pg_off), chunk) };
            dst[done..done + chunk].copy_from_slice(src);
            done += chunk;
        }
        Ok(())
    }

    /// Write bytes into materialized shared backing pages at `offset`.
    pub fn write_bytes(&self, offset: usize, src: &[u8]) -> Result<(), ()> {
        if self.is_secret {
            return Err(());
        }
        let total = self.page_count.checked_mul(0x1000).ok_or(())?;
        let end = offset.checked_add(src.len()).ok_or(())?;
        if end > total {
            return Err(());
        }
        #[cfg(feature = "host_harness")]
        if let Some(ref buf) = self.hosted_buf {
            let mut guard = buf.lock();
            guard[offset..end].copy_from_slice(src);
            return Ok(());
        }
        let pages = self.pages.lock();
        let mut done = 0usize;
        while done < src.len() {
            let pos = offset + done;
            let pg_idx = pos / 0x1000;
            let pg_off = pos % 0x1000;
            let chunk = (0x1000 - pg_off).min(src.len() - done);
            let Some(page) = pages.get(pg_idx).copied().flatten() else {
                return Err(());
            };
            let virt = mm::page_table::phys_to_virt(PhysAddr::new(page.phys_addr as u64));
            // lint-repr-c-copy: allow (writing byte slice into pinned 4 KiB shared frame)
            let dst = unsafe {
                core::slice::from_raw_parts_mut(virt.as_mut_ptr::<u8>().add(pg_off), chunk)
            };
            dst.copy_from_slice(&src[done..done + chunk]);
            done += chunk;
        }
        Ok(())
    }

    /// Atomic Acquire load of a 4-byte aligned `u32` inside shared backing pages.
    pub fn load_u32_acquire(&self, offset: usize) -> Option<u32> {
        if self.is_secret || (offset & 3) != 0 {
            return None;
        }
        let total = self.page_count.checked_mul(0x1000)?;
        if offset.checked_add(4)? > total {
            return None;
        }
        #[cfg(feature = "host_harness")]
        if let Some(ref buf) = self.hosted_buf {
            let guard = buf.lock();
            return Some(u32::from_ne_bytes(
                guard[offset..offset + 4].try_into().ok()?,
            ));
        }
        let pages = self.pages.lock();
        let page = pages.get(offset / 0x1000).copied().flatten()?;
        let virt = mm::page_table::phys_to_virt(PhysAddr::new(page.phys_addr as u64));
        let ptr = unsafe { virt.as_ptr::<u8>().add(offset % 0x1000).cast::<AtomicU32>() };
        Some(unsafe { (*ptr).load(Ordering::Acquire) })
    }

    /// Snapshot immutable direct-map virtual addresses of all eagerly materialized
    /// pages into `out` (used by lock-free IRQ-safe `perf_event` ring buffer writers).
    pub fn snapshot_direct_map_vas(&self, out: &mut [usize]) -> Result<usize, ()> {
        if self.is_secret {
            return Err(());
        }
        let pages = self.pages.lock();
        if pages.len() > out.len() {
            return Err(());
        }
        for (i, slot) in pages.iter().enumerate() {
            let page = slot.ok_or(())?;
            let virt = mm::page_table::phys_to_virt(PhysAddr::new(page.phys_addr as u64));
            out[i] = virt.as_u64() as usize;
        }
        Ok(pages.len())
    }

    /// Zero materialized pages in `[start_page, start_page + count)` in place (`MADV_REMOVE`).
    pub fn zero_page_range(
        &self,
        start_page: usize,
        count: usize,
    ) -> Result<(), crate::syscall::SyscallError> {
        const CHUNK_PAGES: usize = 16;
        if self.is_secret {
            return Err(crate::syscall::SyscallError::EINVAL);
        }
        let end_page = start_page
            .checked_add(count)
            .filter(|&e| e <= self.page_count)
            .ok_or(crate::syscall::SyscallError::EINVAL)?;
        let mut cursor = start_page;
        while cursor < end_page {
            let chunk_end = (cursor + CHUNK_PAGES).min(end_page);
            let pages = self.pages.lock();
            for pg_idx in cursor..chunk_end {
                if let Some(page) = pages.get(pg_idx).copied().flatten() {
                    let virt = mm::page_table::phys_to_virt(PhysAddr::new(page.phys_addr as u64));
                    unsafe {
                        core::ptr::write_bytes(virt.as_mut_ptr::<u8>(), 0, 0x1000);
                    }
                }
            }
            drop(pages);
            cursor = chunk_end;
        }
        Ok(())
    }

    /// Atomic Release store of a 4-byte aligned `u32` inside shared backing pages.
    pub fn store_u32_release(&self, offset: usize, val: u32) -> bool {
        if self.is_secret || (offset & 3) != 0 {
            return false;
        }
        let Some(total) = self.page_count.checked_mul(0x1000) else {
            return false;
        };
        if offset.checked_add(4).is_none_or(|e| e > total) {
            return false;
        }
        #[cfg(feature = "host_harness")]
        if let Some(ref buf) = self.hosted_buf {
            let mut guard = buf.lock();
            guard[offset..offset + 4].copy_from_slice(&val.to_ne_bytes());
            return true;
        }
        let pages = self.pages.lock();
        let Some(page) = pages.get(offset / 0x1000).copied().flatten() else {
            return false;
        };
        let virt = mm::page_table::phys_to_virt(PhysAddr::new(page.phys_addr as u64));
        let ptr = unsafe { virt.as_ptr::<u8>().add(offset % 0x1000).cast::<AtomicU32>() };
        unsafe { (*ptr).store(val, Ordering::Release) };
        true
    }
}

impl Drop for SharedAnonPages {
    fn drop(&mut self) {
        unregister_shared_anon_for_cgroup_reparent(self.registry_slot.load(Ordering::Acquire));
        if self.is_secret {
            ACTIVE_SECRETMEM_COUNT.fetch_sub(1, Ordering::AcqRel);
        }
        // All PTE references must have been removed before this Arc reaches
        // zero.  Release the region pin and the first-toucher cgroup charge
        // for each materialized page; invalid metadata fails leak-safe.
        #[cfg(feature = "syscall_test")]
        let release_epoch = shared_release_test::begin(self as *const Self as usize);
        #[cfg(feature = "syscall_test")]
        let (mut released, mut freed) = (0usize, 0usize);
        let mut allocator = FrameAllocator::new();
        if self.is_secret {
            // Batch secretmem direct-map remap + TLB shootdown in bounded chunks so
            // freeing a 64 MiB secret region issues ~128 flushes instead of 16,384,
            // scrubbing and freeing frames strictly AFTER each batch flush completes.
            // Never call `cond_resched()` inside `Drop` because arbitrary drop paths
            // cannot prove zero spinlocks are held; explicit preemptible callers run
            // `drain_secret_pages(true)` beforehand so `Drop` observes empty slots.
            #[cfg(feature = "syscall_test")]
            {
                const CHUNK: usize = mm::page_table::SECRETMEM_DIRECT_MAP_CHUNK_PAGES;
                let mut cursor = 0usize;
                while cursor < self.page_count {
                    let chunk_end = (cursor + CHUNK).min(self.page_count);
                    let mut phys_batch = [PhysAddr::new(0); CHUNK];
                    let mut mask_batch = [0u8; CHUNK];
                    let mut batch_len = 0usize;
                    {
                        let mut pages = self.pages.lock();
                        for slot in pages[cursor..chunk_end].iter_mut() {
                            let Some(page) = slot.take() else { continue };
                            let did_free = PAGE_REF_COUNT
                                .release(page.phys_addr)
                                .should_free_unmapped();
                            if did_free {
                                phys_batch[batch_len] = PhysAddr::new(page.phys_addr as u64);
                                mask_batch[batch_len] = page.secret_aliases;
                                batch_len += 1;
                            }
                            if !page.is_alias {
                                crate::cgroup::uncharge_memory(page.owner, 0x1000);
                            }
                            if let Some(epoch) = release_epoch {
                                released += 1;
                                freed += usize::from(did_free);
                                if released == 1 {
                                    shared_release_test::midpoint(epoch, did_free);
                                }
                            }
                        }
                    }
                    if batch_len > 0 {
                        let mut ok_batch = [false; CHUNK];
                        let restored = mm::page_table::remap_direct_map_pages(
                            &phys_batch[..batch_len],
                            &mask_batch[..batch_len],
                            &mut ok_batch[..batch_len],
                        );
                        if restored > 0 {
                            for i in 0..batch_len {
                                if !ok_batch[i] {
                                    continue;
                                }
                                #[cfg(target_os = "none")]
                                unsafe {
                                    let ptr = mm::page_table::phys_to_virt(phys_batch[i])
                                        .as_mut_ptr::<u8>();
                                    for off in 0..4096usize {
                                        core::ptr::write_volatile(ptr.add(off), 0);
                                    }
                                }
                            }
                            #[cfg(target_os = "none")]
                            core::sync::atomic::compiler_fence(Ordering::SeqCst);
                            for i in 0..batch_len {
                                if ok_batch[i] {
                                    allocator.deallocate_frame(PhysFrame::containing_address(
                                        phys_batch[i],
                                    ));
                                }
                            }
                        }
                    }
                    cursor = chunk_end;
                }
            }
            #[cfg(not(feature = "syscall_test"))]
            {
                let _ = &mut allocator;
                self.drain_secret_pages(false);
            }
        } else {
            let mut pages = self.pages.lock();
            for slot in pages.iter_mut() {
                let Some(page) = slot.take() else { continue };
                let did_free = PAGE_REF_COUNT
                    .release(page.phys_addr)
                    .should_free_unmapped();
                if did_free {
                    let frame = PhysFrame::containing_address(PhysAddr::new(page.phys_addr as u64));
                    allocator.deallocate_frame(frame);
                }
                if !page.is_alias {
                    crate::cgroup::uncharge_memory(page.owner, 0x1000);
                }
                #[cfg(feature = "syscall_test")]
                if let Some(epoch) = release_epoch {
                    released += 1;
                    freed += usize::from(did_free);
                    if released == 1 {
                        shared_release_test::midpoint(epoch, did_free);
                    }
                }
            }
        }
        #[cfg(feature = "syscall_test")]
        if let Some(epoch) = release_epoch {
            shared_release_test::complete(epoch, freed);
        }
    }
}

/// Clone shared-anonymous region metadata for a forked child address space.
///
/// Every region gets its own `SharedAnonRegion` handle (via `try_clone_for_fork`)
/// so per-mapping `prot` updates (`mprotect`) stay isolated between parent and
/// child while sharing the same underlying `SharedAnonPages` backing.
fn clone_shared_regions_for_fork(
    parent_mm: &crate::process::MmState,
    max_maps: usize,
    has_madv_flags: bool,
) -> Result<mm::AdmittedMap<usize, Arc<SharedAnonRegion>>, ForkError> {
    let mut child_shared_regions = mm::AdmittedMap::new(mm::HeapClass::CoreProcess);
    if parent_mm.shared_regions.len() > max_maps {
        return Err(ForkError::MemoryAllocationFailed);
    }
    if child_shared_regions
        .try_reserve(parent_mm.shared_regions.len())
        .is_err()
    {
        return Err(ForkError::MemoryAllocationFailed);
    }
    for (&base, region) in parent_mm.shared_regions.iter() {
        if has_madv_flags
            && (parent_mm.query_madv_flags(base) & crate::process::VMA_MADV_DONTFORK) != 0
        {
            continue;
        }
        let child_region = region
            .try_clone_for_fork()
            .map_err(|_| ForkError::MemoryAllocationFailed)?;
        if child_shared_regions.try_insert(base, child_region).is_err() {
            return Err(ForkError::MemoryAllocationFailed);
        }
    }
    Ok(child_shared_regions)
}

/// Shared-anonymous region metadata.  The inner lock is acquired with
/// `try_lock` by the page-fault path and is never taken under PT_LOCK by
/// teardown.  The retained heap charges keep metadata admission symmetric with
/// the existing VMA maps.
/// RAII SysV SHM detach guard embedded in [`SharedAnonRegion`] so the region
/// itself has no custom `Drop` impl and callers can move `backing` out for
/// atomic `Arc::into_inner` preemptible teardown.
#[derive(Debug)]
struct ShmDetachGuard(Option<i32>);

impl Drop for ShmDetachGuard {
    fn drop(&mut self) {
        if let Some(shm_id) = self.0 {
            crate::ipc_sysv::shm_on_detach(shm_id);
        }
    }
}

#[derive(Debug)]
pub struct SharedAnonRegion {
    pub base: usize,
    pub page_count: usize,
    pub page_offset: usize,
    prot: core::sync::atomic::AtomicI32,
    /// Immutable upper bound on `mprotect` permissions (e.g., SysV `shmat`
    /// attachment grants, read-only BPF ring-buffer pages, `memfd_secret` and
    /// `perf_event` non-executable rings). Ordinary anonymous `MAP_SHARED`
    /// mappings have `None`.
    max_prot: Option<i32>,
    backing: Arc<SharedAnonPages>,
    /// Set for SysV SHM attachments (`shmat`); `_shm_detach` calls `shm_on_detach` on drop.
    pub shm_id: Option<i32>,
    _shm_detach: ShmDetachGuard,
}

impl SharedAnonRegion {
    #[inline]
    pub fn backing_futex_space_id(&self) -> usize {
        self.backing.futex_space_id()
    }

    #[inline]
    pub fn prot(&self) -> i32 {
        self.prot.load(Ordering::Acquire)
    }

    #[inline]
    pub fn allows_prot(&self, prot: i32) -> bool {
        self.max_prot.is_none_or(|grant| prot & !grant == 0)
    }

    #[inline]
    pub fn set_prot(&self, prot: i32) {
        debug_assert!(self.allows_prot(prot));
        self.prot.store(prot, Ordering::Release);
    }

    /// Split a sub-slice of a non-SHM shared anonymous region, sharing the same
    /// underlying [`SharedAnonPages`] backing and preserving any `max_prot` cap.
    pub fn try_slice(
        &self,
        base: usize,
        rel_page_offset: usize,
        page_count: usize,
    ) -> Result<Arc<Self>, ()> {
        if self.shm_id.is_some() {
            return Err(());
        }
        let abs_offset = self.page_offset.checked_add(rel_page_offset).ok_or(())?;
        Self::try_new_from_backing_slice_with_max_prot(
            base,
            abs_offset,
            page_count,
            self.prot(),
            self.max_prot,
            Arc::clone(&self.backing),
            None,
        )
    }
    pub fn try_new(base: usize, length: usize, prot: i32) -> Result<Arc<Self>, ()> {
        let backing = SharedAnonPages::try_new(length)?;
        Self::try_new_from_backing(base, prot, backing, None)
    }

    pub fn try_new_from_backing(
        base: usize,
        prot: i32,
        backing: Arc<SharedAnonPages>,
        shm_id: Option<i32>,
    ) -> Result<Arc<Self>, ()> {
        let page_count = backing.page_count();
        Self::try_new_from_backing_slice(base, 0, page_count, prot, backing, shm_id)
    }

    pub fn try_new_from_backing_slice(
        base: usize,
        page_offset: usize,
        page_count: usize,
        prot: i32,
        backing: Arc<SharedAnonPages>,
        shm_id: Option<i32>,
    ) -> Result<Arc<Self>, ()> {
        Self::try_new_from_backing_slice_with_max_prot(
            base,
            page_offset,
            page_count,
            prot,
            shm_id.map(|_| prot),
            backing,
            shm_id,
        )
    }

    pub fn try_new_from_backing_slice_with_max_prot(
        base: usize,
        page_offset: usize,
        page_count: usize,
        prot: i32,
        max_prot: Option<i32>,
        backing: Arc<SharedAnonPages>,
        shm_id: Option<i32>,
    ) -> Result<Arc<Self>, ()> {
        if page_count == 0
            || page_offset
                .checked_add(page_count)
                .is_none_or(|e| e > backing.page_count())
        {
            return Err(());
        }
        let effective_max_prot = match (max_prot, shm_id.map(|_| prot)) {
            (Some(a), Some(b)) => Some(a & b),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        Arc::try_new(Self {
            base,
            page_count,
            page_offset,
            prot: core::sync::atomic::AtomicI32::new(prot),
            max_prot: effective_max_prot,
            backing,
            shm_id,
            _shm_detach: ShmDetachGuard(shm_id),
        })
        .map_err(|_| ())
    }

    /// Create a distinct attachment handle for a forked child address space so
    /// SysV `shm_nattch` tracks each address space accurately and rolls back
    /// automatically if `fork()` fails before installing the child.
    pub fn try_clone_for_fork(&self) -> Result<Arc<Self>, ()> {
        let cloned = Arc::try_new(Self {
            base: self.base,
            page_count: self.page_count,
            page_offset: self.page_offset,
            prot: core::sync::atomic::AtomicI32::new(self.prot()),
            max_prot: self.max_prot,
            backing: Arc::clone(&self.backing),
            shm_id: self.shm_id,
            _shm_detach: ShmDetachGuard(self.shm_id),
        })
        .map_err(|_| ())?;
        if let Some(id) = self.shm_id {
            crate::ipc_sysv::shm_on_fork_attach(id);
        }
        Ok(cloned)
    }

    /// Zero all materialized backing pages overlapping `[va_start, va_end)` (`MADV_REMOVE`).
    pub fn zero_va_range(
        &self,
        va_start: usize,
        va_end: usize,
    ) -> Result<(), crate::syscall::SyscallError> {
        let region_end = self
            .base
            .saturating_add(self.page_count.saturating_mul(0x1000));
        let lo = va_start.max(self.base);
        let hi = va_end.min(region_end);
        if lo >= hi {
            return Ok(());
        }
        let rel_start = (lo - self.base) / 0x1000;
        let rel_count = (hi - lo) / 0x1000;
        self.backing
            .zero_page_range(self.page_offset.saturating_add(rel_start), rel_count)
    }

    #[inline]
    pub fn is_secret(&self) -> bool {
        self.backing.is_secret()
    }

    /// If this region is uniquely owned (`Arc::strong_count(self) == 1`) and its
    /// secret backing is charged to `counter`, return
    /// `Some((backing_identity, backing_strong_count, charge_bytes))` so
    /// `MAP_FIXED` displacement can credit a backing once when the displaced
    /// regions collectively hold all remaining strong references.
    #[inline]
    pub(crate) fn displaced_secret_memlock_info(
        self: &Arc<Self>,
        counter: &Arc<core::sync::atomic::AtomicU64>,
    ) -> Option<(usize, usize, u64)> {
        if !self.backing.is_secret() || Arc::strong_count(self) != 1 {
            return None;
        }
        let bytes = self.backing.memlock_bytes_for_counter(counter);
        if bytes == 0 {
            return None;
        }
        Some((
            Arc::as_ptr(&self.backing) as usize,
            Arc::strong_count(&self.backing),
            bytes,
        ))
    }

    /// Preemptible teardown helper for callers holding zero spinlocks (e.g.
    /// `sys_munmap` / `MAP_FIXED` eviction): atomically acquires exclusive
    /// ownership of the secret backing via `Arc::into_inner` (preventing any
    /// concurrent `Weak::upgrade` from cgroup reparenting) before draining its
    /// frames with `cond_resched()` between chunks.
    pub(crate) fn drop_preemptible(region: Arc<Self>) {
        if let Some(inner) = Arc::into_inner(region) {
            let SharedAnonRegion {
                backing,
                _shm_detach,
                ..
            } = inner;
            drop(_shm_detach);
            if backing.is_secret() {
                if let Some(pages) = Arc::into_inner(backing) {
                    pages.drain_secret_pages(true);
                    drop(pages);
                }
            }
        }
    }

    #[inline]
    pub fn backing_identity(&self) -> usize {
        Arc::as_ptr(&self.backing) as usize
    }

    #[inline]
    pub fn slot(&self, index: usize) -> Option<SharedPage> {
        if index >= self.page_count {
            return None;
        }
        self.backing
            .pages
            .try_lock()?
            .get(self.page_offset.checked_add(index)?)
            .copied()
            .flatten()
    }

    #[inline]
    pub fn with_slots_ref_try<T>(&self, f: impl FnOnce(&[Option<SharedPage>]) -> T) -> Option<T> {
        let pages = self.backing.pages.try_lock()?;
        let end = self.page_offset.checked_add(self.page_count)?;
        let slice = pages.get(self.page_offset..end)?;
        Some(f(slice))
    }

    #[inline]
    pub fn with_slot_ref<T>(&self, index: usize, f: impl FnOnce(Option<SharedPage>) -> T) -> T {
        let pages = self.backing.pages.lock();
        let slot = self
            .page_offset
            .checked_add(index)
            .filter(|&abs| index < self.page_count && abs < pages.len())
            .and_then(|abs| pages[abs]);
        f(slot)
    }

    #[inline]
    pub fn with_slot_mut_try<T>(
        &self,
        index: usize,
        f: impl FnOnce(&mut Option<SharedPage>) -> T,
    ) -> Option<T> {
        if index >= self.page_count {
            return None;
        }
        let abs = self.page_offset.checked_add(index)?;
        let mut pages = self.backing.pages.try_lock()?;
        let slot = pages.get_mut(abs)?;
        let was_some = slot.is_some();
        let out = f(slot);
        let now_some = slot.is_some();
        if !was_some && now_some {
            // Bounded by `page_count <= 1 << 20`.
            // lint-fetch-add: allow
            self.backing.resident_count.fetch_add(1, Ordering::Release);
        } else if was_some && !now_some {
            self.backing.resident_count.fetch_sub(1, Ordering::Release);
        }
        Some(out)
    }

    #[inline]
    pub fn with_slot_mut<T>(
        &self,
        index: usize,
        f: impl FnOnce(&mut Option<SharedPage>) -> T,
    ) -> T {
        assert!(index < self.page_count, "SharedAnonRegion slot index OOB");
        let abs = self
            .page_offset
            .checked_add(index)
            .expect("SharedAnonRegion slot offset overflow");
        let mut pages = self.backing.pages.lock();
        let slot = &mut pages[abs];
        let was_some = slot.is_some();
        let out = f(slot);
        let now_some = slot.is_some();
        if !was_some && now_some {
            // Bounded by `page_count <= 1 << 20`.
            // lint-fetch-add: allow
            self.backing.resident_count.fetch_add(1, Ordering::Release);
        } else if was_some && !now_some {
            self.backing.resident_count.fetch_sub(1, Ordering::Release);
        }
        out
    }

    pub fn resident_pages(&self) -> usize {
        self.backing.resident_pages()
    }

    /// Like `resident_pages`, this counts the whole backing even for a slice.
    pub(crate) fn backing_page_count(&self) -> usize {
        self.backing.page_count()
    }
}

impl CowPageRelease {
    /// Ordinary unmap/teardown frees both exclusive untracked pages and the last
    /// tracked page. Invalid metadata fails leak-safe rather than risking a UAF.
    #[inline]
    pub const fn should_free_unmapped(self) -> bool {
        matches!(self, Self::Untracked | Self::Last)
    }
}

pub struct PhysicalPageRefCount {
    _fixed_table: (),
}

impl PhysicalPageRefCount {
    pub const fn new() -> Self {
        PhysicalPageRefCount { _fixed_table: () }
    }

    #[inline]
    fn slot(phys_addr: usize) -> Option<&'static AtomicU32> {
        if phys_addr & 0xfff != 0 {
            return None;
        }
        // O(zones) lookup into boot-reserved frame-backed tables.
        mm::memory::cow_refcount_slot_for_phys(phys_addr as u64)
    }

    #[inline]
    fn slot_with_zone0(
        phys_addr: usize,
        zone0: Option<mm::memory::CowZone0Snapshot>,
    ) -> Option<&'static AtomicU32> {
        if let Some(z0) = zone0 {
            z0.slot_for_phys(phys_addr as u64)
        } else {
            Self::slot(phys_addr)
        }
    }

    /// Atomically add this fork's exact mapping delta to one frame.
    fn stage_slot(slot: &AtomicU32, flags: PageTableFlags) -> Result<u32, ForkError> {
        if !flags.contains(PageTableFlags::USER_ACCESSIBLE) {
            return Ok(0);
        }
        if flags.contains(PageTableFlags::HUGE_PAGE) {
            return Err(ForkError::PageTableCopyFailed);
        }
        let write_cow = flags.contains(cow_flag());
        let readonly_cow = flags.contains(cow_readonly_flag());
        if (write_cow && readonly_cow)
            || ((write_cow || readonly_cow) && flags.contains(PageTableFlags::WRITABLE))
        {
            return Err(ForkError::PageTableCopyFailed);
        }

        let mut old = slot.load(Ordering::Acquire);
        loop {
            if old == COW_UNIQUE_CLAIMED {
                return Err(ForkError::PageTableCopyFailed);
            }
            let delta = if old == 0 {
                // A COW marker proves the parent was already tracked. Losing
                // that metadata cannot be repaired from one PTE; fail leak-safe.
                if write_cow || readonly_cow {
                    return Err(ForkError::PageTableCopyFailed);
                }
                2 // materialize the existing parent plus the new child
            } else {
                // Every successfully cloned user leaf is COW-marked below.
                // A tracked non-COW state is contradictory (or an alias the
                // current metadata cannot count safely), so do not guess.
                if !write_cow && !readonly_cow {
                    return Err(ForkError::PageTableCopyFailed);
                }
                1 // the tracked parent exists; add only the new child
            };
            let new = old
                .checked_add(delta)
                .ok_or(ForkError::PageTableCopyFailed)?;
            if new == COW_UNIQUE_CLAIMED {
                return Err(ForkError::PageTableCopyFailed);
            }
            match slot.compare_exchange_weak(old, new, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Ok(delta),
                Err(actual) => old = actual,
            }
        }
    }

    /// Add one mapping reference to an already-admitted shared-anonymous
    /// frame. Unlike the private COW path, a shared leaf remains writable and
    /// therefore must not carry either software COW marker.
    fn stage_shared_slot(slot: &AtomicU32) -> Result<u32, ForkError> {
        let mut old = slot.load(Ordering::Acquire);
        loop {
            if old == 0 || old == COW_UNIQUE_CLAIMED {
                return Err(ForkError::PageTableCopyFailed);
            }
            let new = old
                .checked_add(1)
                .filter(|value| *value != COW_UNIQUE_CLAIMED)
                .ok_or(ForkError::PageTableCopyFailed)?;
            match slot.compare_exchange_weak(old, new, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Ok(1),
                Err(actual) => old = actual,
            }
        }
    }

    /// Admit the first mapping reference for a newly allocated shared frame.
    /// The transition is only valid from the untracked zero state; reusing a
    /// non-zero or claimed slot would make ownership ambiguous and is rejected.
    pub fn track_shared_frame(&self, phys_addr: usize) -> Result<(), ForkError> {
        let Some(slot) = Self::slot(phys_addr) else {
            return Err(ForkError::PageTableCopyFailed);
        };
        slot.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
            .map_err(|_| ForkError::PageTableCopyFailed)
    }

    /// Current reference count for `phys_addr` (0 if untracked or out of range).
    #[inline]
    pub fn count(&self, phys_addr: usize) -> u32 {
        Self::slot(phys_addr)
            .map(|slot| slot.load(Ordering::Acquire))
            .unwrap_or(0)
    }

    /// Acquire one additional PTE reference for a shared-anonymous frame.
    /// Shared frames are never converted to COW, so this operation accepts any
    /// positive tracked count (including a region-only count of one) and rejects
    /// the transient unique-claim sentinel or overflow.
    pub fn acquire_shared_mapping(&self, phys_addr: usize) -> Result<(), ForkError> {
        let Some(slot) = Self::slot(phys_addr) else {
            return Err(ForkError::PageTableCopyFailed);
        };
        let mut old = slot.load(Ordering::Acquire);
        loop {
            if old == 0 || old == COW_UNIQUE_CLAIMED {
                return Err(ForkError::PageTableCopyFailed);
            }
            let new = old
                .checked_add(1)
                .filter(|value| *value != COW_UNIQUE_CLAIMED)
                .ok_or(ForkError::PageTableCopyFailed)?;
            match slot.compare_exchange_weak(old, new, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Ok(()),
                Err(actual) => old = actual,
            }
        }
    }

    /// Atomically add one external owner pin (+1) and one PTE mapping
    /// reference (+1) for a page-cache frame mapped via `MAP_SHARED`.
    ///
    /// Unlike `track_shared_frame`, multiple independent processes may map the
    /// same `PageCacheEntry` concurrently, so `old` may be `0` or any positive
    /// count (never `COW_UNIQUE_CLAIMED`). Because every `SharedFilePages`
    /// holds its owner pin until AFTER all PTEs of its VMA(s) are detached,
    /// `sys_munmap` / `free_process_resources` never observe `1 -> 0` and never
    /// free a `PageCacheEntry`-owned physical frame.
    pub fn acquire_external_shared_pair(&self, phys_addr: usize) -> Result<(), ForkError> {
        let Some(slot) = Self::slot(phys_addr) else {
            return Err(ForkError::PageTableCopyFailed);
        };
        let mut old = slot.load(Ordering::Acquire);
        loop {
            if old == COW_UNIQUE_CLAIMED {
                return Err(ForkError::PageTableCopyFailed);
            }
            let new = old
                .checked_add(2)
                .filter(|value| *value != COW_UNIQUE_CLAIMED)
                .ok_or(ForkError::PageTableCopyFailed)?;
            match slot.compare_exchange_weak(old, new, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Ok(()),
                Err(actual) => old = actual,
            }
        }
    }

    fn rollback_slot(slot: &AtomicU32, delta: u32) {
        let mut current = slot.load(Ordering::Acquire);
        loop {
            let Some(new) = current.checked_sub(delta) else {
                debug_assert!(false, "staged COW refcount rollback underflow");
                return;
            };
            match slot.compare_exchange_weak(current, new, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }

    fn release_slot(slot: &AtomicU32) -> CowPageRelease {
        let mut old = slot.load(Ordering::Acquire);
        loop {
            if old == COW_UNIQUE_CLAIMED {
                return CowPageRelease::Invalid;
            }
            if old == 0 {
                return CowPageRelease::Untracked;
            }
            let new = old - 1;
            match slot.compare_exchange_weak(old, new, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) if new == 0 => return CowPageRelease::Last,
                Ok(_) => return CowPageRelease::Remaining(new),
                Err(actual) => old = actual,
            }
        }
    }

    /// Atomically consume the final tracking reference.  PT_LOCK prevents a
    /// concurrent fork from adding a mapping while the caller updates its PTE;
    /// teardown may only move a shared count downward, which is safely retried.
    fn claim_unique_slot(slot: &AtomicU32) -> CowUniqueClaim {
        let mut current = slot.load(Ordering::Acquire);
        loop {
            match current {
                0 => return CowUniqueClaim::Invalid,
                1 => match slot.compare_exchange_weak(
                    1,
                    COW_UNIQUE_CLAIMED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return CowUniqueClaim::Claimed,
                    Err(actual) => current = actual,
                },
                _ => return CowUniqueClaim::Shared,
            }
        }
    }

    pub(crate) fn claim_unique(&self, phys_addr: usize) -> CowUniqueClaim {
        match Self::slot(phys_addr) {
            Some(slot) => Self::claim_unique_slot(slot),
            None => CowUniqueClaim::Invalid,
        }
    }

    /// Returns `true` when `phys_addr` is mapped exclusively by a single owner
    /// (either untracked `0` or sole remaining tracked reference `1`).
    pub fn is_sole_owner(&self, phys_addr: usize) -> bool {
        match Self::slot(phys_addr) {
            Some(slot) => {
                let v = slot.load(Ordering::Acquire);
                v == 0 || v == 1
            }
            None => false,
        }
    }

    /// Undo a unique claim if the in-place PTE flag update unexpectedly fails.
    /// Failure indicates metadata corruption; the caller remains fail-closed.
    pub(crate) fn restore_unique_claim(&self, phys_addr: usize) -> bool {
        let Some(slot) = Self::slot(phys_addr) else {
            return false;
        };
        slot.compare_exchange(COW_UNIQUE_CLAIMED, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    pub(crate) fn finish_unique_claim(&self, phys_addr: usize) -> bool {
        let Some(slot) = Self::slot(phys_addr) else {
            return false;
        };
        slot.compare_exchange(COW_UNIQUE_CLAIMED, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// Fallibly stage every refcount delta required by a COW clone.
    ///
    /// The caller holds PT_LOCK, so the leaf plan is stable. Each checked atomic
    /// delta is recorded in its leaf; any failure rolls back the staged prefix
    /// before a parent PTE has been changed.
    fn stage_clone_refs(&self, plan: &mut CowClonePlan) -> Result<(), ForkError> {
        let leaves = &mut plan.leaf_updates;
        let zone0 = mm::memory::cow_zone0_snapshot();
        let len = leaves.len();

        for index in 0..len {
            // Prefetch the scattered PAGE_REF_COUNT slot 4 leaves ahead so
            // L2/DRAM cache misses overlap across consecutive atomic updates.
            #[cfg(target_arch = "x86_64")]
            if index + 4 < len {
                let pf_phys = leaves.get(index + 4).phys_addr.as_u64() as usize;
                if let Some(pf_slot) = Self::slot_with_zone0(pf_phys, zone0) {
                    unsafe {
                        core::arch::x86_64::_mm_prefetch(
                            (pf_slot as *const AtomicU32).cast::<i8>(),
                            core::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                }
            }

            let (phys_addr, flags, shared, mmio, is_huge_2m) = {
                let leaf = leaves.get(index);
                debug_assert_eq!(leaf.ref_delta, 0);
                (
                    leaf.phys_addr.as_u64() as usize,
                    leaf.original_flags,
                    leaf.shared,
                    leaf.mmio,
                    leaf.is_huge_2m,
                )
            };

            // Supervisor identity-map leaves are copied unchanged. Only actual
            // user mappings consume COW references or become write-protected.
            if !flags.contains(PageTableFlags::USER_ACCESSIBLE) {
                continue;
            }

            if is_huge_2m {
                let base_phys = phys_addr & !(mm::HUGE_PAGE_2M_SIZE - 1);
                let subpage_flags = flags.difference(PageTableFlags::HUGE_PAGE);
                let mut staged_delta = 0u32;
                let mut failed_sub: Option<(usize, ForkError)> = None;
                for sub in 0..mm::HUGE_PAGE_2M_PAGES {
                    let sub_phys = base_phys + sub * 4096;
                    let Some(slot) = Self::slot_with_zone0(sub_phys, zone0) else {
                        failed_sub = Some((sub, ForkError::PageTableCopyFailed));
                        break;
                    };
                    let res = if shared {
                        Self::stage_shared_slot(slot)
                    } else {
                        Self::stage_slot(slot, subpage_flags)
                    };
                    match res {
                        Ok(d) => {
                            if sub == 0 {
                                staged_delta = d;
                            } else if d != staged_delta {
                                // Roll back current subpage and abort on inconsistent
                                // per-subpage refcount state.
                                Self::rollback_slot(slot, d);
                                failed_sub = Some((sub, ForkError::PageTableCopyFailed));
                                break;
                            }
                        }
                        Err(err) => {
                            failed_sub = Some((sub, err));
                            break;
                        }
                    }
                }
                if let Some((completed, err)) = failed_sub {
                    for sub in (0..completed).rev() {
                        if let Some(slot) = Self::slot_with_zone0(base_phys + sub * 4096, zone0) {
                            Self::rollback_slot(slot, staged_delta);
                        }
                    }
                    self.rollback_clone_refs_prefix(leaves, index);
                    return Err(err);
                }
                leaves.get_mut(index).ref_delta = staged_delta;
            } else {
                if shared && mmio {
                    // Verified device MMIO mapping from parent_mm.file_regions (e.g.
                    // /dev/fb0 GOP VRAM, whether outside RAM or inside a reserved RAM
                    // zone): shared across fork without buddy refcounts.
                    leaves.get_mut(index).ref_delta = 0;
                    continue;
                }
                let Some(slot) = Self::slot_with_zone0(phys_addr, zone0) else {
                    self.rollback_clone_refs_prefix(leaves, index);
                    return Err(ForkError::PageTableCopyFailed);
                };
                let delta = match if shared {
                    Self::stage_shared_slot(slot)
                } else {
                    Self::stage_slot(slot, flags)
                } {
                    Ok(delta) => delta,
                    Err(error) => {
                        self.rollback_clone_refs_prefix(leaves, index);
                        return Err(error);
                    }
                };
                leaves.get_mut(index).ref_delta = delta;
            }
        }

        Ok(())
    }

    /// Undo a staged prefix without allocation or lookup-container mutation.
    fn rollback_clone_refs_prefix(&self, leaves: &mut InlineLeafUpdates, count: usize) {
        leaves.for_each_rev_mut_prefix(count, |leaf| {
            let delta = core::mem::replace(&mut leaf.ref_delta, 0);
            if delta == 0 {
                return;
            }

            if leaf.is_huge_2m {
                let base_phys = (leaf.phys_addr.as_u64() as usize) & !(mm::HUGE_PAGE_2M_SIZE - 1);
                for sub in (0..mm::HUGE_PAGE_2M_PAGES).rev() {
                    let Some(slot) = Self::slot(base_phys + sub * 4096) else {
                        debug_assert!(
                            false,
                            "staged huge COW refcount address left managed window"
                        );
                        continue;
                    };
                    Self::rollback_slot(slot, delta);
                }
            } else {
                let phys_addr = leaf.phys_addr.as_u64() as usize;
                let Some(slot) = Self::slot(phys_addr) else {
                    debug_assert!(false, "staged COW refcount address left managed window");
                    return;
                };
                Self::rollback_slot(slot, delta);
            }
        });
    }

    /// Atomically remove one mapping reference. Zero is a stable table value,
    /// so no allocation, removal, cleanup scan, or split get/decrement race exists.
    pub fn release(&self, phys_addr: usize) -> CowPageRelease {
        match Self::slot(phys_addr) {
            Some(slot) => Self::release_slot(slot),
            None => CowPageRelease::Invalid,
        }
    }

    /// Batch-walk variant of [`release`] using a pre-snapshotted zone-0 descriptor.
    #[inline]
    pub fn release_with_zone0(
        &self,
        phys_addr: usize,
        zone0: Option<mm::memory::CowZone0Snapshot>,
    ) -> CowPageRelease {
        match Self::slot_with_zone0(phys_addr, zone0) {
            Some(slot) => Self::release_slot(slot),
            None => CowPageRelease::Invalid,
        }
    }
}

/// 全局物理页引用计数器
pub static PAGE_REF_COUNT: PhysicalPageRefCount = PhysicalPageRefCount::new();

#[cfg(feature = "syscall_test")]
static FORCE_SHARED_USERCOPY_BUSY: AtomicBool = AtomicBool::new(false);
#[cfg(feature = "syscall_test")]
static FORCED_SHARED_USERCOPY_BUSY_CPU: AtomicU32 = AtomicU32::new(u32::MAX);

/// Arm a one-shot guest oracle that forces the next fresh shared fault from a
/// guarded usercopy path to return Busy. The exception path must retry through
/// IRETQ while IF=0; this is test-only and never changes production behavior.
#[cfg(feature = "syscall_test")]
pub fn arm_shared_fault_busy_usercopy_probe() {
    FORCED_SHARED_USERCOPY_BUSY_CPU.store(u32::MAX, Ordering::Release);
    FORCE_SHARED_USERCOPY_BUSY.store(true, Ordering::Release);
}

/// Return whether the one-shot forced-Busy usercopy probe is still armed.
#[cfg(feature = "syscall_test")]
#[inline]
pub fn is_shared_fault_busy_usercopy_probe_armed() -> bool {
    FORCE_SHARED_USERCOPY_BUSY.load(Ordering::Acquire)
}

/// Consume this CPU's one-shot hit after the shared-fault helper has returned.
/// No logger or blocking lock may be used from the page-fault probe.
#[cfg(feature = "syscall_test")]
pub fn take_shared_fault_busy_usercopy_probe_hit() -> bool {
    FORCED_SHARED_USERCOPY_BUSY_CPU
        .compare_exchange(
            cpu_local::current_cpu_id() as u32,
            u32::MAX,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_ok()
}

// ============================================================================
// COW 辅助函数
// ============================================================================

/// COW 标志位（使用 BIT_9，这是 x86_64 页表中可供软件使用的位）
#[inline]
pub(crate) const fn cow_flag() -> PageTableFlags {
    PageTableFlags::BIT_9
}

/// Shared read-only COW tracking without write entitlement. Unlike BIT_9,
/// write faults and copy-to-user validation must never treat this bit as writable.
#[inline]
pub(crate) const fn cow_readonly_flag() -> PageTableFlags {
    PageTableFlags::BIT_10
}

// ============================================================================
// Z-8 fix: 两阶段 COW 实现
// ============================================================================

/// 记录叶子节点需要应用的 COW 修改
///
/// 存储父 PTE 指针、原始标志和物理地址，用于应用阶段
#[derive(Clone, Copy)]
struct LeafUpdate {
    /// 父进程页表项指针
    entry_ptr: *mut PageTableEntry,
    /// 原始标志
    original_flags: PageTableFlags,
    /// 物理地址
    phys_addr: PhysAddr,
    /// 用户虚拟地址 (for reverse-mapping registration on fork commit)
    virt_addr: usize,
    /// Exact delta already staged in PAGE_REF_COUNT. Zero until
    /// staging succeeds; used to transactionally unwind a failed prefix.
    ref_delta: u32,
    /// shared-anonymous leaves retain their writable flags in both
    /// address spaces and use a mapping-reference increment instead of COW.
    shared: bool,
    /// True iff this leaf belongs to a verified device MMIO mapping in `file_regions`.
    mmio: bool,
    /// True iff this leaf is a 2 MiB PDE huge page covering 512 order-0 subpages.
    is_huge_2m: bool,
}

// Keep `CowClonePlan` compact on the fixed 32 KiB per-task kernel stack
// (`KSTACK_PAGES = 8`): 32 inline leaves (~1.28 KiB) avoid heap allocation on
// small processes while larger forks spill cleanly to `ChunkedLeafUpdates`,
// cutting ~6.4 KiB off `copy_page_table_cow_with_shared_and_pool` vs 192.
// Unoptimized debug builds cap inline capacity to 8 (~320 B).
#[cfg(not(debug_assertions))]
const COW_INLINE_LEAVES: usize = 32;
#[cfg(debug_assertions)]
const COW_INLINE_LEAVES: usize = 8;
const COW_INLINE_TABLES: usize = 16;
const COW_MAX_TARGETED_FLUSH_PAGES: usize = 8;

/// Fixed chunk size for heap-spilled leaf updates (~40 KiB per chunk, order-4 buddy block),
/// preventing large multi-hundred-MiB processes (e.g. Firefox) from exceeding the 4 MiB
/// contiguous buddy `MAX_LARGE_BUDDY_PAGES` ceiling during `fork()`.
const COW_LEAF_CHUNK_LEN: usize = 1024;

struct ChunkedLeafUpdates {
    // Both the directory and each chunk stay charged until rollback or
    // commit has finished consuming the corresponding leaf records.
    chunks: mm::AdmittedVec<mm::AdmittedVec<LeafUpdate>>,
    len: usize,
}

impl ChunkedLeafUpdates {
    fn try_push(&mut self, item: LeafUpdate) -> Result<(), ForkError> {
        let need_chunk = self
            .chunks
            .last()
            .is_none_or(|c| c.len() >= COW_LEAF_CHUNK_LEN);
        if need_chunk {
            if self.chunks.try_reserve(1).is_err() {
                return Err(ForkError::MemoryAllocationFailed);
            }
            let mut chunk = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            chunk
                .try_reserve_exact(COW_LEAF_CHUNK_LEN)
                .map_err(|_| ForkError::MemoryAllocationFailed)?;
            chunk
                .push_reserved(item)
                .map_err(|_| ForkError::MemoryAllocationFailed)?;
            self.chunks
                .push_reserved(chunk)
                .map_err(|_| ForkError::MemoryAllocationFailed)?;
        } else {
            self.chunks
                .last_mut()
                .ok_or(ForkError::MemoryAllocationFailed)?
                .push_reserved(item)
                .map_err(|_| ForkError::MemoryAllocationFailed)?;
        }
        self.len += 1;
        Ok(())
    }
}

/// Small-buffer-optimized leaf ledger: avoids global heap allocator lock
/// acquisitions on small processes (<= `COW_INLINE_LEAVES`) while falling back
/// cleanly to fixed 40 KiB heap chunks for large address spaces (1M+ leaves).
enum InlineLeafUpdates {
    Inline {
        buf: [core::mem::MaybeUninit<LeafUpdate>; COW_INLINE_LEAVES],
        len: usize,
    },
    Heap(ChunkedLeafUpdates),
}

impl InlineLeafUpdates {
    fn new() -> Self {
        Self::Inline {
            buf: [const { core::mem::MaybeUninit::uninit() }; COW_INLINE_LEAVES],
            len: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap(h) => h.len,
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> &LeafUpdate {
        match self {
            Self::Inline { buf, len } => {
                debug_assert!(idx < *len);
                unsafe { buf[idx].assume_init_ref() }
            }
            Self::Heap(h) => &h.chunks[idx / COW_LEAF_CHUNK_LEN][idx % COW_LEAF_CHUNK_LEN],
        }
    }

    #[inline]
    fn get_mut(&mut self, idx: usize) -> &mut LeafUpdate {
        match self {
            Self::Inline { buf, len } => {
                debug_assert!(idx < *len);
                unsafe { buf[idx].assume_init_mut() }
            }
            Self::Heap(h) => &mut h.chunks[idx / COW_LEAF_CHUNK_LEN][idx % COW_LEAF_CHUNK_LEN],
        }
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(&LeafUpdate)) {
        match self {
            Self::Inline { buf, len } => {
                let slice =
                    unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<LeafUpdate>(), *len) };
                for item in slice {
                    f(item);
                }
            }
            Self::Heap(h) => {
                for chunk in &h.chunks {
                    for item in chunk {
                        f(item);
                    }
                }
            }
        }
    }

    #[inline]
    fn for_each_rev_mut_prefix(&mut self, count: usize, mut f: impl FnMut(&mut LeafUpdate)) {
        let n = count.min(self.len());
        match self {
            Self::Inline { buf, .. } => {
                let slice = unsafe {
                    core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<LeafUpdate>(), n)
                };
                for item in slice.iter_mut().rev() {
                    f(item);
                }
            }
            Self::Heap(h) => {
                if n == 0 {
                    return;
                }
                let last_chunk = (n - 1) / COW_LEAF_CHUNK_LEN;
                let last_rem = (n - 1) % COW_LEAF_CHUNK_LEN + 1;
                for item in h.chunks[last_chunk][..last_rem].iter_mut().rev() {
                    f(item);
                }
                for chunk in h.chunks[..last_chunk].iter_mut().rev() {
                    for item in chunk.iter_mut().rev() {
                        f(item);
                    }
                }
            }
        }
    }

    fn try_push(&mut self, item: LeafUpdate) -> Result<(), ForkError> {
        match self {
            Self::Inline { buf, len } => {
                if *len < COW_INLINE_LEAVES {
                    buf[*len].write(item);
                    *len += 1;
                    return Ok(());
                }
                let mut first = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
                if first.try_reserve_exact(COW_LEAF_CHUNK_LEN).is_err() {
                    return Err(ForkError::MemoryAllocationFailed);
                }
                let mut chunks = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
                if chunks.try_reserve(4).is_err() {
                    return Err(ForkError::MemoryAllocationFailed);
                }
                let existing =
                    unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<LeafUpdate>(), *len) };
                first
                    .try_extend_from_slice(existing)
                    .map_err(|_| ForkError::MemoryAllocationFailed)?;
                first
                    .push_reserved(item)
                    .map_err(|_| ForkError::MemoryAllocationFailed)?;
                let new_len = first.len();
                chunks
                    .push_reserved(first)
                    .map_err(|_| ForkError::MemoryAllocationFailed)?;
                *self = Self::Heap(ChunkedLeafUpdates {
                    chunks,
                    len: new_len,
                });
                Ok(())
            }
            Self::Heap(h) => h.try_push(item),
        }
    }
}

/// Small-buffer-optimized rollback ledger for private child intermediate table frames.
enum InlineTableFrames {
    Inline {
        buf: [PhysFrame<Size4KiB>; COW_INLINE_TABLES],
        len: usize,
    },
    Heap(Vec<PhysFrame<Size4KiB>>),
}

impl InlineTableFrames {
    fn new() -> Self {
        Self::Inline {
            buf: [PhysFrame::containing_address(PhysAddr::new(0)); COW_INLINE_TABLES],
            len: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap(v) => v.len(),
        }
    }

    fn try_push(&mut self, frame: PhysFrame<Size4KiB>) -> Result<(), ForkError> {
        match self {
            Self::Inline { buf, len } => {
                if *len < COW_INLINE_TABLES {
                    buf[*len] = frame;
                    *len += 1;
                    return Ok(());
                }
                let mut vec = Vec::new();
                if vec.try_reserve(COW_INLINE_TABLES * 2).is_err() {
                    return Err(ForkError::MemoryAllocationFailed);
                }
                vec.extend_from_slice(&buf[..*len]);
                vec.push(frame);
                *self = Self::Heap(vec);
                Ok(())
            }
            Self::Heap(v) => {
                if v.try_reserve(1).is_err() {
                    return Err(ForkError::MemoryAllocationFailed);
                }
                v.push(frame);
                Ok(())
            }
        }
    }

    fn deallocate_all_rev(&mut self, frame_alloc: &mut FrameAllocator) {
        match self {
            Self::Inline { buf, len } => {
                for frame in buf[..*len].iter().rev().copied() {
                    frame_alloc.deallocate_frame(frame);
                }
                *len = 0;
            }
            Self::Heap(v) => {
                for frame in v.drain(..).rev() {
                    frame_alloc.deallocate_frame(frame);
                }
            }
        }
    }
}

const COW_MAX_FAST_PARENT_UPDATES: usize = 32;

/// 记录 COW 复制计划
///
/// 包含所有叶子修改与需要失效 TLB 的写保护虚拟地址
struct CowClonePlan {
    /// 叶子节点修改列表
    leaf_updates: InlineLeafUpdates,
    /// Virtual addresses of user leaves whose WRITABLE bit transitions 1 -> 0.
    write_protected_addrs: [VirtAddr; COW_MAX_TARGETED_FLUSH_PAGES],
    /// Total count of leaves whose WRITABLE bit transitions 1 -> 0.
    write_protected_count: usize,
    /// Indices into `leaf_updates` for parent PTEs whose flags actually change
    /// (typically 0..3 pages on steady-state repeated forks), so `commit_parent_cow`
    /// skips scanning all already-COW-marked leaves.
    parent_dirty_indices: [u16; COW_MAX_FAST_PARENT_UPDATES],
    parent_dirty_len: usize,
    parent_dirty_overflow: bool,
    /// Swap PTEs duplicated into the child during PREPARE so rollback frees
    /// every duplicated swap slot reference without leaking.
    swap_dups: mm::AdmittedVec<u64>,
    /// Resident bytes belonging to `LAZY_ANON` VMAs skipped due to
    /// `VMA_MADV_DONTFORK` / `VMA_MADV_WIPEONFORK` so child RSS accounting matches.
    skipped_lazy_bytes: u64,
    /// Resident 4 KiB pages belonging to demand-paged private-file VMAs skipped
    /// due to `VMA_MADV_DONTFORK` / `VMA_MADV_WIPEONFORK`.
    skipped_private_file_pages: u32,
    /// Resident 4 KiB pages belonging to `fault_on_access` shared-file VMAs
    /// skipped due to `VMA_MADV_DONTFORK`.
    skipped_shared_fault_pages: u32,
}

impl CowClonePlan {
    fn new() -> Self {
        CowClonePlan {
            leaf_updates: InlineLeafUpdates::new(),
            write_protected_addrs: [VirtAddr::new(0); COW_MAX_TARGETED_FLUSH_PAGES],
            write_protected_count: 0,
            parent_dirty_indices: [0; COW_MAX_FAST_PARENT_UPDATES],
            parent_dirty_len: 0,
            parent_dirty_overflow: false,
            swap_dups: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            skipped_lazy_bytes: 0,
            skipped_private_file_pages: 0,
            skipped_shared_fault_pages: 0,
        }
    }

    // Fallible push to prevent OOM panic during COW planning.
    fn record_leaf(
        &mut self,
        entry: &mut PageTableEntry,
        virt_addr: usize,
        shared: bool,
        is_huge_2m: bool,
    ) -> Result<(LeafUpdate, PageTableFlags), ForkError> {
        let original_flags = entry.flags();
        let leaf = LeafUpdate {
            entry_ptr: entry as *mut PageTableEntry,
            original_flags,
            phys_addr: entry.addr(),
            virt_addr,
            ref_delta: 0,
            shared,
            mmio: false,
            is_huge_2m,
        };
        let leaf_idx = self.leaf_updates.len();
        self.leaf_updates.try_push(leaf)?;
        let new_flags = cloned_leaf_flags(&leaf);
        if !shared && original_flags.contains(PageTableFlags::USER_ACCESSIBLE) {
            if original_flags.contains(PageTableFlags::WRITABLE) {
                if is_huge_2m {
                    // Force a full AS TLB shootdown when write-protecting a 2 MiB PDE.
                    self.write_protected_count = COW_MAX_TARGETED_FLUSH_PAGES + 1;
                } else {
                    if self.write_protected_count < COW_MAX_TARGETED_FLUSH_PAGES {
                        self.write_protected_addrs[self.write_protected_count] =
                            VirtAddr::new(virt_addr as u64);
                    }
                    self.write_protected_count = self.write_protected_count.saturating_add(1);
                }
            }
            if new_flags != original_flags {
                if !self.parent_dirty_overflow
                    && self.parent_dirty_len < COW_MAX_FAST_PARENT_UPDATES
                    && leaf_idx <= u16::MAX as usize
                {
                    self.parent_dirty_indices[self.parent_dirty_len] = leaf_idx as u16;
                    self.parent_dirty_len += 1;
                } else {
                    self.parent_dirty_overflow = true;
                }
            }
        }
        Ok((leaf, new_flags))
    }
}

const COW_TABLE_POOL_REFILL: usize = 16;
const COW_TABLE_POOL_MIN_HINT: usize = 4;
const COW_TABLE_POOL_DEFAULT_HINT: u8 = 10;

/// Per-CPU adaptive page-table frame-count hint for `CowTableFramePool`.
///
/// Recording the exact number of frames consumed by the previous `fork()` on
/// this CPU lets steady-state forks pop the exact frame count (e.g., 9 frames:
/// kernel PML4 + 7 intermediates + KPTI user PML4) in one PCP batch hold so
/// `Drop` returns 0 unused spares.
static LAST_FORK_PT_COUNT: [core::sync::atomic::AtomicU8; 64] =
    [const { core::sync::atomic::AtomicU8::new(COW_TABLE_POOL_DEFAULT_HINT) }; 64];

#[inline]
fn load_fork_pt_frame_hint() -> usize {
    let cpu = cpu_local::current_cpu_id() % LAST_FORK_PT_COUNT.len();
    let hint = LAST_FORK_PT_COUNT[cpu].load(Ordering::Relaxed) as usize;
    hint.clamp(COW_TABLE_POOL_MIN_HINT, COW_TABLE_POOL_REFILL)
}

#[inline]
fn record_fork_pt_frame_hint(used_frames: usize) {
    let cpu = cpu_local::current_cpu_id() % LAST_FORK_PT_COUNT.len();
    let clamped = used_frames.clamp(COW_TABLE_POOL_MIN_HINT, COW_TABLE_POOL_REFILL) as u8;
    LAST_FORK_PT_COUNT[cpu].store(clamped, Ordering::Relaxed);
}

/// Stack-inline pre-zeroed frame pool for intermediate COW page-table frames.
///
/// Refills up to `initial_refill` (or `COW_TABLE_POOL_REFILL` on overflow)
/// frames in one best-effort batched PCP/buddy call
/// (`alloc_physical_pages_batch_best_effort`) so optional spares never trigger
/// the global OOM killer, falling back to a single mandatory OOM-capable
/// allocation (`alloc_physical_pages(1)`) only when zero frames could be
/// obtained. Returns any unused remainder on `Drop` in one
/// `free_prezeroed_pages_batch` call so fork never leaks frames on early
/// completion or rollback.
struct CowTableFramePool {
    frames: [PhysFrame<Size4KiB>; COW_TABLE_POOL_REFILL],
    next: usize,
    len: usize,
    refill_target: usize,
}

impl CowTableFramePool {
    #[inline]
    fn new() -> Self {
        Self::with_refill_target(COW_TABLE_POOL_REFILL)
    }

    #[inline]
    fn new_for_fork() -> Self {
        Self::with_refill_target(load_fork_pt_frame_hint())
    }

    #[inline]
    fn with_refill_target(refill_target: usize) -> Self {
        Self {
            frames: [PhysFrame::containing_address(PhysAddr::new(0)); COW_TABLE_POOL_REFILL],
            next: 0,
            len: 0,
            refill_target: refill_target.clamp(1, COW_TABLE_POOL_REFILL),
        }
    }

    #[inline]
    fn alloc_with_fallback(
        &mut self,
        mut refill_best_effort: impl FnMut(&mut [PhysFrame<Size4KiB>]) -> usize,
        mut alloc_mandatory_one: impl FnMut() -> Option<PhysFrame<Size4KiB>>,
    ) -> Option<PhysFrame<Size4KiB>> {
        if self.next == self.len {
            self.next = 0;
            let want = self.refill_target;
            self.len = refill_best_effort(&mut self.frames[..want]).min(want);
            // If a larger address space exhausts the initial exact-sized hint,
            // widen subsequent refills to full batch capacity.
            self.refill_target = COW_TABLE_POOL_REFILL;
            if self.len == 0 {
                return alloc_mandatory_one();
            }
        }
        let frame = self.frames[self.next];
        self.next += 1;
        Some(frame)
    }

    #[inline]
    fn alloc(&mut self) -> Option<PhysFrame<Size4KiB>> {
        self.alloc_with_fallback(
            mm::buddy_allocator::alloc_physical_pages_batch_best_effort,
            || mm::buddy_allocator::alloc_physical_pages(1),
        )
    }

    #[inline]
    fn drain_unused_with(&mut self, mut free_batch: impl FnMut(&[PhysFrame<Size4KiB>])) {
        if self.next < self.len {
            free_batch(&self.frames[self.next..self.len]);
            self.next = 0;
            self.len = 0;
        }
    }
}

impl Drop for CowTableFramePool {
    fn drop(&mut self) {
        // Unused spares in `frames[next..len]` were freshly allocated pre-zeroed
        // by Buddy Invariant S2 and never handed out or written to.
        self.drain_unused_with(|frames| unsafe {
            mm::buddy_allocator::free_prezeroed_pages_batch(frames);
        });
    }
}

const RAW_PTE_PRESENT: u64 = 1 << 0;
const RAW_PTE_WRITABLE: u64 = 1 << 1;
const RAW_PTE_USER: u64 = 1 << 2;
const RAW_PTE_HUGE: u64 = 1 << 7;
const RAW_PTE_COW: u64 = 1 << 9;
const RAW_PTE_COW_RO: u64 = 1 << 10;
const RAW_PTE_UFFD_WP: u64 = mm::page_table::PTE_UFFD_WP.bits();
const RAW_PTE_SWAP_WP: u64 = mm::page_table::PTE_SWAP_WP.bits();
const RAW_PTE_ADDR_MASK: u64 = 0x000f_ffff_ffff_f000;

// #443: the clone walk visits user addresses in increasing order. Keep
// each cursor on the first range that might still intersect the next
// leaf. Only skip_lazy_ranges encodes a backing flag in the end address.
#[inline]
fn first_fork_overlap(
    ranges: &mut &[(usize, usize)],
    base: usize,
    end: usize,
    tagged: bool,
) -> Option<(usize, usize)> {
    while let Some((&(start, raw_end), rest)) = ranges.split_first() {
        if start >= end {
            break;
        }
        if raw_end & !(if tagged { 3usize } else { 0usize }) > base {
            return Some((start, raw_end));
        }
        *ranges = rest;
    }
    None
}

/// Only pass the intersecting window to a child table. Do not consume
/// the last matching range here, since it may span adjacent subtrees.
#[inline]
fn fork_range_window<'a>(
    ranges: &mut &'a [(usize, usize)],
    base: usize,
    end: usize,
    tagged: bool,
) -> &'a [(usize, usize)] {
    if first_fork_overlap(ranges, base, end, tagged).is_none() {
        return &[];
    }
    let len = ranges.partition_point(|&(start, _)| start < end);
    &ranges[..len]
}

/// Specialized leaf-level (PT, level 1) COW clone using 8x-u64 cache-line
/// zero-skipping and direct raw-u64 PTE flag manipulation.
///
/// Supervisor-only identity-map leaves are copied directly without entering
/// `CowClonePlan` (they neither stage refcounts nor mutate parent flags).
/// When `shared_ranges` is empty (pruned at level 2 whenever the 2 MiB PD span
/// has no shared overlap), skips per-leaf range checks completely.
#[inline]
fn clone_leaf_pt(
    parent: &mut PageTable,
    child: &mut PageTable,
    plan: &mut CowClonePlan,
    virt_base: usize,
    mut shared_ranges: &[(usize, usize)],
    mut mmio_ranges: &[(usize, usize)],
    mut skip_ranges: &[(usize, usize)],
    mut skip_lazy_ranges: &[(usize, usize)],
) -> Result<(), ForkError> {
    const _: () = assert!(core::mem::size_of::<PageTableEntry>() == 8);
    const _: () = assert!(core::mem::size_of::<PageTable>() == 512 * 8);
    let parent_ptr = (parent as *mut PageTable).cast::<u64>();
    let child_ptr = (child as *mut PageTable).cast::<u64>();
    let has_shared = !shared_ranges.is_empty();
    let has_mmio = !mmio_ranges.is_empty();
    let has_skip = !skip_ranges.is_empty();
    let has_skip_lazy = !skip_lazy_ranges.is_empty();

    let mut base_idx = 0usize;
    while base_idx < 512 {
        let (w0, w1, w2, w3, w4, w5, w6, w7) = unsafe {
            (
                *parent_ptr.add(base_idx),
                *parent_ptr.add(base_idx + 1),
                *parent_ptr.add(base_idx + 2),
                *parent_ptr.add(base_idx + 3),
                *parent_ptr.add(base_idx + 4),
                *parent_ptr.add(base_idx + 5),
                *parent_ptr.add(base_idx + 6),
                *parent_ptr.add(base_idx + 7),
            )
        };
        if (w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) == 0 {
            base_idx += 8;
            continue;
        }
        let words = [w0, w1, w2, w3, w4, w5, w6, w7];
        for (off, &raw) in words.iter().enumerate() {
            if (raw & RAW_PTE_PRESENT) == 0 {
                if mm::page_table::is_swap_pte(raw) {
                    let idx = base_idx + off;
                    if has_skip {
                        let entry_base = virt_base | (idx << 12);
                        let leaf_end = entry_base.saturating_add(0x1000);
                        if first_fork_overlap(&mut skip_ranges, entry_base, leaf_end, false)
                            .is_some()
                        {
                            continue;
                        }
                    }
                    plan.swap_dups
                        .try_reserve(1)
                        .map_err(|_| ForkError::MemoryAllocationFailed)?;
                    if crate::swap::dup_swap_slot(raw) {
                        let _ = plan.swap_dups.try_push(raw);
                        unsafe {
                            *child_ptr.add(idx) = raw;
                        }
                    } else {
                        return Err(ForkError::PageTableCopyFailed);
                    }
                }
                continue;
            }
            let idx = base_idx + off;
            if (raw & RAW_PTE_USER) == 0 {
                // Supervisor-only leaf: copy verbatim, no refcount or parent mutation.
                unsafe {
                    *child_ptr.add(idx) = raw;
                }
                continue;
            }
            let entry_base = virt_base | (idx << 12);
            if has_skip {
                let leaf_end = entry_base
                    .checked_add(0x1000)
                    .ok_or(ForkError::PageTableCopyFailed)?;
                if first_fork_overlap(&mut skip_ranges, entry_base, leaf_end, false).is_some() {
                    if has_skip_lazy {
                        if let Some((_, raw_end)) =
                            first_fork_overlap(&mut skip_lazy_ranges, entry_base, leaf_end, true)
                        {
                            if (raw_end & 1) != 0 {
                                plan.skipped_private_file_pages =
                                    plan.skipped_private_file_pages.saturating_add(1);
                            } else if (raw_end & 2) != 0 {
                                plan.skipped_shared_fault_pages =
                                    plan.skipped_shared_fault_pages.saturating_add(1);
                            } else {
                                plan.skipped_lazy_bytes =
                                    plan.skipped_lazy_bytes.saturating_add(0x1000);
                            }
                        }
                    }
                    continue;
                }
            }
            let (shared, mmio) = if has_shared || has_mmio {
                let leaf_end = entry_base
                    .checked_add(0x1000)
                    .ok_or(ForkError::PageTableCopyFailed)?;
                let is_shared = has_shared
                    && first_fork_overlap(&mut shared_ranges, entry_base, leaf_end, false)
                        .is_some();
                let is_mmio = has_mmio
                    && first_fork_overlap(&mut mmio_ranges, entry_base, leaf_end, false).is_some();
                (is_shared, is_mmio)
            } else {
                (false, false)
            };

            let original_flags = PageTableFlags::from_bits_truncate(raw);
            let phys_addr = PhysAddr::new(raw & RAW_PTE_ADDR_MASK);
            // Child does NOT inherit `uffd_ranges` or transient `PTE_SWAP_WP`, so
            // always strip both from `child_raw`. Both mark writable-intent private
            // pages held read-only transiently, so promote them to `RAW_PTE_COW`.
            let child_raw = if shared {
                raw & !(RAW_PTE_COW | RAW_PTE_COW_RO | RAW_PTE_UFFD_WP | RAW_PTE_SWAP_WP)
            } else if (raw & (RAW_PTE_WRITABLE | RAW_PTE_COW | RAW_PTE_UFFD_WP | RAW_PTE_SWAP_WP))
                != 0
            {
                (raw & !(RAW_PTE_WRITABLE | RAW_PTE_COW_RO | RAW_PTE_UFFD_WP | RAW_PTE_SWAP_WP))
                    | RAW_PTE_COW
            } else {
                (raw & !(RAW_PTE_COW | RAW_PTE_UFFD_WP | RAW_PTE_SWAP_WP)) | RAW_PTE_COW_RO
            };

            let leaf_idx = plan.leaf_updates.len();
            plan.leaf_updates.try_push(LeafUpdate {
                entry_ptr: unsafe { parent_ptr.add(idx).cast::<PageTableEntry>() },
                original_flags,
                phys_addr,
                virt_addr: entry_base,
                ref_delta: 0,
                shared,
                mmio,
                is_huge_2m: false,
            })?;
            if !shared {
                if (raw & RAW_PTE_WRITABLE) != 0 {
                    if plan.write_protected_count < COW_MAX_TARGETED_FLUSH_PAGES {
                        plan.write_protected_addrs[plan.write_protected_count] =
                            VirtAddr::new(entry_base as u64);
                    }
                    plan.write_protected_count = plan.write_protected_count.saturating_add(1);
                }
                if child_raw != raw {
                    if !plan.parent_dirty_overflow
                        && plan.parent_dirty_len < COW_MAX_FAST_PARENT_UPDATES
                        && leaf_idx <= u16::MAX as usize
                    {
                        plan.parent_dirty_indices[plan.parent_dirty_len] = leaf_idx as u16;
                        plan.parent_dirty_len += 1;
                    } else {
                        plan.parent_dirty_overflow = true;
                    }
                }
            }
            unsafe {
                *child_ptr.add(idx) = child_raw;
            }
        }
        base_idx += 8;
    }
    Ok(())
}

/// PREPARE: single-pass child page-table tree construction without
/// touching any parent PTE. Uses 8x-u64 (64-byte cache-line) zero-skipping,
/// 2 MiB `shared_ranges` pruning at level 2, specialized leaf-PT cloning, and
/// pre-zeroed order-0 table frames (Buddy Invariant S2). On any allocation
/// failure, callers roll back `child_pml4[0..256]` and every frame recorded in
/// `table_frames`.
fn clone_child_level(
    parent: &mut PageTable,
    child: &mut PageTable,
    table_pool: &mut CowTableFramePool,
    table_frames: &mut InlineTableFrames,
    plan: &mut CowClonePlan,
    level: u8,
    virt_base: usize,
    mut shared_ranges: &[(usize, usize)],
    mut mmio_ranges: &[(usize, usize)],
    mut skip_ranges: &[(usize, usize)],
    mut skip_lazy_ranges: &[(usize, usize)],
) -> Result<(), ForkError> {
    if level == 1 {
        return clone_leaf_pt(
            parent,
            child,
            plan,
            virt_base,
            shared_ranges,
            mmio_ranges,
            skip_ranges,
            skip_lazy_ranges,
        );
    }
    const _: () = assert!(core::mem::size_of::<PageTableEntry>() == 8);
    const _: () = assert!(core::mem::size_of::<PageTable>() == 512 * 8);
    let idx_limit = if level == 4 { 256usize } else { 512usize };
    let shift = match level {
        4 => 39,
        3 => 30,
        2 => 21,
        _ => return Err(ForkError::PageTableCopyFailed),
    };
    let raw_ptr = (parent as *const PageTable).cast::<u64>();

    let mut base_idx = 0usize;
    while base_idx < idx_limit {
        let (w0, w1, w2, w3, w4, w5, w6, w7) = unsafe {
            (
                *raw_ptr.add(base_idx),
                *raw_ptr.add(base_idx + 1),
                *raw_ptr.add(base_idx + 2),
                *raw_ptr.add(base_idx + 3),
                *raw_ptr.add(base_idx + 4),
                *raw_ptr.add(base_idx + 5),
                *raw_ptr.add(base_idx + 6),
                *raw_ptr.add(base_idx + 7),
            )
        };
        if (w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) == 0 {
            base_idx += 8;
            continue;
        }
        let words = [w0, w1, w2, w3, w4, w5, w6, w7];
        for (off, &raw) in words.iter().enumerate() {
            if (raw & RAW_PTE_PRESENT) == 0 {
                continue;
            }
            let idx = base_idx + off;

            // Preserve supervisor-only identity-map intermediates as
            // shared pointers. Allocating private copies here would make teardown
            // ambiguous and either corrupt the shared tree or leak the private one.
            if (raw & RAW_PTE_USER) == 0 {
                child[idx] = parent[idx].clone();
                continue;
            }

            let entry_base = virt_base | (idx << shift);
            let span_end = entry_base
                .checked_add(1usize << shift)
                .ok_or(ForkError::PageTableCopyFailed)?;
            let shared_ranges = fork_range_window(&mut shared_ranges, entry_base, span_end, false);
            let mmio_ranges = fork_range_window(&mut mmio_ranges, entry_base, span_end, false);
            let skip_ranges = fork_range_window(&mut skip_ranges, entry_base, span_end, false);
            let skip_lazy_ranges =
                fork_range_window(&mut skip_lazy_ranges, entry_base, span_end, true);
            if (raw & RAW_PTE_HUGE) != 0 {
                if level != 2 {
                    return Err(ForkError::PageTableCopyFailed);
                }
                let entry = &mut parent[idx];
                let leaf_end = span_end;
                if !skip_ranges.is_empty() {
                    // A partial 2 MiB exclusion still requires a split.
                    let mut covered = entry_base;
                    for &(start, end) in skip_ranges {
                        if start <= covered && end > covered {
                            covered = covered.max(end.min(leaf_end));
                        }
                    }
                    if covered < leaf_end {
                        return Err(ForkError::PageTableCopyFailed);
                    }
                    if !skip_lazy_ranges.is_empty() {
                        for &(start, raw_end) in skip_lazy_ranges {
                            let end = raw_end & !3usize;
                            let ov_s = start.max(entry_base);
                            let ov_e = end.min(leaf_end);
                            if ov_e > ov_s {
                                if (raw_end & 1) != 0 {
                                    plan.skipped_private_file_pages = plan
                                        .skipped_private_file_pages
                                        .saturating_add(((ov_e - ov_s) / 0x1000) as u32);
                                } else if (raw_end & 2) != 0 {
                                    plan.skipped_shared_fault_pages = plan
                                        .skipped_shared_fault_pages
                                        .saturating_add(((ov_e - ov_s) / 0x1000) as u32);
                                } else {
                                    plan.skipped_lazy_bytes = plan
                                        .skipped_lazy_bytes
                                        .saturating_add((ov_e - ov_s) as u64);
                                }
                            }
                        }
                    }
                    continue;
                }
                let shared = !shared_ranges.is_empty();
                let (planned, child_flags) = plan.record_leaf(entry, entry_base, shared, true)?;
                child[idx].set_addr(planned.phys_addr, child_flags);
            } else {
                // Allocate pre-zeroed intermediate table frame (Buddy Invariant S2).
                let frame = table_pool
                    .alloc()
                    .ok_or(ForkError::MemoryAllocationFailed)?;
                if let Err(err) = table_frames.try_push(frame) {
                    mm::buddy_allocator::free_physical_pages_batch(&[frame]);
                    return Err(err);
                }
                unsafe {
                    debug_assert_table_zeroed(frame);
                }

                let entry_flags = PageTableFlags::from_bits_truncate(raw);
                child[idx].set_addr(frame.start_address(), entry_flags);

                let parent_next =
                    unsafe { phys_to_virt_table(PhysAddr::new(raw & RAW_PTE_ADDR_MASK)) };
                let child_next = unsafe { phys_to_virt_table(frame.start_address()) };
                if level == 2 {
                    clone_leaf_pt(
                        parent_next,
                        child_next,
                        plan,
                        entry_base,
                        shared_ranges,
                        mmio_ranges,
                        skip_ranges,
                        skip_lazy_ranges,
                    )?;
                } else {
                    clone_child_level(
                        parent_next,
                        child_next,
                        table_pool,
                        table_frames,
                        plan,
                        level - 1,
                        entry_base,
                        shared_ranges,
                        mmio_ranges,
                        skip_ranges,
                        skip_lazy_ranges,
                    )?;
                }
            }
        }
        base_idx += 8;
    }
    Ok(())
}

#[inline]
fn cloned_leaf_flags(planned: &LeafUpdate) -> PageTableFlags {
    let mut flags = planned.original_flags;

    if flags.contains(PageTableFlags::USER_ACCESSIBLE) {
        // shared-anonymous leaves stay writable (when the original
        // mapping was writable) in both address spaces. They use the plain
        // PAGE_REF_COUNT mapping reference path and must never acquire either
        // software COW marker during child construction.
        if planned.shared {
            flags.remove(cow_flag());
            flags.remove(cow_readonly_flag());
            return flags;
        }
        if flags.contains(PageTableFlags::WRITABLE)
            || flags.contains(cow_flag())
            || flags.contains(mm::page_table::PTE_UFFD_WP)
        {
            flags.remove(PageTableFlags::WRITABLE);
            flags.remove(cow_readonly_flag());
            flags.insert(cow_flag());
        } else {
            flags.remove(cow_flag());
            flags.insert(cow_readonly_flag());
        }
        flags.remove(mm::page_table::PTE_SWAP_WP);
    }
    flags
}

/// Populate one unpublished child leaf.  Parent state and refcounts are not
/// touched, so this is safe to discard on any later PREPARE failure.
fn build_child_leaf(child_entry: &mut PageTableEntry, planned: &LeafUpdate) {
    let mut child_flags = cloned_leaf_flags(planned);
    child_flags.remove(mm::page_table::PTE_UFFD_WP);
    child_flags.remove(mm::page_table::PTE_SWAP_WP);
    child_entry.set_addr(planned.phys_addr, child_flags);
}

/// COMMIT: apply all parent COW protections from the PT_LOCK-stable
/// plan.  The caller has already staged exact refcounts and owns every child
/// resource; this pass performs no allocation and has no failure branch.
unsafe fn commit_parent_cow(plan: &CowClonePlan) {
    let leaves = &plan.leaf_updates;
    if !plan.parent_dirty_overflow {
        for &idx in &plan.parent_dirty_indices[..plan.parent_dirty_len] {
            let planned = leaves.get(usize::from(idx));
            let new_flags = cloned_leaf_flags(planned);
            debug_assert!(!planned.entry_ptr.is_null());
            let parent_entry = &mut *planned.entry_ptr;
            debug_assert_eq!(parent_entry.addr(), planned.phys_addr);
            parent_entry.set_addr(planned.phys_addr, new_flags);
        }
        return;
    }
    leaves.for_each(|planned| {
        if planned.shared {
            return;
        }
        if !planned
            .original_flags
            .contains(PageTableFlags::USER_ACCESSIBLE)
        {
            return;
        }
        let new_flags = cloned_leaf_flags(planned);
        if new_flags == planned.original_flags {
            return;
        }
        debug_assert!(!planned.entry_ptr.is_null());
        let parent_entry = &mut *planned.entry_ptr;
        debug_assert_eq!(parent_entry.addr(), planned.phys_addr);
        parent_entry.set_addr(planned.phys_addr, new_flags);
    });
}

/// Discard an unpublished child clone without walking/releasing leaf mappings.
/// The exact intermediate-frame ledger is authoritative; clearing the PML4
/// first prevents generic cleanup from following frames after they are returned.
fn rollback_prepared_child_clone(
    child_pml4: &mut PageTable,
    table_frames: &mut InlineTableFrames,
    plan: &mut CowClonePlan,
    frame_alloc: &mut FrameAllocator,
) {
    for &raw in plan.swap_dups.as_slice() {
        crate::swap::free_swap_slot(raw);
    }
    plan.swap_dups.clear();
    for index in 0..256 {
        child_pml4[index].set_unused();
    }
    table_frames.deallocate_all_rev(frame_alloc);
}

/// Combined leaf helper retained for the boot-time COW regression probes.
/// Production uses the explicit prepare/commit helpers above.
fn apply_leaf(
    parent_entry: &mut PageTableEntry,
    child_entry: &mut PageTableEntry,
    planned: &LeafUpdate,
) {
    debug_assert_eq!(
        planned.entry_ptr, parent_entry as *mut PageTableEntry,
        "COW plan mismatch: entry pointer doesn't match"
    );
    build_child_leaf(child_entry, planned);
    if planned
        .original_flags
        .contains(PageTableFlags::USER_ACCESSIBLE)
        && !planned.shared
    {
        parent_entry.set_addr(planned.phys_addr, cloned_leaf_flags(planned));
    }
}

/// Boot-time RF178-31 regression probes. These use one local atomic slot and
/// never perturb the production COW table.
pub fn run_cow_refcount_self_test() {
    // unique-owner recovery must be allocation-free and exact.
    let unique = AtomicU32::new(1);
    assert_eq!(
        PhysicalPageRefCount::claim_unique_slot(&unique),
        CowUniqueClaim::Claimed
    );
    assert_eq!(unique.load(Ordering::Acquire), COW_UNIQUE_CLAIMED);
    assert_eq!(
        PhysicalPageRefCount::release_slot(&unique),
        CowPageRelease::Invalid
    );
    assert!(unique
        .compare_exchange(COW_UNIQUE_CLAIMED, 1, Ordering::AcqRel, Ordering::Acquire)
        .is_ok());
    let shared = AtomicU32::new(2);
    assert_eq!(
        PhysicalPageRefCount::claim_unique_slot(&shared),
        CowUniqueClaim::Shared
    );
    assert_eq!(shared.load(Ordering::Acquire), 2);
    let missing = AtomicU32::new(0);
    assert_eq!(
        PhysicalPageRefCount::claim_unique_slot(&missing),
        CowUniqueClaim::Invalid
    );

    let user_writable =
        PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PageTableFlags::WRITABLE;
    let user_readonly = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
    let slot = AtomicU32::new(0);

    assert_eq!(
        PhysicalPageRefCount::stage_slot(
            &slot,
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        )
        .expect("supervisor stage"),
        0
    );
    assert_eq!(slot.load(Ordering::Acquire), 0);
    assert!(matches!(
        PhysicalPageRefCount::stage_slot(&slot, user_writable | PageTableFlags::HUGE_PAGE),
        Err(ForkError::PageTableCopyFailed)
    ));
    assert!(matches!(
        PhysicalPageRefCount::stage_slot(&slot, user_readonly | cow_flag()),
        Err(ForkError::PageTableCopyFailed)
    ));
    assert!(matches!(
        PhysicalPageRefCount::stage_slot(&slot, user_readonly | cow_readonly_flag()),
        Err(ForkError::PageTableCopyFailed)
    ));
    assert_eq!(slot.load(Ordering::Acquire), 0);

    let first =
        PhysicalPageRefCount::stage_slot(&slot, user_writable).expect("first writable COW stage");
    assert_eq!(first, 2);
    assert!(matches!(
        PhysicalPageRefCount::stage_slot(&slot, user_readonly),
        Err(ForkError::PageTableCopyFailed)
    ));
    assert_eq!(slot.load(Ordering::Acquire), 2);
    let child = PhysicalPageRefCount::stage_slot(&slot, user_readonly | cow_readonly_flag())
        .expect("existing COW stage");
    assert_eq!(child, 1);
    assert_eq!(slot.load(Ordering::Acquire), 3);
    assert_eq!(
        PhysicalPageRefCount::release_slot(&slot),
        CowPageRelease::Remaining(2)
    );
    assert_eq!(
        PhysicalPageRefCount::release_slot(&slot),
        CowPageRelease::Remaining(1)
    );
    assert_eq!(
        PhysicalPageRefCount::release_slot(&slot),
        CowPageRelease::Last
    );
    assert_eq!(
        PhysicalPageRefCount::release_slot(&slot),
        CowPageRelease::Untracked
    );

    // A shared-anonymous mapping keeps writable PTEs in both
    // address spaces, so its child fork consumes exactly one plain mapping
    // reference rather than entering the private COW state machine.
    let shared_slot = AtomicU32::new(1);
    assert_eq!(
        PhysicalPageRefCount::stage_shared_slot(&shared_slot).expect("shared child ref"),
        1
    );
    assert_eq!(shared_slot.load(Ordering::Acquire), 2);
    assert_eq!(
        PhysicalPageRefCount::release_slot(&shared_slot),
        CowPageRelease::Remaining(1)
    );
    assert_eq!(
        PhysicalPageRefCount::release_slot(&shared_slot),
        CowPageRelease::Last
    );

    // The shared leaf path must preserve the original writable permission in
    // the unpublished child and must leave the parent untouched at apply time.
    let mut shared_parent = PageTableEntry::new();
    let mut shared_child = PageTableEntry::new();
    shared_parent.set_addr(PhysAddr::new(0x1000), user_writable);
    let shared_plan = LeafUpdate {
        entry_ptr: &mut shared_parent,
        original_flags: user_writable,
        phys_addr: PhysAddr::new(0x1000),
        virt_addr: 0x1000_0000,
        ref_delta: 1,
        shared: true,
        mmio: false,
        is_huge_2m: false,
    };
    build_child_leaf(&mut shared_child, &shared_plan);
    assert!(shared_child.flags().contains(PageTableFlags::WRITABLE));
    assert!(!shared_child.flags().contains(cow_flag()));
    assert!(!shared_child.flags().contains(cow_readonly_flag()));
    apply_leaf(&mut shared_parent, &mut shared_child, &shared_plan);
    assert!(shared_parent.flags().contains(PageTableFlags::WRITABLE));
    assert!(!shared_parent.flags().contains(cow_flag()));
    assert!(!shared_parent.flags().contains(cow_readonly_flag()));

    let readonly_first =
        PhysicalPageRefCount::stage_slot(&slot, user_readonly).expect("first read-only COW stage");
    assert_eq!(readonly_first, 2);
    slot.fetch_update(Ordering::AcqRel, Ordering::Acquire, |value| {
        value.checked_add(1)
    })
    .expect("unrelated checked increment");
    PhysicalPageRefCount::rollback_slot(&slot, readonly_first);
    assert_eq!(slot.load(Ordering::Acquire), 1);

    slot.store(u32::MAX, Ordering::Release);
    assert!(matches!(
        PhysicalPageRefCount::stage_slot(&slot, user_readonly | cow_readonly_flag()),
        Err(ForkError::PageTableCopyFailed)
    ));
    assert_eq!(slot.load(Ordering::Acquire), u32::MAX);

    let (base, pages) = mm::memory::managed_physical_page_window()
        .expect("buddy physical window must precede integration tests");
    let base = usize::try_from(base).expect("physical base fits usize");
    // The boot-reserved table must cover the full managed window
    // (including the last page index) and reject addresses outside it.
    assert!(
        mm::memory::cow_refcount_slot(0).is_some(),
        "COW refcount table must be published before self-test"
    );
    assert!(
        mm::memory::cow_refcount_slot(pages - 1).is_some(),
        "COW refcount table must cover last managed page"
    );
    assert!(
        mm::memory::cow_refcount_slot(pages).is_none(),
        "COW refcount table must not over-claim past managed pages"
    );
    assert!(PhysicalPageRefCount::slot(base).is_some());
    assert!(PhysicalPageRefCount::slot(base + (pages - 1) * 4096).is_some());
    assert!(PhysicalPageRefCount::slot(base + pages * 4096).is_none());
    assert!(PhysicalPageRefCount::slot(base + 1).is_none());
    if base >= 4096 {
        assert!(PhysicalPageRefCount::slot(base - 4096).is_none());
    }

    // Exercise the production transaction through two deltas for the same
    // frame followed by an invalid address. Rollback must restore both the
    // fixed slot and every receipt before any PTE apply.
    let production_slot = PhysicalPageRefCount::slot(base).expect("first managed slot");
    assert_eq!(production_slot.load(Ordering::Acquire), 0);
    let mut plan = CowClonePlan::new();
    let invalid_phys = base
        .checked_add(pages * 4096)
        .expect("managed-window end fits usize");
    for (phys, flags) in [
        (base, user_writable),
        (base, user_readonly | cow_readonly_flag()),
        (invalid_phys, user_writable),
    ] {
        plan.leaf_updates
            .try_push(LeafUpdate {
                entry_ptr: core::ptr::null_mut(),
                original_flags: flags,
                phys_addr: PhysAddr::new(phys as u64),
                virt_addr: 0x2000_0000,
                ref_delta: 0,
                shared: false,
                mmio: false,
                is_huge_2m: false,
            })
            .expect("three-leaf rollback plan");
    }
    let staged = x86_64::instructions::interrupts::without_interrupts(|| {
        PAGE_REF_COUNT.stage_clone_refs(&mut plan)
    });
    assert!(matches!(staged, Err(ForkError::PageTableCopyFailed)));
    assert_eq!(production_slot.load(Ordering::Acquire), 0);
    let mut all_zero = true;
    plan.leaf_updates.for_each(|leaf| {
        if leaf.ref_delta != 0 {
            all_zero = false;
        }
    });
    assert!(all_zero);

    let supervisor_flags = PageTableFlags::PRESENT | PageTableFlags::WRITABLE;
    let mut supervisor_parent = PageTableEntry::new();
    let mut supervisor_child = PageTableEntry::new();
    supervisor_parent.set_addr(PhysAddr::new(base as u64), supervisor_flags);
    let supervisor_plan = LeafUpdate {
        entry_ptr: &mut supervisor_parent,
        original_flags: supervisor_flags,
        phys_addr: PhysAddr::new(base as u64),
        virt_addr: 0,
        ref_delta: 0,
        shared: false,
        mmio: false,
        is_huge_2m: false,
    };
    apply_leaf(
        &mut supervisor_parent,
        &mut supervisor_child,
        &supervisor_plan,
    );
    assert!(supervisor_parent.flags().contains(PageTableFlags::WRITABLE));
    assert!(!supervisor_parent.flags().contains(cow_flag()));
    assert!(supervisor_child.flags().contains(PageTableFlags::WRITABLE));

    let mut readonly_parent = PageTableEntry::new();
    let mut readonly_child = PageTableEntry::new();
    readonly_parent.set_addr(PhysAddr::new(base as u64), user_readonly);
    let readonly_plan = LeafUpdate {
        entry_ptr: &mut readonly_parent,
        original_flags: user_readonly,
        phys_addr: PhysAddr::new(base as u64),
        virt_addr: 0x3000_0000,
        ref_delta: 2,
        shared: false,
        mmio: false,
        is_huge_2m: false,
    };
    // PREPARE must construct the child view without touching parent
    // flags; only the explicit commit helper may add the parent's COW marker.
    build_child_leaf(&mut readonly_child, &readonly_plan);
    assert!(!readonly_parent.flags().contains(cow_readonly_flag()));
    assert!(readonly_child.flags().contains(cow_readonly_flag()));
    apply_leaf(&mut readonly_parent, &mut readonly_child, &readonly_plan);
    assert!(readonly_parent.flags().contains(cow_readonly_flag()));
    assert!(readonly_child.flags().contains(cow_readonly_flag()));
    assert!(!readonly_parent.flags().contains(cow_flag()));
    assert!(!readonly_child.flags().contains(cow_flag()));
    assert!(!readonly_parent.flags().contains(PageTableFlags::WRITABLE));

    let write_cow_flags = user_readonly | cow_flag();
    let mut refork_parent = PageTableEntry::new();
    let mut refork_child = PageTableEntry::new();
    refork_parent.set_addr(PhysAddr::new(base as u64), write_cow_flags);
    let refork_plan = LeafUpdate {
        entry_ptr: &mut refork_parent,
        original_flags: write_cow_flags,
        phys_addr: PhysAddr::new(base as u64),
        virt_addr: 0x4000_0000,
        ref_delta: 1,
        shared: false,
        mmio: false,
        is_huge_2m: false,
    };
    apply_leaf(&mut refork_parent, &mut refork_child, &refork_plan);
    assert!(refork_parent.flags().contains(cow_flag()));
    assert!(refork_child.flags().contains(cow_flag()));
    assert!(!refork_parent.flags().contains(cow_readonly_flag()));
    assert!(!refork_child.flags().contains(cow_readonly_flag()));
    // verification: exercise the real region Drop path with one
    // managed frame. The PTE reference is released first; Drop must consume
    // the final region pin, refund its cgroup DATA charge, and return exactly
    // one frame to the buddy. This does not claim allocator-address reuse.
    let region =
        SharedAnonRegion::try_new(0x80_0000, 0x1000, 0x3).expect("shared last-release region");
    let last_region = Arc::clone(&region);
    let owner = crate::cgroup::root_cgroup().id();
    let memory_before = crate::cgroup::get_memory_usage(owner).expect("root memory counter");
    let free_before = mm::buddy_allocator::get_allocator_stats()
        .expect("buddy stats for shared last-release probe")
        .free_pages;
    let mut frame_alloc = FrameAllocator::new();
    let shared_frame = frame_alloc
        .allocate_frame()
        .expect("managed frame for shared last-release probe");
    let shared_phys = shared_frame.start_address().as_u64() as usize;
    let shared_slot = PhysicalPageRefCount::slot(shared_phys)
        .expect("shared probe frame must be inside refcount window");
    assert_eq!(shared_slot.load(Ordering::Acquire), 0);
    PAGE_REF_COUNT
        .track_shared_frame(shared_phys)
        .expect("track shared probe frame");
    PAGE_REF_COUNT
        .acquire_shared_mapping(shared_phys)
        .expect("acquire shared probe PTE");
    crate::cgroup::charge_memory_forced(owner, 0x1000);
    region
        .with_slot_mut_try(0, |slot| {
            *slot = Some(SharedPage {
                phys_addr: shared_phys,
                owner,
                secret_aliases: 0,
                is_alias: false,
            });
        })
        .expect("shared probe slot lock");
    assert_eq!(
        PAGE_REF_COUNT.release(shared_phys),
        CowPageRelease::Remaining(1)
    );
    drop(region);
    assert_eq!(shared_slot.load(Ordering::Acquire), 1);
    assert_eq!(
        mm::buddy_allocator::get_allocator_stats()
            .unwrap()
            .free_pages,
        free_before - 1,
        "non-final region Arc must keep its DATA frame"
    );
    assert_eq!(
        crate::cgroup::get_memory_usage(owner).expect("root memory counter"),
        memory_before + 0x1000,
        "non-final region Arc must keep its DATA charge"
    );
    drop(last_region);
    assert_eq!(shared_slot.load(Ordering::Acquire), 0);
    let free_after = mm::buddy_allocator::get_allocator_stats()
        .expect("buddy stats after shared last-release probe")
        .free_pages;
    assert_eq!(
        free_after, free_before,
        "shared DATA frame must be freed exactly once"
    );
    assert_eq!(
        crate::cgroup::get_memory_usage(owner).expect("root memory counter"),
        memory_before,
        "shared DATA charge must refund on final region release"
    );
    klog_always!("ST-K2-LAST-REGION-RELEASE PASS: refs=0 frames=1 charge=0");
}

/// Exercise the complete pre-commit COW failure path with a deliberately
/// untracked leaf. The child tree is built and its private intermediate frames
/// are allocated before refcount staging rejects the malformed leaf; this is
/// the failure ordering that previously had no source-bound oracle.
pub fn run_cow_failure_cleanup_self_test() {
    let (base, pages) = mm::memory::managed_physical_page_window()
        .expect("buddy physical window must precede COW failure probe");
    let base = usize::try_from(base).expect("physical base fits usize");
    let invalid_phys = base
        .checked_add(
            pages
                .checked_mul(4096)
                .expect("managed window size overflow"),
        )
        .expect("managed window end fits usize");

    let baseline_stats = mm::buddy_allocator::get_allocator_stats()
        .expect("buddy allocator stats for COW failure probe");
    let mut frame_alloc = FrameAllocator::new();
    let parent_root = frame_alloc
        .allocate_frame()
        .expect("parent root frame for COW failure probe");
    let child_root = frame_alloc
        .allocate_frame()
        .expect("child root frame for COW failure probe");
    let parent_pdpt = frame_alloc
        .allocate_frame()
        .expect("parent PDPT frame for COW failure probe");
    let parent_pd = frame_alloc
        .allocate_frame()
        .expect("parent PD frame for COW failure probe");
    let parent_pt = frame_alloc
        .allocate_frame()
        .expect("parent PT frame for COW failure probe");
    let parent_kernel_pdpt = frame_alloc
        .allocate_frame()
        .expect("parent entry-island PDPT frame for COW failure probe");
    let parent_stack_pd = frame_alloc
        .allocate_frame()
        .expect("parent kernel-stack PD frame for COW failure probe");

    let branch_flags =
        PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PageTableFlags::WRITABLE;
    let leaf_flags = branch_flags;
    unsafe {
        zero_table(parent_root);
        zero_table(child_root);
        zero_table(parent_pdpt);
        zero_table(parent_pd);
        zero_table(parent_pt);
        zero_table(parent_kernel_pdpt);
        zero_table(parent_stack_pd);

        let pml4 = phys_to_virt_table(parent_root.start_address());
        pml4[0].set_addr(parent_pdpt.start_address(), branch_flags);
        // Keep the normal supervisor entry-island root present so KPTI's
        // temporary minimal entry-island allocation is built and covered by
        // its rollback/free path as it is in a live kernel address space.
        pml4[511].set_addr(
            parent_kernel_pdpt.start_address(),
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        );
        // Mirror the live boot kernel's PDPT[510] (kernel image containing
        // `.kpti.text`, `.kpti.data`, `.kpti.bss`) into this synthetic parent
        // root so `create_kpti_user_pml4` builds a private minimal KPTI island
        // and the COW failure rollback below proves zero frame leaks across
        // the entire private PDPT/PD/PT island hierarchy.
        let boot_cr3 = crate::process::boot_cr3_phys();
        assert_ne!(boot_cr3, 0, "boot CR3 must be initialized for COW probe");
        let boot_pml4 = phys_to_virt_table(PhysAddr::new(boot_cr3));
        let boot_pdpt = phys_to_virt_table(boot_pml4[511].addr());
        let island = phys_to_virt_table(parent_kernel_pdpt.start_address());
        island[KPTI_IMAGE_PDPT_INDEX] = boot_pdpt[KPTI_IMAGE_PDPT_INDEX].clone();
        // Keep `parent_stack_pd` attached on a non-island slot only to exercise
        // that non-image PDPT entries are ignored by the minimal KPTI island.
        island[KPTI_ISLAND_FIRST_PDPT].set_addr(
            parent_stack_pd.start_address(),
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        );
        let pdpt = phys_to_virt_table(parent_pdpt.start_address());
        pdpt[0].set_addr(parent_pd.start_address(), branch_flags);
        let pd = phys_to_virt_table(parent_pd.start_address());
        pd[0].set_addr(parent_pt.start_address(), branch_flags);
        let pt = phys_to_virt_table(parent_pt.start_address());
        // This address is outside the managed frame window, so refcount
        // staging must fail after the child tables have already been built.
        pt[0].set_addr(PhysAddr::new(invalid_phys as u64), leaf_flags);
    }

    let result = unsafe {
        copy_page_table_cow(
            parent_root.start_address().as_u64() as usize,
            child_root.start_address().as_u64() as usize,
        )
    };
    assert!(
        matches!(result, Err(ForkError::PageTableCopyFailed)),
        "invalid COW leaf must fail before publication: {result:?}"
    );

    unsafe {
        let parent_pt_view = phys_to_virt_table(parent_pt.start_address());
        assert_eq!(parent_pt_view[0].addr(), PhysAddr::new(invalid_phys as u64));
        assert_eq!(parent_pt_view[0].flags(), leaf_flags);
        assert!(!parent_pt_view[0].flags().contains(cow_flag()));
        assert!(!parent_pt_view[0].flags().contains(cow_readonly_flag()));

        let child_pml4 = phys_to_virt_table(child_root.start_address());
        assert!(
            (0..256).all(|index| child_pml4[index].is_unused()),
            "failed COW preparation published child user mappings"
        );
    }

    // The child root and parent hierarchy belong to this probe. The private
    // child PDPT/PD/PT frames are owned by copy_page_table_cow's rollback
    // ledger and must not be released a second time here.
    frame_alloc.deallocate_frame(parent_pt);
    frame_alloc.deallocate_frame(parent_pd);
    frame_alloc.deallocate_frame(parent_pdpt);
    frame_alloc.deallocate_frame(parent_kernel_pdpt);
    frame_alloc.deallocate_frame(parent_stack_pd);
    // Exercise the same teardown entry used by fork error cleanup. The user
    // half was cleared by the COW rollback above, so this must reclaim only
    // the private child root and never follow a dangling child branch.
    free_address_space(child_root.start_address().as_u64() as usize);
    frame_alloc.deallocate_frame(parent_root);

    let after_stats = mm::buddy_allocator::get_allocator_stats()
        .expect("buddy allocator stats after COW failure probe");
    assert_eq!(
        after_stats.free_pages, baseline_stats.free_pages,
        "COW failure rollback leaked or double-freed physical frames"
    );
}

/// Full KPTI fail-closed self-test: `create_kpti_user_pml4` refuses any kernel
/// root whose `PML4[511]`, `PDPT[510]` (kernel image window), or `.kpti.text`
/// leaves are missing, and leaks zero physical frames across all failure paths.
pub fn run_kpti_island_fail_closed_self_test() {
    let baseline_stats = mm::buddy_allocator::get_allocator_stats()
        .expect("buddy allocator stats for KPTI island probe");
    let mut frame_alloc = FrameAllocator::new();
    let root = frame_alloc
        .allocate_frame()
        .expect("root frame for KPTI island probe");
    let island = frame_alloc
        .allocate_frame()
        .expect("PML4[511] PDPT frame for KPTI island probe");
    let empty_pd = frame_alloc
        .allocate_frame()
        .expect("empty PD frame for KPTI island probe");
    unsafe {
        zero_table(root);
        zero_table(island);
        zero_table(empty_pd);
    }
    let root_phys = root.start_address().as_u64() as usize;

    // 1. No PML4[511] at all.
    let result = create_kpti_user_pml4(root_phys);
    assert!(
        matches!(result, Err(ForkError::PageTableCopyFailed)),
        "a root without PML4[511] must not get a KPTI root: {result:?}"
    );

    // 2. PML4[511] without PDPT[510] (kernel image window).
    unsafe {
        phys_to_virt_table(root.start_address())[511].set_addr(
            island.start_address(),
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        );
    }
    let result = create_kpti_user_pml4(root_phys);
    assert!(
        matches!(result, Err(ForkError::PageTableCopyFailed)),
        "a root without PDPT[510] must not get a KPTI root: {result:?}"
    );

    // 3. PML4[511]/PDPT[510] pointing at an empty PD (`.kpti.text` unmapped).
    unsafe {
        phys_to_virt_table(island.start_address())[KPTI_IMAGE_PDPT_INDEX].set_addr(
            empty_pd.start_address(),
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        );
    }
    let result = create_kpti_user_pml4(root_phys);
    assert!(
        matches!(result, Err(ForkError::PageTableCopyFailed)),
        "a root without .kpti.text mappings must not get a KPTI root: {result:?}"
    );

    frame_alloc.deallocate_frame(empty_pd);
    frame_alloc.deallocate_frame(island);
    frame_alloc.deallocate_frame(root);
    let after_stats = mm::buddy_allocator::get_allocator_stats()
        .expect("buddy allocator stats after KPTI island probe");
    assert_eq!(
        after_stats.free_pages, baseline_stats.free_pages,
        "a refused KPTI root leaked or double-freed frames"
    );
}

/// Convert a physical address into a page-table view.
///
/// # Safety
///
/// The caller must ensure that the physical address points to a valid page table.
unsafe fn phys_to_virt_table(phys: PhysAddr) -> &'static mut PageTable {
    // 使用高半区直映访问物理内存
    let virt = mm::phys_to_virt(phys);
    let ptr = virt.as_mut_ptr::<PageTable>();
    &mut *ptr
}

/// 将物理帧清零
unsafe fn zero_table(frame: PhysFrame) {
    let virt = mm::phys_to_virt(frame.start_address());
    core::ptr::write_bytes(virt.as_mut_ptr::<u8>(), 0, 4096);
}

/// Debug-only verification of Buddy Invariant S2 (every order-0 frame returned
/// by `FrameAllocator::allocate_frame()` is already zeroed).
#[inline]
unsafe fn debug_assert_table_zeroed(frame: PhysFrame) {
    #[cfg(debug_assertions)]
    {
        let ptr = mm::phys_to_virt(frame.start_address()).as_ptr::<u64>();
        for i in 0..512 {
            debug_assert_eq!(
                *ptr.add(i),
                0,
                "Buddy Invariant S2 violated: non-zero order-0 page table frame"
            );
        }
    }
    #[cfg(not(debug_assertions))]
    let _ = frame;
}

/// private-frame rollback ledger for fresh address spaces.
/// The constructor allocates at most root + PDPT + PD + PT (the `PML4[0]`
/// skeleton); the copied higher-half entries are shared and never freed here.
struct FreshSpaceGuard {
    frames: [Option<PhysFrame<Size4KiB>>; 4],
    len: usize,
    committed: bool,
}

impl FreshSpaceGuard {
    fn new(root: PhysFrame<Size4KiB>) -> Self {
        let mut frames = [None; 4];
        frames[0] = Some(root);
        Self {
            frames,
            len: 1,
            committed: false,
        }
    }

    fn track(&mut self, frame: PhysFrame<Size4KiB>) -> Result<(), ForkError> {
        if self.len >= self.frames.len() {
            let mut allocator = FrameAllocator::new();
            allocator.deallocate_frame(frame);
            return Err(ForkError::PageTableCopyFailed);
        }
        self.frames[self.len] = Some(frame);
        self.len += 1;
        Ok(())
    }

    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for FreshSpaceGuard {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let mut allocator = FrameAllocator::new();
        for index in (0..self.len).rev() {
            if let Some(frame) = self.frames[index].take() {
                allocator.deallocate_frame(frame);
            }
        }
    }
}

/// 创建新的用户地址空间
///
/// 分配新的 PML4 页表并复制内核高半区映射（索引 256-511）。
/// 用户空间（索引 0-255）为空，供后续 ELF 加载使用。
///
/// # Returns
///
/// 成功返回新 PML4 的物理帧和物理地址，失败返回 ForkError
///
/// # Safety
///
/// 返回的页表必须在使用完毕后释放，否则会内存泄漏。
pub fn create_fresh_address_space() -> Result<(PhysFrame<Size4KiB>, usize), ForkError> {
    let mut frame_alloc = FrameAllocator::new();

    // 分配新的 PML4 帧
    let new_pml4_frame = frame_alloc
        .allocate_frame()
        .ok_or(ForkError::MemoryAllocationFailed)?;

    // Arm private-frame rollback immediately after root
    // allocation, before any subsequent fallible table construction.
    let mut construction_guard = FreshSpaceGuard::new(new_pml4_frame);

    // 清零新页表
    unsafe {
        zero_table(new_pml4_frame);
    }

    // 获取当前页表根（复制内核映射）
    // use the immutable boot CR3 template for fresh address
    // spaces. Cloning the active user CR3 during exec can import private old
    // image tables as stale supervisor-only aliases.
    let (current_frame, _) = crate::process::boot_cr3_template();

    // 递归页表槽索引 (PML4[510] 指向 PML4 自身)
    const RECURSIVE_INDEX: usize = 510;

    unsafe {
        let current_pml4 = phys_to_virt_table(current_frame.start_address());
        let new_pml4 = phys_to_virt_table(new_pml4_frame.start_address());

        // Approach A: PML4[0] gets a private, empty
        // skeleton down to the ELF window's page table; the boot identity map
        // of physical 0-4 GiB is not copied into user address spaces.
        build_user_low_skeleton(new_pml4, &mut frame_alloc, &mut construction_guard)?;

        // 复制内核高半区映射（索引 256-511）
        // 这些映射在所有进程间共享
        // + Issue #109 §1.1 (H4): snapshot shared high-half under KERNEL_PT_LOCK
        // and explicitly clear USER_ACCESSIBLE on kernel high-half entries.
        with_kernel_pt_lock(|| {
            for i in 256..512 {
                new_pml4[i] = current_pml4[i].clone();
                if !new_pml4[i].is_unused() {
                    let addr = new_pml4[i].addr();
                    let mut flags = new_pml4[i].flags();
                    flags.remove(PageTableFlags::USER_ACCESSIBLE);
                    new_pml4[i].set_addr(addr, flags);
                }
            }
        });

        // 【关键修复】设置新页表的递归映射
        // PML4[510] 必须指向新的 PML4 帧自身，而不是从 boot 页表复制的旧值
        // 这样 recursive_pml4() 等函数才能正确访问新页表的条目
        let recursive_flags =
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;
        new_pml4[RECURSIVE_INDEX].set_frame(new_pml4_frame, recursive_flags);
    }

    // Commit the guard — construction succeeded, no rollback needed.
    construction_guard.commit();

    let phys_addr = new_pml4_frame.start_address().as_u64() as usize;
    Ok((new_pml4_frame, phys_addr))
}

/// Shared read-only KPTI image Page Directory (`PDPT[510]`) for all real user
/// address spaces derived from the boot kernel's immutable `PML4[511]` PDPT.
///
/// Maps ONLY the present 4 KiB leaves of `.kpti.text` (R-X), `.kpti.data`
/// (RW-NX), and `.kpti.bss` (RW-NX, keeping designated IST guard pages unmapped).
/// Each user PML4 combines this shared `PDPT[510]` with a **private**
/// `user_island_pdpt` and **private** `PDPT[511]` per-address-space entry-stack
/// pages (`KPTI_USER_ENTRY_STACK_VA_BASE`) so saved user register frames are
/// never mapped into any other process's address space.
static SHARED_KPTI_ISLAND_SRC_PDPT: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);
static SHARED_KPTI_IMAGE_PD: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
/// Cached `PDPT[510]` word (stripped of A/D/U bits) that backs `SHARED_KPTI_IMAGE_PD`.
static SHARED_KPTI_ISLAND_PDPT510_WORD: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);
static SHARED_KPTI_ISLAND_LOCK: Mutex<()> = Mutex::new(());

/// Mask out hardware Accessed/Dirty (bits 5..6) and USER_ACCESSIBLE (bit 2)
/// when comparing `PDPT[510]` against the cached shared KPTI entry island.
const KPTI_PDPT_COMPARE_MASK: u64 = !((1u64 << 2) | (1u64 << 5) | (1u64 << 6));

/// High-half kernel image window mapped under `PML4[511] / PDPT[510]`.
const KPTI_IMAGE_WINDOW_START: u64 = 0xFFFF_FFFF_8000_0000;
const KPTI_IMAGE_WINDOW_END: u64 = 0xFFFF_FFFF_C000_0000;

#[inline]
fn kpti_island_word_matches(live_word: u64, cached_masked_word: u64) -> bool {
    (live_word & KPTI_PDPT_COMPARE_MASK) == cached_masked_word
}

#[inline]
fn shared_kpti_island_entries_match(kernel_pdpt: &PageTable) -> bool {
    let raw = (kernel_pdpt as *const PageTable).cast::<u64>();
    let live = unsafe { *raw.add(KPTI_IMAGE_PDPT_INDEX) };
    kpti_island_word_matches(
        live,
        SHARED_KPTI_ISLAND_PDPT510_WORD.load(Ordering::Relaxed),
    )
}

/// Verify that every non-empty KPTI linker section lies inside the
/// `PML4[511]/PDPT[510]` kernel image window and is page-aligned.
#[inline]
pub(crate) fn kpti_ranges_in_image_window(ranges: &security::KptiIslandRanges) -> bool {
    if !ranges.is_valid() {
        return false;
    }
    let span_ok = |start: u64, end: u64| -> bool {
        start == end || (start >= KPTI_IMAGE_WINDOW_START && end <= KPTI_IMAGE_WINDOW_END)
    };
    span_ok(ranges.text_start, ranges.text_end)
        && span_ok(ranges.data_start, ranges.data_end)
        && span_ok(ranges.bss_start, ranges.bss_end)
}

/// Resolve a 4 KiB mapping for `vaddr` (inside `PML4[511]/PDPT[510]`) from the
/// kernel's `PDPT[510]` Page Directory. Handles both 4 KiB page tables and
/// 2 MiB huge-page entries without mutating the source hierarchy.
unsafe fn lookup_kernel_image_4k_leaf(
    kernel_pd: &PageTable,
    vaddr: u64,
) -> Option<(PhysAddr, PageTableFlags)> {
    let pd_idx = ((vaddr >> 21) & 0x1ff) as usize;
    let pt_idx = ((vaddr >> 12) & 0x1ff) as usize;
    let pde = &kernel_pd[pd_idx];
    let pde_flags = pde.flags();
    if !pde_flags.contains(PageTableFlags::PRESENT) {
        return None;
    }
    if pde_flags.contains(PageTableFlags::HUGE_PAGE) {
        let base_phys = pde.addr().as_u64() & !0x1f_ffff;
        let phys = PhysAddr::new(base_phys + (pt_idx as u64) * 4096);
        let mut flags = pde_flags;
        flags.remove(PageTableFlags::HUGE_PAGE);
        return Some((phys, flags));
    }
    let pt_phys = pde.addr().as_u64();
    if !mm::page_table::page_table_frame_address_valid(pt_phys) {
        return None;
    }
    let pt = phys_to_virt_table(PhysAddr::new(pt_phys));
    let pte = &pt[pt_idx];
    let pte_flags = pte.flags();
    if !pte_flags.contains(PageTableFlags::PRESENT) {
        return None;
    }
    Some((pte.addr(), pte_flags))
}

/// Preflight-validate that `kernel_pd` maps EVERY required `.kpti.text` (R-X,
/// supervisor-only), `.kpti.data` (RW-NX, supervisor-only), and every usable
/// `.kpti.bss` page (RW-NX, supervisor-only), while every designated `.kpti.bss`
/// IST guard page (`security::is_kpti_bss_guard_page`) is unmapped.
unsafe fn validate_kpti_source_pd(
    kernel_pd: &PageTable,
    ranges: &security::KptiIslandRanges,
) -> bool {
    if !kpti_ranges_in_image_window(ranges) {
        return false;
    }
    let mut addr = ranges.text_start;
    while addr < ranges.text_end {
        let Some((_phys, flags)) = lookup_kernel_image_4k_leaf(kernel_pd, addr) else {
            return false;
        };
        if flags.intersects(
            PageTableFlags::USER_ACCESSIBLE | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE,
        ) {
            return false;
        }
        addr += 4096;
    }
    let mut addr = ranges.data_start;
    while addr < ranges.data_end {
        let Some((_phys, flags)) = lookup_kernel_image_4k_leaf(kernel_pd, addr) else {
            return false;
        };
        if flags.contains(PageTableFlags::USER_ACCESSIBLE)
            || !flags.contains(PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE)
        {
            return false;
        }
        addr += 4096;
    }
    if ranges.bss_start < ranges.bss_end {
        let mut any_present = false;
        let mut addr = ranges.bss_start;
        while addr < ranges.bss_end {
            let is_guard = security::is_kpti_bss_guard_page(addr);
            match lookup_kernel_image_4k_leaf(kernel_pd, addr) {
                Some((_phys, flags)) => {
                    // Designated IST guard pages must stay unmapped.
                    if is_guard {
                        return false;
                    }
                    if flags.contains(PageTableFlags::USER_ACCESSIBLE)
                        || !flags.contains(PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE)
                    {
                        return false;
                    }
                    any_present = true;
                }
                None => {
                    // Missing usable (non-guard) .kpti.bss page must fail closed.
                    if !is_guard {
                        return false;
                    }
                }
            }
            addr += 4096;
        }
        if !any_present {
            return false;
        }
    }
    true
}

/// Free a privately-owned minimal KPTI image PD (`PDPT[510]`) along with all
/// its child PT frames. Never frees the underlying kernel-image leaf frames
/// and MUST NOT be called on the permanent `SHARED_KPTI_IMAGE_PD`.
unsafe fn free_private_kpti_image_pd(pd_frame: PhysFrame<Size4KiB>) {
    let pd = phys_to_virt_table(pd_frame.start_address());
    for pde in pd.iter_mut() {
        if !pde.is_unused()
            && pde.flags().contains(PageTableFlags::PRESENT)
            && !pde.flags().contains(PageTableFlags::HUGE_PAGE)
        {
            let pt_frame: PhysFrame<Size4KiB> = PhysFrame::containing_address(pde.addr());
            pde.set_unused();
            mm::buddy_allocator::free_physical_pages_batch(&[pt_frame]);
        }
    }
    mm::buddy_allocator::free_physical_pages_batch(&[pd_frame]);
}

/// Free a privately-owned per-address-space KPTI entry-stack PD (`PDPT[511]`),
/// its child PT frame, and its private physical entry-stack leaf frames.
unsafe fn free_private_kpti_entry_stack_pd(pd_frame: PhysFrame<Size4KiB>) {
    let pd = phys_to_virt_table(pd_frame.start_address());
    let pde = &mut pd[security::KPTI_USER_ENTRY_STACK_PD_INDEX];
    if !pde.is_unused()
        && pde.flags().contains(PageTableFlags::PRESENT)
        && !pde.flags().contains(PageTableFlags::HUGE_PAGE)
    {
        let pt_frame: PhysFrame<Size4KiB> = PhysFrame::containing_address(pde.addr());
        pde.set_unused();
        let pt = phys_to_virt_table(pt_frame.start_address());
        for pte in pt.iter_mut().take(security::KPTI_USER_ENTRY_STACK_PAGES) {
            if !pte.is_unused() && pte.flags().contains(PageTableFlags::PRESENT) {
                let leaf: PhysFrame<Size4KiB> = PhysFrame::containing_address(pte.addr());
                #[cfg(feature = "mitigation_probe")]
                crate::mitigation_probe::note_entry_stack_freed(leaf.start_address().as_u64());
                pte.set_unused();
                mm::buddy_allocator::free_physical_pages_batch(&[leaf]);
            }
        }
        mm::buddy_allocator::free_physical_pages_batch(&[pt_frame]);
    }
    mm::buddy_allocator::free_physical_pages_batch(&[pd_frame]);
}

/// Free a per-user-PML4 `user_island_pdpt` (`PML4[511]`): always frees the
/// private per-address-space `PDPT[511]` entry-stack hierarchy and the PDPT
/// frame itself, and frees `PDPT[510]` only if it is not `SHARED_KPTI_IMAGE_PD`.
unsafe fn free_user_kpti_island_pdpt(pdpt_frame: PhysFrame<Size4KiB>) {
    let shared_image_pd = SHARED_KPTI_IMAGE_PD.load(Ordering::Acquire);
    let pdpt = phys_to_virt_table(pdpt_frame.start_address());

    // 1. Always free the private per-address-space entry-stack PD (`PDPT[511]`).
    let entry_pdpte = &mut pdpt[security::KPTI_USER_ENTRY_STACK_PDPT_INDEX];
    if !entry_pdpte.is_unused()
        && entry_pdpte.flags().contains(PageTableFlags::PRESENT)
        && !entry_pdpte.flags().contains(PageTableFlags::HUGE_PAGE)
    {
        let entry_pd_frame: PhysFrame<Size4KiB> = PhysFrame::containing_address(entry_pdpte.addr());
        entry_pdpte.set_unused();
        free_private_kpti_entry_stack_pd(entry_pd_frame);
    }

    // 2. Free `PDPT[510]` image PD only if it is privately owned (synthetic roots).
    let img_pdpte = &mut pdpt[KPTI_IMAGE_PDPT_INDEX];
    if !img_pdpte.is_unused()
        && img_pdpte.flags().contains(PageTableFlags::PRESENT)
        && !img_pdpte.flags().contains(PageTableFlags::HUGE_PAGE)
    {
        let img_pd_phys = img_pdpte.addr().as_u64();
        img_pdpte.set_unused();
        if shared_image_pd == 0 || img_pd_phys != shared_image_pd {
            free_private_kpti_image_pd(PhysFrame::containing_address(PhysAddr::new(img_pd_phys)));
        }
    }

    mm::buddy_allocator::free_physical_pages_batch(&[pdpt_frame]);
}

/// Allocate one pre-zeroed 4 KiB frame from `table_pool` or buddy allocator.
unsafe fn alloc_kpti_table_frame(
    table_pool: &mut Option<&mut CowTableFramePool>,
) -> Result<PhysFrame<Size4KiB>, ForkError> {
    let frame = if let Some(pool) = table_pool.as_deref_mut() {
        pool.alloc().ok_or(ForkError::MemoryAllocationFailed)?
    } else {
        let mut one = [PhysFrame::containing_address(PhysAddr::new(0)); 1];
        if mm::buddy_allocator::alloc_physical_pages_batch(&mut one) < 1 {
            return Err(ForkError::MemoryAllocationFailed);
        }
        one[0]
    };
    debug_assert_table_zeroed(frame);
    Ok(frame)
}

/// Build a page-granular minimal KPTI image PD (`PDPT[510]`) containing ONLY
/// the present 4 KiB leaves of `.kpti.text` (R-X), `.kpti.data` (RW-NX), and
/// usable `.kpti.bss` pages (RW-NX), keeping designated IST guard pages unmapped.
unsafe fn build_minimal_kpti_image_pd(
    kernel_pd: &PageTable,
    ranges: &security::KptiIslandRanges,
    table_pool: &mut Option<&mut CowTableFramePool>,
) -> Result<PhysFrame<Size4KiB>, ForkError> {
    let island_pd_frame = alloc_kpti_table_frame(table_pool)?;
    let branch_flags = PageTableFlags::PRESENT | PageTableFlags::WRITABLE;
    let island_pd = phys_to_virt_table(island_pd_frame.start_address());

    let spans: [(u64, u64, bool, bool); 3] = [
        // (start, end, is_code, allow_designated_guards)
        (ranges.text_start, ranges.text_end, true, false),
        (ranges.data_start, ranges.data_end, false, false),
        (ranges.bss_start, ranges.bss_end, false, true),
    ];

    for (start, end, is_code, allow_guards) in spans {
        let mut vaddr = start;
        while vaddr < end {
            let is_guard = allow_guards && security::is_kpti_bss_guard_page(vaddr);
            let Some((phys, _src_flags)) = lookup_kernel_image_4k_leaf(kernel_pd, vaddr) else {
                if is_guard {
                    vaddr += 4096;
                    continue;
                }
                free_private_kpti_image_pd(island_pd_frame);
                return Err(ForkError::PageTableCopyFailed);
            };
            if is_guard {
                free_private_kpti_image_pd(island_pd_frame);
                return Err(ForkError::PageTableCopyFailed);
            }
            let pd_idx = ((vaddr >> 21) & 0x1ff) as usize;
            let pt_idx = ((vaddr >> 12) & 0x1ff) as usize;
            if island_pd[pd_idx].is_unused() {
                let pt_frame = match alloc_kpti_table_frame(table_pool) {
                    Ok(frame) => frame,
                    Err(err) => {
                        free_private_kpti_image_pd(island_pd_frame);
                        return Err(err);
                    }
                };
                island_pd[pd_idx].set_frame(pt_frame, branch_flags);
            }
            let island_pt = phys_to_virt_table(island_pd[pd_idx].addr());
            let leaf_flags = if is_code {
                // Supervisor-only R-X (no WRITABLE, no NO_EXECUTE, no USER, no GLOBAL).
                PageTableFlags::PRESENT
            } else {
                // Supervisor-only RW-NX (no USER, no GLOBAL).
                PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE
            };
            island_pt[pt_idx].set_addr(phys, leaf_flags);
            vaddr += 4096;
        }
    }

    Ok(island_pd_frame)
}

/// Build the per-address-space private entry-stack PD (`PDPT[511]`) mapping
/// `KPTI_USER_ENTRY_STACK_VA_BASE .. +16 KiB` (`PD[511] / PT[0..4]`) to 4
/// newly allocated private physical frames owned exclusively by this user PML4.
unsafe fn build_private_kpti_entry_stack_pd(
    table_pool: &mut Option<&mut CowTableFramePool>,
) -> Result<PhysFrame<Size4KiB>, ForkError> {
    let entry_pd_frame = alloc_kpti_table_frame(table_pool)?;
    let entry_pt_frame = match alloc_kpti_table_frame(table_pool) {
        Ok(frame) => frame,
        Err(err) => {
            mm::buddy_allocator::free_prezeroed_pages_batch(&[entry_pd_frame]);
            return Err(err);
        }
    };

    let branch_flags = PageTableFlags::PRESENT | PageTableFlags::WRITABLE;
    let leaf_flags =
        PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;
    let entry_pd = phys_to_virt_table(entry_pd_frame.start_address());
    entry_pd[security::KPTI_USER_ENTRY_STACK_PD_INDEX].set_frame(entry_pt_frame, branch_flags);
    let entry_pt = phys_to_virt_table(entry_pt_frame.start_address());

    for page_idx in 0..security::KPTI_USER_ENTRY_STACK_PAGES {
        let leaf_frame = match alloc_kpti_table_frame(table_pool) {
            Ok(frame) => frame,
            Err(err) => {
                free_private_kpti_entry_stack_pd(entry_pd_frame);
                return Err(err);
            }
        };
        entry_pt[page_idx].set_addr(leaf_frame.start_address(), leaf_flags);
    }

    Ok(entry_pd_frame)
}

/// Resolve the direct-map (`PML4[273]`) top virtual address of CPU `cpu_id`'s
/// private 256-byte entry-stack slot inside `user_pml4_phys`, or `0` if invalid.
///
/// # Safety
///
/// `user_pml4_phys` must be a valid physical address of a KPTI user PML4 built
/// by `create_kpti_user_pml4()`.
pub(crate) unsafe fn kpti_user_entry_stack_kern_top(user_pml4_phys: u64, cpu_id: usize) -> u64 {
    if user_pml4_phys == 0 || cpu_id >= 64 {
        return 0;
    }
    let user_pml4 = phys_to_virt_table(PhysAddr::new(user_pml4_phys & !0xfff));
    let pml4e = &user_pml4[511];
    if !pml4e.flags().contains(PageTableFlags::PRESENT) {
        return 0;
    }
    let pdpt = phys_to_virt_table(pml4e.addr());
    let pdpte = &pdpt[security::KPTI_USER_ENTRY_STACK_PDPT_INDEX];
    if !pdpte.flags().contains(PageTableFlags::PRESENT)
        || pdpte.flags().contains(PageTableFlags::HUGE_PAGE)
    {
        return 0;
    }
    let pd = phys_to_virt_table(pdpte.addr());
    let pde = &pd[security::KPTI_USER_ENTRY_STACK_PD_INDEX];
    if !pde.flags().contains(PageTableFlags::PRESENT)
        || pde.flags().contains(PageTableFlags::HUGE_PAGE)
    {
        return 0;
    }
    let pt = phys_to_virt_table(pde.addr());
    const SLOTS_PER_PAGE: usize = (4096 / security::KPTI_USER_ENTRY_STACK_SLOT_BYTES) as usize;
    let page_idx = cpu_id / SLOTS_PER_PAGE;
    let slot_in_page = (cpu_id % SLOTS_PER_PAGE) as u64;
    let pte = &pt[page_idx];
    if !pte.flags().contains(PageTableFlags::PRESENT) {
        return 0;
    }
    let phys_top =
        pte.addr().as_u64() + (slot_in_page + 1) * security::KPTI_USER_ENTRY_STACK_SLOT_BYTES;
    mm::phys_to_virt(PhysAddr::new(phys_top)).as_u64()
}

fn try_get_shared_kpti_image_pd(
    src_pdpt_phys: u64,
    kernel_pdpt: &PageTable,
    kernel_pd: &PageTable,
    ranges: &security::KptiIslandRanges,
    mut table_pool: Option<&mut CowTableFramePool>,
) -> Result<Option<PhysFrame<Size4KiB>>, ForkError> {
    if src_pdpt_phys == 0 {
        return Ok(None);
    }
    if SHARED_KPTI_ISLAND_SRC_PDPT.load(Ordering::Acquire) == src_pdpt_phys {
        let cached = SHARED_KPTI_IMAGE_PD.load(Ordering::Relaxed);
        if cached != 0 && shared_kpti_island_entries_match(kernel_pdpt) {
            return Ok(Some(PhysFrame::containing_address(PhysAddr::new(cached))));
        }
        return Ok(None);
    }

    // Only share for the live boot kernel's immutable `PML4[511]` PDPT so
    // synthetic probe roots retain private allocation/rollback accounting.
    let boot_cr3 = crate::process::boot_cr3_phys();
    if boot_cr3 == 0 {
        return Ok(None);
    }
    let boot_pdpt_phys = unsafe {
        let boot_pml4 = phys_to_virt_table(PhysAddr::new(boot_cr3));
        if !kernel_stack_pdpt_entry_ready(&boot_pml4[511]) {
            return Ok(None);
        }
        boot_pml4[511].addr().as_u64()
    };
    if src_pdpt_phys != boot_pdpt_phys {
        return Ok(None);
    }

    let _guard = SHARED_KPTI_ISLAND_LOCK.lock();
    if SHARED_KPTI_ISLAND_SRC_PDPT.load(Ordering::Acquire) == src_pdpt_phys {
        let cached = SHARED_KPTI_IMAGE_PD.load(Ordering::Relaxed);
        if cached != 0 && shared_kpti_island_entries_match(kernel_pdpt) {
            return Ok(Some(PhysFrame::containing_address(PhysAddr::new(cached))));
        }
        return Ok(None);
    }

    // Validate all `.kpti.*` leaves (and designated guard pages) once before
    // building the shared boot image PD.
    if unsafe { !validate_kpti_source_pd(kernel_pd, ranges) } {
        return Err(ForkError::PageTableCopyFailed);
    }

    let image_pd_frame =
        unsafe { build_minimal_kpti_image_pd(kernel_pd, ranges, &mut table_pool)? };
    let pdpt510_word = unsafe {
        let raw_src = (kernel_pdpt as *const PageTable).cast::<u64>();
        *raw_src.add(KPTI_IMAGE_PDPT_INDEX) & KPTI_PDPT_COMPARE_MASK
    };
    let image_pd_phys = image_pd_frame.start_address().as_u64();
    SHARED_KPTI_ISLAND_PDPT510_WORD.store(pdpt510_word, Ordering::Relaxed);
    SHARED_KPTI_IMAGE_PD.store(image_pd_phys, Ordering::Release);
    SHARED_KPTI_ISLAND_SRC_PDPT.store(src_pdpt_phys, Ordering::Release);
    Ok(Some(image_pd_frame))
}

/// KPTI: Create a user-mode PML4 root for full KPTI dual page tables.
///
/// The user PML4 provides full Meltdown isolation under the user CR3:
/// - **User half (PML4[0..255])**: Shares the same sub-table pointers as the
///   kernel PML4.
/// - **Kernel half (PML4[256..510])**: Empty — direct map, recursive slot, and
///   all non-island kernel mappings are absent.
/// - **Minimal image island (PML4[511] / PDPT[510])**: Maps ONLY the present
///   4 KiB pages of `.kpti.text` (R-X), `.kpti.data` (RW-NX), and usable
///   `.kpti.bss` pages (RW-NX, keeping designated IST guard pages unmapped),
///   all supervisor-only.
/// - **Per-address-space private entry stacks (PML4[511] / PDPT[511])**: Maps
///   `KPTI_USER_ENTRY_STACK_VA_BASE..+16 KiB` (`PD[511]/PT[0..4]`) to private
///   physical frames owned exclusively by this address space, so no other
///   process on any CPU maps another process's saved register frames.
pub fn create_kpti_user_pml4(
    kernel_pml4_phys: usize,
) -> Result<(PhysFrame<Size4KiB>, usize), ForkError> {
    create_kpti_user_pml4_with_pool(kernel_pml4_phys, None)
}

fn create_kpti_user_pml4_with_pool(
    kernel_pml4_phys: usize,
    mut table_pool: Option<&mut CowTableFramePool>,
) -> Result<(PhysFrame<Size4KiB>, usize), ForkError> {
    // Mask low 12 bits defensively (PCID bits may be present in raw CR3 values)
    let kernel_pml4_phys = kernel_pml4_phys & !0xFFF;
    if kernel_pml4_phys == 0 {
        return Err(ForkError::PageTableCopyFailed);
    }

    /// User-half boundary: PML4 indices 0..255
    const USER_HALF_END: usize = 256;
    /// Recursive page table slot — must be empty in user PML4
    const RECURSIVE_INDEX: usize = 510;
    /// Entry island slot — contains ONLY the minimal `.kpti.*` image island +
    /// per-address-space private entry-stack window
    const ENTRY_ISLAND_INDEX: usize = 511;

    let kernel_pml4_frame: PhysFrame<Size4KiB> =
        PhysFrame::containing_address(PhysAddr::new(kernel_pml4_phys as u64));
    let kpti_ranges = security::kpti_island_ranges();

    // Validate `PML4[511]` and `PDPT[510]` UP FRONT in O(1) before allocating
    // any frames, so malformed roots fail closed with zero allocator churn.
    let (island_flags, src_pdpt_phys, kernel_pdpt_ref, kernel_pd_ref) = unsafe {
        let kernel_pml4 = phys_to_virt_table(kernel_pml4_frame.start_address());
        if !kernel_stack_pdpt_entry_ready(&kernel_pml4[ENTRY_ISLAND_INDEX]) {
            return Err(ForkError::PageTableCopyFailed);
        }
        let mut flags = kernel_pml4[ENTRY_ISLAND_INDEX].flags();
        flags.remove(PageTableFlags::USER_ACCESSIBLE);
        let pdpt_addr = kernel_pml4[ENTRY_ISLAND_INDEX].addr();
        let kernel_pdpt = phys_to_virt_table(pdpt_addr);
        if !kernel_stack_pdpt_entry_ready(&kernel_pdpt[KPTI_IMAGE_PDPT_INDEX]) {
            return Err(ForkError::PageTableCopyFailed);
        }
        let kernel_pd = phys_to_virt_table(kernel_pdpt[KPTI_IMAGE_PDPT_INDEX].addr());
        (flags, pdpt_addr.as_u64(), kernel_pdpt, kernel_pd)
    };

    // Fast path: reuse the shared immutable minimal KPTI image PD (`PDPT[510]`)
    // for live boot kernel roots (O(1) on cache hits). Synthetic probe roots
    // validate their source PD and build a private image PD.
    let shared_image_pd = try_get_shared_kpti_image_pd(
        src_pdpt_phys,
        kernel_pdpt_ref,
        kernel_pd_ref,
        &kpti_ranges,
        table_pool.as_deref_mut(),
    )?;
    let (image_pd_frame, image_pd_is_private) = if let Some(shared_pd) = shared_image_pd {
        (shared_pd, false)
    } else {
        if unsafe { !validate_kpti_source_pd(kernel_pd_ref, &kpti_ranges) } {
            return Err(ForkError::PageTableCopyFailed);
        }
        let private_pd =
            unsafe { build_minimal_kpti_image_pd(kernel_pd_ref, &kpti_ranges, &mut table_pool)? };
        (private_pd, true)
    };

    // Allocate the private per-address-space `user_island_pdpt`, `PDPT[511]`
    // private entry-stack hierarchy, and `user_pml4_frame`, with full rollback
    // on any OOM so zero frames are ever leaked.
    let user_island_pdpt_frame = match unsafe { alloc_kpti_table_frame(&mut table_pool) } {
        Ok(frame) => frame,
        Err(err) => {
            if image_pd_is_private {
                unsafe {
                    free_private_kpti_image_pd(image_pd_frame);
                }
            }
            return Err(err);
        }
    };

    let branch_flags = PageTableFlags::PRESENT | PageTableFlags::WRITABLE;
    unsafe {
        let island_pdpt = phys_to_virt_table(user_island_pdpt_frame.start_address());
        island_pdpt[KPTI_IMAGE_PDPT_INDEX].set_frame(image_pd_frame, branch_flags);
    }

    let entry_stack_pd_frame = match unsafe { build_private_kpti_entry_stack_pd(&mut table_pool) } {
        Ok(frame) => frame,
        Err(err) => {
            unsafe {
                free_user_kpti_island_pdpt(user_island_pdpt_frame);
            }
            return Err(err);
        }
    };

    unsafe {
        let island_pdpt = phys_to_virt_table(user_island_pdpt_frame.start_address());
        island_pdpt[security::KPTI_USER_ENTRY_STACK_PDPT_INDEX]
            .set_frame(entry_stack_pd_frame, branch_flags);
    }

    let user_pml4_frame = match unsafe { alloc_kpti_table_frame(&mut table_pool) } {
        Ok(frame) => frame,
        Err(err) => {
            unsafe {
                free_user_kpti_island_pdpt(user_island_pdpt_frame);
            }
            return Err(err);
        }
    };

    unsafe {
        let kernel_pml4 = phys_to_virt_table(kernel_pml4_frame.start_address());
        let user_pml4 = phys_to_virt_table(user_pml4_frame.start_address());

        // ── Share user-half entries (PML4[0..255]) ──
        const _: () = assert!(core::mem::size_of::<PageTableEntry>() == 8);
        let src_ptr = (kernel_pml4 as *const PageTable).cast::<u64>();
        let dst_ptr = (user_pml4 as *mut PageTable).cast::<u64>();
        let mut base = 0usize;
        while base < USER_HALF_END {
            let w0 = *src_ptr.add(base);
            let w1 = *src_ptr.add(base + 1);
            let w2 = *src_ptr.add(base + 2);
            let w3 = *src_ptr.add(base + 3);
            let w4 = *src_ptr.add(base + 4);
            let w5 = *src_ptr.add(base + 5);
            let w6 = *src_ptr.add(base + 6);
            let w7 = *src_ptr.add(base + 7);
            if (w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) != 0 {
                if w0 != 0 {
                    *dst_ptr.add(base) = w0;
                }
                if w1 != 0 {
                    *dst_ptr.add(base + 1) = w1;
                }
                if w2 != 0 {
                    *dst_ptr.add(base + 2) = w2;
                }
                if w3 != 0 {
                    *dst_ptr.add(base + 3) = w3;
                }
                if w4 != 0 {
                    *dst_ptr.add(base + 4) = w4;
                }
                if w5 != 0 {
                    *dst_ptr.add(base + 5) = w5;
                }
                if w6 != 0 {
                    *dst_ptr.add(base + 6) = w6;
                }
                if w7 != 0 {
                    *dst_ptr.add(base + 7) = w7;
                }
            }
            base += 8;
        }

        // ── Ensure no recursive mapping ──
        user_pml4[RECURSIVE_INDEX].set_unused();

        // ── Attach per-address-space KPTI island PDPT (PML4[511]) ──
        user_pml4[ENTRY_ISLAND_INDEX].set_frame(user_island_pdpt_frame, island_flags);
    }

    let phys_addr = user_pml4_frame.start_address().as_u64() as usize;
    #[cfg(feature = "mitigation_probe")]
    unsafe {
        crate::mitigation_probe::inspect(kernel_pml4_phys as u64, phys_addr as u64);
    }
    Ok((user_pml4_frame, phys_addr))
}

/// PDPT index under `PML4[511]` holding the high-half kernel image (and the
/// page-granular `.kpti.text`/`.kpti.data`/`.kpti.bss` entry island).
pub(crate) const KPTI_IMAGE_PDPT_INDEX: usize = 510;

/// First PML4[511] PDPT entry of the kernel-stack region (unmapped in user PML4).
pub(crate) const KPTI_ISLAND_FIRST_PDPT: usize = ((mm::KSTACK_REGION_BASE >> 30) & 0x1ff) as usize;
const _: () = assert!(KPTI_ISLAND_FIRST_PDPT == 506);

/// Last PML4[511] PDPT entry of the kernel-stack region (unmapped in user PML4).
pub(crate) const KSTACK_LAST_PDPT: usize = (((mm::KSTACK_REGION_END - 1) >> 30) & 0x1ff) as usize;
const _: () = assert!(KSTACK_LAST_PDPT == 507);

/// Verify a non-leaf page-table entry is a present, writable, supervisor-only
/// non-huge pointer to a valid physical page-table frame.
pub(crate) fn kernel_stack_pdpt_entry_ready(entry: &PageTableEntry) -> bool {
    let flags = entry.flags();
    flags.contains(PageTableFlags::PRESENT | PageTableFlags::WRITABLE)
        && !flags.intersects(PageTableFlags::HUGE_PAGE | PageTableFlags::USER_ACCESSIBLE)
        && mm::page_table::page_table_frame_address_valid(entry.addr().as_u64())
}

/// Detach and sparse-clear a KPTI user PML4 root without returning its root
/// frame to PCP/buddy yet. Releases this user PML4's private `user_island_pdpt`,
/// its private `PDPT[511]` per-address-space entry-stack frames/tables, and any
/// private `PDPT[510]` image PD (synthetic probe roots only; the permanent
/// boot-shared `SHARED_KPTI_IMAGE_PD` is never freed). Returns the pre-zeroed
/// user PML4 root frame.
///
/// # Safety
///
/// The caller must ensure `user_memory_space` is not loaded in any CPU's CR3
/// and is exclusively owned by teardown.
pub(crate) unsafe fn detach_and_zero_kpti_user_pml4(
    user_memory_space: usize,
) -> Option<PhysFrame<Size4KiB>> {
    if user_memory_space == 0 {
        return None;
    }

    let root_frame: PhysFrame<Size4KiB> =
        PhysFrame::containing_address(PhysAddr::new(user_memory_space as u64));

    const _: () = assert!(core::mem::size_of::<PageTableEntry>() == 8);
    const _: () = assert!(core::mem::size_of::<PageTable>() == 512 * 8);
    const ENTRY_ISLAND_INDEX: usize = 511;
    let user_pml4 = phys_to_virt_table(root_frame.start_address());
    if !user_pml4[ENTRY_ISLAND_INDEX].is_unused() {
        let pdpt_phys = user_pml4[ENTRY_ISLAND_INDEX].addr();
        user_pml4[ENTRY_ISLAND_INDEX].set_unused();
        free_user_kpti_island_pdpt(PhysFrame::containing_address(pdpt_phys));
    }
    let raw = &mut *(user_pml4 as *mut PageTable).cast::<[u64; 512]>();
    let mut base = 0usize;
    while base < 512 {
        let w0 = raw[base];
        let w1 = raw[base + 1];
        let w2 = raw[base + 2];
        let w3 = raw[base + 3];
        let w4 = raw[base + 4];
        let w5 = raw[base + 5];
        let w6 = raw[base + 6];
        let w7 = raw[base + 7];
        if (w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) != 0 {
            if w0 != 0 {
                raw[base] = 0;
            }
            if w1 != 0 {
                raw[base + 1] = 0;
            }
            if w2 != 0 {
                raw[base + 2] = 0;
            }
            if w3 != 0 {
                raw[base + 3] = 0;
            }
            if w4 != 0 {
                raw[base + 4] = 0;
            }
            if w5 != 0 {
                raw[base + 5] = 0;
            }
            if w6 != 0 {
                raw[base + 6] = 0;
            }
            if w7 != 0 {
                raw[base + 7] = 0;
            }
        }
        base += 8;
    }
    Some(root_frame)
}

pub fn free_kpti_user_pml4(user_memory_space: usize) {
    if let Some(root) = unsafe { detach_and_zero_kpti_user_pml4(user_memory_space) } {
        // SAFETY: `detach_and_zero_kpti_user_pml4` verified/cleared all 512 u64s.
        unsafe {
            mm::buddy_allocator::free_prezeroed_pages_batch(&[root]);
        }
    }
}

/// Approach A: give a fresh user address space a
/// private, empty skeleton for PML4[0]: PDPT, PDPT[0]'s PD and the empty page
/// table at PD[2], the ELF window at 4-6 MiB. Every entry is P|W|U (the leaf
/// decides access) and nothing is shared with the kernel.
///
/// This replaces `deep_copy_identity_for_user`, which copied the boot identity
/// map of physical 0-4 GiB into every user address space as supervisor
/// entries: ring 0 could be steered through it, and under KPTI
/// the user root carried it as well, so all low physical memory, kernel frames
/// included, stayed mapped while ring 3 ran. The kernel reaches physical memory
/// through the high-half direct map, MMIO through high-half windows, and the BSP
/// runs on a high-half stack; the identity map now exists in the boot page
/// table only.
unsafe fn build_user_low_skeleton(
    new_pml4: &mut PageTable,
    frame_alloc: &mut FrameAllocator,
    construction_guard: &mut FreshSpaceGuard,
) -> Result<(), ForkError> {
    const PDPT_IDX: usize = 0; // 0-1 GiB
    const PD_IDX: usize = 2; // 4-6 MiB: the ELF window
    let parent =
        PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE;

    let mut fresh_table = || -> Result<PhysFrame<Size4KiB>, ForkError> {
        let frame = frame_alloc
            .allocate_frame()
            .ok_or(ForkError::MemoryAllocationFailed)?;
        construction_guard.track(frame)?;
        zero_table(frame);
        Ok(frame)
    };
    let pdpt_frame = fresh_table()?;
    let pd_frame = fresh_table()?;
    let pt_frame = fresh_table()?;

    let pdpt = phys_to_virt_table(pdpt_frame.start_address());
    let pd = phys_to_virt_table(pd_frame.start_address());
    pd[PD_IDX].set_frame(pt_frame, parent);
    pdpt[PDPT_IDX].set_frame(pd_frame, parent);
    new_pml4[0].set_frame(pdpt_frame, parent);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fork_swap_charge_rolls_back_before_commit_and_survives_slot_sharing() {
        use crate::cgroup::{self, CgroupControllers};
        let _context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let _cg_reg = cgroup::THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let cg = cgroup::create_cgroup(0, CgroupControllers::MEMORY).unwrap();
        let id = cg.id();
        const PAGE: u64 = 4096;
        cgroup::charge_swap(id, PAGE);
        for commit in [false, true] {
            let mut guard = ForkChargeGuard::new(id);
            cgroup::charge_swap(id, PAGE);
            guard.swap_bytes = PAGE;
            assert_eq!(cg.get_stats().memory_swap_current, 2 * PAGE);
            if commit {
                guard.commit();
            }
            drop(guard);
            let expected = if commit { 2 * PAGE } else { PAGE };
            assert_eq!(cg.get_stats().memory_swap_current, expected);
            assert_eq!(cg.get_stats().memory_current, 0);
        }
        cgroup::uncharge_swap(id, 2 * PAGE);
        cgroup::delete_cgroup(id).unwrap();
    }

    #[test]
    fn inline_leaf_updates_and_table_frames_spill_to_heap_cleanly() {
        let mut leaves = InlineLeafUpdates::new();
        let total_leaves = COW_INLINE_LEAVES + 12;
        for i in 0..total_leaves {
            let item = LeafUpdate {
                entry_ptr: core::ptr::null_mut(),
                original_flags: PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE,
                phys_addr: PhysAddr::new(0x10_0000 + (i as u64) * 4096),
                virt_addr: 0x5000_0000 + i * 4096,
                ref_delta: (i & 3) as u32,
                shared: i % 5 == 0,
                mmio: false,
                is_huge_2m: false,
            };
            leaves.try_push(item).expect("push leaf update");
        }
        assert_eq!(leaves.len(), total_leaves);
        assert!(matches!(leaves, InlineLeafUpdates::Heap(_)));
        let mut idx = 0usize;
        leaves.for_each(|item| {
            assert_eq!(item.phys_addr.as_u64(), 0x10_0000 + (idx as u64) * 4096);
            assert_eq!(item.ref_delta, (idx & 3) as u32);
            assert_eq!(item.shared, idx % 5 == 0);
            idx += 1;
        });
        assert_eq!(idx, total_leaves);

        let mut frames = InlineTableFrames::new();
        let total_frames = COW_INLINE_TABLES + 6;
        for i in 0..total_frames {
            let frame = PhysFrame::containing_address(PhysAddr::new(0x20_0000 + (i as u64) * 4096));
            frames.try_push(frame).expect("push table frame");
        }
        assert_eq!(frames.len(), total_frames);
        assert!(matches!(frames, InlineTableFrames::Heap(_)));
    }

    #[test]
    fn chunked_leaf_updates_spans_multiple_chunks_within_buddy_budget() {
        // Each chunk must stay well below the 4 MiB buddy order-10 ceiling.
        assert!(
            COW_LEAF_CHUNK_LEN * core::mem::size_of::<LeafUpdate>() <= 64 * 1024,
            "leaf chunk must remain <= 64 KiB"
        );

        let mut leaves = InlineLeafUpdates::new();
        let total_leaves = COW_LEAF_CHUNK_LEN * 2 + 137;
        for i in 0..total_leaves {
            leaves
                .try_push(LeafUpdate {
                    entry_ptr: core::ptr::null_mut(),
                    original_flags: PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE,
                    phys_addr: PhysAddr::new(0x40_0000 + (i as u64) * 4096),
                    virt_addr: 0x7000_0000 + i * 4096,
                    ref_delta: 0,
                    shared: i % 7 == 0,
                    mmio: false,
                    is_huge_2m: false,
                })
                .expect("push across multiple chunks");
        }
        assert_eq!(leaves.len(), total_leaves);
        if let InlineLeafUpdates::Heap(ref chunked) = leaves {
            assert_eq!(chunked.chunks.len(), 3);
            assert_eq!(chunked.chunks.class(), mm::HeapClass::CoreProcess);
            for chunk in &chunked.chunks {
                assert_eq!(chunk.class(), mm::HeapClass::CoreProcess);
                assert_eq!(chunk.capacity(), COW_LEAF_CHUNK_LEN);
            }
            assert_eq!(chunked.chunks[0].len(), COW_LEAF_CHUNK_LEN);
            assert_eq!(chunked.chunks[1].len(), COW_LEAF_CHUNK_LEN);
            assert_eq!(chunked.chunks[2].len(), 137);
        } else {
            panic!("expected multi-chunk heap storage");
        }

        // Verify indexed mutation across chunk boundaries.
        for boundary in [
            0usize,
            COW_LEAF_CHUNK_LEN - 1,
            COW_LEAF_CHUNK_LEN,
            total_leaves - 1,
        ] {
            leaves.get_mut(boundary).ref_delta = (boundary as u32) + 1;
            assert_eq!(leaves.get(boundary).ref_delta, (boundary as u32) + 1);
            assert_eq!(
                leaves.get(boundary).phys_addr.as_u64(),
                0x40_0000 + (boundary as u64) * 4096
            );
        }

        // Verify reverse-order prefix rollback across chunk boundaries.
        let prefix = COW_LEAF_CHUNK_LEN + 5;
        let mut visited = 0usize;
        let mut expected_idx = prefix;
        leaves.for_each_rev_mut_prefix(prefix, |item| {
            expected_idx -= 1;
            assert_eq!(
                item.phys_addr.as_u64(),
                0x40_0000 + (expected_idx as u64) * 4096
            );
            item.ref_delta = 99;
            visited += 1;
        });
        assert_eq!(visited, prefix);
        assert_eq!(expected_idx, 0);
        assert_eq!(leaves.get(0).ref_delta, 99);
        assert_eq!(leaves.get(prefix - 1).ref_delta, 99);
        assert_eq!(leaves.get(prefix).ref_delta, 0);
        assert_eq!(leaves.get(total_leaves - 1).ref_delta, total_leaves as u32);
    }

    #[test]
    fn cow_ranges_clip_partial_tables_and_preserve_tagged_endpoints() {
        let mut sorted = InlineSharedRanges::new();
        sorted.try_push((0x1000, 0x3000)).unwrap();
        sorted.try_push((0x400000, 0x801000)).unwrap();
        sorted.insert_vdso((0x200000, 0x202000)).unwrap();
        let mut cursor = sorted.as_slice();
        let mut tagged = &[(0x1000, 0x3001), (0x3000, 0x4000)][..];
        assert_eq!(
            first_fork_overlap(&mut tagged, 0x2000, 0x3000, true),
            Some((0x1000, 0x3001))
        );
        assert_eq!(
            first_fork_overlap(&mut tagged, 0x3000, 0x4000, true),
            Some((0x3000, 0x4000))
        );
        for base in (0..0xc00000).step_by(0x200000) {
            let mut window = fork_range_window(&mut cursor, base, base + 0x200000, false);
            for va in (base..base + 0x200000).step_by(0x1000) {
                let reference = sorted
                    .as_slice()
                    .iter()
                    .copied()
                    .find(|&(start, end)| va < end && va + 0x1000 > start);
                assert_eq!(
                    first_fork_overlap(&mut window, va, va + 0x1000, false),
                    reference
                );
            }
        }
    }

    #[test]
    fn cow_clone_plan_tracks_only_private_writable_user_transitions() {
        let mut plan = CowClonePlan::new();
        let mut entry = PageTableEntry::new();

        // Read-only user leaf -> does not narrow WRITABLE.
        entry.set_addr(
            PhysAddr::new(0x1000),
            PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE,
        );
        plan.record_leaf(&mut entry, 0x40_0000, false, false)
            .unwrap();
        assert_eq!(plan.write_protected_count, 0);

        // Already-CoW user leaf -> WRITABLE already 0.
        entry.set_addr(
            PhysAddr::new(0x2000),
            PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | cow_flag(),
        );
        plan.record_leaf(&mut entry, 0x40_1000, false, false)
            .unwrap();
        assert_eq!(plan.write_protected_count, 0);

        // Shared writable user leaf -> stays writable, does not narrow.
        entry.set_addr(
            PhysAddr::new(0x3000),
            PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PageTableFlags::WRITABLE,
        );
        plan.record_leaf(&mut entry, 0x40_2000, true, false)
            .unwrap();
        assert_eq!(plan.write_protected_count, 0);

        // Supervisor writable leaf -> ignored.
        entry.set_addr(
            PhysAddr::new(0x4000),
            PageTableFlags::PRESENT | PageTableFlags::WRITABLE,
        );
        plan.record_leaf(&mut entry, 0x40_3000, false, false)
            .unwrap();
        assert_eq!(plan.write_protected_count, 0);

        // Private writable user leaves -> tracked up to COW_MAX_TARGETED_FLUSH_PAGES,
        // count continues past the cap so caller switches to full AS flush.
        entry.set_addr(
            PhysAddr::new(0x5000),
            PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PageTableFlags::WRITABLE,
        );
        for i in 0..(COW_MAX_TARGETED_FLUSH_PAGES + 3) {
            let va = 0x50_0000 + i * 4096;
            plan.record_leaf(&mut entry, va, false, false).unwrap();
        }
        assert_eq!(plan.write_protected_count, COW_MAX_TARGETED_FLUSH_PAGES + 3);
        for i in 0..COW_MAX_TARGETED_FLUSH_PAGES {
            assert_eq!(
                plan.write_protected_addrs[i],
                VirtAddr::new((0x50_0000 + i * 4096) as u64)
            );
        }
    }

    #[test]
    fn cow_table_frame_pool_serves_and_returns_unused_frames() {
        use core::cell::Cell;

        let mut pool = CowTableFramePool::new();
        let next_phys = Cell::new(0x20_0000u64);
        let refill_calls = Cell::new(0usize);
        let oom_fallback_calls = Cell::new(0usize);
        let alloc_fn = |out: &mut [PhysFrame<Size4KiB>]| -> usize {
            let call = refill_calls.get() + 1;
            refill_calls.set(call);
            let give = if call == 1 {
                out.len()
            } else if call == 2 {
                3
            } else {
                0
            };
            for slot in out.iter_mut().take(give) {
                let p = next_phys.get();
                *slot = PhysFrame::containing_address(PhysAddr::new(p));
                next_phys.set(p + 4096);
            }
            give
        };
        let oom_fallback = || -> Option<PhysFrame<Size4KiB>> {
            let calls = oom_fallback_calls.get() + 1;
            oom_fallback_calls.set(calls);
            if calls == 1 {
                let p = next_phys.get();
                next_phys.set(p + 4096);
                Some(PhysFrame::containing_address(PhysAddr::new(p)))
            } else {
                None
            }
        };

        // First refill serves COW_TABLE_POOL_REFILL frames with one batch call.
        for i in 0..COW_TABLE_POOL_REFILL {
            let f = pool
                .alloc_with_fallback(alloc_fn, oom_fallback)
                .expect("first batch frame");
            assert_eq!(f.start_address().as_u64(), 0x20_0000 + (i as u64) * 4096);
        }
        assert_eq!(refill_calls.get(), 1);
        assert_eq!(oom_fallback_calls.get(), 0);

        // Partial best-effort refill (3 < 8) must NOT invoke OOM fallback.
        let extra = pool
            .alloc_with_fallback(alloc_fn, oom_fallback)
            .expect("second batch frame");
        assert_eq!(
            extra.start_address().as_u64(),
            0x20_0000 + (COW_TABLE_POOL_REFILL as u64) * 4096
        );
        assert_eq!(refill_calls.get(), 2);
        assert_eq!(oom_fallback_calls.get(), 0);

        let mut returned: alloc::vec::Vec<u64> = alloc::vec::Vec::new();
        pool.drain_unused_with(|slice| {
            returned.extend(slice.iter().map(|f| f.start_address().as_u64()));
        });
        assert_eq!(
            returned,
            alloc::vec![
                0x20_0000 + ((COW_TABLE_POOL_REFILL + 1) as u64) * 4096,
                0x20_0000 + ((COW_TABLE_POOL_REFILL + 2) as u64) * 4096,
            ]
        );

        // Only zero-frame best-effort exhaustion invokes the single mandatory OOM fallback.
        let rescued = pool
            .alloc_with_fallback(alloc_fn, oom_fallback)
            .expect("mandatory single-frame fallback");
        assert_eq!(
            rescued.start_address().as_u64(),
            0x20_0000 + ((COW_TABLE_POOL_REFILL + 3) as u64) * 4096
        );
        assert_eq!(refill_calls.get(), 3);
        assert_eq!(oom_fallback_calls.get(), 1);

        // Full exhaustion returns None cleanly.
        assert!(pool.alloc_with_fallback(alloc_fn, oom_fallback).is_none());
        assert_eq!(refill_calls.get(), 4);
        assert_eq!(oom_fallback_calls.get(), 2);
    }

    #[test]
    fn kpti_island_word_match_ignores_uad_and_catches_structural_drift() {
        let base = 0x0000_0001_2345_0000u64
            | PageTableFlags::PRESENT.bits()
            | PageTableFlags::WRITABLE.bits()
            | PageTableFlags::NO_EXECUTE.bits();
        let cached = base & KPTI_PDPT_COMPARE_MASK;

        // Hardware Accessed/Dirty updates and stripped USER_ACCESSIBLE bit match.
        assert!(kpti_island_word_matches(base, cached));
        assert!(kpti_island_word_matches(
            base | PageTableFlags::ACCESSED.bits()
                | PageTableFlags::DIRTY.bits()
                | PageTableFlags::USER_ACCESSIBLE.bits(),
            cached
        ));

        // Any physical frame change or structural flag change must force private fallback.
        assert!(!kpti_island_word_matches(base + 0x1000, cached));
        assert!(!kpti_island_word_matches(
            base & !PageTableFlags::PRESENT.bits(),
            cached
        ));
        assert!(!kpti_island_word_matches(
            base & !PageTableFlags::WRITABLE.bits(),
            cached
        ));
        assert!(!kpti_island_word_matches(
            base | PageTableFlags::HUGE_PAGE.bits(),
            cached
        ));
        assert!(!kpti_island_word_matches(
            base & !PageTableFlags::NO_EXECUTE.bits(),
            cached
        ));
    }

    #[test]
    fn kpti_island_ranges_window_validation() {
        let valid = security::KptiIslandRanges {
            text_start: 0xFFFF_FFFF_8020_0000,
            text_end: 0xFFFF_FFFF_8020_4000,
            data_start: 0xFFFF_FFFF_8040_0000,
            data_end: 0xFFFF_FFFF_8040_6000,
            bss_start: 0xFFFF_FFFF_8060_0000,
            bss_end: 0xFFFF_FFFF_80A0_0000,
        };
        assert!(kpti_ranges_in_image_window(&valid));

        // Empty .kpti.text must fail closed.
        let empty_text = security::KptiIslandRanges {
            text_end: valid.text_start,
            ..valid
        };
        assert!(!kpti_ranges_in_image_window(&empty_text));

        // Unaligned boundary must fail closed.
        let unaligned = security::KptiIslandRanges {
            data_start: valid.data_start + 0x10,
            ..valid
        };
        assert!(!kpti_ranges_in_image_window(&unaligned));

        // Range outside PML4[511]/PDPT[510] (e.g., KSTACK_REGION in PDPT[506]) must fail closed.
        let out_of_window = security::KptiIslandRanges {
            bss_start: mm::KSTACK_REGION_BASE,
            bss_end: mm::KSTACK_REGION_BASE + 0x4000,
            ..valid
        };
        assert!(!kpti_ranges_in_image_window(&out_of_window));

        // Both data and bss empty must fail closed.
        let no_data = security::KptiIslandRanges {
            data_end: valid.data_start,
            bss_end: valid.bss_start,
            ..valid
        };
        assert!(!kpti_ranges_in_image_window(&no_data));
    }

    #[test]
    fn fork_mm_reservation_rejects_and_waits_for_fork_inhibit() {
        extern crate std;
        let mm = Arc::new(crate::process::MmLock::new(crate::process::MmState::new(
            0x40_0000,
        )));

        // Active `fork_inhibit` prevents non-blocking `try_acquire`.
        mm.lock().fork_inhibit = 1;
        assert!(matches!(
            ForkMmReservation::try_acquire(&mm),
            Err(ForkError::MmapTransientState)
        ));

        // Background thread observes `fork_waiters == 1` while `acquire_waiting`
        // waits, then releases `fork_inhibit` to unblock `acquire_waiting`.
        let mm_bg = Arc::clone(&mm);
        let releaser = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
            while mm_bg.lock().fork_waiters == 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "acquire_waiting must advertise fork_waiters while blocked"
                );
                std::thread::yield_now();
            }
            mm_bg.lock().fork_inhibit = 0;
        });
        let resv = ForkMmReservation::acquire_waiting(Arc::clone(&mm))
            .expect("fork reservation must succeed once fork_inhibit drains");
        assert!(mm.lock().fork_in_progress);
        assert_eq!(mm.lock().fork_waiters, 0);
        drop(resv);
        assert!(!mm.lock().fork_in_progress);
        releaser.join().unwrap();
    }

    #[test]
    fn elf_demand_fault_post_io_migration_retries_instead_of_fatal_charge() {
        mm::publish_heap_budgets();
        let old_cg = crate::cgroup::create_cgroup(0, crate::cgroup::CgroupControllers::MEMORY)
            .expect("create old_cg");
        let new_cg = crate::cgroup::create_cgroup(0, crate::cgroup::CgroupControllers::MEMORY)
            .expect("create new_cg");
        old_cg
            .set_limit(crate::cgroup::CgroupLimits {
                memory_max: Some(1),
                ..Default::default()
            })
            .expect("set old_cg memory_max");

        let mut proc = crate::process::Process::new(901, 0, "elf-mig".into(), 0);
        proc.state = crate::process::ProcessState::Running;
        proc.memory_space = 0x2000;
        proc.cgroup_id = old_cg.id();
        let exec_gen = proc.mm.lock().mm_exec_gen;
        let proc_arc = crate::owner_lock::OwnerCpuMutex::new(proc);

        // 1. Still in exhausted `old_cg`: memory charge fails OutOfMemory.
        {
            let p = proc_arc.lock();
            let mm = p.mm.lock();
            assert!(matches!(
                charge_demand_fault_page_locked(&p, &mm, old_cg.id(), exec_gen, 4096),
                Err(ElfDemandFaultError::OutOfMemory)
            ));
        }

        // 2. Migrated to `new_cg` during throttled backing read and `old_cg` deleted:
        //    charging against stale `old_cg` MUST return Retry instead of Fatal!
        proc_arc.lock().cgroup_id = new_cg.id();
        let _ = crate::cgroup::delete_cgroup(old_cg.id());
        {
            let p = proc_arc.lock();
            let mm = p.mm.lock();
            assert!(matches!(
                charge_demand_fault_page_locked(&p, &mm, old_cg.id(), exec_gen, 4096),
                Err(ElfDemandFaultError::Retry)
            ));
        }

        // 3. Retry under `new_cg` succeeds cleanly.
        {
            let p = proc_arc.lock();
            let mm = p.mm.lock();
            assert!(charge_demand_fault_page_locked(&p, &mm, new_cg.id(), exec_gen, 4096).is_ok());
        }
        crate::cgroup::uncharge_memory(new_cg.id(), 4096);

        // 4. Stale `mm_exec_gen` also returns Retry.
        {
            let p = proc_arc.lock();
            let mm = p.mm.lock();
            assert!(matches!(
                charge_demand_fault_page_locked(
                    &p,
                    &mm,
                    new_cg.id(),
                    exec_gen.wrapping_add(1),
                    4096
                ),
                Err(ElfDemandFaultError::Retry)
            ));
        }

        let _ = crate::cgroup::delete_cgroup(new_cg.id());
    }

    #[test]
    fn fork_clones_shared_anon_region_so_child_mprotect_isolates_parent_prot() {
        mm::publish_heap_budgets();
        const PROT_NONE: i32 = 0;
        const PROT_READ: i32 = 1;
        const PROT_WRITE: i32 = 2;
        const PROT_RW: i32 = PROT_READ | PROT_WRITE;

        let mut parent_mm = crate::process::MmState::new(0x1000_0000);
        let shared_base = 0x2000_0000usize;
        let dontfork_base = 0x2001_0000usize;

        let parent_region =
            SharedAnonRegion::try_new(shared_base, 0x2000, PROT_RW).expect("shared anon region");
        let dontfork_region =
            SharedAnonRegion::try_new(dontfork_base, 0x1000, PROT_RW).expect("dontfork region");

        parent_mm
            .shared_regions
            .try_insert(shared_base, Arc::clone(&parent_region))
            .expect("insert shared region");
        parent_mm
            .shared_regions
            .try_insert(dontfork_base, dontfork_region)
            .expect("insert dontfork region");
        parent_mm
            .madv_flags
            .try_insert(
                dontfork_base,
                (dontfork_base + 0x1000, crate::process::VMA_MADV_DONTFORK),
            )
            .expect("insert madv dontfork");

        let child_regions =
            clone_shared_regions_for_fork(&parent_mm, 64, true).expect("clone shared regions");

        // MADV_DONTFORK region must not be inherited.
        assert!(!child_regions.contains_key(&dontfork_base));

        let child_region = child_regions
            .get(&shared_base)
            .expect("child inherited shared region");

        // Parent and child must have distinct SharedAnonRegion handles sharing
        // the exact same SharedAnonPages backing.
        assert!(!Arc::ptr_eq(&parent_region, child_region));
        assert_eq!(
            parent_region.backing_identity(),
            child_region.backing_identity()
        );
        assert_eq!(parent_region.prot(), PROT_RW);
        assert_eq!(child_region.prot(), PROT_RW);

        // Child mprotect(PROT_READ) and mprotect(PROT_NONE) must never alter
        // the parent's region protection.
        child_region.set_prot(PROT_READ);
        assert_eq!(child_region.prot(), PROT_READ);
        assert_eq!(parent_region.prot(), PROT_RW);

        child_region.set_prot(PROT_NONE);
        assert_eq!(child_region.prot(), PROT_NONE);
        assert_eq!(parent_region.prot(), PROT_RW);

        // Pages installed into the shared backing remain visible to both sides.
        let installed = SharedPage {
            phys_addr: 0x4000_2000,
            owner: 0,
            secret_aliases: 0,
            is_alias: false,
        };
        assert_eq!(parent_region.page_count, 2);
        parent_region.with_slot_mut(1, |slot| {
            *slot = Some(installed);
        });
        assert_eq!(
            child_region.with_slot_ref(1, |slot| slot.map(|p| p.phys_addr)),
            Some(0x4000_2000)
        );
        // Clear the synthetic physical address before drop so Drop does not
        // try to release a fake frame to PAGE_REF_COUNT.
        parent_region.with_slot_mut(1, |slot| {
            *slot = None;
        });
    }

    #[test]
    fn shared_anon_cgroup_registry_reuses_freed_slots_o1_and_btree_lookup_matches_bounds() {
        // 1. O(1) free-list reuse in SHARED_ANON_CGROUP_REGISTRY: allocate a batch,
        //    drop half, and assert new registrations reuse freed slots without growing
        //    the registry's slot vector.
        let mut kept: alloc::vec::Vec<Arc<SharedAnonPages>> = alloc::vec::Vec::new();
        let mut dropped: alloc::vec::Vec<Arc<SharedAnonPages>> = alloc::vec::Vec::new();
        for i in 0..64 {
            let pages = SharedAnonPages::try_new(0x1000).expect("shared anon pages");
            assert_ne!(
                pages.registry_slot.load(Ordering::Acquire),
                UNREGISTERED_SHARED_ANON_SLOT
            );
            if i % 2 == 0 {
                kept.push(pages);
            } else {
                dropped.push(pages);
            }
        }
        let peak_slots = SHARED_ANON_CGROUP_REGISTRY.lock().slots.len();
        let freed_slots: alloc::vec::Vec<usize> = dropped
            .iter()
            .map(|p| p.registry_slot.load(Ordering::Acquire))
            .collect();
        drop(dropped);

        let mut reused: alloc::vec::Vec<Arc<SharedAnonPages>> = alloc::vec::Vec::new();
        for _ in 0..32 {
            let pages = SharedAnonPages::try_new(0x1000).expect("reused shared anon pages");
            let slot = pages.registry_slot.load(Ordering::Acquire);
            assert!(
                freed_slots.contains(&slot),
                "new registration must pop from O(1) free list (got slot {slot})"
            );
            reused.push(pages);
        }
        assert_eq!(
            SHARED_ANON_CGROUP_REGISTRY.lock().slots.len(),
            peak_slots,
            "reusing freed slots must not grow SHARED_ANON_CGROUP_REGISTRY"
        );
        drop(reused);
        drop(kept);

        // 2. BTreeMap range(..=page_base).next_back() shared-region lookup semantics
        //    across boundary pages and gaps.
        let mut mm = crate::process::MmState::new(0x4000_0000);
        let r1 = SharedAnonRegion::try_new(0x1000_0000, 0x2000, 3).unwrap();
        let r2 = SharedAnonRegion::try_new(0x1000_5000, 0x3000, 3).unwrap();
        mm.shared_regions.try_insert(0x1000_0000, r1).unwrap();
        mm.shared_regions.try_insert(0x1000_5000, r2).unwrap();

        let lookup = |addr: usize| -> Option<usize> {
            let page_base = addr & !0xfff;
            mm.shared_regions
                .range(..=page_base)
                .next_back()
                .and_then(|(&base, region)| {
                    let end = base.saturating_add(region.page_count.saturating_mul(0x1000));
                    (page_base < end).then_some(base)
                })
        };
        assert_eq!(lookup(0x0fff_f000), None);
        assert_eq!(lookup(0x1000_0000), Some(0x1000_0000));
        assert_eq!(lookup(0x1000_1fff), Some(0x1000_0000));
        assert_eq!(lookup(0x1000_2000), None);
        assert_eq!(lookup(0x1000_4fff), None);
        assert_eq!(lookup(0x1000_5000), Some(0x1000_5000));
        assert_eq!(lookup(0x1000_7abc), Some(0x1000_5000));
        assert_eq!(lookup(0x1000_8000), None);
    }

    #[test]
    fn fork_prepare_child_state_clone_newuser_grants_caps_and_clears_ambient_keepcaps() {
        mm::publish_heap_budgets();
        crate::cgroup::init();

        let [parent_pid, child_pid_newns, child_pid_same] =
            crate::process::reserve_test_pids::<3>();
        struct PlaceholderCleanup([ProcessId; 3]);
        impl Drop for PlaceholderCleanup {
            fn drop(&mut self) {
                let mut table = crate::process::PROCESS_TABLE.lock();
                for pid in self.0 {
                    if let Some(slot) = table.get_mut(pid) {
                        *slot = None;
                    }
                }
            }
        }
        let _cleanup = PlaceholderCleanup([parent_pid, child_pid_newns, child_pid_same]);

        let parent_arc = crate::process::Process::try_new_pcb(
            parent_pid,
            1,
            crate::process::ProcessNameSnapshot::from_parts("fork-userns-p", ""),
            120,
        )
        .expect("parent pcb");
        let child_newns_arc = crate::process::Process::try_new_pcb(
            child_pid_newns,
            parent_pid,
            crate::process::ProcessNameSnapshot::from_parts("fork-userns-c1", ""),
            120,
        )
        .expect("child1 pcb");
        child_newns_arc.lock().state = crate::process::ProcessState::Provisioning;
        let child_same_arc = crate::process::Process::try_new_pcb(
            child_pid_same,
            parent_pid,
            crate::process::ProcessNameSnapshot::from_parts("fork-userns-c2", ""),
            120,
        )
        .expect("child2 pcb");
        child_same_arc.lock().state = crate::process::ProcessState::Provisioning;

        let make_unpriv_creds = || {
            let mut creds = crate::process::Credentials::with_ids(1000, 1000, 1000, 1000);
            creds.suid = 1000;
            creds.fsuid = 1000;
            creds.sgid = 1000;
            creds.fsgid = 1000;
            creds.cap_effective = 0;
            creds.cap_permitted = 0;
            creds.cap_inheritable = 1u64 << 5;
            creds.cap_bounding = 0;
            creds.cap_ambient = 1u64 << 5;
            creds.keepcaps = true;
            creds
        };

        let child_user_ns = crate::user_namespace::UserNamespace::new_child(
            crate::user_namespace::ROOT_USER_NAMESPACE.clone(),
        )
        .expect("child user_ns");

        // 1. With `clone_config.new_user_ns = Some(...)`: child receives CAP_VALID_MASK
        //    in effective/permitted/bounding while clearing inheritable/ambient/keepcaps.
        {
            let mut parent = parent_arc.lock();
            let rlimit_nproc = parent.effective_rlimits()[crate::process::RLIMIT_NPROC];
            let mut child_creds = make_unpriv_creds();
            prepare_fork_child_credentials_for_user_ns(&mut child_creds, &parent.user_ns, true);
            child_newns_arc
                .lock()
                .shared_credentials()
                .hosted_mutate_credentials(|c| *c = child_creds);
            parent.mm.lock().fork_in_progress = true;
            let mut cfg = ForkCloneConfig::default();
            cfg.new_user_ns = Some(Arc::clone(&child_user_ns));
            let res = fork_prepare_child_state(
                &mut parent,
                &child_newns_arc,
                0x1000,
                rlimit_nproc,
                crate::signal_frame::SignalFrameTracker::new(),
                &mut cfg,
            );
            parent.mm.lock().fork_in_progress = false;
            assert!(
                res.is_ok(),
                "fork_prepare_child_state(CLONE_NEWUSER) failed: {:?}",
                res.err()
            );
        }
        {
            let creds_arc = child_newns_arc.lock().shared_credentials();
            let auth = creds_arc.begin_authorization();
            let c = auth.read();
            assert_eq!(c.cap_effective, crate::process::CAP_VALID_MASK);
            assert_eq!(c.cap_permitted, crate::process::CAP_VALID_MASK);
            assert_eq!(c.cap_bounding, crate::process::CAP_VALID_MASK);
            assert_eq!(c.cap_inheritable, 0);
            assert_eq!(c.cap_ambient, 0);
            assert!(!c.keepcaps);
        }

        // 2. Without `CLONE_NEWUSER`: child retains the unprivileged credential set verbatim.
        {
            let mut parent = parent_arc.lock();
            let rlimit_nproc = parent.effective_rlimits()[crate::process::RLIMIT_NPROC];
            let mut child_creds = make_unpriv_creds();
            prepare_fork_child_credentials_for_user_ns(&mut child_creds, &parent.user_ns, false);
            child_same_arc
                .lock()
                .shared_credentials()
                .hosted_mutate_credentials(|c| *c = child_creds);
            parent.mm.lock().fork_in_progress = true;
            let mut cfg = ForkCloneConfig::default();
            let res = fork_prepare_child_state(
                &mut parent,
                &child_same_arc,
                0x1000,
                rlimit_nproc,
                crate::signal_frame::SignalFrameTracker::new(),
                &mut cfg,
            );
            parent.mm.lock().fork_in_progress = false;
            assert!(
                res.is_ok(),
                "fork_prepare_child_state(same userns) failed: {:?}",
                res.err()
            );
        }
        {
            let creds_arc = child_same_arc.lock().shared_credentials();
            let auth = creds_arc.begin_authorization();
            let c = auth.read();
            assert_eq!(c.cap_effective, 0);
            assert_eq!(c.cap_permitted, 0);
            assert_eq!(c.cap_inheritable, 1u64 << 5);
            assert_eq!(c.cap_ambient, 1u64 << 5);
            assert!(c.keepcaps);
        }
    }
}
