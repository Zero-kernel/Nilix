//! Linux Security Module (LSM) Hook Infrastructure for Zero-OS
//!
//! This module provides a flexible hook-based security framework inspired by
//! Linux's LSM, allowing pluggable security policies to control kernel operations.
//!
//! # Architecture
//!
//! ```text
//! +------------------+     +------------------+
//! | Kernel Subsystem | --> | LSM Hook         |
//! | (syscall/vfs/ipc)|     | (hook_xxx_yyy)   |
//! +------------------+     +------------------+
//!                                  |
//!                                  v
//!                          +------------------+
//!                          | Active Policy    |
//!                          | (LsmPolicy impl) |
//!                          +------------------+
//!                                  |
//!                          +-------+-------+
//!                          |               |
//!                          v               v
//!                     Ok(()) = allow   Err = deny
//! ```
//!
//! # Feature Gate
//!
//! The `lsm` feature controls whether policy enforcement is active:
//! - `lsm` feature enabled: Hooks call the active policy
//! - `lsm` feature disabled: All hooks return Ok(()) (no overhead)
//!
//! # Callback Pattern
//!
//! To avoid cyclic dependencies with kernel_core, this module uses a callback
//! pattern for getting current process context. Call `register_context_provider()`
//! during kernel initialization.
//!
//! # Usage
//!
//! ```rust,ignore
//! // In syscall handler:
//! let ctx = SyscallCtx::from_current(syscall_nr, &args);
//! lsm::hook_syscall_enter(&ctx)?;
//!
//! // ... execute syscall ...
//!
//! lsm::hook_syscall_exit(&ctx, result);
//! ```

#![no_std]
#![allow(unused_imports)]
#![allow(clippy::fn_to_numeric_cast)]

extern crate alloc;

extern crate drivers;

use cap::{CapId, CapRights};
use core::sync::atomic::{AtomicPtr, Ordering};
use spin::Mutex;

// Audit integration (only when LSM feature is enabled)
#[cfg(feature = "lsm")]
use audit::{emit_lsm_denial, AuditLsmReason, AuditObject, AuditSubject};

pub mod ima;
pub mod policy;

#[cfg(any(test, not(target_os = "none")))]
pub use ima::set_ima_mode;
pub use ima::{
    compute_evm_tag, hash_ima_path, hmac_sha256, ima_measure_and_appraise,
    ima_measure_and_appraise_digest, ima_measurement_log, ima_mode, ima_reference_count,
    ima_status, register_reference_hash, set_evm_key, try_raise_ima_mode, EvmMetadata,
    ImaMeasurement, ImaMode, ImaPolicy, StackedLsmPolicy, IMA_POLICY, MAX_STACKED_LSMS,
};
pub use policy::{
    run_secure_baseline_self_test, DenyAllPolicy, LsmError, LsmPolicy, LsmResult, PermissivePolicy,
    SecureBaselinePolicy, LSM_ATTR_CURRENT, LSM_ATTR_EXEC, LSM_ATTR_FSCREATE, LSM_ATTR_KEYCREATE,
    LSM_ATTR_PREV, LSM_ATTR_SOCKCREATE, SECURE_BASELINE,
};
#[cfg(feature = "syscall_test")]
pub use policy::{SyscallTestPolicy, SYSCALL_TEST_POLICY};

/// guest-oracle support, compiled only into `syscall_test` kernels.
///
/// A child of the ring-3 oracle marks its own pid for one arm with the
/// test-only `prctl` option [`PR_SYSCALL_TEST_LSM_MARK`]; task teardown clears
/// its marks before PID reuse. The kernel has no `set*id` syscall, so the mark
/// cannot be a credential; the child stays root, every DAC check in front of
/// the LSM (`get_robust_list`'s cross-group check, the exec bit, `kill`) still
/// passes, and only the LSM tells it apart.
#[cfg(feature = "syscall_test")]
pub mod syscall_test {
    use super::ProcessId;
    use core::sync::atomic::{AtomicUsize, Ordering};

    /// `prctl(PR_SYSCALL_TEST_LSM_MARK, arm)`: mark the caller for `arm`, or
    /// clear every mark with [`ARM_NONE`]. Outside Linux's option space.
    pub const PR_SYSCALL_TEST_LSM_MARK: i32 = 0x5A4C_534D;
    /// Clear both marks and any armed lookup.
    pub const ARM_NONE: u64 = 0;
    /// `SyscallTestPolicy` denies its oracle hooks for the marked pid.
    pub const ARM_DENY: u64 = 1;
    /// For the marked pid, the first `ProcessCtx::from_current` of each
    /// syscall returns `None`, driving that site's missing-subject arm.
    pub const ARM_NO_SUBJECT: u64 = 2;

    /// Marked pids; 0 = none.
    static DENY_PID: AtomicUsize = AtomicUsize::new(0);
    static NO_SUBJECT_PID: AtomicUsize = AtomicUsize::new(0);
    /// Pid whose next `ProcessCtx::from_current` fails; 0 = none.
    static LOST_SUBJECT_PID: AtomicUsize = AtomicUsize::new(0);

    /// The `prctl` option: mark `pid` (the caller) for `arm`, or clear.
    pub fn mark(arm: u64, pid: ProcessId) -> Result<(), ()> {
        match arm {
            ARM_NONE => {
                DENY_PID.store(0, Ordering::Release);
                NO_SUBJECT_PID.store(0, Ordering::Release);
                LOST_SUBJECT_PID.store(0, Ordering::Release);
            }
            ARM_DENY => DENY_PID.store(pid, Ordering::Release),
            ARM_NO_SUBJECT => NO_SUBJECT_PID.store(pid, Ordering::Release),
            _ => return Err(()),
        }
        Ok(())
    }

    /// Clear only this exiting task's marks, before it can be reaped/reused.
    /// A concurrent oracle may have marked a different task; preserve it.
    pub fn clear_task(pid: ProcessId) {
        for mark in [&DENY_PID, &NO_SUBJECT_PID, &LOST_SUBJECT_PID] {
            let _ = mark.compare_exchange(pid, 0, Ordering::AcqRel, Ordering::Acquire);
        }
    }

    /// Whether `SyscallTestPolicy` denies this subject.
    pub(crate) fn denied(pid: ProcessId) -> bool {
        pid != 0 && DENY_PID.load(Ordering::Acquire) == pid
    }

    fn no_subject(pid: ProcessId) -> bool {
        pid != 0 && NO_SUBJECT_PID.load(Ordering::Acquire) == pid
    }

    /// Syscall entry (`SyscallCtx::from_current`, which itself never fails
    /// here): arm a marked caller for one lost lookup in this syscall. An
    /// unmarked caller clears an arm left for its pid (a recycled pid).
    pub(crate) fn note_syscall_entry(pid: ProcessId) {
        if no_subject(pid) {
            LOST_SUBJECT_PID.store(pid, Ordering::Release);
        } else if LOST_SUBJECT_PID.load(Ordering::Relaxed) == pid {
            let _ = LOST_SUBJECT_PID.compare_exchange(pid, 0, Ordering::AcqRel, Ordering::Relaxed);
        }
    }

    /// `ProcessCtx::from_current`: whether this is the armed lookup.
    pub(crate) fn take_lost_subject(pid: ProcessId) -> bool {
        no_subject(pid)
            && LOST_SUBJECT_PID
                .compare_exchange(pid, 0, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::policy::{LsmPolicy, PermissivePolicy, SYSCALL_TEST_POLICY};
        use crate::{ProcessCtx, SignalCtx};

        /// The marks are global; the two tests below must not interleave.
        static MARKS: spin::Mutex<()> = spin::Mutex::new(());

        #[test]
        fn exiting_task_clears_marks_before_pid_reuse() {
            let _marks = MARKS.lock();
            mark(ARM_DENY, 41).unwrap();
            mark(ARM_NO_SUBJECT, 41).unwrap();
            note_syscall_entry(41);
            clear_task(42);
            assert!(denied(41) && no_subject(41));
            clear_task(41);
            assert!(!denied(41) && !no_subject(41));
            assert_eq!(LOST_SUBJECT_PID.load(Ordering::Acquire), 0);
            note_syscall_entry(41);
            assert!(!take_lost_subject(41), "recycled PID starts unmarked");
            mark(ARM_DENY, 42).unwrap();
            clear_task(41);
            assert!(denied(42), "another task's mark survives");
            clear_task(42);
        }

        #[test]
        fn lsm_lost_subject_is_one_lookup_per_marked_syscall() {
            let _marks = MARKS.lock();
            mark(ARM_NO_SUBJECT, 41).unwrap();
            note_syscall_entry(41);
            assert!(!take_lost_subject(42), "another pid");
            assert!(take_lost_subject(41));
            assert!(!take_lost_subject(41), "one lookup only");
            note_syscall_entry(41);
            mark(ARM_NO_SUBJECT, 43).unwrap();
            note_syscall_entry(41);
            assert!(
                !take_lost_subject(41),
                "an unmarked entry clears its pid's arm"
            );
            note_syscall_entry(43);
            mark(ARM_NONE, 43).unwrap();
            assert!(!take_lost_subject(43), "clearing drops an armed lookup");
            assert!(mark(3, 43).is_err(), "unknown arm");
            assert!(!no_subject(0) && !denied(0));
        }

        #[test]
        fn lsm_test_policy_denies_only_the_marker() {
            let _marks = MARKS.lock();
            mark(ARM_DENY, 7).unwrap();
            let marked = ProcessCtx::new(7, 7, 0, 0, 0, 0);
            let root = ProcessCtx::new(8, 8, 0, 0, 0, 0);
            let signal = SignalCtx {
                target_pid: 7,
                sig: 0,
                cap: None,
            };
            let policy = &SYSCALL_TEST_POLICY;
            for subject in [&marked, &root] {
                let denied = subject.pid == 7;
                assert_eq!(policy.task_exec(subject, 1).is_err(), denied);
                assert_eq!(policy.signal_send(subject, &signal).is_err(), denied);
                assert_eq!(policy.ptrace(subject, &root, 0).is_err(), denied);
                assert_eq!(
                    policy.memory_mmap(subject, 0, 4096, 3, 0x22).is_err(),
                    denied
                );
                assert_eq!(policy.memory_mprotect(subject, 0, 4096, 1).is_err(), denied);
                assert_eq!(policy.file_permission(subject, 1, 0).is_err(), denied);
                assert!(policy.kpatch_load(subject, 1).is_ok());
                assert!(policy.kpatch_enable(subject, 1).is_ok());
                assert!(policy.kpatch_disable(subject, 1).is_ok());
                assert!(policy.kpatch_unload(subject, 1).is_ok());
            }
            assert_eq!(policy.priority(), PermissivePolicy.priority());
        }
    }
}

// ============================================================================
// Local Type Definitions (to avoid cyclic dependency with kernel_core/vfs)
// ============================================================================

/// Process identifier type (matches kernel_core::ProcessId)
pub type ProcessId = usize;

/// Process credentials (matches kernel_core::Credentials)
#[derive(Debug, Clone, Copy)]
pub struct Credentials {
    pub uid: u32,
    pub gid: u32,
    pub euid: u32,
    pub egid: u32,
}

/// Open flags for file operations (simplified from vfs::OpenFlags)
#[derive(Debug, Clone, Copy)]
pub struct OpenFlags(pub u32);

impl OpenFlags {
    /// Read-only flag
    pub const O_RDONLY: u32 = 0;
    /// Write-only flag
    pub const O_WRONLY: u32 = 1;
    /// Read-write flag
    pub const O_RDWR: u32 = 2;
    /// Create if not exists
    pub const O_CREAT: u32 = 0o100;
    /// Exclusive create
    pub const O_EXCL: u32 = 0o200;
    /// Truncate
    pub const O_TRUNC: u32 = 0o1000;
    /// Append
    pub const O_APPEND: u32 = 0o2000;

    #[inline]
    pub fn is_readable(&self) -> bool {
        (self.0 & 3) != Self::O_WRONLY
    }

    #[inline]
    pub fn is_writable(&self) -> bool {
        (self.0 & 3) != Self::O_RDONLY
    }

    #[inline]
    pub fn raw(&self) -> u32 {
        self.0
    }
}

// ============================================================================
// Capability Operation Constants
// ============================================================================

/// Capability operation codes for LSM hook_task_cap_modify.
///
/// These match the AuditCapOperation enum values for consistency
/// between LSM hooks and audit events.
pub mod cap_op {
    /// Capability allocation operation.
    pub const ALLOCATE: u32 = 1;
    /// Capability revocation operation.
    pub const REVOKE: u32 = 2;
    /// Capability delegation operation.
    pub const DELEGATE: u32 = 3;
}

/// Cpuset management operation codes for [`hook_sched_cpuset`].
pub mod cpuset_op {
    /// Create a child cpuset.
    pub const CREATE: u32 = 1;
    /// Destroy an empty cpuset.
    pub const DESTROY: u32 = 2;
    /// Replace a cpuset's CPU mask.
    pub const SET_CPUS: u32 = 3;
}

/// ptrace-access modes for [`hook_ptrace`], with Linux's
/// `PTRACE_MODE_*` values.
pub mod ptrace_op {
    /// Read another task's state (`PTRACE_MODE_READ`), as `get_robust_list` does.
    pub const READ: u32 = 0x01;
    /// Attach/inspect another task (`PTRACE_MODE_ATTACH`), as `pidfd_getfd` / `ptrace` do.
    pub const ATTACH: u32 = 0x02;
}

// ============================================================================
// Hook Coverage Census (R190-1, INV-SEC-02 / INV-SEC-03)
// ============================================================================

/// One dormant hook family (see [`FEATURE_ABSENT_HOOKS`]).
pub struct FeatureAbsentHook {
    /// The `hook_*` function name.
    pub hook: &'static str,
    /// x86-64 syscall numbers that would expose the feature. The hosted
    /// kernel-core dispatcher test requires each to have no dispatch arm, or
    /// only an arm whose handler is a known fixed-errno stub.
    pub syscalls: &'static [u64],
    /// Why the feature is unreachable today.
    pub reason: &'static str,
}

/// Hook families that have no caller because the kernel feature
/// they mediate does not exist yet.
///
/// INV-SEC-02: every `pub fn hook_*` in this crate either has a production
/// caller outside `kernel/lsm` or is listed here with the boundary that keeps
/// the feature unreachable. Two hosted gates enforce the boundary:
/// - `kernel/tests/lsm_hook_census.rs` fails if a hook is neither wired nor
///   listed, if a listed hook is referenced from production code, or if a
///   guarded private API (capability delegation, IPC endpoints) gains a caller
///   that does not name its hook.
/// - The kernel-core `dispatch_parity_tests` fail if any syscall
///   number below gains a dispatch arm, unless the arm is a known fixed-errno
///   stub.
///
/// So adding, for example, `setuid` or `shmget` as a dispatch arm, or giving
/// a pinned fixed-errno stub (chmod, chown, link) a real body, requires
/// removing the entry, and then the census requires the hook to be called.
/// A family wired for some of its syscalls only moves to
/// [`PARTIALLY_WIRED_HOOKS`], which keeps the rest fenced.
/// All current hook families have a production caller. The census keeps
/// the exemption table empty.
pub const FEATURE_ABSENT_HOOKS: &[FeatureAbsentHook] = &[];

/// A wired hook family that some of its syscalls do not reach yet
/// (see [`PARTIALLY_WIRED_HOOKS`]).
pub struct PartiallyWiredHook {
    /// The `hook_*` function name. It has a production caller, so it is not
    /// in [`FEATURE_ABSENT_HOOKS`].
    pub hook: &'static str,
    /// Dispatched syscall numbers whose handler calls `hook`.
    pub wired: &'static [u64],
    /// Syscall numbers that would expose the family through an entry point
    /// that does not exist yet, fenced like the feature-absent ones.
    pub absent: &'static [u64],
    /// What is wired and why the rest is unreachable.
    pub reason: &'static str,
}

/// Hook families wired for some syscalls
/// and feature-absent for the others.
///
/// Once a hook has one production caller the census counts it as wired, so
/// listing the family here keeps the other syscalls fenced. The kernel-core
/// `dispatch_parity_tests` require the handler of every `wired`
/// syscall to call the hook, and treat every `absent` syscall exactly like a
/// [`FEATURE_ABSENT_HOOKS`] syscall: no dispatch arm, or a known fixed-errno
/// stub. Giving an absent syscall an arm requires moving it to `wired`, which
/// requires its handler to call the hook.
pub const PARTIALLY_WIRED_HOOKS: &[PartiallyWiredHook] = &[PartiallyWiredHook {
    hook: "hook_ptrace",
    wired: &[101, 274, 310, 311, 312, 438],
    absent: &[],
    reason:
        "ptrace (101), get_robust_list (274), process_vm_readv (310), process_vm_writev (311), \
             kcmp (312), and pidfd_getfd (438) all check ptrace access",
}];

// ============================================================================
// Context Provider Callbacks
// ============================================================================

/// Single-lock subject identity snapshot returned by `GetSubjectCallback`.
#[derive(Debug, Clone, Copy)]
pub struct SubjectSnapshot {
    pub pid: ProcessId,
    pub tgid: ProcessId,
    pub uid: u32,
    pub gid: u32,
    pub euid: u32,
    pub egid: u32,
    pub audit_uid: u32,
    pub audit_gid: u32,
    pub user_ns_id: u64,
}

/// Callback type for getting current process ID
pub type GetPidCallback = fn() -> Option<ProcessId>;

/// Callback type for getting current process credentials
pub type GetCredentialsCallback = fn() -> Option<Credentials>;

/// Callback type for getting current process subject (pid, tgid, credentials)
/// in a single PCB lookup.
pub type GetSubjectCallback = fn() -> Option<SubjectSnapshot>;

/// Callback type for getting current tick count (for timestamps)
pub type GetTicksCallback = fn() -> u64;

/// Callback type for resolving host-mapped `(uid, gid, user_ns_id)` audit
/// identity for a given process ID on the cold LSM denial path.
pub type GetAuditSubjectCallback = fn(ProcessId) -> Option<(u32, u32, u64)>;

// Replace Mutex<ContextProvider> with atomic function pointers.
// These callbacks are set once at init and read on every syscall (hot path).
// A Mutex on the hot path is both inefficient and structurally IRQ-unsafe:
// if an IRQ handler ever calls an LSM hook while a syscall holds the lock,
// deadlock occurs. AtomicU64 stores the fn pointer as a usize — zero-overhead
// reads with Acquire ordering, no lock contention, no IRQ risk.
static CTX_GET_PID: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
static CTX_GET_CREDENTIALS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
static CTX_GET_TICKS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
/// G8: current task's thread-group id (registered separately; absent means
/// "use the pid", the pre-thread behaviour).
static CTX_GET_TGID: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
/// Combined subject provider (pid + tgid + credentials in one PCB lookup).
static CTX_GET_SUBJECT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
/// Cold-path resolver mapping a task PID to host-mapped `(euid, egid, user_ns_id)`.
static CTX_GET_AUDIT_SUBJECT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Register a cold-path resolver for host-mapped `(euid, egid, user_ns_id)`
/// used when recording LSM denial audit events.
pub fn register_audit_subject_provider(get_audit_subject: GetAuditSubjectCallback) {
    CTX_GET_AUDIT_SUBJECT.store(
        get_audit_subject as u64,
        core::sync::atomic::Ordering::Release,
    );
}

/// Register a combined subject provider that returns `(pid, tgid, creds)` in
/// one `PROCESS_TABLE` + `PCB` lookup, avoiding duplicate locks in
/// `ProcessCtx::from_current()` and `SyscallCtx::from_current()`.
pub fn register_subject_provider(get_subject: GetSubjectCallback) {
    CTX_GET_SUBJECT.store(get_subject as u64, core::sync::atomic::Ordering::Release);
}

/// G8: register the callback that reports the current task's thread-group
/// id, so subjects carry the real tgid instead of the task id.
pub fn register_tgid_provider(get_tgid: GetPidCallback) {
    CTX_GET_TGID.store(get_tgid as u64, core::sync::atomic::Ordering::Release);
}

/// Register callbacks for getting current process context.
///
/// Must be called during kernel initialization before LSM hooks are used.
pub fn register_context_provider(
    get_pid: GetPidCallback,
    get_credentials: GetCredentialsCallback,
    get_ticks: GetTicksCallback,
) {
    CTX_GET_PID.store(get_pid as u64, core::sync::atomic::Ordering::Release);
    CTX_GET_CREDENTIALS.store(
        get_credentials as u64,
        core::sync::atomic::Ordering::Release,
    );
    CTX_GET_TICKS.store(get_ticks as u64, core::sync::atomic::Ordering::Release);
}

#[inline]
fn current_subject() -> Option<Option<SubjectSnapshot>> {
    let ptr = CTX_GET_SUBJECT.load(core::sync::atomic::Ordering::Acquire);
    if ptr == 0 {
        return None;
    }
    let f: GetSubjectCallback = unsafe { core::mem::transmute(ptr) };
    Some(f())
}

#[inline]
fn current_pid() -> Option<ProcessId> {
    let ptr = CTX_GET_PID.load(core::sync::atomic::Ordering::Acquire);
    if ptr == 0 {
        return None;
    }
    let f: GetPidCallback = unsafe { core::mem::transmute(ptr) };
    f()
}

/// Current task's thread-group id; `pid` when no provider is registered or the
/// lookup fails.
#[inline]
fn current_tgid(pid: ProcessId) -> ProcessId {
    let ptr = CTX_GET_TGID.load(core::sync::atomic::Ordering::Acquire);
    if ptr == 0 {
        return pid;
    }
    let f: GetPidCallback = unsafe { core::mem::transmute(ptr) };
    f().unwrap_or(pid)
}

#[inline]
fn current_credentials() -> Option<Credentials> {
    let ptr = CTX_GET_CREDENTIALS.load(core::sync::atomic::Ordering::Acquire);
    if ptr == 0 {
        return None;
    }
    let f: GetCredentialsCallback = unsafe { core::mem::transmute(ptr) };
    f()
}

#[cfg(feature = "lsm")]
#[inline]
fn get_ticks() -> u64 {
    let ptr = CTX_GET_TICKS.load(core::sync::atomic::Ordering::Acquire);
    if ptr == 0 {
        return 0;
    }
    let f: GetTicksCallback = unsafe { core::mem::transmute(ptr) };
    f()
}

// ============================================================================
// Hook Context Types
// ============================================================================

/// Syscall context for entry/exit hooks.
#[derive(Debug, Clone, Copy)]
pub struct SyscallCtx {
    /// Process ID of the caller.
    pub pid: ProcessId,
    /// Thread group ID.
    pub tgid: ProcessId,
    /// Real user ID.
    pub uid: u32,
    /// Real group ID.
    pub gid: u32,
    /// Effective user ID.
    pub euid: u32,
    /// Effective group ID.
    pub egid: u32,
    /// System call number.
    pub syscall_nr: u64,
    /// System call arguments.
    pub args: [u64; 6],
    /// Capability used for this operation (if any).
    pub cap: Option<CapId>,
    /// Host-mapped effective UID for audit attribution.
    pub audit_uid: u32,
    /// Host-mapped effective GID for audit attribution.
    pub audit_gid: u32,
    /// Owning user namespace ID (`0` = root/initial user namespace).
    pub user_ns_id: u64,
    /// True when `(audit_uid, audit_gid, user_ns_id)` was explicitly resolved from credentials.
    pub audit_ids_explicit: bool,
}

impl SyscallCtx {
    /// Create a syscall context from current process state.
    pub fn from_current(syscall_nr: u64, args: &[u64; 6]) -> Option<Self> {
        if let Some(subject) = current_subject() {
            let subject = subject?;
            return Self::from_snapshot(
                subject.pid,
                subject.tgid,
                Some(Credentials {
                    uid: subject.uid,
                    gid: subject.gid,
                    euid: subject.euid,
                    egid: subject.egid,
                }),
                syscall_nr,
                args,
            )
            .map(|ctx| {
                ctx.with_audit_ids(subject.audit_uid, subject.audit_gid, subject.user_ns_id)
            });
        }
        let creds = current_credentials()?;
        let pid = current_pid()?;
        Self::from_snapshot(pid, current_tgid(pid), Some(creds), syscall_nr, args)
    }

    /// Attach explicit host-mapped audit identity to this syscall context.
    #[inline]
    pub const fn with_audit_ids(mut self, audit_uid: u32, audit_gid: u32, user_ns_id: u64) -> Self {
        self.audit_uid = audit_uid;
        self.audit_gid = audit_gid;
        self.user_ns_id = user_ns_id;
        self.audit_ids_explicit = true;
        self
    }

    /// Create a syscall context from an already-captured subject snapshot.
    ///
    /// Strictly fail-closed: returns `None` if `creds` is `None`
    /// (for example when a sibling thread holds the shared credentials lock for
    /// writing), and always runs the `syscall_test` entry hook when enabled.
    #[inline]
    pub fn from_snapshot(
        pid: ProcessId,
        tgid: ProcessId,
        creds: Option<Credentials>,
        syscall_nr: u64,
        args: &[u64; 6],
    ) -> Option<Self> {
        let creds = creds?;
        #[cfg(feature = "syscall_test")]
        syscall_test::note_syscall_entry(pid);

        Some(Self {
            pid,
            tgid,
            uid: creds.uid,
            gid: creds.gid,
            euid: creds.euid,
            egid: creds.egid,
            syscall_nr,
            args: *args,
            cap: None,
            audit_uid: creds.euid,
            audit_gid: creds.egid,
            user_ns_id: 0,
            audit_ids_explicit: false,
        })
    }
}

/// Process-level context (credentials + ids).
#[derive(Debug, Clone, Copy)]
pub struct ProcessCtx {
    /// Process ID.
    pub pid: ProcessId,
    /// Thread group ID.
    pub tgid: ProcessId,
    /// Real user ID.
    pub uid: u32,
    /// Real group ID.
    pub gid: u32,
    /// Effective user ID.
    pub euid: u32,
    /// Effective group ID.
    pub egid: u32,
    /// Capability used for this operation (if any).
    pub cap: Option<CapId>,
    /// Host-mapped effective UID for audit attribution.
    pub audit_uid: u32,
    /// Host-mapped effective GID for audit attribution.
    pub audit_gid: u32,
    /// Owning user namespace ID (`0` = root/initial user namespace).
    pub user_ns_id: u64,
    /// True when `(audit_uid, audit_gid, user_ns_id)` was explicitly resolved from credentials.
    pub audit_ids_explicit: bool,
}

/// A task is running but its LSM subject cannot be built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissingSubject;

impl ProcessCtx {
    /// Create a process context from current process state.
    pub fn from_current() -> Option<Self> {
        let (pid, tgid, uid, gid, euid, egid, explicit_audit) =
            if let Some(subject) = current_subject() {
                let s = subject?;
                (
                    s.pid,
                    s.tgid,
                    s.uid,
                    s.gid,
                    s.euid,
                    s.egid,
                    Some((s.audit_uid, s.audit_gid, s.user_ns_id)),
                )
            } else {
                let creds = current_credentials()?;
                let pid = current_pid()?;
                (
                    pid,
                    current_tgid(pid),
                    creds.uid,
                    creds.gid,
                    creds.euid,
                    creds.egid,
                    None,
                )
            };
        // The guest oracle's missing-subject arm.
        #[cfg(feature = "syscall_test")]
        if syscall_test::take_lost_subject(pid) {
            return None;
        }

        let (audit_uid, audit_gid, user_ns_id, audit_ids_explicit) = match explicit_audit {
            Some((au, ag, ns)) => (au, ag, ns, true),
            None => (euid, egid, 0, false),
        };
        Some(Self {
            pid,
            tgid,
            uid,
            gid,
            euid,
            egid,
            cap: None,
            audit_uid,
            audit_gid,
            user_ns_id,
            audit_ids_explicit,
        })
    }

    /// Attach explicit host-mapped audit identity to this process context.
    #[inline]
    pub const fn with_audit_ids(mut self, audit_uid: u32, audit_gid: u32, user_ns_id: u64) -> Self {
        self.audit_uid = audit_uid;
        self.audit_gid = audit_gid;
        self.user_ns_id = user_ns_id;
        self.audit_ids_explicit = true;
        self
    }

    /// Build a `ProcessCtx` from a freshly-read credential guard at a syscall's
    /// authorization boundary, preserving the `TD-LSM-1` missing-subject
    /// injection arm under `feature = "syscall_test"`.
    #[inline]
    pub fn from_fresh_credentials(
        pid: ProcessId,
        tgid: ProcessId,
        uid: u32,
        gid: u32,
        euid: u32,
        egid: u32,
    ) -> Option<Self> {
        #[cfg(feature = "syscall_test")]
        if syscall_test::take_lost_subject(pid) {
            return None;
        }
        Some(Self {
            pid,
            tgid,
            uid,
            gid,
            euid,
            egid,
            cap: None,
            audit_uid: euid,
            audit_gid: egid,
            user_ns_id: 0,
            audit_ids_explicit: false,
        })
    }

    /// The subject for a MAC check that may also run in kernel
    /// context. `Ok(None)` means no current task (a kernel thread or early
    /// boot), which is not a MAC subject. `Err(MissingSubject)` means a task is
    /// running but its credentials cannot be read (a writer holds them, or its
    /// process-table slot is already gone), and the caller must fail closed
    /// rather than skip the hook. Syscall paths,
    /// which always have a task, use `from_current().ok_or(..)` directly.
    pub fn current_task() -> Result<Option<Self>, MissingSubject> {
        if current_pid().is_none() {
            return Ok(None);
        }
        Self::from_current().map(Some).ok_or(MissingSubject)
    }

    /// Create a process context with explicit values.
    pub fn new(pid: ProcessId, tgid: ProcessId, uid: u32, gid: u32, euid: u32, egid: u32) -> Self {
        Self {
            pid,
            tgid,
            uid,
            gid,
            euid,
            egid,
            cap: None,
            audit_uid: euid,
            audit_gid: egid,
            user_ns_id: 0,
            audit_ids_explicit: false,
        }
    }
}

/// File/VFS context.
#[derive(Debug, Clone)]
pub struct FileCtx {
    /// Inode number.
    pub inode: u64,
    /// File mode (permissions).
    pub mode: u32,
    /// Path hash (FNV-1a of the path string).
    pub path_hash: u64,
    /// Capability used for this operation (if any).
    pub cap: Option<CapId>,
}

impl FileCtx {
    /// Create a file context.
    pub fn new(inode: u64, mode: u32, path_hash: u64) -> Self {
        Self {
            inode,
            mode,
            path_hash,
            cap: None,
        }
    }
}

/// IPC context (mq/pipe/futex/shm).
#[derive(Debug, Clone, Copy)]
pub struct IpcCtx {
    /// Endpoint ID (for message queues).
    pub endpoint_id: u64,
    /// Number of bytes being transferred.
    pub bytes: usize,
    /// Capability used for this operation (if any).
    pub cap: Option<CapId>,
}

impl IpcCtx {
    /// Create an IPC context.
    pub fn new(endpoint_id: u64, bytes: usize) -> Self {
        Self {
            endpoint_id,
            bytes,
            cap: None,
        }
    }
}

/// Signal/ptrace context.
#[derive(Debug, Clone, Copy)]
pub struct SignalCtx {
    /// Target process ID.
    pub target_pid: ProcessId,
    /// Signal number.
    pub sig: i32,
    /// Capability used for this operation (if any).
    pub cap: Option<CapId>,
}

impl SignalCtx {
    /// Create a signal context.
    pub fn new(target_pid: ProcessId, sig: i32) -> Self {
        Self {
            target_pid,
            sig,
            cap: None,
        }
    }
}

/// Network context (socket/bind/connect/send/recv).
#[derive(Debug, Clone, Copy)]
pub struct NetCtx {
    /// Socket identifier.
    pub socket_id: u64,
    /// Protocol (e.g., IPPROTO_TCP = 6, IPPROTO_UDP = 17).
    pub proto: u16,
    /// Local address (packed IPv4 or hash of IPv6).
    pub local: u64,
    /// Local port.
    pub local_port: u16,
    /// Remote address.
    pub remote: u64,
    /// Remote port.
    pub remote_port: u16,
    /// Capability used for this operation (if any).
    pub cap: Option<CapId>,
}

impl NetCtx {
    /// Create a network context.
    pub fn new(socket_id: u64, proto: u16) -> Self {
        Self {
            socket_id,
            proto,
            local: 0,
            local_port: 0,
            remote: 0,
            remote_port: 0,
            cap: None,
        }
    }
}

/// Control-plane network operation type.
///
/// Used for LSM hooks on ARP and ICMP traffic that bypasses socket layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetControlOp {
    /// ARP cache learning (dynamic entry insertion)
    ArpLearn,
    /// ARP reply transmission
    ArpReply,
    /// ICMP echo reply transmission
    IcmpEchoReply,
    /// ICMP error message transmission
    IcmpError,
}

/// Control-plane network context.
///
/// Provides context for LSM hooks on control-plane traffic (ARP, ICMP).
#[derive(Debug, Clone, Copy)]
pub struct NetControlCtx {
    /// Operation type
    pub op: NetControlOp,
    /// Source IP address (packed IPv4)
    pub src_ip: u32,
    /// Destination IP address (packed IPv4)
    pub dst_ip: u32,
    /// Protocol-specific data (e.g., ICMP type/code, ARP opcode)
    pub proto_data: u32,
}

// ============================================================================
// Audit Helpers (LSM feature only)
// ============================================================================

/// Convert LSM context fields to an audit subject, preferring explicit host-mapped
/// identity captured at the authorization boundary, falling back to the registered
/// kernel resolver, and failing closed to `AuditSubject::UNKNOWN_ID` (never raw
/// namespace-local uid 0) if the resolver cannot read credentials under lock contention.
#[cfg(feature = "lsm")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn resolve_audit_subject(
    pid: ProcessId,
    fallback_uid: u32,
    fallback_gid: u32,
    cap: Option<CapId>,
    audit_uid: u32,
    audit_gid: u32,
    user_ns_id: u64,
    audit_ids_explicit: bool,
) -> AuditSubject {
    let cap_raw = cap.map(|c| c.raw());
    if audit_ids_explicit {
        return AuditSubject::new_in_user_ns(pid as u32, audit_uid, audit_gid, cap_raw, user_ns_id);
    }
    let ptr = CTX_GET_AUDIT_SUBJECT.load(core::sync::atomic::Ordering::Acquire);
    if ptr != 0 {
        let resolver: GetAuditSubjectCallback = unsafe { core::mem::transmute(ptr) };
        if let Some((host_uid, host_gid, ns_id)) = resolver(pid) {
            return AuditSubject::new_in_user_ns(pid as u32, host_uid, host_gid, cap_raw, ns_id);
        }
        if pid != 0 {
            return AuditSubject::unknown_creds(pid as u32, AuditSubject::ROOT_USER_NS_ID)
                .with_cap_id(cap_raw);
        }
        return AuditSubject::kernel().with_cap_id(cap_raw);
    }
    AuditSubject::new(pid as u32, fallback_uid, fallback_gid, cap_raw)
}

#[cfg(feature = "lsm")]
#[inline]
fn audit_subject_from_process_ctx(ctx: &ProcessCtx) -> AuditSubject {
    resolve_audit_subject(
        ctx.pid,
        ctx.euid,
        ctx.egid,
        ctx.cap,
        ctx.audit_uid,
        ctx.audit_gid,
        ctx.user_ns_id,
        ctx.audit_ids_explicit,
    )
}

#[cfg(feature = "lsm")]
#[inline]
fn audit_subject_from_syscall_ctx(ctx: &SyscallCtx) -> AuditSubject {
    resolve_audit_subject(
        ctx.pid,
        ctx.euid,
        ctx.egid,
        ctx.cap,
        ctx.audit_uid,
        ctx.audit_gid,
        ctx.user_ns_id,
        ctx.audit_ids_explicit,
    )
}

/// Map LsmError to AuditLsmReason.
#[cfg(feature = "lsm")]
#[inline]
fn audit_reason_from_error(err: &LsmError) -> AuditLsmReason {
    match err {
        LsmError::Denied => AuditLsmReason::Policy,
        LsmError::Internal => AuditLsmReason::Internal,
    }
}

/// Emit audit event for LSM denial.
///
/// This is called internally by hook dispatchers when a policy denies an operation.
#[cfg(feature = "lsm")]
#[cold]
#[inline(never)]
fn emit_denial_audit(
    subject: AuditSubject,
    object: AuditObject,
    hook: &'static str,
    err: &LsmError,
) {
    let reason = audit_reason_from_error(err);
    // EPERM = 1 for permission denied
    let _ = emit_lsm_denial(subject, object, hook, reason, 1, get_ticks());
}

// ============================================================================
// Policy Registry (IRQ-Safe with AtomicPtr)
// ============================================================================

/// Static reference to the permissive policy for default.
///
/// # Threat model of the permissive default
///
/// Balanced and Performance profiles run with this policy: every hook except
/// the livepatch family (PermissivePolicy allows those, while `SECURE_BASELINE`
/// keeps the trait's default deny) returns `Ok(())`. This is a deliberate
/// zero-overhead choice. In these profiles MAC adds no confinement, and
/// security rests on the primary checks the hooks sit behind: DAC credentials,
/// capability rights, seccomp/pledge, namespaces and resource admission. The
/// hooks still run, so audit and a future enforcing policy see the full
/// mediated surface. The Secure profile installs `SECURE_BASELINE` and
/// fail-closes boot if it did not take effect.
static PERMISSIVE: PermissivePolicy = PermissivePolicy;

/// Wrapper to hold the fat pointer atomically.
///
/// Using a struct wrapper allows us to store the entire trait object
/// reference in a single atomic slot, avoiding torn reads between
/// the data and vtable pointers.
#[cfg(feature = "lsm")]
#[repr(C)]
struct PolicySlot {
    policy: &'static dyn LsmPolicy,
}

#[cfg(feature = "lsm")]
static PERMISSIVE_SLOT: PolicySlot = PolicySlot {
    policy: &PERMISSIVE,
};

/// Active policy slot pointer.
///
/// Points to a PolicySlot containing the active policy. Uses AtomicPtr
/// for lock-free access from interrupt context. The pointer is initialized
/// to PERMISSIVE_SLOT and updated atomically via set_policy().
///
/// By storing a pointer to a struct containing the fat pointer (rather than
/// splitting the fat pointer across two atomics), we ensure readers always
/// see a consistent (data, vtable) pair.
#[cfg(feature = "lsm")]
static ACTIVE_POLICY_SLOT: AtomicPtr<PolicySlot> = AtomicPtr::new(core::ptr::null_mut());

/// Fail-closed fast-path flag indicating whether the active policy implements
/// non-trivial `syscall_enter`/`syscall_exit` hooks.
///
/// Initialized `true` (fail-closed). Transitions to `true` publish this flag
/// *before* updating `ACTIVE_POLICY_SLOT`; transitions to `false` publish
/// `ACTIVE_POLICY_SLOT` *before* clearing this flag (both `SeqCst`). Readers
/// check this flag with `Acquire` so an enforcing syscall hook can never be
/// bypassed across policy transitions.
#[cfg(feature = "lsm")]
static ACTIVE_HAS_SYSCALL_HOOKS: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(true);

/// Fast-path flag indicating whether the active policy overrides `file_lookup`
/// or inspects path-component hashes (`FileCtx::path_hash` / `file_create`).
///
/// Transitions to `true` publish this flag *before* updating `ACTIVE_POLICY_SLOT`;
/// transitions to `false` publish `ACTIVE_POLICY_SLOT` *before* clearing this
/// flag (both `SeqCst`). Readers check with `Acquire`.
#[cfg(feature = "lsm")]
static ACTIVE_HAS_PATH_HASH_HOOKS: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Fail-closed fast-path flag indicating whether the active policy is the
/// built-in `PermissivePolicy` (where every hook is an unconditional `Ok(())`
/// no-op). Transitions away from `PERMISSIVE` clear this flag BEFORE updating
/// `ACTIVE_POLICY_SLOT`; transitions to `PERMISSIVE` update `ACTIVE_POLICY_SLOT`
/// BEFORE setting this flag (both `SeqCst`).
#[cfg(feature = "lsm")]
static ACTIVE_IS_PERMISSIVE: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

#[cfg(feature = "lsm")]
#[inline]
fn publish_policy_slot(
    slot_ptr: *mut PolicySlot,
    has_syscall_hooks: bool,
    has_path_hash_hooks: bool,
    is_permissive: bool,
) {
    if !is_permissive {
        ACTIVE_IS_PERMISSIVE.store(false, Ordering::SeqCst);
        cpu_local::set_syscall_fast_blocker(cpu_local::SYSCALL_BLOCKER_LSM_NON_PERMISSIVE);
    }
    if has_syscall_hooks {
        ACTIVE_HAS_SYSCALL_HOOKS.store(true, Ordering::SeqCst);
    }
    if has_path_hash_hooks {
        ACTIVE_HAS_PATH_HASH_HOOKS.store(true, Ordering::SeqCst);
    }
    ACTIVE_POLICY_SLOT.store(slot_ptr, Ordering::SeqCst);
    if !has_syscall_hooks {
        ACTIVE_HAS_SYSCALL_HOOKS.store(false, Ordering::SeqCst);
    }
    if !has_path_hash_hooks {
        ACTIVE_HAS_PATH_HASH_HOOKS.store(false, Ordering::SeqCst);
    }
    if is_permissive {
        ACTIVE_IS_PERMISSIVE.store(true, Ordering::SeqCst);
        cpu_local::clear_syscall_fast_blocker(cpu_local::SYSCALL_BLOCKER_LSM_NON_PERMISSIVE);
    }
}

/// Returns `true` iff the active LSM policy overrides `file_lookup` or inspects
/// `FileCtx::path_hash` / `file_create` `name_hash` (and the `lsm` feature is
/// enabled). Returns `false` under `PermissivePolicy` and `SECURE_BASELINE`.
#[inline]
pub fn has_path_hash_hooks() -> bool {
    #[cfg(feature = "lsm")]
    {
        ACTIVE_HAS_PATH_HASH_HOOKS.load(Ordering::Acquire)
    }
    #[cfg(not(feature = "lsm"))]
    {
        false
    }
}

/// Returns `true` iff the active LSM policy is guaranteed to be the built-in
/// `PermissivePolicy` no-op (or the `lsm` feature is disabled). Always returns
/// `false` whenever `SECURE_BASELINE` or any custom policy is installed.
#[inline]
pub fn is_permissive_noop() -> bool {
    #[cfg(feature = "lsm")]
    {
        ACTIVE_IS_PERMISSIVE.load(Ordering::Acquire)
    }
    #[cfg(not(feature = "lsm"))]
    {
        true
    }
}

/// Replaced `static mut USER_POLICY_SLOT` with a Mutex-guarded
/// leaked `Box`, eliminating the `static mut` UB that Rust 2024 edition rejects.
///
/// `Box::leak` produces a `&'static mut PolicySlot` with a stable heap address
/// that we hand to `ACTIVE_POLICY_SLOT`. The `Mutex` protects the leaked pointer
/// from concurrent `set_policy` calls (boot-time only, so no contention concern).
/// The previous policy slot is intentionally leaked — policies are `&'static`
/// and `set_policy` is called at most once or twice during boot.
#[cfg(feature = "lsm")]
static USER_POLICY_SLOT: Mutex<Option<&'static PolicySlot>> = Mutex::new(None);

/// One-shot seal preventing post-boot policy downgrades via `lsm::init()` or
/// `lsm::set_policy()` once boot installs its authoritative policy (e.g.
/// `SECURE_BASELINE` under the Secure profile).
#[cfg(feature = "lsm")]
static POLICY_SEALED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Execute `f` with hardware interrupts masked on bare-metal x86-64.
#[cfg(feature = "lsm")]
#[inline]
fn with_policy_irqs_disabled<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(all(target_os = "none", target_arch = "x86_64"))]
    {
        let rflags: u64;
        // Omit `nomem`: `pushfq`/`pop` touch the stack, and omitting `nomem`
        // acts as a compiler memory barrier so lock ops cannot cross `cli`/`sti`.
        unsafe {
            core::arch::asm!(
                "pushfq",
                "pop {0}",
                "cli",
                out(reg) rflags,
                options(preserves_flags)
            );
        }
        let result = f();
        if (rflags & (1 << 9)) != 0 {
            unsafe {
                core::arch::asm!("sti", options(nostack, preserves_flags));
            }
        }
        result
    }
    #[cfg(not(all(target_os = "none", target_arch = "x86_64")))]
    {
        f()
    }
}

/// Seal the active LSM policy so subsequent calls to [`init`] or [`set_policy`]
/// cannot downgrade or replace it until reboot.
pub fn seal_policy() {
    #[cfg(feature = "lsm")]
    {
        with_policy_irqs_disabled(|| {
            let _guard = USER_POLICY_SLOT.lock();
            POLICY_SEALED.store(true, Ordering::Release);
        });
    }
}

/// Return whether the LSM policy slot has been sealed against runtime changes.
#[inline]
pub fn is_policy_sealed() -> bool {
    #[cfg(feature = "lsm")]
    {
        POLICY_SEALED.load(Ordering::Acquire)
    }
    #[cfg(not(feature = "lsm"))]
    {
        false
    }
}

/// Set the active security policy.
///
/// # Arguments
///
/// * `policy` - Static reference to a policy implementation
///
/// # Note
///
/// This function should ideally be called only during boot. Once
/// [`seal_policy`] is called, subsequent calls become no-ops to prevent
/// post-boot policy downgrades.
///
/// This is a no-op when the `lsm` feature is disabled.
#[cfg(feature = "lsm")]
pub fn set_policy(policy: &'static dyn LsmPolicy) {
    if POLICY_SEALED.load(Ordering::Acquire) {
        return;
    }
    // Allocate the PolicySlot on the heap and leak it for a stable
    // 'static address. No `static mut`, no UB.
    let slot: &'static PolicySlot =
        alloc::boxed::Box::leak(alloc::boxed::Box::new(PolicySlot { policy }));
    let slot_ptr = slot as *const PolicySlot as *mut PolicySlot;
    let has_syscall_hooks = policy.has_syscall_hooks();
    let has_path_hash_hooks = policy.has_path_hash_hooks();

    // Store reference for bookkeeping (previous slot is intentionally leaked)
    with_policy_irqs_disabled(|| {
        let mut guard = USER_POLICY_SLOT.lock();
        if POLICY_SEALED.load(Ordering::Acquire) {
            return;
        }
        *guard = Some(slot);
        publish_policy_slot(slot_ptr, has_syscall_hooks, has_path_hash_hooks, false);
    });
}

#[cfg(not(feature = "lsm"))]
pub fn set_policy(_policy: &'static dyn LsmPolicy) {}

/// Get the active security policy.
///
/// This is lock-free and safe to call from interrupt context.
#[cfg(feature = "lsm")]
pub fn policy() -> &'static dyn LsmPolicy {
    let slot_ptr = ACTIVE_POLICY_SLOT.load(Ordering::Acquire);

    if slot_ptr.is_null() {
        // Not yet initialized, return permissive
        return &PERMISSIVE;
    }

    // Safety: The pointer is either null (handled above) or points to a
    // valid PolicySlot that was set by set_policy() or init().
    unsafe { (*slot_ptr).policy }
}

#[cfg(not(feature = "lsm"))]
pub fn policy() -> &'static dyn LsmPolicy {
    &PERMISSIVE
}

/// Name of the currently active policy — the fail-closed
/// presence check for Secure-profile boot (`kernel/src/main.rs`) asserts the
/// enforcing policy actually took effect instead of trusting `set_policy` blindly.
#[inline]
pub fn active_policy_name() -> &'static str {
    policy().name()
}

// ============================================================================
// Hook Dispatch Helpers
// ============================================================================

// When lsm feature is disabled, all hooks are inlined to Ok(())
// providing zero-overhead when security enforcement is not needed.

/// Hook: syscall entry.
#[inline]
pub fn hook_syscall_enter(ctx: &SyscallCtx) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        if !ACTIVE_HAS_SYSCALL_HOOKS.load(Ordering::Acquire) {
            return Ok(());
        }
        let res = policy().syscall_enter(ctx);
        if let Err(ref err) = res {
            let subject = audit_subject_from_syscall_ctx(ctx);
            emit_denial_audit(subject, AuditObject::None, "syscall_enter", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = ctx;
        Ok(())
    }
}

/// Hook: syscall exit.
#[inline]
pub fn hook_syscall_exit(ctx: &SyscallCtx, ret: isize) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        if !ACTIVE_HAS_SYSCALL_HOOKS.load(Ordering::Acquire) {
            return Ok(());
        }
        let res = policy().syscall_exit(ctx, ret);
        if let Err(ref err) = res {
            // exit-hook denials are security decisions too.
            // Route them through the same denial→audit bridge as entry and
            // mutation hooks so a policy cannot silently hide an enforcement
            // result during teardown/return.
            let subject = audit_subject_from_syscall_ctx(ctx);
            emit_denial_audit(subject, AuditObject::None, "syscall_exit", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (ctx, ret);
        Ok(())
    }
}

/// Hook: process fork.
#[inline]
pub fn hook_task_fork(parent: &ProcessCtx, child: &ProcessCtx) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().task_fork(parent, child);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(parent);
            let object = AuditObject::Process {
                pid: child.pid as u32,
                signal: None,
            };
            emit_denial_audit(subject, object, "task_fork", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (parent, child);
        Ok(())
    }
}

/// Hook: process exec (content-keyed). `path_hash` is the exec'd image's CONTENT hash.
///
/// This fires for BOTH file-backed exec (execve, AFTER the `read_file_for_exec`
/// file-object DAC/MAC gate) AND anonymous self-exec (spawn_image(517), which has no file
/// object). It is therefore the ONLY content-keyed exec-deny seam shared by both paths, and
/// the correct anchor for any future anon-vs-file exec policy (e.g. a W^X-anonymous-exec /
/// no-anon-exec rule) — which must key off this content hash rather than fabricate a
/// file-object check on the objectless spawn_image path.
#[inline]
pub fn hook_task_exec(task: &ProcessCtx, path_hash: u64) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().task_exec(task, path_hash);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode: 0,
                mode: 0,
                path_hash,
            };
            emit_denial_audit(subject, object, "task_exec", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, path_hash);
        Ok(())
    }
}

/// Hook: process exit.
#[inline]
pub fn hook_task_exit(task: &ProcessCtx, code: i32) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().task_exit(task, code);
        if let Err(ref err) = res {
            // Preserve an audit trail for denied task exits.
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "task_exit", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, code);
        Ok(())
    }
}

/// Hook: setuid/setgid.
#[inline]
pub fn hook_task_setuid(task: &ProcessCtx, new_uid: u32, new_gid: u32) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().task_setuid(task, new_uid, new_gid);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "task_setuid", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, new_uid, new_gid);
        Ok(())
    }
}

/// Hook: setresuid (real/effective/saved UIDs).
#[inline]
pub fn hook_task_setresuid(task: &ProcessCtx, ruid: u32, euid: u32, suid: u32) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().task_setresuid(task, ruid, euid, suid);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "task_setresuid", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, ruid, euid, suid);
        Ok(())
    }
}

/// Hook: setregid/setresgid (real/effective/saved GIDs).
#[inline]
pub fn hook_task_setresgid(task: &ProcessCtx, rgid: u32, egid: u32, sgid: u32) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().task_setresgid(task, rgid, egid, sgid);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "task_setresgid", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, rgid, egid, sgid);
        Ok(())
    }
}

/// Hook: setgroups (supplementary groups).
#[inline]
pub fn hook_task_setgroups(task: &ProcessCtx, groups: &[u32]) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().task_setgroups(task, groups);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "task_setgroups", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, groups);
        Ok(())
    }
}

/// Hook: prctl.
#[inline]
pub fn hook_task_prctl(task: &ProcessCtx, option: i32, arg2: u64) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().task_prctl(task, option, arg2);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "task_prctl", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, option, arg2);
        Ok(())
    }
}

/// Hook: `lsm_set_self_attr(460)` attribute update mediation.
#[inline]
pub fn hook_task_set_self_attr(
    task: &ProcessCtx,
    attr: u32,
    lsm_id: u64,
    value: &[u8],
) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().task_set_self_attr(task, attr, lsm_id, value);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "task_set_self_attr", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, attr, lsm_id, value);
        Ok(())
    }
}

/// Hook: unshare (create new namespaces). R165-17.
#[inline]
pub fn hook_task_unshare(task: &ProcessCtx, flags: u64) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().task_unshare(task, flags);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "task_unshare", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, flags);
        Ok(())
    }
}

/// Hook: setns (join an existing namespace). R165-17.
#[inline]
pub fn hook_task_setns(task: &ProcessCtx, nstype: u64, target_ns_id: u64) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().task_setns(task, nstype, target_ns_id);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "task_setns", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, nstype, target_ns_id);
        Ok(())
    }
}

/// Hook: capability modification.
#[inline]
pub fn hook_task_cap_modify(task: &ProcessCtx, cap_id: CapId, op: u32) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().task_cap_modify(task, cap_id, op);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "task_cap_modify", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, cap_id, op);
        Ok(())
    }
}

/// Hook: POSIX `capset(2)` capability set mutation.
#[inline]
pub fn hook_task_capset(
    task: &ProcessCtx,
    effective: u64,
    permitted: u64,
    inheritable: u64,
) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().task_capset(task, effective, permitted, inheritable);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "task_capset", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, effective, permitted, inheritable);
        Ok(())
    }
}

/// Hook: file lookup.
#[inline]
pub fn hook_file_lookup(task: &ProcessCtx, parent_inode: u64, name_hash: u64) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().file_lookup(task, parent_inode, name_hash);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode: parent_inode,
                mode: 0,
                path_hash: name_hash,
            };
            emit_denial_audit(subject, object, "file_lookup", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, parent_inode, name_hash);
        Ok(())
    }
}

/// Hook: file open.
#[inline]
pub fn hook_file_open(task: &ProcessCtx, inode: u64, flags: OpenFlags, ctx: &FileCtx) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().file_open(task, inode, flags, ctx);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode: ctx.inode,
                mode: ctx.mode,
                path_hash: ctx.path_hash,
            };
            emit_denial_audit(subject, object, "file_open", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, inode, flags, ctx);
        Ok(())
    }
}

/// Mediates `file_open` against a single atomic snapshot of the active LSM
/// policy, computing the path hash eagerly when that policy reports
/// `has_path_hash_hooks() == true` and lazily (only on denial for audit)
/// otherwise.
#[inline]
pub fn mediate_file_open_lazy_hash(
    task: &ProcessCtx,
    inode: u64,
    flags: OpenFlags,
    mode: u32,
    compute_hash: impl FnOnce() -> u64,
) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let p = policy();
        let (res, audit_hash) = if p.has_path_hash_hooks() {
            let path_hash = compute_hash();
            let ctx = FileCtx::new(inode, mode, path_hash);
            (p.file_open(task, inode, flags, &ctx), path_hash)
        } else {
            let ctx = FileCtx::new(inode, mode, 0);
            let res = p.file_open(task, inode, flags, &ctx);
            let audit_hash = if res.is_err() { compute_hash() } else { 0 };
            (res, audit_hash)
        };
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode,
                mode,
                path_hash: audit_hash,
            };
            emit_denial_audit(subject, object, "file_open", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, inode, flags, mode, compute_hash);
        Ok(())
    }
}

/// Hook: file create.
///
/// Mediates `file_create` against a single atomic snapshot of the active LSM
/// policy, computing the name hash eagerly when that policy reports
/// `has_path_hash_hooks() == true` and lazily (only on denial for audit)
/// otherwise.
#[inline]
pub fn hook_file_create(
    task: &ProcessCtx,
    parent_inode: u64,
    mode: u32,
    compute_hash: impl FnOnce() -> u64,
) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let p = policy();
        let (res, audit_hash) = if p.has_path_hash_hooks() {
            let name_hash = compute_hash();
            (
                p.file_create(task, parent_inode, name_hash, mode),
                name_hash,
            )
        } else {
            let res = p.file_create(task, parent_inode, 0, mode);
            let audit_hash = if res.is_err() { compute_hash() } else { 0 };
            (res, audit_hash)
        };
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode: parent_inode,
                mode,
                path_hash: audit_hash,
            };
            emit_denial_audit(subject, object, "file_create", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, parent_inode, mode, compute_hash);
        Ok(())
    }
}

/// Hook: file mmap.
#[inline]
pub fn hook_file_mmap(task: &ProcessCtx, inode: u64, prot: u32, flags: u32) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().file_mmap(task, inode, prot, flags);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            // Use Memory object for mmap denials
            let object = AuditObject::Memory {
                vaddr: 0,
                size: 0,
                prot,
            };
            emit_denial_audit(subject, object, "file_mmap", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, inode, prot, flags);
        Ok(())
    }
}

/// Hook: file chmod.
#[inline]
pub fn hook_file_chmod(task: &ProcessCtx, inode: u64, mode: u32) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().file_chmod(task, inode, mode);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode,
                mode,
                path_hash: 0,
            };
            emit_denial_audit(subject, object, "file_chmod", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, inode, mode);
        Ok(())
    }
}

/// Hook: file chown.
#[inline]
pub fn hook_file_chown(task: &ProcessCtx, inode: u64, uid: u32, gid: u32) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().file_chown(task, inode, uid, gid);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode,
                mode: 0,
                path_hash: 0,
            };
            emit_denial_audit(subject, object, "file_chown", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, inode, uid, gid);
        Ok(())
    }
}

/// Hook: file unlink.
#[inline]
pub fn hook_file_unlink(task: &ProcessCtx, parent_inode: u64, name_hash: u64) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().file_unlink(task, parent_inode, name_hash);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode: parent_inode,
                mode: 0,
                path_hash: name_hash,
            };
            emit_denial_audit(subject, object, "file_unlink", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, parent_inode, name_hash);
        Ok(())
    }
}

/// Hook: file rename.
#[inline]
pub fn hook_file_rename(
    task: &ProcessCtx,
    old_parent: u64,
    old_name_hash: u64,
    new_parent: u64,
    new_name_hash: u64,
) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().file_rename(task, old_parent, old_name_hash, new_parent, new_name_hash);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode: old_parent,
                mode: 0,
                path_hash: old_name_hash,
            };
            emit_denial_audit(subject, object, "file_rename", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, old_parent, old_name_hash, new_parent, new_name_hash);
        Ok(())
    }
}

/// Hook: file hard link.
#[inline]
pub fn hook_file_link(task: &ProcessCtx, inode: u64, new_parent: u64, name_hash: u64) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().file_link(task, inode, new_parent, name_hash);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode,
                mode: 0,
                path_hash: name_hash,
            };
            emit_denial_audit(subject, object, "file_link", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, inode, new_parent, name_hash);
        Ok(())
    }
}

/// Hook: file symlink.
#[inline]
pub fn hook_file_symlink(
    task: &ProcessCtx,
    parent_inode: u64,
    name_hash: u64,
    target_hash: u64,
) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().file_symlink(task, parent_inode, name_hash, target_hash);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode: parent_inode,
                mode: 0,
                path_hash: name_hash,
            };
            emit_denial_audit(subject, object, "file_symlink", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, parent_inode, name_hash, target_hash);
        Ok(())
    }
}

/// Hook: mkdir.
#[inline]
pub fn hook_file_mkdir(
    task: &ProcessCtx,
    parent_inode: u64,
    name_hash: u64,
    mode: u32,
) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().file_mkdir(task, parent_inode, name_hash, mode);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode: parent_inode,
                mode,
                path_hash: name_hash,
            };
            emit_denial_audit(subject, object, "file_mkdir", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, parent_inode, name_hash, mode);
        Ok(())
    }
}

/// Hook: rmdir.
#[inline]
pub fn hook_file_rmdir(task: &ProcessCtx, parent_inode: u64, name_hash: u64) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().file_rmdir(task, parent_inode, name_hash);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode: parent_inode,
                mode: 0,
                path_hash: name_hash,
            };
            emit_denial_audit(subject, object, "file_rmdir", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, parent_inode, name_hash);
        Ok(())
    }
}

/// Hook: file truncate.
#[inline]
pub fn hook_file_truncate(task: &ProcessCtx, inode: u64, size: u64) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().file_truncate(task, inode, size);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode,
                mode: 0,
                path_hash: 0,
            };
            emit_denial_audit(subject, object, "file_truncate", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, inode, size);
        Ok(())
    }
}

/// Hook: file permission check.
#[inline]
pub fn hook_file_permission(task: &ProcessCtx, inode: u64, access_mask: u32) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().file_permission(task, inode, access_mask);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode,
                mode: access_mask,
                path_hash: 0,
            };
            emit_denial_audit(subject, object, "file_permission", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, inode, access_mask);
        Ok(())
    }
}

/// Hook: mount.
#[inline]
pub fn hook_file_mount(
    task: &ProcessCtx,
    source_hash: u64,
    target_hash: u64,
    fstype_hash: u64,
    flags: u64,
) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().file_mount(task, source_hash, target_hash, fstype_hash, flags);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode: 0,
                mode: 0,
                path_hash: target_hash,
            };
            emit_denial_audit(subject, object, "file_mount", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, source_hash, target_hash, fstype_hash, flags);
        Ok(())
    }
}

/// Hook: umount.
#[inline]
pub fn hook_file_umount(task: &ProcessCtx, target_hash: u64, flags: u64) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().file_umount(task, target_hash, flags);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Path {
                inode: 0,
                mode: 0,
                path_hash: target_hash,
            };
            emit_denial_audit(subject, object, "file_umount", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, target_hash, flags);
        Ok(())
    }
}

// ============================================================================
// Memory Hooks
// ============================================================================

/// Hook for anonymous mmap operations.
///
/// This hook is called for memory mappings not backed by a file.
/// Policies can use this to enforce W^X or other memory protection rules.
///
/// `addr` and `flags` are the request, checked before placement: with
/// `MAP_FIXED_NOREPLACE` (`0x100000` in `flags`) the mapping lands exactly at
/// `addr` or not at all, otherwise `addr` is a hint and the mapping may land
/// elsewhere. The audit object records the requested address.
/// (`mremap`'s call passes its final relocation address.)
#[inline]
pub fn hook_memory_mmap(
    task: &ProcessCtx,
    addr: u64,
    len: u64,
    prot: u32,
    flags: u32,
) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().memory_mmap(task, addr, len, prot, flags);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Memory {
                vaddr: addr,
                size: len,
                prot,
            };
            emit_denial_audit(subject, object, "memory_mmap", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, addr, len, prot, flags);
        Ok(())
    }
}

/// Hook for mprotect operations.
///
/// Called when a process changes memory protection.
#[inline]
pub fn hook_memory_mprotect(task: &ProcessCtx, addr: u64, len: u64, prot: u32) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().memory_mprotect(task, addr, len, prot);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Memory {
                vaddr: addr,
                size: len,
                prot,
            };
            emit_denial_audit(subject, object, "memory_mprotect", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, addr, len, prot);
        Ok(())
    }
}

/// Hook for brk (heap) operations.
///
/// Called when a process extends or shrinks its heap.
#[inline]
pub fn hook_memory_brk(task: &ProcessCtx, new_brk: u64) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().memory_brk(task, new_brk);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Memory {
                vaddr: new_brk,
                size: 0,
                prot: 0,
            };
            emit_denial_audit(subject, object, "memory_brk", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, new_brk);
        Ok(())
    }
}

/// Hook for munmap operations.
///
/// Called when a process unmaps a memory region.
/// Policies can use this to audit or control memory unmapping.
#[inline]
pub fn hook_memory_munmap(task: &ProcessCtx, addr: u64, len: u64) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().memory_munmap(task, addr, len);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Memory {
                vaddr: addr,
                size: len,
                prot: 0,
            };
            emit_denial_audit(subject, object, "memory_munmap", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, addr, len);
        Ok(())
    }
}

/// Hook: IPC send.
#[inline]
pub fn hook_ipc_send(task: &ProcessCtx, ctx: &IpcCtx) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().ipc_send(task, ctx);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "ipc_send", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, ctx);
        Ok(())
    }
}

/// Hook: IPC receive.
#[inline]
pub fn hook_ipc_recv(task: &ProcessCtx, ctx: &IpcCtx) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().ipc_recv(task, ctx);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "ipc_recv", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, ctx);
        Ok(())
    }
}

/// Hook: pipe creation.
#[inline]
pub fn hook_ipc_pipe(task: &ProcessCtx) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().ipc_pipe(task);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "ipc_pipe", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = task;
        Ok(())
    }
}

/// Hook: futex operation.
#[inline]
pub fn hook_ipc_futex(task: &ProcessCtx, addr: usize, op: u32) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().ipc_futex(task, addr, op);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Memory {
                vaddr: addr as u64,
                size: 0,
                prot: 0,
            };
            emit_denial_audit(subject, object, "ipc_futex", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, addr, op);
        Ok(())
    }
}

/// Hook: shared memory operation.
#[inline]
pub fn hook_ipc_shm(task: &ProcessCtx, shm_id: u64, size: usize, rights: CapRights) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().ipc_shm(task, shm_id, size, rights);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Memory {
                vaddr: 0,
                size: size as u64,
                prot: 0,
            };
            emit_denial_audit(subject, object, "ipc_shm", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, shm_id, size, rights);
        Ok(())
    }
}

/// Hook: signal send.
#[inline]
pub fn hook_signal_send(task: &ProcessCtx, ctx: &SignalCtx) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().signal_send(task, ctx);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            let object = AuditObject::Process {
                pid: ctx.target_pid as u32,
                signal: Some(ctx.sig as u32),
            };
            emit_denial_audit(subject, object, "signal_send", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, ctx);
        Ok(())
    }
}

/// Hook: ptrace access to another task (Linux `security_ptrace_access_check`).
/// `op` is a [`ptrace_op`] mode. R191-3: `get_robust_list` calls it for a
/// target outside the caller's thread group once the DAC check passed; the
/// family's other syscalls are fenced by [`PARTIALLY_WIRED_HOOKS`].
#[inline]
pub fn hook_ptrace(tracer: &ProcessCtx, target: &ProcessCtx, op: u32) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().ptrace(tracer, target, op);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(tracer);
            let object = AuditObject::Process {
                pid: target.pid as u32,
                signal: None,
            };
            emit_denial_audit(subject, object, "ptrace", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (tracer, target, op);
        Ok(())
    }
}

/// Hook: socket creation.
#[inline]
pub fn hook_net_socket(task: &ProcessCtx, ctx: &NetCtx) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().net_socket(task, ctx);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "net_socket", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, ctx);
        Ok(())
    }
}

/// Hook: socket bind.
#[inline]
pub fn hook_net_bind(task: &ProcessCtx, ctx: &NetCtx) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().net_bind(task, ctx);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "net_bind", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, ctx);
        Ok(())
    }
}

/// Hook: socket connect.
#[inline]
pub fn hook_net_connect(task: &ProcessCtx, ctx: &NetCtx) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().net_connect(task, ctx);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "net_connect", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, ctx);
        Ok(())
    }
}

/// Hook: socket listen.
#[inline]
pub fn hook_net_listen(task: &ProcessCtx, ctx: &NetCtx, backlog: u32) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().net_listen(task, ctx, backlog);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "net_listen", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, ctx, backlog);
        Ok(())
    }
}

/// Hook: socket accept.
#[inline]
pub fn hook_net_accept(task: &ProcessCtx, ctx: &NetCtx) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().net_accept(task, ctx);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "net_accept", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, ctx);
        Ok(())
    }
}

/// Hook: setsockopt.
#[inline]
pub fn hook_net_setsockopt(task: &ProcessCtx, ctx: &NetCtx, level: i32, optname: i32) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().net_setsockopt(task, ctx, level, optname);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "net_setsockopt", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, ctx, level, optname);
        Ok(())
    }
}

/// Hook: network send.
#[inline]
pub fn hook_net_send(task: &ProcessCtx, ctx: &NetCtx, bytes: usize) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().net_send(task, ctx, bytes);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "net_send", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, ctx, bytes);
        Ok(())
    }
}

/// Hook: network receive.
#[inline]
pub fn hook_net_recv(task: &ProcessCtx, ctx: &NetCtx, bytes: usize) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().net_recv(task, ctx, bytes);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "net_recv", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, ctx, bytes);
        Ok(())
    }
}

/// Hook: socket shutdown.
#[inline]
pub fn hook_net_shutdown(task: &ProcessCtx, ctx: &NetCtx, how: i32) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().net_shutdown(task, ctx, how);
        // Add denial audit
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "net_shutdown", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, ctx, how);
        Ok(())
    }
}

/// Hook for control-plane network operations (ARP, ICMP).
///
/// This hook gates control-plane traffic that bypasses the socket layer,
/// ensuring LSM policy can deny or audit ARP cache updates and ICMP replies.
///
/// # Arguments
///
/// * `ctx` - Control-plane context with operation type and addresses
///
/// # Returns
///
/// `Ok(())` if operation is allowed, `Err(LsmError::Denied)` if blocked by policy
#[inline]
pub fn hook_net_control(ctx: &NetControlCtx) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        // Default policy allows all control-plane traffic
        // Custom policies can override net_control() to implement restrictions
        let res = policy().net_control(ctx);
        if let Err(ref err) = res {
            // Use kernel context (pid=0) for control-plane operations
            let subject = AuditSubject::new(0, 0, 0, None);
            let op_name = match ctx.op {
                NetControlOp::ArpLearn => "arp_learn",
                NetControlOp::ArpReply => "arp_reply",
                NetControlOp::IcmpEchoReply => "icmp_echo_reply",
                NetControlOp::IcmpError => "icmp_error",
            };
            emit_denial_audit(subject, AuditObject::None, op_name, err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = ctx;
        Ok(())
    }
}

// ============================================================================
// Network Namespace Device Assignment Hook (D3 NETNS-DATAPLANE-CONFIG)
// ============================================================================

/// Hook: network device reassignment between namespaces.
///
/// Called before a network device is moved from one network namespace to
/// another. This is a privileged operation that affects network isolation
/// boundaries.
///
/// # Arguments
///
/// * `task` - Process attempting the device move
/// * `device_idx` - Network device index being moved
/// * `from_ns_id` - Source network namespace ID
/// * `to_ns_id` - Destination network namespace ID
///
/// # Returns
///
/// `Ok(())` if operation is allowed, `Err(LsmError::Denied)` if blocked by policy
#[inline]
pub fn hook_net_device_move(
    task: &ProcessCtx,
    device_idx: u32,
    from_ns_id: u64,
    to_ns_id: u64,
) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        // Device move is a control-plane operation that requires CAP_NET_ADMIN.
        // Policies can implement additional restrictions (e.g., deny device moves
        // from specific namespaces, or require explicit device allowlists).
        let res = policy().net_device_move(task, device_idx, from_ns_id, to_ns_id);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "net_device_move", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, device_idx, from_ns_id, to_ns_id);
        Ok(())
    }
}

// ============================================================================
// Scheduler Isolation Hooks
// ============================================================================

/// Hook: cpuset management (create, destroy, set CPU mask).
///
/// `sched::cpuset` calls this from every management entry point,
/// after its own host-root/`CapRights::ADMIN` gate (`CpusetAdmin`). A future
/// cpuset syscall therefore inherits MAC mediation without extra wiring.
///
/// # Arguments
///
/// * `task` - Authorized subject (kernel context uses the kernel subject)
/// * `op` - One of [`cpuset_op`]
/// * `cpuset_id` - Target cpuset (the parent for `CREATE`)
/// * `cpus` - Requested CPU mask (`0` for `DESTROY`)
#[inline]
pub fn hook_sched_cpuset(task: &ProcessCtx, op: u32, cpuset_id: u64, cpus: u64) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().sched_cpuset(task, op, cpuset_id, cpus);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "sched_cpuset", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, op, cpuset_id, cpus);
        Ok(())
    }
}

// ============================================================================
// Livepatch Hooks
// ============================================================================

/// Hook: livepatch load from userspace.
///
/// Called before a livepatch module is loaded. This is the most powerful
/// livepatch operation (introduces arbitrary kernel code), so policies
/// should gate it behind strong capability checks.
#[inline]
pub fn hook_kpatch_load(task: &ProcessCtx, patch_len: usize) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().kpatch_load(task, patch_len);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "kpatch_load", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, patch_len);
        Ok(())
    }
}

/// Hook: livepatch enable (activate INT3 detour).
#[inline]
pub fn hook_kpatch_enable(task: &ProcessCtx, patch_id: u64) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().kpatch_enable(task, patch_id);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "kpatch_enable", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, patch_id);
        Ok(())
    }
}

/// Hook: livepatch disable (rollback detour).
#[inline]
pub fn hook_kpatch_disable(task: &ProcessCtx, patch_id: u64) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().kpatch_disable(task, patch_id);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "kpatch_disable", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, patch_id);
        Ok(())
    }
}

/// Hook: livepatch unload (free exec memory).
#[inline]
pub fn hook_kpatch_unload(task: &ProcessCtx, patch_id: u64) -> LsmResult {
    #[cfg(feature = "lsm")]
    {
        let res = policy().kpatch_unload(task, patch_id);
        if let Err(ref err) = res {
            let subject = audit_subject_from_process_ctx(task);
            emit_denial_audit(subject, AuditObject::None, "kpatch_unload", err);
        }
        res
    }
    #[cfg(not(feature = "lsm"))]
    {
        let _ = (task, patch_id);
        Ok(())
    }
}

// ============================================================================
// Initialization
// ============================================================================

/// Initialize the LSM subsystem.
///
/// Must be called during kernel boot. Sets the default permissive policy.
pub fn init() {
    #[cfg(feature = "lsm")]
    {
        if POLICY_SEALED.load(Ordering::Acquire) {
            return;
        }
        // Initialize the policy registry with the permissive policy
        // This ensures policy() never returns from the null branch after init
        let slot_ptr = &PERMISSIVE_SLOT as *const PolicySlot as *mut PolicySlot;
        with_policy_irqs_disabled(|| {
            let _guard = USER_POLICY_SLOT.lock();
            if POLICY_SEALED.load(Ordering::Acquire) {
                return;
            }
            publish_policy_slot(
                slot_ptr,
                PERMISSIVE.has_syscall_hooks(),
                PERMISSIVE.has_path_hash_hooks(),
                true,
            );
        });
    }
    #[cfg(not(feature = "lsm"))]
    {
        cpu_local::clear_syscall_fast_blocker(cpu_local::SYSCALL_BLOCKER_LSM_NON_PERMISSIVE);
    }
}

#[cfg(all(test, feature = "lsm"))]
mod syscall_fastpath_tests {
    use super::*;
    use crate::policy::{DenyAllPolicy, LsmPolicy, PermissivePolicy, SECURE_BASELINE};

    struct DefaultCustomPolicy;
    impl LsmPolicy for DefaultCustomPolicy {
        fn name(&self) -> &'static str {
            "custom-default"
        }
    }

    static DENY_ALL: DenyAllPolicy = DenyAllPolicy;
    static POLICY_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn syscall_ctx_from_snapshot_fails_closed_on_missing_creds() {
        let args = [1, 2, 3, 4, 5, 6];
        assert!(
            SyscallCtx::from_snapshot(42, 40, None, 39, &args).is_none(),
            "missing credentials must fail closed (R184-U01-1)"
        );
        let ctx = SyscallCtx::from_snapshot(
            42,
            40,
            Some(Credentials {
                uid: 1000,
                gid: 1001,
                euid: 1002,
                egid: 1003,
            }),
            39,
            &args,
        )
        .expect("valid credentials must build SyscallCtx");
        assert_eq!(ctx.pid, 42);
        assert_eq!(ctx.tgid, 40);
        assert_eq!(ctx.uid, 1000);
        assert_eq!(ctx.gid, 1001);
        assert_eq!(ctx.euid, 1002);
        assert_eq!(ctx.egid, 1003);
        assert_eq!(ctx.syscall_nr, 39);
        assert_eq!(ctx.args, args);
    }

    #[test]
    fn lsm_syscall_hook_fast_path_is_fail_closed_for_enforcing_policies() {
        let _guard = POLICY_LOCK.lock();
        assert!(!PermissivePolicy.has_syscall_hooks());
        assert!(!SECURE_BASELINE.has_syscall_hooks());
        #[cfg(feature = "syscall_test")]
        assert!(!SYSCALL_TEST_POLICY.has_syscall_hooks());
        assert!(
            DENY_ALL.has_syscall_hooks(),
            "DenyAllPolicy must keep syscall hooks active"
        );
        assert!(
            DefaultCustomPolicy.has_syscall_hooks(),
            "trait default must fail closed (true)"
        );

        let ctx = SyscallCtx::from_snapshot(
            7,
            7,
            Some(Credentials {
                uid: 0,
                gid: 0,
                euid: 0,
                egid: 0,
            }),
            39,
            &[0; 6],
        )
        .unwrap();

        set_policy(&DENY_ALL);
        assert!(ACTIVE_HAS_SYSCALL_HOOKS.load(Ordering::Acquire));
        assert_eq!(hook_syscall_enter(&ctx), Err(LsmError::Denied));
        let subject = ProcessCtx::new(7, 7, 0, 0, 0, 0);
        assert_eq!(hook_file_mmap(&subject, 42, 4, 2), Err(LsmError::Denied));

        init();
        assert!(!ACTIVE_HAS_SYSCALL_HOOKS.load(Ordering::Acquire));
        assert_eq!(hook_syscall_enter(&ctx), Ok(()));
        assert_eq!(hook_syscall_exit(&ctx, 0), Ok(()));
        assert_eq!(hook_file_mmap(&subject, 42, 4, 2), Ok(()));
    }

    #[test]
    fn task_setresgid_and_task_capset_hooks_are_mediated_independently() {
        extern crate std;
        let _guard = POLICY_LOCK.lock();

        struct RestorePermissive;
        impl Drop for RestorePermissive {
            fn drop(&mut self) {
                init();
            }
        }
        let _restore = RestorePermissive;

        std::thread_local! {
            static SETRESUID_HITS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
            static SETRESGID_HITS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
            static CAPSET_HITS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
        }

        struct RecordingPolicy;
        impl LsmPolicy for RecordingPolicy {
            fn name(&self) -> &'static str {
                "recording-gid-capset"
            }

            fn task_setresuid(
                &self,
                _task: &ProcessCtx,
                _ruid: u32,
                _euid: u32,
                _suid: u32,
            ) -> LsmResult {
                SETRESUID_HITS.with(|c| c.set(c.get() + 1));
                Ok(())
            }

            fn task_setresgid(
                &self,
                _task: &ProcessCtx,
                rgid: u32,
                egid: u32,
                sgid: u32,
            ) -> LsmResult {
                SETRESGID_HITS.with(|c| c.set(c.get() + 1));
                if rgid == 0 || egid == 0 || sgid == 0 {
                    Err(LsmError::Denied)
                } else {
                    Ok(())
                }
            }

            fn task_capset(
                &self,
                _task: &ProcessCtx,
                effective: u64,
                permitted: u64,
                inheritable: u64,
            ) -> LsmResult {
                CAPSET_HITS.with(|c| c.set(c.get() + 1));
                if (effective | permitted | inheritable) != 0 {
                    Err(LsmError::Denied)
                } else {
                    Ok(())
                }
            }
        }

        static RECORDING: RecordingPolicy = RecordingPolicy;
        let nonroot = ProcessCtx::new(50, 50, 1000, 1000, 1000, 1000);
        let root = ProcessCtx::new(1, 1, 0, 0, 0, 0);

        // DenyAllPolicy denies both hooks.
        assert_eq!(
            DENY_ALL.task_setresgid(&root, 1000, 1000, 1000),
            Err(LsmError::Denied)
        );
        assert_eq!(DENY_ALL.task_capset(&root, 0, 0, 0), Err(LsmError::Denied));

        // SecureBaselinePolicy denies nonroot gid 0 and nonroot non-zero capset.
        assert_eq!(
            SECURE_BASELINE.task_setresgid(&nonroot, 1000, 0, 1000),
            Err(LsmError::Denied)
        );
        assert_eq!(
            SECURE_BASELINE.task_setresgid(&nonroot, 1000, 1000, 1000),
            Ok(())
        );
        assert_eq!(
            SECURE_BASELINE.task_capset(&nonroot, 1, 1, 0),
            Err(LsmError::Denied)
        );
        assert_eq!(SECURE_BASELINE.task_capset(&nonroot, 0, 0, 0), Ok(()));
        assert_eq!(SECURE_BASELINE.task_capset(&root, 1, 1, 0), Ok(()));

        // StackedLsmPolicy forwards both hooks.
        let mut stack = crate::ima::StackedLsmPolicy::new();
        assert!(stack.push(&RECORDING).is_ok());
        SETRESUID_HITS.with(|c| c.set(0));
        SETRESGID_HITS.with(|c| c.set(0));
        CAPSET_HITS.with(|c| c.set(0));
        assert_eq!(
            stack.task_setresgid(&nonroot, 0, 1000, 1000),
            Err(LsmError::Denied)
        );
        assert_eq!(stack.task_capset(&nonroot, 1, 0, 0), Err(LsmError::Denied));
        assert_eq!(SETRESUID_HITS.with(|c| c.get()), 0);
        assert_eq!(SETRESGID_HITS.with(|c| c.get()), 1);
        assert_eq!(CAPSET_HITS.with(|c| c.get()), 1);

        // hook_task_setresgid / hook_task_capset dispatch to the active policy.
        set_policy(&RECORDING);
        assert_eq!(
            hook_task_setresgid(&nonroot, 1000, 0, u32::MAX),
            Err(LsmError::Denied)
        );
        assert_eq!(hook_task_capset(&nonroot, 1, 1, 0), Err(LsmError::Denied));
        assert_eq!(SETRESUID_HITS.with(|c| c.get()), 0);
        assert_eq!(SETRESGID_HITS.with(|c| c.get()), 2);
        assert_eq!(CAPSET_HITS.with(|c| c.get()), 2);
    }

    #[test]
    fn path_hash_hooks_flag_and_lazy_mediation_skip_hashing_for_baseline_policy() {
        use crate::ima::StackedLsmPolicy;
        use core::sync::atomic::{AtomicUsize, Ordering};

        let _guard = POLICY_LOCK.lock();
        struct RestoreInit;
        impl Drop for RestoreInit {
            fn drop(&mut self) {
                init();
            }
        }
        let _restore = RestoreInit;

        assert!(!PermissivePolicy.has_path_hash_hooks());
        assert!(!SECURE_BASELINE.has_path_hash_hooks());
        assert!(!crate::ima::IMA_POLICY.has_path_hash_hooks());
        #[cfg(feature = "syscall_test")]
        assert!(!crate::policy::SYSCALL_TEST_POLICY.has_path_hash_hooks());
        assert!(DENY_ALL.has_path_hash_hooks());
        assert!(
            DefaultCustomPolicy.has_path_hash_hooks(),
            "trait default must fail closed (true)"
        );

        let empty_stack = StackedLsmPolicy::new();
        assert!(
            empty_stack.has_path_hash_hooks(),
            "empty StackedLsmPolicy fails closed and must not skip file_lookup"
        );
        let stacked_no_hash =
            StackedLsmPolicy::from_policies(&[&PERMISSIVE, &SECURE_BASELINE]).unwrap();
        assert!(!stacked_no_hash.has_path_hash_hooks());
        let stacked_with_hash =
            StackedLsmPolicy::from_policies(&[&SECURE_BASELINE, &DENY_ALL]).unwrap();
        assert!(stacked_with_hash.has_path_hash_hooks());

        set_policy(&SECURE_BASELINE);
        assert!(!has_path_hash_hooks());
        let subject = ProcessCtx::new(99, 99, 1000, 1000, 0, 0);
        let hash_calls = AtomicUsize::new(0);
        assert!(
            mediate_file_open_lazy_hash(&subject, 42, OpenFlags(0), 0, || {
                // Test-only counter, never an identity. lint-fetch-add: allow
                hash_calls.fetch_add(1, Ordering::Relaxed);
                0xdead_beef
            })
            .is_ok()
        );
        assert!(hook_file_create(&subject, 42, 0o644, || {
            // Test-only counter, never an identity. lint-fetch-add: allow
            hash_calls.fetch_add(1, Ordering::Relaxed);
            0xdead_beef
        })
        .is_ok());
        assert_eq!(
            hash_calls.load(Ordering::Relaxed),
            0,
            "SecureBaselinePolicy must not eagerly invoke path hashing on allow"
        );

        set_policy(&DENY_ALL);
        assert!(has_path_hash_hooks());
        assert!(
            mediate_file_open_lazy_hash(&subject, 42, OpenFlags(0), 0, || {
                // Test-only counter, never an identity. lint-fetch-add: allow
                hash_calls.fetch_add(1, Ordering::Relaxed);
                0x1234_5678
            })
            .is_err()
        );
        assert_eq!(
            hash_calls.load(Ordering::Relaxed),
            1,
            "policy with has_path_hash_hooks() == true must compute path hash exactly once"
        );
        assert!(hook_file_create(&subject, 42, 0o644, || {
            // Test-only counter, never an identity. lint-fetch-add: allow
            hash_calls.fetch_add(1, Ordering::Relaxed);
            0x1234_5678
        })
        .is_err());
        assert_eq!(
            hash_calls.load(Ordering::Relaxed),
            2,
            "hook_file_create must compute name hash exactly once when policy uses path hashes"
        );
    }
}

#[cfg(all(test, feature = "lsm"))]
#[path = "regression_tests/audit_host_uid_ns.rs"]
mod audit_host_uid_ns_regression_tests;
