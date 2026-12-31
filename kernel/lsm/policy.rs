//! LSM Policy trait and implementations.
//!
//! This module defines the `LsmPolicy` trait that all security policies must
//! implement, along with the default `PermissivePolicy` that allows all operations.
//!
//! # Design
//!
//! Each hook method has a default implementation that returns `Ok(())`,
//! allowing policies to selectively override only the hooks they care about.
//!
//! # Security Note
//!
//! Policies should be side-effect free aside from:
//! - Access control decisions (return Ok/Err)
//! - Audit logging (via the audit subsystem)
//!
//! Policies MUST NOT:
//! - Perform I/O operations
//! - Allocate unbounded memory
//! - Hold locks across hook calls

#![allow(unused_variables)]

extern crate alloc;

use core::fmt;

use cap::{CapId, CapRights};

use crate::{FileCtx, IpcCtx, NetControlCtx, NetCtx, OpenFlags, ProcessCtx, SignalCtx, SyscallCtx};

/// Linux `LSM_ATTR_*` attribute selectors (shared across `lsm` and `kernel_core`).
pub const LSM_ATTR_CURRENT: u32 = 100;
pub const LSM_ATTR_EXEC: u32 = 101;
pub const LSM_ATTR_FSCREATE: u32 = 102;
pub const LSM_ATTR_KEYCREATE: u32 = 103;
pub const LSM_ATTR_PREV: u32 = 104;
pub const LSM_ATTR_SOCKCREATE: u32 = 105;

// ============================================================================
// LSM Result and Error Types
// ============================================================================

/// LSM hook result type.
pub type LsmResult<T = ()> = core::result::Result<T, LsmError>;

/// LSM errors (policy-denied or internal failures).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LsmError {
    /// Operation denied by security policy.
    Denied,

    /// Internal policy error (e.g., misconfiguration).
    Internal,
}

impl fmt::Display for LsmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LsmError::Denied => write!(f, "lsm: operation denied by policy"),
            LsmError::Internal => write!(f, "lsm: internal policy error"),
        }
    }
}

// ============================================================================
// LSM Policy Trait
// ============================================================================

/// LSM policy interface.
///
/// Implementations should be stateless or use interior mutability with
/// appropriate synchronization. All methods must be safe to call from
/// interrupt context (IRQ-safe).
///
/// # Default Implementations
///
/// All hook methods have default implementations that return `Ok(())`,
/// representing a permissive policy. Override specific methods to
/// implement access control.
pub trait LsmPolicy: Send + Sync {
    /// Policy name for identification and logging.
    fn name(&self) -> &'static str {
        "unnamed"
    }

    /// Policy priority (lower = checked first).
    /// Default is 100 (medium priority).
    fn priority(&self) -> u32 {
        100
    }

    /// Whether this policy implements non-trivial `syscall_enter` or
    /// `syscall_exit` mediation.
    ///
    /// Defaults to `true` (fail-closed) so any custom or future policy
    /// automatically runs syscall hooks unless it explicitly opts out.
    fn has_syscall_hooks(&self) -> bool {
        true
    }

    /// Whether this policy overrides `file_lookup` or inspects path-component
    /// hashes (`FileCtx::path_hash` / `file_create` `name_hash`).
    ///
    /// Defaults to `true` (fail-closed, matching [`Self::has_syscall_hooks`])
    /// so custom or future policies always run `file_lookup` and receive real
    /// path hashes unless they explicitly opt out. Built-in policies that leave
    /// `file_lookup` as a no-op and ignore path/name hashes on allow
    /// (`PermissivePolicy`, `SecureBaselinePolicy`, `SyscallTestPolicy`,
    /// `ImaPolicy`) explicitly override this to `false`.
    fn has_path_hash_hooks(&self) -> bool {
        true
    }

    // ========================================================================
    // Syscall Hooks
    // ========================================================================

    /// Called before syscall execution.
    ///
    /// Return `Err(LsmError::Denied)` to block the syscall.
    fn syscall_enter(&self, ctx: &SyscallCtx) -> LsmResult {
        Ok(())
    }

    /// Called after syscall execution.
    ///
    /// Primarily for auditing; cannot change the return value.
    fn syscall_exit(&self, ctx: &SyscallCtx, ret: isize) -> LsmResult {
        Ok(())
    }

    // ========================================================================
    // Process Lifecycle Hooks
    // ========================================================================

    /// Called when a process forks.
    fn task_fork(&self, parent: &ProcessCtx, child: &ProcessCtx) -> LsmResult {
        Ok(())
    }

    /// Called before exec() replaces the process image.
    fn task_exec(&self, task: &ProcessCtx, path_hash: u64) -> LsmResult {
        Ok(())
    }

    /// Called when a process exits.
    fn task_exit(&self, task: &ProcessCtx, code: i32) -> LsmResult {
        Ok(())
    }

    /// Called when a process changes its UID/GID.
    fn task_setuid(&self, task: &ProcessCtx, new_uid: u32, new_gid: u32) -> LsmResult {
        Ok(())
    }

    /// Called when a process changes its real/effective/saved UIDs.
    fn task_setresuid(&self, task: &ProcessCtx, ruid: u32, euid: u32, suid: u32) -> LsmResult {
        Ok(())
    }

    /// Called when a process changes its real/effective/saved GIDs (`setregid`/`setresgid`).
    fn task_setresgid(&self, task: &ProcessCtx, rgid: u32, egid: u32, sgid: u32) -> LsmResult {
        Ok(())
    }

    /// Called when a process changes its supplementary groups.
    fn task_setgroups(&self, task: &ProcessCtx, groups: &[u32]) -> LsmResult {
        Ok(())
    }

    /// Called for prctl() operations.
    fn task_prctl(&self, task: &ProcessCtx, option: i32, arg2: u64) -> LsmResult {
        Ok(())
    }

    /// Called when a task creates new namespaces via `unshare(2)`,
    /// after basic flag validation and capability checks but BEFORE any
    /// namespace state change. `flags` is the `CLONE_NEW*` set being unshared.
    /// Lets a policy mediate (deny/audit) privilege-relevant namespace creation.
    fn task_unshare(&self, task: &ProcessCtx, flags: u64) -> LsmResult {
        Ok(())
    }

    /// Called when a task joins an existing namespace via `setns(2)`,
    /// after capability checks but BEFORE the namespace switch. `nstype` is the
    /// namespace type (`CLONE_NEW*`); `target_ns_id` identifies the namespace
    /// being joined so a policy can confine cross-namespace moves.
    fn task_setns(&self, task: &ProcessCtx, nstype: u64, target_ns_id: u64) -> LsmResult {
        Ok(())
    }

    /// Called when a process modifies capabilities.
    fn task_cap_modify(&self, task: &ProcessCtx, cap_id: CapId, op: u32) -> LsmResult {
        Ok(())
    }

    /// Called when a process updates its POSIX capability sets via `capset(2)`.
    fn task_capset(
        &self,
        task: &ProcessCtx,
        effective: u64,
        permitted: u64,
        inheritable: u64,
    ) -> LsmResult {
        Ok(())
    }

    /// Called when a task updates one of its own LSM security attributes via
    /// `lsm_set_self_attr(460)`.
    fn task_set_self_attr(
        &self,
        task: &ProcessCtx,
        attr: u32,
        lsm_id: u64,
        value: &[u8],
    ) -> LsmResult {
        Ok(())
    }

    // ========================================================================
    // VFS Hooks
    // ========================================================================

    /// Called during path lookup for each component.
    fn file_lookup(&self, task: &ProcessCtx, parent_inode: u64, name_hash: u64) -> LsmResult {
        Ok(())
    }

    /// Called when a file is opened.
    fn file_open(
        &self,
        task: &ProcessCtx,
        inode: u64,
        flags: OpenFlags,
        ctx: &FileCtx,
    ) -> LsmResult {
        Ok(())
    }

    /// Called when a file is created.
    fn file_create(
        &self,
        task: &ProcessCtx,
        parent_inode: u64,
        name_hash: u64,
        mode: u32,
    ) -> LsmResult {
        Ok(())
    }

    /// Called when a file is mmap'd.
    fn file_mmap(&self, task: &ProcessCtx, inode: u64, prot: u32, flags: u32) -> LsmResult {
        Ok(())
    }

    // ========================================================================
    // Memory Hooks
    // ========================================================================

    /// Called for anonymous mmap operations.
    ///
    /// This hook is invoked for memory mappings that are not backed by a file.
    /// Policies can use this to enforce memory protection rules (e.g., W^X).
    ///
    /// # Arguments
    /// * `task` - Process context
    /// * `addr` - Requested address (0 for kernel-chosen)
    /// * `len` - Length of the mapping
    /// * `prot` - Protection flags (PROT_READ, PROT_WRITE, PROT_EXEC)
    /// * `flags` - Mapping flags (MAP_PRIVATE, MAP_SHARED, etc.)
    fn memory_mmap(
        &self,
        task: &ProcessCtx,
        addr: u64,
        len: u64,
        prot: u32,
        flags: u32,
    ) -> LsmResult {
        Ok(())
    }

    /// Called for mprotect operations.
    ///
    /// This hook is invoked when a process changes memory protection.
    /// Policies can use this to enforce W^X or other memory protection rules.
    ///
    /// # Arguments
    /// * `task` - Process context
    /// * `addr` - Start address of the region
    /// * `len` - Length of the region
    /// * `prot` - New protection flags
    fn memory_mprotect(&self, task: &ProcessCtx, addr: u64, len: u64, prot: u32) -> LsmResult {
        Ok(())
    }

    /// Called for brk (heap) operations.
    ///
    /// This hook is invoked when a process extends or shrinks its heap.
    /// Policies can use this to monitor heap growth.
    ///
    /// # Arguments
    /// * `task` - Process context
    /// * `new_brk` - Requested new break address
    fn memory_brk(&self, task: &ProcessCtx, new_brk: u64) -> LsmResult {
        Ok(())
    }

    /// Called for munmap operations.
    ///
    /// This hook is invoked when a process unmaps a memory region.
    /// Policies can use this to audit or control memory unmapping.
    ///
    /// # Arguments
    /// * `task` - Process context
    /// * `addr` - Start address of the unmapped region
    /// * `len` - Length of the region
    fn memory_munmap(&self, task: &ProcessCtx, addr: u64, len: u64) -> LsmResult {
        Ok(())
    }

    /// Called when file permissions are changed.
    fn file_chmod(&self, task: &ProcessCtx, inode: u64, mode: u32) -> LsmResult {
        Ok(())
    }

    /// Called when file ownership is changed.
    fn file_chown(&self, task: &ProcessCtx, inode: u64, uid: u32, gid: u32) -> LsmResult {
        Ok(())
    }

    /// Called when a file is unlinked (deleted).
    fn file_unlink(&self, task: &ProcessCtx, parent_inode: u64, name_hash: u64) -> LsmResult {
        Ok(())
    }

    /// Called when a file is renamed.
    fn file_rename(
        &self,
        task: &ProcessCtx,
        old_parent: u64,
        old_name_hash: u64,
        new_parent: u64,
        new_name_hash: u64,
    ) -> LsmResult {
        Ok(())
    }

    /// Called when a hard link is created.
    fn file_link(
        &self,
        task: &ProcessCtx,
        inode: u64,
        new_parent: u64,
        name_hash: u64,
    ) -> LsmResult {
        Ok(())
    }

    /// Called when a symbolic link is created.
    fn file_symlink(
        &self,
        task: &ProcessCtx,
        parent_inode: u64,
        name_hash: u64,
        target_hash: u64,
    ) -> LsmResult {
        Ok(())
    }

    /// Called when a directory is created.
    fn file_mkdir(
        &self,
        task: &ProcessCtx,
        parent_inode: u64,
        name_hash: u64,
        mode: u32,
    ) -> LsmResult {
        Ok(())
    }

    /// Called when a directory is removed.
    fn file_rmdir(&self, task: &ProcessCtx, parent_inode: u64, name_hash: u64) -> LsmResult {
        Ok(())
    }

    /// Called when a file is truncated.
    fn file_truncate(&self, task: &ProcessCtx, inode: u64, size: u64) -> LsmResult {
        Ok(())
    }

    /// Called on each read/write to check permission.
    fn file_permission(&self, task: &ProcessCtx, inode: u64, access_mask: u32) -> LsmResult {
        Ok(())
    }

    /// Called when a filesystem is mounted.
    fn file_mount(
        &self,
        task: &ProcessCtx,
        source_hash: u64,
        target_hash: u64,
        fstype_hash: u64,
        flags: u64,
    ) -> LsmResult {
        Ok(())
    }

    /// Called when a filesystem is unmounted.
    fn file_umount(&self, task: &ProcessCtx, target_hash: u64, flags: u64) -> LsmResult {
        Ok(())
    }

    // ========================================================================
    // IPC Hooks
    // ========================================================================

    /// Called when sending an IPC message.
    fn ipc_send(&self, task: &ProcessCtx, ctx: &IpcCtx) -> LsmResult {
        Ok(())
    }

    /// Called when receiving an IPC message.
    fn ipc_recv(&self, task: &ProcessCtx, ctx: &IpcCtx) -> LsmResult {
        Ok(())
    }

    /// Called when creating a pipe.
    fn ipc_pipe(&self, task: &ProcessCtx) -> LsmResult {
        Ok(())
    }

    /// Called for futex operations.
    fn ipc_futex(&self, task: &ProcessCtx, addr: usize, op: u32) -> LsmResult {
        Ok(())
    }

    /// Called for shared memory operations.
    fn ipc_shm(&self, task: &ProcessCtx, shm_id: u64, size: usize, rights: CapRights) -> LsmResult {
        Ok(())
    }

    // ========================================================================
    // Signal Hooks
    // ========================================================================

    /// Called when sending a signal.
    fn signal_send(&self, task: &ProcessCtx, ctx: &SignalCtx) -> LsmResult {
        Ok(())
    }

    /// Called for ptrace operations.
    fn ptrace(&self, tracer: &ProcessCtx, target: &ProcessCtx, op: u32) -> LsmResult {
        Ok(())
    }

    // ========================================================================
    // Network Hooks
    // ========================================================================

    /// Called when creating a socket.
    fn net_socket(&self, task: &ProcessCtx, ctx: &NetCtx) -> LsmResult {
        Ok(())
    }

    /// Called when binding a socket.
    fn net_bind(&self, task: &ProcessCtx, ctx: &NetCtx) -> LsmResult {
        Ok(())
    }

    /// Called when connecting a socket.
    fn net_connect(&self, task: &ProcessCtx, ctx: &NetCtx) -> LsmResult {
        Ok(())
    }

    /// Called when listening on a socket.
    fn net_listen(&self, task: &ProcessCtx, ctx: &NetCtx, backlog: u32) -> LsmResult {
        Ok(())
    }

    /// Called when accepting a connection.
    fn net_accept(&self, task: &ProcessCtx, ctx: &NetCtx) -> LsmResult {
        Ok(())
    }

    /// Called when setting socket options.
    fn net_setsockopt(
        &self,
        task: &ProcessCtx,
        ctx: &NetCtx,
        level: i32,
        optname: i32,
    ) -> LsmResult {
        Ok(())
    }

    /// Called when sending data.
    fn net_send(&self, task: &ProcessCtx, ctx: &NetCtx, bytes: usize) -> LsmResult {
        Ok(())
    }

    /// Called when receiving data.
    fn net_recv(&self, task: &ProcessCtx, ctx: &NetCtx, bytes: usize) -> LsmResult {
        Ok(())
    }

    /// Called when shutting down a socket.
    fn net_shutdown(&self, task: &ProcessCtx, ctx: &NetCtx, how: i32) -> LsmResult {
        Ok(())
    }

    /// Called for control-plane network operations (ARP, ICMP).
    ///
    /// This hook gates control-plane traffic that bypasses the socket layer,
    /// allowing policies to deny or audit ARP cache updates and ICMP replies.
    fn net_control(&self, ctx: &NetControlCtx) -> LsmResult {
        Ok(())
    }

    /// D3 NETNS-DATAPLANE-CONFIG: Called when a network device is moved between namespaces.
    ///
    /// Device reassignment affects network isolation boundaries. The caller
    /// must hold CAP_NET_ADMIN in both source and target namespaces (checked
    /// by the kernel before this hook), but policies can impose additional
    /// restrictions (e.g., deny moves from specific namespaces, require
    /// explicit device allowlists).
    ///
    /// # Arguments
    ///
    /// * `task` - Process attempting the move
    /// * `device_idx` - Network device index being moved
    /// * `from_ns_id` - Source network namespace ID
    /// * `to_ns_id` - Destination network namespace ID
    fn net_device_move(
        &self,
        task: &ProcessCtx,
        device_idx: u32,
        from_ns_id: u64,
        to_ns_id: u64,
    ) -> LsmResult {
        Ok(())
    }

    // ========================================================================
    // Scheduler Isolation Hooks
    // ========================================================================

    /// Called for every cpuset management operation (`cpuset_op`).
    ///
    /// The kernel has already required host root or `CapRights::ADMIN`
    /// (`sched::cpuset::CpusetAdmin`), as it does for cgroup management, so
    /// the default allows. Policies may impose further restrictions.
    fn sched_cpuset(&self, task: &ProcessCtx, op: u32, cpuset_id: u64, cpus: u64) -> LsmResult {
        Ok(())
    }

    // ========================================================================
    // Livepatch Hooks
    // ========================================================================

    /// Called when a livepatch module is loaded from userspace.
    ///
    /// This is the most security-sensitive livepatch operation: it introduces
    /// new executable code into the kernel. Policies should verify the caller
    /// holds an equivalent of `CAP_SYS_MODULE`.
    /// Default-deny for livepatch operations.  Live patching
    /// injects executable code into the kernel, so the secure default MUST be
    /// denial.  Only a concrete policy that has verified the caller holds an
    /// equivalent of `CAP_SYS_MODULE` should override these to `Ok(())`.
    fn kpatch_load(&self, task: &ProcessCtx, patch_len: usize) -> LsmResult {
        Err(LsmError::Denied)
    }

    /// Default-deny for patch activation.
    fn kpatch_enable(&self, task: &ProcessCtx, patch_id: u64) -> LsmResult {
        Err(LsmError::Denied)
    }

    /// Default-deny for patch deactivation.
    fn kpatch_disable(&self, task: &ProcessCtx, patch_id: u64) -> LsmResult {
        Err(LsmError::Denied)
    }

    /// Default-deny for patch unloading.
    fn kpatch_unload(&self, task: &ProcessCtx, patch_id: u64) -> LsmResult {
        Err(LsmError::Denied)
    }
}

// ============================================================================
// Built-in Policies
// ============================================================================

/// Permissive policy: allows all operations.
///
/// This is the default policy when no other policy is registered.
/// All hooks return `Ok(())`.
pub struct PermissivePolicy;

impl LsmPolicy for PermissivePolicy {
    fn name(&self) -> &'static str {
        "permissive"
    }

    fn priority(&self) -> u32 {
        u32::MAX // Lowest priority
    }

    // Trait defaults for kpatch_* now deny.  PermissivePolicy must
    // explicitly allow them to maintain its "allow everything" contract.
    fn has_syscall_hooks(&self) -> bool {
        false
    }

    fn has_path_hash_hooks(&self) -> bool {
        false
    }

    fn kpatch_load(&self, _task: &ProcessCtx, _patch_len: usize) -> LsmResult {
        Ok(())
    }
    fn kpatch_enable(&self, _task: &ProcessCtx, _patch_id: u64) -> LsmResult {
        Ok(())
    }
    fn kpatch_disable(&self, _task: &ProcessCtx, _patch_id: u64) -> LsmResult {
        Ok(())
    }
    fn kpatch_unload(&self, _task: &ProcessCtx, _patch_id: u64) -> LsmResult {
        Ok(())
    }
}

/// Deny-all policy: denies all operations.
///
/// Useful for testing or as a starting point for restrictive policies.
/// All hooks return `Err(LsmError::Denied)`.
pub struct DenyAllPolicy;
impl LsmPolicy for DenyAllPolicy {
    fn name(&self) -> &'static str {
        "deny-all"
    }

    fn priority(&self) -> u32 {
        0 // Highest priority
    }

    fn has_path_hash_hooks(&self) -> bool {
        true
    }

    // Syscall hooks
    fn syscall_enter(&self, _ctx: &SyscallCtx) -> LsmResult {
        Err(LsmError::Denied)
    }

    // Process lifecycle hooks
    fn task_fork(&self, _parent: &ProcessCtx, _child: &ProcessCtx) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn task_exec(&self, _task: &ProcessCtx, _path_hash: u64) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn task_exit(&self, _task: &ProcessCtx, _code: i32) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn task_setuid(&self, _task: &ProcessCtx, _new_uid: u32, _new_gid: u32) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn task_setresuid(&self, _task: &ProcessCtx, _ruid: u32, _euid: u32, _suid: u32) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn task_setresgid(&self, _task: &ProcessCtx, _rgid: u32, _egid: u32, _sgid: u32) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn task_setgroups(&self, _task: &ProcessCtx, _groups: &[u32]) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn task_prctl(&self, _task: &ProcessCtx, _option: i32, _arg2: u64) -> LsmResult {
        Err(LsmError::Denied)
    }

    // DenyAllPolicy must explicitly deny namespace operations too.
    fn task_unshare(&self, _task: &ProcessCtx, _flags: u64) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn task_setns(&self, _task: &ProcessCtx, _nstype: u64, _target_ns_id: u64) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn task_cap_modify(&self, _task: &ProcessCtx, _cap_id: CapId, _op: u32) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn task_capset(
        &self,
        _task: &ProcessCtx,
        _effective: u64,
        _permitted: u64,
        _inheritable: u64,
    ) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn task_set_self_attr(
        &self,
        _task: &ProcessCtx,
        _attr: u32,
        _lsm_id: u64,
        _value: &[u8],
    ) -> LsmResult {
        Err(LsmError::Denied)
    }

    // VFS hooks
    fn file_lookup(&self, _task: &ProcessCtx, _parent_inode: u64, _name_hash: u64) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn file_open(
        &self,
        _task: &ProcessCtx,
        _inode: u64,
        _flags: OpenFlags,
        _ctx: &FileCtx,
    ) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn file_create(
        &self,
        _task: &ProcessCtx,
        _parent_inode: u64,
        _name_hash: u64,
        _mode: u32,
    ) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn file_mmap(&self, _task: &ProcessCtx, _inode: u64, _prot: u32, _flags: u32) -> LsmResult {
        Err(LsmError::Denied)
    }

    // Memory hooks for DenyAllPolicy
    fn memory_mmap(
        &self,
        _task: &ProcessCtx,
        _addr: u64,
        _len: u64,
        _prot: u32,
        _flags: u32,
    ) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn memory_mprotect(&self, _task: &ProcessCtx, _addr: u64, _len: u64, _prot: u32) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn memory_brk(&self, _task: &ProcessCtx, _new_brk: u64) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn memory_munmap(&self, _task: &ProcessCtx, _addr: u64, _len: u64) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn file_chmod(&self, _task: &ProcessCtx, _inode: u64, _mode: u32) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn file_chown(&self, _task: &ProcessCtx, _inode: u64, _uid: u32, _gid: u32) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn file_unlink(&self, _task: &ProcessCtx, _parent_inode: u64, _name_hash: u64) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn file_rename(
        &self,
        _task: &ProcessCtx,
        _old_parent: u64,
        _old_name_hash: u64,
        _new_parent: u64,
        _new_name_hash: u64,
    ) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn file_link(
        &self,
        _task: &ProcessCtx,
        _inode: u64,
        _new_parent: u64,
        _name_hash: u64,
    ) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn file_symlink(
        &self,
        _task: &ProcessCtx,
        _parent_inode: u64,
        _name_hash: u64,
        _target_hash: u64,
    ) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn file_mkdir(
        &self,
        _task: &ProcessCtx,
        _parent_inode: u64,
        _name_hash: u64,
        _mode: u32,
    ) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn file_rmdir(&self, _task: &ProcessCtx, _parent_inode: u64, _name_hash: u64) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn file_truncate(&self, _task: &ProcessCtx, _inode: u64, _size: u64) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn file_permission(&self, _task: &ProcessCtx, _inode: u64, _access_mask: u32) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn file_mount(
        &self,
        _task: &ProcessCtx,
        _source_hash: u64,
        _target_hash: u64,
        _fstype_hash: u64,
        _flags: u64,
    ) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn file_umount(&self, _task: &ProcessCtx, _target_hash: u64, _flags: u64) -> LsmResult {
        Err(LsmError::Denied)
    }

    // IPC hooks
    fn ipc_send(&self, _task: &ProcessCtx, _ctx: &IpcCtx) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn ipc_recv(&self, _task: &ProcessCtx, _ctx: &IpcCtx) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn ipc_pipe(&self, _task: &ProcessCtx) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn ipc_futex(&self, _task: &ProcessCtx, _addr: usize, _op: u32) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn ipc_shm(
        &self,
        _task: &ProcessCtx,
        _shm_id: u64,
        _size: usize,
        _rights: CapRights,
    ) -> LsmResult {
        Err(LsmError::Denied)
    }

    // Signal hooks
    fn signal_send(&self, _task: &ProcessCtx, _ctx: &SignalCtx) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn ptrace(&self, _tracer: &ProcessCtx, _target: &ProcessCtx, _op: u32) -> LsmResult {
        Err(LsmError::Denied)
    }

    // Network hooks
    fn net_socket(&self, _task: &ProcessCtx, _ctx: &NetCtx) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn net_bind(&self, _task: &ProcessCtx, _ctx: &NetCtx) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn net_connect(&self, _task: &ProcessCtx, _ctx: &NetCtx) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn net_listen(&self, _task: &ProcessCtx, _ctx: &NetCtx, _backlog: u32) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn net_accept(&self, _task: &ProcessCtx, _ctx: &NetCtx) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn net_setsockopt(
        &self,
        _task: &ProcessCtx,
        _ctx: &NetCtx,
        _level: i32,
        _optname: i32,
    ) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn net_send(&self, _task: &ProcessCtx, _ctx: &NetCtx, _bytes: usize) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn net_recv(&self, _task: &ProcessCtx, _ctx: &NetCtx, _bytes: usize) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn net_shutdown(&self, _task: &ProcessCtx, _ctx: &NetCtx, _how: i32) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn net_control(&self, _ctx: &NetControlCtx) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn net_device_move(
        &self,
        _task: &ProcessCtx,
        _device_idx: u32,
        _from_ns: u64,
        _to_ns: u64,
    ) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn syscall_exit(&self, _ctx: &SyscallCtx, _ret: isize) -> LsmResult {
        Err(LsmError::Denied)
    }

    // Livepatch hooks
    fn sched_cpuset(&self, _task: &ProcessCtx, _op: u32, _cpuset_id: u64, _cpus: u64) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn kpatch_load(&self, _task: &ProcessCtx, _patch_len: usize) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn kpatch_enable(&self, _task: &ProcessCtx, _patch_id: u64) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn kpatch_disable(&self, _task: &ProcessCtx, _patch_id: u64) -> LsmResult {
        Err(LsmError::Denied)
    }

    fn kpatch_unload(&self, _task: &ProcessCtx, _patch_id: u64) -> LsmResult {
        Err(LsmError::Denied)
    }
}

// ============================================================================
// Secure Baseline Policy
// ============================================================================

/// mmap/mprotect protection bits (Linux ABI values, matching
/// the `prot` argument the memory hooks receive from the syscall layer).
const PROT_WRITE: u32 = 0x2;
const PROT_EXEC: u32 = 0x4;

/// Deny a mapping/protection that is simultaneously writable and executable.
///
/// User-space W^X, enforced as defense-in-depth BENEATH the kernel-side
/// `strict_wxorx` validation (which covers kernel mappings only). A JIT-less
/// Secure-profile system has no legitimate W+X user mapping.
#[inline]
fn deny_user_wx(prot: u32) -> LsmResult {
    if prot & (PROT_WRITE | PROT_EXEC) == (PROT_WRITE | PROT_EXEC) {
        Err(LsmError::Denied)
    } else {
        Ok(())
    }
}

/// Minimal enforcing policy installed by the Secure hardening
/// profile at boot (`kernel/src/main.rs`), closing the R180 design finding
/// that production never installs an enforcing LSM policy.
///
/// # Enforcement surface (deliberately minimal)
///
/// Each denial below is DEFENSE-IN-DEPTH: it backs an independent primary
/// check, so a bug in that primary check no longer suffices to escalate.
///
/// 1. User W^X is checked by memory_mmap and memory_mprotect. Ordinary
///    file mappings also call file_mmap after acquiring the backing.
/// 2. Livepatch delegates through kernel_core/livepatch_ops.rs. This policy
///    inherits the default denial of the kpatch hooks.
/// 3. Credential changes call task_setuid or task_setresuid. Non-root
///    callers cannot acquire a root identity through these hooks.
/// 4. The ptrace hook mediates tracing and cross-task inspection. Non-root
///    tracers can only inspect same-euid targets with a non-root identity.
///
/// The hosted hook census requires a production caller for each family.
///
/// Everything else stays `Ok(())` — the policy is honest about being minimal:
/// it denies only classes with a second independent check or with no
/// legitimate Secure-profile use. It is side-effect free, alloc-free, and
/// lock-free (IRQ-safe per the trait contract).
pub struct SecureBaselinePolicy;

/// The single static instance installed by Secure-profile boot.
pub static SECURE_BASELINE: SecureBaselinePolicy = SecureBaselinePolicy;

impl LsmPolicy for SecureBaselinePolicy {
    fn name(&self) -> &'static str {
        "secure-baseline"
    }

    fn priority(&self) -> u32 {
        10
    }

    fn has_syscall_hooks(&self) -> bool {
        false
    }

    fn has_path_hash_hooks(&self) -> bool {
        false
    }

    fn memory_mmap(
        &self,
        _task: &ProcessCtx,
        _addr: u64,
        _len: u64,
        prot: u32,
        _flags: u32,
    ) -> LsmResult {
        deny_user_wx(prot)
    }

    fn memory_mprotect(&self, _task: &ProcessCtx, _addr: u64, _len: u64, prot: u32) -> LsmResult {
        deny_user_wx(prot)
    }

    fn file_mmap(&self, _task: &ProcessCtx, _inode: u64, prot: u32, _flags: u32) -> LsmResult {
        deny_user_wx(prot)
    }

    fn task_setuid(&self, task: &ProcessCtx, new_uid: u32, new_gid: u32) -> LsmResult {
        if task.euid != 0 && (new_uid == 0 || new_gid == 0) {
            Err(LsmError::Denied)
        } else {
            Ok(())
        }
    }

    fn task_setresuid(&self, task: &ProcessCtx, ruid: u32, euid: u32, suid: u32) -> LsmResult {
        if task.euid != 0 && (ruid == 0 || euid == 0 || suid == 0) {
            Err(LsmError::Denied)
        } else {
            Ok(())
        }
    }

    fn task_setresgid(&self, task: &ProcessCtx, rgid: u32, egid: u32, sgid: u32) -> LsmResult {
        if task.euid != 0 && (rgid == 0 || egid == 0 || sgid == 0) {
            Err(LsmError::Denied)
        } else {
            Ok(())
        }
    }

    fn task_capset(
        &self,
        task: &ProcessCtx,
        effective: u64,
        permitted: u64,
        inheritable: u64,
    ) -> LsmResult {
        if task.euid != 0 && (effective != 0 || permitted != 0 || inheritable != 0) {
            Err(LsmError::Denied)
        } else {
            Ok(())
        }
    }

    fn ptrace(&self, tracer: &ProcessCtx, target: &ProcessCtx, _op: u32) -> LsmResult {
        let target_is_root = target.uid == 0 || target.euid == 0;
        if tracer.euid != 0 && (target_is_root || tracer.euid != target.euid) {
            Err(LsmError::Denied)
        } else {
            Ok(())
        }
    }

    fn task_set_self_attr(
        &self,
        task: &ProcessCtx,
        attr: u32,
        _lsm_id: u64,
        _value: &[u8],
    ) -> LsmResult {
        if attr == LSM_ATTR_PREV {
            return Err(LsmError::Denied);
        }
        // Fail closed for non-root self-label mutations on CURRENT/EXEC:
        // preventing arbitrary label spoofing (e.g. `"unconfined "`, `"root"`).
        if matches!(attr, LSM_ATTR_CURRENT | LSM_ATTR_EXEC) && task.euid != 0 {
            return Err(LsmError::Denied);
        }
        Ok(())
    }

    // kpatch_load / kpatch_enable / kpatch_disable / kpatch_unload:
    // deliberately NOT overridden — the trait defaults deny them,
    // and the Secure profile keeps that denial even for root.
}

/// boot self-test: representative denials against the policy
/// OBJECT directly (not through the `hook_*` wrappers), so it is
/// profile-independent, emits no audit records, and touches no global slot.
pub fn run_secure_baseline_self_test() {
    let user_a = ProcessCtx::new(100, 100, 1000, 1000, 1000, 1000);
    let user_b = ProcessCtx::new(101, 101, 1001, 1001, 1001, 1001);
    let root = ProcessCtx::new(1, 1, 0, 0, 0, 0);

    // 1. User W^X: W+X denied on both hooks; RW and RX allowed.
    assert!(
        SECURE_BASELINE
            .memory_mmap(&user_a, 0, 4096, PROT_WRITE | PROT_EXEC, 0)
            .is_err(),
        "secure-baseline: W+X mmap must be denied"
    );
    assert!(
        SECURE_BASELINE
            .memory_mprotect(&user_a, 0, 4096, PROT_WRITE | PROT_EXEC)
            .is_err(),
        "secure-baseline: W+X mprotect must be denied"
    );
    assert!(
        SECURE_BASELINE
            .memory_mmap(&user_a, 0, 4096, 0x1 | PROT_WRITE, 0)
            .is_ok(),
        "secure-baseline: RW mmap must be allowed"
    );
    assert!(
        SECURE_BASELINE
            .memory_mprotect(&user_a, 0, 4096, 0x1 | PROT_EXEC)
            .is_ok(),
        "secure-baseline: RX mprotect must be allowed (loader transition)"
    );

    // 2. Root-minting: nonroot -> 0 denied; root credential drop allowed.
    assert!(
        SECURE_BASELINE.task_setuid(&user_a, 0, 1000).is_err(),
        "secure-baseline: nonroot setuid to 0 must be denied"
    );
    assert!(
        SECURE_BASELINE
            .task_setresuid(&user_a, 1000, 0, 1000)
            .is_err(),
        "secure-baseline: nonroot setresuid minting euid 0 must be denied"
    );
    assert!(
        SECURE_BASELINE
            .task_setresgid(&user_a, 1000, 0, 1000)
            .is_err(),
        "secure-baseline: nonroot setresgid minting egid 0 must be denied"
    );
    assert!(
        SECURE_BASELINE.task_setresgid(&root, 1000, 0, 1000).is_ok(),
        "secure-baseline: root setresgid must be allowed"
    );
    assert!(
        SECURE_BASELINE.task_capset(&user_a, 1, 1, 0).is_err(),
        "secure-baseline: nonroot capset setting non-zero caps must be denied"
    );
    assert!(
        SECURE_BASELINE.task_capset(&user_a, 0, 0, 0).is_ok(),
        "secure-baseline: nonroot capset dropping all caps must be allowed"
    );
    assert!(
        SECURE_BASELINE.task_capset(&root, 1, 1, 0).is_ok(),
        "secure-baseline: root capset must be allowed"
    );
    assert!(
        SECURE_BASELINE.task_setuid(&root, 1000, 1000).is_ok(),
        "secure-baseline: root credential drop must be allowed"
    );
    assert!(
        SECURE_BASELINE.task_setuid(&root, 0, 0).is_ok(),
        "secure-baseline: root retaining root must be allowed"
    );

    // 3. Ptrace confinement.
    assert!(
        SECURE_BASELINE.ptrace(&user_a, &user_b, 0).is_err(),
        "secure-baseline: cross-uid nonroot ptrace must be denied"
    );
    assert!(
        SECURE_BASELINE.ptrace(&user_a, &root, 0).is_err(),
        "secure-baseline: nonroot tracing root must be denied"
    );
    assert!(
        SECURE_BASELINE.ptrace(&user_a, &user_a, 0).is_ok(),
        "secure-baseline: same-euid ptrace must be allowed"
    );
    assert!(
        SECURE_BASELINE.ptrace(&root, &user_a, 0).is_ok(),
        "secure-baseline: root tracer must be allowed"
    );

    // 4. Livepatch stays denied even for root (inherited R104-6 defaults).
    assert!(
        SECURE_BASELINE.kpatch_load(&root, 4096).is_err(),
        "secure-baseline: kpatch_load must stay denied even for root"
    );
    assert!(
        SECURE_BASELINE.kpatch_enable(&root, 1).is_err(),
        "secure-baseline: kpatch_enable must stay denied even for root"
    );
}

/// The guest oracle's policy, compiled only into `syscall_test`
/// kernels.
///
/// Denies its six oracle hooks for the pid marked with
/// [`crate::syscall_test::ARM_DENY`] and otherwise answers exactly as
/// `PermissivePolicy` (including `kpatch_*`, whose trait defaults deny).
#[cfg(feature = "syscall_test")]
pub struct SyscallTestPolicy;

/// The installed instance of [`SyscallTestPolicy`].
#[cfg(feature = "syscall_test")]
pub static SYSCALL_TEST_POLICY: SyscallTestPolicy = SyscallTestPolicy;

#[cfg(feature = "syscall_test")]
impl SyscallTestPolicy {
    fn check(subject: &ProcessCtx) -> LsmResult {
        if crate::syscall_test::denied(subject.pid) {
            Err(LsmError::Denied)
        } else {
            Ok(())
        }
    }
}

#[cfg(feature = "syscall_test")]
impl LsmPolicy for SyscallTestPolicy {
    fn name(&self) -> &'static str {
        "syscall-test"
    }

    fn priority(&self) -> u32 {
        PermissivePolicy.priority()
    }

    fn has_syscall_hooks(&self) -> bool {
        false
    }

    fn has_path_hash_hooks(&self) -> bool {
        false
    }

    fn task_exec(&self, task: &ProcessCtx, path_hash: u64) -> LsmResult {
        Self::check(task)?;
        PermissivePolicy.task_exec(task, path_hash)
    }

    fn signal_send(&self, task: &ProcessCtx, ctx: &SignalCtx) -> LsmResult {
        Self::check(task)?;
        PermissivePolicy.signal_send(task, ctx)
    }

    fn ptrace(&self, tracer: &ProcessCtx, target: &ProcessCtx, op: u32) -> LsmResult {
        Self::check(tracer)?;
        PermissivePolicy.ptrace(tracer, target, op)
    }

    fn memory_mmap(
        &self,
        task: &ProcessCtx,
        addr: u64,
        len: u64,
        prot: u32,
        flags: u32,
    ) -> LsmResult {
        Self::check(task)?;
        PermissivePolicy.memory_mmap(task, addr, len, prot, flags)
    }

    fn memory_mprotect(&self, task: &ProcessCtx, addr: u64, len: u64, prot: u32) -> LsmResult {
        Self::check(task)?;
        PermissivePolicy.memory_mprotect(task, addr, len, prot)
    }

    fn file_permission(&self, task: &ProcessCtx, inode: u64, access_mask: u32) -> LsmResult {
        Self::check(task)?;
        PermissivePolicy.file_permission(task, inode, access_mask)
    }

    fn kpatch_load(&self, task: &ProcessCtx, patch_len: usize) -> LsmResult {
        PermissivePolicy.kpatch_load(task, patch_len)
    }

    fn kpatch_enable(&self, task: &ProcessCtx, patch_id: u64) -> LsmResult {
        PermissivePolicy.kpatch_enable(task, patch_id)
    }

    fn kpatch_disable(&self, task: &ProcessCtx, patch_id: u64) -> LsmResult {
        PermissivePolicy.kpatch_disable(task, patch_id)
    }

    fn kpatch_unload(&self, task: &ProcessCtx, patch_id: u64) -> LsmResult {
        PermissivePolicy.kpatch_unload(task, patch_id)
    }
}
