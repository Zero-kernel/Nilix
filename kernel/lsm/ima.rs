//! Multi-LSM Stacking Composer and IMA/EVM File Integrity Measurement & Appraisal.
//!
//! # Components
//! - [`StackedLsmPolicy`]: Priority-ordered, fail-closed composition of up to
//!   [`MAX_STACKED_LSMS`] independent [`LsmPolicy`] modules. Every stacked module
//!   must return `Ok(())` for an operation to proceed; the first denial stops the
//!   chain and surfaces `Err(LsmError::Denied)`.
//! - **IMA (Integrity Measurement Architecture)**: Computes SHA-256 digests of
//!   measured file payloads, maintains a bounded measurement log, and extends a
//!   TPM-style PCR-10 running SHA-256 aggregate (`SHA256(pcr_prev || digest)`).
//! - **EVM (Extended Verification Module)**: Computes and verifies RFC 2104
//!   HMAC-SHA256 authentication tags over security-critical inode metadata
//!   `(inode, uid, gid, mode, content_digest)` to detect offline tampering.

extern crate alloc;

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use spin::Mutex;

use audit::crypto::{hmac_sha256_digest, sha256_digest, StreamingSha256};
use cap::{CapId, CapRights};

use crate::policy::{LsmError, LsmPolicy, LsmResult};
use crate::{FileCtx, IpcCtx, NetControlCtx, NetCtx, OpenFlags, ProcessCtx, SignalCtx, SyscallCtx};

// ============================================================================
// Multi-LSM Stacking
// ============================================================================

/// Maximum number of LSM policies composed inside a single [`StackedLsmPolicy`].
pub const MAX_STACKED_LSMS: usize = 8;

/// Priority-ordered, fail-closed multi-LSM policy stack.
///
/// Policies are stored in ascending [`LsmPolicy::priority`] order (lower priority
/// value runs first). Every hook evaluates all stacked policies in order and
/// returns the first error encountered.
pub struct StackedLsmPolicy {
    count: usize,
    policies: [Option<&'static dyn LsmPolicy>; MAX_STACKED_LSMS],
}

impl StackedLsmPolicy {
    /// Construct an empty stack.
    pub const fn new() -> Self {
        Self {
            count: 0,
            policies: [None; MAX_STACKED_LSMS],
        }
    }

    /// Construct a stack from a slice of static policies, sorted by priority.
    pub fn from_policies(list: &[&'static dyn LsmPolicy]) -> Result<Self, LsmError> {
        let mut stack = Self::new();
        for &p in list {
            stack.push(p)?;
        }
        Ok(stack)
    }

    /// Insert a policy into the stack in ascending priority order.
    pub fn push(&mut self, policy: &'static dyn LsmPolicy) -> LsmResult {
        if self.count >= MAX_STACKED_LSMS {
            return Err(LsmError::Internal);
        }
        let prio = policy.priority();
        let mut insert_at = self.count;
        for i in 0..self.count {
            if let Some(existing) = self.policies[i] {
                if prio < existing.priority() {
                    insert_at = i;
                    break;
                }
            }
        }
        for i in (insert_at..self.count).rev() {
            self.policies[i + 1] = self.policies[i];
        }
        self.policies[insert_at] = Some(policy);
        self.count += 1;
        Ok(())
    }

    /// Number of policies currently stacked.
    #[inline]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` if no policies are stacked.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Return the names of all stacked policies in evaluation order.
    pub fn active_names(&self) -> Vec<&'static str> {
        let mut out = Vec::with_capacity(self.count);
        for i in 0..self.count {
            if let Some(p) = self.policies[i] {
                out.push(p.name());
            }
        }
        out
    }

    #[inline]
    fn eval_all(&self, mut f: impl FnMut(&'static dyn LsmPolicy) -> LsmResult) -> LsmResult {
        if self.count == 0 {
            return Err(LsmError::Denied);
        }
        for i in 0..self.count {
            if let Some(p) = self.policies[i] {
                f(p)?;
            }
        }
        Ok(())
    }
}

impl Default for StackedLsmPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl LsmPolicy for StackedLsmPolicy {
    fn name(&self) -> &'static str {
        "stacked-lsm"
    }

    fn priority(&self) -> u32 {
        for i in 0..self.count {
            if let Some(p) = self.policies[i] {
                return p.priority();
            }
        }
        100
    }

    fn has_syscall_hooks(&self) -> bool {
        for i in 0..self.count {
            if let Some(p) = self.policies[i] {
                if p.has_syscall_hooks() {
                    return true;
                }
            }
        }
        false
    }

    fn has_path_hash_hooks(&self) -> bool {
        // An empty stack fails closed in `eval_all()` (`Err(LsmError::Denied)`),
        // so it must keep `file_lookup` active rather than skipping hooks.
        if self.count == 0 {
            return true;
        }
        for i in 0..self.count {
            if let Some(p) = self.policies[i] {
                if p.has_path_hash_hooks() {
                    return true;
                }
            }
        }
        false
    }

    fn syscall_enter(&self, ctx: &SyscallCtx) -> LsmResult {
        self.eval_all(|p| p.syscall_enter(ctx))
    }

    fn syscall_exit(&self, ctx: &SyscallCtx, ret: isize) -> LsmResult {
        self.eval_all(|p| p.syscall_exit(ctx, ret))
    }

    fn task_fork(&self, parent: &ProcessCtx, child: &ProcessCtx) -> LsmResult {
        self.eval_all(|p| p.task_fork(parent, child))
    }

    fn task_exec(&self, task: &ProcessCtx, path_hash: u64) -> LsmResult {
        self.eval_all(|p| p.task_exec(task, path_hash))
    }

    fn task_exit(&self, task: &ProcessCtx, code: i32) -> LsmResult {
        self.eval_all(|p| p.task_exit(task, code))
    }

    fn task_setuid(&self, task: &ProcessCtx, new_uid: u32, new_gid: u32) -> LsmResult {
        self.eval_all(|p| p.task_setuid(task, new_uid, new_gid))
    }

    fn task_setresuid(&self, task: &ProcessCtx, ruid: u32, euid: u32, suid: u32) -> LsmResult {
        self.eval_all(|p| p.task_setresuid(task, ruid, euid, suid))
    }

    fn task_setresgid(&self, task: &ProcessCtx, rgid: u32, egid: u32, sgid: u32) -> LsmResult {
        self.eval_all(|p| p.task_setresgid(task, rgid, egid, sgid))
    }

    fn task_setgroups(&self, task: &ProcessCtx, groups: &[u32]) -> LsmResult {
        self.eval_all(|p| p.task_setgroups(task, groups))
    }

    fn task_prctl(&self, task: &ProcessCtx, option: i32, arg2: u64) -> LsmResult {
        self.eval_all(|p| p.task_prctl(task, option, arg2))
    }

    fn task_unshare(&self, task: &ProcessCtx, flags: u64) -> LsmResult {
        self.eval_all(|p| p.task_unshare(task, flags))
    }

    fn task_setns(&self, task: &ProcessCtx, nstype: u64, target_ns_id: u64) -> LsmResult {
        self.eval_all(|p| p.task_setns(task, nstype, target_ns_id))
    }

    fn task_cap_modify(&self, task: &ProcessCtx, cap_id: CapId, op: u32) -> LsmResult {
        self.eval_all(|p| p.task_cap_modify(task, cap_id, op))
    }

    fn task_capset(
        &self,
        task: &ProcessCtx,
        effective: u64,
        permitted: u64,
        inheritable: u64,
    ) -> LsmResult {
        self.eval_all(|p| p.task_capset(task, effective, permitted, inheritable))
    }

    fn task_set_self_attr(
        &self,
        task: &ProcessCtx,
        attr: u32,
        lsm_id: u64,
        value: &[u8],
    ) -> LsmResult {
        self.eval_all(|p| p.task_set_self_attr(task, attr, lsm_id, value))
    }

    fn file_lookup(&self, task: &ProcessCtx, parent_inode: u64, name_hash: u64) -> LsmResult {
        self.eval_all(|p| p.file_lookup(task, parent_inode, name_hash))
    }

    fn file_open(
        &self,
        task: &ProcessCtx,
        inode: u64,
        flags: OpenFlags,
        ctx: &FileCtx,
    ) -> LsmResult {
        self.eval_all(|p| p.file_open(task, inode, flags, ctx))
    }

    fn file_create(
        &self,
        task: &ProcessCtx,
        parent_inode: u64,
        name_hash: u64,
        mode: u32,
    ) -> LsmResult {
        self.eval_all(|p| p.file_create(task, parent_inode, name_hash, mode))
    }

    fn file_mmap(&self, task: &ProcessCtx, inode: u64, prot: u32, flags: u32) -> LsmResult {
        self.eval_all(|p| p.file_mmap(task, inode, prot, flags))
    }

    fn memory_mmap(
        &self,
        task: &ProcessCtx,
        addr: u64,
        len: u64,
        prot: u32,
        flags: u32,
    ) -> LsmResult {
        self.eval_all(|p| p.memory_mmap(task, addr, len, prot, flags))
    }

    fn memory_mprotect(&self, task: &ProcessCtx, addr: u64, len: u64, prot: u32) -> LsmResult {
        self.eval_all(|p| p.memory_mprotect(task, addr, len, prot))
    }

    fn memory_brk(&self, task: &ProcessCtx, new_brk: u64) -> LsmResult {
        self.eval_all(|p| p.memory_brk(task, new_brk))
    }

    fn memory_munmap(&self, task: &ProcessCtx, addr: u64, len: u64) -> LsmResult {
        self.eval_all(|p| p.memory_munmap(task, addr, len))
    }

    fn file_chmod(&self, task: &ProcessCtx, inode: u64, mode: u32) -> LsmResult {
        self.eval_all(|p| p.file_chmod(task, inode, mode))
    }

    fn file_chown(&self, task: &ProcessCtx, inode: u64, uid: u32, gid: u32) -> LsmResult {
        self.eval_all(|p| p.file_chown(task, inode, uid, gid))
    }

    fn file_unlink(&self, task: &ProcessCtx, parent_inode: u64, name_hash: u64) -> LsmResult {
        self.eval_all(|p| p.file_unlink(task, parent_inode, name_hash))
    }

    fn file_rename(
        &self,
        task: &ProcessCtx,
        old_parent: u64,
        old_name_hash: u64,
        new_parent: u64,
        new_name_hash: u64,
    ) -> LsmResult {
        self.eval_all(|p| p.file_rename(task, old_parent, old_name_hash, new_parent, new_name_hash))
    }

    fn file_link(
        &self,
        task: &ProcessCtx,
        inode: u64,
        new_parent: u64,
        name_hash: u64,
    ) -> LsmResult {
        self.eval_all(|p| p.file_link(task, inode, new_parent, name_hash))
    }

    fn file_symlink(
        &self,
        task: &ProcessCtx,
        parent_inode: u64,
        name_hash: u64,
        target_hash: u64,
    ) -> LsmResult {
        self.eval_all(|p| p.file_symlink(task, parent_inode, name_hash, target_hash))
    }

    fn file_mkdir(
        &self,
        task: &ProcessCtx,
        parent_inode: u64,
        name_hash: u64,
        mode: u32,
    ) -> LsmResult {
        self.eval_all(|p| p.file_mkdir(task, parent_inode, name_hash, mode))
    }

    fn file_rmdir(&self, task: &ProcessCtx, parent_inode: u64, name_hash: u64) -> LsmResult {
        self.eval_all(|p| p.file_rmdir(task, parent_inode, name_hash))
    }

    fn file_truncate(&self, task: &ProcessCtx, inode: u64, size: u64) -> LsmResult {
        self.eval_all(|p| p.file_truncate(task, inode, size))
    }

    fn file_permission(&self, task: &ProcessCtx, inode: u64, access_mask: u32) -> LsmResult {
        self.eval_all(|p| p.file_permission(task, inode, access_mask))
    }

    fn file_mount(
        &self,
        task: &ProcessCtx,
        source_hash: u64,
        target_hash: u64,
        fstype_hash: u64,
        flags: u64,
    ) -> LsmResult {
        self.eval_all(|p| p.file_mount(task, source_hash, target_hash, fstype_hash, flags))
    }

    fn file_umount(&self, task: &ProcessCtx, target_hash: u64, flags: u64) -> LsmResult {
        self.eval_all(|p| p.file_umount(task, target_hash, flags))
    }

    fn ipc_send(&self, task: &ProcessCtx, ctx: &IpcCtx) -> LsmResult {
        self.eval_all(|p| p.ipc_send(task, ctx))
    }

    fn ipc_recv(&self, task: &ProcessCtx, ctx: &IpcCtx) -> LsmResult {
        self.eval_all(|p| p.ipc_recv(task, ctx))
    }

    fn ipc_pipe(&self, task: &ProcessCtx) -> LsmResult {
        self.eval_all(|p| p.ipc_pipe(task))
    }

    fn ipc_futex(&self, task: &ProcessCtx, addr: usize, op: u32) -> LsmResult {
        self.eval_all(|p| p.ipc_futex(task, addr, op))
    }

    fn ipc_shm(&self, task: &ProcessCtx, shm_id: u64, size: usize, rights: CapRights) -> LsmResult {
        self.eval_all(|p| p.ipc_shm(task, shm_id, size, rights))
    }

    fn signal_send(&self, task: &ProcessCtx, ctx: &SignalCtx) -> LsmResult {
        self.eval_all(|p| p.signal_send(task, ctx))
    }

    fn ptrace(&self, tracer: &ProcessCtx, target: &ProcessCtx, op: u32) -> LsmResult {
        self.eval_all(|p| p.ptrace(tracer, target, op))
    }

    fn net_socket(&self, task: &ProcessCtx, ctx: &NetCtx) -> LsmResult {
        self.eval_all(|p| p.net_socket(task, ctx))
    }

    fn net_bind(&self, task: &ProcessCtx, ctx: &NetCtx) -> LsmResult {
        self.eval_all(|p| p.net_bind(task, ctx))
    }

    fn net_connect(&self, task: &ProcessCtx, ctx: &NetCtx) -> LsmResult {
        self.eval_all(|p| p.net_connect(task, ctx))
    }

    fn net_listen(&self, task: &ProcessCtx, ctx: &NetCtx, backlog: u32) -> LsmResult {
        self.eval_all(|p| p.net_listen(task, ctx, backlog))
    }

    fn net_accept(&self, task: &ProcessCtx, ctx: &NetCtx) -> LsmResult {
        self.eval_all(|p| p.net_accept(task, ctx))
    }

    fn net_setsockopt(
        &self,
        task: &ProcessCtx,
        ctx: &NetCtx,
        level: i32,
        optname: i32,
    ) -> LsmResult {
        self.eval_all(|p| p.net_setsockopt(task, ctx, level, optname))
    }

    fn net_send(&self, task: &ProcessCtx, ctx: &NetCtx, bytes: usize) -> LsmResult {
        self.eval_all(|p| p.net_send(task, ctx, bytes))
    }

    fn net_recv(&self, task: &ProcessCtx, ctx: &NetCtx, bytes: usize) -> LsmResult {
        self.eval_all(|p| p.net_recv(task, ctx, bytes))
    }

    fn net_shutdown(&self, task: &ProcessCtx, ctx: &NetCtx, how: i32) -> LsmResult {
        self.eval_all(|p| p.net_shutdown(task, ctx, how))
    }

    fn net_control(&self, ctx: &NetControlCtx) -> LsmResult {
        self.eval_all(|p| p.net_control(ctx))
    }

    fn net_device_move(
        &self,
        task: &ProcessCtx,
        device_idx: u32,
        from_ns_id: u64,
        to_ns_id: u64,
    ) -> LsmResult {
        self.eval_all(|p| p.net_device_move(task, device_idx, from_ns_id, to_ns_id))
    }

    fn sched_cpuset(&self, task: &ProcessCtx, op: u32, cpuset_id: u64, cpus: u64) -> LsmResult {
        self.eval_all(|p| p.sched_cpuset(task, op, cpuset_id, cpus))
    }

    fn kpatch_load(&self, task: &ProcessCtx, patch_len: usize) -> LsmResult {
        if self.count == 0 {
            return Err(LsmError::Denied);
        }
        self.eval_all(|p| p.kpatch_load(task, patch_len))
    }

    fn kpatch_enable(&self, task: &ProcessCtx, patch_id: u64) -> LsmResult {
        if self.count == 0 {
            return Err(LsmError::Denied);
        }
        self.eval_all(|p| p.kpatch_enable(task, patch_id))
    }

    fn kpatch_disable(&self, task: &ProcessCtx, patch_id: u64) -> LsmResult {
        if self.count == 0 {
            return Err(LsmError::Denied);
        }
        self.eval_all(|p| p.kpatch_disable(task, patch_id))
    }

    fn kpatch_unload(&self, task: &ProcessCtx, patch_id: u64) -> LsmResult {
        if self.count == 0 {
            return Err(LsmError::Denied);
        }
        self.eval_all(|p| p.kpatch_unload(task, patch_id))
    }
}

// ============================================================================
// IMA / EVM File Integrity Measurement & Appraisal
// ============================================================================

/// Maximum retained entries in the IMA measurement log.
pub const IMA_LOG_CAPACITY: usize = 4096;
/// Maximum reference hash rules registered in the IMA appraisal table.
pub const IMA_REF_CAPACITY: usize = 4096;

/// IMA/EVM enforcement mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ImaMode {
    /// Disabled: measurement and appraisal are skipped.
    Disabled = 0,
    /// Audit/measure only: record measurements and mismatches without denying.
    Audit = 1,
    /// Enforcing: fail-closed (`LsmError::Denied`) on reference/EVM mismatch.
    Enforce = 2,
}

impl ImaMode {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Audit,
            2 => Self::Enforce,
            _ => Self::Disabled,
        }
    }
}

/// Security-relevant inode metadata authenticated by EVM HMAC-SHA256.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvmMetadata {
    pub inode: u64,
    pub uid: u32,
    pub gid: u32,
    pub mode: u32,
}

/// A single entry in the IMA runtime measurement log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImaMeasurement {
    pub seq: u64,
    pub path_hash: u64,
    pub digest: [u8; 32],
    pub pcr_after: [u8; 32],
    pub appraised_ok: bool,
}

#[derive(Clone, Copy)]
struct ImaReference {
    path_hash: u64,
    expected_digest: [u8; 32],
    /// Whether the most recent measurement/appraisal for this reference passed.
    /// Persisted directly on the reference entry so log ring wrap-around after
    /// `IMA_LOG_CAPACITY` unrelated measurements never evicts appraisal state.
    last_appraised_ok: bool,
}

/// Zero-discriminant slot wrapper so `IMA_STATE` resides in ELF `.bss`
/// (0 bytes on disk) even at `IMA_LOG_CAPACITY = 4096`.
#[derive(Clone, Copy)]
#[repr(u8)]
enum ImaLogSlot {
    Empty = 0,
    Occupied(ImaMeasurement) = 1,
}

/// Zero-discriminant slot wrapper so `IMA_STATE.refs` resides in ELF `.bss`
/// (0 bytes on disk) even at `IMA_REF_CAPACITY = 4096`.
#[derive(Clone, Copy)]
#[repr(u8)]
enum ImaRefSlot {
    Empty = 0,
    Occupied(ImaReference) = 1,
}

impl ImaRefSlot {
    #[inline]
    fn as_ref(&self) -> Option<&ImaReference> {
        match self {
            Self::Empty => None,
            Self::Occupied(r) => Some(r),
        }
    }

    #[inline]
    fn as_mut(&mut self) -> Option<&mut ImaReference> {
        match self {
            Self::Empty => None,
            Self::Occupied(r) => Some(r),
        }
    }
}

struct ImaState {
    pcr10: [u8; 32],
    evm_key: [u8; 32],
    evm_key_set: bool,
    /// Fixed-capacity O(1) ring buffer of recent measurements (zero heap alloc
    /// and zero O(N) `Vec::remove(0)` shift under spinlock).
    log: [ImaLogSlot; IMA_LOG_CAPACITY],
    log_head: usize,
    log_len: usize,
    /// Fixed-capacity reference digest table (zero heap alloc under IRQ-disabled spinlock).
    refs: [ImaRefSlot; IMA_REF_CAPACITY],
    ref_len: usize,
    violations: u64,
}

impl ImaState {
    const fn new() -> Self {
        Self {
            pcr10: [0u8; 32],
            evm_key: [0u8; 32],
            evm_key_set: false,
            log: [ImaLogSlot::Empty; IMA_LOG_CAPACITY],
            log_head: 0,
            log_len: 0,
            refs: [ImaRefSlot::Empty; IMA_REF_CAPACITY],
            ref_len: 0,
            violations: 0,
        }
    }

    #[inline]
    fn push_log(&mut self, entry: ImaMeasurement) {
        self.log[self.log_head] = ImaLogSlot::Occupied(entry);
        self.log_head = (self.log_head + 1) % IMA_LOG_CAPACITY;
        if self.log_len < IMA_LOG_CAPACITY {
            self.log_len += 1;
        }
    }

    fn copy_log_into(&self, out: &mut Vec<ImaMeasurement>) {
        let start = if self.log_len == IMA_LOG_CAPACITY {
            self.log_head
        } else {
            0
        };
        for i in 0..self.log_len {
            let idx = (start + i) % IMA_LOG_CAPACITY;
            if let ImaLogSlot::Occupied(entry) = self.log[idx] {
                if out.len() < out.capacity() {
                    out.push(entry);
                }
            }
        }
    }
}

static IMA_MODE: AtomicU8 = AtomicU8::new(ImaMode::Disabled as u8);
static IMA_SEQ: AtomicU64 = AtomicU64::new(0);
static IMA_STATE: Mutex<ImaState> = Mutex::new(ImaState::new());

/// Execute `f` with hardware interrupts masked on bare-metal x86-64 so
/// `IMA_STATE` spinlock acquisitions satisfy `LsmPolicy`'s IRQ-safety contract.
#[inline]
fn with_ima_irqs_disabled<R>(f: impl FnOnce() -> R) -> R {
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

/// Compute RFC 2104 HMAC-SHA256 over `msg` using `key` without heap allocation.
///
/// Delegates to `audit::crypto::hmac_sha256_digest` (stack-only streaming
/// SHA-256 with volatile key/pad zeroization and crypto-stack scrubbing).
pub fn hmac_sha256(key: &[u8; 32], msg: &[u8]) -> [u8; 32] {
    hmac_sha256_digest(key, msg)
}

/// Compute an EVM HMAC-SHA256 tag covering inode metadata and file content digest.
pub fn compute_evm_tag(key: &[u8; 32], meta: EvmMetadata, content_digest: &[u8; 32]) -> [u8; 32] {
    let mut payload = [0u8; 8 + 4 + 4 + 4 + 32];
    payload[0..8].copy_from_slice(&meta.inode.to_le_bytes());
    payload[8..12].copy_from_slice(&meta.uid.to_le_bytes());
    payload[12..16].copy_from_slice(&meta.gid.to_le_bytes());
    payload[16..20].copy_from_slice(&meta.mode.to_le_bytes());
    payload[20..52].copy_from_slice(content_digest);
    hmac_sha256(key, &payload)
}

/// Constant-time 32-byte digest comparison hardened against compiler branch
/// short-circuiting via `core::hint::black_box`.
#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= core::hint::black_box(a[i] ^ b[i]);
    }
    core::hint::black_box(diff) == 0
}

/// Publish a policy upgrade atomically. A concurrent upgrade must never be
/// overwritten by a writer that observed an older, less restrictive mode.
#[must_use]
pub fn try_raise_ima_mode(mode: ImaMode) -> bool {
    IMA_MODE.fetch_max(mode as u8, Ordering::AcqRel) <= mode as u8
}

/// Hosted tests in this crate and its dependents restore their prior mode.
#[cfg(any(test, not(target_os = "none")))]
pub fn set_ima_mode(mode: ImaMode) {
    IMA_MODE.store(mode as u8, Ordering::Release);
}

/// Read global IMA/EVM mode.
#[inline]
pub fn ima_mode() -> ImaMode {
    ImaMode::from_u8(IMA_MODE.load(Ordering::Acquire))
}

/// Install the kernel's EVM HMAC verification key.
pub fn set_evm_key(key: [u8; 32]) {
    with_ima_irqs_disabled(|| {
        let mut state = IMA_STATE.lock();
        state.evm_key = key;
        state.evm_key_set = true;
    });
}

/// Compute a deterministic, cryptographically domain-separated 64-bit identity
/// key (`SHA256("nilix-ima-path-v1:" || path)[..8]`) for a canonical VFS path
/// so IMA reference digests stay bound to file identity without FNV-1a collision
/// forgery.
pub fn hash_ima_path(path: &str) -> u64 {
    let mut hasher = StreamingSha256::new();
    hasher.update(b"nilix-ima-path-v1:");
    hasher.update(path.as_bytes());
    let digest = hasher.finalize();
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

/// Return the number of registered IMA reference digests.
pub fn ima_reference_count() -> usize {
    with_ima_irqs_disabled(|| IMA_STATE.lock().ref_len)
}

/// Register or update a reference SHA-256 hash for `path_hash`.
pub fn register_reference_hash(path_hash: u64, expected_digest: [u8; 32]) -> LsmResult {
    with_ima_irqs_disabled(|| {
        let mut state = IMA_STATE.lock();
        let ref_len = state.ref_len;
        for slot in state.refs[..ref_len]
            .iter_mut()
            .filter_map(ImaRefSlot::as_mut)
        {
            if slot.path_hash == path_hash {
                slot.expected_digest = expected_digest;
                slot.last_appraised_ok = false;
                return Ok(());
            }
        }
        if ref_len >= IMA_REF_CAPACITY {
            return Err(LsmError::Internal);
        }
        state.refs[ref_len] = ImaRefSlot::Occupied(ImaReference {
            path_hash,
            expected_digest,
            last_appraised_ok: false,
        });
        state.ref_len = ref_len + 1;
        Ok(())
    })
}

/// Measure `data` with SHA-256, extend PCR-10, and appraise against any registered
/// reference digest and optional EVM metadata HMAC tag.
pub fn ima_measure_and_appraise(
    path_hash: u64,
    data: &[u8],
    evm_check: Option<(EvmMetadata, [u8; 32])>,
) -> Result<[u8; 32], LsmError> {
    let digest = sha256_digest(data);
    ima_measure_and_appraise_digest(path_hash, digest, evm_check)
}

/// Extend PCR-10 and appraise a precomputed full-file SHA-256 `digest` against any
/// registered reference digest and optional EVM metadata HMAC tag.
pub fn ima_measure_and_appraise_digest(
    path_hash: u64,
    digest: [u8; 32],
    evm_check: Option<(EvmMetadata, [u8; 32])>,
) -> Result<[u8; 32], LsmError> {
    let mode = ima_mode();
    if mode == ImaMode::Disabled {
        return Ok(digest);
    }

    // Enforce FIPS algorithm policy fail-closed in Enforce mode: when FIPS
    // self-tests failed, SHA-256 / HMAC-SHA256 appraisal cannot be trusted.
    let fips_crypto_ok = audit::crypto::is_sha256_permitted()
        && (evm_check.is_none() || audit::crypto::is_hmac_sha256_permitted());
    if mode == ImaMode::Enforce && !fips_crypto_ok {
        with_ima_irqs_disabled(|| {
            let mut state = IMA_STATE.lock();
            let ref_len = state.ref_len;
            if let Some(reference) = state.refs[..ref_len]
                .iter_mut()
                .filter_map(ImaRefSlot::as_mut)
                .find(|r| r.path_hash == path_hash)
            {
                reference.last_appraised_ok = false;
            }
            state.violations = state.violations.saturating_add(1);
        });
        return Err(LsmError::Denied);
    }

    // Compute any EVM HMAC verification outside the `IMA_STATE` spinlock so
    // crypto work does not inflate the IRQ-off critical section, then wipe the
    // temporary stack key copy immediately.
    let evm_ok = if let Some((meta, supplied_tag)) = evm_check {
        let key_opt = with_ima_irqs_disabled(|| {
            let state = IMA_STATE.lock();
            if state.evm_key_set {
                Some(state.evm_key)
            } else {
                None
            }
        });
        match key_opt {
            Some(mut key_copy) => {
                let expected_tag = compute_evm_tag(&key_copy, meta, &digest);
                for b in key_copy.iter_mut() {
                    unsafe { core::ptr::write_volatile(b, 0) };
                }
                core::sync::atomic::compiler_fence(Ordering::SeqCst);
                ct_eq_32(&expected_tag, &supplied_tag)
            }
            None => false,
        }
    } else {
        true
    };

    let ok = with_ima_irqs_disabled(|| {
        let mut state = IMA_STATE.lock();
        // Extend PCR-10: SHA256(pcr_prev || digest).
        let mut extend_input = [0u8; 64];
        extend_input[..32].copy_from_slice(&state.pcr10);
        extend_input[32..].copy_from_slice(&digest);
        let new_pcr = sha256_digest(&extend_input);
        state.pcr10 = new_pcr;

        let mut ok = evm_ok;
        let ref_len = state.ref_len;
        match state.refs[..ref_len]
            .iter_mut()
            .filter_map(ImaRefSlot::as_mut)
            .find(|r| r.path_hash == path_hash)
        {
            Some(reference) => {
                if !ct_eq_32(&reference.expected_digest, &digest) {
                    ok = false;
                }
                reference.last_appraised_ok = ok;
            }
            None if mode == ImaMode::Enforce => {
                // Enforce mode fails closed when no reference digest is provisioned for
                // this stable VFS identity (prevents empty-table or unknown-path bypass).
                ok = false;
            }
            None => {}
        }

        if !ok {
            state.violations = state.violations.saturating_add(1);
        }

        let seq = IMA_SEQ.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        state.push_log(ImaMeasurement {
            seq,
            path_hash,
            digest,
            pcr_after: new_pcr,
            appraised_ok: ok,
        });
        ok
    });

    if !ok && mode == ImaMode::Enforce {
        return Err(LsmError::Denied);
    }
    Ok(digest)
}

/// Snapshot the current PCR-10 running aggregate, measurement count, and violation count.
pub fn ima_status() -> ([u8; 32], usize, u64) {
    with_ima_irqs_disabled(|| {
        let state = IMA_STATE.lock();
        (state.pcr10, state.log_len, state.violations)
    })
}

/// Snapshot recent IMA measurement log entries in chronological order.
///
/// Pre-reserves the output buffer fallibly OUTSIDE the IRQ-disabled `IMA_STATE`
/// spinlock so OOM never panics under lock.
pub fn ima_measurement_log() -> Vec<ImaMeasurement> {
    let expected = with_ima_irqs_disabled(|| IMA_STATE.lock().log_len);
    let mut out = Vec::new();
    if expected == 0 {
        return out;
    }
    if out.try_reserve_exact(expected).is_err() {
        return out;
    }
    with_ima_irqs_disabled(|| {
        IMA_STATE.lock().copy_log_into(&mut out);
    });
    out
}

/// Reset IMA state (for tests).
#[cfg(test)]
fn reset_ima_for_test() {
    IMA_MODE.store(ImaMode::Disabled as u8, Ordering::Release);
    IMA_SEQ.store(0, Ordering::Release);
    with_ima_irqs_disabled(|| {
        let mut state = IMA_STATE.lock();
        state.pcr10 = [0u8; 32];
        state.evm_key = [0u8; 32];
        state.evm_key_set = false;
        state.log.fill(ImaLogSlot::Empty);
        state.log_head = 0;
        state.log_len = 0;
        state.refs.fill(ImaRefSlot::Empty);
        state.ref_len = 0;
        state.violations = 0;
    });
}

/// Built-in stackable IMA policy: enforces registered file-integrity policies on exec.
pub struct ImaPolicy;

impl LsmPolicy for ImaPolicy {
    fn name(&self) -> &'static str {
        "ima"
    }

    fn priority(&self) -> u32 {
        60
    }

    fn has_syscall_hooks(&self) -> bool {
        false
    }

    fn has_path_hash_hooks(&self) -> bool {
        false
    }

    fn task_exec(&self, _task: &ProcessCtx, path_hash: u64) -> LsmResult {
        if ima_mode() != ImaMode::Enforce {
            return Ok(());
        }
        if !audit::crypto::is_sha256_permitted() {
            return Err(LsmError::Denied);
        }
        with_ima_irqs_disabled(|| {
            let state = IMA_STATE.lock();
            // Fail closed in Enforce mode: unregistered paths and paths whose
            // latest appraisal did not succeed are both denied.
            match state.refs[..state.ref_len]
                .iter()
                .filter_map(ImaRefSlot::as_ref)
                .find(|r| r.path_hash == path_hash)
            {
                Some(r) if r.last_appraised_ok => Ok(()),
                _ => Err(LsmError::Denied),
            }
        })
    }

    // kpatch_load / kpatch_enable / kpatch_disable / kpatch_unload:
    // deliberately NOT overridden so ImaPolicy inherits LsmPolicy's fail-closed
    // default-deny contract when installed standalone.
}

/// Global static instance of the IMA policy for stacking.
pub static IMA_POLICY: ImaPolicy = ImaPolicy;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::{DenyAllPolicy, PermissivePolicy};
    use spin::Mutex;

    static IMA_TEST_LOCK: Mutex<()> = Mutex::new(());
    static PERMISSIVE_INST: PermissivePolicy = PermissivePolicy;
    static DENY_INST: DenyAllPolicy = DenyAllPolicy;

    #[test]
    fn stacked_lsm_orders_by_priority_and_fails_closed() {
        let stack = StackedLsmPolicy::from_policies(&[&PERMISSIVE_INST, &IMA_POLICY]).unwrap();
        assert_eq!(stack.len(), 2);
        // ImaPolicy (prio 60) precedes PermissivePolicy (prio u32::MAX).
        assert_eq!(stack.active_names(), alloc::vec!["ima", "permissive"]);
        assert!(!stack.has_syscall_hooks());

        let proc_ctx = ProcessCtx::new(10, 10, 1000, 1000, 1000, 1000);
        assert!(stack.file_permission(&proc_ctx, 1, 0).is_ok());

        // Adding DenyAllPolicy (prio 0) puts it first and denies every hook.
        let mut strict = stack;
        strict.push(&DENY_INST).unwrap();
        assert_eq!(
            strict.active_names(),
            alloc::vec!["deny-all", "ima", "permissive"]
        );
        assert_eq!(
            strict.file_permission(&proc_ctx, 1, 0),
            Err(LsmError::Denied)
        );
    }

    #[test]
    fn ima_measurement_pcr_extend_and_evm_appraisal() {
        let _guard = IMA_TEST_LOCK.lock();
        reset_ima_for_test();

        let key = [0x42u8; 32];
        set_evm_key(key);
        set_ima_mode(ImaMode::Enforce);

        let payload = b"#!/bin/sh\necho nilix-ima\n";
        let expected = sha256_digest(payload);
        let path_hash = 0x1234_5678_9abc_def0;
        register_reference_hash(path_hash, expected).unwrap();

        let meta = EvmMetadata {
            inode: 77,
            uid: 0,
            gid: 0,
            mode: 0o100755,
        };
        let valid_tag = compute_evm_tag(&key, meta, &expected);

        let got = ima_measure_and_appraise(path_hash, payload, Some((meta, valid_tag)))
            .expect("valid content + EVM tag must pass");
        assert_eq!(got, expected);

        let (pcr1, count, violations) = ima_status();
        assert_ne!(pcr1, [0u8; 32]);
        assert_eq!(count, 1);
        assert_eq!(violations, 0);

        // Exec check succeeds after verified measurement.
        let task = ProcessCtx::new(20, 20, 0, 0, 0, 0);
        assert!(IMA_POLICY.task_exec(&task, path_hash).is_ok());

        // Tampered content fails closed in Enforce mode.
        let tampered = b"#!/bin/sh\necho pwned\n";
        assert_eq!(
            ima_measure_and_appraise(path_hash, tampered, Some((meta, valid_tag))),
            Err(LsmError::Denied)
        );
        let (pcr2, count2, violations2) = ima_status();
        assert_ne!(pcr2, pcr1);
        assert_eq!(count2, 2);
        assert_eq!(violations2, 1);

        // Tampered metadata (uid changed from 0 to 1000) fails EVM check.
        let bad_meta = EvmMetadata { uid: 1000, ..meta };
        assert_eq!(
            ima_measure_and_appraise(path_hash, payload, Some((bad_meta, valid_tag))),
            Err(LsmError::Denied)
        );

        reset_ima_for_test();
    }

    #[test]
    fn ima_task_exec_fails_closed_and_survives_log_ring_wrap() {
        let _guard = IMA_TEST_LOCK.lock();
        reset_ima_for_test();
        set_ima_mode(ImaMode::Enforce);

        let task = ProcessCtx::new(30, 30, 0, 0, 0, 0);
        let registered_path = hash_ima_path("/usr/bin/signed");
        let unregistered_path = hash_ima_path("/tmp/unregistered");
        let payload = b"#!/bin/sh\necho signed\n";
        let expected = sha256_digest(payload);
        register_reference_hash(registered_path, expected).unwrap();

        // Unregistered path must fail closed in Enforce mode.
        assert_eq!(
            IMA_POLICY.task_exec(&task, unregistered_path),
            Err(LsmError::Denied)
        );
        // Registered path not yet appraised must also fail closed.
        assert_eq!(
            IMA_POLICY.task_exec(&task, registered_path),
            Err(LsmError::Denied)
        );

        // After valid appraisal, task_exec succeeds.
        assert!(ima_measure_and_appraise(registered_path, payload, None).is_ok());
        assert!(IMA_POLICY.task_exec(&task, registered_path).is_ok());

        // Overfill the 256-entry ring buffer with unrelated measurements;
        // appraisal status must remain intact on the reference entry.
        for i in 0..(IMA_LOG_CAPACITY + 32) {
            let _ = ima_measure_and_appraise(0xdead_0000 + i as u64, b"noise", None);
        }
        assert_eq!(ima_measurement_log().len(), IMA_LOG_CAPACITY);
        assert!(IMA_POLICY.task_exec(&task, registered_path).is_ok());

        // Re-registering a new digest resets appraisal status to unverified.
        register_reference_hash(registered_path, sha256_digest(b"v2")).unwrap();
        assert_eq!(
            IMA_POLICY.task_exec(&task, registered_path),
            Err(LsmError::Denied)
        );

        reset_ima_for_test();
    }

    #[test]
    fn stacked_empty_fails_closed_and_ima_inherits_kpatch_deny() {
        let empty = StackedLsmPolicy::new();
        let root = ProcessCtx::new(1, 1, 0, 0, 0, 0);
        assert_eq!(empty.file_permission(&root, 1, 0), Err(LsmError::Denied));
        assert_eq!(IMA_POLICY.kpatch_load(&root, 4096), Err(LsmError::Denied));
        assert_eq!(IMA_POLICY.kpatch_enable(&root, 1), Err(LsmError::Denied));
        assert_eq!(IMA_POLICY.kpatch_disable(&root, 1), Err(LsmError::Denied));
        assert_eq!(IMA_POLICY.kpatch_unload(&root, 1), Err(LsmError::Denied));
    }

    #[test]
    fn secure_baseline_and_deny_all_hardening_checks() {
        use crate::policy::{LSM_ATTR_CURRENT, LSM_ATTR_EXEC, SECURE_BASELINE};
        use crate::{NetControlCtx, NetControlOp};

        let nonroot = ProcessCtx::new(50, 50, 1000, 1000, 1000, 1000);
        let root = ProcessCtx::new(1, 1, 0, 0, 0, 0);

        // Non-root cannot spoof any label on CURRENT/EXEC (e.g. "unconfined " or "root").
        assert_eq!(
            SECURE_BASELINE.task_set_self_attr(&nonroot, LSM_ATTR_CURRENT, 1, b"unconfined "),
            Err(LsmError::Denied)
        );
        assert_eq!(
            SECURE_BASELINE.task_set_self_attr(&nonroot, LSM_ATTR_EXEC, 1, b"root"),
            Err(LsmError::Denied)
        );
        assert!(SECURE_BASELINE
            .task_set_self_attr(&root, LSM_ATTR_CURRENT, 1, b"confined")
            .is_ok());

        // file_mmap denies W+X just like memory_mmap/memory_mprotect.
        assert_eq!(
            SECURE_BASELINE.file_mmap(&nonroot, 42, 0x2 | 0x4, 0),
            Err(LsmError::Denied)
        );
        assert!(SECURE_BASELINE
            .file_mmap(&nonroot, 42, 0x1 | 0x4, 0)
            .is_ok());

        // DenyAllPolicy must deny net_control, net_device_move, and syscall_exit.
        let net_ctrl = NetControlCtx {
            op: NetControlOp::ArpLearn,
            src_ip: 0,
            dst_ip: 0,
            proto_data: 0,
        };
        assert_eq!(DENY_INST.net_control(&net_ctrl), Err(LsmError::Denied));
        assert_eq!(
            DENY_INST.net_device_move(&root, 1, 1, 2),
            Err(LsmError::Denied)
        );
        let sc = SyscallCtx::from_snapshot(
            1,
            1,
            Some(crate::Credentials {
                uid: 0,
                gid: 0,
                euid: 0,
                egid: 0,
            }),
            39,
            &[0; 6],
        )
        .unwrap();
        assert_eq!(DENY_INST.syscall_exit(&sc, 0), Err(LsmError::Denied));
    }

    #[test]
    fn ima_enforce_mode_fails_closed_when_fips_is_failed() {
        let _guard = IMA_TEST_LOCK.lock();
        reset_ima_for_test();

        struct FipsResetGuard;
        impl Drop for FipsResetGuard {
            fn drop(&mut self) {
                audit::crypto::reset_fips_state_for_test();
                reset_ima_for_test();
            }
        }
        let _fips_reset = FipsResetGuard;
        audit::crypto::reset_fips_state_for_test();

        let key = [0x33u8; 32];
        set_evm_key(key);
        set_ima_mode(ImaMode::Enforce);

        let payload = b"#!/bin/sh\necho fips-checked\n";
        let expected = sha256_digest(payload);
        let path_hash = hash_ima_path("/usr/bin/fips-checked");
        register_reference_hash(path_hash, expected).unwrap();
        let meta = EvmMetadata {
            inode: 99,
            uid: 0,
            gid: 0,
            mode: 0o100755,
        };
        let valid_tag = compute_evm_tag(&key, meta, &expected);
        let task = ProcessCtx::new(40, 40, 0, 0, 0, 0);

        // Succeeds before FIPS enters Failed.
        assert!(ima_measure_and_appraise(path_hash, payload, Some((meta, valid_tag))).is_ok());
        assert!(IMA_POLICY.task_exec(&task, path_hash).is_ok());

        // Force FipsState::Failed (2): Enforce-mode appraisal AND exec must fail closed.
        audit::crypto::set_fips_state_for_test(2);
        assert_eq!(
            IMA_POLICY.task_exec(&task, path_hash),
            Err(LsmError::Denied)
        );
        assert_eq!(
            ima_measure_and_appraise(path_hash, payload, Some((meta, valid_tag))),
            Err(LsmError::Denied)
        );
        assert_eq!(
            ima_measure_and_appraise(path_hash, payload, None),
            Err(LsmError::Denied)
        );
    }
}
