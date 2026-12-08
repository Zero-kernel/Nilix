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

use audit::crypto::sha256_digest;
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
pub const IMA_LOG_CAPACITY: usize = 256;
/// Maximum reference hash rules registered in the IMA appraisal table.
pub const IMA_REF_CAPACITY: usize = 256;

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
}

struct ImaState {
    pcr10: [u8; 32],
    evm_key: [u8; 32],
    evm_key_set: bool,
    log: Vec<ImaMeasurement>,
    refs: Vec<ImaReference>,
    violations: u64,
}

impl ImaState {
    const fn new() -> Self {
        Self {
            pcr10: [0u8; 32],
            evm_key: [0u8; 32],
            evm_key_set: false,
            log: Vec::new(),
            refs: Vec::new(),
            violations: 0,
        }
    }
}

static IMA_MODE: AtomicU8 = AtomicU8::new(ImaMode::Disabled as u8);
static IMA_SEQ: AtomicU64 = AtomicU64::new(0);
static IMA_STATE: Mutex<ImaState> = Mutex::new(ImaState::new());

/// Compute RFC 2104 HMAC-SHA256 over `msg` using `key`.
pub fn hmac_sha256(key: &[u8; 32], msg: &[u8]) -> [u8; 32] {
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..32 {
        ipad[i] ^= key[i];
        opad[i] ^= key[i];
    }
    let mut inner_buf = Vec::with_capacity(64 + msg.len());
    inner_buf.extend_from_slice(&ipad);
    inner_buf.extend_from_slice(msg);
    let inner_hash = sha256_digest(&inner_buf);

    let mut outer_buf = [0u8; 96];
    outer_buf[..64].copy_from_slice(&opad);
    outer_buf[64..].copy_from_slice(&inner_hash);
    sha256_digest(&outer_buf)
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

/// Constant-time 32-byte digest comparison.
#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Set global IMA/EVM mode.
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
    let mut state = IMA_STATE.lock();
    state.evm_key = key;
    state.evm_key_set = true;
}

/// Compute a deterministic, content-independent 64-bit FNV-1a identity key for
/// a canonical VFS path so IMA reference digests stay bound to file identity even
/// when file bytes are modified.
pub fn hash_ima_path(path: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in path.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Return the number of registered IMA reference digests.
pub fn ima_reference_count() -> usize {
    IMA_STATE.lock().refs.len()
}

/// Register or update a reference SHA-256 hash for `path_hash`.
pub fn register_reference_hash(path_hash: u64, expected_digest: [u8; 32]) -> LsmResult {
    let mut state = IMA_STATE.lock();
    if let Some(existing) = state.refs.iter_mut().find(|r| r.path_hash == path_hash) {
        existing.expected_digest = expected_digest;
        return Ok(());
    }
    if state.refs.len() >= IMA_REF_CAPACITY {
        return Err(LsmError::Internal);
    }
    state.refs.push(ImaReference {
        path_hash,
        expected_digest,
    });
    Ok(())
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

    let mut state = IMA_STATE.lock();
    // Extend PCR-10: SHA256(pcr_prev || digest).
    let mut extend_input = [0u8; 64];
    extend_input[..32].copy_from_slice(&state.pcr10);
    extend_input[32..].copy_from_slice(&digest);
    let new_pcr = sha256_digest(&extend_input);
    state.pcr10 = new_pcr;

    let mut ok = true;
    match state.refs.iter().find(|r| r.path_hash == path_hash) {
        Some(reference) => {
            if !ct_eq_32(&reference.expected_digest, &digest) {
                ok = false;
            }
        }
        None if mode == ImaMode::Enforce => {
            // Enforce mode fails closed when no reference digest is provisioned for
            // this stable VFS identity (prevents empty-table or unknown-path bypass).
            ok = false;
        }
        None => {}
    }
    if let Some((meta, supplied_tag)) = evm_check {
        if !state.evm_key_set {
            ok = false;
        } else {
            let expected_tag = compute_evm_tag(&state.evm_key, meta, &digest);
            if !ct_eq_32(&expected_tag, &supplied_tag) {
                ok = false;
            }
        }
    }

    if !ok {
        state.violations = state.violations.saturating_add(1);
    }

    let seq = IMA_SEQ.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    if state.log.len() >= IMA_LOG_CAPACITY {
        state.log.remove(0);
    }
    state.log.push(ImaMeasurement {
        seq,
        path_hash,
        digest,
        pcr_after: new_pcr,
        appraised_ok: ok,
    });

    if !ok && mode == ImaMode::Enforce {
        return Err(LsmError::Denied);
    }
    Ok(digest)
}

/// Snapshot the current PCR-10 running aggregate, measurement count, and violation count.
pub fn ima_status() -> ([u8; 32], usize, u64) {
    let state = IMA_STATE.lock();
    (state.pcr10, state.log.len(), state.violations)
}

/// Snapshot recent IMA measurement log entries.
pub fn ima_measurement_log() -> Vec<ImaMeasurement> {
    IMA_STATE.lock().log.clone()
}

/// Reset IMA state (for tests).
#[cfg(test)]
fn reset_ima_for_test() {
    IMA_MODE.store(ImaMode::Disabled as u8, Ordering::Release);
    IMA_SEQ.store(0, Ordering::Release);
    let mut state = IMA_STATE.lock();
    state.pcr10 = [0u8; 32];
    state.evm_key = [0u8; 32];
    state.evm_key_set = false;
    state.log.clear();
    state.refs.clear();
    state.violations = 0;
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

    fn task_exec(&self, _task: &ProcessCtx, path_hash: u64) -> LsmResult {
        if ima_mode() != ImaMode::Enforce {
            return Ok(());
        }
        let state = IMA_STATE.lock();
        if state.refs.iter().any(|r| r.path_hash == path_hash) {
            // Require a verified measurement entry for registered executables.
            if state
                .log
                .iter()
                .rev()
                .find(|m| m.path_hash == path_hash)
                .map(|m| m.appraised_ok)
                .unwrap_or(false)
            {
                return Ok(());
            }
            return Err(LsmError::Denied);
        }
        Ok(())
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
}
