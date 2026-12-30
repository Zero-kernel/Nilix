//! Zero-OS G.2 Live Patching (no_std)
//!
//! # Architectural Decision: Monolithic + Signed Livepatch (No `.ko` LKMs)
//!
//! Nilix intentionally remains a monolithic kernel without runtime `.ko`
//! Loadable Kernel Modules (tracking issues #228 and #70/N6):
//! - `init_module(175)`, `finit_module(313)`, and `delete_module(176)` stay
//!   fail-closed (`CAP_SYS_MODULE` / `EOPNOTSUPP`), preserving strict W^X,
//!   KASLR, SMEP/SMAP, CFI/IBT, and the `R35-AUDIT-1` verification surface.
//! - Runtime kernel extensibility is delivered exclusively through statically
//!   verified W^X eBPF (`kernel_core::ebpf` + `mm::BPF_JIT_REGION`) and
//!   ECDSA P-256 + SHA-256 signed livepatches (`kernel/livepatch/`).
//! - Drivers are compiled in-tree with IOMMU DMA isolation (`kernel/mm/dma.rs`,
//!   `kernel/iommu/`) or exposed via userspace interfaces (`FUSE`, `TUN/TAP`).
//!
//! This crate implements a minimal livepatch mechanism:
//! - Patch authenticity check: **ECDSA P-256 + SHA-256** (KAT-gated verification)
//! - Detour: overwrite first byte of a target function with **INT3 (0xCC)**
//! - Redirect: a **#BP** handler rewrites `RIP` to the patch handler address
//! - Lifecycle: register / enable / disable with an explicit state machine
//!
//! # Patch image format
//!
//! All integers are little-endian. Signature is a fixed 64-byte `(r||s)` blob.
//!
//! ```text
//! 0x00 4  magic              = "ZLP2"
//! 0x04 2  version            = 1
//! 0x06 2  header_len         = 72
//! 0x08 4  flags              (bit 0: HAS_DEPS)
//! 0x0C 4  reserved0          = 0
//! 0x10 8  target_addr        (kernel VA of function entry)
//! 0x18 8  handler_addr       (kernel VA; 0 means handler is in patch_data)
//! 0x20 4  patch_data_len     (bytes)
//! 0x24 4  reserved1          = 0
//! 0x28 32 patch_data_sha256  (SHA-256 of patch_data)
//! 0x48 64 signature          (ECDSA P-256, r||s; covers header||patch_data)
//! 0x88 .. patch_data         (dep table if HAS_DEPS + handler code blob)
//! ```
//!
//! # SMP safety
//!
//! - The detour write is a **single-byte atomic store**.
//! - The handler lookup is lock-free (fixed patch table; atomics only).
//! - Cross-core instruction stream synchronization is delegated to `KernelOps::sync_cores()`.

#![no_std]
#![feature(abi_x86_interrupt)]

extern crate alloc;
#[macro_use]
extern crate klog;

// Never allow the insecure ECDSA stub in production builds.
// Use `not(debug_assertions)` instead of `feature = "release"`.
// Cargo's `--release` flag does NOT automatically enable a "release" feature,
// but it DOES disable debug_assertions. This ensures the guard actually fires
// in production builds regardless of explicit feature configuration.
#[cfg(all(feature = "insecure-ecdsa-stub", not(any(test, debug_assertions))))]
compile_error!("livepatch: feature `insecure-ecdsa-stub` must not be enabled in release builds");

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use spin::{Mutex, Once};
use x86_64::structures::idt::InterruptStackFrame;
use x86_64::VirtAddr;

// Expose only the KAT function for compliance module, not the full verification API.
// This minimizes API surface while allowing FIPS self-tests to use the existing ECDSA KAT.
pub mod ecdsa_p256;

// ============================================================================
// Public constants / syscall numbers
// ============================================================================

pub const SYS_KPATCH_LOAD: u64 = 509;
pub const SYS_KPATCH_ENABLE: u64 = 510;
pub const SYS_KPATCH_DISABLE: u64 = 511;
pub const SYS_KPATCH_UNLOAD: u64 = 512;
/// Enable eligible patches in topological dependency order.
pub const SYS_KPATCH_ENABLE_ALL: u64 = 514;
/// Disable all enabled patches in reverse topological dependency order.
pub const SYS_KPATCH_DISABLE_ALL: u64 = 515;

// ============================================================================
// Error model (minimal errno subset)
// ============================================================================

#[repr(i64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Errno {
    EPERM = -1,
    ENOENT = -2,
    E2BIG = -7,
    ENOMEM = -12,
    EACCES = -13,
    EFAULT = -14,
    EBUSY = -16,
    EEXIST = -17,
    EINVAL = -22,
    ENOSYS = -38,
    EOVERFLOW = -75,
    EALREADY = -114,
}

impl Errno {
    #[inline]
    pub const fn as_i64(self) -> i64 {
        self as i64
    }
}

// ============================================================================
// Kernel hooks
// ============================================================================

/// Kernel-provided operations required by the livepatch module.
pub trait KernelOps: Sync {
    /// Returns true if the calling task is privileged (CAP_ADMIN or equivalent).
    fn is_privileged(&self) -> bool;

    // ========================================================================
    // LSM hook delegates for livepatch operations.
    //
    // The livepatch crate does not depend on the `lsm` crate directly.
    // Instead, the KernelOps implementor (in kernel_core or the main kernel)
    // is responsible for calling `lsm::hook_kpatch_*` and translating
    // `LsmError` to `Errno`. R103-5 FIX: Default implementations now DENY
    // all operations (fail-closed). Implementors must explicitly wire in
    // the LSM hooks to permit livepatch operations.
    // ========================================================================

    /// LSM check before loading a livepatch module.
    ///
    /// Implementors should call `lsm::hook_kpatch_load(task, patch_len)`
    /// and return `Err(Errno::EPERM)` on denial.
    ///
    /// Default to `Err(EPERM)` (fail-closed).
    ///
    /// The previous default `Ok(())` silently permitted all livepatch operations
    /// whenever the KernelOps implementor did not override these methods.  Since
    /// livepatch introduces arbitrary kernel code, the fail-safe default must
    /// DENY operations until the implementor explicitly wires in the LSM hooks.
    fn check_lsm_kpatch_load(&self, _patch_len: usize) -> Result<(), Errno> {
        Err(Errno::EPERM)
    }

    /// LSM check before enabling a livepatch.
    ///
    /// Fail-closed default.
    fn check_lsm_kpatch_enable(&self, _patch_id: u64) -> Result<(), Errno> {
        Err(Errno::EPERM)
    }

    /// LSM check before disabling a livepatch.
    ///
    /// Fail-closed default.
    fn check_lsm_kpatch_disable(&self, _patch_id: u64) -> Result<(), Errno> {
        Err(Errno::EPERM)
    }

    /// LSM check before unloading a livepatch.
    ///
    /// Fail-closed default.
    fn check_lsm_kpatch_unload(&self, _patch_id: u64) -> Result<(), Errno> {
        Err(Errno::EPERM)
    }

    /// Copy from user memory into a kernel buffer.
    ///
    /// # Safety
    /// Implementations must validate that `user_src..user_src+len` is readable user memory.
    unsafe fn copy_from_user(&self, dst: *mut u8, user_src: usize, len: usize)
        -> Result<(), Errno>;

    /// Allocate an executable region and return its kernel VA.
    ///
    /// # Safety
    ///
    /// SECURITY: The returned mapping must be kernel-only (not user-accessible).
    /// Prefer W^X: allocate RW, copy bytes, then transition to RX via `seal_exec`.
    unsafe fn alloc_exec(&self, len: usize) -> Result<usize, Errno>;

    /// Tighten permissions on an exec region after initialization (e.g., RW->RX).
    ///
    /// # Safety
    ///
    /// This method is now REQUIRED. A no-op implementation would silently
    /// violate W^X, leaving handler memory both writable and executable.
    /// Implementations MUST transition the region from RW to RX.
    unsafe fn seal_exec(&self, addr: usize, len: usize) -> Result<(), Errno>;

    /// Free an executable region previously allocated with `alloc_exec`.
    ///
    /// # Safety
    ///
    /// Caller must ensure the region is no longer in use and addr/len match a prior alloc_exec.
    unsafe fn free_exec(&self, addr: usize, len: usize);

    /// Temporarily make kernel text writable for patching.
    ///
    /// # Safety
    ///
    /// SECURITY: Must only permit kernel text pages, and must be safe against
    /// concurrent calls (or callers must serialize externally).
    unsafe fn make_text_writable(&self, addr: usize, len: usize) -> Result<(), Errno>;

    /// Restore .text to read-only+executable after patching.
    ///
    /// # Safety
    ///
    /// Caller must ensure the range matches a prior make_text_writable call.
    unsafe fn make_text_readonly(&self, addr: usize, len: usize);

    /// Validate a resolved kernel `.text` target against kernel-owned blacklists
    /// (e.g. IDT stubs, kprobe/uprobe handlers, active kprobes).
    ///
    /// Default allows any target already validated by `validate_patch_target`.
    fn validate_target(&self, _target: usize) -> Result<(), Errno> {
        Ok(())
    }

    /// Atomically inspect and patch a single byte of kernel `.text` at `target`.
    ///
    /// - If `expected` is `Some(b)`, the current byte at `target` must equal `b`
    ///   (returns `mismatch_err` otherwise, without writing).
    /// - If `expected` is `None`, the current byte must not already be `INT3`
    ///   (returns `EBUSY` otherwise, without writing).
    /// - Once all validation checks succeed and immediately before writing
    ///   `new_byte`, invokes `before_write()` so callers can publish `#BP`
    ///   dispatch readiness atomically beneath the target-ownership lock.
    /// - On success, writes `new_byte` atomically and returns the previous byte.
    ///
    /// Production implementors should override this to write through a validated
    /// `RW+NX` physical alias so kernel `.text` is NEVER mapped writable (W^X).
    ///
    /// # Safety
    ///
    /// Caller must hold `TEXT_PATCH_LOCK` and have validated `target`.
    unsafe fn text_poke_u8(
        &self,
        target: usize,
        expected: Option<u8>,
        new_byte: u8,
        mismatch_err: Errno,
        before_write: &dyn Fn(),
    ) -> Result<u8, Errno> {
        unsafe { self.make_text_writable(target, 1)? };
        let current = unsafe { core::ptr::read_volatile(target as *const u8) };
        let matches = match expected {
            Some(exp) => current == exp,
            None => current != INT3,
        };
        if !matches {
            unsafe { self.make_text_readonly(target, 1) };
            return Err(mismatch_err);
        }
        before_write();
        unsafe { atomic_write_u8(target, new_byte) };
        unsafe { self.make_text_readonly(target, 1) };
        Ok(current)
    }

    /// Ensure instruction stream synchronization across all CPUs after text modification.
    ///
    /// SECURITY: After this returns, no CPU may execute stale instruction bytes from
    /// the modified region. Implementations must use IPI + serializing instructions.
    fn sync_cores(&self);

    /// Flush/serialize instruction fetch for the given region.
    fn flush_icache(&self, addr: usize, len: usize);
}

static KERNEL_OPS: Once<&'static dyn KernelOps> = Once::new();

// Build-time provisioned ECDSA P-256 trust root keys and kernel build ID.
include!(concat!(env!("OUT_DIR"), "/trusted_p256_keys.rs"));

const fn build_id_is_non_zero(id: &[u8; 32]) -> bool {
    let mut i = 0;
    while i < id.len() {
        if id[i] != 0 {
            return true;
        }
        i += 1;
    }
    false
}

const _: () = assert!(
    !PROVISIONED_TRUST_KEYS || build_id_is_non_zero(&KERNEL_BUILD_ID),
    "livepatch: PROVISIONED_TRUST_KEYS requires a non-zero KERNEL_BUILD_ID"
);

/// Live patching is enabled automatically once production P-256 trust keys AND
/// a non-zero kernel build ID are provisioned at build time
/// (`NILIX_LIVEPATCH_PUBKEYS_FILE` + `NILIX_LIVEPATCH_BUILD_ID`) and kernel
/// hooks are registered via [`init`]. Unprovisioned builds stay strictly fail-closed.
pub const SUPPORTED: bool = PROVISIONED_TRUST_KEYS && build_id_is_non_zero(&KERNEL_BUILD_ID);
pub const UNSUPPORTED_REASON: &str =
    "production P-256 trust keys and build ID are not provisioned (set NILIX_LIVEPATCH_PUBKEYS_FILE and NILIX_LIVEPATCH_BUILD_ID at build time)";

/// Number of non-zero trusted P-256 public keys embedded in `.rodata`.
pub fn trusted_key_count() -> usize {
    TRUSTED_P256_PUBKEYS_UNCOMPRESSED
        .iter()
        .filter(|k| !k.iter().all(|&b| b == 0))
        .count()
}

/// Initialize the livepatch module and install kernel hooks.
pub fn init(ops: &'static dyn KernelOps) -> Result<(), Errno> {
    if !SUPPORTED || has_placeholder_keys() || !build_id_is_non_zero(&KERNEL_BUILD_ID) {
        return Err(Errno::ENOSYS);
    }
    if !ecdsa_p256::run_kat_if_needed() {
        return Err(Errno::ENOSYS);
    }
    let _ = KERNEL_OPS.call_once(|| ops);
    let _ = PATCH_TABLE.call_once(init_patch_table);
    Ok(())
}

// ============================================================================
// Tamper-evident audit integration
//
// Livepatch must not depend on the `audit` crate directly to avoid circular
// dependencies. Instead, the kernel wires in a callback after audit::init()
// so livepatch lifecycle events (load/enable/disable/unload) are recorded in
// the hash-chained audit log.
// ============================================================================

/// Callback signature for emitting tamper-evident audit events.
///
/// # Arguments
/// * `action` — 0=load, 1=enable, 2=disable, 3=unload
/// * `patch_id` — Patch identifier returned by `kpatch_load`
/// * `target_addr` — Target function address
/// * `extra` — Action-specific data: \[handler_addr, dep_count, 0\] for load; \[0;3\] otherwise
/// * `timestamp` — TSC value at the time of the transition
pub type LivepatchAuditFn =
    fn(action: u64, patch_id: u64, target_addr: u64, extra: [u64; 3], timestamp: u64);

/// Registered audit callback. Uses lock-free `spin::Once` so it is strictly
/// IRQ-safe and never introduces a lock dependency beneath `PATCH_REG_LOCK`.
static LIVEPATCH_AUDIT_CB: Once<LivepatchAuditFn> = Once::new();

/// Register the tamper-evident audit callback for livepatch lifecycle events.
///
/// Called from `main.rs` after the audit subsystem is initialized.
pub fn register_audit_callback(cb: LivepatchAuditFn) {
    LIVEPATCH_AUDIT_CB.call_once(|| cb);
}

/// Emit a livepatch lifecycle audit event via the registered callback (lock-free).
#[inline]
fn emit_livepatch_audit(action: u64, patch_id: u64, target_addr: u64, extra: [u64; 3]) {
    if let Some(&emit) = LIVEPATCH_AUDIT_CB.get() {
        emit(action, patch_id, target_addr, extra, read_tsc());
    }
}

/// Check whether all ECDSA key slots are empty placeholders.
///
/// Returns `true` if all key slots contain all-zero bytes, meaning livepatch
/// signature verification is non-functional. The kernel entry point should call
/// this at boot and emit a warning via its own `kprintln!` macro.
pub fn has_placeholder_keys() -> bool {
    TRUSTED_P256_PUBKEYS_UNCOMPRESSED
        .iter()
        .all(|k| k.iter().all(|&b| b == 0))
}

#[inline]
fn ops() -> Result<&'static dyn KernelOps, Errno> {
    #[cfg(test)]
    if tests::HOSTED_TABLE.get().is_some() {
        return Ok(&tests::HostedOps);
    }
    if !SUPPORTED {
        return Err(Errno::ENOSYS);
    }
    KERNEL_OPS.get().copied().ok_or(Errno::ENOSYS)
}

// ============================================================================
// Patch format constants
// ============================================================================

const PATCH_MAGIC_V2: [u8; 4] = *b"ZLP2";
const PATCH_MAGIC_V3: [u8; 4] = *b"ZLP3";
const PATCH_VERSION: u16 = 1;
const PATCH_HEADER_LEN_V2: usize = 72;
const PATCH_HEADER_LEN_V3: usize = 120;
const PATCH_SIGNATURE_LEN: usize = 64;
const INT3: u8 = 0xCC;

/// Flag bit 0: patch_data starts with a dependency table.
const PATCH_FLAG_HAS_DEPS: u32 = 1 << 0;
/// Flag bit 1: `target_addr` is an offset relative to live `kernel_text_start` (KASLR-safe).
const PATCH_FLAG_REL_TARGET: u32 = 1 << 1;
/// Flag bit 2: `handler_addr` (when non-zero) is an offset relative to live `kernel_text_start`.
const PATCH_FLAG_REL_HANDLER: u32 = 1 << 2;
/// Flag bit 3 (`ZLP3` only): enabling this patch advances the monotonic anti-rollback epoch floor.
const PATCH_FLAG_ADVANCE_EPOCH: u32 = 1 << 3;
const PATCH_KNOWN_FLAGS_V2: u32 =
    PATCH_FLAG_HAS_DEPS | PATCH_FLAG_REL_TARGET | PATCH_FLAG_REL_HANDLER;
const PATCH_KNOWN_FLAGS_V3: u32 = PATCH_KNOWN_FLAGS_V2 | PATCH_FLAG_ADVANCE_EPOCH;

/// Maximum number of dependencies a single patch may declare.
const MAX_PATCH_DEPS: usize = 4;

/// Limit patch image size copied from userspace.
pub const MAX_PATCH_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Debug)]
struct PatchHeader {
    is_v3: bool,
    flags: u32,
    target_addr: u64,
    handler_addr: u64,
    #[allow(dead_code)]
    patch_data_len: u32,
    patch_data_sha256: [u8; 32],
    kernel_build_id: [u8; 32],
    patch_epoch: u64,
}

#[derive(Debug)]
struct PatchImage<'a> {
    raw_header: &'a [u8],
    header: PatchHeader,
    signature: &'a [u8; 64],
    patch_data: &'a [u8],
}

impl<'a> PatchImage<'a> {
    fn parse(buf: &'a [u8]) -> Result<Self, Errno> {
        if buf.len() < PATCH_HEADER_LEN_V2 + PATCH_SIGNATURE_LEN {
            return Err(Errno::EINVAL);
        }

        let (is_v3, expected_header_len, allowed_flags) = if buf[0..4] == PATCH_MAGIC_V2 {
            (false, PATCH_HEADER_LEN_V2, PATCH_KNOWN_FLAGS_V2)
        } else if buf[0..4] == PATCH_MAGIC_V3 {
            (true, PATCH_HEADER_LEN_V3, PATCH_KNOWN_FLAGS_V3)
        } else {
            return Err(Errno::EINVAL);
        };

        if buf.len() < expected_header_len + PATCH_SIGNATURE_LEN {
            return Err(Errno::EINVAL);
        }

        let raw_header = &buf[..expected_header_len];

        let version = read_le_u16(raw_header, 0x04)?;
        if version != PATCH_VERSION {
            return Err(Errno::EINVAL);
        }

        let header_len = read_le_u16(raw_header, 0x06)? as usize;
        if header_len != expected_header_len {
            return Err(Errno::EINVAL);
        }

        let flags = read_le_u32(raw_header, 0x08)?;
        if (flags & !allowed_flags) != 0 {
            return Err(Errno::EINVAL);
        }
        let reserved0 = read_le_u32(raw_header, 0x0c)?;
        let target_addr = read_le_u64(raw_header, 0x10)?;
        let handler_addr = read_le_u64(raw_header, 0x18)?;
        let patch_data_len = read_le_u32(raw_header, 0x20)?;
        let reserved1 = read_le_u32(raw_header, 0x24)?;
        if reserved0 != 0 || reserved1 != 0 {
            return Err(Errno::EINVAL);
        }

        let mut patch_data_sha256 = [0u8; 32];
        patch_data_sha256.copy_from_slice(&raw_header[0x28..0x48]);

        let (kernel_build_id, patch_epoch) = if is_v3 {
            let mut bid = [0u8; 32];
            bid.copy_from_slice(&raw_header[0x48..0x68]);
            let epoch = read_le_u64(raw_header, 0x68)?;
            let reserved2 = read_le_u64(raw_header, 0x70)?;
            if reserved2 != 0 {
                return Err(Errno::EINVAL);
            }
            (bid, epoch)
        } else {
            ([0u8; 32], 0u64)
        };

        let total_len = expected_header_len
            .checked_add(PATCH_SIGNATURE_LEN)
            .and_then(|v| v.checked_add(patch_data_len as usize))
            .ok_or(Errno::EINVAL)?;

        // Require exact length to avoid hidden bytes not covered by signature.
        if buf.len() != total_len {
            return Err(Errno::EINVAL);
        }

        let sig_off = expected_header_len;
        let data_off = expected_header_len + PATCH_SIGNATURE_LEN;

        let signature: &'a [u8; 64] = buf[sig_off..sig_off + PATCH_SIGNATURE_LEN]
            .try_into()
            .map_err(|_| Errno::EINVAL)?;

        let patch_data = &buf[data_off..data_off + patch_data_len as usize];

        let header = PatchHeader {
            is_v3,
            flags,
            target_addr,
            handler_addr,
            patch_data_len,
            patch_data_sha256,
            kernel_build_id,
            patch_epoch,
        };

        Ok(Self {
            raw_header,
            header,
            signature,
            patch_data,
        })
    }
}

// ============================================================================
// Dependency metadata
// ============================================================================

/// Per-patch dependency metadata, immutable after registration.
///
/// Stored in a parallel table alongside `PatchSlot`, protected by `PATCH_REG_LOCK`.
#[derive(Clone, Copy, Debug)]
struct PatchMeta {
    /// Unique identifier for this patch: SHA-256 of patch_data from the ZLPM header.
    patch_uid: [u8; 32],
    /// Number of valid entries in `deps` (0..=MAX_PATCH_DEPS).
    dep_count: u8,
    /// UIDs of patches that must be in `Enabled` state before this patch can be enabled.
    deps: [[u8; 32]; MAX_PATCH_DEPS],
}

/// Extract dependency metadata from a parsed patch image.
///
/// For `ZLP3`, `patch_uid` is derived from `SHA-256(raw_header || patch_data)` so
/// explicit-handler patches with empty `patch_data` still receive distinct UIDs
/// bound to their target/handler/build_id/epoch. Legacy `ZLP2` preserves
/// `patch_data_sha256`.
///
/// If `PATCH_FLAG_HAS_DEPS` is set in the header flags, `patch_data` is prefixed with:
///
/// ```text
/// [0]       dep_count   (1..=4)
/// [1..33]   dep_uid[0]  (SHA-256)
/// [33..65]  dep_uid[1]  (if dep_count >= 2)
/// ...
/// ```
///
/// Returns `(meta, handler_offset)` where `handler_offset` is the byte offset within
/// `patch_data` where the actual handler code begins (past the dep table).
fn extract_patch_meta(img: &PatchImage<'_>) -> Result<(PatchMeta, usize), Errno> {
    let patch_uid = if img.header.is_v3 {
        let mut h = sha256::Sha256::new();
        h.update(img.raw_header);
        h.update(img.patch_data);
        h.finalize()
    } else {
        img.header.patch_data_sha256
    };
    let mut meta = PatchMeta {
        patch_uid,
        dep_count: 0,
        deps: [[0u8; 32]; MAX_PATCH_DEPS],
    };

    if (img.header.flags & PATCH_FLAG_HAS_DEPS) == 0 {
        return Ok((meta, 0));
    }

    // HAS_DEPS requires at least 1 byte for dep_count.
    if img.patch_data.is_empty() {
        return Err(Errno::EINVAL);
    }

    let dep_count = img.patch_data[0] as usize;
    if dep_count == 0 || dep_count > MAX_PATCH_DEPS {
        return Err(Errno::EINVAL);
    }

    // dep table = 1 byte count + dep_count * 32 bytes UIDs.
    let table_len = 1usize
        .checked_add(dep_count.checked_mul(32).ok_or(Errno::EINVAL)?)
        .ok_or(Errno::EINVAL)?;
    if img.patch_data.len() < table_len {
        return Err(Errno::EINVAL);
    }

    for i in 0..dep_count {
        let start = 1 + i * 32;
        meta.deps[i].copy_from_slice(&img.patch_data[start..start + 32]);
    }
    meta.dep_count = dep_count as u8;

    // Self-dependency is structurally invalid.
    for dep_uid in meta.deps.iter().take(dep_count) {
        if ct_eq(dep_uid, &meta.patch_uid) {
            return Err(Errno::EINVAL);
        }
    }

    Ok((meta, table_len))
}

// ============================================================================
// Patch state machine + fixed patch table
// ============================================================================

const MAX_PATCHES: usize = 64;

/// Retired handler regions are quarantined instead of being freed immediately.
/// A signed handler is arbitrary kernel code and cannot be trusted to execute
/// the optional return hook, so reclamation must never depend on cooperation
/// from that code.  The fixed bound keeps unload/reload memory use finite; once
/// the quarantine is full, a further unload fails closed with `EBUSY`.
const MAX_RETIRED_EXEC: usize = MAX_PATCHES;

#[derive(Clone, Copy)]
struct RetiredExec {
    addr: usize,
    len: usize,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchState {
    Empty = 0,
    Loading = 1,
    Registered = 2,
    Enabling = 3,
    Enabled = 4,
    Disabling = 5,
    Disabled = 6,
    Failed = 7,
    /// The slot has been unloaded but its executable blob is quarantined.
    /// It is intentionally never reused: a signed handler may return late
    /// through an old slot index, and reusing the index would let that stale
    /// callback mutate a newer patch's in-flight accounting.
    Retired = 8,
}

impl PatchState {
    #[inline]
    fn from_u8(v: u8) -> PatchState {
        match v {
            0 => PatchState::Empty,
            1 => PatchState::Loading,
            2 => PatchState::Registered,
            3 => PatchState::Enabling,
            4 => PatchState::Enabled,
            5 => PatchState::Disabling,
            6 => PatchState::Disabled,
            8 => PatchState::Retired,
            _ => PatchState::Failed,
        }
    }

    #[inline]
    fn is_bp_active(self) -> bool {
        matches!(
            self,
            PatchState::Enabling | PatchState::Enabled | PatchState::Disabling
        )
    }
}

#[repr(C, align(64))]
struct PatchSlot {
    // Read-mostly `#BP` dispatch metadata packed on the leading cache line.
    bp_armed: AtomicU8,
    state: AtomicU8,
    orig_valid: AtomicU8,
    orig_byte: AtomicU8,
    advance_epoch: AtomicU8,
    target: AtomicUsize,
    handler: AtomicUsize,

    // Lifecycle / administrative metadata (cold path only).
    id: AtomicU64,
    exec_addr: AtomicUsize,
    exec_len: AtomicUsize,

    // TSC tick (RDTSC) when the patch transitioned to Enabled; 0 = never/unknown.
    // Used for panic-time rollback of recently-enabled patches.
    enabled_tsc: AtomicU64,

    // Anti-rollback epoch metadata (ZLP3).
    patch_epoch: AtomicU64,
}

impl PatchSlot {
    const fn new() -> Self {
        Self {
            bp_armed: AtomicU8::new(0),
            state: AtomicU8::new(PatchState::Empty as u8),
            orig_valid: AtomicU8::new(0),
            orig_byte: AtomicU8::new(0),
            advance_epoch: AtomicU8::new(0),
            target: AtomicUsize::new(0),
            handler: AtomicUsize::new(0),
            id: AtomicU64::new(0),
            exec_addr: AtomicUsize::new(0),
            exec_len: AtomicUsize::new(0),
            enabled_tsc: AtomicU64::new(0),
            patch_epoch: AtomicU64::new(0),
        }
    }
}

/// Lock-free, read-mostly sorted index of currently armed `#BP` livepatch detours.
///
/// Writers serialize under `TEXT_PATCH_LOCK` and bracket mutations with an
/// even -> odd -> even seqlock (`seq`). Ring-0 `#BP` readers execute pure
/// `Acquire`/`Relaxed` loads and binary-search `targets[..len]` in O(log K)
/// without performing any atomic RMW or cache-line invalidation. If a concurrent
/// enable/disable update is in progress (`seq` odd or changed), readers fall
/// back to scanning `PATCH_TABLE`.
#[repr(C, align(64))]
struct ActiveDetourIndex {
    seq: AtomicU32,
    len: AtomicUsize,
    targets: [AtomicUsize; MAX_PATCHES],
    handlers: [AtomicUsize; MAX_PATCHES],
}

impl ActiveDetourIndex {
    const fn new() -> Self {
        Self {
            seq: AtomicU32::new(0),
            len: AtomicUsize::new(0),
            targets: [const { AtomicUsize::new(0) }; MAX_PATCHES],
            handlers: [const { AtomicUsize::new(0) }; MAX_PATCHES],
        }
    }

    /// Insert or update `(target, handler)` in ascending `target` order.
    /// Caller MUST hold `TEXT_PATCH_LOCK`.
    fn insert(&self, target: usize, handler: usize) {
        if target == 0 || handler == 0 {
            return;
        }
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::Release);

        let len = self.len.load(Ordering::Relaxed).min(MAX_PATCHES);
        let mut pos = 0usize;
        while pos < len {
            let cur = self.targets[pos].load(Ordering::Relaxed);
            if cur == target {
                self.handlers[pos].store(handler, Ordering::Relaxed);
                core::sync::atomic::fence(Ordering::Release);
                self.seq.store(seq.wrapping_add(2), Ordering::Release);
                return;
            }
            if cur > target {
                break;
            }
            pos += 1;
        }

        if len < MAX_PATCHES {
            let mut i = len;
            while i > pos {
                let prev_t = self.targets[i - 1].load(Ordering::Relaxed);
                let prev_h = self.handlers[i - 1].load(Ordering::Relaxed);
                self.targets[i].store(prev_t, Ordering::Relaxed);
                self.handlers[i].store(prev_h, Ordering::Relaxed);
                i -= 1;
            }
            self.targets[pos].store(target, Ordering::Relaxed);
            self.handlers[pos].store(handler, Ordering::Relaxed);
            self.len.store(len + 1, Ordering::Relaxed);
        }

        core::sync::atomic::fence(Ordering::Release);
        self.seq.store(seq.wrapping_add(2), Ordering::Release);
    }

    /// Remove `target` from the sorted index if present.
    /// Caller MUST hold `TEXT_PATCH_LOCK`.
    fn remove(&self, target: usize) {
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::Release);

        let len = self.len.load(Ordering::Relaxed).min(MAX_PATCHES);
        let mut pos = 0usize;
        while pos < len {
            if self.targets[pos].load(Ordering::Relaxed) == target {
                let mut i = pos;
                while i + 1 < len {
                    let next_t = self.targets[i + 1].load(Ordering::Relaxed);
                    let next_h = self.handlers[i + 1].load(Ordering::Relaxed);
                    self.targets[i].store(next_t, Ordering::Relaxed);
                    self.handlers[i].store(next_h, Ordering::Relaxed);
                    i += 1;
                }
                self.targets[len - 1].store(0, Ordering::Relaxed);
                self.handlers[len - 1].store(0, Ordering::Relaxed);
                self.len.store(len - 1, Ordering::Relaxed);
                break;
            }
            pos += 1;
        }

        core::sync::atomic::fence(Ordering::Release);
        self.seq.store(seq.wrapping_add(2), Ordering::Release);
    }

    #[cfg(test)]
    fn clear(&self) {
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::Release);
        let len = self.len.load(Ordering::Relaxed).min(MAX_PATCHES);
        for i in 0..len {
            self.targets[i].store(0, Ordering::Relaxed);
            self.handlers[i].store(0, Ordering::Relaxed);
        }
        self.len.store(0, Ordering::Relaxed);
        core::sync::atomic::fence(Ordering::Release);
        self.seq.store(seq.wrapping_add(2), Ordering::Release);
    }

    /// Lock-free O(log K) `#BP` lookup with zero atomic writes.
    /// Returns `Err(())` iff a concurrent writer was active during the read.
    #[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
    fn lookup(&self, hit: usize) -> Result<Option<u64>, ()> {
        let seq1 = self.seq.load(Ordering::Acquire);
        if (seq1 & 1) != 0 {
            return Err(());
        }
        let len = self.len.load(Ordering::Acquire).min(MAX_PATCHES);
        let mut lo = 0usize;
        let mut hi = len;
        let mut found = 0usize;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let cur = self.targets[mid].load(Ordering::Relaxed);
            if cur == hit {
                found = self.handlers[mid].load(Ordering::Relaxed);
                break;
            }
            if cur < hit {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        core::sync::atomic::fence(Ordering::Acquire);
        let seq2 = self.seq.load(Ordering::Acquire);
        if seq1 != seq2 {
            return Err(());
        }
        Ok((found != 0).then_some(found as u64))
    }
}

static ACTIVE_DETOURS: ActiveDetourIndex = ActiveDetourIndex::new();

static PATCH_TABLE: Once<&'static [PatchSlot]> = Once::new();
static NEXT_PATCH_ID: AtomicU64 = AtomicU64::new(1);
/// Count of slots currently in a `#BP`-active state (`Enabling`/`Enabled`/`Disabling`).
/// Allows the Ring-0 `#BP` handler to skip table scans with one atomic load when idle.
static ACTIVE_PATCH_COUNT: AtomicU32 = AtomicU32::new(0);
/// Monotonic anti-rollback epoch floor updated by `ZLP3` patches carrying
/// `PATCH_FLAG_ADVANCE_EPOCH`.
static MIN_PATCH_EPOCH: AtomicU64 = AtomicU64::new(0);

#[inline]
fn inc_active_patch_count() {
    let _ = ACTIVE_PATCH_COUNT.fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
        Some(c.saturating_add(1))
    });
}

#[inline]
fn dec_active_patch_count() {
    let _ = ACTIVE_PATCH_COUNT.fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
        Some(c.saturating_sub(1))
    });
}

/// Fast lock-free predicate checked by the Ring-0 `#BP` handler.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn has_active_patches() -> bool {
    ACTIVE_PATCH_COUNT.load(Ordering::Acquire) != 0
}

/// Returns `true` iff any non-empty, non-retired patch slot currently owns `target`.
/// Used by `probes` to keep kprobes and livepatches mutually exclusive on target addresses.
pub fn is_target_registered(target: usize) -> bool {
    let Some(table) = patch_table_get() else {
        return false;
    };
    for slot in table.iter() {
        let st = PatchState::from_u8(slot.state.load(Ordering::Acquire));
        if matches!(st, PatchState::Empty | PatchState::Retired) {
            continue;
        }
        if slot.target.load(Ordering::Acquire) == target {
            return true;
        }
    }
    false
}

/// Current monotonic anti-rollback epoch floor.
#[inline]
pub fn min_patch_epoch() -> u64 {
    MIN_PATCH_EPOCH.load(Ordering::Acquire)
}

/// Exact linker-bounded `[__noprobe_text_start, __noprobe_text_end)` range
/// covering all `#BP`/`#DB`/exception/probe/livepatch internals in bare-metal builds.
#[inline]
pub fn noprobe_text_bounds() -> (usize, usize) {
    #[cfg(target_os = "none")]
    {
        let start = core::ptr::addr_of!(__noprobe_text_start) as usize;
        let end = core::ptr::addr_of!(__noprobe_text_end) as usize;
        (start, end)
    }
    #[cfg(not(target_os = "none"))]
    {
        (0, 0)
    }
}

/// Protected runtime code spans that neither livepatches nor kprobes may patch.
///
/// In bare-metal kernel builds (`target_os = "none"`), all protected exception,
/// probe, and livepatch dispatch functions are placed in the dedicated
/// `.noprobe.text` section and bounded byte-accurately by the linker symbols
/// `__noprobe_text_start..__noprobe_text_end`, avoiding guessed 4-16 KiB guard
/// spans that can inadvertently block unrelated neighbouring functions.
#[cfg(target_os = "none")]
pub fn protected_runtime_ranges() -> [(usize, usize); 1] {
    let (start, end) = noprobe_text_bounds();
    [(start, end.saturating_sub(start))]
}

#[cfg(not(target_os = "none"))]
pub fn protected_runtime_ranges() -> [(usize, usize); 8] {
    // Hosted unit tests do not link `kernel/kernel.ld`; return exact 1-byte
    // entry guards so tests verify self-protection without oversized spans.
    [
        (breakpoint_dispatch as *const () as usize, 1),
        (breakpoint_dispatch_value as *const () as usize, 1),
        (dispatch_from_table as *const () as usize, 1),
        (patch_table_get as *const () as usize, 1),
        (kpatch_handler_return as *const () as usize, 1),
        (install_int3_detour as *const () as usize, 1),
        (restore_original_byte_inner as *const () as usize, 1),
        (has_active_patches as *const () as usize, 1),
    ]
}

/// Serialize patch registration to prevent duplicate-target races.
static PATCH_REG_LOCK: Mutex<()> = Mutex::new(());
/// Serialize text patching to prevent concurrent page-permission conflicts.
static TEXT_PATCH_LOCK: Mutex<()> = Mutex::new(());
/// Serialize enable/disable/unload transactions and anti-rollback epoch updates
/// across `kpatch_enable`, `kpatch_disable`, `kpatch_unload`,
/// `sys_kpatch_enable_all`, and `sys_kpatch_disable_all` so batch enable/disable
/// operations (including rollback) execute as serializable transactions and
/// `MIN_PATCH_EPOCH` is only published after an `enable_all` batch succeeds.
///
/// Lock hierarchy: `EPOCH_TX_LOCK` -> `PATCH_REG_LOCK` / `TEXT_PATCH_LOCK` -> `KPROBE_ADMIN_LOCK`.
static EPOCH_TX_LOCK: Mutex<()> = Mutex::new(());

/// Per-slot dependency metadata, parallel to PATCH_TABLE.
///
/// Replaced `static mut` with `Mutex` to eliminate undefined behavior
/// from unsynchronized mutable access.  All reads and writes are serialized by
/// both `PATCH_REG_LOCK` (for the patch lifecycle) and this inner `Mutex` (for
/// memory safety).  The double-lock is acceptable because `PATCH_META_TABLE` is
/// only accessed in cold registration/unload/dependency-check paths.
static PATCH_META_TABLE: Mutex<[Option<PatchMeta>; MAX_PATCHES]> = Mutex::new([None; MAX_PATCHES]);
static RETIRED_EXEC: Mutex<[Option<RetiredExec>; MAX_RETIRED_EXEC]> =
    Mutex::new([None; MAX_RETIRED_EXEC]);

/// Place an executable region in the never-reused quarantine.  This is the
/// safety backstop for handlers that do not call `kpatch_handler_return` (or
/// call it too late): an in-flight CPU can continue executing valid bytes even
/// after the slot is cleared and reused.
fn quarantine_exec(addr: usize, len: usize) -> bool {
    if addr == 0 || len == 0 {
        return true;
    }
    let mut retired = RETIRED_EXEC.lock();
    if retired
        .iter()
        .flatten()
        .any(|entry| entry.addr == addr && entry.len == len)
    {
        return true;
    }
    if let Some(slot) = retired.iter_mut().find(|entry| entry.is_none()) {
        *slot = Some(RetiredExec { addr, len });
        true
    } else {
        false
    }
}

fn init_patch_table() -> &'static [PatchSlot] {
    let mut v = Vec::with_capacity(MAX_PATCHES);
    for _ in 0..MAX_PATCHES {
        v.push(PatchSlot::new());
    }
    Box::leak(v.into_boxed_slice())
}

#[inline]
fn patch_table() -> &'static [PatchSlot] {
    #[cfg(test)]
    if let Some(table) = tests::HOSTED_TABLE.get() {
        return table;
    }
    PATCH_TABLE.call_once(init_patch_table);
    PATCH_TABLE.get().copied().unwrap_or(&[])
}

#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
fn patch_table_get() -> Option<&'static [PatchSlot]> {
    #[cfg(test)]
    if let Some(table) = tests::HOSTED_TABLE.get() {
        return Some(table);
    }
    PATCH_TABLE.get().copied()
}

fn find_slot_index_by_id_locked(
    table: &'static [PatchSlot],
    id: u64,
) -> Option<(usize, &'static PatchSlot)> {
    for (idx, slot) in table.iter().enumerate() {
        let st = PatchState::from_u8(slot.state.load(Ordering::Acquire));
        if !matches!(st, PatchState::Empty | PatchState::Retired)
            && slot.id.load(Ordering::Acquire) == id
        {
            return Some((idx, slot));
        }
    }
    None
}

/// Query current state for a loaded patch id.
pub fn patch_state(id: u64) -> Option<PatchState> {
    ops().ok()?;
    let table = patch_table();
    let _guard = PATCH_REG_LOCK.lock();
    find_slot_index_by_id_locked(table, id)
        .map(|(_, s)| PatchState::from_u8(s.state.load(Ordering::Acquire)))
}

// ============================================================================
// Dependency enforcement
// ============================================================================

/// Check prerequisites under PATCH_REG_LOCK. Batch preflight runs before the
/// prerequisites are enabled. An epoch advance also requires the entire chain
/// to be re-signed at or above the new floor so it can be enabled again.
fn check_dependencies_locked(
    table: &[PatchSlot],
    slot_index: usize,
    new_floor: Option<u64>,
    require_enabled: bool,
) -> Result<(), Errno> {
    let meta_table = PATCH_META_TABLE.lock();
    // Bound the walk by MAX_PATCHES even for shared prerequisites or cycles.
    let mut seen = [false; MAX_PATCHES];
    let mut pending = [0usize; MAX_PATCHES];
    seen[slot_index] = true;
    pending[0] = slot_index;
    let mut len = 1;
    while len != 0 {
        len -= 1;
        #[cfg(test)]
        tests::DEPENDENCY_VISITS.set(tests::DEPENDENCY_VISITS.get() + 1);
        let meta = meta_table[pending[len]].as_ref().ok_or(Errno::EINVAL)?;
        for uid in meta.deps.iter().take(meta.dep_count as usize) {
            let idx = meta_table
                .iter()
                .position(|entry| entry.as_ref().is_some_and(|m| ct_eq(&m.patch_uid, uid)))
                .ok_or(Errno::ENOENT)?;
            let dep = &table[idx];
            let state = PatchState::from_u8(dep.state.load(Ordering::Acquire));
            if matches!(state, PatchState::Empty | PatchState::Retired) {
                return Err(Errno::ENOENT);
            }
            if require_enabled && state != PatchState::Enabled {
                return Err(Errno::EBUSY);
            }
            if let Some(floor) = new_floor {
                if dep.patch_epoch.load(Ordering::Acquire) < floor {
                    return Err(Errno::EINVAL);
                }
                if !seen[idx] {
                    seen[idx] = true;
                    pending[len] = idx;
                    len += 1;
                }
            }
        }
    }
    Ok(())
}

/// Successful dependency walks for one preflight under PATCH_REG_LOCK.
/// The lock fixes slot identities, metadata, epochs and prerequisite presence.
/// Only preflight can reuse these walks: it does not require enabled dependencies.
struct BatchClosureChecks<'a> {
    ids: &'a [u64],
    floor: u64,
    checked: u64,
}

/// Verify that advancing the anti-rollback floor to `new_floor` does not strand
/// `candidate_slot` or any active/planned patch whose own epoch is `>= new_floor`
/// by leaving a direct or transitive prerequisite below `new_floor`.
///
/// Caller MUST hold `PATCH_REG_LOCK`.
fn check_epoch_advance_closure_locked(
    table: &[PatchSlot],
    candidate_slot: usize,
    new_floor: u64,
    batch: Option<&mut BatchClosureChecks<'_>>,
) -> Result<(), Errno> {
    let mut checked = batch
        .as_ref()
        .filter(|b| b.floor == new_floor)
        .map_or(0, |b| b.checked);
    let candidate_bit = 1u64 << candidate_slot;
    if checked & candidate_bit == 0 {
        check_dependencies_locked(table, candidate_slot, Some(new_floor), batch.is_none())?;
        checked |= candidate_bit;
    }
    for (idx, slot) in table.iter().enumerate() {
        let bit = 1u64 << idx;
        if checked & bit != 0 {
            continue;
        }
        // Re-evaluate scope for unchecked slots, including ones previously
        // skipped during a panic-time transition through Disabling.
        let st = PatchState::from_u8(slot.state.load(Ordering::Acquire));
        let in_scope = matches!(st, PatchState::Enabled | PatchState::Enabling)
            || batch.as_ref().is_some_and(|b| {
                !matches!(
                    st,
                    PatchState::Empty | PatchState::Retired | PatchState::Failed
                ) && b.ids.contains(&slot.id.load(Ordering::Acquire))
            });
        if in_scope && slot.patch_epoch.load(Ordering::Acquire) >= new_floor {
            check_dependencies_locked(table, idx, Some(new_floor), false)?;
            checked |= bit;
        }
    }
    if let Some(batch) = batch {
        batch.floor = new_floor;
        batch.checked = checked;
    }
    Ok(())
}

/// Verify that no active (`Enabled`/`Enabling`/`Disabling`) patch depends on
/// `slot_index` in the given tables.
fn check_no_dependents_in_tables(
    table: &[PatchSlot],
    meta_table: &[Option<PatchMeta>],
    slot_index: usize,
) -> Result<(), Errno> {
    let meta = match meta_table.get(slot_index).copied().flatten() {
        Some(m) => m,
        None => return Err(Errno::EINVAL),
    };
    let patch_uid = meta.patch_uid;

    for (other_idx, other_slot) in table.iter().enumerate() {
        if other_idx == slot_index {
            continue;
        }

        let st = PatchState::from_u8(other_slot.state.load(Ordering::Acquire));
        // Keep prerequisites enabled until every dependent has finished
        // restoring its original byte, syncing all cores, and moving to `Disabled`.
        if !st.is_bp_active() {
            continue;
        }

        let other_meta = match meta_table.get(other_idx).copied().flatten() {
            Some(m) => m,
            None => continue,
        };

        let dep_count = other_meta.dep_count as usize;
        for dep_uid in other_meta.deps.iter().take(dep_count) {
            if ct_eq(dep_uid, &patch_uid) {
                return Err(Errno::EBUSY);
            }
        }
    }

    Ok(())
}

/// Verify that no active (`Enabled`/`Enabling`/`Disabling`) patch depends on
/// the patch at `slot_index`.
///
/// Returns `EBUSY` if any patch whose `#BP` detour may still be armed lists
/// this patch's UID as a dependency.
///
/// Caller MUST hold `PATCH_REG_LOCK`.
fn check_no_dependents_locked(table: &'static [PatchSlot], slot_index: usize) -> Result<(), Errno> {
    let meta_table = PATCH_META_TABLE.lock();
    check_no_dependents_in_tables(table, &*meta_table, slot_index)
}

// ============================================================================
// Topological ordering for batch enable/disable
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct PatchTopoNode {
    id: u64,
    meta: PatchMeta,
    is_enabled: bool,
    patch_epoch: u64,
    advance_epoch: bool,
}

/// Only active patches participate in disable ordering. Inactive patches may
/// legitimately reference prerequisites that have already been unloaded.
///
/// Take the snapshot under `PATCH_REG_LOCK`, then release it before sorting
/// and logging. The caller holds `EPOCH_TX_LOCK` to prevent unload and reuse.
fn collect_patch_nodes(
    table: &[PatchSlot],
    enabled_only: bool,
) -> Result<Vec<PatchTopoNode>, Errno> {
    let _reg = PATCH_REG_LOCK.lock();
    let meta_table = PATCH_META_TABLE.lock();
    let mut nodes = Vec::new();
    nodes
        .try_reserve_exact(table.len().min(MAX_PATCHES))
        .map_err(|_| Errno::ENOMEM)?;
    for (slot_index, slot) in table.iter().enumerate() {
        let st = PatchState::from_u8(slot.state.load(Ordering::Acquire));
        if st == PatchState::Empty || (enabled_only && st != PatchState::Enabled) {
            continue;
        }
        if matches!(
            st,
            PatchState::Loading | PatchState::Enabling | PatchState::Disabling
        ) {
            return Err(Errno::EBUSY);
        }
        if matches!(st, PatchState::Failed | PatchState::Retired) {
            continue; // Skip failed patches — they cannot participate in batch ops.
        }
        // Treat missing metadata on a non-empty, non-failed slot as an
        // internal consistency error rather than silently skipping it.  A slot that
        // is Registered/Enabled/Disabled MUST have associated PatchMeta.
        let meta = match meta_table.get(slot_index).copied().flatten() {
            Some(m) => m,
            None => return Err(Errno::EINVAL),
        };
        let id = slot.id.load(Ordering::Acquire);
        nodes.push(PatchTopoNode {
            id,
            meta,
            is_enabled: st == PatchState::Enabled,
            patch_epoch: slot.patch_epoch.load(Ordering::Acquire),
            advance_epoch: slot.advance_epoch.load(Ordering::Acquire) != 0,
        });
    }
    Ok(nodes)
}

/// Kahn topological sort prioritizing epoch-compatible enable order among
/// ready nodes:
/// 1. Already-enabled patches (no-op that may unlock dependents),
/// 2. Non-advancing patches (never raise `MIN_PATCH_EPOCH`),
/// 3. Advancing patches ordered by lowest `patch_epoch` first.
fn topo_sort_nodes(nodes: &[PatchTopoNode]) -> Result<Vec<&PatchTopoNode>, Errno> {
    let n = nodes.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if n > MAX_PATCHES {
        return Err(Errno::EINVAL);
    }

    // Fixed-size stack adjacency structures bounded by MAX_PATCHES (= 64) so
    // sorting never performs infallible heap allocations mid-batch.
    let mut unresolved = [false; MAX_PATCHES];
    let mut indegree = [0u16; MAX_PATCHES];
    let mut dependents = [0u64; MAX_PATCHES];

    for (i, node) in nodes.iter().enumerate() {
        let dep_count = node.meta.dep_count as usize;
        for dep_uid in node.meta.deps.iter().take(dep_count) {
            let Some(dep_idx) = nodes
                .iter()
                .position(|other| ct_eq(&other.meta.patch_uid, dep_uid))
            else {
                unresolved[i] = true;
                continue;
            };
            let bit = 1u64 << i;
            if (dependents[dep_idx] & bit) == 0 {
                dependents[dep_idx] |= bit;
                indegree[i] = indegree[i].checked_add(1).ok_or(Errno::EINVAL)?;
            }
        }
    }

    let priority_key = |i: usize| -> (u8, u64, u64) {
        let node = &nodes[i];
        if node.is_enabled {
            (0, 0, node.id)
        } else if !node.advance_epoch {
            (1, node.patch_epoch, node.id)
        } else {
            (2, node.patch_epoch, node.id)
        }
    };

    // Kahn's algorithm: repeatedly pick the highest-priority zero-indegree node.
    let mut processed = [false; MAX_PATCHES];
    let mut order = Vec::new();
    order.try_reserve_exact(n).map_err(|_| Errno::ENOMEM)?;

    for _ in 0..n {
        let next = (0..n)
            .filter(|&i| !processed[i] && indegree[i] == 0)
            .min_by_key(|&i| priority_key(i));
        let i = next.ok_or(Errno::EINVAL)?; // Cycle detected
        processed[i] = true;
        // Propagate missing UIDs to all descendants without masking cycles.
        if unresolved[i] {
            if nodes[i].is_enabled {
                return Err(Errno::ENOENT);
            }
            klog!(
                Warn,
                "livepatch: skipping id={} (missing dependency)",
                nodes[i].id
            );
        } else {
            order.push(&nodes[i]);
        }
        let mut mask = dependents[i];
        while mask != 0 {
            let child = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            unresolved[child] |= unresolved[i];
            indegree[child] = indegree[child].saturating_sub(1);
        }
    }

    Ok(order)
}

/// Enable eligible patches in dependency order. Skip unresolved chains and
/// unrelated patches below the epoch floor.
///
/// Patches that are already `Enabled` are skipped.  On failure, all patches
/// enabled by this batch are rolled back (disabled) in reverse order.
///
/// Returns `EPERM` if the caller is not privileged.
pub fn sys_kpatch_enable_all() -> i64 {
    match do_sys_kpatch_enable_all() {
        Ok(()) => 0,
        Err(e) => e.as_i64(),
    }
}

/// Advance a projected anti-rollback floor one step in topological enable order.
///
/// Each patch is checked against the floor active at its turn before its own
/// `advance_epoch` flag raises the floor for subsequent patches.
#[inline]
fn step_projected_epoch_floor(
    projected_floor: &mut u64,
    patch_epoch: u64,
    advance_epoch: bool,
) -> Result<(), Errno> {
    if patch_epoch < *projected_floor {
        return Err(Errno::EACCES);
    }
    if advance_epoch {
        *projected_floor = (*projected_floor).max(patch_epoch);
    }
    Ok(())
}

fn do_sys_kpatch_enable_all() -> Result<(), Errno> {
    let ops = ops()?;
    let table = patch_table();

    if !ops.is_privileged() {
        return Err(Errno::EPERM);
    }

    // Serialize the entire batch against standalone `kpatch_enable` and other
    // `enable_all` calls so `MIN_PATCH_EPOCH` is only published after every
    // patch in the batch succeeds.
    let _epoch_tx = EPOCH_TX_LOCK.lock();

    // Preflight state, LSM authorization, and sequential anti-rollback floor
    // in topological order before mutating any kernel text or advancing
    // `MIN_PATCH_EPOCH`. Fixed-capacity stack arrays guarantee zero heap
    // allocation during mutation and rollback.
    let mut to_enable = [0u64; MAX_PATCHES];
    let mut to_enable_len = 0usize;
    let initial_floor = MIN_PATCH_EPOCH.load(Ordering::Acquire);
    {
        let nodes = collect_patch_nodes(table, false)?;
        let order = topo_sort_nodes(&nodes)?;
        // Propagate prerequisite requirements backward from eligible nodes
        // (`is_enabled || patch_epoch >= initial_floor`) so wholly stale chains
        // are skipped while stale prerequisites of eligible patches still fail.
        let mut needed = [false; MAX_PATCHES];
        for pos in (0..order.len()).rev() {
            let node = order[pos];
            if needed[pos] || node.is_enabled || node.patch_epoch >= initial_floor {
                needed[pos] = true;
                for dep_uid in node.meta.deps.iter().take(node.meta.dep_count as usize) {
                    if let Some(dep_pos) = order[..pos]
                        .iter()
                        .position(|other| ct_eq(&other.meta.patch_uid, dep_uid))
                    {
                        needed[dep_pos] = true;
                    }
                }
            }
        }
        let _reg = PATCH_REG_LOCK.lock();
        let mut projected_floor = initial_floor;
        let mut advancing_slots = [0usize; MAX_PATCHES];
        let mut advancing_floors = [0u64; MAX_PATCHES];
        let mut advancing_len = 0usize;
        for (pos, node) in order.iter().enumerate() {
            if node.is_enabled {
                continue;
            }
            if node.patch_epoch < projected_floor && !needed[pos] {
                continue;
            }
            if node.advance_epoch {
                let (index, _) =
                    find_slot_index_by_id_locked(table, node.id).ok_or(Errno::ENOENT)?;
                let target_floor = projected_floor.max(node.patch_epoch);
                check_dependencies_locked(table, index, Some(target_floor), false)?;
                advancing_slots[advancing_len] = index;
                advancing_floors[advancing_len] = target_floor;
                advancing_len += 1;
            } else if projected_floor > 0 {
                let (index, _) =
                    find_slot_index_by_id_locked(table, node.id).ok_or(Errno::ENOENT)?;
                check_dependencies_locked(table, index, Some(projected_floor), false)?;
            }
            step_projected_epoch_floor(&mut projected_floor, node.patch_epoch, node.advance_epoch)?;
            to_enable[to_enable_len] = node.id;
            to_enable_len += 1;
        }
        // Verify that any epoch advance in this batch does not strand any
        // already-enabled or batch-planned patch whose own epoch meets the new floor.
        let mut checks = BatchClosureChecks {
            ids: &to_enable[..to_enable_len],
            floor: initial_floor,
            checked: 0,
        };
        for i in 0..advancing_len {
            check_epoch_advance_closure_locked(
                table,
                advancing_slots[i],
                advancing_floors[i],
                Some(&mut checks),
            )?;
        }
    }
    for &id in &to_enable[..to_enable_len] {
        ops.check_lsm_kpatch_enable(id)?;
    }

    let mut enabled_by_batch = [0u64; MAX_PATCHES];
    let mut enabled_len = 0usize;
    let mut batch_floor = initial_floor;

    for &id in &to_enable[..to_enable_len] {
        // Recheck state — another thread could have changed it.
        let st = match patch_state(id) {
            Some(s) => s,
            None => {
                // Patch disappeared (unloaded concurrently); rollback and fail.
                rollback_batch(&enabled_by_batch[..enabled_len], table);
                return Err(Errno::ENOENT);
            }
        };

        if st == PatchState::Enabled {
            continue; // Already enabled — skip.
        }
        if !matches!(st, PatchState::Registered | PatchState::Disabled) {
            // Not in an enable-able state — rollback and fail.
            rollback_batch(&enabled_by_batch[..enabled_len], table);
            return Err(Errno::EBUSY);
        }

        if let Err(e) = ops.check_lsm_kpatch_enable(id) {
            rollback_batch(&enabled_by_batch[..enabled_len], table);
            return Err(e);
        }
        if let Err(e) =
            kpatch_enable_inner(id, EnableEpochPolicy::DeferredInBatch(&mut batch_floor))
        {
            rollback_batch(&enabled_by_batch[..enabled_len], table);
            return Err(e);
        }
        enabled_by_batch[enabled_len] = id;
        enabled_len += 1;
    }

    // All patches in the batch are enabled; atomically publish the deferred
    // anti-rollback floor before releasing `EPOCH_TX_LOCK`.
    if batch_floor > MIN_PATCH_EPOCH.load(Ordering::Acquire) {
        let _text_guard = TEXT_PATCH_LOCK.lock();
        let _ = MIN_PATCH_EPOCH.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            Some(cur.max(batch_floor))
        });
    }

    Ok(())
}

/// Disable all enabled patches in reverse topological dependency order.
///
/// Patches that are not `Enabled` are skipped.  On failure, all patches
/// disabled by this batch are re-enabled in reverse order.
///
/// Returns `EPERM` if the caller is not privileged.
pub fn sys_kpatch_disable_all() -> i64 {
    match do_sys_kpatch_disable_all() {
        Ok(()) => 0,
        Err(e) => e.as_i64(),
    }
}

fn do_sys_kpatch_disable_all() -> Result<(), Errno> {
    let ops = ops()?;
    let table = patch_table();

    if !ops.is_privileged() {
        return Err(Errno::EPERM);
    }

    // Serialize disable-all with enable-all and standalone enable/disable
    // transitions from before the snapshot through completion or rollback.
    let _epoch_tx = EPOCH_TX_LOCK.lock();

    let mut to_disable = [0u64; MAX_PATCHES];
    let mut to_disable_len = 0usize;
    {
        let nodes = collect_patch_nodes(table, true)?;
        let order = topo_sort_nodes(&nodes)?;
        for node in order.into_iter().rev() {
            to_disable[to_disable_len] = node.id;
            to_disable_len += 1;
        }
    }

    // Preflight every currently enabled patch's LSM authorization before
    // modifying any kernel text so an LSM denial on a root patch never
    // leaves leaf patches disabled.
    for &id in &to_disable[..to_disable_len] {
        ops.check_lsm_kpatch_disable(id)?;
    }

    let mut disabled_by_batch = [0u64; MAX_PATCHES];
    let mut disabled_len = 0usize;

    // Disable in reverse topological order (leaves first, roots last).
    for &id in &to_disable[..to_disable_len] {
        let st = match patch_state(id) {
            Some(s) => s,
            None => {
                reenable_batch(&disabled_by_batch[..disabled_len]);
                return Err(Errno::ENOENT);
            }
        };

        if st != PatchState::Enabled {
            continue; // Not enabled — skip.
        }

        if let Err(e) = ops.check_lsm_kpatch_disable(id) {
            reenable_batch(&disabled_by_batch[..disabled_len]);
            return Err(e);
        }
        if let Err(e) = kpatch_disable_inner(id) {
            reenable_batch(&disabled_by_batch[..disabled_len]);
            return Err(e);
        }
        disabled_by_batch[disabled_len] = id;
        disabled_len += 1;
    }

    Ok(())
}

/// Rollback helper: disable patches enabled by a failed enable-all batch.
///
/// If an advancing patch fails to disable and remains `Enabled`, reconciles
/// `MIN_PATCH_EPOCH` with its epoch so the global floor never lags behind an
/// active advancing patch.
///
/// Caller must already hold `EPOCH_TX_LOCK`.
fn rollback_batch(enabled_ids: &[u64], table: &'static [PatchSlot]) {
    let mut surviving_floor = 0u64;
    for &id in enabled_ids.iter().rev() {
        if let Err(err) = kpatch_disable_inner(id) {
            klog!(
                Error,
                "livepatch: batch enable rollback failed for id={} err={:?}",
                id,
                err
            );
            let _reg = PATCH_REG_LOCK.lock();
            if let Some((_, slot)) = find_slot_index_by_id_locked(table, id) {
                let st = PatchState::from_u8(slot.state.load(Ordering::Acquire));
                if st == PatchState::Enabled && slot.advance_epoch.load(Ordering::Acquire) != 0 {
                    surviving_floor = surviving_floor.max(slot.patch_epoch.load(Ordering::Acquire));
                }
            }
        }
    }
    if surviving_floor > MIN_PATCH_EPOCH.load(Ordering::Acquire) {
        let _text_guard = TEXT_PATCH_LOCK.lock();
        let _ = MIN_PATCH_EPOCH.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            Some(cur.max(surviving_floor))
        });
    }
}

/// Rollback helper: re-enable patches disabled by a failed disable-all batch.
///
/// Restores previously-enabled patches without lowering `MIN_PATCH_EPOCH`,
/// even if a later-enabled patch already raised the anti-rollback floor above
/// an earlier patch's epoch.
fn reenable_batch(disabled_ids: &[u64]) {
    for &id in disabled_ids.iter().rev() {
        if let Err(err) = kpatch_enable_inner(id, EnableEpochPolicy::DisableRollback) {
            klog!(
                Error,
                "livepatch: batch disable rollback re-enable failed for id={} err={:?}",
                id,
                err
            );
        }
    }
}

// ============================================================================
// Panic/fault rollback policy
// ============================================================================

/// Read the Time Stamp Counter (RDTSC) for timestamp tracking.
///
/// Returns TSC ticks since CPU reset. This is a monotonic counter on modern x86_64
/// CPUs with invariant TSC. Used for panic-time rollback window calculation.
#[inline]
fn read_tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        let low: u32;
        let high: u32;
        // SAFETY: RDTSC is a safe instruction on x86_64.
        unsafe {
            core::arch::asm!(
                "rdtsc",
                out("eax") low,
                out("edx") high,
                options(nomem, nostack, preserves_flags)
            );
        }
        ((high as u64) << 32) | (low as u64)
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Best-effort rollback of patches enabled within the last `max_age_ticks` TSC ticks.
///
/// Intended for fault/panic paths:
/// - Does not allocate.
/// - Uses `try_lock()` to avoid deadlocking if patching is already in progress.
/// - Skips cross-core sync to avoid hanging while other CPUs may be wedged.
///
/// # Arguments
///
/// * `max_age_ticks` - Maximum TSC tick age for rollback eligibility.
///   For ~60s window at 2GHz: 120_000_000_000 (120 billion ticks).
///
/// # Returns
///
/// Number of patches successfully disabled. Zero if lock acquisition failed
/// or no recent patches needed rollback.
///
/// # Safety Note
///
/// Caller must ensure this is called from a fault/panic context where
/// skipping cross-core TLB/icache sync is acceptable. Without sync_cores(),
/// other CPUs may retain stale INT3 in their instruction caches.
///
/// **Stale INT3 behavior**: If another CPU executes a stale INT3 after rollback,
/// `breakpoint_dispatch()` will not find an active patch and won't rewrite RIP.
/// Execution continues at RIP (after INT3), potentially causing a crash.
/// This is acceptable only if the system is halting or other CPUs are stopped.
///
/// **Best-effort guarantee**: Rollback is opportunistic due to try_lock().
/// It can be suppressed when TEXT_PATCH_LOCK is held during panic.
pub fn rollback_recent_patches(max_age_ticks: u64) -> usize {
    let table = match patch_table_get() {
        Some(t) => t,
        None => return 0,
    };

    let ops = match ops() {
        Ok(ops) => ops,
        Err(_) => return 0,
    };

    // Panic-safety: never spin waiting for the text patch lock.
    // If another thread holds it, we're likely in a deadlock-prone situation.
    let Some(_guard) = TEXT_PATCH_LOCK.try_lock() else {
        return 0;
    };

    // Read TSC AFTER acquiring lock to avoid race where a patch is enabled
    // between reading TSC and acquiring lock. This prevents TSC skew from
    // causing recently-enabled patches to appear "ancient" and skip rollback.
    let now = read_tsc();

    let mut rolled_back = 0usize;

    for slot in table.iter() {
        let st = PatchState::from_u8(slot.state.load(Ordering::Acquire));
        if st != PatchState::Enabled {
            continue;
        }

        let enabled_at = slot.enabled_tsc.load(Ordering::Acquire);
        if enabled_at == 0 {
            // Never recorded enable time (legacy or edge case); skip.
            continue;
        }

        // Calculate age with wrapping subtraction (TSC never resets during uptime).
        let age = now.wrapping_sub(enabled_at);
        if age > max_age_ticks {
            // Patch has been enabled too long; it's not a rollback candidate.
            continue;
        }

        // Atomically transition to Disabling to claim ownership.
        if slot
            .state
            .compare_exchange(
                PatchState::Enabled as u8,
                PatchState::Disabling as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            continue;
        }

        // Attempt to restore the original byte (panic-safe path, no sync_cores).
        // SAFETY: We hold TEXT_PATCH_LOCK and have transitioned state.
        // Keep `slot.state == PatchState::Disabling` (`is_bp_active() == true`)
        // because peer CPUs were not IPI-synchronized: any peer CPU that already
        // fetched `INT3` will still redirect safely instead of resuming at
        // `target + 1`. Clearing `enabled_tsc` prevents double rollback.
        match unsafe { restore_original_byte_inner(slot, ops, false) } {
            Ok(()) => {
                slot.enabled_tsc.store(0, Ordering::Release);
                rolled_back += 1;
            }
            Err(_) => {
                // Restore to Enabled state so INT3 dispatch continues to work.
                slot.state
                    .store(PatchState::Enabled as u8, Ordering::Release);
            }
        }
    }

    rolled_back
}

// ============================================================================
// Signature verification (SHA-256 + ECDSA P-256)
// ============================================================================

// Trusted public keys for livepatch signature verification.
//
// SECURITY: These are SEC1 uncompressed format (65 bytes: 0x04 || X || Y).
// Populate with real keys at build time from kernel configuration.
// All-zero placeholders are rejected at runtime (fail-closed).
// Multiple keys supported for key rotation scenarios.
//
// Build-time assertion ensures insecure-ecdsa-stub is only used in tests.
#[cfg(all(feature = "insecure-ecdsa-stub", not(test)))]
compile_error!(
    "SECURITY: `insecure-ecdsa-stub` feature must only be enabled in test builds. \
     Remove this feature flag from production Cargo.toml to enable real ECDSA verification."
);

/// Production signature verifier: SHA-256 integrity + ECDSA P-256 authenticity.
///
/// This function performs:
/// 1. Integrity check: Verifies patch_data matches the SHA-256 hash in the header.
/// 2. Authenticity check: Verifies canonical low-S ECDSA-P256(SHA-256(header||patch_data)).
///
/// The verification is KAT-gated: signature checks are disabled until the FIPS
/// Known Answer Test passes (see `ecdsa_p256::ensure_kat()`).
#[cfg(not(feature = "insecure-ecdsa-stub"))]
fn verify_patch_authenticity(img: &PatchImage<'_>) -> Result<(), Errno> {
    verify_patch_authenticity_with_keys(img, TRUSTED_P256_PUBKEYS_UNCOMPRESSED)
}

#[cfg(not(feature = "insecure-ecdsa-stub"))]
fn verify_patch_authenticity_with_keys(
    img: &PatchImage<'_>,
    trusted_keys: &[[u8; 65]],
) -> Result<(), Errno> {
    // SECURITY (FIPS fail-closed): Refuse livepatch verification whenever
    // FIPS policy disallows SHA-256 or ECDSA P-256 (e.g. FipsState::Failed).
    if !crypto::fips::is_sha256_permitted() || !crypto::fips::is_ecdsa_p256_permitted() {
        return Err(Errno::ENOSYS);
    }

    // SECURITY: Fail-closed if all trusted public keys are all-zero placeholders.
    if trusted_keys.iter().all(|k| k.iter().all(|&b| b == 0)) {
        return Err(Errno::ENOSYS);
    }

    // 1) Integrity check: Verify patch_data matches the SHA-256 hash in the header.
    let data_hash = sha256::sha256(img.patch_data);
    if !ct_eq(&data_hash, &img.header.patch_data_sha256) {
        return Err(Errno::EACCES);
    }

    // 2) Authenticity check: Verify ECDSA signature over header||patch_data.
    // The signature covers the concatenation of header and patch_data, prehashed with SHA-256.
    let mut h = sha256::Sha256::new();
    h.update(img.raw_header);
    h.update(img.patch_data);
    let digest = h.finalize();

    // Verify against any trusted public key (key rotation support + low-S enforcement).
    match ecdsa_p256::verify_prehash_any(trusted_keys, &digest, img.signature) {
        Ok(()) => Ok(()),
        // Invalid signature = access denied (cryptographic verification failed).
        Err(ecdsa_p256::VerifyError::SignatureInvalid)
        | Err(ecdsa_p256::VerifyError::InvalidSignature) => Err(Errno::EACCES),
        // KAT failure / no trusted keys = crypto subsystem unavailable.
        Err(ecdsa_p256::VerifyError::KatFailed)
        | Err(ecdsa_p256::VerifyError::NoTrustedPublicKeys)
        | Err(ecdsa_p256::VerifyError::InvalidPublicKey) => Err(Errno::ENOSYS),
    }
}

/// Insecure development-only verifier. Never enable in production.
#[cfg(feature = "insecure-ecdsa-stub")]
fn verify_patch_authenticity(img: &PatchImage<'_>) -> Result<(), Errno> {
    if !crypto::fips::is_sha256_permitted() || !crypto::fips::is_ecdsa_p256_permitted() {
        return Err(Errno::ENOSYS);
    }
    // Refuse to run with an unconfigured (all-zero) public key.
    if TRUSTED_P256_PUBKEYS_UNCOMPRESSED
        .iter()
        .all(|k| k.iter().all(|&b| b == 0))
    {
        return Err(Errno::ENOSYS);
    }

    // 1) Integrity check: header carries patch_data sha256.
    let data_hash = sha256::sha256(img.patch_data);
    if !ct_eq(&data_hash, &img.header.patch_data_sha256) {
        return Err(Errno::EACCES);
    }

    // 2) Authenticity check: signature over header||patch_data.
    let mut h = sha256::Sha256::new();
    h.update(img.raw_header);
    h.update(img.patch_data);
    let digest = h.finalize();

    #[allow(deprecated)]
    if !verify_ecdsa_p256_sha256_stub(
        &TRUSTED_P256_PUBKEYS_UNCOMPRESSED[0],
        &digest,
        img.signature,
    ) {
        return Err(Errno::EACCES);
    }

    Ok(())
}

/// STUB verifier for ECDSA-P256(SHA-256).
///
/// SECURITY: This is NOT real ECDSA verification and is **not secure**.
/// Replace with a constant-time big-int P-256 verifier before production use.
#[cfg(feature = "insecure-ecdsa-stub")]
#[deprecated(note = "SECURITY: insecure signature stub; do not enable in production")]
fn verify_ecdsa_p256_sha256_stub(
    _pubkey_uncompressed: &[u8; 65],
    digest: &[u8; 32],
    sig_rs: &[u8; 64],
) -> bool {
    // Accept only if r == digest and s == digest (placeholder check).
    ct_eq(&sig_rs[0..32], digest) && ct_eq(&sig_rs[32..64], digest)
}

// ============================================================================
// Public API: register / enable / disable
// ============================================================================

#[derive(Debug)]
struct LoadedPatch {
    target: usize,
    handler: usize,
    exec_addr: usize,
    exec_len: usize,
    /// Dependency metadata extracted from the ZLPM image.
    meta: PatchMeta,
    patch_epoch: u64,
    advance_epoch: bool,
}

fn validate_build_and_epoch(
    hdr: &PatchHeader,
    expected_build_id: &[u8; 32],
    min_epoch: u64,
) -> Result<(), Errno> {
    // Fail closed: livepatch targets raw kernel text offsets/addresses, so
    // every loaded patch must be a ZLP3 image bound to a non-zero build ID
    // matching this exact kernel image. All-zero never means "skip check".
    if !build_id_is_non_zero(expected_build_id) {
        return Err(Errno::EINVAL);
    }
    if !hdr.is_v3 {
        return Err(Errno::EINVAL);
    }
    if !build_id_is_non_zero(&hdr.kernel_build_id)
        || !ct_eq(&hdr.kernel_build_id, expected_build_id)
    {
        return Err(Errno::EINVAL);
    }
    if hdr.patch_epoch < min_epoch {
        return Err(Errno::EACCES);
    }
    Ok(())
}

fn resolve_text_address(raw: u64, is_relative: bool, text_base: usize) -> Result<usize, Errno> {
    if is_relative {
        let off = usize::try_from(raw).map_err(|_| Errno::EINVAL)?;
        text_base.checked_add(off).ok_or(Errno::EINVAL)
    } else {
        if raw == 0 || !is_kernel_canonical_u64(raw) {
            return Err(Errno::EINVAL);
        }
        usize::try_from(raw).map_err(|_| Errno::EINVAL)
    }
}

fn load_patch_from_bytes(patch_bytes: &[u8]) -> Result<LoadedPatch, Errno> {
    // Enforce MAX_PATCH_BYTES for all callers (not just syscall path).
    if patch_bytes.len() > MAX_PATCH_BYTES {
        return Err(Errno::E2BIG);
    }

    let img = PatchImage::parse(patch_bytes)?;
    verify_patch_authenticity(&img)?;
    validate_build_and_epoch(
        &img.header,
        &KERNEL_BUILD_ID,
        MIN_PATCH_EPOCH.load(Ordering::Acquire),
    )?;

    let (text_base, _) = kernel_text_bounds();
    let rel_target = (img.header.flags & PATCH_FLAG_REL_TARGET) != 0;
    let rel_handler = (img.header.flags & PATCH_FLAG_REL_HANDLER) != 0;

    // Target must be within the kernel .text section and pass kernel blacklist checks.
    let target = resolve_text_address(img.header.target_addr, rel_target, text_base)?;
    validate_patch_target(target)?;
    let ops = ops()?;
    ops.validate_target(target)?;

    // Extract dependency metadata from the ZLPM image.
    // handler_offset is the byte offset past the dep table within patch_data.
    let (meta, handler_offset) = extract_patch_meta(&img)?;

    let mut exec_addr = 0usize;
    let mut exec_len = 0usize;

    let handler = if img.header.handler_addr != 0 {
        // Explicit handler must be within the kernel.text section.
        let h = resolve_text_address(img.header.handler_addr, rel_handler, text_base)?;
        if !is_in_kernel_text(h) {
            return Err(Errno::EINVAL);
        }
        h
    } else {
        if rel_handler {
            return Err(Errno::EINVAL);
        }
        // Handler code is provided by patch_data (after optional dep table).
        let handler_blob = img.patch_data.get(handler_offset..).ok_or(Errno::EINVAL)?;
        if handler_blob.is_empty() {
            return Err(Errno::EINVAL);
        }
        let len = handler_blob.len();
        let addr = unsafe { ops.alloc_exec(len)? };
        // Validate allocated address is in kernel space.
        if addr == 0 || !is_kernel_canonical_u64(addr as u64) {
            if addr != 0 {
                unsafe { ops.free_exec(addr, len) };
            }
            return Err(Errno::ENOMEM);
        }
        unsafe {
            core::ptr::copy_nonoverlapping(handler_blob.as_ptr(), addr as *mut u8, len);
            // Seal executable region (W^X transition).
            if let Err(e) = ops.seal_exec(addr, len) {
                ops.free_exec(addr, len);
                return Err(e);
            }
        }
        ops.flush_icache(addr, len);
        // Ensure every peer CPU observes the sealed RX mapping before any
        // `install_int3_detour` can redirect `#BP` to `exec_addr`.
        ops.sync_cores();
        exec_addr = addr;
        exec_len = len;
        addr
    };

    // Handler must not equal target (would redirect `#BP` back onto its own `INT3`
    // in an infinite kernel loop) and must be in kernel.text or this exec allocation.
    if handler == target || validate_patch_handler(handler, exec_addr, exec_len).is_err() {
        if exec_len != 0 {
            unsafe { ops.free_exec(exec_addr, exec_len) };
        }
        return Err(Errno::EINVAL);
    }

    Ok(LoadedPatch {
        target,
        handler,
        exec_addr,
        exec_len,
        meta,
        patch_epoch: img.header.patch_epoch,
        advance_epoch: (img.header.flags & PATCH_FLAG_ADVANCE_EPOCH) != 0,
    })
}

/// Returns `true` iff adding the redirection `new_target -> new_handler` would
/// close a cycle (`A -> B -> ... -> A`) across registered patches.
///
/// Caller MUST hold `PATCH_REG_LOCK`.
fn would_create_redirect_cycle(table: &[PatchSlot], new_target: usize, new_handler: usize) -> bool {
    let mut cur = new_handler;
    for _ in 0..=table.len() {
        if cur == new_target {
            return true;
        }
        let mut next: Option<usize> = None;
        for slot in table.iter() {
            let st = PatchState::from_u8(slot.state.load(Ordering::Acquire));
            if matches!(st, PatchState::Empty | PatchState::Retired) {
                continue;
            }
            if slot.target.load(Ordering::Acquire) == cur {
                next = Some(slot.handler.load(Ordering::Acquire));
                break;
            }
        }
        match next {
            Some(h) if h != 0 => cur = h,
            _ => return false,
        }
    }
    true
}

fn register_loaded_patch(patch: &LoadedPatch) -> Result<u64, Errno> {
    let ops = ops()?;
    let table = patch_table();

    let _guard = PATCH_REG_LOCK.lock();

    // Reject multiple patches to the same target and duplicate patch UIDs so
    // UID-based dependency lookup stays unambiguous.
    {
        let meta_table = PATCH_META_TABLE.lock();
        for (idx, slot) in table.iter().enumerate() {
            let st = PatchState::from_u8(slot.state.load(Ordering::Acquire));
            if !matches!(st, PatchState::Empty | PatchState::Retired) {
                if slot.target.load(Ordering::Acquire) == patch.target {
                    return Err(Errno::EBUSY);
                }
                // SAFETY: PATCH_REG_LOCK is held.
                if let Some(existing_meta) = meta_table.get(idx).copied().flatten() {
                    if ct_eq(&existing_meta.patch_uid, &patch.meta.patch_uid) {
                        return Err(Errno::EEXIST);
                    }
                }
            }
        }
    }

    // Reject multi-patch redirect cycles (e.g. A -> B and B -> A) that would
    // bounce `#BP` indefinitely across two armed `INT3` sites.
    if would_create_redirect_cycle(table, patch.target, patch.handler) {
        return Err(Errno::EINVAL);
    }

    for (slot_index, slot) in table.iter().enumerate() {
        if slot
            .state
            .compare_exchange(
                PatchState::Empty as u8,
                PatchState::Loading as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            // Publish a provisional target reservation visible to `is_target_registered`
            // BEFORE revalidating under the kernel's probe lock. Either a concurrent
            // `install_int3_kprobe` observes our reservation and fails with EBUSY, or
            // our `validate_target` below observes the armed kprobe and unwinds cleanly.
            slot.target.store(patch.target, Ordering::SeqCst);
            if let Err(e) = ops.validate_target(patch.target) {
                slot.target.store(0, Ordering::Release);
                slot.state.store(PatchState::Empty as u8, Ordering::Release);
                return Err(e);
            }

            let id = match NEXT_PATCH_ID
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            {
                Ok(prev) => prev,
                Err(_) => {
                    slot.target.store(0, Ordering::Release);
                    slot.state.store(PatchState::Empty as u8, Ordering::Release);
                    return Err(Errno::EOVERFLOW);
                }
            };
            slot.id.store(id, Ordering::Release);
            slot.handler.store(patch.handler, Ordering::Release);
            slot.exec_addr.store(patch.exec_addr, Ordering::Release);
            slot.exec_len.store(patch.exec_len, Ordering::Release);
            slot.orig_valid.store(0, Ordering::Release);
            slot.orig_byte.store(0, Ordering::Release);
            slot.enabled_tsc.store(0, Ordering::Release);
            slot.patch_epoch.store(patch.patch_epoch, Ordering::Release);
            slot.advance_epoch
                .store(u8::from(patch.advance_epoch), Ordering::Release);
            slot.bp_armed.store(0, Ordering::Release);
            {
                let mut meta_table = PATCH_META_TABLE.lock();
                meta_table[slot_index] = Some(patch.meta);
            }
            slot.state
                .store(PatchState::Registered as u8, Ordering::Release);
            // Release registration lock BEFORE logging or invoking the
            // audit subsystem (prevents lock-order inversion with AUDIT_RING).
            drop(_guard);
            klog!(
                Info,
                "livepatch: loaded id={} deps={}",
                id,
                patch.meta.dep_count
            );
            #[cfg(debug_assertions)]
            klog!(
                Info,
                "livepatch: loaded id={} target={:#x} handler={:#x}",
                id,
                patch.target,
                patch.handler
            );
            #[cfg(debug_assertions)]
            emit_livepatch_audit(
                0,
                id,
                patch.target as u64,
                [patch.handler as u64, patch.meta.dep_count as u64, 0],
            );
            #[cfg(not(debug_assertions))]
            emit_livepatch_audit(0, id, 0, [0, patch.meta.dep_count as u64, 0]);
            return Ok(id);
        }
    }

    Err(Errno::ENOMEM)
}

/// Register a patch image already present in kernel memory.
pub fn kpatch_register(patch_bytes: &[u8]) -> Result<u64, Errno> {
    let ops = ops()?;
    let loaded = load_patch_from_bytes(patch_bytes)?;
    match register_loaded_patch(&loaded) {
        Ok(id) => Ok(id),
        Err(e) => {
            if loaded.exec_len != 0 {
                unsafe { ops.free_exec(loaded.exec_addr, loaded.exec_len) };
            }
            Err(e)
        }
    }
}

enum EnableEpochPolicy<'a> {
    /// Standalone enable: check against and immediately advance `MIN_PATCH_EPOCH`.
    Immediate,
    /// Part of an `enable_all` batch: check against and advance the batch's local
    /// floor; `MIN_PATCH_EPOCH` is published only after the entire batch succeeds.
    DeferredInBatch(&'a mut u64),
    /// Internal re-enable while rolling back a failed `disable_all` batch:
    /// skip epoch checks and never modify `MIN_PATCH_EPOCH`.
    DisableRollback,
}

/// Enable a previously loaded patch by id (installs INT3 at target entry).
///
/// Before enabling, verifies all declared dependencies are in `Enabled` state.
/// Returns `ENOENT` if a dependency UID is not loaded, `EBUSY` if not yet enabled.
/// An advancing patch returns `EINVAL` if any direct or transitive prerequisite
/// needs to be re-signed at the new epoch.
pub fn kpatch_enable(id: u64) -> Result<(), Errno> {
    let _ = ops()?;
    let _epoch_tx = EPOCH_TX_LOCK.lock();
    kpatch_enable_inner(id, EnableEpochPolicy::Immediate)
}

fn kpatch_enable_inner(id: u64, epoch_policy: EnableEpochPolicy<'_>) -> Result<(), Errno> {
    let _ = ops()?;
    let table = patch_table();

    // Bind slot lookup, ID verification, dependency gate, and transition to
    // `Enabling` atomically under `PATCH_REG_LOCK` so a concurrent unload+re-register
    // cannot recycle the slot between ID lookup and state claim.
    let (slot, prev) = {
        let _reg = PATCH_REG_LOCK.lock();
        let (slot_index, slot) = find_slot_index_by_id_locked(table, id).ok_or(Errno::ENOENT)?;
        let st = PatchState::from_u8(slot.state.load(Ordering::Acquire));
        match st {
            PatchState::Registered | PatchState::Disabled => {
                if matches!(epoch_policy, EnableEpochPolicy::DisableRollback) {
                    check_dependencies_locked(table, slot_index, None, true)?;
                } else {
                    let current_floor = match &epoch_policy {
                        EnableEpochPolicy::Immediate => MIN_PATCH_EPOCH.load(Ordering::Acquire),
                        EnableEpochPolicy::DeferredInBatch(floor) => **floor,
                        EnableEpochPolicy::DisableRollback => 0,
                    };
                    if slot.advance_epoch.load(Ordering::Acquire) != 0 {
                        let target_floor =
                            current_floor.max(slot.patch_epoch.load(Ordering::Acquire));
                        check_epoch_advance_closure_locked(table, slot_index, target_floor, None)?;
                    } else if current_floor > 0 {
                        check_dependencies_locked(table, slot_index, Some(current_floor), true)?;
                    } else {
                        check_dependencies_locked(table, slot_index, None, true)?;
                    }
                }
                if slot
                    .state
                    .compare_exchange(
                        st as u8,
                        PatchState::Enabling as u8,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_err()
                {
                    return Err(Errno::EBUSY);
                }
                (slot, st)
            }
            PatchState::Enabled => return Ok(()),
            PatchState::Enabling | PatchState::Disabling | PatchState::Loading => {
                return Err(Errno::EBUSY);
            }
            PatchState::Empty | PatchState::Retired => return Err(Errno::ENOENT),
            PatchState::Failed => return Err(Errno::EINVAL),
        }
    };

    let res = unsafe { install_int3_detour(slot, epoch_policy) };
    match res {
        Ok(()) => {
            // Record enable timestamp for rollback policy.
            slot.enabled_tsc.store(read_tsc(), Ordering::Release);
            slot.state
                .store(PatchState::Enabled as u8, Ordering::Release);
            // Avoid raw address in profile-visible output.
            // Gate address detail behind #[cfg(debug_assertions)].
            let target = slot.target.load(Ordering::Acquire);
            klog!(Info, "livepatch: enabled id={}", id);
            #[cfg(debug_assertions)]
            klog!(Info, "livepatch: enabled id={} target={:#x}", id, target);
            // Redact kernel addresses in release builds.
            #[cfg(debug_assertions)]
            emit_livepatch_audit(1, id, target as u64, [0, 0, 0]);
            #[cfg(not(debug_assertions))]
            emit_livepatch_audit(1, id, 0, [0, 0, 0]);
            Ok(())
        }
        Err(e) => {
            slot.enabled_tsc.store(0, Ordering::Release);
            // `install_int3_detour` only sets `bp_armed = 1` right before writing
            // `INT3` (after every error check has passed). If it failed before
            // arming, restoring `prev` is safe; otherwise fall back to `Disabled`.
            let next_state = if slot.bp_armed.load(Ordering::Acquire) == 0 {
                prev
            } else {
                PatchState::Disabled
            };
            slot.state.store(next_state as u8, Ordering::Release);
            Err(e)
        }
    }
}

/// Disable a previously enabled patch by id (restores original first byte).
///
/// Before disabling, verifies no active (`Enabled`/`Enabling`/`Disabling`) patch
/// depends on this one. Returns `EBUSY` if active dependents exist.
pub fn kpatch_disable(id: u64) -> Result<(), Errno> {
    let _ = ops()?;
    let _epoch_tx = EPOCH_TX_LOCK.lock();
    kpatch_disable_inner(id)
}

fn kpatch_disable_inner(id: u64) -> Result<(), Errno> {
    let _ = ops()?;
    let table = patch_table();

    // Bind slot lookup, ID verification, dependent gate, and transition to
    // `Disabling` atomically under `PATCH_REG_LOCK`.
    let (slot, prev) = {
        let _reg = PATCH_REG_LOCK.lock();
        let (slot_index, slot) = find_slot_index_by_id_locked(table, id).ok_or(Errno::ENOENT)?;
        let st = PatchState::from_u8(slot.state.load(Ordering::Acquire));
        match st {
            PatchState::Enabled => {
                check_no_dependents_locked(table, slot_index)?;
                if slot
                    .state
                    .compare_exchange(
                        PatchState::Enabled as u8,
                        PatchState::Disabling as u8,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_err()
                {
                    return Err(Errno::EBUSY);
                }
                (slot, PatchState::Enabled)
            }
            PatchState::Disabled | PatchState::Registered => return Ok(()),
            PatchState::Enabling | PatchState::Disabling | PatchState::Loading => {
                return Err(Errno::EBUSY);
            }
            PatchState::Empty | PatchState::Retired => return Err(Errno::ENOENT),
            PatchState::Failed => return Err(Errno::EINVAL),
        }
    };

    let res = unsafe { restore_original_byte(slot) };
    match res {
        Ok(()) => {
            // Clear enable timestamp and disarm `#BP` dispatch AFTER `sync_cores()`
            // in `restore_original_byte` proved no CPU can observe stale `INT3`.
            let target = slot.target.load(Ordering::Acquire);
            slot.enabled_tsc.store(0, Ordering::Release);
            slot.bp_armed.store(0, Ordering::Release);
            {
                let _text_guard = TEXT_PATCH_LOCK.lock();
                ACTIVE_DETOURS.remove(target);
            }
            slot.state
                .store(PatchState::Disabled as u8, Ordering::Release);
            dec_active_patch_count();
            // Avoid raw address in profile-visible output.
            // Gate address detail behind #[cfg(debug_assertions)].
            klog!(Info, "livepatch: disabled id={}", id);
            #[cfg(debug_assertions)]
            klog!(Info, "livepatch: disabled id={} target={:#x}", id, target);
            // Redact kernel addresses in release builds.
            #[cfg(debug_assertions)]
            emit_livepatch_audit(2, id, target as u64, [0, 0, 0]);
            #[cfg(not(debug_assertions))]
            emit_livepatch_audit(2, id, 0, [0, 0, 0]);
            Ok(())
        }
        Err(e) => {
            slot.state.store(prev as u8, Ordering::Release);
            Err(e)
        }
    }
}

/// Unload a previously disabled patch by id. Executable memory and
/// the historical slot index are quarantined rather than reused.
///
/// Before unloading, verifies no active (`Enabled`/`Enabling`/`Disabling`) patch
/// depends on this one.
pub fn kpatch_unload(id: u64) -> Result<(), Errno> {
    let ops = ops()?;
    let table = patch_table();

    // Serialize unload with batch enable-all / disable-all transactions so a
    // concurrent unload cannot remove a temporarily-disabled prerequisite
    // before `disable_all` completes or rolls back via `reenable_batch`.
    let _epoch_tx = EPOCH_TX_LOCK.lock();

    // Bind slot lookup, ID verification, dependent gate, and transition directly
    // from `Registered` or `Disabled` into `Loading` atomically under `PATCH_REG_LOCK`
    // so a stale unload cannot race past slot reuse and remove a newer patch.
    let (slot_index, slot, target_addr, was_never_enabled) = {
        let _reg = PATCH_REG_LOCK.lock();
        let (slot_index, slot) = find_slot_index_by_id_locked(table, id).ok_or(Errno::ENOENT)?;
        let target_addr = slot.target.load(Ordering::Acquire);
        check_no_dependents_locked(table, slot_index)?;

        let was_never_enabled = match PatchState::from_u8(slot.state.load(Ordering::Acquire)) {
            PatchState::Registered => {
                if slot
                    .state
                    .compare_exchange(
                        PatchState::Registered as u8,
                        PatchState::Loading as u8,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_err()
                {
                    return Err(Errno::EBUSY);
                }
                true
            }
            PatchState::Disabled => {
                if slot
                    .state
                    .compare_exchange(
                        PatchState::Disabled as u8,
                        PatchState::Loading as u8,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_err()
                {
                    return Err(Errno::EBUSY);
                }
                false
            }
            PatchState::Empty | PatchState::Retired => return Err(Errno::ENOENT),
            _ => return Err(Errno::EBUSY),
        };
        (slot_index, slot, target_addr, was_never_enabled)
    };

    let exec_addr = slot.exec_addr.swap(0, Ordering::AcqRel);
    let exec_len = slot.exec_len.swap(0, Ordering::AcqRel);

    // Quiescence barrier before retiring handler memory.
    //
    // After kpatch_disable restores the original instruction, no NEW breakpoint
    // dispatches can start for this slot. However, a CPU that was already inside
    // `breakpoint_dispatch` may have loaded `slot.handler` and is about to (or
    // has already) rewritten its stack frame's RIP to point into the handler blob.
    //
    // Step 1: IPI + serializing barrier — ensures every CPU has retired any
    //         in-progress breakpoint_dispatch that read the old handler address.
    // Step 2 used to spin on `in_flight` and trust a signed handler to call a
    // return hook.  That is not a valid safety boundary: malformed-but-validly
    // signed code can omit the hook forever.  The executable region is now
    // quarantined, so this barrier is advisory only and unload never depends
    // on handler cooperation.
    if was_never_enabled {
        // Never-enabled patches never installed `INT3` and never redirected any
        // CPU into `exec_addr`, so their executable memory and table slot can
        // be reclaimed cleanly without exhausting the 64-slot table.
        if exec_addr != 0 && exec_len != 0 {
            unsafe { ops.free_exec(exec_addr, exec_len) };
        }
    } else {
        ops.sync_cores();

        // Never free a blob whose lifetime could still be observed
        // by a redirected interrupt frame.  If the bounded quarantine is full,
        // restore the slot and fail closed; no state or allocation is lost.
        if !quarantine_exec(exec_addr, exec_len) {
            slot.exec_addr.store(exec_addr, Ordering::Release);
            slot.exec_len.store(exec_len, Ordering::Release);
            slot.state
                .store(PatchState::Disabled as u8, Ordering::Release);
            return Err(Errno::EBUSY);
        }
    }

    slot.id.store(0, Ordering::Release);
    slot.target.store(0, Ordering::Release);
    slot.handler.store(0, Ordering::Release);
    slot.orig_valid.store(0, Ordering::Release);
    slot.orig_byte.store(0, Ordering::Release);
    slot.enabled_tsc.store(0, Ordering::Release);
    slot.patch_epoch.store(0, Ordering::Release);
    slot.advance_epoch.store(0, Ordering::Release);
    slot.bp_armed.store(0, Ordering::Release);

    {
        let _guard = PATCH_REG_LOCK.lock();
        let mut meta_table = PATCH_META_TABLE.lock();
        meta_table[slot_index] = None;
        let final_state = if was_never_enabled {
            PatchState::Empty
        } else {
            PatchState::Retired
        };
        slot.state.store(final_state as u8, Ordering::Release);
    }
    drop(_epoch_tx);

    // `exec_addr/exec_len` are intentionally retained in RETIRED_EXEC.  They
    // may only be reclaimed by a stop-the-world teardown that can prove no
    // redirected frame remains; ordinary unload has no such proof.

    // Avoid raw address in profile-visible output.
    // Gate address detail behind #[cfg(debug_assertions)].
    klog!(Info, "livepatch: unloaded id={}", id);
    #[cfg(debug_assertions)]
    klog!(
        Info,
        "livepatch: unloaded id={} target={:#x}",
        id,
        target_addr
    );
    // Redact kernel addresses in release builds.
    #[cfg(debug_assertions)]
    emit_livepatch_audit(3, id, target_addr as u64, [0, 0, 0]);
    #[cfg(not(debug_assertions))]
    emit_livepatch_audit(3, id, 0, [0, 0, 0]);
    Ok(())
}

// ============================================================================
// INT3 detour plumbing
// ============================================================================

#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
unsafe fn install_int3_detour(
    slot: &PatchSlot,
    epoch_policy: EnableEpochPolicy<'_>,
) -> Result<(), Errno> {
    let ops = ops()?;
    // Serialize text patching AND anti-rollback epoch checks/advancement so an
    // older-epoch enable cannot race past a newer-epoch floor advance on another target.
    let _guard = TEXT_PATCH_LOCK.lock();
    let slot_epoch = slot.patch_epoch.load(Ordering::Acquire);
    match &epoch_policy {
        EnableEpochPolicy::Immediate => {
            if slot_epoch < MIN_PATCH_EPOCH.load(Ordering::Acquire) {
                return Err(Errno::EACCES);
            }
        }
        EnableEpochPolicy::DeferredInBatch(batch_floor) => {
            let effective_floor = (**batch_floor).max(MIN_PATCH_EPOCH.load(Ordering::Acquire));
            if slot_epoch < effective_floor {
                return Err(Errno::EACCES);
            }
        }
        EnableEpochPolicy::DisableRollback => {}
    }

    let target = slot.target.load(Ordering::Acquire);
    let handler = slot.handler.load(Ordering::Acquire);

    // Validate target is within mapped kernel.text and not blacklisted.
    validate_patch_target(target)?;
    ops.validate_target(target)?;

    // Publish `#BP` dispatch readiness ONLY after `text_poke_u8` has acquired the
    // probe lock, confirmed no kprobe/INT3 collision, and verified the original
    // byte — immediately before the atomic `INT3` store.
    let publish_armed = || {
        slot.bp_armed.store(1, Ordering::Release);
        ACTIVE_DETOURS.insert(target, handler);
        inc_active_patch_count();
    };

    // Capture original byte once; on re-enable, verify text hasn't changed unexpectedly.
    if slot.orig_valid.load(Ordering::Acquire) == 0 {
        let orig = unsafe { ops.text_poke_u8(target, None, INT3, Errno::EBUSY, &publish_armed)? };
        slot.orig_byte.store(orig, Ordering::Release);
        slot.orig_valid.store(1, Ordering::Release);
    } else {
        let orig = slot.orig_byte.load(Ordering::Acquire);
        let _ =
            unsafe { ops.text_poke_u8(target, Some(orig), INT3, Errno::EBUSY, &publish_armed)? };
    }

    ops.flush_icache(target, 1);
    ops.sync_cores();

    // Advance the anti-rollback floor before releasing `TEXT_PATCH_LOCK` so any
    // concurrent older-epoch enable observes the new floor. For `enable_all`
    // batches, only advance the batch-local floor here; the caller publishes it
    // to `MIN_PATCH_EPOCH` under `EPOCH_TX_LOCK` once the whole batch succeeds.
    if slot.advance_epoch.load(Ordering::Acquire) != 0 {
        match epoch_policy {
            EnableEpochPolicy::Immediate => {
                let _ = MIN_PATCH_EPOCH.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    Some(cur.max(slot_epoch))
                });
            }
            EnableEpochPolicy::DeferredInBatch(batch_floor) => {
                *batch_floor = (*batch_floor).max(slot_epoch);
            }
            EnableEpochPolicy::DisableRollback => {}
        }
    }
    Ok(())
}

unsafe fn restore_original_byte(slot: &PatchSlot) -> Result<(), Errno> {
    let ops = ops()?;
    // Serialize text patching.
    let _guard = TEXT_PATCH_LOCK.lock();
    // Normal path: sync cores after restoration.
    unsafe { restore_original_byte_inner(slot, ops, true) }
}

/// Inner implementation of original byte restoration.
///
/// # Arguments
///
/// * `slot` - The patch slot to restore.
/// * `ops` - Kernel operations provider.
/// * `sync_cores` - Whether to call sync_cores() after restoration.
///   Set to `false` in panic paths where other CPUs may be wedged.
///
/// # Safety
///
/// Caller must hold TEXT_PATCH_LOCK.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
unsafe fn restore_original_byte_inner(
    slot: &PatchSlot,
    ops: &dyn KernelOps,
    sync_cores: bool,
) -> Result<(), Errno> {
    let target = slot.target.load(Ordering::Acquire);

    // Validate target is within mapped kernel.text before dereferencing.
    validate_patch_target(target)?;

    if slot.orig_valid.load(Ordering::Acquire) == 0 {
        return Err(Errno::EINVAL);
    }
    let orig = slot.orig_byte.load(Ordering::Acquire);

    // Verify current byte is still INT3 before restoring
    // (defends against double-disable or external text modification).
    let noop = || {};
    let _ = unsafe { ops.text_poke_u8(target, Some(INT3), orig, Errno::EINVAL, &noop)? };

    ops.flush_icache(target, 1);
    if sync_cores {
        ops.sync_cores();
    }
    Ok(())
}

#[inline]
unsafe fn atomic_write_u8(addr: usize, value: u8) {
    let p = addr as *mut AtomicU8;
    (*p).store(value, Ordering::SeqCst);
}

// ============================================================================
// #BP handler / dispatch
// ============================================================================

/// Fast-path dispatch for breakpoint exceptions.
///
/// Returns `true` if the breakpoint was a livepatch INT3 and `RIP` was rewritten.
///
/// # Safety
/// This function modifies the stack frame's instruction pointer through raw pointer
/// manipulation. It must only be called from a breakpoint exception handler context.
///
/// # R102-L4: State Machine Safety Invariant
///
/// The handler/exec memory referenced by `slot.handler` is valid IFF the patch is in
/// `Enabled` or `Enabling` state (`is_bp_active() == true`). The following invariants
/// MUST be maintained by the state transition logic:
///
/// 1. **Enabling → Enabled**: INT3 is written to target; handler memory is live.
///    `breakpoint_dispatch` may redirect RIP to handler.
/// 2. **Enabled → Disabling**: INT3 is replaced with original byte; handler memory
///    is still live (in-flight dispatches may still be executing handler code).
/// 3. **Disabling → Disabled**: Full IPI synchronization prevents new stale
///    dispatcher reads, but already-redirected signed code may still run.
/// 4. **Disabled → Retired**: executable memory and the slot index are
///    quarantined permanently; ordinary unload never frees/reuses either.
///
/// **Critical**: `kpatch_unload` never frees exec memory and never reuses its
/// slot, because a concurrent `breakpoint_dispatch` may already have redirected
/// RIP and the signed handler is not trusted to cooperate with reclamation.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
fn dispatch_from_table(table: &[PatchSlot], rip: u64) -> Option<u64> {
    if rip == 0 {
        return None;
    }
    let hit = (rip as usize).wrapping_sub(1);

    for slot in table.iter() {
        if slot.bp_armed.load(Ordering::Acquire) == 0 {
            continue;
        }
        let st = PatchState::from_u8(slot.state.load(Ordering::Acquire));
        if !st.is_bp_active() {
            continue;
        }
        if slot.target.load(Ordering::Acquire) != hit {
            continue;
        }

        let handler = slot.handler.load(Ordering::Acquire);
        if handler == 0 {
            return None;
        }

        return Some(handler as u64);
    }
    None
}

/// Lock-free `#BP` lookup returning the replacement handler RIP if `rip - 1`
/// matches an active livepatch `INT3` detour.
///
/// Designed for paranoid IDT handlers operating on `&mut InterruptStackFrameValue`.
/// Uses the read-mostly sorted `ACTIVE_DETOURS` index for O(log K) lookup with
/// zero atomic RMWs, falling back to `dispatch_from_table` only during a
/// concurrent enable/disable seqlock update.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn breakpoint_dispatch_value(rip: u64) -> Option<u64> {
    if !has_active_patches() || rip == 0 {
        return None;
    }
    let hit = (rip as usize).wrapping_sub(1);
    if let Ok(found) = ACTIVE_DETOURS.lookup(hit) {
        return found;
    }
    let table = patch_table_get()?;
    dispatch_from_table(table, rip)
}

#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn breakpoint_dispatch(stack_frame: &mut InterruptStackFrame) -> bool {
    let rip = stack_frame.instruction_pointer.as_u64();
    let Some(handler) = breakpoint_dispatch_value(rip) else {
        return false;
    };
    unsafe {
        stack_frame.as_mut().update(|frame| {
            frame.instruction_pointer = VirtAddr::new(handler);
        });
    }
    true
}

/// Legacy cooperative handler epilogue hook (retained as a no-op for ABI compatibility).
///
/// Unload safety relies exclusively on permanent quarantine (`RETIRED_EXEC` +
/// `PatchState::Retired`) rather than a per-slot in-flight counter, avoiding
/// cross-core CAS contention on `#BP` dispatch.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn kpatch_handler_return(_slot_index: usize) {}

/// A ready-to-install #BP handler for livepatch.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub extern "x86-interrupt" fn kpatch_breakpoint_handler(mut stack_frame: InterruptStackFrame) {
    let _ = breakpoint_dispatch(&mut stack_frame);
}

// ============================================================================
// Syscall entry points (CAP_ADMIN required)
// ============================================================================

/// sys_kpatch_load (509): Load patch from userspace buffer.
pub fn sys_kpatch_load(user_ptr: usize, len: usize) -> i64 {
    match do_sys_kpatch_load(user_ptr, len) {
        Ok(id) => id as i64,
        Err(e) => e.as_i64(),
    }
}

fn do_sys_kpatch_load(user_ptr: usize, len: usize) -> Result<u64, Errno> {
    let ops = ops()?;
    let _ = patch_table();

    // Authorization gate for livepatch operations.
    //
    // SECURITY: `is_privileged()` MUST check euid == 0 AND an equivalent of
    // CAP_SYS_MODULE. Livepatch load redirects arbitrary kernel functions,
    // making it the most powerful privilege escalation vector if mis-gated.
    if !ops.is_privileged() {
        return Err(Errno::EPERM);
    }
    // LSM policy check — the implementor delegates to lsm::hook_kpatch_load().
    ops.check_lsm_kpatch_load(len)?;

    if user_ptr == 0 {
        return Err(Errno::EFAULT);
    }

    if len > MAX_PATCH_BYTES {
        return Err(Errno::E2BIG);
    }
    if len < PATCH_HEADER_LEN_V2 + PATCH_SIGNATURE_LEN {
        return Err(Errno::EINVAL);
    }

    // Defense-in-depth — reject user_ptr+len overflow.
    if user_ptr.checked_add(len).is_none() {
        return Err(Errno::EFAULT);
    }

    // Reserve fallibly before resizing to return ENOMEM instead of panic.
    //
    // SAFETY (Safety > Efficiency): Privileged livepatch operation under memory pressure
    // should fail gracefully with errno, not kernel panic. len is bounded by MAX_PATCH_BYTES
    // (64 KiB), so this allocation is bounded and safe.
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| Errno::ENOMEM)?;
    buf.resize(len, 0);
    unsafe { ops.copy_from_user(buf.as_mut_ptr(), user_ptr, len)? };

    let loaded = load_patch_from_bytes(&buf)?;
    match register_loaded_patch(&loaded) {
        Ok(id) => Ok(id),
        Err(e) => {
            if loaded.exec_len != 0 {
                unsafe { ops.free_exec(loaded.exec_addr, loaded.exec_len) };
            }
            Err(e)
        }
    }
}

/// sys_kpatch_enable (510): Activate a loaded patch.
pub fn sys_kpatch_enable(patch_id: u64) -> i64 {
    match do_sys_kpatch_enable(patch_id) {
        Ok(()) => 0,
        Err(e) => e.as_i64(),
    }
}

fn do_sys_kpatch_enable(patch_id: u64) -> Result<(), Errno> {
    let ops = ops()?;
    let _ = patch_table();

    if !ops.is_privileged() {
        return Err(Errno::EPERM);
    }
    // LSM policy check.
    ops.check_lsm_kpatch_enable(patch_id)?;
    kpatch_enable(patch_id)
}

/// sys_kpatch_disable (511): Deactivate a patch (rollback).
pub fn sys_kpatch_disable(patch_id: u64) -> i64 {
    match do_sys_kpatch_disable(patch_id) {
        Ok(()) => 0,
        Err(e) => e.as_i64(),
    }
}

fn do_sys_kpatch_disable(patch_id: u64) -> Result<(), Errno> {
    let ops = ops()?;
    let _ = patch_table();

    if !ops.is_privileged() {
        return Err(Errno::EPERM);
    }
    // LSM policy check.
    ops.check_lsm_kpatch_disable(patch_id)?;
    kpatch_disable(patch_id)
}

/// sys_kpatch_unload (512): Unload a disabled patch and free any exec allocations.
pub fn sys_kpatch_unload(patch_id: u64) -> i64 {
    match do_sys_kpatch_unload(patch_id) {
        Ok(()) => 0,
        Err(e) => e.as_i64(),
    }
}

fn do_sys_kpatch_unload(patch_id: u64) -> Result<(), Errno> {
    let ops = ops()?;
    let _ = patch_table();

    if !ops.is_privileged() {
        return Err(Errno::EPERM);
    }
    // LSM policy check.
    ops.check_lsm_kpatch_unload(patch_id)?;
    kpatch_unload(patch_id)
}

// ============================================================================
// Helpers
// ============================================================================

#[inline]
fn read_le_u16(buf: &[u8], off: usize) -> Result<u16, Errno> {
    let b: [u8; 2] = read_bytes(buf, off)?;
    Ok(u16::from_le_bytes(b))
}

#[inline]
fn read_le_u32(buf: &[u8], off: usize) -> Result<u32, Errno> {
    let b: [u8; 4] = read_bytes(buf, off)?;
    Ok(u32::from_le_bytes(b))
}

#[inline]
fn read_le_u64(buf: &[u8], off: usize) -> Result<u64, Errno> {
    let b: [u8; 8] = read_bytes(buf, off)?;
    Ok(u64::from_le_bytes(b))
}

#[inline]
fn read_bytes<const N: usize>(buf: &[u8], off: usize) -> Result<[u8; N], Errno> {
    let end = off.checked_add(N).ok_or(Errno::EINVAL)?;
    if end > buf.len() {
        return Err(Errno::EINVAL);
    }
    let out: [u8; N] = buf[off..end].try_into().map_err(|_| Errno::EINVAL)?;
    Ok(out)
}

#[inline]
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

#[inline]
fn is_canonical_u64(addr: u64) -> bool {
    let sign = (addr >> 47) & 1;
    let upper = addr >> 48;
    if sign == 0 {
        upper == 0
    } else {
        upper == 0xFFFF
    }
}

/// Require address to be in kernel high-half (bit 63 set + canonical).
#[inline]
fn is_kernel_canonical_u64(addr: u64) -> bool {
    is_canonical_u64(addr) && ((addr >> 63) != 0)
}

// ============================================================================
// Kernel.text bounds validation
// ============================================================================

// Kernel.text and `.noprobe.text` bounds (from linker script) for address validation.
#[cfg(target_os = "none")]
extern "C" {
    // Defined by kernel/kernel.ld
    static text_start: u8;
    static text_end: u8;
    static __noprobe_text_start: u8;
    static __noprobe_text_end: u8;
}

// Hosted unit tests do not link the bare-metal kernel linker script.  Provide
// inert section markers so validation tests can execute without unresolved
// kernel image symbols; the production build continues to use the real
// linker-provided bounds.
#[cfg(not(target_os = "none"))]
static text_start: u8 = 0;
#[cfg(not(target_os = "none"))]
static text_end: u8 = 0;

#[inline]
fn kernel_text_bounds() -> (usize, usize) {
    #[cfg(test)]
    if tests::HOSTED_TABLE.get().is_some() {
        return (tests::TEXT_BASE, tests::TEXT_BASE + tests::TEXT.len());
    }
    let start = core::ptr::addr_of!(text_start) as usize;
    let end = core::ptr::addr_of!(text_end) as usize;
    (start, end)
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate std;

    // Keep the mock local to the calling thread so the unprovisioned syscall
    // test still observes the real, uninitialized KERNEL_OPS and PATCH_TABLE.
    std::thread_local! {
        pub(super) static HOSTED_TABLE: core::cell::Cell<Option<&'static [PatchSlot]>> =
            const { core::cell::Cell::new(None) };
        pub(super) static DEPENDENCY_VISITS: core::cell::Cell<usize> =
            const { core::cell::Cell::new(0) };
    }
    static LIFECYCLE_TEST: Mutex<()> = Mutex::new(());
    pub(super) const TEXT_BASE: usize = 0xffff_ffff_8000_0000;
    // Reserve a separate handler byte so all MAX_PATCHES targets can be used.
    pub(super) static TEXT: [AtomicU8; MAX_PATCHES + 1] =
        [const { AtomicU8::new(0x90) }; MAX_PATCHES + 1];

    pub(super) struct HostedOps;
    impl KernelOps for HostedOps {
        fn is_privileged(&self) -> bool {
            true
        }
        fn check_lsm_kpatch_enable(&self, _: u64) -> Result<(), Errno> {
            Ok(())
        }
        fn check_lsm_kpatch_disable(&self, _: u64) -> Result<(), Errno> {
            Ok(())
        }
        unsafe fn text_poke_u8(
            &self,
            target: usize,
            expected: Option<u8>,
            new_byte: u8,
            mismatch_err: Errno,
            before_write: &dyn Fn(),
        ) -> Result<u8, Errno> {
            let byte = &TEXT[target - TEXT_BASE];
            let old = byte.load(Ordering::Acquire);
            if old != expected.unwrap_or(0x90) {
                return Err(mismatch_err);
            }
            before_write();
            byte.store(new_byte, Ordering::Release);
            Ok(old)
        }
        unsafe fn copy_from_user(&self, _: *mut u8, _: usize, _: usize) -> Result<(), Errno> {
            unreachable!()
        }
        unsafe fn alloc_exec(&self, _: usize) -> Result<usize, Errno> {
            unreachable!()
        }
        unsafe fn seal_exec(&self, _: usize, _: usize) -> Result<(), Errno> {
            unreachable!()
        }
        unsafe fn free_exec(&self, _: usize, _: usize) {
            unreachable!()
        }
        unsafe fn make_text_writable(&self, _: usize, _: usize) -> Result<(), Errno> {
            unreachable!()
        }
        unsafe fn make_text_readonly(&self, _: usize, _: usize) {
            unreachable!()
        }
        fn sync_cores(&self) {}
        fn flush_icache(&self, _: usize, _: usize) {}
    }

    static SHARED_HOSTED_TABLE: spin::Once<&'static [PatchSlot]> = spin::Once::new();

    struct HostedBatch {
        _guard: spin::MutexGuard<'static, ()>,
        table: &'static [PatchSlot],
    }

    impl HostedBatch {
        fn new() -> Self {
            let guard = LIFECYCLE_TEST.lock();
            let table = *SHARED_HOSTED_TABLE.call_once(init_patch_table);
            for slot in table {
                slot.state.store(PatchState::Empty as u8, Ordering::Release);
                slot.id.store(0, Ordering::Release);
                slot.target.store(0, Ordering::Release);
                slot.handler.store(0, Ordering::Release);
                slot.bp_armed.store(0, Ordering::Release);
                slot.patch_epoch.store(0, Ordering::Release);
                slot.advance_epoch.store(0, Ordering::Release);
                slot.enabled_tsc.store(0, Ordering::Release);
            }
            HOSTED_TABLE.set(Some(table));
            Self {
                _guard: guard,
                table,
            }
        }

        fn register(&self, uid: u8, epoch: u64, advance: bool, dep: Option<u8>) -> u64 {
            let mut deps = [[0; 32]; MAX_PATCH_DEPS];
            if let Some(parent) = dep {
                deps[0] = [parent; 32];
            }
            register_loaded_patch(&LoadedPatch {
                target: TEXT_BASE + uid as usize,
                handler: TEXT_BASE + MAX_PATCHES,
                exec_addr: 0,
                exec_len: 0,
                meta: PatchMeta {
                    patch_uid: [uid; 32],
                    dep_count: u8::from(dep.is_some()),
                    deps,
                },
                patch_epoch: epoch,
                advance_epoch: advance,
            })
            .unwrap()
        }
    }

    impl Drop for HostedBatch {
        fn drop(&mut self) {
            for slot in self.table {
                slot.state.store(PatchState::Empty as u8, Ordering::Release);
                slot.id.store(0, Ordering::Release);
                slot.target.store(0, Ordering::Release);
                slot.handler.store(0, Ordering::Release);
                slot.bp_armed.store(0, Ordering::Release);
                slot.patch_epoch.store(0, Ordering::Release);
                slot.advance_epoch.store(0, Ordering::Release);
                slot.enabled_tsc.store(0, Ordering::Release);
            }
            HOSTED_TABLE.set(None);
            PATCH_META_TABLE.lock().fill(None);
            ACTIVE_DETOURS.clear();
            ACTIVE_PATCH_COUNT.store(0, Ordering::Release);
            MIN_PATCH_EPOCH.store(0, Ordering::Release);
            for byte in &TEXT {
                byte.store(0x90, Ordering::Release);
            }
        }
    }

    #[test]
    fn batch_checks_a_full_chain_once_per_preflight_floor() {
        let batch = HostedBatch::new();
        for uid in 0..MAX_PATCHES as u8 {
            batch.register(uid, 1, true, uid.checked_sub(1));
        }
        DEPENDENCY_VISITS.set(0);
        assert_eq!(sys_kpatch_enable_all(), 0);

        // Each root walks the chain back to the first slot. Preflight used
        // to repeat the complete sweep for every advancing patch.
        let n = MAX_PATCHES;
        let sweep = n * (n + 1) / 2;
        let old_preflight = sweep + n * sweep;
        let preflight = sweep + sweep;
        // Mutation must still recheck each successively longer active prefix.
        let live = n * (n + 1) * (n + 2) / 6;
        let visits = DEPENDENCY_VISITS.get();
        assert_eq!(visits, preflight + live);
        assert!(visits < old_preflight + live);
        assert_eq!(ACTIVE_PATCH_COUNT.load(Ordering::Acquire) as usize, n);
        assert_eq!(min_patch_epoch(), 1);
    }

    #[test]
    fn batch_rechecks_active_and_planned_roots_at_each_distinct_floor() {
        let batch = HostedBatch::new();
        let active = batch.register(0, 3, false, None);
        kpatch_enable(active).unwrap();
        batch.register(1, 1, true, Some(0));
        let child = batch.register(2, 1, true, Some(1));
        batch.register(3, 2, true, Some(0));
        batch.register(4, 2, true, Some(3));

        // Actual enable still requires the immediate parent to be enabled.
        assert_eq!(kpatch_enable(child), Err(Errno::EBUSY));
        DEPENDENCY_VISITS.set(0);
        assert_eq!(sys_kpatch_enable_all(), 0);
        let projection = 2 + 3 + 2 + 3;
        let low = 1 + 2 + 3 + 2 + 3; // Both chains and the active root.
        let high = 1 + 2 + 3; // Only the second chain and the active root.
        let old_preflight = projection + 2 * (low + high);
        let preflight = projection + low + high;
        let live = (1 + 2) + (1 + 2 + 3) + (1 + 2) + (1 + 2 + 3);
        let visits = DEPENDENCY_VISITS.get();
        assert_eq!(visits, preflight + live);
        assert!(visits < old_preflight + live);
        assert_eq!(ACTIVE_PATCH_COUNT.load(Ordering::Acquire), 5);
        assert_eq!(min_patch_epoch(), 2);
    }

    #[test]
    fn higher_batch_floor_can_invalidate_a_previously_checked_active_chain() {
        let batch = HostedBatch::new();
        let parent = batch.register(0, 1, false, None);
        let child = batch.register(1, 2, false, Some(0));
        kpatch_enable(parent).unwrap();
        kpatch_enable(child).unwrap();
        let first = batch.register(2, 1, true, None);
        let second = batch.register(3, 1, true, None);
        let higher = batch.register(4, 2, true, None);

        assert_eq!(sys_kpatch_enable_all(), Errno::EINVAL.as_i64());
        for id in [first, second, higher] {
            assert_eq!(patch_state(id), Some(PatchState::Registered));
        }
        assert_eq!(patch_state(parent), Some(PatchState::Enabled));
        assert_eq!(patch_state(child), Some(PatchState::Enabled));
        assert_eq!(ACTIVE_PATCH_COUNT.load(Ordering::Acquire), 2);
        assert_eq!(min_patch_epoch(), 0);

        // A later projection error must still precede the closure error above.
        let stale = batch.register(5, 1, false, Some(4));
        assert_eq!(sys_kpatch_enable_all(), Errno::EACCES.as_i64());
        assert_eq!(patch_state(stale), Some(PatchState::Registered));
        assert_eq!(ACTIVE_PATCH_COUNT.load(Ordering::Acquire), 2);
        assert_eq!(min_patch_epoch(), 0);
    }

    #[test]
    fn batch_skips_missing_dependency_and_its_dependents() {
        let batch = HostedBatch::new();
        let a = batch.register(1, 1, false, None);
        let b = batch.register(2, 1, false, Some(1));
        kpatch_enable(a).unwrap();
        kpatch_enable(b).unwrap();
        let missing = batch.register(3, 1, false, Some(9));
        assert_eq!(do_sys_kpatch_disable_all(), Ok(()));
        assert_eq!(patch_state(a), Some(PatchState::Disabled));
        assert_eq!(patch_state(b), Some(PatchState::Disabled));
        assert_eq!(patch_state(missing), Some(PatchState::Registered));

        let child = batch.register(4, 1, false, Some(3));
        assert_eq!(do_sys_kpatch_enable_all(), Ok(()));
        assert_eq!(patch_state(a), Some(PatchState::Enabled));
        assert_eq!(patch_state(b), Some(PatchState::Enabled));
        assert_eq!(patch_state(missing), Some(PatchState::Registered));
        assert_eq!(patch_state(child), Some(PatchState::Registered));
        assert_eq!(kpatch_enable(missing), Err(Errno::ENOENT));
    }

    #[test]
    fn epoch_advance_rejects_old_direct_and_transitive_prerequisites() {
        let batch = HostedBatch::new();
        let a = batch.register(1, 1, false, None);
        let b = batch.register(2, 2, true, Some(1));
        assert_eq!(do_sys_kpatch_enable_all(), Err(Errno::EINVAL));
        assert_eq!(patch_state(a), Some(PatchState::Registered));
        kpatch_enable(a).unwrap();
        assert_eq!(kpatch_enable(b), Err(Errno::EINVAL));
        assert_eq!(patch_state(b), Some(PatchState::Registered));
        assert_eq!(min_patch_epoch(), 0);

        kpatch_unload(b).unwrap();
        let middle = batch.register(3, 2, false, Some(1));
        let leaf = batch.register(4, 2, true, Some(3));
        kpatch_enable(middle).unwrap();
        assert_eq!(kpatch_enable(leaf), Err(Errno::EINVAL));
        assert_eq!(do_sys_kpatch_enable_all(), Err(Errno::EINVAL));
        assert_eq!(min_patch_epoch(), 0);
    }

    #[test]
    fn matching_epochs_allow_reenable_with_an_unrelated_stale_patch() {
        let batch = HostedBatch::new();
        let a = batch.register(1, 2, false, None);
        let b = batch.register(2, 2, true, Some(1));
        let stale = batch.register(3, 1, false, None);
        assert_eq!(do_sys_kpatch_enable_all(), Ok(()));
        assert_eq!(min_patch_epoch(), 2);
        assert_eq!(patch_state(stale), Some(PatchState::Enabled));
        assert_eq!(do_sys_kpatch_disable_all(), Ok(()));
        assert_eq!(do_sys_kpatch_enable_all(), Ok(()));
        assert_eq!(patch_state(a), Some(PatchState::Enabled));
        assert_eq!(patch_state(b), Some(PatchState::Enabled));
        assert_eq!(patch_state(stale), Some(PatchState::Disabled));
        assert_eq!(kpatch_enable(stale), Err(Errno::EACCES));

        // Once required, the stale prerequisite must still fail preflight.
        let child = batch.register(4, 2, false, Some(3));
        assert_eq!(do_sys_kpatch_enable_all(), Err(Errno::EACCES));
        assert_eq!(patch_state(child), Some(PatchState::Registered));
        assert_eq!(min_patch_epoch(), 2);
    }

    #[test]
    fn wholly_stale_dependency_chain_does_not_block_eligible_patch() {
        let batch = HostedBatch::new();
        let stale_a = batch.register(1, 1, false, None);
        let stale_b = batch.register(2, 1, false, Some(1));
        let fresh = batch.register(3, 2, true, None);

        assert_eq!(do_sys_kpatch_enable_all(), Ok(()));
        assert_eq!(min_patch_epoch(), 2);
        assert_eq!(do_sys_kpatch_disable_all(), Ok(()));

        // Both stale_a and stale_b are below floor 2; neither is needed by fresh.
        assert_eq!(do_sys_kpatch_enable_all(), Ok(()));
        assert_eq!(patch_state(fresh), Some(PatchState::Enabled));
        assert_eq!(patch_state(stale_a), Some(PatchState::Disabled));
        assert_eq!(patch_state(stale_b), Some(PatchState::Disabled));
        assert!(patch_table_get().is_some());
    }

    #[test]
    fn independent_epoch_advance_rejects_stranding_eligible_dependent_chain() {
        let batch = HostedBatch::new();
        let a = batch.register(1, 1, false, None);
        let b = batch.register(2, 2, false, Some(1));
        let c = batch.register(3, 2, true, None);

        // Batch enable must refuse advancing floor to 2 while B(epoch 2) depends on A(epoch 1).
        assert_eq!(do_sys_kpatch_enable_all(), Err(Errno::EINVAL));
        assert_eq!(patch_state(a), Some(PatchState::Registered));
        assert_eq!(patch_state(b), Some(PatchState::Registered));
        assert_eq!(patch_state(c), Some(PatchState::Registered));
        assert_eq!(min_patch_epoch(), 0);

        // Standalone enable of C must also refuse once A and B are active.
        kpatch_enable(a).unwrap();
        kpatch_enable(b).unwrap();
        assert_eq!(kpatch_enable(c), Err(Errno::EINVAL));
        assert_eq!(patch_state(c), Some(PatchState::Registered));
        assert_eq!(min_patch_epoch(), 0);
    }

    #[test]
    fn failed_enable_rollback_reconciles_epoch_floor_for_surviving_advancing_patch() {
        let batch = HostedBatch::new();
        let adv = batch.register(1, 3, true, None);
        let fail_target = batch.register(2, 3, true, None);
        // Corrupt fail_target's first byte so enabling patch 2 fails after patch 1 succeeds.
        TEXT[2].store(0xCC, Ordering::Release);
        // After enabling patch 1 (0x90 -> 0xCC), simulate an external byte mismatch
        // during rollback by pre-enabling patch 1 only via enable_all where patch 2 fails:
        // first verify normal rollback succeeds when text is intact.
        assert_eq!(do_sys_kpatch_enable_all(), Err(Errno::EBUSY));
        assert_eq!(patch_state(adv), Some(PatchState::Disabled));
        assert_eq!(patch_state(fail_target), Some(PatchState::Registered));
        assert_eq!(min_patch_epoch(), 0);

        // Now enable adv directly in DeferredInBatch rollback scenario where disabling adv fails.
        let mut deferred_floor = 0u64;
        kpatch_enable_inner(adv, EnableEpochPolicy::DeferredInBatch(&mut deferred_floor)).unwrap();
        assert_eq!(deferred_floor, 3);
        assert_eq!(min_patch_epoch(), 0);
        // Corrupt adv's armed INT3 byte so rollback disable fails and adv remains Enabled.
        TEXT[1].store(0x00, Ordering::Release);
        rollback_batch(&[adv], patch_table());
        assert_eq!(patch_state(adv), Some(PatchState::Enabled));
        assert_eq!(min_patch_epoch(), 3);
    }

    #[test]
    fn duplicate_dependency_uid_and_enabled_stale_prereq_are_handled_safely() {
        let batch = HostedBatch::new();
        // 1. Duplicate dependency UID on a patch must not trigger a false cycle.
        let a = batch.register(1, 1, false, None);
        let mut dup_deps = [[0u8; 32]; MAX_PATCH_DEPS];
        dup_deps[0] = [1u8; 32];
        dup_deps[1] = [1u8; 32];
        let dup_child = register_loaded_patch(&LoadedPatch {
            target: TEXT_BASE + 2,
            handler: TEXT_BASE + MAX_PATCHES - 1,
            exec_addr: 0,
            exec_len: 0,
            meta: PatchMeta {
                patch_uid: [2u8; 32],
                dep_count: 2,
                deps: dup_deps,
            },
            patch_epoch: 1,
            advance_epoch: false,
        })
        .unwrap();
        assert_eq!(do_sys_kpatch_enable_all(), Ok(()));
        assert_eq!(patch_state(a), Some(PatchState::Enabled));
        assert_eq!(patch_state(dup_child), Some(PatchState::Enabled));
        assert_eq!(do_sys_kpatch_disable_all(), Ok(()));

        // 2. Already-enabled stale prerequisite cannot be depended on by a new epoch-2 patch.
        let _ = kpatch_unload(dup_child);
        kpatch_enable(a).unwrap();
        let adv = batch.register(3, 2, true, None);
        kpatch_enable(adv).unwrap();
        assert_eq!(min_patch_epoch(), 2);
        let new_dep = batch.register(4, 2, false, Some(1));
        assert_eq!(kpatch_enable(new_dep), Err(Errno::EINVAL));
        assert_eq!(do_sys_kpatch_enable_all(), Err(Errno::EINVAL));
        assert_eq!(patch_state(new_dep), Some(PatchState::Registered));
    }

    #[test]
    fn unsupported_syscalls_fail_before_usercopy_or_patch_state() {
        struct DisabledOps;
        impl KernelOps for DisabledOps {
            fn is_privileged(&self) -> bool {
                panic!("disabled hook called")
            }
            unsafe fn copy_from_user(&self, _: *mut u8, _: usize, _: usize) -> Result<(), Errno> {
                panic!("disabled hook called")
            }
            unsafe fn alloc_exec(&self, _: usize) -> Result<usize, Errno> {
                panic!("disabled hook called")
            }
            unsafe fn seal_exec(&self, _: usize, _: usize) -> Result<(), Errno> {
                panic!("disabled hook called")
            }
            unsafe fn free_exec(&self, _: usize, _: usize) {
                panic!("disabled hook called")
            }
            unsafe fn make_text_writable(&self, _: usize, _: usize) -> Result<(), Errno> {
                panic!("disabled hook called")
            }
            unsafe fn make_text_readonly(&self, _: usize, _: usize) {
                panic!("disabled hook called")
            }
            fn sync_cores(&self) {
                panic!("disabled hook called")
            }
            fn flush_icache(&self, _: usize, _: usize) {
                panic!("disabled hook called")
            }
        }
        if !SUPPORTED {
            assert!(has_placeholder_keys());
            assert_eq!(trusted_key_count(), 0);
            assert!(matches!(init(&DisabledOps), Err(Errno::ENOSYS)));
            assert_eq!(
                sys_kpatch_load(usize::MAX, usize::MAX),
                Errno::ENOSYS.as_i64()
            );
            assert_eq!(sys_kpatch_enable(u64::MAX), Errno::ENOSYS.as_i64());
            assert_eq!(sys_kpatch_disable(u64::MAX), Errno::ENOSYS.as_i64());
            assert_eq!(sys_kpatch_unload(u64::MAX), Errno::ENOSYS.as_i64());
            assert_eq!(sys_kpatch_enable_all(), Errno::ENOSYS.as_i64());
            assert_eq!(sys_kpatch_disable_all(), Errno::ENOSYS.as_i64());
            assert!(matches!(kpatch_register(&[]), Err(Errno::ENOSYS)));
            assert!(matches!(kpatch_enable(u64::MAX), Err(Errno::ENOSYS)));
            assert!(matches!(kpatch_disable(u64::MAX), Err(Errno::ENOSYS)));
            assert!(matches!(kpatch_unload(u64::MAX), Err(Errno::ENOSYS)));
            assert!(patch_state(u64::MAX).is_none());
            assert!(KERNEL_OPS.get().is_none());
            assert!(PATCH_TABLE.get().is_none());
        } else {
            assert!(!has_placeholder_keys());
            assert!(trusted_key_count() >= 1);
            assert!(init(&DisabledOps).is_ok());
            assert!(matches!(kpatch_register(&[]), Err(Errno::EINVAL)));
        }
    }

    #[test]
    fn retired_state_is_terminal_and_round_trips() {
        assert_eq!(
            PatchState::from_u8(PatchState::Retired as u8),
            PatchState::Retired
        );
        assert_eq!(PatchState::from_u8(0xff), PatchState::Failed);

        // Verify ZLP3 header parsing, build_id binding, anti-rollback epoch,
        // ZLP2 downgrade rejection, and KASLR relative offset resolution.
        let payload = [0x90u8, 0xc3u8];
        let payload_sha = sha256::sha256(&payload);
        let build_id = [0x42u8; 32];
        let mut zlp3 = vec![0u8; PATCH_HEADER_LEN_V3 + PATCH_SIGNATURE_LEN + payload.len()];
        zlp3[0..4].copy_from_slice(&PATCH_MAGIC_V3);
        zlp3[4..6].copy_from_slice(&PATCH_VERSION.to_le_bytes());
        zlp3[6..8].copy_from_slice(&(PATCH_HEADER_LEN_V3 as u16).to_le_bytes());
        zlp3[8..12]
            .copy_from_slice(&(PATCH_FLAG_REL_TARGET | PATCH_FLAG_ADVANCE_EPOCH).to_le_bytes());
        zlp3[16..24].copy_from_slice(&0x120u64.to_le_bytes());
        zlp3[32..36].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        zlp3[40..72].copy_from_slice(&payload_sha);
        zlp3[72..104].copy_from_slice(&build_id);
        zlp3[104..112].copy_from_slice(&5u64.to_le_bytes());
        zlp3[PATCH_HEADER_LEN_V3 + PATCH_SIGNATURE_LEN..].copy_from_slice(&payload);

        let parsed = PatchImage::parse(&zlp3).expect("valid ZLP3 image");
        assert!(parsed.header.is_v3);
        assert_eq!(parsed.header.patch_epoch, 5);
        assert_eq!(parsed.header.kernel_build_id, build_id);
        assert!(validate_build_and_epoch(&parsed.header, &build_id, 5).is_ok());
        assert_eq!(
            validate_build_and_epoch(&parsed.header, &[0x11u8; 32], 5),
            Err(Errno::EINVAL)
        );
        assert_eq!(
            validate_build_and_epoch(&parsed.header, &build_id, 6),
            Err(Errno::EACCES)
        );

        // Non-zero reserved field or unknown flag bit must fail closed.
        let mut bad_res = zlp3.clone();
        bad_res[112] = 1;
        assert_eq!(PatchImage::parse(&bad_res).unwrap_err(), Errno::EINVAL);
        let mut bad_flag = zlp3.clone();
        bad_flag[8..12].copy_from_slice(&(1u32 << 15).to_le_bytes());
        assert_eq!(PatchImage::parse(&bad_flag).unwrap_err(), Errno::EINVAL);

        // Legacy ZLP2 has no build ID and must always be rejected (even with
        // an all-zero expected build ID and epoch 0).
        let mut zlp2 = vec![0u8; PATCH_HEADER_LEN_V2 + PATCH_SIGNATURE_LEN + payload.len()];
        zlp2[0..4].copy_from_slice(&PATCH_MAGIC_V2);
        zlp2[4..6].copy_from_slice(&PATCH_VERSION.to_le_bytes());
        zlp2[6..8].copy_from_slice(&(PATCH_HEADER_LEN_V2 as u16).to_le_bytes());
        zlp2[32..36].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        zlp2[40..72].copy_from_slice(&payload_sha);
        zlp2[PATCH_HEADER_LEN_V2 + PATCH_SIGNATURE_LEN..].copy_from_slice(&payload);
        let parsed_v2 = PatchImage::parse(&zlp2).expect("valid ZLP2 image");
        assert_eq!(
            validate_build_and_epoch(&parsed_v2.header, &[0u8; 32], 0),
            Err(Errno::EINVAL)
        );
        assert_eq!(
            validate_build_and_epoch(&parsed_v2.header, &build_id, 0),
            Err(Errno::EINVAL)
        );
        assert_eq!(
            validate_build_and_epoch(&parsed_v2.header, &[0u8; 32], 1),
            Err(Errno::EINVAL)
        );

        // Explicit-handler ZLP3 patches with empty patch_data must still get distinct UIDs.
        let empty_sha = sha256::sha256(&[]);
        let mut zlp3_a = vec![0u8; PATCH_HEADER_LEN_V3 + PATCH_SIGNATURE_LEN];
        zlp3_a[0..4].copy_from_slice(&PATCH_MAGIC_V3);
        zlp3_a[4..6].copy_from_slice(&PATCH_VERSION.to_le_bytes());
        zlp3_a[6..8].copy_from_slice(&(PATCH_HEADER_LEN_V3 as u16).to_le_bytes());
        zlp3_a[8..12]
            .copy_from_slice(&(PATCH_FLAG_REL_TARGET | PATCH_FLAG_REL_HANDLER).to_le_bytes());
        zlp3_a[16..24].copy_from_slice(&0x100u64.to_le_bytes());
        zlp3_a[24..32].copy_from_slice(&0x200u64.to_le_bytes());
        zlp3_a[40..72].copy_from_slice(&empty_sha);
        let mut zlp3_b = zlp3_a.clone();
        zlp3_b[16..24].copy_from_slice(&0x300u64.to_le_bytes());
        let (meta_a, off_a) =
            extract_patch_meta(&PatchImage::parse(&zlp3_a).expect("zlp3_a")).expect("meta_a");
        let (meta_b, off_b) =
            extract_patch_meta(&PatchImage::parse(&zlp3_b).expect("zlp3_b")).expect("meta_b");
        assert_eq!((off_a, off_b), (0, 0));
        assert_ne!(meta_a.patch_uid, meta_b.patch_uid);

        // KASLR relative target/handler resolution + overflow rejection.
        let base = 0xffff_ffff_8010_0000usize;
        assert_eq!(
            resolve_text_address(0x120, true, base),
            Ok(0xffff_ffff_8010_0120)
        );
        assert_eq!(
            resolve_text_address(u64::MAX, true, base),
            Err(Errno::EINVAL)
        );
        assert_eq!(
            resolve_text_address(0x0000_0000_0040_0000, false, base),
            Err(Errno::EINVAL)
        );
    }

    #[test]
    fn retired_exec_quarantine_deduplicates_regions() {
        let before = RETIRED_EXEC
            .lock()
            .iter()
            .filter(|entry| entry.is_some())
            .count();
        assert!(quarantine_exec(0x1000_0000, 0x1000));
        assert!(quarantine_exec(0x1000_0000, 0x1000));
        let after = RETIRED_EXEC
            .lock()
            .iter()
            .filter(|entry| entry.is_some())
            .count();
        assert_eq!(after, before + 1);

        // ECDSA P-256 low-S enforcement & multi-key rotation verification using
        // the RFC 6979 Appendix A.2.5 public test vector (no private key embedded).
        const RFC6979_PUB: [u8; 65] = [
            0x04, 0x60, 0xFE, 0xD4, 0xBA, 0x25, 0x5A, 0x9D, 0x31, 0xC9, 0x61, 0xEB, 0x74, 0xC6,
            0x35, 0x6D, 0x68, 0xC0, 0x49, 0xB8, 0x92, 0x3B, 0x61, 0xFA, 0x6C, 0xE6, 0x69, 0x62,
            0x2E, 0x60, 0xF2, 0x9F, 0xB6, 0x79, 0x03, 0xFE, 0x10, 0x08, 0xB8, 0xBC, 0x99, 0xA4,
            0x1A, 0xE9, 0xE9, 0x56, 0x28, 0xBC, 0x64, 0xF2, 0xF1, 0xB2, 0x0C, 0x2D, 0x7E, 0x9F,
            0x51, 0x77, 0xA3, 0xC2, 0x94, 0xD4, 0x46, 0x22, 0x99,
        ];
        const DIGEST: [u8; 32] = [
            0xAF, 0x2B, 0xDB, 0xE1, 0xAA, 0x9B, 0x6E, 0xC1, 0xE2, 0xAD, 0xE1, 0xD6, 0x94, 0xF4,
            0x1F, 0xC7, 0x1A, 0x83, 0x1D, 0x02, 0x68, 0xE9, 0x89, 0x15, 0x62, 0x11, 0x3D, 0x8A,
            0x62, 0xAD, 0xD1, 0xBF,
        ];
        // Original RFC 6979 s is high-S (> n/2) and must be rejected as malleable.
        const HIGH_S_SIG: [u8; 64] = [
            0xEF, 0xD4, 0x8B, 0x2A, 0xAC, 0xB6, 0xA8, 0xFD, 0x11, 0x40, 0xDD, 0x9C, 0xD4, 0x5E,
            0x81, 0xD6, 0x9D, 0x2C, 0x87, 0x7B, 0x56, 0xAA, 0xF9, 0x91, 0xC3, 0x4D, 0x0E, 0xA8,
            0x4E, 0xAF, 0x37, 0x16, 0xF7, 0xCB, 0x1C, 0x94, 0x2D, 0x65, 0x7C, 0x41, 0xD4, 0x36,
            0xC7, 0xA1, 0xB6, 0xE2, 0x9F, 0x65, 0xF3, 0xE9, 0x00, 0xDB, 0xB9, 0xAF, 0xF4, 0x06,
            0x4D, 0xC4, 0xAB, 0x2F, 0x84, 0x3A, 0xCD, 0xA8,
        ];
        // Canonical low-S counterpart (r, n - s): mathematically equivalent and <= n/2.
        const LOW_S_SIG: [u8; 64] = [
            0xEF, 0xD4, 0x8B, 0x2A, 0xAC, 0xB6, 0xA8, 0xFD, 0x11, 0x40, 0xDD, 0x9C, 0xD4, 0x5E,
            0x81, 0xD6, 0x9D, 0x2C, 0x87, 0x7B, 0x56, 0xAA, 0xF9, 0x91, 0xC3, 0x4D, 0x0E, 0xA8,
            0x4E, 0xAF, 0x37, 0x16, 0x08, 0x34, 0xE3, 0x6A, 0xD2, 0x9A, 0x83, 0xBF, 0x2B, 0xC9,
            0x38, 0x5E, 0x49, 0x1D, 0x60, 0x99, 0xC8, 0xFD, 0xF9, 0xD1, 0xED, 0x67, 0xAA, 0x7E,
            0xA5, 0xF5, 0x1F, 0x93, 0x78, 0x28, 0x57, 0xA9,
        ];
        let rotated_keys = [[0u8; 65], RFC6979_PUB];
        assert_eq!(
            ecdsa_p256::verify_prehash_any(&rotated_keys, &DIGEST, &HIGH_S_SIG),
            Err(ecdsa_p256::VerifyError::InvalidSignature)
        );
        assert_eq!(
            ecdsa_p256::verify_prehash_any(&rotated_keys, &DIGEST, &LOW_S_SIG),
            Ok(())
        );
        let mut wrong_digest = DIGEST;
        wrong_digest[31] ^= 0x01;
        assert_eq!(
            ecdsa_p256::verify_prehash_any(&rotated_keys, &wrong_digest, &LOW_S_SIG),
            Err(ecdsa_p256::VerifyError::SignatureInvalid)
        );
        assert_eq!(
            ecdsa_p256::verify_prehash_any(&[[0u8; 65]], &DIGEST, &LOW_S_SIG),
            Err(ecdsa_p256::VerifyError::NoTrustedPublicKeys)
        );
    }

    #[test]
    fn validate_patch_target_rejects_livepatch_runtime_functions() {
        let _guard = LIFECYCLE_TEST.lock();
        let protected = protected_runtime_ranges();
        let dispatch_helper_addr = dispatch_from_table as *const () as usize;
        assert!(
            protected
                .iter()
                .any(|&(base, _)| base == dispatch_helper_addr),
            "dispatch_from_table must be explicitly protected"
        );
        assert_eq!(
            validate_patch_target(dispatch_helper_addr),
            Err(Errno::EINVAL)
        );
        for (base, _) in protected {
            assert_eq!(validate_patch_target(base), Err(Errno::EINVAL));
        }
        assert_eq!(validate_patch_target(0), Err(Errno::EINVAL));
        assert!(!has_active_patches());
        assert_eq!(breakpoint_dispatch_value(0), None);

        // An Enabling slot with `bp_armed == 0` must never hijack an unclaimed/kprobe `#BP`.
        let local_tbl = [PatchSlot::new()];
        let slot = &local_tbl[0];
        let fake_target = 0xffff_ffff_8012_3456usize;
        let fake_handler = 0xffff_fffe_4100_0000usize;
        slot.target.store(fake_target, Ordering::Release);
        slot.handler.store(fake_handler, Ordering::Release);
        slot.bp_armed.store(0, Ordering::Release);
        slot.state
            .store(PatchState::Enabling as u8, Ordering::Release);
        assert_eq!(
            dispatch_from_table(&local_tbl, (fake_target + 1) as u64),
            None
        );
        // Once `bp_armed` is published right before INT3, dispatch redirects to handler.
        slot.bp_armed.store(1, Ordering::Release);
        assert_eq!(
            dispatch_from_table(&local_tbl, (fake_target + 1) as u64),
            Some(fake_handler as u64)
        );

        // Multi-patch redirect cycle detection: A -> B -> C is allowed, but
        // closing C -> A or B -> A must be rejected.
        let cycle_tbl = [PatchSlot::new(), PatchSlot::new(), PatchSlot::new()];
        let addr_a = 0xffff_ffff_8010_1000usize;
        let addr_b = 0xffff_ffff_8010_2000usize;
        let addr_c = 0xffff_ffff_8010_3000usize;
        cycle_tbl[0].target.store(addr_a, Ordering::Release);
        cycle_tbl[0].handler.store(addr_b, Ordering::Release);
        cycle_tbl[0]
            .state
            .store(PatchState::Registered as u8, Ordering::Release);
        assert!(would_create_redirect_cycle(&cycle_tbl, addr_b, addr_a));
        assert!(would_create_redirect_cycle(&cycle_tbl, addr_c, addr_c));
        assert!(!would_create_redirect_cycle(&cycle_tbl, addr_b, addr_c));
        cycle_tbl[1].target.store(addr_b, Ordering::Release);
        cycle_tbl[1].handler.store(addr_c, Ordering::Release);
        cycle_tbl[1]
            .state
            .store(PatchState::Registered as u8, Ordering::Release);
        assert!(would_create_redirect_cycle(&cycle_tbl, addr_c, addr_a));
        assert!(!would_create_redirect_cycle(
            &cycle_tbl,
            addr_c,
            0xffff_ffff_8010_4000
        ));

        // Independent patches can run before a later epoch advance.
        let mut floor = 0u64;
        assert_eq!(step_projected_epoch_floor(&mut floor, 1, false), Ok(()));
        assert_eq!(floor, 0);
        assert_eq!(step_projected_epoch_floor(&mut floor, 2, true), Ok(()));
        assert_eq!(floor, 2);

        // Conversely, advancing to epoch 2 before a subsequent epoch-1 patch fails.
        let mut floor2 = 0u64;
        assert_eq!(step_projected_epoch_floor(&mut floor2, 2, true), Ok(()));
        assert_eq!(floor2, 2);
        assert_eq!(
            step_projected_epoch_floor(&mut floor2, 1, false),
            Err(Errno::EACCES)
        );

        // Dependent gating: prerequisite A cannot be disabled while dependent B
        // is `Enabling`, `Enabled`, or `Disabling` (detour may still be armed).
        let dep_tbl = [PatchSlot::new(), PatchSlot::new()];
        let uid_a = [0xAAu8; 32];
        let uid_b = [0xBBu8; 32];
        let mut dep_meta = [None, None];
        dep_meta[0] = Some(PatchMeta {
            patch_uid: uid_a,
            dep_count: 0,
            deps: [[0u8; 32]; MAX_PATCH_DEPS],
        });
        let mut b_deps = [[0u8; 32]; MAX_PATCH_DEPS];
        b_deps[0] = uid_a;
        dep_meta[1] = Some(PatchMeta {
            patch_uid: uid_b,
            dep_count: 1,
            deps: b_deps,
        });
        dep_tbl[0]
            .state
            .store(PatchState::Enabled as u8, Ordering::Release);
        for active_state in [
            PatchState::Enabling,
            PatchState::Enabled,
            PatchState::Disabling,
        ] {
            dep_tbl[1]
                .state
                .store(active_state as u8, Ordering::Release);
            assert_eq!(
                check_no_dependents_in_tables(&dep_tbl, &dep_meta, 0),
                Err(Errno::EBUSY)
            );
        }
        dep_tbl[1]
            .state
            .store(PatchState::Disabled as u8, Ordering::Release);
        assert_eq!(
            check_no_dependents_in_tables(&dep_tbl, &dep_meta, 0),
            Ok(())
        );

        // Epoch-compatible topological sort: even when an epoch-2 advancing patch
        // occupies slot 0 (after slot reuse) ahead of an independent epoch-1
        // non-advancing patch in slot 1, the non-advancing patch runs first.
        let mk_node = |id: u64,
                       uid_byte: u8,
                       dep_byte: Option<u8>,
                       epoch: u64,
                       advance: bool|
         -> PatchTopoNode {
            let mut deps = [[0u8; 32]; MAX_PATCH_DEPS];
            let dep_count = if let Some(b) = dep_byte {
                deps[0] = [b; 32];
                1
            } else {
                0
            };
            PatchTopoNode {
                id,
                meta: PatchMeta {
                    patch_uid: [uid_byte; 32],
                    dep_count,
                    deps,
                },
                is_enabled: false,
                patch_epoch: epoch,
                advance_epoch: advance,
            }
        };
        let slot_reuse_nodes = [
            mk_node(3, 0x22, None, 2, true), // slot 0: reused for epoch-2 advancing
            mk_node(2, 0x11, None, 1, false), // slot 1: independent epoch-1 non-advancing
        ];
        let sorted_ids = |nodes: &[PatchTopoNode]| {
            topo_sort_nodes(nodes).map(|order| order.iter().map(|n| n.id).collect::<Vec<_>>())
        };
        assert_eq!(sorted_ids(&slot_reuse_nodes), Ok(vec![2, 3]));
        let mut floor_sim = 0u64;
        for &id in &[2u64, 3u64] {
            let n = slot_reuse_nodes.iter().find(|n| n.id == id).unwrap();
            assert_eq!(
                step_projected_epoch_floor(&mut floor_sim, n.patch_epoch, n.advance_epoch),
                Ok(())
            );
        }
        assert_eq!(floor_sim, 2);

        // Lowest advancing epoch runs before higher advancing epoch, unlocking
        // its non-advancing epoch-3 child before the epoch-5 advance raises the floor.
        let multi_adv_nodes = [
            mk_node(10, 0x50, None, 5, true),
            mk_node(11, 0x30, Some(0x20), 3, false),
            mk_node(12, 0x20, None, 2, true),
        ];
        assert_eq!(sorted_ids(&multi_adv_nodes), Ok(vec![12, 11, 10]));
    }

    #[test]
    fn validate_build_and_epoch_rejects_zero_build_id_and_legacy_zlp2() {
        let payload = [0x90u8, 0xc3u8];
        let payload_sha = sha256::sha256(&payload);
        let kernel_bid = [0xA5u8; 32];
        let other_bid = [0x5Au8; 32];

        let make_zlp3 = |bid: [u8; 32], epoch: u64| -> PatchHeader {
            let mut img = vec![0u8; PATCH_HEADER_LEN_V3 + PATCH_SIGNATURE_LEN + payload.len()];
            img[0..4].copy_from_slice(&PATCH_MAGIC_V3);
            img[4..6].copy_from_slice(&PATCH_VERSION.to_le_bytes());
            img[6..8].copy_from_slice(&(PATCH_HEADER_LEN_V3 as u16).to_le_bytes());
            img[8..12].copy_from_slice(&PATCH_FLAG_REL_TARGET.to_le_bytes());
            img[16..24].copy_from_slice(&0x120u64.to_le_bytes());
            img[32..36].copy_from_slice(&(payload.len() as u32).to_le_bytes());
            img[40..72].copy_from_slice(&payload_sha);
            img[72..104].copy_from_slice(&bid);
            img[104..112].copy_from_slice(&epoch.to_le_bytes());
            img[PATCH_HEADER_LEN_V3 + PATCH_SIGNATURE_LEN..].copy_from_slice(&payload);
            PatchImage::parse(&img).expect("parse zlp3").header
        };

        let zero_bid_hdr = make_zlp3([0u8; 32], 1);
        let bound_hdr = make_zlp3(kernel_bid, 3);

        // Zero never means "skip": all-zero kernel build ID or all-zero patch
        // build ID must always be rejected.
        assert_eq!(
            validate_build_and_epoch(&zero_bid_hdr, &[0u8; 32], 0),
            Err(Errno::EINVAL)
        );
        assert_eq!(
            validate_build_and_epoch(&zero_bid_hdr, &kernel_bid, 0),
            Err(Errno::EINVAL)
        );
        assert_eq!(
            validate_build_and_epoch(&bound_hdr, &[0u8; 32], 0),
            Err(Errno::EINVAL)
        );
        assert_eq!(
            validate_build_and_epoch(&bound_hdr, &other_bid, 0),
            Err(Errno::EINVAL)
        );
        // Matching non-zero build ID enforces epoch floor.
        assert_eq!(validate_build_and_epoch(&bound_hdr, &kernel_bid, 3), Ok(()));
        assert_eq!(
            validate_build_and_epoch(&bound_hdr, &kernel_bid, 4),
            Err(Errno::EACCES)
        );
    }

    #[cfg(not(feature = "insecure-ecdsa-stub"))]
    #[test]
    fn verify_patch_authenticity_refuses_valid_image_when_fips_failed() {
        use p256::elliptic_curve::ops::Reduce;
        use p256::elliptic_curve::point::AffineCoordinates;
        use p256::elliptic_curve::scalar::IsHigh;
        use p256::elliptic_curve::sec1::ToEncodedPoint;
        use p256::{FieldBytes, ProjectivePoint, Scalar, U256};

        struct FipsResetGuard;
        impl Drop for FipsResetGuard {
            fn drop(&mut self) {
                crypto::fips::reset_fips_state_for_test();
            }
        }
        let _reset = FipsResetGuard;
        crypto::fips::reset_fips_state_for_test();

        // Deterministic test-only P-256 keypair + deterministic test nonce k.
        let d = Scalar::from(0x1357_9BDF_2468_ACE1u64);
        let pub_affine = (ProjectivePoint::GENERATOR * d).to_affine();
        let pub_point = pub_affine.to_encoded_point(false);
        let pub_key: [u8; 65] = pub_point
            .as_bytes()
            .try_into()
            .expect("uncompressed P-256 SEC1 key is 65 bytes");

        // Construct a valid ZLP3 patch image and compute SHA-256(header || payload).
        let payload = [0x90u8, 0xc3u8];
        let payload_sha = sha256::sha256(&payload);
        let build_id = [0x7Au8; 32];
        let mut raw = vec![0u8; PATCH_HEADER_LEN_V3 + PATCH_SIGNATURE_LEN + payload.len()];
        raw[0..4].copy_from_slice(&PATCH_MAGIC_V3);
        raw[4..6].copy_from_slice(&PATCH_VERSION.to_le_bytes());
        raw[6..8].copy_from_slice(&(PATCH_HEADER_LEN_V3 as u16).to_le_bytes());
        raw[8..12].copy_from_slice(&PATCH_FLAG_REL_TARGET.to_le_bytes());
        raw[16..24].copy_from_slice(&0x120u64.to_le_bytes());
        raw[32..36].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        raw[40..72].copy_from_slice(&payload_sha);
        raw[72..104].copy_from_slice(&build_id);
        raw[104..112].copy_from_slice(&1u64.to_le_bytes());
        raw[PATCH_HEADER_LEN_V3 + PATCH_SIGNATURE_LEN..].copy_from_slice(&payload);

        let mut h = sha256::Sha256::new();
        h.update(&raw[..PATCH_HEADER_LEN_V3]);
        h.update(&payload);
        let digest = h.finalize();

        let k = Scalar::from(0x2468_ACE1_1357_9BDFu64);
        let r_point = (ProjectivePoint::GENERATOR * k).to_affine();
        let r = <Scalar as Reduce<U256>>::reduce_bytes(&r_point.x());
        let z = <Scalar as Reduce<U256>>::reduce_bytes(&FieldBytes::from(digest));
        let k_inv = k.invert().expect("non-zero nonce is invertible");
        let mut s = k_inv * (z + r * d);
        if bool::from(s.is_high()) {
            s = -s;
        }
        let mut sig = [0u8; 64];
        sig[..32].copy_from_slice(&r.to_bytes());
        sig[32..].copy_from_slice(&s.to_bytes());
        raw[PATCH_HEADER_LEN_V3..PATCH_HEADER_LEN_V3 + PATCH_SIGNATURE_LEN].copy_from_slice(&sig);

        let parsed = PatchImage::parse(&raw).expect("valid signed ZLP3 image");
        let keys = [pub_key];

        // Validly signed image passes while FIPS is Disabled (0) or Enabled (1).
        assert_eq!(verify_patch_authenticity_with_keys(&parsed, &keys), Ok(()));
        crypto::fips::set_fips_state_for_test(1);
        assert_eq!(verify_patch_authenticity_with_keys(&parsed, &keys), Ok(()));

        // Once FipsState::Failed (2) is forced, the exact same validly signed
        // image MUST be refused fail-closed.
        crypto::fips::set_fips_state_for_test(2);
        assert_eq!(
            verify_patch_authenticity_with_keys(&parsed, &keys),
            Err(Errno::ENOSYS)
        );
    }

    #[test]
    fn patch_slot_alignment_and_sorted_detour_index_dispatch() {
        assert_eq!(core::mem::align_of::<PatchSlot>(), 64);
        assert_eq!(core::mem::align_of::<ActiveDetourIndex>(), 64);

        let batch = HostedBatch::new();
        // Register and enable patches in non-monotonic target order to exercise
        // sorted insertion, O(log K) binary search, and removal on disable.
        let id_hi = batch.register(30, 1, false, None);
        let id_lo = batch.register(5, 1, false, None);
        let id_mid = batch.register(17, 1, false, None);

        kpatch_enable(id_hi).unwrap();
        kpatch_enable(id_lo).unwrap();
        kpatch_enable(id_mid).unwrap();

        let expected_handler = (TEXT_BASE + MAX_PATCHES) as u64;
        for uid in [5usize, 17, 30] {
            let hit_rip = (TEXT_BASE + uid + 1) as u64;
            assert_eq!(
                ACTIVE_DETOURS.lookup(TEXT_BASE + uid),
                Ok(Some(expected_handler))
            );
            assert_eq!(breakpoint_dispatch_value(hit_rip), Some(expected_handler));
        }
        // Unpatched neighbor right next to an armed target must not match.
        assert_eq!(ACTIVE_DETOURS.lookup(TEXT_BASE + 16), Ok(None));
        assert_eq!(breakpoint_dispatch_value((TEXT_BASE + 16 + 1) as u64), None);

        // Simulate an in-progress seqlock write (odd seq) and verify
        // `breakpoint_dispatch_value` falls back to `dispatch_from_table`.
        let saved_seq = ACTIVE_DETOURS.seq.load(Ordering::Relaxed);
        ACTIVE_DETOURS
            .seq
            .store(saved_seq.wrapping_add(1), Ordering::Release);
        assert_eq!(ACTIVE_DETOURS.lookup(TEXT_BASE + 17), Err(()));
        assert_eq!(
            breakpoint_dispatch_value((TEXT_BASE + 17 + 1) as u64),
            Some(expected_handler)
        );
        ACTIVE_DETOURS.seq.store(saved_seq, Ordering::Release);

        // Disabling removes the entry from the sorted index without disturbing siblings.
        kpatch_disable(id_mid).unwrap();
        assert_eq!(ACTIVE_DETOURS.lookup(TEXT_BASE + 17), Ok(None));
        assert_eq!(breakpoint_dispatch_value((TEXT_BASE + 17 + 1) as u64), None);
        assert_eq!(
            breakpoint_dispatch_value((TEXT_BASE + 5 + 1) as u64),
            Some(expected_handler)
        );
        assert_eq!(
            breakpoint_dispatch_value((TEXT_BASE + 30 + 1) as u64),
            Some(expected_handler)
        );

        // Verify exact-range protection (no 4 KiB spillover onto adjacent addresses).
        for (base, span) in protected_runtime_ranges() {
            assert!(
                span <= 1,
                "hosted runtime guard must not use 4 KiB guesswork"
            );
            assert!(base != 0);
        }
        let adjacent_ok = TEXT_BASE + 40;
        assert_eq!(validate_patch_target(adjacent_ok), Ok(()));
    }
}

/// Check if address is within kernel.text section.
#[inline]
fn is_in_kernel_text(addr: usize) -> bool {
    let (start, end) = kernel_text_bounds();
    start != 0 && start < end && addr >= start && addr < end
}

/// Check if address is within a patch's exec allocation.
#[inline]
fn is_in_exec_alloc(addr: usize, exec_addr: usize, exec_len: usize) -> bool {
    if exec_addr == 0 || exec_len == 0 {
        return false;
    }
    match exec_addr.checked_add(exec_len) {
        Some(end) => addr >= exec_addr && addr < end,
        None => false,
    }
}

/// Validate patch target is within mapped kernel.text and does not overlap
/// livepatch's own `#BP` dispatch or text-patching runtime functions.
#[inline]
fn validate_patch_target(target: usize) -> Result<(), Errno> {
    // Target must always be within mapped kernel .text.
    if target == 0 || !is_kernel_canonical_u64(target as u64) || !is_in_kernel_text(target) {
        return Err(Errno::EINVAL);
    }
    // Reject patching livepatch's own #BP / text-patching helpers to prevent
    // recursive #BP -> #DF -> triple-fault reboot.
    for (base, span) in protected_runtime_ranges() {
        if base != 0 && target >= base && target < base.saturating_add(span) {
            return Err(Errno::EINVAL);
        }
    }
    Ok(())
}

/// Validate handler is in kernel.text or within this patch's exec allocation.
#[inline]
fn validate_patch_handler(handler: usize, exec_addr: usize, exec_len: usize) -> Result<(), Errno> {
    // Handler must be in kernel .text or within this patch's approved exec allocation.
    if handler == 0 || !is_kernel_canonical_u64(handler as u64) {
        return Err(Errno::EINVAL);
    }
    if is_in_kernel_text(handler) || is_in_exec_alloc(handler, exec_addr, exec_len) {
        return Ok(());
    }
    Err(Errno::EINVAL)
}

// ============================================================================
// Minimal SHA-256 (no_std)
// ============================================================================

// Use shared crypto crate instead of duplicate SHA-256 implementation.
// The previous inline `mod sha256` has been replaced by the canonical implementation
// in the `crypto` crate, ensuring both livepatch and audit use the same KAT-validated
// code path.
mod sha256 {
    pub use crypto::sha256::Sha256;

    /// Convenience function matching the original API.
    pub fn sha256(data: &[u8]) -> [u8; 32] {
        Sha256::digest(data)
    }
}
