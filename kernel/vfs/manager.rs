//! VFS Manager
//!
//! Provides the central VFS operations including:
//! - Mount table management
//! - Path resolution
//! - Global file operations (open, stat, etc.)
//! - Syscall callback registration
//! - DAC (Discretionary Access Control) permission enforcement
//! - LSM (Linux Security Module) hook integration

use crate::cgroupfs::CgroupFs;
use crate::devfs::DevFs;
use crate::procfs::ProcFs;
use crate::ramfs::RamFs;
use crate::traits::{FileHandle, FileSystem, Inode, PreparedFileHandle};
use crate::types::{DirEntry, FileMode, FileType, FsError, OpenFlags, ResolveFlags, Stat};
use alloc::collections::TryReserveError;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use block::BlockDevice;
use cap::NamespaceId;
use kernel_core::{FileDescriptor, MountNamespace, SyscallError, VfsStat, ROOT_MNT_NAMESPACE};
use mm::fallible_map::FallibleOrderedMap;
use spin::RwLock;

// Import LSM hooks for MAC enforcement
use lsm::{FileCtx as LsmFileCtx, OpenFlags as LsmOpenFlags, ProcessCtx as LsmProcessCtx};

#[cfg(feature = "open_fault_probe")]
#[path = "open_fault_probe.rs"]
mod open_fault_probe;

/// Return `true` iff `inode` is backed by a userspace-blocking filesystem
/// (FUSE, virtiofs, or an OverlayFS mount with a userspace-blocking layer)
/// that must not be used as an asynchronous kernel accounting target.
pub(crate) fn is_userspace_backed_inode(inode: &dyn Inode) -> bool {
    if crate::fuse::is_fuse_inode(inode) || crate::virtiofs::is_virtiofs_inode(inode) {
        return true;
    }
    if let Some(ovl) = inode
        .as_any()
        .downcast_ref::<crate::overlayfs::OverlayInode>()
    {
        return ovl.is_userspace_backed();
    }
    false
}

/// Validate that an already-opened [`crate::traits::FileHandle`] is a writable
/// regular file on a kernel-backed (non-userspace-blocking) storage filesystem
/// suitable for BSD process accounting (`acct(2)`), appendable for another
/// 64-byte record, and aligned to 64-byte `struct acct_v3` record boundaries.
pub(crate) fn validate_acct_file_handle_fs_err(
    handle: &crate::traits::FileHandle,
) -> Result<(), FsError> {
    if handle.filesystem().is_userspace_blocking()
        || is_userspace_backed_inode(handle.inode().as_ref())
    {
        return Err(FsError::PermDenied);
    }
    let st = handle.inode().stat()?;
    if st.mode.is_dir() {
        return Err(FsError::IsDir);
    }
    if !st.mode.is_file() {
        return Err(FsError::PermDenied);
    }
    if handle.filesystem().is_inherently_readonly()
        || handle.pinned_mount().is_some_and(|m| m.is_readonly())
    {
        return Err(FsError::ReadOnly);
    }
    if !handle.filesystem().supports_acct_target() {
        return Err(FsError::PermDenied);
    }
    if crate::traits::inode_is_write_blocked(handle.inode().as_ref()) {
        return Err(FsError::Busy);
    }
    handle.inode().check_acct_appendable(64)?;
    if !st.size.is_multiple_of(64) {
        return Err(FsError::Io);
    }
    Ok(())
}

/// Test helper wrapping [`validate_acct_file_handle_fs_err`] in `SyscallError`.
#[cfg(test)]
pub(crate) fn validate_acct_file_handle(
    handle: &crate::traits::FileHandle,
) -> Result<(), SyscallError> {
    validate_acct_file_handle_fs_err(handle).map_err(fs_error_to_syscall)
}

/// Atomically append one 64-byte `acct_v3` record to `handle`, verifying EOF
/// alignment under the inode's append serialization lock (zero TOCTOU with
/// concurrent writers or truncations).
pub(crate) fn append_acct_record_to_handle(
    handle: &crate::traits::FileHandle,
    buf: &[u8],
) -> Result<usize, SyscallError> {
    if buf.is_empty() {
        return Ok(0);
    }
    handle
        .append_aligned(buf, buf.len() as u64)
        .map_err(fs_error_to_syscall)
}

/// Persist any buffered accounting writes on `handle` (including backing
/// filesystem metadata and journal checkpointing) through the descriptor's own
/// pinned filesystem reference so records survive `MNT_DETACH` + power-off even
/// while other references keep the detached filesystem alive.
pub(crate) fn sync_acct_target_handle(
    handle: &crate::traits::FileHandle,
) -> Result<(), SyscallError> {
    let fsync_res = handle.fsync();
    let shutdown_res = handle.filesystem().shutdown_sync();
    fsync_res.and(shutdown_res).map_err(fs_error_to_syscall)
}

#[cfg(test)]
pub(crate) static TEST_HASH_PATH_CALLS: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Cryptographic path identifier for LSM contexts.  Policy decisions must not
/// be keyed by a forgeable FNV hash: an attacker who can choose a colliding
/// path could otherwise alias another policy entry.  The first eight bytes of
/// the canonical SHA-256 digest retain the existing u64 ABI while removing the
/// practical collision attack.
#[inline]
pub(crate) fn hash_path(path: &str) -> u64 {
    #[cfg(test)]
    {
        // Test-only call counter, never an identity. lint-fetch-add: allow
        TEST_HASH_PATH_CALLS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    }
    let digest = kernel_crypto::sha256::Sha256::digest(path.as_bytes());
    u64::from_le_bytes(
        digest[..8]
            .try_into()
            .expect("SHA-256 prefix is eight bytes"),
    )
}

// ============================================================================
// Fallible string / buffer helpers (D2-ERR-RECOVERY residual)
// ============================================================================
//
// Symlink resolution and readlink must not allocate infallibly after the
// lookup has begun (recoverable API → ENOMEM, not kernel OOM panic). These
// helpers mirror the try_clone_from key-copy pattern (manager.rs:239-241).

/// Fallibly allocate and zero a byte buffer of length `len` (at least 1).
fn try_zeroed_buf(len: usize) -> Result<Vec<u8>, FsError> {
    let n = len.max(1);
    let mut buf = Vec::new();
    buf.try_reserve_exact(n).map_err(|_| FsError::NoMem)?;
    buf.resize(n, 0u8);
    Ok(buf)
}

/// Fallibly copy UTF-8 bytes into an owned `String`.
fn try_string_from_utf8_slice(bytes: &[u8]) -> Result<String, FsError> {
    let s = core::str::from_utf8(bytes).map_err(|_| FsError::Invalid)?;
    try_string_from_str(s)
}

/// Fallibly clone a `&str` into an owned `String`.
fn try_string_from_str(s: &str) -> Result<String, FsError> {
    let mut out = String::new();
    out.try_reserve(s.len()).map_err(|_| FsError::NoMem)?;
    out.push_str(s);
    Ok(out)
}

/// Fallibly join path segments with a single leading `/` and `/` separators.
/// Empty `parts` yields `"/"`.
fn try_join_path_components(parts: &[&str]) -> Result<String, FsError> {
    try_join_path_iter(parts.iter().copied())
}

/// Allocation-fallible path joining directly from a cloneable component
/// iterator. This avoids first materializing attacker-controlled components in
/// an infallibly growing `Vec<&str>`.
fn try_join_path_iter<'a, I>(parts: I) -> Result<String, FsError>
where
    I: Iterator<Item = &'a str> + Clone,
{
    let mut need = 1usize; // leading '/'
    let mut count = 0usize;
    for p in parts.clone() {
        if count > 0 {
            need = need.checked_add(1).ok_or(FsError::NoMem)?;
        }
        need = need.checked_add(p.len()).ok_or(FsError::NoMem)?;
        count = count.checked_add(1).ok_or(FsError::NoMem)?;
    }
    let mut out = String::new();
    out.try_reserve(need).map_err(|_| FsError::NoMem)?;
    out.push('/');
    for (i, p) in parts.enumerate() {
        if i > 0 {
            out.push('/');
        }
        out.push_str(p);
    }
    Ok(out)
}

/// Fallibly concatenate `a` + `b` with capacity pre-reserve.
fn try_concat_strs(a: &str, b: &str) -> Result<String, FsError> {
    let need = a.len().checked_add(b.len()).ok_or(FsError::NoMem)?;
    let mut out = String::new();
    out.try_reserve(need).map_err(|_| FsError::NoMem)?;
    out.push_str(a);
    out.push_str(b);
    Ok(out)
}

/// Fallibly build `prefix + '/' + rest` when prefix does not already end with `/`.
fn try_join_two(prefix: &str, rest: &str) -> Result<String, FsError> {
    if rest.is_empty() {
        return try_string_from_str(prefix);
    }
    if prefix.is_empty() || prefix == "/" {
        if rest.starts_with('/') {
            return try_string_from_str(rest);
        }
        return try_concat_strs("/", rest);
    }
    if prefix.ends_with('/') {
        return try_concat_strs(prefix, rest.trim_start_matches('/'));
    }
    let rest = rest.trim_start_matches('/');
    let need = prefix
        .len()
        .checked_add(1)
        .and_then(|n| n.checked_add(rest.len()))
        .ok_or(FsError::NoMem)?;
    let mut out = String::new();
    out.try_reserve(need).map_err(|_| FsError::NoMem)?;
    out.push_str(prefix);
    out.push('/');
    out.push_str(rest);
    Ok(out)
}

/// Pure host-ID DAC decision using explicit capabilities (`CAP_DAC_OVERRIDE` /
/// `CAP_DAC_READ_SEARCH`) rather than an implicit `uid == 0` bypass (N-5).
///
/// Unmapped user-namespace IDs (`None`) never match any inode owner or group
/// (including `0` and `65534`) and fall through cleanly to the `other` bits.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn permission_bits_allow_with_caps(
    fsuid: Option<u32>,
    fsgid: Option<u32>,
    supplementary: &[u32],
    stat: &Stat,
    need_read: bool,
    need_write: bool,
    need_exec: bool,
    can_dac_override: bool,
    can_dac_read_search: bool,
) -> bool {
    permission_bits_allow_dac(
        fsuid,
        fsgid,
        supplementary,
        stat.mode.perm,
        stat.uid,
        stat.gid,
        need_read,
        need_write,
        need_exec,
        can_dac_override,
        can_dac_read_search,
        stat.mode.is_dir(),
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn permission_bits_allow_strict_opt(
    euid: Option<u32>,
    egid: Option<u32>,
    supplementary: &[u32],
    perm: u16,
    uid: Option<u32>,
    gid: Option<u32>,
    need_read: bool,
    need_write: bool,
    need_exec: bool,
) -> bool {
    // Unmapped owner/group (`None` on an idmapped mount) NEVER matches any
    // caller ID (including `65534`), falling through strictly to `other` bits.
    let check_bits = if uid.is_some() && euid == uid {
        (perm >> 6) & 0o7
    } else if let Some(g) = gid {
        if egid == Some(g) || supplementary.iter().any(|&sg| sg == g) {
            (perm >> 3) & 0o7
        } else {
            perm & 0o7
        }
    } else {
        perm & 0o7
    };

    if need_read && (check_bits & 0o4) == 0 {
        return false;
    }
    if need_write && (check_bits & 0o2) == 0 {
        return false;
    }
    if need_exec && (check_bits & 0o1) == 0 {
        return false;
    }

    true
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn permission_bits_allow_strict(
    euid: Option<u32>,
    egid: Option<u32>,
    supplementary: &[u32],
    perm: u16,
    uid: u32,
    gid: u32,
    need_read: bool,
    need_write: bool,
    need_exec: bool,
) -> bool {
    permission_bits_allow_strict_opt(
        euid,
        egid,
        supplementary,
        perm,
        Some(uid),
        Some(gid),
        need_read,
        need_write,
        need_exec,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn permission_bits_allow_dac_opt(
    fsuid: Option<u32>,
    fsgid: Option<u32>,
    supplementary: &[u32],
    perm: u16,
    uid: Option<u32>,
    gid: Option<u32>,
    need_read: bool,
    need_write: bool,
    need_exec: bool,
    can_dac_override: bool,
    can_dac_read_search: bool,
    is_dir: bool,
) -> bool {
    // N-5: Never treat bare `uid == 0` as an unconditional DAC bypass; honor
    // explicit `CAP_DAC_READ_SEARCH` and `CAP_DAC_OVERRIDE` matching Linux
    // `generic_permission`. Check capability fast-paths first (pure boolean
    // disjunction with strict DAC below) to avoid owner/group/supplementary
    // scans on privileged root-with-caps paths.
    if is_dir {
        if can_dac_override || (!need_write && can_dac_read_search) {
            return true;
        }
    } else if (!need_write && !need_exec && can_dac_read_search)
        || (can_dac_override && (!need_exec || (perm & 0o111) != 0))
    {
        return true;
    }
    permission_bits_allow_strict_opt(
        fsuid,
        fsgid,
        supplementary,
        perm,
        uid,
        gid,
        need_read,
        need_write,
        need_exec,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn permission_bits_allow_dac(
    fsuid: Option<u32>,
    fsgid: Option<u32>,
    supplementary: &[u32],
    perm: u16,
    uid: u32,
    gid: u32,
    need_read: bool,
    need_write: bool,
    need_exec: bool,
    can_dac_override: bool,
    can_dac_read_search: bool,
    is_dir: bool,
) -> bool {
    permission_bits_allow_dac_opt(
        fsuid,
        fsgid,
        supplementary,
        perm,
        Some(uid),
        Some(gid),
        need_read,
        need_write,
        need_exec,
        can_dac_override,
        can_dac_read_search,
        is_dir,
    )
}

pub(crate) struct FsRegistryEntry {
    pub(crate) fs: Arc<dyn FileSystem>,
    pub(crate) lifecycle: Arc<crate::path::FsLifecycle>,
}

pub(crate) struct VfsSharedRegistry {
    pub(crate) mount_tables:
        RwLock<mm::AdmittedMap<NamespaceId, Arc<crate::path::NamespaceMountTable>>>,
    pub(crate) exec_handles:
        RwLock<mm::AdmittedVec<alloc::sync::Weak<crate::path::ExecFileHandle>>>,
    /// Persistent per-filesystem-instance lifecycle registry keyed by
    /// `fs_identity(&fs)`. Keeps each live or pending-shutdown filesystem
    /// discoverable for finalization and reboot without contributing logical
    /// ownership to `FsLifecycle`.
    pub(crate) fs_registry: RwLock<mm::AdmittedMap<usize, FsRegistryEntry>>,
    /// Weak registry of live detached `PinnedMountTree`s (created by
    /// `open_tree(OPEN_TREE_CLONE)` or materialized `fsmount` descriptors).
    /// Stored inside `VfsSharedRegistry` so both ordinary/lazy unmounts AND
    /// post-RPC foreign-detach callbacks retire vacated peer groups in place.
    /// Lock order: `mt_state -> topology -> mount_tables -> table.view -> detached_trees -> tree.nodes`.
    pub(crate) detached_trees:
        RwLock<mm::AdmittedVec<alloc::sync::Weak<operations::PinnedMountTree>>>,
    pub(crate) unlocked_mutations: spin::Mutex<operations::UnlockedMutationsPool>,
    /// Zero-allocation intrusive retirement list for `Arc<ExecFileHandle>` (and
    /// their displaced parent inodes) when `ForeignDetachGuard` encounters OOM
    /// on post-RPC publication; drained strictly outside `topology`.
    pub(crate) deferred_exec_retire: spin::Mutex<Option<Arc<crate::path::ExecFileHandle>>>,
    /// Zero-allocation intrusive retirement list for `Arc<Mount>` carrying
    /// displaced `CoveredEntry::parent_inode` references under OOM; drained
    /// strictly outside `topology`.
    pub(crate) deferred_mount_inode_retire: spin::Mutex<Option<Arc<crate::path::Mount>>>,
    /// Lock-free flag set whenever `deferred_exec_retire` or
    /// `deferred_mount_inode_retire` is non-empty, used by
    /// `acquire_topology_write_draining` to ensure every `ExecFileHandle` and
    /// `Mount` has a clear intrusive retirement slot before entering any
    /// `topology::write()` mutation.
    pub(crate) has_pending_intrusive_retire: core::sync::atomic::AtomicBool,
    /// Weak registry of live non-directory open-file breadcrumbs keyed by
    /// `(fs_id, ino, reg_id)` for O(log F) live rename tracking of `/proc/PID/fd/N`
    /// and `/dev/fd/N` without any directory scan or BFS.
    pub(crate) open_fd_locations: RwLock<
        mm::AdmittedMap<(u64, u64, u64), alloc::sync::Weak<crate::traits::OpenFdBreadcrumb>>,
    >,
    /// Monotonic registration ID counter for `open_fd_locations`.
    pub(crate) next_open_fd_reg_id: core::sync::atomic::AtomicU64,
    /// Set if an `OpenFdBreadcrumb::drop` could not immediately acquire
    /// `open_fd_locations.write()`, prompting the next lookup/update to prune.
    pub(crate) open_fd_locations_dirty: core::sync::atomic::AtomicBool,
    pub(crate) _charge: mm::HeapCharge,
}

/// Global VFS registry; namespace identities own tables through their destruction hook.
pub struct Vfs {
    shared: spin::Once<Arc<VfsSharedRegistry>>,
    /// Lock-free cached handle for the immortal root mount namespace (`id == 0`),
    /// avoiding `mount_tables.read()` + `BTreeMap` lookup on every root-ns open.
    root_mount_table: spin::Once<Arc<crate::path::NamespaceMountTable>>,
    /// Writable root `RamFs` mounted at `/` during `Vfs::init()`, used to unpack
    /// a bootloader-loaded initramfs archive directly into `/`.
    root_ramfs: spin::Once<Arc<RamFs>>,
    devfs: RwLock<Option<Arc<DevFs>>>,
    /// Shared superblock-level write gate for the singleton `DevFs` instance
    /// mounted at `/dev` and any subsequent `devtmpfs`/`devfs` mounts.
    devfs_write_state: RwLock<Option<Arc<crate::path::FsWriteState>>>,
    devpts: RwLock<Option<Arc<crate::devpts::DevPtsFs>>>,
    retirement: RwLock<Option<Arc<crate::topology::Retirement<crate::path::Mount>>>>,
    /// Lazily-allocated count of `PENDING(0)` entries in `fs_registry` awaiting
    /// safe process-context `shutdown_sync()` (charged to `HeapClass::Vfs`).
    pending_shutdown_count: RwLock<Option<Arc<crate::path::PendingShutdownCounter>>>,
    /// Monotonic sequence generator for multi-mount/peer propagation
    /// transactions (allocated exclusively under `topology::write()`).
    tx_next_seq: core::sync::atomic::AtomicU64,
    /// Highest committed propagation transaction sequence number. Any mount
    /// with `MountState::tx_seq > tx_committed_seq` is still provisional and
    /// excluded from filesystem visibility snapshots until a single Release
    /// store publishes the entire transaction atomically across all namespaces.
    tx_committed_seq: core::sync::atomic::AtomicU64,
    /// Intrusive singly-linked list head of namespace mount tables pending
    /// removal and peer-group retirement (queued when `remove_namespace_id`
    /// runs while `topology` is contended/re-entered). Uses each table's
    /// embedded `next_pending_retire` link so enqueueing is strictly O(1) and
    /// allocation-free; drained as a complete batch under `topology::write()`
    /// on `ReadGuard`/`WriteGuard` drop and before propagation/unmount
    /// transactions.
    pending_retired_ns_head: spin::Mutex<Option<Arc<crate::path::NamespaceMountTable>>>,
}

impl Vfs {
    /// Return the global `DevFs` instance if mounted.
    pub(crate) fn devfs_arc(&self) -> Option<Arc<DevFs>> {
        self.devfs.read().clone()
    }
}

#[path = "operations.rs"]
pub(crate) mod operations;

#[cfg(feature = "namespace_probe")]
#[path = "resource_probe.rs"]
mod resource_probe;
#[cfg(feature = "namespace_probe")]
pub use resource_probe::run as run_resource_probe;

/// Global VFS instance
lazy_static::lazy_static! {
    pub static ref VFS: Vfs = Vfs::new();
}

/// Initialize the global VFS
pub fn init() {
    VFS.init();
    crate::loopdev::init_default_loop_devices();
    register_syscall_callbacks();
    mm::page_cache::register_writeback_hook(vfs_writeback_dirty_callback);
}

// ============================================================================
// Path utilities
// ============================================================================

/// Normalize a path (remove . and .., ensure leading /)
///
/// # Security
///
/// Rejects paths that attempt to traverse above the root directory.
/// Paths like "/../../etc/passwd" will return PermDenied to prevent
/// sandbox/mount jail escapes.
///
/// allocation-fallible (try_reserve on the component list and result
/// string). Recoverable callers map `NoMem` → ENOMEM instead of kernel OOM.
pub fn normalize_path(path: &str) -> Result<String, FsError> {
    let mut components: Vec<&str> = Vec::new();

    for component in path.split('/') {
        match component {
            "" | "." => {} // Skip empty and current dir
            ".." => {
                // Reject attempts to traverse above root
                if components.pop().is_none() {
                    return Err(FsError::PermDenied);
                }
            }
            _ => {
                components.try_reserve(1).map_err(|_| FsError::NoMem)?;
                components.push(component);
            }
        }
    }

    if components.is_empty() {
        try_string_from_str("/")
    } else {
        try_join_path_components(&components)
    }
}

/// Split path into parent directory and filename
///
/// Parent ownership is fallible (`try_string_from_str`).
pub fn split_path(path: &str) -> Result<(String, &str), FsError> {
    let path = path.trim_end_matches('/');

    if path.is_empty() || path == "/" {
        return Err(FsError::Invalid);
    }

    match path.rfind('/') {
        Some(pos) => {
            let parent = if pos == 0 { "/" } else { &path[..pos] };
            let filename = &path[pos + 1..];
            if filename.is_empty() {
                Err(FsError::Invalid)
            } else {
                Ok((try_string_from_str(parent)?, filename))
            }
        }
        None => Ok((try_string_from_str("/")?, path)),
    }
}

// ============================================================================
// Convenience functions
// ============================================================================

/// Open a file by path (global convenience function)
///
/// # Arguments
/// * `path` - Path to the file
/// * `flags` - Open flags (O_RDONLY, O_WRONLY, O_RDWR, O_CREAT, etc.)
/// * `mode` - Permission mode for file creation (only used with O_CREAT)
pub fn open(path: &str, flags: OpenFlags, mode: u16) -> Result<FileDescriptor, FsError> {
    VFS.open(path, flags, mode)
}

/// Get file status by path
pub fn stat(path: &str) -> Result<Stat, FsError> {
    VFS.stat(path)
}

/// Read directory entries
pub fn readdir(path: &str) -> Result<Vec<DirEntry>, FsError> {
    VFS.readdir(path)
}

/// Mount a filesystem
pub fn mount(path: &str, fs: Arc<dyn FileSystem>) -> Result<(), FsError> {
    VFS.mount(path, fs)
}

/// Unmount a filesystem
pub fn umount(path: &str) -> Result<(), FsError> {
    VFS.umount(path)
}

/// Register a block device in devfs
///
/// Creates a device node at /dev/{name} for the given block device.
/// This is the main entry point for drivers to register block devices.
///
/// # Arguments
/// * `name` - Device name (e.g., "vda" for first virtio-blk device)
/// * `device` - Block device implementation
///
/// # Example
/// ```ignore
/// let virtio_dev = VirtioBlkDevice::probe(mmio_addr, virt_offset, "vda")?;
/// vfs::register_block_device("vda", Arc::new(virtio_dev))?;
/// ```
pub fn register_block_device(name: &str, device: Arc<dyn BlockDevice>) -> Result<(), FsError> {
    VFS.register_block_device(name, device)
}

/// Unregister a block device from `/dev` (`devfs`).
pub fn unregister_block_device(name: &str) -> Result<(), FsError> {
    VFS.unregister_block_device(name)
}

// ============================================================================
// Syscall callbacks
// ============================================================================

/// Convert VFS FsError to kernel SyscallError
pub(crate) fn fs_error_to_syscall(err: FsError) -> SyscallError {
    match err {
        FsError::NotFound => SyscallError::ENOENT,
        FsError::PermDenied => SyscallError::EACCES,
        FsError::NotPermitted => SyscallError::EPERM,
        FsError::Exists => SyscallError::EEXIST,
        FsError::NotDir => SyscallError::ENOTDIR,
        FsError::IsDir => SyscallError::EISDIR,
        // Errno fidelity (mirror types.rs From<FsError> + to_errno) —
        // NotEmpty=>ENOTEMPTY, ReadOnly=>EROFS, NameTooLong=>ENAMETOOLONG. cgroup-rmdir's
        // EBUSY is preserved by its producer mapping CgroupError::NotEmpty=>FsError::Busy.
        FsError::NotEmpty => SyscallError::ENOTEMPTY,
        FsError::Busy => SyscallError::EBUSY,
        FsError::ReadOnly => SyscallError::EROFS,
        FsError::NoSpace => SyscallError::ENOSPC,
        FsError::NoMem => SyscallError::ENOMEM,
        FsError::Io => SyscallError::EIO,
        FsError::NameTooLong => SyscallError::ENAMETOOLONG,
        FsError::Invalid | FsError::Seek => SyscallError::EINVAL,
        FsError::Again => SyscallError::EAGAIN,
        FsError::NoDevice => SyscallError::ENXIO,
        FsError::NoSuchDevice => SyscallError::ENODEV,
        FsError::Interrupted => SyscallError::EINTR,
        FsError::OpNotSupp => SyscallError::EOPNOTSUPP,
        FsError::Range => SyscallError::ERANGE,
        FsError::Overflow => SyscallError::EOVERFLOW,
        FsError::FileTooBig => SyscallError::EFBIG,
        FsError::CrossDev => SyscallError::EXDEV,
        FsError::SymlinkLoop => SyscallError::ELOOP,
        FsError::NotSupported => SyscallError::ENOSYS,
        FsError::BadFd => SyscallError::EBADF,
        FsError::Pipe => SyscallError::EPIPE,
    }
}

/// VFS open callback for syscall registration
///
/// Called by sys_open to open a file through VFS
fn vfs_open_callback(
    path: &str,
    flags: u32,
    mode: u32,
    authorization: &kernel_core::process::CredentialAuthorization,
    snapshot: Option<kernel_core::syscall::VfsOpenProcessSnapshot>,
) -> Result<kernel_core::syscall::PreparedVfsOpen, SyscallError> {
    prepare_syscall_open_at_with_snapshot(
        -100,
        path,
        flags,
        mode,
        ResolveFlags::empty(),
        authorization,
        snapshot,
    )
}

/// VFS open with resolve flags callback (openat2 support)
///
/// Called by sys_openat2 to open a file with resolve flags through VFS
fn vfs_open_with_resolve_callback(
    path: &str,
    flags: u32,
    mode: u32,
    resolve: u64,
    authorization: &kernel_core::process::CredentialAuthorization,
) -> Result<kernel_core::syscall::PreparedVfsOpen, SyscallError> {
    prepare_syscall_open(
        path,
        flags,
        mode,
        ResolveFlags::from_bits(resolve),
        authorization,
    )
}

fn prepare_syscall_open(
    path: &str,
    flags: u32,
    mode: u32,
    resolve_flags: ResolveFlags,
    authorization: &kernel_core::process::CredentialAuthorization,
) -> Result<kernel_core::syscall::PreparedVfsOpen, SyscallError> {
    prepare_syscall_open_at(-100, path, flags, mode, resolve_flags, authorization)
}

/// Dedicated internal RamFs backing anonymous `memfd_create(2)` descriptors.
/// Lazily created on first `memfd_create` call (fallible and retryable on OOM).
static MEMFD_RAMFS: spin::Mutex<Option<Arc<crate::ramfs::RamFs>>> = spin::Mutex::new(None);

fn get_or_init_memfd_ramfs() -> Result<Arc<crate::ramfs::RamFs>, FsError> {
    let mut guard = MEMFD_RAMFS.lock();
    if let Some(ref fs) = *guard {
        return Ok(Arc::clone(fs));
    }
    let fs = crate::ramfs::RamFs::try_new()?;
    *guard = Some(Arc::clone(&fs));
    Ok(fs)
}

fn finish_syscall_memfd(
    _descriptor: &dyn kernel_core::process::FileOps,
) -> Result<(), SyscallError> {
    Ok(())
}

fn prepare_syscall_memfd(
    allow_sealing: bool,
    noexec_seal: bool,
    authorization: &kernel_core::process::CredentialAuthorization,
) -> Result<kernel_core::syscall::PreparedVfsOpen, SyscallError> {
    let op_ctx = crate::context::OperationContext::current_using(Some(authorization))
        .map_err(fs_error_to_syscall)?;
    let uid = op_ctx.fsuid.ok_or(SyscallError::EOVERFLOW)?;
    let gid = op_ctx.fsgid.ok_or(SyscallError::EOVERFLOW)?;
    let fs = get_or_init_memfd_ramfs().map_err(|err| match err {
        FsError::NoSpace => SyscallError::ENOMEM,
        other => fs_error_to_syscall(other),
    })?;
    let inode = fs
        .create_memfd_inode(allow_sealing, noexec_seal, uid, gid)
        .map_err(|err| match err {
            FsError::NoSpace => SyscallError::ENOMEM,
            other => fs_error_to_syscall(other),
        })?;
    let prepared_handle = PreparedFileHandle::try_new()
        .map_err(fs_error_to_syscall)?
        .bind_filesystem(fs as Arc<dyn FileSystem>);
    let descriptor = inode
        .open(OpenFlags(OpenFlags::O_RDWR), prepared_handle)
        .map_err(fs_error_to_syscall)?;
    Ok(kernel_core::syscall::PreparedVfsOpen::new(
        descriptor,
        finish_syscall_memfd,
    ))
}

/// Create a private, pre-populated, permanently write-sealed read-only anonymous
/// memfd holding the exact IMA-appraised `ExecImage` bytes. The inode is populated
/// and sealed before any `FileDescriptor` is opened or installed into a process
/// FD table, closing `CLONE_FILES` tampering windows.
fn prepare_sealed_script_memfd(
    image: &kernel_core::elf_loader::ExecImage,
    authorization: &kernel_core::process::CredentialAuthorization,
) -> Result<kernel_core::syscall::PreparedVfsOpen, SyscallError> {
    let op_ctx = crate::context::OperationContext::current_using(Some(authorization))
        .map_err(fs_error_to_syscall)?;
    let (uid, gid) = (op_ctx.fsuid.unwrap_or(65534), op_ctx.fsgid.unwrap_or(65534));
    let fs = get_or_init_memfd_ramfs().map_err(|err| match err {
        FsError::NoSpace => SyscallError::ENOMEM,
        other => fs_error_to_syscall(other),
    })?;
    let inode = fs
        .create_memfd_inode(true, false, uid, gid)
        .map_err(|err| match err {
            FsError::NoSpace => SyscallError::ENOMEM,
            other => fs_error_to_syscall(other),
        })?;
    let mut chunk = [0u8; 4096];
    let total_len = image.len();
    let mut off = 0usize;
    while off < total_len {
        let n = (total_len - off).min(chunk.len());
        image
            .read_at(off, &mut chunk[..n])
            .map_err(|_| SyscallError::EIO)?;
        let mut written = 0usize;
        while written < n {
            let w = inode
                .write_at((off + written) as u64, &chunk[written..n])
                .map_err(fs_error_to_syscall)?;
            if w == 0 {
                return Err(SyscallError::EIO);
            }
            written += w;
        }
        off += n;
    }
    let all_seals = crate::ramfs::F_SEAL_SEAL
        | crate::ramfs::F_SEAL_SHRINK
        | crate::ramfs::F_SEAL_GROW
        | crate::ramfs::F_SEAL_WRITE;
    inode.add_seals(all_seals).map_err(fs_error_to_syscall)?;

    let prepared_handle = PreparedFileHandle::try_new()
        .map_err(fs_error_to_syscall)?
        .bind_filesystem(fs as Arc<dyn FileSystem>);
    let descriptor = inode
        .open(OpenFlags(OpenFlags::O_RDONLY), prepared_handle)
        .map_err(fs_error_to_syscall)?;
    Ok(kernel_core::syscall::PreparedVfsOpen::new(
        descriptor,
        finish_syscall_memfd,
    ))
}

fn prepare_syscall_open_at(
    dirfd: i32,
    path: &str,
    flags: u32,
    mode: u32,
    resolve_flags: ResolveFlags,
    authorization: &kernel_core::process::CredentialAuthorization,
) -> Result<kernel_core::syscall::PreparedVfsOpen, SyscallError> {
    prepare_syscall_open_at_with_snapshot(
        dirfd,
        path,
        flags,
        mode,
        resolve_flags,
        authorization,
        None,
    )
}

fn prepare_syscall_open_at_with_snapshot(
    dirfd: i32,
    path: &str,
    flags: u32,
    mode: u32,
    resolve_flags: ResolveFlags,
    authorization: &kernel_core::process::CredentialAuthorization,
    snapshot: Option<kernel_core::syscall::VfsOpenProcessSnapshot>,
) -> Result<kernel_core::syscall::PreparedVfsOpen, SyscallError> {
    let open_flags = OpenFlags::from_bits(flags);
    let perm = (mode & 0o7777) as u16;
    #[cfg(feature = "open_fault_probe")]
    let probe = open_fault_probe::select(path, open_flags);
    #[cfg(feature = "open_fault_probe")]
    let prepare = || open_fault_probe::prepare(probe);
    #[cfg(not(feature = "open_fault_probe"))]
    let prepare = PreparedFileHandle::try_new;

    let op_ctx = match snapshot {
        Some(snap) => crate::context::OperationContext::from_snapshot(snap, authorization)
            .map_err(fs_error_to_syscall)?,
        None => crate::context::OperationContext::current_using(Some(authorization))
            .map_err(fs_error_to_syscall)?,
    };

    let (descriptor, cached_stat) = VFS
        .open_at_with_resolve_using_with_stat(
            dirfd,
            path,
            open_flags,
            perm,
            resolve_flags,
            prepare,
            op_ctx,
        )
        .map_err(fs_error_to_syscall)?;
    #[cfg(feature = "open_fault_probe")]
    let finalize = open_fault_probe::finalizer(probe);
    #[cfg(not(feature = "open_fault_probe"))]
    let finalize = finish_syscall_open;
    let prepared = kernel_core::syscall::PreparedVfsOpen::new(descriptor, finalize);
    let prepared = if let Some((dev, ino, mode)) = cached_stat {
        prepared.with_cached_stat(dev, ino, mode)
    } else {
        prepared
    };
    #[cfg(feature = "open_fault_probe")]
    let prepared = prepared.with_fault_probe(probe);
    Ok(prepared)
}

fn finish_open(descriptor: &dyn kernel_core::process::FileOps) -> Result<(), FsError> {
    finish_open_using(descriptor, lsm::hook_file_truncate).map(|_| ())
}

/// The hook result is checked before the only mutation. The boolean identifies
/// actual truncation for the optional probe; ordinary callers discard it.
fn finish_open_using(
    descriptor: &dyn kernel_core::process::FileOps,
    truncate_hook: fn(&LsmProcessCtx, u64, u64) -> lsm::LsmResult,
) -> Result<bool, FsError> {
    finish_open_with_dac(descriptor, truncate_hook, |context, stat, file| {
        context.permits(stat, file.flags().is_readable(), true, false)
    })
}

fn finish_open_with_dac(
    descriptor: &dyn kernel_core::process::FileOps,
    truncate_hook: fn(&LsmProcessCtx, u64, u64) -> lsm::LsmResult,
    dac_allows_truncate: fn(&crate::context::OperationContext, &Stat, &FileHandle) -> bool,
) -> Result<bool, FsError> {
    if descriptor.is_namespace_fd() || descriptor.pipe_id().is_some() {
        return Ok(false);
    }
    let file = descriptor
        .as_any()
        .downcast_ref::<FileHandle>()
        .ok_or(FsError::BadFd)?;
    if !file.flags().is_truncate() || !file.flags().is_writable() {
        return Ok(false);
    }
    let context = file.offset.take_pending_context();
    let stat = file.inode.stat()?;
    if stat.mode.file_type != FileType::Regular {
        return Ok(false);
    }
    if file.inode.is_write_denied() || kernel_core::swap::is_active_swap_inode(stat.dev, stat.ino) {
        return Err(FsError::Busy);
    }
    let context = context.ok_or(FsError::PermDenied)?;
    if !file.landlock_allows_truncate() {
        return Err(FsError::PermDenied);
    }
    if !dac_allows_truncate(&context, &stat, file) {
        return Err(FsError::PermDenied);
    }
    truncate_hook(&context.subject, stat.ino, 0).map_err(|_| FsError::PermDenied)?;
    if !file.inode.truncate_on_open()? {
        return Ok(false);
    }
    crate::traits::maybe_clear_setid_on_modify_with_cap(&file.inode, context.has_root_cap(4));
    operations::invalidate_exec_image_cache_ino(stat.ino);
    Ok(true)
}

fn finish_syscall_open(descriptor: &dyn kernel_core::process::FileOps) -> Result<(), SyscallError> {
    finish_open(descriptor).map_err(fs_error_to_syscall)
}

fn finish_syscall_open_by_handle(
    descriptor: &dyn kernel_core::process::FileOps,
) -> Result<(), SyscallError> {
    const CAP_DAC_OVERRIDE: u32 = 1;
    finish_open_with_dac(
        descriptor,
        lsm::hook_file_truncate,
        |context, stat, _file| {
            context.has_root_cap(CAP_DAC_OVERRIDE)
                || context.permits_strict(stat, false, true, false)
        },
    )
    .map(|_| ())
    .map_err(fs_error_to_syscall)
}

/// VFS stat callback for syscall registration
///
/// Called by sys_stat to get file status through VFS
fn vfs_stat_callback(path: &str) -> Result<VfsStat, SyscallError> {
    let stat = VFS.stat(path).map_err(fs_error_to_syscall)?;
    vfs_stat_from(stat)
}

/// VFS lstat callback — stat the LINK itself, not its target.
///
/// Backs `sys_lstat` and `sys_fstatat(AT_SYMLINK_NOFOLLOW)`. Routes through
/// `Vfs::stat_nofollow` (no-follow final component).
fn vfs_stat_nofollow_callback(path: &str) -> Result<VfsStat, SyscallError> {
    let stat = VFS.stat_nofollow(path).map_err(fs_error_to_syscall)?;
    vfs_stat_from(stat)
}

/// Shared conversion from the VFS `Stat` to the ABI `VfsStat`.
///
/// Targets the Linux x86-64 `struct stat` wire layout —
/// delegates to the single `TryFrom<Stat>` impl in types.rs (oversized
/// size/blocks fail closed as `EOVERFLOW`, matching Linux stat semantics).
fn vfs_stat_from(stat: Stat) -> Result<VfsStat, SyscallError> {
    VfsStat::try_from(stat)
}

/// VFS lseek callback for syscall registration
///
/// Called by sys_lseek to seek within a file
/// Receives a &dyn Any reference and attempts to downcast to FileHandle
fn vfs_lseek_callback(
    file_any: &dyn core::any::Any,
    offset: i64,
    whence: i32,
) -> Result<u64, SyscallError> {
    use crate::traits::FileHandle;
    use crate::types::SeekWhence;

    // Try to downcast to FileHandle
    if let Some(file_handle) = file_any.downcast_ref::<FileHandle>() {
        let seek_whence = match whence {
            0 => SeekWhence::Set,
            1 => SeekWhence::Cur,
            2 => SeekWhence::End,
            3 => SeekWhence::Data,
            4 => SeekWhence::Hole,
            _ => return Err(SyscallError::EINVAL),
        };

        file_handle.seek(offset, seek_whence).map_err(|e| match e {
            FsError::Seek => {
                if file_handle.is_pty() || file_handle.is_fifo() {
                    SyscallError::ESPIPE
                } else {
                    SyscallError::EINVAL
                }
            }
            FsError::NoDevice => SyscallError::ENXIO,
            FsError::Invalid => SyscallError::EINVAL,
            FsError::Overflow => SyscallError::EOVERFLOW,
            _ => SyscallError::EIO,
        })
    } else {
        // Not a seekable VFS FileHandle (e.g., pipe, socket, eventfd, timerfd,
        // signalfd, epoll): POSIX/Linux lseek(2) always returns ESPIPE.
        Err(SyscallError::ESPIPE)
    }
}

/// VFS read-whole-file-for-exec callback for syscall registration.
///
/// Called by `sys_execve` (via `exec_read_file`) to load an executable's bytes
/// by path with a single +x/DAC/LSM-gated resolution. Trivial passthrough —
/// `read_file_for_exec` already returns a `SyscallError`.
fn vfs_read_file_callback(
    path: &str,
    max: usize,
) -> Result<kernel_core::syscall::ExecReadResult, SyscallError> {
    VFS.read_file_for_exec_image(path, max)
}

fn vfs_read_file_at_callback(
    dirfd: i32,
    path: &str,
    follow: bool,
    empty_path: bool,
    max: usize,
) -> Result<kernel_core::syscall::ExecReadResult, SyscallError> {
    VFS.read_file_for_exec_at_image(dirfd, path, follow, empty_path, max)
}

/// self-test for the exec-read VFS leg (`read_file_for_exec`) — the new VFS
/// code the pure kernel_core helper tests cannot reach. Explicit boot authority
/// stages a file on the initialized root RAMFS and exercises the incremental
/// exec-read path, size cap, and pure host-ID permission decision.
pub fn run_exec_read_file_self_test() {
    assert!(matches!(
        VFS.read_file_for_exec_trusted("/zeroos_m04_definitely_absent", 4096),
        Err(SyscallError::ENOENT)
    ));
    assert!(matches!(
        VFS.read_file_for_exec_trusted("/", 4096),
        Err(SyscallError::EISDIR)
    ));

    let path = "/zeroos_m04_exec_read_test";
    let content: &[u8] = b"\x7FELF M0-4 exec-read self-test payload (one-chunk incremental read)";
    let create = OpenFlags::new(OpenFlags::O_CREAT | OpenFlags::O_WRONLY);
    let descriptor = VFS
        .open_trusted(path, create, 0o755)
        .expect("exec-read fixture open");
    assert_eq!(
        descriptor
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("VFS descriptor")
            .write(content)
            .expect("exec-read fixture payload"),
        content.len(),
    );
    drop(descriptor);
    {
        let got = VFS
            .read_file_for_exec_trusted(path, 1 << 20)
            .expect("read_file_for_exec happy path");
        assert_eq!(got.as_slice(), content);
        // Size cap => E2BIG.
        assert!(matches!(
            VFS.read_file_for_exec_trusted(path, content.len() - 1),
            Err(SyscallError::E2BIG)
        ));

        // The pure host-ID DAC function covers unprivileged subjects
        // even though fixture setup uses explicit boot authority.
        {
            let xstat = VFS.stat_trusted(path).expect("exec-read fixture stat");
            let perm = xstat.mode.perm;
            let empty: &[u32] = &[];
            // Fabricated NON-root, NON-owner, NON-group creds => the "others" bits decide.
            let nobody_uid = xstat.uid.wrapping_add(0x4000) | 1;
            let nobody_gid = xstat.gid.wrapping_add(0x4000) | 1;
            // need_exec is allowed IFF the others class has +x (the motivating gate).
            assert_eq!(
                permission_bits_allow_with_caps(
                    Some(nobody_uid),
                    Some(nobody_gid),
                    empty,
                    &xstat,
                    false,
                    false,
                    true,
                    false,
                    false
                ),
                (perm & 0o1) != 0,
                "P6-F5: others-exec decision must match the others +x bit"
            );
            // need_write IFF the others class has +w (a guaranteed deny on a 0o755 file).
            assert_eq!(
                permission_bits_allow_with_caps(
                    Some(nobody_uid),
                    Some(nobody_gid),
                    empty,
                    &xstat,
                    false,
                    true,
                    false,
                    false,
                    false
                ),
                (perm & 0o2) != 0,
                "P6-F5: others-write decision must match the others +w bit"
            );
            // OWNER class uses the high bits.
            assert_eq!(
                permission_bits_allow_with_caps(
                    Some(xstat.uid),
                    Some(nobody_gid),
                    empty,
                    &xstat,
                    false,
                    false,
                    true,
                    false,
                    false
                ),
                (perm >> 6 & 0o1) != 0,
                "P6-F5: owner-exec decision must match the owner +x bit"
            );
            // Explicit CAP_DAC_OVERRIDE bypasses DAC (bare uid==0 without cap does not).
            assert!(
                permission_bits_allow_with_caps(
                    Some(0),
                    Some(0),
                    empty,
                    &xstat,
                    true,
                    true,
                    true,
                    true,
                    true
                ),
                "P6-F5: CAP_DAC_OVERRIDE bypasses DAC"
            );
            assert_eq!(
                permission_bits_allow_with_caps(
                    Some(0),
                    Some(0),
                    empty,
                    &xstat,
                    false,
                    true,
                    false,
                    false,
                    false
                ),
                permission_bits_allow_strict(
                    Some(0),
                    Some(0),
                    empty,
                    xstat.mode.perm,
                    xstat.uid,
                    xstat.gid,
                    false,
                    true,
                    false
                ),
                "N-5: bare uid==0 without CAP_DAC_OVERRIDE must not bypass DAC"
            );
        }
        klog_always!(
            "    \u{2713} M0 #4 read_file_for_exec: ENOENT/EISDIR + staged read + E2BIG cap + DAC(R172-P6-F5)"
        );
    }
}

/// self-test with explicit boot authority. The errno-mapper assertions
/// and the HALF-MUTATION ATOMICITY GUARD are the load-bearing checks: they pin the dual-mapper
/// errno-fidelity fix and the insert-first/remove-after rewrite (the bug this slice fixes
/// removed the source BEFORE the add, losing the entry when the add failed).
pub fn run_rename_self_test() {
    // --- Pure errno-mapper fidelity (always runs; no staging needed) ---
    assert!(matches!(
        fs_error_to_syscall(FsError::NotEmpty),
        SyscallError::ENOTEMPTY
    ));
    assert!(matches!(
        fs_error_to_syscall(FsError::ReadOnly),
        SyscallError::EROFS
    ));
    assert!(matches!(
        fs_error_to_syscall(FsError::NameTooLong),
        SyscallError::ENAMETOOLONG
    ));
    // Absent source => ENOENT (holds regardless of staging).
    assert!(matches!(
        VFS.rename_trusted("/zeroos_m06_absent_src", "/zeroos_m06_dst", false),
        Err(FsError::NotFound)
    ));

    // --- Staged behavioral tests ---
    let da = "/zeroos_m06_rn_a";
    let db = "/zeroos_m06_rn_b";
    let staged = VFS.create_trusted(da, FileMode::directory(0o755)).is_ok()
        && VFS.create_trusted(db, FileMode::directory(0o755)).is_ok()
        && VFS
            .create_trusted(&(da.to_string() + "/f"), FileMode::regular(0o644))
            .is_ok();
    assert!(
        staged,
        "rename fixture must stage on initialized root RAMFS"
    );
    let src = da.to_string() + "/f";
    let dst = db.to_string() + "/f";

    // (1) HAPPY cross-dir move: old gone, new present.
    assert!(
        VFS.rename_trusted(&src, &dst, false).is_ok(),
        "happy rename"
    );
    assert!(
        matches!(VFS.stat_trusted(&src), Err(FsError::NotFound)),
        "source gone after rename"
    );
    assert!(
        VFS.stat_trusted(&dst).is_ok(),
        "destination present after rename"
    );

    // (2) HALF-MUTATION ATOMICITY GUARD (load-bearing): a rename to an over-long final
    // component fails BEFORE any mutation, so the source SURVIVES.
    let overlong = db.to_string() + "/" + &"x".repeat(256);
    assert!(
        VFS.rename_trusted(&dst, &overlong, false).is_err(),
        "over-long new name must fail"
    );
    assert!(
        VFS.stat_trusted(&dst).is_ok(),
        "source must SURVIVE a failed rename (atomicity)"
    );

    // (3) RENAME_NOREPLACE: rename onto an existing dest with noreplace => EEXIST; both survive.
    let g = db.to_string() + "/g";
    assert!(
        VFS.create_trusted(&g, FileMode::regular(0o644)).is_ok(),
        "stage g for NOREPLACE"
    );
    assert!(
        matches!(VFS.rename_trusted(&dst, &g, true), Err(FsError::Exists)),
        "NOREPLACE onto existing => EEXIST"
    );
    assert!(
        VFS.stat_trusted(&dst).is_ok() && VFS.stat_trusted(&g).is_ok(),
        "both survive a NOREPLACE rejection"
    );

    // (4) ENOTEMPTY: a directory cannot replace a NON-EMPTY directory.
    let d1 = db.to_string() + "/d1";
    let d2 = db.to_string() + "/d2";
    let ne_ok = VFS.create_trusted(&d1, FileMode::directory(0o755)).is_ok()
        && VFS
            .create_trusted(&(d1.clone() + "/c"), FileMode::regular(0o644))
            .is_ok()
        && VFS.create_trusted(&d2, FileMode::directory(0o755)).is_ok();
    assert!(ne_ok, "nonempty rename fixture must stage");
    {
        assert!(
            matches!(VFS.rename_trusted(&d2, &d1, false), Err(FsError::NotEmpty)),
            "dir over non-empty dir => NotEmpty"
        );
        assert!(
            VFS.stat_trusted(&d2).is_ok(),
            "source dir survives NotEmpty rejection"
        );
    }

    // (5) R172-22 SAME-PARENT move: exercises the same-parent `g.try_insert` grow arm of
    // the FallibleOrderedMap migration (test (1) exercised the cross-parent `ng.try_insert`
    // arm). Old name gone, new name present, same directory.
    let g2 = db.to_string() + "/g2";
    assert!(
        VFS.rename_trusted(&g, &g2, false).is_ok(),
        "same-parent rename"
    );
    assert!(
        matches!(VFS.stat_trusted(&g), Err(FsError::NotFound)),
        "same-parent rename: old name gone"
    );
    assert!(
        VFS.stat_trusted(&g2).is_ok(),
        "same-parent rename: new name present"
    );

    klog_always!(
        "    \u{2713} M0-6 rename: mapper(ENOTEMPTY/EROFS/ENAMETOOLONG) + happy move + atomicity guard + NOREPLACE + NotEmpty + same-parent(R172-22)"
    );
}

/// Pure structural self-test for fallible symlink-resolution helpers.
///
/// Does not touch VFS mounts or real symlinks — pins the helper arithmetic a
/// green boot cannot exercise (try_reserve capacity, join shapes, UTF-8 gate).
pub fn run_symlink_fallible_helpers_self_test() {
    // (1) try_zeroed_buf length + zero fill.
    let b = try_zeroed_buf(4).expect("zeroed buf");
    assert_eq!(b.len(), 4);
    assert!(b.iter().all(|&x| x == 0));
    let b1 = try_zeroed_buf(0).expect("len 0 => 1");
    assert_eq!(b1.len(), 1);

    // (2) try_string_from_str / utf8.
    let s = try_string_from_str("abc").expect("str clone");
    assert_eq!(s, "abc");
    assert!(matches!(
        try_string_from_utf8_slice(&[0xff, 0xfe]),
        Err(FsError::Invalid)
    ));
    let s2 = try_string_from_utf8_slice(b"hi").expect("utf8");
    assert_eq!(s2, "hi");

    // (3) path join shapes.
    assert_eq!(try_join_path_components(&[]).unwrap(), "/");
    assert_eq!(try_join_path_components(&["a"]).unwrap(), "/a");
    assert_eq!(try_join_path_components(&["a", "b"]).unwrap(), "/a/b");
    assert_eq!(try_join_two("/foo", "bar").unwrap(), "/foo/bar");
    assert_eq!(try_join_two("/foo/", "bar").unwrap(), "/foo/bar");
    assert_eq!(try_join_two("/", "bar").unwrap(), "/bar");
    assert_eq!(try_join_two("/foo", "").unwrap(), "/foo");
    assert_eq!(try_concat_strs("a", "b").unwrap(), "ab");
}

/// Register VFS callbacks with kernel_core
pub fn register_syscall_callbacks() {
    kernel_core::mount_namespace::register_destroy_callback(|id| VFS.remove_namespace_id(id));
    kernel_core::fs_context::register_callbacks(kernel_core::fs_context::FsCallbacks {
        access: |name, mode| VFS.access(name, mode).map_err(fs_error_to_syscall),
        getcwd: || VFS.getcwd().map_err(fs_error_to_syscall),
        change_directory: |name, root| {
            VFS.change_directory(name, root)
                .map_err(fs_error_to_syscall)
        },
        pivot_root: |new_root, put_old| {
            VFS.pivot_root(new_root, put_old)
                .map_err(fs_error_to_syscall)
        },
        namespace_bindings: |source, target, state| {
            VFS.namespace_bindings_valid(source, target, state)
                .map_err(fs_error_to_syscall)
        },
    });
    kernel_core::register_vfs_open_callback(vfs_open_callback);
    kernel_core::register_vfs_open_with_resolve_callback(vfs_open_with_resolve_callback);
    kernel_core::register_vfs_stat_callback(vfs_stat_callback);
    kernel_core::register_vfs_read_file_callback(vfs_read_file_callback);
    kernel_core::register_vfs_read_file_at_callback(vfs_read_file_at_callback); // Wave 3 (execveat)
    kernel_core::register_vfs_lseek_callback(vfs_lseek_callback);
    kernel_core::register_vfs_create_callback(vfs_create_callback);
    kernel_core::register_vfs_unlink_callback(vfs_unlink_callback);
    kernel_core::register_vfs_rename_callback(vfs_rename_callback);
    kernel_core::register_vfs_readdir_callback(vfs_readdir_callback);
    kernel_core::register_vfs_truncate_callback(vfs_truncate_callback);
    kernel_core::syscall::register_vfs_durability_callbacks(
        vfs_fsync_callback,
        vfs_fdatasync_callback,
        vfs_sync_callback,
        vfs_syncfs_callback,
        vfs_sync_file_range_callback,
    );
    kernel_core::syscall::register_vfs_shutdown_sync_callback(vfs_shutdown_sync_callback);
    kernel_core::bdi_flush::register_vfs_pending_shutdown_drain_callback(|| {
        VFS.drain_pending_fs_shutdowns();
    });
    kernel_core::register_vfs_pread_callback(vfs_pread_callback); // proper fix
    kernel_core::register_vfs_pwrite_callback(vfs_pwrite_callback); // proper fix
    kernel_core::syscall::register_vfs_flock_callback(vfs_flock_callback);
    kernel_core::syscall::register_vfs_device_ioctl_callback(
        crate::loopdev::handle_vfs_device_ioctl,
    );
    kernel_core::pty::register_pty_peer_open_callback(crate::devpts::open_slave_peer);
    kernel_core::syscall::register_vfs_posix_lock_callbacks(
        kernel_core::syscall::VfsPosixLockCallbacks {
            fcntl_lock: vfs_fcntl_lock_callback,
            has_active_process_locks: crate::posix_lock::has_active_process_locks,
            release_process_inode: crate::posix_lock::release_process_inode,
            release_process_all: crate::posix_lock::release_process_all,
        },
    );
    kernel_core::syscall::register_vfs_lease_handle_callbacks(
        kernel_core::syscall::VfsLeaseHandleCallbacks {
            fcntl_lease: vfs_fcntl_lease_callback,
            name_to_handle: |dfd, path, follow, empty_path, register| {
                VFS.export_file_handle(dfd, path, follow, empty_path, register)
            },
            open_by_handle: |mount_fd, fs_id, ino, handle_gen, flags, authorization| {
                let descriptor = VFS.open_exported_file_handle(
                    mount_fd,
                    fs_id,
                    ino,
                    handle_gen,
                    flags,
                    Some(authorization),
                )?;
                Ok(kernel_core::syscall::PreparedVfsOpen::new(
                    descriptor,
                    finish_syscall_open_by_handle,
                ))
            },
        },
    );
    kernel_core::syscall::register_vfs_fallocate_callback(vfs_fallocate_callback);
    kernel_core::syscall::register_vfs_coredump_callbacks(
        kernel_core::syscall::VfsCoredumpCallbacks {
            open: |path| {
                // Linux coredump hardening: never overwrite pre-existing files, hardlinks,
                // symlinks, devices, or FIFOs; require O_CREAT | O_EXCL | O_NOFOLLOW | O_NONBLOCK.
                let flags = OpenFlags(
                    OpenFlags::O_WRONLY
                        | OpenFlags::O_CREAT
                        | OpenFlags::O_EXCL
                        | OpenFlags::O_NOFOLLOW
                        | OpenFlags::O_NONBLOCK,
                );
                let fd = VFS.open(path, flags, 0o600).map_err(fs_error_to_syscall)?;
                let handle = fd
                    .as_any()
                    .downcast_ref::<crate::traits::FileHandle>()
                    .ok_or(SyscallError::EBADF)?;
                let st = handle.inode().stat().map_err(fs_error_to_syscall)?;
                if !st.mode.is_file() || st.nlink != 1 {
                    let fs_id = handle.inode().fs_id();
                    let ino = handle.inode().ino();
                    let _ = VFS.unlink_if_same_inode(path, fs_id, ino);
                    drop(fd);
                    return Err(SyscallError::EACCES);
                }
                Ok(fd)
            },
            write: |fd, buf| {
                let handle = fd
                    .as_any()
                    .downcast_ref::<crate::traits::FileHandle>()
                    .ok_or(SyscallError::EBADF)?;
                handle.write(buf).map_err(fs_error_to_syscall)
            },
            unlink: |path, fd| {
                let handle = fd
                    .as_any()
                    .downcast_ref::<crate::traits::FileHandle>()
                    .ok_or(SyscallError::EBADF)?;
                let fs_id = handle.inode().fs_id();
                let ino = handle.inode().ino();
                VFS.unlink_if_same_inode(path, fs_id, ino)
                    .map_err(fs_error_to_syscall)
            },
        },
    );
    kernel_core::syscall::register_vfs_bpf_callbacks(kernel_core::syscall::VfsBpfCallbacks {
        pin_obj: |path, obj| VFS.bpf_pin_object(path, obj).map_err(fs_error_to_syscall),
        get_obj: |path, want_read, want_write| {
            VFS.bpf_get_pinned_object(path, want_read, want_write)
                .map_err(fs_error_to_syscall)
        },
        cgroup_id_from_fd: |fd| VFS.cgroup_id_from_fd(fd).map_err(fs_error_to_syscall),
    });
    kernel_core::acct::register_vfs_acct_callbacks(kernel_core::acct::VfsAcctCallbacks {
        open_existing_regular: |path| VFS.open_acct_target(path).map_err(fs_error_to_syscall),
        append: |fd, buf| {
            let handle = fd
                .as_any()
                .downcast_ref::<crate::traits::FileHandle>()
                .ok_or(SyscallError::EBADF)?;
            append_acct_record_to_handle(handle, buf)
        },
        sync: |fd| {
            let handle = fd
                .as_any()
                .downcast_ref::<crate::traits::FileHandle>()
                .ok_or(SyscallError::EBADF)?;
            sync_acct_target_handle(handle)
        },
    });
    kernel_core::swap::register_vfs_swap_callbacks(kernel_core::swap::VfsSwapCallbacks {
        open: |path| {
            let flags = OpenFlags(OpenFlags::O_RDWR);
            let fd = VFS.open(path, flags, 0).map_err(fs_error_to_syscall)?;
            let handle = fd
                .as_any()
                .downcast_ref::<crate::traits::FileHandle>()
                .ok_or(SyscallError::EINVAL)?;
            let st = handle.inode().stat().map_err(fs_error_to_syscall)?;
            if !st.mode.is_file() && st.mode.file_type != crate::types::FileType::BlockDevice {
                return Err(SyscallError::EINVAL);
            }
            Ok((fd, st.dev, st.ino, st.size))
        },
        read_at: |fd, offset, buf| {
            let handle = fd
                .as_any()
                .downcast_ref::<crate::traits::FileHandle>()
                .ok_or(SyscallError::EINVAL)?;
            handle
                .inode()
                .read_at(offset, buf)
                .map_err(fs_error_to_syscall)
        },
        write_at: |fd, offset, buf| {
            let handle = fd
                .as_any()
                .downcast_ref::<crate::traits::FileHandle>()
                .ok_or(SyscallError::EINVAL)?;
            handle
                .inode()
                .write_at(offset, buf)
                .map_err(fs_error_to_syscall)
        },
    });
    kernel_core::swap::register_shmem_swap_callbacks(kernel_core::swap::ShmemSwapCallbacks {
        reclaim_pages: crate::ramfs::reclaim_tmpfs_pages,
        swapoff_recall: crate::ramfs::swapoff_recall_tmpfs_pages,
    });
    kernel_core::cgroup::register_ramfs_cgroup_reparent_callbacks(
        crate::ramfs::reparent_ramfs_cgroup_pages,
        crate::ramfs::has_swapped_ramfs_pages,
    );
    kernel_core::fuse_channel::register_structural_mutation_complete_hook(
        crate::topology::notify_unlocked_mutation,
    );
    kernel_core::syscall::register_vfs_symlink_callback(vfs_symlink_callback);
    kernel_core::syscall::register_vfs_readlink_callback(vfs_readlink_callback);
    kernel_core::syscall::register_vfs_stat_nofollow_callback(vfs_stat_nofollow_callback); // (lstat)
    kernel_core::syscall::register_vfs_extended_callbacks(
        kernel_core::syscall::VfsExtendedCallbacks {
            open_at: |dirfd, path, flags, mode, resolve, auth| {
                prepare_syscall_open_at(
                    dirfd,
                    path,
                    flags,
                    mode,
                    ResolveFlags::from_bits(resolve),
                    auth,
                )
            },
            stat_at: |dirfd, path, follow, empty_path| {
                let (stat, mnt_id) = VFS
                    .stat_at(dirfd, path, follow, empty_path)
                    .map_err(fs_error_to_syscall)?;
                let vfs_stat = vfs_stat_from(stat)?;
                Ok((vfs_stat, mnt_id))
            },
            create_at: |dirfd, path, raw_mode| {
                let perm = (raw_mode & 0o7777) as u16;
                let ftype = raw_mode & 0o170000;
                let file_mode = match ftype {
                    0o040000 => FileMode::directory(perm),
                    0o010000 => FileMode::fifo(perm),
                    0o140000 => FileMode::socket(perm),
                    0 | 0o100000 => FileMode::regular(perm),
                    _ => return Err(SyscallError::EINVAL),
                };
                VFS.create_at(dirfd, path, file_mode)
                    .map(|_| ())
                    .map_err(fs_error_to_syscall)
            },
            mknod_at: |dirfd, path, raw_mode, dev| {
                let perm = (raw_mode & 0o7777) as u16;
                let ftype = raw_mode & 0o170000;
                let file_mode = match ftype {
                    0o020000 => FileMode::char_device(perm),
                    _ => return Err(SyscallError::EINVAL),
                };
                VFS.mknod_at(dirfd, path, file_mode, dev)
                    .map(|_| ())
                    .map_err(fs_error_to_syscall)
            },
            create_socket_at: |dirfd, path, raw_mode| {
                let perm = (raw_mode & 0o7777) as u16;
                let inode = VFS
                    .create_at(dirfd, path, FileMode::socket(perm))
                    .map_err(fs_error_to_syscall)?;
                let stat = inode.stat().map_err(fs_error_to_syscall)?;
                Ok((vfs_stat_from(stat)?, inode))
            },
            unlink_if_ino_at: |dirfd, path, expected| {
                VFS.unlink_if_ino_at(dirfd, path, expected)
                    .map_err(fs_error_to_syscall)
            },
            resolve_socket_at: |dirfd, path| {
                let stat = VFS
                    .resolve_socket_at(dirfd, path)
                    .map_err(fs_error_to_syscall)?
                    .ok_or(SyscallError::ECONNREFUSED)?;
                vfs_stat_from(stat)
            },
            unlink_at: |dirfd, path, must_dir| {
                VFS.unlink_at(dirfd, path, must_dir)
                    .map_err(fs_error_to_syscall)
            },
            rename_at: |olddirfd, old, newdirfd, new, flags| {
                VFS.rename_at_flags(olddirfd, old, newdirfd, new, flags)
                    .map_err(fs_error_to_syscall)
            },
            symlink_at: |target, newdirfd, linkpath| {
                VFS.symlink_at(target, newdirfd, linkpath)
                    .map_err(fs_error_to_syscall)
            },
            readlink_at: |dirfd, path| VFS.readlink_at(dirfd, path).map_err(fs_error_to_syscall),
            readlink_at_into: |dirfd, path, dst| {
                VFS.readlink_at_into(dirfd, path, dst)
                    .map_err(fs_error_to_syscall)
            },
            access_at: |dirfd, path, mode, flags| {
                VFS.access_at(dirfd, path, mode, flags)
                    .map_err(fs_error_to_syscall)
            },
            fchdir: |fd| VFS.fchdir(fd).map_err(fs_error_to_syscall),
            truncate_path: |path, len| VFS.truncate_path(path, len).map_err(fs_error_to_syscall),
            chmod_at: |dirfd, path, mode, nofollow| {
                VFS.chmod_at(dirfd, path, mode, nofollow)
                    .map_err(fs_error_to_syscall)
            },
            fchmod: |fd, mode| VFS.fchmod(fd, mode).map_err(fs_error_to_syscall),
            chown_at: |dirfd, path, uid, gid, nofollow, empty_path| {
                VFS.chown_at(dirfd, path, uid, gid, nofollow, empty_path)
                    .map_err(fs_error_to_syscall)
            },
            fchown: |fd, uid, gid| VFS.fchown(fd, uid, gid).map_err(fs_error_to_syscall),
            utimens_at: |dirfd, path, atime, mtime, nofollow| {
                VFS.utimens_at(dirfd, path, atime, mtime, nofollow)
                    .map_err(fs_error_to_syscall)
            },
            link_at: |olddirfd, oldpath, newdirfd, newpath, follow, empty_path| {
                VFS.link_at(olddirfd, oldpath, newdirfd, newpath, follow, empty_path)
                    .map_err(fs_error_to_syscall)
            },
            statfs: |path| {
                let s = VFS.statfs_path(path).map_err(fs_error_to_syscall)?;
                Ok(kernel_core::syscall::VfsStatFs {
                    f_type: s.f_type,
                    f_bsize: s.f_bsize,
                    f_blocks: s.f_blocks,
                    f_bfree: s.f_bfree,
                    f_bavail: s.f_bavail,
                    f_files: s.f_files,
                    f_ffree: s.f_ffree,
                    f_fsid: s.f_fsid,
                    f_namelen: s.f_namelen,
                    f_frsize: s.f_frsize,
                    f_flags: s.f_flags,
                })
            },
            fstatfs: |fd| {
                let s = VFS.fstatfs(fd).map_err(fs_error_to_syscall)?;
                Ok(kernel_core::syscall::VfsStatFs {
                    f_type: s.f_type,
                    f_bsize: s.f_bsize,
                    f_blocks: s.f_blocks,
                    f_bfree: s.f_bfree,
                    f_bavail: s.f_bavail,
                    f_files: s.f_files,
                    f_ffree: s.f_ffree,
                    f_fsid: s.f_fsid,
                    f_namelen: s.f_namelen,
                    f_frsize: s.f_frsize,
                    f_flags: s.f_flags,
                })
            },
            create_memfd: prepare_syscall_memfd,
            create_sealed_script_memfd: prepare_sealed_script_memfd,
            mount: |source, target, fstype, flags, data, has_cap_admin| {
                VFS.mount_syscall(source, target, fstype, flags, data, has_cap_admin)
            },
            umount2: |target, flags, has_cap_admin| {
                VFS.umount2_syscall(target, flags, has_cap_admin)
            },
        },
    );

    kernel_core::syscall::register_vfs_xattr_notify_callbacks(
        kernel_core::syscall::VfsXattrNotifyCallbacks {
            setxattr: |dirfd, path, at_flags, name, value, flags| {
                VFS.xattr_set_at(dirfd, path, at_flags, name, value, flags)
            },
            getxattr: |dirfd, path, at_flags, name, dst| {
                VFS.xattr_get_at(dirfd, path, at_flags, name, dst)
            },
            listxattr: |dirfd, path, at_flags, dst| VFS.xattr_list_at(dirfd, path, at_flags, dst),
            removexattr: |dirfd, path, at_flags, name| {
                VFS.xattr_remove_at(dirfd, path, at_flags, name)
            },
            resolve_watch_target: |dirfd, path, follow, empty_path| {
                VFS.resolve_watch_target(dirfd, path, follow, empty_path)
                    .map_err(fs_error_to_syscall)
            },
            open_fanotify_fd: |obj, event_f_flags| VFS.open_fanotify_event_fd(obj, event_f_flags),
        },
    );
    kernel_core::syscall::register_vfs_process_context_callbacks(
        kernel_core::syscall::VfsProcessContextCallbacks {
            truncate: vfs_truncate_for_process_callback,
            setxattr: |process, dirfd, path, at_flags, name, value, flags| {
                VFS.xattr_set_at_for_process(process, dirfd, path, at_flags, name, value, flags)
            },
            getxattr: |process, dirfd, path, at_flags, name, dst| {
                VFS.xattr_get_at_for_process(process, dirfd, path, at_flags, name, dst)
            },
            create_socket_at: |process, dirfd, path, raw_mode| {
                let perm = (raw_mode & 0o7777) as u16;
                let inode = VFS
                    .create_at_for_process(process, dirfd, path, FileMode::socket(perm))
                    .map_err(fs_error_to_syscall)?;
                let stat = inode.stat().map_err(fs_error_to_syscall)?;
                Ok((vfs_stat_from(stat)?, inode))
            },
            unlink_if_ino_at: |process, dirfd, path, expected| {
                VFS.unlink_if_ino_at_for_process(process, dirfd, path, expected)
                    .map_err(fs_error_to_syscall)
            },
        },
    );
    kernel_core::syscall::register_vfs_modern_mount_callbacks(
        kernel_core::syscall::VfsModernMountCallbacks {
            fchroot: |fd| VFS.fchroot(fd).map_err(fs_error_to_syscall),
            mount_setattr: |dirfd, path, at_flags, attr_set, attr_clr, prop, idmap, recursive| {
                VFS.mount_setattr_at(
                    dirfd, path, at_flags, attr_set, attr_clr, prop, idmap, recursive,
                )
                .map_err(fs_error_to_syscall)
            },
            apply_mount_tree_attr: |mt_state, attr_set, attr_clr, prop, idmap, recursive| {
                VFS.apply_mount_tree_attr_state(
                    mt_state, attr_set, attr_clr, prop, idmap, recursive,
                )
                .map_err(fs_error_to_syscall)
            },
            listmount: |target, mnt_id, last_mnt_id, reverse, out| {
                VFS.listmount_query(target, mnt_id, last_mnt_id, reverse, out)
                    .map_err(fs_error_to_syscall)
            },
            statmount: |target, mnt_id, mask, out| VFS.statmount_query(target, mnt_id, mask, out),
            file_getattr: |dirfd, path, at_flags| VFS.file_getattr_at(dirfd, path, at_flags),
            file_setattr: |dirfd, path, at_flags, attr| {
                VFS.file_setattr_at(dirfd, path, at_flags, attr)
            },
            resolve_mount_path: |dirfd, path, follow, empty_path| {
                VFS.resolve_mount_path_at(dirfd, path, follow, empty_path)
                    .map_err(fs_error_to_syscall)
            },
            clone_mount_tree: |dirfd, path, follow, empty_path, recursive| {
                VFS.clone_mount_tree_at(dirfd, path, follow, empty_path, recursive)
            },
            attach_mount_tree: |pinned, to_dfd, to_path, to_follow, to_empty, attr_override| {
                VFS.attach_mount_tree_at(
                    pinned,
                    to_dfd,
                    to_path,
                    to_follow,
                    to_empty,
                    attr_override,
                )
            },
            attach_fsmount: |source,
                             fs_type,
                             options,
                             ms_flags,
                             propagation,
                             idmap,
                             creator_pid_ns,
                             to_dfd,
                             to_path,
                             to_follow,
                             to_empty| {
                VFS.attach_fsmount_at(
                    source,
                    fs_type,
                    options,
                    ms_flags,
                    propagation,
                    idmap,
                    creator_pid_ns,
                    to_dfd,
                    to_path,
                    to_follow,
                    to_empty,
                )
            },
            move_mount_at: |from_dfd,
                            from_path,
                            from_follow,
                            from_empty,
                            to_dfd,
                            to_path,
                            to_follow,
                            to_empty| {
                VFS.move_mount_at(
                    from_dfd,
                    from_path,
                    from_follow,
                    from_empty,
                    to_dfd,
                    to_path,
                    to_follow,
                    to_empty,
                )
            },
            cachestat: |fd, off, len| VFS.cachestat_fd(fd, off, len),
            readdir_legacy: vfs_readdir_legacy_callback,
            readdir_legacy_fast: vfs_readdir_legacy_fast_callback,
            try_flock_nonblock: vfs_try_flock_nonblock_callback,
        },
    );
    kernel_core::syscall::register_vfs_fast_abs_callbacks(
        kernel_core::syscall::VfsFastAbsCallbacks {
            fast_stat_at: |dir_fd, path, follow, euid, egid, event_seq| match VFS
                .fast_stat_at(dir_fd, path, follow, euid, egid, event_seq)
                .map_err(fs_error_to_syscall)?
            {
                Some((stat, mnt_id)) => Ok(Some((vfs_stat_from(stat)?, mnt_id))),
                None => Ok(None),
            },
            fast_access_at: |dir_fd,
                             path,
                             mode,
                             follow,
                             check_uid,
                             check_gid,
                             euid,
                             egid,
                             event_seq| {
                VFS.fast_access_at(
                    dir_fd, path, mode, follow, check_uid, check_gid, euid, egid, event_seq,
                )
                .map_err(fs_error_to_syscall)
            },
            fast_readlink_at_into: |dir_fd, path, dst, euid, egid, event_seq| {
                VFS.fast_readlink_at_into(dir_fd, path, dst, euid, egid, event_seq)
                    .map_err(fs_error_to_syscall)
            },
            fast_statfs_abs: |path, euid, egid, event_seq| match VFS
                .fast_statfs_abs(path, euid, egid, event_seq)
                .map_err(fs_error_to_syscall)?
            {
                Some(s) => Ok(Some(kernel_core::syscall::VfsStatFs {
                    f_type: s.f_type,
                    f_bsize: s.f_bsize,
                    f_blocks: s.f_blocks,
                    f_bfree: s.f_bfree,
                    f_bavail: s.f_bavail,
                    f_files: s.f_files,
                    f_ffree: s.f_ffree,
                    f_fsid: s.f_fsid,
                    f_namelen: s.f_namelen,
                    f_frsize: s.f_frsize,
                    f_flags: s.f_flags,
                })),
                None => Ok(None),
            },
            fast_open_rdonly_at: |dir_fd, path, flags, euid, egid, event_seq| {
                VFS.fast_open_rdonly_at(dir_fd, path, flags, euid, egid, event_seq)
                    .map_err(fs_error_to_syscall)
            },
            fast_open_create_abs: |path, flags, mode, umask, euid, egid, event_seq| {
                VFS.fast_open_create_abs(path, flags, mode, umask, euid, egid, event_seq)
                    .map_err(fs_error_to_syscall)
            },
            fast_mkdir_abs: |path, mode, umask, euid, egid, event_seq| {
                VFS.fast_mkdir_abs(path, mode, umask, euid, egid, event_seq)
                    .map_err(fs_error_to_syscall)
            },
            fast_chmod_abs: |path, mode, nofollow, euid, egid, event_seq| {
                VFS.fast_chmod_abs(path, mode, nofollow, euid, egid, event_seq)
                    .map_err(fs_error_to_syscall)
            },
            fast_chown_abs: |path, uid, gid, nofollow, euid, egid, event_seq| {
                VFS.fast_chown_abs(path, uid, gid, nofollow, euid, egid, event_seq)
                    .map_err(fs_error_to_syscall)
            },
            fast_truncate_abs: |path, len, euid, egid, event_seq| {
                VFS.fast_truncate_abs(path, len, euid, egid, event_seq)
                    .map_err(fs_error_to_syscall)
            },
            fast_chdir_abs: |path, fs_ptr, euid, egid, event_seq| {
                VFS.fast_chdir_abs(path, fs_ptr, euid, egid, event_seq)
                    .map_err(fs_error_to_syscall)
            },
            fast_utimens_at: |dir_fd, path, atime, mtime, nofollow, euid, egid, event_seq| {
                VFS.fast_utimens_at(dir_fd, path, atime, mtime, nofollow, euid, egid, event_seq)
                    .map_err(fs_error_to_syscall)
            },
            fast_unlink_abs: |path, must_dir, euid, egid, event_seq| {
                VFS.fast_unlink_abs(path, must_dir, euid, egid, event_seq)
                    .map_err(fs_error_to_syscall)
            },
            fast_link_abs: |oldpath, newpath, follow, euid, egid, event_seq| {
                VFS.fast_link_abs(oldpath, newpath, follow, euid, egid, event_seq)
                    .map_err(fs_error_to_syscall)
            },
            fast_rename_abs: |oldpath, newpath, noreplace, euid, egid, event_seq| {
                VFS.fast_rename_abs(oldpath, newpath, noreplace, euid, egid, event_seq)
                    .map_err(fs_error_to_syscall)
            },
            fast_getcwd_into: |dst| VFS.fast_getcwd_into(dst).map_err(fs_error_to_syscall),
        },
    );

    // Register mount namespace materialization callback.
    // This enables eager materialization when namespaces are created via
    // sys_clone(CLONE_NEWNS) or sys_unshare(CLONE_NEWNS), preventing
    // post-clone parent mounts from leaking into child namespaces.
    kernel_core::register_mount_ns_materialize_callback(mount_ns_materialize_callback);
    kernel_core::register_mount_ns_materialize_rollback_callback(
        mount_ns_materialize_rollback_callback,
    );

    klog_always!("VFS syscall callbacks registered (openat2 enabled, R74-2 materialize enabled, R173-07 pread64/pwrite64 enabled, M0-6 symlink enabled)");
}

/// Mount namespace materialization callback.
///
/// Called by syscall layer when a new mount namespace is created to ensure
/// the mount table is eagerly materialized, preventing race conditions where
/// parent namespace mounts could leak into the child.
fn mount_ns_materialize_callback(
    ns: &alloc::sync::Arc<kernel_core::MountNamespace>,
) -> Result<(), SyscallError> {
    VFS.materialize_namespace(ns).map_err(fs_error_to_syscall)
}

fn mount_ns_materialize_rollback_callback(ns: &alloc::sync::Arc<kernel_core::MountNamespace>) {
    VFS.rollback_materialized_namespace(ns);
}

/// VFS create callback for syscall registration
///
/// Called by sys_mkdir to create directories
fn vfs_create_callback(path: &str, mode: u32, is_dir: bool) -> Result<(), SyscallError> {
    let file_mode = if is_dir {
        FileMode::directory((mode & 0o7777) as u16)
    } else {
        FileMode::regular((mode & 0o7777) as u16)
    };

    VFS.create(path, file_mode)
        .map(|_| ())
        .map_err(fs_error_to_syscall)
}

/// VFS unlink callback for syscall registration
///
/// Called by sys_unlink/sys_rmdir to delete files/directories
fn vfs_unlink_callback(path: &str, must_be_dir: Option<bool>) -> Result<(), SyscallError> {
    VFS.unlink(path, must_be_dir).map_err(fs_error_to_syscall)
}

/// VFS rename callback for syscall registration.
///
/// Called by sys_rename / sys_renameat / sys_renameat2.
fn vfs_rename_callback(old: &str, new: &str, noreplace: bool) -> Result<(), SyscallError> {
    VFS.rename(old, new, noreplace).map_err(fs_error_to_syscall)
}

/// VFS readdir callback for syscall registration
///
/// Called by sys_getdents64 to read directory entries.
///
/// Added `max_bytes` budget parameter. The callback estimates the serialized
/// dirent64 size for each entry (header + name + NUL + 8-byte alignment) and stops
/// collecting once the estimated total exceeds the budget. This prevents unbounded kernel
/// heap allocation from large directories, which would trigger OOM panic via
/// `alloc_error_handler`.
///
/// If the first entry alone exceeds the budget, returns `EINVAL` (Linux-compatible behavior
/// for buffer-too-small).
fn commit_readdir_copy_result(
    offset: &mut u64,
    entries: &[kernel_core::DirEntry],
    expected_bytes: usize,
    copy_result: Result<usize, SyscallError>,
) -> Result<usize, SyscallError> {
    let written = copy_result?;
    if written != expected_bytes {
        return Err(SyscallError::EIO);
    }
    if let Some(last) = entries.last() {
        *offset = u64::try_from(last.next_cookie).map_err(|_| SyscallError::EOVERFLOW)?;
    }
    Ok(written)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReaddirReserveAction {
    Append,
    FinishPartial,
}

/// Distinguish true end-of-directory from staging allocation
/// failure. Before any entry is complete, OOM must be observable as ENOMEM;
/// after a complete prefix exists, Linux getdents semantics return that prefix
/// and leave the uncommitted entry for the next call.
fn classify_readdir_reserve(
    completed_entries: usize,
    reserve_result: Result<(), TryReserveError>,
) -> Result<ReaddirReserveAction, SyscallError> {
    match reserve_result {
        Ok(()) => Ok(ReaddirReserveAction::Append),
        Err(_) if completed_entries == 0 => Err(SyscallError::ENOMEM),
        Err(_) => Ok(ReaddirReserveAction::FinishPartial),
    }
}

/// Apply the SAME partial-result rule to an allocation failure raised
/// by `Inode::readdir` itself.
///
/// Making per-entry name construction fallible creates a second way for the
/// staging loop to hit OOM: the filesystem now returns `NoMem`/`NoSpace` instead
/// of aborting. The loop's only error leg returned immediately and dropped the
/// whole `entries` vector, so a failure on entry 500 of an enumeration threw away
/// 499 complete records — a violation of the getdents64 partial-result contract
/// and, worse, a silent one: userspace would see ENOMEM for a call that had
/// already consumed no cookie and could never make progress.
///
/// Allocation failure is therefore classified exactly like a staging-reservation
/// failure: ENOMEM only while nothing is complete, otherwise commit the prefix and
/// leave the failing entry for the next call (the cookie is not advanced past it,
/// and `commit_readdir_copy_result` only publishes after a successful copyout, so
/// the retry re-reads the same entry).
///
/// Errors that are NOT allocation failures keep propagating: an I/O error or
/// corrupt on-disk record must not be disguised as end-of-directory.
fn classify_readdir_error(
    completed_entries: usize,
    error: FsError,
) -> Result<ReaddirReserveAction, SyscallError> {
    let transient_alloc_failure = matches!(error, FsError::NoMem | FsError::NoSpace);
    if !transient_alloc_failure {
        return Err(fs_error_to_syscall(error));
    }
    if completed_entries == 0 {
        return Err(SyscallError::ENOMEM);
    }
    Ok(ReaddirReserveAction::FinishPartial)
}

fn vfs_readdir_callback(
    fd: i32,
    max_bytes: usize,
    user_dst: *mut u8,
    copyout: kernel_core::syscall::VfsDirCopyout,
) -> Result<usize, SyscallError> {
    use kernel_core::current_pid;

    let pid = kernel_core::current_pid().ok_or(SyscallError::ESRCH)?;

    // Get inode and the shared offset object (which pins `FileLifetime`) without
    // cloning `ProcessArc` or taking `PROCESS_TABLE`/`Process.lock()` when the
    // per-CPU `FilesTable` cache hits.
    let fast_lookup = kernel_core::process::with_current_fd_direct(pid, fd, |maybe_handle| {
        let handle = maybe_handle.ok_or(SyscallError::EBADF)?;
        let file_handle = handle
            .as_any()
            .downcast_ref::<FileHandle>()
            .ok_or(SyscallError::ENOTDIR)?;
        if !file_handle.flags().allows_readdir() {
            return Err(SyscallError::EBADF);
        }
        Ok((Arc::clone(&file_handle.inode), file_handle.offset.clone()))
    });
    let (inode, shared_offset) = match fast_lookup {
        Some(res) => res?,
        None => kernel_core::process::with_process_ref(pid, |proc_arc| {
            let proc = proc_arc.lock();
            let handle = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;

            // Downcast to FileHandle
            let file_handle = handle
                .as_any()
                .downcast_ref::<FileHandle>()
                .ok_or(SyscallError::ENOTDIR)?;

            // Require a readable (non-O_PATH) description for
            // getdents64. O_PATH and residual non-readable access modes (O_WRONLY,
            // illegal mode 3 if any path skipped open validation) must not enumerate.
            if !file_handle.flags().allows_readdir() {
                return Err(SyscallError::EBADF);
            }

            Ok((Arc::clone(&file_handle.inode), file_handle.offset.clone()))
        })
        .ok_or(SyscallError::ESRCH)??,
    };
    // Process lock released here - safe for procfs operations
    if !inode.is_dir() {
        return Err(SyscallError::ENOTDIR);
    }

    // Add MAC check for sys_getdents64.
    // Skip `OperationContext::current()` + `inode.stat()` when LSM is in
    // permissive no-op mode.
    if !lsm::is_permissive_noop() {
        let dir_stat = inode.stat().map_err(fs_error_to_syscall)?;
        let context = crate::context::OperationContext::current().map_err(fs_error_to_syscall)?;
        lsm::hook_file_permission(&context.subject, dir_stat.ino, 0x05)
            .map_err(|_| SyscallError::EACCES)?;
    }

    readdir64_on_inode_with_copyout(
        &inode,
        &shared_offset,
        max_bytes,
        |bytes| {
            kernel_core::usercopy::copy_to_user_safe(user_dst, bytes)
                .map_err(|_| SyscallError::EFAULT)
        },
        |entries| copyout(user_dst, max_bytes, entries),
    )
}

fn readdir64_on_inode_with_copyout<FB, FE>(
    inode: &Arc<dyn Inode>,
    shared_offset: &crate::traits::SharedFileOffset,
    max_bytes: usize,
    mut copy_batch: FB,
    mut copy_entries: FE,
) -> Result<usize, SyscallError>
where
    FB: FnMut(&[u8]) -> Result<(), SyscallError>,
    FE: FnMut(&[kernel_core::DirEntry]) -> Result<usize, SyscallError>,
{
    // Serialize with seek and other readers, including through a blocking
    // filesystem callback or user fault. Only publication needs the spinlock.
    let _pos = shared_offset.lock_pos();
    let mut cookie = shared_offset.load_lockfree();
    let start_offset = usize::try_from(cookie).map_err(|_| SyscallError::EOVERFLOW)?;

    // Zero-allocation O(N) fast path for filesystems implementing direct wire
    // serialization (e.g., `RamFs`). Uses a 4 KiB stack staging buffer and a
    // single `copy_to_user_safe`; preserves RF180-14 atomic cookie commit and
    // skips stack zeroing on non-batch filesystems.
    if inode.supports_dirent64_batch() {
        const FAST_WIRE_CAP: usize = 4096;
        let fast_cap = max_bytes.min(FAST_WIRE_CAP);
        let mut fast_wire = [core::mem::MaybeUninit::<u8>::uninit(); FAST_WIRE_CAP];
        if let Some(batch_res) =
            inode.readdir_dirent64_batch(start_offset, &mut fast_wire[..fast_cap])
        {
            let (written, next_offset) = batch_res.map_err(fs_error_to_syscall)?;
            if written == 0 {
                return Ok(0);
            }
            // SAFETY: `readdir_dirent64_batch` initialized `fast_wire[..written]`.
            let bytes =
                unsafe { core::slice::from_raw_parts(fast_wire.as_ptr().cast::<u8>(), written) };
            copy_batch(bytes)?;
            *shared_offset.lock() = next_offset as u64;
            return Ok(written);
        }
    }

    // Budget against the exact Linux wire record. `d_name`
    // starts immediately after d_type at byte 19; the 24-byte Rust struct size
    // includes tail padding and must never be used as the flexible-tail offset.
    const DIRENT64_HEADER_SIZE: usize = kernel_core::syscall::LINUX_DIRENT64_NAME_OFFSET;
    struct ReaddirSyscallGuard<'a>(&'a dyn crate::traits::Inode);
    impl Drop for ReaddirSyscallGuard<'_> {
        fn drop(&mut self) {
            self.0.on_readdir_syscall_done();
        }
    }
    let _readdir_guard = ReaddirSyscallGuard(inode.as_ref());
    let mut entries = Vec::new();
    let mut offset = start_offset;
    let mut estimated_bytes: usize = 0;
    let mut pending_cycle = inode.snapshot_dir_cycle();
    let dir_caller = if pending_cycle.is_some() {
        crate::traits::current_dir_caller_ids()
    } else {
        (0, 0, 0)
    };

    loop {
        match inode.readdir_for_caller(offset, dir_caller) {
            Ok(Some((next, entry))) => {
                let mut next_cycle = pending_cycle;
                if let Some(ref mut c) = next_cycle {
                    if next == start_offset || !c.step(offset, next) {
                        if entries.is_empty() {
                            return Err(SyscallError::EIO);
                        }
                        break;
                    }
                }
                let next_cookie = match i64::try_from(next) {
                    Ok(c) => c,
                    Err(_) => {
                        if entries.is_empty() {
                            return Err(SyscallError::EOVERFLOW);
                        }
                        break;
                    }
                };
                // Estimate the serialized record length for this entry
                let reclen = (DIRENT64_HEADER_SIZE + entry.name.len() + 1 + 7) & !7;

                // If the first entry alone exceeds the budget, return EINVAL
                // (Linux-compatible: buffer too small to fit even one record).
                if entries.is_empty() && reclen > max_bytes {
                    return Err(SyscallError::EINVAL);
                }

                // Stop collecting if adding this entry would exceed the budget.
                // The entries collected so far are within budget.
                // Use saturating_add as defensive measure against overflow,
                // even though max_bytes is capped at 1MB making overflow impossible.
                if estimated_bytes.saturating_add(reclen) > max_bytes {
                    break;
                }
                // Convert VFS DirEntry to kernel_core DirEntry
                let file_type = match entry.file_type {
                    crate::types::FileType::Regular => kernel_core::FileType::Regular,
                    crate::types::FileType::Directory => kernel_core::FileType::Directory,
                    crate::types::FileType::CharDevice => kernel_core::FileType::CharDevice,
                    crate::types::FileType::BlockDevice => kernel_core::FileType::BlockDevice,
                    crate::types::FileType::Symlink => kernel_core::FileType::Symlink,
                    crate::types::FileType::Fifo => kernel_core::FileType::Fifo,
                    crate::types::FileType::Socket => kernel_core::FileType::Socket,
                };
                // Growth remains fallible, but allocation
                // failure is not end-of-directory. With no completed record it
                // is ENOMEM; otherwise copy and commit only the completed prefix.
                let reserve_result = entries.try_reserve(1);
                match classify_readdir_reserve(entries.len(), reserve_result)? {
                    ReaddirReserveAction::Append => {}
                    ReaddirReserveAction::FinishPartial => break,
                }
                entries.push(kernel_core::DirEntry {
                    name: entry.name,
                    ino: entry.ino,
                    file_type,
                    next_cookie,
                });
                estimated_bytes += reclen;
                pending_cycle = next_cycle;
                offset = next;
            }
            Ok(None) => break,
            Err(e) => {
                // An allocation failure inside `readdir` must not
                // discard the completed prefix. Break BEFORE `estimated_bytes` is
                // advanced (it is only advanced on the append path), so the byte
                // count still matches `entries` exactly and
                // `commit_readdir_copy_result`'s equality check holds.
                match classify_readdir_error(entries.len(), e)? {
                    ReaddirReserveAction::FinishPartial => break,
                    // `classify_readdir_error` never returns Append; it either
                    // propagates the error or requests the partial commit.
                    ReaddirReserveAction::Append => break,
                }
            }
        }
    }

    // The helper publishes only after successful copyout and an
    // exact byte-count proof. EFAULT/EIO retries retain the original cookie
    // and the original committed cycle state.
    let written = commit_readdir_copy_result(
        &mut cookie,
        &entries,
        estimated_bytes,
        copy_entries(&entries),
    )?;
    {
        let mut offset_guard = shared_offset.lock();
        *offset_guard = cookie;
        if written > 0 {
            if let Some(c) = pending_cycle {
                inode.commit_dir_cycle(c);
            }
        }
    }
    Ok(written)
}

/// Fast-leaf legacy `getdents(78)` (`struct linux_dirent`) for in-memory
/// directories (`RamFs`): looks up `(inode, shared_offset)` directly via
/// `files_ptr` (zero `PROCESS_TABLE` / `Process` lock, zero heap allocation),
/// then tries the position gate for shared descriptions. Contention falls
/// back before serialization or copyout so this CPU-specific path never waits.
fn vfs_readdir_legacy_fast_callback(
    cpu: usize,
    pid: kernel_core::ProcessId,
    files_ptr: usize,
    fd: i32,
    max_bytes: usize,
    user_dst: *mut u8,
) -> Option<Result<usize, SyscallError>> {
    // SAFETY: Caller verified `files_ptr != 0` via `FastLeafSlot::verify_seqlock()`.
    const FAST_WIRE_CAP: usize = 4096;
    let fast_cap = max_bytes.min(FAST_WIRE_CAP);
    let mut fast_wire = [core::mem::MaybeUninit::<u8>::uninit(); FAST_WIRE_CAP];

    enum LegacyReaddirPlan {
        Unshared {
            written: usize,
            old_offset: u64,
        },
        Shared {
            inode: Arc<dyn Inode>,
            shared_offset: crate::traits::SharedFileOffset,
        },
    }

    let resolved = unsafe {
        kernel_core::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(handle) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            let Some(file_handle) = handle.as_any().downcast_ref::<FileHandle>() else {
                return Some(Err(SyscallError::ENOTDIR));
            };
            if !file_handle.inode.supports_dirent64_leaf_fast() || !lsm::is_permissive_noop() {
                return None;
            }
            if !file_handle.flags().allows_readdir() {
                return Some(Err(SyscallError::EBADF));
            }
            if !file_handle.is_dir_cached() {
                return Some(Err(SyscallError::ENOTDIR));
            }
            // Fast path for unshared directory descriptions (no fork/dup peer):
            // serialize directly under `files_ptr` lock with zero `Arc` clone/drop,
            // and roll back the offset on `EFAULT` (safe because `strong_count == 1`
            // guarantees no peer shares this offset).
            if file_handle.offset.is_unshared() {
                let mut offset_guard = file_handle.offset.lock();
                let Ok(start_offset) = usize::try_from(*offset_guard) else {
                    return Some(Err(SyscallError::EOVERFLOW));
                };
                let batch_res = file_handle
                    .inode
                    .readdir_dirent_legacy_batch(start_offset, &mut fast_wire[..fast_cap])?;
                let (written, next_offset) = match batch_res {
                    Ok(v) => v,
                    Err(e) => return Some(Err(fs_error_to_syscall(e))),
                };
                if written == 0 {
                    return Some(Ok(LegacyReaddirPlan::Unshared {
                        written: 0,
                        old_offset: start_offset as u64,
                    }));
                }
                *offset_guard = next_offset as u64;
                return Some(Ok(LegacyReaddirPlan::Unshared {
                    written,
                    old_offset: start_offset as u64,
                }));
            }
            Some(Ok(LegacyReaddirPlan::Shared {
                inode: Arc::clone(&file_handle.inode),
                shared_offset: file_handle.offset.clone(),
            }))
        })
    }?;
    match resolved {
        Err(e) => Some(Err(e)),
        Ok(LegacyReaddirPlan::Unshared {
            written,
            old_offset,
        }) => {
            if written == 0 {
                return Some(Ok(0));
            }
            // SAFETY: `readdir_dirent_legacy_batch` initialized `fast_wire[..written]`.
            // lint-repr-c-copy: allow (raw initialized linux_dirent wire buffer)
            let bytes =
                unsafe { core::slice::from_raw_parts(fast_wire.as_ptr().cast::<u8>(), written) };
            if kernel_core::usercopy::copy_to_user_safe_on_cpu(cpu, pid, user_dst, bytes).is_err() {
                unsafe {
                    kernel_core::process::with_files_ptr_locked(files_ptr, |files| {
                        if let Some(handle) = files.get_fd_direct(fd) {
                            handle.try_rollback_read_offset(old_offset);
                        }
                    });
                }
                return Some(Err(SyscallError::EFAULT));
            }
            Some(Ok(written))
        }
        Ok(LegacyReaddirPlan::Shared {
            inode,
            shared_offset,
        }) => readdir_legacy_shared_fast_with_copyout(
            &inode,
            &shared_offset,
            &mut fast_wire[..fast_cap],
            |bytes| {
                kernel_core::usercopy::copy_to_user_safe_on_cpu(cpu, pid, user_dst, bytes)
                    .map_err(|_| SyscallError::EFAULT)
            },
        ),
    }
}

fn readdir_legacy_shared_fast_with_copyout<F>(
    inode: &Arc<dyn Inode>,
    shared_offset: &crate::traits::SharedFileOffset,
    fast_wire: &mut [core::mem::MaybeUninit<u8>],
    mut copy_batch: F,
) -> Option<Result<usize, SyscallError>>
where
    F: FnMut(&[u8]) -> Result<(), SyscallError>,
{
    let _pos = shared_offset.try_lock_pos()?;
    let Ok(start_offset) = usize::try_from(shared_offset.load_lockfree()) else {
        return Some(Err(SyscallError::EOVERFLOW));
    };
    let batch_res = inode.readdir_dirent_legacy_batch(start_offset, fast_wire)?;
    let (written, next_offset) = match batch_res {
        Ok(v) => v,
        Err(e) => return Some(Err(fs_error_to_syscall(e))),
    };
    if written == 0 {
        return Some(Ok(0));
    }
    // SAFETY: `readdir_dirent_legacy_batch` initialized `fast_wire[..written]`.
    // lint-repr-c-copy: allow (raw initialized linux_dirent wire buffer)
    let bytes = unsafe { core::slice::from_raw_parts(fast_wire.as_ptr().cast::<u8>(), written) };
    if let Err(err) = copy_batch(bytes) {
        return Some(Err(err));
    }
    *shared_offset.lock() = next_offset as u64;
    Some(Ok(written))
}

/// Legacy `getdents(78)` (`struct linux_dirent`) directory reader.
///
/// Record layout on x86-64:
///   0..8:   d_ino (u64)
///   8..16:  d_off (i64)
///   16..18: d_reclen (u16, 8-byte aligned)
///   18..:   d_name (NUL-terminated) + zero padding + d_type (u8 at reclen - 1)
fn vfs_readdir_legacy_callback(
    fd: i32,
    max_bytes: usize,
    user_dst: *mut u8,
) -> Result<usize, SyscallError> {
    let pid = kernel_core::current_pid().ok_or(SyscallError::ESRCH)?;
    let (inode, shared_offset) = kernel_core::process::with_process_ref(pid, |process| {
        let proc = process.lock();
        let handle = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        let file_handle = handle
            .as_any()
            .downcast_ref::<FileHandle>()
            .ok_or(SyscallError::ENOTDIR)?;
        if !file_handle.flags().allows_readdir() {
            return Err(SyscallError::EBADF);
        }
        Ok((Arc::clone(&file_handle.inode), file_handle.offset.clone()))
    })
    .ok_or(SyscallError::ESRCH)??;

    if !inode.is_dir() {
        return Err(SyscallError::ENOTDIR);
    }
    if !lsm::is_permissive_noop() {
        let dir_stat = inode.stat().map_err(fs_error_to_syscall)?;
        let context = crate::context::OperationContext::current().map_err(fs_error_to_syscall)?;
        lsm::hook_file_permission(&context.subject, dir_stat.ino, 0x05)
            .map_err(|_| SyscallError::EACCES)?;
    }

    readdir_legacy_on_inode_with_copyout(&inode, &shared_offset, max_bytes, |bytes| {
        kernel_core::usercopy::copy_to_user_safe(user_dst, bytes).map_err(|_| SyscallError::EFAULT)
    })
}

fn readdir_legacy_on_inode_with_copyout<F>(
    inode: &Arc<dyn Inode>,
    shared_offset: &crate::traits::SharedFileOffset,
    max_bytes: usize,
    mut copy_wire: F,
) -> Result<usize, SyscallError>
where
    F: FnMut(&[u8]) -> Result<(), SyscallError>,
{
    let _pos = shared_offset.lock_pos();
    let mut offset =
        usize::try_from(shared_offset.load_lockfree()).map_err(|_| SyscallError::EOVERFLOW)?;
    if inode.supports_dirent64_batch() {
        const FAST_WIRE_CAP: usize = 4096;
        let fast_cap = max_bytes.min(FAST_WIRE_CAP);
        let mut fast_wire = [core::mem::MaybeUninit::<u8>::uninit(); FAST_WIRE_CAP];
        if let Some(batch_res) =
            inode.readdir_dirent_legacy_batch(offset, &mut fast_wire[..fast_cap])
        {
            let (written, next_offset) = batch_res.map_err(fs_error_to_syscall)?;
            if written == 0 {
                return Ok(0);
            }
            // SAFETY: `readdir_dirent_legacy_batch` initialized `fast_wire[..written]`.
            // lint-repr-c-copy: allow (raw initialized linux_dirent wire buffer)
            let bytes =
                unsafe { core::slice::from_raw_parts(fast_wire.as_ptr().cast::<u8>(), written) };
            copy_wire(bytes)?;
            *shared_offset.lock() = next_offset as u64;
            return Ok(written);
        }
    }
    let cap = max_bytes.min(64 * 1024);
    struct LegacyReaddirSyscallGuard<'a>(&'a dyn crate::traits::Inode);
    impl Drop for LegacyReaddirSyscallGuard<'_> {
        fn drop(&mut self) {
            self.0.on_readdir_syscall_done();
        }
    }
    let _readdir_guard = LegacyReaddirSyscallGuard(inode.as_ref());
    let mut wire = mm::AdmittedVec::new(mm::HeapClass::Vfs);
    let call_start_offset = offset;
    let mut last_next = offset;
    let mut saw_entry = false;
    let mut pending_cycle = inode.snapshot_dir_cycle();
    let dir_caller = if pending_cycle.is_some() {
        crate::traits::current_dir_caller_ids()
    } else {
        (0, 0, 0)
    };

    loop {
        match inode.readdir_for_caller(offset, dir_caller) {
            Ok(Some((next, entry))) => {
                let mut next_cycle = pending_cycle;
                if let Some(ref mut c) = next_cycle {
                    if next == call_start_offset || !c.step(offset, next) {
                        if !saw_entry {
                            return Err(SyscallError::EIO);
                        }
                        break;
                    }
                }
                let next_cookie = match i64::try_from(next) {
                    Ok(c) => c,
                    Err(_) => {
                        if !saw_entry {
                            return Err(SyscallError::EOVERFLOW);
                        }
                        break;
                    }
                };
                let name_bytes = entry.name.as_bytes();
                let raw_len = 18usize
                    .checked_add(name_bytes.len())
                    .and_then(|v| v.checked_add(2))
                    .ok_or(SyscallError::EINVAL)?;
                let reclen = (raw_len + 7) & !7;
                if reclen > u16::MAX as usize {
                    return Err(SyscallError::EINVAL);
                }
                if wire.len().saturating_add(reclen) > cap {
                    if !saw_entry {
                        return Err(SyscallError::EINVAL);
                    }
                    break;
                }
                let start = wire.len();
                wire.try_reserve(reclen).map_err(|_| SyscallError::ENOMEM)?;
                for _ in 0..reclen {
                    wire.try_push(0).map_err(|_| SyscallError::ENOMEM)?;
                }
                let rec = &mut wire.as_mut_slice()[start..start + reclen];
                rec[0..8].copy_from_slice(&entry.ino.to_ne_bytes());
                rec[8..16].copy_from_slice(&next_cookie.to_ne_bytes());
                rec[16..18].copy_from_slice(&(reclen as u16).to_ne_bytes());
                rec[18..18 + name_bytes.len()].copy_from_slice(name_bytes);
                let dt: u8 = match entry.file_type {
                    crate::types::FileType::Fifo => 1,
                    crate::types::FileType::CharDevice => 2,
                    crate::types::FileType::Directory => 4,
                    crate::types::FileType::BlockDevice => 6,
                    crate::types::FileType::Regular => 8,
                    crate::types::FileType::Symlink => 10,
                    crate::types::FileType::Socket => 12,
                };
                rec[reclen - 1] = dt;
                saw_entry = true;
                last_next = next;
                pending_cycle = next_cycle;
                offset = next;
            }
            Ok(None) => break,
            Err(e) => {
                if saw_entry {
                    break;
                }
                return Err(fs_error_to_syscall(e));
            }
        }
    }

    if wire.is_empty() {
        return Ok(0);
    }
    copy_wire(wire.as_slice())?;
    {
        let mut offset_guard = shared_offset.lock();
        *offset_guard = last_next as u64;
        if let Some(c) = pending_cycle {
            inode.commit_dir_cycle(c);
        }
    }
    Ok(wire.len())
}

#[cfg(test)]
mod readdir_cookie_tests {
    use super::*;

    fn deterministic_reserve_failure() -> Result<(), TryReserveError> {
        let mut probe = Vec::<u8>::new();
        probe.try_reserve(usize::MAX)
    }

    #[test]
    fn copy_fault_preserves_cookie_then_retry_commits() {
        let entries = [kernel_core::DirEntry {
            name: "entry".into(),
            ino: 1,
            file_type: kernel_core::FileType::Regular,
            next_cookie: 0x1234_5678,
        }];
        let mut offset = 0x55u64;
        assert!(matches!(
            commit_readdir_copy_result(&mut offset, &entries, 24, Err(SyscallError::EFAULT)),
            Err(SyscallError::EFAULT)
        ));
        assert_eq!(offset, 0x55, "fault must not consume the resume cookie");
        assert_eq!(
            commit_readdir_copy_result(&mut offset, &entries, 24, Ok(16)),
            Err(SyscallError::EIO)
        );
        assert_eq!(offset, 0x55, "short copy must leave the cookie unchanged");
        assert_eq!(
            commit_readdir_copy_result(&mut offset, &entries, 24, Ok(24)).unwrap(),
            24
        );
        assert_eq!(offset, 0x1234_5678);
    }

    #[test]
    fn first_entry_reserve_failure_returns_enomem_not_false_eof() {
        let reserve_result = deterministic_reserve_failure();
        assert!(
            reserve_result.is_err(),
            "capacity overflow must be deterministic"
        );
        assert!(matches!(
            classify_readdir_reserve(0, reserve_result),
            Err(SyscallError::ENOMEM)
        ));
    }

    #[test]
    fn later_reserve_failure_commits_completed_prefix() {
        let entries = [kernel_core::DirEntry {
            name: "complete".into(),
            ino: 7,
            file_type: kernel_core::FileType::Regular,
            next_cookie: 0x4321,
        }];
        let reserve_result = deterministic_reserve_failure();
        assert!(
            reserve_result.is_err(),
            "capacity overflow must be deterministic"
        );
        assert_eq!(
            classify_readdir_reserve(entries.len(), reserve_result).unwrap(),
            ReaddirReserveAction::FinishPartial
        );

        let expected_bytes =
            (kernel_core::syscall::LINUX_DIRENT64_NAME_OFFSET + entries[0].name.len() + 1 + 7) & !7;
        let mut offset = 0x55u64;
        assert_eq!(
            commit_readdir_copy_result(&mut offset, &entries, expected_bytes, Ok(expected_bytes),)
                .unwrap(),
            expected_bytes
        );
        assert_eq!(offset, entries[0].next_cookie as u64);
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test verifying #497 readdir lock discipline across I/O and copyout)
    fn readdir_paths_release_offset_spinlock_and_hold_pos_gate_across_io_and_copyout() {
        use crate::traits::{Inode, SharedFileOffset};
        use crate::types::{DirEntry, FileMode, FsError, Stat};
        use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct ProbeDirInode {
            shared_offset: SharedFileOffset,
            batch_mode: AtomicBool,
            io_checks: AtomicUsize,
        }

        impl ProbeDirInode {
            fn assert_lock_discipline(&self) {
                assert!(
                    self.shared_offset.try_lock().is_some(),
                    "SharedFileOffset spinlock must be released during directory I/O"
                );
                assert!(
                    self.shared_offset.try_lock_pos().is_none(),
                    "SharedFileOffset position gate must remain held during directory I/O"
                );
                // lint-fetch-add: allow
                self.io_checks.fetch_add(1, Ordering::Relaxed);
            }
        }

        impl Inode for ProbeDirInode {
            fn ino(&self) -> u64 {
                42
            }
            fn fs_id(&self) -> u64 {
                77
            }
            fn stat(&self) -> Result<Stat, FsError> {
                Ok(Stat {
                    dev: 77,
                    ino: 42,
                    mode: FileMode::directory(0o755),
                    ..Stat::default()
                })
            }
            fn open(
                self: Arc<Self>,
                flags: crate::types::OpenFlags,
                prepared: crate::traits::PreparedFileHandle,
            ) -> Result<kernel_core::FileDescriptor, FsError> {
                Ok(prepared.finalize(self, flags, true))
            }
            fn is_dir(&self) -> bool {
                true
            }
            fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
                self.assert_lock_discipline();
                if offset == 0 {
                    Ok(Some((
                        7,
                        DirEntry {
                            // lint-fallible: INFALLIBLE-OK(hosted unit test fixture name)
                            name: alloc::string::String::from("alpha"),
                            ino: 100,
                            file_type: crate::types::FileType::Regular,
                        },
                    )))
                } else {
                    Ok(None)
                }
            }
            fn supports_dirent64_batch(&self) -> bool {
                self.batch_mode.load(Ordering::Relaxed)
            }
            fn readdir_dirent64_batch(
                &self,
                offset: usize,
                out: &mut [core::mem::MaybeUninit<u8>],
            ) -> Option<Result<(usize, usize), FsError>> {
                if !self.batch_mode.load(Ordering::Relaxed) {
                    return None;
                }
                self.assert_lock_discipline();
                if offset != 0 {
                    return Some(Ok((0, offset)));
                }
                for b in &mut out[..24] {
                    b.write(0xAA);
                }
                Some(Ok((24, 9)))
            }
            fn readdir_dirent_legacy_batch(
                &self,
                offset: usize,
                out: &mut [core::mem::MaybeUninit<u8>],
            ) -> Option<Result<(usize, usize), FsError>> {
                if !self.batch_mode.load(Ordering::Relaxed) {
                    return None;
                }
                self.assert_lock_discipline();
                if offset != 0 {
                    return Some(Ok((0, offset)));
                }
                for b in &mut out[..24] {
                    b.write(0xBB);
                }
                Some(Ok((24, 11)))
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }
        }

        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1. getdents64 slow path (batch_mode = false): spinlock free & pos gate held in I/O + copyout.
        let ramfs = crate::ramfs::RamFs::try_new().expect("ramfs");
        let ramfs_dyn: Arc<dyn crate::traits::FileSystem> =
            Arc::clone(&ramfs) as Arc<dyn crate::traits::FileSystem>;
        let dummy_fd = crate::traits::PreparedFileHandle::try_new()
            .expect("prepare shared offset")
            .bind_filesystem(ramfs_dyn)
            .finalize(
                ramfs.root_inode(),
                crate::types::OpenFlags::new(crate::types::OpenFlags::O_RDONLY),
                true,
            );
        let shared = dummy_fd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle")
            .offset
            .clone();
        // lint-fallible: INFALLIBLE-OK(hosted unit test fixture)
        let probe = Arc::new(ProbeDirInode {
            shared_offset: shared.clone(),
            batch_mode: AtomicBool::new(false),
            io_checks: AtomicUsize::new(0),
        });
        let inode: Arc<dyn Inode> = probe.clone();
        let copy_assert = |offset: &SharedFileOffset| {
            assert!(
                offset.try_lock().is_some(),
                "SharedFileOffset spinlock must be released during copyout"
            );
            assert!(
                offset.try_lock_pos().is_none(),
                "SharedFileOffset position gate must remain held during copyout"
            );
        };

        // EFAULT on slow getdents64 preserves offset 0.
        assert_eq!(
            readdir64_on_inode_with_copyout(
                &inode,
                &shared,
                256,
                |_| unreachable!(),
                |_| {
                    copy_assert(&shared);
                    Err(SyscallError::EFAULT)
                },
            ),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(shared.load_lockfree(), 0);

        // Successful slow getdents64 advances offset to 7.
        let expected_reclen = (kernel_core::syscall::LINUX_DIRENT64_NAME_OFFSET + 5 + 1 + 7) & !7;
        assert_eq!(
            readdir64_on_inode_with_copyout(
                &inode,
                &shared,
                256,
                |_| unreachable!(),
                |entries| {
                    copy_assert(&shared);
                    assert_eq!(entries.len(), 1);
                    Ok(expected_reclen)
                },
            ),
            Ok(expected_reclen)
        );
        assert_eq!(shared.load_lockfree(), 7);
        assert!(probe.io_checks.load(Ordering::Relaxed) >= 2);

        // 2. getdents64 batch path (batch_mode = true): EFAULT preserves cookie, Ok commits 9.
        *shared.lock() = 0;
        probe.batch_mode.store(true, Ordering::Relaxed);
        assert_eq!(
            readdir64_on_inode_with_copyout(
                &inode,
                &shared,
                256,
                |_| {
                    copy_assert(&shared);
                    Err(SyscallError::EFAULT)
                },
                |_| unreachable!(),
            ),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(shared.load_lockfree(), 0);
        assert_eq!(
            readdir64_on_inode_with_copyout(
                &inode,
                &shared,
                256,
                |bytes| {
                    copy_assert(&shared);
                    assert_eq!(bytes.len(), 24);
                    Ok(())
                },
                |_| unreachable!(),
            ),
            Ok(24)
        );
        assert_eq!(shared.load_lockfree(), 9);

        // 3. Legacy-fast Shared path: contended lock_pos returns None immediately; uncontended commits 11.
        *shared.lock() = 0;
        let mut wire = [core::mem::MaybeUninit::<u8>::uninit(); 64];
        {
            let _held = shared.lock_pos();
            assert!(
                readdir_legacy_shared_fast_with_copyout(&inode, &shared, &mut wire, |_| {
                    unreachable!("contended fast path must fall back before copyout")
                })
                .is_none()
            );
        }
        assert_eq!(
            readdir_legacy_shared_fast_with_copyout(&inode, &shared, &mut wire, |bytes| {
                copy_assert(&shared);
                assert_eq!(bytes.len(), 24);
                Ok(())
            }),
            Some(Ok(24))
        );
        assert_eq!(shared.load_lockfree(), 11);

        // 4. Legacy slow path (batch_mode = false): EFAULT preserves cookie, Ok commits 7.
        *shared.lock() = 0;
        probe.batch_mode.store(false, Ordering::Relaxed);
        assert_eq!(
            readdir_legacy_on_inode_with_copyout(&inode, &shared, 256, |_| {
                copy_assert(&shared);
                Err(SyscallError::EFAULT)
            }),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(shared.load_lockfree(), 0);
        let written = readdir_legacy_on_inode_with_copyout(&inode, &shared, 256, |bytes| {
            copy_assert(&shared);
            assert!(!bytes.is_empty());
            Ok(())
        })
        .expect("legacy slow readdir must succeed");
        assert!(written > 0);
        assert_eq!(shared.load_lockfree(), 7);
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test verifying #665 F_SETLEASE fail-closed behavior on F_UNLCK)
    fn fcntl_lease_callback_fails_closed_for_unlck_without_allocating_flock_owner_id() {
        use crate::ramfs::RamFs;
        use crate::traits::PreparedFileHandle;
        use crate::types::{FileMode, OpenFlags};

        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let fs = RamFs::try_new().expect("ramfs");
        let fs_dyn: Arc<dyn crate::traits::FileSystem> =
            Arc::clone(&fs) as Arc<dyn crate::traits::FileSystem>;
        let root = fs.root_inode();
        let inode = {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            fs.create(&root, "lease.txt", FileMode::regular(0o644), &ctx)
                .expect("create lease file")
        };
        let fd = PreparedFileHandle::try_new()
            .expect("prepare fh")
            .bind_filesystem(Arc::clone(&fs_dyn))
            .finalize(inode.clone(), OpenFlags::new(OpenFlags::O_RDWR), true);
        let fh = fd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle");
        let sig_id = kernel_core::process::SignalIdentity {
            tgid: 100,
            group_id: 100,
            mm_exec_gen: 1,
        };

        assert_eq!(fh.offset.flock_owner_id(), 0);
        assert_eq!(
            fcntl_lease_on_file(fh, crate::lease::F_GETLEASE, 0, || Ok(true), || Ok(sig_id)),
            Ok(crate::lease::F_UNLCK as usize)
        );

        // F_SETLEASE must fail closed with EINVAL for F_RDLCK, F_WRLCK, AND F_UNLCK
        // without allocating an flock_owner_id.
        for arg in [
            crate::lease::F_RDLCK,
            crate::lease::F_WRLCK,
            crate::lease::F_UNLCK,
        ] {
            assert_eq!(
                fcntl_lease_on_file(
                    fh,
                    crate::lease::F_SETLEASE,
                    arg,
                    || Ok(true),
                    || Ok(sig_id)
                ),
                Err(SyscallError::EINVAL),
                "F_SETLEASE({arg}) must fail closed with EINVAL"
            );
            assert_eq!(
                fh.offset.flock_owner_id(),
                0,
                "F_SETLEASE({arg}) must not initialize flock_owner_id"
            );
        }

        // Non-owner without CAP_LEASE fails with EACCES.
        assert_eq!(
            fcntl_lease_on_file(
                fh,
                crate::lease::F_SETLEASE,
                crate::lease::F_UNLCK,
                || Ok(false),
                || Ok(sig_id),
            ),
            Err(SyscallError::EACCES)
        );

        // O_PATH handle fails with EBADF.
        let opath_fd = PreparedFileHandle::try_new()
            .expect("prepare opath fh")
            .bind_filesystem(fs_dyn)
            .finalize(inode, OpenFlags::new(OpenFlags::O_PATH), true);
        let opath_fh = opath_fd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("O_PATH FileHandle");
        assert_eq!(
            fcntl_lease_on_file(
                opath_fh,
                crate::lease::F_SETLEASE,
                crate::lease::F_RDLCK,
                || Ok(true),
                || Ok(sig_id),
            ),
            Err(SyscallError::EBADF)
        );
    }
}

#[cfg(test)]
mod open_tests {
    use super::*;

    use crate::HEAP_TEST_LOCK as TEST_LOCK;

    #[test]
    fn prepared_open_cancellation_preserves_contents_and_success_truncates() {
        let _serial = TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let vfs = Vfs::new();
        let fs = RamFs::try_new().unwrap();
        let root = fs.root_inode();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", fs.clone())
            .unwrap();
        let victim = fs
            .create(
                &root,
                "transaction-victim",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        let contents = b"preserve these bytes until publication is ready";
        victim.write_at(0, contents).unwrap();
        let flags = OpenFlags::new(OpenFlags::O_WRONLY | OpenFlags::O_TRUNC);
        let prepared = vfs
            .open_with_resolve_using(
                "/transaction-victim",
                flags,
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap(),
            )
            .unwrap();
        assert_eq!(victim.stat().unwrap().size, contents.len() as u64);
        drop(kernel_core::syscall::PreparedVfsOpen::new(
            prepared,
            finish_syscall_open,
        ));
        let mut observed = [0u8; 64];
        assert_eq!(victim.read_at(0, &mut observed).unwrap(), contents.len());
        assert_eq!(&observed[..contents.len()], contents);
        let prepared = vfs
            .open_with_resolve_using(
                "/transaction-victim",
                flags,
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap(),
            )
            .unwrap();
        assert_eq!(victim.stat().unwrap().size, contents.len() as u64);
        finish_open(prepared.as_ref()).unwrap();
        assert_eq!(victim.stat().unwrap().size, 0);
        assert_eq!(victim.read_at(0, &mut observed).unwrap(), 0);
        victim.write_at(0, contents).unwrap();
        drop(vfs.open_trusted("/transaction-victim", flags, 0).unwrap());
        assert_eq!(victim.stat().unwrap().size, 0);
    }

    fn proc_redirect_fixture() -> Vfs {
        mm::publish_heap_budgets();
        let vfs = Vfs::new();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", RamFs::try_new().unwrap())
            .unwrap();
        vfs.create_trusted("/proc", FileMode::directory(0o555))
            .unwrap();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/proc", ProcFs::try_new().unwrap())
            .unwrap();
        vfs
    }

    #[test]
    fn proc_control_redirection_preserves_data_and_regular_file_truncation() {
        let _serial = TEST_LOCK.lock();
        let vfs = proc_redirect_fixture();
        let redirect = OpenFlags::O_WRONLY | OpenFlags::O_TRUNC;
        let open = |name: &str, flags| vfs.open_trusted(name, OpenFlags::new(flags), 0o666);
        let before = mm::reclaim::swappiness();
        for path in [
            "/proc/sys/kernel/hostname",
            "/proc/sys/vm/swappiness",
            "/proc/sys/vm/overcommit_memory",
            "/proc/sys/vm/dirty_ratio",
            "/proc/sys/net/ipv4/ip_forward",
            "/proc/pressure/cpu",
        ] {
            for flags in [redirect, redirect | OpenFlags::O_CREAT] {
                let fd = open(path, flags).unwrap_or_else(|e| panic!("{path}: {e:?}"));
                let file = fd.as_any().downcast_ref::<FileHandle>().unwrap();
                assert!(file.flags().is_writable());
                for size in [0, 1, u64::MAX] {
                    assert_eq!(
                        file.inode.truncate_unlocked(size),
                        Err(FsError::NotSupported)
                    );
                }
            }
        }
        assert_eq!(mm::reclaim::swappiness(), before);
        let create = redirect | OpenFlags::O_CREAT;
        for readonly in ["/proc/meminfo", "/proc/sys/kernel/pid_max"] {
            assert_eq!(open(readonly, create).err(), Some(FsError::PermDenied));
        }
        assert_eq!(
            open("/proc/sys/vm/swappiness", create | OpenFlags::O_EXCL).err(),
            Some(FsError::Exists)
        );
        let regular = vfs
            .create_trusted("/ordinary", FileMode::regular(0o644))
            .unwrap();
        regular.write_at(0, b"contents").unwrap();
        drop(open("/ordinary", create).unwrap());
        assert_eq!(regular.stat().unwrap().size, 0);
    }

    #[test]
    fn proc_control_redirection_still_checks_open_and_truncate_permissions() {
        let _serial = TEST_LOCK.lock();
        let vfs = proc_redirect_fixture();
        let prepare = |ctx| {
            vfs.open_with_resolve_using(
                "/proc/sys/vm/swappiness",
                OpenFlags::new(OpenFlags::O_WRONLY | OpenFlags::O_TRUNC),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                ctx,
            )
        };
        let mut user = vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap();
        user.uid = Some(1000);
        user.gid = Some(1000);
        user.fsuid = Some(1000);
        user.fsgid = Some(1000);
        user.cap_effective = 0;
        user.has_cap_sys_admin = false;
        assert_eq!(prepare(user).err(), Some(FsError::PermDenied));

        let root = || vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap();
        let denied = prepare(root()).unwrap();
        assert_eq!(
            finish_open_using(denied.as_ref(), |_, _, _| Err(lsm::LsmError::Denied)),
            Err(FsError::PermDenied)
        );
        let allowed = prepare(root()).unwrap();
        assert_eq!(
            finish_open_using(allowed.as_ref(), lsm::hook_file_truncate),
            Ok(false)
        );
    }

    #[test]
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    fn proc_self_control_redirection_waits_for_the_write() {
        use kernel_core::process::{self, Process, ProcessArc, ProcessNameSnapshot, ProcessState};

        let _serial = TEST_LOCK.lock();
        let vfs = proc_redirect_fixture();
        let [pid] = process::reserve_test_pids();
        let name = ProcessNameSnapshot::from_parts("before", "");
        let pcb = Process::try_new_pcb(pid, 1, name, 120).unwrap();
        pcb.lock().state = ProcessState::Ready;
        struct Restore(usize, Option<usize>, ProcessArc);
        impl Drop for Restore {
            fn drop(&mut self) {
                process::set_current_pid(self.1);
                process::remove_process_for_test(self.0, &self.2);
            }
        }
        process::insert_process_for_test(pid, pcb.clone());
        let _restore = Restore(pid, process::current_pid(), pcb.clone());
        process::set_current_pid(Some(pid));
        let open = |path| {
            let flags = OpenFlags::O_WRONLY | OpenFlags::O_CREAT | OpenFlags::O_TRUNC;
            vfs.open_trusted(path, OpenFlags::new(flags), 0o666)
                .unwrap_or_else(|e| panic!("{path}: {e:?}"))
        };
        for path in [
            "/proc/self/uid_map",
            "/proc/self/gid_map",
            "/proc/self/setgroups",
            "/proc/self/oom_score_adj",
        ] {
            drop(open(path));
        }
        let fd = open("/proc/self/comm");
        let file = fd.as_any().downcast_ref::<FileHandle>().unwrap();
        assert_eq!(pcb.lock().name.as_str(), "before");
        assert_eq!(file.write(b"after\n"), Ok(6));
        assert_eq!(pcb.lock().name.as_str(), "after");
    }

    #[test]
    fn truncate_does_not_mutate_character_devices() {
        let _serial = TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let vfs = Vfs::new();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", DevFs::new())
            .unwrap();
        let descriptor = vfs
            .open_trusted(
                "/null",
                OpenFlags::new(OpenFlags::O_WRONLY | OpenFlags::O_TRUNC),
                0,
            )
            .unwrap();
        let file = descriptor.as_any().downcast_ref::<FileHandle>().unwrap();
        assert_eq!(file.stat().unwrap().mode.file_type, FileType::CharDevice);
        assert_eq!(file.write(b"discard").unwrap(), 7);
    }

    #[test]
    fn preparation_failure_precedes_create_and_truncate_without_vfs_ledger_drift() {
        let _serial = TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let vfs = Vfs::new();
        let fs = RamFs::try_new().expect("RF180-37 ramfs fixture");
        let root = fs.root_inode();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", fs.clone())
            .expect("RF180-37 root mount");

        let victim = fs
            .create(
                &root,
                "victim",
                FileMode::new(FileType::Regular, 0o600),
                &crate::topology::write().setup(0, 0),
            )
            .expect("RF180-37 victim creation");
        let contents = b"must survive failed O_TRUNC";
        assert_eq!(
            victim.write_at(0, contents).expect("victim write"),
            contents.len()
        );

        let ledger_before = mm::heap_class_snapshot(mm::HeapClass::Vfs);
        assert!(matches!(
            vfs.open_with_resolve_using(
                "/must-not-exist",
                OpenFlags::new(OpenFlags::O_CREAT | OpenFlags::O_WRONLY),
                0o600,
                ResolveFlags::empty(),
                || Err(FsError::NoMem),
                vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap()
            ),
            Err(FsError::NoMem)
        ));
        assert!(matches!(
            fs.lookup(&root, "must-not-exist"),
            Err(FsError::NotFound)
        ));
        assert_eq!(mm::heap_class_snapshot(mm::HeapClass::Vfs), ledger_before);

        assert!(matches!(
            vfs.open_with_resolve_using(
                "/victim",
                OpenFlags::new(OpenFlags::O_WRONLY | OpenFlags::O_TRUNC),
                0,
                ResolveFlags::empty(),
                || Err(FsError::NoMem),
                vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap()
            ),
            Err(FsError::NoMem)
        ));
        assert_eq!(
            victim.stat().expect("victim stat").size,
            contents.len() as u64
        );
        let mut observed = [0u8; 64];
        assert_eq!(
            victim.read_at(0, &mut observed).expect("victim readback"),
            contents.len()
        );
        assert_eq!(&observed[..contents.len()], contents);
        assert_eq!(mm::heap_class_snapshot(mm::HeapClass::Vfs), ledger_before);
    }
}

/// VFS truncate callback for syscall registration
///
/// Called by sys_ftruncate to truncate a file
fn vfs_truncate_callback(fd: i32, length: u64) -> Result<(), SyscallError> {
    let context = crate::context::OperationContext::current().map_err(fs_error_to_syscall)?;
    vfs_truncate_with_context(context, fd, length)
}

fn vfs_truncate_for_process_callback(
    process: &kernel_core::process::ProcessArc,
    fd: i32,
    length: u64,
) -> Result<(), SyscallError> {
    let pid = process.lock().pid;
    let context = crate::context::OperationContext::from_process(pid, Arc::clone(process), None)
        .map_err(fs_error_to_syscall)?;
    vfs_truncate_with_context(context, fd, length)
}

fn vfs_truncate_with_context(
    context: crate::context::OperationContext,
    fd: i32,
    length: u64,
) -> Result<(), SyscallError> {
    let (file, pid, rlim_fsize) = context
        .with_process(|process| {
            let proc = process.lock();
            let handle = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            let file = handle
                .as_any()
                .downcast_ref::<FileHandle>()
                .ok_or(SyscallError::ENOSYS)?;
            if !file.flags().is_writable() {
                return Err(SyscallError::EINVAL);
            }
            if !file.landlock_allows_truncate() {
                return Err(SyscallError::EACCES);
            }
            if file.pinned_mount().is_some_and(|m| m.is_readonly()) {
                return Err(SyscallError::EROFS);
            }
            Ok((
                file.clone(),
                proc.pid,
                proc.effective_rlimit(kernel_core::process::RLIMIT_FSIZE)
                    .rlim_cur,
            ))
        })
        .ok_or(SyscallError::ESRCH)??;
    let stat = file.inode.stat().map_err(fs_error_to_syscall)?;
    if file.inode.is_write_denied() || kernel_core::swap::is_active_swap_inode(stat.dev, stat.ino) {
        return Err(SyscallError::EBUSY);
    }
    lsm::hook_file_truncate(&context.subject, stat.ino, length).map_err(|_| SyscallError::EPERM)?;
    if stat.mode.is_file() && file.enforces_rlimit_fsize() {
        kernel_core::process::check_rlimit_fsize_newsize_for_limit(
            rlim_fsize,
            stat.size,
            length,
            Some(pid),
        )?;
    }
    file.inode
        .truncate_unlocked(length)
        .map_err(fs_error_to_syscall)?;
    crate::traits::maybe_clear_setid_on_modify_with_cap(&file.inode, context.has_root_cap(4));
    operations::invalidate_exec_image_cache_ino(stat.ino);
    Ok(())
}

/// Non-blocking Tier-1 probe for `flock(73)` (never sleeps; returns `None` if contended or slow).
fn vfs_try_flock_nonblock_callback(fd: i32, operation: i32) -> Option<Result<(), SyscallError>> {
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    let cmd = operation & !crate::flock::LOCK_NB;
    if !matches!(
        cmd,
        crate::flock::LOCK_SH | crate::flock::LOCK_EX | crate::flock::LOCK_UN
    ) {
        return Some(Err(SyscallError::EINVAL));
    }
    let slot = kernel_core::process::try_current_fast_leaf_slot()?;
    let files_ptr = slot.files_table_ptr();
    if files_ptr == 0 || !slot.verify_seqlock() {
        return None;
    }
    let init_owner = cmd != crate::flock::LOCK_UN;
    let res =
        unsafe { kernel_core::process::try_flock_fd_from_files_ptr(files_ptr, fd, init_owner) }?;
    let (fs_id, ino, owner_id) = match res {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    if cmd == crate::flock::LOCK_UN && owner_id == 0 {
        return Some(Ok(()));
    }
    crate::flock::try_apply_flock_nonblock(
        crate::flock::FlockKey { fs_id, ino },
        owner_id,
        operation,
    )
}

/// BSD `flock(2)` callback (syscall 73).
fn vfs_flock_callback(fd: i32, operation: i32) -> Result<(), SyscallError> {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    let cmd = operation & !crate::flock::LOCK_NB;
    if !matches!(
        cmd,
        crate::flock::LOCK_SH | crate::flock::LOCK_EX | crate::flock::LOCK_UN
    ) {
        return Err(SyscallError::EINVAL);
    }

    // Zero-clone fast path for uncontended flock on leaf-safe VFS handles under permissive LSM.
    if let Some(slot) = kernel_core::process::try_current_fast_leaf_slot() {
        let files_ptr = slot.files_table_ptr();
        if files_ptr != 0 && slot.verify_seqlock() {
            let init_owner = cmd != crate::flock::LOCK_UN;
            if let Some(res) = unsafe {
                kernel_core::process::try_flock_fd_from_files_ptr(files_ptr, fd, init_owner)
            } {
                let (fs_id, ino, owner_id) = res?;
                if cmd == crate::flock::LOCK_UN && owner_id == 0 {
                    return Ok(());
                }
                if let Some(outcome) = crate::flock::try_apply_flock_nonblock(
                    crate::flock::FlockKey { fs_id, ino },
                    owner_id,
                    operation,
                ) {
                    return outcome;
                }
            }
        }
    }

    let pid = kernel_core::current_pid().ok_or(SyscallError::ESRCH)?;
    let maybe_file = kernel_core::process::with_process_ref(
        pid,
        |process| -> Result<Option<FileHandle>, SyscallError> {
            let proc = process.lock();
            let handle = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            Ok(handle.as_any().downcast_ref::<FileHandle>().cloned())
        },
    )
    .ok_or(SyscallError::ESRCH)??;

    let Some(file) = maybe_file else {
        // Non-VFS valid descriptor (pipe/socket/eventfd/etc.): validated fd & op.
        return Ok(());
    };
    // Linux flock(2): O_PATH file descriptors cannot be locked (EBADF).
    if file.flags().is_path() {
        return Err(SyscallError::EBADF);
    }
    // Use FileHandle::stat() (not raw inode.stat()) so LSM file_permission runs.
    let stat = file.stat()?;
    if cmd == crate::flock::LOCK_UN {
        // Fast path: never-locked open file description needs no ID allocation
        // or global lock table scan.
        let existing_id = file.offset.flock_owner_id();
        if existing_id == 0 {
            return Ok(());
        }
        let key = crate::flock::FlockKey {
            fs_id: stat.dev,
            ino: stat.ino,
        };
        return crate::flock::apply_flock(key, existing_id, operation);
    }
    let owner_id = file.offset.get_or_init_flock_owner_id()?;
    let key = crate::flock::FlockKey {
        fs_id: stat.dev,
        ino: stat.ino,
    };
    crate::flock::apply_flock(key, owner_id, operation)
}

/// POSIX (`F_GETLK`/`F_SETLK`/`F_SETLKW`) and OFD
/// (`F_OFD_GETLK`/`F_OFD_SETLK`/`F_OFD_SETLKW`) byte-range advisory lock callback.
///
/// Returns `Ok(true)` when `raw` was updated and must be copied back to userspace
/// (`F_GETLK` / `F_OFD_GETLK`), or `Ok(false)` for lock-mutation commands.
const MAX_EXPORTED_FILE_HANDLES: usize = 8192;

struct ExportedFileHandleEntry {
    seq: u64,
    handle_gen: u64,
    inode: Option<alloc::sync::Weak<dyn Inode>>,
    inode_gen: Option<u64>,
    inode_token: Option<Arc<dyn core::any::Any + Send + Sync>>,
    mount: alloc::sync::Weak<crate::path::Mount>,
    parent: Option<alloc::sync::Weak<dyn Inode>>,
    parent_ino: Option<u64>,
    parent_token: Option<Arc<dyn core::any::Any + Send + Sync>>,
}

pub(crate) struct ExportedFileHandleSnapshot {
    pub(crate) seq: u64,
    pub(crate) inode: Option<Arc<dyn Inode>>,
    pub(crate) inode_token: Option<Arc<dyn core::any::Any + Send + Sync>>,
    pub(crate) mount: Option<Arc<crate::path::Mount>>,
    pub(crate) parent: Option<Arc<dyn Inode>>,
    pub(crate) parent_ino: Option<u64>,
    pub(crate) parent_token: Option<Arc<dyn core::any::Any + Send + Sync>>,
}

static NEXT_EXPORTED_HANDLE_SEQ: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(1);
static HAS_EXPORTED_FILE_HANDLES: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Bounded table of non-owning (`Weak`) handles exported by `name_to_handle_at`
/// (#464 vfs-core-7). Storing `Weak` references plus optional non-owning
/// filesystem decode tokens ensures exported handles can never pin unlinked
/// files (blocking disk space reclamation) or unmounted filesystems (causing
/// spurious `EBUSY` on `umount`), while still reconstructing still-linked
/// inodes and parents after cache eviction or transient lookup drop. Each
/// distinct exported file instance carries a monotonic `handle_gen` encoded in
/// the wire handle so re-exporting a recycled `(fs_id, ino)` never lets stale
/// handles open the replacement file. Dropping removed entries outside the
/// spin lock prevents lock-inversion/reaper execution under the table lock.
static EXPORTED_FILE_HANDLES: spin::Mutex<mm::AdmittedMap<(u64, u64), ExportedFileHandleEntry>> =
    spin::Mutex::new(mm::AdmittedMap::new(mm::HeapClass::Vfs));

pub(crate) fn register_exported_file_handle(
    fs_id: u64,
    ino: u64,
    inode: Arc<dyn Inode>,
    inode_token: Option<crate::traits::ExportHandleToken>,
    mount: Arc<crate::path::Mount>,
    parent: Option<Arc<dyn Inode>>,
    parent_token: Option<crate::traits::ExportHandleToken>,
) -> Result<u64, SyscallError> {
    let parent_ino = parent.as_ref().map(|p| p.ino());
    let (inode_gen, inode_payload) = match inode_token {
        Some(tok) => (Some(tok.inode_gen), Some(tok.payload)),
        None => (None, None),
    };
    let parent_payload = parent_token.map(|tok| tok.payload);
    let inode_ptr = Arc::as_ptr(&inode) as *const ();
    // When a filesystem supplies a reconstructible export token (`inode_token` /
    // `parent_token`), avoid retaining a redundant `Weak<dyn Inode>` shell that
    // would pin the `ArcInner` allocation past the strong-drop admission charge.
    let inode_weak = if inode_payload.is_some() {
        None
    } else {
        Some(Arc::downgrade(&inode))
    };
    let mount_weak = Arc::downgrade(&mount);
    let parent_weak = if parent_payload.is_some() {
        None
    } else {
        parent.as_ref().map(Arc::downgrade)
    };
    // Monotonic FIFO eviction timestamp and ABA-free row tag.
    // lint-fetch-add: allow
    let seq = NEXT_EXPORTED_HANDLE_SEQ.fetch_add(1, core::sync::atomic::Ordering::Relaxed);

    let mut displaced: Option<ExportedFileHandleEntry> = None;
    let mut evicted: Option<ExportedFileHandleEntry> = None;
    let mut purged_dead: [Option<ExportedFileHandleEntry>; 16] = [const { None }; 16];
    let mut purged_count = 0usize;
    let res = {
        let mut tbl = EXPORTED_FILE_HANDLES.lock();
        let key = (fs_id, ino);
        // Proactively reclaim a small batch of dead entries on every insert so
        // accumulated dead Weak shells never exhaust a tight VFS heap budget.
        let mut dead_keys = [(0u64, 0u64); 16];
        let mut dead_len = 0usize;
        for (&k, entry) in tbl.iter() {
            if k != key
                && entry.inode.as_ref().is_none_or(|w| w.strong_count() == 0)
                && entry.inode_token.is_none()
            {
                dead_keys[dead_len] = k;
                dead_len += 1;
                if dead_len == dead_keys.len() {
                    break;
                }
            }
        }
        for &dk in &dead_keys[..dead_len] {
            if let Some(removed) = tbl.remove(&dk) {
                purged_dead[purged_count] = Some(removed);
                purged_count += 1;
            }
        }
        let handle_gen = if let Some(existing) = tbl.get(&key) {
            let same_token_file = existing.inode_token.is_some()
                && inode_payload.is_some()
                && existing.inode_gen == inode_gen;
            let same_strong_file = existing.inode_token.is_none()
                && inode_payload.is_none()
                && existing.inode.as_ref().is_some_and(|w| {
                    w.strong_count() > 0 && (w.as_ptr() as *const () == inode_ptr)
                });
            let reused_gen = if same_token_file || same_strong_file {
                existing.handle_gen
            } else {
                seq
            };
            displaced = tbl.remove(&key);
            reused_gen
        } else {
            if tbl.len() >= MAX_EXPORTED_FILE_HANDLES {
                // Prefer reclaiming dead-mount entries by oldest `seq`, then
                // the oldest live entry by insertion `seq` (FIFO).
                let mut dead_mount_key = None;
                let mut dead_mount_seq = u64::MAX;
                let mut oldest_key = None;
                let mut oldest_seq = u64::MAX;
                for (&k, entry) in tbl.iter() {
                    if entry.mount.strong_count() == 0 && entry.seq < dead_mount_seq {
                        dead_mount_seq = entry.seq;
                        dead_mount_key = Some(k);
                    }
                    if entry.seq < oldest_seq {
                        oldest_seq = entry.seq;
                        oldest_key = Some(k);
                    }
                }
                if let Some(k) = dead_mount_key.or(oldest_key) {
                    evicted = tbl.remove(&k);
                }
            }
            seq
        };
        let make_entry = || ExportedFileHandleEntry {
            seq,
            handle_gen,
            inode: inode_weak.clone(),
            inode_gen,
            inode_token: inode_payload.clone(),
            mount: mount_weak.clone(),
            parent: parent_weak.clone(),
            parent_ino,
            parent_token: parent_payload.clone(),
        };
        let insert_res = match tbl.try_insert(key, make_entry()) {
            Ok(_) => Ok(handle_gen),
            Err(_) => {
                // Under a tight VFS heap budget (e.g. 512 KiB), reclaim any
                // remaining dead or dead-mount/oldest entry and retry once.
                if evicted.is_none() {
                    let mut fallback_key = None;
                    let mut dead_mount_key = None;
                    let mut dead_mount_seq = u64::MAX;
                    let mut oldest_key = None;
                    let mut oldest_seq = u64::MAX;
                    for (&k, e) in tbl.iter() {
                        if e.inode.as_ref().is_none_or(|w| w.strong_count() == 0)
                            && e.inode_token.is_none()
                        {
                            fallback_key = Some(k);
                            break;
                        }
                        if e.mount.strong_count() == 0 && e.seq < dead_mount_seq {
                            dead_mount_seq = e.seq;
                            dead_mount_key = Some(k);
                        }
                        if e.seq < oldest_seq {
                            oldest_seq = e.seq;
                            oldest_key = Some(k);
                        }
                    }
                    if let Some(k) = fallback_key.or(dead_mount_key).or(oldest_key) {
                        evicted = tbl.remove(&k);
                    }
                }
                tbl.try_insert(key, make_entry())
                    .map(|_| handle_gen)
                    .map_err(|_| SyscallError::ENOMEM)
            }
        };
        if insert_res.is_ok() {
            HAS_EXPORTED_FILE_HANDLES.store(true, core::sync::atomic::Ordering::Release);
        }
        insert_res
    };
    // Drop caller's strong Arcs and removed entries strictly outside the table spin lock.
    drop(inode);
    drop(mount);
    drop(parent);
    drop(displaced);
    drop(evicted);
    drop(purged_dead);
    res
}

/// Immediately drop any exported handle entry for `(fs_id, ino)` once a
/// directory is removed (`is_dir == true`), the inode is dead with no
/// reconstruction token, or its remaining link count reaches zero so retained
/// `Weak<dyn Inode>` references release their `ArcInner` allocation shells
/// immediately on unlink/rename without evicting remaining hardlinks.
#[inline]
pub(crate) fn evict_exported_file_handle_on_unlink(
    fs: &Arc<dyn crate::traits::FileSystem>,
    ino: u64,
    is_dir: bool,
) {
    if !HAS_EXPORTED_FILE_HANDLES.load(core::sync::atomic::Ordering::Acquire) {
        return;
    }
    let fs_id = fs.fs_id();
    let key = (fs_id, ino);
    let (removed_now, maybe_live, maybe_token) = {
        let mut tbl = EXPORTED_FILE_HANDLES.lock();
        match tbl.get(&key) {
            Some(_) if is_dir => {
                let removed = tbl.remove(&key);
                if tbl.is_empty() {
                    HAS_EXPORTED_FILE_HANDLES.store(false, core::sync::atomic::Ordering::Release);
                }
                (removed, None, None)
            }
            Some(entry) => {
                if let Some(arc) = entry.inode.as_ref().and_then(alloc::sync::Weak::upgrade) {
                    (None, Some((entry.seq, arc)), None)
                } else if let Some(tok) = entry.inode_token.clone() {
                    (None, None, Some((entry.seq, tok)))
                } else {
                    let removed = tbl.remove(&key);
                    if tbl.is_empty() {
                        HAS_EXPORTED_FILE_HANDLES
                            .store(false, core::sync::atomic::Ordering::Release);
                    }
                    (removed, None, None)
                }
            }
            None => (None, None, None),
        }
    };
    drop(removed_now);
    if let Some((seq, live_inode)) = maybe_live {
        let unlinked = match live_inode.stat() {
            Ok(st) => st.nlink == 0,
            Err(FsError::NotFound) => true,
            Err(_) => false,
        };
        drop(live_inode);
        if unlinked {
            evict_exported_file_handle_if_seq(fs_id, ino, seq);
        }
    } else if let Some((seq, tok)) = maybe_token {
        let unlinked = match fs.decode_file_handle(ino, tok.as_ref()) {
            Ok(Some(reloaded)) => {
                let dead = match reloaded.stat() {
                    Ok(st) => st.nlink == 0,
                    Err(FsError::NotFound) => true,
                    Err(_) => false,
                };
                if !dead {
                    refresh_exported_file_handle_inode(fs_id, ino, seq, &reloaded);
                }
                drop(reloaded);
                dead
            }
            Ok(None) => true,
            Err(_) => false,
        };
        drop(tok);
        if unlinked {
            evict_exported_file_handle_if_seq(fs_id, ino, seq);
        }
    }
}

/// Immediately drop any exported handle entry for a synthetic/device inode
/// that has just been unregistered (cannot be hard-linked or reconstructed).
#[inline]
pub(crate) fn evict_exported_file_handle_unlinked(fs_id: u64, ino: u64) {
    if !HAS_EXPORTED_FILE_HANDLES.load(core::sync::atomic::Ordering::Acquire) {
        return;
    }
    let removed = {
        let mut tbl = EXPORTED_FILE_HANDLES.lock();
        let entry = tbl.remove(&(fs_id, ino));
        if tbl.is_empty() {
            HAS_EXPORTED_FILE_HANDLES.store(false, core::sync::atomic::Ordering::Release);
        }
        entry
    };
    drop(removed);
}

pub(crate) fn snapshot_exported_file_handle(
    fs_id: u64,
    ino: u64,
    handle_gen: u64,
    allow_dead_mount: bool,
) -> Option<ExportedFileHandleSnapshot> {
    let mut stale: Option<ExportedFileHandleEntry> = None;
    let snap = {
        let mut tbl = EXPORTED_FILE_HANDLES.lock();
        let key = (fs_id, ino);
        match tbl.get(&key) {
            Some(entry) => {
                if entry.handle_gen != handle_gen {
                    // Handle belongs to an older recycled instance of `(fs_id, ino)`;
                    // fail with ESTALE without disturbing the newer live row.
                    return None;
                }
                let inode = entry.inode.as_ref().and_then(alloc::sync::Weak::upgrade);
                let mount = entry.mount.upgrade();
                let parent = entry.parent.as_ref().and_then(alloc::sync::Weak::upgrade);
                if inode.is_none() && entry.inode_token.is_none() {
                    stale = tbl.remove(&key);
                    drop(tbl);
                    drop(mount);
                    drop(parent);
                    drop(stale);
                    return None;
                }
                if mount.is_none() && !allow_dead_mount {
                    // Preserve entries that still have a live inode or decode
                    // token so a subsequent call supplying a moved `mount_fd`
                    // after `MS_MOVE` can still resolve them.
                    drop(tbl);
                    drop(inode);
                    drop(parent);
                    return None;
                }
                let inode_token = if inode.is_none() {
                    entry.inode_token.clone()
                } else {
                    None
                };
                let (parent_ino, parent_token) = if parent.is_none() {
                    (entry.parent_ino, entry.parent_token.clone())
                } else {
                    (None, None)
                };
                Some(ExportedFileHandleSnapshot {
                    seq: entry.seq,
                    inode,
                    inode_token,
                    mount,
                    parent,
                    parent_ino,
                    parent_token,
                })
            }
            None => None,
        }
    };
    drop(stale);
    snap
}

pub(crate) fn refresh_exported_file_handle_inode(
    fs_id: u64,
    ino: u64,
    expected_seq: u64,
    inode: &Arc<dyn Inode>,
) {
    let new_weak = Some(Arc::downgrade(inode));
    let old_weak = {
        let mut tbl = EXPORTED_FILE_HANDLES.lock();
        if let Some(entry) = tbl.get_mut(&(fs_id, ino)) {
            if entry.seq == expected_seq && entry.inode_token.is_none() {
                core::mem::replace(&mut entry.inode, new_weak)
            } else {
                None
            }
        } else {
            None
        }
    };
    drop(old_weak);
}

pub(crate) fn refresh_exported_file_handle_parent(
    fs_id: u64,
    ino: u64,
    expected_seq: u64,
    parent: &Arc<dyn Inode>,
) {
    let new_weak = Some(Arc::downgrade(parent));
    let old_weak = {
        let mut tbl = EXPORTED_FILE_HANDLES.lock();
        if let Some(entry) = tbl.get_mut(&(fs_id, ino)) {
            if entry.seq == expected_seq && entry.parent_token.is_none() {
                core::mem::replace(&mut entry.parent, new_weak)
            } else {
                None
            }
        } else {
            None
        }
    };
    drop(old_weak);
}

pub(crate) fn evict_exported_file_handle_if_seq(fs_id: u64, ino: u64, expected_seq: u64) {
    let removed = {
        let mut tbl = EXPORTED_FILE_HANDLES.lock();
        let key = (fs_id, ino);
        let matches = tbl.get(&key).is_some_and(|cur| {
            let dead = cur.inode.as_ref().is_none_or(|w| w.strong_count() == 0)
                && cur.inode_token.is_none();
            dead || cur.seq == expected_seq
        });
        if matches {
            let entry = tbl.remove(&key);
            if tbl.is_empty() {
                HAS_EXPORTED_FILE_HANDLES.store(false, core::sync::atomic::Ordering::Release);
            }
            entry
        } else {
            None
        }
    };
    drop(removed);
}

#[cfg(test)]
pub(crate) fn lookup_exported_file_handle(
    fs_id: u64,
    ino: u64,
    handle_gen: u64,
) -> Option<(
    Arc<dyn Inode>,
    Arc<crate::path::Mount>,
    Option<Arc<dyn Inode>>,
)> {
    let snap = snapshot_exported_file_handle(fs_id, ino, handle_gen, false)?;
    let mount = snap.mount?;
    let inode = match snap.inode {
        Some(inode) => inode,
        None => {
            let tok = snap.inode_token?;
            mount.fs.decode_file_handle(ino, tok.as_ref()).ok()??
        }
    };
    let parent = match snap.parent {
        Some(parent) => Some(parent),
        None => match (snap.parent_ino, snap.parent_token) {
            (Some(pino), Some(ptok)) => mount
                .fs
                .decode_file_handle(pino, ptok.as_ref())
                .ok()
                .flatten(),
            _ => None,
        },
    };
    Some((inode, mount, parent))
}

fn vfs_fcntl_lease_callback(fd: i32, cmd: i32, arg: i32) -> Result<usize, SyscallError> {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = kernel_core::current_pid().ok_or(SyscallError::ESRCH)?;
    let maybe_file =
        kernel_core::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
            let proc = process.lock();
            let handle = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            Ok(handle.as_any().downcast_ref::<FileHandle>().cloned())
        })
        .ok_or(SyscallError::ESRCH)??;

    let Some(file) = maybe_file else {
        return Err(SyscallError::EINVAL);
    };
    fcntl_lease_on_file(
        &file,
        cmd,
        arg,
        || {
            let inode_uid = file.inode.stat().map_err(fs_error_to_syscall)?.uid;
            let caller_is_owner =
                kernel_core::process::current_host_fsuid_mapped() == Some(inode_uid);
            let caller_has_cap_lease = kernel_core::process::current_has_root_cap_or_admin(
                kernel_core::process::CAP_LEASE,
            );
            Ok(caller_is_owner || caller_has_cap_lease)
        },
        || kernel_core::process::current_signal_identity().ok_or(SyscallError::ESRCH),
    )
}

fn fcntl_lease_on_file<A, S>(
    file: &FileHandle,
    cmd: i32,
    arg: i32,
    authorize: A,
    signal_identity: S,
) -> Result<usize, SyscallError>
where
    A: FnOnce() -> Result<bool, SyscallError>,
    S: FnOnce() -> Result<kernel_core::process::SignalIdentity, SyscallError>,
{
    if file.flags().is_path() {
        return Err(SyscallError::EBADF);
    }
    let fs_id = file.inode.fs_id();
    let ino = file.inode.ino();
    match cmd {
        crate::lease::F_GETLEASE => {
            let ofd_id = file.offset.flock_owner_id();
            if ofd_id == 0 {
                Ok(crate::lease::F_UNLCK as usize)
            } else {
                Ok(crate::lease::get_lease(fs_id, ino, ofd_id) as usize)
            }
        }
        crate::lease::F_SETLEASE => {
            if !matches!(
                arg,
                crate::lease::F_RDLCK | crate::lease::F_WRLCK | crate::lease::F_UNLCK
            ) {
                return Err(SyscallError::EINVAL);
            }
            if !authorize()? {
                return Err(SyscallError::EACCES);
            }
            // Fail closed consistently for F_RDLCK, F_WRLCK, and F_UNLCK
            // without allocating an flock owner ID or short-circuiting F_UNLCK
            // to success while leases are unsupported.
            let ofd_id = file.offset.flock_owner_id();
            let sig_id = signal_identity()?;
            // `file` holds a local Arc clone + the process FD table holds 1 clone +
            // filesystem inode cache may hold 1 clone; `strong_count > 3` indicates
            // additional external open descriptions referencing the same inode.
            let other_openers = Arc::strong_count(&file.inode) > 3;
            crate::lease::set_lease(
                fs_id,
                ino,
                ofd_id,
                sig_id.tgid,
                sig_id.group_id,
                sig_id.mm_exec_gen,
                arg,
                file.flags().is_writable(),
                other_openers,
            )?;
            Ok(0)
        }
        _ => Err(SyscallError::EINVAL),
    }
}

fn vfs_fcntl_lock_callback(fd: i32, cmd: i32, raw: &mut [u8; 32]) -> Result<bool, SyscallError> {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    let (is_ofd, is_get, blocking) = match cmd {
        crate::posix_lock::F_GETLK => (false, true, false),
        crate::posix_lock::F_SETLK => (false, false, false),
        crate::posix_lock::F_SETLKW => (false, false, true),
        crate::posix_lock::F_OFD_GETLK => (true, true, false),
        crate::posix_lock::F_OFD_SETLK => (true, false, false),
        crate::posix_lock::F_OFD_SETLKW => (true, false, true),
        _ => return Err(SyscallError::EINVAL),
    };

    let mut fl = crate::posix_lock::PosixFlock::from_bytes(raw);
    let pid = kernel_core::current_pid().ok_or(SyscallError::ESRCH)?;
    let (maybe_file, tgid, caller_pid_ns) = kernel_core::process::with_process_ref(
        pid,
        |process| -> Result<
            (
                Option<FileHandle>,
                usize,
                Option<kernel_core::PidNamespaceArc>,
            ),
            SyscallError,
        > {
            let proc = process.lock();
            let handle = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            let file = handle.as_any().downcast_ref::<FileHandle>().cloned();
            let pns = kernel_core::owning_namespace(&proc.pid_ns_chain);
            Ok((file, proc.tgid, pns))
        },
    )
    .ok_or(SyscallError::ESRCH)??;

    let Some(file) = maybe_file else {
        // Non-VFS descriptors (pipes, sockets, eventfd, etc.) do not support byte-range locks.
        return Err(SyscallError::EINVAL);
    };
    if file.flags().is_path() {
        return Err(SyscallError::EBADF);
    }

    if is_ofd && fl.l_pid != 0 {
        return Err(SyscallError::EINVAL);
    }

    let desired = match fl.l_type {
        crate::posix_lock::F_RDLCK => Some(crate::posix_lock::RangeLockKind::Read),
        crate::posix_lock::F_WRLCK => Some(crate::posix_lock::RangeLockKind::Write),
        crate::posix_lock::F_UNLCK => {
            if is_get {
                return Err(SyscallError::EINVAL);
            }
            None
        }
        _ => return Err(SyscallError::EINVAL),
    };
    if !is_get {
        match desired {
            Some(crate::posix_lock::RangeLockKind::Read) if !file.flags().is_readable() => {
                return Err(SyscallError::EBADF);
            }
            Some(crate::posix_lock::RangeLockKind::Write) if !file.flags().is_writable() => {
                return Err(SyscallError::EBADF);
            }
            _ => {}
        }
    }

    // Call FileHandle::stat() so LSM file_permission runs and SEEK_END sees live size.
    let stat = file.stat()?;
    let current_offset = *file.offset.lock();
    let (start, end) = crate::posix_lock::normalize_byte_range(
        fl.l_whence,
        fl.l_start,
        fl.l_len,
        current_offset,
        stat.size,
    )?;

    let key = crate::posix_lock::LockKey {
        fs_id: file.inode.fs_id(),
        ino: file.inode.ino(),
    };

    let owner = if is_ofd {
        if desired.is_none() {
            let existing = file.offset.flock_owner_id();
            if existing == 0 {
                return Ok(false);
            }
            crate::posix_lock::LockOwner::Ofd(existing)
        } else if is_get {
            // Query without allocating an OFD owner ID if this description has never locked.
            crate::posix_lock::LockOwner::Ofd(file.offset.flock_owner_id())
        } else {
            crate::posix_lock::LockOwner::Ofd(file.offset.get_or_init_flock_owner_id()?)
        }
    } else {
        crate::posix_lock::LockOwner::Process(tgid as u64)
    };

    if is_get {
        let kind = desired.expect("validated non-unlock for F_GETLK");
        if let Some(conflict) = crate::posix_lock::query_conflict(key, owner, kind, start, end) {
            fl.l_type = conflict.kind.to_l_type();
            fl.l_whence = crate::posix_lock::SEEK_SET;
            fl.l_start = conflict.start as i64;
            fl.l_len = if conflict.end == crate::posix_lock::OFFSET_MAX {
                0
            } else {
                (conflict.end - conflict.start + 1) as i64
            };
            fl.l_pid = match conflict.owner {
                crate::posix_lock::LockOwner::Ofd(_) => -1,
                crate::posix_lock::LockOwner::Process(holder_tgid) => {
                    match caller_pid_ns.as_ref() {
                        Some(ns) => kernel_core::pid_in_namespace(ns, holder_tgid as usize)
                            .unwrap_or(0) as i32,
                        None => holder_tgid as i32,
                    }
                }
            };
        } else {
            fl.l_type = crate::posix_lock::F_UNLCK;
        }
        *raw = fl.to_bytes();
        Ok(true)
    } else {
        crate::posix_lock::apply_lock(key, owner, desired, start, end, blocking)?;
        // Guard against a concurrent `close(fd)` / `dup2` in another thread racing
        // with lock acquisition (matching Linux `fs/locks.c: fcntl_setlk`): if `fd`
        // no longer refers to the same open file description, immediately drop this
        // process's POSIX locks on the inode strictly outside the Process lock.
        if !is_ofd && desired.is_some() {
            let still_same_open_file = kernel_core::process::with_process_ref(pid, |process| {
                let proc = process.lock();
                proc.get_fd(fd).is_some_and(|h| {
                    h.as_any().downcast_ref::<FileHandle>().is_some_and(|cur| {
                        crate::traits::SharedFileOffset::ptr_eq(&cur.offset, &file.offset)
                    })
                })
            })
            .unwrap_or(false);
            if !still_same_open_file {
                crate::posix_lock::release_process_inode(tgid as u64, key.fs_id, key.ino);
            }
        }
        Ok(false)
    }
}

/// Linux `fallocate(2)` callback (syscall 285).
fn vfs_fallocate_callback(fd: i32, mode: i32, offset: u64, len: u64) -> Result<(), SyscallError> {
    const FALLOC_FL_KEEP_SIZE: i32 = 0x01;
    const FALLOC_FL_PUNCH_HOLE: i32 = 0x02;
    const FALLOC_FL_ZERO_RANGE: i32 = 0x10;
    const FALLOC_FL_SUPPORTED: i32 =
        FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE | FALLOC_FL_ZERO_RANGE;

    if (mode & !FALLOC_FL_SUPPORTED) != 0 {
        return Err(SyscallError::EOPNOTSUPP);
    }
    let keep_size = (mode & FALLOC_FL_KEEP_SIZE) != 0;
    let punch_hole = (mode & FALLOC_FL_PUNCH_HOLE) != 0;
    let zero_range = (mode & FALLOC_FL_ZERO_RANGE) != 0;
    if punch_hole && (!keep_size || zero_range) {
        return Err(SyscallError::EOPNOTSUPP);
    }
    let end = offset
        .checked_add(len)
        .filter(|&e| e <= i64::MAX as u64)
        .ok_or(SyscallError::EFBIG)?;

    // Always clone the FileHandle and release `Process`/`FilesTable` locks
    // before invoking `inode.fallocate`: RamFS/tmpfs chunking calls
    // `cond_resched()` and inspects process signal/cgroup state, which must
    // never execute under a held descriptor-table spinlock.
    let context = crate::context::OperationContext::current().map_err(fs_error_to_syscall)?;
    let (file, pid, rlim_fsize) = context
        .with_process(|process| {
            let proc = process.lock();
            let handle = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            if handle.pipe_id().is_some() {
                return Err(SyscallError::ESPIPE);
            }
            let file = handle
                .as_any()
                .downcast_ref::<FileHandle>()
                .ok_or(SyscallError::ENODEV)?;
            if file.flags().is_path() || !file.flags().is_writable() {
                return Err(SyscallError::EBADF);
            }
            if file.pinned_mount().is_some_and(|m| m.is_readonly()) {
                return Err(SyscallError::EROFS);
            }
            Ok((
                file.clone(),
                proc.pid,
                proc.effective_rlimit(kernel_core::process::RLIMIT_FSIZE)
                    .rlim_cur,
            ))
        })
        .ok_or(SyscallError::ESRCH)??;

    let stat = file.inode.stat().map_err(fs_error_to_syscall)?;
    if file.inode.is_write_denied() || kernel_core::swap::is_active_swap_inode(stat.dev, stat.ino) {
        return Err(SyscallError::EBUSY);
    }
    match stat.mode.file_type {
        FileType::Regular => {}
        FileType::Directory => return Err(SyscallError::EISDIR),
        FileType::Fifo => return Err(SyscallError::ESPIPE),
        _ => return Err(SyscallError::ENODEV),
    }

    let target_size = if keep_size {
        stat.size
    } else {
        stat.size.max(end)
    };
    lsm::hook_file_truncate(&context.subject, stat.ino, target_size)
        .map_err(|_| SyscallError::EPERM)?;
    if !keep_size && file.enforces_rlimit_fsize() {
        kernel_core::process::check_rlimit_fsize_newsize_for_limit(
            rlim_fsize,
            stat.size,
            target_size,
            Some(pid),
        )?;
    }

    // Delegate atomically to inode-level fallocate so read-only FS checks,
    // memfd seals, and grow-only semantics are enforced under inode locking.
    let res = file
        .inode
        .fallocate(mode, offset, len)
        .map_err(fs_error_to_syscall);
    finish_fallocate_post_op(
        &file.inode,
        stat.ino,
        punch_hole,
        zero_range,
        context.has_root_cap(4),
        res,
    )
}

/// Complete post-`fallocate` set-ID clearing and executable-image cache
/// invalidation. Runs even when a chunked `ZERO_RANGE` returns an error after
/// Phase 2 may have committed a zeroed prefix (including `EINTR`, `EAGAIN`,
/// `EPERM`, swap I/O errors, or late `ENOSPC` on ownership re-adoption).
pub(crate) fn finish_fallocate_post_op(
    inode: &Arc<dyn Inode>,
    ino: u64,
    punch_hole: bool,
    zero_range: bool,
    has_cap_fsetid: bool,
    res: Result<(), SyscallError>,
) -> Result<(), SyscallError> {
    let may_have_zeroed =
        zero_range && !matches!(res, Err(SyscallError::EOPNOTSUPP | SyscallError::EINVAL));
    if res.is_ok() || may_have_zeroed {
        crate::traits::maybe_clear_setid_on_modify_with_cap(inode, has_cap_fsetid);
    }
    if punch_hole || zero_range {
        operations::invalidate_exec_image_cache_ino(ino);
    }
    res
}

/// Pin the open description, including its mount lifetime, before releasing
/// the process and fd-table locks. A valid non-VFS descriptor has no file owner.
fn durability_handle(fd: i32) -> Result<Option<FileHandle>, SyscallError> {
    let pid = kernel_core::current_pid().ok_or(SyscallError::ESRCH)?;
    kernel_core::process::with_process_ref(pid, |process| {
        let proc = process.lock();
        let handle = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        Ok(handle.as_any().downcast_ref::<FileHandle>().cloned())
    })
    .ok_or(SyscallError::ESRCH)?
}

/// A failed or unsupported barrier is an I/O failure to the caller, never ENOSYS.
fn durability_error(error: FsError) -> SyscallError {
    match error {
        FsError::NotSupported => SyscallError::EIO,
        other => fs_error_to_syscall(other),
    }
}

/// fsync(2): flush inode data + metadata and enforce a durability barrier.
fn vfs_fsync_callback(fd: i32) -> Result<(), SyscallError> {
    durability_handle(fd)?
        .ok_or(SyscallError::EINVAL)?
        .fsync_mode(false)
        .map_err(durability_error)
}

/// fdatasync(2): flush inode data + retrieval-critical metadata with a barrier.
fn vfs_fdatasync_callback(fd: i32) -> Result<(), SyscallError> {
    durability_handle(fd)?
        .ok_or(SyscallError::EINVAL)?
        .fsync_mode(true)
        .map_err(durability_error)
}

/// syncfs(2) follows the open description even after a rename, detach or
/// namespace change. No mount lookup or per-inode fsync is needed.
fn vfs_syncfs_callback(fd: i32) -> Result<(), SyscallError> {
    use kernel_core::process::FileOps;

    let Some(file) = durability_handle(fd)? else {
        // Anonymous descriptors such as pipes have no persistent backing.
        return Ok(());
    };
    if let Some(result) = file.try_fsync_fast() {
        return result;
    }
    file.filesystem().sync().map_err(durability_error)
}

/// sync(2) over the caller's mount namespace. Every filesystem is
/// attempted; unlike Linux, a failure is reported rather than discarded.
fn vfs_sync_callback() -> Result<(), SyscallError> {
    let context = crate::context::OperationContext::current().map_err(fs_error_to_syscall)?;
    sync_visible_filesystems(&VFS, context.mount_namespace())
}

fn sync_visible_filesystems(vfs: &Vfs, ns: &Arc<MountNamespace>) -> Result<(), SyscallError> {
    let filesystems = vfs.visible_filesystems(ns).map_err(durability_error)?;
    let mut failed = false;
    for filesystem in filesystems.iter() {
        if let Err(error) = filesystem.sync() {
            klog!(
                Warn,
                "sync: {} fs {} failed: {:?}",
                filesystem.fs_type(),
                filesystem.fs_id(),
                error
            );
            failed = true;
        }
    }
    if failed {
        return Err(SyscallError::EIO);
    }
    Ok(())
}

/// Persistent round-robin cursor across mounted filesystems for background
/// dirty-page writeback so a heavily written primary mount cannot starve
/// secondary mounts when `target_pages` is exhausted.
static WRITEBACK_FS_CURSOR: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Bounded dirty-page writeback hook invoked by `mm::page_cache` under memory
/// pressure or periodic background thresholds. Uses non-blocking mount/inode
/// snapshots when `nonblocking == true` so reclaim can never self-deadlock.
fn vfs_writeback_dirty_callback(target_pages: usize, nonblocking: bool) -> usize {
    if !nonblocking && VFS.has_pending_fs_shutdowns() {
        VFS.drain_pending_fs_shutdowns();
    }
    if target_pages == 0 {
        return 0;
    }
    let filesystems = if nonblocking {
        VFS.try_all_mounted_filesystems()
    } else {
        VFS.all_mounted_filesystems()
    };
    let Ok(filesystems) = filesystems else {
        mm::page_cache::note_external_dirty_pages();
        return 0;
    };
    let fs_len = filesystems.len();
    if fs_len == 0 {
        return 0;
    }
    let start = WRITEBACK_FS_CURSOR.load(core::sync::atomic::Ordering::Relaxed) % fs_len;
    let mut flushed = 0usize;
    let mut visited = 0usize;
    for step in 0..fs_len {
        if flushed >= target_pages {
            // Unvisited mounted filesystems may still hold dirty pages; re-arm
            // the hint so a subsequent background writeback pass visits them.
            mm::page_cache::note_external_dirty_pages();
            break;
        }
        let idx = (start + step) % fs_len;
        visited = step + 1;
        let remaining = target_pages - flushed;
        flushed = flushed.saturating_add(filesystems[idx].writeback_dirty(remaining, nonblocking));
    }
    if visited > 0 {
        WRITEBACK_FS_CURSOR.store(
            (start + visited) % fs_len,
            core::sync::atomic::Ordering::Relaxed,
        );
    }
    flushed
}

/// Best-effort flush of every live, detached, or pending-finalization filesystem
/// across all namespaces during PID 1 / system shutdown so buffered writes
/// (e.g. ext2 writeback) reach durable media before the guest halts.
fn vfs_shutdown_sync_callback() {
    VFS.shutdown_sync_all_filesystems();
}

const SYNC_FILE_RANGE_VALID_FLAGS: u32 = 1 | 2 | 4; // WAIT_BEFORE | WRITE | WAIT_AFTER

/// Linux's sync_file_range checks: known flags, then a non-negative range that
/// does not overflow. `nbytes == 0` means "to end of file" and is valid.
fn sync_file_range_args_valid(offset: i64, nbytes: i64, flags: u32) -> bool {
    flags & !SYNC_FILE_RANGE_VALID_FLAGS == 0
        && offset >= 0
        && nbytes >= 0
        && offset.checked_add(nbytes).is_some()
}

/// sync_file_range(2). Under write-through the range is already on the
/// device, so this validates and reports health without a barrier.
fn vfs_sync_file_range_callback(
    fd: i32,
    offset: i64,
    nbytes: i64,
    flags: u32,
) -> Result<(), SyscallError> {
    // A valid pipe/socket descriptor still gets argument validation before
    // ESPIPE. Bad descriptors and O_PATH retain precedence over EINVAL.
    let file = durability_handle(fd)?;
    if file.as_ref().is_some_and(|file| file.flags().is_path()) {
        return Err(SyscallError::EBADF);
    }
    if !sync_file_range_args_valid(offset, nbytes, flags) {
        return Err(SyscallError::EINVAL);
    }
    let file = file.ok_or(SyscallError::ESPIPE)?;
    match file.sync_file_range().map_err(durability_error)? {
        true => Ok(()),
        false => Err(SyscallError::ESPIPE),
    }
}

/// Shared access/seekability gate for pread64 and pwrite64.
#[inline]
fn positioned_io_gate(access_allowed: bool, seekable: bool) -> Result<(), SyscallError> {
    if !access_allowed {
        return Err(SyscallError::EBADF);
    }
    if !seekable {
        return Err(SyscallError::ESPIPE);
    }
    Ok(())
}

/// executable state matrix for positioned I/O. In particular, a
/// readable character device such as `/dev/console` must fail with ESPIPE
/// before its consuming `read_at` implementation is reached.
pub fn run_positioned_io_gate_self_test() {
    assert_eq!(positioned_io_gate(false, false), Err(SyscallError::EBADF));
    assert_eq!(positioned_io_gate(true, false), Err(SyscallError::ESPIPE));
    assert_eq!(positioned_io_gate(true, true), Ok(()));
}

/// VFS positioned read callback for pread64 (R173-07 proper fix).
/// Reads from fd at offset without changing the fd's current offset.
fn vfs_pread_callback(fd: i32, buf: &mut [u8], offset: u64) -> Result<usize, SyscallError> {
    let pid = kernel_core::current_pid().ok_or(SyscallError::ESRCH)?;

    // Clone inode Arc under the process lock, drop before I/O (same R132-2/R41-3
    // pattern as vfs_truncate: procfs callbacks may touch PROCESS_TABLE, so
    // holding Process lock across inode.read_at() risks lock inversion).
    let file = kernel_core::process::with_process_ref(
        pid,
        |proc_arc| -> Result<FileHandle, SyscallError> {
            let proc = proc_arc.lock();
            let handle = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;

            // Downcast to FileHandle
            let file_handle = handle
                .as_any()
                .downcast_ref::<FileHandle>()
                .ok_or(SyscallError::ESPIPE)?;

            // Reject pipes/sockets/character devices before read_at can
            // dequeue input. Console FileHandles are deliberately non-seekable.
            positioned_io_gate(file_handle.flags().is_readable(), file_handle.seekable)?;

            Ok(file_handle.clone())
        },
    )
    .ok_or(SyscallError::ESRCH)??;
    // Process lock released before positioned read

    crate::traits::checked_file_offset(offset).map_err(fs_error_to_syscall)?;
    let max_len = crate::traits::clamp_seekable_read_len(true, offset, buf.len(), None);
    let read_buf = &mut buf[..max_len];
    let count = if let Some((fh, open_id)) = file.fuse_open_handle() {
        match crate::fuse::fuse_inode_read_fh(file.inode.as_ref(), fh, open_id, offset, read_buf) {
            Some(res) => res.map_err(fs_error_to_syscall)?,
            None => file
                .inode
                .read_at(offset, read_buf)
                .map_err(fs_error_to_syscall)?,
        }
    } else {
        file.inode
            .read_at(offset, read_buf)
            .map_err(fs_error_to_syscall)?
    };
    if count > read_buf.len() {
        return Err(SyscallError::EIO);
    }
    if count > 0 {
        crate::traits::advance_file_offset(offset, count).map_err(fs_error_to_syscall)?;
    }
    Ok(count)
}

/// VFS positioned write callback for pwrite64 (R173-07 proper fix).
///
/// Writes to fd at offset without changing the fd's current offset.
fn vfs_pwrite_callback(fd: i32, data: &[u8], offset: u64) -> Result<usize, SyscallError> {
    let pid = kernel_core::current_pid().ok_or(SyscallError::ESRCH)?;

    // Clone the shared description under Process, release the lock before I/O.
    let file = kernel_core::process::with_process_ref(
        pid,
        |proc_arc| -> Result<FileHandle, SyscallError> {
            let proc = proc_arc.lock();
            let handle = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;

            // Downcast to FileHandle
            let file_handle = handle
                .as_any()
                .downcast_ref::<FileHandle>()
                .ok_or(SyscallError::ESPIPE)?;

            // Keep positioned-write semantics congruent: non-seekable endpoints
            // reject before any externally visible device write.
            positioned_io_gate(file_handle.flags().is_writable(), file_handle.seekable)?;

            Ok(file_handle.clone())
        },
    )
    .ok_or(SyscallError::ESRCH)??;
    // Process lock released before positioned write

    let count = file.pwrite(offset, data).map_err(fs_error_to_syscall)?;
    if count > data.len() {
        return Err(SyscallError::EIO);
    }
    Ok(count)
}

/// VFS symlink creation callback.
///
/// Creates a symbolic link at linkpath pointing to target. Delegates to
/// `Vfs::symlink`, which performs namespace-correct filesystem selection, DAC/LSM
/// gating, and C.4 revalidation.
fn vfs_symlink_callback(linkpath: &str, target: &str) -> Result<(), SyscallError> {
    VFS.symlink(linkpath, target).map_err(fs_error_to_syscall)
}

/// VFS readlink callback.
///
/// Reads the LITERAL target of a symbolic link WITHOUT following it. Delegates to
/// `Vfs::readlink`, which uses the no-follow `lookup_symlink` primitive so a link
/// to a file — or a dangling link — reads correctly.
fn vfs_readlink_callback(path: &str) -> Result<alloc::string::String, SyscallError> {
    VFS.readlink(path).map_err(fs_error_to_syscall)
}

#[cfg(test)]
mod manager_tests {
    use super::*;
    use kernel_core::ROOT_MNT_NAMESPACE;

    #[test]
    fn issue_910_lseek_callback_preserves_overflow_and_position() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let vfs = Vfs::new();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", RamFs::try_new().unwrap())
            .unwrap();
        vfs.create_trusted("/file", FileMode::regular(0o600))
            .unwrap()
            .write_at(0, b"x")
            .unwrap();
        let fd = vfs
            .open_trusted("/file", OpenFlags::new(OpenFlags::O_RDONLY), 0)
            .unwrap();
        let seek = |offset, whence| vfs_lseek_callback(fd.as_any(), offset, whence);
        assert_eq!(seek(0, 2), Ok(1));
        assert_eq!(seek(i64::MAX, 2), Err(SyscallError::EOVERFLOW));
        assert_eq!(seek(i64::MAX, 1), Err(SyscallError::EOVERFLOW));
        assert_eq!(seek(-2, 2), Err(SyscallError::EINVAL));
        assert_eq!(seek(0, 1), Ok(1));
    }

    #[test]
    fn sync_file_range_arguments_match_the_linux_checks() {
        for (offset, nbytes, flags) in [(0, 0, 0), (0, 4096, 7), (4096, 0, 1), (i64::MAX - 1, 1, 2)]
        {
            assert!(sync_file_range_args_valid(offset, nbytes, flags));
        }
        for (offset, nbytes, flags) in [
            (-1, 0, 0),
            (0, -1, 0),
            (i64::MAX, 1, 0),
            (0, 0, 8),
            (0, 0, u32::MAX),
        ] {
            assert!(!sync_file_range_args_valid(offset, nbytes, flags));
        }
    }

    #[test]
    fn a_failed_or_missing_barrier_is_eio_rather_than_enosys() {
        assert_eq!(durability_error(FsError::NotSupported), SyscallError::EIO);
        assert_eq!(durability_error(FsError::Io), SyscallError::EIO);
        assert_eq!(durability_error(FsError::BadFd), SyscallError::EBADF);
        assert_eq!(durability_error(FsError::Invalid), SyscallError::EINVAL);
    }

    #[test]
    fn the_sync_snapshot_lists_each_visible_filesystem_once() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let vfs = Vfs::new();
        let root = RamFs::try_new().expect("root fixture");
        let other = RamFs::try_new().expect("second fixture");
        {
            let topology = crate::topology::write();
            let setup = topology.setup(0, 0);
            for name in ["a", "b"] {
                root.create(
                    &root.root_inode(),
                    name,
                    FileMode::new(FileType::Directory, 0o755),
                    &setup,
                )
                .expect("mount directory");
            }
        }
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root.clone())
            .expect("root mount");
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/a", other.clone())
            .expect("first mount");
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/b", other.clone())
            .expect("duplicate mount");

        let visible = vfs
            .visible_filesystems(&ROOT_MNT_NAMESPACE)
            .expect("snapshot");
        assert_eq!(visible.len(), 2);
        assert!(visible.iter().any(|fs| fs.fs_id() == root.fs_id()));
        assert!(visible.iter().any(|fs| fs.fs_id() == other.fs_id()));
        for filesystem in visible.iter() {
            assert_eq!(filesystem.sync(), Ok(()));
        }
    }

    #[test]
    fn mount_and_umount2_syscall_flag_validation_and_cgroupfs_try_new() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let vfs = Vfs::new();

        // Invalid mount flags rejected before any context/mount mutation.
        assert_eq!(
            vfs.mount_syscall(None, "/mnt", Some("tmpfs"), 1u64 << 40, None, true),
            Err(SyscallError::EINVAL)
        );
        // Conflicting propagation flags (MS_PRIVATE | MS_SHARED).
        assert_eq!(
            vfs.mount_syscall(None, "/mnt", None, (1u64 << 18) | (1u64 << 20), None, true),
            Err(SyscallError::EINVAL)
        );
        // MS_MOVE combined with MS_BIND is invalid.
        assert_eq!(
            vfs.mount_syscall(Some("/a"), "/b", None, 4096 | 8192, None, true),
            Err(SyscallError::EINVAL)
        );
        // Empty target rejected with ENOENT.
        assert_eq!(
            vfs.mount_syscall(None, "", Some("tmpfs"), 0, None, true),
            Err(SyscallError::ENOENT)
        );

        // umount2 flag validation.
        assert_eq!(
            vfs.umount2_syscall("/mnt", 0x100, true),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            vfs.umount2_syscall("/mnt", 4 | 1, true), // MNT_EXPIRE | MNT_FORCE
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            vfs.umount2_syscall("/mnt", 4 | 2, true), // MNT_EXPIRE | MNT_DETACH
            Err(SyscallError::EINVAL)
        );
        assert_eq!(vfs.umount2_syscall("", 0, true), Err(SyscallError::ENOENT));

        // Fallible CgroupFs constructor succeeds with valid root directory inode.
        let cg = crate::cgroupfs::CgroupFs::try_new().expect("CgroupFs::try_new");
        assert!(cg.root_inode().is_dir());
    }

    #[test]
    fn vfs_dac_requires_explicit_caps_not_bare_uid_zero() {
        let mut file_stat = Stat::default();
        file_stat.mode = FileMode::regular(0o600);
        file_stat.uid = 1000;
        file_stat.gid = 1000;

        let mut dir_stat = Stat::default();
        dir_stat.mode = FileMode::directory(0o700);
        dir_stat.uid = 1000;
        dir_stat.gid = 1000;

        // N-5: UID 0 without CAP_DAC_OVERRIDE / CAP_DAC_READ_SEARCH must be denied.
        assert!(!permission_bits_allow_with_caps(
            Some(0),
            Some(0),
            &[],
            &file_stat,
            true,
            false,
            false,
            false,
            false,
        ));
        assert!(!permission_bits_allow_with_caps(
            Some(0),
            Some(0),
            &[],
            &dir_stat,
            false,
            false,
            true,
            false,
            false,
        ));

        // Explicit CAP_DAC_OVERRIDE allows file read/write; CAP_DAC_READ_SEARCH allows dir search.
        assert!(permission_bits_allow_with_caps(
            Some(0),
            Some(0),
            &[],
            &file_stat,
            true,
            true,
            false,
            true,
            false,
        ));
        assert!(permission_bits_allow_with_caps(
            Some(0),
            Some(0),
            &[],
            &dir_stat,
            false,
            false,
            true,
            false,
            true,
        ));
        // Non-root with CAP_DAC_OVERRIDE is also permitted.
        assert!(permission_bits_allow_with_caps(
            Some(2000),
            Some(2000),
            &[],
            &file_stat,
            true,
            true,
            false,
            true,
            false,
        ));
    }

    #[test]
    fn vfs_operation_context_uses_fsuid_and_caps_for_dac() {
        let mut file_stat = Stat::default();
        file_stat.mode = FileMode::regular(0o600);
        file_stat.uid = 1000;
        file_stat.gid = 1000;

        // Root with dropped capabilities (cap_effective = 0) must be denied on uid-1000 0o600 file.
        let mut root_no_caps = crate::context::OperationContext::trusted(
            kernel_core::mount_namespace::ROOT_MNT_NAMESPACE.clone(),
            kernel_core::fs_context::FsContextState::empty(),
        );
        root_no_caps.cap_effective = 0;
        root_no_caps.has_cap_sys_admin = false;
        assert!(!root_no_caps.permits(&file_stat, true, false, false));

        // Setting fsuid to 1000 matches owner even when euid/uid is 0 and caps are 0 (N-5).
        root_no_caps.fsuid = Some(1000);
        root_no_caps.fsgid = Some(1000);
        assert!(root_no_caps.permits(&file_stat, true, true, false));

        // Restoring fsuid=0 with CAP_DAC_OVERRIDE permits access again.
        root_no_caps.fsuid = Some(0);
        root_no_caps.cap_effective = 1u64 << 1; // CAP_DAC_OVERRIDE
        assert!(root_no_caps.permits(&file_stat, true, true, false));
    }

    #[test]
    fn audit_444_vfs_rlimit_fsize_truncate_fallocate_and_direct_writes() {
        use crate::traits::PreparedFileHandle;
        use kernel_core::process::{Process, ProcessNameSnapshot, RLIMIT_FSIZE, RLIM_INFINITY};
        use kernel_core::signal::Signal;

        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let [pid] = kernel_core::process::reserve_test_pids::<1>();
        let proc_arc = Process::try_new_pcb(
            pid,
            0,
            ProcessNameSnapshot::from_parts("vfs-fsize", ""),
            120,
        )
        .unwrap();
        let prev_pid = kernel_core::process::current_pid();
        kernel_core::process::insert_process_for_test(pid, Arc::clone(&proc_arc));
        struct Restore {
            prev: Option<kernel_core::process::ProcessId>,
            pid: kernel_core::process::ProcessId,
            proc_arc: kernel_core::process::ProcessArc,
        }
        impl Drop for Restore {
            fn drop(&mut self) {
                kernel_core::process::set_current_pid(self.prev);
                kernel_core::process::remove_process_for_test(self.pid, &self.proc_arc);
            }
        }
        kernel_core::process::set_current_pid(Some(pid));
        let _restore = Restore {
            prev: prev_pid,
            pid,
            proc_arc: Arc::clone(&proc_arc),
        };

        let vfs = Vfs::new();
        let ramfs = crate::ramfs::RamFs::try_new().unwrap();
        let root = ramfs.root_inode();
        vfs.mount_in_namespace(
            &kernel_core::mount_namespace::ROOT_MNT_NAMESPACE,
            "/",
            ramfs.clone(),
        )
        .unwrap();
        let trusted_fs = vfs
            .trusted_context(&kernel_core::mount_namespace::ROOT_MNT_NAMESPACE)
            .unwrap()
            .fs;
        let _ = proc_arc.lock().fs.replace(trusted_fs);
        let inode: Arc<dyn crate::traits::Inode> = ramfs
            .create(
                &root,
                "f",
                FileMode::regular(0o644),
                &crate::topology::write().setup(65534, 65534),
            )
            .unwrap();
        let fd_obj = PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(ramfs as Arc<dyn crate::traits::FileSystem>)
            .finalize(Arc::clone(&inode), OpenFlags::new(OpenFlags::O_RDWR), true);
        let direct = fd_obj.direct_rw_arm().unwrap();
        assert!(direct.is_regular_file());
        let fd = proc_arc.lock().allocate_fd(fd_obj).unwrap();

        proc_arc.lock().blocked |= Signal::SIGXFSZ.bit();
        let clear_sig = || {
            proc_arc.lock().pending_signals.clear(Signal::SIGXFSZ);
        };
        let has_sig = || proc_arc.lock().pending_signals.is_pending(Signal::SIGXFSZ);

        // Set RLIMIT_FSIZE = 4096.
        let set_fsize = |limit: u64| {
            let proc = proc_arc.lock();
            let mut rlim = proc.effective_rlimit(RLIMIT_FSIZE);
            rlim.rlim_cur = limit;
            proc.set_rlimit(RLIMIT_FSIZE, rlim);
        };
        set_fsize(4096);

        // 1. Direct write straddling limit returns 4096; next write raises SIGXFSZ + EFBIG.
        clear_sig();
        let buf_8k = [0x5Au8; 8192];
        assert_eq!(direct.write_flags(&buf_8k, 0), Ok(4096));
        assert_eq!(inode.stat().unwrap().size, 4096);
        assert!(!has_sig());
        assert_eq!(
            direct.write_flags(&buf_8k[..16], 0),
            Err(SyscallError::EFBIG)
        );
        assert!(has_sig());

        // 2. O_APPEND / RWF_APPEND write at EOF == 4096 raises SIGXFSZ + EFBIG.
        clear_sig();
        assert_eq!(
            direct.pwrite_flags(0, &buf_8k[..16], 0x10 /* RWF_APPEND */),
            Err(SyscallError::EFBIG)
        );
        assert!(has_sig());

        // 3. ftruncate growing past 4096 fails with EFBIG + SIGXFSZ; shrinking succeeds.
        clear_sig();
        assert_eq!(vfs_truncate_callback(fd, 8192), Err(SyscallError::EFBIG));
        assert!(has_sig());
        assert_eq!(inode.stat().unwrap().size, 4096);

        clear_sig();
        assert_eq!(vfs_truncate_callback(fd, 2048), Ok(()));
        assert!(!has_sig());
        assert_eq!(inode.stat().unwrap().size, 2048);

        // 4. fallocate mode 0 growing past 4096 fails with EFBIG + SIGXFSZ;
        //    FALLOC_FL_KEEP_SIZE (0x01) does not grow i_size and succeeds.
        clear_sig();
        assert_eq!(
            vfs_fallocate_callback(fd, 0, 0, 8192),
            Err(SyscallError::EFBIG)
        );
        assert!(has_sig());
        assert_eq!(inode.stat().unwrap().size, 2048);

        clear_sig();
        assert_eq!(vfs_fallocate_callback(fd, 0x01, 0, 8192), Ok(()));
        assert!(!has_sig());
        assert_eq!(inode.stat().unwrap().size, 2048);

        // 5. Lowering limit below current size still allows shrinking via ftruncate,
        //    while path-based `truncate("/f", ...)` growing past limit returns FileTooBig + SIGXFSZ.
        set_fsize(1024);
        clear_sig();
        assert_eq!(vfs_truncate_callback(fd, 1500), Ok(()));
        assert!(!has_sig());
        assert_eq!(inode.stat().unwrap().size, 1500);

        clear_sig();
        assert_eq!(vfs.truncate_path("/f", 4096), Err(FsError::FileTooBig));
        assert!(has_sig());
        assert_eq!(inode.stat().unwrap().size, 1500);

        clear_sig();
        assert_eq!(vfs.truncate_path("/f", 512), Ok(()));
        assert!(!has_sig());
        assert_eq!(inode.stat().unwrap().size, 512);

        set_fsize(RLIM_INFINITY);
        let _ = proc_arc.lock().remove_fd(fd);
    }

    #[test]
    fn audit_444_vfs_rlimit_fsize_rwf_append_and_noappend() {
        use crate::traits::PreparedFileHandle;
        use kernel_core::process::{Process, ProcessNameSnapshot, RLIMIT_FSIZE, RLIM_INFINITY};
        use kernel_core::signal::Signal;

        const RWF_APPEND: u32 = 0x0000_0010;
        const RWF_NOAPPEND: u32 = 0x0000_0020;

        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let [pid] = kernel_core::process::reserve_test_pids::<1>();
        let proc_arc =
            Process::try_new_pcb(pid, 0, ProcessNameSnapshot::from_parts("vfs-rwf", ""), 120)
                .unwrap();
        let prev_pid = kernel_core::process::current_pid();
        kernel_core::process::insert_process_for_test(pid, Arc::clone(&proc_arc));
        struct Restore {
            prev: Option<kernel_core::process::ProcessId>,
            pid: kernel_core::process::ProcessId,
            proc_arc: kernel_core::process::ProcessArc,
        }
        impl Drop for Restore {
            fn drop(&mut self) {
                kernel_core::process::set_current_pid(self.prev);
                kernel_core::process::remove_process_for_test(self.pid, &self.proc_arc);
            }
        }
        kernel_core::process::set_current_pid(Some(pid));
        let _restore = Restore {
            prev: prev_pid,
            pid,
            proc_arc: Arc::clone(&proc_arc),
        };

        let ramfs = crate::ramfs::RamFs::try_new().unwrap();
        let root = ramfs.root_inode();
        let inode: Arc<dyn crate::traits::Inode> = ramfs
            .create(
                &root,
                "rwf",
                FileMode::regular(0o644),
                &crate::topology::write().setup(65534, 65534),
            )
            .unwrap();
        let fs_arc: Arc<dyn crate::traits::FileSystem> = ramfs;

        let normal_fd_obj = PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(Arc::clone(&fs_arc))
            .finalize(Arc::clone(&inode), OpenFlags::new(OpenFlags::O_RDWR), true);
        let normal_handle = normal_fd_obj
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .unwrap();
        let normal_direct = normal_fd_obj.direct_rw_arm().unwrap();

        let append_fd_obj = PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(fs_arc)
            .finalize(
                Arc::clone(&inode),
                OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_APPEND),
                true,
            );
        let append_handle = append_fd_obj
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .unwrap();
        let append_direct = append_fd_obj.direct_rw_arm().unwrap();

        proc_arc.lock().blocked |= Signal::SIGXFSZ.bit();
        let set_fsize = |limit: u64| {
            let proc = proc_arc.lock();
            let mut rlim = proc.effective_rlimit(RLIMIT_FSIZE);
            rlim.rlim_cur = limit;
            proc.set_rlimit(RLIMIT_FSIZE, rlim);
        };
        set_fsize(4096);
        let clear_sig = || {
            proc_arc.lock().pending_signals.clear(Signal::SIGXFSZ);
        };
        let has_sig = || proc_arc.lock().pending_signals.is_pending(Signal::SIGXFSZ);

        // Seed file to 4080 bytes of 0x11 via normal handle, then seek back to 0.
        let seed = [0x11u8; 4080];
        assert_eq!(normal_direct.write_flags(&seed, 0), Ok(4080));
        assert_eq!(normal_handle.seek(0, crate::types::SeekWhence::Set), Ok(0));
        assert_eq!(inode.stat().unwrap().size, 4080);

        // 1) FileDirectRw::write_flags(&buf, RWF_APPEND) on a non-O_APPEND fd at f_pos == 0
        //    appends at EOF (4080) and clamps to RLIMIT_FSIZE (4096), leaving offset 0 intact.
        clear_sig();
        assert_eq!(normal_direct.write_flags(&[0xAAu8; 32], RWF_APPEND), Ok(16));
        assert!(!has_sig());
        assert_eq!(inode.stat().unwrap().size, 4096);
        assert_eq!(
            normal_handle.seek(0, crate::types::SeekWhence::Cur),
            Ok(4096)
        );

        let mut check_head = [0u8; 16];
        assert_eq!(inode.read_at(0, &mut check_head), Ok(16));
        assert_eq!(check_head, [0x11u8; 16]);
        let mut check_tail = [0u8; 16];
        assert_eq!(inode.read_at(4080, &mut check_tail), Ok(16));
        assert_eq!(check_tail, [0xAAu8; 16]);

        // Reset f_pos to 0; write_flags(..., RWF_APPEND) at EOF == 4096 still hits EFBIG + SIGXFSZ.
        assert_eq!(normal_handle.seek(0, crate::types::SeekWhence::Set), Ok(0));
        clear_sig();
        assert_eq!(
            normal_direct.write_flags(&[0xCCu8; 16], RWF_APPEND),
            Err(SyscallError::EFBIG)
        );
        assert!(has_sig());

        // 2) O_APPEND fd at f_pos == 0: plain write_flags hits EOF == 4096 -> EFBIG + SIGXFSZ,
        //    while RWF_NOAPPEND overrides O_APPEND (and RWF_APPEND) to write at f_pos == 0.
        clear_sig();
        assert_eq!(
            append_direct.write_flags(&[0xBBu8; 16], 0),
            Err(SyscallError::EFBIG)
        );
        assert!(has_sig());

        clear_sig();
        assert_eq!(
            append_direct.write_flags(&[0xBBu8; 16], RWF_NOAPPEND),
            Ok(16)
        );
        assert!(!has_sig());
        assert_eq!(inode.stat().unwrap().size, 4096);
        assert_eq!(append_handle.seek(0, crate::types::SeekWhence::Cur), Ok(16));
        assert_eq!(inode.read_at(0, &mut check_head), Ok(16));
        assert_eq!(check_head, [0xBBu8; 16]);

        // RWF_NOAPPEND also overrides RWF_APPEND on an O_APPEND fd, writing at f_pos == 16.
        clear_sig();
        assert_eq!(
            append_direct.write_flags(&[0xDDu8; 16], RWF_APPEND | RWF_NOAPPEND),
            Ok(16)
        );
        assert!(!has_sig());
        assert_eq!(append_handle.seek(0, crate::types::SeekWhence::Cur), Ok(32));
        let mut check_next = [0u8; 16];
        assert_eq!(inode.read_at(16, &mut check_next), Ok(16));
        assert_eq!(check_next, [0xDDu8; 16]);

        // With f_pos at RLIMIT_FSIZE (4096), RWF_NOAPPEND enforces RLIMIT_FSIZE at write_pos.
        assert_eq!(
            append_handle.seek(4096, crate::types::SeekWhence::Set),
            Ok(4096)
        );
        clear_sig();
        assert_eq!(
            append_direct.write_flags(&[0xEEu8; 16], RWF_NOAPPEND),
            Err(SyscallError::EFBIG)
        );
        assert!(has_sig());

        set_fsize(RLIM_INFINITY);
    }
}
