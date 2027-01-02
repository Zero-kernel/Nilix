//! VFS trait definitions
//!
//! Core traits for filesystem and inode operations.

use crate::topology::MutationContext;
use crate::types::{DirEntry, FileMode, FileType, FsError, FsStat, OpenFlags, SetAttr, Stat};
use alloc::alloc::{dealloc, Layout};
use alloc::boxed::Box;
use alloc::sync::Arc;
use core::any::Any;
use core::mem::{ManuallyDrop, MaybeUninit};
use core::ops::Deref;
use core::ptr::NonNull;
use core::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use kernel_core::process::{mutable_file_status_bits, FILE_STATUS_MUTABLE};
use kernel_core::{FileDescriptor, FileOps, PreparedFileDescriptor, SyscallError, VfsStat};
use mm::{allocation_charge_bytes, try_reserve_heap, HeapCharge, HeapClass};

const DIR_CYCLE_RECENT_WINDOW: usize = 16;

/// O(1)-space `Copy` Brent + recent-window cycle detector snapshot committed
/// atomically alongside a directory descriptor's file offset after copyout
/// succeeds.
///
/// Because `getdents`/`getdents64` advance a working stack copy and commit it
/// only alongside `*shared_offset`, failed copyouts (`EFAULT`), small-buffer
/// probes, and EOF responses never corrupt or reset cross-call cycle detection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DirReadCycleState {
    expected_next_offset: Option<usize>,
    tortoise: Option<usize>,
    power: usize,
    steps: usize,
    recent: [usize; DIR_CYCLE_RECENT_WINDOW],
    recent_len: u8,
    recent_head: u8,
}

impl Default for DirReadCycleState {
    fn default() -> Self {
        Self::new()
    }
}

impl DirReadCycleState {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            expected_next_offset: None,
            tortoise: None,
            power: 1,
            steps: 0,
            recent: [0; DIR_CYCLE_RECENT_WINDOW],
            recent_len: 0,
            recent_head: 0,
        }
    }

    /// Advance a working copy for one `start_offset -> next_offset` transition
    /// on an open directory description. Returns `false` if `next_offset` makes
    /// no progress or closes a cycle.
    #[inline]
    pub(crate) fn step(&mut self, start_offset: usize, next_offset: usize) -> bool {
        if next_offset == 0 || next_offset == start_offset {
            return false;
        }
        if start_offset == 0 || self.expected_next_offset != Some(start_offset) {
            self.tortoise = None;
            self.power = 1;
            self.steps = 0;
            self.recent_len = 0;
            self.recent_head = 0;
        }
        if self.tortoise == Some(start_offset)
            || self.tortoise == Some(next_offset)
            || self.recent[..self.recent_len as usize].contains(&next_offset)
        {
            return false;
        }
        if self.tortoise.is_none() || self.steps >= self.power {
            self.tortoise = Some(start_offset);
            self.power = self.power.saturating_mul(2).max(1);
            self.steps = 0;
        }
        self.recent[self.recent_head as usize] = start_offset;
        self.recent_head = ((self.recent_head as usize + 1) % DIR_CYCLE_RECENT_WINDOW) as u8;
        if (self.recent_len as usize) < DIR_CYCLE_RECENT_WINDOW {
            self.recent_len += 1;
        }
        self.steps = self.steps.saturating_add(1);
        self.expected_next_offset = Some(next_offset);
        true
    }
}

/// Capture the current caller's `(host_fsuid, host_fsgid, pid)` tuple for
/// credential-aware directory cache lookup, FUSE/VirtIO-FS RPC headers, and
/// cycle tracking. Never maps unmapped user-namespace IDs to root or nobody;
/// uses Linux `FUSE_INVALID_UID` / `FUSE_INVALID_GID` (`u32::MAX`).
#[inline]
pub(crate) fn current_dir_caller_ids() -> (u32, u32, u32) {
    let Some(pid) = kernel_core::process::current_pid() else {
        return (0, 0, 0);
    };
    if let Some((uid, gid)) = crate::context::active_operation_creds(pid) {
        return (uid.unwrap_or(u32::MAX), gid.unwrap_or(u32::MAX), pid as u32);
    }
    let (uid, gid) = kernel_core::process::current_host_fsuid_fsgid_mapped()
        .map(|(u, g)| (u.unwrap_or(u32::MAX), g.unwrap_or(u32::MAX)))
        .unwrap_or((u32::MAX, u32::MAX));
    (uid, gid, pid as u32)
}

/// O(1)-space Brent cycle detector for opaque (possibly non-monotonic)
/// `Inode::readdir()` directory cookies.
pub(crate) struct OpaqueCookieCycleDetector {
    tortoise: Option<usize>,
    power: usize,
    steps: usize,
}

impl OpaqueCookieCycleDetector {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            tortoise: None,
            power: 1,
            steps: 0,
        }
    }

    /// Validate a `(current_offset, next_offset)` step and advance Brent state.
    /// Returns `false` if `next_offset` makes no progress (`0` or `== current_offset`)
    /// or closes a cycle with a previously visited cookie.
    #[inline]
    pub(crate) fn step(&mut self, current_offset: usize, next_offset: usize) -> bool {
        if next_offset == 0 || next_offset == current_offset {
            return false;
        }
        if self.tortoise == Some(next_offset) {
            return false;
        }
        if self.tortoise.is_none() || self.steps >= self.power {
            self.tortoise = Some(current_offset);
            self.power = self.power.saturating_mul(2).max(1);
            self.steps = 0;
        }
        self.steps = self.steps.saturating_add(1);
        true
    }
}

pub struct DirectoryParent {
    pub inode: Arc<dyn Inode>,
    pub name: alloc::string::String,
    pub attached: bool,
}

/// Non-owning filesystem reconstruction token paired with an inode generation
/// tag so `EXPORTED_FILE_HANDLES` can reload evicted inodes while rejecting
/// recycled inode numbers.
#[derive(Clone)]
pub struct ExportHandleToken {
    pub inode_gen: u64,
    pub payload: Arc<dyn Any + Send + Sync>,
}

/// Caching policy for VFS `dcache` and `icache`.
///
/// Backends opting into `WeakInode` or `StrongInode` MUST guarantee that
/// `(fs_id(), inode.ino())` uniquely identifies each distinct inode object
/// within the filesystem (e.g. `RamFs`/`TmpFs` monotonic allocator and
/// `Ext2Fs`/`Ext4` inode table index). Backends whose `ino()` is not globally
/// unique per filesystem object (such as multi-device CPIO `Initramfs` or
/// `SquashFs` images) MUST remain `Disabled`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VfsCacheMode {
    /// Bypass VFS `dcache` and `icache` (dynamic, virtual, case-insensitive,
    /// stacked, userspace-blocking, or non-unique-`ino()` filesystems).
    Disabled,
    /// Cache dentries and `Weak<dyn Inode>` handles (in-memory filesystems
    /// whose live directory tree already owns strong `Arc<dyn Inode>` edges,
    /// preventing any strong-ref pinning or `RamFs` byte accounting drift).
    WeakInode,
    /// Cache dentries and strong `Arc<dyn Inode>` handles (disk-backed
    /// filesystems such as `Ext2Fs`/`Ext4` so on-disk inodes stay resident
    /// in RAM across close/reopen, cleaned up on unlink/umount/`Drop`).
    StrongInode,
}

/// Filesystem trait
///
/// Each mounted filesystem implements this trait. The VFS uses these methods
/// for path resolution and metadata operations.
pub trait FileSystem: Send + Sync {
    /// Globally unique, never-reused filesystem instance ID, shared with its inodes.
    /// Implementations must allocate it through the common VFS identity allocator.
    fn fs_id(&self) -> u64;

    /// Get filesystem type name (e.g., "devfs", "ramfs")
    fn fs_type(&self) -> &'static str;

    /// VFS `dcache`/`icache` policy for this filesystem.
    fn vfs_cache_mode(&self) -> VfsCacheMode {
        VfsCacheMode::Disabled
    }

    /// Whether directory component lookups (`dcache`) and inode lookups (`icache`)
    /// may be served from the VFS caches for this filesystem.
    #[inline]
    fn supports_vfs_cache(&self) -> bool {
        self.vfs_cache_mode() != VfsCacheMode::Disabled
    }

    /// Whether this filesystem is currently healthy for VFS cache hits.
    /// Disk-backed filesystems with an I/O fault latch (e.g. `Ext2Fs`) return
    /// `false` once faulted so lookups fall through to report `FsError::Io`.
    fn is_cache_healthy(&self) -> bool {
        true
    }

    /// Whether a single directory entry can be addressed under multiple name
    /// spellings (such as case-insensitive or 8.3 short-name aliases on FAT32)
    /// without supporting multiple hard links to the same inode.
    fn uses_single_link_entry_aliases(&self) -> bool {
        false
    }

    /// Whether this filesystem stores extended attributes in the volatile
    /// in-memory VFS xattr store (`RamFs` / `TmpFs`). Persistent filesystems
    /// without on-disk xattr persistence return `false` (`EOPNOTSUPP`).
    fn supports_in_memory_xattr(&self) -> bool {
        false
    }

    /// Whether this filesystem can serve as an OverlayFS `upperdir`/`workdir`
    /// (requires native `0:0` character-device whiteouts, atomic rename, and
    /// extended attribute storage).
    fn supports_overlay_upper(&self) -> bool {
        false
    }

    /// Whether this filesystem supports idmapped mounts (`MOUNT_ATTR_IDMAP`,
    /// mirroring Linux `FS_ALLOW_IDMAP`). Pseudo-filesystems (`procfs`, `sysfs`,
    /// `cgroupfs`, `devfs`, `devpts`, `bpffs`, `tracefs`) leave this `false`.
    fn supports_idmap(&self) -> bool {
        false
    }

    /// Whether regular files on this filesystem are subject to POSIX
    /// `RLIMIT_FSIZE` enforcement (`EFBIG` + `SIGXFSZ`).
    ///
    /// Kernel control pseudo-filesystems (`procfs`, `sysfs`, `cgroupfs`,
    /// `tracefs`) override this to `false` so writes to `/proc/<pid>/mem`,
    /// `/proc/self/oom_score_adj`, `/proc/self/uid_map`, and `cgroup.procs`
    /// remain unaffected by a low or zero `RLIMIT_FSIZE`.
    fn enforces_rlimit_fsize(&self) -> bool {
        true
    }

    /// Whether this filesystem is inherently read-only regardless of mount flags
    /// (for example, a lower-only OverlayFS mount with no `upperdir`).
    /// `MS_REMOUNT` refuses to clear `MS_RDONLY` on inherently read-only filesystems.
    fn is_inherently_readonly(&self) -> bool {
        false
    }

    /// Returns true if filesystem/inode operations may block waiting on a
    /// userspace daemon (e.g. FUSE). VFS MUST NOT hold `TOPOLOGY`,
    /// `MountTable::view`, or `SharedFileOffset` spinlocks across calls to
    /// such filesystems.
    fn is_userspace_blocking(&self) -> bool {
        false
    }

    /// Whether directory-tree mutations (`create`, `mknod_device`, `symlink`,
    /// `link`, `unlink`, `rename`, `rename_exchange`, `create_tmpfile`) perform
    /// synchronous/polled disk or journal I/O and must execute outside the
    /// global `TOPOLOGY` write spinlock.
    fn is_disk_backed_fs(&self) -> bool {
        false
    }

    /// Whether this filesystem handles exported file-handle invalidation and
    /// `notify_inode_destroyed` watch retirement internally during `unlink` /
    /// overwrite `rename` / final inode `Drop` (before inode-number reuse).
    ///
    /// Disk-backed filesystems (`Ext2Fs`, `Fat32Fs`) return `true` so
    /// `commit_unlocked_plan` does not fire duplicate watch destruction or
    /// race post-unlink handle eviction against a concurrently recycled inode.
    fn retires_watches_and_handles_on_unlink(&self) -> bool {
        false
    }

    /// True iff this is a `proc` mount configured with `subset=pid` (exposing
    /// only process directories, `self`, and `thread-self`).
    fn is_proc_subset_pid(&self) -> bool {
        false
    }

    /// Returns true if directory entry name lookups on this filesystem match
    /// ASCII names case-insensitively (e.g. FAT32 / `vfat`). Used so covered-
    /// entry mount checks, rename updates, and unlocked-entry reservations stay
    /// consistent with backend lookup equivalence.
    fn is_case_insensitive(&self) -> bool {
        false
    }

    /// Whether regular files on this filesystem support BSD process accounting
    /// (`acct(2)`) atomic record appends without depending on a userspace
    /// daemon or synthetic pseudo-filesystem control node.
    fn supports_acct_target(&self) -> bool {
        false
    }

    /// Maximum representable regular-file byte length for accounting target
    /// appendability preflight (defaults to `i64::MAX`).
    fn max_acct_file_size(&self) -> u64 {
        i64::MAX as u64
    }
    /// Returns true if this filesystem is mounted on a loop block device (or a
    /// partition of a loop block device), used to reject recursive loop-on-loop
    /// attachment.
    fn is_loop_backed(&self) -> bool {
        false
    }

    /// Invoke `visit` for every backing block device owned by this filesystem
    /// (used by DM/loop cycle detection to prevent recursive filesystem->loop->DM
    /// reload deadlocks).
    fn visit_backing_block_devices(&self, _visit: &mut dyn FnMut(&Arc<dyn block::BlockDevice>)) {}

    /// Nesting depth if this filesystem is an OverlayFS mount (`0` for non-overlay
    /// filesystems, `1..=MAX_OVERLAY_STACK_DEPTH` for stacked overlays).
    fn overlay_stack_depth(&self) -> u8 {
        0
    }

    /// Get root inode
    fn root_inode(&self) -> Arc<dyn Inode>;

    /// Look up a child entry by name
    ///
    /// # Arguments
    /// * `parent` - Parent inode (must be a directory)
    /// * `name` - Child entry name
    ///
    /// # Returns
    /// The child inode or FsError::NotFound
    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError>;

    /// Whether this filesystem supports `name_to_handle_at(303)` /
    /// `open_by_handle_at(304)` export handles.
    ///
    /// Defaults to `false` (returning `EOPNOTSUPP`) so filesystems that
    /// construct transient/weak inodes without reconstruction tokens (such as
    /// `fat32`, `fuse`, `virtiofs`, `overlayfs`, `devpts`, and pseudo-FSes)
    /// never hand out handles that immediately go stale.
    fn supports_file_handle_export(&self, _inode: &Arc<dyn Inode>) -> bool {
        false
    }

    /// Produce a non-owning, mount-independent reconstruction token for `inode`
    /// so `open_by_handle_at` can re-instantiate still-linked inodes even after
    /// their transient `Arc<dyn Inode>` is dropped or evicted from caches.
    ///
    /// Implementations MUST NOT retain strong `Arc<dyn Inode>`, `Arc<dyn FileSystem>`,
    /// or `Arc<Mount>` references inside the returned token.
    fn encode_file_handle(
        &self,
        _inode: &Arc<dyn Inode>,
    ) -> Result<Option<ExportHandleToken>, FsError> {
        Ok(None)
    }

    /// Re-instantiate a still-linked inode from a token previously produced by
    /// [`FileSystem::encode_file_handle`]. Returns `Ok(None)` (translated to
    /// `ESTALE`) when the inode has been unlinked, recycled, or cannot be
    /// reconstructed.
    fn decode_file_handle(
        &self,
        _ino: u64,
        _token: &(dyn Any + Send + Sync),
    ) -> Result<Option<Arc<dyn Inode>>, FsError> {
        Ok(None)
    }

    /// Lock-free, allocation-free check whether an already-instantiated inode
    /// has been removed from this filesystem's namespace even if its reported
    /// `stat().nlink` remains non-zero (for example a removed RAMFS directory
    /// still pinned by an open FD or an unregistered DevFS block device).
    fn is_inode_unlinked(&self, _inode: &Arc<dyn Inode>) -> bool {
        false
    }

    /// Observe real directory ancestry under the caller's topology guard. The
    /// generic disk/pseudo implementation uses an identity-bound `..` entry;
    /// mutable RAMFS overrides this with retained object metadata.
    fn directory_parent(&self, inode: &Arc<dyn Inode>) -> Result<Option<DirectoryParent>, FsError> {
        if inode.fs_id() != self.fs_id() {
            return Err(FsError::CrossDev);
        }
        if !inode.is_dir() {
            return Err(FsError::NotDir);
        }
        if inode.ino() == self.root_inode().ino() {
            return Ok(None);
        }
        let parent = self.lookup(inode, "..")?;
        if parent.fs_id() != self.fs_id() || parent.ino() == inode.ino() {
            return Err(FsError::Invalid);
        }
        let scan_dir = parent.open_dir_scan(&parent)?;
        let mut offset = 0usize;
        let mut cycle = OpaqueCookieCycleDetector::new();
        let blocking = self.is_userspace_blocking();
        let mut scanned = 0usize;
        while let Some((next, entry)) = scan_dir.readdir(offset)? {
            if !cycle.step(offset, next) {
                return Err(FsError::Io);
            }
            offset = next;
            if entry.ino == inode.ino() && entry.name != "." && entry.name != ".." {
                return Ok(Some(DirectoryParent {
                    inode: parent,
                    name: entry.name,
                    attached: true,
                }));
            }
            scanned = scanned.wrapping_add(1);
            if blocking && (scanned & 63) == 0 {
                if kernel_core::current_pid()
                    .is_some_and(kernel_core::syscall::should_interrupt_blocking_wait)
                {
                    return Err(FsError::Interrupted);
                }
                kernel_core::reschedule_if_needed();
            }
        }
        Err(FsError::NotFound)
    }

    /// Create a new file or directory
    ///
    /// # Arguments
    /// * `parent` - Parent directory inode
    /// * `name` - New entry name
    /// * `mode` - File mode (type + permissions)
    ///
    /// # Returns
    /// The new inode or error
    fn create(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        let _ = (parent, name, mode, context);
        Err(FsError::NotSupported)
    }

    /// Whether this filesystem implements [`FileSystem::create_tmpfile`] (`O_TMPFILE`).
    ///
    /// Checked before directory write-permission / LSM hooks in `open(O_TMPFILE)`
    /// so unsupported filesystems (e.g. `procfs`, `devfs`, `ext2`) return
    /// `EOPNOTSUPP` matching Linux `fs/namei.c::do_tmpfile()`.
    fn supports_tmpfile(&self) -> bool {
        false
    }

    /// Create an unnamed temporary regular file (`O_TMPFILE`) in `parent`'s filesystem.
    ///
    /// Returns an inode with `nlink == 0` that is not inserted into `parent`.
    /// When `linkable` is `true` (no `O_EXCL`), the inode may later be linked into
    /// a directory on the same mount via `FileSystem::link`.
    fn create_tmpfile(
        &self,
        parent: &Arc<dyn Inode>,
        mode: FileMode,
        linkable: bool,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        let _ = (parent, mode, linkable, context);
        Err(FsError::OpNotSupp)
    }

    /// Create a character or block device node (`mknod`/`mknodat`) with explicit Linux `rdev`.
    fn mknod_device(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        rdev: u64,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        let _ = (parent, name, mode, rdev, context);
        Err(FsError::NotSupported)
    }

    /// Remove a file or empty directory.
    ///
    /// `expected_ino` / `must_be_dir` mirror `rename`'s identity-binding discipline.
    /// The fs MUST, under its directory lock, verify that `name` still
    /// resolves to `expected_ino` (else fail closed) AND that the revalidated entry satisfies
    /// `must_be_dir` (`None` = any type; `Some(true)` = must be a directory, else
    /// `FsError::NotDir`; `Some(false)` = must NOT be a directory, else `FsError::IsDir`) —
    /// atomically with the removal. This makes the rmdir-vs-unlink POSIX type gate immune to a
    /// concurrent file<->dir swap between the caller's resolution and the actual removal (the
    /// gate previously lived in a SEPARATE syscall-layer `stat()`).
    fn unlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        expected_ino: u64,
        must_be_dir: Option<bool>,
        context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        let _ = (parent, name, expected_ino, must_be_dir, context);
        Err(FsError::NotSupported)
    }

    /// Rename an entry. `noreplace` (M0-6 slice 2, from renameat2 RENAME_NOREPLACE) makes
    /// an existing destination an error (EEXIST) instead of being overwritten.
    /// `expected_src_ino` / `expected_dest_ino` bind the caller's DAC/sticky/LSM decision to
    /// the inode actually moved: the fs MUST verify (under its rename lock) that the source
    /// name still maps to `expected_src_ino` and the destination still matches
    /// `expected_dest_ino` (same inode if Some, absent if None), else fail closed.
    #[allow(clippy::too_many_arguments)]
    fn rename(
        &self,
        old_parent: &Arc<dyn Inode>,
        old_name: &str,
        new_parent: &Arc<dyn Inode>,
        new_name: &str,
        noreplace: bool,
        expected_src_ino: u64,
        expected_dest_ino: Option<u64>,
        context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        let _ = (
            old_parent,
            old_name,
            new_parent,
            new_name,
            noreplace,
            expected_src_ino,
            expected_dest_ino,
            context,
        );
        Err(FsError::NotSupported)
    }

    /// Atomically exchange two existing directory entries (`renameat2(..., RENAME_EXCHANGE)`).
    ///
    /// Both `(old_parent, old_name)` and `(new_parent, new_name)` MUST exist and match
    /// `expected_a_ino` / `expected_b_ino` under the filesystem's rename lock.
    #[allow(clippy::too_many_arguments)]
    fn rename_exchange(
        &self,
        old_parent: &Arc<dyn Inode>,
        old_name: &str,
        new_parent: &Arc<dyn Inode>,
        new_name: &str,
        expected_a_ino: u64,
        expected_b_ino: u64,
        context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        let _ = (
            old_parent,
            old_name,
            new_parent,
            new_name,
            expected_a_ino,
            expected_b_ino,
            context,
        );
        Err(FsError::Invalid)
    }

    /// Atomically rename an entry and leave a `0:0` character-device whiteout
    /// behind at `(old_parent, old_name)` (`renameat2(..., RENAME_WHITEOUT)`).
    ///
    /// Returns `Ok(Some(whiteout_inode))` when a local filesystem created a new
    /// whiteout inode, or `Ok(None)` when the rename was a same-inode no-op or
    /// delegated to an external filesystem (e.g. FUSE) that materializes the
    /// whiteout remotely. Filesystems that do not support whiteout creation
    /// return `Err(FsError::Invalid)` (`EINVAL`).
    #[allow(clippy::too_many_arguments)]
    fn rename_whiteout(
        &self,
        old_parent: &Arc<dyn Inode>,
        old_name: &str,
        new_parent: &Arc<dyn Inode>,
        new_name: &str,
        noreplace: bool,
        expected_src_ino: u64,
        expected_dest_ino: Option<u64>,
        context: &MutationContext<'_>,
    ) -> Result<Option<Arc<dyn Inode>>, FsError> {
        let _ = (
            old_parent,
            old_name,
            new_parent,
            new_name,
            noreplace,
            expected_src_ino,
            expected_dest_ino,
            context,
        );
        Err(FsError::Invalid)
    }

    /// Create a symbolic link
    ///
    /// # Arguments
    /// * `parent` - Parent directory inode
    /// * `name` - New symlink name
    /// * `target` - Symlink target path (not validated, stored as-is)
    ///
    /// # Returns
    /// The new symlink inode or error
    fn symlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        target: &str,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        let _ = (parent, name, target, context);
        Err(FsError::NotSupported)
    }

    /// Create a hard link `name` in `parent` pointing to existing `target`.
    fn link(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        target: &Arc<dyn Inode>,
        context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        let _ = (parent, name, target, context);
        Err(FsError::NotSupported)
    }

    /// Report filesystem statistics for `statfs(2)` / `fstatfs(2)`.
    fn statfs(&self) -> Result<FsStat, FsError> {
        let f_type = match self.fs_type() {
            "ramfs" => 0x8584_58f6_i64,           // RAMFS_MAGIC
            "tmpfs" | "devfs" => 0x0102_1994_i64, // TMPFS_MAGIC
            "devpts" => 0x0000_1cd1_i64,          // DEVPTS_SUPER_MAGIC
            "proc" => 0x9fa0_i64,                 // PROC_SUPER_MAGIC
            "sysfs" => crate::sysfs::SYSFS_MAGIC as i64,
            "cgroup2" => 0x6367_7270_i64, // CGROUP2_SUPER_MAGIC
            "bpf" => crate::bpffs::BPF_FS_MAGIC as i64,
            "tracefs" => 0x7472_6163_i64,  // TRACEFS_MAGIC
            "ext2" | "ext4" => 0xef53_i64, // EXT2/EXT4_SUPER_MAGIC
            "vfat" | "fat32" | "msdos" => crate::fat32::MSDOS_SUPER_MAGIC,
            "squashfs" => i64::from(crate::squashfs::SQUASHFS_MAGIC),
            "iso9660" => i64::from(crate::iso9660::ISO9660_MAGIC),
            "fuse" | "fuseblk" => crate::fuse::FUSE_SUPER_MAGIC,
            "overlay" => crate::overlayfs::OVERLAYFS_SUPER_MAGIC,
            _ => 0x5a45_524f_i64, // "ZERO" fallback magic
        };
        let id = self.fs_id();
        Ok(FsStat {
            f_type,
            f_bsize: 4096,
            f_blocks: 0,
            f_bfree: 0,
            f_bavail: 0,
            f_files: 0,
            f_ffree: 0,
            f_fsid: [id as i32, (id >> 32) as i32],
            f_namelen: 255,
            f_frsize: 4096,
            f_flags: 0,
        })
    }

    /// Make every write completed before this call persistent.
    ///
    /// Fails closed by default so a new persistent filesystem cannot claim
    /// durability by omission. A volatile filesystem overrides this with an
    /// explicit `Ok(())`, which says nothing about persistent media.
    fn sync(&self) -> Result<(), FsError> {
        Err(FsError::NotSupported)
    }

    /// Clean-shutdown / unmount durability hook.
    ///
    /// Defaults to `sync()`. Journaled filesystems override this to checkpoint
    /// any pending delayed journal epoch cleanly before halt/unmount so the
    /// on-disk journal is left idle (`s_start == 0`).
    fn shutdown_sync(&self) -> Result<(), FsError> {
        self.sync()
    }

    /// Terminal finalization teardown hook invoked strictly OUTSIDE all VFS
    /// locks (topology, mount-view, and `fs_registry`), after `shutdown_sync()`
    /// completes and strictly BEFORE transitioning `FINALIZING(_) ->
    /// FINALIZED(0)` and waking waiters.
    ///
    /// Stackable filesystems (such as OverlayFS) override this to mark
    /// themselves permanently shut down (`is_shutdown() == true`, preventing
    /// fresh lifecycle readmission via retained snapshots) and release pinned
    /// backing `Arc<Mount>` references and writer guards immediately upon
    /// terminal unmount, even if transient `Arc<dyn FileSystem>` snapshots
    /// (`sync(2)`, writeback, diagnostics) outlive finalization (B-R25-1 /
    /// A-R26-2 / B-R26-3).
    fn on_finalized(&self) {}

    /// True if this filesystem instance has undergone irreversible terminal
    /// teardown (e.g. an aborted/destroyed FUSE connection) and must not be
    /// admitted into a fresh lifecycle generation.
    fn is_shutdown(&self) -> bool {
        false
    }

    /// Best-effort bounded dirty-page writeback for memory-pressure reclaim and
    /// periodic background flushing.
    ///
    /// Returns the number of dirty pages persisted and freed/cleaned. When
    /// `nonblocking == true`, implementations MUST avoid blocking on locks
    /// that could already be held by a caller triggering buddy/cache reclaim.
    fn writeback_dirty(&self, _target_pages: usize, _nonblocking: bool) -> usize {
        0
    }

    /// Report a latched I/O failure without touching the device.
    fn check_io_health(&self) -> Result<(), FsError> {
        Ok(())
    }

    /// True ONLY for volatile in-memory filesystems (e.g. `RamFs`) whose
    /// `flush_buffered()` and `sync()` are guaranteed infallible no-ops on
    /// regular/directory/symlink inodes. Enables a leaf-safe `fsync`/`fdatasync`
    /// fast path without releasing the PCB lock.
    fn is_volatile_noop_fsync(&self) -> bool {
        false
    }
}

/// Lightweight DAC permission metadata (`perm`, `uid`, `gid`) used during
/// directory traversal without acquiring full `stat()` locks or building a
/// 128-byte `Stat` struct.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DacMeta {
    pub perm: u16,
    pub uid: u32,
    pub gid: u32,
}

impl DacMeta {
    /// Apply one authorized metadata update while the inode's write lock is held.
    ///
    /// Per the [`SetAttr::clear_setid`] contract and Linux/POSIX semantics,
    /// `clear_setid` strips `S_ISUID | S_ISGID` only on non-directory inodes
    /// (preserving directory setgid inheritance across `chown(2)`).
    pub(crate) fn apply_setattr(&mut self, attr: &SetAttr, is_dir: bool) {
        if let Some(mode) = attr.mode {
            self.perm = mode & 0o7777;
        }
        if !is_dir && attr.clear_setid {
            self.perm &= !0o6000;
        }
        if let Some(uid) = attr.uid {
            self.uid = uid;
        }
        if let Some(gid) = attr.gid {
            self.gid = gid;
        }
    }
}

/// Compact metadata needed to validate and publish an `open()` syscall without
/// acquiring full `stat()` metadata locks on lock-free filesystems like RamFS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenStat {
    pub dev: u64,
    pub ino: u64,
    pub file_type: FileType,
    pub dac: DacMeta,
}

impl OpenStat {
    #[inline]
    pub fn is_dir(&self) -> bool {
        self.file_type == FileType::Directory
    }

    #[inline]
    pub fn mode_raw(&self) -> u32 {
        self.file_type.to_mode_bits() | (self.dac.perm as u32)
    }
}

/// Inode trait
///
/// Represents an in-memory inode. Each filesystem creates its own inode type
/// implementing this trait.
pub trait Inode: Send + Sync {
    /// Get inode number (unique within filesystem)
    fn ino(&self) -> u64;

    /// Get the owning filesystem instance's globally unique ID.
    fn fs_id(&self) -> u64;

    /// Get file metadata
    fn stat(&self) -> Result<Stat, FsError>;

    /// Mark an inode as definitively unlinked so backends whose final
    /// reclamation runs asynchronously on `Drop` (e.g. `FuseInode`) retire
    /// inode-scoped `inotify`/`fanotify` watches when the last strong
    /// reference drops. Returns `true` iff this inode will handle watch
    /// retirement on `Drop`.
    fn mark_unlinked_for_watch_retire(&self) -> bool {
        false
    }

    /// Returns `true` iff `self.stat()` is pure in-memory leaf locking (never
    /// acquires `PROCESS_TABLE`, any `Process` lock, or blocking I/O locks),
    /// enabling the zero-allocation `FileOps::try_stat_fast()` path in `sys_fstat`.
    fn stat_is_leaf_safe(&self) -> bool {
        false
    }

    /// Returns `true` iff this non-regular inode (e.g. `/dev/fb0`, `/dev/dri/card0`)
    /// supports page-backed `mmap(2)` through `read_at`/`write_at`.
    fn is_mmap_capable(&self) -> bool {
        false
    }

    /// Lightweight DAC metadata (`perm`, `uid`, `gid`) for path traversal.
    #[inline]
    fn dac_meta(&self) -> Result<DacMeta, FsError> {
        let s = self.stat()?;
        Ok(DacMeta {
            perm: s.mode.perm,
            uid: s.uid,
            gid: s.gid,
        })
    }

    /// Lightweight metadata (`dev`, `ino`, `file_type`, `dac`) for `open()`.
    #[inline]
    fn open_stat(&self) -> Result<OpenStat, FsError> {
        let s = self.stat()?;
        Ok(OpenStat {
            dev: s.dev,
            ino: s.ino,
            file_type: s.mode.file_type,
            dac: DacMeta {
                perm: s.mode.perm,
                uid: s.uid,
                gid: s.gid,
            },
        })
    }

    /// Write Linux `VfsStat` fields directly into `out`, avoiding an intermediate
    /// 104-byte `Stat` + 144-byte `VfsStat` return-by-value copy on hot `fstat`.
    fn stat_into_vfs(&self, out: &mut VfsStat) -> Result<(), SyscallError> {
        let st = self.stat().map_err(SyscallError::from)?;
        *out = VfsStat::try_from(st)?;
        Ok(())
    }

    /// Open the inode, returning a file operations handle
    ///
    /// # Arguments
    /// * `flags` - Open flags (O_RDONLY, O_WRONLY, O_RDWR, etc.)
    ///
    /// # Returns
    /// A FileOps implementation for read/write operations
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError>;

    /// Check if this inode is a directory
    fn is_dir(&self) -> bool {
        self.stat().map(|s| s.mode.is_dir()).unwrap_or(false)
    }

    /// Optional Landlock object-identity generation for path rules.
    ///
    /// - `Some(0)`: holding `Arc<dyn Inode>` keeps `(fs_id, ino)` uniquely bound
    ///   to this object for its lifetime (ext2, ramfs, static nodes).
    /// - `Some(gen)` (`gen != 0`): `(fs_id, ino, gen)` distinguishes distinct
    ///   dynamic instances that reuse `(fs_id, ino)` (e.g. `devpts`, `procfs`).
    /// - `None`: unstable synthetic wrapper that cannot anchor a Landlock rule.
    fn landlock_generation(&self) -> Option<u64> {
        Some(0)
    }

    /// Check if this inode is a regular file
    fn is_file(&self) -> bool {
        self.stat().map(|s| s.mode.is_file()).unwrap_or(false)
    }

    /// Optional physical MMIO aperture `(phys_base, size_bytes)` for zero-copy
    /// device `mmap(MAP_SHARED)` (e.g. `/dev/fb0` GOP framebuffer).
    fn mmap_mmio_phys_range(&self) -> Option<(u64, u64)> {
        None
    }

    /// Check if this inode is a symbolic link
    fn is_symlink(&self) -> bool {
        self.stat().map(|s| s.mode.is_symlink()).unwrap_or(false)
    }

    /// True for Linux "magic links" (`nd_jump_link`: `/proc/[pid]/fd/*`,
    /// `/proc/[pid]/exe`, `/proc/[pid]/root`, `/proc/[pid]/cwd`,
    /// `/proc/[pid]/ns/*`, `/dev/fd/*`) blocked by `RESOLVE_NO_MAGICLINKS`.
    /// Regular procfs string symlinks (`/proc/self`, `/proc/thread-self`) are
    /// NOT magic links on Linux and return `false`.
    fn is_magiclink(&self) -> bool {
        false
    }

    /// Read directory entries
    ///
    /// # Arguments
    /// * `offset` - Entry offset (0 for first entry)
    ///
    /// # Returns
    /// (next_offset, entry) or None if no more entries
    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let _ = offset;
        Err(FsError::NotDir)
    }

    /// For per-open inode wrappers (e.g. FUSE / VirtIO-FS open directory
    /// handles) that own a daemon handle and readdir cache, return the
    /// underlying persistent inode so `fchdir()` / `fchroot()` / `openat()` /
    /// `/proc/self/fd` path references never retain the open-description handle
    /// or cache past closing the last directory descriptor.
    fn persistent_inode(&self) -> Option<Arc<dyn Inode>> {
        None
    }

    /// True if this open directory inode retains a per-open readdir cache that
    /// must be invalidated on `lseek` / `rewinddir` / `seekdir`.
    fn has_dir_read_cache(&self) -> bool {
        false
    }

    /// Notify an open directory inode that its descriptor offset was sought
    /// (`lseek` / `rewinddir` / `seekdir`), allowing per-open directory read
    /// caches (e.g. FUSE / VirtIO-FS) to discard stale cached entries and reset
    /// committed cross-call cycle state.
    fn on_dir_seek(&self) {}

    /// Read one directory entry using an already-captured caller credential
    /// tuple `(uid, gid, pid)` so `getdents`/`getdents64` cycle tracking,
    /// per-open cache lookups, and FUSE/VirtIO-FS RPCs observe identical
    /// caller identity.
    fn readdir_for_caller(
        &self,
        offset: usize,
        _caller: (u32, u32, u32),
    ) -> Result<Option<(usize, DirEntry)>, FsError> {
        self.readdir(offset)
    }

    /// Snapshot the committed cross-call directory cycle detector state for
    /// open directory handles with opaque backend cookies (`FUSE` / `VirtIO-FS`).
    fn snapshot_dir_cycle(&self) -> Option<DirReadCycleState> {
        None
    }

    /// Commit an updated directory cycle detector state atomically alongside
    /// the descriptor's file offset after user copyout succeeds.
    fn commit_dir_cycle(&self, _state: DirReadCycleState) {}

    /// Called when a `getdents`/`getdents64` syscall finishes so open
    /// directory handles without backend `FOPEN_CACHE_DIR` permission discard
    /// any unread batch suffix while preserving committed `DirReadCycleState`.
    fn on_readdir_syscall_done(&self) {}

    /// Open a temporary single-handle directory view for multi-step internal
    /// scans (`Vfs::readdir`, default `directory_parent`) so backends with
    /// handle-scoped cookies never reuse a cookie across distinct `OPENDIR`
    /// handles. Default returns `Ok(Arc::clone(pin))`.
    fn open_dir_scan(&self, pin: &Arc<dyn Inode>) -> Result<Arc<dyn Inode>, FsError> {
        Ok(Arc::clone(pin))
    }

    /// Optional single-pass O(N) lookup of a direct child entry's name by inode
    /// number for in-memory filesystems (avoids repeated `readdir(offset)` scans
    /// under the global topology lock). Returns `None` to fall back to `readdir`.
    fn find_child_name_by_ino(
        &self,
        _target_ino: u64,
    ) -> Option<Result<Option<alloc::string::String>, FsError>> {
        None
    }

    /// Optional allocation-free single-pass O(N) membership check for a direct
    /// child inode number. Returns `None` to fall back to `readdir`.
    fn contains_child_ino(&self, _target_ino: u64) -> Option<bool> {
        None
    }

    /// Optional single-pass O(N) discovery of direct child subdirectories (up to
    /// `max_dirs`) for in-memory filesystems, avoiding repeated `readdir(offset)`
    /// scans during BFS parent search on misses. Returns `None` to fall back.
    fn collect_child_dirs(
        &self,
        _max_dirs: usize,
        _out: &mut alloc::collections::VecDeque<alloc::sync::Arc<dyn Inode>>,
    ) -> Option<Result<(), FsError>> {
        None
    }

    /// True if `readdir_dirent64_batch` is implemented for this inode so
    /// `vfs_readdir_callback` avoids zeroing a 4 KiB stack buffer on fallback FSs.
    fn supports_dirent64_batch(&self) -> bool {
        false
    }

    /// True if `readdir_dirent64_batch` / `readdir_dirent_legacy_batch` is
    /// strictly non-blocking and leaf-lock-safe to invoke while holding the
    /// `FilesTable` spinlock (e.g. pure in-memory `RamFs`). Block-backed
    /// filesystems like ISO 9660 must return `false` so I/O runs only in the
    /// ordinary VFS path outside `FilesTable` locks.
    fn supports_dirent64_leaf_fast(&self) -> bool {
        self.supports_dirent64_batch()
    }

    /// Optional zero-allocation O(N) Linux `linux_dirent64` batch serializer.
    /// Writes complete 8-byte-aligned wire records into `dst` starting at
    /// `start_offset`, returning `Some(Ok((bytes_written, next_offset)))` on
    /// success, `Some(Err(FsError::Invalid))` if the first entry exceeds
    /// `dst.len()`, or `None` to fall back to per-entry `readdir()`.
    fn readdir_dirent64_batch(
        &self,
        _start_offset: usize,
        _dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, usize), FsError>> {
        None
    }

    /// Optional zero-allocation O(N) legacy Linux `struct linux_dirent` batch
    /// serializer for `getdents(78)`. Matches `readdir_dirent64_batch` contract.
    fn readdir_dirent_legacy_batch(
        &self,
        _start_offset: usize,
        _dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, usize), FsError>> {
        None
    }

    /// True if this inode's file type is eligible for `fsync`/`fdatasync`
    /// (`Regular`, `Directory`, or `Symlink`) without consulting `stat()`.
    fn is_fsync_eligible(&self) -> bool {
        false
    }

    /// Optional lightweight `(size, is_regular_file)` query for `cachestat(451)`
    /// avoiding full 144-byte `Stat` construction.
    fn size_and_is_file_fast(&self) -> Option<(u64, bool)> {
        None
    }

    /// Read data at given offset
    ///
    /// Default implementation returns NotSupported. Regular files should override.
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let _ = (offset, buf);
        Err(FsError::NotSupported)
    }

    /// Transactional read hook for sources whose `read_at` consumes
    /// data (character devices, queues). The default is correct for ordinary
    /// files: fill the caller's staging buffer, run copyout, then let the open
    /// file description publish its offset. Consuming devices override this to
    /// peek, copy, and consume only after `commit` succeeds.
    fn read_at_with_commit(
        &self,
        offset: u64,
        buf: &mut [u8],
        commit: &mut dyn FnMut(&[u8]) -> Result<(), FsError>,
    ) -> Result<usize, FsError> {
        let count = self.read_at(offset, buf)?.min(buf.len());
        commit(&buf[..count])?;
        Ok(count)
    }

    /// Zero-prezeroing read into an uninitialized staging slice. Default zero-fills
    /// and delegates to `read_at`; pure in-memory filesystems (`RamFsInode`) copy
    /// directly without paying a 4 KiB `memset(0)` on every read.
    fn read_at_uninit(
        &self,
        offset: u64,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Result<usize, FsError> {
        // SAFETY: zero-initialize before exposing `&mut [u8]` to generic implementations.
        unsafe {
            core::ptr::write_bytes(dst.as_mut_ptr().cast::<u8>(), 0, dst.len());
            let slice = core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), dst.len());
            self.read_at(offset, slice)
        }
    }

    fn read_at_uninit_with_commit(
        &self,
        offset: u64,
        dst: &mut [core::mem::MaybeUninit<u8>],
        commit: &mut dyn FnMut(&[u8]) -> Result<(), FsError>,
    ) -> Result<usize, FsError> {
        let count = self.read_at_uninit(offset, dst)?.min(dst.len());
        if count > 0 {
            // SAFETY: `read_at_uninit` initialized the first `count` bytes.
            let slice = unsafe { core::slice::from_raw_parts(dst.as_ptr().cast::<u8>(), count) };
            commit(slice)?;
        }
        Ok(count)
    }

    /// True when this inode resides on a persistent block-backed filesystem
    /// (`ext2`, `fat32`) whose `setattr()` performs synchronous disk/journal
    /// I/O and should serialize on the per-inode striped metadata lock instead
    /// of holding the global `TOPOLOGY.write()` spinlock.
    fn is_disk_backed(&self) -> bool {
        false
    }

    /// True when I/O to this inode is backed by a block device or disk
    /// filesystem subject to cgroup v2 `io.max` throttling and `io.stat`
    /// accounting. Defaults to `self.is_disk_backed()`; read-only disk
    /// filesystems (`squashfs`, `iso9660`) and `overlayfs` override this to
    /// reflect their actual storage backing.
    fn is_io_throttled(&self, _op: kernel_core::cgroup::IoDirection) -> bool {
        self.is_disk_backed()
    }

    /// Backing block device identity `(major, minor)` for cgroup v2 per-device
    /// `io.max` and `io.stat` attribution (defaults to wildcard `(0, 0)`).
    fn io_device_key(
        &self,
        _op: kernel_core::cgroup::IoDirection,
    ) -> kernel_core::cgroup::IoDeviceKey {
        kernel_core::cgroup::IoDeviceKey::WILDCARD
    }

    /// Optional cgroup v2 PSI poll arm (`cpu.pressure`, `memory.pressure`, `io.pressure`).
    fn cgroup_psi_poll_arm(&self) -> Option<kernel_core::poll::PollArm> {
        None
    }

    /// Pin the concrete data-bearing backing inode before `io.max` admission so
    /// overlayfs reads cannot attribute to the lower device and then read from
    /// an upper device created by a concurrent copy-up.
    fn pin_data_backing(&self) -> Option<Arc<dyn Inode>> {
        None
    }

    /// Perform any required overlayfs data copy-up OUTSIDE `topology::write()`
    /// so `rename`/`link`/`setattr` never sleep under the global topology spinlock
    /// when `io.max` throttles copy-up I/O. Returns `Ok(true)` if copy-up ran.
    fn prepare_io_copy_up_unlocked(&self, _data_required: bool) -> Result<bool, FsError> {
        Ok(false)
    }

    /// Write data at given offset (synchronous / direct inode mutation).
    ///
    /// Default implementation returns NotSupported. Regular files should override.
    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let _ = (offset, data);
        Err(FsError::NotSupported)
    }

    /// Buffered POSIX `write`/`pwrite` path for open file descriptions without
    /// `O_SYNC`/`O_DSYNC`. Filesystems may retain dirty data in memory until
    /// `fsync`/`sync`, dirty-pressure writeback, or direct mutation; defaults
    /// to synchronous `write_at`.
    fn write_buffered_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        self.write_at(offset, data)
    }

    /// Non-blocking POSIX `write` path for non-seekable character devices opened
    /// with `O_NONBLOCK` (such as `/dev/console` and `/dev/tty`). Defaults to
    /// `write_at`.
    fn write_at_nonblock(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        self.write_at(offset, data)
    }

    /// Returns `true` if this inode routes output/input to the kernel serial/VGA
    /// console (`/dev/console`, console-backed `/dev/tty`, or ramfs `(5, 0)/(5, 1)`
    /// character device nodes). Used so `poll_arm()`, `try_poll_ready_fast()`, and
    /// `try_write_fast()` never treat console nodes as always-ready leaf-safe files
    /// or sleep while holding `FilesTable` locks.
    #[inline]
    fn is_console_device(&self) -> bool {
        false
    }

    /// Required alignment (in bytes) for `O_DIRECT` I/O on this inode, or
    /// `None` if this filesystem does not support direct block-layer bypass.
    fn direct_io_align(&self) -> Option<usize> {
        None
    }

    /// Direct (`O_DIRECT`) read bypassing the global page cache.
    fn read_direct_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        self.read_at(offset, buf)
    }

    /// Direct (`O_DIRECT`) write bypassing the global page cache (flushing any
    /// overlapping dirty data and invalidating cached pages for coherence).
    fn write_direct_at(&self, offset: u64, data: &[u8], _sync: bool) -> Result<usize, FsError> {
        self.write_at(offset, data)
    }

    /// Direct (`O_DIRECT | O_APPEND`) atomic append bypassing the page cache.
    fn append_write_direct(&self, data: &[u8], _sync: bool) -> Result<(usize, u64), FsError> {
        self.append_write(data)
    }

    /// Check immutable/memfd write seals (`F_SEAL_WRITE`, `F_SEAL_FUTURE_WRITE`,
    /// `F_SEAL_GROW`) BEFORE `RLIMIT_FSIZE` checks so sealed memfds return
    /// `EPERM` without delivering `SIGXFSZ`.
    /// `offset == None` denotes an append write; `offset == Some(off)` denotes a
    /// positioned or current-offset write of `len` bytes.
    fn check_write_seals(&self, _offset: Option<u64>, _len: usize) -> Result<(), FsError> {
        Ok(())
    }

    /// Atomic `O_APPEND` write enforcing `RLIMIT_FSIZE` (`max_file_size`)
    /// against the live inode EOF under the inode's write serialization lock.
    ///
    /// Returns:
    /// - `Ok(Some((written, end_offset)))` when the append completed;
    /// - `Ok(None)` when `max_file_size` rejected the write under the inode
    ///   write lock (callers deliver `SIGXFSZ` and return `EFBIG`);
    /// - `Err(e)` for ordinary filesystem errors (including any non-RLIMIT
    ///   backend `FsError::FileTooBig`, which must NOT deliver `SIGXFSZ`).
    ///
    /// Default implementation fails closed with `FsError::NotSupported` for
    /// finite limits so backends without an atomic EOF lock cannot silently
    /// inherit a racy `stat()` + `append_write()` sequence.
    fn append_write_limited(
        &self,
        data: &[u8],
        max_file_size: u64,
        direct_align: Option<usize>,
        sync: bool,
    ) -> Result<Option<(usize, u64)>, FsError> {
        if max_file_size != u64::MAX && !data.is_empty() {
            return Err(FsError::NotSupported);
        }
        let pair = if direct_align.is_some() {
            self.append_write_direct(data, false)?
        } else if sync {
            self.append_write(data)?
        } else {
            self.append_write_buffered(data)?
        };
        Ok(Some(pair))
    }

    /// Whether this inode supports speculative page-cache readahead via
    /// [`Self::readahead_pages`]. Non-supporting backends opt out so adaptive
    /// reads never enqueue no-op work onto the shared readahead workqueue.
    fn supports_readahead(&self) -> bool {
        false
    }

    /// Speculatively prefetch up to `nr_pages` starting at `start_page` into
    /// `PAGE_CACHE`, charging admitted pages to `owner_cgroup_id` and optionally
    /// setting `PG_readahead` on `async_marker_offset`. Returns pages populated.
    fn readahead_pages(
        &self,
        _start_page: u64,
        _nr_pages: u32,
        _async_marker_offset: Option<u32>,
        _owner_cgroup_id: u64,
    ) -> usize {
        0
    }

    /// Evict clean, unpinned `PAGE_CACHE` pages in `[start_page, end_page]`
    /// (inclusive) for `POSIX_FADV_DONTNEED`. Returns pages evicted.
    fn evict_cached_range(&self, _start_page: u64, _end_page: u64) -> usize {
        0
    }

    /// Check and atomically clear any `PG_readahead` async trigger marker in
    /// `[start_page, end_page]` (inclusive).
    fn check_and_clear_readahead_marker(&self, _start_page: u64, _end_page: u64) -> bool {
        false
    }

    /// Truncate file to given length
    fn truncate(&self, len: u64) -> Result<(), FsError> {
        let _ = len;
        Err(FsError::NotSupported)
    }

    /// Process-context truncate. Call only after releasing topology, mount
    /// view and descriptor-table locks. Backends may reschedule between runs.
    fn truncate_unlocked(&self, len: u64) -> Result<(), FsError> {
        self.truncate(len)
    }

    /// Apply an authorized O_TRUNC after open preparation. Return false for
    /// controls that accept redirection without changing their backing state.
    /// Explicit truncate and ftruncate still use their own inode operations.
    fn truncate_on_open(&self) -> Result<bool, FsError> {
        self.truncate_unlocked(0)?;
        Ok(true)
    }

    /// Linux `fallocate(2)` inode-level serialized allocation / hole-punch / zero-range.
    ///
    /// Implementations must serialize size checks against concurrent writers so
    /// `fallocate` never shrinks a file, and enforce read-only/seal checks even
    /// when `FALLOC_FL_KEEP_SIZE` or `offset >= current_size` produces a no-op.
    fn fallocate(&self, mode: i32, offset: u64, len: u64) -> Result<(), FsError> {
        let _ = (mode, offset, len);
        Err(FsError::NotSupported)
    }

    /// Locate the next data byte at or after `offset` (`lseek(SEEK_DATA)`).
    ///
    /// Returns `Err(FsError::NoDevice)` (`ENXIO`) when `offset >= file_size` or
    /// when no allocated data exists at or beyond `offset`. Dense filesystems
    /// treat `[0, size)` as data.
    fn seek_data(&self, offset: u64) -> Result<u64, FsError> {
        let size = self.stat()?.size;
        if offset >= size {
            return Err(FsError::NoDevice);
        }
        Ok(offset)
    }

    /// Locate the next sparse hole at or after `offset` (`lseek(SEEK_HOLE)`).
    ///
    /// Returns `Err(FsError::NoDevice)` (`ENXIO`) when `offset >= file_size`.
    /// Every regular file has an implicit virtual hole starting at EOF (`size`).
    fn seek_hole(&self, offset: u64) -> Result<u64, FsError> {
        let size = self.stat()?.size;
        if offset >= size {
            return Err(FsError::NoDevice);
        }
        Ok(size)
    }

    /// Mutate inode attributes (mode, uid, gid, atime, mtime).
    fn setattr(&self, attr: &SetAttr, context: &MutationContext<'_>) -> Result<(), FsError> {
        let _ = (attr, context);
        Err(FsError::NotSupported)
    }

    /// Atomic append write primitive
    ///
    /// Atomically selects EOF and writes data under inode-level serialization.
    /// This makes O_APPEND writes atomic across independent file handles.
    ///
    /// The default fails closed. A stat()+write_at() fallback is
    /// inherently racy across independent handles, so filesystems must provide
    /// explicit inode-level append serialization.
    ///
    /// Returns (bytes_written, final_offset_after_write)
    fn append_write(&self, data: &[u8]) -> Result<(usize, u64), FsError> {
        let _ = data;
        Err(FsError::NotSupported)
    }

    /// Buffered POSIX `O_APPEND` write for open file descriptions without
    /// `O_SYNC`/`O_DSYNC`; defaults to synchronous `append_write`.
    fn append_write_buffered(&self, data: &[u8]) -> Result<(usize, u64), FsError> {
        self.append_write(data)
    }

    /// Atomic record-aligned append write primitive for BSD process accounting
    /// (`acct(2)`): checks `eof % align == 0` and appends `data` under the same
    /// inode-level serialization lock as ordinary append and truncate,
    /// returning `Err(FsError::Io)` if EOF is misaligned.
    fn append_write_aligned(&self, data: &[u8], align: u64) -> Result<(usize, u64), FsError> {
        let _ = (data, align);
        Err(FsError::NotSupported)
    }

    /// Buffered variant of [`Self::append_write_aligned`]; defaults to
    /// [`Self::append_write_aligned`].
    fn append_write_buffered_aligned(
        &self,
        data: &[u8],
        align: u64,
    ) -> Result<(usize, u64), FsError> {
        self.append_write_aligned(data, align)
    }

    /// Non-mutating pre-check for BSD process accounting (`acct(2)`): rejects
    /// deterministic append failures (immutable flags, unsupported write
    /// layouts, memfd write/grow seals, or file-size limits that cannot fit
    /// another `record_len`-byte record) before installing a new target or
    /// performing OverlayFS copy-up.
    fn check_acct_appendable(&self, record_len: u64) -> Result<(), FsError> {
        let _ = record_len;
        Ok(())
    }

    /// Flush any in-memory buffered writes belonging to this inode to its
    /// backing store without issuing a separate filesystem-wide barrier.
    fn flush_buffered(&self) -> Result<(), FsError> {
        Ok(())
    }

    /// Inode-scoped durability sync for `fsync(2)` (`data_only = false`) and
    /// `fdatasync(2)` (`data_only = true`), matching Linux `ext4_sync_file()`.
    /// Returning `Some(res)` completes the durability barrier directly without
    /// falling back to a full-mount `FileSystem::sync()`.
    fn sync_inode(&self, data_only: bool) -> Option<Result<(), FsError>> {
        let _ = data_only;
        None
    }

    /// Optionally pin the concrete backing inode to store in `VfsMmapBacking`
    /// at `mmap()` time (used by `OverlayInode` so read-only mappings stay on
    /// one consistent lower/upper page cache even if another handle triggers a
    /// mid-VMA copy-up).
    fn mmap_pin_backing(&self, _require_write: bool) -> Result<Option<Arc<dyn Inode>>, FsError> {
        Ok(None)
    }

    /// Files with fault-time storage admission expose their invalidation
    /// lock. Other files keep eager shared population.
    fn mmap_fault_lock(&self) -> Option<&spin::Mutex<()>> {
        None
    }

    fn mmap_prepare_fault(&self, _index: u64) -> Result<bool, FsError> {
        Err(FsError::NotSupported)
    }

    /// Read-only precheck validating EOF and available tmpfs quota headroom
    /// for `[start_page, start_page + page_count)` without allocating storage.
    fn mmap_check_fault_range(&self, _start_page: u64, _page_count: usize) -> Result<(), FsError> {
        Ok(())
    }

    /// Finalize a provisional sparse page newly allocated by `mmap_prepare_fault`:
    /// `commit == true` keeps the page permanently, while `commit == false` rolls
    /// it back if no concurrent `write_at`/`fallocate` claimed that page.
    fn mmap_finish_fault(&self, _index: u64, _commit: bool) {}

    /// Load or fetch the shared `PageCacheEntry` backing `page_index`
    /// for a `MAP_SHARED` file mapping.
    fn mmap_get_page(&self, page_index: u64) -> Result<Arc<mm::PageCacheEntry>, FsError> {
        let _ = page_index;
        Err(FsError::NotSupported)
    }

    /// Flush modified bytes from a shared `PageCacheEntry` back to this
    /// inode without extending file size past current EOF.
    fn mmap_sync_page(
        &self,
        page_index: u64,
        page: &mm::PageCacheEntry,
        sync_to_disk: bool,
    ) -> Result<(), FsError> {
        let _ = (page_index, page, sync_to_disk);
        Ok(())
    }

    /// Durably flush file data & metadata for `msync(MS_SYNC)`.
    fn mmap_sync_file(&self) -> Result<(), FsError> {
        self.flush_buffered()
    }

    /// Track active `MAP_SHARED` attachments on this inode.
    fn mmap_shared_attach(&self) {}
    fn mmap_shared_detach(&self) {}

    /// Query file seals (`fcntl(F_GET_SEALS)`). Non-memfd inodes return `FsError::Invalid`.
    fn get_seals(&self) -> Result<u32, FsError> {
        Err(FsError::Invalid)
    }

    /// Add file seals (`fcntl(F_ADD_SEALS)`). Non-memfd inodes return `FsError::Invalid`.
    fn add_seals(&self, _seals: u32) -> Result<(), FsError> {
        Err(FsError::Invalid)
    }

    /// Fallible `MAP_SHARED` attach enforcing memfd write seals atomically.
    fn try_mmap_shared_attach(&self, writable: bool) -> Result<(), FsError> {
        let _ = writable;
        self.mmap_shared_attach();
        Ok(())
    }

    /// Upgrade an existing read-only `MAP_SHARED` mapping to writable,
    /// checking memfd write seals atomically against concurrent `F_ADD_SEALS`.
    fn try_mmap_shared_upgrade_writable(&self) -> Result<(), FsError> {
        Ok(())
    }

    /// Detach a `MAP_SHARED` mapping with its recorded writability state.
    fn mmap_shared_detach_with_mode(&self, writable: bool) {
        let _ = writable;
        self.mmap_shared_detach();
    }

    /// Roll back a writable upgrade on multi-VMA `mprotect` failure.
    fn mmap_shared_rollback_writable(&self) {}

    /// Return true if any writable `MAP_SHARED` mapping is currently attached
    /// to this inode. Callers that cache immutable file bytes (such as the
    /// executable image cache) must bypass the cache while true.
    fn has_writable_shared_mappings(&self) -> bool {
        false
    }

    /// Acquire a writable-open reference (`i_writecount: 0 -> +1`), failing
    /// with `FsError::Busy` while the inode is write-denied (`i_writecount < 0`)
    /// by an active demand-paged executable mapping.
    fn try_get_write_access(&self) -> Result<(), FsError> {
        Ok(())
    }

    /// Release one writable-open reference (`i_writecount: +N -> +(N-1)`).
    fn put_write_access(&self) {}

    /// Acquire an executable write-denial pin (`i_writecount: <= 0 -> -1`),
    /// failing with `FsError::Busy` if any writable FD is open (`i_writecount > 0`).
    /// Filesystems without per-inode write-denial return `FsError::NotSupported`
    /// so `execve` safely falls back to eager executable snapshotting.
    fn try_deny_write_access(&self) -> Result<(), FsError> {
        Err(FsError::NotSupported)
    }

    /// Release one executable write-denial pin (`i_writecount: -N -> -(N-1)`).
    fn allow_write_access(&self) {}

    /// Return true iff this inode is currently write-denied (`i_writecount < 0`).
    fn is_write_denied(&self) -> bool {
        false
    }

    /// Resolve a stacked/wrapper inode (such as OverlayFS) to its concrete
    /// underlying regular-file backing inode when binding a loop device
    /// (performing copy-up up front when `writable` is true so loop I/O never
    /// triggers copy-up beneath a stacked filesystem spinlock).
    fn resolve_loop_backing_inode(
        &self,
        _writable: bool,
    ) -> Result<Option<Arc<dyn Inode>>, FsError> {
        Ok(None)
    }

    /// Pin any swap-capable backing storage of this inode resident in RAM while
    /// bound to a loop device (recalling any already-swapped pages in safe
    /// process context) so stacked filesystem I/O beneath spinlocks can never
    /// recurse into `swap_in_kernel_page`. Returns `Ok(true)` iff a pin was
    /// acquired and must be released via [`Self::unpin_resident_for_loop`].
    fn pin_resident_for_loop(&self) -> Result<bool, FsError> {
        Ok(false)
    }

    /// Release a residency pin previously acquired via [`Self::pin_resident_for_loop`].
    fn unpin_resident_for_loop(&self) {}

    /// Get as Any for downcasting
    fn as_any(&self) -> &dyn Any;

    /// Get as mutable Any for downcasting (U.S2-SLICE-3B cap_id attachment)
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// File handle wrapper that implements FileOps
///
/// This wraps an inode with open state (offset, flags) and provides
/// the standard file operations.
/// Return `true` when `inode` is currently active as a swap area (`S_SWAPFILE`),
/// which must reject userspace writes/truncates/writable shared mappings with `EBUSY`.
#[inline]
pub(crate) fn inode_is_active_swap(inode: &dyn Inode) -> bool {
    if !kernel_core::swap::has_active_swap() {
        return false;
    }
    inode
        .stat()
        .is_ok_and(|st| kernel_core::swap::is_active_swap_inode(st.dev, st.ino))
}

/// Return `true` when userspace mutations to `inode` must fail with `EBUSY`
/// (either an active swap file or an active demand-paged executable image).
#[inline]
pub(crate) fn inode_is_write_blocked(inode: &dyn Inode) -> bool {
    inode.is_write_denied() || inode_is_active_swap(inode)
}

/// Shared Linux `i_writecount` atomic helpers for filesystems supporting
/// demand-paged executable write-denial (`RamFsInode`, `Ext2Inode`).
#[inline]
pub(crate) fn inode_write_count_try_get(wc: &core::sync::atomic::AtomicI32) -> Result<(), FsError> {
    wc.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| {
        if c < 0 {
            None
        } else {
            c.checked_add(1)
        }
    })
    .map(|_| ())
    .map_err(|_| FsError::Busy)
}

#[inline]
pub(crate) fn inode_write_count_put(wc: &core::sync::atomic::AtomicI32) {
    let _ = wc.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| {
        if c > 0 {
            Some(c - 1)
        } else {
            None
        }
    });
}

#[inline]
pub(crate) fn inode_write_count_try_deny(
    wc: &core::sync::atomic::AtomicI32,
) -> Result<(), FsError> {
    wc.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| {
        if c > 0 {
            None
        } else {
            c.checked_sub(1)
        }
    })
    .map(|_| ())
    .map_err(|_| FsError::Busy)
}

#[inline]
pub(crate) fn inode_write_count_allow(wc: &core::sync::atomic::AtomicI32) {
    let _ = wc.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| {
        if c < 0 {
            Some(c + 1)
        } else {
            None
        }
    });
}

/// RAII writable-open reference holding one `try_get_write_access` count on an
/// inode for the lifetime of an open file description (`SharedFileOffsetInner`).
pub(crate) struct InodeWriteGuard(Arc<dyn Inode>);

impl InodeWriteGuard {
    pub(crate) fn try_acquire(inode: &Arc<dyn Inode>) -> Result<Self, FsError> {
        inode.try_get_write_access()?;
        Ok(Self(Arc::clone(inode)))
    }
}

impl Drop for InodeWriteGuard {
    fn drop(&mut self) {
        self.0.put_write_access();
    }
}

const MAX_SHARED_OFFSET_REFS: usize = isize::MAX as usize;

/// Cold/special-endpoint fields for an open file description, allocated lazily
/// only for special devices (FIFO, PTY, TUN/TAP, FUSE, evdev, loop, `/dev/fd`
/// reopened peers), `O_PATH`/Landlock parent capture, or deferred `O_TRUNC`
#[derive(Clone, Copy)]
pub(crate) struct PinnedLeafName {
    bytes: [u8; 255],
    len: u8,
}

impl PinnedLeafName {
    pub(crate) fn from_path(path: &str) -> Option<Self> {
        let leaf = path.trim_end_matches('/').rsplit('/').next()?;
        if leaf.is_empty() || leaf == "." || leaf == ".." || leaf.len() > 255 {
            return None;
        }
        let mut bytes = [0u8; 255];
        bytes[..leaf.len()].copy_from_slice(leaf.as_bytes());
        Some(Self {
            bytes,
            len: leaf.len() as u8,
        })
    }

    pub(crate) fn from_name(leaf: &str) -> Option<Self> {
        if leaf.is_empty()
            || leaf == "."
            || leaf == ".."
            || leaf.len() > 255
            || leaf.contains('/')
            || leaf.contains('\0')
        {
            return None;
        }
        let mut bytes = [0u8; 255];
        bytes[..leaf.len()].copy_from_slice(leaf.as_bytes());
        Some(Self {
            bytes,
            len: leaf.len() as u8,
        })
    }

    #[inline]
    pub(crate) fn as_str(&self) -> Option<&str> {
        core::str::from_utf8(&self.bytes[..self.len as usize]).ok()
    }

    #[inline]
    pub(crate) fn matches_name(&self, other: &str, case_insensitive: bool) -> bool {
        let Some(s) = self.as_str() else {
            return false;
        };
        if case_insensitive {
            s.eq_ignore_ascii_case(other)
        } else {
            s == other
        }
    }
}

/// Lightweight live `(parent_dir, leaf_name)` breadcrumb for an open
/// non-directory file description, enabling O(1) validation on
/// `/proc/<pid>/fd/<N>` and `/dev/fd/<N>` `readlink` with live rename updates
/// and deterministic unregistration on close.
pub(crate) struct OpenFdBreadcrumb {
    location: spin::RwLock<(Arc<dyn Inode>, PinnedLeafName)>,
    fs_id: u64,
    ino: u64,
    reg_id: u64,
    registry: alloc::sync::Weak<crate::manager::VfsSharedRegistry>,
    _charge: HeapCharge,
}

impl OpenFdBreadcrumb {
    pub(crate) fn try_new_registered(
        shared: &Arc<crate::manager::VfsSharedRegistry>,
        fs_id: u64,
        ino: u64,
        parent_dir: Arc<dyn Inode>,
        leaf: PinnedLeafName,
    ) -> Result<Arc<Self>, FsError> {
        let bytes = mm::arc_charge_bytes::<Self>().map_err(|_| FsError::NoMem)?;
        let charge = try_reserve_heap(HeapClass::Vfs, bytes)
            .map_err(|_| FsError::NoMem)?
            .commit()
            .map_err(|_| FsError::NoMem)?;
        let reg_id = shared
            .next_open_fd_reg_id
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                cur.checked_add(1)
            })
            .map_err(|_| FsError::NoMem)?;
        let bc = Arc::try_new(Self {
            location: spin::RwLock::new((parent_dir, leaf)),
            fs_id,
            ino,
            reg_id,
            registry: Arc::downgrade(shared),
            _charge: charge,
        })
        .map_err(|_| FsError::NoMem)?;
        {
            let mut map = shared.open_fd_locations.write();
            if shared.open_fd_locations_dirty.swap(false, Ordering::AcqRel) {
                map.retain(|_, w| w.strong_count() > 0);
            }
            if map
                .try_insert((fs_id, ino, reg_id), Arc::downgrade(&bc))
                .is_err()
            {
                drop(map);
                drop(bc);
                return Err(FsError::NoMem);
            }
        }
        Ok(bc)
    }

    #[inline]
    pub(crate) fn snapshot(&self) -> (Arc<dyn Inode>, PinnedLeafName) {
        let guard = self.location.read();
        (Arc::clone(&guard.0), guard.1)
    }

    /// Update `(parent_dir, leaf)` when the tracked entry is renamed from
    /// `(old_parent_ino, old_name)` to `(new_parent, new_leaf)`. Returns any
    /// displaced parent inode so callers drop it outside all locks.
    pub(crate) fn apply_rename(
        &self,
        old_parent_ino: u64,
        old_name: &str,
        new_parent: &Arc<dyn Inode>,
        new_leaf: PinnedLeafName,
        case_insensitive: bool,
    ) -> Option<Arc<dyn Inode>> {
        let mut guard = self.location.write();
        if guard.0.ino() == old_parent_ino && guard.1.matches_name(old_name, case_insensitive) {
            let old = core::mem::replace(&mut guard.0, Arc::clone(new_parent));
            guard.1 = new_leaf;
            Some(old)
        } else {
            None
        }
    }
}

impl Drop for OpenFdBreadcrumb {
    fn drop(&mut self) {
        if let Some(shared) = self.registry.upgrade() {
            if let Some(mut map) = shared.open_fd_locations.try_write() {
                let _ = map.remove(&(self.fs_id, self.ino, self.reg_id));
                if shared.open_fd_locations_dirty.swap(false, Ordering::AcqRel) {
                    map.retain(|_, w| w.strong_count() > 0);
                }
                if map.is_empty() {
                    *map = mm::AdmittedMap::new(HeapClass::Vfs);
                }
            } else {
                shared
                    .open_fd_locations_dirty
                    .store(true, Ordering::Release);
            }
        }
    }
}

/// contexts. Regular file opens keep `SharedFileOffsetInner::extra == None`.
struct SharedFileExtra {
    fifo_end: Option<crate::ramfs::FifoEnd>,
    pty_end: Option<kernel_core::pty::PtyEndpoint>,
    tuntap_end: Option<kernel_core::tuntap::TunTapEndpoint>,
    fuse_end: Option<kernel_core::fuse_channel::FuseDevEndpoint>,
    evdev_end: Option<kernel_core::evdev::EvdevEndpoint>,
    fuse_open: Option<kernel_core::fuse_channel::FuseOpenFileState>,
    /// Pins the open FUSE inode strictly AFTER `fuse_open` (and BEFORE
    /// `SharedFileOffsetInner::owner` `FileLifetime`) so closing the last
    /// regular-file descriptor always enqueues `FUSE_RELEASE` before
    /// `FuseInode::drop` can enqueue `FUSE_FORGET`.
    fuse_inode_pin: Option<Arc<dyn Inode>>,
    loop_open: Option<crate::loopdev::LoopOpenGuard>,
    endpoint_peer: Option<SharedFileOffset>,
    parent_dir: Option<Arc<dyn Inode>>,
    parent_leaf: Option<PinnedLeafName>,
    entry_track: Option<crate::devpts::ExternalPtmxLeafTrack>,
    pending_context: spin::Mutex<Option<alloc::boxed::Box<crate::context::OperationContext>>>,
    charge: MaybeUninit<HeapCharge>,
}

struct OwnedSharedFileExtra {
    ptr: NonNull<SharedFileExtra>,
}

// SAFETY: Every field in `SharedFileExtra` is `Send + Sync` (or synchronized via `Mutex`),
// and `OwnedSharedFileExtra` has unique ownership.
unsafe impl Send for OwnedSharedFileExtra {}
unsafe impl Sync for OwnedSharedFileExtra {}

impl OwnedSharedFileExtra {
    fn try_new() -> Result<Self, FsError> {
        let bytes = allocation_charge_bytes(
            core::mem::size_of::<SharedFileExtra>(),
            core::mem::align_of::<SharedFileExtra>(),
        )
        .map_err(|_| FsError::NoMem)?;
        let reservation = try_reserve_heap(HeapClass::Vfs, bytes).map_err(|_| FsError::NoMem)?;
        let mut boxed = Box::try_new(SharedFileExtra {
            fifo_end: None,
            pty_end: None,
            tuntap_end: None,
            fuse_end: None,
            evdev_end: None,
            fuse_open: None,
            fuse_inode_pin: None,
            loop_open: None,
            endpoint_peer: None,
            parent_dir: None,
            parent_leaf: None,
            entry_track: None,
            pending_context: spin::Mutex::new(None),
            charge: MaybeUninit::uninit(),
        })
        .map_err(|_| FsError::NoMem)?;
        let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
        boxed.charge.write(charge);
        let ptr = unsafe { NonNull::new_unchecked(Box::into_raw(boxed)) };
        Ok(Self { ptr })
    }

    #[inline]
    fn as_ref(&self) -> &SharedFileExtra {
        unsafe { self.ptr.as_ref() }
    }

    #[inline]
    fn as_mut(&mut self) -> &mut SharedFileExtra {
        unsafe { self.ptr.as_mut() }
    }
}

impl Drop for OwnedSharedFileExtra {
    fn drop(&mut self) {
        unsafe {
            let raw = self.ptr.as_ptr();
            let charge = (*raw).charge.as_ptr().read();
            core::ptr::drop_in_place(raw);
            dealloc(raw.cast::<u8>(), Layout::new::<SharedFileExtra>());
            drop(charge);
        }
    }
}

struct SharedFileOffsetInner {
    strong: AtomicUsize,
    /// Explicit weak references plus one implicit weak reference while strong
    /// ownership is nonzero, matching Arc's reclamation discipline.
    weak: AtomicUsize,
    value: ManuallyDrop<spin::Mutex<u64>>,
    /// Lock-free mirror of `*value`, updated on every offset guard drop and
    /// `with_offset_mut` exit so `/proc/<pid>/fdinfo/<fd>` can inspect the
    /// position without acquiring `value` underneath `PCB -> files`.
    offset_mirror: AtomicU64,
    /// Per-open-file adaptive readahead state machine (`file_ra_state`).
    ra_state: spin::Mutex<mm::page_cache::FileReadaheadState>,
    /// Mutable status belongs to the same open description as the offset.
    status: AtomicU32,
    /// True only between `PreparedFileHandle::finalize` and `finish_open()`.
    has_pending_context: core::sync::atomic::AtomicBool,
    /// True when this open file description incremented `Mount::active_writers`.
    writable_mount_guard: core::sync::atomic::AtomicBool,
    /// Three-state sleepable per-OFD `f_pos` mutex (`0` = unlocked, `1` = locked
    /// uncontended, `2` = locked with waiters parked on `WaitKey::FilePos`).
    /// Serializes seekable `read`/`write` across blocking I/O and userspace
    /// copyout without holding the `value` spinlock.
    pos_lock_state: AtomicU8,
    /// Lazily allocated monotonic BSD `flock(2)` owner ID (`0` = never locked).
    /// Released automatically when the last strong reference to this open file
    /// description drops, with zero ABA against the recycle pool.
    flock_owner_id: AtomicU64,
    /// Open-file-description filesystem/mount lifetime owner (moved here from
    /// `FileHandle` so `FileHandle` fits in 40B `FileDescriptorStorage::Inline`
    /// and `dup`/`read`/`write` skip cloning `FileLifetime`).
    owner: ManuallyDrop<Option<FileLifetime>>,
    /// Active writable-open inode pin (`i_writecount > 0`) preventing concurrent
    /// demand-paged `execve` from aliasing a writable open file description.
    inode_write_guard: ManuallyDrop<Option<InodeWriteGuard>>,
    /// Live `(parent_dir, leaf_name)` breadcrumb for non-directory open files
    /// so `/proc/<pid>/fd/<N>` and `/dev/fd/<N>` validate in O(1) without BFS.
    open_fd_breadcrumb: ManuallyDrop<Option<Arc<OpenFdBreadcrumb>>>,
    /// Lazily allocated cold fields for special endpoints, parent dir, or pending context.
    extra: ManuallyDrop<Option<OwnedSharedFileExtra>>,
    /// Initialized before publication and moved out only by the last weak
    /// owner, immediately before the backing allocation is deallocated.
    charge: MaybeUninit<HeapCharge>,
}

/// Exact-lifetime shared offset for one open file description.
///
/// An ordinary `Arc<Mutex<u64>>` cannot embed its admission charge in
/// the payload: the payload is destroyed when the last strong reference drops,
/// while the Arc allocation remains live until the last Weak drops. This small,
/// purpose-built Arc keeps the charge in the allocation and moves it to the
/// final weak drop, which deallocates first and releases admission second.
pub struct SharedFileOffset {
    ptr: NonNull<SharedFileOffsetInner>,
}

/// Non-owning offset reference. Its presence deliberately keeps the backing
/// allocation and admission charge alive after the last strong owner.
pub struct WeakSharedFileOffset {
    ptr: NonNull<SharedFileOffsetInner>,
}

unsafe impl Send for SharedFileOffset {}
unsafe impl Sync for SharedFileOffset {}
unsafe impl Send for WeakSharedFileOffset {}
unsafe impl Sync for WeakSharedFileOffset {}

// ============================================================================
// Bounded per-CPU SharedFileOffsetInner recycle pool
// ============================================================================

const SHARED_OFFSET_POOL_CAP: usize = 8;
const SHARED_OFFSET_POOL_GLOBAL_CAP: usize = 32;

struct RecycledSharedOffset {
    ptr: NonNull<SharedFileOffsetInner>,
}

// SAFETY: `ptr` uniquely owns an unshared `SharedFileOffsetInner` whose
// strong/weak refcounts have both dropped to zero and whose `charge` is Send.
unsafe impl Send for RecycledSharedOffset {}

impl RecycledSharedOffset {
    #[inline]
    fn owner_key(&self) -> usize {
        unsafe { self.ptr.as_ref().charge.assume_init_ref().owner_key() }
    }

    #[inline]
    fn into_raw(self) -> NonNull<SharedFileOffsetInner> {
        let ptr = self.ptr;
        core::mem::forget(self);
        ptr
    }
}

impl Drop for RecycledSharedOffset {
    fn drop(&mut self) {
        unsafe {
            let charge = self.ptr.as_ref().charge.as_ptr().read();
            dealloc(
                self.ptr.as_ptr().cast::<u8>(),
                Layout::new::<SharedFileOffsetInner>(),
            );
            drop(charge);
        }
    }
}

#[repr(align(64))]
struct PerCpuSharedOffsetPool {
    count: AtomicUsize,
    entries: spin::Mutex<[Option<RecycledSharedOffset>; SHARED_OFFSET_POOL_CAP]>,
}

impl PerCpuSharedOffsetPool {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            entries: spin::Mutex::new([const { None }; SHARED_OFFSET_POOL_CAP]),
        }
    }
}

static SHARED_OFFSET_POOLS: [PerCpuSharedOffsetPool; kernel_core::MAX_CPUS] =
    [const { PerCpuSharedOffsetPool::new() }; kernel_core::MAX_CPUS];
static SHARED_OFFSET_POOL_TOTAL: AtomicUsize = AtomicUsize::new(0);
static SHARED_OFFSET_RECLAIM_REG: spin::Once<()> = spin::Once::new();

#[inline]
fn shared_offset_pool_cpu_idx() -> usize {
    #[cfg(target_os = "none")]
    {
        kernel_core::current_cpu_id().min(kernel_core::MAX_CPUS - 1)
    }
    #[cfg(not(target_os = "none"))]
    {
        0
    }
}

fn drain_all_recycled_shared_offsets() -> usize {
    if SHARED_OFFSET_POOL_TOTAL.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let mut reclaimed = 0usize;
    for slot in &SHARED_OFFSET_POOLS {
        if slot.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let mut drained: [Option<RecycledSharedOffset>; SHARED_OFFSET_POOL_CAP] =
            [const { None }; SHARED_OFFSET_POOL_CAP];
        let mut local_count = 0usize;
        if let Some(mut entries) = slot.entries.try_lock() {
            for entry in entries.iter_mut() {
                if let Some(item) = entry.take() {
                    drained[local_count] = Some(item);
                    local_count += 1;
                }
            }
            if local_count != 0 {
                slot.count.fetch_sub(local_count, Ordering::AcqRel);
                SHARED_OFFSET_POOL_TOTAL.fetch_sub(local_count, Ordering::AcqRel);
            }
        }
        for item in drained.iter_mut().take(local_count) {
            drop(item.take());
            reclaimed += 1;
        }
    }
    reclaimed
}

fn drain_recycled_shared_offsets_for_owner(owner_key: usize) -> usize {
    if owner_key == 0 || SHARED_OFFSET_POOL_TOTAL.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let mut reclaimed = 0usize;
    for slot in &SHARED_OFFSET_POOLS {
        if slot.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let mut drained: [Option<RecycledSharedOffset>; SHARED_OFFSET_POOL_CAP] =
            [const { None }; SHARED_OFFSET_POOL_CAP];
        let mut local_count = 0usize;
        {
            let mut entries = slot.entries.lock();
            for entry in entries.iter_mut() {
                let matches = entry.as_ref().is_some_and(|o| o.owner_key() == owner_key);
                if matches {
                    if let Some(item) = entry.take() {
                        drained[local_count] = Some(item);
                        local_count += 1;
                    }
                }
            }
            if local_count != 0 {
                slot.count.fetch_sub(local_count, Ordering::AcqRel);
                SHARED_OFFSET_POOL_TOTAL.fetch_sub(local_count, Ordering::AcqRel);
            }
        }
        for item in drained.iter_mut().take(local_count) {
            drop(item.take());
            reclaimed += 1;
        }
    }
    reclaimed
}

fn try_pop_recycled_shared_offset(owner_key: usize) -> Option<NonNull<SharedFileOffsetInner>> {
    if owner_key == 0 || SHARED_OFFSET_POOL_TOTAL.load(Ordering::Acquire) == 0 {
        return None;
    }
    let slot = &SHARED_OFFSET_POOLS[shared_offset_pool_cpu_idx()];
    if slot.count.load(Ordering::Acquire) == 0 {
        return None;
    }
    let mut entries = slot.entries.try_lock()?;
    for entry in entries.iter_mut() {
        let matches = entry.as_ref().is_some_and(|o| o.owner_key() == owner_key);
        if matches {
            if let Some(item) = entry.take() {
                slot.count.fetch_sub(1, Ordering::AcqRel);
                SHARED_OFFSET_POOL_TOTAL.fetch_sub(1, Ordering::AcqRel);
                return Some(item.into_raw());
            }
        }
    }
    None
}

fn try_push_recycled_shared_offset(ptr: NonNull<SharedFileOffsetInner>) {
    let recycled = RecycledSharedOffset { ptr };
    let owner_key = recycled.owner_key();
    if owner_key == 0 || mm::heap_admission::current_owner_key() != owner_key {
        drop(recycled);
        return;
    }
    let mut cur = SHARED_OFFSET_POOL_TOTAL.load(Ordering::Acquire);
    loop {
        if cur >= SHARED_OFFSET_POOL_GLOBAL_CAP {
            drop(recycled);
            return;
        }
        match SHARED_OFFSET_POOL_TOTAL.compare_exchange_weak(
            cur,
            cur + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
    SHARED_OFFSET_RECLAIM_REG.call_once(|| {
        mm::heap_admission::register_cache_reclaim_callback(drain_all_recycled_shared_offsets);
        mm::heap_admission::register_owner_cache_drain_callback(
            drain_recycled_shared_offsets_for_owner,
        );
    });
    let slot = &SHARED_OFFSET_POOLS[shared_offset_pool_cpu_idx()];
    if let Some(mut entries) = slot.entries.try_lock() {
        for entry in entries.iter_mut() {
            if entry.is_none() {
                *entry = Some(recycled);
                // lint-fetch-add: allow (bounded per-CPU shared offset pool count <= SHARED_OFFSET_POOL_CAP)
                slot.count.fetch_add(1, Ordering::AcqRel);
                return;
            }
        }
    }
    SHARED_OFFSET_POOL_TOTAL.fetch_sub(1, Ordering::AcqRel);
    drop(recycled);
}

impl SharedFileOffset {
    fn status(&self) -> &AtomicU32 {
        // SAFETY: this strong owner keeps the complete allocation live for the
        // returned borrow; AtomicU32 supplies shared access without aliasing writes.
        unsafe { &self.ptr.as_ref().status }
    }

    #[inline]
    fn ra_state(&self) -> &spin::Mutex<mm::page_cache::FileReadaheadState> {
        // SAFETY: this strong owner keeps the complete allocation live.
        unsafe { &self.ptr.as_ref().ra_state }
    }

    #[inline]
    pub(crate) fn is_unshared(&self) -> bool {
        // SAFETY: this strong owner keeps the allocation live.
        unsafe { self.ptr.as_ref().strong.load(Ordering::Acquire) == 1 }
    }

    fn try_new() -> Result<Self, FsError> {
        let owner_key = mm::heap_admission::current_owner_key();
        if let Some(mut ptr) = try_pop_recycled_shared_offset(owner_key) {
            // SAFETY: uniquely owned recycled allocation with live `charge`.
            unsafe {
                let inner = ptr.as_mut();
                inner.strong.store(1, Ordering::Relaxed);
                inner.weak.store(1, Ordering::Relaxed);
                core::ptr::write(&mut inner.value, ManuallyDrop::new(spin::Mutex::new(0)));
                inner.offset_mirror.store(0, Ordering::Relaxed);
                *inner.ra_state.get_mut() = mm::page_cache::FileReadaheadState::new();
                inner.status.store(0, Ordering::Relaxed);
                inner.has_pending_context.store(false, Ordering::Relaxed);
                inner.writable_mount_guard.store(false, Ordering::Relaxed);
                inner.pos_lock_state.store(0, Ordering::Relaxed);
                inner.flock_owner_id.store(0, Ordering::Relaxed);
                core::ptr::write(&mut inner.owner, ManuallyDrop::new(None));
                core::ptr::write(&mut inner.inode_write_guard, ManuallyDrop::new(None));
                core::ptr::write(&mut inner.open_fd_breadcrumb, ManuallyDrop::new(None));
                core::ptr::write(&mut inner.extra, ManuallyDrop::new(None));
            }
            return Ok(Self { ptr });
        }
        let bytes = allocation_charge_bytes(
            core::mem::size_of::<SharedFileOffsetInner>(),
            core::mem::align_of::<SharedFileOffsetInner>(),
        )
        .map_err(|_| FsError::NoMem)?;
        let reservation = try_reserve_heap(HeapClass::Vfs, bytes).map_err(|_| FsError::NoMem)?;
        let mut inner = Box::try_new(SharedFileOffsetInner {
            strong: AtomicUsize::new(1),
            weak: AtomicUsize::new(1),
            value: ManuallyDrop::new(spin::Mutex::new(0)),
            offset_mirror: AtomicU64::new(0),
            ra_state: spin::Mutex::new(mm::page_cache::FileReadaheadState::new()),
            status: AtomicU32::new(0),
            has_pending_context: core::sync::atomic::AtomicBool::new(false),
            writable_mount_guard: core::sync::atomic::AtomicBool::new(false),
            pos_lock_state: AtomicU8::new(0),
            flock_owner_id: AtomicU64::new(0),
            owner: ManuallyDrop::new(None),
            inode_write_guard: ManuallyDrop::new(None),
            open_fd_breadcrumb: ManuallyDrop::new(None),
            extra: ManuallyDrop::new(None),
            charge: MaybeUninit::uninit(),
        })
        .map_err(|_| FsError::NoMem)?;
        let charge = match reservation.commit() {
            Ok(charge) => charge,
            Err(_) => {
                unsafe {
                    ManuallyDrop::drop(&mut inner.extra);
                    ManuallyDrop::drop(&mut inner.open_fd_breadcrumb);
                    ManuallyDrop::drop(&mut inner.inode_write_guard);
                    ManuallyDrop::drop(&mut inner.owner);
                    ManuallyDrop::drop(&mut inner.value);
                }
                return Err(FsError::NoMem);
            }
        };
        inner.charge.write(charge);
        let ptr = unsafe { NonNull::new_unchecked(Box::into_raw(inner)) };
        Ok(Self { ptr })
    }

    /// Return the unique address of the underlying shared open-file description
    /// (`SharedFileOffsetInner`) for `kcmp(KCMP_FILE)`.
    #[inline]
    pub fn description_identity(&self) -> usize {
        self.ptr.as_ptr() as usize
    }

    /// Initialize open-file-description metadata on a freshly-created unique
    /// `SharedFileOffset` (`strong == 1, weak == 1`) before publication.
    fn init_description(
        &mut self,
        owner: FileLifetime,
        extra: Option<OwnedSharedFileExtra>,
        pre_reserved_writer: Option<crate::path::MountWriterGuard>,
        inode_write_guard: Option<InodeWriteGuard>,
        open_fd_breadcrumb: Option<Arc<OpenFdBreadcrumb>>,
        track_writable_mount: bool,
    ) {
        // SAFETY: `self` is uniquely owned before publication (`strong == 1`).
        unsafe {
            let inner = self.ptr.as_mut();
            debug_assert_eq!(inner.strong.load(Ordering::Relaxed), 1);
            if let Some(guard) = pre_reserved_writer {
                // Reservation was already acquired under `topology::read()` alongside
                // `!mount.is_readonly()`; transfer it into this open file description.
                if track_writable_mount && matches!(owner, FileLifetime::Mount(_)) {
                    guard.consume();
                    inner.writable_mount_guard.store(true, Ordering::Release);
                }
                // Otherwise `guard` drops here and releases the temporary reservation
                // (e.g., `O_RDONLY | O_TRUNC` or special device open).
            } else if track_writable_mount {
                if let FileLifetime::Mount(ref mount) = owner {
                    if mount.try_inc_active_writers().is_ok() {
                        inner.writable_mount_guard.store(true, Ordering::Release);
                    }
                }
            }
            *inner.owner = Some(owner);
            *inner.inode_write_guard = inode_write_guard;
            *inner.open_fd_breadcrumb = open_fd_breadcrumb;
            let has_ctx = extra
                .as_ref()
                .is_some_and(|e| e.as_ref().pending_context.lock().is_some());
            *inner.extra = extra;
            inner.has_pending_context.store(has_ctx, Ordering::Release);
        }
    }

    #[inline]
    fn extra(&self) -> Option<&SharedFileExtra> {
        unsafe { self.ptr.as_ref().extra.as_ref().map(|e| e.as_ref()) }
    }

    #[inline]
    fn owner(&self) -> &FileLifetime {
        // SAFETY: initialized by `init_description` before any `FileHandle`
        // is constructed and kept live by this strong reference.
        unsafe {
            self.ptr
                .as_ref()
                .owner
                .as_ref()
                .expect("FileHandle SharedFileOffset missing FileLifetime owner")
        }
    }

    #[inline]
    fn endpoint_peer(&self) -> Option<&SharedFileOffset> {
        self.extra().and_then(|e| e.endpoint_peer.as_ref())
    }

    #[inline]
    fn root_endpoint_source(&self) -> SharedFileOffset {
        match self.endpoint_peer() {
            Some(peer) => peer.clone(),
            None => self.clone(),
        }
    }

    #[inline]
    fn fifo_end(&self) -> Option<&crate::ramfs::FifoEnd> {
        self.extra().and_then(|e| e.fifo_end.as_ref())
    }

    #[inline]
    fn pty_end(&self) -> Option<&kernel_core::pty::PtyEndpoint> {
        self.extra()
            .and_then(|e| e.pty_end.as_ref())
            .or_else(|| self.endpoint_peer().and_then(|p| p.pty_end()))
    }

    #[inline]
    fn tuntap_end(&self) -> Option<&kernel_core::tuntap::TunTapEndpoint> {
        self.extra()
            .and_then(|e| e.tuntap_end.as_ref())
            .or_else(|| self.endpoint_peer().and_then(|p| p.tuntap_end()))
    }

    #[inline]
    fn fuse_end(&self) -> Option<&kernel_core::fuse_channel::FuseDevEndpoint> {
        self.extra()
            .and_then(|e| e.fuse_end.as_ref())
            .or_else(|| self.endpoint_peer().and_then(|p| p.fuse_end()))
    }

    #[inline]
    fn evdev_end(&self) -> Option<&kernel_core::evdev::EvdevEndpoint> {
        self.extra()
            .and_then(|e| e.evdev_end.as_ref())
            .or_else(|| self.endpoint_peer().and_then(|p| p.evdev_end()))
    }

    #[inline]
    fn fuse_open(&self) -> Option<&kernel_core::fuse_channel::FuseOpenFileState> {
        self.extra().and_then(|e| e.fuse_open.as_ref())
    }

    #[inline]
    fn has_loop_open(&self) -> bool {
        let local = self.extra().is_some_and(|e| e.loop_open.is_some());
        local || self.endpoint_peer().is_some_and(|p| p.has_loop_open())
    }

    #[inline]
    pub(crate) fn has_special_endpoint(&self) -> bool {
        // Regular files, `/dev/fuse` files, and named FIFOs MUST reopen via
        // `inode.open(flags, prepared)` so requested open flags (`O_RDONLY`/`O_WRONLY`/
        // `O_TRUNC`) and independent status flags take effect; only stateful device/
        // PTY/tuntap/evdev/loop endpoints bypass inode reopen.
        let Some(extra) = self.extra() else {
            return false;
        };
        extra.pty_end.is_some()
            || extra.tuntap_end.is_some()
            || extra.fuse_end.is_some()
            || extra.evdev_end.is_some()
            || extra.loop_open.is_some()
            || extra
                .endpoint_peer
                .as_ref()
                .is_some_and(|p| p.has_special_endpoint())
    }

    #[inline]
    pub(crate) fn open_fd_breadcrumb(&self) -> Option<&Arc<OpenFdBreadcrumb>> {
        unsafe { self.ptr.as_ref().open_fd_breadcrumb.as_ref() }
    }

    #[inline]
    pub(crate) fn parent_dir(&self) -> Option<&Arc<dyn Inode>> {
        self.extra().and_then(|e| e.parent_dir.as_ref())
    }

    #[inline]
    pub(crate) fn parent_leaf(&self) -> Option<&str> {
        self.extra()
            .and_then(|e| e.parent_leaf.as_ref())
            .and_then(PinnedLeafName::as_str)
    }

    #[inline]
    fn parent_leaf_raw(&self) -> Option<PinnedLeafName> {
        self.extra().and_then(|e| e.parent_leaf)
    }

    #[inline]
    pub(crate) fn entry_track(&self) -> Option<&crate::devpts::ExternalPtmxLeafTrack> {
        self.extra().and_then(|e| e.entry_track.as_ref())
    }

    #[inline]
    fn has_pending_context(&self) -> bool {
        unsafe {
            self.ptr
                .as_ref()
                .has_pending_context
                .load(Ordering::Acquire)
        }
    }

    #[inline]
    fn assert_finalized(&self, msg: &str) {
        if self.has_pending_context() {
            if let Some(extra) = self.extra() {
                assert!(extra.pending_context.lock().is_none(), "{msg}");
            }
        }
    }

    pub(crate) fn take_pending_context(
        &self,
    ) -> Option<alloc::boxed::Box<crate::context::OperationContext>> {
        let inner = unsafe { self.ptr.as_ref() };
        let ctx = inner
            .extra
            .as_ref()
            .and_then(|e| e.as_ref().pending_context.lock().take());
        inner.has_pending_context.store(false, Ordering::Release);
        ctx
    }

    #[inline]
    pub fn downgrade(&self) -> WeakSharedFileOffset {
        increment_refcount(unsafe { &self.ptr.as_ref().weak }, "shared offset weak");
        WeakSharedFileOffset { ptr: self.ptr }
    }

    #[inline]
    pub fn ptr_eq(this: &Self, other: &Self) -> bool {
        this.ptr == other.ptr
    }

    #[inline]
    pub fn strong_count(&self) -> usize {
        unsafe { self.ptr.as_ref().strong.load(Ordering::Acquire) }
    }

    /// Lock-free snapshot of the current file offset for `/proc/<pid>/fdinfo/<fd>`.
    #[inline]
    pub fn load_lockfree(&self) -> u64 {
        unsafe { self.ptr.as_ref().offset_mirror.load(Ordering::Acquire) }
    }

    /// Acquire the file-offset mutex, returning an RAII guard that publishes the
    /// updated value to `offset_mirror` before releasing the spinlock.
    #[inline]
    pub fn lock(&self) -> SharedFileOffsetGuard<'_> {
        let inner = unsafe { self.ptr.as_ref() };
        let guard = inner.value.lock();
        SharedFileOffsetGuard {
            guard,
            mirror: &inner.offset_mirror,
        }
    }

    #[inline]
    fn pos_lock_state(&self) -> &AtomicU8 {
        unsafe { &self.ptr.as_ref().pos_lock_state }
    }

    #[inline]
    fn pos_wait_key(&self) -> kernel_core::wait_key::WaitKey {
        kernel_core::wait_key::WaitKey::FilePos(self.ptr.as_ptr() as u64)
    }

    /// Try to acquire the sleepable per-OFD `f_pos` lock without blocking.
    /// Used by leaf-safe fast paths running under `FilesTable.lock()`.
    #[inline]
    pub(crate) fn try_lock_pos(&self) -> Option<SharedFilePosGuard<'_>> {
        if self
            .pos_lock_state()
            .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(SharedFilePosGuard { offset: self })
        } else {
            None
        }
    }

    /// Acquire the sleepable per-OFD `f_pos` lock, serializing concurrent
    /// seekable `read`/`write` operations on a shared open file description
    /// without ever holding the `value` spinlock across blocking I/O or
    /// userspace `copyout`.
    #[inline]
    pub(crate) fn lock_pos(&self) -> SharedFilePosGuard<'_> {
        let state = self.pos_lock_state();
        if state
            .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            return SharedFilePosGuard { offset: self };
        }
        self.lock_pos_slow()
    }

    #[cold]
    fn lock_pos_slow(&self) -> SharedFilePosGuard<'_> {
        let state = self.pos_lock_state();
        let wkey = self.pos_wait_key();
        let wait_guard = kernel_core::wait_key::PollWaitGuard::try_acquire(&[wkey]);
        loop {
            if let Some(ref guard) = wait_guard {
                guard.prepare_scan();
            }
            if state.swap(2, Ordering::Acquire) == 0 {
                return SharedFilePosGuard { offset: self };
            }
            if let Some(ref guard) = wait_guard {
                guard.wait_or_yield();
            } else {
                #[cfg(target_os = "none")]
                kernel_core::scheduler_hook::drain_and_force_reschedule();
                #[cfg(not(target_os = "none"))]
                core::hint::spin_loop();
            }
        }
    }

    /// Execute `f` against the mutable file offset.
    ///
    /// Fast path for callers already holding the owning `FilesTable` lock: when
    /// `strong == 1 && weak == 1` (no other `FileHandle`, `OwnedDirectRw`, or
    /// `WeakSharedFileOffset` exists anywhere), no concurrent thread can access
    /// `value`, so we skip `spin::Mutex::lock()` (`LOCK CMPXCHG`).
    #[inline]
    pub fn with_offset_mut<R>(&self, f: impl FnOnce(&mut u64) -> R) -> R {
        let unique = {
            let inner = unsafe { self.ptr.as_ref() };
            inner.strong.load(Ordering::Acquire) == 1 && inner.weak.load(Ordering::Acquire) == 1
        };
        if unique {
            // SAFETY: caller holds exclusive access to the sole `FileHandle`
            // (under `FilesTable` lock), and `strong == 1 && weak == 1` proves
            // no other strong or weak handle exists to contend on `value`.
            let (val, mirror) = unsafe {
                let value_ptr = core::ptr::addr_of_mut!((*self.ptr.as_ptr()).value);
                ((*value_ptr).get_mut(), &self.ptr.as_ref().offset_mirror)
            };
            let ret = f(val);
            mirror.store(*val, Ordering::Release);
            return ret;
        }
        let mut guard = self.lock();
        f(&mut guard)
    }

    #[inline]
    pub fn weak_count(&self) -> usize {
        let inner = unsafe { self.ptr.as_ref() };
        let implicit = usize::from(inner.strong.load(Ordering::Acquire) != 0);
        inner.weak.load(Ordering::Acquire).saturating_sub(implicit)
    }

    /// Read the BSD `flock(2)` owner ID without allocating one (`0` if never locked).
    #[inline]
    pub fn flock_owner_id(&self) -> u64 {
        unsafe { self.ptr.as_ref().flock_owner_id.load(Ordering::Acquire) }
    }

    /// Lazily assign and return the unique BSD `flock(2)` owner ID for this
    /// open file description (shared across all `dup*`/`fork`/`clone` copies).
    pub fn get_or_init_flock_owner_id(&self) -> Result<u64, SyscallError> {
        let slot = unsafe { &self.ptr.as_ref().flock_owner_id };
        let existing = slot.load(Ordering::Acquire);
        if existing != 0 {
            return Ok(existing);
        }
        let fresh = crate::flock::alloc_owner_id()?;
        match slot.compare_exchange(0, fresh, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => Ok(fresh),
            Err(winner) => Ok(winner),
        }
    }
}

impl Clone for SharedFileOffset {
    fn clone(&self) -> Self {
        increment_refcount(unsafe { &self.ptr.as_ref().strong }, "shared offset strong");
        Self { ptr: self.ptr }
    }
}

impl Deref for SharedFileOffset {
    type Target = spin::Mutex<u64>;

    fn deref(&self) -> &Self::Target {
        unsafe { &*(&self.ptr.as_ref().value as *const ManuallyDrop<_> as *const spin::Mutex<u64>) }
    }
}

/// RAII guard for [`SharedFileOffset::lock`] that mirrors the latest offset to
/// the lock-free `offset_mirror` atomic before dropping the underlying spinlock.
pub struct SharedFileOffsetGuard<'a> {
    guard: spin::MutexGuard<'a, u64>,
    mirror: &'a AtomicU64,
}

/// RAII guard for the sleepable per-OFD `f_pos` mutex.
pub(crate) struct SharedFilePosGuard<'a> {
    offset: &'a SharedFileOffset,
}

/// Sleepable per-inode mutual exclusion lock (4 bytes, allocation-free) used
/// by blocking filesystems (`FuseInode`, `VirtioFsNodeState`) to serialize
/// concurrent `O_APPEND` `stat() + rlimit_clamp + write_at()` sequences
/// atomically without holding a spinlock across blocking daemon RPCs.
pub(crate) struct SleepableInodeLock(AtomicU32);

pub(crate) struct SleepableInodeLockGuard<'a> {
    lock: &'a SleepableInodeLock,
}

impl SleepableInodeLock {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self(AtomicU32::new(0))
    }

    #[inline]
    fn wait_key(&self) -> kernel_core::wait_key::WaitKey {
        kernel_core::wait_key::WaitKey::FilePos(&self.0 as *const AtomicU32 as u64)
    }

    #[inline]
    pub(crate) fn lock(&self) -> SleepableInodeLockGuard<'_> {
        if self
            .0
            .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            return SleepableInodeLockGuard { lock: self };
        }
        self.lock_slow()
    }

    #[cold]
    fn lock_slow(&self) -> SleepableInodeLockGuard<'_> {
        let wkey = self.wait_key();
        let wait_guard = kernel_core::wait_key::PollWaitGuard::try_acquire(&[wkey]);
        loop {
            if let Some(ref guard) = wait_guard {
                guard.prepare_scan();
            }
            if self.0.swap(2, Ordering::Acquire) == 0 {
                return SleepableInodeLockGuard { lock: self };
            }
            if let Some(ref guard) = wait_guard {
                guard.wait_or_yield();
            } else {
                #[cfg(target_os = "none")]
                kernel_core::scheduler_hook::drain_and_force_reschedule();
                #[cfg(not(target_os = "none"))]
                core::hint::spin_loop();
            }
        }
    }
}

impl Drop for SleepableInodeLockGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.lock.0.swap(0, Ordering::Release) == 2 {
            kernel_core::wait_key::notify_wait_key(self.lock.wait_key());
        }
    }
}

impl Drop for SharedFilePosGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.offset.pos_lock_state().swap(0, Ordering::Release) == 2 {
            kernel_core::wait_key::notify_wait_key(self.offset.pos_wait_key());
        }
    }
}

/// Return `true` when `inode` is a regular file with `S_ISUID` (`0o4000`) or
/// executable `S_ISGID` (`0o2000 | 0o0010`) bits that must be stripped upon
/// unprivileged modification (matching Linux `should_remove_suid`).
#[inline]
pub(crate) fn inode_has_setid_bits(inode: &dyn Inode) -> bool {
    if !inode.is_file() {
        return false;
    }
    let Ok(dac) = inode.dac_meta() else {
        return false;
    };
    (dac.perm & 0o4000) != 0 || ((dac.perm & 0o2000) != 0 && (dac.perm & 0o0010) != 0)
}

/// Strip `S_ISUID` (and `S_ISGID` when group-exec `0o0010` is set) on a regular
/// file after a data/size modification when the caller does not hold root
/// `CAP_FSETID` (matching Linux `file_remove_privs`).
///
/// MUST NOT be called while holding `TOPOLOGY`, `FilesTable.lock()`, or
/// `SharedFileOffset.lock()`.
pub(crate) fn maybe_clear_setid_on_modify_with_cap(inode: &Arc<dyn Inode>, has_cap_fsetid: bool) {
    if has_cap_fsetid || !inode_has_setid_bits(inode.as_ref()) {
        return;
    }
    if crate::fuse::is_fuse_inode(inode.as_ref()) {
        let Ok(dac) = inode.dac_meta() else {
            return;
        };
        let mut new_perm = dac.perm;
        if (dac.perm & 0o4000) != 0 {
            new_perm &= !0o4000;
        }
        if (dac.perm & 0o2000) != 0 && (dac.perm & 0o0010) != 0 {
            new_perm &= !0o2000;
        }
        if new_perm == dac.perm {
            return;
        }
        let unlocked = crate::topology::unlocked_for_userspace_fs();
        let mutation = unlocked.setup(dac.uid, dac.gid);
        let attr = crate::types::SetAttr {
            mode: Some(new_perm),
            ..Default::default()
        };
        let _ = inode.setattr(&attr, &mutation);
        crate::topology::notify_unlocked_mutation();
        return;
    }
    if inode.is_disk_backed() {
        let _disk_guard = crate::topology::lock_disk_inode_metadata(inode.fs_id(), inode.ino());
        let Ok(dac) = inode.dac_meta() else {
            return;
        };
        let mut new_perm = dac.perm;
        if (dac.perm & 0o4000) != 0 {
            new_perm &= !0o4000;
        }
        if (dac.perm & 0o2000) != 0 && (dac.perm & 0o0010) != 0 {
            new_perm &= !0o2000;
        }
        if new_perm == dac.perm {
            return;
        }
        let unlocked = crate::topology::unlocked_for_userspace_fs();
        let mutation = unlocked.setup(dac.uid, dac.gid);
        let attr = crate::types::SetAttr {
            mode: Some(new_perm),
            ..Default::default()
        };
        let _ = inode.setattr(&attr, &mutation);
        crate::topology::notify_unlocked_metadata_mutation(false);
        return;
    }
    let mut topology = crate::topology::write_inode_metadata();
    if inode.as_any().is::<crate::overlayfs::OverlayInode>() {
        topology.mark_structural();
    }
    let Ok(dac) = inode.dac_meta() else {
        return;
    };
    let mut new_perm = dac.perm;
    if (dac.perm & 0o4000) != 0 {
        new_perm &= !0o4000;
    }
    if (dac.perm & 0o2000) != 0 && (dac.perm & 0o0010) != 0 {
        new_perm &= !0o2000;
    }
    if new_perm == dac.perm {
        return;
    }
    let mutation = topology.setup(dac.uid, dac.gid);
    let attr = crate::types::SetAttr {
        mode: Some(new_perm),
        ..Default::default()
    };
    let _ = inode.setattr(&attr, &mutation);
}

/// Convenience wrapper for write/pwrite paths that resolves `CAP_FSETID` only
/// on the rare slow path where `inode_has_setid_bits` is true.
#[inline]
pub(crate) fn maybe_clear_setid_on_modify(inode: &Arc<dyn Inode>) {
    if !inode_has_setid_bits(inode.as_ref()) {
        return;
    }
    const CAP_FSETID: u32 = 4;
    let has_cap_fsetid = crate::context::OperationContext::current()
        .ok()
        .is_some_and(|ctx| ctx.has_root_cap(CAP_FSETID));
    maybe_clear_setid_on_modify_with_cap(inode, has_cap_fsetid);
}

impl Deref for SharedFileOffsetGuard<'_> {
    type Target = u64;

    #[inline]
    fn deref(&self) -> &u64 {
        &self.guard
    }
}

impl core::ops::DerefMut for SharedFileOffsetGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut u64 {
        &mut self.guard
    }
}

impl Drop for SharedFileOffsetGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.mirror.store(*self.guard, Ordering::Release);
    }
}

impl core::fmt::Debug for SharedFileOffset {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SharedFileOffset")
            .field("strong", &self.strong_count())
            .field("weak", &self.weak_count())
            .finish_non_exhaustive()
    }
}

impl Drop for SharedFileOffset {
    fn drop(&mut self) {
        let inner = unsafe { self.ptr.as_ref() };
        if inner.strong.fetch_sub(1, Ordering::Release) != 1 {
            return;
        }
        fence(Ordering::Acquire);
        if inner.flock_owner_id.load(Ordering::Acquire) != 0 {
            let owner_id = inner.flock_owner_id.swap(0, Ordering::AcqRel);
            if owner_id != 0 {
                crate::flock::release_owner(owner_id);
                crate::posix_lock::release_ofd_owner(owner_id);
                crate::lease::release_leases_for_owner(owner_id);
            }
        }
        // SAFETY: `strong` just transitioned 1 -> 0 with Release/Acquire
        // synchronization, so no other strong handle exists. Live
        // `WeakSharedFileOffset` handles may concurrently read `strong`/`weak`
        // via shared references, so we MUST NOT construct `&mut SharedFileOffsetInner`
        // (which would assert `noalias` over the whole struct); project each
        // payload field directly from the raw pointer, matching `Arc::drop_slow`.
        unsafe {
            let raw = self.ptr.as_ptr();
            if (*raw).writable_mount_guard.swap(false, Ordering::AcqRel) {
                if let Some(FileLifetime::Mount(ref mount)) = *(*raw).owner {
                    mount.dec_active_writers();
                }
            }
            if (*raw).extra.is_some() {
                ManuallyDrop::drop(&mut *core::ptr::addr_of_mut!((*raw).extra));
            }
            if (*raw).open_fd_breadcrumb.is_some() {
                ManuallyDrop::drop(&mut *core::ptr::addr_of_mut!((*raw).open_fd_breadcrumb));
            }
            if (*raw).inode_write_guard.is_some() {
                ManuallyDrop::drop(&mut *core::ptr::addr_of_mut!((*raw).inode_write_guard));
            }
            ManuallyDrop::drop(&mut *core::ptr::addr_of_mut!((*raw).owner));
            ManuallyDrop::drop(&mut *core::ptr::addr_of_mut!((*raw).value));
        }
        release_shared_offset_weak(self.ptr);
    }
}

impl WeakSharedFileOffset {
    pub fn upgrade(&self) -> Option<SharedFileOffset> {
        let strong = unsafe { &self.ptr.as_ref().strong };
        let mut current = strong.load(Ordering::Acquire);
        loop {
            if current == 0 {
                return None;
            }
            if current >= MAX_SHARED_OFFSET_REFS {
                panic!("shared offset strong reference count overflow");
            }
            match strong.compare_exchange_weak(
                current,
                current + 1,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(SharedFileOffset { ptr: self.ptr }),
                Err(observed) => current = observed,
            }
        }
    }

    #[inline]
    pub fn ptr_eq(this: &Self, other: &Self) -> bool {
        this.ptr == other.ptr
    }
}

impl Clone for WeakSharedFileOffset {
    fn clone(&self) -> Self {
        increment_refcount(unsafe { &self.ptr.as_ref().weak }, "shared offset weak");
        Self { ptr: self.ptr }
    }
}

impl core::fmt::Debug for WeakSharedFileOffset {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let inner = unsafe { self.ptr.as_ref() };
        f.debug_struct("WeakSharedFileOffset")
            .field("strong", &inner.strong.load(Ordering::Acquire))
            .field("weak_total", &inner.weak.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

impl Drop for WeakSharedFileOffset {
    fn drop(&mut self) {
        release_shared_offset_weak(self.ptr);
    }
}

#[inline(always)]
fn increment_refcount(counter: &AtomicUsize, kind: &'static str) {
    // lint-fetch-add: allow (bounded refcount <= MAX_SHARED_OFFSET_REFS; panics on overflow)
    let prev = counter.fetch_add(1, Ordering::Relaxed);
    if prev == 0 || prev >= MAX_SHARED_OFFSET_REFS {
        panic!("{kind} reference count overflow or resurrection");
    }
}

fn release_shared_offset_weak(ptr: NonNull<SharedFileOffsetInner>) {
    let inner = unsafe { ptr.as_ref() };
    if inner.weak.fetch_sub(1, Ordering::Release) != 1 {
        return;
    }
    fence(Ordering::Acquire);
    try_push_recycled_shared_offset(ptr);
}

/// Binding resolved during `Vfs::open` for external `/dev/ptmx` (5:2) nodes,
/// directing PTY allocation to the sibling `pts` `devpts` mount in the caller's
/// mount namespace (Linux 4.7+ `devpts_mntget()` semantics).
pub(crate) enum DevPtsOpenBinding {
    /// Not opened via `Vfs::open` (e.g., direct unit-test `Inode::open` call);
    /// fails closed with `ENODEV` for external `ptmx` nodes.
    Unbound,
    /// Sibling `pts` resolved to this specific `DevPtsFs` instance from `(parent_mount, parent_inode)`.
    Instance {
        fs: Arc<crate::devpts::DevPtsFs>,
        parent_mount: crate::path::MountIdentityRef,
        parent_inode: Arc<dyn Inode>,
        ptmx_inode: Option<Arc<dyn Inode>>,
        ptmx_track: Option<crate::devpts::ExternalPtmxLeafTrack>,
        bind_mount: Option<(crate::path::MountIdentityRef, u64)>,
    },
    /// Single-file bind mount of `<devpts>/ptmx`: allocation still uses the bound
    /// `DevPtsFs` instance itself (Linux `devpts_acquire()`), while `TIOCGPTPEER`
    /// revalidates sibling `"pts"` under `(parent_mount, parent_inode)` against it.
    SingleFileParent {
        parent_mount: crate::path::MountIdentityRef,
        parent_inode: Arc<dyn Inode>,
        bind_mount: crate::path::MountIdentityRef,
        covered_ino: u64,
        covered_track: crate::devpts::ExternalPtmxLeafTrack,
    },
    /// Opened via `Vfs::open`, but sibling `pts` lookup/validation failed with this error
    /// (`ENOENT` when missing, `ENODEV` when unsuitable/swapped/unbound).
    Error(FsError),
}

/// Fully allocated open-file-description storage.
///
/// Construct this before path lookup/create. `finalize` performs no allocation,
/// so O_CREAT/O_TRUNC cannot become visible and then fail solely because the fd
/// object or shared offset could not be allocated.
pub struct PreparedFileHandle {
    descriptor: PreparedFileDescriptor<FileHandle>,
    offset: SharedFileOffset,
    owner: Option<FileLifetime>,
    extra: Option<OwnedSharedFileExtra>,
    writer_guard: Option<crate::path::MountWriterGuard>,
    inode_write_guard: Option<InodeWriteGuard>,
    open_fd_breadcrumb: Option<Arc<OpenFdBreadcrumb>>,
    devpts_binding: DevPtsOpenBinding,
    landlock_allow_truncate: bool,
}

#[derive(Clone)]
enum FileLifetime {
    Filesystem(Arc<dyn FileSystem>),
    Mount(Arc<crate::path::Mount>),
}

impl FileLifetime {
    fn fs_id(&self) -> u64 {
        match self {
            Self::Filesystem(fs) => fs.fs_id(),
            Self::Mount(mount) => mount.fs.fs_id(),
        }
    }

    fn filesystem(&self) -> &Arc<dyn FileSystem> {
        match self {
            Self::Filesystem(fs) => fs,
            Self::Mount(mount) => &mount.fs,
        }
    }
}

impl PreparedFileHandle {
    pub fn try_new() -> Result<Self, FsError> {
        let descriptor = FileDescriptor::try_prepare(HeapClass::Vfs).map_err(|_| FsError::NoMem)?;
        let offset = SharedFileOffset::try_new()?;
        Ok(Self {
            descriptor,
            offset,
            owner: None,
            extra: None,
            writer_guard: None,
            inode_write_guard: None,
            open_fd_breadcrumb: None,
            devpts_binding: DevPtsOpenBinding::Unbound,
            landlock_allow_truncate: true,
        })
    }

    fn ensure_extra(&mut self) -> Result<&mut SharedFileExtra, FsError> {
        if self.extra.is_none() {
            self.extra = Some(OwnedSharedFileExtra::try_new()?);
        }
        Ok(self
            .extra
            .as_mut()
            .expect("extra just initialized")
            .as_mut())
    }

    /// Pre-allocate the cold `SharedFileExtra` storage before an open mutates
    /// externally visible filesystem or device state (such as `O_CREAT` inode
    /// creation, PTY slave open, FIFO open, or FUSE daemon open).
    pub(crate) fn try_reserve_extra_in_place(&mut self) -> Result<(), FsError> {
        let _ = self.ensure_extra()?;
        Ok(())
    }

    pub(crate) fn try_reserve_extra(mut self) -> Result<Self, FsError> {
        self.try_reserve_extra_in_place()?;
        Ok(self)
    }

    pub(crate) fn set_landlock_allow_truncate(&mut self, allow: bool) {
        self.landlock_allow_truncate = allow;
    }

    pub(crate) fn with_landlock_allow_truncate(mut self, allow: bool) -> Self {
        self.set_landlock_allow_truncate(allow);
        self
    }

    pub(crate) fn try_set_parent_dir(
        &mut self,
        parent_dir: Option<Arc<dyn Inode>>,
    ) -> Result<(), FsError> {
        if let Some(dir) = parent_dir {
            self.ensure_extra()?.parent_dir = Some(dir);
        }
        Ok(())
    }

    pub(crate) fn try_with_parent_dir(
        mut self,
        parent_dir: Option<Arc<dyn Inode>>,
    ) -> Result<Self, FsError> {
        self.try_set_parent_dir(parent_dir)?;
        Ok(self)
    }

    pub(crate) fn try_set_parent_leaf(
        &mut self,
        leaf: Option<&PinnedLeafName>,
    ) -> Result<(), FsError> {
        if let Some(&leaf) = leaf {
            self.ensure_extra()?.parent_leaf = Some(leaf);
        }
        Ok(())
    }

    pub(crate) fn try_with_parent_leaf(
        mut self,
        leaf: Option<PinnedLeafName>,
    ) -> Result<Self, FsError> {
        self.try_set_parent_leaf(leaf.as_ref())?;
        Ok(self)
    }

    pub(crate) fn try_set_entry_track(
        &mut self,
        track: Option<crate::devpts::ExternalPtmxLeafTrack>,
    ) -> Result<(), FsError> {
        if let Some(track) = track {
            self.ensure_extra()?.entry_track = Some(track);
        }
        Ok(())
    }

    pub(crate) fn try_with_entry_track(
        mut self,
        track: Option<crate::devpts::ExternalPtmxLeafTrack>,
    ) -> Result<Self, FsError> {
        self.try_set_entry_track(track)?;
        Ok(self)
    }

    pub(crate) fn set_open_fd_breadcrumb(&mut self, bc: Option<Arc<OpenFdBreadcrumb>>) {
        self.open_fd_breadcrumb = bc;
    }

    pub(crate) fn with_open_fd_breadcrumb(mut self, bc: Option<Arc<OpenFdBreadcrumb>>) -> Self {
        self.open_fd_breadcrumb = bc;
        self
    }

    pub(crate) fn set_writer_guard(&mut self, writer_guard: Option<crate::path::MountWriterGuard>) {
        self.writer_guard = writer_guard;
    }

    pub(crate) fn with_writer_guard(
        mut self,
        writer_guard: Option<crate::path::MountWriterGuard>,
    ) -> Self {
        self.set_writer_guard(writer_guard);
        self
    }

    pub(crate) fn with_inode_write_guard(
        mut self,
        inode_write_guard: Option<InodeWriteGuard>,
    ) -> Self {
        self.inode_write_guard = inode_write_guard;
        self
    }

    pub(crate) fn set_devpts_binding(&mut self, binding: DevPtsOpenBinding) {
        self.devpts_binding = binding;
    }

    pub(crate) fn with_devpts_binding(mut self, binding: DevPtsOpenBinding) -> Self {
        self.set_devpts_binding(binding);
        self
    }

    pub(crate) fn take_devpts_binding(&mut self) -> DevPtsOpenBinding {
        core::mem::replace(&mut self.devpts_binding, DevPtsOpenBinding::Unbound)
    }

    pub(crate) fn bound_mount(&self) -> Option<Arc<crate::path::Mount>> {
        match self.owner.as_ref() {
            Some(FileLifetime::Mount(mount)) => Some(Arc::clone(mount)),
            _ => None,
        }
    }

    pub fn bind_filesystem(mut self, filesystem: Arc<dyn FileSystem>) -> Self {
        self.owner = Some(FileLifetime::Filesystem(filesystem));
        self
    }

    pub(crate) fn try_bind_path_in_place(
        &mut self,
        path: &crate::path::ResolvedPath,
        context: crate::context::OperationContext,
    ) -> Result<(), FsError> {
        let boxed = alloc::boxed::Box::try_new(context).map_err(|_| FsError::NoMem)?;
        *self.ensure_extra()?.pending_context.get_mut() = Some(boxed);
        self.owner = Some(FileLifetime::Mount(path.mount.clone()));
        Ok(())
    }

    pub(crate) fn try_bind_path(
        mut self,
        path: &crate::path::ResolvedPath,
        context: crate::context::OperationContext,
    ) -> Result<Self, FsError> {
        self.try_bind_path_in_place(path, context)?;
        Ok(self)
    }

    pub(crate) fn try_bind_mount_owned(
        mut self,
        mount: Arc<crate::path::Mount>,
        context: crate::context::OperationContext,
    ) -> Result<Self, FsError> {
        let boxed = alloc::boxed::Box::try_new(context).map_err(|_| FsError::NoMem)?;
        *self.ensure_extra()?.pending_context.get_mut() = Some(boxed);
        self.owner = Some(FileLifetime::Mount(mount));
        Ok(self)
    }

    pub(crate) fn bind_mount_only(mut self, path: &crate::path::ResolvedPath) -> Self {
        self.owner = Some(FileLifetime::Mount(path.mount.clone()));
        if let Some(extra) = self.extra.as_mut() {
            *extra.as_mut().pending_context.get_mut() = None;
        }
        self
    }

    pub(crate) fn bind_mount_only_owned_in_place(&mut self, mount: Arc<crate::path::Mount>) {
        self.owner = Some(FileLifetime::Mount(mount));
        if let Some(extra) = self.extra.as_mut() {
            *extra.as_mut().pending_context.get_mut() = None;
        }
    }

    pub(crate) fn bind_mount_only_owned(mut self, mount: Arc<crate::path::Mount>) -> Self {
        self.bind_mount_only_owned_in_place(mount);
        self
    }

    /// Rebind a `PreparedFileHandle` from `/dev/fd/<N>` onto the target `FileHandle`'s
    /// owning filesystem/mount while authorizing the fresh open (current DAC, Landlock
    /// open + truncate policy, and LSM open hook) against the pinned target inode and
    /// acquiring a writable-mount guard on the target mount when needed.
    pub(crate) fn rebind_from_handle(
        mut self,
        src: &FileHandle,
        flags: OpenFlags,
    ) -> Result<Self, FsError> {
        let owner = src.offset.owner().clone();
        // Preserve any Landlock truncate restriction already on `src`, AND re-check
        // the current task's DAC, Landlock (open + truncate), and LSM policies against
        // the pinned target inode/hierarchy (not the synthetic `/dev/fd` alias).
        let mut allow_truncate = self.landlock_allow_truncate && src.landlock_allows_truncate();
        if let Some(ref extra) = self.extra {
            if let Some(ref ctx) = *extra.as_ref().pending_context.lock() {
                let target_stat = src.inode.stat()?;
                if flags.is_directory() && !target_stat.mode.is_dir() {
                    return Err(FsError::NotDir);
                }
                if target_stat.mode.is_dir() && flags.is_writable() {
                    return Err(FsError::IsDir);
                }
                if !flags.is_path()
                    && !ctx.permits(
                        &target_stat,
                        flags.is_readable(),
                        flags.is_writable(),
                        false,
                    )
                {
                    return Err(FsError::PermDenied);
                }
                if let Some(ref domain) = ctx.landlock_domain {
                    if domain.has_fs_restrictions() {
                        let open_access = crate::manager::Vfs::landlock_open_access(
                            flags,
                            target_stat.mode.is_dir(),
                        );
                        if open_access != 0 {
                            let open_allowed = match &owner {
                                FileLifetime::Mount(mount) => crate::manager::VFS
                                    .landlock_allows_target_access(
                                        ctx,
                                        mount,
                                        &src.inode,
                                        src.offset.parent_dir(),
                                        open_access,
                                    ),
                                FileLifetime::Filesystem(_) => {
                                    let mut eval = domain.fs_evaluator();
                                    if let Some(gen) = src.inode.landlock_generation() {
                                        eval.visit_ancestor(
                                            src.inode.fs_id(),
                                            src.inode.ino(),
                                            gen,
                                        );
                                    }
                                    eval.permits(open_access)
                                }
                            };
                            if !open_allowed {
                                return Err(FsError::PermDenied);
                            }
                        }
                        if allow_truncate {
                            allow_truncate = match &owner {
                                FileLifetime::Mount(mount) => crate::manager::VFS
                                    .landlock_allows_target_access(
                                        ctx,
                                        mount,
                                        &src.inode,
                                        src.offset.parent_dir(),
                                        kernel_core::syscall::LANDLOCK_ACCESS_FS_TRUNCATE,
                                    ),
                                FileLifetime::Filesystem(_) => {
                                    let mut eval = domain.fs_evaluator();
                                    if let Some(gen) = src.inode.landlock_generation() {
                                        eval.visit_ancestor(
                                            src.inode.fs_id(),
                                            src.inode.ino(),
                                            gen,
                                        );
                                    }
                                    eval.permits(kernel_core::syscall::LANDLOCK_ACCESS_FS_TRUNCATE)
                                }
                            };
                        }
                    }
                }
                lsm::hook_file_open(
                    &ctx.subject,
                    target_stat.ino,
                    lsm::OpenFlags(flags.0),
                    &lsm::FileCtx::new(target_stat.ino, target_stat.mode.to_raw(), 0),
                )
                .map_err(|_| FsError::PermDenied)?;
            }
        }
        self.landlock_allow_truncate = allow_truncate;
        if flags.is_truncate() && flags.is_writable() && !allow_truncate {
            return Err(FsError::PermDenied);
        }
        if !(flags.is_truncate() && flags.is_writable()) {
            if let Some(ref mut extra) = self.extra {
                *extra.as_mut().pending_context.get_mut() = None;
            }
        }
        self.writer_guard = None;
        if flags.is_writable() && !flags.is_path() && !src.is_special_cached() {
            if let FileLifetime::Mount(ref mount) = owner {
                self.writer_guard = Some(crate::path::MountWriterGuard::try_acquire(mount)?);
            }
        }
        self.owner = Some(owner);
        self.open_fd_breadcrumb = src.offset.open_fd_breadcrumb().cloned();
        if let Some(parent) = src.offset.parent_dir().cloned() {
            let extra = self.ensure_extra()?;
            extra.parent_dir = Some(parent);
            extra.parent_leaf = src.offset.parent_leaf_raw();
        } else if let Some(ref mut extra) = self.extra {
            extra.as_mut().parent_dir = None;
            extra.as_mut().parent_leaf = None;
        }
        Ok(self)
    }

    pub fn finalize(
        self,
        inode: Arc<dyn Inode>,
        flags: OpenFlags,
        seekable: bool,
    ) -> FileDescriptor {
        self.finalize_inner(inode, flags, seekable)
    }

    /// Finalize a `/dev/fd/<N>` reopen of a special-endpoint `FileHandle` (PTY,
    /// tun/tap, `/dev/fuse`, evdev, loop) using `self`'s own fresh `SharedFileOffset`
    /// so mutable status flags (`O_NONBLOCK`, `F_SETFL`) are independent of `src`
    /// while `src`'s endpoint lifetime stays retained.
    pub(crate) fn finalize_reopened_special(
        mut self,
        src: &FileHandle,
        flags: OpenFlags,
    ) -> Result<FileDescriptor, FsError> {
        src.offset
            .assert_finalized("unfinalized file handle reopened via /dev/fd");
        self.ensure_extra()?.endpoint_peer = Some(src.offset.root_endpoint_source());
        Ok(self.finalize_inner(Arc::clone(&src.inode), flags, src.seekable))
    }

    pub(crate) fn finalize_fifo(
        mut self,
        inode: Arc<dyn Inode>,
        flags: OpenFlags,
        fifo_end: crate::ramfs::FifoEnd,
    ) -> Result<FileDescriptor, FsError> {
        self.ensure_extra()?.fifo_end = Some(fifo_end);
        Ok(self.finalize_inner(inode, flags, false))
    }

    pub(crate) fn finalize_pty(
        mut self,
        inode: Arc<dyn Inode>,
        flags: OpenFlags,
        pty_end: kernel_core::pty::PtyEndpoint,
    ) -> Result<FileDescriptor, FsError> {
        self.ensure_extra()?.pty_end = Some(pty_end);
        Ok(self.finalize_inner(inode, flags, false))
    }

    pub(crate) fn finalize_tuntap(
        mut self,
        inode: Arc<dyn Inode>,
        flags: OpenFlags,
        tuntap_end: kernel_core::tuntap::TunTapEndpoint,
    ) -> Result<FileDescriptor, FsError> {
        self.ensure_extra()?.tuntap_end = Some(tuntap_end);
        Ok(self.finalize_inner(inode, flags, false))
    }

    pub(crate) fn finalize_fuse_dev(
        mut self,
        inode: Arc<dyn Inode>,
        flags: OpenFlags,
        fuse_end: kernel_core::fuse_channel::FuseDevEndpoint,
    ) -> Result<FileDescriptor, FsError> {
        self.ensure_extra()?.fuse_end = Some(fuse_end);
        Ok(self.finalize_inner(inode, flags, false))
    }

    pub(crate) fn finalize_evdev(
        mut self,
        inode: Arc<dyn Inode>,
        flags: OpenFlags,
        evdev_end: kernel_core::evdev::EvdevEndpoint,
    ) -> Result<FileDescriptor, FsError> {
        self.ensure_extra()?.evdev_end = Some(evdev_end);
        Ok(self.finalize_inner(inode, flags, false))
    }

    pub(crate) fn finalize_fuse_file(
        mut self,
        inode: Arc<dyn Inode>,
        flags: OpenFlags,
        seekable: bool,
        fuse_open: kernel_core::fuse_channel::FuseOpenFileState,
    ) -> Result<FileDescriptor, FsError> {
        let extra = self.ensure_extra()?;
        extra.fuse_open = Some(fuse_open);
        extra.fuse_inode_pin = Some(Arc::clone(&inode));
        Ok(self.finalize_inner(inode, flags, seekable))
    }

    pub(crate) fn finalize_loop_dev(
        mut self,
        inode: Arc<dyn Inode>,
        flags: OpenFlags,
        loop_open: crate::loopdev::LoopOpenGuard,
    ) -> Result<FileDescriptor, FsError> {
        self.ensure_extra()?.loop_open = Some(loop_open);
        Ok(self.finalize_inner(inode, flags, true))
    }

    fn finalize_inner(
        mut self,
        inode: Arc<dyn Inode>,
        flags: OpenFlags,
        seekable: bool,
    ) -> FileDescriptor {
        let owner = self
            .owner
            .expect("direct inode open must supply its filesystem owner");
        assert_eq!(
            owner.fs_id(),
            inode.fs_id(),
            "open lifetime owner/inode identity mismatch"
        );
        // Initialize in the already allocated shared owner. Finalization
        // must remain infallible after path creation/truncation is committed.
        self.offset
            .status()
            .store(flags.0 & FILE_STATUS_MUTABLE, Ordering::Relaxed);
        let is_dir = inode.is_dir();
        let (has_special_extra, has_fuse_open) = match self.extra.as_ref() {
            Some(e) => {
                let er = e.as_ref();
                let special = er.endpoint_peer.is_some()
                    || er.fifo_end.is_some()
                    || er.pty_end.is_some()
                    || er.tuntap_end.is_some()
                    || er.fuse_end.is_some()
                    || er.evdev_end.is_some();
                (special, er.fuse_open.is_some())
            }
            None => (false, false),
        };
        let is_special = has_special_extra
            || (!inode.is_file()
                && !is_dir
                && matches!(
                    inode.open_stat().map(|s| s.file_type),
                    Ok(crate::types::FileType::CharDevice
                        | crate::types::FileType::BlockDevice
                        | crate::types::FileType::Fifo
                        | crate::types::FileType::Socket)
                ));
        let fsync_is_noop_ramfs = !flags.is_path()
            && !has_special_extra
            && !has_fuse_open
            && owner.filesystem().is_volatile_noop_fsync()
            && inode.is_fsync_eligible();
        let leaf_safe = inode.stat_is_leaf_safe();
        let enforces_rlimit_fsize = owner.filesystem().enforces_rlimit_fsize();
        // Special files (e.g. /dev/null on a read-only devfs) neither fail
        // writes with EROFS nor hold mount writer reservations against RO remount.
        let track_writable_mount = flags.is_writable() && !flags.is_path() && !is_special;
        self.offset.init_description(
            owner,
            self.extra,
            self.writer_guard,
            self.inode_write_guard,
            self.open_fd_breadcrumb,
            track_writable_mount,
        );
        let mut cached_bits = 0u8;
        if is_dir {
            cached_bits |= FILE_HANDLE_BIT_IS_DIR;
        }
        if fsync_is_noop_ramfs {
            cached_bits |= FILE_HANDLE_BIT_FSYNC_NOOP_RAMFS;
        }
        if is_special {
            cached_bits |= FILE_HANDLE_BIT_IS_SPECIAL;
        }
        if leaf_safe {
            cached_bits |= FILE_HANDLE_BIT_LEAF_SAFE;
        }
        if !self.landlock_allow_truncate {
            cached_bits |= FILE_HANDLE_BIT_LANDLOCK_NO_TRUNCATE;
        }
        if enforces_rlimit_fsize {
            cached_bits |= FILE_HANDLE_BIT_ENFORCES_RLIMIT_FSIZE;
        }
        self.descriptor.finalize(FileHandle {
            inode,
            offset: self.offset,
            cap_id: core::sync::atomic::AtomicU64::new(0), // U.S2 SLICE-3B: born uninitialized; set at install
            flags,
            seekable,
            cached_bits,
        })
    }
}

const FILE_HANDLE_BIT_IS_DIR: u8 = 1 << 0;
const FILE_HANDLE_BIT_FSYNC_NOOP_RAMFS: u8 = 1 << 1;
const FILE_HANDLE_BIT_IS_SPECIAL: u8 = 1 << 2;
const FILE_HANDLE_BIT_LEAF_SAFE: u8 = 1 << 3;
const FILE_HANDLE_BIT_LANDLOCK_NO_TRUNCATE: u8 = 1 << 4;
const FILE_HANDLE_BIT_ENFORCES_RLIMIT_FSIZE: u8 = 1 << 5;

/// Compute the maximum write length allowed at `offset` under `RLIMIT_FSIZE`
/// `limit` (aligning down to `direct_align` for `O_DIRECT`). Returns `None`
/// when no bytes may be written (`EFBIG`).
#[inline]
pub(crate) fn rlimit_fsize_clamp_len(
    limit: u64,
    offset: u64,
    len: usize,
    direct_align: Option<usize>,
) -> Option<usize> {
    if len == 0 || limit == u64::MAX {
        return Some(len);
    }
    if offset >= limit {
        return None;
    }
    let avail = limit - offset;
    if avail >= len as u64 {
        return Some(len);
    }
    let mut allowed = avail as usize;
    if let Some(align) = direct_align {
        if align > 1 {
            allowed -= allowed % align;
            if allowed == 0 {
                return None;
            }
        }
    }
    Some(allowed)
}

#[non_exhaustive]
pub struct FileHandle {
    /// The underlying inode (16 B). Drops BEFORE `offset` so `FileLifetime`
    /// inside `SharedFileOffsetInner` outlives the inode drop.
    pub inode: Arc<dyn Inode>,
    /// Current file offset + shared open-file-description state (`owner`,
    /// `fifo_end`, `pending_context`) (8 B).
    pub offset: SharedFileOffset,
    /// U.S2 SLICE-3B: Capability ID for this regular file handle (`0` = unset,
    /// write-once via CAS so dup/fork clones share capability identity while
    /// `SCM_RIGHTS` detached transfers start unbound) (8 B).
    pub(crate) cap_id: core::sync::atomic::AtomicU64,
    /// Original immutable access/creation flags. Read current status via flags() (4 B).
    flags: OpenFlags,
    /// Whether this handle supports seeking (1 B).
    pub seekable: bool,
    /// Packed immutable open-time bits (`IS_DIR`, `FSYNC_NOOP_RAMFS`,
    /// `IS_SPECIAL`, `LEAF_SAFE`) (1 B).
    cached_bits: u8,
}

// Phase 5 invariant: `FileHandle` fits strictly inside `FileDescriptorStorage::Inline`
// (5 * 8 = 40 bytes), eliminating per-descriptor heap/recycle-pool locking on every
// `open`, `dup*`, `fork`, and `close`.
const _: () = assert!(core::mem::size_of::<FileHandle>() <= 40);

/// Implement Clone for FileHandle to allow dropping process lock before I/O.
///
/// Cloning a FileHandle shares the same offset via Arc, ensuring that
/// reads/writes from a clone update the original handle's position.
/// This enables fd_read/fd_write to release the process lock before performing
/// potentially blocking I/O operations while maintaining correct file position.
///
/// U.S2 SLICE-3B: Clone also copies the cap_id if set.
impl Clone for FileHandle {
    #[inline]
    fn clone(&self) -> Self {
        #[cfg(debug_assertions)]
        self.offset
            .assert_finalized("unfinalized file handle cloned");
        let raw_cap = self.cap_id.load(Ordering::Acquire);
        Self {
            inode: Arc::clone(&self.inode),
            offset: self.offset.clone(),
            cap_id: core::sync::atomic::AtomicU64::new(raw_cap),
            flags: self.flags,
            seekable: self.seekable,
            cached_bits: self.cached_bits,
        }
    }
}

/// Opaque VFS target object captured by FD-reporting `fanotify(7)` events so
/// `read(fanotify_fd)` can materialize a real read-only `FileDescriptor`.
///
/// `_charge` is declared last so the inner `Mount` and `Inode` references drop
/// before releasing the `HeapClass::Vfs` charge back to the heap admission ledger.
pub(crate) struct FanotifyObjectRef {
    pub(crate) mount: Arc<crate::path::Mount>,
    pub(crate) inode: Arc<dyn Inode>,
    _charge: mm::HeapCharge,
}

/// Fallibly box a `(Mount, Inode)` pair for fanotify FD delivery with an
/// explicit lifetime-matched `HeapClass::Vfs` charge.
/// Returns `None` when no watches are active or on admission/allocation failure.
#[inline]
pub(crate) fn make_fanotify_object(
    mount: &Arc<crate::path::Mount>,
    inode: &Arc<dyn Inode>,
) -> Option<Arc<dyn Any + Send + Sync>> {
    if !kernel_core::fs_notify::has_active_watches() {
        return None;
    }
    let bytes = mm::arc_charge_bytes::<FanotifyObjectRef>().ok()?;
    let charge = mm::try_reserve_heap(mm::HeapClass::Vfs, bytes)
        .ok()?
        .commit()
        .ok()?;
    let obj = Arc::try_new(FanotifyObjectRef {
        mount: Arc::clone(mount),
        inode: inode
            .persistent_inode()
            .unwrap_or_else(|| Arc::clone(inode)),
        _charge: charge,
    })
    .ok()?;
    Some(obj as Arc<dyn Any + Send + Sync>)
}

#[inline]
fn emit_file_io_notify(
    inode: &Arc<dyn Inode>,
    offset: &SharedFileOffset,
    flags: OpenFlags,
    mask: u32,
) {
    if !kernel_core::fs_notify::has_active_watches() || flags.is_nonotify() {
        return;
    }
    let (mount_id, obj) = if let FileLifetime::Mount(ref m) = *offset.owner() {
        (m.id, make_fanotify_object(m, inode))
    } else {
        (0, None)
    };
    kernel_core::fs_notify::emit_vfs_event_with_object(
        inode.fs_id(),
        mount_id,
        inode.ino(),
        None,
        mask,
        0,
        None,
        obj,
    );
}

impl Drop for FileHandle {
    fn drop(&mut self) {
        if kernel_core::fs_notify::has_active_watches()
            && !self.flags.is_path()
            && !self.flags.is_nonotify()
            && self.offset.strong_count() == 1
        {
            let mut mask = if self.flags.is_writable() {
                kernel_core::fs_notify::IN_CLOSE_WRITE
            } else {
                kernel_core::fs_notify::IN_CLOSE_NOWRITE
            };
            if self.is_dir_cached() {
                mask |= kernel_core::fs_notify::IN_ISDIR;
            }
            emit_file_io_notify(&self.inode, &self.offset, self.flags, mask);
        }
    }
}

#[inline]
pub(crate) fn block_device_io_key(
    mut dev: &dyn block::BlockDevice,
) -> kernel_core::cgroup::IoDeviceKey {
    // Resolve partition devices to their parent whole disk so whole-disk
    // `io.max` limits govern I/O through filesystems mounted on partitions
    // (matching Linux `blk-cgroup` whole-disk enforcement).
    while let Some(part) = dev.as_partition_device() {
        dev = part.parent().as_ref();
    }
    let major = dev.dev_major();
    let minor = dev
        .dev_minor_override()
        .or_else(|| block::get_device_minor(dev.name()))
        .unwrap_or(0);
    kernel_core::cgroup::IoDeviceKey::new(major, minor)
}

#[inline]
pub(crate) fn inode_io_device_key_dyn(
    inode: &dyn Inode,
    op: kernel_core::cgroup::IoDirection,
) -> kernel_core::cgroup::IoDeviceKey {
    let key = inode.io_device_key(op);
    if key != kernel_core::cgroup::IoDeviceKey::WILDCARD {
        return key;
    }
    if let Some(dev) = crate::devfs::block_device_from_inode(inode) {
        return block_device_io_key(dev.as_ref());
    }
    kernel_core::cgroup::IoDeviceKey::WILDCARD
}

#[inline]
pub(crate) fn inode_io_device_key(
    inode: &Arc<dyn Inode>,
    op: kernel_core::cgroup::IoDirection,
) -> kernel_core::cgroup::IoDeviceKey {
    inode_io_device_key_dyn(inode.as_ref(), op)
}

/// Returns `true` when `inode` is backed by a block device or disk filesystem
/// subject to cgroup v2 `io.max` throttling and `io.stat` accounting.
#[inline]
pub(crate) fn inode_is_block_io_throttled_dyn(
    inode: &dyn Inode,
    op: kernel_core::cgroup::IoDirection,
) -> bool {
    inode.is_io_throttled(op) || crate::devfs::block_device_from_inode(inode).is_some()
}

/// Returns `true` when `inode` is backed by a block device or disk filesystem
/// subject to cgroup v2 `io.max` throttling and `io.stat` accounting.
#[inline]
pub(crate) fn inode_is_block_io_throttled(
    inode: &Arc<dyn Inode>,
    op: kernel_core::cgroup::IoDirection,
) -> bool {
    inode_is_block_io_throttled_dyn(inode.as_ref(), op)
}

/// Estimate the byte reservation needed for a read of `req_len` starting at
/// `offset` on `inode`, avoiding unnecessary waits/charges on EOF or short
/// regular files and raw block devices whose capacity is known via `stat()`.
/// Callers MUST bound the submitted read slice to the returned length so
/// concurrent file growth can never transfer more bytes than reserved.
#[inline]
fn estimate_read_charge_bytes(
    inode: &Arc<dyn Inode>,
    offset: u64,
    req_len: usize,
    direct_align: Option<usize>,
    is_special: bool,
) -> usize {
    if req_len == 0 {
        return 0;
    }
    let Ok(st) = inode.stat() else {
        return req_len;
    };
    let bounded_by_size = match st.mode.file_type {
        FileType::Regular => !is_special,
        FileType::BlockDevice => true,
        _ => false,
    };
    if !bounded_by_size {
        return req_len;
    }
    let rem = st.size.saturating_sub(offset).min(req_len as u64) as usize;
    if rem == 0 {
        return 0;
    }
    if let Some(align) = direct_align.filter(|&a| a > 1) {
        rem.div_ceil(align).saturating_mul(align).min(req_len)
    } else {
        rem
    }
}

/// Strictly non-blocking cgroup v2 `io.max` admission for contexts holding a
/// spinlock (e.g. overlayfs `copy_file_data_sparse` under `topology::write()`).
/// Never sleeps or yields; returns `Err((FsError::Again, wait_until_ns))` when throttled.
#[inline]
pub(crate) fn cgroup_io_begin_nonblocking_dyn(
    inode: &dyn Inode,
    bytes: usize,
    op: kernel_core::cgroup::IoDirection,
    respect_pre_admitted: bool,
) -> Result<Option<kernel_core::cgroup::IoChargeLease>, (FsError, u64)> {
    if bytes == 0 {
        return Ok(None);
    }
    if !inode_is_block_io_throttled_dyn(inode, op) {
        if respect_pre_admitted {
            kernel_core::cgroup::note_pre_admitted_io_unthrottled();
        }
        return Ok(None);
    }
    let dev = inode_io_device_key_dyn(inode, op);
    if respect_pre_admitted && kernel_core::cgroup::has_pre_admitted_io_scope_for_device(dev) {
        return Ok(None);
    }
    match kernel_core::cgroup::try_acquire_io_lease_nonblocking_current_for_device(
        bytes as u64,
        op,
        dev,
    ) {
        Ok(lease) => Ok(Some(lease)),
        Err((kernel_core::cgroup::IoThrottleStatus::Interrupted, _)) => {
            Err((FsError::Interrupted, 0))
        }
        Err((kernel_core::cgroup::IoThrottleStatus::OutOfMemory, _)) => Err((FsError::NoMem, 0)),
        Err((_, wait_until_ns)) => Err((FsError::Again, wait_until_ns)),
    }
}

/// Acquire a cgroup v2 `io.max` RAII lease for a borrowed `&dyn Inode`.
#[inline]
pub(crate) fn cgroup_io_begin_dyn(
    inode: &dyn Inode,
    bytes: usize,
    op: kernel_core::cgroup::IoDirection,
    allow_ptrace_stop: bool,
    respect_pre_admitted: bool,
) -> Result<Option<kernel_core::cgroup::IoChargeLease>, FsError> {
    if bytes == 0 {
        return Ok(None);
    }
    if !inode_is_block_io_throttled_dyn(inode, op) {
        if respect_pre_admitted {
            kernel_core::cgroup::note_pre_admitted_io_unthrottled();
        }
        return Ok(None);
    }
    let dev = inode_io_device_key_dyn(inode, op);
    if respect_pre_admitted && kernel_core::cgroup::has_pre_admitted_io_scope_for_device(dev) {
        return Ok(None);
    }
    match kernel_core::cgroup::acquire_io_lease_current_for_device(
        bytes as u64,
        op,
        dev,
        allow_ptrace_stop,
    ) {
        Ok(lease) => Ok(Some(lease)),
        Err(kernel_core::cgroup::IoThrottleStatus::Interrupted) => Err(FsError::Interrupted),
        Err(kernel_core::cgroup::IoThrottleStatus::OutOfMemory) => Err(FsError::NoMem),
        Err(_) => Err(FsError::Again),
    }
}

/// Acquire a cgroup v2 `io.max` RAII lease BEFORE acquiring OFD/filesystem/device
/// locks. When `respect_pre_admitted` is `false` (used by demand-fault backing
/// reads), an outer `PreAdmittedIoScopeGuard` from an unrelated `io_uring` op
/// does NOT suppress admission or accounting for the faulted file.
#[inline]
pub(crate) fn cgroup_io_begin_inner(
    inode: &Arc<dyn Inode>,
    bytes: usize,
    op: kernel_core::cgroup::IoDirection,
    allow_ptrace_stop: bool,
    respect_pre_admitted: bool,
) -> Result<Option<kernel_core::cgroup::IoChargeLease>, FsError> {
    cgroup_io_begin_dyn(
        inode.as_ref(),
        bytes,
        op,
        allow_ptrace_stop,
        respect_pre_admitted,
    )
}

/// Acquire a cgroup v2 `io.max` RAII lease BEFORE acquiring OFD/filesystem/device
/// locks. Dropping the returned lease without calling `cgroup_io_finish()`
/// automatically refunds all debited tokens across the pinned ancestor chain.
#[inline]
pub(crate) fn cgroup_io_begin(
    inode: &Arc<dyn Inode>,
    bytes: usize,
    op: kernel_core::cgroup::IoDirection,
    allow_ptrace_stop: bool,
) -> Result<Option<kernel_core::cgroup::IoChargeLease>, FsError> {
    cgroup_io_begin_inner(inode, bytes, op, allow_ptrace_stop, true)
}

/// Settle a cgroup v2 `io.max` lease with actual transferred bytes outside
/// filesystem/device locks (recording `io.stat` and refunding any unused prefix).
#[inline]
pub(crate) fn cgroup_io_finish(lease: Option<kernel_core::cgroup::IoChargeLease>, bytes: usize) {
    if let Some(lease) = lease {
        lease.finish(bytes as u64);
    }
}

/// File descriptions expose signed Linux loff_t positions even though
/// filesystem byte offsets are u64.
/// Maximum representable signed file offset (`loff_t` = `i64::MAX`).
pub const MAX_FILE_OFFSET: u64 = i64::MAX as u64;

#[inline]
pub fn checked_file_offset(offset: u64) -> Result<u64, FsError> {
    if offset > MAX_FILE_OFFSET {
        return Err(FsError::Overflow);
    }
    Ok(offset)
}

#[inline]
pub fn advance_file_offset(start: u64, bytes: usize) -> Result<u64, FsError> {
    checked_file_offset(start.checked_add(bytes as u64).ok_or(FsError::Overflow)?)
}

/// Bound a seekable read buffer length so reads starting strictly below
/// `MAX_FILE_OFFSET` stop cleanly at `MAX_FILE_OFFSET` (returning a partial
/// read instead of spurious `EOVERFLOW`), while reads starting at
/// `MAX_FILE_OFFSET` pass through so EOF (`0`) vs overflow (`> 0`) is preserved.
#[inline]
pub fn clamp_seekable_read_len(
    seekable: bool,
    offset: u64,
    len: usize,
    direct_align: Option<usize>,
) -> usize {
    if !seekable || offset >= MAX_FILE_OFFSET {
        return len;
    }
    let max = (MAX_FILE_OFFSET - offset).min(len as u64) as usize;
    if let Some(align) = direct_align {
        let aligned = max - (max % align);
        if aligned > 0 {
            aligned
        } else {
            len
        }
    } else {
        max
    }
}

#[inline]
fn relative_file_offset(base: u64, off: i64) -> Result<u64, FsError> {
    let base = i64::try_from(base).map_err(|_| FsError::Overflow)?;
    let new = base.checked_add(off).ok_or(FsError::Overflow)?;
    u64::try_from(new).map_err(|_| FsError::Invalid)
}

impl FileHandle {
    #[inline(always)]
    pub(crate) fn landlock_allows_truncate(&self) -> bool {
        (self.cached_bits & FILE_HANDLE_BIT_LANDLOCK_NO_TRUNCATE) == 0
    }

    #[inline(always)]
    pub(crate) fn open_fd_location(&self) -> Option<(Arc<dyn Inode>, PinnedLeafName)> {
        self.offset.open_fd_breadcrumb().map(|bc| bc.snapshot())
    }

    #[inline(always)]
    pub(crate) fn pinned_parent(&self) -> Option<&Arc<dyn Inode>> {
        self.offset.parent_dir()
    }

    #[inline(always)]
    pub(crate) fn pinned_leaf(&self) -> Option<&str> {
        self.offset.parent_leaf()
    }

    #[inline(always)]
    pub(crate) fn is_dir_cached(&self) -> bool {
        (self.cached_bits & FILE_HANDLE_BIT_IS_DIR) != 0
    }

    #[inline(always)]
    fn fsync_is_noop_ramfs_cached(&self) -> bool {
        (self.cached_bits & FILE_HANDLE_BIT_FSYNC_NOOP_RAMFS) != 0
    }

    #[inline(always)]
    fn is_special_cached(&self) -> bool {
        (self.cached_bits & FILE_HANDLE_BIT_IS_SPECIAL) != 0
    }

    #[inline(always)]
    fn is_leaf_safe_cached(&self) -> bool {
        (self.cached_bits & FILE_HANDLE_BIT_LEAF_SAFE) != 0
    }

    #[inline(always)]
    pub(crate) fn enforces_rlimit_fsize(&self) -> bool {
        (self.cached_bits & FILE_HANDLE_BIT_ENFORCES_RLIMIT_FSIZE) != 0
    }

    #[inline(always)]
    pub(crate) fn has_special_endpoint(&self) -> bool {
        self.offset.has_special_endpoint()
    }

    /// Access/creation semantics are immutable; mutable bits are shared by all
    /// dup/fork/transient copies of this open file description.
    pub fn flags(&self) -> OpenFlags {
        let status = self.offset.status().load(Ordering::Relaxed);
        OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status)
    }

    /// Return the owning mount ID for `/proc/<pid>/fdinfo/<fd>` (`0` for standalone handles).
    #[inline]
    pub(crate) fn mount_id(&self) -> u64 {
        match *self.offset.owner() {
            FileLifetime::Mount(ref mount) => mount.id,
            _ => 0,
        }
    }

    /// U.S2 SLICE-3B: Get the underlying inode for cap allocation.
    ///
    /// Returns a reference to the Arc<dyn Inode> backing this handle.
    /// fsync/fdatasync for this open description.
    ///
    /// Reaches the filesystem through the descriptor's own lifetime owner, so a
    /// pivot or namespace change cannot retarget the barrier. The caller must
    /// not hold the PCB lock.
    pub(crate) fn fsync(&self) -> Result<(), FsError> {
        self.fsync_mode(false)
    }

    pub(crate) fn fsync_mode(&self, data_only: bool) -> Result<(), FsError> {
        if self.flags.is_path() {
            return Err(FsError::BadFd);
        }
        sync_open_file_barrier(&self.inode, &self.offset, data_only, false)
    }

    /// sync_file_range admission after argument validation.
    ///
    /// Flushes any pending inode-level buffered writes before confirming
    /// filesystem health without issuing a full `FileSystem::sync()` barrier.
    /// Returns `Ok(false)` for a kind Linux answers with ESPIPE.
    pub(crate) fn sync_file_range(&self) -> Result<bool, FsError> {
        if self.flags.is_path() {
            return Err(FsError::BadFd);
        }
        match self.inode.stat()?.mode.file_type {
            FileType::Regular | FileType::Directory | FileType::Symlink | FileType::BlockDevice => {
                self.offset.owner().filesystem().check_io_health()?;
                self.inode.flush_buffered()?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    pub(crate) fn inode(&self) -> &Arc<dyn Inode> {
        &self.inode
    }

    pub(crate) fn filesystem(&self) -> &Arc<dyn FileSystem> {
        self.offset.owner().filesystem()
    }

    pub(crate) fn pinned_mount(&self) -> Option<&Arc<crate::path::Mount>> {
        match self.offset.owner() {
            FileLifetime::Mount(mount) => Some(mount),
            FileLifetime::Filesystem(_) => None,
        }
    }

    pub(crate) fn resolved_path(
        &self,
        view: &crate::path::MountView,
    ) -> Result<crate::path::ResolvedPath, FsError> {
        let mount = self.pinned_mount().ok_or(FsError::NotDir)?;
        view.canonical_same_mount(&crate::path::ResolvedPath {
            mount: mount.clone(),
            inode: self
                .inode
                .persistent_inode()
                .unwrap_or_else(|| self.inode.clone()),
            epoch: view.epoch,
        })
    }

    /// True if this open handle is a named FIFO endpoint.
    pub fn is_fifo(&self) -> bool {
        self.offset.fifo_end().is_some()
    }

    /// Transactional read from a named FIFO open handle (honoring O_NONBLOCK).
    pub fn fifo_read_with_commit(
        &self,
        buf: &mut [u8],
        commit: &mut dyn FnMut(&[u8]) -> Result<(), FsError>,
    ) -> Result<usize, FsError> {
        let fifo = self.offset.fifo_end().ok_or(FsError::Invalid)?;
        fifo.read_with_commit(buf, self.flags().is_nonblock(), commit)
    }

    /// True if this open handle is a PTY master or slave endpoint.
    pub fn is_pty(&self) -> bool {
        self.offset.pty_end().is_some()
    }

    /// Transactional read from a PTY master/slave open handle (honoring O_NONBLOCK).
    pub fn pty_read_with_commit(
        &self,
        buf: &mut [u8],
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        let pty = self.offset.pty_end().ok_or(SyscallError::EBADF)?;
        pty.read_with_commit(buf, self.flags().is_nonblock(), commit)
    }

    /// True if this open handle is a `/dev/net/tun` virtual network interface descriptor.
    pub fn is_tuntap(&self) -> bool {
        self.offset.tuntap_end().is_some()
    }

    /// Transactional read from `/dev/net/tun` (honoring O_NONBLOCK).
    pub fn tuntap_read_with_commit(
        &self,
        buf: &mut [u8],
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        let tun = self.offset.tuntap_end().ok_or(SyscallError::EBADF)?;
        tun.read_with_commit(buf, self.flags().is_nonblock(), commit)
    }

    /// True if this open handle is a `/dev/fuse` daemon descriptor.
    pub fn is_fuse_dev(&self) -> bool {
        self.offset.fuse_end().is_some()
    }

    /// Return the underlying `/dev/fuse` endpoint if this handle is `/dev/fuse`.
    pub fn fuse_endpoint(&self) -> Option<&kernel_core::fuse_channel::FuseDevEndpoint> {
        self.offset.fuse_end()
    }

    /// Transactional read from `/dev/fuse` (honoring O_NONBLOCK).
    pub fn fuse_dev_read_with_commit(
        &self,
        buf: &mut [u8],
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        let fuse = self.offset.fuse_end().ok_or(SyscallError::EBADF)?;
        fuse.read_with_commit(buf, self.flags().is_nonblock(), commit)
    }

    /// True if this open handle is `/dev/input/event0` (`evdev`).
    pub fn is_evdev(&self) -> bool {
        self.offset.evdev_end().is_some()
    }

    /// Transactional read from `/dev/input/event0` (honoring O_NONBLOCK).
    pub fn evdev_read_with_commit(
        &self,
        buf: &mut [u8],
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        let evdev = self.offset.evdev_end().ok_or(SyscallError::EBADF)?;
        evdev.read_with_commit(buf, self.flags().is_nonblock(), commit)
    }

    /// True if this open handle backs `/dev/dri/card0` (DRM client event stream).
    pub fn is_drm_client(&self) -> bool {
        crate::devfs::is_drm_card_inode(self.inode.as_ref())
    }

    /// Transactional event-stream read from `/dev/dri/card0` (honoring O_NONBLOCK,
    /// dequeuing only after successful copyout, and leaving file offset untouched).
    pub fn drm_read_with_commit(
        &self,
        buf: &mut [u8],
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        crate::devfs::drm_card_read_events_with_commit(
            self.inode.as_ref(),
            buf,
            self.flags().is_nonblock(),
            commit,
        )
    }

    /// Return the per-open FUSE file handle (`fh`) if this file was opened on a FUSE mount.
    pub fn fuse_open_fh(&self) -> Option<u64> {
        self.offset.fuse_open().map(|s| s.fh())
    }

    /// Return `(fh, open_id)` for this open FUSE file description.
    #[inline]
    pub(crate) fn fuse_open_handle(&self) -> Option<(u64, u64)> {
        self.offset.fuse_open().map(|s| (s.fh(), s.open_id()))
    }

    /// Read at `offset` with transactional commit, passing any per-open FUSE `(fh, open_id)`.
    pub fn read_at_with_commit_for_handle(
        &self,
        offset: u64,
        buf: &mut [u8],
        commit: &mut dyn FnMut(&[u8]) -> Result<(), FsError>,
    ) -> Result<usize, FsError> {
        if self.seekable {
            checked_file_offset(offset)?;
        }
        let max_len = clamp_seekable_read_len(self.seekable, offset, buf.len(), None);
        let buf = &mut buf[..max_len];
        if let Some((fh, open_id)) = self.fuse_open_handle() {
            if let Some(res) =
                crate::fuse::fuse_inode_read_fh(self.inode.as_ref(), fh, open_id, offset, buf)
            {
                let count = res?;
                if count > buf.len() {
                    return Err(FsError::Io);
                }
                if count > 0 {
                    if self.seekable {
                        advance_file_offset(offset, count)?;
                    }
                    commit(&buf[..count])?;
                }
                return Ok(count);
            }
        }
        let read_inode = self
            .inode
            .pin_data_backing()
            .unwrap_or_else(|| Arc::clone(&self.inode));
        let charge_len =
            if inode_is_block_io_throttled(&read_inode, kernel_core::cgroup::IoDirection::Read) {
                estimate_read_charge_bytes(
                    &read_inode,
                    offset,
                    buf.len(),
                    None,
                    self.is_special_cached(),
                )
            } else {
                buf.len()
            };
        if charge_len == 0 && !buf.is_empty() {
            return Ok(0);
        }
        let io_lease = cgroup_io_begin(
            &read_inode,
            charge_len,
            kernel_core::cgroup::IoDirection::Read,
            true,
        )?;
        let mut backing_bytes = 0usize;
        let mut wrapped_commit = |bytes: &[u8]| {
            backing_bytes = bytes.len();
            if self.seekable && !bytes.is_empty() {
                advance_file_offset(offset, bytes.len())?;
            }
            commit(bytes)
        };
        let res =
            read_inode.read_at_with_commit(offset, &mut buf[..charge_len], &mut wrapped_commit);
        drop(wrapped_commit);
        match res {
            Ok(n) => {
                let actual = if backing_bytes > 0 { backing_bytes } else { n };
                cgroup_io_finish(io_lease, actual);
                Ok(n)
            }
            Err(e) => {
                if backing_bytes > 0 {
                    cgroup_io_finish(io_lease, backing_bytes);
                }
                Err(e)
            }
        }
    }

    fn try_clone_descriptor(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(HeapClass::Vfs)?;
        Ok(prepared.finalize(self.clone()))
    }

    /// (`SCM_RIGHTS`): clone this handle with a fresh unbound `cap_id`
    /// so the receiving process can install its own capability entry.
    fn try_clone_detached_descriptor(&self) -> Result<FileDescriptor, ()> {
        self.offset
            .assert_finalized("unfinalized file handle cloned for transfer");
        let prepared = FileDescriptor::try_prepare(HeapClass::Vfs)?;
        let detached = Self {
            inode: Arc::clone(&self.inode),
            offset: self.offset.clone(),
            cap_id: core::sync::atomic::AtomicU64::new(0),
            flags: self.flags,
            seekable: self.seekable,
            cached_bits: self.cached_bits,
        };
        Ok(prepared.finalize(detached))
    }

    /// U.S2 SLICE-3B: Set the capability ID for this handle.
    ///
    /// Called by the syscall layer after LSM authorization and before fd install.
    /// OnceCell ensures this can only be called once per handle — a handle can be
    /// installed at most once. Subsequent calls (e.g., dup on an already-installed
    /// handle) are no-ops because the cap_id is already set and clone() copies it.
    ///
    /// # Panics
    ///
    /// Panics if called twice with different cap_ids (impossible under correct usage).
    pub(crate) fn set_cap_id(&self, id: cap::CapId) {
        let _ = self
            .cap_id
            .compare_exchange(0, id.raw(), Ordering::AcqRel, Ordering::Acquire);
    }

    /// Read from current offset
    pub fn read(&self, buf: &mut [u8]) -> Result<usize, FsError> {
        if !self.flags().is_readable() {
            return Err(FsError::BadFd);
        }
        if let Some(fifo) = self.offset.fifo_end() {
            let mut nop = |_: &[u8]| Ok(());
            return fifo.read_with_commit(buf, self.flags().is_nonblock(), &mut nop);
        }
        if let Some(pty) = self.offset.pty_end() {
            let mut nop = |_: &[u8]| Ok(());
            return pty
                .read_with_commit(buf, self.flags().is_nonblock(), &mut nop)
                .map_err(crate::devpts::syscall_to_fs_error);
        }
        if let Some(tun) = self.offset.tuntap_end() {
            return tun
                .read(buf, self.flags().is_nonblock())
                .map_err(crate::devpts::syscall_to_fs_error);
        }
        if let Some(fuse) = self.offset.fuse_end() {
            return fuse
                .read(buf, self.flags().is_nonblock())
                .map_err(crate::devpts::syscall_to_fs_error);
        }
        if let Some(evdev) = self.offset.evdev_end() {
            return evdev
                .read(buf, self.flags().is_nonblock())
                .map_err(crate::devpts::syscall_to_fs_error);
        }
        if self.is_drm_client() {
            let mut nop = |_: &[u8]| Ok(());
            return self
                .drm_read_with_commit(buf, &mut nop)
                .map_err(crate::devpts::syscall_to_fs_error);
        }

        // FUSE regular files: NEVER hold SharedFileOffset spinlock across blocking IPC.
        if let Some((fh, open_id)) = self.fuse_open_handle() {
            let cur_off = *self.offset.lock();
            if self.seekable {
                checked_file_offset(cur_off)?;
            }
            let read_len = clamp_seekable_read_len(self.seekable, cur_off, buf.len(), None);
            let read_buf = &mut buf[..read_len];
            let n = match crate::fuse::fuse_inode_read_fh(
                self.inode.as_ref(),
                fh,
                open_id,
                cur_off,
                read_buf,
            ) {
                Some(res) => res?,
                None => self.inode.read_at(cur_off, read_buf)?,
            };
            if self.seekable && n > 0 {
                *self.offset.lock() = advance_file_offset(cur_off, n)?;
            }
            if n > 0 {
                crate::manager::operations::invalidate_exec_image_cache_ino(self.inode.ino());
                emit_file_io_notify(
                    &self.inode,
                    &self.offset,
                    self.flags,
                    kernel_core::fs_notify::IN_ACCESS,
                );
            }
            return Ok(n);
        }

        let flags = self.flags();
        let read_inode = self
            .inode
            .pin_data_backing()
            .unwrap_or_else(|| Arc::clone(&self.inode));
        let direct_align = if flags.is_direct() {
            read_inode.direct_io_align()
        } else {
            None
        };
        let throttled =
            inode_is_block_io_throttled(&read_inode, kernel_core::cgroup::IoDirection::Read);
        let mut snap_off = *self.offset.lock();
        if self.seekable {
            checked_file_offset(snap_off)?;
        }
        if let Some(align) = direct_align {
            if !buf.is_empty()
                && (!buf.len().is_multiple_of(align) || !snap_off.is_multiple_of(align as u64))
            {
                return Err(FsError::Invalid);
            }
        }
        let (read_start, n) = loop {
            let charge_len = if throttled {
                estimate_read_charge_bytes(
                    &read_inode,
                    snap_off,
                    buf.len(),
                    direct_align,
                    self.is_special_cached(),
                )
            } else {
                buf.len()
            };
            let io_lease = if charge_len > 0 {
                cgroup_io_begin(
                    &read_inode,
                    charge_len,
                    kernel_core::cgroup::IoDirection::Read,
                    true,
                )?
            } else {
                None
            };
            // Declare `_pos_guard` AFTER `io_lease` so `_pos_guard` always drops
            // before `io_lease` on early error returns (never locking io_throttle under pos_lock).
            let _pos_guard = if self.seekable {
                Some(self.offset.lock_pos())
            } else {
                None
            };
            let read_start = *self.offset.lock();
            if self.seekable {
                checked_file_offset(read_start)?;
            }
            if let Some(align) = direct_align {
                if !buf.is_empty()
                    && (!read_start.is_multiple_of(align as u64)
                        || !buf.len().is_multiple_of(align))
                {
                    return Err(FsError::Invalid);
                }
            }
            if throttled && charge_len == 0 && !buf.is_empty() {
                let live_est = estimate_read_charge_bytes(
                    &read_inode,
                    read_start,
                    buf.len(),
                    direct_align,
                    self.is_special_cached(),
                );
                if live_est == 0 {
                    drop(_pos_guard);
                    return Ok(0);
                }
                drop(_pos_guard);
                snap_off = read_start;
                continue;
            }
            let slice_len =
                clamp_seekable_read_len(self.seekable, read_start, charge_len, direct_align);
            let slice = &mut buf[..slice_len];
            let n = if let Some(align) = direct_align {
                if !slice.is_empty()
                    && (!read_start.is_multiple_of(align as u64)
                        || !slice.len().is_multiple_of(align))
                {
                    return Err(FsError::Invalid);
                }
                read_inode.read_direct_at(read_start, slice)?
            } else {
                read_inode.read_at(read_start, slice)?
            };
            let next_offset = if self.seekable && n > 0 {
                match advance_file_offset(read_start, n) {
                    Ok(next) => Some(next),
                    Err(err) => {
                        drop(_pos_guard);
                        cgroup_io_finish(io_lease, n);
                        return Err(err);
                    }
                }
            } else {
                None
            };
            if let Some(next) = next_offset {
                *self.offset.lock() = next;
            }
            drop(_pos_guard);
            cgroup_io_finish(io_lease, n);
            break (read_start, n);
        };
        if n > 0 {
            if !flags.is_direct()
                && self.seekable
                && !self.is_special_cached()
                && !self.is_dir_cached()
            {
                trigger_adaptive_readahead(&self.inode, &self.offset, read_start, n);
            }
            crate::manager::operations::invalidate_exec_image_cache_ino(self.inode.ino());
            emit_file_io_notify(
                &self.inode,
                &self.offset,
                self.flags,
                kernel_core::fs_notify::IN_ACCESS,
            );
        }
        Ok(n)
    }

    /// Return `true` when this handle's backing inode is currently active as a
    /// Return `true` when this handle's inode is currently write-blocked
    /// (active swap area `S_SWAPFILE` or write-denied demand-paged executable).
    #[inline]
    pub(crate) fn is_active_swap_inode(&self) -> bool {
        inode_is_write_blocked(self.inode.as_ref())
    }

    /// Write to current offset (or end if append mode)
    pub fn write(&self, data: &[u8]) -> Result<usize, FsError> {
        self.write_with_atomicity_and_throttle(data, true, true, true)
    }

    pub fn write_nonatomic(&self, data: &[u8]) -> Result<usize, FsError> {
        self.write_with_atomicity_and_throttle(data, false, true, true)
    }

    /// Internal kernel write path that preserves full `FileHandle` VFS
    /// semantics without entering cgroup `io.max` sleep.
    pub fn write_unthrottled(&self, data: &[u8]) -> Result<usize, FsError> {
        self.write_with_atomicity_and_throttle(data, true, false, true)
    }

    /// Atomically verify `eof % align == 0` and append `data` under the
    /// inode's append serialization lock (no TOCTOU between size check and
    /// write). Used by BSD process accounting (`acct(2)`).
    pub fn append_aligned(&self, data: &[u8], align: u64) -> Result<usize, FsError> {
        let flags = self.flags();
        if !flags.is_writable() {
            return Err(FsError::BadFd);
        }
        if !self.is_special_cached() && self.pinned_mount().is_some_and(|m| m.is_readonly()) {
            return Err(FsError::ReadOnly);
        }
        if self.is_active_swap_inode() {
            return Err(FsError::Busy);
        }
        if !flags.is_append() || !self.seekable || self.fuse_open_handle().is_some() {
            return Err(FsError::PermDenied);
        }
        if align == 0 {
            return Err(FsError::Invalid);
        }
        if data.is_empty() {
            return Ok(0);
        }
        let sync = flags.is_sync();
        let _pos_guard = self.offset.lock_pos();
        let (n, final_offset) = if sync {
            self.inode.append_write_aligned(data, align)?
        } else {
            self.inode.append_write_buffered_aligned(data, align)?
        };
        let offset_res = checked_file_offset(final_offset);
        if let Ok(next) = offset_res {
            *self.offset.lock() = next;
        }
        drop(_pos_guard);
        if n > 0 {
            maybe_clear_setid_on_modify(&self.inode);
            crate::manager::operations::invalidate_exec_image_cache_ino(self.inode.ino());
            emit_file_io_notify(
                &self.inode,
                &self.offset,
                self.flags,
                kernel_core::fs_notify::IN_MODIFY,
            );
        }
        if sync && n > 0 {
            finish_open_sync_write_barrier(&self.inode, &self.offset, flags)?;
        }
        offset_res?;
        Ok(n)
    }

    fn write_with_atomicity_and_throttle(
        &self,
        data: &[u8],
        atomic_small: bool,
        throttle: bool,
        run_sync_barrier: bool,
    ) -> Result<usize, FsError> {
        let flags = self.flags();
        if !flags.is_writable() {
            return Err(FsError::BadFd);
        }
        if !self.is_special_cached() && self.pinned_mount().is_some_and(|m| m.is_readonly()) {
            return Err(FsError::ReadOnly);
        }
        if self.is_active_swap_inode() {
            return Err(FsError::Busy);
        }
        if let Some(fifo) = self.offset.fifo_end() {
            return fifo.write_with_atomicity(data, flags.is_nonblock(), atomic_small);
        }
        if let Some(pty) = self.offset.pty_end() {
            return pty
                .write(data, flags.is_nonblock())
                .map_err(crate::devpts::syscall_to_fs_error);
        }
        if let Some(tun) = self.offset.tuntap_end() {
            return tun.write(data).map_err(crate::devpts::syscall_to_fs_error);
        }
        if let Some(fuse) = self.offset.fuse_end() {
            return fuse.write(data).map_err(crate::devpts::syscall_to_fs_error);
        }
        if let Some(evdev) = self.offset.evdev_end() {
            return evdev
                .write(data)
                .map_err(crate::devpts::syscall_to_fs_error);
        }

        let sync = flags.is_sync();
        // FUSE regular files: NEVER hold SharedFileOffset spinlock across blocking IPC,
        // and forward the per-open FUSE `(fh, open_id)` on both normal and `O_APPEND` writes.
        if let Some((fh, open_id)) = self.fuse_open_handle() {
            let (n, final_offset) = if flags.is_append() {
                match crate::fuse::fuse_inode_append_write_fh(
                    self.inode.as_ref(),
                    fh,
                    open_id,
                    data,
                ) {
                    Some(res) => res?,
                    None => self.inode.append_write(data)?,
                }
            } else {
                let cur_off = *self.offset.lock();
                if self.seekable {
                    advance_file_offset(cur_off, data.len())?;
                }
                let written = match crate::fuse::fuse_inode_write_fh(
                    self.inode.as_ref(),
                    fh,
                    open_id,
                    cur_off,
                    data,
                ) {
                    Some(res) => res?,
                    None => self.inode.write_at(cur_off, data)?,
                };
                let end = if self.seekable {
                    advance_file_offset(cur_off, written)?
                } else {
                    cur_off
                };
                (written, end)
            };
            let offset_res = if self.seekable {
                checked_file_offset(final_offset).map(Some)
            } else {
                Ok(None)
            };
            if let Ok(Some(next)) = offset_res {
                *self.offset.lock() = next;
            }
            if n > 0 {
                maybe_clear_setid_on_modify(&self.inode);
                crate::manager::operations::invalidate_exec_image_cache_ino(self.inode.ino());
                emit_file_io_notify(
                    &self.inode,
                    &self.offset,
                    self.flags,
                    kernel_core::fs_notify::IN_MODIFY,
                );
            }
            if run_sync_barrier && sync && n > 0 {
                finish_open_sync_write_barrier(&self.inode, &self.offset, flags)?;
            }
            offset_res?;
            return Ok(n);
        }

        let direct_align = if flags.is_direct() {
            self.inode.direct_io_align()
        } else {
            None
        };
        let append = flags.is_append() && self.seekable;
        if let Some(align) = direct_align {
            if !data.is_empty() {
                if !data.len().is_multiple_of(align) {
                    return Err(FsError::Invalid);
                }
                if append {
                    if let Ok(st) = self.inode.stat() {
                        if !st.size.is_multiple_of(align as u64) {
                            return Err(FsError::Invalid);
                        }
                    }
                } else {
                    let snap_off = *self.offset.lock();
                    if !snap_off.is_multiple_of(align as u64) {
                        return Err(FsError::Invalid);
                    }
                }
            }
        }
        let io_lease = if throttle {
            cgroup_io_begin(
                &self.inode,
                data.len(),
                kernel_core::cgroup::IoDirection::Write,
                true,
            )?
        } else {
            None
        };

        // O_APPEND uses inode-level atomic append primitive for seekable files.
        // Non-seekable character devices (e.g. /dev/console, /dev/null, /dev/tty)
        // have no EOF concept and fall through to `write_at` as in Linux.
        if append {
            // Serialize concurrent writes on this shared OFD via the sleepable
            // `pos_lock` without holding the `SharedFileOffset` spinlock across
            // blocking disk/device I/O.
            let _pos_guard = self.offset.lock_pos();
            let (n, final_offset) = if direct_align.is_some() {
                self.inode.append_write_direct(data, false)?
            } else if sync {
                self.inode.append_write(data)?
            } else {
                self.inode.append_write_buffered(data)?
            };
            let offset_res = checked_file_offset(final_offset);
            if let Ok(next) = offset_res {
                *self.offset.lock() = next;
            }
            drop(_pos_guard);
            cgroup_io_finish(io_lease, n);
            if n > 0 {
                maybe_clear_setid_on_modify(&self.inode);
                crate::manager::operations::invalidate_exec_image_cache_ino(self.inode.ino());
                emit_file_io_notify(
                    &self.inode,
                    &self.offset,
                    self.flags,
                    kernel_core::fs_notify::IN_MODIFY,
                );
            }
            if run_sync_barrier && sync && n > 0 {
                finish_open_sync_write_barrier(&self.inode, &self.offset, flags)?;
            }
            offset_res?;
            return Ok(n);
        }

        let _pos_guard = if self.seekable {
            Some(self.offset.lock_pos())
        } else {
            None
        };
        let write_pos = *self.offset.lock();
        // Refuse an unrepresentable write before modifying the backing file.
        if self.seekable {
            advance_file_offset(write_pos, data.len())?;
        }
        let n = if let Some(align) = direct_align {
            if !data.is_empty() && !write_pos.is_multiple_of(align as u64) {
                return Err(FsError::Invalid);
            }
            self.inode.write_direct_at(write_pos, data, false)?
        } else if !self.seekable && flags.is_nonblock() {
            self.inode.write_at_nonblock(write_pos, data)?
        } else if sync {
            self.inode.write_at(write_pos, data)?
        } else {
            self.inode.write_buffered_at(write_pos, data)?
        };
        if self.seekable && n > 0 {
            *self.offset.lock() = advance_file_offset(write_pos, n)?;
        }
        drop(_pos_guard);
        cgroup_io_finish(io_lease, n);
        if n > 0 {
            maybe_clear_setid_on_modify(&self.inode);
            crate::manager::operations::invalidate_exec_image_cache_ino(self.inode.ino());
            emit_file_io_notify(
                &self.inode,
                &self.offset,
                self.flags,
                kernel_core::fs_notify::IN_MODIFY,
            );
        }
        if run_sync_barrier && sync && n > 0 {
            finish_open_sync_write_barrier(&self.inode, &self.offset, flags)?;
        }
        Ok(n)
    }

    /// Linux pwrite preserves the shared offset even when O_APPEND selects EOF.
    pub fn pwrite(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        self.pwrite_inner(offset, data, true)
    }

    fn pwrite_inner(
        &self,
        offset: u64,
        data: &[u8],
        run_sync_barrier: bool,
    ) -> Result<usize, FsError> {
        let flags = self.flags();
        if !flags.is_writable() {
            return Err(FsError::BadFd);
        }
        if !self.is_special_cached() && self.pinned_mount().is_some_and(|m| m.is_readonly()) {
            return Err(FsError::ReadOnly);
        }
        if !self.seekable {
            return Err(FsError::Seek);
        }
        if self.is_active_swap_inode() {
            return Err(FsError::Busy);
        }
        let sync = flags.is_sync();
        let direct_align = if flags.is_direct() {
            self.inode.direct_io_align()
        } else {
            None
        };
        if let Some(align) = direct_align {
            if !data.is_empty() {
                if !data.len().is_multiple_of(align) {
                    return Err(FsError::Invalid);
                }
                if flags.is_append() {
                    if let Ok(st) = self.inode.stat() {
                        if !st.size.is_multiple_of(align as u64) {
                            return Err(FsError::Invalid);
                        }
                    }
                } else if !offset.is_multiple_of(align as u64) {
                    return Err(FsError::Invalid);
                }
            }
        }
        let append = flags.is_append();
        if !append {
            advance_file_offset(offset, data.len())?;
        }
        let io_lease = cgroup_io_begin(
            &self.inode,
            data.len(),
            kernel_core::cgroup::IoDirection::Write,
            true,
        )?;
        let res: Result<(usize, Option<u64>), FsError> = if append {
            let pair = if let Some((fh, open_id)) = self.fuse_open_handle() {
                match crate::fuse::fuse_inode_append_write_fh(
                    self.inode.as_ref(),
                    fh,
                    open_id,
                    data,
                ) {
                    Some(r) => r,
                    None => self.inode.append_write(data),
                }
            } else if direct_align.is_some() {
                self.inode.append_write_direct(data, false)
            } else if sync {
                self.inode.append_write(data)
            } else {
                self.inode.append_write_buffered(data)
            };
            pair.map(|(count, final_offset)| (count, Some(final_offset)))
        } else if let Some((fh, open_id)) = self.fuse_open_handle() {
            match crate::fuse::fuse_inode_write_fh(self.inode.as_ref(), fh, open_id, offset, data) {
                Some(res) => res,
                None if sync => self.inode.write_at(offset, data),
                None => self.inode.write_buffered_at(offset, data),
            }
            .map(|count| (count, None))
        } else if direct_align.is_some() {
            self.inode
                .write_direct_at(offset, data, false)
                .map(|count| (count, None))
        } else if sync {
            self.inode.write_at(offset, data).map(|count| (count, None))
        } else {
            self.inode
                .write_buffered_at(offset, data)
                .map(|count| (count, None))
        };
        match res {
            Ok((n, append_final_offset)) => {
                cgroup_io_finish(io_lease, n);
                if n > 0 {
                    maybe_clear_setid_on_modify(&self.inode);
                    crate::manager::operations::invalidate_exec_image_cache_ino(self.inode.ino());
                    emit_file_io_notify(
                        &self.inode,
                        &self.offset,
                        self.flags,
                        kernel_core::fs_notify::IN_MODIFY,
                    );
                }
                if run_sync_barrier && sync && n > 0 {
                    finish_open_sync_write_barrier(&self.inode, &self.offset, flags)?;
                }
                if let Some(final_offset) = append_final_offset {
                    checked_file_offset(final_offset)?;
                }
                Ok(n)
            }
            Err(err) => Err(err),
        }
    }

    /// Seek to new offset
    pub fn seek(&self, off: i64, whence: crate::types::SeekWhence) -> Result<u64, FsError> {
        let dir_seek = self.is_dir_cached() && !self.flags.is_path();
        if !self.seekable && !dir_seek {
            return Err(FsError::Seek);
        }
        let _pos_guard = self.offset.lock_pos();

        // For SEEK_END / SEEK_DATA / SEEK_HOLE, compute file size BEFORE taking
        // the SharedFileOffset spinlock so blocking filesystems (FUSE) never
        // sleep under the lock.
        if matches!(
            whence,
            crate::types::SeekWhence::End
                | crate::types::SeekWhence::Data
                | crate::types::SeekWhence::Hole
        ) {
            if !self.seekable {
                // Linux dcache_dir_lseek rejects SEEK_END/DATA/HOLE on directory fds.
                return Err(FsError::Invalid);
            }
            let new_offset = match whence {
                crate::types::SeekWhence::End => {
                    let stat = self.inode.stat()?;
                    relative_file_offset(stat.size, off)?
                }
                crate::types::SeekWhence::Data => {
                    if off < 0 {
                        return Err(FsError::NoDevice);
                    }
                    self.inode.seek_data(off as u64)?
                }
                crate::types::SeekWhence::Hole => {
                    if off < 0 {
                        return Err(FsError::NoDevice);
                    }
                    self.inode.seek_hole(off as u64)?
                }
                _ => unreachable!(),
            };
            checked_file_offset(new_offset)?;
            let mut offset = self.offset.lock();
            *offset = new_offset;
            if dir_seek {
                self.inode.on_dir_seek();
            }
            drop(offset);
            return Ok(new_offset);
        }

        let mut offset = self.offset.lock();
        let new_offset = match whence {
            crate::types::SeekWhence::Set => {
                if off < 0 {
                    return Err(FsError::Invalid);
                }
                off as u64
            }
            crate::types::SeekWhence::Cur => relative_file_offset(*offset, off)?,
            crate::types::SeekWhence::End
            | crate::types::SeekWhence::Data
            | crate::types::SeekWhence::Hole => unreachable!(),
        };

        *offset = new_offset;
        if dir_seek && !(matches!(whence, crate::types::SeekWhence::Cur) && off == 0) {
            self.inode.on_dir_seek();
        }
        drop(offset);
        Ok(new_offset)
    }

    /// Get current offset
    pub fn current_offset(&self) -> u64 {
        *self.offset.lock()
    }

    /// Get file stat (applying mount idmap translation when pinned to an idmapped mount).
    pub fn stat(&self) -> Result<Stat, FsError> {
        let st = self.inode.stat()?;
        Ok(match self.pinned_mount() {
            Some(mount) if mount.is_idmapped() => mount.map_stat_from_fs(st),
            _ => st,
        })
    }
}

/// Stack-inline direct I/O handle for non-FIFO regular [`FileHandle`] descriptors,
/// allowing `sys_read`/`sys_write` to execute under ONE `Process.lock()` without
/// re-entering `PROCESS_TABLE.read()` + `Process.lock()` through `fd_read_callback`.
fn sync_open_file_barrier(
    inode: &Arc<dyn Inode>,
    offset: &SharedFileOffset,
    data_only: bool,
    strict_sync: bool,
) -> Result<(), FsError> {
    match inode.stat()?.mode.file_type {
        FileType::Regular | FileType::Directory | FileType::Symlink => {
            // Flush any inode-local buffered writes (including open
            // unlinked descriptors no longer in the fs dirty registry)
            // before issuing the durability barrier.
            if let Some(res) = crate::virtiofs::virtiofs_inode_fsync(inode.as_ref()) {
                return res;
            }
            if let Some((fh, open_id)) = offset.fuse_open().map(|s| (s.fh(), s.open_id())) {
                let fuse_res = if strict_sync {
                    crate::fuse::fuse_inode_fsync_fh_strict(inode.as_ref(), fh, open_id)
                } else {
                    crate::fuse::fuse_inode_fsync_fh(inode.as_ref(), fh, open_id)
                };
                if let Some(res) = fuse_res {
                    res?;
                } else {
                    inode.flush_buffered()?;
                }
                return offset.owner().filesystem().sync();
            }
            if strict_sync {
                if let Some(res) = crate::fuse::fuse_inode_fsync_fh_strict(inode.as_ref(), 0, 0) {
                    res?;
                    return offset.owner().filesystem().sync();
                }
            }
            if let Some(res) = inode.sync_inode(data_only) {
                return res;
            }
            inode.flush_buffered()?;
            offset.owner().filesystem().sync()
        }
        FileType::BlockDevice => {
            if let Some(res) = crate::devfs::fsync_block_dev_inode(inode.as_ref()) {
                res
            } else {
                Err(FsError::Invalid)
            }
        }
        // Linux has no fsync for character devices, pipes, or sockets.
        _ => Err(FsError::Invalid),
    }
}

/// Complete post-publication durability for synchronous writes (`O_SYNC`,
/// `O_DSYNC`, `RWF_SYNC`, `RWF_DSYNC`). Only special non-storage object types
/// where POSIX/Linux sync is inapplicable return `Ok(())`; every failure on a
/// regular file, directory, symlink, or real block device is mapped to
/// `FsError::Io` so a failed checkpoint or unimplemented filesystem sync can
/// never be reported as a successful synchronous write (and never surfaces
/// `FsError::Again` after publication).
fn sync_write_barrier(
    inode: &Arc<dyn Inode>,
    offset: &SharedFileOffset,
    data_only: bool,
) -> Result<(), FsError> {
    match inode.stat().map_err(|_| FsError::Io)?.mode.file_type {
        FileType::Regular | FileType::Directory | FileType::Symlink | FileType::BlockDevice => {
            sync_open_file_barrier(inode, offset, data_only, true).map_err(|_| FsError::Io)
        }
        _ => Ok(()),
    }
}

/// Complete post-publication durability for `O_SYNC` / `O_DSYNC` writes on an
/// open file handle after file-offset advancement and I/O byte accounting have
/// already settled.
fn finish_open_sync_write_barrier(
    inode: &Arc<dyn Inode>,
    offset: &SharedFileOffset,
    flags: OpenFlags,
) -> Result<(), FsError> {
    if !flags.is_sync() {
        return Ok(());
    }
    let data_only = (flags.0 & OpenFlags::O_SYNC) != OpenFlags::O_SYNC;
    sync_write_barrier(inode, offset, data_only)
}

/// Combine open-file `O_SYNC`/`O_DSYNC` flags with per-call `RWF_SYNC`/`RWF_DSYNC`
/// flags so full synchronization always wins whenever either requests it.
fn finish_combined_sync_barrier(
    inode: &Arc<dyn Inode>,
    offset: &SharedFileOffset,
    open_flags: OpenFlags,
    rwf_flags: u32,
) -> Result<(), SyscallError> {
    const RWF_DSYNC: u32 = 0x0000_0002;
    const RWF_SYNC: u32 = 0x0000_0004;
    let open_sync = open_flags.is_sync();
    let rwf_sync = rwf_flags & (RWF_DSYNC | RWF_SYNC) != 0;
    if !open_sync && !rwf_sync {
        return Ok(());
    }
    let full_sync =
        (open_flags.0 & OpenFlags::O_SYNC) == OpenFlags::O_SYNC || (rwf_flags & RWF_SYNC) != 0;
    sync_write_barrier(inode, offset, !full_sync).map_err(|_| SyscallError::EIO)
}

struct FileDirectRw {
    inode: Arc<dyn Inode>,
    offset: SharedFileOffset,
    flags: OpenFlags,
    seekable: bool,
    is_dir: bool,
    is_special: bool,
    enforces_rlimit_fsize: bool,
}

impl FileDirectRw {
    /// Preserve the syscall error across the inode commit callback. Stream
    /// reads can advance a local chunk cursor without changing a file position.
    #[inline]
    fn next_read_offset(
        &self,
        start: u64,
        count: usize,
        commit_error: &mut Option<SyscallError>,
    ) -> Result<u64, FsError> {
        let next = if self.seekable {
            advance_file_offset(start, count)
        } else {
            start.checked_add(count as u64).ok_or(FsError::Overflow)
        };
        next.map_err(|error| {
            *commit_error = Some(error.into());
            FsError::Io
        })
    }
}

const READAHEAD_QUEUE_CAP: usize = 32;

struct ReadaheadJob {
    inode: Arc<dyn Inode>,
    start_page: u64,
    nr_pages: u32,
    async_marker_offset: Option<u32>,
    owner_cgroup_id: u64,
}

struct ReadaheadRing {
    slots: [Option<ReadaheadJob>; READAHEAD_QUEUE_CAP],
    head: usize,
    tail: usize,
    len: usize,
}

impl ReadaheadRing {
    const fn new() -> Self {
        Self {
            slots: [const { None }; READAHEAD_QUEUE_CAP],
            head: 0,
            tail: 0,
            len: 0,
        }
    }

    fn try_enqueue(&mut self, job: ReadaheadJob) -> bool {
        if self.len >= READAHEAD_QUEUE_CAP {
            return false;
        }
        self.slots[self.tail] = Some(job);
        self.tail = (self.tail + 1) % READAHEAD_QUEUE_CAP;
        self.len += 1;
        true
    }

    fn pop(&mut self) -> Option<ReadaheadJob> {
        if self.len == 0 {
            return None;
        }
        let job = self.slots[self.head].take();
        self.head = (self.head + 1) % READAHEAD_QUEUE_CAP;
        self.len -= 1;
        job
    }
}

static READAHEAD_QUEUE: spin::Mutex<ReadaheadRing> = spin::Mutex::new(ReadaheadRing::new());
static READAHEAD_WORK_SCHEDULED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

fn drain_unscheduled_readahead_jobs() {
    let mut dropped: [Option<ReadaheadJob>; READAHEAD_QUEUE_CAP] =
        [const { None }; READAHEAD_QUEUE_CAP];
    let mut count = 0usize;
    {
        let mut ring = READAHEAD_QUEUE.lock();
        while count < READAHEAD_QUEUE_CAP {
            let Some(job) = ring.pop() else {
                break;
            };
            dropped[count] = Some(job);
            count += 1;
        }
    }
    for slot in dropped.iter_mut().take(count) {
        drop(slot.take());
    }
}

fn readahead_work_fn(_arg: usize) {
    const MAX_JOBS_PER_RUN: usize = 4;
    for _ in 0..MAX_JOBS_PER_RUN {
        let next = READAHEAD_QUEUE.lock().pop();
        let Some(job) = next else {
            break;
        };
        let ra_bytes = (job.nr_pages as u64).saturating_mul(mm::PAGE_SIZE as u64);
        let ra_lease = if ra_bytes > 0
            && inode_is_block_io_throttled(&job.inode, kernel_core::cgroup::IoDirection::Read)
        {
            let ra_dev = inode_io_device_key(&job.inode, kernel_core::cgroup::IoDirection::Read);
            match kernel_core::cgroup::try_acquire_io_lease_nonblocking_for_device(
                job.owner_cgroup_id,
                ra_dev,
                ra_bytes,
                kernel_core::cgroup::IoDirection::Read,
            ) {
                Some(lease) => Some(lease),
                // Speculative background readahead yields when the owner's cgroup
                // is throttled instead of blocking `system_wq` or bypassing `io.max`.
                None => continue,
            }
        } else {
            None
        };
        let populated = job.inode.readahead_pages(
            job.start_page,
            job.nr_pages,
            job.async_marker_offset,
            job.owner_cgroup_id,
        );
        if let Some(lease) = ra_lease {
            let actual = (populated as u64)
                .saturating_mul(mm::PAGE_SIZE as u64)
                .min(lease.reserved_bytes());
            lease.finish(actual);
        }
    }
    READAHEAD_WORK_SCHEDULED.store(false, Ordering::Release);
    let more = READAHEAD_QUEUE.lock().len > 0;
    if more
        && READAHEAD_WORK_SCHEDULED
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        && kernel_core::workqueue::schedule_work(readahead_work_fn, 0).is_err()
    {
        READAHEAD_WORK_SCHEDULED.store(false, Ordering::Release);
        drain_unscheduled_readahead_jobs();
    }
}

fn enqueue_async_readahead(
    inode: &Arc<dyn Inode>,
    start_page: u64,
    nr_pages: u32,
    async_marker_offset: Option<u32>,
    owner_cgroup_id: u64,
) -> bool {
    let workers_ready = kernel_core::workqueue::system_wq().is_some_and(|wq| wq.workers_started());
    if !workers_ready {
        return false;
    }
    let queued = READAHEAD_QUEUE.lock().try_enqueue(ReadaheadJob {
        inode: Arc::clone(inode),
        start_page,
        nr_pages,
        async_marker_offset,
        owner_cgroup_id,
    });
    // Always attempt to kick a worker (even when the ring was already full) so
    // any backlog can resume draining once `system_wq` has capacity again.
    if READAHEAD_WORK_SCHEDULED
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
        && kernel_core::workqueue::schedule_work(readahead_work_fn, 0).is_err()
    {
        READAHEAD_WORK_SCHEDULED.store(false, Ordering::Release);
        drain_unscheduled_readahead_jobs();
        return false;
    }
    queued
}

fn trigger_adaptive_readahead(
    inode: &Arc<dyn Inode>,
    offset: &SharedFileOffset,
    read_start: u64,
    bytes_read: usize,
) {
    if bytes_read == 0 || !inode.supports_readahead() {
        return;
    }
    let page_size = mm::PAGE_SIZE as u64;
    let first_page = read_start / page_size;
    let last_page = read_start
        .saturating_add(bytes_read as u64)
        .saturating_sub(1)
        / page_size;
    let req_pages = last_page
        .saturating_sub(first_page)
        .saturating_add(1)
        .min(u32::MAX as u64) as u32;
    let hit_marker = inode.check_and_clear_readahead_marker(first_page, last_page);
    let plan = offset
        .ra_state()
        .lock()
        .plan_readahead(first_page, req_pages, hit_marker);
    if let Some(plan) = plan {
        // Capture the requesting task's authoritative cgroup BEFORE handing off
        // to `system_wq` so speculative cache pages and I/O are charged to the reader.
        let owner_cgroup_id = kernel_core::process::current_authoritative_io_cgroup_id();
        let _ = enqueue_async_readahead(
            inode,
            plan.start,
            plan.size,
            Some(plan.async_marker_offset),
            owner_cgroup_id,
        );
    }
}

impl kernel_core::poll::DirectRwInline for FileDirectRw {
    #[inline]
    fn is_console_device(&self) -> bool {
        self.inode.is_console_device()
    }

    #[inline]
    fn is_regular_file(&self) -> bool {
        self.seekable && !self.is_dir && !self.is_special && !self.inode.is_console_device()
    }

    #[inline]
    fn enforces_rlimit_fsize(&self) -> bool {
        self.is_regular_file() && self.enforces_rlimit_fsize
    }

    fn current_write_offset(&self, rwf_flags: u32) -> Option<u64> {
        const RWF_APPEND: u32 = 0x0000_0010;
        const RWF_NOAPPEND: u32 = 0x0000_0020;
        if !self.is_regular_file() {
            return None;
        }
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        let append = (cur_flags.is_append() || (rwf_flags & RWF_APPEND != 0))
            && (rwf_flags & RWF_NOAPPEND == 0);
        if append {
            self.inode.stat().ok().map(|st| st.size)
        } else {
            Some(*self.offset.lock())
        }
    }

    fn direct_io_align(&self) -> Option<usize> {
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        if cur_flags.is_direct() {
            self.inode.direct_io_align()
        } else {
            None
        }
    }

    fn is_append_mode(&self) -> bool {
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        cur_flags.is_append()
    }

    fn preflight_write(
        &self,
        offset: Option<u64>,
        len: usize,
        rwf_flags: u32,
    ) -> Result<(), SyscallError> {
        const RWF_APPEND: u32 = 0x0000_0010;
        const RWF_NOAPPEND: u32 = 0x0000_0020;

        if self.inode.is_dir() {
            return Err(SyscallError::EISDIR);
        }
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        if !cur_flags.is_writable() {
            return Err(SyscallError::EBADF);
        }
        if !self.is_special {
            if let FileLifetime::Mount(ref m) = *self.offset.owner() {
                if m.is_readonly() {
                    return Err(SyscallError::EROFS);
                }
            }
        }
        if offset.is_some() && !self.seekable {
            return Err(SyscallError::ESPIPE);
        }
        if inode_is_write_blocked(self.inode.as_ref()) {
            return Err(SyscallError::EBUSY);
        }
        let append = (cur_flags.is_append() || (rwf_flags & RWF_APPEND != 0))
            && (rwf_flags & RWF_NOAPPEND == 0);
        let seal_off = if append {
            None
        } else {
            Some(offset.unwrap_or_else(|| *self.offset.lock()))
        };
        self.inode
            .check_write_seals(seal_off, len)
            .map_err(SyscallError::from)?;
        if cur_flags.is_direct() {
            if let Some(align) = self.inode.direct_io_align() {
                if append && self.seekable {
                    if let Ok(st) = self.inode.stat() {
                        if !st.size.is_multiple_of(align as u64) {
                            return Err(SyscallError::EINVAL);
                        }
                    }
                } else {
                    let eff = offset.unwrap_or_else(|| *self.offset.lock());
                    if !eff.is_multiple_of(align as u64) {
                        return Err(SyscallError::EINVAL);
                    }
                }
            }
        }
        Ok(())
    }

    fn read_with_commit(
        &self,
        buf: &mut [u8],
        copyout: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        self.read_with_partial_commit(buf, &mut |bytes| {
            copyout(bytes)?;
            Ok(bytes.len())
        })
    }

    fn read_with_partial_commit(
        &self,
        buf: &mut [u8],
        copyout: &mut dyn FnMut(&[u8]) -> Result<usize, SyscallError>,
    ) -> Result<usize, SyscallError> {
        if !self.seekable && self.inode.is_dir() {
            return Err(SyscallError::EISDIR);
        }
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        if !cur_flags.is_readable() {
            return Err(SyscallError::EBADF);
        }
        let read_inode = self
            .inode
            .pin_data_backing()
            .unwrap_or_else(|| Arc::clone(&self.inode));
        let direct_align = if cur_flags.is_direct() {
            read_inode.direct_io_align()
        } else {
            None
        };
        let throttled =
            inode_is_block_io_throttled(&read_inode, kernel_core::cgroup::IoDirection::Read);
        let mut snap_off = *self.offset.lock();
        if let Some(align) = direct_align {
            if !buf.is_empty()
                && (!buf.len().is_multiple_of(align) || !snap_off.is_multiple_of(align as u64))
            {
                return Err(SyscallError::EINVAL);
            }
        }
        let max_progress_retries = buf
            .len()
            .div_ceil(4096)
            .saturating_add(1)
            .max(2048)
            .saturating_add(64) as u32;
        let mut no_progress_retries = 0u32;
        let mut total_prefault_retries = 0u32;
        let mut backing_attempt = 0u32;
        let (read_start, count) = loop {
            let charge_len = if throttled {
                estimate_read_charge_bytes(
                    &read_inode,
                    snap_off,
                    buf.len(),
                    direct_align,
                    self.is_special,
                )
            } else {
                buf.len()
            };
            // Only the first backing read attempt may use an outer pre-admitted
            // scope; retries after deferred copyout prefaults MUST acquire and
            // settle an independent `io.max` lease for each repeated backing read.
            let io_lease = if charge_len > 0 {
                cgroup_io_begin_inner(
                    &read_inode,
                    charge_len,
                    kernel_core::cgroup::IoDirection::Read,
                    true,
                    backing_attempt == 0,
                )
                .map_err(SyscallError::from)?
            } else {
                None
            };

            // Acquire `NonBlockingIoThrottleGuard` BEFORE `_pos_guard` (failing
            // closed with `EAGAIN` if scope slots are exhausted) so no nested
            // demand-paging fault inside `copyout` can ever sleep while holding
            // the OFD position lock. Declared AFTER `io_lease` so `_pos_guard`
            // and `no_sleep_guard` always drop before `io_lease`.
            let no_sleep_guard = if self.seekable {
                Some(kernel_core::cgroup::NonBlockingIoThrottleGuard::try_enter()?)
            } else {
                None
            };
            let _pos_guard = if self.seekable {
                Some(self.offset.lock_pos())
            } else {
                None
            };
            let read_start = *self.offset.lock();
            if self.seekable {
                checked_file_offset(read_start)?;
            }
            if let Some(align) = direct_align {
                if !buf.is_empty()
                    && (!read_start.is_multiple_of(align as u64)
                        || !buf.len().is_multiple_of(align))
                {
                    return Err(SyscallError::EINVAL);
                }
            }
            if throttled && charge_len == 0 && !buf.is_empty() {
                let live_est = estimate_read_charge_bytes(
                    &read_inode,
                    read_start,
                    buf.len(),
                    direct_align,
                    self.is_special,
                );
                if live_est == 0 {
                    drop(_pos_guard);
                    drop(no_sleep_guard);
                    return Ok(0);
                }
                drop(_pos_guard);
                drop(no_sleep_guard);
                snap_off = read_start;
                continue;
            }
            let slice_len =
                clamp_seekable_read_len(self.seekable, read_start, charge_len, direct_align);
            let slice = &mut buf[..slice_len];
            if let Some(align) = direct_align {
                if !slice.is_empty()
                    && (!read_start.is_multiple_of(align as u64)
                        || !slice.len().is_multiple_of(align))
                {
                    return Err(SyscallError::EINVAL);
                }
            }
            let mut commit_error = None;
            let mut committed_len = None;
            let mut backing_read_len = 0usize;
            let mut committed_next_offset = None;
            let staging_capacity = slice.len();
            let mut commit = |bytes: &[u8]| {
                if committed_len.is_some() {
                    return Err(FsError::Io);
                }
                if bytes.len() > staging_capacity {
                    commit_error = Some(SyscallError::EIO);
                    return Err(FsError::Io);
                }
                backing_read_len = bytes.len();
                let deliverable = if self.seekable {
                    let max_bytes = MAX_FILE_OFFSET
                        .saturating_sub(read_start)
                        .min(bytes.len() as u64) as usize;
                    if !bytes.is_empty() && max_bytes == 0 {
                        let _ =
                            self.next_read_offset(read_start, bytes.len(), &mut commit_error)?;
                    }
                    if self.is_special {
                        let _ =
                            self.next_read_offset(read_start, bytes.len(), &mut commit_error)?;
                        bytes
                    } else {
                        &bytes[..max_bytes]
                    }
                } else {
                    let _ = self.next_read_offset(read_start, bytes.len(), &mut commit_error)?;
                    bytes
                };
                let _suspend_pre_admitted = kernel_core::cgroup::SuspendPreAdmittedIoGuard::enter();
                let copy_res = copyout(deliverable);
                drop(_suspend_pre_admitted);
                match copy_res {
                    Ok(copied) => {
                        let copied = copied.min(deliverable.len());
                        if (!self.seekable || self.is_special) && copied < deliverable.len() {
                            // Destructive/non-seekable stream inodes (such as console/tty
                            // input) consume the entire peeked buffer when `commit` returns
                            // `Ok(())`. Reject a short scatter copyout so unread suffix bytes
                            // are aborted instead of silently discarded.
                            commit_error = Some(SyscallError::EFAULT);
                            return Err(FsError::Io);
                        }
                        let next_offset =
                            self.next_read_offset(read_start, copied, &mut commit_error)?;
                        committed_len = Some(copied);
                        committed_next_offset = Some(next_offset);
                        Ok(())
                    }
                    Err(error) => {
                        commit_error = Some(error);
                        Err(FsError::Io)
                    }
                }
            };
            let count_result = if direct_align.is_some() {
                match read_inode.read_direct_at(read_start, slice) {
                    Ok(n) => {
                        let n = n.min(slice.len());
                        if n > 0 {
                            commit(&slice[..n]).map(|()| n)
                        } else {
                            Ok(0)
                        }
                    }
                    Err(e) => Err(e),
                }
            } else {
                read_inode.read_at_with_commit(read_start, slice, &mut commit)
            };
            drop(commit);
            let deferred_nested = no_sleep_guard.as_ref().and_then(|g| g.take_deferred());
            if let Some(error) = commit_error {
                drop(_pos_guard);
                drop(no_sleep_guard);
                // Backing read succeeded before copyout failed: retain the
                // charge for transferred backing bytes (consistent with pread).
                if backing_read_len > 0 {
                    cgroup_io_finish(io_lease, backing_read_len);
                }
                if let Some(def) = deferred_nested {
                    if no_progress_retries < 64 && total_prefault_retries < max_progress_retries {
                        total_prefault_retries += 1;
                        backing_attempt = backing_attempt.saturating_add(1);
                        let faulted = if let Some((va, len, is_write)) = def.user_range {
                            kernel_core::usercopy::prefault_user_range_blocking_for_target(
                                def.target, va, len, is_write,
                            )?
                        } else {
                            0
                        };
                        if faulted > 0 {
                            no_progress_retries = 0;
                        } else {
                            no_progress_retries += 1;
                            kernel_core::cgroup::sleep_deferred_io_throttle_outside_locks(
                                def.wait_until_ns,
                            )
                            .map_err(|st| match st {
                                kernel_core::cgroup::IoThrottleStatus::Interrupted => {
                                    SyscallError::EINTR
                                }
                                kernel_core::cgroup::IoThrottleStatus::OutOfMemory => {
                                    SyscallError::ENOMEM
                                }
                                _ => SyscallError::EAGAIN,
                            })?;
                        }
                        snap_off = *self.offset.lock();
                        continue;
                    }
                }
                return Err(error);
            }
            let count = match (count_result, committed_len) {
                (Ok(0), None) => 0,
                (Ok(_), Some(committed)) | (Err(_), Some(committed)) => committed.min(slice.len()),
                (Ok(_), None) => return Err(SyscallError::from(FsError::Io)),
                (Err(error), None) => return Err(SyscallError::from(error)),
            };
            if self.seekable {
                if let Some(next_offset) = committed_next_offset {
                    *self.offset.lock() = next_offset;
                }
            }
            drop(_pos_guard);
            drop(no_sleep_guard);
            cgroup_io_finish(io_lease, backing_read_len.max(count));
            break (read_start, count);
        };
        if count > 0 && direct_align.is_none() && self.seekable && !self.is_special && !self.is_dir
        {
            trigger_adaptive_readahead(&self.inode, &self.offset, read_start, count);
        }
        Ok(count)
    }

    fn read_uninit_with_commit(
        &self,
        buf: &mut [core::mem::MaybeUninit<u8>],
        copyout: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        if !self.seekable && self.inode.is_dir() {
            return Err(SyscallError::EISDIR);
        }
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        if !cur_flags.is_readable() {
            return Err(SyscallError::EBADF);
        }
        let read_inode = self
            .inode
            .pin_data_backing()
            .unwrap_or_else(|| Arc::clone(&self.inode));
        let direct_align = if cur_flags.is_direct() {
            read_inode.direct_io_align()
        } else {
            None
        };
        let throttled =
            inode_is_block_io_throttled(&read_inode, kernel_core::cgroup::IoDirection::Read);
        let mut snap_off = *self.offset.lock();
        if let Some(align) = direct_align {
            if !buf.is_empty()
                && (!buf.len().is_multiple_of(align) || !snap_off.is_multiple_of(align as u64))
            {
                return Err(SyscallError::EINVAL);
            }
        }
        let max_progress_retries = buf
            .len()
            .div_ceil(4096)
            .saturating_add(1)
            .max(2048)
            .saturating_add(64) as u32;
        let mut no_progress_retries = 0u32;
        let mut total_prefault_retries = 0u32;
        let mut backing_attempt = 0u32;
        let (read_start, count) = loop {
            let charge_len = if throttled {
                estimate_read_charge_bytes(
                    &read_inode,
                    snap_off,
                    buf.len(),
                    direct_align,
                    self.is_special,
                )
            } else {
                buf.len()
            };
            let io_lease = if charge_len > 0 {
                cgroup_io_begin_inner(
                    &read_inode,
                    charge_len,
                    kernel_core::cgroup::IoDirection::Read,
                    true,
                    backing_attempt == 0,
                )
                .map_err(SyscallError::from)?
            } else {
                None
            };
            let no_sleep_guard = if self.seekable {
                Some(kernel_core::cgroup::NonBlockingIoThrottleGuard::try_enter()?)
            } else {
                None
            };
            let _pos_guard = if self.seekable {
                Some(self.offset.lock_pos())
            } else {
                None
            };
            let read_start = *self.offset.lock();
            if self.seekable {
                checked_file_offset(read_start)?;
            }
            if let Some(align) = direct_align {
                if !buf.is_empty()
                    && (!read_start.is_multiple_of(align as u64)
                        || !buf.len().is_multiple_of(align))
                {
                    return Err(SyscallError::EINVAL);
                }
            }
            if throttled && charge_len == 0 && !buf.is_empty() {
                let live_est = estimate_read_charge_bytes(
                    &read_inode,
                    read_start,
                    buf.len(),
                    direct_align,
                    self.is_special,
                );
                if live_est == 0 {
                    drop(_pos_guard);
                    drop(no_sleep_guard);
                    return Ok(0);
                }
                drop(_pos_guard);
                drop(no_sleep_guard);
                snap_off = read_start;
                continue;
            }
            let slice_len =
                clamp_seekable_read_len(self.seekable, read_start, charge_len, direct_align);
            let slice = &mut buf[..slice_len];
            if let Some(align) = direct_align {
                if !slice.is_empty()
                    && (!read_start.is_multiple_of(align as u64)
                        || !slice.len().is_multiple_of(align))
                {
                    return Err(SyscallError::EINVAL);
                }
            }
            let mut commit_error = None;
            let mut committed_len = None;
            let mut backing_read_len = 0usize;
            let mut committed_next_offset = None;
            let staging_capacity = slice.len();
            let mut commit = |bytes: &[u8]| {
                if committed_len.is_some() {
                    return Err(FsError::Io);
                }
                if bytes.len() > staging_capacity {
                    commit_error = Some(SyscallError::EIO);
                    return Err(FsError::Io);
                }
                backing_read_len = bytes.len();
                let next_offset =
                    self.next_read_offset(read_start, bytes.len(), &mut commit_error)?;
                let _suspend_pre_admitted = kernel_core::cgroup::SuspendPreAdmittedIoGuard::enter();
                let copy_res = copyout(bytes);
                drop(_suspend_pre_admitted);
                match copy_res {
                    Ok(()) => {
                        committed_len = Some(bytes.len());
                        committed_next_offset = Some(next_offset);
                        Ok(())
                    }
                    Err(error) => {
                        commit_error = Some(error);
                        Err(FsError::Io)
                    }
                }
            };
            let count_result = if direct_align.is_some() {
                // SAFETY: zero-initialize before exposing `&mut [u8]` to direct reader.
                unsafe {
                    core::ptr::write_bytes(slice.as_mut_ptr().cast::<u8>(), 0, slice.len());
                    let raw_slice = core::slice::from_raw_parts_mut(
                        slice.as_mut_ptr().cast::<u8>(),
                        slice.len(),
                    );
                    match read_inode.read_direct_at(read_start, raw_slice) {
                        Ok(n) => {
                            let n = n.min(raw_slice.len());
                            if n > 0 {
                                commit(&raw_slice[..n]).map(|()| n)
                            } else {
                                Ok(0)
                            }
                        }
                        Err(e) => Err(e),
                    }
                }
            } else {
                read_inode.read_at_uninit_with_commit(read_start, slice, &mut commit)
            };
            drop(commit);
            let deferred_nested = no_sleep_guard.as_ref().and_then(|g| g.take_deferred());
            if let Some(error) = commit_error {
                drop(_pos_guard);
                drop(no_sleep_guard);
                if backing_read_len > 0 {
                    cgroup_io_finish(io_lease, backing_read_len);
                }
                if let Some(def) = deferred_nested {
                    if no_progress_retries < 64 && total_prefault_retries < max_progress_retries {
                        total_prefault_retries += 1;
                        backing_attempt = backing_attempt.saturating_add(1);
                        let faulted = if let Some((va, len, is_write)) = def.user_range {
                            kernel_core::usercopy::prefault_user_range_blocking_for_target(
                                def.target, va, len, is_write,
                            )?
                        } else {
                            0
                        };
                        if faulted > 0 {
                            no_progress_retries = 0;
                        } else {
                            no_progress_retries += 1;
                            kernel_core::cgroup::sleep_deferred_io_throttle_outside_locks(
                                def.wait_until_ns,
                            )
                            .map_err(|st| match st {
                                kernel_core::cgroup::IoThrottleStatus::Interrupted => {
                                    SyscallError::EINTR
                                }
                                kernel_core::cgroup::IoThrottleStatus::OutOfMemory => {
                                    SyscallError::ENOMEM
                                }
                                _ => SyscallError::EAGAIN,
                            })?;
                        }
                        snap_off = *self.offset.lock();
                        continue;
                    }
                }
                return Err(error);
            }
            let count = match (count_result, committed_len) {
                (Ok(0), None) => 0,
                (Ok(_), Some(committed)) | (Err(_), Some(committed)) => committed.min(slice.len()),
                (Ok(_), None) => return Err(SyscallError::from(FsError::Io)),
                (Err(error), None) => return Err(SyscallError::from(error)),
            };
            if self.seekable {
                if let Some(next_offset) = committed_next_offset {
                    *self.offset.lock() = next_offset;
                }
            }
            drop(_pos_guard);
            drop(no_sleep_guard);
            cgroup_io_finish(io_lease, count);
            break (read_start, count);
        };
        if count > 0 {
            if direct_align.is_none() && self.seekable && !self.is_special && !self.is_dir {
                trigger_adaptive_readahead(&self.inode, &self.offset, read_start, count);
            }
            emit_file_io_notify(
                &self.inode,
                &self.offset,
                self.flags,
                kernel_core::fs_notify::IN_ACCESS,
            );
        }
        Ok(count)
    }

    fn read_chunked_with_commit(
        &self,
        scratch: &mut [u8],
        total_count: usize,
        copyout: &mut dyn FnMut(usize, &[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        if !self.seekable && self.inode.is_dir() {
            return Err(SyscallError::EISDIR);
        }
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        if !cur_flags.is_readable() {
            return Err(SyscallError::EBADF);
        }
        if total_count == 0 || scratch.is_empty() {
            return Ok(0);
        }
        let read_inode = self
            .inode
            .pin_data_backing()
            .unwrap_or_else(|| Arc::clone(&self.inode));
        let direct_align = if cur_flags.is_direct() {
            read_inode.direct_io_align()
        } else {
            None
        };
        let chunk_cap = if let Some(align) = direct_align {
            if !total_count.is_multiple_of(align) {
                return Err(SyscallError::EINVAL);
            }
            let cap = if align > 1 {
                scratch.len() - (scratch.len() % align)
            } else {
                scratch.len()
            };
            if cap == 0 {
                return Err(SyscallError::EINVAL);
            }
            cap
        } else {
            scratch.len()
        };
        let throttled =
            inode_is_block_io_throttled(&read_inode, kernel_core::cgroup::IoDirection::Read);
        let mut snap_off = *self.offset.lock();
        if let Some(align) = direct_align {
            if !snap_off.is_multiple_of(align as u64) {
                return Err(SyscallError::EINVAL);
            }
        }
        let max_progress_retries = total_count
            .div_ceil(4096)
            .saturating_add(1)
            .max(2048)
            .saturating_add(64) as u32;
        let mut no_progress_retries = 0u32;
        let mut total_prefault_retries = 0u32;
        let mut backing_attempt = 0u32;

        let (initial_start, total_read) = loop {
            let charge_len = if throttled {
                estimate_read_charge_bytes(
                    &read_inode,
                    snap_off,
                    total_count,
                    direct_align,
                    self.is_special,
                )
            } else {
                total_count
            };
            let io_lease = if charge_len > 0 {
                cgroup_io_begin_inner(
                    &read_inode,
                    charge_len,
                    kernel_core::cgroup::IoDirection::Read,
                    true,
                    backing_attempt == 0,
                )
                .map_err(SyscallError::from)?
            } else {
                None
            };
            // Hold a single sleepable per-OFD `_pos_guard` across all chunks so
            // concurrent `read`/`write`/`lseek` on the same open file description
            // observe POSIX-atomic offset advancement across > 64 KiB reads.
            let no_sleep_guard = if self.seekable {
                Some(kernel_core::cgroup::NonBlockingIoThrottleGuard::try_enter()?)
            } else {
                None
            };
            let _pos_guard = if self.seekable {
                Some(self.offset.lock_pos())
            } else {
                None
            };
            let initial_start = *self.offset.lock();
            if self.seekable {
                checked_file_offset(initial_start)?;
            }
            if let Some(align) = direct_align {
                if !initial_start.is_multiple_of(align as u64) {
                    return Err(SyscallError::EINVAL);
                }
            }
            if throttled && charge_len == 0 {
                let live_est = estimate_read_charge_bytes(
                    &read_inode,
                    initial_start,
                    total_count,
                    direct_align,
                    self.is_special,
                );
                if live_est == 0 {
                    drop(_pos_guard);
                    drop(no_sleep_guard);
                    return Ok(0);
                }
                drop(_pos_guard);
                drop(no_sleep_guard);
                snap_off = initial_start;
                continue;
            }

            let target_len = charge_len.min(total_count);
            let mut cur_off = initial_start;
            let mut total_read = 0usize;
            let mut total_backing = 0usize;
            let mut retry_prefault: Option<kernel_core::cgroup::DeferredNestedIoThrottle> = None;
            let mut fatal_err: Option<SyscallError> = None;

            while total_read < target_len {
                if self.seekable && cur_off == MAX_FILE_OFFSET && total_read > 0 {
                    break;
                }
                let raw_chunk = (target_len - total_read).min(chunk_cap);
                let mut chunk =
                    clamp_seekable_read_len(self.seekable, cur_off, raw_chunk, direct_align);
                if let Some(align) = direct_align {
                    if align > 1 {
                        chunk -= chunk % align;
                        if chunk == 0 {
                            break;
                        }
                    }
                }
                let slice = &mut scratch[..chunk];
                let mut commit_error = None;
                let mut committed_len = None;
                let mut backing_read_len = 0usize;
                let mut committed_next_offset = None;
                let staging_capacity = slice.len();
                let count_result = {
                    let mut commit = |bytes: &[u8]| {
                        if committed_len.is_some() {
                            return Err(FsError::Io);
                        }
                        if bytes.len() > staging_capacity {
                            commit_error = Some(SyscallError::EIO);
                            return Err(FsError::Io);
                        }
                        backing_read_len = bytes.len();
                        let next_offset =
                            self.next_read_offset(cur_off, bytes.len(), &mut commit_error)?;
                        let _suspend_pre_admitted =
                            kernel_core::cgroup::SuspendPreAdmittedIoGuard::enter();
                        let copy_res = copyout(total_read, bytes);
                        drop(_suspend_pre_admitted);
                        match copy_res {
                            Ok(()) => {
                                committed_len = Some(bytes.len());
                                committed_next_offset = Some(next_offset);
                                Ok(())
                            }
                            Err(error) => {
                                commit_error = Some(error);
                                Err(FsError::Io)
                            }
                        }
                    };
                    if direct_align.is_some() {
                        match read_inode.read_direct_at(cur_off, slice) {
                            Ok(n) => {
                                let n = n.min(slice.len());
                                if n > 0 {
                                    commit(&slice[..n]).map(|()| n)
                                } else {
                                    Ok(0)
                                }
                            }
                            Err(e) => Err(e),
                        }
                    } else {
                        read_inode.read_at_with_commit(cur_off, slice, &mut commit)
                    }
                };
                total_backing = total_backing.saturating_add(backing_read_len);
                let deferred_nested = no_sleep_guard.as_ref().and_then(|g| g.take_deferred());
                if let Some(error) = commit_error {
                    if total_read == 0 {
                        if let Some(def) = deferred_nested {
                            if no_progress_retries < 64
                                && total_prefault_retries < max_progress_retries
                            {
                                retry_prefault = Some(def);
                            } else {
                                fatal_err = Some(error);
                            }
                        } else {
                            fatal_err = Some(error);
                        }
                    }
                    break;
                }
                let n = match (count_result, committed_len) {
                    (Ok(0), None) => break,
                    (Ok(_), Some(committed)) | (Err(_), Some(committed)) => {
                        committed.min(slice.len())
                    }
                    (Ok(_), None) => {
                        if total_read == 0 {
                            fatal_err = Some(SyscallError::from(FsError::Io));
                        }
                        break;
                    }
                    (Err(error), None) => {
                        if total_read == 0 {
                            fatal_err = Some(SyscallError::from(error));
                        }
                        break;
                    }
                };
                total_read = total_read.saturating_add(n);
                if let Some(next_offset) = committed_next_offset {
                    cur_off = next_offset;
                    if self.seekable {
                        *self.offset.lock() = next_offset;
                    }
                }
                if n < slice.len() {
                    break;
                }
                if total_read < target_len {
                    if kernel_core::current_pid()
                        .and_then(kernel_core::signal::pending_fatal_signal)
                        .is_some()
                    {
                        break;
                    }
                    // Yield strictly without running deferred VFS/softirq
                    // drains while `_pos_guard`, `no_sleep_guard`, and
                    // `io_lease` remain held across chunks.
                    if kernel_core::scheduler_hook::is_need_resched_pending() {
                        kernel_core::scheduler_hook::force_reschedule();
                    }
                }
            }

            drop(_pos_guard);
            drop(no_sleep_guard);
            if let Some(def) = retry_prefault {
                if total_backing > 0 {
                    cgroup_io_finish(io_lease, total_backing);
                }
                total_prefault_retries += 1;
                backing_attempt = backing_attempt.saturating_add(1);
                let faulted = if let Some((va, len, is_write)) = def.user_range {
                    kernel_core::usercopy::prefault_user_range_blocking_for_target(
                        def.target, va, len, is_write,
                    )?
                } else {
                    0
                };
                if faulted > 0 {
                    no_progress_retries = 0;
                } else {
                    no_progress_retries += 1;
                    kernel_core::cgroup::sleep_deferred_io_throttle_outside_locks(
                        def.wait_until_ns,
                    )
                    .map_err(|st| match st {
                        kernel_core::cgroup::IoThrottleStatus::Interrupted => SyscallError::EINTR,
                        kernel_core::cgroup::IoThrottleStatus::OutOfMemory => SyscallError::ENOMEM,
                        _ => SyscallError::EAGAIN,
                    })?;
                }
                snap_off = *self.offset.lock();
                continue;
            }
            if let Some(error) = fatal_err {
                if total_backing > 0 {
                    cgroup_io_finish(io_lease, total_backing);
                }
                return Err(error);
            }
            cgroup_io_finish(io_lease, total_backing.max(total_read));
            break (initial_start, total_read);
        };

        if total_read > 0 {
            if direct_align.is_none() && self.seekable && !self.is_special && !self.is_dir {
                trigger_adaptive_readahead(&self.inode, &self.offset, initial_start, total_read);
            }
            emit_file_io_notify(
                &self.inode,
                &self.offset,
                self.flags,
                kernel_core::fs_notify::IN_ACCESS,
            );
        }
        Ok(total_read)
    }

    fn write(&self, buf: &[u8]) -> Result<usize, SyscallError> {
        let written = self.write_flags(buf, 0)?;
        if written > 0 {
            self.sync_barrier(0)?;
        }
        Ok(written)
    }

    fn write_flags(&self, buf: &[u8], rwf_flags: u32) -> Result<usize, SyscallError> {
        self.write_flags_with_rlimit(
            buf,
            rwf_flags,
            kernel_core::process::current_rlimit_fsize(),
            kernel_core::process::current_pid(),
        )
    }

    fn write_flags_with_rlimit(
        &self,
        buf: &[u8],
        rwf_flags: u32,
        rlimit_fsize: u64,
        sigxfsz_pid: Option<kernel_core::process::ProcessId>,
    ) -> Result<usize, SyscallError> {
        // Linux RWF_* bitmask values (uapi/linux/fs.h)
        const RWF_DSYNC: u32 = 0x0000_0002;
        const RWF_SYNC: u32 = 0x0000_0004;
        const RWF_APPEND: u32 = 0x0000_0010;
        const RWF_NOAPPEND: u32 = 0x0000_0020;

        if self.inode.is_dir() {
            return Err(SyscallError::EISDIR);
        }
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        if !cur_flags.is_writable() {
            return Err(SyscallError::EBADF);
        }
        if !self.is_special {
            if let FileLifetime::Mount(ref m) = *self.offset.owner() {
                if m.is_readonly() {
                    return Err(SyscallError::EROFS);
                }
            }
        }
        if inode_is_write_blocked(self.inode.as_ref()) {
            return Err(SyscallError::EBUSY);
        }
        let sync = cur_flags.is_sync() || (rwf_flags & (RWF_DSYNC | RWF_SYNC) != 0);
        let direct_align = if cur_flags.is_direct() {
            self.inode.direct_io_align()
        } else {
            None
        };
        let append = (cur_flags.is_append() || (rwf_flags & RWF_APPEND != 0))
            && (rwf_flags & RWF_NOAPPEND == 0);
        let rlim_fsize = if self.enforces_rlimit_fsize() && !buf.is_empty() {
            rlimit_fsize
        } else {
            kernel_core::process::RLIM_INFINITY
        };
        if rlim_fsize != kernel_core::process::RLIM_INFINITY {
            let seal_off = if append {
                None
            } else {
                Some(*self.offset.lock())
            };
            self.inode
                .check_write_seals(seal_off, buf.len())
                .map_err(SyscallError::from)?;
        }
        if let Some(align) = direct_align {
            if !buf.is_empty() {
                if !buf.len().is_multiple_of(align) {
                    return Err(SyscallError::EINVAL);
                }
                if append && self.seekable {
                    if let Ok(st) = self.inode.stat() {
                        if !st.size.is_multiple_of(align as u64) {
                            return Err(SyscallError::EINVAL);
                        }
                    }
                } else {
                    let snap_off = *self.offset.lock();
                    if !snap_off.is_multiple_of(align as u64) {
                        return Err(SyscallError::EINVAL);
                    }
                }
            }
        }
        if rlim_fsize != kernel_core::process::RLIM_INFINITY {
            if append && self.seekable {
                let eof = self.inode.stat().map_err(SyscallError::from)?.size;
                if rlimit_fsize_clamp_len(rlim_fsize, eof, buf.len(), direct_align).is_none() {
                    if let Some(pid) = sigxfsz_pid {
                        kernel_core::process::deliver_sigxfsz_to_pid(pid);
                    }
                    return Err(SyscallError::EFBIG);
                }
            } else if rlim_fsize == 0 {
                if let Some(pid) = sigxfsz_pid {
                    kernel_core::process::deliver_sigxfsz_to_pid(pid);
                }
                return Err(SyscallError::EFBIG);
            }
        }
        let charge_len = if rlim_fsize != kernel_core::process::RLIM_INFINITY {
            buf.len()
                .min(usize::try_from(rlim_fsize).unwrap_or(usize::MAX))
        } else {
            buf.len()
        };
        let io_lease = cgroup_io_begin(
            &self.inode,
            charge_len,
            kernel_core::cgroup::IoDirection::Write,
            true,
        )
        .map_err(SyscallError::from)?;
        // match `FileHandle::write` — use inode-level
        // atomic `append_write*` for O_APPEND / RWF_APPEND (overridden by Linux 6.9+
        // RWF_NOAPPEND) and `write_buffered_at` for non-O_SYNC writes so ext2
        // buffered writeback and multi-FD append atomicity are preserved identically,
        // serialized via the sleepable per-OFD `pos_lock` without holding
        // `SharedFileOffset` spinlock across I/O.
        let _pos_guard = if self.seekable {
            Some(self.offset.lock_pos())
        } else {
            None
        };
        if append && self.seekable {
            let (written, final_offset) = if rlim_fsize != kernel_core::process::RLIM_INFINITY {
                match self
                    .inode
                    .append_write_limited(buf, rlim_fsize, direct_align, sync)
                {
                    Ok(Some(pair)) => pair,
                    Ok(None) => {
                        drop(_pos_guard);
                        drop(io_lease);
                        if let Some(pid) = sigxfsz_pid {
                            kernel_core::process::deliver_sigxfsz_to_pid(pid);
                        }
                        return Err(SyscallError::EFBIG);
                    }
                    Err(e) => return Err(SyscallError::from(e)),
                }
            } else if direct_align.is_some() {
                self.inode
                    .append_write_direct(buf, false)
                    .map_err(SyscallError::from)?
            } else if sync {
                self.inode.append_write(buf).map_err(SyscallError::from)?
            } else {
                self.inode
                    .append_write_buffered(buf)
                    .map_err(SyscallError::from)?
            };
            let offset_res = if self.seekable {
                checked_file_offset(final_offset).map(Some)
            } else {
                Ok(None)
            };
            if let Ok(Some(next)) = offset_res {
                *self.offset.lock() = next;
            }
            drop(_pos_guard);
            cgroup_io_finish(io_lease, written);
            if written > 0 {
                maybe_clear_setid_on_modify(&self.inode);
                crate::manager::operations::invalidate_exec_image_cache_ino(self.inode.ino());
                emit_file_io_notify(
                    &self.inode,
                    &self.offset,
                    self.flags,
                    kernel_core::fs_notify::IN_MODIFY,
                );
            }
            offset_res.map_err(SyscallError::from)?;
            return Ok(written);
        }
        let write_pos = *self.offset.lock();
        if let Some(align) = direct_align {
            if !buf.is_empty() && !write_pos.is_multiple_of(align as u64) {
                return Err(SyscallError::EINVAL);
            }
        }
        let buf = if rlim_fsize != kernel_core::process::RLIM_INFINITY {
            match kernel_core::process::check_rlimit_fsize_write_aligned(
                rlim_fsize,
                write_pos,
                buf.len(),
                direct_align,
                None,
            ) {
                Ok(allowed) => &buf[..allowed],
                Err(e) => {
                    drop(_pos_guard);
                    drop(io_lease);
                    if e == SyscallError::EFBIG {
                        if let Some(pid) = sigxfsz_pid {
                            kernel_core::process::deliver_sigxfsz_to_pid(pid);
                        }
                    }
                    return Err(e);
                }
            }
        } else {
            buf
        };
        if self.seekable {
            advance_file_offset(write_pos, buf.len())?;
        }
        let written = if direct_align.is_some() {
            self.inode.write_direct_at(write_pos, buf, false)
        } else if !self.seekable && cur_flags.is_nonblock() {
            self.inode.write_at_nonblock(write_pos, buf)
        } else if sync {
            self.inode.write_at(write_pos, buf)
        } else {
            self.inode.write_buffered_at(write_pos, buf)
        }
        .map_err(SyscallError::from)?;
        if self.seekable && written > 0 {
            *self.offset.lock() = advance_file_offset(write_pos, written)?;
        }
        drop(_pos_guard);
        cgroup_io_finish(io_lease, written);
        if written > 0 {
            maybe_clear_setid_on_modify(&self.inode);
            crate::manager::operations::invalidate_exec_image_cache_ino(self.inode.ino());
            emit_file_io_notify(
                &self.inode,
                &self.offset,
                self.flags,
                kernel_core::fs_notify::IN_MODIFY,
            );
        }
        Ok(written)
    }

    fn pread(&self, offset: u64, buf: &mut [u8]) -> Result<usize, SyscallError> {
        if self.is_dir {
            return Err(SyscallError::EISDIR);
        }
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        if !cur_flags.is_readable() {
            return Err(SyscallError::EBADF);
        }
        if !self.seekable {
            return Err(SyscallError::ESPIPE);
        }
        checked_file_offset(offset).map_err(SyscallError::from)?;
        let read_inode = self
            .inode
            .pin_data_backing()
            .unwrap_or_else(|| Arc::clone(&self.inode));
        let direct_align = if cur_flags.is_direct() {
            read_inode.direct_io_align()
        } else {
            None
        };
        if let Some(align) = direct_align {
            if !buf.is_empty()
                && (!offset.is_multiple_of(align as u64) || !buf.len().is_multiple_of(align))
            {
                return Err(SyscallError::EINVAL);
            }
        }
        let max_len = clamp_seekable_read_len(true, offset, buf.len(), direct_align);
        let bounded_buf = &mut buf[..max_len];
        let charge_len =
            if inode_is_block_io_throttled(&read_inode, kernel_core::cgroup::IoDirection::Read) {
                estimate_read_charge_bytes(
                    &read_inode,
                    offset,
                    bounded_buf.len(),
                    direct_align,
                    self.is_special,
                )
            } else {
                bounded_buf.len()
            };
        if charge_len == 0 && !bounded_buf.is_empty() {
            return Ok(0);
        }
        let io_lease = cgroup_io_begin(
            &read_inode,
            charge_len,
            kernel_core::cgroup::IoDirection::Read,
            true,
        )
        .map_err(SyscallError::from)?;
        let slice = &mut bounded_buf[..charge_len];
        let count = if direct_align.is_some() {
            read_inode
                .read_direct_at(offset, slice)
                .map_err(SyscallError::from)?
        } else {
            read_inode
                .read_at(offset, slice)
                .map_err(SyscallError::from)?
        };
        if count > slice.len() {
            return Err(SyscallError::EIO);
        }
        cgroup_io_finish(io_lease, count);
        if count > 0 {
            advance_file_offset(offset, count).map_err(SyscallError::from)?;
            if direct_align.is_none() && self.seekable && !self.is_special && !self.is_dir {
                trigger_adaptive_readahead(&self.inode, &self.offset, offset, count);
            }
            emit_file_io_notify(
                &self.inode,
                &self.offset,
                self.flags,
                kernel_core::fs_notify::IN_ACCESS,
            );
        }
        Ok(count)
    }

    fn pwrite(&self, offset: u64, data: &[u8]) -> Result<usize, SyscallError> {
        let written = self.pwrite_flags(offset, data, 0)?;
        if written > 0 {
            self.sync_barrier(0)?;
        }
        Ok(written)
    }

    fn pwrite_flags(
        &self,
        offset: u64,
        data: &[u8],
        rwf_flags: u32,
    ) -> Result<usize, SyscallError> {
        self.pwrite_flags_with_rlimit(
            offset,
            data,
            rwf_flags,
            kernel_core::process::current_rlimit_fsize(),
            kernel_core::process::current_pid(),
        )
    }

    fn pwrite_flags_with_rlimit(
        &self,
        offset: u64,
        data: &[u8],
        rwf_flags: u32,
        rlimit_fsize: u64,
        sigxfsz_pid: Option<kernel_core::process::ProcessId>,
    ) -> Result<usize, SyscallError> {
        // Linux RWF_* bitmask values (uapi/linux/fs.h)
        const RWF_DSYNC: u32 = 0x0000_0002;
        const RWF_SYNC: u32 = 0x0000_0004;
        const RWF_APPEND: u32 = 0x0000_0010;
        const RWF_NOAPPEND: u32 = 0x0000_0020;

        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        if !cur_flags.is_writable() {
            return Err(SyscallError::EBADF);
        }
        if !self.is_special {
            if let FileLifetime::Mount(ref m) = *self.offset.owner() {
                if m.is_readonly() {
                    return Err(SyscallError::EROFS);
                }
            }
        }
        if !self.seekable {
            return Err(SyscallError::ESPIPE);
        }
        if inode_is_write_blocked(self.inode.as_ref()) {
            return Err(SyscallError::EBUSY);
        }
        let sync = cur_flags.is_sync() || (rwf_flags & (RWF_DSYNC | RWF_SYNC) != 0);
        let direct_align = if cur_flags.is_direct() {
            self.inode.direct_io_align()
        } else {
            None
        };
        // Linux 6.9+ RWF_NOAPPEND overrides O_APPEND for this positioned write.
        let append = (cur_flags.is_append() || (rwf_flags & RWF_APPEND != 0))
            && (rwf_flags & RWF_NOAPPEND == 0);
        if !append {
            checked_file_offset(offset).map_err(SyscallError::from)?;
        }
        let rlim_fsize = if self.enforces_rlimit_fsize() && !data.is_empty() {
            rlimit_fsize
        } else {
            kernel_core::process::RLIM_INFINITY
        };
        if rlim_fsize != kernel_core::process::RLIM_INFINITY {
            let seal_off = if append { None } else { Some(offset) };
            self.inode
                .check_write_seals(seal_off, data.len())
                .map_err(SyscallError::from)?;
        }
        if let Some(align) = direct_align {
            if !data.is_empty() {
                if !data.len().is_multiple_of(align) {
                    return Err(SyscallError::EINVAL);
                }
                if append {
                    if let Ok(st) = self.inode.stat() {
                        if !st.size.is_multiple_of(align as u64) {
                            return Err(SyscallError::EINVAL);
                        }
                    }
                } else if !offset.is_multiple_of(align as u64) {
                    return Err(SyscallError::EINVAL);
                }
            }
        }
        let (data, charge_len) = if rlim_fsize != kernel_core::process::RLIM_INFINITY {
            if append {
                let eof = self.inode.stat().map_err(SyscallError::from)?.size;
                if rlimit_fsize_clamp_len(rlim_fsize, eof, data.len(), direct_align).is_none() {
                    if let Some(pid) = sigxfsz_pid {
                        kernel_core::process::deliver_sigxfsz_to_pid(pid);
                    }
                    return Err(SyscallError::EFBIG);
                }
                let cap = data
                    .len()
                    .min(usize::try_from(rlim_fsize).unwrap_or(usize::MAX));
                (data, cap)
            } else {
                let allowed = kernel_core::process::check_rlimit_fsize_write_aligned(
                    rlim_fsize,
                    offset,
                    data.len(),
                    direct_align,
                    sigxfsz_pid,
                )?;
                (&data[..allowed], allowed)
            }
        } else {
            (data, data.len())
        };
        if !append {
            advance_file_offset(offset, data.len()).map_err(SyscallError::from)?;
        }
        let io_lease = cgroup_io_begin(
            &self.inode,
            charge_len,
            kernel_core::cgroup::IoDirection::Write,
            true,
        )
        .map_err(SyscallError::from)?;
        let (count, append_final_offset) = if append {
            let (c, final_offset) = if rlim_fsize != kernel_core::process::RLIM_INFINITY {
                match self
                    .inode
                    .append_write_limited(data, rlim_fsize, direct_align, sync)
                {
                    Ok(Some(pair)) => pair,
                    Ok(None) => {
                        drop(io_lease);
                        if let Some(pid) = sigxfsz_pid {
                            kernel_core::process::deliver_sigxfsz_to_pid(pid);
                        }
                        return Err(SyscallError::EFBIG);
                    }
                    Err(e) => return Err(SyscallError::from(e)),
                }
            } else if direct_align.is_some() {
                self.inode
                    .append_write_direct(data, false)
                    .map_err(SyscallError::from)?
            } else if sync {
                self.inode.append_write(data).map_err(SyscallError::from)?
            } else {
                self.inode
                    .append_write_buffered(data)
                    .map_err(SyscallError::from)?
            };
            (c, Some(final_offset))
        } else {
            let c = if direct_align.is_some() {
                self.inode
                    .write_direct_at(offset, data, false)
                    .map_err(SyscallError::from)?
            } else if sync {
                self.inode
                    .write_at(offset, data)
                    .map_err(SyscallError::from)?
            } else {
                self.inode
                    .write_buffered_at(offset, data)
                    .map_err(SyscallError::from)?
            };
            (c, None)
        };
        if count > data.len() {
            return Err(SyscallError::EIO);
        }
        cgroup_io_finish(io_lease, count);
        if count > 0 {
            maybe_clear_setid_on_modify(&self.inode);
            crate::manager::operations::invalidate_exec_image_cache_ino(self.inode.ino());
            emit_file_io_notify(
                &self.inode,
                &self.offset,
                self.flags,
                kernel_core::fs_notify::IN_MODIFY,
            );
        }
        if let Some(final_offset) = append_final_offset {
            checked_file_offset(final_offset).map_err(SyscallError::from)?;
        }
        Ok(count)
    }

    fn sync_barrier(&self, rwf_flags: u32) -> Result<(), SyscallError> {
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        finish_combined_sync_barrier(&self.inode, &self.offset, cur_flags, rwf_flags)
    }
}

impl FileOps for FileHandle {
    fn statmount_pin(&self) -> Option<Arc<dyn core::any::Any + Send + Sync>> {
        Some(self.pinned_mount()?.clone())
    }

    fn open_file_identity(&self) -> usize {
        self.offset.description_identity()
    }

    fn direct_rw_arm(&self) -> Option<kernel_core::poll::OwnedDirectRw> {
        if self.offset.fifo_end().is_some()
            || self.offset.pty_end().is_some()
            || self.offset.tuntap_end().is_some()
            || self.offset.fuse_end().is_some()
            || self.offset.evdev_end().is_some()
            || self.offset.fuse_open().is_some()
            || self.offset.has_pending_context()
            || crate::devfs::is_drm_card_inode(self.inode.as_ref())
        {
            return None;
        }
        Some(kernel_core::poll::OwnedDirectRw::from_inline_ops(
            FileDirectRw {
                inode: Arc::clone(&self.inode),
                offset: self.offset.clone(),
                flags: self.flags,
                seekable: self.seekable,
                is_dir: self.is_dir_cached(),
                is_special: self.is_special_cached(),
                enforces_rlimit_fsize: self.enforces_rlimit_fsize(),
            },
        ))
    }

    fn is_io_throttled(&self, op: kernel_core::cgroup::IoDirection) -> bool {
        inode_is_block_io_throttled(&self.inode, op)
    }

    fn io_device_key(
        &self,
        op: kernel_core::cgroup::IoDirection,
    ) -> kernel_core::cgroup::IoDeviceKey {
        inode_io_device_key(&self.inode, op)
    }

    fn io_uring_preflight(
        &self,
        op: kernel_core::cgroup::IoDirection,
        offset: u64,
        len: usize,
    ) -> Result<usize, SyscallError> {
        let single = [(0usize, len)];
        self.io_uring_preflight_iov(op, offset, &single, usize::MAX)
    }

    fn io_uring_preflight_iov(
        &self,
        op: kernel_core::cgroup::IoDirection,
        offset: u64,
        iovecs: &[(usize, usize)],
        max_elem_len: usize,
    ) -> Result<usize, SyscallError> {
        let flags = self.flags();
        if flags.is_path() {
            return Err(SyscallError::EBADF);
        }
        match op {
            kernel_core::cgroup::IoDirection::Read => {
                if !flags.is_readable() {
                    return Err(SyscallError::EBADF);
                }
                if self.is_dir_cached() {
                    return Err(SyscallError::EISDIR);
                }
            }
            kernel_core::cgroup::IoDirection::Write => {
                if !flags.is_writable() || self.is_dir_cached() {
                    return Err(SyscallError::EBADF);
                }
            }
        }
        let direct_align = if flags.is_direct() {
            self.inode.direct_io_align()
        } else {
            None
        };
        let append = matches!(op, kernel_core::cgroup::IoDirection::Write) && flags.is_append();
        let mut effective_off = if offset == u64::MAX {
            *self.offset.lock()
        } else {
            offset
        };
        // For O_DIRECT | O_APPEND writes, the write offset is ignored and the
        // authoritative target position is EOF; pre-check live EOF alignment when
        // there is any non-zero element so obviously misaligned appends fail
        // before waiting on io.max (ext2 still re-validates atomically on write).
        let single_tx_cap =
            offset == u64::MAX || (op == kernel_core::cgroup::IoDirection::Write && append);
        let mut append_eof_checked = false;
        let mut total = 0usize;
        for &(base, len) in iovecs {
            if len == 0 {
                continue;
            }
            if single_tx_cap && total >= max_elem_len {
                break;
            }
            if len > max_elem_len {
                if total == 0 {
                    return Err(SyscallError::E2BIG);
                }
                break;
            }
            let elem_len = if single_tx_cap {
                len.min(max_elem_len.saturating_sub(total))
            } else {
                len
            };
            if let Some(align) = direct_align {
                if !elem_len.is_multiple_of(align) || (align > 1 && !base.is_multiple_of(align)) {
                    if total > 0 {
                        break;
                    }
                    return Err(SyscallError::EINVAL);
                }
                if append {
                    if !append_eof_checked {
                        append_eof_checked = true;
                        if let Ok(st) = self.inode.stat() {
                            if !st.size.is_multiple_of(align as u64) {
                                return Err(SyscallError::EINVAL);
                            }
                        }
                    }
                } else if !effective_off.is_multiple_of(align as u64) {
                    if total > 0 {
                        break;
                    }
                    return Err(SyscallError::EINVAL);
                }
            }
            match op {
                kernel_core::cgroup::IoDirection::Read => {
                    let step = estimate_read_charge_bytes(
                        &self.inode,
                        effective_off,
                        elem_len,
                        direct_align,
                        self.is_special_cached(),
                    )
                    .min(elem_len);
                    if step == 0 {
                        break;
                    }
                    total = total.saturating_add(step);
                    effective_off = effective_off.saturating_add(step as u64);
                    if step < elem_len {
                        break;
                    }
                }
                kernel_core::cgroup::IoDirection::Write => {
                    total = total.saturating_add(elem_len);
                    if !append {
                        effective_off = effective_off.saturating_add(elem_len as u64);
                    }
                }
            }
        }
        Ok(total)
    }

    fn try_fsync_fast(&self) -> Option<Result<(), SyscallError>> {
        if self.fsync_is_noop_ramfs_cached() {
            Some(Ok(()))
        } else if self.flags.is_path() {
            Some(Err(SyscallError::EBADF))
        } else {
            None
        }
    }

    fn fsync_file(&self) -> Result<(), SyscallError> {
        self.fsync_file_mode(false)
    }

    fn fsync_file_mode(&self, data_only: bool) -> Result<(), SyscallError> {
        if self.flags.is_path() {
            return Err(SyscallError::EBADF);
        }
        self.fsync_mode(data_only).map_err(SyscallError::from)
    }

    fn sync_write_barrier(&self, rwf_flags: u32) -> Result<(), SyscallError> {
        let cur_flags = self.flags();
        finish_combined_sync_barrier(&self.inode, &self.offset, cur_flags, rwf_flags)
    }

    fn pwrite_file(&self, offset: u64, data: &[u8]) -> Option<Result<usize, SyscallError>> {
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        if !cur_flags.is_writable() {
            return Some(Err(SyscallError::EBADF));
        }
        if !self.seekable {
            return Some(Err(SyscallError::ESPIPE));
        }
        match self.pwrite(offset, data) {
            Ok(count) if count > data.len() => Some(Err(SyscallError::EIO)),
            Ok(count) => Some(Ok(count)),
            Err(err) => Some(Err(SyscallError::from(err))),
        }
    }

    fn pwrite_file_chunk(&self, offset: u64, data: &[u8]) -> Option<Result<usize, SyscallError>> {
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        if !cur_flags.is_writable() {
            return Some(Err(SyscallError::EBADF));
        }
        if !self.seekable {
            return Some(Err(SyscallError::ESPIPE));
        }
        match self.pwrite_inner(offset, data, false) {
            Ok(count) if count > data.len() => Some(Err(SyscallError::EIO)),
            Ok(count) => Some(Ok(count)),
            Err(err) => Some(Err(SyscallError::from(err))),
        }
    }

    fn atomic_write_limit(&self) -> usize {
        if self.is_fifo() {
            crate::ramfs::PIPE_BUF
        } else {
            0
        }
    }

    #[inline]
    fn supports_write_file(&self) -> bool {
        true
    }

    fn write_file(&self, data: &[u8]) -> Option<Result<usize, SyscallError>> {
        match self.write(data) {
            Ok(count) if count > data.len() => Some(Err(SyscallError::EIO)),
            Ok(count) => Some(Ok(count)),
            Err(err) => Some(Err(SyscallError::from(err))),
        }
    }

    fn write_file_chunk(&self, data: &[u8]) -> Option<Result<usize, SyscallError>> {
        match self.write_with_atomicity_and_throttle(data, true, true, false) {
            Ok(count) if count > data.len() => Some(Err(SyscallError::EIO)),
            Ok(count) => Some(Ok(count)),
            Err(err) => Some(Err(SyscallError::from(err))),
        }
    }

    fn write_file_nonatomic(&self, data: &[u8]) -> Option<Result<usize, SyscallError>> {
        match self.write_nonatomic(data) {
            Ok(count) if count > data.len() => Some(Err(SyscallError::EIO)),
            Ok(count) => Some(Ok(count)),
            Err(err) => Some(Err(SyscallError::from(err))),
        }
    }

    fn write_file_nonatomic_chunk(&self, data: &[u8]) -> Option<Result<usize, SyscallError>> {
        match self.write_with_atomicity_and_throttle(data, false, true, false) {
            Ok(count) if count > data.len() => Some(Err(SyscallError::EIO)),
            Ok(count) => Some(Ok(count)),
            Err(err) => Some(Err(SyscallError::from(err))),
        }
    }

    fn try_seek_fast(&self, offset: i64, whence: i32) -> Option<Result<u64, SyscallError>> {
        if self.offset.pty_end().is_some()
            || self.offset.fifo_end().is_some()
            || self.offset.tuntap_end().is_some()
            || self.offset.fuse_end().is_some()
            || self.offset.evdev_end().is_some()
        {
            return Some(Err(SyscallError::ESPIPE));
        }
        let dir_seek = self.is_dir_cached() && !self.flags.is_path();
        if !self.seekable && !dir_seek {
            return Some(Err(SyscallError::EINVAL));
        }
        // Directory descriptors with per-open readdir caches (FUSE / VirtIO-FS)
        // must invalidate their cache outside the leaf FilesTable lock on any
        // actual seek/rewind (keep `telldir` = `SEEK_CUR(0)` on the fast path).
        if dir_seek && self.inode.has_dir_read_cache() && !(whence == 1 && offset == 0) {
            return None;
        }
        // SEEK_END(2), SEEK_DATA(3), SEEK_HOLE(4) on regular files require
        // `inode.stat()` outside Process lock; on directories Linux rejects them
        // with EINVAL.
        if matches!(whence, 2..=4) {
            if !self.seekable {
                return Some(Err(SyscallError::EINVAL));
            }
            return None;
        }
        let _pos_guard = if !self.offset.is_unshared() {
            Some(self.offset.try_lock_pos()?)
        } else {
            None
        };
        self.offset.with_offset_mut(|cur_val| {
            let new_offset = match whence {
                0 => {
                    if offset < 0 {
                        return Some(Err(SyscallError::EINVAL));
                    }
                    offset as u64
                }
                1 => match relative_file_offset(*cur_val, offset) {
                    Ok(v) => v,
                    Err(err) => return Some(Err(err.into())),
                },
                _ => return Some(Err(SyscallError::EINVAL)),
            };
            *cur_val = new_offset;
            Some(Ok(new_offset))
        })
    }
    fn poll_arm(&self) -> kernel_core::poll::PollArm {
        if let Some(fifo) = self.offset.fifo_end() {
            return fifo.poll_arm();
        }
        if let Some(pty) = self.offset.pty_end() {
            return kernel_core::poll::PollArm::Pty(pty.endpoint_ref());
        }
        if let Some(tun) = self.offset.tuntap_end() {
            let (dev_id, ifindex) = tun.attached_ids();
            return kernel_core::poll::PollArm::TunTap {
                dev_id,
                ns_id: tun.net_ns_id(),
                ifindex,
            };
        }
        if let Some(fuse) = self.offset.fuse_end() {
            return kernel_core::poll::PollArm::FuseDev {
                conn_id: fuse.conn_id(),
            };
        }
        if let Some(evdev) = self.offset.evdev_end() {
            return kernel_core::poll::PollArm::Evdev {
                client_id: evdev.client_id(),
            };
        }
        if let Some(drm_arm) = crate::devfs::drm_client_poll_arm(self.inode.as_ref()) {
            return drm_arm;
        }
        if let Some(psi_arm) = self.inode.cgroup_psi_poll_arm() {
            return psi_arm;
        }
        if self.inode.is_console_device() {
            let flags = self.flags();
            kernel_core::poll::PollArm::Console {
                readable: flags.is_readable(),
                writable: flags.is_writable(),
            }
        } else {
            kernel_core::poll::PollArm::AlwaysReady
        }
    }

    fn pty_endpoint(&self) -> Option<kernel_core::pty::PtyEndpointRef> {
        self.offset.pty_end().map(|ep| ep.endpoint_ref())
    }

    fn tuntap_endpoint(&self) -> Option<kernel_core::tuntap::TunTapEndpoint> {
        self.offset.tuntap_end().cloned()
    }

    fn fuse_dev_endpoint(&self) -> Option<kernel_core::fuse_channel::FuseDevEndpoint> {
        self.offset.fuse_end().cloned()
    }

    fn evdev_client_id(&self) -> Option<u64> {
        self.offset.evdev_end().map(|ep| ep.client_id())
    }

    fn status_flags(&self) -> Result<u32, SyscallError> {
        let flags = self.flags();
        let path_flags = OpenFlags::O_PATH | OpenFlags::O_DIRECTORY | OpenFlags::O_NOFOLLOW;
        let report_mask = if flags.is_path() {
            path_flags
        } else {
            path_flags | OpenFlags::__O_TMPFILE | OpenFlags::O_ACCMODE | FILE_STATUS_MUTABLE
        };
        Ok(flags.0 & report_mask)
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        if self.flags.is_path() {
            return Err(SyscallError::EBADF);
        }
        let flags = mutable_file_status_bits(flags)?;
        self.offset.status().store(flags, Ordering::Relaxed);
        Ok(())
    }

    fn direct_io_align(&self) -> Option<usize> {
        if self.flags().is_direct() {
            self.inode.direct_io_align()
        } else {
            None
        }
    }

    fn fadvise(&self, offset: u64, len: u64, advice: i32) -> Result<(), SyscallError> {
        use mm::page_cache::{
            RA_ADVICE_DONTNEED, RA_ADVICE_NOREUSE, RA_ADVICE_NORMAL, RA_ADVICE_RANDOM,
            RA_ADVICE_SEQUENTIAL, RA_ADVICE_WILLNEED, RA_MAX_PAGES,
        };
        if self.flags.is_path() {
            return Err(SyscallError::EBADF);
        }
        let adv = advice as u8;
        match adv {
            RA_ADVICE_NORMAL | RA_ADVICE_RANDOM | RA_ADVICE_SEQUENTIAL | RA_ADVICE_NOREUSE => {
                self.offset.ra_state().lock().set_advice(adv);
                Ok(())
            }
            RA_ADVICE_WILLNEED => {
                if !self.inode.supports_readahead() {
                    return Ok(());
                }
                let page_size = mm::PAGE_SIZE as u64;
                let start_page = offset / page_size;
                let nr_pages = if len == 0 {
                    RA_MAX_PAGES
                } else {
                    let end_page = offset.saturating_add(len).saturating_sub(1) / page_size;
                    end_page
                        .saturating_sub(start_page)
                        .saturating_add(1)
                        .min(u64::from(RA_MAX_PAGES)) as u32
                };
                let req_bytes = (nr_pages as usize).saturating_mul(mm::PAGE_SIZE);
                let est_bytes = estimate_read_charge_bytes(
                    &self.inode,
                    start_page.saturating_mul(page_size),
                    req_bytes,
                    None,
                    self.is_special_cached(),
                );
                if est_bytes == 0 {
                    return Ok(());
                }
                // Bound page submission by the reserved page count so concurrent file
                // growth during throttle wait cannot populate more pages than reserved.
                let bounded_nr_pages = (est_bytes.div_ceil(mm::PAGE_SIZE) as u32).min(nr_pages);
                let reserve_bytes = (bounded_nr_pages as usize).saturating_mul(mm::PAGE_SIZE);
                let io_lease = cgroup_io_begin(
                    &self.inode,
                    reserve_bytes,
                    kernel_core::cgroup::IoDirection::Read,
                    true,
                )
                .map_err(SyscallError::from)?;
                // Use the post-admission authoritative origin cgroup ID so page-cache
                // memory attribution follows any task migration during throttle wait.
                let owner_cgroup_id = io_lease
                    .as_ref()
                    .map(|l| l.origin_cgroup_id())
                    .unwrap_or_else(kernel_core::process::current_authoritative_io_cgroup_id);
                let populated =
                    self.inode
                        .readahead_pages(start_page, bounded_nr_pages, None, owner_cgroup_id);
                let actual = populated.saturating_mul(mm::PAGE_SIZE).min(reserve_bytes);
                cgroup_io_finish(io_lease, actual);
                Ok(())
            }
            RA_ADVICE_DONTNEED => {
                let _ = self.inode.flush_buffered();
                let page_size = mm::PAGE_SIZE as u64;
                // Match Linux `mm/fadvise.c`: round start UP to the first fully
                // covered page boundary, and exclude any partially covered
                // trailing page unless the hinted range reaches EOF.
                let Some(start_page) = offset.checked_add(page_size - 1).map(|v| v / page_size)
                else {
                    return Ok(());
                };
                let end_page = if len == 0 {
                    u64::MAX
                } else {
                    let end_byte = offset.saturating_add(len);
                    let reaches_eof = self.inode.stat().is_ok_and(|st| end_byte >= st.size);
                    if reaches_eof {
                        end_byte.saturating_sub(1) / page_size
                    } else {
                        let full_end_pages = end_byte / page_size;
                        if full_end_pages == 0 {
                            return Ok(());
                        }
                        full_end_pages - 1
                    }
                };
                if start_page <= end_page {
                    let _ = self.inode.evict_cached_range(start_page, end_page);
                }
                Ok(())
            }
            _ => Err(SyscallError::EINVAL),
        }
    }

    fn readahead(&self, offset: u64, count: usize) -> Result<(), SyscallError> {
        if self.flags.is_path() || !self.flags().is_readable() {
            return Err(SyscallError::EBADF);
        }
        if count == 0 || !self.inode.supports_readahead() {
            return Ok(());
        }
        let page_size = mm::PAGE_SIZE as u64;
        let start_page = offset / page_size;
        let end_page = offset.saturating_add(count as u64).saturating_sub(1) / page_size;
        let nr_pages = end_page
            .saturating_sub(start_page)
            .saturating_add(1)
            .min(u64::from(mm::page_cache::RA_MAX_PAGES)) as u32;
        let req_bytes = (nr_pages as usize).saturating_mul(mm::PAGE_SIZE);
        let est_bytes = estimate_read_charge_bytes(
            &self.inode,
            start_page.saturating_mul(page_size),
            req_bytes,
            None,
            self.is_special_cached(),
        );
        if est_bytes == 0 {
            return Ok(());
        }
        // Bound page submission by the reserved page count so concurrent file
        // growth during throttle wait cannot populate more pages than reserved.
        let bounded_nr_pages = (est_bytes.div_ceil(mm::PAGE_SIZE) as u32).min(nr_pages);
        let reserve_bytes = (bounded_nr_pages as usize).saturating_mul(mm::PAGE_SIZE);
        let io_lease = cgroup_io_begin(
            &self.inode,
            reserve_bytes,
            kernel_core::cgroup::IoDirection::Read,
            true,
        )
        .map_err(SyscallError::from)?;
        // Use the post-admission authoritative origin cgroup ID so page-cache
        // memory attribution follows any task migration during throttle wait.
        let owner_cgroup_id = io_lease
            .as_ref()
            .map(|l| l.origin_cgroup_id())
            .unwrap_or_else(kernel_core::process::current_authoritative_io_cgroup_id);
        let populated =
            self.inode
                .readahead_pages(start_page, bounded_nr_pages, None, owner_cgroup_id);
        let actual = populated.saturating_mul(mm::PAGE_SIZE).min(reserve_bytes);
        cgroup_io_finish(io_lease, actual);
        Ok(())
    }

    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        self.try_clone_descriptor()
    }

    fn try_clone_box(&self) -> Result<FileDescriptor, ()> {
        self.try_clone_descriptor()
    }

    fn try_clone_detached_for_transfer(&self) -> Result<FileDescriptor, ()> {
        self.try_clone_detached_descriptor()
    }

    fn is_vfs_dir(&self) -> Option<bool> {
        Some(self.is_dir_cached())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "FileHandle"
    }

    /// U.S2 SLICE-3B: Return the capability ID if this handle was installed.
    ///
    /// Returns Some(cap_id) if set_cap_id() was called (successful fd install),
    /// None if this handle was never installed (e.g., open failed after allocation
    /// but before install, or a transient clone used for lock-free I/O).
    fn cap_id(&self) -> Option<cap::CapId> {
        let raw = self.cap_id.load(Ordering::Acquire);
        (raw != 0).then_some(cap::CapId(raw))
    }

    /// U.S2 SLICE-3B: Set the capability ID for this file handle.
    ///
    /// Called by syscall layer after allocating a capability but before installing
    /// the fd. Uses the FileHandle's internal set_cap_id method (OnceCell-based).
    fn set_cap_id(&self, id: cap::CapId) {
        self.set_cap_id(id);
    }

    fn landlock_inode_pin(
        &self,
        dev: u64,
        ino: u64,
    ) -> Result<(u64, Arc<dyn Any + Send + Sync>), SyscallError> {
        // Use exactly the identity compared by walk_landlock_ancestors,
        // unwrapping per-open directory wrappers so Landlock rules never keep
        // an open daemon handle or readdir cache alive after closing the fd.
        let inode = self
            .inode
            .persistent_inode()
            .unwrap_or_else(|| Arc::clone(&self.inode));
        if inode.fs_id() != dev || inode.ino() != ino {
            return Err(SyscallError::EBADF);
        }
        let generation = inode.landlock_generation().ok_or(SyscallError::EBADF)?;
        let pin = Arc::try_new(inode).map_err(|_| SyscallError::ENOMEM)?;
        Ok((generation, pin))
    }

    /// Return actual inode metadata for fstat.
    /// MAC gate for fd-backed stat — prevents metadata probe
    /// via inherited/pre-policy fds that bypass path-based R153-2 check.
    fn stat(&self) -> Result<VfsStat, SyscallError> {
        let raw_stat = self.inode.stat().map_err(SyscallError::from)?;
        let inode_stat = match self.pinned_mount() {
            Some(mount) if mount.is_idmapped() => mount.map_stat_from_fs(raw_stat),
            _ => raw_stat,
        };
        // Oversized size/blocks fail closed as EOVERFLOW.
        let vfs_stat = VfsStat::try_from(inode_stat)?;
        // A running task whose subject cannot be built fails
        // closed; only kernel context (no task) has no subject to check.
        let task = lsm::ProcessCtx::current_task().map_err(|_| SyscallError::EACCES)?;
        if let Some(task) = task {
            lsm::hook_file_permission(&task, vfs_stat.ino, 0).map_err(|_| SyscallError::EACCES)?;
        }
        Ok(vfs_stat)
    }

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        if !self.is_leaf_safe_cached()
            || !lsm::is_permissive_noop()
            || self.pinned_mount().is_some_and(|m| m.is_idmapped())
        {
            return None;
        }
        Some(
            self.inode
                .stat()
                .map_err(SyscallError::from)
                .and_then(VfsStat::try_from),
        )
    }

    fn try_stat_into_fast(&self, out: &mut VfsStat) -> Option<Result<(), SyscallError>> {
        if !self.is_leaf_safe_cached()
            || !lsm::is_permissive_noop()
            || self.pinned_mount().is_some_and(|m| m.is_idmapped())
        {
            return None;
        }
        Some(self.inode.stat_into_vfs(out))
    }

    fn try_statfs_fast(&self) -> Option<Result<kernel_core::syscall::VfsStatFs, SyscallError>> {
        if self.flags.is_path() || !self.is_leaf_safe_cached() {
            return None;
        }
        let mut st = match self.filesystem().statfs() {
            Ok(st) => st,
            Err(e) => return Some(Err(e.into())),
        };
        if let Some(mount) = self.pinned_mount() {
            st.f_flags |= mount.statfs_flags();
        }
        Some(Ok(kernel_core::syscall::VfsStatFs {
            f_type: st.f_type,
            f_bsize: st.f_bsize,
            f_blocks: st.f_blocks,
            f_bfree: st.f_bfree,
            f_bavail: st.f_bavail,
            f_files: st.f_files,
            f_ffree: st.f_ffree,
            f_fsid: st.f_fsid,
            f_namelen: st.f_namelen,
            f_frsize: st.f_frsize,
            f_flags: st.f_flags,
        }))
    }

    fn try_xattr_target_fast(&self) -> Option<(u64, u64, u32, u32, u32, bool, bool)> {
        if self.flags.is_path()
            || !self.is_leaf_safe_cached()
            || !lsm::is_permissive_noop()
            || self.pinned_mount().is_some_and(|m| m.is_idmapped())
        {
            return None;
        }
        let st = self.inode.stat().ok()?;
        let is_readonly = self.pinned_mount().is_some_and(|mount| mount.is_readonly());
        let supports_xattr = self.filesystem().supports_in_memory_xattr();
        Some((
            self.inode.fs_id(),
            st.ino,
            st.mode.to_raw(),
            st.uid,
            st.gid,
            is_readonly,
            supports_xattr,
        ))
    }

    fn try_cachestat_target_fast(&self) -> Option<(u64, bool, bool)> {
        if self.flags.is_path() || !self.is_leaf_safe_cached() || !lsm::is_permissive_noop() {
            return None;
        }
        let (size, is_file) = if let Some(pair) = self.inode.size_and_is_file_fast() {
            pair
        } else {
            let st = self.inode.stat().ok()?;
            (st.size, st.mode.is_file())
        };
        let supports_ram_cache = self
            .pinned_mount()
            .is_some_and(|mount| mount.fs.supports_in_memory_xattr());
        Some((size, is_file, supports_ram_cache))
    }

    fn try_flock_target_fast(
        &self,
        init_owner: bool,
    ) -> Option<Result<(u64, u64, u64), SyscallError>> {
        if !self.is_leaf_safe_cached() || !lsm::is_permissive_noop() {
            return None;
        }
        if self.flags.is_path() {
            return Some(Err(SyscallError::EBADF));
        }
        let owner_id = if init_owner {
            match self.offset.get_or_init_flock_owner_id() {
                Ok(id) => id,
                Err(e) => return Some(Err(e)),
            }
        } else {
            self.offset.flock_owner_id()
        };
        Some(Ok((self.inode.fs_id(), self.inode.ino(), owner_id)))
    }

    fn posix_lock_inode(&self) -> Option<(u64, u64)> {
        if self.flags.is_path() {
            return None;
        }
        Some((self.inode.fs_id(), self.inode.ino()))
    }

    fn try_fadvise_readahead_kind_fast(&self) -> Option<(u8, bool)> {
        if !self.is_leaf_safe_cached() {
            return None;
        }
        let readable = !self.flags.is_path() && self.flags.is_readable();
        let kind = if self.offset.fifo_end().is_some()
            || self.offset.pty_end().is_some()
            || self.offset.tuntap_end().is_some()
            || self.offset.fuse_end().is_some()
            || self.offset.evdev_end().is_some()
        {
            2
        } else if self.is_dir_cached() {
            1
        } else if self.fsync_is_noop_ramfs_cached() && self.inode.is_file() {
            3
        } else {
            0
        };
        Some((kind, readable))
    }

    fn try_fallocate_fast(
        &self,
        _mode: i32,
        _offset: u64,
        _len: u64,
    ) -> Option<Result<(), SyscallError>> {
        // `fallocate(2)` is never leaf-safe under `FilesTable::lock()`:
        // RamFS/tmpfs chunking calls `cond_resched()` (requires zero held
        // spinlocks), checks fatal signals and cgroup IDs (acquires
        // `Process::lock()`, inverting `Process -> FilesTable`), swaps in
        // pages, and invalidates shared mmap mappings. Always fall back to
        // the cloned-handle slow path which drops `FilesTable` first.
        None
    }

    fn try_read_fast_uninit(
        &self,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, u64), SyscallError>> {
        if !self.is_leaf_safe_cached()
            || self.flags.is_path()
            || self.inode.is_console_device()
            || self.offset.fifo_end().is_some()
            || self.offset.pty_end().is_some()
            || self.offset.tuntap_end().is_some()
            || self.offset.fuse_end().is_some()
            || self.offset.evdev_end().is_some()
            || self.offset.fuse_open().is_some()
            || self.offset.has_pending_context()
            || crate::devfs::is_drm_card_inode(self.inode.as_ref())
        {
            return None;
        }
        if self.is_dir_cached() {
            return Some(Err(SyscallError::EISDIR));
        }
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        if !cur_flags.is_readable() {
            return Some(Err(SyscallError::EBADF));
        }
        if cur_flags.is_direct() {
            return None;
        }
        // Shared OFDs must take the transactional `read_uninit_with_commit`
        // path holding `lock_pos()` across `copyout` so an `EFAULT` rollback
        // cannot clobber a sibling's concurrent read/seek progress.
        if self.seekable && !self.offset.is_unshared() {
            return None;
        }
        self.offset.with_offset_mut(|offset| {
            let old_offset = *offset;
            if self.seekable && old_offset > MAX_FILE_OFFSET {
                return Some(Err(SyscallError::EOVERFLOW));
            }
            let read_len = clamp_seekable_read_len(self.seekable, old_offset, dst.len(), None);
            let read_dst = &mut dst[..read_len];
            match self.inode.read_at_uninit(old_offset, read_dst) {
                Ok(n) => {
                    if n > read_dst.len() {
                        return Some(Err(SyscallError::EIO));
                    }
                    if self.seekable {
                        let Ok(next) = advance_file_offset(old_offset, n) else {
                            return Some(Err(SyscallError::EOVERFLOW));
                        };
                        *offset = next;
                    }
                    Some(Ok((n, old_offset)))
                }
                Err(e) => Some(Err(SyscallError::from(e))),
            }
        })
    }

    fn try_rollback_read_offset(&self, old_offset: u64) {
        if self.seekable || self.is_dir_cached() {
            self.offset.with_offset_mut(|offset| {
                *offset = old_offset;
            });
        }
    }

    fn try_getdents64_fast(
        &self,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, u64), SyscallError>> {
        if !self.inode.supports_dirent64_leaf_fast() || !lsm::is_permissive_noop() {
            return None;
        }
        if !self.flags.allows_readdir() {
            return Some(Err(SyscallError::EBADF));
        }
        if !self.is_dir_cached() {
            return Some(Err(SyscallError::ENOTDIR));
        }
        if !self.offset.is_unshared() {
            return None;
        }
        self.offset.with_offset_mut(|offset| {
            let old_offset = *offset;
            let Ok(start_offset) = usize::try_from(old_offset) else {
                return Some(Err(SyscallError::EOVERFLOW));
            };
            let batch_res = self.inode.readdir_dirent64_batch(start_offset, dst)?;
            match batch_res {
                Ok((written, next_offset)) => {
                    if written > 0 {
                        *offset = next_offset as u64;
                    }
                    Some(Ok((written, old_offset)))
                }
                Err(e) => Some(Err(SyscallError::from(e))),
            }
        })
    }

    fn try_getdents_legacy_fast(
        &self,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, u64), SyscallError>> {
        if !self.inode.supports_dirent64_leaf_fast() || !lsm::is_permissive_noop() {
            return None;
        }
        if !self.flags.allows_readdir() {
            return Some(Err(SyscallError::EBADF));
        }
        if !self.is_dir_cached() {
            return Some(Err(SyscallError::ENOTDIR));
        }
        if !self.offset.is_unshared() {
            return None;
        }
        self.offset.with_offset_mut(|offset| {
            let old_offset = *offset;
            let Ok(start_offset) = usize::try_from(old_offset) else {
                return Some(Err(SyscallError::EOVERFLOW));
            };
            let batch_res = self.inode.readdir_dirent_legacy_batch(start_offset, dst)?;
            match batch_res {
                Ok((written, next_offset)) => {
                    if written > 0 {
                        *offset = next_offset as u64;
                    }
                    Some(Ok((written, old_offset)))
                }
                Err(e) => Some(Err(SyscallError::from(e))),
            }
        })
    }

    fn try_inode_identity_fast(&self) -> Option<(u64, u64)> {
        if !self.is_leaf_safe_cached()
            || !self.seekable
            || self.is_dir_cached()
            || self.is_special_cached()
            || self.flags.is_path()
            || self.offset.fifo_end().is_some()
            || self.offset.pty_end().is_some()
            || self.offset.tuntap_end().is_some()
            || self.offset.fuse_end().is_some()
            || self.offset.evdev_end().is_some()
        {
            return None;
        }
        Some((self.inode.fs_id(), self.inode.ino()))
    }

    fn try_pread_fast_uninit(
        &self,
        offset: u64,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<usize, SyscallError>> {
        if !self.is_leaf_safe_cached()
            || self.flags.is_path()
            || self.offset.fifo_end().is_some()
            || self.offset.pty_end().is_some()
            || self.offset.tuntap_end().is_some()
            || self.offset.fuse_end().is_some()
            || self.offset.evdev_end().is_some()
            || self.offset.fuse_open().is_some()
            || self.offset.has_pending_context()
        {
            return None;
        }
        if self.is_dir_cached() {
            return Some(Err(SyscallError::EISDIR));
        }
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        if !cur_flags.is_readable() {
            return Some(Err(SyscallError::EBADF));
        }
        if cur_flags.is_direct() {
            return None;
        }
        if !self.seekable {
            return Some(Err(SyscallError::ESPIPE));
        }
        Some(
            self.inode
                .read_at_uninit(offset, dst)
                .map_err(SyscallError::from)
                .and_then(|n| {
                    if n > dst.len() {
                        Err(SyscallError::EIO)
                    } else {
                        Ok(n)
                    }
                }),
        )
    }

    fn try_pwrite_fast(
        &self,
        offset: u64,
        data: &[u8],
        noappend: bool,
    ) -> Option<Result<usize, SyscallError>> {
        if !self.is_leaf_safe_cached()
            || kernel_core::fs_notify::has_active_watches()
            || self.flags.is_path()
            || self.offset.fifo_end().is_some()
            || self.offset.pty_end().is_some()
            || self.offset.tuntap_end().is_some()
            || self.offset.fuse_end().is_some()
            || self.offset.evdev_end().is_some()
            || self.offset.fuse_open().is_some()
            || self.offset.has_pending_context()
        {
            return None;
        }
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        if !cur_flags.is_writable() {
            return Some(Err(SyscallError::EBADF));
        }
        if cur_flags.is_direct() {
            return None;
        }
        if !self.is_special_cached() {
            if let FileLifetime::Mount(ref m) = *self.offset.owner() {
                if m.is_readonly() {
                    return Some(Err(SyscallError::EROFS));
                }
            }
        }
        if !self.seekable {
            return Some(Err(SyscallError::ESPIPE));
        }
        if self.is_active_swap_inode() {
            return Some(Err(SyscallError::EBUSY));
        }
        if inode_has_setid_bits(self.inode.as_ref()) {
            return None;
        }
        let res = if cur_flags.is_append() && !noappend {
            self.inode.append_write(data).map(|(c, _)| c)
        } else {
            self.inode.write_at(offset, data)
        };
        if matches!(res, Ok(n) if n > 0) {
            crate::manager::operations::invalidate_exec_image_cache_ino(self.inode.ino());
        }
        Some(res.map_err(SyscallError::from))
    }

    fn is_leaf_safe_direct_rw(&self) -> bool {
        self.is_leaf_safe_cached()
            && !self.flags.is_path()
            && !self.inode.is_console_device()
            && self.offset.fifo_end().is_none()
            && self.offset.pty_end().is_none()
            && self.offset.tuntap_end().is_none()
            && self.offset.fuse_end().is_none()
            && self.offset.evdev_end().is_none()
            && self.offset.fuse_open().is_none()
            && !self.offset.has_pending_context()
    }

    fn try_ftruncate_fast(&self, len: u64) -> Option<Result<(), SyscallError>> {
        if !self.is_leaf_safe_cached()
            || !lsm::is_permissive_noop()
            || self.flags.is_path()
            || self.offset.fifo_end().is_some()
            || self.offset.pty_end().is_some()
            || self.offset.tuntap_end().is_some()
            || self.offset.fuse_end().is_some()
            || self.offset.evdev_end().is_some()
            || self.offset.fuse_open().is_some()
            || self.offset.has_pending_context()
        {
            return None;
        }
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        if !cur_flags.is_writable() {
            return Some(Err(SyscallError::EINVAL));
        }
        if !self.landlock_allows_truncate() {
            return Some(Err(SyscallError::EACCES));
        }
        if !self.is_special_cached() {
            if let FileLifetime::Mount(ref m) = *self.offset.owner() {
                if m.is_readonly() {
                    return Some(Err(SyscallError::EROFS));
                }
            }
        }
        if self.is_active_swap_inode() {
            return Some(Err(SyscallError::EBUSY));
        }
        if inode_has_setid_bits(self.inode.as_ref()) {
            return None;
        }
        let res = self.inode.truncate(len);
        if res.is_ok() {
            crate::manager::operations::invalidate_exec_image_cache_ino(self.inode.ino());
        }
        Some(res.map_err(SyscallError::from))
    }

    fn try_fchmod_fast(&self, mode: u32, euid: u32, egid: u32) -> Option<Result<(), SyscallError>> {
        if !self.is_leaf_safe_cached()
            || !lsm::is_permissive_noop()
            || kernel_core::fs_notify::has_active_watches()
            || self.flags.is_path()
            || self.offset.has_pending_context()
        {
            return None;
        }
        // Always acquire MountWriterGuard on the pinned mount (even for
        // special files such as named FIFOs) so read-only mounts return EROFS
        // and concurrent MS_REMOUNT|MS_RDONLY is serialized across setattr.
        let _writer_guard = if let FileLifetime::Mount(ref m) = *self.offset.owner() {
            match crate::path::MountWriterGuard::try_acquire(m) {
                Ok(guard) => Some(guard),
                Err(e) => return Some(Err(SyscallError::from(e))),
            }
        } else {
            None
        };
        // Hold the metadata write lock from stat() through setattr() so
        // concurrent chown/chmod cannot race between ownership checks and write.
        let mut topology = crate::topology::write_inode_metadata();
        let stat = match self.inode.stat() {
            Ok(s) => s,
            Err(e) => return Some(Err(SyscallError::from(e))),
        };
        if stat.mode.is_dir() {
            topology.mark_structural();
        }
        if stat.mode.is_symlink() {
            return Some(Err(SyscallError::EOPNOTSUPP));
        }
        if euid != 0 && euid != stat.uid {
            return Some(Err(SyscallError::EPERM));
        }
        let mut new_perm = (mode & 0o7777) as u16;
        if euid != 0 && (new_perm & 0o2000 != 0) && egid != stat.gid {
            new_perm &= !0o2000;
        }
        let mutation = topology.setup(euid, egid);
        let attr = crate::types::SetAttr {
            mode: Some(new_perm),
            ..Default::default()
        };
        Some(
            self.inode
                .setattr(&attr, &mutation)
                .map_err(SyscallError::from),
        )
    }

    fn try_fchown_fast(
        &self,
        uid: u32,
        gid: u32,
        euid: u32,
        egid: u32,
    ) -> Option<Result<(), SyscallError>> {
        if !self.is_leaf_safe_cached()
            || !lsm::is_permissive_noop()
            || kernel_core::fs_notify::has_active_watches()
            || self.flags.is_path()
            || self.offset.has_pending_context()
        {
            return None;
        }
        // Always acquire MountWriterGuard on the pinned mount (even for
        // special files) so read-only mounts return EROFS and concurrent
        // MS_REMOUNT|MS_RDONLY is serialized across setattr.
        let _writer_guard = if let FileLifetime::Mount(ref m) = *self.offset.owner() {
            match crate::path::MountWriterGuard::try_acquire(m) {
                Ok(guard) => Some(guard),
                Err(e) => return Some(Err(SyscallError::from(e))),
            }
        } else {
            None
        };
        let req_uid = (uid != u32::MAX).then_some(uid);
        let req_gid = (gid != u32::MAX).then_some(gid);
        // Hold the metadata write lock from stat() through setattr() so
        // concurrent chown/chmod cannot race between ownership checks and write.
        let mut topology = crate::topology::write_inode_metadata();
        let stat = match self.inode.stat() {
            Ok(s) => s,
            Err(e) => return Some(Err(SyscallError::from(e))),
        };
        if stat.mode.is_dir() {
            topology.mark_structural();
        }
        if euid != 0 {
            if euid != stat.uid {
                return Some(Err(SyscallError::EPERM));
            }
            if let Some(new_u) = req_uid {
                if new_u != stat.uid {
                    return Some(Err(SyscallError::EPERM));
                }
            }
            if let Some(new_g) = req_gid {
                if new_g != stat.gid && new_g != egid {
                    return None; // fall back to check supplementary groups
                }
            }
        }
        let mutation = topology.setup(euid, egid);
        let attr = crate::types::SetAttr {
            uid: req_uid,
            gid: req_gid,
            clear_setid: req_uid.is_some() || req_gid.is_some(),
            ..Default::default()
        };
        Some(
            self.inode
                .setattr(&attr, &mutation)
                .map_err(SyscallError::from),
        )
    }

    fn try_fchdir_same_cwd_fast(
        &self,
        fs_ptr: usize,
        euid: u32,
        egid: u32,
    ) -> Option<Result<(), SyscallError>> {
        if fs_ptr == 0 || !lsm::is_permissive_noop() || self.flags.is_path() {
            return None;
        }
        if !self.is_dir_cached() {
            return Some(Err(SyscallError::ENOTDIR));
        }
        if euid != 0 {
            let dac = match self.inode.dac_meta() {
                Ok(d) => d,
                Err(e) => return Some(Err(SyscallError::from(e))),
            };
            let perm = dac.perm;
            let allowed = if euid == dac.uid {
                (perm & 0o100) != 0
            } else if egid == dac.gid {
                (perm & 0o010) != 0
            } else {
                (perm & 0o001) != 0
            };
            if !allowed {
                return None;
            }
        }
        // SAFETY: `fs_ptr` is the live per-CPU seqlock-verified `FsContextHandle`
        // for the running task (same invariant as `umask` in Tier-0).
        let fs_state =
            unsafe { (*(fs_ptr as *const kernel_core::fs_context::FsContextHandle)).state() };
        let cwd_handle = fs_state.cwd.as_ref()?;
        if crate::path::directory_handle_same_inode(cwd_handle, &self.inode) {
            return Some(Ok(()));
        }
        None
    }

    fn try_poll_ready_fast(&self, events: u16) -> Option<u16> {
        if self.offset.fifo_end().is_some()
            || self.offset.pty_end().is_some()
            || self.offset.tuntap_end().is_some()
            || self.offset.fuse_end().is_some()
            || self.offset.evdev_end().is_some()
            || self.inode.is_console_device()
            || self.inode.cgroup_psi_poll_arm().is_some()
            || crate::devfs::is_drm_card_inode(self.inode.as_ref())
        {
            return None;
        }
        // Ordinary regular files / directories are always ready for POLLIN | POLLOUT.
        Some(events & 0x0145) // POLLIN(1) | POLLOUT(4) | POLLRDNORM(0x40) | POLLWRNORM(0x100)
    }

    fn try_write_fast(&self, data: &[u8]) -> Option<Result<usize, SyscallError>> {
        if !self.is_leaf_safe_cached()
            || kernel_core::fs_notify::has_active_watches()
            || self.flags.is_path()
            || self.inode.is_console_device()
            || self.offset.fifo_end().is_some()
            || self.offset.pty_end().is_some()
            || self.offset.tuntap_end().is_some()
            || self.offset.fuse_end().is_some()
            || self.offset.evdev_end().is_some()
            || self.offset.fuse_open().is_some()
            || self.offset.has_pending_context()
        {
            return None;
        }
        if self.is_dir_cached() {
            return Some(Err(SyscallError::EISDIR));
        }
        let status = self.offset.status().load(Ordering::Relaxed);
        let cur_flags = OpenFlags::new((self.flags.0 & !FILE_STATUS_MUTABLE) | status);
        if !cur_flags.is_writable() {
            return Some(Err(SyscallError::EBADF));
        }
        if cur_flags.is_direct() {
            return None;
        }
        if !self.is_special_cached() {
            if let FileLifetime::Mount(ref m) = *self.offset.owner() {
                if m.is_readonly() {
                    return Some(Err(SyscallError::EROFS));
                }
            }
        }
        if self.is_active_swap_inode() {
            return Some(Err(SyscallError::EBUSY));
        }
        if inode_has_setid_bits(self.inode.as_ref()) {
            return None;
        }
        let _pos_guard = if self.seekable && !self.offset.is_unshared() {
            Some(self.offset.try_lock_pos()?)
        } else {
            None
        };
        self.offset.with_offset_mut(|offset| {
            if cur_flags.is_append() && self.seekable {
                match self.inode.append_write(data) {
                    Ok((written, final_offset)) => {
                        if written > 0 {
                            crate::manager::operations::invalidate_exec_image_cache_ino(
                                self.inode.ino(),
                            );
                        }
                        if final_offset > MAX_FILE_OFFSET {
                            return Some(Err(SyscallError::EOVERFLOW));
                        }
                        *offset = final_offset;
                        return Some(Ok(written));
                    }
                    Err(e) => return Some(Err(SyscallError::from(e))),
                }
            }
            let write_pos = *offset;
            if self.seekable && advance_file_offset(write_pos, data.len()).is_err() {
                return Some(Err(SyscallError::EOVERFLOW));
            }
            match self.inode.write_at(write_pos, data) {
                Ok(written) => {
                    if written > 0 {
                        crate::manager::operations::invalidate_exec_image_cache_ino(
                            self.inode.ino(),
                        );
                    }
                    if self.seekable {
                        let Ok(next) = advance_file_offset(write_pos, written) else {
                            return Some(Err(SyscallError::EOVERFLOW));
                        };
                        *offset = next;
                    }
                    Some(Ok(written))
                }
                Err(e) => Some(Err(SyscallError::from(e))),
            }
        })
    }

    fn mmap_backing(
        &self,
        require_write: bool,
    ) -> Result<Arc<dyn kernel_core::process::MmapFileBacking>, SyscallError> {
        if self.flags.is_path() {
            return Err(SyscallError::EBADF);
        }
        if self.offset.fifo_end().is_some()
            || self.offset.pty_end().is_some()
            || self.offset.tuntap_end().is_some()
            || self.offset.fuse_end().is_some()
            || self.offset.evdev_end().is_some()
        {
            return Err(SyscallError::ENODEV);
        }
        let inode_stat = self.inode.stat().map_err(SyscallError::from)?;
        if inode_stat.mode.file_type != crate::types::FileType::Regular
            && !self.inode.is_mmap_capable()
        {
            return Err(SyscallError::ENODEV);
        }
        let flags = self.flags();
        if !flags.is_readable() {
            return Err(SyscallError::EACCES);
        }
        if require_write && !flags.is_writable() {
            return Err(SyscallError::EACCES);
        }
        if require_write {
            if let Ok(seals) = self.inode.get_seals() {
                if seals & (crate::ramfs::F_SEAL_WRITE | crate::ramfs::F_SEAL_FUTURE_WRITE) != 0 {
                    return Err(SyscallError::EPERM);
                }
            }
        }
        let task = lsm::ProcessCtx::current_task().map_err(|_| SyscallError::EACCES)?;
        if let Some(task) = task.as_ref() {
            let perm = if require_write { 0x6 } else { 0x4 };
            lsm::hook_file_permission(task, inode_stat.ino, perm)
                .map_err(|_| SyscallError::EACCES)?;
        }
        let exec_sealed_noexec = self
            .inode
            .get_seals()
            .ok()
            .is_some_and(|seals| (seals & crate::ramfs::F_SEAL_EXEC) != 0)
            && (inode_stat.mode.perm & 0o111) == 0;
        let allow_exec = !self.pinned_mount().is_some_and(|m| m.is_noexec()) && !exec_sealed_noexec;
        let mmap_inode = self
            .inode
            .mmap_pin_backing(require_write)
            .map_err(SyscallError::from)?
            .unwrap_or_else(|| Arc::clone(&self.inode));
        // A trusted kernel caller has no current task or namespace path.
        // current_task above already rejects a task with missing credentials.
        let ima_path_hash = if task.is_some()
            && lsm::ima_mode() != lsm::ImaMode::Disabled
            && inode_stat.mode.file_type == crate::types::FileType::Regular
            && Arc::ptr_eq(&mmap_inode, &self.inode)
        {
            // A path may be unavailable, but a missing subject must fail
            // the mapping before any IMA identity fallback is considered.
            let ctx = crate::context::OperationContext::current().map_err(SyscallError::from)?;
            crate::manager::VFS.mmap_ima_identity(self, &ctx).ok()
        } else {
            None
        };
        let backing = VfsMmapBacking {
            inode: mmap_inode,
            ima_path_hash,
            _owner: self.offset.owner().clone(),
            writable: self.flags.is_writable(),
            allow_exec,
            cached_size: core::sync::atomic::AtomicU64::new(inode_stat.size),
            mount_writer_refs: core::sync::atomic::AtomicUsize::new(0),
            exec_write_denied: false,
        };
        let arc: Arc<VfsMmapBacking> = Arc::try_new(backing).map_err(|_| SyscallError::ENOMEM)?;
        Ok(arc)
    }

    fn check_dev_zero_mmap(
        &self,
        require_write: bool,
        require_exec: bool,
    ) -> Result<bool, SyscallError> {
        if self.flags.is_path() {
            return Err(SyscallError::EBADF);
        }
        if self.offset.fifo_end().is_some()
            || self.offset.pty_end().is_some()
            || self.offset.tuntap_end().is_some()
            || self.offset.fuse_end().is_some()
            || self.offset.evdev_end().is_some()
        {
            return Ok(false);
        }
        let inode_stat = self.inode.stat().map_err(SyscallError::from)?;
        if inode_stat.mode.file_type != crate::types::FileType::CharDevice
            || inode_stat.rdev != crate::devfs::make_dev(1, 5)
        {
            return Ok(false);
        }
        let flags = self.flags();
        if !flags.is_readable() {
            return Err(SyscallError::EACCES);
        }
        if require_write && !flags.is_writable() {
            return Err(SyscallError::EACCES);
        }
        if require_exec && self.pinned_mount().is_some_and(|m| m.is_noexec()) {
            return Err(SyscallError::EPERM);
        }
        let task = lsm::ProcessCtx::current_task().map_err(|_| SyscallError::EACCES)?;
        if let Some(task) = task {
            let perm = if require_write { 0x6 } else { 0x4 };
            lsm::hook_file_permission(&task, inode_stat.ino, perm)
                .map_err(|_| SyscallError::EACCES)?;
        }
        Ok(true)
    }

    fn fcntl_get_seals(&self) -> Result<u32, SyscallError> {
        if self.flags.is_path() {
            return Err(SyscallError::EBADF);
        }
        self.inode.get_seals().map_err(SyscallError::from)
    }

    fn fcntl_add_seals(&self, seals: u32) -> Result<(), SyscallError> {
        if self.flags.is_path() {
            return Err(SyscallError::EBADF);
        }
        // Linux memfd_fcntl order: check memfd identity (EINVAL) before FMODE_WRITE (EPERM).
        let _ = self.inode.get_seals().map_err(SyscallError::from)?;
        if !self.flags().is_writable() {
            return Err(SyscallError::EPERM);
        }
        self.inode.add_seals(seals).map_err(SyscallError::from)
    }
}

/// Regular-file backing adapter bridging `vfs::Inode` + `FileLifetime`
/// into `kernel_core::process::MmapFileBacking`.
pub(crate) struct VfsMmapBacking {
    ima_path_hash: Option<u64>,
    inode: Arc<dyn Inode>,
    _owner: FileLifetime,
    writable: bool,
    allow_exec: bool,
    cached_size: core::sync::atomic::AtomicU64,
    /// Active writable `MAP_SHARED` VMA reservations pinned against `_owner`
    /// so `MS_REMOUNT | MS_RDONLY` stays blocked even after the FD closes.
    mount_writer_refs: core::sync::atomic::AtomicUsize,
    /// True when this backing holds an `inode.try_deny_write_access()` pin
    /// (`i_writecount < 0`) for a demand-paged ELF executable.
    exec_write_denied: bool,
}

impl VfsMmapBacking {
    #[cfg(all(test, feature = "host_harness"))]
    pub(crate) fn new_for_test(
        inode: Arc<dyn Inode>,
        fs: Arc<dyn FileSystem>,
        writable: bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            ima_path_hash: None,
            inode,
            _owner: FileLifetime::Filesystem(fs),
            writable,
            allow_exec: false,
            cached_size: core::sync::atomic::AtomicU64::new(0),
            mount_writer_refs: core::sync::atomic::AtomicUsize::new(0),
            exec_write_denied: false,
        })
    }

    /// Construct a read-only executable backing anchor for demand-paged ELF
    /// loading (`execve` / `execveat`), pinning both the inode (via Linux
    /// `deny_write_access` / `i_writecount < 0`) and its mount.
    pub(crate) fn try_new_exec_backing(
        inode: Arc<dyn Inode>,
        mount: Arc<crate::path::Mount>,
        size: u64,
    ) -> Result<Arc<dyn kernel_core::process::MmapFileBacking>, SyscallError> {
        inode
            .try_deny_write_access()
            .map_err(crate::manager::fs_error_to_syscall)?;
        core::sync::atomic::fence(Ordering::SeqCst);
        if inode.has_writable_shared_mappings() {
            inode.allow_write_access();
            return Err(SyscallError::EBUSY);
        }
        let allow_exec = !mount.is_noexec();
        let backing = Self {
            inode,
            _owner: FileLifetime::Mount(mount),
            writable: false,
            allow_exec,
            cached_size: core::sync::atomic::AtomicU64::new(size),
            mount_writer_refs: core::sync::atomic::AtomicUsize::new(0),
            ima_path_hash: None,
            exec_write_denied: true,
        };
        let arc: Arc<VfsMmapBacking> = Arc::try_new(backing).map_err(|_| SyscallError::ENOMEM)?;
        Ok(arc)
    }

    fn reserve_mount_writer(&self) -> Result<bool, SyscallError> {
        if let FileLifetime::Mount(ref mount) = self._owner {
            // Lock-free atomic admission against MountState::writer_gate;
            // never acquires topology::read() so callers holding PCB/mm locks
            // (such as sys_mprotect) cannot invert against procfs topology mounts.
            mount.try_inc_active_writers().map_err(SyscallError::from)?;
            let _ = self
                .mount_writer_refs
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1));
            return Ok(true);
        }
        Ok(false)
    }

    fn release_mount_writer(&self) {
        if let FileLifetime::Mount(ref mount) = self._owner {
            if self
                .mount_writer_refs
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
                .is_ok()
            {
                mount.dec_active_writers();
            }
        }
    }
}

impl Drop for VfsMmapBacking {
    fn drop(&mut self) {
        if self.exec_write_denied {
            self.inode.allow_write_access();
        }
        let remaining = self.mount_writer_refs.swap(0, Ordering::AcqRel);
        if remaining > 0 {
            if let FileLifetime::Mount(ref mount) = self._owner {
                for _ in 0..remaining {
                    mount.dec_active_writers();
                }
            }
        }
    }
}

impl kernel_core::process::MmapFileBacking for VfsMmapBacking {
    fn ima_path_hash(&self) -> Option<u64> {
        self.ima_path_hash
    }

    fn ima_exec_pin(&self) -> Result<Arc<dyn kernel_core::process::MmapFileBacking>, SyscallError> {
        let FileLifetime::Mount(mount) = &self._owner else {
            return Err(SyscallError::EACCES);
        };
        Self::try_new_exec_backing(
            self.inode.clone(),
            mount.clone(),
            self.cached_size.load(Ordering::Acquire),
        )
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, SyscallError> {
        let read_inode = self
            .inode
            .pin_data_backing()
            .unwrap_or_else(|| Arc::clone(&self.inode));
        let charge_len =
            if inode_is_block_io_throttled(&read_inode, kernel_core::cgroup::IoDirection::Read) {
                estimate_read_charge_bytes(&read_inode, offset, buf.len(), None, false)
            } else {
                buf.len()
            };
        if charge_len == 0 && !buf.is_empty() {
            return Ok(0);
        }
        // Demand-fault backing reads MUST acquire their own admission and
        // accounting even if an outer `io_uring` operation established
        // `PreAdmittedIoScopeGuard` for a different target file descriptor.
        let io_lease = cgroup_io_begin_inner(
            &read_inode,
            charge_len,
            kernel_core::cgroup::IoDirection::Read,
            false,
            false,
        )
        .map_err(SyscallError::from)?;
        let n = read_inode
            .read_at(offset, &mut buf[..charge_len])
            .map_err(SyscallError::from)?;
        cgroup_io_finish(io_lease, n);
        Ok(n)
    }

    fn file_size(&self) -> Result<u64, SyscallError> {
        let st = self.inode.stat().map_err(SyscallError::from)?;
        self.cached_size.store(st.size, Ordering::Release);
        Ok(st.size)
    }

    fn dev_ino(&self) -> (u64, u64) {
        (self.inode.fs_id(), self.inode.ino())
    }

    fn try_file_size(&self) -> Option<u64> {
        Some(self.cached_size.load(Ordering::Acquire))
    }

    fn is_writable(&self) -> bool {
        self.writable
    }

    fn allows_exec(&self) -> bool {
        if !self.allow_exec || self.inode.mmap_mmio_phys_range().is_some() {
            return false;
        }
        // Re-check `F_SEAL_EXEC` dynamically so a memfd sealed non-executable
        // after `mmap(PROT_READ|PROT_WRITE)` cannot later be `mprotect`'d
        // `PROT_EXEC`.
        let sealed_noexec = self
            .inode
            .get_seals()
            .ok()
            .is_some_and(|seals| (seals & crate::ramfs::F_SEAL_EXEC) != 0)
            && self
                .inode
                .dac_meta()
                .ok()
                .is_some_and(|dac| (dac.perm & 0o111) == 0);
        !sealed_noexec
    }

    fn mmio_phys_range(&self) -> Option<(u64, u64)> {
        self.inode.mmap_mmio_phys_range()
    }

    fn allows_ro_demand_paging(&self) -> bool {
        !crate::devfs::is_drm_shared_backing(self.inode.as_ref())
    }

    fn try_new_shared_pin_set(
        &self,
    ) -> Result<Option<Arc<dyn kernel_core::process::SharedFilePinSet>>, SyscallError> {
        crate::devfs::DrmClientMmapPinSet::try_new_for_inode(self.inode.as_ref())
    }

    #[cfg(feature = "host_harness")]
    fn zero_hosted_page_frame(&self, page: &mm::PageCacheEntry) -> Result<(), SyscallError> {
        if crate::devfs::is_drm_shared_backing(self.inode.as_ref()) {
            return crate::devfs::zero_drm_hosted_page_frame(page);
        }
        Ok(())
    }

    fn shared_fault_lock(&self) -> Option<&spin::Mutex<()>> {
        self.inode.mmap_fault_lock()
    }

    fn prepare_shared_fault(&self, index: u64) -> Result<bool, SyscallError> {
        self.inode
            .mmap_prepare_fault(index)
            .map_err(SyscallError::from)
    }

    fn check_shared_fault_range(
        &self,
        start_page: u64,
        page_count: usize,
    ) -> Result<(), SyscallError> {
        self.inode
            .mmap_check_fault_range(start_page, page_count)
            .map_err(SyscallError::from)
    }

    fn finish_shared_fault(&self, index: u64, commit: bool) {
        self.inode.mmap_finish_fault(index, commit);
    }

    fn remove_shared_range(&self, offset: u64, len: u64) -> Result<(), SyscallError> {
        const PUNCH_HOLE_KEEP_SIZE: i32 = 0x02 | 0x01;
        self.inode
            .fallocate(PUNCH_HOLE_KEEP_SIZE, offset, len)
            .map_err(SyscallError::from)
    }

    fn get_or_load_page(&self, page_index: u64) -> Result<Arc<mm::PageCacheEntry>, SyscallError> {
        // Lock-safe boundary: all callers (`fault_shared_file_page` and
        // `populate_file_shared_pages`) invoke this outside Process/MM/shared_fault locks.
        // Demand-fault loads MUST ignore any outer `PreAdmittedIoScopeGuard` from an
        // unrelated `io_uring` target FD so mmap buffer faults are always charged.
        let read_inode = self
            .inode
            .pin_data_backing()
            .unwrap_or_else(|| Arc::clone(&self.inode));
        let io_lease = cgroup_io_begin_inner(
            &read_inode,
            mm::PAGE_SIZE,
            kernel_core::cgroup::IoDirection::Read,
            false,
            false,
        )
        .map_err(SyscallError::from)?;
        let entry = read_inode
            .mmap_get_page(page_index)
            .map_err(SyscallError::from)?;
        cgroup_io_finish(io_lease, mm::PAGE_SIZE);
        Ok(entry)
    }

    fn sync_page(
        &self,
        page_index: u64,
        page: &mm::PageCacheEntry,
        sync_to_disk: bool,
    ) -> Result<(), SyscallError> {
        // NOTE: Do NOT insert a blocking cgroup io.max sleep here — `SharedFilePages::drop()`
        // invokes `sync_page()` while holding `slot.lock()` during process exit / munmap.
        let res = self
            .inode
            .mmap_sync_page(page_index, page, sync_to_disk)
            .map_err(SyscallError::from);
        if res.is_ok() {
            crate::manager::operations::invalidate_exec_image_cache_ino(self.inode.ino());
        }
        res
    }

    fn sync_file(&self) -> Result<(), SyscallError> {
        self.inode.mmap_sync_file().map_err(SyscallError::from)
    }

    fn on_shared_mmap_attach(&self) {
        self.inode.mmap_shared_attach();
    }

    fn on_shared_mmap_detach(&self) {
        self.inode.mmap_shared_detach();
    }

    fn try_on_shared_mmap_attach(&self, writable: bool) -> Result<(), SyscallError> {
        if writable && inode_is_write_blocked(self.inode.as_ref()) {
            return Err(SyscallError::EBUSY);
        }
        let reserved = if writable {
            self.reserve_mount_writer()?
        } else {
            false
        };
        if let Err(err) = self
            .inode
            .try_mmap_shared_attach(writable)
            .map_err(SyscallError::from)
        {
            if reserved {
                self.release_mount_writer();
            }
            return Err(err);
        }
        if writable {
            // Dekker pair with `try_new_exec_backing`: after publishing our
            // writable MAP_SHARED count, verify no concurrent demand-exec
            // write-denial became active (`i_writecount < 0`).
            core::sync::atomic::fence(Ordering::SeqCst);
            if self.inode.is_write_denied() {
                self.inode.mmap_shared_detach_with_mode(true);
                if reserved {
                    self.release_mount_writer();
                }
                return Err(SyscallError::EBUSY);
            }
            crate::manager::operations::invalidate_exec_image_cache_ino(self.inode.ino());
        }
        Ok(())
    }

    fn try_on_shared_mmap_upgrade_writable(&self) -> Result<(), SyscallError> {
        if inode_is_write_blocked(self.inode.as_ref()) {
            return Err(SyscallError::EBUSY);
        }
        let reserved = self.reserve_mount_writer()?;
        if let Err(err) = self
            .inode
            .try_mmap_shared_upgrade_writable()
            .map_err(SyscallError::from)
        {
            if reserved {
                self.release_mount_writer();
            }
            return Err(err);
        }
        // Dekker pair with `try_new_exec_backing`: after publishing the
        // upgraded writable MAP_SHARED count, reject if a concurrent
        // demand-exec write-denial became active (`i_writecount < 0`).
        core::sync::atomic::fence(Ordering::SeqCst);
        if self.inode.is_write_denied() {
            self.inode.mmap_shared_rollback_writable();
            if reserved {
                self.release_mount_writer();
            }
            return Err(SyscallError::EBUSY);
        }
        crate::manager::operations::invalidate_exec_image_cache_ino(self.inode.ino());
        Ok(())
    }

    fn on_shared_mmap_detach_with_mode(&self, writable: bool) {
        self.inode.mmap_shared_detach_with_mode(writable);
        if writable {
            self.release_mount_writer();
        }
    }

    fn rollback_shared_mmap_writable(&self) {
        self.inode.mmap_shared_rollback_writable();
        self.release_mount_writer();
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use crate::types::{FileType, TimeSpec};

    use crate::HEAP_TEST_LOCK;

    struct TestInode;

    struct TestFilesystem {
        inode: Arc<dyn Inode>,
    }
    impl FileSystem for TestFilesystem {
        fn fs_id(&self) -> u64 {
            self.inode.fs_id()
        }
        fn fs_type(&self) -> &'static str {
            "test"
        }
        fn root_inode(&self) -> Arc<dyn Inode> {
            self.inode.clone()
        }
        fn lookup(&self, _parent: &Arc<dyn Inode>, _name: &str) -> Result<Arc<dyn Inode>, FsError> {
            Err(FsError::NotFound)
        }
    }
    fn owner(inode: Arc<dyn Inode>) -> Arc<dyn FileSystem> {
        // lint-fallible: BOUNDED(test-only fixture owns one concrete filesystem; no runtime allocation path)
        Arc::new(TestFilesystem { inode })
    }

    fn open_test_file(inode: Arc<dyn Inode>, flags: u32) -> FileDescriptor {
        PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(owner(inode.clone()))
            .finalize(inode, OpenFlags::new(flags), true)
    }

    fn file_handle(descriptor: &FileDescriptor) -> &FileHandle {
        descriptor.as_any().downcast_ref::<FileHandle>().unwrap()
    }

    #[test]
    fn issue_910_seek_and_io_respect_signed_file_offsets() {
        use crate::types::SeekWhence::{Cur, End, Set};

        // A sparse fixture can expose both the last valid byte and oversized
        // backend metadata without allocating a file of that size.
        struct Sparse(u64);
        impl Inode for Sparse {
            fn ino(&self) -> u64 {
                1
            }
            fn fs_id(&self) -> u64 {
                1
            }
            fn stat(&self) -> Result<Stat, FsError> {
                Ok(Stat {
                    size: self.0,
                    ..TestInode.stat()?
                })
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Ok(prepared.finalize(self, flags, true))
            }
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
                assert!(offset <= MAX_FILE_OFFSET);
                Ok(buf.len())
            }
            fn write_at(&self, offset: u64, buf: &[u8]) -> Result<usize, FsError> {
                assert!(offset <= MAX_FILE_OFFSET - buf.len() as u64);
                Ok(buf.len())
            }
            fn append_write(&self, data: &[u8]) -> Result<(usize, u64), FsError> {
                Ok((data.len(), self.0 + data.len() as u64))
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }

        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fd = open_test_file(
            Arc::try_new(Sparse(MAX_FILE_OFFSET)).unwrap(),
            OpenFlags::O_RDWR,
        );
        let file = file_handle(&fd);
        assert_eq!(file.seek(-1, Cur), Err(FsError::Invalid));
        assert_eq!(file.seek(-1, End), Ok(MAX_FILE_OFFSET - 1));
        assert_eq!(file.write(b"x"), Ok(1));
        assert_eq!(file.seek(1, Cur), Err(FsError::Overflow));
        assert_eq!(file.seek(1, End), Err(FsError::Overflow));
        assert_eq!(fd.try_seek_fast(1, 1), Some(Err(SyscallError::EOVERFLOW)));
        assert_eq!(file.write(b"x"), Err(FsError::Overflow));
        assert_eq!(file.read(&mut [0]), Err(FsError::Overflow));
        let direct = fd.direct_rw_arm().unwrap();
        assert_eq!(direct.write_flags(b"x", 0), Err(SyscallError::EOVERFLOW));
        assert_eq!(
            direct.pwrite_flags(MAX_FILE_OFFSET, b"x", 0),
            Err(SyscallError::EOVERFLOW)
        );
        assert_eq!(
            direct.pwrite_flags(MAX_FILE_OFFSET - 1, b"xy", 0),
            Err(SyscallError::EOVERFLOW)
        );
        assert_eq!(direct.pwrite_flags(MAX_FILE_OFFSET - 1, b"x", 0), Ok(1));
        assert_eq!(
            direct.pread(MAX_FILE_OFFSET, &mut [0]),
            Err(SyscallError::EOVERFLOW)
        );
        assert_eq!(
            direct.pread(MAX_FILE_OFFSET + 1, &mut [0]),
            Err(SyscallError::EOVERFLOW)
        );
        assert_eq!(direct.pread(MAX_FILE_OFFSET - 1, &mut [0; 4]), Ok(1));
        let mut copyout_calls = 0usize;
        assert_eq!(
            direct.read_with_commit(&mut [0], &mut |_| {
                copyout_calls += 1;
                Ok(())
            }),
            Err(SyscallError::EOVERFLOW)
        );
        assert_eq!(copyout_calls, 0);
        assert_eq!(
            direct.read_uninit_with_commit(&mut [core::mem::MaybeUninit::uninit()], &mut |_| {
                copyout_calls += 1;
                Ok(())
            }),
            Err(SyscallError::EOVERFLOW)
        );
        assert_eq!(copyout_calls, 0);
        assert_eq!(
            direct.read_chunked_with_commit(&mut [0], 1, &mut |_, _| {
                copyout_calls += 1;
                Ok(())
            }),
            Err(SyscallError::EOVERFLOW)
        );
        assert_eq!(copyout_calls, 0);
        assert_eq!(file.current_offset(), MAX_FILE_OFFSET);
        assert_eq!(file.seek(-1, Cur), Ok(MAX_FILE_OFFSET - 1));
        let mut partial_copied = 0usize;
        assert_eq!(
            direct.read_with_commit(&mut [0; 4], &mut |bytes| {
                partial_copied += bytes.len();
                Ok(())
            }),
            Ok(1)
        );
        assert_eq!(partial_copied, 1);
        assert_eq!(file.current_offset(), MAX_FILE_OFFSET);
        assert_eq!(file.seek(-1, Cur), Ok(MAX_FILE_OFFSET - 1));
        let mut uninit_copied = 0usize;
        assert_eq!(
            direct.read_uninit_with_commit(
                &mut [core::mem::MaybeUninit::uninit(); 4],
                &mut |bytes| {
                    uninit_copied += bytes.len();
                    Ok(())
                }
            ),
            Ok(1)
        );
        assert_eq!(uninit_copied, 1);
        assert_eq!(file.current_offset(), MAX_FILE_OFFSET);
        assert_eq!(file.seek(-1, Cur), Ok(MAX_FILE_OFFSET - 1));
        let mut chunked_copied = 0usize;
        assert_eq!(
            direct.read_chunked_with_commit(&mut [0; 4], 4, &mut |_, bytes| {
                chunked_copied += bytes.len();
                Ok(())
            }),
            Ok(1)
        );
        assert_eq!(chunked_copied, 1);
        assert_eq!(file.current_offset(), MAX_FILE_OFFSET);
        assert_eq!(file.seek(-5, Cur), Ok(MAX_FILE_OFFSET - 5));
        let mut cross_chunk_copied = 0usize;
        assert_eq!(
            direct.read_chunked_with_commit(&mut [0; 4], 8, &mut |_, bytes| {
                cross_chunk_copied += bytes.len();
                Ok(())
            }),
            Ok(5)
        );
        assert_eq!(cross_chunk_copied, 5);
        assert_eq!(file.current_offset(), MAX_FILE_OFFSET);
        assert_eq!(file.seek(-1, Cur), Ok(MAX_FILE_OFFSET - 1));
        assert_eq!(file.read(&mut [0; 4]), Ok(1));
        assert_eq!(file.current_offset(), MAX_FILE_OFFSET);
        assert_eq!(file.pwrite(MAX_FILE_OFFSET, b"x"), Err(FsError::Overflow));
        assert_eq!(
            file.pwrite(MAX_FILE_OFFSET - 1, b"xy"),
            Err(FsError::Overflow)
        );
        assert_eq!(file.pwrite(MAX_FILE_OFFSET - 1, b"x"), Ok(1));
        let mut fallback_calls = 0usize;
        assert_eq!(
            file.read_at_with_commit_for_handle(MAX_FILE_OFFSET, &mut [0; 4], &mut |_| {
                fallback_calls += 1;
                Ok(())
            }),
            Err(FsError::Overflow)
        );
        assert_eq!(fallback_calls, 0);
        assert_eq!(
            file.read_at_with_commit_for_handle(MAX_FILE_OFFSET - 1, &mut [0; 4], &mut |b| {
                fallback_calls += b.len();
                Ok(())
            }),
            Ok(1)
        );
        assert_eq!(fallback_calls, 1);
        *file.offset.lock() = MAX_FILE_OFFSET + 1;
        assert_eq!(file.seek(-1, Cur), Err(FsError::Overflow));
        assert_eq!(file.read(&mut []), Err(FsError::Overflow));
        assert_eq!(file.write(b""), Err(FsError::Overflow));
        assert_eq!(file.current_offset(), MAX_FILE_OFFSET + 1);
        assert_eq!(file.seek(0, Set), Ok(0));
        fd.set_status_flags(OpenFlags::O_APPEND).unwrap();
        assert_eq!(file.write(b"x"), Err(FsError::Overflow));
        assert_eq!(file.current_offset(), 0);

        // Even if a custom backend appends past MAX_FILE_OFFSET, FileHandle must
        // still clear SUID/SGID on modify before returning Overflow.
        struct SetidSparse {
            size: u64,
            perm: core::sync::atomic::AtomicU16,
        }
        impl Inode for SetidSparse {
            fn ino(&self) -> u64 {
                TestInode.ino()
            }
            fn fs_id(&self) -> u64 {
                TestInode.fs_id()
            }
            fn stat(&self) -> Result<Stat, FsError> {
                let mut st = TestInode.stat()?;
                st.size = self.size;
                st.mode = FileMode::regular(self.perm.load(Ordering::Acquire));
                Ok(st)
            }
            fn setattr(
                &self,
                attr: &SetAttr,
                _context: &crate::topology::MutationContext<'_>,
            ) -> Result<(), FsError> {
                if let Some(m) = attr.mode {
                    self.perm.store(m, Ordering::Release);
                } else if attr.clear_setid {
                    self.perm.fetch_and(!0o6000, Ordering::AcqRel);
                }
                Ok(())
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Ok(prepared.finalize(self, flags, true))
            }
            fn append_write(&self, data: &[u8]) -> Result<(usize, u64), FsError> {
                Ok((data.len(), self.size + data.len() as u64))
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }
        let setid_inode = Arc::try_new(SetidSparse {
            size: MAX_FILE_OFFSET,
            perm: core::sync::atomic::AtomicU16::new(0o4755),
        })
        .unwrap();
        let setid_fd = open_test_file(
            Arc::clone(&setid_inode) as Arc<dyn Inode>,
            OpenFlags::O_RDWR | OpenFlags::O_APPEND,
        );
        assert_eq!(file_handle(&setid_fd).write(b"x"), Err(FsError::Overflow));
        assert_eq!(file_handle(&setid_fd).current_offset(), 0);
        assert_eq!(setid_inode.perm.load(Ordering::Acquire) & 0o6000, 0);

        let huge = open_test_file(Arc::try_new(Sparse(u64::MAX)).unwrap(), OpenFlags::O_RDONLY);
        assert_eq!(file_handle(&huge).seek(1, End), Err(FsError::Overflow));
        assert_eq!(file_handle(&huge).current_offset(), 0);
    }

    #[test]
    fn status_is_shared_without_changing_access_or_creation_state() {
        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let inode = crate::ramfs::RamFsInode::new_file(0x1301, 1, 0o600, 0, 0).unwrap();
        let original = open_test_file(
            inode.clone(),
            OpenFlags::O_CREAT | OpenFlags::O_TRUNC | 0x80000,
        );
        let duplicate = original.try_clone().unwrap();
        let independent = open_test_file(inode, OpenFlags::O_RDWR);

        duplicate
            .set_status_flags(OpenFlags::O_WRONLY | FILE_STATUS_MUTABLE | 0x80000)
            .unwrap();
        assert_eq!(original.status_flags(), Ok(FILE_STATUS_MUTABLE));
        assert_eq!(independent.status_flags(), Ok(OpenFlags::O_RDWR));
        assert!(file_handle(&original).flags().is_create());
        assert!(file_handle(&original).flags().is_truncate());
        assert_eq!(file_handle(&original).write(b"denied"), Err(FsError::BadFd));
        assert_eq!(
            duplicate.set_status_flags(0x2000),
            Err(SyscallError::EOPNOTSUPP)
        );
        assert_eq!(original.status_flags(), Ok(FILE_STATUS_MUTABLE));
        original.set_status_flags(0).unwrap();
        assert_eq!(duplicate.status_flags(), Ok(OpenFlags::O_RDONLY));
    }

    #[test]
    fn append_and_pwrite_follow_status_changes_through_duplicates() {
        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let inode = crate::ramfs::RamFsInode::new_file(0x1302, 1, 0o600, 0, 0).unwrap();
        let original = open_test_file(inode.clone(), OpenFlags::O_RDWR);
        let duplicate = original.try_clone().unwrap();
        let file = file_handle(&original);
        assert_eq!(file.write(b"a"), Ok(1));
        file.seek(0, crate::types::SeekWhence::Set).unwrap();
        duplicate.set_status_flags(OpenFlags::O_APPEND).unwrap();
        assert_eq!(file.write(b"b"), Ok(1));
        assert_eq!(*file.offset.lock(), 2);
        assert_eq!(file_handle(&duplicate).pwrite(0, b"c"), Ok(1));
        assert_eq!(*file.offset.lock(), 2);
        original.set_status_flags(0).unwrap();
        assert_eq!(file_handle(&duplicate).pwrite(0, b"Z"), Ok(1));
        assert_eq!(*file.offset.lock(), 2);
        let mut bytes = [0; 3];
        assert_eq!(inode.read_at(0, &mut bytes), Ok(3));
        assert_eq!(&bytes, b"Zbc");

        // RWF_NOAPPEND (0x20) overrides O_APPEND on positioned direct writes;
        // RWF_APPEND (0x10) forces append even when O_APPEND is cleared.
        let direct = original.direct_rw_arm().unwrap();
        duplicate.set_status_flags(OpenFlags::O_APPEND).unwrap();
        assert_eq!(direct.pwrite_flags(0, b"X", 0x20), Ok(1));
        assert_eq!(inode.read_at(0, &mut bytes), Ok(3));
        assert_eq!(&bytes, b"Xbc");
        original.set_status_flags(0).unwrap();
        assert_eq!(direct.pwrite_flags(0, b"!", 0x10), Ok(1));
        let mut bytes4 = [0; 4];
        assert_eq!(inode.read_at(0, &mut bytes4), Ok(4));
        assert_eq!(&bytes4, b"Xbc!");

        // Current-offset `write_flags` (used by `pwritev2(..., -1, flags)`):
        // - RWF_APPEND (0x10) appends to EOF and advances f_pos even without O_APPEND.
        // - RWF_NOAPPEND (0x20) overrides O_APPEND (and RWF_APPEND) and writes at f_pos.
        file.seek(1, crate::types::SeekWhence::Set).unwrap();
        assert_eq!(direct.write_flags(b"?", 0x10), Ok(1));
        assert_eq!(*file.offset.lock(), 5);
        let mut bytes5 = [0; 5];
        assert_eq!(inode.read_at(0, &mut bytes5), Ok(5));
        assert_eq!(&bytes5, b"Xbc!?");

        duplicate.set_status_flags(OpenFlags::O_APPEND).unwrap();
        file.seek(1, crate::types::SeekWhence::Set).unwrap();
        assert_eq!(direct.write_flags(b"Y", 0x20 | 0x10 | 0x02), Ok(1));
        assert_eq!(*file.offset.lock(), 2);
        assert_eq!(inode.read_at(0, &mut bytes5), Ok(5));
        assert_eq!(&bytes5, b"XYc!?");
    }

    #[test]
    fn dir_handle_supports_seek_set_and_cur_but_rejects_seek_end_and_opath() {
        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = crate::ramfs::RamFs::try_new().unwrap();
        let dir = fs.root_inode();
        let dir_fd = PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(fs.clone())
            .finalize(dir.clone(), OpenFlags::new(OpenFlags::O_RDONLY), false);
        let h = file_handle(&dir_fd);

        // SEEK_SET / SEEK_CUR work on both try_seek_fast and seek()
        assert_eq!(h.try_seek_fast(4, 0), Some(Ok(4)));
        assert_eq!(h.try_seek_fast(2, 1), Some(Ok(6)));
        assert_eq!(h.try_seek_fast(0, 0), Some(Ok(0)));
        assert_eq!(h.try_seek_fast(-1, 0), Some(Err(SyscallError::EINVAL)));
        assert_eq!(h.try_seek_fast(0, 2), Some(Err(SyscallError::EINVAL)));
        assert_eq!(h.seek(3, crate::types::SeekWhence::Set), Ok(3));
        assert_eq!(h.seek(-1, crate::types::SeekWhence::Cur), Ok(2));
        assert_eq!(
            h.seek(0, crate::types::SeekWhence::End),
            Err(FsError::Invalid)
        );

        // O_PATH directory rejects lseek
        let opath_dir = PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(fs)
            .finalize(dir, OpenFlags::new(OpenFlags::O_PATH), false);
        assert_eq!(
            file_handle(&opath_dir).try_seek_fast(0, 0),
            Some(Err(SyscallError::EINVAL))
        );
    }

    #[test]
    fn path_descriptions_reject_status_and_io_mutation() {
        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let descriptor = open_test_file(
            Arc::new(TestInode),
            OpenFlags::O_PATH | OpenFlags::O_NOFOLLOW | OpenFlags::O_RDWR | FILE_STATUS_MUTABLE,
        );
        assert_eq!(
            descriptor.status_flags(),
            Ok(OpenFlags::O_PATH | OpenFlags::O_NOFOLLOW)
        );
        assert_eq!(descriptor.set_status_flags(0), Err(SyscallError::EBADF));
        let file = file_handle(&descriptor);
        assert_eq!(file.read(&mut [0; 1]), Err(FsError::BadFd));
        assert_eq!(file.write(b"x"), Err(FsError::BadFd));
        assert_eq!(file.pwrite(0, b"x"), Err(FsError::BadFd));
    }

    #[test]
    fn concurrent_append_uses_inode_atomicity_after_fcntl_change() {
        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let inode = crate::ramfs::RamFsInode::new_file(0x1303, 1, 0o600, 0, 0).unwrap();
        let first = open_test_file(inode.clone(), OpenFlags::O_RDWR);
        let first_duplicate = first.try_clone().unwrap();
        first_duplicate
            .set_status_flags(OpenFlags::O_APPEND)
            .unwrap();
        let second = open_test_file(inode.clone(), OpenFlags::O_RDWR | OpenFlags::O_APPEND);
        let first = file_handle(&first).clone();
        let second = file_handle(&second).clone();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let second_barrier = barrier.clone();
        let writer = std::thread::spawn(move || {
            barrier.wait();
            for _ in 0..128 {
                assert_eq!(first.write(&[0x11; 8]), Ok(8));
            }
        });
        second_barrier.wait();
        for _ in 0..128 {
            assert_eq!(second.write(&[0x22; 8]), Ok(8));
        }
        writer.join().unwrap();
        let mut bytes = [0; 2048];
        assert_eq!(inode.read_at(0, &mut bytes), Ok(bytes.len()));
        assert_eq!(inode.stat().unwrap().size, bytes.len() as u64);
        assert_eq!(
            bytes
                .chunks_exact(8)
                .filter(|record| *record == [0x11; 8])
                .count(),
            128
        );
        assert_eq!(
            bytes
                .chunks_exact(8)
                .filter(|record| *record == [0x22; 8])
                .count(),
            128
        );
    }

    impl Inode for TestInode {
        fn ino(&self) -> u64 {
            1
        }

        fn fs_id(&self) -> u64 {
            1
        }

        fn stat(&self) -> Result<Stat, FsError> {
            Ok(Stat {
                dev: 1,
                ino: 1,
                mode: FileMode::new(FileType::Regular, 0o600),
                nlink: 1,
                uid: 0,
                gid: 0,
                rdev: 0,
                size: 0,
                blksize: 4096,
                blocks: 0,
                atime: TimeSpec::new(0, 0),
                mtime: TimeSpec::new(0, 0),
                ctime: TimeSpec::new(0, 0),
            })
        }

        fn open(
            self: Arc<Self>,
            flags: OpenFlags,
            prepared: PreparedFileHandle,
        ) -> Result<FileDescriptor, FsError> {
            let inode: Arc<dyn Inode> = self;
            Ok(prepared.finalize(inode, flags, true))
        }

        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    #[test]
    fn descriptor_and_shared_offset_charges_have_exact_lifetimes() {
        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Vfs);

        let prepared = PreparedFileHandle::try_new().expect("prepare file handle");
        let prepared_snapshot = mm::heap_class_snapshot(HeapClass::Vfs);
        assert!(prepared_snapshot.committed_bytes > before.committed_bytes);
        assert_eq!(prepared_snapshot.reserved_bytes, before.reserved_bytes);
        drop(prepared);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Vfs), before);

        let inode = Arc::new(TestInode);
        let original = inode
            .clone()
            .open(
                OpenFlags::new(OpenFlags::O_RDWR),
                PreparedFileHandle::try_new()
                    .expect("prepare original descriptor")
                    .bind_filesystem(owner(inode.clone())),
            )
            .expect("finalize original descriptor");
        let one_descriptor = mm::heap_class_snapshot(HeapClass::Vfs);
        let original_handle = original
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("original FileHandle");
        let weak = original_handle.offset.downgrade();

        let cloned = original.try_clone().expect("fallible descriptor clone");
        let two_descriptors = mm::heap_class_snapshot(HeapClass::Vfs);
        // Phase 5: `FileHandle` (<= 40B) is stored inline in `FileDescriptor`,
        // so cloning shares the admitted `SharedFileOffsetInner` with zero extra
        // VFS heap charge.
        assert_eq!(
            two_descriptors.committed_bytes,
            one_descriptor.committed_bytes
        );
        let cloned_handle = cloned
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("cloned FileHandle");
        assert!(SharedFileOffset::ptr_eq(
            &original_handle.offset,
            &cloned_handle.offset
        ));
        assert_eq!(cloned_handle.offset.strong_count(), 2);

        drop(original);
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::Vfs),
            one_descriptor,
            "dropping one inline descriptor must keep the shared offset charge intact"
        );
        let cloned_handle = cloned
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("retained clone FileHandle");
        assert_eq!(cloned_handle.offset.strong_count(), 1);
        *cloned_handle.offset.lock() = 0x5a5a;
        assert_eq!(
            *weak.upgrade().expect("clone keeps offset live").lock(),
            0x5a5a
        );

        drop(cloned);
        let weak_only = mm::heap_class_snapshot(HeapClass::Vfs);
        assert!(weak_only.committed_bytes > before.committed_bytes);
        assert_eq!(weak_only.committed_bytes, one_descriptor.committed_bytes);
        assert!(weak.upgrade().is_none());

        drop(weak);
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::Vfs),
            before,
            "the last Weak must deallocate backing before releasing its charge"
        );
    }
}

#[cfg(test)]
mod durability_tests {
    extern crate std;

    use super::*;
    use crate::types::TimeSpec;
    use crate::HEAP_TEST_LOCK;
    use core::sync::atomic::AtomicBool;

    struct KindInode(FileType);

    impl Inode for KindInode {
        fn ino(&self) -> u64 {
            1
        }
        fn fs_id(&self) -> u64 {
            7
        }
        fn stat(&self) -> Result<Stat, FsError> {
            Ok(Stat {
                dev: 1,
                ino: 1,
                mode: FileMode::new(self.0, 0o600),
                nlink: 1,
                uid: 0,
                gid: 0,
                rdev: 0,
                size: 0,
                blksize: 4096,
                blocks: 0,
                atime: TimeSpec::new(0, 0),
                mtime: TimeSpec::new(0, 0),
                ctime: TimeSpec::new(0, 0),
            })
        }
        fn open(
            self: Arc<Self>,
            flags: OpenFlags,
            prepared: PreparedFileHandle,
        ) -> Result<FileDescriptor, FsError> {
            let inode: Arc<dyn Inode> = self;
            Ok(prepared.finalize(inode, flags, false))
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    struct CountingFs {
        inode: Arc<dyn Inode>,
        syncs: AtomicUsize,
        unhealthy: AtomicBool,
    }

    impl FileSystem for CountingFs {
        fn fs_id(&self) -> u64 {
            7
        }
        fn fs_type(&self) -> &'static str {
            "st-k4-test"
        }
        fn root_inode(&self) -> Arc<dyn Inode> {
            self.inode.clone()
        }
        fn lookup(&self, _parent: &Arc<dyn Inode>, _name: &str) -> Result<Arc<dyn Inode>, FsError> {
            Err(FsError::NotFound)
        }
        fn sync(&self) -> Result<(), FsError> {
            // lint-fetch-add: allow (test-only call counter)
            self.syncs.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn check_io_health(&self) -> Result<(), FsError> {
            if self.unhealthy.load(Ordering::SeqCst) {
                Err(FsError::Io)
            } else {
                Ok(())
            }
        }
    }

    fn open(kind: FileType, flags: u32) -> (Arc<CountingFs>, FileDescriptor) {
        // lint-fallible: BOUNDED(test-only fixture)
        let inode: Arc<dyn Inode> = Arc::new(KindInode(kind));
        // lint-fallible: BOUNDED(test-only fixture)
        let fs = Arc::new(CountingFs {
            inode: inode.clone(),
            syncs: AtomicUsize::new(0),
            unhealthy: AtomicBool::new(false),
        });
        let descriptor = PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(fs.clone())
            .finalize(inode, OpenFlags::new(flags), false);
        (fs, descriptor)
    }

    fn handle(descriptor: &FileDescriptor) -> &FileHandle {
        descriptor.as_any().downcast_ref::<FileHandle>().unwrap()
    }

    #[test]
    fn fsync_is_decided_by_object_kind_and_reaches_the_owner() {
        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        for kind in [FileType::Regular, FileType::Directory, FileType::Symlink] {
            let (fs, descriptor) = open(kind, OpenFlags::O_RDONLY);
            assert_eq!(handle(&descriptor).fsync(), Ok(()));
            assert_eq!(fs.syncs.load(Ordering::SeqCst), 1);
        }
        // Direct `sync_barrier` enforces RWF_DSYNC / RWF_SYNC on the pinned open
        // file independently of chunked `write_flags` / `pwrite_flags` progress.
        {
            let inode: Arc<dyn Inode> =
                crate::ramfs::RamFsInode::new_file(7, 1, 0o600, 0, 0).unwrap();
            // lint-fallible: BOUNDED(test-only fixture)
            let fs = Arc::new(CountingFs {
                inode: inode.clone(),
                syncs: AtomicUsize::new(0),
                unhealthy: AtomicBool::new(false),
            });
            let descriptor = PreparedFileHandle::try_new()
                .unwrap()
                .bind_filesystem(fs.clone())
                .finalize(inode, OpenFlags::new(OpenFlags::O_RDWR), true);
            let direct = descriptor.direct_rw_arm().unwrap();
            assert_eq!(direct.write_flags(b"a", 0), Ok(1));
            assert_eq!(direct.sync_barrier(0), Ok(()));
            assert_eq!(fs.syncs.load(Ordering::SeqCst), 0);
            assert_eq!(direct.write_flags(b"b", 0x02), Ok(1)); // RWF_DSYNC
            assert_eq!(fs.syncs.load(Ordering::SeqCst), 0);
            assert_eq!(direct.sync_barrier(0x02), Ok(()));
            assert_eq!(fs.syncs.load(Ordering::SeqCst), 1);
            assert_eq!(direct.write_flags(b"c", 0x04), Ok(1)); // RWF_SYNC
            assert_eq!(direct.sync_barrier(0x04), Ok(()));
            assert_eq!(fs.syncs.load(Ordering::SeqCst), 2);
            assert_eq!(direct.pwrite_flags(0, b"Z", 0x04), Ok(1)); // RWF_SYNC positioned
            assert_eq!(direct.sync_barrier(0x04), Ok(()));
            assert_eq!(fs.syncs.load(Ordering::SeqCst), 3);
        }
        for kind in [FileType::CharDevice, FileType::BlockDevice, FileType::Fifo] {
            let (fs, descriptor) = open(kind, OpenFlags::O_RDWR);
            assert_eq!(handle(&descriptor).fsync(), Err(FsError::Invalid));
            assert_eq!(fs.syncs.load(Ordering::SeqCst), 0);
        }
        let (fs, descriptor) = open(FileType::Regular, OpenFlags::O_PATH);
        assert_eq!(handle(&descriptor).fsync(), Err(FsError::BadFd));
        assert_eq!(fs.syncs.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn sync_barrier_combines_open_and_rwf_flags_and_fails_closed_on_regular_files() {
        struct RecordingSyncInode {
            file_type: FileType,
            calls: spin::Mutex<alloc::vec::Vec<bool>>,
            err: spin::Mutex<Option<FsError>>,
        }

        impl Inode for RecordingSyncInode {
            fn ino(&self) -> u64 {
                9001
            }
            fn fs_id(&self) -> u64 {
                7
            }
            fn stat(&self) -> Result<Stat, FsError> {
                Ok(Stat {
                    ino: 9001,
                    mode: FileMode::new(self.file_type, 0o600),
                    nlink: 1,
                    size: 0,
                    ..Stat::default()
                })
            }
            fn open(
                self: Arc<Self>,
                _flags: OpenFlags,
                _prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Err(FsError::NotSupported)
            }
            fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
                Ok(0)
            }
            fn write_at(&self, _offset: u64, buf: &[u8]) -> Result<usize, FsError> {
                Ok(buf.len())
            }
            fn append_write(&self, buf: &[u8]) -> Result<(usize, u64), FsError> {
                Ok((buf.len(), buf.len() as u64))
            }
            fn sync_inode(&self, data_only: bool) -> Option<Result<(), FsError>> {
                {
                    let mut log = self.calls.lock();
                    log.try_reserve(1).unwrap();
                    // lint-fallible: PREALLOCATED(one test sync call entry)
                    log.push(data_only);
                }
                if let Some(err) = *self.err.lock() {
                    Some(Err(err))
                } else {
                    Some(Ok(()))
                }
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }
        }

        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // lint-fallible: BOUNDED(test-only fixture)
        let rec = Arc::new(RecordingSyncInode {
            file_type: FileType::Regular,
            calls: spin::Mutex::new(alloc::vec::Vec::new()),
            err: spin::Mutex::new(None),
        });
        let inode: Arc<dyn Inode> = rec.clone();
        // lint-fallible: BOUNDED(test-only fixture)
        let fs = Arc::new(CountingFs {
            inode: inode.clone(),
            syncs: AtomicUsize::new(0),
            unhealthy: AtomicBool::new(false),
        });

        // 1) `O_SYNC` + `RWF_DSYNC` must NOT downgrade full sync to data-only;
        //    `O_DSYNC` + `RWF_SYNC` upgrades to full sync; `O_DSYNC` alone uses data_only.
        {
            let fd = PreparedFileHandle::try_new()
                .unwrap()
                .bind_filesystem(fs.clone())
                .finalize(
                    inode.clone(),
                    OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_SYNC),
                    true,
                );
            // Zero-length write must NOT invoke a durability barrier.
            assert_eq!(handle(&fd).write(&[]), Ok(0));
            assert!(rec.calls.lock().is_empty());

            let direct = fd.direct_rw_arm().unwrap();
            assert_eq!(direct.write_flags(b"x", 0x02), Ok(1)); // RWF_DSYNC on O_SYNC fd
            assert!(rec.calls.lock().is_empty());
            assert_eq!(direct.sync_barrier(0x02), Ok(()));
            assert_eq!(rec.calls.lock().as_slice(), &[false]);

            rec.calls.lock().clear();
            assert_eq!(direct.sync_barrier(0), Ok(()));
            assert_eq!(rec.calls.lock().as_slice(), &[false]);
        }
        {
            rec.calls.lock().clear();
            let fd = PreparedFileHandle::try_new()
                .unwrap()
                .bind_filesystem(fs.clone())
                .finalize(
                    inode.clone(),
                    OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_DSYNC),
                    true,
                );
            let direct = fd.direct_rw_arm().unwrap();
            assert_eq!(direct.sync_barrier(0), Ok(()));
            assert_eq!(direct.sync_barrier(0x02), Ok(()));
            assert_eq!(direct.sync_barrier(0x04), Ok(())); // RWF_SYNC upgrades O_DSYNC
            assert_eq!(rec.calls.lock().as_slice(), &[true, true, false]);
        }

        // 2) Permanent regular-file sync failures (`Invalid`, `NotSupported`, `Again`)
        //    must NEVER be swallowed as success; they must fail closed as EIO/Io.
        for injected in [FsError::Invalid, FsError::NotSupported, FsError::Again] {
            *rec.err.lock() = Some(injected);
            let fd = PreparedFileHandle::try_new()
                .unwrap()
                .bind_filesystem(fs.clone())
                .finalize(
                    inode.clone(),
                    OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_SYNC),
                    true,
                );
            assert_eq!(handle(&fd).write(b"y"), Err(FsError::Io));
            let direct = fd.direct_rw_arm().unwrap();
            assert_eq!(direct.sync_barrier(0), Err(SyscallError::EIO));
            assert_eq!(direct.sync_barrier(0x04), Err(SyscallError::EIO));
        }

        // 3) A writable block-device inode without a recognized devfs sync backend
        //    MUST fail closed with Io/EIO on synchronous-write barriers instead of succeeding.
        {
            // lint-fallible: BOUNDED(test-only fixture)
            let blk_inode: Arc<dyn Inode> = Arc::new(RecordingSyncInode {
                file_type: FileType::BlockDevice,
                calls: spin::Mutex::new(alloc::vec::Vec::new()),
                err: spin::Mutex::new(None),
            });
            let blk_fd = PreparedFileHandle::try_new()
                .unwrap()
                .bind_filesystem(fs.clone())
                .finalize(
                    blk_inode,
                    OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_SYNC),
                    true,
                );
            assert_eq!(handle(&blk_fd).write(b"z"), Err(FsError::Io));
            let direct = blk_fd.direct_rw_arm().unwrap();
            assert_eq!(direct.sync_barrier(0), Err(SyscallError::EIO));
            assert_eq!(direct.sync_barrier(0x04), Err(SyscallError::EIO));
        }
    }

    #[test]
    fn descriptor_pins_its_filesystem_through_clones() {
        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let (fs, descriptor) = open(FileType::Regular, OpenFlags::O_RDWR);
        let duplicate = handle(&descriptor).clone();
        let observed = Arc::downgrade(&fs);
        drop(fs);
        drop(descriptor);
        // The namespace and every other owner are gone; the duplicate still
        // reaches the same filesystem instead of a lookup target.
        assert_eq!(duplicate.fsync(), Ok(()));
        assert_eq!(observed.upgrade().unwrap().syncs.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn sync_file_range_never_flushes_and_reports_health() {
        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        for kind in [
            FileType::Regular,
            FileType::Directory,
            FileType::Symlink,
            FileType::BlockDevice,
        ] {
            let (fs, descriptor) = open(kind, OpenFlags::O_RDONLY);
            assert_eq!(handle(&descriptor).sync_file_range(), Ok(true));
            assert_eq!(fs.syncs.load(Ordering::SeqCst), 0);
        }
        let (_fs, descriptor) = open(FileType::Fifo, OpenFlags::O_RDONLY);
        assert_eq!(handle(&descriptor).sync_file_range(), Ok(false));
        let (fs, descriptor) = open(FileType::Regular, OpenFlags::O_RDONLY);
        fs.unhealthy.store(true, Ordering::SeqCst);
        assert_eq!(handle(&descriptor).sync_file_range(), Err(FsError::Io));
    }

    #[test]
    fn an_unimplemented_filesystem_sync_fails_closed() {
        struct SilentFs(Arc<dyn Inode>);
        impl FileSystem for SilentFs {
            fn fs_id(&self) -> u64 {
                7
            }
            fn fs_type(&self) -> &'static str {
                "st-k4-silent"
            }
            fn root_inode(&self) -> Arc<dyn Inode> {
                self.0.clone()
            }
            fn lookup(
                &self,
                _parent: &Arc<dyn Inode>,
                _name: &str,
            ) -> Result<Arc<dyn Inode>, FsError> {
                Err(FsError::NotFound)
            }
        }
        // lint-fallible: BOUNDED(test-only fixture)
        let fs = SilentFs(Arc::new(KindInode(FileType::Regular)));
        assert_eq!(fs.sync(), Err(FsError::NotSupported));
    }

    #[test]
    fn batch10_shared_offset_unlocked_during_copyout_and_noexec_seal_blocks_mmap_exec() {
        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = crate::ramfs::RamFs::try_new().expect("ramfs");
        let guard = crate::topology::write();
        let mutation = guard.setup(0, 0);
        let inode = fs
            .create(
                &fs.root_inode(),
                "pos_test",
                FileMode::regular(0o644),
                &mutation,
            )
            .expect("create");
        drop(guard);
        inode.write_at(0, b"hello world").expect("seed");

        let prepared = PreparedFileHandle::try_new()
            .expect("prepared")
            .bind_filesystem(fs.clone());
        let fd = inode
            .open(OpenFlags::new(OpenFlags::O_RDWR), prepared)
            .expect("open");
        let fh = fd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle");

        // P0-3: Verify SharedFileOffset spinlock is NOT held during copyout callback.
        let direct = fh.direct_rw_arm().expect("direct rw");
        let mut buf = [0u8; 5];
        let mut try_lock_ok = false;
        let n = direct
            .read_with_commit(&mut buf, &mut |bytes| {
                assert_eq!(bytes, b"hello");
                try_lock_ok = fh.offset.try_lock().is_some();
                Ok(())
            })
            .expect("read_with_commit ok");
        assert_eq!(n, 5);
        assert!(
            try_lock_ok,
            "SharedFileOffset spinlock must NOT be held across userspace copyout"
        );
        assert_eq!(fh.current_offset(), 5);

        // Failed copyout (EFAULT) must NOT advance the offset.
        let mut buf2 = [0u8; 6];
        assert_eq!(
            direct.read_with_commit(&mut buf2, &mut |_| Err(SyscallError::EFAULT)),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(fh.current_offset(), 5);

        // P1-7: MFD_NOEXEC_SEAL memfd (F_SEAL_EXEC + mode 0o666) must disallow PROT_EXEC mmap.
        let memfd_inode = fs
            .create_memfd_inode(true, true, 0, 0)
            .expect("create_memfd_inode");
        let mprep = PreparedFileHandle::try_new()
            .expect("prep")
            .bind_filesystem(fs.clone());
        let mfd = memfd_inode
            .open(OpenFlags::new(OpenFlags::O_RDWR), mprep)
            .expect("open memfd");
        let mfh = mfd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("memfd FileHandle");
        let backing = mfh.mmap_backing(false).expect("mmap_backing");
        assert!(
            !backing.allows_exec(),
            "MFD_NOEXEC_SEAL memfd must deny PROT_EXEC mmap"
        );

        // Round-2 P2: Sealing a non-executable memfd with F_SEAL_EXEC AFTER mmap
        // must immediately deny subsequent mprotect(PROT_EXEC) via allows_exec().
        let late_memfd = fs
            .create_memfd_inode(true, false, 0, 0)
            .expect("create sealable memfd");
        {
            let g = crate::topology::write();
            let m = g.setup(0, 0);
            late_memfd
                .setattr(
                    &SetAttr {
                        mode: Some(0o644),
                        ..Default::default()
                    },
                    &m,
                )
                .expect("chmod 0o644");
        }
        let lprep = PreparedFileHandle::try_new()
            .expect("lprep")
            .bind_filesystem(fs);
        let lfd = late_memfd
            .clone()
            .open(OpenFlags::new(OpenFlags::O_RDWR), lprep)
            .expect("open late memfd");
        let lfh = lfd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("late FileHandle");
        let late_backing = lfh.mmap_backing(false).expect("late mmap_backing");
        assert!(late_backing.allows_exec());
        late_memfd
            .add_seals(crate::ramfs::F_SEAL_EXEC)
            .expect("add F_SEAL_EXEC");
        assert!(
            !late_backing.allows_exec(),
            "post-mmap F_SEAL_EXEC on non-exec memfd must revoke allows_exec()"
        );
    }

    #[test]
    fn batch10_setid_cleared_on_write_pwrite_and_fast_paths_bail_out() {
        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = crate::ramfs::RamFs::try_new().expect("ramfs");
        let guard = crate::topology::write();
        let mutation = guard.setup(0, 0);
        let inode = fs
            .create(
                &fs.root_inode(),
                "suid_file",
                FileMode::regular(0o6777),
                &mutation,
            )
            .expect("create");
        drop(guard);

        let prepared = PreparedFileHandle::try_new()
            .expect("prepared")
            .bind_filesystem(fs.clone());
        let fd = inode
            .clone()
            .open(OpenFlags::new(OpenFlags::O_RDWR), prepared)
            .expect("open");
        let fh = fd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle");

        // P1-4: Fast paths must bail out (return None) when setid bits are set.
        assert!(fh.try_write_fast(b"a").is_none());
        assert!(fh.try_pwrite_fast(0, b"a", false).is_none());
        assert!(fh.try_ftruncate_fast(0).is_none());
        assert!(fh.try_fallocate_fast(0, 0, 16).is_none());

        // Writing via FileHandle::write strips both S_ISUID and executable S_ISGID.
        assert_eq!(fh.write(b"abc"), Ok(3));
        assert_eq!(
            inode.stat().expect("stat").mode.perm,
            0o0777,
            "write must clear S_ISUID and executable S_ISGID"
        );
        // `try_fallocate_fast` must still return None even after setid bits are
        // cleared so `fallocate` never runs under `FilesTable::lock()`.
        assert!(fh.try_fallocate_fast(0, 0, 16).is_none());

        // Non-executable S_ISGID (0o2666, no 0o0010) is preserved on write (Linux parity).
        {
            let g = crate::topology::write();
            let m = g.setup(0, 0);
            inode
                .setattr(
                    &SetAttr {
                        mode: Some(0o2666),
                        ..Default::default()
                    },
                    &m,
                )
                .expect("chmod 0o2666");
        }
        assert_eq!(fh.write(b"d"), Ok(1));
        assert_eq!(
            inode.stat().expect("stat").mode.perm,
            0o2666,
            "non-group-exec S_ISGID must remain set on write"
        );

        // S_ISUID cleared on pwrite.
        {
            let g = crate::topology::write();
            let m = g.setup(0, 0);
            inode
                .setattr(
                    &SetAttr {
                        mode: Some(0o4755),
                        ..Default::default()
                    },
                    &m,
                )
                .expect("chmod 0o4755");
        }
        assert_eq!(fh.pwrite(0, b"z"), Ok(1));
        assert_eq!(
            inode.stat().expect("stat").mode.perm,
            0o0755,
            "pwrite must clear S_ISUID"
        );

        // P2-13 & Issue #393: O_DIRECT open must bail out of all fast paths
        // (try_read_fast_uninit, try_pread_fast_uninit, try_write_fast, try_pwrite_fast)
        // and enforce 512-byte offset/length alignment on RamFs regular files.
        let fs_for_append = Arc::clone(&fs);
        let dprep = PreparedFileHandle::try_new()
            .expect("dprep")
            .bind_filesystem(fs);
        let dfd = inode
            .clone()
            .open(
                OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_DIRECT),
                dprep,
            )
            .expect("open O_DIRECT");
        let dfh = dfd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle");
        let mut uninit_buf = [core::mem::MaybeUninit::<u8>::uninit(); 16];
        assert!(dfh.try_read_fast_uninit(&mut uninit_buf).is_none());
        assert!(dfh.try_pread_fast_uninit(0, &mut uninit_buf).is_none());
        assert!(dfh.try_write_fast(b"a").is_none());
        assert!(dfh.try_pwrite_fast(0, b"a", false).is_none());
        assert_eq!(dfh.direct_io_align(), Some(512));
        let mut small = [0u8; 10];
        assert_eq!(dfh.read(&mut small), Err(FsError::Invalid));
        assert_eq!(dfh.write(b"unaligned"), Err(FsError::Invalid));
        assert_eq!(dfh.pwrite(1, &[0u8; 512]), Err(FsError::Invalid));
        let mut aligned = [0u8; 512];
        assert!(dfh.write(&aligned).is_ok());
        assert_eq!(dfh.seek(0, crate::types::SeekWhence::Set), Ok(0));
        assert_eq!(dfh.read(&mut aligned), Ok(512));

        // O_DIRECT | O_APPEND must enforce EOF alignment atomically under the inode lock.
        assert_eq!(fh.pwrite(512, b"tail"), Ok(4)); // file size is now 516 (unaligned)
        let adprep = PreparedFileHandle::try_new()
            .expect("adprep")
            .bind_filesystem(fs_for_append);
        let adfd = inode
            .open(
                OpenFlags::new(OpenFlags::O_WRONLY | OpenFlags::O_APPEND | OpenFlags::O_DIRECT),
                adprep,
            )
            .expect("open O_APPEND|O_DIRECT");
        let adfh = adfd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle");
        assert_eq!(adfh.write(&aligned), Err(FsError::Invalid));
        assert_eq!(adfh.pwrite(0, &aligned), Err(FsError::Invalid));
        // Pad file size to 1024 (aligned): O_DIRECT | O_APPEND now succeeds.
        assert_eq!(fh.pwrite(516, &[0u8; 508]), Ok(508));
        assert_eq!(adfh.write(&aligned), Ok(512));
    }

    #[test]
    // lint-fallible-fn: BOUNDED(test-only fixture)
    fn vfs_io_max_eof_short_read_direct_align_and_unthrottled_write() {
        use core::sync::atomic::AtomicUsize;

        struct DiskMockInode {
            data: spin::Mutex<alloc::vec::Vec<u8>>,
            last_read_slice_len: AtomicUsize,
        }
        impl Inode for DiskMockInode {
            fn ino(&self) -> u64 {
                9001
            }
            fn fs_id(&self) -> u64 {
                9001
            }
            fn is_disk_backed(&self) -> bool {
                true
            }
            fn direct_io_align(&self) -> Option<usize> {
                Some(512)
            }
            fn stat(&self) -> Result<Stat, FsError> {
                let len = self.data.lock().len() as u64;
                Ok(Stat {
                    dev: 9001,
                    ino: 9001,
                    mode: FileMode::regular(0o644),
                    nlink: 1,
                    uid: 0,
                    gid: 0,
                    rdev: 0,
                    size: len,
                    blksize: 4096,
                    blocks: len.div_ceil(512),
                    atime: TimeSpec::new(0, 0),
                    mtime: TimeSpec::new(0, 0),
                    ctime: TimeSpec::new(0, 0),
                })
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Ok(prepared.finalize(self, flags, true))
            }
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
                self.last_read_slice_len.store(buf.len(), Ordering::SeqCst);
                let data = self.data.lock();
                let start = (offset as usize).min(data.len());
                let avail = data.len() - start;
                let n = avail.min(buf.len());
                buf[..n].copy_from_slice(&data[start..start + n]);
                Ok(n)
            }
            fn write_at(&self, offset: u64, src: &[u8]) -> Result<usize, FsError> {
                let mut data = self.data.lock();
                let end = (offset as usize).saturating_add(src.len());
                if end > data.len() {
                    // lint-fallible: BOUNDED(test-only fixture)
                    data.resize(end, 0);
                }
                data[offset as usize..end].copy_from_slice(src);
                Ok(src.len())
            }
            fn append_write(&self, src: &[u8]) -> Result<(usize, u64), FsError> {
                let mut data = self.data.lock();
                // lint-fallible: BOUNDED(test-only fixture)
                data.extend_from_slice(src);
                Ok((src.len(), data.len() as u64))
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }
        }
        struct DiskMockFs(Arc<dyn Inode>);
        impl FileSystem for DiskMockFs {
            fn fs_id(&self) -> u64 {
                9001
            }
            fn fs_type(&self) -> &'static str {
                "ext2"
            }
            fn root_inode(&self) -> Arc<dyn Inode> {
                self.0.clone()
            }
            fn lookup(&self, _p: &Arc<dyn Inode>, _n: &str) -> Result<Arc<dyn Inode>, FsError> {
                Err(FsError::NotFound)
            }
        }

        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // lint-fallible: BOUNDED(test-only fixture)
        let inode = Arc::new(DiskMockInode {
            // lint-fallible: BOUNDED(test-only fixture)
            data: spin::Mutex::new(alloc::vec![0xABu8; 10]),
            last_read_slice_len: AtomicUsize::new(0),
        });
        // lint-fallible: BOUNDED(test-only fixture)
        let fs: Arc<dyn FileSystem> = Arc::new(DiskMockFs(inode.clone()));
        let prep = PreparedFileHandle::try_new()
            .expect("prep")
            .bind_filesystem(fs.clone());
        let fd = inode
            .clone()
            .open(OpenFlags::new(OpenFlags::O_RDWR), prep)
            .expect("open");
        let fh = fd.as_any().downcast_ref::<FileHandle>().expect("fh");

        let root = kernel_core::cgroup::root_cgroup();
        let before = root.get_stats();

        // 1. 32 KiB read on a 10-byte regular file must bound its reservation & slice to 10B.
        // lint-fallible: BOUNDED(test-only fixture)
        let mut big_buf = alloc::vec![0u8; 32 * 1024];
        assert_eq!(fh.read(&mut big_buf), Ok(10));
        assert_eq!(inode.last_read_slice_len.load(Ordering::SeqCst), 10);
        let after_read = root.get_stats();
        assert_eq!(after_read.io_read_bytes - before.io_read_bytes, 10);
        assert_eq!(after_read.io_read_ios - before.io_read_ios, 1);

        // 2. Subsequent EOF read must transfer 0 bytes and record 0 IOPS.
        assert_eq!(fh.read(&mut big_buf), Ok(0));
        let after_eof = root.get_stats();
        assert_eq!(after_eof.io_read_bytes, after_read.io_read_bytes);
        assert_eq!(after_eof.io_read_ios, after_read.io_read_ios);

        // 3. DirectRw pread at EOF also records 0 bytes and 0 IOPS.
        let direct = fh.direct_rw_arm().expect("direct");
        assert_eq!(direct.pread(10, &mut big_buf), Ok(0));
        let after_pread_eof = root.get_stats();
        assert_eq!(after_pread_eof.io_read_bytes, after_read.io_read_bytes);
        assert_eq!(after_pread_eof.io_read_ios, after_read.io_read_ios);

        // 4. Unaligned O_DIRECT read/write rejected before charging/accounting.
        let dprep = PreparedFileHandle::try_new()
            .expect("dprep")
            .bind_filesystem(fs);
        let dfd = inode
            .clone()
            .open(
                OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_DIRECT),
                dprep,
            )
            .expect("open direct");
        let dfh = dfd.as_any().downcast_ref::<FileHandle>().expect("dfh");
        let mut unaligned = [0u8; 7];
        assert_eq!(dfh.read(&mut unaligned), Err(FsError::Invalid));
        assert_eq!(dfh.write(&unaligned), Err(FsError::Invalid));
        assert_eq!(dfh.pwrite(1, &[0u8; 512]), Err(FsError::Invalid));
        let after_direct_err = root.get_stats();
        assert_eq!(after_direct_err.io_read_ios, after_read.io_read_ios);
        assert_eq!(after_direct_err.io_write_ios, after_read.io_write_ios);

        // 5. write_unthrottled writes data without charging io.stat.
        assert_eq!(fh.write_unthrottled(b"acct"), Ok(4));
        let after_unthrottled = root.get_stats();
        assert_eq!(after_unthrottled.io_write_bytes, after_read.io_write_bytes);
        assert_eq!(after_unthrottled.io_write_ios, after_read.io_write_ios);
    }

    #[test]
    // lint-fallible-fn: BOUNDED(test-only fixture)
    fn vfs_io_max_copyout_efault_accounts_backing_read_and_bounds_growth() {
        use core::sync::atomic::AtomicUsize;

        struct GrowingDiskInode {
            data: spin::Mutex<alloc::vec::Vec<u8>>,
            observed_buf_len: AtomicUsize,
        }
        impl Inode for GrowingDiskInode {
            fn ino(&self) -> u64 {
                9002
            }
            fn fs_id(&self) -> u64 {
                9002
            }
            fn is_disk_backed(&self) -> bool {
                true
            }
            fn stat(&self) -> Result<Stat, FsError> {
                let len = self.data.lock().len() as u64;
                Ok(Stat {
                    dev: 9002,
                    ino: 9002,
                    mode: FileMode::regular(0o644),
                    nlink: 1,
                    uid: 0,
                    gid: 0,
                    rdev: 0,
                    size: len,
                    blksize: 4096,
                    blocks: len.div_ceil(512),
                    atime: TimeSpec::new(0, 0),
                    mtime: TimeSpec::new(0, 0),
                    ctime: TimeSpec::new(0, 0),
                })
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Ok(prepared.finalize(self, flags, true))
            }
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
                self.observed_buf_len.store(buf.len(), Ordering::SeqCst);
                // Simulate concurrent growth to 64 bytes right before backing copy.
                let mut data = self.data.lock();
                if data.len() < 64 {
                    // lint-fallible: BOUNDED(test-only fixture)
                    data.resize(64, 0x55);
                }
                let start = (offset as usize).min(data.len());
                let n = (data.len() - start).min(buf.len());
                buf[..n].copy_from_slice(&data[start..start + n]);
                Ok(n)
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }
        }
        struct GrowingDiskFs(Arc<dyn Inode>);
        impl FileSystem for GrowingDiskFs {
            fn fs_id(&self) -> u64 {
                9002
            }
            fn fs_type(&self) -> &'static str {
                "ext2"
            }
            fn root_inode(&self) -> Arc<dyn Inode> {
                self.0.clone()
            }
            fn lookup(&self, _p: &Arc<dyn Inode>, _n: &str) -> Result<Arc<dyn Inode>, FsError> {
                Err(FsError::NotFound)
            }
        }

        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // lint-fallible: BOUNDED(test-only fixture)
        let inode = Arc::new(GrowingDiskInode {
            // lint-fallible: BOUNDED(test-only fixture)
            data: spin::Mutex::new(alloc::vec![0x11u8; 10]),
            observed_buf_len: AtomicUsize::new(0),
        });
        // lint-fallible: BOUNDED(test-only fixture)
        let fs: Arc<dyn FileSystem> = Arc::new(GrowingDiskFs(inode.clone()));
        let prep = PreparedFileHandle::try_new()
            .expect("prep")
            .bind_filesystem(fs);
        let fd = inode
            .clone()
            .open(OpenFlags::new(OpenFlags::O_RDONLY), prep)
            .expect("open");
        let fh = fd.as_any().downcast_ref::<FileHandle>().expect("fh");
        let direct = fh.direct_rw_arm().expect("direct");

        let root = kernel_core::cgroup::root_cgroup();
        let before = root.get_stats();

        let mut buf = [0u8; 64];
        let mut failing_copyout = |_chunk: &[u8]| Err(SyscallError::EFAULT);
        let res = direct.read_with_commit(&mut buf, &mut failing_copyout);
        assert_eq!(res, Err(SyscallError::EFAULT));
        // Even though the inode grew to 64B, the submitted slice was strictly bounded
        // by the 10-byte reservation so actual read never exceeded reserved bytes.
        assert_eq!(inode.observed_buf_len.load(Ordering::SeqCst), 10);
        // Backing read succeeded before copyout failed, so io.stat still records those 10 bytes.
        let after = root.get_stats();
        assert_eq!(after.io_read_bytes - before.io_read_bytes, 10);
        assert_eq!(after.io_read_ios - before.io_read_ios, 1);
    }

    #[test]
    // lint-fallible-fn: BOUNDED(test-only fixture)
    fn vfs_io_max_readahead_unsupported_noop_and_bounded_growth() {
        use core::sync::atomic::AtomicU32;

        struct ReadaheadMockInode {
            supports_ra: bool,
            size: spin::Mutex<u64>,
            observed_nr_pages: AtomicU32,
        }
        impl Inode for ReadaheadMockInode {
            fn ino(&self) -> u64 {
                9003
            }
            fn fs_id(&self) -> u64 {
                9003
            }
            fn is_disk_backed(&self) -> bool {
                true
            }
            fn supports_readahead(&self) -> bool {
                self.supports_ra
            }
            fn readahead_pages(
                &self,
                _start_page: u64,
                nr_pages: u32,
                _async_marker_offset: Option<u32>,
                _owner_cgroup_id: u64,
            ) -> usize {
                self.observed_nr_pages.store(nr_pages, Ordering::SeqCst);
                // Simulate file growing concurrently to 64 KiB during readahead:
                // caller must have bounded `nr_pages` to the 1-page reservation!
                *self.size.lock() = 64 * 1024;
                nr_pages as usize
            }
            fn stat(&self) -> Result<Stat, FsError> {
                let sz = *self.size.lock();
                Ok(Stat {
                    dev: 9003,
                    ino: 9003,
                    mode: FileMode::regular(0o644),
                    nlink: 1,
                    uid: 0,
                    gid: 0,
                    rdev: 0,
                    size: sz,
                    blksize: 4096,
                    blocks: sz.div_ceil(512),
                    atime: TimeSpec::new(0, 0),
                    mtime: TimeSpec::new(0, 0),
                    ctime: TimeSpec::new(0, 0),
                })
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Ok(prepared.finalize(self, flags, true))
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }
        }
        struct RaMockFs(Arc<dyn Inode>);
        impl FileSystem for RaMockFs {
            fn fs_id(&self) -> u64 {
                9003
            }
            fn fs_type(&self) -> &'static str {
                "ext2"
            }
            fn root_inode(&self) -> Arc<dyn Inode> {
                self.0.clone()
            }
            fn lookup(&self, _p: &Arc<dyn Inode>, _n: &str) -> Result<Arc<dyn Inode>, FsError> {
                Err(FsError::NotFound)
            }
        }

        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let root = kernel_core::cgroup::root_cgroup();

        // 1. Unsupported backend (`supports_readahead() == false`): explicit readahead
        //    and POSIX_FADV_WILLNEED must return Ok(()) without waiting or charging io.stat.
        // lint-fallible: BOUNDED(test-only fixture)
        let unsup_inode = Arc::new(ReadaheadMockInode {
            supports_ra: false,
            size: spin::Mutex::new(64 * 1024),
            observed_nr_pages: AtomicU32::new(0),
        });
        // lint-fallible: BOUNDED(test-only fixture)
        let unsup_fs: Arc<dyn FileSystem> = Arc::new(RaMockFs(unsup_inode.clone()));
        let unsup_fd = unsup_inode
            .clone()
            .open(
                OpenFlags::new(OpenFlags::O_RDONLY),
                PreparedFileHandle::try_new()
                    .expect("prep")
                    .bind_filesystem(unsup_fs),
            )
            .expect("open unsup");
        let unsup_fh = unsup_fd.as_any().downcast_ref::<FileHandle>().expect("fh");
        let before_unsup = root.get_stats();
        assert_eq!(unsup_fh.readahead(0, 64 * 1024), Ok(()));
        assert_eq!(
            unsup_fh.fadvise(0, 64 * 1024, mm::page_cache::RA_ADVICE_WILLNEED as i32),
            Ok(())
        );
        assert_eq!(unsup_inode.observed_nr_pages.load(Ordering::SeqCst), 0);
        let after_unsup = root.get_stats();
        assert_eq!(after_unsup.io_read_bytes, before_unsup.io_read_bytes);
        assert_eq!(after_unsup.io_read_ios, before_unsup.io_read_ios);

        // 2. Supported backend starting at 1 page (4 KiB): requesting 64 KiB must bound
        //    `readahead_pages` to `nr_pages = 1` even if file grows during the call.
        // lint-fallible: BOUNDED(test-only fixture)
        let sup_inode = Arc::new(ReadaheadMockInode {
            supports_ra: true,
            size: spin::Mutex::new(mm::PAGE_SIZE as u64),
            observed_nr_pages: AtomicU32::new(0),
        });
        // lint-fallible: BOUNDED(test-only fixture)
        let sup_fs: Arc<dyn FileSystem> = Arc::new(RaMockFs(sup_inode.clone()));
        let sup_fd = sup_inode
            .clone()
            .open(
                OpenFlags::new(OpenFlags::O_RDONLY),
                PreparedFileHandle::try_new()
                    .expect("prep")
                    .bind_filesystem(sup_fs),
            )
            .expect("open sup");
        let sup_fh = sup_fd.as_any().downcast_ref::<FileHandle>().expect("fh");
        let before_sup = root.get_stats();
        assert_eq!(sup_fh.readahead(0, 64 * 1024), Ok(()));
        assert_eq!(
            sup_inode.observed_nr_pages.load(Ordering::SeqCst),
            1,
            "explicit readahead must pass bounded page count matching initial reservation"
        );
        let after_sup = root.get_stats();
        assert_eq!(
            after_sup.io_read_bytes - before_sup.io_read_bytes,
            mm::PAGE_SIZE as u64
        );
        assert_eq!(after_sup.io_read_ios - before_sup.io_read_ios, 1);

        // Reset size to 1 page and verify POSIX_FADV_WILLNEED enforces the same bound.
        *sup_inode.size.lock() = mm::PAGE_SIZE as u64;
        sup_inode.observed_nr_pages.store(0, Ordering::SeqCst);
        assert_eq!(
            sup_fh.fadvise(0, 64 * 1024, mm::page_cache::RA_ADVICE_WILLNEED as i32),
            Ok(())
        );
        assert_eq!(sup_inode.observed_nr_pages.load(Ordering::SeqCst), 1);
    }

    #[test]
    // lint-fallible-fn: BOUNDED(test-only fixture)
    fn vfs_io_max_misaligned_implicit_o_direct_read_at_eof_returns_einval() {
        struct DirectEofInode;
        impl Inode for DirectEofInode {
            fn ino(&self) -> u64 {
                9004
            }
            fn fs_id(&self) -> u64 {
                9004
            }
            fn is_disk_backed(&self) -> bool {
                true
            }
            fn direct_io_align(&self) -> Option<usize> {
                Some(512)
            }
            fn stat(&self) -> Result<Stat, FsError> {
                Ok(Stat {
                    dev: 9004,
                    ino: 9004,
                    mode: FileMode::regular(0o644),
                    nlink: 1,
                    uid: 0,
                    gid: 0,
                    rdev: 0,
                    size: 10,
                    blksize: 4096,
                    blocks: 1,
                    atime: TimeSpec::new(0, 0),
                    mtime: TimeSpec::new(0, 0),
                    ctime: TimeSpec::new(0, 0),
                })
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Ok(prepared.finalize(self, flags, true))
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }
        }
        struct DirectEofFs(Arc<dyn Inode>);
        impl FileSystem for DirectEofFs {
            fn fs_id(&self) -> u64 {
                9004
            }
            fn fs_type(&self) -> &'static str {
                "ext2"
            }
            fn root_inode(&self) -> Arc<dyn Inode> {
                self.0.clone()
            }
            fn lookup(&self, _p: &Arc<dyn Inode>, _n: &str) -> Result<Arc<dyn Inode>, FsError> {
                Err(FsError::NotFound)
            }
        }

        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // lint-fallible: BOUNDED(test-only fixture)
        let inode = Arc::new(DirectEofInode);
        // lint-fallible: BOUNDED(test-only fixture)
        let fs: Arc<dyn FileSystem> = Arc::new(DirectEofFs(inode.clone()));
        let fd = inode
            .open(
                OpenFlags::new(OpenFlags::O_RDONLY | OpenFlags::O_DIRECT),
                PreparedFileHandle::try_new()
                    .expect("prep")
                    .bind_filesystem(fs),
            )
            .expect("open direct");
        let fh = fd.as_any().downcast_ref::<FileHandle>().expect("fh");
        // Move implicit OFD offset to 11 (past 10-byte EOF AND misaligned for 512B O_DIRECT).
        assert_eq!(fh.seek(11, crate::types::SeekWhence::Set), Ok(11));

        let mut buf = [0u8; 512];
        assert_eq!(fh.read(&mut buf), Err(FsError::Invalid));

        let direct = fh.direct_rw_arm().expect("direct");
        let mut noop_copyout = |_chunk: &[u8]| Ok(());
        assert_eq!(
            direct.read_with_commit(&mut buf, &mut noop_copyout),
            Err(SyscallError::EINVAL)
        );
        let mut uninit = [core::mem::MaybeUninit::<u8>::uninit(); 512];
        assert_eq!(
            direct.read_uninit_with_commit(&mut uninit, &mut noop_copyout),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(direct.pread(11, &mut buf), Err(SyscallError::EINVAL));
        // `io_uring_preflight` must also reject misaligned implicit/explicit O_DIRECT
        // reads and report 0 for aligned EOF reads BEFORE async throttle admission!
        assert_eq!(
            fh.io_uring_preflight(kernel_core::cgroup::IoDirection::Read, u64::MAX, 512),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            fh.io_uring_preflight(kernel_core::cgroup::IoDirection::Read, 11, 512),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(fh.seek(512, crate::types::SeekWhence::Set), Ok(512));
        assert_eq!(
            fh.io_uring_preflight(kernel_core::cgroup::IoDirection::Read, u64::MAX, 512),
            Ok(0)
        );
    }

    #[test]
    // lint-fallible-fn: BOUNDED(test-only fixture)
    fn vfs_io_max_readahead_uses_admitted_origin_cgroup_for_page_cache() {
        use core::sync::atomic::AtomicU64;

        struct OwnerTrackingRaInode {
            observed_owner_cgid: AtomicU64,
        }
        impl Inode for OwnerTrackingRaInode {
            fn ino(&self) -> u64 {
                9005
            }
            fn fs_id(&self) -> u64 {
                9005
            }
            fn is_disk_backed(&self) -> bool {
                true
            }
            fn supports_readahead(&self) -> bool {
                true
            }
            fn readahead_pages(
                &self,
                _start_page: u64,
                nr_pages: u32,
                _async_marker_offset: Option<u32>,
                owner_cgroup_id: u64,
            ) -> usize {
                self.observed_owner_cgid
                    .store(owner_cgroup_id, Ordering::SeqCst);
                nr_pages as usize
            }
            fn stat(&self) -> Result<Stat, FsError> {
                Ok(Stat {
                    dev: 9005,
                    ino: 9005,
                    mode: FileMode::regular(0o644),
                    nlink: 1,
                    uid: 0,
                    gid: 0,
                    rdev: 0,
                    size: mm::PAGE_SIZE as u64,
                    blksize: 4096,
                    blocks: 8,
                    atime: TimeSpec::new(0, 0),
                    mtime: TimeSpec::new(0, 0),
                    ctime: TimeSpec::new(0, 0),
                })
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Ok(prepared.finalize(self, flags, true))
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }
        }
        struct OwnerTrackingFs(Arc<dyn Inode>);
        impl FileSystem for OwnerTrackingFs {
            fn fs_id(&self) -> u64 {
                9005
            }
            fn fs_type(&self) -> &'static str {
                "ext2"
            }
            fn root_inode(&self) -> Arc<dyn Inode> {
                self.0.clone()
            }
            fn lookup(&self, _p: &Arc<dyn Inode>, _n: &str) -> Result<Arc<dyn Inode>, FsError> {
                Err(FsError::NotFound)
            }
        }

        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Create a child cgroup WITHOUT IO controller enabled (only memory):
        // IoChargeLease::origin_cgroup_id() must STILL preserve its ID for page-cache charging!
        let mem_only_cg =
            kernel_core::cgroup::create_cgroup(0, kernel_core::cgroup::CgroupControllers::MEMORY)
                .expect("mem-only cgroup");
        let _override = kernel_core::process::IoCgroupOverrideGuard::try_enter(mem_only_cg.id())
            .expect("override");

        // lint-fallible: BOUNDED(test-only fixture)
        let inode = Arc::new(OwnerTrackingRaInode {
            observed_owner_cgid: AtomicU64::new(u64::MAX),
        });
        // lint-fallible: BOUNDED(test-only fixture)
        let fs: Arc<dyn FileSystem> = Arc::new(OwnerTrackingFs(inode.clone()));
        let fd = inode
            .clone()
            .open(
                OpenFlags::new(OpenFlags::O_RDONLY),
                PreparedFileHandle::try_new()
                    .expect("prep")
                    .bind_filesystem(fs),
            )
            .expect("open");
        let fh = fd.as_any().downcast_ref::<FileHandle>().expect("fh");
        assert_eq!(fh.readahead(0, mm::PAGE_SIZE), Ok(()));
        assert_eq!(
            inode.observed_owner_cgid.load(Ordering::SeqCst),
            mem_only_cg.id(),
            "readahead must pass the admitted lease origin_cgroup_id to page-cache population"
        );
        drop(_override);
        let _ = kernel_core::cgroup::delete_cgroup(mem_only_cg.id());
    }

    #[test]
    // lint-fallible-fn: BOUNDED(test-only fixture)
    fn vfs_io_max_direct_append_and_iovec_preflight_semantics() {
        use core::sync::atomic::AtomicU64;

        struct DirectAppendInode {
            size: AtomicU64,
        }
        impl Inode for DirectAppendInode {
            fn ino(&self) -> u64 {
                9006
            }
            fn fs_id(&self) -> u64 {
                9006
            }
            fn is_disk_backed(&self) -> bool {
                true
            }
            fn direct_io_align(&self) -> Option<usize> {
                Some(512)
            }
            fn stat(&self) -> Result<Stat, FsError> {
                Ok(Stat {
                    dev: 9006,
                    ino: 9006,
                    mode: FileMode::regular(0o644),
                    nlink: 1,
                    uid: 0,
                    gid: 0,
                    rdev: 0,
                    size: self.size.load(Ordering::Acquire),
                    blksize: 512,
                    blocks: 2,
                    atime: TimeSpec::new(0, 0),
                    mtime: TimeSpec::new(0, 0),
                    ctime: TimeSpec::new(0, 0),
                })
            }
            fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
                Ok(0)
            }
            fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
                Ok(data.len())
            }
            fn truncate(&self, _len: u64) -> Result<(), FsError> {
                Ok(())
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Ok(prepared.finalize(self, flags, true))
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }
        }
        struct DirectAppendFs(Arc<DirectAppendInode>);
        impl FileSystem for DirectAppendFs {
            fn fs_id(&self) -> u64 {
                9006
            }
            fn fs_type(&self) -> &'static str {
                "ext2"
            }
            fn root_inode(&self) -> Arc<dyn Inode> {
                self.0.clone()
            }
            fn lookup(&self, _p: &Arc<dyn Inode>, _n: &str) -> Result<Arc<dyn Inode>, FsError> {
                Err(FsError::NotFound)
            }
        }

        let _serial = HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // lint-fallible: BOUNDED(test-only fixture)
        let inode = Arc::new(DirectAppendInode {
            size: AtomicU64::new(512),
        });
        // lint-fallible: BOUNDED(test-only fixture)
        let fs: Arc<dyn FileSystem> = Arc::new(DirectAppendFs(inode.clone()));
        let fd_append = inode
            .clone()
            .open(
                OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_DIRECT | OpenFlags::O_APPEND),
                PreparedFileHandle::try_new()
                    .expect("prep")
                    .bind_filesystem(fs.clone()),
            )
            .expect("open append");
        let fh_append = fd_append.as_any().downcast_ref::<FileHandle>().expect("fh");
        // Move implicit OFD offset to a misaligned position (11).
        assert_eq!(fh_append.seek(11, crate::types::SeekWhence::Set), Ok(11));

        // 1. Aligned EOF (512): O_DIRECT | O_APPEND ignores misaligned explicit AND implicit offsets!
        assert_eq!(
            fh_append.io_uring_preflight(kernel_core::cgroup::IoDirection::Write, 11, 512),
            Ok(512)
        );
        assert_eq!(
            fh_append.io_uring_preflight(kernel_core::cgroup::IoDirection::Write, u64::MAX, 512),
            Ok(512)
        );
        // Misaligned length still rejected with EINVAL.
        assert_eq!(
            fh_append.io_uring_preflight(kernel_core::cgroup::IoDirection::Write, 0, 256),
            Err(SyscallError::EINVAL)
        );

        // 2. Misaligned EOF (513): O_DIRECT | O_APPEND rejects BOTH aligned explicit & implicit offsets!
        inode.size.store(513, Ordering::Release);
        assert_eq!(
            fh_append.io_uring_preflight(kernel_core::cgroup::IoDirection::Write, 0, 512),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            fh_append.io_uring_preflight(kernel_core::cgroup::IoDirection::Write, u64::MAX, 512),
            Err(SyscallError::EINVAL)
        );

        // 3. Per-iovec validation for non-append O_DIRECT READV / WRITEV:
        inode.size.store(1024, Ordering::Release);
        let fd_direct = inode
            .clone()
            .open(
                OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_DIRECT),
                PreparedFileHandle::try_new()
                    .expect("prep")
                    .bind_filesystem(fs),
            )
            .expect("open direct");
        let fh_direct = fd_direct.as_any().downcast_ref::<FileHandle>().expect("fh");
        // Two 256B elements sum to 512B, but elem 0 is misaligned -> MUST reject with EINVAL!
        assert_eq!(
            fh_direct.io_uring_preflight_iov(
                kernel_core::cgroup::IoDirection::Read,
                0,
                &[(0, 256), (0, 256)],
                usize::MAX,
            ),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            fh_direct.io_uring_preflight_iov(
                kernel_core::cgroup::IoDirection::Write,
                0,
                &[(0, 256), (0, 256)],
                usize::MAX,
            ),
            Err(SyscallError::EINVAL)
        );
        // Valid 512B prefix followed by misaligned 256B suffix -> admits valid 512B prefix only!
        assert_eq!(
            fh_direct.io_uring_preflight_iov(
                kernel_core::cgroup::IoDirection::Read,
                0,
                &[(0, 512), (0, 256)],
                usize::MAX,
            ),
            Ok(512)
        );
        assert_eq!(
            fh_direct.io_uring_preflight_iov(
                kernel_core::cgroup::IoDirection::Write,
                0,
                &[(0, 512), (0, 256)],
                usize::MAX,
            ),
            Ok(512)
        );

        // 4. Synchronous direct read/write/append paths MUST reject misaligned implicit
        //    offset or misaligned append EOF BEFORE entering cgroup io.max admission!
        let cg_1bps =
            kernel_core::cgroup::create_cgroup(0, kernel_core::cgroup::CgroupControllers::IO)
                .expect("cg 1bps");
        cg_1bps
            .set_limit(kernel_core::cgroup::CgroupLimits {
                io_max_bytes_per_sec: Some(1), // 1 B/s, burst 4B -> 512B would sleep ~508s!
                ..Default::default()
            })
            .expect("set 1bps");
        let _ov = kernel_core::process::IoCgroupOverrideGuard::try_enter(cg_1bps.id()).expect("ov");
        let thr_before = cg_1bps.get_stats().io_throttle_events;

        // Misaligned implicit offset (11) on non-append direct handle:
        assert_eq!(fh_direct.seek(11, crate::types::SeekWhence::Set), Ok(11));
        let mut rw_buf = [0u8; 512];
        assert_eq!(fh_direct.read(&mut rw_buf), Err(FsError::Invalid));
        assert_eq!(fh_direct.write(&rw_buf), Err(FsError::Invalid));
        let direct_arm = fh_direct.direct_rw_arm().expect("direct_arm");
        let mut noop_out = |_c: &[u8]| Ok(());
        assert_eq!(
            direct_arm.read_with_commit(&mut rw_buf, &mut noop_out),
            Err(SyscallError::EINVAL)
        );
        let mut uninit = [core::mem::MaybeUninit::<u8>::uninit(); 512];
        assert_eq!(
            direct_arm.read_uninit_with_commit(&mut uninit, &mut noop_out),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(direct_arm.write(&rw_buf), Err(SyscallError::EINVAL));

        // Misaligned EOF (513) on O_DIRECT | O_APPEND handle:
        inode.size.store(513, Ordering::Release);
        assert_eq!(fh_append.write(&rw_buf), Err(FsError::Invalid));
        assert_eq!(fh_append.pwrite(0, &rw_buf), Err(FsError::Invalid));
        let append_arm = fh_append.direct_rw_arm().expect("append_arm");
        assert_eq!(append_arm.write(&rw_buf), Err(SyscallError::EINVAL));
        assert_eq!(append_arm.pwrite(0, &rw_buf), Err(SyscallError::EINVAL));

        assert_eq!(
            cg_1bps.get_stats().io_throttle_events,
            thr_before,
            "invalid synchronous direct I/O must reject before entering io.max admission"
        );
        drop(_ov);
        let _ = kernel_core::cgroup::delete_cgroup(cg_1bps.id());
    }

    #[test]
    fn vfs_io_max_round1_audit_block_eof_mmap_preadmitted_ofd_defer_and_overlay_copyup() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1. Raw block device EOF / partial capacity preflight bounds reservation by stat().size
        //    so a read at or beyond capacity reserves 0 bytes (never waits 4,092s under rbps=1!).
        struct MockRawBlockInode {
            size: u64,
        }
        impl Inode for MockRawBlockInode {
            fn ino(&self) -> u64 {
                9101
            }
            fn fs_id(&self) -> u64 {
                91
            }
            fn stat(&self) -> Result<Stat, FsError> {
                let mut st = Stat::default();
                st.ino = 9101;
                st.mode = FileMode::new(FileType::BlockDevice, 0o600);
                st.size = self.size;
                st.rdev = (8 << 8) | 16;
                Ok(st)
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Ok(prepared.finalize(self, flags, true))
            }
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
                let rem = self.size.saturating_sub(offset).min(buf.len() as u64) as usize;
                buf[..rem].fill(0xAA);
                Ok(rem)
            }
            fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
                Ok(data.len())
            }
            fn is_io_throttled(&self, _op: kernel_core::cgroup::IoDirection) -> bool {
                true
            }
            fn io_device_key(
                &self,
                _op: kernel_core::cgroup::IoDirection,
            ) -> kernel_core::cgroup::IoDeviceKey {
                kernel_core::cgroup::IoDeviceKey::new(8, 16)
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }
        // lint-fallible: BOUNDED(test-only fixture)
        let blk_inode: Arc<dyn Inode> = Arc::new(MockRawBlockInode { size: 4096 });
        assert_eq!(
            estimate_read_charge_bytes(&blk_inode, 4096, 4096, None, true),
            0,
            "raw block device read at exact capacity must reserve 0 bytes"
        );
        assert_eq!(
            estimate_read_charge_bytes(&blk_inode, 3072, 4096, None, true),
            1024,
            "raw block device read crossing capacity must bound reservation to remaining 1024B"
        );

        // 2. `VfsMmapBacking::read_at` MUST enforce `io.max` and record `io.stat` even
        //    when an unrelated outer `PreAdmittedIoScopeGuard` is active!
        struct MockDiskRegInode {
            data: [u8; 4096],
        }
        impl Inode for MockDiskRegInode {
            fn ino(&self) -> u64 {
                9102
            }
            fn fs_id(&self) -> u64 {
                92
            }
            fn stat(&self) -> Result<Stat, FsError> {
                let mut st = Stat::default();
                st.ino = 9102;
                st.mode = FileMode::regular(0o644);
                st.size = self.data.len() as u64;
                Ok(st)
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Ok(prepared.finalize(self, flags, true))
            }
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
                let start = (offset as usize).min(self.data.len());
                let n = (self.data.len() - start).min(buf.len());
                buf[..n].copy_from_slice(&self.data[start..start + n]);
                Ok(n)
            }
            fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
                Ok(data.len())
            }
            fn is_io_throttled(&self, _op: kernel_core::cgroup::IoDirection) -> bool {
                true
            }
            fn io_device_key(
                &self,
                _op: kernel_core::cgroup::IoDirection,
            ) -> kernel_core::cgroup::IoDeviceKey {
                kernel_core::cgroup::IoDeviceKey::new(8, 32)
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }
        let cg = kernel_core::cgroup::create_cgroup(0, kernel_core::cgroup::CgroupControllers::IO)
            .expect("create vfs audit cg");
        cg.set_limit(kernel_core::cgroup::CgroupLimits {
            io_max_bytes_per_sec: Some(1_000_000),
            ..Default::default()
        })
        .expect("set vfs limit");
        let _ov = kernel_core::process::IoCgroupOverrideGuard::try_enter(cg.id()).expect("ov");
        struct MockDiskFs(Arc<dyn Inode>);
        impl FileSystem for MockDiskFs {
            fn fs_id(&self) -> u64 {
                92
            }
            fn fs_type(&self) -> &'static str {
                "ext2"
            }
            fn root_inode(&self) -> Arc<dyn Inode> {
                Arc::clone(&self.0)
            }
            fn lookup(&self, _p: &Arc<dyn Inode>, _n: &str) -> Result<Arc<dyn Inode>, FsError> {
                Err(FsError::NotFound)
            }
        }
        // lint-fallible: BOUNDED(test-only fixture)
        let reg_inode: Arc<dyn Inode> = Arc::new(MockDiskRegInode {
            data: [0x5Au8; 4096],
        });
        // lint-fallible: BOUNDED(test-only fixture)
        let mock_fs: Arc<dyn FileSystem> = Arc::new(MockDiskFs(Arc::clone(&reg_inode)));
        let backing =
            VfsMmapBacking::new_for_test(Arc::clone(&reg_inode), Arc::clone(&mock_fs), false);
        let st0 = cg.get_stats();
        {
            let _pre = kernel_core::cgroup::PreAdmittedIoScopeGuard::try_enter()
                .expect("outer pre-admitted scope");
            let mut page = [0u8; 4096];
            let n = kernel_core::process::MmapFileBacking::read_at(&*backing, 0, &mut page)
                .expect("mmap backing read_at");
            assert_eq!(n, 4096);
            assert_eq!(page[0], 0x5A);
        }
        let st1 = cg.get_stats();
        assert_eq!(
            st1.io_read_bytes - st0.io_read_bytes,
            4096,
            "VfsMmapBacking::read_at must charge io.max/io.stat even inside outer PreAdmittedIoScopeGuard"
        );
        assert_eq!(st1.io_read_ios - st0.io_read_ios, 1);

        // 3. `read_with_commit` wraps copyout in `NonBlockingIoThrottleGuard` so a nested
        //    demand-fault throttling deferral drops OFD `_pos_guard` before sleeping and
        //    retries cleanly once resolved outside locks!
        // lint-fallible: BOUNDED(test-only fixture)
        let fd = Arc::new(MockDiskRegInode {
            data: [0x5Au8; 4096],
        })
        .open(
            OpenFlags::new(OpenFlags::O_RDONLY),
            PreparedFileHandle::try_new()
                .expect("prep")
                .bind_filesystem(Arc::clone(&mock_fs)),
        )
        .expect("open reg");
        let fh = fd.as_any().downcast_ref::<FileHandle>().expect("fh");
        let direct_arm = fh.direct_rw_arm().expect("direct_arm");
        let mut read_buf = [0u8; 64];
        let mut attempts = 0usize;
        let committed = direct_arm
            .read_with_commit(&mut read_buf, &mut |chunk: &[u8]| {
                attempts += 1;
                assert!(
                    kernel_core::cgroup::in_nonblocking_io_throttle_scope(),
                    "copyout under OFD _pos_guard must run with NonBlockingIoThrottleGuard active"
                );
                if attempts == 1 {
                    let now = kernel_core::time::monotonic_ns();
                    kernel_core::cgroup::note_nonblocking_io_throttle_deferred(now);
                    return Err(SyscallError::EAGAIN);
                }
                assert_eq!(chunk.len(), 64);
                Ok(())
            })
            .expect("read_with_commit retry after nested deferral");
        assert_eq!(committed, 64);
        assert_eq!(attempts, 2);

        // 4. Overlayfs `copy_up_data_standalone` charges BOTH lower read AND upper write
        //    against `io.max` / `io.stat`!
        // lint-fallible: BOUNDED(test-only fixture)
        let lower_inode: Arc<dyn Inode> = Arc::new(MockDiskRegInode {
            data: [0x77u8; 4096],
        });
        // lint-fallible: BOUNDED(test-only fixture)
        let upper_inode: Arc<dyn Inode> = Arc::new(MockDiskRegInode { data: [0u8; 4096] });
        let st_cu0 = cg.get_stats();
        crate::overlayfs::copy_file_data_sparse(
            lower_inode.as_ref(),
            upper_inode.as_ref(),
            4096,
            false,
        )
        .expect("overlay copy_file_data_sparse");
        let st_cu1 = cg.get_stats();
        assert_eq!(
            st_cu1.io_read_bytes - st_cu0.io_read_bytes,
            4096,
            "overlay copy-up must charge lower disk read bytes"
        );
        assert_eq!(
            st_cu1.io_write_bytes - st_cu0.io_write_bytes,
            4096,
            "overlay copy-up must charge upper disk write bytes"
        );

        drop(_ov);
        let _ = kernel_core::cgroup::delete_cgroup(cg.id());
    }

    #[test]
    fn vfs_io_max_round2_zero_cap_blkdev_nonblock_copyup_and_mmap_shared_page_charge() {
        let _serial = crate::HEAP_TEST_LOCK.lock();

        // 1. [B-m1] Zero-capacity `FileType::BlockDevice` (`st.size == 0`) estimates 0 bytes.
        struct ZeroCapBlkInode;
        impl Inode for ZeroCapBlkInode {
            fn ino(&self) -> u64 {
                9201
            }
            fn fs_id(&self) -> u64 {
                93
            }
            fn stat(&self) -> Result<Stat, FsError> {
                let mut st = Stat::default();
                st.ino = 9201;
                st.mode = FileMode::new(FileType::BlockDevice, 0o600);
                st.size = 0;
                Ok(st)
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Ok(prepared.finalize(self, flags, true))
            }
            fn is_io_throttled(&self, _op: kernel_core::cgroup::IoDirection) -> bool {
                true
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }
        // lint-fallible: BOUNDED(test-only fixture)
        let zero_blk: Arc<dyn Inode> = Arc::new(ZeroCapBlkInode);
        assert_eq!(
            estimate_read_charge_bytes(&zero_blk, 0, 4096, None, true),
            0,
            "zero-capacity block device must reserve 0 bytes"
        );

        // 2. [B1] `copy_file_data_sparse(..., allow_yield_and_signals = false)` under an
        //    exhausted `io.max` bucket MUST return `Err(FsError::Again)` immediately without sleeping.
        struct ThrottledCopyInode {
            ino: u64,
            dev: kernel_core::cgroup::IoDeviceKey,
        }
        impl Inode for ThrottledCopyInode {
            fn ino(&self) -> u64 {
                self.ino
            }
            fn fs_id(&self) -> u64 {
                94
            }
            fn stat(&self) -> Result<Stat, FsError> {
                let mut st = Stat::default();
                st.ino = self.ino;
                st.mode = FileMode::regular(0o644);
                st.size = 4096;
                Ok(st)
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Ok(prepared.finalize(self, flags, true))
            }
            fn read_at(&self, _offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
                buf.fill(0x33);
                Ok(buf.len())
            }
            fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
                Ok(data.len())
            }
            fn is_io_throttled(&self, _op: kernel_core::cgroup::IoDirection) -> bool {
                true
            }
            fn io_device_key(
                &self,
                _op: kernel_core::cgroup::IoDirection,
            ) -> kernel_core::cgroup::IoDeviceKey {
                self.dev
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }
        let cg = kernel_core::cgroup::create_cgroup(0, kernel_core::cgroup::CgroupControllers::IO)
            .expect("cg_ovl_r2");
        let dev_lower = kernel_core::cgroup::IoDeviceKey::new(8, 16);
        let dev_upper = kernel_core::cgroup::IoDeviceKey::new(8, 32);
        // Set 100 B/s (400B burst < 4096B file) on lower device so nonblocking copy-up MUST return Again:
        cg.set_io_max_device_limit(dev_lower, Some(Some(100)), None, None, None)
            .expect("set lower rbps=100");
        let _ov = kernel_core::process::IoCgroupOverrideGuard::try_enter(cg.id()).expect("ov");
        let lower = ThrottledCopyInode {
            ino: 9202,
            dev: dev_lower,
        };
        let upper = ThrottledCopyInode {
            ino: 9203,
            dev: dev_upper,
        };
        assert_eq!(
            crate::overlayfs::copy_file_data_sparse(&lower, &upper, 4096, false),
            Err(FsError::Again),
            "copy_file_data_sparse under topology lock must never sleep; must return Again"
        );

        // 3. [B-M1] `VfsMmapBacking::get_or_load_page` ignores outer `PreAdmittedIoScopeGuard`
        //    so demand-paging shared mmap pages still charges `io.max` (returns EAGAIN when
        //    nonblocking throttle scope is active and bucket is exhausted).
        struct MockFs94(Arc<dyn Inode>);
        impl FileSystem for MockFs94 {
            fn fs_id(&self) -> u64 {
                94
            }
            fn fs_type(&self) -> &'static str {
                "ext2"
            }
            fn root_inode(&self) -> Arc<dyn Inode> {
                Arc::clone(&self.0)
            }
            fn lookup(&self, _p: &Arc<dyn Inode>, _n: &str) -> Result<Arc<dyn Inode>, FsError> {
                Err(FsError::NotFound)
            }
        }
        // lint-fallible: BOUNDED(test-only fixture)
        let lower_arc: Arc<dyn Inode> = Arc::new(lower);
        // lint-fallible: BOUNDED(test-only fixture)
        let fs_arc: Arc<dyn FileSystem> = Arc::new(MockFs94(Arc::clone(&lower_arc)));
        let backing = VfsMmapBacking::new_for_test(Arc::clone(&lower_arc), fs_arc, false);
        {
            let _pre = kernel_core::cgroup::PreAdmittedIoScopeGuard::try_enter().expect("pre");
            let _nb = kernel_core::cgroup::NonBlockingIoThrottleGuard::try_enter().expect("nb");
            assert_eq!(
                kernel_core::process::MmapFileBacking::get_or_load_page(&*backing, 0).err(),
                Some(SyscallError::EAGAIN),
                "get_or_load_page must charge io.max even inside outer PreAdmittedIoScopeGuard"
            );
            assert!(
                kernel_core::cgroup::has_deferred_nonblocking_io_throttle(),
                "throttled get_or_load_page must record deferred nonblocking throttle"
            );
        }

        drop(_ov);
        let _ = kernel_core::cgroup::delete_cgroup(cg.id());
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn vfs_io_max_round3_partition_key_preflight_cap_and_device_scoped_pre_admit() {
        let _serial = crate::HEAP_TEST_LOCK.lock();

        // 1. [C3-M1] `block_device_io_key` resolves a `PartitionBlockDevice` to its
        //    parent whole disk's `(major, minor)` so whole-disk `io.max` covers partition I/O.
        struct WholeDiskMock;
        impl block::BlockDevice for WholeDiskMock {
            fn name(&self) -> &str {
                "r3disk"
            }
            fn sector_size(&self) -> u32 {
                512
            }
            fn capacity_sectors(&self) -> u64 {
                2048
            }
            fn dev_major(&self) -> u32 {
                8
            }
            fn dev_minor_override(&self) -> Option<u32> {
                Some(0)
            }
            fn submit_bio(&self, _bio: block::Bio) -> Result<(), block::BlockError> {
                Ok(())
            }
        }
        // lint-fallible: BOUNDED(test-only fixture)
        let whole: Arc<dyn block::BlockDevice> = Arc::new(WholeDiskMock);
        let part_desc = block::partition::PartitionDescriptor {
            number: 1,
            start_lba: 64,
            sector_count: 1024,
            scheme: block::partition::PartitionScheme::Mbr,
            mbr_type: 0x83,
            gpt_type_guid: [0u8; 16],
            gpt_unique_guid: [0u8; 16],
        };
        let part = block::partition::PartitionBlockDevice::try_new(Arc::clone(&whole), part_desc)
            .expect("wrap partition");
        assert_eq!(
            block_device_io_key(whole.as_ref()),
            kernel_core::cgroup::IoDeviceKey::new(8, 0)
        );
        assert_eq!(
            block_device_io_key(&part),
            kernel_core::cgroup::IoDeviceKey::new(8, 0),
            "partition device must resolve to parent whole-disk throttle key"
        );

        // 2. [A3-M6 / B3-M9] `FileHandle::io_uring_preflight_iov` caps shared-offset
        //    `READV`/`WRITEV` and `O_APPEND` `WRITEV` at `max_elem_len` (`MAX_RW_SIZE`)
        //    so huge multi-element vectors never reserve un-transferable bytes.
        struct LargeThrottledInode;
        impl Inode for LargeThrottledInode {
            fn ino(&self) -> u64 {
                9301
            }
            fn fs_id(&self) -> u64 {
                95
            }
            fn stat(&self) -> Result<Stat, FsError> {
                Ok(Stat {
                    dev: 9301,
                    ino: 9301,
                    mode: FileMode::regular(0o644),
                    nlink: 1,
                    uid: 0,
                    gid: 0,
                    rdev: 0,
                    size: 16 * 1024 * 1024,
                    blksize: 4096,
                    blocks: 32768,
                    atime: TimeSpec::now(),
                    mtime: TimeSpec::now(),
                    ctime: TimeSpec::now(),
                })
            }
            fn is_dir(&self) -> bool {
                false
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Ok(prepared.finalize(self, flags, true))
            }
            fn is_io_throttled(&self, _op: kernel_core::cgroup::IoDirection) -> bool {
                true
            }
            fn io_device_key(
                &self,
                _op: kernel_core::cgroup::IoDirection,
            ) -> kernel_core::cgroup::IoDeviceKey {
                kernel_core::cgroup::IoDeviceKey::new(8, 32)
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }
        struct MockFs95(Arc<dyn Inode>);
        impl FileSystem for MockFs95 {
            fn fs_id(&self) -> u64 {
                95
            }
            fn fs_type(&self) -> &'static str {
                "mock95"
            }
            fn root_inode(&self) -> Arc<dyn Inode> {
                Arc::clone(&self.0)
            }
            fn lookup(
                &self,
                _parent: &Arc<dyn Inode>,
                _name: &str,
            ) -> Result<Arc<dyn Inode>, FsError> {
                Err(FsError::NotFound)
            }
        }
        // lint-fallible: BOUNDED(test-only fixture)
        let inode_arc: Arc<dyn Inode> = Arc::new(LargeThrottledInode);
        // lint-fallible: BOUNDED(test-only fixture)
        let mock_fs: Arc<dyn FileSystem> = Arc::new(MockFs95(Arc::clone(&inode_arc)));
        let fd_shared = PreparedFileHandle::try_new()
            .expect("prep shared")
            .bind_filesystem(Arc::clone(&mock_fs))
            .finalize(
                Arc::clone(&inode_arc),
                OpenFlags::new(OpenFlags::O_RDWR),
                true,
            );
        let fd_append = PreparedFileHandle::try_new()
            .expect("prep append")
            .bind_filesystem(Arc::clone(&mock_fs))
            .finalize(
                Arc::clone(&inode_arc),
                OpenFlags::new(OpenFlags::O_WRONLY | OpenFlags::O_APPEND),
                true,
            );
        let fh_shared = fd_shared
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle shared");
        let fh_append = fd_append
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle append");
        const MAX_TX: usize = 1024 * 1024;
        let big_iovs = [(0x1000usize, 768 * 1024usize); 4]; // 3 MiB across 4 valid iovecs
        assert_eq!(
            kernel_core::process::FileOps::io_uring_preflight_iov(
                fh_shared,
                kernel_core::cgroup::IoDirection::Read,
                u64::MAX,
                &big_iovs,
                MAX_TX,
            ),
            Ok(MAX_TX),
            "shared-offset READV preflight must cap at MAX_RW_SIZE"
        );
        assert_eq!(
            kernel_core::process::FileOps::io_uring_preflight_iov(
                fh_shared,
                kernel_core::cgroup::IoDirection::Write,
                u64::MAX,
                &big_iovs,
                MAX_TX,
            ),
            Ok(MAX_TX),
            "shared-offset WRITEV preflight must cap at MAX_RW_SIZE"
        );
        assert_eq!(
            kernel_core::process::FileOps::io_uring_preflight_iov(
                fh_append,
                kernel_core::cgroup::IoDirection::Write,
                0,
                &big_iovs,
                MAX_TX,
            ),
            Ok(MAX_TX),
            "O_APPEND positioned WRITEV preflight must cap at MAX_RW_SIZE"
        );

        // 3. [B3-M4] Device-scoped `PreAdmittedIoScopeGuard`: outer scope for 8:16
        //    must NOT suppress inner `cgroup_io_begin` when overlay copy-up switches
        //    the backing device to 8:32, and must flag `was_mismatched()`.
        let cg = kernel_core::cgroup::create_cgroup(0, kernel_core::cgroup::CgroupControllers::IO)
            .expect("r3_dev_scope");
        let dev_old = kernel_core::cgroup::IoDeviceKey::new(8, 16);
        let dev_new = kernel_core::cgroup::IoDeviceKey::new(8, 32);
        let _ov = kernel_core::process::IoCgroupOverrideGuard::try_enter(cg.id()).expect("ov");
        let scope = kernel_core::cgroup::PreAdmittedIoScopeGuard::try_enter_for_device(dev_old)
            .expect("pre_dev");
        assert!(!scope.was_mismatched());
        let lease_new = cgroup_io_begin(
            &inode_arc,
            4096,
            kernel_core::cgroup::IoDirection::Read,
            true,
        )
        .expect("begin on retargeted dev 8:32");
        assert!(
            lease_new.is_some(),
            "device mismatch (8:32 vs 8:16) must acquire a real inner lease on 8:32"
        );
        assert!(
            scope.was_mismatched(),
            "outer PreAdmittedIoScopeGuard must report mismatch so stale 8:16 lease refunds"
        );
        cgroup_io_finish(lease_new, 4096);
        drop(scope);
        let snap = cg.io_device_stats_snapshot();
        assert!(
            snap.iter()
                .flatten()
                .any(|e| e.dev == dev_new && e.rbytes == 4096),
            "retargeted inner lease must attribute 4096B to new device 8:32"
        );
        drop(_ov);
        let _ = kernel_core::cgroup::delete_cgroup(cg.id());
    }

    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    #[test]
    fn early_boot_multi_chunk_disk_file_read_without_current_pid() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        kernel_core::cgroup::init();

        struct BootInitDiskInode {
            payload: alloc::vec::Vec<u8>,
            dev: kernel_core::cgroup::IoDeviceKey,
        }

        impl Inode for BootInitDiskInode {
            fn ino(&self) -> u64 {
                9001
            }
            fn fs_id(&self) -> u64 {
                9001
            }
            fn is_file(&self) -> bool {
                true
            }
            fn is_disk_backed(&self) -> bool {
                true
            }
            fn io_device_key(
                &self,
                _op: kernel_core::cgroup::IoDirection,
            ) -> kernel_core::cgroup::IoDeviceKey {
                self.dev
            }
            fn stat(&self) -> Result<Stat, FsError> {
                Ok(Stat {
                    dev: 9001,
                    ino: 9001,
                    mode: FileMode::regular(0o755),
                    nlink: 1,
                    uid: 0,
                    gid: 0,
                    rdev: 0,
                    size: self.payload.len() as u64,
                    blksize: 4096,
                    blocks: (self.payload.len() as u64).div_ceil(512),
                    atime: crate::types::TimeSpec::new(0, 0),
                    mtime: crate::types::TimeSpec::new(0, 0),
                    ctime: crate::types::TimeSpec::new(0, 0),
                })
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                let inode: Arc<dyn Inode> = self;
                Ok(prepared.finalize(inode, flags, true))
            }
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
                let off = usize::try_from(offset).unwrap_or(self.payload.len());
                if off >= self.payload.len() {
                    return Ok(0);
                }
                let take = buf.len().min(self.payload.len() - off);
                buf[..take].copy_from_slice(&self.payload[off..off + take]);
                Ok(take)
            }
            fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
                Err(FsError::ReadOnly)
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }

        struct RestorePid(Option<kernel_core::process::ProcessId>);
        impl Drop for RestorePid {
            fn drop(&mut self) {
                kernel_core::process::set_current_pid(self.0);
            }
        }
        let _restore_pid = RestorePid(kernel_core::process::current_pid());
        kernel_core::process::set_current_pid(None);

        let total_len = 256 * 1024 + 137;
        // lint-fallible: BOUNDED(test-only fixture)
        let mut expected = alloc::vec![0u8; total_len];
        for (i, b) in expected.iter_mut().enumerate() {
            *b = (i.wrapping_mul(31) ^ 0x5A) as u8;
        }
        struct BootInitMockFs(Arc<dyn Inode>);
        impl FileSystem for BootInitMockFs {
            fn fs_id(&self) -> u64 {
                9001
            }
            fn fs_type(&self) -> &'static str {
                "boot_init_ext2"
            }
            fn root_inode(&self) -> Arc<dyn Inode> {
                Arc::clone(&self.0)
            }
            fn lookup(
                &self,
                _parent: &Arc<dyn Inode>,
                _name: &str,
            ) -> Result<Arc<dyn Inode>, FsError> {
                Err(FsError::NotFound)
            }
        }
        // lint-fallible: BOUNDED(test-only fixture)
        let inode: Arc<dyn Inode> = Arc::new(BootInitDiskInode {
            payload: expected.clone(),
            dev: kernel_core::cgroup::IoDeviceKey::new(253, 97),
        });
        // lint-fallible: BOUNDED(test-only fixture)
        let mock_fs: Arc<dyn FileSystem> = Arc::new(BootInitMockFs(Arc::clone(&inode)));
        let fd = Arc::clone(&inode)
            .open(
                OpenFlags::new(OpenFlags::O_RDONLY),
                PreparedFileHandle::try_new()
                    .expect("prepared handle")
                    .bind_filesystem(Arc::clone(&mock_fs)),
            )
            .expect("open disk init inode");
        let file = fd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle");

        let root = kernel_core::cgroup::root_cgroup();
        let before_read = root.get_stats().io_read_bytes;
        // Mirror `prepare_usermode_from_vfs`: 64 KiB chunked read loop until EOF
        // under the exact early-boot `[9/9]` context (`IF == 0`, `process_deferred_work_ready() == false`,
        // `current_pid() == None`, BSP non-IRQ preemptible).
        // lint-fallible: BOUNDED(test-only fixture)
        let mut got = alloc::vec::Vec::new();
        // lint-fallible: BOUNDED(test-only fixture)
        let mut chunk = alloc::vec![0u8; 65536];
        kernel_core::process::with_forced_io_context_for_test(true, true, Some(false), || {
            assert!(
                kernel_core::process::current_context_is_basic_task_context(),
                "early-boot BSP IF=0 context must allow disk FileHandle::read"
            );
            assert!(
                !kernel_core::process::current_task_can_sleep_for_io(),
                "early-boot BSP IF=0 context must never permit blocking throttle sleep"
            );
            loop {
                match file.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        got.try_reserve(n).expect("reserve test buffer");
                        got.extend_from_slice(&chunk[..n]);
                    }
                    Err(e) => panic!("early-boot multi-chunk disk read must not fail: {:?}", e),
                }
            }
        });
        assert_eq!(got, expected);
        assert!(
            root.get_stats().io_read_bytes >= before_read + total_len as u64,
            "early-boot FileHandle::read must attribute read bytes to root io.stat"
        );

        // Contrast: the exact same disk `FileHandle::read` with `IF == 0` MUST
        // fail closed with `FsError::Again` once post-boot readiness is published
        // or on a non-BSP / IRQ / preempt-disabled context during early boot.
        let fd_post = inode
            .open(
                OpenFlags::new(OpenFlags::O_RDONLY),
                PreparedFileHandle::try_new()
                    .expect("prepared handle post")
                    .bind_filesystem(Arc::clone(&mock_fs)),
            )
            .expect("open disk init inode post");
        let file_post = fd_post
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle post");
        kernel_core::process::with_forced_io_context_for_test(true, true, Some(true), || {
            assert_eq!(
                file_post.read(&mut chunk),
                Err(FsError::Again),
                "post-boot FileHandle::read with IF=0 must fail closed with Again"
            );
        });
        kernel_core::process::with_forced_io_context_for_test(true, false, Some(false), || {
            assert_eq!(
                file_post.read(&mut chunk),
                Err(FsError::Again),
                "early-boot non-BSP/IRQ FileHandle::read with IF=0 must fail closed with Again"
            );
        });
    }
}
