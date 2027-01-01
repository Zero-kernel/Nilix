//! OverlayFS — Union / Copy-on-Write Layered Filesystem for Zero-OS VFS
//!
//! Combines one or more read-only lower directory layers (`lowerdir=d1:d2:...`)
//! with an optional writable upper directory (`upperdir=...`, paired with
//! `workdir=...` on the same filesystem) into a single merged directory tree:
//!
//! - Reads and lookups search `upperdir` first, then `lowerdir`s left-to-right.
//! - Mutations (`write`, `append`, `truncate`, `setattr`, writable regular `open`)
//!   perform copy-up from the matching lower layer into `upperdir`, leaving all
//!   lower layers completely unmodified.
//! - Removing a lower-layer entry leaves a Linux-standard `0:0` character-device
//!   whiteout in `upperdir`.
//! - Creating or renaming a directory over a whiteout (or lower entry) marks the
//!   upper directory opaque via `trusted.overlay.opaque = "y"`, hiding lower children.
//! - Merged `readdir` deduplicates entries across layers in deterministic sorted
//!   order, filters whiteouts, and returns canonical inode numbers matching `stat`.

use alloc::sync::{Arc, Weak};
use core::any::Any;
use core::fmt::Write;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use kernel_core::FileDescriptor;
use mm::{
    arc_charge_bytes, try_reserve_heap, AdmittedMap, AdmittedString, AdmittedVec, HeapCharge,
    HeapClass,
};
use spin::{Mutex, RwLock};

use crate::topology::MutationContext;
use crate::traits::{DirectoryParent, FileSystem, Inode, PreparedFileHandle};
use crate::types::{DirEntry, FileMode, FileType, FsError, FsStat, OpenFlags, SetAttr, Stat};

/// Linux `OVERLAYFS_SUPER_MAGIC`.
pub const OVERLAYFS_SUPER_MAGIC: i64 = 0x794c_7630;

/// Maximum number of colon-separated `lowerdir` entries allowed per mount.
pub const MAX_LOWER_LAYERS: usize = 500;

/// Maximum stacked OverlayFS nesting depth (`FILESYSTEM_MAX_STACK_DEPTH = 2`).
pub const MAX_OVERLAY_STACK_DEPTH: u8 = 2;

/// Maximum length of a single directory entry name.
const MAX_NAME_LEN: usize = 255;

/// Upper bound on directory ancestry walks to guard against corrupt cycles.
const MAX_ANCESTRY_WALK: usize = 4096;

/// Extended attribute names for OverlayFS (`trusted.overlay.*` or `user.overlay.*`).
const OPAQUE_XATTR_TRUSTED: &str = "trusted.overlay.opaque";
const OPAQUE_XATTR_USER: &str = "user.overlay.opaque";
const REDIRECT_XATTR_TRUSTED: &str = "trusted.overlay.redirect";
const REDIRECT_XATTR_USER: &str = "user.overlay.redirect";
const METACOPY_XATTR_TRUSTED: &str = "trusted.overlay.metacopy";
const METACOPY_XATTR_USER: &str = "user.overlay.metacopy";

/// Maximum length of a `trusted.overlay.redirect` path value (matches Linux `PATH_MAX`).
const MAX_REDIRECT_PATH_LEN: usize = 4096;

/// Upper bound on redirect hops followed in a single lookup across stacked lower layers.
const MAX_REDIRECT_HOPS: usize = MAX_LOWER_LAYERS + 2;

/// Linux `redirect_dir=` mount option modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RedirectDirMode {
    /// Neither create nor follow redirects on rw mounts (`EXDEV` on merged dir rename).
    #[default]
    Off,
    /// Never create and never follow redirects (even on read-only mounts).
    NoFollow,
    /// Follow existing redirects during lookup, but do not create new redirects on rename.
    Follow,
    /// Both create redirects on merged/lower directory rename and follow redirects on lookup.
    On,
}

/// OverlayFS mount feature configuration (`redirect_dir`, `metacopy`, `userxattr`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OverlayConfig {
    pub redirect_dir: RedirectDirMode,
    pub metacopy: bool,
    pub userxattr: bool,
}

impl OverlayConfig {
    #[inline]
    pub fn redirect_create(&self) -> bool {
        self.redirect_dir == RedirectDirMode::On
    }

    #[inline]
    pub fn redirect_follow(&self, is_ro: bool) -> bool {
        match self.redirect_dir {
            RedirectDirMode::On | RedirectDirMode::Follow => true,
            RedirectDirMode::NoFollow => false,
            // Linux `ovl_fs_params_verify`: read-only lower-only mounts follow redirects by default.
            RedirectDirMode::Off => is_ro,
        }
    }

    #[inline]
    fn opaque_xattr(&self) -> &'static str {
        if self.userxattr {
            OPAQUE_XATTR_USER
        } else {
            OPAQUE_XATTR_TRUSTED
        }
    }

    #[inline]
    fn redirect_xattr(&self) -> &'static str {
        if self.userxattr {
            REDIRECT_XATTR_USER
        } else {
            REDIRECT_XATTR_TRUSTED
        }
    }

    #[inline]
    fn metacopy_xattr(&self) -> &'static str {
        if self.userxattr {
            METACOPY_XATTR_USER
        } else {
            METACOPY_XATTR_TRUSTED
        }
    }
}

/// Backing directory reference pinned by an OverlayFS mount.
#[derive(Clone)]
pub struct OverlayLayer {
    pub fs: Arc<dyn FileSystem>,
    pub root: Arc<dyn Inode>,
    /// Pinned backing mount (when constructed through `mount(2)`), keeping
    /// backing mounts busy (`EBUSY`) while the overlay remains mounted.
    pub(crate) mount: Option<Arc<crate::path::Mount>>,
}

impl OverlayLayer {
    /// Construct a layer without a VFS mount pin (used by standalone unit tests).
    pub fn standalone(fs: Arc<dyn FileSystem>, root: Arc<dyn Inode>) -> Self {
        Self {
            fs,
            root,
            mount: None,
        }
    }

    /// Construct a layer pinning its backing VFS mount.
    pub(crate) fn pinned(
        fs: Arc<dyn FileSystem>,
        root: Arc<dyn Inode>,
        mount: Arc<crate::path::Mount>,
    ) -> Self {
        Self {
            fs,
            root,
            mount: Some(mount),
        }
    }
}

/// Backing mount pins and writer guards held while an [`OverlayFs`] mount is
/// live, released deterministically in [`FileSystem::on_finalized`] so
/// transient `Arc<dyn FileSystem>` snapshots never keep backing mounts busy or
/// suppress final `shutdown_sync()` errors on backing bind aliases (B-R25-1).
struct OverlayBackingPins {
    _mounts: AdmittedVec<Arc<crate::path::Mount>>,
    _upper_writer_guard: Option<crate::path::MountWriterGuard>,
    _work_writer_guard: Option<crate::path::MountWriterGuard>,
}

/// Captured mounter credentials for unprivileged user-namespace OverlayFS mounts
/// (`vfs-otherfs-1`): copy-up evaluates lower-file read access under these
/// credentials and requires lower owners to map into `user_ns` instead of
/// blindly reassigning ownership.
struct MounterCreds {
    fsuid: u32,
    fsgid: u32,
    groups: AdmittedVec<u32>,
    user_ns: Option<Arc<kernel_core::UserNamespace>>,
    cap_dac_override: bool,
    cap_dac_read_search: bool,
}

/// Bit 63 marks deterministic Linux-`xino`-style overlay inode numbers:
/// `(1 << 63) | ((fs_slot as u64) << 56) | backing_ino`, avoiding unbounded
/// `ino_map` growth when listing/looking up lower layers (`vfs-otherfs-21`).
/// Up to `XINO_MAX_SLOTS` (127) distinct backing filesystems receive 7-bit
/// slots (`0..127`); additional distinct filesystems fall back to `ino_map`.
const XINO_FLAG: u64 = 1u64 << 63;
const XINO_MAX_BACKING_INO: u64 = (1u64 << 56) - 1;
const XINO_MAX_SLOTS: usize = 127;

/// OverlayFS mount instance implementing `FileSystem`.
pub struct OverlayFs {
    fs_id: u64,
    stack_depth: u8,
    userspace_blocking: bool,
    config: OverlayConfig,
    upper: Option<OverlayLayer>,
    work: Option<OverlayLayer>,
    lowers: AdmittedVec<OverlayLayer>,
    /// Deduplicated backing `fs_id` table assigning each distinct layer
    /// filesystem (up to `XINO_MAX_SLOTS`) a stable 7-bit `xino` slot (`0..127`).
    fs_id_slots: AdmittedVec<u64>,
    /// Deduplicated `(fs_id, ino)` keys for the active root backing layers
    /// (`upper` + non-shadowed `root_lowers`) so `is_root_backing()` avoids
    /// matching opaque-shadowed lower roots and performs zero virtual calls.
    root_backing_keys: AdmittedVec<(u64, u64)>,
    next_ino: AtomicU64,
    next_work_seq: AtomicU64,
    /// Monotonic generation bumped before and after any directory-entry mutation
    /// (`create`/`unlink`/`rename`/`symlink`/`link`) across the mount.
    dir_mutation_gen: AtomicU64,
    #[cfg(test)]
    merged_readdir_scans: core::sync::atomic::AtomicUsize,
    /// Persistent mapping from `(backing_fs_id, backing_ino)` to canonical overlay `ino`
    /// for copy-up aliases and `>56-bit` fallback backing inode numbers.
    ino_map: RwLock<AdmittedMap<(u64, u64), u64>>,
    /// Weak index of live non-directory `OverlayInode`s keyed by upper backing
    /// `ino()`, ensuring hardlink aliases to the same upper inode (including
    /// pre-existing or cold-remounted metacopy hardlinks) always share a single
    /// `OverlayInode` instance, `metacopy` flag, and copy-up lifecycle.
    live_upper_inodes: RwLock<AdmittedMap<u64, Weak<OverlayInode>>>,
    /// Shared per-upper-inode active unlocked metacopy-promotion state keyed by
    /// `(upper_fs_id, upper_ino)` (strictly a leaf lock). Ensures multiple
    /// hardlink `OverlayInode` aliases referencing the same pre-existing
    /// metacopy upper share exclusive promotion ownership and concurrent
    /// `setattr` tracking (`clear_setid` + latest explicit `atime`/`mtime`).
    metacopy_promos: Mutex<AdmittedMap<(u64, u64), MetacopyPromoState>>,
    root: Arc<OverlayInode>,
    self_weak: spin::Once<Weak<OverlayFs>>,
    /// Pinned backing mounts and writer guards, cleared on terminal
    /// [`FileSystem::on_finalized`] outside all VFS locks.
    backing_pins: spin::Mutex<Option<OverlayBackingPins>>,
    /// Set to `true` in [`FileSystem::on_finalized`] strictly before releasing
    /// `backing_pins` and before `FINALIZED(0)` is published, preventing any
    /// retained `Arc<OverlayFs>` snapshot from being remounted without its
    /// backing pins and writer guards (A-R26-2 / B-R26-3).
    finalized: AtomicBool,
    /// Whether this OverlayFS instance was mounted inside a non-root user
    /// namespace. When true, copy-up validates mounter read permission on lower
    /// inodes, verifies lower UID/GID mapping into the mount's user namespace,
    /// and strips setuid/setgid bits (`vfs-otherfs-1`).
    unpriv_userns: AtomicBool,
    mounter_uid: AtomicU32,
    mounter_gid: AtomicU32,
    mounter_creds: RwLock<Option<MounterCreds>>,
    _heap_charge: Option<HeapCharge>,
}

impl Drop for OverlayFs {
    fn drop(&mut self) {
        crate::xattr::purge_fs_xattrs(self.fs_id);
    }
}

/// Heap-admitted entry name key usable in `AdmittedMap` with `&str` lookup.
struct EntryName(AdmittedString);

impl EntryName {
    fn try_new(s: &str) -> Result<Self, FsError> {
        AdmittedString::try_from_str(HeapClass::Vfs, s)
            .map(Self)
            .map_err(|_| FsError::NoMem)
    }

    #[inline]
    fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

impl PartialEq for EntryName {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for EntryName {}

impl PartialOrd for EntryName {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for EntryName {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl core::borrow::Borrow<str> for EntryName {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

/// A `(lower_layer_index, filesystem, inode)` tuple referencing a single lower-layer backing inode.
type LowerBacking = (usize, Arc<dyn FileSystem>, Arc<dyn Inode>);

/// Shared transaction state for an active unlocked metacopy promotion on a
/// specific upper backing inode `(upper_fs_id, upper_ino)`.
#[derive(Clone, Copy)]
struct MetacopyPromoState {
    tx_id: u64,
    dirty_mask: u8,
    override_atime: Option<crate::TimeSpec>,
    override_mtime: Option<crate::TimeSpec>,
}

/// Mutable state of a single overlay inode.
struct OverlayInodeState {
    /// Strong parent link and entry name inside the overlay (`None` for root or detached).
    /// Keeping `parent` strong while `children` holds `Weak` guarantees every live
    /// child pins its full ancestor chain up to root (preserving copy-up and `getcwd`)
    /// without creating reference cycles.
    parent: Option<(Arc<OverlayInode>, EntryName)>,
    /// Upper-layer backing inode if present or copied up.
    upper: Option<Arc<dyn Inode>>,
    /// Topmost lower-layer metadata-only (`metacopy`) backing inode when `upper` is absent
    /// and a stacked lower layer overrides metadata for a regular file whose data lives in `lowers[0]`.
    lower_meta: Option<LowerBacking>,
    /// Lower-layer backing inodes visible at this path (topmost-first).
    /// Directories may span multiple lower layers; non-directories hold at most one data backing.
    lowers: AdmittedVec<LowerBacking>,
    /// True when the upper directory carries `trusted.overlay.opaque = "y"`.
    opaque: bool,
    /// True when `upper` is a metadata-only copy-up (`trusted.overlay.metacopy`)
    /// whose file data still lives in `lowers[0]` until lazy data copy-up.
    metacopy: bool,
    /// True once a directory inode has been unlinked or overwritten via `rename`.
    /// Prevents open `dirfd`s from resurrecting lower entries while keeping
    /// `lowers[0]` intact so `fstat(dirfd)` remains valid.
    removed: bool,
    /// Weak cache of live child overlay inodes for copy-up and parent-link coherence.
    children: AdmittedMap<EntryName, Weak<OverlayInode>>,
    /// Exact lower backing inode and count of active read-only `MAP_SHARED`
    /// attachments made before full data copy-up, ensuring `munmap` detaches from the
    /// same backing inode even if a concurrent writable open copied the file up.
    ro_mmap_lower: Option<Arc<dyn Inode>>,
    ro_mmap_lower_count: usize,
    /// Cached sorted directory snapshot `(dir_mutation_gen, entries)` populated
    /// lazily during sequential `readdir()` traversal and cleared on rewind,
    /// EOF, or any directory mutation. Turns full directory enumeration from
    /// O(N^2) lower-layer rescans into O(N).
    readdir_cache: Option<(u64, Arc<AdmittedVec<(EntryName, u64, FileType)>>)>,
}

/// RAII seqlock-style invalidation guard for OverlayFS directory mutations.
/// Bumps both the affected directory inode(s)' `dir_gen` (so unrelated
/// directories never lose their `readdir` snapshots) and `fs.dir_mutation_gen`.
struct DirMutationGuard<'a> {
    fs: &'a OverlayFs,
    dir_a: &'a OverlayInode,
    dir_b: Option<&'a OverlayInode>,
}

impl<'a> DirMutationGuard<'a> {
    #[inline]
    fn begin_dir(dir: &OverlayInode) {
        // Under `topology::write()`, mutations are serialized; only flip
        // `dir_gen` from even -> odd on the outermost guard (0 -> 1) so nested
        // guards on the same directory (e.g. `rename` + `ensure_upper_dir`)
        // never transiently make `dir_gen` even mid-mutation.
        // lint-fetch-add: allow (nested guard depth counter bounded by stack depth)
        if dir.dir_mut_depth.fetch_add(1, Ordering::AcqRel) == 0 {
            // lint-fetch-add: allow (64-bit monotonic per-directory generation counter)
            dir.dir_gen.fetch_add(1, Ordering::AcqRel);
        }
    }

    #[inline]
    fn end_dir(dir: &OverlayInode) {
        if dir.dir_mut_depth.fetch_sub(1, Ordering::AcqRel) == 1 {
            // lint-fetch-add: allow (64-bit monotonic per-directory generation counter)
            dir.dir_gen.fetch_add(1, Ordering::AcqRel);
        }
    }

    #[inline]
    fn enter_dir(fs: &'a OverlayFs, dir: &'a OverlayInode) -> Self {
        // lint-fetch-add: allow (64-bit monotonic seqlock generation counter)
        fs.dir_mutation_gen.fetch_add(1, Ordering::AcqRel);
        Self::begin_dir(dir);
        Self {
            fs,
            dir_a: dir,
            dir_b: None,
        }
    }

    #[inline]
    fn enter_two_dirs(fs: &'a OverlayFs, dir_a: &'a OverlayInode, dir_b: &'a OverlayInode) -> Self {
        // lint-fetch-add: allow (64-bit monotonic seqlock generation counter)
        fs.dir_mutation_gen.fetch_add(1, Ordering::AcqRel);
        Self::begin_dir(dir_a);
        let second = if core::ptr::eq(dir_a, dir_b) {
            None
        } else {
            Self::begin_dir(dir_b);
            Some(dir_b)
        };
        Self {
            fs,
            dir_a,
            dir_b: second,
        }
    }
}

impl Drop for DirMutationGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        Self::end_dir(self.dir_a);
        if let Some(dir_b) = self.dir_b {
            Self::end_dir(dir_b);
        }
        // lint-fetch-add: allow (64-bit monotonic seqlock generation counter)
        self.fs.dir_mutation_gen.fetch_add(1, Ordering::AcqRel);
    }
}

/// An inode inside an OverlayFS mount.
pub struct OverlayInode {
    fs: spin::Once<Weak<OverlayFs>>,
    self_weak: spin::Once<Weak<OverlayInode>>,
    fs_id: u64,
    ino: u64,
    file_type: FileType,
    /// Per-directory seqlock-style mutation generation (even = quiescent,
    /// odd = mutation in progress) so mutations in unrelated directories
    /// do not invalidate this directory's cached merged `readdir` snapshot.
    dir_gen: AtomicU64,
    /// Nesting depth of active `DirMutationGuard`s on this directory so nested
    /// guards never transiently clear the odd in-progress bit of `dir_gen`.
    dir_mut_depth: AtomicU32,
    /// Lock-free singleflight flag for standalone regular-file data copy-up.
    /// Coordinated without holding any spinlock across `cond_resched()` so
    /// concurrent copiers yield cleanly and never deadlock on the same CPU.
    copyup_active: AtomicBool,
    inner: RwLock<OverlayInodeState>,
    _heap_charge: Option<HeapCharge>,
}

impl OverlayInode {
    /// True if any backing layer of this overlay mount is a userspace-blocking
    /// filesystem (FUSE, virtiofs, etc.). Fails closed (`true`) if the parent
    /// `OverlayFs` has already been torn down.
    pub(crate) fn is_userspace_backed(&self) -> bool {
        let Some(fs) = self.fs.get().and_then(|w| w.upgrade()) else {
            return true;
        };
        fs.is_userspace_blocking()
    }
}

impl Drop for OverlayInode {
    fn drop(&mut self) {
        let dying_weak = self.self_weak.get().cloned();
        if self.file_type != FileType::Directory {
            if let Some(ref up) = self.inner.get_mut().upper {
                if let Some(fs) = self.fs.get().and_then(Weak::upgrade) {
                    fs.unbind_live_upper(up.ino(), dying_weak.as_ref());
                }
            }
        }
        let mut next_parent = self.inner.get_mut().parent.take();
        let mut dying_weak = dying_weak;
        while let Some((parent_arc, entry_name)) = next_parent {
            {
                let mut pguard = parent_arc.inner.write();
                let should_remove = pguard.children.get(entry_name.as_str()).is_some_and(|w| {
                    w.strong_count() == 0
                        || dying_weak.as_ref().is_some_and(|dw| Weak::ptr_eq(w, dw))
                });
                if should_remove {
                    pguard.children.remove(entry_name.as_str());
                }
            }
            // Iteratively unwind the parent chain if this drop released the last
            // strong reference to `parent_arc`, preventing stack overflow on deep trees.
            match Arc::try_unwrap(parent_arc) {
                Ok(mut owned_parent) => {
                    dying_weak = owned_parent.self_weak.get().cloned();
                    next_parent = owned_parent.inner.get_mut().parent.take();
                }
                Err(still_shared) => {
                    drop(still_shared);
                    break;
                }
            }
        }
    }
}

/// Allocate an `EntryName` under `HeapClass::Vfs`, returning `FsError::NoMem` on failure.
fn try_vfs_string(s: &str) -> Result<EntryName, FsError> {
    EntryName::try_new(s)
}

/// Format a unique temporary staging name in `workdir` under `HeapClass::Vfs`.
fn try_work_tmp_name(prefix: &str, seq: u64) -> Result<AdmittedString, FsError> {
    let mut name = AdmittedString::new(HeapClass::Vfs);
    name.try_reserve(prefix.len() + 24)
        .map_err(|_| FsError::NoMem)?;
    write!(&mut name, "{}{}", prefix, seq).map_err(|_| FsError::NoMem)?;
    Ok(name)
}

/// Fallibly clone a `lowers` slice into an admitted `AdmittedVec<LowerBacking>`.
fn try_clone_lowers(src: &[LowerBacking]) -> Result<AdmittedVec<LowerBacking>, FsError> {
    let mut dst = AdmittedVec::new(HeapClass::Vfs);
    dst.try_reserve_exact(src.len())
        .map_err(|_| FsError::NoMem)?;
    for (idx, fs, ino) in src {
        dst.try_push((*idx, Arc::clone(fs), Arc::clone(ino)))
            .map_err(|_| FsError::NoMem)?;
    }
    Ok(dst)
}

/// Returns `true` when `inode` is a Linux OverlayFS `0:0` character-device whiteout.
fn is_whiteout_inode(inode: &Arc<dyn Inode>) -> bool {
    inode
        .stat()
        .map(|st| st.mode.file_type == FileType::CharDevice && st.rdev == 0)
        .unwrap_or(false)
}

/// Returns `true` when `inode` carries the overlay opaque xattr (`"y"`).
fn is_opaque_dir_cfg(
    cfg: &OverlayConfig,
    fs: &Arc<dyn FileSystem>,
    inode: &Arc<dyn Inode>,
) -> bool {
    let mut buf = [0u8; 4];
    match crate::xattr::store_getxattr(fs.fs_id(), inode.ino(), cfg.opaque_xattr(), Some(&mut buf))
    {
        Ok(1) => buf[0] == b'y',
        _ => false,
    }
}

/// Mark an upper directory inode as opaque via the overlay opaque xattr (`"y"`).
fn mark_dir_opaque_cfg(
    cfg: &OverlayConfig,
    fs: &Arc<dyn FileSystem>,
    inode: &Arc<dyn Inode>,
) -> Result<(), FsError> {
    crate::xattr::store_setxattr(fs.fs_id(), inode.ino(), cfg.opaque_xattr(), b"y", 0)
        .map_err(|_| FsError::NoSpace)
}

/// Remove the opaque xattr from an upper directory inode (best-effort cleanup).
fn clear_dir_opaque_cfg(cfg: &OverlayConfig, fs: &Arc<dyn FileSystem>, inode: &Arc<dyn Inode>) {
    let _ = crate::xattr::store_removexattr(fs.fs_id(), inode.ino(), cfg.opaque_xattr());
}

/// Returns `true` when `inode` carries the overlay `metacopy` xattr.
fn is_metacopy_file_cfg(
    cfg: &OverlayConfig,
    fs: &Arc<dyn FileSystem>,
    inode: &Arc<dyn Inode>,
) -> bool {
    crate::xattr::store_getxattr(fs.fs_id(), inode.ino(), cfg.metacopy_xattr(), None).is_ok()
}

/// Mark an upper regular file as metadata-only copied-up (`trusted.overlay.metacopy = ""`).
fn mark_file_metacopy_cfg(
    cfg: &OverlayConfig,
    fs: &Arc<dyn FileSystem>,
    inode: &Arc<dyn Inode>,
) -> Result<(), FsError> {
    crate::xattr::store_setxattr(fs.fs_id(), inode.ino(), cfg.metacopy_xattr(), b"", 0)
        .map_err(|_| FsError::NoSpace)
}

/// Remove the `metacopy` xattr from an upper regular file after data copy-up or unlink.
fn clear_file_metacopy_cfg(cfg: &OverlayConfig, fs: &Arc<dyn FileSystem>, inode: &Arc<dyn Inode>) {
    let _ = crate::xattr::store_removexattr(fs.fs_id(), inode.ino(), cfg.metacopy_xattr());
}

/// Copy all non-overlay extended attributes from `src_inode` to `dst_inode`
/// on `fs` (skipping internal `metacopy` and `redirect` xattrs) so replacing a
/// single-link metacopy upper inode with a newly staged file never drops xattrs.
fn copy_non_overlay_xattrs_cfg(
    cfg: &OverlayConfig,
    fs: &Arc<dyn FileSystem>,
    src_inode: &Arc<dyn Inode>,
    dst_inode: &Arc<dyn Inode>,
) -> Result<(), FsError> {
    if !fs.supports_in_memory_xattr() {
        return Ok(());
    }
    let fs_id = fs.fs_id();
    let list_len = match crate::xattr::store_listxattr(fs_id, src_inode.ino(), true, None) {
        Ok(0) => return Ok(()),
        Ok(n) => n,
        Err(_) => return Err(FsError::Io),
    };
    let mut names_buf =
        AdmittedVec::<u8>::try_zeroed(HeapClass::Vfs, list_len).map_err(|_| FsError::NoMem)?;
    let got =
        crate::xattr::store_listxattr(fs_id, src_inode.ino(), true, Some(names_buf.as_mut_slice()))
            .map_err(|_| FsError::Io)?;
    let metacopy_name = cfg.metacopy_xattr();
    let redirect_name = cfg.redirect_xattr();
    for raw in names_buf.as_slice()[..got].split(|&b| b == 0) {
        if raw.is_empty() {
            continue;
        }
        let Ok(name) = core::str::from_utf8(raw) else {
            continue;
        };
        if name == metacopy_name || name == redirect_name {
            continue;
        }
        let val_len = match crate::xattr::store_getxattr(fs_id, src_inode.ino(), name, None) {
            Ok(n) => n,
            Err(_) => continue,
        };
        let mut val_buf =
            AdmittedVec::<u8>::try_zeroed(HeapClass::Vfs, val_len).map_err(|_| FsError::NoMem)?;
        let vgot = crate::xattr::store_getxattr(
            fs_id,
            src_inode.ino(),
            name,
            Some(val_buf.as_mut_slice()),
        )
        .map_err(|_| FsError::Io)?;
        crate::xattr::store_setxattr(fs_id, dst_inode.ino(), name, &val_buf.as_slice()[..vgot], 0)
            .map_err(|e| match e {
                kernel_core::syscall::SyscallError::ENOSPC => FsError::NoSpace,
                kernel_core::syscall::SyscallError::ENOMEM => FsError::NoMem,
                _ => FsError::Io,
            })?;
    }
    Ok(())
}

/// Strictly validate a Linux `trusted.overlay.redirect` value.
///
/// Returns `Ok(true)` for a valid absolute redirect (`"/a/b/c"`), `Ok(false)` for
/// a valid single-component relative redirect (`"oldname"`), or `Err(FsError::Io)`
/// if the xattr contains empty segments, `.`, `..`, NUL bytes, trailing slashes,
/// or exceeds path/component length bounds (fail-closed against path traversal).
fn validate_redirect_path(redir: &str) -> Result<bool, FsError> {
    if redir.is_empty() || redir.len() > MAX_REDIRECT_PATH_LEN || redir.as_bytes().contains(&0) {
        return Err(FsError::Io);
    }
    if let Some(rest) = redir.strip_prefix('/') {
        if rest.is_empty() || rest.ends_with('/') {
            return Err(FsError::Io);
        }
        for comp in rest.split('/') {
            if comp.is_empty() || comp.len() > MAX_NAME_LEN || comp == "." || comp == ".." {
                return Err(FsError::Io);
            }
        }
        Ok(true)
    } else {
        if redir.contains('/') || redir.len() > MAX_NAME_LEN || redir == "." || redir == ".." {
            return Err(FsError::Io);
        }
        Ok(false)
    }
}

/// Read and validate the overlay `redirect` xattr from `(fs, inode)`.
/// Returns `Ok(None)` when absent, `Ok(Some(path))` when valid, or `Err(FsError::Io)` when corrupt.
fn get_redirect_xattr_cfg(
    cfg: &OverlayConfig,
    fs: &Arc<dyn FileSystem>,
    inode: &Arc<dyn Inode>,
) -> Result<Option<AdmittedString>, FsError> {
    let len =
        match crate::xattr::store_getxattr(fs.fs_id(), inode.ino(), cfg.redirect_xattr(), None) {
            Ok(n) => n,
            Err(kernel_core::syscall::SyscallError::ENODATA) => return Ok(None),
            Err(_) => return Err(FsError::Io),
        };
    if len == 0 || len > MAX_REDIRECT_PATH_LEN {
        return Err(FsError::Io);
    }
    let mut buf = AdmittedVec::<u8>::try_zeroed(HeapClass::Vfs, len).map_err(|_| FsError::NoMem)?;
    let got = crate::xattr::store_getxattr(
        fs.fs_id(),
        inode.ino(),
        cfg.redirect_xattr(),
        Some(buf.as_mut_slice()),
    )
    .map_err(|_| FsError::Io)?;
    let s = core::str::from_utf8(&buf.as_slice()[..got]).map_err(|_| FsError::Io)?;
    let _ = validate_redirect_path(s)?;
    AdmittedString::try_from_str(HeapClass::Vfs, s)
        .map(Some)
        .map_err(|_| FsError::NoMem)
}

/// Store a validated overlay `redirect` xattr on `(fs, inode)`.
fn set_redirect_xattr_cfg(
    cfg: &OverlayConfig,
    fs: &Arc<dyn FileSystem>,
    inode: &Arc<dyn Inode>,
    redirect: &str,
) -> Result<(), FsError> {
    let _ = validate_redirect_path(redirect)?;
    crate::xattr::store_setxattr(
        fs.fs_id(),
        inode.ino(),
        cfg.redirect_xattr(),
        redirect.as_bytes(),
        0,
    )
    .map_err(|_| FsError::NoSpace)
}

/// Remove the overlay `redirect` xattr from `(fs, inode)` (best-effort cleanup).
fn clear_redirect_xattr_cfg(cfg: &OverlayConfig, fs: &Arc<dyn FileSystem>, inode: &Arc<dyn Inode>) {
    let _ = crate::xattr::store_removexattr(fs.fs_id(), inode.ino(), cfg.redirect_xattr());
}

/// Returns `true` when `ancestor` equals or is a parent directory of `descendant`
/// within the live overlay directory tree (without creating any upper directories).
fn is_overlay_ancestor(
    ancestor: &OverlayInode,
    descendant: &OverlayInode,
) -> Result<bool, FsError> {
    if ancestor.ino == descendant.ino {
        return Ok(true);
    }
    let mut cur = descendant.upgrade_self()?;
    for _ in 0..MAX_ANCESTRY_WALK {
        let next = cur.inner.read().parent.as_ref().map(|(p, _)| Arc::clone(p));
        let Some(p) = next else {
            return Ok(false);
        };
        if p.ino == ancestor.ino {
            return Ok(true);
        }
        cur = p;
    }
    Err(FsError::SymlinkLoop)
}

/// Check whether `dir` currently contains any non-`.`/`..` entries.
pub(crate) fn is_directory_empty(dir: &Arc<dyn Inode>) -> Result<bool, FsError> {
    let mut offset = 0usize;
    while let Some((next, entry)) = dir.readdir(offset)? {
        if next <= offset {
            return Err(FsError::Io);
        }
        offset = next;
        if entry.name != "." && entry.name != ".." {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Returns `true` when `ancestor` is equal to or an ancestor directory of `descendant`
/// on the same backing filesystem (immune to cross-bind-mount path aliasing).
fn is_same_fs_ancestor(
    fs: &Arc<dyn FileSystem>,
    ancestor: &Arc<dyn Inode>,
    descendant: &Arc<dyn Inode>,
) -> Result<bool, FsError> {
    if ancestor.fs_id() != descendant.fs_id() {
        return Ok(false);
    }
    if ancestor.ino() == descendant.ino() {
        return Ok(true);
    }
    let mut cur = Arc::clone(descendant);
    for _ in 0..MAX_ANCESTRY_WALK {
        match fs.directory_parent(&cur) {
            Ok(Some(dp)) => {
                if dp.inode.ino() == ancestor.ino() {
                    return Ok(true);
                }
                if dp.inode.ino() == cur.ino() {
                    return Ok(false);
                }
                cur = dp.inode;
            }
            Ok(None) => return Ok(false),
            Err(FsError::NotFound) => return Ok(false),
            Err(e) => return Err(e),
        }
    }
    Err(FsError::SymlinkLoop)
}

/// Returns `true` when two backing directories on the same filesystem overlap
/// (identical, or one is nested inside the other).
fn backing_dirs_overlap(a: &OverlayLayer, b: &OverlayLayer) -> Result<bool, FsError> {
    if a.fs.fs_id() != b.fs.fs_id() {
        return Ok(false);
    }
    if is_same_fs_ancestor(&a.fs, &a.root, &b.root)? {
        return Ok(true);
    }
    is_same_fs_ancestor(&b.fs, &b.root, &a.root)
}

/// Copy regular file contents from `lower_inode` into `dst_inode` using a
/// 64 KiB staging buffer (falling back to 4 KiB under VFS heap pressure),
/// skipping sparse holes (`seek_data` when supported and all-zero blocks), and
/// optionally yielding + checking fatal pending signals between chunks when
/// called outside `topology::write()`.
pub(crate) fn copy_file_data_sparse(
    lower_inode: &dyn Inode,
    dst_inode: &dyn Inode,
    lower_size: u64,
    allow_yield_and_signals: bool,
) -> Result<(), FsError> {
    copy_file_data_sparse_inner(
        lower_inode,
        dst_inode,
        lower_size,
        allow_yield_and_signals,
        false,
    )
}

fn copy_file_data_sparse_exact(
    staged_inode: &dyn Inode,
    dst_inode: &dyn Inode,
    expected_size: u64,
    allow_yield_and_signals: bool,
) -> Result<(), FsError> {
    copy_file_data_sparse_inner(
        staged_inode,
        dst_inode,
        expected_size,
        allow_yield_and_signals,
        true,
    )
}

fn copy_file_data_sparse_inner(
    lower_inode: &dyn Inode,
    dst_inode: &dyn Inode,
    lower_size: u64,
    allow_yield_and_signals: bool,
    strict_exact_size: bool,
) -> Result<(), FsError> {
    const COPY_BUF_LARGE: usize = 64 * 1024;
    const COPY_BUF_SMALL: usize = 4096;

    let mut buf = AdmittedVec::<u8>::try_zeroed(HeapClass::Vfs, COPY_BUF_LARGE)
        .or_else(|_| AdmittedVec::<u8>::try_zeroed(HeapClass::Vfs, COPY_BUF_SMALL))
        .map_err(|_| FsError::NoMem)?;
    let buf_slice = buf.as_mut_slice();
    let mut offset = 0u64;
    let mut max_written_end = 0u64;
    let mut seek_data_supported = true;

    loop {
        if allow_yield_and_signals {
            if let Some(pid) = kernel_core::current_pid() {
                if kernel_core::signal::pending_fatal_signal(pid).is_some() {
                    return Err(FsError::Interrupted);
                }
            }
            kernel_core::scheduler_hook::cond_resched();
        }

        if seek_data_supported && lower_size > 0 && offset < lower_size {
            match lower_inode.seek_data(offset) {
                Ok(data_off) if data_off > offset => {
                    offset = data_off.min(lower_size);
                    if offset >= lower_size {
                        break;
                    }
                }
                Ok(_) => {}
                Err(FsError::NoDevice) => {
                    if strict_exact_size {
                        if lower_inode.stat()?.size < lower_size {
                            return Err(FsError::Io);
                        }
                        offset = lower_size;
                        break;
                    }
                    // ENXIO from SEEK_DATA means only a trailing hole remains until EOF.
                    // Clamp to `lower_size` so a concurrent lower grow never zero-pads
                    // unread appended data, while a concurrent shrink never pads past EOF.
                    let cur_size = lower_inode
                        .stat()
                        .map(|s| s.size)
                        .unwrap_or(lower_size)
                        .min(lower_size)
                        .max(max_written_end);
                    offset = offset.max(cur_size);
                    break;
                }
                Err(_) => {
                    seek_data_supported = false;
                }
            }
        }

        let read_req = if strict_exact_size {
            lower_size
                .saturating_sub(offset)
                .min(buf_slice.len() as u64) as usize
        } else if let Ok(st) = lower_inode.stat() {
            st.size.saturating_sub(offset).min(buf_slice.len() as u64) as usize
        } else {
            buf_slice.len()
        };
        if read_req == 0 {
            break;
        }
        let read_lease = if allow_yield_and_signals {
            crate::traits::cgroup_io_begin_dyn(
                lower_inode,
                read_req,
                kernel_core::cgroup::IoDirection::Read,
                true,
                true,
            )?
        } else {
            crate::traits::cgroup_io_begin_nonblocking_dyn(
                lower_inode,
                read_req,
                kernel_core::cgroup::IoDirection::Read,
                true,
            )
            .map_err(|(err, _)| err)?
        };
        match lower_inode.read_at(offset, &mut buf_slice[..read_req]) {
            Ok(0) => {
                crate::traits::cgroup_io_finish(read_lease, 0);
                if strict_exact_size && offset < lower_size {
                    return Err(FsError::Io);
                }
                break;
            }
            Ok(n) => {
                let n = n.min(read_req);
                crate::traits::cgroup_io_finish(read_lease, n);
                // Skip all-zero 4 KiB sub-blocks while coalescing adjacent
                // non-zero sub-blocks into a single `write_at` call so dense
                // files keep 64 KiB throughput and sparse files stay sparse.
                const HOLE_STEP: usize = 4096;
                let chunk = &buf_slice[..n];
                let mut pos = 0usize;
                while pos < n {
                    // Advance past any all-zero 4 KiB-aligned sub-blocks.
                    while pos < n {
                        let step = (n - pos).min(HOLE_STEP);
                        if chunk[pos..pos + step].iter().any(|&b| b != 0) {
                            break;
                        }
                        pos += step;
                    }
                    if pos >= n {
                        break;
                    }
                    let run_start = pos;
                    while pos < n {
                        let step = (n - pos).min(HOLE_STEP);
                        if chunk[pos..pos + step].iter().all(|&b| b == 0) {
                            break;
                        }
                        pos += step;
                    }
                    let run = &chunk[run_start..pos];
                    let mut written = 0usize;
                    while written < run.len() {
                        let rem = &run[written..];
                        let write_lease = if allow_yield_and_signals {
                            crate::traits::cgroup_io_begin_dyn(
                                dst_inode,
                                rem.len(),
                                kernel_core::cgroup::IoDirection::Write,
                                true,
                                true,
                            )?
                        } else {
                            crate::traits::cgroup_io_begin_nonblocking_dyn(
                                dst_inode,
                                rem.len(),
                                kernel_core::cgroup::IoDirection::Write,
                                true,
                            )
                            .map_err(|(err, _)| err)?
                        };
                        match dst_inode.write_at(offset + (run_start + written) as u64, rem) {
                            Ok(0) => {
                                crate::traits::cgroup_io_finish(write_lease, 0);
                                return Err(FsError::Io);
                            }
                            Ok(w) => {
                                crate::traits::cgroup_io_finish(write_lease, w);
                                written += w;
                            }
                            Err(e) => {
                                drop(write_lease);
                                return Err(e);
                            }
                        }
                    }
                    let end = offset.saturating_add(pos as u64);
                    if end > max_written_end {
                        max_written_end = end;
                    }
                }
                offset = offset.saturating_add(n as u64);
            }
            Err(e) => {
                drop(read_lease);
                return Err(e);
            }
        }
    }

    let final_size = offset.max(max_written_end);
    if final_size > max_written_end {
        dst_inode.truncate(final_size)?;
    }
    Ok(())
}

#[inline]
fn setattr_dirty_mask(attr: &SetAttr) -> u8 {
    let mut mask = 0u8;
    if attr.mode.is_some() || attr.clear_setid {
        mask |= 1 << 0;
    }
    if attr.uid.is_some() {
        mask |= 1 << 1;
    }
    if attr.gid.is_some() {
        mask |= 1 << 2;
    }
    if attr.atime.is_some() {
        mask |= 1 << 3;
    }
    if attr.mtime.is_some() {
        mask |= 1 << 4;
    }
    mask
}

#[inline]
fn build_promo_restore_attr(attr: &SetAttr, promo: &MetacopyPromoState) -> Option<SetAttr> {
    let dirty = promo.dirty_mask;
    let out = SetAttr {
        mode: if (dirty & (1 << 0)) == 0 {
            attr.mode
        } else {
            None
        },
        uid: if (dirty & (1 << 1)) == 0 {
            attr.uid
        } else {
            None
        },
        gid: if (dirty & (1 << 2)) == 0 {
            attr.gid
        } else {
            None
        },
        atime: if (dirty & (1 << 3)) == 0 {
            attr.atime
        } else {
            promo.override_atime
        },
        mtime: if (dirty & (1 << 4)) == 0 {
            attr.mtime
        } else {
            promo.override_mtime
        },
        clear_setid: false,
    };
    if out.mode.is_some()
        || out.uid.is_some()
        || out.gid.is_some()
        || out.atime.is_some()
        || out.mtime.is_some()
    {
        Some(out)
    } else {
        None
    }
}

impl OverlayFs {
    /// Construct a new OverlayFS mount with default options (`redirect_dir=off,metacopy=off`).
    pub fn try_new(
        lowers: AdmittedVec<OverlayLayer>,
        upper: Option<OverlayLayer>,
        work: Option<OverlayLayer>,
    ) -> Result<Arc<Self>, FsError> {
        Self::try_new_with_config_and_guards(
            lowers,
            upper,
            work,
            OverlayConfig::default(),
            None,
            None,
        )
    }

    /// Construct a new OverlayFS mount with explicit `OverlayConfig` (used by tests & internal callers).
    pub fn try_new_with_config(
        lowers: AdmittedVec<OverlayLayer>,
        upper: Option<OverlayLayer>,
        work: Option<OverlayLayer>,
        config: OverlayConfig,
    ) -> Result<Arc<Self>, FsError> {
        Self::try_new_with_config_and_guards(lowers, upper, work, config, None, None)
    }

    /// Construct a new OverlayFS mount from validated backing layers, explicit
    /// `OverlayConfig`, and optional mount writer guards pinning backing mounts writable.
    ///
    /// - `lowers` must be non-empty (`1..=MAX_LOWER_LAYERS`), ordered topmost-first.
    /// - `upper` and `work` must either both be `Some(...)` (writable mount) or both
    ///   be `None` (read-only lower-only mount).
    /// - When `upper` and `work` are `Some`, they must live on the same upper-capable
    ///   filesystem, must not overlap with each other, and must not overlap with any lower.
    /// - Overlay nesting depth must not exceed `MAX_OVERLAY_STACK_DEPTH`.
    pub(crate) fn try_new_with_config_and_guards(
        lowers: AdmittedVec<OverlayLayer>,
        upper: Option<OverlayLayer>,
        work: Option<OverlayLayer>,
        config: OverlayConfig,
        upper_writer_guard: Option<crate::path::MountWriterGuard>,
        work_writer_guard: Option<crate::path::MountWriterGuard>,
    ) -> Result<Arc<Self>, FsError> {
        if lowers.is_empty() || lowers.len() > MAX_LOWER_LAYERS {
            return Err(FsError::Invalid);
        }
        // Linux `ovl_fs_params_verify`:
        // - `userxattr` is incompatible with `metacopy=on` and any redirect mode other
        //   than `NoFollow` (unprivileged users can set `user.overlay.*` xattrs).
        // - `metacopy=on` requires `redirect_dir=on` on writable mounts and redirect
        //   following on read-only mounts.
        if config.userxattr && (config.metacopy || config.redirect_dir != RedirectDirMode::NoFollow)
        {
            return Err(FsError::Invalid);
        }
        if config.metacopy {
            if config.redirect_dir == RedirectDirMode::NoFollow {
                return Err(FsError::Invalid);
            }
            if upper.is_some() && config.redirect_dir != RedirectDirMode::On {
                return Err(FsError::Invalid);
            }
        }
        let mut max_lower_depth = 0u8;
        for lower in lowers.as_slice() {
            if !lower.root.is_dir() {
                return Err(FsError::NotDir);
            }
            max_lower_depth = max_lower_depth.max(lower.fs.overlay_stack_depth());
        }
        let stack_depth = max_lower_depth.saturating_add(1);
        if stack_depth > MAX_OVERLAY_STACK_DEPTH {
            return Err(FsError::Invalid);
        }

        match (&upper, &work) {
            (Some(up), Some(wk)) => {
                if !up.root.is_dir() || !wk.root.is_dir() {
                    return Err(FsError::NotDir);
                }
                if !up.fs.supports_overlay_upper() {
                    return Err(FsError::Invalid);
                }
                if up.fs.fs_id() != wk.fs.fs_id() {
                    return Err(FsError::Invalid);
                }
                if backing_dirs_overlap(up, wk)? {
                    return Err(FsError::Invalid);
                }
                for lower in lowers.as_slice() {
                    if backing_dirs_overlap(up, lower)? || backing_dirs_overlap(wk, lower)? {
                        return Err(FsError::Invalid);
                    }
                }
            }
            (None, None) => {}
            _ => return Err(FsError::Invalid),
        }

        let fs_id = crate::identity::allocate_fs_id()?;

        let root_upper = upper.as_ref().map(|u| Arc::clone(&u.root));
        let root_opaque = upper
            .as_ref()
            .is_some_and(|u| is_opaque_dir_cfg(&config, &u.fs, &u.root));
        let mut root_lowers = AdmittedVec::new(HeapClass::Vfs);
        if !root_opaque {
            root_lowers
                .try_reserve_exact(lowers.len())
                .map_err(|_| FsError::NoMem)?;
            for (idx, lower) in lowers.as_slice().iter().enumerate() {
                root_lowers
                    .try_push((idx, Arc::clone(&lower.fs), Arc::clone(&lower.root)))
                    .map_err(|_| FsError::NoMem)?;
                if is_opaque_dir_cfg(&config, &lower.fs, &lower.root) {
                    break;
                }
            }
        }

        let ino_map = AdmittedMap::new(HeapClass::Vfs);
        let mut root_backing_keys: AdmittedVec<(u64, u64)> = AdmittedVec::new(HeapClass::Vfs);
        if let Some(ref up) = upper {
            let key = (up.fs.fs_id(), up.root.ino());
            root_backing_keys
                .try_push(key)
                .map_err(|_| FsError::NoMem)?;
        }
        for (_, l_fs, l_root) in root_lowers.as_slice() {
            let key = (l_fs.fs_id(), l_root.ino());
            if !root_backing_keys.as_slice().contains(&key) {
                root_backing_keys
                    .try_push(key)
                    .map_err(|_| FsError::NoMem)?;
            }
        }
        let mut fs_id_slots: AdmittedVec<u64> = AdmittedVec::new(HeapClass::Vfs);
        if let Some(ref up) = upper {
            let up_fs_id = up.fs.fs_id();
            fs_id_slots.try_push(up_fs_id).map_err(|_| FsError::NoMem)?;
        }
        for lower in lowers.as_slice() {
            if fs_id_slots.len() >= XINO_MAX_SLOTS {
                break;
            }
            let l_fs_id = lower.fs.fs_id();
            if !fs_id_slots.as_slice().contains(&l_fs_id) {
                fs_id_slots.try_push(l_fs_id).map_err(|_| FsError::NoMem)?;
            }
        }

        let root_charge_bytes = arc_charge_bytes::<OverlayInode>().map_err(|_| FsError::NoMem)?;
        let root_charge = try_reserve_heap(HeapClass::Vfs, root_charge_bytes)
            .map_err(|_| FsError::NoMem)?
            .commit()
            .map_err(|_| FsError::NoMem)?;

        let fs_charge_bytes = arc_charge_bytes::<OverlayFs>().map_err(|_| FsError::NoMem)?;
        let fs_charge = try_reserve_heap(HeapClass::Vfs, fs_charge_bytes)
            .map_err(|_| FsError::NoMem)?
            .commit()
            .map_err(|_| FsError::NoMem)?;

        let root = Arc::try_new(OverlayInode {
            fs: spin::Once::new(),
            self_weak: spin::Once::new(),
            fs_id,
            ino: 1,
            file_type: FileType::Directory,
            dir_gen: AtomicU64::new(0),
            dir_mut_depth: AtomicU32::new(0),
            copyup_active: AtomicBool::new(false),
            inner: RwLock::new(OverlayInodeState {
                parent: None,
                upper: root_upper,
                lower_meta: None,
                lowers: root_lowers,
                opaque: root_opaque,
                metacopy: false,
                removed: false,
                children: AdmittedMap::new(HeapClass::Vfs),
                ro_mmap_lower: None,
                ro_mmap_lower_count: 0,
                readdir_cache: None,
            }),
            _heap_charge: Some(root_charge),
        })
        .map_err(|_| FsError::NoMem)?;
        root.self_weak.call_once(|| Arc::downgrade(&root));

        let layer_is_userspace_blocking = |layer: &OverlayLayer| {
            layer.fs.is_userspace_blocking() || matches!(layer.fs.fs_type(), "fuse" | "virtiofs")
        };
        let userspace_blocking = upper.as_ref().is_some_and(layer_is_userspace_blocking)
            || work.as_ref().is_some_and(layer_is_userspace_blocking)
            || lowers.as_slice().iter().any(layer_is_userspace_blocking);

        let mut lowers = lowers;
        let mut upper = upper;
        let mut work = work;
        let mut pinned_mounts: AdmittedVec<Arc<crate::path::Mount>> =
            AdmittedVec::new(HeapClass::Vfs);
        let pin_count = lowers
            .as_slice()
            .iter()
            .filter(|l| l.mount.is_some())
            .count()
            + usize::from(upper.as_ref().is_some_and(|l| l.mount.is_some()))
            + usize::from(work.as_ref().is_some_and(|l| l.mount.is_some()));
        if pin_count > 0 {
            pinned_mounts
                .try_reserve_exact(pin_count)
                .map_err(|_| FsError::NoMem)?;
            if let Some(ref mut u) = upper {
                if let Some(m) = u.mount.take() {
                    pinned_mounts.push_reserved(m).map_err(|_| FsError::NoMem)?;
                }
            }
            if let Some(ref mut w) = work {
                if let Some(m) = w.mount.take() {
                    pinned_mounts.push_reserved(m).map_err(|_| FsError::NoMem)?;
                }
            }
            for l in lowers.as_mut_slice() {
                if let Some(m) = l.mount.take() {
                    pinned_mounts.push_reserved(m).map_err(|_| FsError::NoMem)?;
                }
            }
        }
        let backing_pins = spin::Mutex::new(Some(OverlayBackingPins {
            _mounts: pinned_mounts,
            _upper_writer_guard: upper_writer_guard,
            _work_writer_guard: work_writer_guard,
        }));

        let fs = Arc::try_new(Self {
            fs_id,
            stack_depth,
            userspace_blocking,
            config,
            upper,
            work,
            lowers,
            fs_id_slots,
            root_backing_keys,
            next_ino: AtomicU64::new(2),
            next_work_seq: AtomicU64::new(1),
            dir_mutation_gen: AtomicU64::new(1),
            #[cfg(test)]
            merged_readdir_scans: core::sync::atomic::AtomicUsize::new(0),
            ino_map: RwLock::new(ino_map),
            live_upper_inodes: RwLock::new(AdmittedMap::new(HeapClass::Vfs)),
            metacopy_promos: Mutex::new(AdmittedMap::new(HeapClass::Vfs)),
            root,
            self_weak: spin::Once::new(),
            backing_pins,
            finalized: AtomicBool::new(false),
            unpriv_userns: AtomicBool::new(false),
            mounter_uid: AtomicU32::new(0),
            mounter_gid: AtomicU32::new(0),
            mounter_creds: RwLock::new(None),
            _heap_charge: Some(fs_charge),
        })
        .map_err(|_| FsError::NoMem)?;
        let weak_fs = Arc::downgrade(&fs);
        fs.self_weak.call_once(|| weak_fs.clone());
        fs.root.fs.call_once(|| weak_fs);
        Ok(fs)
    }

    /// Infallibly attach previously acquired backing mount writer guards after
    /// `OverlayFs` construction succeeds so constructor OOM never drops guards
    /// inside a caller's locked topology scope.
    pub(crate) fn attach_writer_guards(
        &self,
        upper_writer_guard: Option<crate::path::MountWriterGuard>,
        work_writer_guard: Option<crate::path::MountWriterGuard>,
    ) {
        let mut rejected = (None, None);
        {
            let mut slot = self.backing_pins.lock();
            if let Some(pins) = slot.as_mut() {
                if let Some(guard) = upper_writer_guard {
                    debug_assert!(pins._upper_writer_guard.is_none());
                    rejected.0 = pins._upper_writer_guard.replace(guard);
                }
                if let Some(guard) = work_writer_guard {
                    debug_assert!(pins._work_writer_guard.is_none());
                    rejected.1 = pins._work_writer_guard.replace(guard);
                }
            } else {
                rejected = (upper_writer_guard, work_writer_guard);
            }
        }
        drop(rejected);
    }

    #[inline]
    pub fn config(&self) -> OverlayConfig {
        self.config
    }

    #[inline]
    pub fn set_unpriv_userns(&self, unpriv: bool, mounter_uid: u32, mounter_gid: u32) {
        self.mounter_uid.store(mounter_uid, Ordering::Release);
        self.mounter_gid.store(mounter_gid, Ordering::Release);
        *self.mounter_creds.write() = if unpriv {
            Some(MounterCreds {
                fsuid: mounter_uid,
                fsgid: mounter_gid,
                groups: AdmittedVec::new(HeapClass::Vfs),
                user_ns: None,
                cap_dac_override: false,
                cap_dac_read_search: false,
            })
        } else {
            None
        };
        self.unpriv_userns.store(unpriv, Ordering::Release);
    }

    /// Capture full mounter credentials (fsuid/fsgid/groups/user_ns/DAC caps)
    /// for an unprivileged user-namespace OverlayFS mount (`vfs-otherfs-1`).
    pub fn set_unpriv_userns_creds(
        &self,
        mounter_uid: u32,
        mounter_gid: u32,
        groups: &[u32],
        user_ns: Arc<kernel_core::UserNamespace>,
        cap_dac_override: bool,
        cap_dac_read_search: bool,
    ) -> Result<(), FsError> {
        let mut owned_groups = AdmittedVec::new(HeapClass::Vfs);
        if !groups.is_empty() {
            owned_groups
                .try_reserve_exact(groups.len())
                .map_err(|_| FsError::NoMem)?;
            for &g in groups {
                owned_groups.push_reserved(g).map_err(|_| FsError::NoMem)?;
            }
        }
        self.mounter_uid.store(mounter_uid, Ordering::Release);
        self.mounter_gid.store(mounter_gid, Ordering::Release);
        *self.mounter_creds.write() = Some(MounterCreds {
            fsuid: mounter_uid,
            fsgid: mounter_gid,
            groups: owned_groups,
            user_ns: Some(user_ns),
            cap_dac_override,
            cap_dac_read_search,
        });
        self.unpriv_userns.store(true, Ordering::Release);
        Ok(())
    }

    /// Evaluate whether the mounter's credentials permit reading `lower_stat`
    /// before any copy-up of a lower inode (`vfs-otherfs-1`).
    fn ensure_mounter_can_read_lower(&self, lower_stat: &Stat) -> Result<(), FsError> {
        if !self.unpriv_userns.load(Ordering::Acquire) {
            return Ok(());
        }
        let creds_guard = self.mounter_creds.read();
        let (uid, gid, groups, cap_override, cap_read_search) = match creds_guard.as_ref() {
            Some(c) => {
                let inode_mapped = c.user_ns.as_ref().is_some_and(|ns| {
                    ns.map_uid_to_ns(lower_stat.uid).is_some()
                        && ns.map_gid_to_ns(lower_stat.gid).is_some()
                });
                (
                    c.fsuid,
                    c.fsgid,
                    c.groups.as_slice(),
                    c.cap_dac_override && inode_mapped,
                    c.cap_dac_read_search && inode_mapped,
                )
            }
            None => (
                self.mounter_uid.load(Ordering::Acquire),
                self.mounter_gid.load(Ordering::Acquire),
                &[][..],
                false,
                false,
            ),
        };
        if !crate::manager::permission_bits_allow_dac(
            Some(uid),
            Some(gid),
            groups,
            lower_stat.mode.perm,
            lower_stat.uid,
            lower_stat.gid,
            true,
            false,
            false,
            cap_override,
            cap_read_search,
            lower_stat.mode.is_dir(),
        ) {
            return Err(FsError::PermDenied);
        }
        Ok(())
    }

    /// Build the `SetAttr` metadata for a copy-up target. In an unprivileged
    /// user namespace mount, strip `S_ISUID|S_ISGID`, verify the lower owner
    /// UID/GID map into the mount's user namespace (returning `FsError::Overflow`
    /// if unmapped instead of reassigning to `mounter_uid`), and preserve the
    /// mapped lower ownership (`vfs-otherfs-1`).
    #[inline]
    fn copy_up_setattr(&self, lower_stat: &Stat, include_mode: bool) -> Result<SetAttr, FsError> {
        let unpriv = self.unpriv_userns.load(Ordering::Acquire);
        let perm = if unpriv {
            lower_stat.mode.perm & !0o6000
        } else {
            lower_stat.mode.perm
        };
        if unpriv {
            let creds_guard = self.mounter_creds.read();
            let mapped = match creds_guard.as_ref().and_then(|c| c.user_ns.as_ref()) {
                Some(ns) => {
                    ns.map_uid_to_ns(lower_stat.uid).is_some()
                        && ns.map_gid_to_ns(lower_stat.gid).is_some()
                }
                None => {
                    lower_stat.uid == self.mounter_uid.load(Ordering::Acquire)
                        && lower_stat.gid == self.mounter_gid.load(Ordering::Acquire)
                }
            };
            if !mapped {
                return Err(FsError::Overflow);
            }
        }
        Ok(SetAttr {
            mode: if include_mode { Some(perm) } else { None },
            uid: Some(lower_stat.uid),
            gid: Some(lower_stat.gid),
            atime: Some(lower_stat.atime),
            mtime: Some(lower_stat.mtime),
            clear_setid: unpriv,
        })
    }

    #[inline]
    pub fn is_readonly(&self) -> bool {
        self.upper.is_none()
    }

    fn alloc_ino(&self) -> Result<u64, FsError> {
        self.next_ino
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                if cur >= XINO_FLAG - 1 {
                    None
                } else {
                    cur.checked_add(1)
                }
            })
            .map_err(|_| FsError::NoSpace)
    }

    fn alloc_work_seq(&self) -> Result<u64, FsError> {
        self.next_work_seq
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                cur.checked_add(1)
            })
            .map_err(|_| FsError::NoSpace)
    }

    #[inline]
    fn is_root_backing(&self, backing_fs_id: u64, backing_ino: u64) -> bool {
        self.root_backing_keys
            .as_slice()
            .contains(&(backing_fs_id, backing_ino))
    }

    #[inline]
    fn derive_xino(&self, backing_fs_id: u64, backing_ino: u64) -> Option<u64> {
        if backing_ino > XINO_MAX_BACKING_INO {
            return None;
        }
        let slot = self
            .fs_id_slots
            .as_slice()
            .iter()
            .position(|&id| id == backing_fs_id)?;
        if slot >= XINO_MAX_SLOTS {
            return None;
        }
        Some(XINO_FLAG | ((slot as u64) << 56) | backing_ino)
    }

    /// Look up or derive the persistent overlay inode number for `(backing_fs_id, backing_ino)`.
    ///
    /// Uses deterministic `xino` encoding for all non-aliased backing inodes
    /// fitting in 56 bits so listing/looking up lower layers never grows
    /// `ino_map` (`vfs-otherfs-21`), reserving `ino_map` strictly for copy-up
    /// aliases and `>56-bit` fallback backing inode numbers.
    fn resolve_or_alloc_ino(&self, backing_fs_id: u64, backing_ino: u64) -> Result<u64, FsError> {
        if self.is_root_backing(backing_fs_id, backing_ino) {
            return Ok(1);
        }
        let key = (backing_fs_id, backing_ino);
        if let Some(&ino) = self.ino_map.read().get(&key) {
            return Ok(ino);
        }
        if let Some(xino) = self.derive_xino(backing_fs_id, backing_ino) {
            return Ok(xino);
        }
        let mut map = self.ino_map.write();
        if let Some(&ino) = map.get(&key) {
            return Ok(ino);
        }
        let ino = self.alloc_ino()?;
        map.try_insert(key, ino).map_err(|_| FsError::NoMem)?;
        Ok(ino)
    }

    /// Look up or derive the canonical overlay inode number during a directory
    /// scan, aborting with `Err(FsError::Again)` before returning or inserting
    /// if `dir_node.dir_gen` moved away from `expected_dir_gen` (preventing a
    /// discarded scan from resurrecting a retired backing inode in `ino_map`).
    fn resolve_or_alloc_ino_for_scan(
        &self,
        backing_fs_id: u64,
        backing_ino: u64,
        dir_node: &OverlayInode,
        expected_dir_gen: Option<u64>,
    ) -> Result<u64, FsError> {
        if self.is_root_backing(backing_fs_id, backing_ino) {
            return Ok(1);
        }
        let key = (backing_fs_id, backing_ino);
        if let Some(&ino) = self.ino_map.read().get(&key) {
            return Ok(ino);
        }
        if let Some(xino) = self.derive_xino(backing_fs_id, backing_ino) {
            if let Some(exp) = expected_dir_gen {
                if dir_node.dir_gen.load(Ordering::Acquire) != exp {
                    return Err(FsError::Again);
                }
            }
            return Ok(xino);
        }
        let mut map = self.ino_map.write();
        if let Some(&ino) = map.get(&key) {
            return Ok(ino);
        }
        if let Some(exp) = expected_dir_gen {
            if dir_node.dir_gen.load(Ordering::Acquire) != exp {
                return Err(FsError::Again);
            }
        }
        let ino = self.alloc_ino()?;
        map.try_insert(key, ino).map_err(|_| FsError::NoMem)?;
        Ok(ino)
    }

    /// Record an alias `(backing_fs_id, backing_ino) -> overlay_ino` (used after copy-up
    /// so subsequent lookups/readdirs of the upper copy keep the exact same `st_ino`).
    fn alias_ino(
        &self,
        backing_fs_id: u64,
        backing_ino: u64,
        overlay_ino: u64,
    ) -> Result<(), FsError> {
        self.ino_map
            .write()
            .try_insert((backing_fs_id, backing_ino), overlay_ino)
            .map_err(|_| FsError::NoMem)?;
        Ok(())
    }

    /// Reclaim an `ino_map` entry for an upper backing inode that has been completely unlinked.
    fn forget_ino(&self, backing_fs_id: u64, backing_ino: u64) {
        self.ino_map.write().remove(&(backing_fs_id, backing_ino));
        if self
            .upper
            .as_ref()
            .is_some_and(|u| u.fs.fs_id() == backing_fs_id)
        {
            self.unbind_live_upper(backing_ino, None);
        }
    }

    /// Look up an already-live non-directory `OverlayInode` for `upper_ino`.
    fn get_live_upper(&self, upper_ino: u64) -> Option<Arc<OverlayInode>> {
        self.live_upper_inodes
            .read()
            .get(&upper_ino)
            .and_then(Weak::upgrade)
    }

    /// Atomically adopt an existing live `OverlayInode` for `upper_ino` or
    /// register `candidate` so hardlink aliases never split into two objects.
    fn register_or_get_live_upper(
        &self,
        upper_ino: u64,
        candidate: Arc<OverlayInode>,
    ) -> Result<Arc<OverlayInode>, FsError> {
        let mut map = self.live_upper_inodes.write();
        if let Some(existing) = map.get(&upper_ino).and_then(Weak::upgrade) {
            return Ok(existing);
        }
        map.try_insert(upper_ino, Arc::downgrade(&candidate))
            .map_err(|_| FsError::NoMem)?;
        Ok(candidate)
    }

    /// Bind `node` as the canonical live `OverlayInode` for `upper_ino` when a
    /// non-directory upper inode is created or replaced during copy-up.
    fn bind_live_upper(&self, upper_ino: u64, node: &OverlayInode) -> Result<(), FsError> {
        if node.file_type == FileType::Directory {
            return Ok(());
        }
        if let Some(weak) = node.self_weak.get() {
            self.live_upper_inodes
                .write()
                .try_insert(upper_ino, weak.clone())
                .map_err(|_| FsError::NoMem)?;
        }
        Ok(())
    }

    /// Remove `upper_ino` from `live_upper_inodes` when retired or dropped.
    fn unbind_live_upper(&self, upper_ino: u64, expected: Option<&Weak<OverlayInode>>) {
        let mut map = self.live_upper_inodes.write();
        let should_remove = map
            .get(&upper_ino)
            .is_some_and(|w| w.strong_count() == 0 || expected.is_none_or(|e| Weak::ptr_eq(w, e)));
        if should_remove {
            map.remove(&upper_ino);
        }
    }

    fn downcast_inode<'a>(&self, inode: &'a Arc<dyn Inode>) -> Result<&'a OverlayInode, FsError> {
        if inode.fs_id() != self.fs_id {
            return Err(FsError::CrossDev);
        }
        if let Some(ovl) = inode.as_any().downcast_ref::<OverlayInode>() {
            return Ok(ovl);
        }
        if let Some(open_dir) = inode.as_any().downcast_ref::<OverlayOpenDirInode>() {
            return Ok(&open_dir.inode);
        }
        Err(FsError::Invalid)
    }

    #[allow(clippy::too_many_arguments)]
    fn alloc_inode(
        &self,
        ino: u64,
        parent: Option<(Arc<OverlayInode>, EntryName)>,
        file_type: FileType,
        upper: Option<Arc<dyn Inode>>,
        lower_meta: Option<LowerBacking>,
        lowers: AdmittedVec<LowerBacking>,
        opaque: bool,
        metacopy: bool,
    ) -> Result<Arc<OverlayInode>, FsError> {
        let charge_bytes = arc_charge_bytes::<OverlayInode>().map_err(|_| FsError::NoMem)?;
        let charge = try_reserve_heap(HeapClass::Vfs, charge_bytes)
            .map_err(|_| FsError::NoMem)?
            .commit()
            .map_err(|_| FsError::NoMem)?;
        let fs_weak = self.self_weak.get().cloned().unwrap_or_default();
        let fs_once = spin::Once::new();
        fs_once.call_once(|| fs_weak);
        let node = Arc::try_new(OverlayInode {
            fs: fs_once,
            self_weak: spin::Once::new(),
            fs_id: self.fs_id,
            ino,
            file_type,
            dir_gen: AtomicU64::new(0),
            dir_mut_depth: AtomicU32::new(0),
            copyup_active: AtomicBool::new(false),
            inner: RwLock::new(OverlayInodeState {
                parent,
                upper,
                lower_meta,
                lowers,
                opaque,
                metacopy,
                removed: false,
                children: AdmittedMap::new(HeapClass::Vfs),
                ro_mmap_lower: None,
                ro_mmap_lower_count: 0,
                readdir_cache: None,
            }),
            _heap_charge: Some(charge),
        })
        .map_err(|_| FsError::NoMem)?;
        node.self_weak.call_once(|| Arc::downgrade(&node));
        Ok(node)
    }

    fn upper_layer(&self) -> Result<&OverlayLayer, FsError> {
        self.upper.as_ref().ok_or(FsError::ReadOnly)
    }

    fn work_layer(&self) -> Result<&OverlayLayer, FsError> {
        self.work.as_ref().ok_or(FsError::ReadOnly)
    }

    /// Walk `abs_path` (validated leading-`/` path) starting from `self.lowers[layer_idx].root`.
    ///
    /// Returns `(found_inode, stop_deeper, mid_deeper_redirect)`:
    /// - `found_inode`: `Some(inode)` if found at `abs_path` in `layer_idx`, `None` otherwise.
    /// - `stop_deeper`: `true` if a whiteout, non-directory intermediate, or opaque ancestor
    ///   (without a subsequent absolute intermediate redirect) shadows deeper lower layers.
    /// - `mid_deeper_redirect`: `Some(abs_redir)` if any non-opaque intermediate directory on
    ///   `abs_path` carried a `redirect` xattr (when `follow_redirects` is enabled), splicing
    ///   the remaining path tail so deeper layers continue under the redirected origin subtree.
    fn lookup_lower_abs_in_layer(
        &self,
        layer_idx: usize,
        abs_path: &str,
        follow_redirects: bool,
    ) -> Result<(Option<Arc<dyn Inode>>, bool, Option<AdmittedString>), FsError> {
        let Some(layer) = self.lowers.as_slice().get(layer_idx) else {
            return Ok((None, true, None));
        };
        let rest = abs_path.strip_prefix('/').ok_or(FsError::Io)?;
        let mut cur = Arc::clone(&layer.root);
        let mut stop_deeper = is_opaque_dir_cfg(&self.config, &layer.fs, &cur);
        let mut deeper_prefix = AdmittedString::new(HeapClass::Vfs);
        let mut any_mid_redir = false;

        let mut iter = rest.split('/').peekable();
        while let Some(comp) = iter.next() {
            let is_last = iter.peek().is_none();
            match layer.fs.lookup(&cur, comp) {
                Ok(child) => {
                    if is_whiteout_inode(&child) {
                        return Ok((None, true, None));
                    }
                    if is_last {
                        let mid_redir = if any_mid_redir && !stop_deeper {
                            let mut combined = AdmittedString::new(HeapClass::Vfs);
                            combined
                                .try_push_str(deeper_prefix.as_str())
                                .map_err(|_| FsError::NoMem)?;
                            combined.try_push_str("/").map_err(|_| FsError::NoMem)?;
                            combined.try_push_str(comp).map_err(|_| FsError::NoMem)?;
                            let _ = validate_redirect_path(combined.as_str())?;
                            Some(combined)
                        } else {
                            None
                        };
                        return Ok((Some(child), stop_deeper, mid_redir));
                    }
                    if !child.is_dir() {
                        // A non-directory in this layer shadows deeper lower subtrees.
                        return Ok((None, true, None));
                    }
                    if is_opaque_dir_cfg(&self.config, &layer.fs, &child) {
                        stop_deeper = true;
                        any_mid_redir = false;
                        deeper_prefix = AdmittedString::new(HeapClass::Vfs);
                    } else if follow_redirects {
                        if let Some(mid_r) =
                            get_redirect_xattr_cfg(&self.config, &layer.fs, &child)?
                        {
                            if mid_r.as_str().starts_with('/') {
                                deeper_prefix = mid_r;
                                stop_deeper = false;
                                any_mid_redir = true;
                            } else if !stop_deeper {
                                deeper_prefix
                                    .try_push_str("/")
                                    .map_err(|_| FsError::NoMem)?;
                                deeper_prefix
                                    .try_push_str(mid_r.as_str())
                                    .map_err(|_| FsError::NoMem)?;
                                any_mid_redir = true;
                            }
                        } else if !stop_deeper {
                            deeper_prefix
                                .try_push_str("/")
                                .map_err(|_| FsError::NoMem)?;
                            deeper_prefix
                                .try_push_str(comp)
                                .map_err(|_| FsError::NoMem)?;
                        }
                    } else if !stop_deeper {
                        deeper_prefix
                            .try_push_str("/")
                            .map_err(|_| FsError::NoMem)?;
                        deeper_prefix
                            .try_push_str(comp)
                            .map_err(|_| FsError::NoMem)?;
                    }
                    cur = child;
                }
                Err(FsError::NotFound) => {
                    let mid_redir = if any_mid_redir && !stop_deeper {
                        let mut combined = AdmittedString::new(HeapClass::Vfs);
                        combined
                            .try_push_str(deeper_prefix.as_str())
                            .map_err(|_| FsError::NoMem)?;
                        combined.try_push_str("/").map_err(|_| FsError::NoMem)?;
                        combined.try_push_str(comp).map_err(|_| FsError::NoMem)?;
                        for rem in iter {
                            combined.try_push_str("/").map_err(|_| FsError::NoMem)?;
                            combined.try_push_str(rem).map_err(|_| FsError::NoMem)?;
                        }
                        let _ = validate_redirect_path(combined.as_str())?;
                        Some(combined)
                    } else {
                        None
                    };
                    return Ok((None, stop_deeper, mid_redir));
                }
                Err(e) => return Err(e),
            }
        }
        Ok((None, stop_deeper, None))
    }

    /// Compute the absolute lower-layer origin path of `dir_node` (empty string for
    /// overlay root, else `"/c1/c2/..."`), honoring any existing `redirect` xattrs on
    /// ancestors so cross-directory renames under already-redirected parents compute
    /// the exact lower-layer origin path.
    fn compute_lower_origin_abs_path(
        &self,
        dir_node: &OverlayInode,
    ) -> Result<AdmittedString, FsError> {
        let mut parts: AdmittedVec<AdmittedString> = AdmittedVec::new(HeapClass::Vfs);
        let mut cur = dir_node.upgrade_self()?;
        let mut anchored_prefix: Option<AdmittedString> = None;
        let mut reached_anchor = false;

        for _ in 0..MAX_ANCESTRY_WALK {
            if cur.ino == 1 {
                reached_anchor = true;
                break;
            }
            let (cur_upper, parent_info) = {
                let guard = cur.inner.read();
                let up = guard.upper.clone();
                let pinfo = match guard.parent.as_ref() {
                    Some((p, n)) => Some((
                        Arc::clone(p),
                        AdmittedString::try_from_str(HeapClass::Vfs, n.as_str())
                            .map_err(|_| FsError::NoMem)?,
                    )),
                    None => None,
                };
                (up, pinfo)
            };
            if let (Some(ref upper_layer), Some(ref up_ino)) = (&self.upper, &cur_upper) {
                if let Some(redir) = get_redirect_xattr_cfg(&self.config, &upper_layer.fs, up_ino)?
                {
                    if redir.as_str().starts_with('/') {
                        anchored_prefix = Some(redir);
                        reached_anchor = true;
                        break;
                    }
                    parts.try_push(redir).map_err(|_| FsError::NoMem)?;
                    let Some((p, _)) = parent_info else {
                        return Err(FsError::NotFound);
                    };
                    cur = p;
                    continue;
                }
            }
            let Some((p, name_str)) = parent_info else {
                return Err(FsError::NotFound);
            };
            parts.try_push(name_str).map_err(|_| FsError::NoMem)?;
            cur = p;
        }
        if !reached_anchor {
            return Err(FsError::SymlinkLoop);
        }

        let mut out = AdmittedString::new(HeapClass::Vfs);
        if let Some(prefix) = anchored_prefix {
            out.try_push_str(prefix.as_str())
                .map_err(|_| FsError::NoMem)?;
        }
        for part in parts.into_iter().rev() {
            out.try_push_str("/").map_err(|_| FsError::NoMem)?;
            out.try_push_str(part.as_str())
                .map_err(|_| FsError::NoMem)?;
        }
        Ok(out)
    }

    /// Compute the `trusted.overlay.redirect` value to attach to `src` when moving it
    /// from `(old_pnode, old_name)` to `(new_pnode, new_name)`.
    fn compute_rename_redirect(
        &self,
        src: &OverlayInode,
        old_pnode: &OverlayInode,
        old_name: &str,
        new_pnode: &OverlayInode,
    ) -> Result<AdmittedString, FsError> {
        let same_parent = old_pnode.ino == new_pnode.ino;
        let existing_redir = if let (Some(ref upper_layer), Some(ref up_ino)) =
            (&self.upper, &src.inner.read().upper.clone())
        {
            get_redirect_xattr_cfg(&self.config, &upper_layer.fs, up_ino)?
        } else {
            None
        };
        if let Some(redir) = existing_redir {
            if redir.as_str().starts_with('/') || same_parent {
                return Ok(redir);
            }
            // Cross-directory move of an entry that previously held a relative redirect:
            // promote to absolute path anchored at `old_pnode`'s lower origin.
            let mut abs = self.compute_lower_origin_abs_path(old_pnode)?;
            abs.try_push_str("/").map_err(|_| FsError::NoMem)?;
            abs.try_push_str(redir.as_str())
                .map_err(|_| FsError::NoMem)?;
            let _ = validate_redirect_path(abs.as_str())?;
            return Ok(abs);
        }
        if same_parent {
            let rel = AdmittedString::try_from_str(HeapClass::Vfs, old_name)
                .map_err(|_| FsError::NoMem)?;
            let _ = validate_redirect_path(rel.as_str())?;
            Ok(rel)
        } else {
            let mut abs = self.compute_lower_origin_abs_path(old_pnode)?;
            abs.try_push_str("/").map_err(|_| FsError::NoMem)?;
            abs.try_push_str(old_name).map_err(|_| FsError::NoMem)?;
            let _ = validate_redirect_path(abs.as_str())?;
            Ok(abs)
        }
    }

    /// Look up `name` in `parent_node`, returning a live cached or freshly constructed
    /// `Arc<OverlayInode>` with a stable canonical inode number.
    ///
    /// Supports both `redirect_dir` (`trusted.overlay.redirect`, relative and absolute,
    /// across upper and stacked lower layers) and `metacopy` (`trusted.overlay.metacopy`,
    /// resolving the lower regular data backing inode).
    fn lookup_overlay_child(
        &self,
        parent_node: &OverlayInode,
        parent_arc: &Arc<OverlayInode>,
        name: &str,
    ) -> Result<Arc<OverlayInode>, FsError> {
        if name == "." {
            return Ok(Arc::clone(parent_arc));
        }
        if name == ".." {
            let guard = parent_node.inner.read();
            if let Some((ref parent_strong, _)) = guard.parent {
                return Ok(Arc::clone(parent_strong));
            }
            return Ok(Arc::clone(&self.root));
        }

        // Fast path: check removed state and reuse an already-live cached child inode.
        {
            let guard = parent_node.inner.read();
            if guard.removed {
                return Err(FsError::NotFound);
            }
            if let Some(existing) = guard.children.get(name).and_then(Weak::upgrade) {
                return Ok(existing);
            }
        }

        // Snapshot parent backing handles without holding the parent lock across backing lookups.
        let (parent_upper, parent_lowers, parent_opaque) = {
            let guard = parent_node.inner.read();
            if guard.removed {
                return Err(FsError::NotFound);
            }
            (
                guard.upper.clone(),
                try_clone_lowers(guard.lowers.as_slice())?,
                guard.opaque,
            )
        };

        let follow_redirects = self.config.redirect_follow(self.is_readonly());
        let mut upper_child: Option<Arc<dyn Inode>> = None;
        let mut upper_opaque = false;
        let mut upper_metacopy = false;
        let mut resolved_type: Option<FileType> = None;
        let mut active_redirect: Option<AdmittedString> = None;

        if let (Some(upper_layer), Some(upper_dir)) = (&self.upper, &parent_upper) {
            match upper_layer.fs.lookup(upper_dir, name) {
                Ok(child) => {
                    if is_whiteout_inode(&child) {
                        return Err(FsError::NotFound);
                    }
                    let st = child.stat()?;
                    resolved_type = Some(st.mode.file_type);
                    if st.mode.is_dir() {
                        upper_opaque = is_opaque_dir_cfg(&self.config, &upper_layer.fs, &child);
                        if !upper_opaque && follow_redirects {
                            active_redirect =
                                get_redirect_xattr_cfg(&self.config, &upper_layer.fs, &child)?;
                        }
                    } else if st.mode.file_type == FileType::Regular
                        && is_metacopy_file_cfg(&self.config, &upper_layer.fs, &child)
                    {
                        // Fail closed if a metacopy upper file is encountered on a `metacopy=off` mount.
                        if !self.config.metacopy {
                            return Err(FsError::Io);
                        }
                        upper_metacopy = true;
                        if follow_redirects {
                            active_redirect =
                                get_redirect_xattr_cfg(&self.config, &upper_layer.fs, &child)?;
                        }
                    }
                    upper_child = Some(child);
                }
                Err(FsError::NotFound) => {}
                Err(e) => return Err(e),
            }
        }

        // Determine whether lower layers must be searched:
        // - No upper entry -> search lowers.
        // - Upper directory (non-opaque) -> search lowers (even under an opaque parent if
        //   `active_redirect` is an absolute path rooted at `self.lowers[i].root`!).
        // - Upper metacopy regular file -> MUST find the lower data regular file.
        let has_abs_redirect = active_redirect
            .as_ref()
            .is_some_and(|r| r.as_str().starts_with('/'));
        let search_lowers = !upper_opaque
            && (!parent_opaque || has_abs_redirect)
            && match resolved_type {
                None => true,
                Some(FileType::Directory) => true,
                Some(FileType::Regular) => upper_metacopy,
                Some(_) => false,
            };

        let mut lower_meta: Option<LowerBacking> = None;
        let mut lower_children: AdmittedVec<LowerBacking> = AdmittedVec::new(HeapClass::Vfs);
        if search_lowers {
            let mut next_layer_min = 0usize;
            let mut redirect_hops = 0usize;

            while next_layer_min < self.lowers.len() {
                let mut redirected_further = false;
                if let Some(ref redir) = active_redirect {
                    if redir.as_str().starts_with('/') {
                        // Absolute redirect: walk `redir` from each remaining lower layer's root.
                        let mut found_abs_redirect: Option<(
                            usize,
                            AdmittedString,
                            Option<AdmittedString>,
                        )> = None;
                        for layer_idx in next_layer_min..self.lowers.len() {
                            let (found_opt, stop_deeper, mid_deeper_redir) = self
                                .lookup_lower_abs_in_layer(
                                    layer_idx,
                                    redir.as_str(),
                                    follow_redirects,
                                )?;
                            let lower_fs = &self.lowers.as_slice()[layer_idx].fs;
                            if let Some(child) = found_opt {
                                let st = child.stat()?;
                                match resolved_type {
                                    None => {
                                        resolved_type = Some(st.mode.file_type);
                                        let child_is_dir = st.mode.is_dir();
                                        let child_opaque = child_is_dir
                                            && is_opaque_dir_cfg(&self.config, lower_fs, &child);
                                        if child_is_dir {
                                            lower_children
                                                .try_push((
                                                    layer_idx,
                                                    Arc::clone(lower_fs),
                                                    Arc::clone(&child),
                                                ))
                                                .map_err(|_| FsError::NoMem)?;
                                            if child_opaque {
                                                break;
                                            }
                                            if follow_redirects {
                                                if let Some(next_r) = get_redirect_xattr_cfg(
                                                    &self.config,
                                                    lower_fs,
                                                    &child,
                                                )? {
                                                    if !stop_deeper
                                                        || next_r.as_str().starts_with('/')
                                                    {
                                                        found_abs_redirect = Some((
                                                            layer_idx + 1,
                                                            next_r,
                                                            mid_deeper_redir,
                                                        ));
                                                    }
                                                    break;
                                                }
                                            }
                                            if stop_deeper {
                                                break;
                                            }
                                            if let Some(mid_r) = mid_deeper_redir {
                                                found_abs_redirect =
                                                    Some((layer_idx + 1, mid_r, None));
                                                break;
                                            }
                                        } else if st.mode.file_type == FileType::Regular
                                            && is_metacopy_file_cfg(&self.config, lower_fs, &child)
                                        {
                                            if !self.config.metacopy {
                                                return Err(FsError::Io);
                                            }
                                            lower_meta = Some((
                                                layer_idx,
                                                Arc::clone(lower_fs),
                                                Arc::clone(&child),
                                            ));
                                            if follow_redirects {
                                                if let Some(next_r) = get_redirect_xattr_cfg(
                                                    &self.config,
                                                    lower_fs,
                                                    &child,
                                                )? {
                                                    if !stop_deeper
                                                        || next_r.as_str().starts_with('/')
                                                    {
                                                        found_abs_redirect = Some((
                                                            layer_idx + 1,
                                                            next_r,
                                                            mid_deeper_redir,
                                                        ));
                                                    }
                                                    break;
                                                }
                                            }
                                            if stop_deeper {
                                                break;
                                            }
                                            if let Some(mid_r) = mid_deeper_redir {
                                                found_abs_redirect =
                                                    Some((layer_idx + 1, mid_r, None));
                                                break;
                                            }
                                            continue;
                                        } else {
                                            lower_children
                                                .try_push((layer_idx, Arc::clone(lower_fs), child))
                                                .map_err(|_| FsError::NoMem)?;
                                            break;
                                        }
                                    }
                                    Some(FileType::Directory) => {
                                        if !st.mode.is_dir() {
                                            break;
                                        }
                                        let child_opaque =
                                            is_opaque_dir_cfg(&self.config, lower_fs, &child);
                                        lower_children
                                            .try_push((
                                                layer_idx,
                                                Arc::clone(lower_fs),
                                                Arc::clone(&child),
                                            ))
                                            .map_err(|_| FsError::NoMem)?;
                                        if child_opaque {
                                            break;
                                        }
                                        if follow_redirects {
                                            if let Some(next_r) = get_redirect_xattr_cfg(
                                                &self.config,
                                                lower_fs,
                                                &child,
                                            )? {
                                                if !stop_deeper || next_r.as_str().starts_with('/')
                                                {
                                                    found_abs_redirect = Some((
                                                        layer_idx + 1,
                                                        next_r,
                                                        mid_deeper_redir,
                                                    ));
                                                }
                                                break;
                                            }
                                        }
                                        if stop_deeper {
                                            break;
                                        }
                                        if let Some(mid_r) = mid_deeper_redir {
                                            found_abs_redirect = Some((layer_idx + 1, mid_r, None));
                                            break;
                                        }
                                    }
                                    Some(FileType::Regular)
                                        if upper_metacopy || lower_meta.is_some() =>
                                    {
                                        if st.mode.file_type != FileType::Regular {
                                            return Err(FsError::Io);
                                        }
                                        if is_metacopy_file_cfg(&self.config, lower_fs, &child) {
                                            if !self.config.metacopy {
                                                return Err(FsError::Io);
                                            }
                                            if follow_redirects {
                                                if let Some(next_r) = get_redirect_xattr_cfg(
                                                    &self.config,
                                                    lower_fs,
                                                    &child,
                                                )? {
                                                    if !stop_deeper
                                                        || next_r.as_str().starts_with('/')
                                                    {
                                                        found_abs_redirect = Some((
                                                            layer_idx + 1,
                                                            next_r,
                                                            mid_deeper_redir,
                                                        ));
                                                    }
                                                    break;
                                                }
                                            }
                                            if stop_deeper {
                                                break;
                                            }
                                            if let Some(mid_r) = mid_deeper_redir {
                                                found_abs_redirect =
                                                    Some((layer_idx + 1, mid_r, None));
                                                break;
                                            }
                                            continue;
                                        }
                                        lower_children
                                            .try_push((layer_idx, Arc::clone(lower_fs), child))
                                            .map_err(|_| FsError::NoMem)?;
                                        break;
                                    }
                                    Some(_) => break,
                                }
                            } else if stop_deeper {
                                break;
                            } else if let Some(mid_r) = mid_deeper_redir {
                                found_abs_redirect = Some((layer_idx + 1, mid_r, None));
                                break;
                            }
                        }
                        if let Some((next_idx, next_r, mid_base)) = found_abs_redirect {
                            redirect_hops += 1;
                            if redirect_hops > MAX_REDIRECT_HOPS {
                                return Err(FsError::SymlinkLoop);
                            }
                            if next_r.as_str().starts_with('/') {
                                active_redirect = Some(next_r);
                            } else {
                                // Relative redirect inside an absolute walk: replace final component
                                // relative to any intermediate redirected ancestor base or `redir`.
                                let base_path = mid_base
                                    .as_ref()
                                    .map(|m| m.as_str())
                                    .unwrap_or(redir.as_str());
                                let parent_prefix =
                                    base_path.rsplit_once('/').map(|(p, _)| p).unwrap_or("");
                                let mut combined = AdmittedString::new(HeapClass::Vfs);
                                combined
                                    .try_push_str(parent_prefix)
                                    .map_err(|_| FsError::NoMem)?;
                                combined.try_push_str("/").map_err(|_| FsError::NoMem)?;
                                combined
                                    .try_push_str(next_r.as_str())
                                    .map_err(|_| FsError::NoMem)?;
                                let _ = validate_redirect_path(combined.as_str())?;
                                active_redirect = Some(combined);
                            }
                            next_layer_min = next_idx;
                            redirected_further = true;
                        }
                        if !redirected_further {
                            break;
                        }
                        continue;
                    }
                }

                // Relative lookup (either `name` or relative `active_redirect`) inside `parent_lowers`.
                let lookup_name = active_redirect.as_ref().map(|r| r.as_str()).unwrap_or(name);
                let mut found_next_redirect: Option<(usize, AdmittedString)> = None;
                for (layer_idx, lower_fs, lower_dir) in parent_lowers.as_slice() {
                    if *layer_idx < next_layer_min {
                        continue;
                    }
                    match lower_fs.lookup(lower_dir, lookup_name) {
                        Ok(child) => {
                            if is_whiteout_inode(&child) {
                                break;
                            }
                            let st = child.stat()?;
                            match resolved_type {
                                None => {
                                    resolved_type = Some(st.mode.file_type);
                                    let child_is_dir = st.mode.is_dir();
                                    let child_opaque = child_is_dir
                                        && is_opaque_dir_cfg(&self.config, lower_fs, &child);
                                    if child_is_dir {
                                        lower_children
                                            .try_push((
                                                *layer_idx,
                                                Arc::clone(lower_fs),
                                                Arc::clone(&child),
                                            ))
                                            .map_err(|_| FsError::NoMem)?;
                                        if child_opaque {
                                            break;
                                        }
                                        if follow_redirects {
                                            if let Some(next_r) = get_redirect_xattr_cfg(
                                                &self.config,
                                                lower_fs,
                                                &child,
                                            )? {
                                                found_next_redirect =
                                                    Some((*layer_idx + 1, next_r));
                                                break;
                                            }
                                        }
                                    } else if st.mode.file_type == FileType::Regular
                                        && is_metacopy_file_cfg(&self.config, lower_fs, &child)
                                    {
                                        if !self.config.metacopy {
                                            return Err(FsError::Io);
                                        }
                                        // Preserve topmost lower metacopy inode for metadata (`stat`/copy-up)
                                        // while continuing deeper lowers for the non-metacopy data backing.
                                        lower_meta = Some((
                                            *layer_idx,
                                            Arc::clone(lower_fs),
                                            Arc::clone(&child),
                                        ));
                                        if follow_redirects {
                                            if let Some(next_r) = get_redirect_xattr_cfg(
                                                &self.config,
                                                lower_fs,
                                                &child,
                                            )? {
                                                found_next_redirect =
                                                    Some((*layer_idx + 1, next_r));
                                                break;
                                            }
                                        }
                                        continue;
                                    } else {
                                        lower_children
                                            .try_push((*layer_idx, Arc::clone(lower_fs), child))
                                            .map_err(|_| FsError::NoMem)?;
                                        break;
                                    }
                                }
                                Some(FileType::Directory) => {
                                    if !st.mode.is_dir() {
                                        // Higher directory shadows lower non-directory.
                                        break;
                                    }
                                    let child_opaque =
                                        is_opaque_dir_cfg(&self.config, lower_fs, &child);
                                    lower_children
                                        .try_push((
                                            *layer_idx,
                                            Arc::clone(lower_fs),
                                            Arc::clone(&child),
                                        ))
                                        .map_err(|_| FsError::NoMem)?;
                                    if child_opaque {
                                        break;
                                    }
                                    if follow_redirects {
                                        if let Some(next_r) =
                                            get_redirect_xattr_cfg(&self.config, lower_fs, &child)?
                                        {
                                            found_next_redirect = Some((*layer_idx + 1, next_r));
                                            break;
                                        }
                                    }
                                }
                                Some(FileType::Regular)
                                    if upper_metacopy || lower_meta.is_some() =>
                                {
                                    if st.mode.file_type != FileType::Regular {
                                        return Err(FsError::Io);
                                    }
                                    if is_metacopy_file_cfg(&self.config, lower_fs, &child) {
                                        if !self.config.metacopy {
                                            return Err(FsError::Io);
                                        }
                                        if follow_redirects {
                                            if let Some(next_r) = get_redirect_xattr_cfg(
                                                &self.config,
                                                lower_fs,
                                                &child,
                                            )? {
                                                found_next_redirect =
                                                    Some((*layer_idx + 1, next_r));
                                                break;
                                            }
                                        }
                                        continue;
                                    }
                                    lower_children
                                        .try_push((*layer_idx, Arc::clone(lower_fs), child))
                                        .map_err(|_| FsError::NoMem)?;
                                    break;
                                }
                                Some(_) => break,
                            }
                        }
                        Err(FsError::NotFound) => continue,
                        Err(e) => return Err(e),
                    }
                }
                if let Some((next_idx, next_r)) = found_next_redirect {
                    redirect_hops += 1;
                    if redirect_hops > MAX_REDIRECT_HOPS {
                        return Err(FsError::SymlinkLoop);
                    }
                    active_redirect = Some(next_r);
                    next_layer_min = next_idx;
                    redirected_further = true;
                }
                if !redirected_further {
                    break;
                }
            }
        }

        let file_type = resolved_type.ok_or(FsError::NotFound)?;

        // Fail closed if a metacopy regular file (upper or stacked lower) failed to resolve
        // a non-metacopy lower data inode.
        if (upper_metacopy || lower_meta.is_some()) && lower_children.is_empty() {
            return Err(FsError::Io);
        }
        if upper_child.is_none() && lower_children.is_empty() {
            return Err(FsError::Io);
        }

        // Determine canonical persistent overlay inode number from the primary metadata backing
        // (`upper` -> `lower_meta` -> `lower_children[0]`), matching `collect_merged_entries`.
        let (primary_fs_id, primary_ino) =
            if let (Some(ref up_layer), Some(ref up_child)) = (&self.upper, &upper_child) {
                (up_layer.fs.fs_id(), up_child.ino())
            } else if let Some((_, ref meta_fs, ref meta_child)) = lower_meta {
                (meta_fs.fs_id(), meta_child.ino())
            } else if let Some((_, ref low_fs, ref low_child)) = lower_children.as_slice().first() {
                (low_fs.fs_id(), low_child.ino())
            } else {
                return Err(FsError::NotFound);
            };
        let ino = self.resolve_or_alloc_ino(primary_fs_id, primary_ino)?;

        let upper_ino_opt = (file_type != FileType::Directory)
            .then(|| upper_child.as_ref().map(|u| u.ino()))
            .flatten();
        let owned_name = try_vfs_string(name)?;
        let cache_key = try_vfs_string(name)?;

        let child_node = if let Some(existing) = upper_ino_opt.and_then(|u| self.get_live_upper(u))
        {
            existing
        } else {
            let candidate = self.alloc_inode(
                ino,
                Some((Arc::clone(parent_arc), owned_name)),
                file_type,
                upper_child,
                lower_meta,
                lower_children,
                upper_opaque,
                upper_metacopy,
            )?;
            if let Some(upper_ino) = upper_ino_opt {
                self.register_or_get_live_upper(upper_ino, candidate)?
            } else {
                candidate
            }
        };

        // If this shared hardlink `OverlayInode` had its cached parent edge
        // cleared when another alias was unlinked, refresh it to this entry
        // ONLY if the upper directory entry still resolves to `upper_ino`
        // (preventing a lookup/unlink race from restoring a stale parent edge).
        if let Some(upper_ino) = upper_ino_opt {
            let entry_still_matches =
                parent_upper
                    .as_ref()
                    .zip(self.upper.as_ref())
                    .is_some_and(|(udir, ulayer)| {
                        ulayer
                            .fs
                            .lookup(udir, name)
                            .is_ok_and(|cur| cur.ino() == upper_ino)
                    });
            if entry_still_matches {
                let mut cguard = child_node.inner.write();
                if cguard.parent.is_none() {
                    cguard.parent = Some((Arc::clone(parent_arc), try_vfs_string(name)?));
                }
            }
        }

        // Re-check under write lock in case of a concurrent lookup race.
        let mut guard = parent_node.inner.write();
        if let Some(existing) = guard.children.get(name).and_then(Weak::upgrade) {
            return Ok(existing);
        }
        guard
            .children
            .try_insert(cache_key, Arc::downgrade(&child_node))
            .map_err(|_| FsError::NoMem)?;
        Ok(child_node)
    }

    /// Iteratively ensure `dir_node` (and all of its ancestor directories up to root)
    /// exist in `upperdir`, creating missing upper directories top-down with matching
    /// metadata and rolling back cleanly on any `setattr` or `alias_ino` failure.
    fn ensure_upper_dir(
        &self,
        dir_node: &OverlayInode,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        let upper_layer = self.upper_layer()?;
        if let Some(existing) = dir_node.inner.read().upper.clone() {
            return Ok(existing);
        }
        if dir_node.file_type != FileType::Directory {
            return Err(FsError::NotDir);
        }

        // Walk up the strong parent chain iteratively until we hit a directory that
        // already has an upper backing inode (root always does on a writable mount).
        let mut missing: AdmittedVec<(Arc<OverlayInode>, Arc<OverlayInode>, EntryName)> =
            AdmittedVec::new(HeapClass::Vfs);
        let mut cur = dir_node.upgrade_self()?;
        let mut base_upper: Option<Arc<dyn Inode>> = None;

        for _ in 0..MAX_ANCESTRY_WALK {
            let (maybe_upper, maybe_parent) = {
                let guard = cur.inner.read();
                let up = guard.upper.clone();
                let parent = if up.is_none() {
                    match guard.parent.as_ref() {
                        Some((p, n)) => Some((Arc::clone(p), try_vfs_string(n.as_str())?)),
                        None => return Err(FsError::NotFound),
                    }
                } else {
                    None
                };
                (up, parent)
            };
            if let Some(up) = maybe_upper {
                base_upper = Some(up);
                break;
            }
            let (parent_arc, entry_name) = maybe_parent.ok_or(FsError::NotFound)?;
            missing
                .try_push((Arc::clone(&parent_arc), cur, entry_name))
                .map_err(|_| FsError::NoMem)?;
            cur = parent_arc;
        }
        let mut parent_upper = base_upper.ok_or(FsError::SymlinkLoop)?;

        // Create missing upper directories top-down.
        for (parent_node_arc, node_arc, entry_name) in missing.into_iter().rev() {
            let name = entry_name.as_str();
            if let Some(existing) = node_arc.inner.read().upper.clone() {
                parent_upper = existing;
                continue;
            }
            // Guard `parent_node_arc.dir_gen` across creating the upper child
            // directory and installing `alias_ino` so concurrent scanners of
            // ancestor directories never pin an unaliased backing `d_ino`.
            let _ancestor_dir_guard = DirMutationGuard::enter_dir(self, &parent_node_arc);

            // Snapshot lower inode without holding `node_arc.inner` across `stat()`.
            let lower_inode = {
                let guard = node_arc.inner.read();
                guard
                    .lowers
                    .as_slice()
                    .first()
                    .map(|(_, _, ino)| Arc::clone(ino))
                    .ok_or(FsError::NotFound)?
            };
            let lower_stat = lower_inode.stat()?;

            let (created_upper, newly_created, replaced_whiteout) =
                match upper_layer.fs.lookup(&parent_upper, name) {
                    Ok(existing) => {
                        if is_whiteout_inode(&existing) {
                            let dir_attr = self.copy_up_setattr(&lower_stat, true)?;
                            upper_layer.fs.unlink(
                                &parent_upper,
                                name,
                                existing.ino(),
                                Some(false),
                                context,
                            )?;
                            match upper_layer.fs.create(
                                &parent_upper,
                                name,
                                FileMode::directory(lower_stat.mode.perm),
                                context,
                            ) {
                                Ok(dir) => {
                                    if let Err(e) = dir.setattr(&dir_attr, context) {
                                        let _ = upper_layer.fs.unlink(
                                            &parent_upper,
                                            name,
                                            dir.ino(),
                                            Some(true),
                                            context,
                                        );
                                        let _ = self.create_whiteout(&parent_upper, name, context);
                                        return Err(e);
                                    }
                                    (dir, true, true)
                                }
                                Err(e) => {
                                    let _ = self.create_whiteout(&parent_upper, name, context);
                                    return Err(e);
                                }
                            }
                        } else {
                            (existing, false, false)
                        }
                    }
                    Err(FsError::NotFound) => {
                        let dir_attr = self.copy_up_setattr(&lower_stat, true)?;
                        let dir = upper_layer.fs.create(
                            &parent_upper,
                            name,
                            FileMode::directory(lower_stat.mode.perm),
                            context,
                        )?;
                        if let Err(e) = dir.setattr(&dir_attr, context) {
                            let _ = upper_layer.fs.unlink(
                                &parent_upper,
                                name,
                                dir.ino(),
                                Some(true),
                                context,
                            );
                            return Err(e);
                        }
                        (dir, true, false)
                    }
                    Err(e) => return Err(e),
                };

            if let Err(e) =
                self.alias_ino(upper_layer.fs.fs_id(), created_upper.ino(), node_arc.ino)
            {
                if newly_created {
                    let _ = upper_layer.fs.unlink(
                        &parent_upper,
                        name,
                        created_upper.ino(),
                        Some(true),
                        context,
                    );
                    if replaced_whiteout {
                        let _ = self.create_whiteout(&parent_upper, name, context);
                    }
                }
                return Err(e);
            }

            let mut guard = node_arc.inner.write();
            if let Some(existing) = guard.upper.clone() {
                parent_upper = existing;
            } else {
                guard.upper = Some(Arc::clone(&created_upper));
                parent_upper = created_upper;
            }
        }

        Ok(parent_upper)
    }

    /// Stage a 0-byte upper regular file with the lower layer's metadata (preserving
    /// stacked `lower_meta` when present) and atomically rename it into `upperdir`.
    ///
    /// - When `mark_metacopy` is `true`, marks `trusted.overlay.metacopy` so data reads
    ///   continue to use `lowers[0]` until lazy data copy-up.
    /// - When `mark_metacopy` is `false` (used by `truncate(0)` / `open(O_TRUNC)` on a
    ///   pure-lower regular file), creates a real 0-byte non-metacopy upper file without
    ///   copying any lower data bytes.
    fn copy_up_empty_regular_with_context(
        &self,
        node: &OverlayInode,
        mark_metacopy: bool,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        {
            let guard = node.inner.read();
            if let Some(existing) = guard.upper.clone() {
                if mark_metacopy || !guard.metacopy {
                    return Ok(existing);
                }
                drop(guard);
                return self.copy_up_data_with_context(node, true, context);
            }
        }
        if node.file_type != FileType::Regular {
            return self.copy_up_full_with_context(node, context);
        }
        if mark_metacopy && !self.config.metacopy {
            return self.copy_up_full_with_context(node, context);
        }

        let upper_layer = self.upper_layer()?;
        let work_layer = self.work_layer()?;

        let (parent_arc, name, lower_meta_inode) = {
            let guard = node.inner.read();
            if let Some(existing) = guard.upper.clone() {
                if mark_metacopy || !guard.metacopy {
                    return Ok(existing);
                }
                drop(guard);
                return self.copy_up_data_with_context(node, true, context);
            }
            let (parent_strong, ref entry_name) = guard.parent.as_ref().ok_or(FsError::NotFound)?;
            let owned = try_vfs_string(entry_name.as_str())?;
            let meta_lower = guard
                .lower_meta
                .as_ref()
                .or_else(|| guard.lowers.as_slice().first())
                .map(|(_, _, ino)| Arc::clone(ino))
                .ok_or(FsError::NotFound)?;
            (Arc::clone(parent_strong), owned, meta_lower)
        };

        let lower_stat = lower_meta_inode.stat()?;
        if lower_stat.mode.file_type != FileType::Regular {
            return self.copy_up_full_with_context(node, context);
        }
        self.ensure_mounter_can_read_lower(&lower_stat)?;
        let staged_attr = self.copy_up_setattr(&lower_stat, true)?;

        let parent_upper = self.ensure_upper_dir(&parent_arc, context)?;
        let entry_name = name.as_str();

        // Stage a 0-byte upper regular file in `workdir` with lower's metadata (and
        // optional `trusted.overlay.metacopy`), then atomically rename into `upperdir`.
        let seq = self.alloc_work_seq()?;
        let tmp_prefix = if mark_metacopy {
            ".metacopy-"
        } else {
            ".trunc-"
        };
        let tmp_name = try_work_tmp_name(tmp_prefix, seq)?;

        let staged = work_layer.fs.create(
            &work_layer.root,
            tmp_name.as_str(),
            FileMode::regular(lower_stat.mode.perm),
            context,
        )?;
        if let Err(e) = staged.setattr(&staged_attr, context) {
            let _ = work_layer.fs.unlink(
                &work_layer.root,
                tmp_name.as_str(),
                staged.ino(),
                Some(false),
                context,
            );
            return Err(e);
        }
        if mark_metacopy {
            if let Err(e) = mark_file_metacopy_cfg(&self.config, &upper_layer.fs, &staged) {
                let _ = work_layer.fs.unlink(
                    &work_layer.root,
                    tmp_name.as_str(),
                    staged.ino(),
                    Some(false),
                    context,
                );
                return Err(e);
            }
        }
        if let Err(e) = self.alias_ino(upper_layer.fs.fs_id(), staged.ino(), node.ino) {
            if mark_metacopy {
                clear_file_metacopy_cfg(&self.config, &upper_layer.fs, &staged);
            }
            let _ = work_layer.fs.unlink(
                &work_layer.root,
                tmp_name.as_str(),
                staged.ino(),
                Some(false),
                context,
            );
            return Err(e);
        }
        let existing_dest_ino = upper_layer
            .fs
            .lookup(&parent_upper, entry_name)
            .ok()
            .map(|i| i.ino());
        if let Err(e) = upper_layer.fs.rename(
            &work_layer.root,
            tmp_name.as_str(),
            &parent_upper,
            entry_name,
            false,
            staged.ino(),
            existing_dest_ino,
            context,
        ) {
            self.forget_ino(upper_layer.fs.fs_id(), staged.ino());
            if mark_metacopy {
                clear_file_metacopy_cfg(&self.config, &upper_layer.fs, &staged);
            }
            let _ = work_layer.fs.unlink(
                &work_layer.root,
                tmp_name.as_str(),
                staged.ino(),
                Some(false),
                context,
            );
            return Err(e);
        }

        let mut guard = node.inner.write();
        guard.upper = Some(Arc::clone(&staged));
        guard.metacopy = mark_metacopy;
        drop(guard);
        let _ = self.bind_live_upper(staged.ino(), node);
        Ok(staged)
    }

    /// Perform metadata-only copy-up of a lower regular file when `metacopy=on`,
    /// creating a 0-byte upper inode with matching metadata and `trusted.overlay.metacopy`
    /// while keeping file data in `lowers[0]` until the first write/truncate.
    fn copy_up_meta_with_context(
        &self,
        node: &OverlayInode,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        self.copy_up_empty_regular_with_context(node, true, context)
    }

    /// Ensure `node` has a complete (non-metacopy) data-bearing upper inode.
    ///
    /// - If `upper` is absent and `truncate_to_zero` is true for a regular file, stages a
    ///   0-byte non-metacopy upper file without copying lower data bytes.
    /// - If `upper` is absent otherwise, performs full copy-up from `lowers[0]`.
    /// - If `upper` is a metadata-only copy-up (`metacopy == true`), lazily copies
    ///   data from `lowers[0]` into `upper` (unless `truncate_to_zero` is true),
    ///   restores upper's metadata, and clears `metacopy` + `redirect` xattrs.
    fn copy_up_data_with_context(
        &self,
        node: &OverlayInode,
        truncate_to_zero: bool,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        let (existing_upper, is_metacopy, lower_opt) = {
            let guard = node.inner.read();
            (
                guard.upper.clone(),
                guard.metacopy,
                guard
                    .lowers
                    .as_slice()
                    .first()
                    .map(|(_, _, ino)| Arc::clone(ino)),
            )
        };
        let Some(upper_inode) = existing_upper else {
            if truncate_to_zero && node.file_type == FileType::Regular {
                return self.copy_up_empty_regular_with_context(node, false, context);
            }
            return self.copy_up_full_with_context(node, context);
        };
        if !is_metacopy {
            return Ok(upper_inode);
        }

        let upper_layer = self.upper_layer()?;
        // Re-check backing `metacopy` xattr under `topology::write()`: a
        // pre-existing hardlinked metacopy upper can have multiple `OverlayInode`
        // aliases; if another live alias (`nlink > 0`) already finalized data
        // copy-up, never truncate or overwrite its subsequent writes.
        if !is_metacopy_file_cfg(&self.config, &upper_layer.fs, &upper_inode)
            && upper_inode.stat().is_ok_and(|s| s.nlink > 0)
        {
            let mut guard = node.inner.write();
            guard.metacopy = false;
            return Ok(upper_inode);
        }
        let upper_stat = upper_inode.stat()?;

        let upper_key = (upper_layer.fs.fs_id(), upper_inode.ino());
        if truncate_to_zero {
            upper_inode.truncate(0)?;
            clear_file_metacopy_cfg(&self.config, &upper_layer.fs, &upper_inode);
            clear_redirect_xattr_cfg(&self.config, &upper_layer.fs, &upper_inode);
            let _ = self.metacopy_promos.lock().remove(&upper_key);
            let mut guard = node.inner.write();
            guard.metacopy = false;
            return Ok(upper_inode);
        }

        // Never truncate or overwrite an upper inode owned by an active
        // unlocked metacopy promotion (shared across all hardlink aliases):
        // yield with `Again` so the caller drops `topology::write()` and
        // synchronizes via `prepare_io_copy_up_unlocked`.
        if self.metacopy_promos.lock().contains_key(&upper_key) {
            return Err(FsError::Again);
        }

        let lower_inode = lower_opt.ok_or(FsError::Io)?;
        let lower_data_stat = lower_inode.stat()?;
        self.ensure_mounter_can_read_lower(&lower_data_stat)?;
        // Route block-IO-throttled data copy-up to unlocked copy-up so `io.max`
        // admission, refunds, and `io.stat` settlement never execute under
        // `topology::write()`, regardless of the initial `stat()` size (which
        // may be zero for stacked metadata or race with concurrent growth).
        if crate::traits::inode_is_block_io_throttled_dyn(
            &*lower_inode,
            kernel_core::cgroup::IoDirection::Read,
        ) || crate::traits::inode_is_block_io_throttled_dyn(
            &*upper_inode,
            kernel_core::cgroup::IoDirection::Write,
        ) {
            return Err(FsError::Again);
        }
        let lower_size = lower_data_stat.size;
        upper_inode.truncate(0)?;

        let copy_res = copy_file_data_sparse(&*lower_inode, &*upper_inode, lower_size, false);

        let restore_attr = SetAttr {
            mode: Some(upper_stat.mode.perm),
            uid: Some(upper_stat.uid),
            gid: Some(upper_stat.gid),
            atime: Some(upper_stat.atime),
            mtime: Some(upper_stat.mtime),
            clear_setid: false,
        };
        if let Err(e) = copy_res {
            let _ = upper_inode.truncate(0);
            let _ = upper_inode.setattr(&restore_attr, context);
            return Err(e);
        }
        if let Err(e) = upper_inode.setattr(&restore_attr, context) {
            let _ = upper_inode.truncate(0);
            return Err(e);
        }

        // Data copy-up succeeded: clear `metacopy` and `redirect` xattrs atomically
        // after data + metadata are complete so readers see consistent upper bytes.
        clear_file_metacopy_cfg(&self.config, &upper_layer.fs, &upper_inode);
        clear_redirect_xattr_cfg(&self.config, &upper_layer.fs, &upper_inode);
        let mut guard = node.inner.write();
        guard.metacopy = false;
        Ok(upper_inode)
    }

    /// Perform full data+metadata copy-up of `node` from its topmost lower layer into
    /// `upperdir`, returning the upper backing inode.
    ///
    /// For regular files, symlinks, FIFOs, and sockets, stages the copied object
    /// in `workdir` before atomically renaming it into `upperdir` so a partially
    /// copied entry is never visible.
    fn copy_up_full_with_context(
        &self,
        node: &OverlayInode,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        {
            let guard = node.inner.read();
            if let Some(ref existing) = guard.upper {
                if !guard.metacopy {
                    return Ok(Arc::clone(existing));
                }
            }
        }
        if node.inner.read().metacopy {
            return self.copy_up_data_with_context(node, false, context);
        }
        if node.file_type == FileType::Directory {
            return self.ensure_upper_dir(node, context);
        }

        let upper_layer = self.upper_layer()?;
        let work_layer = self.work_layer()?;

        let (parent_arc, name, lower_inode, lower_meta_inode) = {
            let guard = node.inner.read();
            if let Some(existing) = guard.upper.clone() {
                if !guard.metacopy {
                    return Ok(existing);
                }
            }
            let (parent_strong, ref entry_name) = guard.parent.as_ref().ok_or(FsError::NotFound)?;
            let owned = try_vfs_string(entry_name.as_str())?;
            let lower = guard
                .lowers
                .as_slice()
                .first()
                .map(|(_, _, ino)| Arc::clone(ino))
                .ok_or(FsError::NotFound)?;
            let meta_lower = guard
                .lower_meta
                .as_ref()
                .map(|(_, _, ino)| Arc::clone(ino))
                .unwrap_or_else(|| Arc::clone(&lower));
            (Arc::clone(parent_strong), owned, lower, meta_lower)
        };

        let lower_stat = lower_meta_inode.stat()?;
        if matches!(
            lower_stat.mode.file_type,
            FileType::CharDevice | FileType::BlockDevice
        ) {
            return Err(FsError::NotSupported);
        }
        self.ensure_mounter_can_read_lower(&lower_stat)?;
        let data_size = if !Arc::ptr_eq(&lower_inode, &lower_meta_inode) {
            let data_stat = lower_inode.stat()?;
            self.ensure_mounter_can_read_lower(&data_stat)?;
            data_stat.size
        } else {
            lower_stat.size
        };
        let include_mode = lower_stat.mode.file_type != FileType::Symlink;
        let staged_attr = self.copy_up_setattr(&lower_stat, include_mode)?;

        let parent_upper = self.ensure_upper_dir(&parent_arc, context)?;
        let entry_name = name.as_str();

        let upper_inode: Arc<dyn Inode> = match lower_stat.mode.file_type {
            FileType::Regular => {
                // Route block-IO-throttled regular-file copy-up to unlocked
                // copy-up so `io.max` admission and settlement never execute
                // under `topology::write()`, even when `lower_meta_inode` is a
                // 0-byte stacked metacopy pointing to a non-empty lower data
                // inode or when the lower file grows concurrently.
                if crate::traits::inode_is_block_io_throttled_dyn(
                    &*lower_inode,
                    kernel_core::cgroup::IoDirection::Read,
                ) || crate::traits::inode_is_block_io_throttled_dyn(
                    &*work_layer.root,
                    kernel_core::cgroup::IoDirection::Write,
                ) {
                    return Err(FsError::Again);
                }
                // Stage in `workdir` under a unique temporary name.
                let seq = self.alloc_work_seq()?;
                let tmp_name = try_work_tmp_name(".copyup-", seq)?;

                let staged = work_layer.fs.create(
                    &work_layer.root,
                    tmp_name.as_str(),
                    FileMode::regular(lower_stat.mode.perm),
                    context,
                )?;

                let copy_res = copy_file_data_sparse(&*lower_inode, &*staged, data_size, false);
                if let Err(e) = copy_res {
                    let _ = work_layer.fs.unlink(
                        &work_layer.root,
                        tmp_name.as_str(),
                        staged.ino(),
                        Some(false),
                        context,
                    );
                    return Err(e);
                }

                // Preserve mode, owner, and timestamps on the staged copy before publishing
                // (stripping setid and rejecting unmapped ownership for unprivileged userns mounts).
                if let Err(e) = staged.setattr(&staged_attr, context) {
                    let _ = work_layer.fs.unlink(
                        &work_layer.root,
                        tmp_name.as_str(),
                        staged.ino(),
                        Some(false),
                        context,
                    );
                    return Err(e);
                }

                // Pre-register the inode alias before publishing into `upperdir`.
                if let Err(e) = self.alias_ino(upper_layer.fs.fs_id(), staged.ino(), node.ino) {
                    let _ = work_layer.fs.unlink(
                        &work_layer.root,
                        tmp_name.as_str(),
                        staged.ino(),
                        Some(false),
                        context,
                    );
                    return Err(e);
                }

                // Atomically move from `workdir` into `parent_upper/entry_name`.
                let existing_dest_ino = upper_layer
                    .fs
                    .lookup(&parent_upper, entry_name)
                    .ok()
                    .map(|i| i.ino());
                if let Err(e) = upper_layer.fs.rename(
                    &work_layer.root,
                    tmp_name.as_str(),
                    &parent_upper,
                    entry_name,
                    false,
                    staged.ino(),
                    existing_dest_ino,
                    context,
                ) {
                    self.forget_ino(upper_layer.fs.fs_id(), staged.ino());
                    let _ = work_layer.fs.unlink(
                        &work_layer.root,
                        tmp_name.as_str(),
                        staged.ino(),
                        Some(false),
                        context,
                    );
                    return Err(e);
                }
                staged
            }
            FileType::Symlink => {
                let mut target_buf = AdmittedVec::<u8>::try_zeroed(HeapClass::Vfs, 4096)
                    .map_err(|_| FsError::NoMem)?;
                let len = lower_inode.read_at(0, target_buf.as_mut_slice())?;
                let target = core::str::from_utf8(&target_buf.as_slice()[..len])
                    .map_err(|_| FsError::Invalid)?;

                // Stage symlink in `workdir` and atomically rename into `upperdir`.
                let seq = self.alloc_work_seq()?;
                let tmp_name = try_work_tmp_name(".copyup-", seq)?;

                let staged =
                    work_layer
                        .fs
                        .symlink(&work_layer.root, tmp_name.as_str(), target, context)?;
                if let Err(e) = staged.setattr(&staged_attr, context) {
                    let _ = work_layer.fs.unlink(
                        &work_layer.root,
                        tmp_name.as_str(),
                        staged.ino(),
                        Some(false),
                        context,
                    );
                    return Err(e);
                }
                if let Err(e) = self.alias_ino(upper_layer.fs.fs_id(), staged.ino(), node.ino) {
                    let _ = work_layer.fs.unlink(
                        &work_layer.root,
                        tmp_name.as_str(),
                        staged.ino(),
                        Some(false),
                        context,
                    );
                    return Err(e);
                }
                let existing_dest_ino = upper_layer
                    .fs
                    .lookup(&parent_upper, entry_name)
                    .ok()
                    .map(|i| i.ino());
                if let Err(e) = upper_layer.fs.rename(
                    &work_layer.root,
                    tmp_name.as_str(),
                    &parent_upper,
                    entry_name,
                    false,
                    staged.ino(),
                    existing_dest_ino,
                    context,
                ) {
                    self.forget_ino(upper_layer.fs.fs_id(), staged.ino());
                    let _ = work_layer.fs.unlink(
                        &work_layer.root,
                        tmp_name.as_str(),
                        staged.ino(),
                        Some(false),
                        context,
                    );
                    return Err(e);
                }
                staged
            }
            other @ (FileType::Fifo | FileType::Socket) => {
                // Stage special node in `workdir`, apply metadata, and rename atomically.
                let seq = self.alloc_work_seq()?;
                let tmp_name = try_work_tmp_name(".copyup-", seq)?;

                let staged = work_layer.fs.create(
                    &work_layer.root,
                    tmp_name.as_str(),
                    FileMode::new(other, lower_stat.mode.perm),
                    context,
                )?;
                if let Err(e) = staged.setattr(&staged_attr, context) {
                    let _ = work_layer.fs.unlink(
                        &work_layer.root,
                        tmp_name.as_str(),
                        staged.ino(),
                        Some(false),
                        context,
                    );
                    return Err(e);
                }
                if let Err(e) = self.alias_ino(upper_layer.fs.fs_id(), staged.ino(), node.ino) {
                    let _ = work_layer.fs.unlink(
                        &work_layer.root,
                        tmp_name.as_str(),
                        staged.ino(),
                        Some(false),
                        context,
                    );
                    return Err(e);
                }
                let existing_dest_ino = upper_layer
                    .fs
                    .lookup(&parent_upper, entry_name)
                    .ok()
                    .map(|i| i.ino());
                if let Err(e) = upper_layer.fs.rename(
                    &work_layer.root,
                    tmp_name.as_str(),
                    &parent_upper,
                    entry_name,
                    false,
                    staged.ino(),
                    existing_dest_ino,
                    context,
                ) {
                    self.forget_ino(upper_layer.fs.fs_id(), staged.ino());
                    let _ = work_layer.fs.unlink(
                        &work_layer.root,
                        tmp_name.as_str(),
                        staged.ino(),
                        Some(false),
                        context,
                    );
                    return Err(e);
                }
                staged
            }
            FileType::Directory | FileType::CharDevice | FileType::BlockDevice => {
                return Err(FsError::NotSupported);
            }
        };

        let mut guard = node.inner.write();
        guard.upper = Some(Arc::clone(&upper_inode));
        guard.metacopy = false;
        drop(guard);
        let _ = self.bind_live_upper(upper_inode.ino(), node);
        Ok(upper_inode)
    }

    /// Finalize a live multi-link or parentless metacopy upper inode in place
    /// under `topology::write()` using the already-staged `workdir` copy so a
    /// potentially blocking lower layer is never re-read under `topology::write()`.
    ///
    /// On `FsError::Again` (non-blocking `io.max` throttle under `topology::write()`),
    /// keeps `staged` intact in `workdir` so `copy_up_data_standalone` can drop
    /// `topology::write()` and finish chunk-by-chunk with blocking `io.max` admission
    /// outside all spinlocks.
    fn finalize_metacopy_from_staged(
        &self,
        node: &OverlayInode,
        cur_upper: &Arc<dyn Inode>,
        staged: &Arc<dyn Inode>,
        tmp_name: &str,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        let upper_layer = self.upper_layer()?;
        let work_layer = self.work_layer()?;
        let staged_ino = staged.ino();
        let unlink_staged = |ctx: &MutationContext<'_>| {
            crate::xattr::purge_inode_xattrs(upper_layer.fs.fs_id(), staged_ino);
            let _ = work_layer
                .fs
                .unlink(&work_layer.root, tmp_name, staged_ino, Some(false), ctx);
        };
        if !is_metacopy_file_cfg(&self.config, &upper_layer.fs, cur_upper) {
            unlink_staged(context);
            let mut guard = node.inner.write();
            guard.metacopy = false;
            return Ok(Arc::clone(cur_upper));
        }
        let upper_stat = match cur_upper.stat() {
            Ok(s) => s,
            Err(e) => {
                unlink_staged(context);
                return Err(e);
            }
        };
        let upper_key = (upper_layer.fs.fs_id(), cur_upper.ino());
        if self.metacopy_promos.lock().contains_key(&upper_key) {
            return Err(FsError::Again);
        }
        // Route block-IO-throttled layers directly to `finalize_metacopy_from_staged_unlocked`
        // so `io.max` admission, refunds, and `io.stat` settlement never execute under
        // `topology::write()`.
        if crate::traits::inode_is_block_io_throttled_dyn(
            &**staged,
            kernel_core::cgroup::IoDirection::Read,
        ) || crate::traits::inode_is_block_io_throttled_dyn(
            &**cur_upper,
            kernel_core::cgroup::IoDirection::Write,
        ) {
            return Err(FsError::Again);
        }
        let staged_size = match staged.stat() {
            Ok(st) => st.size,
            Err(e) => {
                unlink_staged(context);
                return Err(e);
            }
        };
        let restore_attr = SetAttr {
            mode: Some(upper_stat.mode.perm),
            uid: Some(upper_stat.uid),
            gid: Some(upper_stat.gid),
            atime: Some(upper_stat.atime),
            mtime: Some(upper_stat.mtime),
            clear_setid: false,
        };
        if let Err(e) = cur_upper.truncate(0) {
            unlink_staged(context);
            return Err(e);
        }
        let copy_res = copy_file_data_sparse_exact(&**staged, &**cur_upper, staged_size, false);
        if matches!(copy_res, Err(FsError::Again)) {
            let _ = cur_upper.truncate(0);
            let _ = cur_upper.setattr(&restore_attr, context);
            return Err(FsError::Again);
        }
        unlink_staged(context);
        if let Err(e) = copy_res {
            let _ = cur_upper.truncate(0);
            let _ = cur_upper.setattr(&restore_attr, context);
            return Err(e);
        }
        if let Err(e) = cur_upper.setattr(&restore_attr, context) {
            let _ = cur_upper.truncate(0);
            return Err(e);
        }
        clear_file_metacopy_cfg(&self.config, &upper_layer.fs, cur_upper);
        clear_redirect_xattr_cfg(&self.config, &upper_layer.fs, cur_upper);
        let mut guard = node.inner.write();
        guard.metacopy = false;
        Ok(Arc::clone(cur_upper))
    }

    /// Fallback for `finalize_metacopy_from_staged` when `io.max` throttles under
    /// `topology::write()`: performs blocking killable `io.max` admission OUTSIDE
    /// `topology::write()` per sparse data run, holding `topology::write()` only
    /// briefly to claim transaction ownership, write already-admitted runs, and
    /// atomically clear metacopy while preserving concurrent `setattr` updates
    /// and never rolling back data committed by a competing `truncate(0)`.
    fn finalize_metacopy_from_staged_unlocked(
        &self,
        node: &OverlayInode,
        cur_upper: &Arc<dyn Inode>,
        staged: &Arc<dyn Inode>,
        tmp_name: &str,
        uid: u32,
        gid: u32,
    ) -> Result<Arc<dyn Inode>, FsError> {
        const COPY_BUF_LARGE: usize = 64 * 1024;
        const COPY_BUF_SMALL: usize = 4096;
        const HOLE_STEP: usize = 4096;
        static NEXT_METACOPY_PROMO_ID: AtomicU64 = AtomicU64::new(1);

        let upper_layer = self.upper_layer()?;
        let work_layer = self.work_layer()?;
        let upper_key = (upper_layer.fs.fs_id(), cur_upper.ino());
        let staged_ino = staged.ino();
        let unlink_staged_locked = |mutation: &MutationContext<'_>| {
            crate::xattr::purge_inode_xattrs(upper_layer.fs.fs_id(), staged_ino);
            let _ = work_layer.fs.unlink(
                &work_layer.root,
                tmp_name,
                staged_ino,
                Some(false),
                mutation,
            );
        };
        let cleanup_under_topology = |tx_id: Option<u64>, restore: Option<&SetAttr>| {
            let topology = crate::topology::write();
            let mutation = topology.setup(uid, gid);
            unlink_staged_locked(&mutation);
            let Some(my_id) = tx_id else {
                return;
            };
            let (removed_promo, still_metacopy) = {
                let mut promos = self.metacopy_promos.lock();
                let removed = if promos.get(&upper_key).is_some_and(|p| p.tx_id == my_id) {
                    promos.remove(&upper_key)
                } else {
                    None
                };
                (
                    removed,
                    is_metacopy_file_cfg(&self.config, &upper_layer.fs, cur_upper),
                )
            };
            if let Some(promo) = removed_promo {
                if still_metacopy {
                    let _ = cur_upper.truncate(0);
                    if let Some(attr) = restore.and_then(|a| build_promo_restore_attr(a, &promo)) {
                        let _ = cur_upper.setattr(&attr, &mutation);
                    }
                }
            }
        };

        let staged_size = match staged.stat() {
            Ok(st) => st.size,
            Err(e) => {
                cleanup_under_topology(None, None);
                return Err(e);
            }
        };

        let mut buf = match AdmittedVec::<u8>::try_zeroed(HeapClass::Vfs, COPY_BUF_LARGE)
            .or_else(|_| AdmittedVec::<u8>::try_zeroed(HeapClass::Vfs, COPY_BUF_SMALL))
        {
            Ok(b) => b,
            Err(_) => {
                cleanup_under_topology(None, None);
                return Err(FsError::NoMem);
            }
        };

        let tx_id =
            match NEXT_METACOPY_PROMO_ID
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| v.checked_add(1))
            {
                Ok(id) => id,
                Err(_) => {
                    cleanup_under_topology(None, None);
                    return Err(FsError::Again);
                }
            };

        // Claim exclusive promotion ownership and snapshot pre-promotion upper
        // metadata under `topology::write()` before mutating `cur_upper`.
        let restore_attr = {
            let topology = crate::topology::write();
            let mutation = topology.setup(uid, gid);
            if !is_metacopy_file_cfg(&self.config, &upper_layer.fs, cur_upper) {
                unlink_staged_locked(&mutation);
                // Only clear `guard.metacopy` if `cur_upper` still has a live link
                // (`nlink > 0`, confirming a competing promotion/write succeeded).
                // If concurrent final unlink or rename-over purged the metacopy
                // xattr on an unlinked 0-byte upper (`nlink == 0`), preserve
                // `guard.metacopy` so open descriptors keep reading intact lower data.
                if cur_upper.stat().map(|s| s.nlink > 0).unwrap_or(false) {
                    let mut guard = node.inner.write();
                    guard.metacopy = false;
                    return Ok(Arc::clone(cur_upper));
                }
                return Err(FsError::NotFound);
            }
            if self.metacopy_promos.lock().contains_key(&upper_key) {
                unlink_staged_locked(&mutation);
                return Err(FsError::Again);
            }
            let st = match cur_upper.stat() {
                Ok(s) => s,
                Err(e) => {
                    unlink_staged_locked(&mutation);
                    return Err(e);
                }
            };
            {
                let mut promos = self.metacopy_promos.lock();
                if promos
                    .try_insert(
                        upper_key,
                        MetacopyPromoState {
                            tx_id,
                            dirty_mask: 0,
                            override_atime: None,
                            override_mtime: None,
                        },
                    )
                    .is_err()
                {
                    drop(promos);
                    unlink_staged_locked(&mutation);
                    return Err(FsError::NoMem);
                }
            }
            if let Err(e) = cur_upper.truncate(0) {
                let _ = self.metacopy_promos.lock().remove(&upper_key);
                unlink_staged_locked(&mutation);
                return Err(e);
            }
            SetAttr {
                mode: Some(st.mode.perm),
                uid: Some(st.uid),
                gid: Some(st.gid),
                atime: Some(st.atime),
                mtime: Some(st.mtime),
                clear_setid: false,
            }
        };

        let buf_slice = buf.as_mut_slice();
        let mut offset = 0u64;
        let mut max_written_end = 0u64;
        let mut seek_data_supported = true;

        while offset < staged_size {
            if let Some(pid) = kernel_core::current_pid() {
                if kernel_core::signal::pending_fatal_signal(pid).is_some() {
                    cleanup_under_topology(Some(tx_id), Some(&restore_attr));
                    return Err(FsError::Interrupted);
                }
            }
            if seek_data_supported {
                match staged.seek_data(offset) {
                    Ok(data_off) if data_off > offset => {
                        offset = data_off.min(staged_size);
                        if offset >= staged_size {
                            break;
                        }
                    }
                    Ok(_) => {}
                    Err(FsError::NoDevice) => {
                        // ENXIO from SEEK_DATA: verify the staged file has not shrunk
                        // below `staged_size` before treating the suffix as a trailing hole.
                        if staged
                            .stat()
                            .map(|st| st.size < staged_size)
                            .unwrap_or(true)
                        {
                            cleanup_under_topology(Some(tx_id), Some(&restore_attr));
                            return Err(FsError::Io);
                        }
                        break;
                    }
                    Err(_) => {
                        seek_data_supported = false;
                    }
                }
            }
            let chunk_len = staged_size
                .saturating_sub(offset)
                .min(buf_slice.len() as u64) as usize;
            if chunk_len == 0 {
                break;
            }
            // Acquire blocking `io.max` read lease strictly OUTSIDE `topology::write()`,
            // read from the private `staged` inode, and settle the read lease immediately
            // so a subsequent write failure never refunds completed backing reads.
            let read_lease = match crate::traits::cgroup_io_begin(
                staged,
                chunk_len,
                kernel_core::cgroup::IoDirection::Read,
                true,
            ) {
                Ok(l) => l,
                Err(e) => {
                    cleanup_under_topology(Some(tx_id), Some(&restore_attr));
                    return Err(e);
                }
            };
            let n = match staged.read_at(offset, &mut buf_slice[..chunk_len]) {
                Ok(0) => {
                    // Unexpected premature EOF before `staged_size` on our private staged
                    // copy: reject rather than publishing zero-padded truncated data.
                    crate::traits::cgroup_io_finish(read_lease, 0);
                    cleanup_under_topology(Some(tx_id), Some(&restore_attr));
                    return Err(FsError::Io);
                }
                Ok(r) => {
                    let r = r.min(chunk_len);
                    crate::traits::cgroup_io_finish(read_lease, r);
                    r
                }
                Err(e) => {
                    drop(read_lease);
                    cleanup_under_topology(Some(tx_id), Some(&restore_attr));
                    return Err(e);
                }
            };

            // Skip all-zero 4 KiB sub-blocks while coalescing adjacent non-zero
            // sub-blocks so throttled promotion preserves sparse-file extents.
            let chunk = &buf_slice[..n];
            let mut pos = 0usize;
            while pos < n {
                while pos < n {
                    let step = (n - pos).min(HOLE_STEP);
                    if chunk[pos..pos + step].iter().any(|&b| b != 0) {
                        break;
                    }
                    pos += step;
                }
                if pos >= n {
                    break;
                }
                let run_start = pos;
                while pos < n {
                    let step = (n - pos).min(HOLE_STEP);
                    if chunk[pos..pos + step].iter().all(|&b| b == 0) {
                        break;
                    }
                    pos += step;
                }
                let run = &chunk[run_start..pos];
                if let Some(pid) = kernel_core::current_pid() {
                    if kernel_core::signal::pending_fatal_signal(pid).is_some() {
                        cleanup_under_topology(Some(tx_id), Some(&restore_attr));
                        return Err(FsError::Interrupted);
                    }
                }
                let write_lease = match crate::traits::cgroup_io_begin(
                    cur_upper,
                    run.len(),
                    kernel_core::cgroup::IoDirection::Write,
                    true,
                ) {
                    Ok(l) => l,
                    Err(e) => {
                        cleanup_under_topology(Some(tx_id), Some(&restore_attr));
                        return Err(e);
                    }
                };
                let mut written = 0usize;
                let mut superseded = false;
                let write_res: Result<(), FsError> = (|| {
                    let topology = crate::topology::write();
                    let mutation = topology.setup(uid, gid);
                    let still_metacopy =
                        is_metacopy_file_cfg(&self.config, &upper_layer.fs, cur_upper);
                    let still_owner = {
                        let mut promos = self.metacopy_promos.lock();
                        if promos.get(&upper_key).is_some_and(|p| p.tx_id == tx_id) {
                            if still_metacopy {
                                true
                            } else {
                                // Concurrent final unlink/rename-over cleared metacopy:
                                // release our promotion ownership entry so it never leaks.
                                let _ = promos.remove(&upper_key);
                                false
                            }
                        } else {
                            false
                        }
                    };
                    if !still_owner {
                        unlink_staged_locked(&mutation);
                        superseded = true;
                        return Ok(());
                    }
                    while written < run.len() {
                        let w = cur_upper
                            .write_at(offset + (run_start + written) as u64, &run[written..])?;
                        if w == 0 {
                            return Err(FsError::Io);
                        }
                        written += w;
                    }
                    Ok(())
                })();
                // Always settle actual bytes written outside `topology::write()`,
                // even when a partial write is followed by an error.
                if written > 0 {
                    crate::traits::cgroup_io_finish(write_lease, written);
                } else {
                    drop(write_lease);
                }
                if superseded {
                    if cur_upper.stat().map(|s| s.nlink > 0).unwrap_or(false) {
                        return Ok(Arc::clone(cur_upper));
                    }
                    return Err(FsError::NotFound);
                }
                if let Err(e) = write_res {
                    cleanup_under_topology(Some(tx_id), Some(&restore_attr));
                    return Err(e);
                }
                let run_end = offset.saturating_add((run_start + written) as u64);
                if run_end > max_written_end {
                    max_written_end = run_end;
                }
            }
            offset = offset.saturating_add(n as u64);
        }

        let topology = crate::topology::write();
        let mutation = topology.setup(uid, gid);
        unlink_staged_locked(&mutation);
        let (removed_promo, still_metacopy) = {
            let mut promos = self.metacopy_promos.lock();
            let removed = if promos.get(&upper_key).is_some_and(|p| p.tx_id == tx_id) {
                promos.remove(&upper_key)
            } else {
                None
            };
            (
                removed,
                is_metacopy_file_cfg(&self.config, &upper_layer.fs, cur_upper),
            )
        };
        let Some(promo) = removed_promo.filter(|_| still_metacopy) else {
            if cur_upper.stat().map(|s| s.nlink > 0).unwrap_or(false) {
                return Ok(Arc::clone(cur_upper));
            }
            return Err(FsError::NotFound);
        };
        let final_size = staged_size.max(max_written_end);
        if final_size > max_written_end {
            if let Err(e) = cur_upper.truncate(final_size) {
                let _ = cur_upper.truncate(0);
                if let Some(attr) = build_promo_restore_attr(&restore_attr, &promo) {
                    let _ = cur_upper.setattr(&attr, &mutation);
                }
                return Err(e);
            }
        }
        if let Some(attr) = build_promo_restore_attr(&restore_attr, &promo) {
            if let Err(e) = cur_upper.setattr(&attr, &mutation) {
                let _ = cur_upper.truncate(0);
                return Err(e);
            }
        }
        clear_file_metacopy_cfg(&self.config, &upper_layer.fs, cur_upper);
        clear_redirect_xattr_cfg(&self.config, &upper_layer.fs, cur_upper);
        let mut guard = node.inner.write();
        guard.metacopy = false;
        Ok(Arc::clone(cur_upper))
    }

    /// Data copy-up helper for paths that do not already hold `topology::write()`
    /// (`open(O_WRONLY|O_RDWR)`, `write_at`, `append_write`, `truncate`, `fallocate`).
    ///
    /// Performs the potentially slow lower-to-upper data copy into a private
    /// `workdir` file with NO spinlocks held (using `node.copyup_active` for
    /// lock-free singleflight coordination), acquiring `topology::write()` only
    /// briefly to create the staged file and to revalidate live metadata/state
    /// and atomically publish into `upperdir`.
    fn copy_up_data_standalone(
        &self,
        node: &OverlayInode,
        truncate_to_zero: bool,
    ) -> Result<Arc<dyn Inode>, FsError> {
        {
            let guard = node.inner.read();
            if let Some(ref existing) = guard.upper {
                if !guard.metacopy {
                    return Ok(Arc::clone(existing));
                }
            }
        }
        let upper_layer = self.upper_layer()?;

        let caller_creds = |n: &OverlayInode| -> (u32, u32) {
            if self.unpriv_userns.load(Ordering::Acquire) {
                (
                    self.mounter_uid.load(Ordering::Acquire),
                    self.mounter_gid.load(Ordering::Acquire),
                )
            } else {
                n.stat().map(|st| (st.uid, st.gid)).unwrap_or((0, 0))
            }
        };

        // Zero-length truncate or non-regular files perform no bulk data copy.
        if truncate_to_zero || node.file_type != FileType::Regular {
            let (uid, gid) = caller_creds(node);
            let topology = crate::topology::write();
            let mutation = topology.setup(uid, gid);
            let res = self.copy_up_data_with_context(node, truncate_to_zero, &mutation);
            if upper_layer.fs.overlay_stack_depth() > 0 {
                crate::cache::invalidate_all();
            } else {
                crate::cache::invalidate_fs(upper_layer.fs.fs_id());
            }
            return res;
        }

        // Lock-free singleflight: at most one standalone task stages a copy in
        // `workdir` at a time, while contenders yield without holding any spinlock.
        struct CopyUpActiveGuard<'a>(&'a AtomicBool);
        impl Drop for CopyUpActiveGuard<'_> {
            #[inline]
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }

        let _copyup_guard = loop {
            if node
                .copyup_active
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break CopyUpActiveGuard(&node.copyup_active);
            }
            if let Some(pid) = kernel_core::current_pid() {
                if kernel_core::signal::pending_fatal_signal(pid).is_some() {
                    return Err(FsError::Interrupted);
                }
            }
            {
                let guard = node.inner.read();
                if guard.removed {
                    return Err(FsError::NotFound);
                }
                if let Some(ref existing) = guard.upper {
                    if !guard.metacopy {
                        return Ok(Arc::clone(existing));
                    }
                }
            }
            kernel_core::scheduler_hook::cond_resched();
            core::hint::spin_loop();
        };

        let (lower_opt, meta_lower_opt, has_metacopy_upper) = {
            let guard = node.inner.read();
            if guard.removed {
                return Err(FsError::NotFound);
            }
            if let Some(ref existing) = guard.upper {
                if !guard.metacopy {
                    return Ok(Arc::clone(existing));
                }
            }
            let has_metacopy_upper = guard.upper.is_some() && guard.metacopy;
            let lower = guard
                .lowers
                .as_slice()
                .first()
                .map(|(_, _, ino)| Arc::clone(ino));
            let meta_lower = guard
                .lower_meta
                .as_ref()
                .map(|(_, _, ino)| Arc::clone(ino))
                .or_else(|| lower.clone());
            (lower, meta_lower, has_metacopy_upper)
        };

        let work_layer = self.work_layer()?;
        let lower_inode = lower_opt.ok_or(FsError::NotFound)?;
        let lower_meta_inode = meta_lower_opt.ok_or(FsError::NotFound)?;
        let lower_stat = lower_meta_inode.stat()?;
        if lower_stat.mode.file_type != FileType::Regular {
            let (uid, gid) = caller_creds(node);
            let topology = crate::topology::write();
            let mutation = topology.setup(uid, gid);
            return self.copy_up_data_with_context(node, false, &mutation);
        }
        let lower_data_stat = if Arc::ptr_eq(&lower_inode, &lower_meta_inode) {
            lower_stat.clone()
        } else {
            lower_inode.stat()?
        };
        if has_metacopy_upper {
            // Upper metadata already exists (e.g., pre-existing or promoted
            // metacopy upper); match `copy_up_data_with_context` by only
            // checking mounter read access on the lower data inode.
            self.ensure_mounter_can_read_lower(&lower_data_stat)?;
        } else {
            self.ensure_mounter_can_read_lower(&lower_stat)?;
            self.ensure_mounter_can_read_lower(&lower_data_stat)?;
            let _ = self.copy_up_setattr(&lower_stat, true)?;
        }
        let lower_size = lower_data_stat.size;
        let (uid, gid) = caller_creds(node);

        // Phase 1 (brief `topology::write()`): create private staged file in
        // `workdir`. Staging into `workdir` for BOTH pure-lower and metacopy
        // uppers avoids mutating any visible upper inode outside `topology::write()`.
        let seq = self.alloc_work_seq()?;
        let tmp_name = try_work_tmp_name(".copyup-", seq)?;
        let staged = {
            let topology = crate::topology::write();
            let mutation = topology.setup(uid, gid);
            work_layer.fs.create(
                &work_layer.root,
                tmp_name.as_str(),
                FileMode::regular(lower_stat.mode.perm),
                &mutation,
            )?
        };

        // Phase 2 (ZERO spinlocks held): copy sparse data into staged file.
        let copy_res = copy_file_data_sparse(&*lower_inode, &*staged, lower_size, true);

        // Phase 3 (brief `topology::write()`): revalidate live state/metadata
        // and atomically publish `staged` into `upperdir` (replacing any
        // single-link metacopy upper while preserving concurrent chmod/chown).
        let topology = crate::topology::write();
        let mutation = topology.setup(uid, gid);
        let staged_ino = staged.ino();
        let cleanup_staged = |mutation: &MutationContext<'_>| {
            crate::xattr::purge_inode_xattrs(upper_layer.fs.fs_id(), staged_ino);
            let _ = work_layer.fs.unlink(
                &work_layer.root,
                tmp_name.as_str(),
                staged_ino,
                Some(false),
                mutation,
            );
        };
        if let Err(e) = copy_res {
            cleanup_staged(&mutation);
            return Err(e);
        }

        let (parent_opt, cur_metacopy_upper) = {
            let guard = node.inner.read();
            if guard.removed {
                cleanup_staged(&mutation);
                return Err(FsError::NotFound);
            }
            if let Some(ref existing) = guard.upper {
                if !guard.metacopy {
                    cleanup_staged(&mutation);
                    return Ok(Arc::clone(existing));
                }
            }
            let parent_pair = match guard.parent.as_ref() {
                Some((parent_strong, name)) => match try_vfs_string(name.as_str()) {
                    Ok(owned) => Some((Arc::clone(parent_strong), owned)),
                    Err(e) => {
                        cleanup_staged(&mutation);
                        return Err(e);
                    }
                },
                None => None,
            };
            let cur_meta = if guard.metacopy {
                guard.upper.clone()
            } else {
                None
            };
            (parent_pair, cur_meta)
        };

        // If `parent` was cleared because one hardlink alias of a metacopy upper
        // was unlinked while another live alias (`nlink > 0`) survives, finalize
        // the shared metacopy upper in place from the already-staged `workdir` copy.
        let (parent_arc, entry_name) = match parent_opt {
            Some(pair) => pair,
            None => {
                if let Some(ref cur_upper) = cur_metacopy_upper {
                    if cur_upper.stat().is_ok_and(|s| s.nlink > 0) {
                        match self.finalize_metacopy_from_staged(
                            node,
                            cur_upper,
                            &staged,
                            tmp_name.as_str(),
                            &mutation,
                        ) {
                            Err(FsError::Again) => {
                                let cur_upper_arc = Arc::clone(cur_upper);
                                drop(mutation);
                                drop(topology);
                                return self.finalize_metacopy_from_staged_unlocked(
                                    node,
                                    &cur_upper_arc,
                                    &staged,
                                    tmp_name.as_str(),
                                    uid,
                                    gid,
                                );
                            }
                            other => return other,
                        }
                    }
                }
                cleanup_staged(&mutation);
                return Err(FsError::NotFound);
            }
        };

        // Read live metadata inside `topology::write()` so any concurrent
        // `chmod`/`chown`/`utimensat` that ran during Phase 2 is preserved.
        let staged_attr = if let Some(ref cur_upper) = cur_metacopy_upper {
            let cur_stat = match cur_upper.stat() {
                Ok(s) => s,
                Err(e) => {
                    cleanup_staged(&mutation);
                    return Err(e);
                }
            };
            if !is_metacopy_file_cfg(&self.config, &upper_layer.fs, cur_upper) && cur_stat.nlink > 0
            {
                // Another live hardlink alias already finalized data copy-up on
                // this shared backing inode; discard our staged copy and adopt it.
                cleanup_staged(&mutation);
                let mut guard = node.inner.write();
                guard.metacopy = false;
                return Ok(Arc::clone(cur_upper));
            }
            if cur_stat.nlink > 1 {
                // Pre-existing multi-link metacopy upper: finalize in place from
                // the already-staged `workdir` copy so a blocking lower layer is
                // never re-read under `topology::write()`.
                match self.finalize_metacopy_from_staged(
                    node,
                    cur_upper,
                    &staged,
                    tmp_name.as_str(),
                    &mutation,
                ) {
                    Err(FsError::Again) => {
                        let cur_upper_arc = Arc::clone(cur_upper);
                        drop(mutation);
                        drop(topology);
                        return self.finalize_metacopy_from_staged_unlocked(
                            node,
                            &cur_upper_arc,
                            &staged,
                            tmp_name.as_str(),
                            uid,
                            gid,
                        );
                    }
                    other => return other,
                }
            }
            if let Err(e) =
                copy_non_overlay_xattrs_cfg(&self.config, &upper_layer.fs, cur_upper, &staged)
            {
                cleanup_staged(&mutation);
                return Err(e);
            }
            SetAttr {
                mode: Some(cur_stat.mode.perm),
                uid: Some(cur_stat.uid),
                gid: Some(cur_stat.gid),
                atime: Some(cur_stat.atime),
                mtime: Some(cur_stat.mtime),
                clear_setid: false,
            }
        } else {
            let live_lower_stat = match lower_meta_inode.stat() {
                Ok(s) => s,
                Err(e) => {
                    cleanup_staged(&mutation);
                    return Err(e);
                }
            };
            match self.copy_up_setattr(&live_lower_stat, true) {
                Ok(attr) => attr,
                Err(e) => {
                    cleanup_staged(&mutation);
                    return Err(e);
                }
            }
        };

        if let Err(e) = staged.setattr(&staged_attr, &mutation) {
            cleanup_staged(&mutation);
            return Err(e);
        }

        struct UpperCacheInvalidate<'a>(&'a OverlayLayer);
        impl Drop for UpperCacheInvalidate<'_> {
            fn drop(&mut self) {
                if self.0.fs.overlay_stack_depth() > 0 {
                    crate::cache::invalidate_all();
                } else {
                    crate::cache::invalidate_fs(self.0.fs.fs_id());
                }
            }
        }
        let _invalidate_upper = UpperCacheInvalidate(upper_layer);
        // Guard the parent directory's `dir_gen` across upper entry replacement
        // and `forget_ino(old_metacopy)` so concurrent directory scanners cannot
        // pin a freshly allocated bogus `d_ino` for the retired backing inode.
        let _parent_dir_guard = DirMutationGuard::enter_dir(self, &parent_arc);

        let parent_upper = match self.ensure_upper_dir(&parent_arc, &mutation) {
            Ok(p) => p,
            Err(e) => {
                cleanup_staged(&mutation);
                return Err(e);
            }
        };
        if let Err(e) = self.alias_ino(upper_layer.fs.fs_id(), staged.ino(), node.ino) {
            cleanup_staged(&mutation);
            return Err(e);
        }
        let existing_dest_ino = upper_layer
            .fs
            .lookup(&parent_upper, entry_name.as_str())
            .ok()
            .map(|i| i.ino());
        // Verify destination identity before publishing:
        // - Metacopy replacement MUST target the exact `cur_upper` inode.
        // - Pure-lower copy-up MUST NOT overwrite an existing upper entry
        //   (e.g. concurrently created directly in `upperdir`).
        if let Some(ref cur_upper) = cur_metacopy_upper {
            if existing_dest_ino != Some(cur_upper.ino()) {
                self.forget_ino(upper_layer.fs.fs_id(), staged_ino);
                drop(_parent_dir_guard);
                if cur_upper.stat().is_ok_and(|s| s.nlink > 0) {
                    match self.finalize_metacopy_from_staged(
                        node,
                        cur_upper,
                        &staged,
                        tmp_name.as_str(),
                        &mutation,
                    ) {
                        Err(FsError::Again) => {
                            let cur_upper_arc = Arc::clone(cur_upper);
                            drop(_invalidate_upper);
                            drop(mutation);
                            drop(topology);
                            return self.finalize_metacopy_from_staged_unlocked(
                                node,
                                &cur_upper_arc,
                                &staged,
                                tmp_name.as_str(),
                                uid,
                                gid,
                            );
                        }
                        other => return other,
                    }
                }
                cleanup_staged(&mutation);
                return Err(FsError::NotFound);
            }
        } else if existing_dest_ino.is_some() {
            self.forget_ino(upper_layer.fs.fs_id(), staged_ino);
            cleanup_staged(&mutation);
            return Err(FsError::Exists);
        }
        if let Err(e) = upper_layer.fs.rename(
            &work_layer.root,
            tmp_name.as_str(),
            &parent_upper,
            entry_name.as_str(),
            cur_metacopy_upper.is_none(),
            staged_ino,
            existing_dest_ino,
            &mutation,
        ) {
            self.forget_ino(upper_layer.fs.fs_id(), staged.ino());
            cleanup_staged(&mutation);
            return Err(e);
        }

        // Publish the completed `staged` inode BEFORE clearing the retired
        // `old_metacopy` xattrs so no concurrent reader/writer can ever observe
        // `old_metacopy` with its metacopy xattr cleared as data-bearing.
        {
            let mut guard = node.inner.write();
            guard.upper = Some(Arc::clone(&staged));
            guard.metacopy = false;
        }
        let _ = self.bind_live_upper(staged.ino(), node);

        if let Some(ref old_metacopy) = cur_metacopy_upper {
            clear_file_metacopy_cfg(&self.config, &upper_layer.fs, old_metacopy);
            clear_redirect_xattr_cfg(&self.config, &upper_layer.fs, old_metacopy);
            crate::xattr::purge_inode_xattrs(upper_layer.fs.fs_id(), old_metacopy.ino());
            self.forget_ino(upper_layer.fs.fs_id(), old_metacopy.ino());
        }

        Ok(staged)
    }

    /// Check whether a merged overlay directory has zero visible entries.
    fn is_merged_dir_empty(&self, dir_node: &OverlayInode) -> Result<bool, FsError> {
        let entries = self.collect_merged_entries(dir_node)?;
        Ok(entries.is_empty())
    }

    /// Collect visible non-`.`/`..` merged directory entries `(name, canonical_ino, file_type)`
    /// in deterministic lexicographical order, deduplicated topmost-first and filtering whiteouts.
    fn collect_merged_entries(
        &self,
        dir_node: &OverlayInode,
    ) -> Result<AdmittedMap<EntryName, (u64, FileType)>, FsError> {
        self.collect_merged_entries_with_gen(dir_node, None)
    }

    fn collect_merged_entries_with_gen(
        &self,
        dir_node: &OverlayInode,
        expected_dir_gen: Option<u64>,
    ) -> Result<AdmittedMap<EntryName, (u64, FileType)>, FsError> {
        #[cfg(test)]
        {
            // lint-fetch-add: allow (test merged readdir scan counter)
            self.merged_readdir_scans.fetch_add(1, Ordering::Relaxed);
        }
        let (upper_dir, lowers, opaque) = {
            let guard = dir_node.inner.read();
            if guard.removed {
                return Ok(AdmittedMap::new(HeapClass::Vfs));
            }
            (
                guard.upper.clone(),
                try_clone_lowers(guard.lowers.as_slice())?,
                guard.opaque,
            )
        };

        // Map entry name -> `Some((canonical_ino, file_type))` for visible entries,
        // or `None` for whiteout tombstones shadowing lower layers.
        let mut merged: AdmittedMap<EntryName, Option<(u64, FileType)>> =
            AdmittedMap::new(HeapClass::Vfs);

        let mut scan_layer =
            |layer_fs: &Arc<dyn FileSystem>, layer_dir: &Arc<dyn Inode>| -> Result<(), FsError> {
                let mut offset = 0usize;
                while let Some((next, entry)) = layer_dir.readdir(offset)? {
                    if next <= offset {
                        return Err(FsError::Io);
                    }
                    offset = next;
                    if entry.name == "." || entry.name == ".." {
                        continue;
                    }
                    if merged.get(entry.name.as_str()).is_some() {
                        continue;
                    }
                    let key = try_vfs_string(&entry.name)?;
                    if entry.file_type == FileType::CharDevice {
                        if let Ok(child) = layer_fs.lookup(layer_dir, &entry.name) {
                            if is_whiteout_inode(&child) {
                                merged.try_insert(key, None).map_err(|_| FsError::NoMem)?;
                                continue;
                            }
                        }
                    }
                    let overlay_ino = self.resolve_or_alloc_ino_for_scan(
                        layer_fs.fs_id(),
                        entry.ino,
                        dir_node,
                        expected_dir_gen,
                    )?;
                    merged
                        .try_insert(key, Some((overlay_ino, entry.file_type)))
                        .map_err(|_| FsError::NoMem)?;
                }
                Ok(())
            };

        if let (Some(upper_layer), Some(ref upper_dir)) = (&self.upper, &upper_dir) {
            scan_layer(&upper_layer.fs, upper_dir)?;
        }
        if !opaque {
            for (_, lower_fs, lower_dir) in lowers.as_slice() {
                scan_layer(lower_fs, lower_dir)?;
            }
        }

        let mut visible: AdmittedMap<EntryName, (u64, FileType)> = AdmittedMap::new(HeapClass::Vfs);
        for (name, item) in merged.iter() {
            if let Some(&meta) = item.as_ref() {
                let key = try_vfs_string(name.as_str())?;
                visible.try_insert(key, meta).map_err(|_| FsError::NoMem)?;
            }
        }
        Ok(visible)
    }

    /// Check if `name` exists in any non-opaque lower layer of `parent_node`.
    fn exists_in_lower(&self, parent_node: &OverlayInode, name: &str) -> Result<bool, FsError> {
        let (lowers, opaque) = {
            let guard = parent_node.inner.read();
            if guard.removed {
                return Ok(false);
            }
            (try_clone_lowers(guard.lowers.as_slice())?, guard.opaque)
        };
        if opaque {
            return Ok(false);
        }
        for (_, lower_fs, lower_dir) in lowers.as_slice() {
            match lower_fs.lookup(lower_dir, name) {
                Ok(child) => return Ok(!is_whiteout_inode(&child)),
                Err(FsError::NotFound) => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(false)
    }

    /// Create a `0:0` char-device whiteout at `(upper_parent, name)`.
    fn create_whiteout(
        &self,
        upper_parent: &Arc<dyn Inode>,
        name: &str,
        context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        let upper_layer = self.upper_layer()?;
        if let Ok(existing) = upper_layer.fs.lookup(upper_parent, name) {
            if is_whiteout_inode(&existing) {
                return Ok(());
            }
        }
        upper_layer
            .fs
            .create(upper_parent, name, FileMode::char_device(0), context)?;
        Ok(())
    }

    /// Stage a `0:0` char-device whiteout inside `workdir` so it can later be
    /// moved atomically into `upperdir` without failing on post-commit allocation.
    fn stage_whiteout(
        &self,
        context: &MutationContext<'_>,
    ) -> Result<(AdmittedString, Arc<dyn Inode>), FsError> {
        let work_layer = self.work_layer()?;
        let seq = self.alloc_work_seq()?;
        let tmp_name = try_work_tmp_name(".whiteout-", seq)?;
        let wh = work_layer.fs.create(
            &work_layer.root,
            tmp_name.as_str(),
            FileMode::char_device(0),
            context,
        )?;
        Ok((tmp_name, wh))
    }

    /// Remove any residual whiteout files inside an upper directory before rmdir,
    /// returning the list of purged whiteout names so callers can restore them
    /// on a subsequent failure.
    fn purge_upper_whiteouts(
        &self,
        upper_dir: &Arc<dyn Inode>,
        context: &MutationContext<'_>,
    ) -> Result<AdmittedVec<EntryName>, FsError> {
        let upper_layer = self.upper_layer()?;
        let mut to_remove: AdmittedVec<(EntryName, u64)> = AdmittedVec::new(HeapClass::Vfs);
        let mut offset = 0usize;
        while let Some((next, entry)) = upper_dir.readdir(offset)? {
            if next <= offset {
                return Err(FsError::Io);
            }
            offset = next;
            if entry.name == "." || entry.name == ".." {
                continue;
            }
            if let Ok(child) = upper_layer.fs.lookup(upper_dir, &entry.name) {
                if is_whiteout_inode(&child) {
                    let wh_name = try_vfs_string(&entry.name)?;
                    to_remove
                        .try_push((wh_name, child.ino()))
                        .map_err(|_| FsError::NoMem)?;
                } else {
                    return Err(FsError::NotEmpty);
                }
            }
        }
        let mut purged_names: AdmittedVec<EntryName> = AdmittedVec::new(HeapClass::Vfs);
        purged_names
            .try_reserve_exact(to_remove.len())
            .map_err(|_| FsError::NoMem)?;
        for (wh_name, wh_ino) in to_remove {
            upper_layer
                .fs
                .unlink(upper_dir, wh_name.as_str(), wh_ino, Some(false), context)?;
            let _ = purged_names.try_push(wh_name);
        }
        Ok(purged_names)
    }
}

impl FileSystem for OverlayFs {
    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "overlay"
    }

    fn supports_idmap(&self) -> bool {
        true
    }

    fn supports_in_memory_xattr(&self) -> bool {
        // OverlayFS does not expose the volatile per-fs_id in-memory xattr store
        // directly; internal `trusted.overlay.opaque` lives on the upper backing fs_id.
        false
    }

    fn is_inherently_readonly(&self) -> bool {
        self.upper.is_none()
    }

    fn is_userspace_blocking(&self) -> bool {
        self.userspace_blocking
    }

    fn supports_acct_target(&self) -> bool {
        !self.userspace_blocking
            && self
                .upper
                .as_ref()
                .is_some_and(|u| u.fs.supports_acct_target())
    }

    fn is_loop_backed(&self) -> bool {
        self.upper.as_ref().is_some_and(|u| u.fs.is_loop_backed())
            || self.lowers.as_slice().iter().any(|l| l.fs.is_loop_backed())
    }

    fn visit_backing_block_devices(&self, visit: &mut dyn FnMut(&Arc<dyn block::BlockDevice>)) {
        if let Some(ref u) = self.upper {
            u.fs.visit_backing_block_devices(visit);
        }
        for l in self.lowers.as_slice() {
            l.fs.visit_backing_block_devices(visit);
        }
    }

    fn overlay_stack_depth(&self) -> u8 {
        self.stack_depth
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        Arc::clone(&self.root) as Arc<dyn Inode>
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        let parent_node = self.downcast_inode(parent)?;
        if parent_node.file_type != FileType::Directory {
            return Err(FsError::NotDir);
        }
        let parent_arc = parent_node.upgrade_self()?;
        let child = self.lookup_overlay_child(parent_node, &parent_arc, name)?;
        Ok(child as Arc<dyn Inode>)
    }

    fn directory_parent(&self, inode: &Arc<dyn Inode>) -> Result<Option<DirectoryParent>, FsError> {
        let node = self.downcast_inode(inode)?;
        if node.file_type != FileType::Directory {
            return Err(FsError::NotDir);
        }
        if node.ino == 1 {
            return Ok(None);
        }
        let guard = node.inner.read();
        let Some((ref parent_strong, ref name)) = guard.parent else {
            return Err(FsError::NotFound);
        };
        let owned = crate::types::try_dirent_name(name.as_str())?;
        Ok(Some(DirectoryParent {
            inode: Arc::clone(parent_strong) as Arc<dyn Inode>,
            name: owned,
            attached: true,
        }))
    }

    fn create(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        if name.is_empty() || name == "." || name == ".." {
            return Err(FsError::Invalid);
        }
        if name.len() > MAX_NAME_LEN {
            return Err(FsError::NameTooLong);
        }
        let upper_layer = self.upper_layer()?;
        let work_layer = self.work_layer()?;
        let parent_node = self.downcast_inode(parent)?;
        if parent_node.file_type != FileType::Directory {
            return Err(FsError::NotDir);
        }
        let parent_arc = parent_node.upgrade_self()?;
        let _dir_mut_guard = DirMutationGuard::enter_dir(self, parent_node);

        // Reject if entry already exists in merged view.
        if self
            .lookup_overlay_child(parent_node, &parent_arc, name)
            .is_ok()
        {
            return Err(FsError::Exists);
        }

        // Pre-allocate overlay metadata strings before mutating backing upper state.
        let owned_name = try_vfs_string(name)?;
        let cache_key = try_vfs_string(name)?;
        let parent_upper = self.ensure_upper_dir(parent_node, context)?;
        let exists_lower = self.exists_in_lower(parent_node, name)?;

        let existing_whiteout = match upper_layer.fs.lookup(&parent_upper, name) {
            Ok(existing) if is_whiteout_inode(&existing) => Some(existing.ino()),
            Ok(_) => return Err(FsError::Exists),
            Err(FsError::NotFound) => None,
            Err(e) => return Err(e),
        };

        let make_opaque = mode.is_dir() && (existing_whiteout.is_some() || exists_lower);

        let created_upper = if !mode.is_dir() && existing_whiteout.is_some() {
            // Stage non-directory creation in `workdir` and atomically replace whiteout.
            let seq = self.alloc_work_seq()?;
            let tmp_name = try_work_tmp_name(".create-", seq)?;

            let staged =
                work_layer
                    .fs
                    .create(&work_layer.root, tmp_name.as_str(), mode, context)?;
            if let Err(e) = upper_layer.fs.rename(
                &work_layer.root,
                tmp_name.as_str(),
                &parent_upper,
                name,
                false,
                staged.ino(),
                existing_whiteout,
                context,
            ) {
                let _ = work_layer.fs.unlink(
                    &work_layer.root,
                    tmp_name.as_str(),
                    staged.ino(),
                    Some(false),
                    context,
                );
                return Err(e);
            }
            staged
        } else {
            if let Some(wh_ino) = existing_whiteout {
                upper_layer
                    .fs
                    .unlink(&parent_upper, name, wh_ino, Some(false), context)?;
            }
            let dir_or_file = match upper_layer.fs.create(&parent_upper, name, mode, context) {
                Ok(i) => i,
                Err(e) => {
                    if existing_whiteout.is_some() {
                        let _ = self.create_whiteout(&parent_upper, name, context);
                    }
                    return Err(e);
                }
            };
            if make_opaque {
                if let Err(e) = mark_dir_opaque_cfg(&self.config, &upper_layer.fs, &dir_or_file) {
                    let _ = upper_layer.fs.unlink(
                        &parent_upper,
                        name,
                        dir_or_file.ino(),
                        Some(true),
                        context,
                    );
                    if existing_whiteout.is_some() {
                        let _ = self.create_whiteout(&parent_upper, name, context);
                    }
                    return Err(e);
                }
            }
            dir_or_file
        };

        let ino = match self.resolve_or_alloc_ino(upper_layer.fs.fs_id(), created_upper.ino()) {
            Ok(i) => i,
            Err(e) => {
                if make_opaque {
                    clear_dir_opaque_cfg(&self.config, &upper_layer.fs, &created_upper);
                }
                let _ = upper_layer.fs.unlink(
                    &parent_upper,
                    name,
                    created_upper.ino(),
                    Some(mode.is_dir()),
                    context,
                );
                if existing_whiteout.is_some() {
                    let _ = self.create_whiteout(&parent_upper, name, context);
                }
                return Err(e);
            }
        };

        let child = match self.alloc_inode(
            ino,
            Some((Arc::clone(&parent_arc), owned_name)),
            mode.file_type,
            Some(Arc::clone(&created_upper)),
            None,
            AdmittedVec::new(HeapClass::Vfs),
            make_opaque,
            false,
        ) {
            Ok(c) => c,
            Err(e) => {
                self.forget_ino(upper_layer.fs.fs_id(), created_upper.ino());
                if make_opaque {
                    clear_dir_opaque_cfg(&self.config, &upper_layer.fs, &created_upper);
                }
                let _ = upper_layer.fs.unlink(
                    &parent_upper,
                    name,
                    created_upper.ino(),
                    Some(mode.is_dir()),
                    context,
                );
                if existing_whiteout.is_some() {
                    let _ = self.create_whiteout(&parent_upper, name, context);
                }
                return Err(e);
            }
        };

        let mut pguard = parent_node.inner.write();
        if pguard
            .children
            .try_insert(cache_key, Arc::downgrade(&child))
            .is_err()
        {
            drop(pguard);
            self.forget_ino(upper_layer.fs.fs_id(), created_upper.ino());
            if make_opaque {
                clear_dir_opaque_cfg(&self.config, &upper_layer.fs, &created_upper);
            }
            let _ = upper_layer.fs.unlink(
                &parent_upper,
                name,
                created_upper.ino(),
                Some(mode.is_dir()),
                context,
            );
            if existing_whiteout.is_some() {
                let _ = self.create_whiteout(&parent_upper, name, context);
            }
            return Err(FsError::NoMem);
        }
        drop(pguard);
        let _ = self.bind_live_upper(created_upper.ino(), &child);
        Ok(child as Arc<dyn Inode>)
    }

    fn unlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        expected_ino: u64,
        must_be_dir: Option<bool>,
        context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        if name.is_empty() || name == "." || name == ".." {
            return Err(FsError::Invalid);
        }
        let upper_layer = self.upper_layer()?;
        let work_layer = self.work_layer()?;
        let parent_node = self.downcast_inode(parent)?;
        if parent_node.file_type != FileType::Directory {
            return Err(FsError::NotDir);
        }
        let parent_arc = parent_node.upgrade_self()?;
        let _dir_mut_guard = DirMutationGuard::enter_dir(self, parent_node);

        let target = self.lookup_overlay_child(parent_node, &parent_arc, name)?;
        if target.ino != expected_ino {
            return Err(FsError::Again);
        }
        let is_dir = target.file_type == FileType::Directory;
        match must_be_dir {
            Some(true) if !is_dir => return Err(FsError::NotDir),
            Some(false) if is_dir => return Err(FsError::IsDir),
            _ => {}
        }

        if is_dir && !self.is_merged_dir_empty(&target)? {
            return Err(FsError::NotEmpty);
        }

        let parent_upper = self.ensure_upper_dir(parent_node, context)?;
        let need_whiteout = self.exists_in_lower(parent_node, name)?;
        let unlinked_upper = target.inner.read().upper.clone();

        // Guard the target directory's own `dir_gen` across whiteout purging
        // and `removed = true` so concurrent scanners of the dying directory
        // never observe a transient window where whiteouted lower entries reappear.
        let _target_dir_guard = is_dir.then(|| DirMutationGuard::enter_dir(self, &target));

        match (&unlinked_upper, need_whiteout, is_dir) {
            (Some(upper_target), true, false) => {
                // Atomic whiteout replacement for copied-up non-directories:
                // stage the 0:0 whiteout in `workdir` and atomically rename it over
                // the upper target so a failure can never resurrect the lower entry.
                let (wh_tmp, wh_inode) = self.stage_whiteout(context)?;
                if let Err(e) = upper_layer.fs.rename(
                    &work_layer.root,
                    wh_tmp.as_str(),
                    &parent_upper,
                    name,
                    false,
                    wh_inode.ino(),
                    Some(upper_target.ino()),
                    context,
                ) {
                    let _ = work_layer.fs.unlink(
                        &work_layer.root,
                        wh_tmp.as_str(),
                        wh_inode.ino(),
                        Some(false),
                        context,
                    );
                    return Err(e);
                }
                if upper_target.stat().map(|s| s.nlink == 0).unwrap_or(false) {
                    clear_file_metacopy_cfg(&self.config, &upper_layer.fs, upper_target);
                    clear_redirect_xattr_cfg(&self.config, &upper_layer.fs, upper_target);
                    let _ = self
                        .metacopy_promos
                        .lock()
                        .remove(&(upper_layer.fs.fs_id(), upper_target.ino()));
                    self.forget_ino(upper_layer.fs.fs_id(), upper_target.ino());
                }
            }
            (Some(upper_target), true, true) => {
                // Pre-stage whiteout before removing the upper directory so installing
                // the whiteout after `rmdir` needs no new inode allocation.
                let (wh_tmp, wh_inode) = self.stage_whiteout(context)?;
                let was_opaque = is_opaque_dir_cfg(&self.config, &upper_layer.fs, upper_target);
                let prev_redir =
                    get_redirect_xattr_cfg(&self.config, &upper_layer.fs, upper_target)
                        .ok()
                        .flatten();
                let purged = match self.purge_upper_whiteouts(upper_target, context) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = work_layer.fs.unlink(
                            &work_layer.root,
                            wh_tmp.as_str(),
                            wh_inode.ino(),
                            Some(false),
                            context,
                        );
                        return Err(e);
                    }
                };
                clear_dir_opaque_cfg(&self.config, &upper_layer.fs, upper_target);
                clear_redirect_xattr_cfg(&self.config, &upper_layer.fs, upper_target);
                if let Err(e) = upper_layer.fs.unlink(
                    &parent_upper,
                    name,
                    upper_target.ino(),
                    Some(true),
                    context,
                ) {
                    if was_opaque {
                        let _ = mark_dir_opaque_cfg(&self.config, &upper_layer.fs, upper_target);
                    }
                    if let Some(ref r) = prev_redir {
                        let _ = set_redirect_xattr_cfg(
                            &self.config,
                            &upper_layer.fs,
                            upper_target,
                            r.as_str(),
                        );
                    }
                    for wh in purged {
                        let _ = self.create_whiteout(upper_target, wh.as_str(), context);
                    }
                    let _ = work_layer.fs.unlink(
                        &work_layer.root,
                        wh_tmp.as_str(),
                        wh_inode.ino(),
                        Some(false),
                        context,
                    );
                    return Err(e);
                }
                self.forget_ino(upper_layer.fs.fs_id(), upper_target.ino());
                if let Err(e) = upper_layer.fs.rename(
                    &work_layer.root,
                    wh_tmp.as_str(),
                    &parent_upper,
                    name,
                    false,
                    wh_inode.ino(),
                    None,
                    context,
                ) {
                    let _ = work_layer.fs.unlink(
                        &work_layer.root,
                        wh_tmp.as_str(),
                        wh_inode.ino(),
                        Some(false),
                        context,
                    );
                    // Best-effort fallback: create directly if staged move failed.
                    let _ = self.create_whiteout(&parent_upper, name, context);
                    let _ = e;
                }
            }
            (Some(upper_target), false, _) => {
                let was_opaque =
                    is_dir && is_opaque_dir_cfg(&self.config, &upper_layer.fs, upper_target);
                let prev_redir = if is_dir {
                    get_redirect_xattr_cfg(&self.config, &upper_layer.fs, upper_target)
                        .ok()
                        .flatten()
                } else {
                    None
                };
                let purged = if is_dir {
                    let p = self.purge_upper_whiteouts(upper_target, context)?;
                    clear_dir_opaque_cfg(&self.config, &upper_layer.fs, upper_target);
                    clear_redirect_xattr_cfg(&self.config, &upper_layer.fs, upper_target);
                    p
                } else {
                    AdmittedVec::new(HeapClass::Vfs)
                };
                if let Err(e) = upper_layer.fs.unlink(
                    &parent_upper,
                    name,
                    upper_target.ino(),
                    Some(is_dir),
                    context,
                ) {
                    if was_opaque {
                        let _ = mark_dir_opaque_cfg(&self.config, &upper_layer.fs, upper_target);
                    }
                    if let Some(ref r) = prev_redir {
                        let _ = set_redirect_xattr_cfg(
                            &self.config,
                            &upper_layer.fs,
                            upper_target,
                            r.as_str(),
                        );
                    }
                    for wh in purged {
                        let _ = self.create_whiteout(upper_target, wh.as_str(), context);
                    }
                    return Err(e);
                }
                if is_dir || upper_target.stat().map(|s| s.nlink == 0).unwrap_or(false) {
                    clear_file_metacopy_cfg(&self.config, &upper_layer.fs, upper_target);
                    clear_redirect_xattr_cfg(&self.config, &upper_layer.fs, upper_target);
                    let _ = self
                        .metacopy_promos
                        .lock()
                        .remove(&(upper_layer.fs.fs_id(), upper_target.ino()));
                    self.forget_ino(upper_layer.fs.fs_id(), upper_target.ino());
                }
            }
            (None, true, _) => {
                self.create_whiteout(&parent_upper, name, context)?;
            }
            (None, false, _) => {}
        }

        parent_node.inner.write().children.remove(name);
        let purge_target_xattrs = is_dir
            || target
                .inner
                .read()
                .upper
                .as_ref()
                .map(|u| u.stat().map(|s| s.nlink == 0).unwrap_or(true))
                .unwrap_or(true);
        if purge_target_xattrs {
            crate::xattr::purge_inode_xattrs(self.fs_id, target.ino);
            kernel_core::fs_notify::notify_inode_destroyed(self.fs_id, target.ino);
        }
        {
            let mut tguard = target.inner.write();
            let parent_matches = tguard
                .parent
                .as_ref()
                .is_some_and(|(p, n)| p.ino == parent_node.ino && n.as_str() == name);
            if is_dir || parent_matches {
                tguard.parent = None;
            }
            if is_dir {
                // Keep `lowers` intact so `fstat(dirfd)` continues to work on open
                // handles, while `removed = true` and `opaque = true` block all
                // lookups/readdirs from resurrecting lower entries.
                tguard.opaque = true;
                tguard.removed = true;
            }
        }
        Ok(())
    }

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
        if old_name.is_empty()
            || old_name == "."
            || old_name == ".."
            || new_name.is_empty()
            || new_name == "."
            || new_name == ".."
        {
            return Err(FsError::Invalid);
        }
        if old_name.len() > MAX_NAME_LEN || new_name.len() > MAX_NAME_LEN {
            return Err(FsError::NameTooLong);
        }
        let upper_layer = self.upper_layer()?;
        let work_layer = self.work_layer()?;
        let old_pnode = self.downcast_inode(old_parent)?;
        let new_pnode = self.downcast_inode(new_parent)?;
        let _dir_mut_guard = DirMutationGuard::enter_two_dirs(self, old_pnode, new_pnode);
        if old_pnode.file_type != FileType::Directory || new_pnode.file_type != FileType::Directory
        {
            return Err(FsError::NotDir);
        }
        let old_parc = old_pnode.upgrade_self()?;
        let new_parc = new_pnode.upgrade_self()?;

        let src = self.lookup_overlay_child(old_pnode, &old_parc, old_name)?;
        if src.ino != expected_src_ino {
            return Err(FsError::Again);
        }
        let existing_dest = match self.lookup_overlay_child(new_pnode, &new_parc, new_name) {
            Ok(d) => Some(d),
            Err(FsError::NotFound) => None,
            Err(e) => return Err(e),
        };
        if existing_dest.as_ref().map(|d| d.ino) != expected_dest_ino {
            return Err(FsError::Again);
        }
        if noreplace && existing_dest.is_some() {
            return Err(FsError::Exists);
        }

        // Same-entry or hardlink self-rename is a POSIX no-op (after RENAME_NOREPLACE).
        if (old_pnode.ino == new_pnode.ino && old_name == new_name)
            || existing_dest.as_ref().is_some_and(|d| d.ino == src.ino)
        {
            return Ok(());
        }

        // Check directory/non-directory compatibility if destination exists.
        let src_is_dir = src.file_type == FileType::Directory;
        if let Some(ref dest) = existing_dest {
            let dest_is_dir = dest.file_type == FileType::Directory;
            if src_is_dir && !dest_is_dir {
                return Err(FsError::NotDir);
            }
            if !src_is_dir && dest_is_dir {
                return Err(FsError::IsDir);
            }
            if dest_is_dir && !self.is_merged_dir_empty(dest)? {
                return Err(FsError::NotEmpty);
            }
        }

        let (src_has_lowers, src_is_metacopy_or_lower_reg) = {
            let sguard = src.inner.read();
            let has_lowers = !sguard.lowers.is_empty();
            let meta_or_lower_reg = src.file_type == FileType::Regular
                && has_lowers
                && (sguard.upper.is_none() || sguard.metacopy);
            (has_lowers, meta_or_lower_reg)
        };

        // Standard Linux OverlayFS returns EXDEV when renaming a merged or lower-layer
        // directory unless `redirect_dir=on` is enabled.
        if src_is_dir && src_has_lowers && !self.config.redirect_create() {
            return Err(FsError::CrossDev);
        }

        // Validate overlay directory-into-self ancestry loop BEFORE mutating any upper layer.
        if src_is_dir && is_overlay_ancestor(&src, new_pnode)? {
            return Err(FsError::Invalid);
        }

        // Determine whether this rename uses `trusted.overlay.redirect` (merged/lower
        // directories with `redirect_dir=on`, or regular files staying metacopy when
        // `metacopy=on` and `redirect_dir=on`).
        let use_metacopy_rename =
            self.config.metacopy && src_is_metacopy_or_lower_reg && self.config.redirect_create();
        let need_redirect = (src_is_dir && src_has_lowers) || use_metacopy_rename;
        let new_redirect = if need_redirect {
            Some(self.compute_rename_redirect(&src, old_pnode, old_name, new_pnode)?)
        } else {
            None
        };

        // Pre-allocate all cache strings and reserve destination map capacity BEFORE
        // performing any backing rename so post-rename state update is infallible.
        let owned_new_name = try_vfs_string(new_name)?;
        let cache_key = try_vfs_string(new_name)?;
        if old_pnode.ino != new_pnode.ino {
            new_pnode
                .inner
                .write()
                .children
                .try_reserve(1)
                .map_err(|_| FsError::NoMem)?;
        } else {
            old_pnode
                .inner
                .write()
                .children
                .try_reserve(1)
                .map_err(|_| FsError::NoMem)?;
        }

        // Copy up source into upper:
        // - Merged/lower directory (`redirect_dir=on`): `ensure_upper_dir` (empty upper dir + redirect).
        // - Lower/metacopy regular file (`metacopy=on` + `redirect_dir=on`): `copy_up_meta_with_context`.
        // - Otherwise: full data+metadata copy-up.
        let src_upper = if src_is_dir {
            self.ensure_upper_dir(&src, context)?
        } else if use_metacopy_rename {
            self.copy_up_meta_with_context(&src, context)?
        } else {
            self.copy_up_full_with_context(&src, context)?
        };
        let old_upper_parent = self.ensure_upper_dir(old_pnode, context)?;
        let new_upper_parent = self.ensure_upper_dir(new_pnode, context)?;

        // Defense-in-depth backing ancestry loop check.
        if src_is_dir && is_same_fs_ancestor(&upper_layer.fs, &src_upper, &new_upper_parent)? {
            return Err(FsError::Invalid);
        }

        let need_old_whiteout = self.exists_in_lower(old_pnode, old_name)?;
        let dest_had_lower = self.exists_in_lower(new_pnode, new_name)?;

        // Pre-stage the old-path whiteout in `workdir` before committing the rename
        // so moving it into `old_upper_parent/old_name` requires no new inode allocation.
        let staged_old_wh = if need_old_whiteout {
            Some(self.stage_whiteout(context)?)
        } else {
            None
        };

        let cleanup_staged_wh = |staged: Option<(AdmittedString, Arc<dyn Inode>)>| {
            if let Some((wh_tmp, wh_ino)) = staged {
                let _ = work_layer.fs.unlink(
                    &work_layer.root,
                    wh_tmp.as_str(),
                    wh_ino.ino(),
                    Some(false),
                    context,
                );
            }
        };

        // Snapshot overwritten upper inode for `ino_map` reclamation and rollback.
        let overwritten_upper = existing_dest
            .as_ref()
            .and_then(|d| d.inner.read().upper.clone());

        // Guard an overwritten destination directory's own `dir_gen` across
        // whiteout purging and `removed = true` so concurrent scanners never
        // observe transiently un-whiteouted lower entries.
        let _dest_dir_guard = existing_dest
            .as_ref()
            .filter(|d| d.file_type == FileType::Directory)
            .map(|d| DirMutationGuard::enter_dir(self, d));

        // If destination is an upper directory containing hidden whiteouts, purge them
        // while keeping the purged list + opaque/redirect state for rollback if rename fails.
        let mut purged_dest_wh: AdmittedVec<EntryName> = AdmittedVec::new(HeapClass::Vfs);
        let mut dest_was_opaque = false;
        let mut dest_prev_redir: Option<AdmittedString> = None;
        if let Some(ref dest_upper) = overwritten_upper {
            if existing_dest
                .as_ref()
                .is_some_and(|d| d.file_type == FileType::Directory)
            {
                dest_was_opaque = is_opaque_dir_cfg(&self.config, &upper_layer.fs, dest_upper);
                dest_prev_redir = get_redirect_xattr_cfg(&self.config, &upper_layer.fs, dest_upper)
                    .ok()
                    .flatten();
                match self.purge_upper_whiteouts(dest_upper, context) {
                    Ok(p) => purged_dest_wh = p,
                    Err(e) => {
                        cleanup_staged_wh(staged_old_wh);
                        return Err(e);
                    }
                }
                clear_dir_opaque_cfg(&self.config, &upper_layer.fs, dest_upper);
                clear_redirect_xattr_cfg(&self.config, &upper_layer.fs, dest_upper);
            }
        }

        let restore_dest_dir = |purged: AdmittedVec<EntryName>| {
            if let Some(ref dest_upper) = overwritten_upper {
                if dest_was_opaque {
                    let _ = mark_dir_opaque_cfg(&self.config, &upper_layer.fs, dest_upper);
                }
                if let Some(ref r) = dest_prev_redir {
                    let _ = set_redirect_xattr_cfg(
                        &self.config,
                        &upper_layer.fs,
                        dest_upper,
                        r.as_str(),
                    );
                }
                for wh in purged {
                    let _ = self.create_whiteout(dest_upper, wh.as_str(), context);
                }
            }
        };

        let mut removed_dest_whiteout = false;
        let upper_dest_ino = match upper_layer.fs.lookup(&new_upper_parent, new_name) {
            Ok(existing) => {
                if src_is_dir && is_whiteout_inode(&existing) {
                    // Backing `RamFs::rename` rejects renaming a directory over a
                    // non-directory whiteout (`ENOTDIR`), so unlink the whiteout first
                    // (and restore it below if the rename fails).
                    if let Err(e) = upper_layer.fs.unlink(
                        &new_upper_parent,
                        new_name,
                        existing.ino(),
                        Some(false),
                        context,
                    ) {
                        restore_dest_dir(purged_dest_wh);
                        cleanup_staged_wh(staged_old_wh);
                        return Err(e);
                    }
                    removed_dest_whiteout = true;
                    None
                } else {
                    Some(existing.ino())
                }
            }
            Err(FsError::NotFound) => None,
            Err(e) => {
                restore_dest_dir(purged_dest_wh);
                cleanup_staged_wh(staged_old_wh);
                return Err(e);
            }
        };

        // Pure-upper directories (`!src_has_lowers`) moved onto a lower-backed name
        // or whiteout are marked opaque; merged/redirected directories (`src_has_lowers`)
        // must NOT be marked opaque because they resolve their own lower origin via redirect.
        let prev_opaque = src.inner.read().opaque;
        let newly_marked_opaque = src_is_dir
            && !src_has_lowers
            && (dest_had_lower || removed_dest_whiteout)
            && !prev_opaque;
        if newly_marked_opaque {
            if let Err(e) = mark_dir_opaque_cfg(&self.config, &upper_layer.fs, &src_upper) {
                if removed_dest_whiteout {
                    let _ = self.create_whiteout(&new_upper_parent, new_name, context);
                }
                restore_dest_dir(purged_dest_wh);
                cleanup_staged_wh(staged_old_wh);
                return Err(e);
            }
        }

        // Write `trusted.overlay.redirect` onto `src_upper` BEFORE the atomic upper
        // rename so the renamed entry is never visible without its redirect xattr.
        let prev_src_redir = if new_redirect.is_some() {
            get_redirect_xattr_cfg(&self.config, &upper_layer.fs, &src_upper)
                .ok()
                .flatten()
        } else {
            None
        };
        if let Some(ref redir) = new_redirect {
            if let Err(e) =
                set_redirect_xattr_cfg(&self.config, &upper_layer.fs, &src_upper, redir.as_str())
            {
                if newly_marked_opaque {
                    clear_dir_opaque_cfg(&self.config, &upper_layer.fs, &src_upper);
                }
                if removed_dest_whiteout {
                    let _ = self.create_whiteout(&new_upper_parent, new_name, context);
                }
                restore_dest_dir(purged_dest_wh);
                cleanup_staged_wh(staged_old_wh);
                return Err(e);
            }
        }

        if let Err(e) = upper_layer.fs.rename(
            &old_upper_parent,
            old_name,
            &new_upper_parent,
            new_name,
            false,
            src_upper.ino(),
            upper_dest_ino,
            context,
        ) {
            if new_redirect.is_some() {
                if let Some(ref old_r) = prev_src_redir {
                    let _ = set_redirect_xattr_cfg(
                        &self.config,
                        &upper_layer.fs,
                        &src_upper,
                        old_r.as_str(),
                    );
                } else {
                    clear_redirect_xattr_cfg(&self.config, &upper_layer.fs, &src_upper);
                }
            }
            if newly_marked_opaque {
                clear_dir_opaque_cfg(&self.config, &upper_layer.fs, &src_upper);
            }
            if removed_dest_whiteout {
                let _ = self.create_whiteout(&new_upper_parent, new_name, context);
            }
            restore_dest_dir(purged_dest_wh);
            cleanup_staged_wh(staged_old_wh);
            return Err(e);
        }

        // Rename committed! Immediately reclaim overwritten upper `ino_map` entry
        // and internal overlay xattrs, and update in-memory parent/children caches.
        if let Some(ref dest_upper) = overwritten_upper {
            if src_is_dir || dest_upper.stat().map(|s| s.nlink == 0).unwrap_or(false) {
                clear_file_metacopy_cfg(&self.config, &upper_layer.fs, dest_upper);
                clear_redirect_xattr_cfg(&self.config, &upper_layer.fs, dest_upper);
                let _ = self
                    .metacopy_promos
                    .lock()
                    .remove(&(upper_layer.fs.fs_id(), dest_upper.ino()));
                self.forget_ino(upper_layer.fs.fs_id(), dest_upper.ino());
            }
        }

        if newly_marked_opaque {
            src.inner.write().opaque = true;
        }

        if old_pnode.ino == new_pnode.ino {
            let mut guard = old_pnode.inner.write();
            // Retain pre-reserved map capacity when removing the old entry.
            guard.children.remove_retaining_capacity(old_name);
            let _ = guard.children.try_insert(cache_key, Arc::downgrade(&src));
        } else {
            old_pnode.inner.write().children.remove(old_name);
            let _ = new_pnode
                .inner
                .write()
                .children
                .try_insert(cache_key, Arc::downgrade(&src));
        }
        src.inner.write().parent = Some((Arc::clone(&new_parc), owned_new_name));
        if let Some(ref dest) = existing_dest {
            let dest_is_dir = dest.file_type == FileType::Directory;
            let purge_dest_xattrs = dest_is_dir
                || overwritten_upper
                    .as_ref()
                    .map(|u| u.stat().map(|s| s.nlink == 0).unwrap_or(true))
                    .unwrap_or(true);
            if purge_dest_xattrs {
                crate::xattr::purge_inode_xattrs(self.fs_id, dest.ino);
                kernel_core::fs_notify::notify_inode_destroyed(self.fs_id, dest.ino);
            }
            let mut dguard = dest.inner.write();
            dguard.parent = None;
            if dest_is_dir {
                dguard.opaque = true;
                dguard.removed = true;
            }
        }

        // Install the pre-staged whiteout at `old_upper_parent/old_name`.
        if let Some((wh_tmp, wh_inode)) = staged_old_wh {
            if upper_layer
                .fs
                .rename(
                    &work_layer.root,
                    wh_tmp.as_str(),
                    &old_upper_parent,
                    old_name,
                    false,
                    wh_inode.ino(),
                    None,
                    context,
                )
                .is_err()
            {
                let _ = work_layer.fs.unlink(
                    &work_layer.root,
                    wh_tmp.as_str(),
                    wh_inode.ino(),
                    Some(false),
                    context,
                );
                let _ = self.create_whiteout(&old_upper_parent, old_name, context);
            }
        }
        Ok(())
    }

    fn symlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        target: &str,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        if name.is_empty() || name == "." || name == ".." {
            return Err(FsError::Invalid);
        }
        if name.len() > MAX_NAME_LEN {
            return Err(FsError::NameTooLong);
        }
        let upper_layer = self.upper_layer()?;
        let work_layer = self.work_layer()?;
        let parent_node = self.downcast_inode(parent)?;
        if parent_node.file_type != FileType::Directory {
            return Err(FsError::NotDir);
        }
        let parent_arc = parent_node.upgrade_self()?;
        let _dir_mut_guard = DirMutationGuard::enter_dir(self, parent_node);

        if self
            .lookup_overlay_child(parent_node, &parent_arc, name)
            .is_ok()
        {
            return Err(FsError::Exists);
        }

        let owned_name = try_vfs_string(name)?;
        let cache_key = try_vfs_string(name)?;
        let parent_upper = self.ensure_upper_dir(parent_node, context)?;

        let existing_whiteout = match upper_layer.fs.lookup(&parent_upper, name) {
            Ok(existing) if is_whiteout_inode(&existing) => Some(existing.ino()),
            Ok(_) => return Err(FsError::Exists),
            Err(FsError::NotFound) => None,
            Err(e) => return Err(e),
        };

        let link_upper = if let Some(wh_ino) = existing_whiteout {
            // Stage in `workdir` and atomically replace whiteout.
            let seq = self.alloc_work_seq()?;
            let tmp_name = try_work_tmp_name(".symlink-", seq)?;

            let staged =
                work_layer
                    .fs
                    .symlink(&work_layer.root, tmp_name.as_str(), target, context)?;
            if let Err(e) = upper_layer.fs.rename(
                &work_layer.root,
                tmp_name.as_str(),
                &parent_upper,
                name,
                false,
                staged.ino(),
                Some(wh_ino),
                context,
            ) {
                let _ = work_layer.fs.unlink(
                    &work_layer.root,
                    tmp_name.as_str(),
                    staged.ino(),
                    Some(false),
                    context,
                );
                return Err(e);
            }
            staged
        } else {
            upper_layer
                .fs
                .symlink(&parent_upper, name, target, context)?
        };

        let ino = match self.resolve_or_alloc_ino(upper_layer.fs.fs_id(), link_upper.ino()) {
            Ok(i) => i,
            Err(e) => {
                let _ = upper_layer.fs.unlink(
                    &parent_upper,
                    name,
                    link_upper.ino(),
                    Some(false),
                    context,
                );
                if existing_whiteout.is_some() {
                    let _ = self.create_whiteout(&parent_upper, name, context);
                }
                return Err(e);
            }
        };

        let child = match self.alloc_inode(
            ino,
            Some((Arc::clone(&parent_arc), owned_name)),
            FileType::Symlink,
            Some(Arc::clone(&link_upper)),
            None,
            AdmittedVec::new(HeapClass::Vfs),
            false,
            false,
        ) {
            Ok(c) => c,
            Err(e) => {
                self.forget_ino(upper_layer.fs.fs_id(), link_upper.ino());
                let _ = upper_layer.fs.unlink(
                    &parent_upper,
                    name,
                    link_upper.ino(),
                    Some(false),
                    context,
                );
                if existing_whiteout.is_some() {
                    let _ = self.create_whiteout(&parent_upper, name, context);
                }
                return Err(e);
            }
        };

        let mut pguard = parent_node.inner.write();
        if pguard
            .children
            .try_insert(cache_key, Arc::downgrade(&child))
            .is_err()
        {
            drop(pguard);
            self.forget_ino(upper_layer.fs.fs_id(), link_upper.ino());
            let _ =
                upper_layer
                    .fs
                    .unlink(&parent_upper, name, link_upper.ino(), Some(false), context);
            if existing_whiteout.is_some() {
                let _ = self.create_whiteout(&parent_upper, name, context);
            }
            return Err(FsError::NoMem);
        }
        drop(pguard);
        let _ = self.bind_live_upper(link_upper.ino(), &child);
        Ok(child as Arc<dyn Inode>)
    }

    fn link(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        target: &Arc<dyn Inode>,
        context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        if name.is_empty() || name == "." || name == ".." {
            return Err(FsError::Invalid);
        }
        if name.len() > MAX_NAME_LEN {
            return Err(FsError::NameTooLong);
        }
        let upper_layer = self.upper_layer()?;
        let parent_node = self.downcast_inode(parent)?;
        let target_node = self.downcast_inode(target)?;
        if parent_node.file_type != FileType::Directory {
            return Err(FsError::NotDir);
        }
        if target_node.file_type == FileType::Directory {
            return Err(FsError::NotPermitted);
        }
        let _dir_mut_guard = DirMutationGuard::enter_dir(self, parent_node);
        let parent_arc = parent_node.upgrade_self()?;
        let target_arc = target_node.upgrade_self()?;

        if self
            .lookup_overlay_child(parent_node, &parent_arc, name)
            .is_ok()
        {
            return Err(FsError::Exists);
        }

        let cache_key = try_vfs_string(name)?;
        parent_node
            .inner
            .write()
            .children
            .try_reserve(1)
            .map_err(|_| FsError::NoMem)?;

        let target_upper = self.copy_up_full_with_context(target_node, context)?;
        let parent_upper = self.ensure_upper_dir(parent_node, context)?;

        let mut removed_whiteout = false;
        if let Ok(existing) = upper_layer.fs.lookup(&parent_upper, name) {
            if is_whiteout_inode(&existing) {
                upper_layer
                    .fs
                    .unlink(&parent_upper, name, existing.ino(), Some(false), context)?;
                removed_whiteout = true;
            } else {
                return Err(FsError::Exists);
            }
        }

        if let Err(e) = upper_layer
            .fs
            .link(&parent_upper, name, &target_upper, context)
        {
            if removed_whiteout {
                let _ = self.create_whiteout(&parent_upper, name, context);
            }
            return Err(e);
        }

        let _ = parent_node
            .inner
            .write()
            .children
            .try_insert(cache_key, Arc::downgrade(&target_arc));
        Ok(())
    }

    fn statfs(&self) -> Result<FsStat, FsError> {
        let mut base = if let Some(ref upper) = self.upper {
            upper.fs.statfs()?
        } else {
            self.lowers.as_slice()[0].fs.statfs()?
        };
        base.f_type = OVERLAYFS_SUPER_MAGIC;
        base.f_fsid = [self.fs_id as i32, (self.fs_id >> 32) as i32];
        Ok(base)
    }

    fn sync(&self) -> Result<(), FsError> {
        if let Some(ref upper) = self.upper {
            upper.fs.sync()
        } else {
            Ok(())
        }
    }

    fn shutdown_sync(&self) -> Result<(), FsError> {
        if let Some(ref upper) = self.upper {
            // Flush upper layer data without calling `shutdown_sync()` on the
            // shared host filesystem (which may still be mounted elsewhere and,
            // for FUSE, would send FUSE_DESTROY and abort the shared channel).
            upper.fs.sync()
        } else {
            Ok(())
        }
    }

    fn on_finalized(&self) {
        self.finalized.store(true, Ordering::Release);
        let pins = self.backing_pins.lock().take();
        drop(pins);
    }

    fn is_shutdown(&self) -> bool {
        self.finalized.load(Ordering::Acquire)
    }

    fn check_io_health(&self) -> Result<(), FsError> {
        if let Some(ref upper) = self.upper {
            upper.fs.check_io_health()?;
        }
        for lower in self.lowers.as_slice() {
            lower.fs.check_io_health()?;
        }
        Ok(())
    }
}

impl OverlayInode {
    /// Upgrade the stored weak self-handle to a strong `Arc<OverlayInode>` without `unsafe`.
    fn upgrade_self(&self) -> Result<Arc<OverlayInode>, FsError> {
        self.self_weak
            .get()
            .and_then(Weak::upgrade)
            .ok_or(FsError::Invalid)
    }

    /// Return the active data-bearing backing inode: `upper` when present and NOT
    /// metadata-only (`!metacopy`), otherwise the topmost lower data backing inode.
    fn data_backing(&self) -> Result<Arc<dyn Inode>, FsError> {
        let guard = self.inner.read();
        if let Some(ref upper) = guard.upper {
            if !guard.metacopy {
                return Ok(Arc::clone(upper));
            }
        }
        guard
            .lowers
            .as_slice()
            .first()
            .map(|(_, _, ino)| Arc::clone(ino))
            .ok_or(FsError::NotFound)
    }

    /// Return the active metadata-bearing backing inode (`upper` -> `lower_meta` -> topmost lower).
    fn active_backing(&self) -> Result<Arc<dyn Inode>, FsError> {
        let guard = self.inner.read();
        if let Some(ref upper) = guard.upper {
            return Ok(Arc::clone(upper));
        }
        if let Some((_, _, ref meta_ino)) = guard.lower_meta {
            return Ok(Arc::clone(meta_ino));
        }
        guard
            .lowers
            .as_slice()
            .first()
            .map(|(_, _, ino)| Arc::clone(ino))
            .ok_or(FsError::NotFound)
    }

    /// Open a FIFO channel endpoint from the underlying backing inode (traversing
    /// up to `MAX_OVERLAY_STACK_DEPTH` stacked overlay layers) so the returned
    /// `FifoEnd` can be bound directly to this `OverlayInode`'s identity.
    pub(crate) fn open_fifo_end(&self, flags: OpenFlags) -> Result<crate::ramfs::FifoEnd, FsError> {
        let mut cur = self.active_backing()?;
        for _ in 0..=MAX_OVERLAY_STACK_DEPTH {
            if let Some(ram) = cur.as_any().downcast_ref::<crate::ramfs::RamFsInode>() {
                return ram.open_fifo_end(flags);
            }
            if let Some(ovl) = cur.as_any().downcast_ref::<OverlayInode>() {
                cur = ovl.active_backing()?;
                continue;
            }
            return Err(FsError::NotSupported);
        }
        Err(FsError::NotSupported)
    }

    fn upgrade_fs(&self) -> Result<Arc<OverlayFs>, FsError> {
        self.fs.get().and_then(Weak::upgrade).ok_or(FsError::Io)
    }

    fn parent_ino_for_dotdot(&self) -> u64 {
        self.inner
            .read()
            .parent
            .as_ref()
            .map(|(p, _)| p.ino)
            .unwrap_or(self.ino)
    }

    /// Scan merged directory entries coherently against concurrent overlay
    /// directory mutations. Optimistically retries while `self.dir_gen` changes
    /// or is odd (mutation in progress), then falls back to `topology::read()`
    /// so a torn positional scan (e.g. shifted RamFS BTreeMap offsets) is never
    /// returned or pinned.
    fn scan_consistent_entries(
        &self,
        fs: &OverlayFs,
    ) -> Result<Option<(u64, AdmittedMap<EntryName, (u64, FileType)>)>, FsError> {
        const MAX_OPTIMISTIC_ATTEMPTS: usize = 4;
        for _ in 0..MAX_OPTIMISTIC_ATTEMPTS {
            let gen_before = self.dir_gen.load(Ordering::Acquire);
            if (gen_before & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            if self.inner.read().removed {
                return Ok(None);
            }
            let entries = match fs.collect_merged_entries_with_gen(self, Some(gen_before)) {
                Ok(e) => e,
                Err(FsError::Again) => continue,
                Err(e) => return Err(e),
            };
            let gen_after = self.dir_gen.load(Ordering::Acquire);
            if gen_before == gen_after {
                if self.inner.read().removed {
                    return Ok(None);
                }
                return Ok(Some((gen_before, entries)));
            }
        }
        let _topo = crate::topology::read();
        if self.inner.read().removed {
            return Ok(None);
        }
        let gen_stable = self.dir_gen.load(Ordering::Acquire);
        let entries = fs.collect_merged_entries_with_gen(self, None)?;
        Ok(Some((gen_stable, entries)))
    }

    /// Build a fresh, mutation-consistent merged snapshot directly from backing
    /// layers without consulting or mutating the shared `OverlayInode::readdir_cache`.
    /// Used by `OverlayOpenDirInode` so rewind (`offset == 0`) and fresh opens
    /// always observe live dynamic lower layers (such as `procfs`) and closing
    /// the directory FD releases snapshot memory immediately.
    fn build_merged_snapshot(
        &self,
    ) -> Result<Option<Arc<AdmittedVec<(EntryName, u64, FileType)>>>, FsError> {
        let fs = self.upgrade_fs()?;
        let Some((_gen, entries)) = self.scan_consistent_entries(&fs)? else {
            return Ok(None);
        };
        let mut vec: AdmittedVec<(EntryName, u64, FileType)> = AdmittedVec::new(HeapClass::Vfs);
        vec.try_reserve_exact(entries.len())
            .map_err(|_| FsError::NoMem)?;
        for (name, &(ino, file_type)) in entries.iter() {
            let cloned_name = EntryName::try_new(name.as_str())?;
            vec.try_push((cloned_name, ino, file_type))
                .map_err(|_| FsError::NoMem)?;
        }
        let snapshot = Arc::try_new(vec).map_err(|_| FsError::NoMem)?;
        Ok(Some(snapshot))
    }

    /// Return a generation-matched merged directory snapshot for direct
    /// `OverlayInode::readdir*` callers, populating `self.inner.readdir_cache`
    /// once per quiescent `self.dir_gen`.
    fn get_or_build_merged_snapshot(
        &self,
        clear_on_eof: bool,
        idx_hint: usize,
    ) -> Result<Option<Arc<AdmittedVec<(EntryName, u64, FileType)>>>, FsError> {
        let cur_gen = self.dir_gen.load(Ordering::Acquire);
        if (cur_gen & 1) == 0 {
            let guard = self.inner.read();
            if guard.removed {
                return Ok(None);
            }
            if let Some((cached_gen, ref entries)) = guard.readdir_cache {
                if cached_gen == cur_gen {
                    let snap = Arc::clone(entries);
                    drop(guard);
                    if clear_on_eof && idx_hint >= snap.len() {
                        let mut wguard = self.inner.write();
                        if matches!(wguard.readdir_cache, Some((g, _)) if g == cur_gen) {
                            wguard.readdir_cache = None;
                        }
                        return Ok(None);
                    }
                    return Ok(Some(snap));
                }
            }
        }

        let fs = self.upgrade_fs()?;
        let Some((gen_scanned, entries)) = self.scan_consistent_entries(&fs)? else {
            return Ok(None);
        };
        let total = entries.len();
        if clear_on_eof && idx_hint >= total {
            return Ok(None);
        }

        let mut vec: AdmittedVec<(EntryName, u64, FileType)> = AdmittedVec::new(HeapClass::Vfs);
        vec.try_reserve_exact(total).map_err(|_| FsError::NoMem)?;
        for (name, &(ino, file_type)) in entries.iter() {
            let cloned_name = EntryName::try_new(name.as_str())?;
            vec.try_push((cloned_name, ino, file_type))
                .map_err(|_| FsError::NoMem)?;
        }
        let snapshot = Arc::try_new(vec).map_err(|_| FsError::NoMem)?;
        if !clear_on_eof || idx_hint + 1 < total {
            if (gen_scanned & 1) == 0 && self.dir_gen.load(Ordering::Acquire) == gen_scanned {
                let mut wguard = self.inner.write();
                if !wguard.removed {
                    wguard.readdir_cache = Some((gen_scanned, Arc::clone(&snapshot)));
                }
            }
        }
        Ok(Some(snapshot))
    }
}

#[inline]
fn overlay_file_type_to_dt(ft: FileType) -> u8 {
    match ft {
        FileType::Regular => 8,     // DT_REG
        FileType::Directory => 4,   // DT_DIR
        FileType::Symlink => 10,    // DT_LNK
        FileType::Fifo => 1,        // DT_FIFO
        FileType::Socket => 12,     // DT_SOCK
        FileType::CharDevice => 2,  // DT_CHR
        FileType::BlockDevice => 6, // DT_BLK
    }
}

fn serialize_overlay_dirent64_batch(
    self_ino: u64,
    parent_ino: u64,
    start_offset: usize,
    dst: &mut [core::mem::MaybeUninit<u8>],
    snapshot: Option<&[(EntryName, u64, FileType)]>,
) -> Option<Result<(usize, usize), FsError>> {
    const HEADER: usize = kernel_core::syscall::LINUX_DIRENT64_NAME_OFFSET;
    const DT_DIR: u8 = 4;

    if i64::try_from(start_offset.saturating_add(2)).is_err() {
        return None;
    }
    let mut pos = 0usize;
    let mut offset = start_offset;
    let write_rec = |dst: &mut [core::mem::MaybeUninit<u8>],
                     pos: &mut usize,
                     ino: u64,
                     next: usize,
                     d_type: u8,
                     name: &[u8]|
     -> Result<bool, FsError> {
        let next_cookie = i64::try_from(next).map_err(|_| FsError::Invalid)?;
        let reclen = (HEADER + name.len() + 1 + 7) & !7;
        if reclen > u16::MAX as usize {
            return Err(FsError::Invalid);
        }
        if *pos == 0 && reclen > dst.len() {
            return Err(FsError::Invalid);
        }
        if *pos + reclen > dst.len() {
            return Ok(false);
        }
        unsafe {
            let p = dst.as_mut_ptr().add(*pos).cast::<u8>();
            core::ptr::write_unaligned(p.add(reclen - 8).cast::<u64>(), 0u64);
            core::ptr::write_unaligned(p.cast::<u64>(), ino);
            core::ptr::write_unaligned(p.add(8).cast::<i64>(), next_cookie);
            core::ptr::write_unaligned(p.add(16).cast::<u16>(), reclen as u16);
            p.add(18).write(d_type);
            let nlen = name.len();
            // lint-repr-c-copy: allow (raw filename bytes)
            core::ptr::copy_nonoverlapping(name.as_ptr(), p.add(HEADER), nlen);
        }
        *pos += reclen;
        Ok(true)
    };

    if offset == 0 {
        match write_rec(dst, &mut pos, self_ino, 1, DT_DIR, b".") {
            Ok(true) => offset = 1,
            Ok(false) => return Some(Ok((pos, offset))),
            Err(e) => return Some(Err(e)),
        }
    }
    if offset == 1 {
        match write_rec(dst, &mut pos, parent_ino, 2, DT_DIR, b"..") {
            Ok(true) => offset = 2,
            Ok(false) => return Some(Ok((pos, offset))),
            Err(e) => return Some(Err(e)),
        }
    }
    if let Some(entries) = snapshot {
        let start_idx = offset - 2;
        if start_idx < entries.len() {
            for (name, ino, ft) in &entries[start_idx..] {
                match write_rec(
                    dst,
                    &mut pos,
                    *ino,
                    offset + 1,
                    overlay_file_type_to_dt(*ft),
                    name.as_str().as_bytes(),
                ) {
                    Ok(true) => offset += 1,
                    Ok(false) => break,
                    Err(e) => return Some(Err(e)),
                }
            }
        }
    }
    Some(Ok((pos, offset)))
}

fn serialize_overlay_dirent_legacy_batch(
    self_ino: u64,
    parent_ino: u64,
    start_offset: usize,
    dst: &mut [core::mem::MaybeUninit<u8>],
    snapshot: Option<&[(EntryName, u64, FileType)]>,
) -> Option<Result<(usize, usize), FsError>> {
    const HEADER: usize = 18;
    const DT_DIR: u8 = 4;

    if i64::try_from(start_offset.saturating_add(2)).is_err() {
        return None;
    }
    let mut pos = 0usize;
    let mut offset = start_offset;
    let write_rec = |dst: &mut [core::mem::MaybeUninit<u8>],
                     pos: &mut usize,
                     ino: u64,
                     next: usize,
                     d_type: u8,
                     name: &[u8]|
     -> Result<bool, FsError> {
        let next_cookie = i64::try_from(next).map_err(|_| FsError::Invalid)?;
        let raw_len = HEADER
            .checked_add(name.len())
            .and_then(|v| v.checked_add(2))
            .ok_or(FsError::Invalid)?;
        let reclen = (raw_len + 7) & !7;
        if reclen > u16::MAX as usize {
            return Err(FsError::Invalid);
        }
        if *pos == 0 && reclen > dst.len() {
            return Err(FsError::Invalid);
        }
        if *pos + reclen > dst.len() {
            return Ok(false);
        }
        unsafe {
            let p = dst.as_mut_ptr().add(*pos).cast::<u8>();
            core::ptr::write_unaligned(p.add(reclen - 8).cast::<u64>(), 0u64);
            core::ptr::write_unaligned(p.cast::<u64>(), ino);
            core::ptr::write_unaligned(p.add(8).cast::<i64>(), next_cookie);
            core::ptr::write_unaligned(p.add(16).cast::<u16>(), reclen as u16);
            let nlen = name.len();
            let dp = p.add(HEADER);
            // lint-repr-c-copy: allow (raw filename bytes)
            core::ptr::copy_nonoverlapping(name.as_ptr(), dp, nlen);
            dp.add(nlen).write(0);
            p.add(reclen - 1).write(d_type);
        }
        *pos += reclen;
        Ok(true)
    };

    if offset == 0 {
        match write_rec(dst, &mut pos, self_ino, 1, DT_DIR, b".") {
            Ok(true) => offset = 1,
            Ok(false) => return Some(Ok((pos, offset))),
            Err(e) => return Some(Err(e)),
        }
    }
    if offset == 1 {
        match write_rec(dst, &mut pos, parent_ino, 2, DT_DIR, b"..") {
            Ok(true) => offset = 2,
            Ok(false) => return Some(Ok((pos, offset))),
            Err(e) => return Some(Err(e)),
        }
    }
    if let Some(entries) = snapshot {
        let start_idx = offset - 2;
        if start_idx < entries.len() {
            for (name, ino, ft) in &entries[start_idx..] {
                match write_rec(
                    dst,
                    &mut pos,
                    *ino,
                    offset + 1,
                    overlay_file_type_to_dt(*ft),
                    name.as_str().as_bytes(),
                ) {
                    Ok(true) => offset += 1,
                    Ok(false) => break,
                    Err(e) => return Some(Err(e)),
                }
            }
        }
    }
    Some(Ok((pos, offset)))
}

/// Per-open-directory OverlayFS wrapper pinning its merged directory snapshot
/// from the first real entry until rewind (`offset == 0`) or close.
///
/// Pinning the snapshot per open file description ensures:
/// 1. POSIX-consistent cookies: unlinking entries while iterating with
///    `getdents`/`getdents64` never shifts offsets or skips remaining entries.
/// 2. Zero redundant layer rescans across mutations in the same or unrelated
///    directories while the listing runs.
struct OverlayOpenDirInode {
    inode: Arc<OverlayInode>,
    /// `(rewind_gen, pinned_snapshot)` so a concurrent rewind (`offset == 0`)
    /// invalidates any in-flight scan started before the rewind and prevents
    /// an older scan from overwriting the post-rewind snapshot.
    snapshot: Mutex<(u64, Option<Arc<AdmittedVec<(EntryName, u64, FileType)>>>)>,
}

impl OverlayOpenDirInode {
    fn invalidate_snapshot(&self) {
        let mut state = self.snapshot.lock();
        state.0 = state.0.wrapping_add(1);
        state.1 = None;
    }

    fn ensure_snapshot(
        &self,
    ) -> Result<Option<Arc<AdmittedVec<(EntryName, u64, FileType)>>>, FsError> {
        let snap_gen = {
            let state = self.snapshot.lock();
            if let Some(existing) = state.1.as_ref() {
                return Ok(Some(Arc::clone(existing)));
            }
            state.0
        };
        let snap = self.inode.build_merged_snapshot()?;
        let mut state = self.snapshot.lock();
        if state.0 == snap_gen {
            if let Some(existing) = state.1.as_ref() {
                // Another concurrent scan in the same rewind generation
                // already pinned a snapshot; adopt it even if this scan saw
                // `None` (concurrent removal) so cookies stay coherent.
                return Ok(Some(Arc::clone(existing)));
            }
            if let Some(ref s) = snap {
                state.1 = Some(Arc::clone(s));
            }
        }
        Ok(snap)
    }
}

impl Inode for OverlayOpenDirInode {
    fn ino(&self) -> u64 {
        self.inode.ino
    }

    fn fs_id(&self) -> u64 {
        self.inode.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        self.inode.stat()
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        self.inode.clone().open(flags, prepared)
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn is_file(&self) -> bool {
        false
    }

    fn is_symlink(&self) -> bool {
        false
    }

    fn persistent_inode(&self) -> Option<Arc<dyn Inode>> {
        Some(Arc::clone(&self.inode) as Arc<dyn Inode>)
    }

    fn supports_dirent64_batch(&self) -> bool {
        true
    }

    fn supports_dirent64_leaf_fast(&self) -> bool {
        // Backing layers may be dynamic (e.g. `procfs` reacquiring the caller's
        // `FilesTable` spinlock) or disk-backed; never enumerate under `FilesTable`.
        false
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if offset == 0 {
            self.invalidate_snapshot();
            return Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name(".")?,
                    ino: self.inode.ino,
                    file_type: FileType::Directory,
                },
            )));
        }
        if offset == 1 {
            return Ok(Some((
                2,
                DirEntry {
                    name: crate::types::try_dirent_name("..")?,
                    ino: self.inode.parent_ino_for_dotdot(),
                    file_type: FileType::Directory,
                },
            )));
        }
        let idx = offset - 2;
        let Some(entries) = self.ensure_snapshot()? else {
            return Ok(None);
        };
        if let Some((name, ino, file_type)) = entries.get(idx) {
            return Ok(Some((
                offset + 1,
                DirEntry {
                    name: crate::types::try_dirent_name(name.as_str())?,
                    ino: *ino,
                    file_type: *file_type,
                },
            )));
        }
        Ok(None)
    }

    fn readdir_dirent64_batch(
        &self,
        start_offset: usize,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, usize), FsError>> {
        if start_offset == 0 {
            self.invalidate_snapshot();
        }
        let snap = match self.ensure_snapshot() {
            Ok(s) => s,
            Err(e) => return Some(Err(e)),
        };
        let slice = snap.as_ref().map(|v| v.as_slice());
        serialize_overlay_dirent64_batch(
            self.inode.ino,
            self.inode.parent_ino_for_dotdot(),
            start_offset,
            dst,
            slice,
        )
    }

    fn readdir_dirent_legacy_batch(
        &self,
        start_offset: usize,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, usize), FsError>> {
        if start_offset == 0 {
            self.invalidate_snapshot();
        }
        let snap = match self.ensure_snapshot() {
            Ok(s) => s,
            Err(e) => return Some(Err(e)),
        };
        let slice = snap.as_ref().map(|v| v.as_slice());
        serialize_overlay_dirent_legacy_batch(
            self.inode.ino,
            self.inode.parent_ino_for_dotdot(),
            start_offset,
            dst,
            slice,
        )
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::IsDir)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::IsDir)
    }

    fn setattr(&self, attr: &SetAttr, context: &MutationContext<'_>) -> Result<(), FsError> {
        self.inode.setattr(attr, context)
    }

    fn flush_buffered(&self) -> Result<(), FsError> {
        self.inode.flush_buffered()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Inode for OverlayInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let (backing, lower_data, is_merged_dir, is_removed) = {
            let guard = self.inner.read();
            let (backing, lower_data) = if let Some(ref upper) = guard.upper {
                let ld = if guard.metacopy {
                    guard
                        .lowers
                        .as_slice()
                        .first()
                        .map(|(_, _, ino)| Arc::clone(ino))
                } else {
                    None
                };
                (Arc::clone(upper), ld)
            } else if let Some((_, _, ref meta_ino)) = guard.lower_meta {
                let ld = guard
                    .lowers
                    .as_slice()
                    .first()
                    .map(|(_, _, ino)| Arc::clone(ino));
                (Arc::clone(meta_ino), ld)
            } else {
                let first = guard
                    .lowers
                    .as_slice()
                    .first()
                    .map(|(_, _, ino)| Arc::clone(ino))
                    .ok_or(FsError::NotFound)?;
                (first, None)
            };
            let merged = self.file_type == FileType::Directory
                && !guard.removed
                && !guard.opaque
                && !guard.lowers.is_empty()
                && (guard.upper.is_some() || guard.lowers.len() > 1);
            (backing, lower_data, merged, guard.removed)
        };
        let mut st = backing.stat()?;
        if let Some(lower_ino) = lower_data {
            let lower_st = lower_ino.stat()?;
            st.size = lower_st.size;
            st.blocks = lower_st.blocks;
        }
        st.dev = self.fs_id;
        st.ino = self.ino;
        if is_removed {
            st.nlink = 0;
        } else if is_merged_dir {
            // Linux OverlayFS convention: merged directories report `st_nlink = 1`
            // so directory walkers (`find`/`fts`) do not skip lower subdirectories.
            st.nlink = 1;
        }
        Ok(st)
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if self.file_type == FileType::Directory {
            if flags.is_writable() {
                return Err(FsError::IsDir);
            }
            if flags.is_path() {
                let inode: Arc<dyn Inode> = self;
                return Ok(prepared.finalize(inode, flags, false));
            }
            let open_dir = Arc::try_new(OverlayOpenDirInode {
                inode: self,
                snapshot: Mutex::new((0, None)),
            })
            .map_err(|_| FsError::NoMem)?;
            let inode: Arc<dyn Inode> = open_dir;
            return Ok(prepared.finalize(inode, flags, false));
        }

        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }

        match self.file_type {
            FileType::Socket => return Err(FsError::NoDevice),
            FileType::CharDevice | FileType::BlockDevice => return Err(FsError::NotSupported),
            FileType::Fifo => {
                // Open the backing FIFO channel endpoint and finalize on `self`
                // (`OverlayInode`) so `prepared.owner.fs_id() == inode.fs_id()`.
                let prepared = prepared.try_reserve_extra()?;
                let end = self.open_fifo_end(flags)?;
                let inode: Arc<dyn Inode> = self;
                return prepared.finalize_fifo(inode, flags, end);
            }
            FileType::Regular => {
                // Writable opens without `O_TRUNC` trigger full data copy-up here
                // (including lazy data copy-up for `metacopy` upper files).
                // For `O_TRUNC`, defer copy-up/truncation until `finish_open_using()`
                // calls `truncate(0)` after LSM, Landlock, swap-file, and FD/cap checks
                // succeed (KSA-004 atomic open contract), failing fast only on RO mounts.
                if flags.is_writable() {
                    let fs = self.upgrade_fs()?;
                    if flags.is_truncate() {
                        let _ = fs.upper_layer()?;
                    } else {
                        fs.copy_up_data_standalone(&self, false)?;
                    }
                }
            }
            FileType::Directory | FileType::Symlink => {}
        }

        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn is_dir(&self) -> bool {
        self.file_type == FileType::Directory
    }

    fn is_file(&self) -> bool {
        self.file_type == FileType::Regular
    }

    fn is_symlink(&self) -> bool {
        self.file_type == FileType::Symlink
    }

    fn supports_dirent64_batch(&self) -> bool {
        self.file_type == FileType::Directory
    }

    fn supports_dirent64_leaf_fast(&self) -> bool {
        // Backing layers may be dynamic (e.g. `procfs` reacquiring the caller's
        // `FilesTable` spinlock) or disk-backed; never enumerate under `FilesTable`.
        false
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if self.file_type != FileType::Directory {
            return Err(FsError::NotDir);
        }
        if offset == 0 {
            // Rewind / fresh directory open: drop any cached snapshot so
            // subsequent reads reflect the current merged directory contents.
            self.inner.write().readdir_cache = None;
            return Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name(".")?,
                    ino: self.ino,
                    file_type: FileType::Directory,
                },
            )));
        }
        if offset == 1 {
            return Ok(Some((
                2,
                DirEntry {
                    name: crate::types::try_dirent_name("..")?,
                    ino: self.parent_ino_for_dotdot(),
                    file_type: FileType::Directory,
                },
            )));
        }

        let idx = offset - 2;
        let Some(entries) = self.get_or_build_merged_snapshot(true, idx)? else {
            return Ok(None);
        };
        let Some((name, ino, file_type)) = entries.get(idx) else {
            return Ok(None);
        };
        Ok(Some((
            offset + 1,
            DirEntry {
                name: crate::types::try_dirent_name(name.as_str())?,
                ino: *ino,
                file_type: *file_type,
            },
        )))
    }

    fn readdir_dirent64_batch(
        &self,
        start_offset: usize,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, usize), FsError>> {
        if self.file_type != FileType::Directory {
            return Some(Err(FsError::NotDir));
        }
        if start_offset == 0 {
            self.inner.write().readdir_cache = None;
        }
        let idx_hint = start_offset.saturating_sub(2);
        let snap = match self.get_or_build_merged_snapshot(true, idx_hint) {
            Ok(s) => s,
            Err(e) => return Some(Err(e)),
        };
        let slice = snap.as_ref().map(|v| v.as_slice());
        let res = serialize_overlay_dirent64_batch(
            self.ino,
            self.parent_ino_for_dotdot(),
            start_offset,
            dst,
            slice,
        );
        if let Some(Ok((_, next_off))) = &res {
            if let Some(ref entries) = snap {
                if next_off.saturating_sub(2) >= entries.len() {
                    let cur_gen = self.dir_gen.load(Ordering::Acquire);
                    let mut wguard = self.inner.write();
                    if matches!(wguard.readdir_cache, Some((g, _)) if g == cur_gen) {
                        wguard.readdir_cache = None;
                    }
                }
            }
        }
        res
    }

    fn readdir_dirent_legacy_batch(
        &self,
        start_offset: usize,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, usize), FsError>> {
        if self.file_type != FileType::Directory {
            return Some(Err(FsError::NotDir));
        }
        if start_offset == 0 {
            self.inner.write().readdir_cache = None;
        }
        let idx_hint = start_offset.saturating_sub(2);
        let snap = match self.get_or_build_merged_snapshot(true, idx_hint) {
            Ok(s) => s,
            Err(e) => return Some(Err(e)),
        };
        let slice = snap.as_ref().map(|v| v.as_slice());
        let res = serialize_overlay_dirent_legacy_batch(
            self.ino,
            self.parent_ino_for_dotdot(),
            start_offset,
            dst,
            slice,
        );
        if let Some(Ok((_, next_off))) = &res {
            if let Some(ref entries) = snap {
                if next_off.saturating_sub(2) >= entries.len() {
                    let cur_gen = self.dir_gen.load(Ordering::Acquire);
                    let mut wguard = self.inner.write();
                    if matches!(wguard.readdir_cache, Some((g, _)) if g == cur_gen) {
                        wguard.readdir_cache = None;
                    }
                }
            }
        }
        res
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let backing = self.data_backing()?;
        backing.read_at(offset, buf)
    }

    fn pin_data_backing(&self) -> Option<Arc<dyn Inode>> {
        let b = self.data_backing().ok()?;
        Some(b.pin_data_backing().unwrap_or(b))
    }

    fn prepare_io_copy_up_unlocked(&self, data_required: bool) -> Result<bool, FsError> {
        if self.file_type != FileType::Regular {
            return Ok(false);
        }
        let fs = self.upgrade_fs()?;
        let (needs_data_copy, already_promoted) = {
            let guard = self.inner.read();
            if guard.removed {
                return Err(FsError::NotFound);
            }
            match guard.upper {
                Some(_) => {
                    let needs = data_required && guard.metacopy;
                    (needs, !needs)
                }
                None => (data_required || !fs.config.metacopy, false),
            }
        };
        if !needs_data_copy {
            // If another task already finished promoting this regular inode to
            // upper before we entered unlocked preparation, return `Ok(true)`
            // so the caller retries cleanly instead of propagating spurious
            // `EAGAIN` (bounded by the caller's retry cap).
            return Ok(already_promoted);
        }
        fs.copy_up_data_standalone(self, false)?;
        Ok(true)
    }

    fn is_io_throttled(&self, op: kernel_core::cgroup::IoDirection) -> bool {
        match op {
            kernel_core::cgroup::IoDirection::Read => self
                .data_backing()
                .ok()
                .is_some_and(|b| b.is_io_throttled(op)),
            kernel_core::cgroup::IoDirection::Write => {
                {
                    let guard = self.inner.read();
                    if let Some(ref upper) = guard.upper {
                        return upper.is_io_throttled(op);
                    }
                }
                if let Ok(fs) = self.upgrade_fs() {
                    fs.upper_layer()
                        .ok()
                        .is_some_and(|upper| upper.root.is_io_throttled(op))
                } else {
                    false
                }
            }
        }
    }

    fn io_device_key(
        &self,
        op: kernel_core::cgroup::IoDirection,
    ) -> kernel_core::cgroup::IoDeviceKey {
        match op {
            kernel_core::cgroup::IoDirection::Read => self
                .data_backing()
                .ok()
                .map(|b| crate::traits::inode_io_device_key(&b, op))
                .unwrap_or(kernel_core::cgroup::IoDeviceKey::WILDCARD),
            kernel_core::cgroup::IoDirection::Write => {
                {
                    let guard = self.inner.read();
                    if let Some(ref upper) = guard.upper {
                        return crate::traits::inode_io_device_key(upper, op);
                    }
                }
                if let Ok(fs) = self.upgrade_fs() {
                    fs.upper_layer()
                        .ok()
                        .map(|upper| crate::traits::inode_io_device_key(&upper.root, op))
                        .unwrap_or(kernel_core::cgroup::IoDeviceKey::WILDCARD)
                } else {
                    kernel_core::cgroup::IoDeviceKey::WILDCARD
                }
            }
        }
    }

    fn direct_io_align(&self) -> Option<usize> {
        if self.file_type != FileType::Regular {
            return None;
        }
        self.data_backing().ok()?.direct_io_align()
    }

    fn read_direct_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let backing = self.data_backing()?;
        backing.read_direct_at(offset, buf)
    }

    fn write_direct_at(&self, offset: u64, data: &[u8], sync: bool) -> Result<usize, FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_data_standalone(self, false)?;
        upper.write_direct_at(offset, data, sync)
    }

    fn append_write_direct(&self, data: &[u8], sync: bool) -> Result<(usize, u64), FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_data_standalone(self, false)?;
        upper.append_write_direct(data, sync)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_data_standalone(self, false)?;
        upper.write_at(offset, data)
    }

    fn write_buffered_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_data_standalone(self, false)?;
        upper.write_buffered_at(offset, data)
    }

    fn append_write(&self, data: &[u8]) -> Result<(usize, u64), FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_data_standalone(self, false)?;
        upper.append_write(data)
    }

    fn append_write_buffered(&self, data: &[u8]) -> Result<(usize, u64), FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_data_standalone(self, false)?;
        upper.append_write_buffered(data)
    }

    fn append_write_limited(
        &self,
        data: &[u8],
        max_file_size: u64,
        direct_align: Option<usize>,
        sync: bool,
    ) -> Result<Option<(usize, u64)>, FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_data_standalone(self, false)?;
        upper.append_write_limited(data, max_file_size, direct_align, sync)
    }

    fn append_write_aligned(&self, data: &[u8], align: u64) -> Result<(usize, u64), FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_data_standalone(self, false)?;
        upper.append_write_aligned(data, align)
    }

    fn append_write_buffered_aligned(
        &self,
        data: &[u8],
        align: u64,
    ) -> Result<(usize, u64), FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_data_standalone(self, false)?;
        upper.append_write_buffered_aligned(data, align)
    }

    fn check_acct_appendable(&self, record_len: u64) -> Result<(), FsError> {
        let fs = self.upgrade_fs()?;
        if fs.is_inherently_readonly() {
            return Err(FsError::ReadOnly);
        }
        if !fs.supports_acct_target() {
            return Err(FsError::PermDenied);
        }
        // Inspect the active upper inode (if already copied up) without
        // mutating or triggering copy-up for a lower-only or metacopy file;
        // verify that the logical `size + record_len` fits within the upper
        // filesystem's representable file-size ceiling BEFORE writable open
        // can trigger persistent data copy-up.
        let (upper, is_metacopy) = {
            let guard = self.inner.read();
            (guard.upper.clone(), guard.metacopy)
        };
        let needs_logical_size_check = upper.is_none() || is_metacopy;
        if let Some(up) = upper {
            if crate::traits::inode_is_write_blocked(up.as_ref()) {
                return Err(FsError::Busy);
            }
            up.check_acct_appendable(record_len)?;
        }
        if needs_logical_size_check {
            if let Some(ref upper_layer) = fs.upper {
                let cur_size = self.stat()?.size;
                let end = cur_size.checked_add(record_len).ok_or(FsError::Invalid)?;
                if end > upper_layer.fs.max_acct_file_size() {
                    return Err(FsError::Invalid);
                }
            }
        }
        Ok(())
    }

    fn truncate(&self, len: u64) -> Result<(), FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_data_standalone(self, len == 0)?;
        upper.truncate(len)
    }

    fn fallocate(&self, mode: i32, offset: u64, len: u64) -> Result<(), FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_data_standalone(self, false)?;
        upper.fallocate(mode, offset, len)
    }

    fn seek_data(&self, offset: u64) -> Result<u64, FsError> {
        let backing = self.data_backing()?;
        backing.seek_data(offset)
    }

    fn seek_hole(&self, offset: u64) -> Result<u64, FsError> {
        let backing = self.data_backing()?;
        backing.seek_hole(offset)
    }

    fn flush_buffered(&self) -> Result<(), FsError> {
        if let Some(upper) = self.inner.read().upper.clone() {
            upper.flush_buffered()
        } else {
            Ok(())
        }
    }

    fn setattr(&self, attr: &SetAttr, context: &MutationContext<'_>) -> Result<(), FsError> {
        let fs = self.upgrade_fs()?;
        let use_metacopy = fs.config.metacopy && self.file_type == FileType::Regular;
        let may_mutate_upper = {
            let guard = self.inner.read();
            guard.upper.is_none() || (guard.metacopy && !use_metacopy)
        };
        struct UpperCacheInvalidateGuard<'a> {
            fs: &'a OverlayFs,
            active: bool,
        }
        impl Drop for UpperCacheInvalidateGuard<'_> {
            fn drop(&mut self) {
                if !self.active {
                    return;
                }
                if let Ok(upper_layer) = self.fs.upper_layer() {
                    if upper_layer.fs.overlay_stack_depth() > 0 {
                        crate::cache::invalidate_all();
                    } else {
                        crate::cache::invalidate_fs(upper_layer.fs.fs_id());
                    }
                }
            }
        }
        // Invalidate the backing upper filesystem's dcache/icache on any copy-up
        // (including partial copy-up failures that created parent dirs) under the
        // caller's active topology write lock so direct lookups of `/upper/...`
        // never observe a stale `ENOENT`.
        let _invalidate_upper = UpperCacheInvalidateGuard {
            fs: &fs,
            active: may_mutate_upper,
        };
        let upper = if use_metacopy {
            fs.copy_up_meta_with_context(self, context)?
        } else {
            fs.copy_up_full_with_context(self, context)?
        };
        upper.setattr(attr, context)?;
        let dirty = setattr_dirty_mask(attr);
        if dirty != 0 {
            if let Ok(upper_layer) = fs.upper_layer() {
                let upper_key = (upper_layer.fs.fs_id(), upper.ino());
                let post_stat = if attr.atime.is_some() || attr.mtime.is_some() {
                    upper.stat().ok()
                } else {
                    None
                };
                let mut promos = fs.metacopy_promos.lock();
                if let Some(promo) = promos.get_mut(&upper_key) {
                    promo.dirty_mask |= dirty;
                    if attr.atime.is_some() {
                        promo.override_atime = post_stat.as_ref().map(|s| s.atime).or(attr.atime);
                    }
                    if attr.mtime.is_some() {
                        promo.override_mtime = post_stat.as_ref().map(|s| s.mtime).or(attr.mtime);
                    }
                }
            }
        }
        Ok(())
    }

    fn mmap_pin_backing(&self, _require_write: bool) -> Result<Option<Arc<dyn Inode>>, FsError> {
        Ok(Some(self.data_backing()?))
    }

    fn mmap_get_page(&self, page_index: u64) -> Result<Arc<mm::PageCacheEntry>, FsError> {
        self.data_backing()?.mmap_get_page(page_index)
    }

    fn mmap_sync_page(
        &self,
        page_index: u64,
        page: &mm::PageCacheEntry,
        sync_to_disk: bool,
    ) -> Result<(), FsError> {
        self.data_backing()?
            .mmap_sync_page(page_index, page, sync_to_disk)
    }

    fn mmap_sync_file(&self) -> Result<(), FsError> {
        let guard = self.inner.read();
        if let Some(ref upper) = guard.upper {
            if !guard.metacopy {
                let upper = Arc::clone(upper);
                drop(guard);
                return upper.mmap_sync_file();
            }
        }
        Ok(())
    }

    fn try_mmap_shared_attach(&self, writable: bool) -> Result<(), FsError> {
        if writable {
            // Writable MAP_SHARED requires an already-data-copied-up upper inode
            // (guaranteed by `OverlayInode::open` for `O_RDWR`); never acquire
            // `topology::write()` here because callers may hold mm/PCB locks.
            let guard = self.inner.read();
            if guard.metacopy {
                return Err(FsError::ReadOnly);
            }
            let upper = guard.upper.clone().ok_or(FsError::ReadOnly)?;
            drop(guard);
            upper.try_mmap_shared_attach(true)
        } else {
            let mut guard = self.inner.write();
            if let Some(ref upper) = guard.upper {
                if !guard.metacopy {
                    let upper = Arc::clone(upper);
                    drop(guard);
                    return upper.try_mmap_shared_attach(false);
                }
            }
            let lower = guard
                .lowers
                .as_slice()
                .first()
                .map(|(_, _, ino)| Arc::clone(ino))
                .ok_or(FsError::NotFound)?;
            lower.try_mmap_shared_attach(false)?;
            guard.ro_mmap_lower = Some(lower);
            guard.ro_mmap_lower_count = guard.ro_mmap_lower_count.saturating_add(1);
            Ok(())
        }
    }

    fn try_mmap_shared_upgrade_writable(&self) -> Result<(), FsError> {
        let guard = self.inner.read();
        if guard.metacopy {
            return Err(FsError::ReadOnly);
        }
        let upper = guard.upper.clone().ok_or(FsError::ReadOnly)?;
        drop(guard);
        upper.try_mmap_shared_upgrade_writable()
    }

    fn mmap_shared_detach_with_mode(&self, writable: bool) {
        if writable {
            if let Some(upper) = self.inner.read().upper.clone() {
                upper.mmap_shared_detach_with_mode(true);
            }
        } else {
            let backing = {
                let mut guard = self.inner.write();
                if guard.ro_mmap_lower_count > 0 {
                    guard.ro_mmap_lower_count -= 1;
                    if guard.ro_mmap_lower_count == 0 {
                        guard.ro_mmap_lower.take()
                    } else {
                        guard.ro_mmap_lower.clone()
                    }
                } else if !guard.metacopy {
                    guard.upper.clone().or_else(|| {
                        guard
                            .lowers
                            .as_slice()
                            .first()
                            .map(|(_, _, i)| Arc::clone(i))
                    })
                } else {
                    guard
                        .lowers
                        .as_slice()
                        .first()
                        .map(|(_, _, i)| Arc::clone(i))
                }
            };
            if let Some(backing) = backing {
                backing.mmap_shared_detach_with_mode(false);
            }
        }
    }

    fn mmap_shared_rollback_writable(&self) {
        if let Some(upper) = self.inner.read().upper.clone() {
            upper.mmap_shared_rollback_writable();
        }
    }

    fn has_writable_shared_mappings(&self) -> bool {
        self.inner
            .read()
            .upper
            .as_ref()
            .is_some_and(|u| u.has_writable_shared_mappings())
    }

    fn resolve_loop_backing_inode(
        &self,
        writable: bool,
    ) -> Result<Option<Arc<dyn Inode>>, FsError> {
        if self.file_type != FileType::Regular {
            return Err(FsError::Invalid);
        }
        if writable {
            let fs = self.upgrade_fs()?;
            Ok(Some(fs.copy_up_data_standalone(self, false)?))
        } else {
            Ok(Some(self.data_backing()?))
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
#[path = "regression_tests/overlayfs_copyup_readdir.rs"]
mod regression_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ramfs::RamFs;
    use alloc::vec::Vec;

    fn layers(items: &[OverlayLayer]) -> AdmittedVec<OverlayLayer> {
        let mut out = AdmittedVec::new(HeapClass::Vfs);
        for item in items {
            out.try_push(item.clone())
                .map_err(|(err, _)| err)
                .expect("push layer");
        }
        out
    }

    fn make_ramfs_file(fs: &Arc<RamFs>, parent: &Arc<dyn Inode>, name: &str, data: &[u8]) {
        let guard = crate::topology::write();
        let ctx = guard.setup(0, 0);
        let inode = fs
            .create(parent, name, FileMode::regular(0o644), &ctx)
            .expect("create file");
        inode.write_at(0, data).expect("write data");
    }

    fn make_ramfs_dir(fs: &Arc<RamFs>, parent: &Arc<dyn Inode>, name: &str) -> Arc<dyn Inode> {
        let guard = crate::topology::write();
        let ctx = guard.setup(0, 0);
        fs.create(parent, name, FileMode::directory(0o755), &ctx)
            .expect("create dir")
    }

    fn read_all(inode: &Arc<dyn Inode>) -> Vec<u8> {
        let mut buf = [0u8; 4096];
        let n = inode.read_at(0, &mut buf).expect("read_at");
        let mut out = Vec::new();
        out.try_reserve_exact(n).expect("reserve read_all");
        out.extend_from_slice(&buf[..n]);
        out
    }

    #[test]
    fn overlay_multi_lower_precedence_and_readonly_rejection() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let lower1 = RamFs::try_new().expect("lower1");
        let lower2 = RamFs::try_new().expect("lower2");
        make_ramfs_file(&lower1, &lower1.root_inode(), "shared.txt", b"from-lower1");
        make_ramfs_file(&lower2, &lower2.root_inode(), "shared.txt", b"from-lower2");
        make_ramfs_file(&lower2, &lower2.root_inode(), "only2.txt", b"only-in-2");

        let ovl = OverlayFs::try_new(
            layers(&[
                OverlayLayer::standalone(lower1.clone(), lower1.root_inode()),
                OverlayLayer::standalone(lower2.clone(), lower2.root_inode()),
            ]),
            None,
            None,
        )
        .expect("readonly overlay");

        assert!(ovl.is_readonly());
        assert!(ovl.is_inherently_readonly());
        let root = ovl.root_inode();
        // Multi-lower merged root reports st_nlink == 1.
        assert_eq!(root.stat().unwrap().nlink, 1);

        let shared = ovl.lookup(&root, "shared.txt").expect("lookup shared");
        assert_eq!(read_all(&shared), b"from-lower1");
        let only2 = ovl.lookup(&root, "only2.txt").expect("lookup only2");
        assert_eq!(read_all(&only2), b"only-in-2");

        // All writes on a read-only overlay fail with ReadOnly.
        assert_eq!(shared.write_at(0, b"nope"), Err(FsError::ReadOnly));
        assert_eq!(shared.append_write(b"nope"), Err(FsError::ReadOnly));
        assert_eq!(shared.truncate(0), Err(FsError::ReadOnly));
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            assert!(matches!(
                ovl.create(&root, "new.txt", FileMode::regular(0o644), &ctx),
                Err(FsError::ReadOnly)
            ));
        }
        assert_eq!(ovl.statfs().unwrap().f_type, OVERLAYFS_SUPER_MAGIC);
    }

    #[test]
    fn overlay_copy_up_preserves_lower_and_persists_upper() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let lower = RamFs::try_new().expect("lower");
        let upper_fs = RamFs::try_new().expect("upper_fs");
        let upper_root = make_ramfs_dir(&upper_fs, &upper_fs.root_inode(), "upper");
        let work_root = make_ramfs_dir(&upper_fs, &upper_fs.root_inode(), "work");

        let lower_sub = make_ramfs_dir(&lower, &lower.root_inode(), "etc");
        let lower_deep = make_ramfs_dir(&lower, &lower_sub, "app");
        make_ramfs_file(&lower, &lower_deep, "config", b"original-");

        let ovl = OverlayFs::try_new(
            layers(&[OverlayLayer::standalone(lower.clone(), lower.root_inode())]),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                upper_root.clone(),
            )),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                work_root.clone(),
            )),
        )
        .expect("writable overlay");

        let root = ovl.root_inode();
        let etc = ovl.lookup(&root, "etc").expect("lookup etc");
        let app = ovl.lookup(&etc, "app").expect("lookup app");
        let cfg = ovl.lookup(&app, "config").expect("lookup config");
        let ino_before = cfg.ino();

        // Drop intermediate directory handles; strong parent chain must keep ancestors alive.
        drop(etc);
        drop(app);

        // `append_write` triggers iterative ancestor + file copy-up without losing parent links.
        let (written, end_off) = cfg.append_write(b"appended").expect("append copy-up");
        assert_eq!(written, 8);
        assert_eq!(end_off, 17);
        assert_eq!(cfg.ino(), ino_before);
        assert_eq!(read_all(&cfg), b"original-appended");

        // Dropping `cfg` and re-looking it up preserves canonical `st_ino` via `ino_map`.
        drop(cfg);
        let etc2 = ovl.lookup(&root, "etc").expect("re-lookup etc");
        let app2 = ovl.lookup(&etc2, "app").expect("re-lookup app");
        let cfg2 = ovl.lookup(&app2, "config").expect("re-lookup config");
        assert_eq!(cfg2.ino(), ino_before);
        assert_eq!(read_all(&cfg2), b"original-appended");

        // `directory_parent` works even when intermediate ancestors are not externally pinned.
        drop(etc2);
        let dp = ovl
            .directory_parent(&app2)
            .expect("directory_parent")
            .expect("app has parent");
        assert_eq!(dp.name, "app");
        let dp2 = ovl
            .directory_parent(&dp.inode)
            .expect("directory_parent etc")
            .expect("etc has parent");
        assert_eq!(dp2.name, "etc");
        assert_eq!(dp2.inode.ino(), root.ino());

        // Lower layer must remain completely untouched.
        let lower_cfg = lower.lookup(&lower_deep, "config").expect("lower intact");
        assert_eq!(read_all(&lower_cfg), b"original-");

        // Upper layer now holds `/etc/app/config` with the appended content.
        let upper_etc = upper_fs.lookup(&upper_root, "etc").expect("upper etc");
        let upper_app = upper_fs.lookup(&upper_etc, "app").expect("upper app");
        let upper_cfg = upper_fs.lookup(&upper_app, "config").expect("upper config");
        assert_eq!(read_all(&upper_cfg), b"original-appended");
    }

    #[test]
    fn overlay_whiteout_opaque_dir_and_rename_semantics() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let lower = RamFs::try_new().expect("lower");
        let upper_fs = RamFs::try_new().expect("upper_fs");
        let upper_root = make_ramfs_dir(&upper_fs, &upper_fs.root_inode(), "upper");
        let work_root = make_ramfs_dir(&upper_fs, &upper_fs.root_inode(), "work");

        make_ramfs_file(&lower, &lower.root_inode(), "gone.txt", b"delete-me");
        make_ramfs_file(&lower, &lower.root_inode(), "move.txt", b"move-me");
        let lower_dir = make_ramfs_dir(&lower, &lower.root_inode(), "dir");
        make_ramfs_file(&lower, &lower_dir, "secret.txt", b"must-stay-hidden");

        let ovl = OverlayFs::try_new(
            layers(&[OverlayLayer::standalone(lower.clone(), lower.root_inode())]),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                upper_root.clone(),
            )),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                work_root.clone(),
            )),
        )
        .expect("overlay");

        let root = ovl.root_inode();

        // 1. Unlink a lower file AFTER dropping its transient inode handle -> persistent
        //    `ino_map` guarantees `expected_ino` still matches (no EAGAIN).
        let gone_ino = ovl.lookup(&root, "gone.txt").expect("lookup gone").ino();
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            ovl.unlink(&root, "gone.txt", gone_ino, Some(false), &ctx)
                .expect("unlink gone after dropping transient handle");
        }
        assert!(matches!(
            ovl.lookup(&root, "gone.txt"),
            Err(FsError::NotFound)
        ));
        let wh = upper_fs
            .lookup(&upper_root, "gone.txt")
            .expect("whiteout exists in upper");
        assert!(is_whiteout_inode(&wh));

        // 2. Remove lower dir's child, rmdir dir (while keeping `dir` handle open to verify
        //    no lower-entry resurrection AND `fstat(dirfd)` still works with nlink == 0).
        let dir = ovl.lookup(&root, "dir").expect("lookup dir");
        let secret_ino = ovl.lookup(&dir, "secret.txt").expect("lookup secret").ino();
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            assert_eq!(
                ovl.unlink(&root, "dir", dir.ino(), Some(true), &ctx),
                Err(FsError::NotEmpty)
            );
            ovl.unlink(&dir, "secret.txt", secret_ino, Some(false), &ctx)
                .expect("unlink secret");
            ovl.unlink(&root, "dir", dir.ino(), Some(true), &ctx)
                .expect("rmdir dir");
            // Open handle to removed `dir` must not resurrect `secret.txt`, yet `stat()` works.
            assert!(matches!(
                ovl.lookup(&dir, "secret.txt"),
                Err(FsError::NotFound)
            ));
            let removed_stat = dir.stat().expect("stat on removed dirfd must succeed");
            assert_eq!(removed_stat.nlink, 0);
            assert_eq!(removed_stat.ino, dir.ino());

            let fresh_dir = ovl
                .create(&root, "dir", FileMode::directory(0o755), &ctx)
                .expect("mkdir fresh dir");
            assert!(matches!(
                ovl.lookup(&fresh_dir, "secret.txt"),
                Err(FsError::NotFound)
            ));
        }

        // 3. Rename pure-upper directory onto a whiteout (`gone.txt`) succeeds and marks opaque.
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            let upper_dir = ovl
                .create(&root, "fresh_upper_dir", FileMode::directory(0o755), &ctx)
                .expect("mkdir fresh_upper_dir");
            ovl.rename(
                &root,
                "fresh_upper_dir",
                &root,
                "gone.txt",
                false,
                upper_dir.ino(),
                None,
                &ctx,
            )
            .expect("rename dir over whiteout");
        }
        let renamed_dir = ovl.lookup(&root, "gone.txt").expect("lookup renamed dir");
        assert!(renamed_dir.is_dir());

        // 4. Rename lower file -> copies up to dest, leaves whiteout at src.
        let mv_ino = ovl.lookup(&root, "move.txt").expect("lookup move").ino();
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            ovl.rename(
                &root,
                "move.txt",
                &root,
                "moved.txt",
                false,
                mv_ino,
                None,
                &ctx,
            )
            .expect("rename lower file");
        }
        assert!(matches!(
            ovl.lookup(&root, "move.txt"),
            Err(FsError::NotFound)
        ));
        let moved = ovl.lookup(&root, "moved.txt").expect("lookup moved");
        assert_eq!(read_all(&moved), b"move-me");
        assert_eq!(moved.ino(), mv_ino);

        // 5. Repeated atomic-replace rename reclaims overwritten `ino_map` entries (no leak).
        let ino_map_before = ovl.ino_map.read().len();
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            for _ in 0..8 {
                let tmp = ovl
                    .create(&root, "replace_tmp", FileMode::regular(0o644), &ctx)
                    .expect("create replace_tmp");
                let cur_dest = ovl.lookup(&root, "moved.txt").expect("lookup moved");
                ovl.rename(
                    &root,
                    "replace_tmp",
                    &root,
                    "moved.txt",
                    false,
                    tmp.ino(),
                    Some(cur_dest.ino()),
                    &ctx,
                )
                .expect("atomic replace rename");
            }
        }
        assert!(
            ovl.ino_map.read().len() <= ino_map_before,
            "ino_map must reclaim overwritten upper entries on rename (after={}, before={})",
            ovl.ino_map.read().len(),
            ino_map_before
        );

        // 6. Hardlink self-rename is a no-op and hardlinks share canonical st_ino.
        let moved_now = ovl.lookup(&root, "moved.txt").expect("lookup moved now");
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            ovl.link(&root, "moved_link.txt", &moved_now, &ctx)
                .expect("hardlink");
            let linked = ovl
                .lookup(&root, "moved_link.txt")
                .expect("lookup hardlink");
            assert_eq!(linked.ino(), moved_now.ino());
            ovl.rename(
                &root,
                "moved.txt",
                &root,
                "moved_link.txt",
                false,
                moved_now.ino(),
                Some(linked.ino()),
                &ctx,
            )
            .expect("hardlink self-rename is no-op");
        }
        assert!(ovl.lookup(&root, "moved.txt").is_ok());
        assert!(ovl.lookup(&root, "moved_link.txt").is_ok());

        // 7. Merged readdir returns sorted entries with canonical `d_ino == stat().ino`.
        let mut entries = Vec::new();
        let mut off = 0usize;
        while let Some((next, entry)) = root.readdir(off).expect("readdir") {
            entries.push(entry);
            off = next;
        }
        let non_dot: Vec<&str> = entries.iter().skip(2).map(|e| e.name.as_str()).collect();
        assert_eq!(
            non_dot,
            alloc::vec!["dir", "gone.txt", "moved.txt", "moved_link.txt"]
        );
        for e in entries.iter().skip(2) {
            let looked = ovl.lookup(&root, &e.name).expect("lookup dirent");
            assert_eq!(
                e.ino,
                looked.ino(),
                "d_ino must match st_ino for {}",
                e.name
            );
        }
    }

    #[test]
    fn overlay_fifo_open_preserves_overlay_identity_without_panic() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let lower = RamFs::try_new().expect("lower");
        let upper_fs = RamFs::try_new().expect("upper_fs");
        let upper_root = make_ramfs_dir(&upper_fs, &upper_fs.root_inode(), "upper");
        let work_root = make_ramfs_dir(&upper_fs, &upper_fs.root_inode(), "work");

        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            lower
                .create(
                    &lower.root_inode(),
                    "pipe.fifo",
                    FileMode::fifo(0o644),
                    &ctx,
                )
                .expect("mkfifo in lower");
        }

        let ovl = OverlayFs::try_new(
            layers(&[OverlayLayer::standalone(lower.clone(), lower.root_inode())]),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                upper_root.clone(),
            )),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                work_root.clone(),
            )),
        )
        .expect("overlay");

        let fifo = ovl
            .lookup(&ovl.root_inode(), "pipe.fifo")
            .expect("lookup fifo");
        let prepared = PreparedFileHandle::try_new()
            .expect("prepare handle")
            .bind_filesystem(ovl.clone() as Arc<dyn FileSystem>);
        let fd = fifo
            .clone()
            .open(
                OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK),
                prepared,
            )
            .expect("open overlay FIFO must not panic");
        use kernel_core::FileOps;
        let handle = fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("FileHandle");
        assert_eq!(handle.inode().fs_id(), ovl.fs_id());
        assert_eq!(handle.inode().ino(), fifo.ino());
        assert_eq!(handle.write(b"hi").expect("fifo write"), 2);
        let mut buf = [0u8; 8];
        assert_eq!(handle.read(&mut buf).expect("fifo read"), 2);
        assert_eq!(&buf[..2], b"hi");
    }

    #[test]
    fn overlay_rejects_overlapping_layers_and_excessive_stack_depth() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let base = RamFs::try_new().expect("base");
        let lower = make_ramfs_dir(&base, &base.root_inode(), "lower");
        let nested_upper = make_ramfs_dir(&base, &lower, "upper");
        let work = make_ramfs_dir(&base, &base.root_inode(), "work");
        let upper_ok = make_ramfs_dir(&base, &base.root_inode(), "upper_ok");
        let nested_work = make_ramfs_dir(&base, &upper_ok, "work_in_upper");

        // upper nested inside lower -> Invalid.
        assert!(matches!(
            OverlayFs::try_new(
                layers(&[OverlayLayer::standalone(base.clone(), lower.clone())]),
                Some(OverlayLayer::standalone(base.clone(), nested_upper)),
                Some(OverlayLayer::standalone(base.clone(), work.clone())),
            ),
            Err(FsError::Invalid)
        ));

        // work nested inside upper -> Invalid.
        assert!(matches!(
            OverlayFs::try_new(
                layers(&[OverlayLayer::standalone(base.clone(), lower.clone())]),
                Some(OverlayLayer::standalone(base.clone(), upper_ok)),
                Some(OverlayLayer::standalone(base.clone(), nested_work)),
            ),
            Err(FsError::Invalid)
        ));

        // Stack depth 1 -> OK; depth 2 -> OK; depth 3 -> Invalid.
        let ovl1 = OverlayFs::try_new(
            layers(&[OverlayLayer::standalone(base.clone(), lower)]),
            None,
            None,
        )
        .expect("depth 1");
        assert_eq!(ovl1.overlay_stack_depth(), 1);
        let ovl2 = OverlayFs::try_new(
            layers(&[OverlayLayer::standalone(ovl1.clone(), ovl1.root_inode())]),
            None,
            None,
        )
        .expect("depth 2");
        assert_eq!(ovl2.overlay_stack_depth(), 2);
        assert!(matches!(
            OverlayFs::try_new(
                layers(&[OverlayLayer::standalone(ovl2.clone(), ovl2.root_inode())]),
                None,
                None,
            ),
            Err(FsError::Invalid)
        ));
    }

    #[test]
    fn overlay_redirect_dir_rename_chained_cross_dir_and_remount_persistence() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let lower = RamFs::try_new().expect("lower");
        let l_dir = make_ramfs_dir(&lower, &lower.root_inode(), "olddir");
        make_ramfs_file(&lower, &l_dir, "hello.txt", b"lower-payload");
        let l_sub = make_ramfs_dir(&lower, &l_dir, "sub");
        make_ramfs_file(&lower, &l_sub, "nested.txt", b"nested-payload");

        let upper_fs = RamFs::try_new().expect("upper_fs");
        let upper_root = make_ramfs_dir(&upper_fs, &upper_fs.root_inode(), "upper");
        let work_root = make_ramfs_dir(&upper_fs, &upper_fs.root_inode(), "work");

        let cfg = OverlayConfig {
            redirect_dir: RedirectDirMode::On,
            metacopy: false,
            userxattr: false,
        };
        let ovl = OverlayFs::try_new_with_config(
            layers(&[OverlayLayer::standalone(lower.clone(), lower.root_inode())]),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                upper_root.clone(),
            )),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                work_root.clone(),
            )),
            cfg,
        )
        .expect("overlay redirect_dir=on");
        let root = ovl.root_inode();

        // 1. Same-directory rename of lower-only directory sets relative redirect `"olddir"`
        //    and leaves a whiteout at `olddir`, eliminating EXDEV.
        let src = ovl.lookup(&root, "olddir").expect("lookup olddir");
        let orig_ino = src.ino();
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            ovl.rename(
                &root,
                "olddir",
                &root,
                "renamed",
                false,
                src.ino(),
                None,
                &ctx,
            )
            .expect("redirect_dir same-dir rename");
        }
        assert!(matches!(
            ovl.lookup(&root, "olddir"),
            Err(FsError::NotFound)
        ));
        let moved = ovl.lookup(&root, "renamed").expect("lookup renamed");
        assert_eq!(moved.ino(), orig_ino);
        let f = ovl.lookup(&moved, "hello.txt").expect("lookup hello");
        assert_eq!(read_all(&f), b"lower-payload");

        // Verify xattr on upper directory is relative `"olddir"`.
        let up_renamed = upper_fs
            .lookup(&upper_root, "renamed")
            .expect("upper renamed");
        let redir1 = get_redirect_xattr_cfg(
            &cfg,
            &(upper_fs.clone() as Arc<dyn FileSystem>),
            &up_renamed,
        )
        .expect("read redir1");
        assert_eq!(redir1.as_ref().map(|s| s.as_str()), Some("olddir"));

        // 2. Cross-directory chained rename into a brand-new pure-upper parent `bucket`
        //    promotes the redirect to absolute `"/olddir"`.
        let bucket = {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            let b = ovl
                .create(&root, "bucket", FileMode::directory(0o755), &ctx)
                .expect("mkdir bucket");
            ovl.rename(
                &root,
                "renamed",
                &b,
                "finaldir",
                false,
                moved.ino(),
                None,
                &ctx,
            )
            .expect("cross-dir redirect rename");
            b
        };
        assert!(matches!(
            ovl.lookup(&root, "renamed"),
            Err(FsError::NotFound)
        ));
        let finaldir = ovl.lookup(&bucket, "finaldir").expect("lookup finaldir");
        assert_eq!(finaldir.ino(), orig_ino);
        let sub = ovl.lookup(&finaldir, "sub").expect("lookup sub");
        let nested = ovl.lookup(&sub, "nested.txt").expect("lookup nested");
        assert_eq!(read_all(&nested), b"nested-payload");

        // Reject renaming redirected directory into its own descendant (`EINVAL`).
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            assert!(matches!(
                ovl.rename(
                    &bucket,
                    "finaldir",
                    &sub,
                    "loop",
                    false,
                    finaldir.ino(),
                    None,
                    &ctx,
                ),
                Err(FsError::Invalid)
            ));
        }

        // 3. Remount with a fresh `OverlayFs` (cold caches) using `redirect_dir=follow`
        //    and verify absolute redirect `"/olddir"` resolves through pure-upper `bucket`.
        drop(nested);
        drop(sub);
        drop(finaldir);
        drop(bucket);
        drop(moved);
        drop(src);
        drop(root);
        drop(ovl);

        let ovl_remount = OverlayFs::try_new_with_config(
            layers(&[OverlayLayer::standalone(lower.clone(), lower.root_inode())]),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                upper_root.clone(),
            )),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                work_root.clone(),
            )),
            OverlayConfig {
                redirect_dir: RedirectDirMode::Follow,
                metacopy: false,
                userxattr: false,
            },
        )
        .expect("remount redirect_dir=follow");
        let r2 = ovl_remount.root_inode();
        assert!(matches!(
            ovl_remount.lookup(&r2, "olddir"),
            Err(FsError::NotFound)
        ));
        let b2 = ovl_remount.lookup(&r2, "bucket").expect("remount bucket");
        let fdir2 = ovl_remount
            .lookup(&b2, "finaldir")
            .expect("remount finaldir");
        let h2 = ovl_remount
            .lookup(&fdir2, "hello.txt")
            .expect("remount hello");
        assert_eq!(read_all(&h2), b"lower-payload");
        let sub2 = ovl_remount.lookup(&fdir2, "sub").expect("remount sub");
        let n2 = ovl_remount
            .lookup(&sub2, "nested.txt")
            .expect("remount nested");
        assert_eq!(read_all(&n2), b"nested-payload");

        // 4. Corrupt redirect xattr (`"../escape"`) MUST fail closed with `FsError::Io`.
        let up_bucket = upper_fs.lookup(&upper_root, "bucket").expect("up bucket");
        let up_final = upper_fs
            .lookup(&up_bucket, "finaldir")
            .expect("up finaldir");
        crate::xattr::store_setxattr(
            upper_fs.fs_id(),
            up_final.ino(),
            REDIRECT_XATTR_TRUSTED,
            b"../escape",
            0,
        )
        .expect("inject corrupt redirect");
        let ovl_bad = OverlayFs::try_new_with_config(
            layers(&[OverlayLayer::standalone(lower.clone(), lower.root_inode())]),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                upper_root.clone(),
            )),
            Some(OverlayLayer::standalone(upper_fs, work_root)),
            OverlayConfig {
                redirect_dir: RedirectDirMode::Follow,
                metacopy: false,
                userxattr: false,
            },
        )
        .expect("ovl_bad mount");
        let rb = ovl_bad.root_inode();
        let bb = ovl_bad.lookup(&rb, "bucket").expect("bad bucket");
        assert!(matches!(ovl_bad.lookup(&bb, "finaldir"), Err(FsError::Io)));
    }

    #[test]
    fn overlay_metacopy_metadata_copyup_rename_and_lazy_data_copyup() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let lower = RamFs::try_new().expect("lower");
        make_ramfs_file(&lower, &lower.root_inode(), "big.bin", b"0123456789abcdef");

        let upper_fs = RamFs::try_new().expect("upper_fs");
        let upper_root = make_ramfs_dir(&upper_fs, &upper_fs.root_inode(), "upper");
        let work_root = make_ramfs_dir(&upper_fs, &upper_fs.root_inode(), "work");

        // Invalid option combination (`metacopy=on` + `redirect_dir=off` on rw mount) rejected.
        assert!(matches!(
            OverlayFs::try_new_with_config(
                layers(&[OverlayLayer::standalone(lower.clone(), lower.root_inode(),)]),
                Some(OverlayLayer::standalone(
                    upper_fs.clone(),
                    upper_root.clone(),
                )),
                Some(OverlayLayer::standalone(
                    upper_fs.clone(),
                    work_root.clone(),
                )),
                OverlayConfig {
                    redirect_dir: RedirectDirMode::Off,
                    metacopy: true,
                    userxattr: false,
                },
            ),
            Err(FsError::Invalid)
        ));

        let cfg = OverlayConfig {
            redirect_dir: RedirectDirMode::On,
            metacopy: true,
            userxattr: false,
        };
        let ovl = OverlayFs::try_new_with_config(
            layers(&[OverlayLayer::standalone(lower.clone(), lower.root_inode())]),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                upper_root.clone(),
            )),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                work_root.clone(),
            )),
            cfg,
        )
        .expect("overlay metacopy=on");
        let root = ovl.root_inode();

        // 1. Metadata-only mutation (`chmod` 0o600 + `chown` uid=1000) creates a 0-byte upper
        //    file carrying `trusted.overlay.metacopy` without copying data bytes.
        let big = ovl.lookup(&root, "big.bin").expect("lookup big.bin");
        let orig_ino = big.ino();
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            big.setattr(
                &SetAttr {
                    mode: Some(0o600),
                    uid: Some(1000),
                    ..Default::default()
                },
                &ctx,
            )
            .expect("setattr metacopy");
        }
        let up_big = upper_fs
            .lookup(&upper_root, "big.bin")
            .expect("upper metacopy file");
        assert_eq!(
            up_big.stat().expect("up stat").size,
            0,
            "metacopy upper file must remain 0 bytes before write"
        );
        assert!(is_metacopy_file_cfg(
            &cfg,
            &(upper_fs.clone() as Arc<dyn FileSystem>),
            &up_big
        ));
        let ovl_st = big.stat().expect("ovl stat");
        assert_eq!(ovl_st.ino, orig_ino);
        assert_eq!(ovl_st.mode.perm, 0o600);
        assert_eq!(ovl_st.uid, 1000);
        assert_eq!(ovl_st.size, 16, "stat must report lower data size");
        assert_eq!(read_all(&big), b"0123456789abcdef");

        // 2. Cross-directory rename of the metacopy file sets absolute redirect `"/big.bin"`
        //    and STILL copies zero data bytes.
        let sub = {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            let s = ovl
                .create(&root, "sub", FileMode::directory(0o755), &ctx)
                .expect("mkdir sub");
            ovl.rename(
                &root,
                "big.bin",
                &s,
                "moved.bin",
                false,
                big.ino(),
                None,
                &ctx,
            )
            .expect("rename metacopy file");
            s
        };
        assert_eq!(up_big.stat().expect("still 0B").size, 0);

        // 3. Cold remount with `metacopy=off` MUST fail closed (`FsError::Io`) on metacopy file.
        let ovl_nometa = OverlayFs::try_new_with_config(
            layers(&[OverlayLayer::standalone(lower.clone(), lower.root_inode())]),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                upper_root.clone(),
            )),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                work_root.clone(),
            )),
            OverlayConfig::default(),
        )
        .expect("remount metacopy=off");
        let sub_nm = ovl_nometa
            .lookup(&ovl_nometa.root_inode(), "sub")
            .expect("sub nm");
        assert!(matches!(
            ovl_nometa.lookup(&sub_nm, "moved.bin"),
            Err(FsError::Io)
        ));
        drop(sub_nm);
        drop(ovl_nometa);

        // 4. Cold remount with `metacopy=on` resolves `sub/moved.bin` via redirect `"/big.bin"`,
        //    preserves metadata + lower data, and performs lazy data copy-up on `write_at`.
        drop(sub);
        drop(big);
        drop(root);
        drop(ovl);

        let ovl2 = OverlayFs::try_new_with_config(
            layers(&[OverlayLayer::standalone(lower.clone(), lower.root_inode())]),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                upper_root.clone(),
            )),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                work_root.clone(),
            )),
            cfg,
        )
        .expect("remount metacopy=on");
        let sub2 = ovl2.lookup(&ovl2.root_inode(), "sub").expect("sub2");
        let moved2 = ovl2.lookup(&sub2, "moved.bin").expect("moved2");
        assert_eq!(read_all(&moved2), b"0123456789abcdef");
        assert_eq!(moved2.stat().expect("st2").mode.perm, 0o600);
        assert_eq!(moved2.stat().expect("st2").uid, 1000);

        // Trigger lazy data copy-up via partial write at offset 4.
        moved2
            .write_at(4, b"XXXX")
            .expect("lazy data copy-up write");
        assert_eq!(read_all(&moved2), b"0123XXXX89abcdef");
        assert_eq!(moved2.stat().expect("post-write perm").mode.perm, 0o600);
        assert_eq!(moved2.stat().expect("post-write uid").uid, 1000);
        // Upper backing at `sub/moved.bin` now holds full 16 bytes and no longer
        // carries `metacopy` or `redirect` (standalone copy-up stages in `workdir`
        // and atomically replaces the single-link metacopy upper inode).
        let upper_sub = upper_fs.lookup(&upper_root, "sub").expect("upper sub");
        let up_moved = upper_fs
            .lookup(&upper_sub, "moved.bin")
            .expect("upper moved.bin after lazy copy-up");
        assert_eq!(up_moved.stat().expect("up size after write").size, 16);
        assert!(!is_metacopy_file_cfg(
            &cfg,
            &(upper_fs.clone() as Arc<dyn FileSystem>),
            &up_moved
        ));
        assert!(get_redirect_xattr_cfg(
            &cfg,
            &(upper_fs.clone() as Arc<dyn FileSystem>),
            &up_moved
        )
        .expect("redir cleared")
        .is_none());
        // Lower file remains completely unmodified.
        let lower_big = lower
            .lookup(&lower.root_inode(), "big.bin")
            .expect("lower big");
        assert_eq!(read_all(&lower_big), b"0123456789abcdef");
    }

    #[test]
    fn overlay_stacked_lower_metacopy_multi_lower_redirect_and_ro_follow() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1. Stacked lower metacopy: `lower0` holds a 0-byte metacopy inode (chmod 0o600,
        //    uid 2000) with absolute redirect `"/orig.bin"` pointing to `lower1:/orig.bin`
        //    (mode 0o4755, uid 0, payload b"secret-lower1-data").
        let lower0 = RamFs::try_new().expect("lower0");
        let lower1 = RamFs::try_new().expect("lower1");
        make_ramfs_file(
            &lower1,
            &lower1.root_inode(),
            "orig.bin",
            b"secret-lower1-data",
        );
        let l1_orig = lower1
            .lookup(&lower1.root_inode(), "orig.bin")
            .expect("l1 orig.bin");
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            l1_orig
                .setattr(
                    &SetAttr {
                        mode: Some(0o4755),
                        uid: Some(0),
                        ..Default::default()
                    },
                    &ctx,
                )
                .expect("set l1 suid");
        }
        make_ramfs_file(&lower0, &lower0.root_inode(), "hardened.bin", b"");
        let l0_meta = lower0
            .lookup(&lower0.root_inode(), "hardened.bin")
            .expect("l0 hardened.bin");
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            l0_meta
                .setattr(
                    &SetAttr {
                        mode: Some(0o600),
                        uid: Some(2000),
                        ..Default::default()
                    },
                    &ctx,
                )
                .expect("set l0 meta");
        }
        let cfg = OverlayConfig {
            redirect_dir: RedirectDirMode::On,
            metacopy: true,
            userxattr: false,
        };
        mark_file_metacopy_cfg(&cfg, &(lower0.clone() as Arc<dyn FileSystem>), &l0_meta)
            .expect("mark l0 metacopy");
        set_redirect_xattr_cfg(
            &cfg,
            &(lower0.clone() as Arc<dyn FileSystem>),
            &l0_meta,
            "/orig.bin",
        )
        .expect("set l0 abs redirect");

        // 2. Multi-lower directory redirect: `lower0:/redir` redirects to `"/deep/orig"`
        //    where `lower1:/deep/orig/b.txt` lives only in `lower1`.
        let l1_deep = make_ramfs_dir(&lower1, &lower1.root_inode(), "deep");
        let l1_orig_dir = make_ramfs_dir(&lower1, &l1_deep, "orig");
        make_ramfs_file(&lower1, &l1_orig_dir, "b.txt", b"from-lower1-deep");
        let l0_redir = make_ramfs_dir(&lower0, &lower0.root_inode(), "redir");
        set_redirect_xattr_cfg(
            &cfg,
            &(lower0.clone() as Arc<dyn FileSystem>),
            &l0_redir,
            "/deep/orig",
        )
        .expect("set l0 dir redirect");

        // Also test opaque ancestor + absolute redirect escape in lower0.
        let l1_esc = make_ramfs_dir(&lower1, &lower1.root_inode(), "escaped_src");
        make_ramfs_file(&lower1, &l1_esc, "ok.txt", b"escaped-ok");
        let l0_op = make_ramfs_dir(&lower0, &lower0.root_inode(), "opdir");
        mark_dir_opaque_cfg(&cfg, &(lower0.clone() as Arc<dyn FileSystem>), &l0_op)
            .expect("mark l0_op opaque");
        let l0_op_child = make_ramfs_dir(&lower0, &l0_op, "jump");
        set_redirect_xattr_cfg(
            &cfg,
            &(lower0.clone() as Arc<dyn FileSystem>),
            &l0_op_child,
            "/escaped_src",
        )
        .expect("set escape abs redirect");

        // 3. Read-only lower-only mount with default `RedirectDirMode::Off` follows redirects!
        let ovl_ro = OverlayFs::try_new_with_config(
            layers(&[
                OverlayLayer::standalone(lower0.clone(), lower0.root_inode()),
                OverlayLayer::standalone(lower1.clone(), lower1.root_inode()),
            ]),
            None,
            None,
            OverlayConfig {
                redirect_dir: RedirectDirMode::Off,
                metacopy: true,
                userxattr: false,
            },
        )
        .expect("ro overlay");
        let ro_root = ovl_ro.root_inode();
        let ro_hard = ovl_ro
            .lookup(&ro_root, "hardened.bin")
            .expect("ro hardened.bin");
        let ro_st = ro_hard.stat().expect("ro stat");
        assert_eq!(ro_st.mode.perm, 0o600, "must preserve lower0 metacopy mode");
        assert_eq!(ro_st.uid, 2000, "must preserve lower0 metacopy uid");
        assert_eq!(ro_st.size, 18, "must report lower1 data size");
        assert_eq!(read_all(&ro_hard), b"secret-lower1-data");
        // Verify `d_ino == st_ino` for stacked lower metacopy file.
        let mut found_dino = None;
        let mut off = 0usize;
        while let Some((next, ent)) = ro_root.readdir(off).expect("ro readdir") {
            off = next;
            if ent.name == "hardened.bin" {
                found_dino = Some(ent.ino);
            }
        }
        assert_eq!(found_dino, Some(ro_st.ino), "d_ino must match st_ino");
        // Verify RO redirect follow works on `redir/b.txt` and `opdir/jump/ok.txt`.
        let ro_redir = ovl_ro.lookup(&ro_root, "redir").expect("ro redir");
        let ro_b = ovl_ro.lookup(&ro_redir, "b.txt").expect("ro b.txt");
        assert_eq!(read_all(&ro_b), b"from-lower1-deep");
        let ro_op = ovl_ro.lookup(&ro_root, "opdir").expect("ro opdir");
        let ro_jump = ovl_ro.lookup(&ro_op, "jump").expect("ro jump");
        let ro_ok = ovl_ro.lookup(&ro_jump, "ok.txt").expect("ro ok.txt");
        assert_eq!(read_all(&ro_ok), b"escaped-ok");
        drop((
            ro_ok, ro_jump, ro_op, ro_b, ro_redir, ro_hard, ro_root, ovl_ro,
        ));

        // 4. Writable mount: rename `redir/b.txt` -> `other/b2.txt` (multi-lower dir redirect),
        //    copy-up stacked lower metacopy preserves 0o600, and `truncate(0)` on pure-lower
        //    file avoids copying lower bytes.
        let upper_fs = RamFs::try_new().expect("upper_fs");
        let upper_root = make_ramfs_dir(&upper_fs, &upper_fs.root_inode(), "upper");
        let work_root = make_ramfs_dir(&upper_fs, &upper_fs.root_inode(), "work");
        let ovl = OverlayFs::try_new_with_config(
            layers(&[
                OverlayLayer::standalone(lower0.clone(), lower0.root_inode()),
                OverlayLayer::standalone(lower1.clone(), lower1.root_inode()),
            ]),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                upper_root.clone(),
            )),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                work_root.clone(),
            )),
            cfg,
        )
        .expect("rw stacked overlay");
        let root = ovl.root_inode();

        // Rename `redir/b.txt` -> `other/b2.txt`
        let redir_dir = ovl.lookup(&root, "redir").expect("redir dir");
        let b_node = ovl.lookup(&redir_dir, "b.txt").expect("b.txt");
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            let other = ovl
                .create(&root, "other", FileMode::directory(0o755), &ctx)
                .expect("mkdir other");
            ovl.rename(
                &redir_dir,
                "b.txt",
                &other,
                "b2.txt",
                false,
                b_node.ino(),
                None,
                &ctx,
            )
            .expect("rename lower1 child under lower0 redirected dir");
        }

        // Copy-up `hardened.bin` via write preserves lower0's 0o600 & uid 2000 (not lower1's 0o4755!)
        let hard = ovl.lookup(&root, "hardened.bin").expect("rw hardened.bin");
        hard.write_at(0, b"SECRET").expect("copy-up write");
        let hard_st = hard.stat().expect("hard post-write stat");
        assert_eq!(hard_st.mode.perm, 0o600);
        assert_eq!(hard_st.uid, 2000);
        assert_eq!(read_all(&hard), b"SECRET-lower1-data");

        // `truncate(0)` on pure-lower `orig.bin` creates a 0-byte non-metacopy upper file directly.
        let orig = ovl.lookup(&root, "orig.bin").expect("orig.bin");
        orig.truncate(0).expect("truncate 0 pure-lower");
        assert_eq!(orig.stat().expect("orig truncated stat").size, 0);
        assert_eq!(read_all(&orig), b"");
        let up_orig = upper_fs.lookup(&upper_root, "orig.bin").expect("up orig");
        assert!(!is_metacopy_file_cfg(
            &cfg,
            &(upper_fs.clone() as Arc<dyn FileSystem>),
            &up_orig
        ));

        // Cold remount resolves `other/b2.txt` across `upper:/other/b2.txt` (`redirect="/redir/b.txt"`)
        // -> `lower0:/redir` (`redirect="/deep/orig"`) -> `lower1:/deep/orig/b.txt`!
        drop((orig, hard, b_node, redir_dir, root, ovl));
        let ovl2 = OverlayFs::try_new_with_config(
            layers(&[
                OverlayLayer::standalone(lower0.clone(), lower0.root_inode()),
                OverlayLayer::standalone(lower1.clone(), lower1.root_inode()),
            ]),
            Some(OverlayLayer::standalone(
                upper_fs.clone(),
                upper_root.clone(),
            )),
            Some(OverlayLayer::standalone(upper_fs, work_root)),
            cfg,
        )
        .expect("cold remount stacked overlay");
        let r2 = ovl2.root_inode();
        let other2 = ovl2.lookup(&r2, "other").expect("remount other");
        let b2 = ovl2.lookup(&other2, "b2.txt").expect("remount b2.txt");
        assert_eq!(read_all(&b2), b"from-lower1-deep");
        // Verify RO lower-only default mount (`RedirectDirMode::Off`, `metacopy=false`) ALSO
        // follows directory redirects by default (Linux `ovl_fs_params_verify` parity).
        let ovl_ro_nometa = OverlayFs::try_new_with_config(
            layers(&[
                OverlayLayer::standalone(lower0.clone(), lower0.root_inode()),
                OverlayLayer::standalone(lower1.clone(), lower1.root_inode()),
            ]),
            None,
            None,
            OverlayConfig::default(),
        )
        .expect("ro overlay default config");
        let r_ro = ovl_ro_nometa.root_inode();
        let redir_ro = ovl_ro_nometa
            .lookup(&r_ro, "redir")
            .expect("ro nometa redir");
        let b_ro = ovl_ro_nometa
            .lookup(&redir_ro, "b.txt")
            .expect("ro nometa b.txt");
        assert_eq!(read_all(&b_ro), b"from-lower1-deep");
        // And `hardened.bin` (metacopy) fails closed when `metacopy=false`.
        assert!(matches!(
            ovl_ro_nometa.lookup(&r_ro, "hardened.bin"),
            Err(FsError::Io)
        ));

        // 5. Verify Linux `ovl_fs_params_verify` option guards:
        //    - `metacopy=on,redirect_dir=follow` rejected on writable mount.
        //    - `userxattr` rejected with `metacopy=on` or `redirect_dir != NoFollow`.
        //    - `userxattr` + `RedirectDirMode::NoFollow` isolates `user.overlay.opaque`
        //      from `trusted.overlay.opaque`.
        let ufs2 = RamFs::try_new().expect("ufs2");
        let ur2 = make_ramfs_dir(&ufs2, &ufs2.root_inode(), "u");
        let wr2 = make_ramfs_dir(&ufs2, &ufs2.root_inode(), "w");
        assert!(matches!(
            OverlayFs::try_new_with_config(
                layers(&[OverlayLayer::standalone(
                    lower1.clone(),
                    lower1.root_inode()
                )]),
                Some(OverlayLayer::standalone(ufs2.clone(), ur2.clone())),
                Some(OverlayLayer::standalone(ufs2.clone(), wr2.clone())),
                OverlayConfig {
                    redirect_dir: RedirectDirMode::Follow,
                    metacopy: true,
                    userxattr: false,
                },
            ),
            Err(FsError::Invalid)
        ));
        for bad_cfg in [
            OverlayConfig {
                redirect_dir: RedirectDirMode::NoFollow,
                metacopy: true,
                userxattr: true,
            },
            OverlayConfig {
                redirect_dir: RedirectDirMode::On,
                metacopy: false,
                userxattr: true,
            },
            OverlayConfig {
                redirect_dir: RedirectDirMode::Follow,
                metacopy: false,
                userxattr: true,
            },
            OverlayConfig {
                redirect_dir: RedirectDirMode::Off,
                metacopy: false,
                userxattr: true,
            },
        ] {
            assert!(matches!(
                OverlayFs::try_new_with_config(
                    layers(&[OverlayLayer::standalone(
                        lower1.clone(),
                        lower1.root_inode()
                    )]),
                    Some(OverlayLayer::standalone(ufs2.clone(), ur2.clone())),
                    Some(OverlayLayer::standalone(ufs2.clone(), wr2.clone())),
                    bad_cfg,
                ),
                Err(FsError::Invalid)
            ));
        }

        // `userxattr` + `NoFollow` uses `user.overlay.opaque` (ignoring `trusted.overlay.opaque`).
        let user_cfg = OverlayConfig {
            redirect_dir: RedirectDirMode::NoFollow,
            metacopy: false,
            userxattr: true,
        };
        let ovl_user = OverlayFs::try_new_with_config(
            layers(&[OverlayLayer::standalone(
                lower1.clone(),
                lower1.root_inode(),
            )]),
            Some(OverlayLayer::standalone(ufs2.clone(), ur2.clone())),
            Some(OverlayLayer::standalone(ufs2.clone(), wr2.clone())),
            user_cfg,
        )
        .expect("userxattr nofollow mount");
        let ur_root = ovl_user.root_inode();
        // Recreate `deep` in userxattr overlay -> sets `user.overlay.opaque`, NOT `trusted.overlay.opaque`.
        {
            let guard = crate::topology::write();
            let ctx = guard.setup(0, 0);
            let deep_node = ovl_user.lookup(&ur_root, "deep").expect("lookup deep");
            let orig_dir = ovl_user.lookup(&deep_node, "orig").expect("lookup orig");
            let b_file = ovl_user.lookup(&orig_dir, "b.txt").expect("lookup b.txt");
            ovl_user
                .unlink(&orig_dir, "b.txt", b_file.ino(), Some(false), &ctx)
                .expect("unlink b.txt");
            ovl_user
                .unlink(&deep_node, "orig", orig_dir.ino(), Some(true), &ctx)
                .expect("rmdir orig");
            ovl_user
                .unlink(&ur_root, "deep", deep_node.ino(), Some(true), &ctx)
                .expect("rmdir deep");
            let _ = ovl_user
                .create(&ur_root, "deep", FileMode::directory(0o755), &ctx)
                .expect("mkdir opaque deep");
        }
        let up_deep = ufs2.lookup(&ur2, "deep").expect("upper deep");
        assert!(
            crate::xattr::store_getxattr(ufs2.fs_id(), up_deep.ino(), OPAQUE_XATTR_USER, None)
                .is_ok()
        );
        assert!(crate::xattr::store_getxattr(
            ufs2.fs_id(),
            up_deep.ino(),
            OPAQUE_XATTR_TRUSTED,
            None
        )
        .is_err());

        // 6. Verify `OverlayInode::open(O_WRONLY | O_TRUNC)` does NOT prematurely truncate
        //    pure-lower or metacopy files before `finish_open` calls `truncate(0)`.
        let orig_ro = ovl_user.lookup(&ur_root, "orig.bin").expect("orig.bin");
        let prepared = PreparedFileHandle::try_new()
            .expect("prepare handle")
            .bind_filesystem(ovl_user.clone() as Arc<dyn FileSystem>);
        let _fd = orig_ro
            .clone()
            .open(
                OpenFlags(OpenFlags::O_WRONLY | OpenFlags::O_TRUNC),
                prepared,
            )
            .expect("open O_WRONLY|O_TRUNC");
        assert!(
            ufs2.lookup(&ur2, "orig.bin").is_err(),
            "open(O_TRUNC) must not copy-up or truncate before finish_open authorization"
        );
        assert_eq!(read_all(&orig_ro), b"secret-lower1-data");
        // Subsequent `truncate(0)` (invoked by `finish_open_using`) creates 0-byte upper file.
        orig_ro.truncate(0).expect("deferred truncate(0)");
        assert_eq!(orig_ro.stat().expect("truncated stat").size, 0);
        assert_eq!(read_all(&orig_ro), b"");

        // Also verify `open(O_WRONLY | O_TRUNC)` on a metacopy upper file does not clear
        // `metacopy` or lose data before `truncate(0)` is called.
        let prepared_mc = PreparedFileHandle::try_new()
            .expect("prepare mc handle")
            .bind_filesystem(ovl2.clone() as Arc<dyn FileSystem>);
        let _fd_mc = b2
            .clone()
            .open(
                OpenFlags(OpenFlags::O_WRONLY | OpenFlags::O_TRUNC),
                prepared_mc,
            )
            .expect("open metacopy O_WRONLY|O_TRUNC");
        assert_eq!(
            read_all(&b2),
            b"from-lower1-deep",
            "open(O_TRUNC) on metacopy file must preserve lower data until finish_open truncates"
        );
        b2.truncate(0).expect("deferred truncate(0) on metacopy");
        assert_eq!(b2.stat().expect("b2 truncated stat").size, 0);
        assert_eq!(read_all(&b2), b"");
    }

    #[test]
    fn overlay_readdir_snapshot_cache_coherence_and_eof_cleanup() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let lower_fs = RamFs::try_new().expect("lower");
        let lower_root = lower_fs.root_inode();
        make_ramfs_file(&lower_fs, &lower_root, "alpha", b"a");
        make_ramfs_file(&lower_fs, &lower_root, "beta", b"b");
        make_ramfs_file(&lower_fs, &lower_root, "gamma", b"g");

        let upper_fs = RamFs::try_new().expect("upper");
        let upper_root = upper_fs.root_inode();
        let work_dir = make_ramfs_dir(&upper_fs, &upper_root, "work");
        let upper_dir = make_ramfs_dir(&upper_fs, &upper_root, "upper");

        let ovl = OverlayFs::try_new(
            layers(&[OverlayLayer::standalone(lower_fs.clone(), lower_root)]),
            Some(OverlayLayer::standalone(upper_fs.clone(), upper_dir)),
            Some(OverlayLayer::standalone(upper_fs.clone(), work_dir)),
        )
        .expect("mount overlay");
        let root = ovl.root_inode();
        let root_node = root
            .as_any()
            .downcast_ref::<OverlayInode>()
            .expect("overlay root");

        // 1. Sequential traversal populates snapshot on offset=2 and clears on EOF.
        let mut names = Vec::new();
        let mut off = 0usize;
        while let Some((next, ent)) = root.readdir(off).expect("readdir") {
            names.push(alloc::string::String::from(ent.name.as_str()));
            if off == 2 {
                assert!(
                    root_node.inner.read().readdir_cache.is_some(),
                    "sequential readdir must populate snapshot cache after first real entry"
                );
            }
            off = next;
        }
        assert_eq!(
            names.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
            [".", "..", "alpha", "beta", "gamma"]
        );
        assert!(
            root_node.inner.read().readdir_cache.is_none(),
            "readdir must release snapshot cache on EOF"
        );

        // 2. Mid-scan mutation bumps dir_mutation_gen so cached snapshot is invalidated.
        let (next, first) = root.readdir(2).expect("readdir 2").expect("alpha");
        assert_eq!(first.name.as_str(), "alpha");
        assert!(root_node.inner.read().readdir_cache.is_some());
        let gen_before = ovl.dir_mutation_gen.load(Ordering::Acquire);

        let _delta = {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            ovl.create(&root, "delta", FileMode::regular(0o644), &ctx)
                .expect("create delta")
        };
        assert!(ovl.dir_mutation_gen.load(Ordering::Acquire) > gen_before);

        // Next entry sees sorted ["alpha", "beta", "delta", "gamma"] at idx=1 ("beta")
        // and idx=2 ("delta") rather than the stale pre-mutation snapshot.
        let (next2, second) = root.readdir(next).expect("readdir 3").expect("beta");
        assert_eq!(second.name.as_str(), "beta");
        let (_, third) = root.readdir(next2).expect("readdir 4").expect("delta");
        assert_eq!(third.name.as_str(), "delta");

        // 3. Rewind (offset=0) drops any active snapshot.
        assert!(root_node.inner.read().readdir_cache.is_some());
        let _ = root.readdir(0).expect("rewind").expect(".");
        assert!(root_node.inner.read().readdir_cache.is_none());
    }

    struct GatedLowerFile {
        fs_id: u64,
        ino: u64,
        payload: alloc::vec::Vec<u8>,
        entered_read: Arc<AtomicBool>,
        release_gate: Arc<AtomicBool>,
    }

    impl Inode for GatedLowerFile {
        fn ino(&self) -> u64 {
            self.ino
        }

        fn fs_id(&self) -> u64 {
            self.fs_id
        }

        fn is_file(&self) -> bool {
            true
        }

        fn stat(&self) -> Result<Stat, FsError> {
            Ok(Stat {
                dev: self.fs_id,
                ino: self.ino,
                mode: FileMode::regular(0o644),
                nlink: 1,
                uid: 0,
                gid: 0,
                rdev: 0,
                size: self.payload.len() as u64,
                blksize: 4096,
                blocks: ((self.payload.len() as u64) + 511) / 512,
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
            extern crate std;
            self.entered_read.store(true, Ordering::Release);
            while !self.release_gate.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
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

    struct GatedLowerRoot {
        fs_id: u64,
        file: Arc<GatedLowerFile>,
    }

    impl Inode for GatedLowerRoot {
        fn ino(&self) -> u64 {
            1
        }

        fn fs_id(&self) -> u64 {
            self.fs_id
        }

        fn is_dir(&self) -> bool {
            true
        }

        fn stat(&self) -> Result<Stat, FsError> {
            Ok(Stat {
                dev: self.fs_id,
                ino: 1,
                mode: FileMode::directory(0o755),
                nlink: 2,
                uid: 0,
                gid: 0,
                rdev: 0,
                size: 0,
                blksize: 4096,
                blocks: 0,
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
            Ok(prepared.finalize(inode, flags, false))
        }

        fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
            match offset {
                0 => Ok(Some((
                    1,
                    DirEntry {
                        name: crate::types::try_dirent_name(".")?,
                        ino: 1,
                        file_type: FileType::Directory,
                    },
                ))),
                1 => Ok(Some((
                    2,
                    DirEntry {
                        name: crate::types::try_dirent_name("..")?,
                        ino: 1,
                        file_type: FileType::Directory,
                    },
                ))),
                2 => Ok(Some((
                    3,
                    DirEntry {
                        name: crate::types::try_dirent_name("slow.bin")?,
                        ino: self.file.ino,
                        file_type: FileType::Regular,
                    },
                ))),
                _ => Ok(None),
            }
        }

        fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
            Err(FsError::IsDir)
        }

        fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
            Err(FsError::IsDir)
        }

        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    struct GatedLowerFs {
        fs_id: u64,
        root: Arc<GatedLowerRoot>,
    }

    impl FileSystem for GatedLowerFs {
        fn fs_id(&self) -> u64 {
            self.fs_id
        }

        fn fs_type(&self) -> &'static str {
            "gated_lower"
        }

        fn root_inode(&self) -> Arc<dyn Inode> {
            self.root.clone()
        }

        fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
            if parent.ino() == 1 && name == "slow.bin" {
                return Ok(self.root.file.clone());
            }
            Err(FsError::NotFound)
        }

        fn create(
            &self,
            _parent: &Arc<dyn Inode>,
            _name: &str,
            _mode: FileMode,
            _ctx: &MutationContext<'_>,
        ) -> Result<Arc<dyn Inode>, FsError> {
            Err(FsError::ReadOnly)
        }

        fn unlink(
            &self,
            _parent: &Arc<dyn Inode>,
            _name: &str,
            _expected_ino: u64,
            _must_be_dir: Option<bool>,
            _ctx: &MutationContext<'_>,
        ) -> Result<(), FsError> {
            Err(FsError::ReadOnly)
        }

        fn rename(
            &self,
            _old_parent: &Arc<dyn Inode>,
            _old_name: &str,
            _new_parent: &Arc<dyn Inode>,
            _new_name: &str,
            _noreplace: bool,
            _expected_src_ino: u64,
            _expected_dest_ino: Option<u64>,
            _ctx: &MutationContext<'_>,
        ) -> Result<(), FsError> {
            Err(FsError::ReadOnly)
        }
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test verifying lockless copy-up and sparse holes)
    fn overlay_copy_up_releases_topology_lock_and_preserves_sparse_holes() {
        extern crate std;
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1. Concurrency test: while `open(O_RDWR)` blocks inside lower `read_at`,
        //    both a lookup and a `create` (holding `topology::write()`) on an
        //    unrelated mount complete immediately.
        let entered_read = Arc::new(AtomicBool::new(false));
        let release_gate = Arc::new(AtomicBool::new(false));
        let fs_id = crate::identity::allocate_fs_id().expect("fs_id");
        let lower_file = Arc::new(GatedLowerFile {
            fs_id,
            ino: 2,
            payload: b"gated-copy-up-payload".to_vec(),
            entered_read: entered_read.clone(),
            release_gate: release_gate.clone(),
        });
        let lower_root = Arc::new(GatedLowerRoot {
            fs_id,
            file: lower_file,
        });
        let lower_fs: Arc<dyn FileSystem> = Arc::new(GatedLowerFs {
            fs_id,
            root: lower_root.clone(),
        });

        let upper_fs = RamFs::try_new().expect("upper");
        let upper_root = upper_fs.root_inode();
        let work_dir = make_ramfs_dir(&upper_fs, &upper_root, "work");
        let upper_dir = make_ramfs_dir(&upper_fs, &upper_root, "upper");

        let ovl = OverlayFs::try_new(
            layers(&[OverlayLayer::standalone(lower_fs, lower_root)]),
            Some(OverlayLayer::standalone(upper_fs.clone(), upper_dir)),
            Some(OverlayLayer::standalone(upper_fs.clone(), work_dir)),
        )
        .expect("mount gated overlay");
        let ovl_root = ovl.root_inode();
        let target = ovl.lookup(&ovl_root, "slow.bin").expect("lookup slow.bin");

        let other_fs = RamFs::try_new().expect("unrelated mount");
        let other_root = other_fs.root_inode();

        let ovl_worker = ovl.clone();
        let target_worker = target.clone();
        let handle = std::thread::spawn(move || {
            let prepared = PreparedFileHandle::try_new()
                .expect("prepared")
                .bind_filesystem(ovl_worker);
            target_worker
                .open(OpenFlags(OpenFlags::O_RDWR), prepared)
                .expect("open O_RDWR triggers copy-up")
        });

        let enter_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !entered_read.load(Ordering::Acquire) {
            if std::time::Instant::now() >= enter_deadline {
                release_gate.store(true, Ordering::Release);
                let _ = handle.join();
                panic!("timed out waiting for copy-up worker to reach lower read_at");
            }
            std::thread::yield_now();
        }

        // While copy-up is blocked in lower `read_at`, unrelated mount create
        // (which requires `topology::write()`) and lookup MUST succeed without stalling!
        // Run on a helper thread with a bounded wait so a regression fails fast
        // instead of deadlocking the test runner.
        let other_done = Arc::new(AtomicBool::new(false));
        let other_done_worker = other_done.clone();
        let other_fs_worker = other_fs.clone();
        let other_root_worker = other_root.clone();
        let probe = std::thread::spawn(move || {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            let created = other_fs_worker
                .create(
                    &other_root_worker,
                    "concurrent.txt",
                    FileMode::regular(0o644),
                    &ctx,
                )
                .expect("unrelated create while copy-up blocked");
            assert_eq!(
                other_fs_worker
                    .lookup(&other_root_worker, "concurrent.txt")
                    .expect("unrelated lookup")
                    .ino(),
                created.ino()
            );
            other_done_worker.store(true, Ordering::Release);
        });

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !other_done.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        let completed_while_blocked = other_done.load(Ordering::Acquire);

        release_gate.store(true, Ordering::Release);
        let fd = handle.join().expect("copy-up thread");
        probe.join().expect("unrelated mount probe thread");
        drop(fd);
        assert!(
            completed_while_blocked,
            "unrelated mount create stalled waiting for topology::write() during copy-up"
        );

        let mut verify = [0u8; 32];
        let n = target.read_at(0, &mut verify).expect("read copied up");
        assert_eq!(&verify[..n], b"gated-copy-up-payload");

        // 2. Sparse lower file copy-up skips holes instead of materializing zero pages.
        let sparse_lower = RamFs::try_new().expect("sparse lower");
        let sl_root = sparse_lower.root_inode();
        let sl_file = {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            sparse_lower
                .create(&sl_root, "sparse.bin", FileMode::regular(0o644), &ctx)
                .expect("create sparse")
        };
        const SPARSE_LEN: u64 = 128 * 1024;
        assert_eq!(sl_file.write_at(0, b"HEAD").unwrap(), 4);
        assert_eq!(sl_file.write_at(SPARSE_LEN - 4, b"TAIL").unwrap(), 4);
        assert!(sl_file.stat().unwrap().blocks <= 16);

        let su_fs = RamFs::try_new().expect("sparse upper");
        let su_root = su_fs.root_inode();
        let su_work = make_ramfs_dir(&su_fs, &su_root, "work");
        let su_upper = make_ramfs_dir(&su_fs, &su_root, "upper");
        let sparse_ovl = OverlayFs::try_new(
            layers(&[OverlayLayer::standalone(sparse_lower, sl_root)]),
            Some(OverlayLayer::standalone(su_fs.clone(), su_upper)),
            Some(OverlayLayer::standalone(su_fs.clone(), su_work)),
        )
        .expect("mount sparse overlay");
        let s_root = sparse_ovl.root_inode();
        let s_node = sparse_ovl
            .lookup(&s_root, "sparse.bin")
            .expect("lookup sparse");
        let s_prep = PreparedFileHandle::try_new()
            .expect("prepared")
            .bind_filesystem(sparse_ovl.clone());
        let s_fd = s_node
            .clone()
            .open(OpenFlags(OpenFlags::O_RDWR), s_prep)
            .expect("copy-up sparse");
        drop(s_fd);

        let st = s_node.stat().expect("stat copied sparse");
        assert_eq!(st.size, SPARSE_LEN);
        // Only the 2 populated 4 KiB pages (16 512B blocks) should be allocated,
        // NOT all 32 pages (256 512B blocks).
        assert!(
            st.blocks <= 24,
            "sparse copy-up materialized holes: got {} 512B blocks",
            st.blocks
        );
        let mut head = [0u8; 4];
        let mut mid = [0xAAu8; 4];
        let mut tail = [0u8; 4];
        assert_eq!(s_node.read_at(0, &mut head).unwrap(), 4);
        assert_eq!(s_node.read_at(64 * 1024, &mut mid).unwrap(), 4);
        assert_eq!(s_node.read_at(SPARSE_LEN - 4, &mut tail).unwrap(), 4);
        assert_eq!(&head, b"HEAD");
        assert_eq!(&mid, &[0, 0, 0, 0]);
        assert_eq!(&tail, b"TAIL");
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test verifying per-directory readdir generation)
    fn overlay_unrelated_dir_mutation_does_not_rebuild_readdir_snapshot() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        const COUNT: usize = 1000;
        let lower_fs = RamFs::try_new().expect("lower");
        let lower_root = lower_fs.root_inode();
        let target_lower = make_ramfs_dir(&lower_fs, &lower_root, "target");
        let _other_lower = make_ramfs_dir(&lower_fs, &lower_root, "other");
        make_ramfs_file(&lower_fs, &lower_root, "seed", b"x");
        let seed = lower_fs.lookup(&lower_root, "seed").expect("lookup seed");
        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            for i in 0..COUNT {
                let name = alloc::format!("f-{:04}", i);
                lower_fs.link(&target_lower, &name, &seed, &ctx).unwrap();
            }
        }

        let upper_fs = RamFs::try_new().expect("upper");
        let upper_root = upper_fs.root_inode();
        let work_dir = make_ramfs_dir(&upper_fs, &upper_root, "work");
        let upper_dir = make_ramfs_dir(&upper_fs, &upper_root, "upper");
        let ovl = OverlayFs::try_new(
            layers(&[OverlayLayer::standalone(lower_fs, lower_root)]),
            Some(OverlayLayer::standalone(upper_fs.clone(), upper_dir)),
            Some(OverlayLayer::standalone(upper_fs.clone(), work_dir)),
        )
        .expect("mount overlay");

        let root = ovl.root_inode();
        let target = ovl.lookup(&root, "target").expect("lookup target");
        let other = ovl.lookup(&root, "other").expect("lookup other");
        ovl.merged_readdir_scans.store(0, Ordering::Relaxed);

        let mut seen = 0usize;
        let mut off = 0usize;
        let mut step = 0usize;
        while let Some((next, ent)) = target.readdir(off).expect("readdir target") {
            if ent.name != "." && ent.name != ".." {
                seen += 1;
                // Mutate an unrelated directory periodically during the scan.
                if step % 25 == 0 {
                    let topo = crate::topology::write();
                    let ctx = topo.setup(0, 0);
                    let tmp = alloc::format!("churn-{step}");
                    let f = ovl
                        .create(&other, &tmp, FileMode::regular(0o644), &ctx)
                        .expect("create in other");
                    let ino = f.ino();
                    drop(f);
                    ovl.unlink(&other, &tmp, ino, Some(false), &ctx)
                        .expect("unlink in other");
                }
                step += 1;
            }
            off = next;
        }
        assert_eq!(seen, COUNT);
        assert_eq!(
            ovl.merged_readdir_scans.load(Ordering::Relaxed),
            1,
            "unrelated directory mutations must not invalidate target's readdir snapshot"
        );
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test verifying overlay delete-while-iterating)
    fn overlay_open_dir_getdents_delete_while_iterating_1000_files_allows_rmdir() {
        extern crate std;
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        const COUNT: usize = 1000;
        let lower_fs = RamFs::try_new().expect("lower");
        let lower_root = lower_fs.root_inode();
        let _empty = make_ramfs_dir(&lower_fs, &lower_root, "empty_lower");

        let upper_fs = RamFs::try_new().expect("upper");
        let upper_root = upper_fs.root_inode();
        let work_dir = make_ramfs_dir(&upper_fs, &upper_root, "work");
        let upper_dir = make_ramfs_dir(&upper_fs, &upper_root, "upper");
        let ovl = OverlayFs::try_new(
            layers(&[OverlayLayer::standalone(lower_fs, lower_root)]),
            Some(OverlayLayer::standalone(upper_fs.clone(), upper_dir)),
            Some(OverlayLayer::standalone(upper_fs.clone(), work_dir)),
        )
        .expect("mount overlay");

        let root = ovl.root_inode();
        let (dir, seed) = {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            let dir = ovl
                .create(&root, "work", FileMode::directory(0o755), &ctx)
                .expect("mkdir work");
            let seed = ovl
                .create(&root, "seed", FileMode::regular(0o644), &ctx)
                .expect("create seed");
            for i in 0..COUNT {
                let name = alloc::format!("item-{:04}", i);
                ovl.link(&dir, &name, &seed, &ctx).expect("link item");
            }
            (dir, seed)
        };
        let dir_ino = dir.ino();

        let prepared = PreparedFileHandle::try_new()
            .expect("prepared")
            .bind_filesystem(ovl.clone());
        let fd = dir
            .clone()
            .open(OpenFlags(OpenFlags::O_RDONLY), prepared)
            .expect("open overlay dir");
        let fh = fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("FileHandle");
        let open_dir = fh.inode();
        assert!(open_dir.supports_dirent64_batch());

        ovl.merged_readdir_scans.store(0, Ordering::Relaxed);
        let mut removed = std::collections::BTreeSet::new();
        let mut offset = 0usize;
        let mut buf = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
        let mut batches = 0usize;
        loop {
            let (written, next_off) = open_dir
                .readdir_dirent64_batch(offset, &mut buf)
                .unwrap()
                .unwrap();
            if written == 0 {
                break;
            }
            batches += 1;
            let bytes = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), written) };
            let mut cursor = 0usize;
            let mut to_unlink = Vec::new();
            while cursor < written {
                let ino = u64::from_ne_bytes(bytes[cursor..cursor + 8].try_into().unwrap());
                let reclen = u16::from_ne_bytes(bytes[cursor + 16..cursor + 18].try_into().unwrap())
                    as usize;
                let name_area = &bytes[cursor + 19..cursor + reclen];
                let nul_pos = name_area.iter().position(|&b| b == 0).unwrap();
                let name = core::str::from_utf8(&name_area[..nul_pos]).unwrap();
                if name != "." && name != ".." {
                    assert!(
                        removed.insert(alloc::string::String::from(name)),
                        "duplicate overlay entry returned: {}",
                        name
                    );
                    to_unlink.push((alloc::string::String::from(name), ino));
                }
                cursor += reclen;
            }
            {
                let topo = crate::topology::write();
                let ctx = topo.setup(0, 0);
                for (name, ino) in to_unlink {
                    ovl.unlink(&dir, &name, ino, Some(false), &ctx)
                        .expect("unlink item");
                }
            }
            offset = next_off;
        }
        assert!(batches > 1);
        assert_eq!(removed.len(), COUNT);
        assert_eq!(
            ovl.merged_readdir_scans.load(Ordering::Relaxed),
            1,
            "open directory description must build merged snapshot once"
        );

        drop(fd);
        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            ovl.unlink(&root, "work", dir_ino, Some(true), &ctx)
                .expect("rmdir after overlay delete-while-iterating must succeed");
        }
        drop((seed, dir, root, ovl));
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn test_overlayfs_round3_metacopy_rollback_ownership_and_setattr_preservation() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let lower = crate::ramfs::RamFs::try_new().expect("lower ramfs");
        let upper = crate::ramfs::RamFs::try_new().expect("upper ramfs");
        let (upper_root, work_root) = {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            let lroot = lower.root_inode();
            let lf = lower
                .create(&lroot, "f", FileMode::regular(0o644), &ctx)
                .expect("lower f");
            let payload = alloc::vec![0x5Au8; 8192];
            assert_eq!(lf.write_at(0, &payload), Ok(8192));
            let uroot = upper.root_inode();
            let udir = upper
                .create(&uroot, "upper", FileMode::directory(0o755), &ctx)
                .expect("upperdir");
            let wdir = upper
                .create(&uroot, "work", FileMode::directory(0o755), &ctx)
                .expect("workdir");
            (udir, wdir)
        };
        let cfg = OverlayConfig {
            redirect_dir: RedirectDirMode::On,
            metacopy: true,
            userxattr: false,
        };
        let ovl = OverlayFs::try_new_with_config(
            layers(&[OverlayLayer::standalone(lower.clone(), lower.root_inode())]),
            Some(OverlayLayer::standalone(upper.clone(), upper_root)),
            Some(OverlayLayer::standalone(upper.clone(), work_root)),
            cfg,
        )
        .expect("mount overlay with metacopy");
        let root = ovl.root_inode();
        let file = ovl.lookup(&root, "f").expect("lookup f");
        let ovl_node = file
            .as_any()
            .downcast_ref::<OverlayInode>()
            .expect("OverlayInode");

        // Trigger metadata-only copy-up (metacopy=true) with setuid bit via chmod:
        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            let attr = SetAttr {
                mode: Some(0o4755),
                uid: None,
                gid: None,
                atime: None,
                mtime: None,
                clear_setid: false,
            };
            file.setattr(&attr, &ctx).expect("metacopy setattr");
        }
        assert!(ovl_node.inner.read().metacopy);
        let cur_upper = ovl_node.inner.read().upper.clone().expect("upper inode");

        // 1. [B4-M2 / A4-m1] Locked `finalize_metacopy_from_staged` MUST reject
        //    premature EOF on a private staged file and keep metacopy intact.
        struct PrematureEofStaged {
            inner: Arc<dyn Inode>,
        }
        impl Inode for PrematureEofStaged {
            fn ino(&self) -> u64 {
                self.inner.ino()
            }
            fn fs_id(&self) -> u64 {
                self.inner.fs_id()
            }
            fn stat(&self) -> Result<Stat, FsError> {
                self.inner.stat()
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Arc::clone(&self.inner).open(flags, prepared)
            }
            fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
                Ok(0) // Inject premature EOF before staged_size!
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }
        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            let work_layer = ovl.work_layer().expect("work layer");
            let staged_real = work_layer
                .fs
                .create(&work_layer.root, "eof_tmp", FileMode::regular(0o600), &ctx)
                .expect("staged");
            assert_eq!(staged_real.write_at(0, &[0xAB; 4096]), Ok(4096));
            // lint-fallible: BOUNDED(test-only fixture)
            let bad_staged: Arc<dyn Inode> = Arc::new(PrematureEofStaged { inner: staged_real });
            assert_eq!(
                ovl.finalize_metacopy_from_staged(
                    ovl_node,
                    &cur_upper,
                    &bad_staged,
                    "eof_tmp",
                    &ctx
                )
                .err(),
                Some(FsError::Io),
                "locked metacopy finalization must reject premature EOF"
            );
            assert!(
                ovl_node.inner.read().metacopy,
                "failed locked finalization must preserve metacopy"
            );
        }

        // 2. [A4-M2 / B4-M1 / C4-M8 / C4-m3] Real unlocked promotion rollback +
        //    concurrent `chown(clear_setid=true)` + `utimensat(mtime=T_user)`:
        //    Inject failure mid-`finalize_metacopy_from_staged_unlocked` after a
        //    concurrent `chown(clear_setid=true)` and `utimensat(mtime=T_user)`
        //    run on the live `OverlayInode`; verify BOTH survive rollback `truncate(0)`!
        let user_mtime = crate::TimeSpec {
            sec: 1_700_000_123,
            nsec: 456_789_000,
        };
        struct HookedStaged {
            inner: Arc<dyn Inode>,
            on_read: Mutex<Option<alloc::boxed::Box<dyn FnMut() -> Result<usize, FsError> + Send>>>,
        }
        impl Inode for HookedStaged {
            fn ino(&self) -> u64 {
                self.inner.ino()
            }
            fn fs_id(&self) -> u64 {
                self.inner.fs_id()
            }
            fn stat(&self) -> Result<Stat, FsError> {
                self.inner.stat()
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Arc::clone(&self.inner).open(flags, prepared)
            }
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
                if let Some(ref mut cb) = *self.on_read.lock() {
                    return cb();
                }
                self.inner.read_at(offset, buf)
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }
        {
            let staged_real = {
                let topo = crate::topology::write();
                let ctx = topo.setup(0, 0);
                let work_layer = ovl.work_layer().expect("work layer");
                let s = work_layer
                    .fs
                    .create(&work_layer.root, "rb_meta", FileMode::regular(0o600), &ctx)
                    .expect("staged rb_meta");
                assert_eq!(s.write_at(0, &[0xCC; 4096]), Ok(4096));
                s
            };
            let file_cb = Arc::clone(&file);
            let ovl_cb = Arc::clone(&ovl);
            // lint-fallible: BOUNDED(test-only fixture)
            let hooked: Arc<dyn Inode> = Arc::new(HookedStaged {
                inner: staged_real,
                on_read: Mutex::new(Some(alloc::boxed::Box::new(move || {
                    let node_cb = file_cb.as_any().downcast_ref::<OverlayInode>().unwrap();
                    let topo = crate::topology::write();
                    let ctx = topo.setup(0, 0);
                    // Competing non-truncate copy-up MUST see active shared promotion -> Again:
                    assert_eq!(
                        ovl_cb.copy_up_data_with_context(node_cb, false, &ctx).err(),
                        Some(FsError::Again)
                    );
                    // Concurrent `chown(clear_setid=true)` (no explicit mode) + `utimensat(mtime)`:
                    let attr = SetAttr {
                        mode: None,
                        uid: Some(1000),
                        gid: None,
                        atime: None,
                        mtime: Some(user_mtime),
                        clear_setid: true,
                    };
                    file_cb.setattr(&attr, &ctx).expect("concurrent setattr");
                    Err(FsError::Io) // Force production rollback path!
                }))),
            });
            assert_eq!(
                ovl.finalize_metacopy_from_staged_unlocked(
                    ovl_node, &cur_upper, &hooked, "rb_meta", 0, 0
                )
                .err(),
                Some(FsError::Io)
            );
            let st_after = cur_upper.stat().expect("stat after rollback");
            assert_eq!(
                st_after.mode.perm & 0o6000,
                0,
                "rollback must NOT reinstate setuid/setgid cleared by concurrent chown(clear_setid=true)"
            );
            assert_eq!(st_after.uid, 1000, "rollback must preserve concurrent uid");
            assert_eq!(
                (st_after.mtime.sec, st_after.mtime.nsec),
                (user_mtime.sec, user_mtime.nsec),
                "rollback truncate(0) must preserve concurrent explicit mtime"
            );
            assert!(ovl_node.inner.read().metacopy);
        }

        // 3. [A4-M1 / C4-m3] Real unlocked promotion rollback ownership under
        //    competing `truncate(0)` + new write: inject failure AFTER competing
        //    `truncate(0)` + write commits, execute real production rollback, and
        //    verify competing writer's `FRESH_DATA` is NOT truncated!
        {
            let staged_real = {
                let topo = crate::topology::write();
                let ctx = topo.setup(0, 0);
                let work_layer = ovl.work_layer().expect("work layer");
                let s = work_layer
                    .fs
                    .create(&work_layer.root, "rb_trunc", FileMode::regular(0o600), &ctx)
                    .expect("staged rb_trunc");
                assert_eq!(s.write_at(0, &[0xDD; 4096]), Ok(4096));
                s
            };
            let file_cb = Arc::clone(&file);
            // lint-fallible: BOUNDED(test-only fixture)
            let hooked: Arc<dyn Inode> = Arc::new(HookedStaged {
                inner: staged_real,
                on_read: Mutex::new(Some(alloc::boxed::Box::new(move || {
                    // Competing truncate(0) + write commits while unlocked promotion is active:
                    file_cb.truncate(0).expect("competing truncate(0)");
                    assert_eq!(file_cb.write_at(0, b"FRESH_DATA"), Ok(10));
                    Err(FsError::Io) // Trigger production rollback in superseded promoter!
                }))),
            });
            assert_eq!(
                ovl.finalize_metacopy_from_staged_unlocked(
                    ovl_node, &cur_upper, &hooked, "rb_trunc", 0, 0
                )
                .err(),
                Some(FsError::Io)
            );
            assert!(!ovl_node.inner.read().metacopy);
            let mut readback = [0u8; 10];
            assert_eq!(file.read_at(0, &mut readback), Ok(10));
            assert_eq!(
                &readback, b"FRESH_DATA",
                "superseded promotion rollback must NEVER truncate competing writer's committed data"
            );
        }

        // 4. [A5-M8 / B5-M5 / B5-M6] Concurrent final unlink during active unlocked
        //    metacopy promotion MUST release `metacopy_promos` (no leaked map entry),
        //    AND unlocked sparse promotion MUST reject a shrunk staged inode on
        //    `SEEK_DATA -> Err(NoDevice)` instead of publishing zero-filled holes!
        {
            // Create a fresh lower+metacopy file `unlink_me` to test concurrent unlink + shrink:
            let lower_u = {
                let topo = crate::topology::write();
                let ctx = topo.setup(0, 0);
                let l = lower
                    .create(
                        &lower.root_inode(),
                        "unlink_me",
                        FileMode::regular(0o644),
                        &ctx,
                    )
                    .expect("lower unlink_me");
                assert_eq!(l.write_at(0, &[0x55; 4096]), Ok(4096));
                l
            };
            drop(lower_u);
            let ovl_u = ovl
                .lookup(&ovl.root_inode(), "unlink_me")
                .expect("lookup unlink_me");
            {
                let topo = crate::topology::write();
                let ctx = topo.setup(0, 0);
                ovl_u
                    .setattr(
                        &SetAttr {
                            mode: Some(0o600),
                            uid: None,
                            gid: None,
                            atime: None,
                            mtime: None,
                            clear_setid: false,
                        },
                        &ctx,
                    )
                    .expect("metacopy copy-up unlink_me");
            }
            let ovl_u_node = ovl_u
                .as_any()
                .downcast_ref::<OverlayInode>()
                .expect("overlay inode");
            let cur_upper_u = ovl_u_node
                .inner
                .read()
                .upper
                .clone()
                .expect("upper unlink_me");
            assert!(ovl_u_node.inner.read().metacopy);

            // 4a. [B5-M6] Unlocked sparse promotion rejects shrunk staged inode on SEEK_DATA -> NoDevice:
            struct ShrinkingSeekStaged {
                inner: Arc<dyn Inode>,
            }
            impl Inode for ShrinkingSeekStaged {
                fn ino(&self) -> u64 {
                    self.inner.ino()
                }
                fn fs_id(&self) -> u64 {
                    self.inner.fs_id()
                }
                fn stat(&self) -> Result<Stat, FsError> {
                    self.inner.stat()
                }
                fn open(
                    self: Arc<Self>,
                    flags: OpenFlags,
                    prepared: PreparedFileHandle,
                ) -> Result<FileDescriptor, FsError> {
                    Arc::clone(&self.inner).open(flags, prepared)
                }
                fn read_at(&self, o: u64, b: &mut [u8]) -> Result<usize, FsError> {
                    self.inner.read_at(o, b)
                }
                fn write_at(&self, o: u64, b: &[u8]) -> Result<usize, FsError> {
                    self.inner.write_at(o, b)
                }
                fn seek_data(&self, _off: u64) -> Result<u64, FsError> {
                    // Simulate staged file shrinking right before SEEK_DATA returns ENXIO:
                    let _ = self.inner.truncate(0);
                    Err(FsError::NoDevice)
                }
                fn as_any(&self) -> &dyn core::any::Any {
                    self
                }
                fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                    self
                }
            }
            let staged_shrink = {
                let topo = crate::topology::write();
                let ctx = topo.setup(0, 0);
                let work_layer = ovl.work_layer().expect("work layer");
                let s = work_layer
                    .fs
                    .create(
                        &work_layer.root,
                        "rb_shrink",
                        FileMode::regular(0o600),
                        &ctx,
                    )
                    .expect("staged rb_shrink");
                assert_eq!(s.write_at(0, &[0xCC; 4096]), Ok(4096));
                s
            };
            // lint-fallible: BOUNDED(test-only fixture)
            let hooked_shrink: Arc<dyn Inode> = Arc::new(ShrinkingSeekStaged {
                inner: staged_shrink,
            });
            assert_eq!(
                ovl.finalize_metacopy_from_staged_unlocked(
                    ovl_u_node,
                    &cur_upper_u,
                    &hooked_shrink,
                    "rb_shrink",
                    0,
                    0,
                )
                .err(),
                Some(FsError::Io),
                "unlocked sparse promotion must reject shrunk staged inode instead of publishing holes"
            );
            assert!(ovl_u_node.inner.read().metacopy);
            assert!(
                ovl.metacopy_promos.lock().is_empty(),
                "failed promotion must release metacopy_promos entry"
            );

            // 4b. [A5-M8 / B5-M5] Concurrent final unlink clearing metacopy xattr mid-promotion
            //     must NOT leak `metacopy_promos`!
            let staged_unlink = {
                let topo = crate::topology::write();
                let ctx = topo.setup(0, 0);
                let work_layer = ovl.work_layer().expect("work layer");
                let s = work_layer
                    .fs
                    .create(
                        &work_layer.root,
                        "rb_unlink",
                        FileMode::regular(0o600),
                        &ctx,
                    )
                    .expect("staged rb_unlink");
                assert_eq!(s.write_at(0, &[0xEE; 4096]), Ok(4096));
                s
            };
            let ovl_cb = Arc::clone(&ovl);
            let target_ino = ovl_u.ino();
            // lint-fallible: BOUNDED(test-only fixture)
            let hooked_unlink: Arc<dyn Inode> = Arc::new(HookedStaged {
                inner: staged_unlink,
                on_read: Mutex::new(Some(alloc::boxed::Box::new(move || {
                    // Concurrent final unlink removes upper link and clears metacopy xattr:
                    let topo = crate::topology::write();
                    let ctx = topo.setup(0, 0);
                    ovl_cb
                        .unlink(
                            &ovl_cb.root_inode(),
                            "unlink_me",
                            target_ino,
                            Some(false),
                            &ctx,
                        )
                        .expect("concurrent unlink");
                    Err(FsError::Io)
                }))),
            });
            assert_eq!(
                ovl.finalize_metacopy_from_staged_unlocked(
                    ovl_u_node,
                    &cur_upper_u,
                    &hooked_unlink,
                    "rb_unlink",
                    0,
                    0,
                )
                .err(),
                Some(FsError::Io)
            );
            assert!(
                ovl.metacopy_promos.lock().is_empty(),
                "concurrent final unlink during promotion must leave metacopy_promos empty"
            );
        }
    }

    #[test]
    fn overlay_throttled_copyup_defers_zero_meta_and_fast_link_abs_fallback() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        struct DiskBackedInode {
            inner: Arc<dyn Inode>,
            fs_id: u64,
        }

        impl Inode for DiskBackedInode {
            fn ino(&self) -> u64 {
                self.inner.ino()
            }
            fn fs_id(&self) -> u64 {
                self.fs_id
            }
            fn is_file(&self) -> bool {
                self.inner.is_file()
            }
            fn is_dir(&self) -> bool {
                self.inner.is_dir()
            }
            fn is_disk_backed(&self) -> bool {
                true
            }
            fn stat(&self) -> Result<Stat, FsError> {
                let mut st = self.inner.stat()?;
                st.dev = self.fs_id;
                Ok(st)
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
                self.inner.read_at(offset, buf)
            }
            fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
                self.inner.write_at(offset, data)
            }
            fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
                self.inner.readdir(offset)
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }

        struct DiskBackedFs {
            inner: Arc<RamFs>,
            fs_id: u64,
        }

        impl FileSystem for DiskBackedFs {
            fn fs_id(&self) -> u64 {
                self.fs_id
            }
            fn fs_type(&self) -> &'static str {
                "disk_lower"
            }
            fn root_inode(&self) -> Arc<dyn Inode> {
                // lint-fallible: BOUNDED(test-only fixture)
                Arc::new(DiskBackedInode {
                    inner: self.inner.root_inode(),
                    fs_id: self.fs_id,
                })
            }
            fn lookup(
                &self,
                parent: &Arc<dyn Inode>,
                name: &str,
            ) -> Result<Arc<dyn Inode>, FsError> {
                let inner_parent = parent
                    .as_any()
                    .downcast_ref::<DiskBackedInode>()
                    .map(|p| Arc::clone(&p.inner))
                    .ok_or(FsError::Invalid)?;
                let child = self.inner.lookup(&inner_parent, name)?;
                // lint-fallible: BOUNDED(test-only fixture)
                Ok(Arc::new(DiskBackedInode {
                    inner: child,
                    fs_id: self.fs_id,
                }))
            }
            fn create(
                &self,
                _parent: &Arc<dyn Inode>,
                _name: &str,
                _mode: FileMode,
                _ctx: &MutationContext<'_>,
            ) -> Result<Arc<dyn Inode>, FsError> {
                Err(FsError::ReadOnly)
            }
            fn unlink(
                &self,
                _parent: &Arc<dyn Inode>,
                _name: &str,
                _expected_ino: u64,
                _must_be_dir: Option<bool>,
                _ctx: &MutationContext<'_>,
            ) -> Result<(), FsError> {
                Err(FsError::ReadOnly)
            }
            fn statfs(&self) -> Result<FsStat, FsError> {
                self.inner.statfs()
            }
        }

        // 1. Stacked-lower metacopy: 0-byte `lower0:/hardened.bin` (metacopy, redirect="/orig.bin")
        //    pointing to non-empty disk-backed `lower1:/orig.bin`.
        let lower0 = RamFs::try_new().expect("lower0");
        let lower1_raw = RamFs::try_new().expect("lower1_raw");
        let payload = b"disk-backed-lower1-payload";
        make_ramfs_file(&lower1_raw, &lower1_raw.root_inode(), "orig.bin", payload);
        make_ramfs_file(&lower0, &lower0.root_inode(), "hardened.bin", b"");
        let l0_meta = lower0
            .lookup(&lower0.root_inode(), "hardened.bin")
            .expect("l0 meta");
        let cfg = OverlayConfig {
            redirect_dir: RedirectDirMode::On,
            metacopy: true,
            userxattr: false,
        };
        mark_file_metacopy_cfg(&cfg, &(lower0.clone() as Arc<dyn FileSystem>), &l0_meta)
            .expect("mark l0 metacopy");
        set_redirect_xattr_cfg(
            &cfg,
            &(lower0.clone() as Arc<dyn FileSystem>),
            &l0_meta,
            "/orig.bin",
        )
        .expect("set l0 redirect");

        let lower1_fs_id = lower1_raw.fs_id();
        // lint-fallible: BOUNDED(test-only fixture)
        let lower1: Arc<dyn FileSystem> = Arc::new(DiskBackedFs {
            inner: lower1_raw,
            fs_id: lower1_fs_id,
        });
        let upper = RamFs::try_new().expect("upper");
        let upper_dir = make_ramfs_dir(&upper, &upper.root_inode(), "upper");
        let work_dir = make_ramfs_dir(&upper, &upper.root_inode(), "work");
        let ovl = OverlayFs::try_new_with_config(
            layers(&[
                OverlayLayer::standalone(lower0.clone(), lower0.root_inode()),
                OverlayLayer::standalone(Arc::clone(&lower1), lower1.root_inode()),
            ]),
            Some(OverlayLayer::standalone(upper.clone(), upper_dir)),
            Some(OverlayLayer::standalone(upper.clone(), work_dir)),
            cfg,
        )
        .expect("overlayfs stacked disk lower");

        // Even though `lower0:/hardened.bin` has `stat().size == 0`, locked
        // `copy_up_full_with_context` must defer with `FsError::Again` so no
        // disk-backed I/O lease runs under `topology::write()`.
        let hardened = ovl
            .lookup(&ovl.root_inode(), "hardened.bin")
            .expect("lookup hardened.bin");
        let hardened_node = hardened
            .as_any()
            .downcast_ref::<OverlayInode>()
            .expect("OverlayInode");
        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            assert_eq!(
                ovl.copy_up_full_with_context(hardened_node, &ctx).err(),
                Some(FsError::Again),
                "0-byte stacked metacopy over disk-backed lower must defer copy-up out of topology::write()"
            );
        }
        assert!(
            hardened
                .prepare_io_copy_up_unlocked(true)
                .expect("unlocked copy-up for stacked metacopy"),
            "unlocked copy-up must promote stacked metacopy file"
        );
        let mut buf = [0u8; 64];
        let n = hardened.read_at(0, &mut buf).expect("read promoted");
        assert_eq!(&buf[..n], payload);
        assert!(
            hardened
                .prepare_io_copy_up_unlocked(true)
                .expect("concurrently already-promoted inode must return retryable Ok(true)"),
            "already-promoted upper inode must return Ok(true) so racing link/rename/setattr retries instead of leaking EAGAIN"
        );

        // 2. Metacopy upper over disk-backed lower must also defer `copy_up_data_with_context`
        //    AND `finalize_metacopy_from_staged` (when staged/upper is disk-backed) out of
        //    `topology::write()` regardless of initial size.
        let orig_ovl = ovl
            .lookup(&ovl.root_inode(), "orig.bin")
            .expect("lookup orig.bin");
        let orig_node = orig_ovl
            .as_any()
            .downcast_ref::<OverlayInode>()
            .expect("orig OverlayInode");
        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            // `setattr` creates a 0-byte upper metacopy first.
            orig_ovl
                .setattr(
                    &SetAttr {
                        mode: Some(0o600),
                        ..Default::default()
                    },
                    &ctx,
                )
                .expect("metacopy setattr");
            assert!(orig_node.inner.read().metacopy);
            assert_eq!(
                ovl.copy_up_data_with_context(orig_node, false, &ctx).err(),
                Some(FsError::Again),
                "metacopy data promotion over disk-backed lower must defer out of topology::write()"
            );
            let cur_upper = orig_node
                .inner
                .read()
                .upper
                .clone()
                .expect("metacopy upper");
            let work_layer = ovl.work_layer().expect("work layer");
            let raw_staged = work_layer
                .fs
                .create(
                    &work_layer.root,
                    "disk_staged",
                    FileMode::regular(0o600),
                    &ctx,
                )
                .expect("create raw staged");
            assert_eq!(raw_staged.write_at(0, payload), Ok(payload.len()));
            // lint-fallible: BOUNDED(test-only fixture)
            let disk_staged: Arc<dyn Inode> = Arc::new(DiskBackedInode {
                inner: raw_staged,
                fs_id: work_layer.fs.fs_id(),
            });
            assert_eq!(
                ovl.finalize_metacopy_from_staged(
                    orig_node,
                    &cur_upper,
                    &disk_staged,
                    "disk_staged",
                    &ctx,
                )
                .err(),
                Some(FsError::Again),
                "disk-backed staged metacopy finalization must defer to unlocked helper"
            );
            let _ = work_layer.fs.unlink(
                &work_layer.root,
                "disk_staged",
                disk_staged.ino(),
                Some(false),
                &ctx,
            );
        }

        // 3. `Vfs::fast_link_abs` must translate overlayfs copy-up `FsError::Again`
        //    into `Ok(None)` fallback instead of returning `EAGAIN` to userspace.
        let upper2 = RamFs::try_new().expect("upper2");
        let upper2_dir = make_ramfs_dir(&upper2, &upper2.root_inode(), "upper");
        let work2_dir = make_ramfs_dir(&upper2, &upper2.root_inode(), "work");
        let ovl2 = OverlayFs::try_new_with_config(
            layers(&[OverlayLayer::standalone(
                Arc::clone(&lower1),
                lower1.root_inode(),
            )]),
            Some(OverlayLayer::standalone(upper2.clone(), upper2_dir)),
            Some(OverlayLayer::standalone(upper2.clone(), work2_dir)),
            OverlayConfig::default(),
        )
        .expect("overlayfs for fast_link_abs");
        let root_ramfs = RamFs::try_new().expect("root ramfs");
        let _ = make_ramfs_dir(&root_ramfs, &root_ramfs.root_inode(), "ovl");
        let vfs = crate::manager::Vfs::new();
        vfs.mount_in_namespace(&kernel_core::ROOT_MNT_NAMESPACE, "/", root_ramfs)
            .expect("mount root");
        vfs.mount_in_namespace(
            &kernel_core::ROOT_MNT_NAMESPACE,
            "/ovl",
            Arc::clone(&ovl2) as Arc<dyn FileSystem>,
        )
        .expect("mount /ovl");
        lsm::init();
        let seq = kernel_core::process::syscall_slow_event_seq();
        assert_eq!(
            vfs.fast_link_abs("/ovl/orig.bin", "/ovl/orig_link.bin", false, 0, 0, seq),
            Ok(None),
            "fast_link_abs must return Ok(None) fallback when overlayfs defers copy-up with Again"
        );
        let root_dir = vfs.test_root_dir_handle().expect("root dir handle");
        let proc_name = kernel_core::process::ProcessNameSnapshot::from_parts("ovl-link-test", "");
        let proc_arc =
            kernel_core::process::Process::try_new_pcb(0, 1, proc_name, 120).expect("test pcb");
        let pid = {
            let mut table = kernel_core::process::PROCESS_TABLE.lock();
            if table.is_empty() {
                table.try_push(None).expect("pid 0 slot");
            }
            let slot = table.len();
            table
                .try_push(Some(Arc::clone(&proc_arc)))
                .expect("test pid slot");
            {
                let mut pcb = proc_arc.lock();
                pcb.pid = slot;
                pcb.tgid = slot;
                pcb.state = kernel_core::process::ProcessState::Running;
                let _ = pcb.fs.replace(kernel_core::fs_context::FsContextState {
                    root: Some(Arc::clone(&root_dir)),
                    cwd: Some(root_dir),
                    chrooted: false,
                    generation: 1,
                });
                pcb.shared_credentials().hosted_mutate_credentials(|c| {
                    c.uid = 0;
                    c.euid = 0;
                    c.suid = 0;
                    c.fsuid = 0;
                    c.gid = 0;
                    c.egid = 0;
                    c.sgid = 0;
                    c.fsgid = 0;
                });
            }
            slot
        };
        let prev_pid = kernel_core::process::current_pid();
        kernel_core::process::set_current_pid(Some(pid));
        struct ProcCleanup(usize, Option<usize>);
        impl Drop for ProcCleanup {
            fn drop(&mut self) {
                kernel_core::process::set_current_pid(self.1);
                let mut table = kernel_core::process::PROCESS_TABLE.lock();
                if let Some(s) = table.get_mut(self.0) {
                    *s = None;
                }
            }
        }
        let _proc_cleanup = ProcCleanup(pid, prev_pid);

        vfs.link_at(
            -100,
            "/ovl/orig.bin",
            -100,
            "/ovl/orig_link.bin",
            false,
            false,
        )
        .expect("link_at slow path must complete unlocked copy-up and hardlink");
        let linked = ovl2
            .lookup(&ovl2.root_inode(), "orig_link.bin")
            .expect("lookup linked");
        let n2 = linked.read_at(0, &mut buf).expect("read linked");
        assert_eq!(&buf[..n2], payload);
    }

    #[test]
    fn overlay_unpriv_copyup_rejects_unreadable_and_unmapped_lower() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let lower_fs = RamFs::try_new().expect("lower ramfs");
        let upper_fs = RamFs::try_new().expect("upper ramfs");
        let topo = crate::topology::write();
        let ctx = topo.setup(0, 0);
        let upper_dir = upper_fs
            .create(
                &upper_fs.root_inode(),
                "upper",
                FileMode::directory(0o755),
                &ctx,
            )
            .expect("upper dir");
        let work_dir = upper_fs
            .create(
                &upper_fs.root_inode(),
                "work",
                FileMode::directory(0o755),
                &ctx,
            )
            .expect("work dir");

        let lower_root = lower_fs.root_inode();
        // Lower file owned by uid 0 with mode 0600 (unreadable by mounter uid 1000).
        let secret = lower_fs
            .create(&lower_root, "secret.txt", FileMode::regular(0o600), &ctx)
            .expect("create secret");
        secret.write_at(0, b"top-secret").expect("write secret");
        secret
            .setattr(
                &SetAttr {
                    mode: Some(0o600),
                    uid: Some(0),
                    gid: Some(0),
                    atime: None,
                    mtime: None,
                    clear_setid: false,
                },
                &ctx,
            )
            .expect("chown secret");

        // World-readable lower file owned by unmapped uid 0.
        let unmapped_ro = lower_fs
            .create(&lower_root, "world.txt", FileMode::regular(0o644), &ctx)
            .expect("create world");
        unmapped_ro.write_at(0, b"public").expect("write world");

        let mut lowers = AdmittedVec::new(HeapClass::Vfs);
        lowers
            .try_push(OverlayLayer::standalone(
                Arc::clone(&lower_fs) as Arc<dyn FileSystem>,
                Arc::clone(&lower_root),
            ))
            .ok()
            .expect("push lower");
        let ovl = OverlayFs::try_new(
            lowers,
            Some(OverlayLayer::standalone(
                Arc::clone(&upper_fs) as Arc<dyn FileSystem>,
                Arc::clone(&upper_dir),
            )),
            Some(OverlayLayer::standalone(
                Arc::clone(&upper_fs) as Arc<dyn FileSystem>,
                Arc::clone(&work_dir),
            )),
        )
        .expect("overlay");
        ovl.set_unpriv_userns(true, 1000, 1000);

        let ovl_root = ovl.root_inode();
        let secret_ovl = ovl.lookup(&ovl_root, "secret.txt").expect("lookup secret");
        assert_eq!(
            ovl.rename(
                &ovl_root,
                "secret.txt",
                &ovl_root,
                "stolen.txt",
                false,
                secret_ovl.ino(),
                None,
                &ctx,
            ),
            Err(FsError::PermDenied)
        );
        assert_eq!(
            ovl.link(&ovl_root, "linked.txt", &secret_ovl, &ctx).err(),
            Some(FsError::PermDenied)
        );

        let world_ovl = ovl.lookup(&ovl_root, "world.txt").expect("lookup world");
        assert_eq!(
            ovl.rename(
                &ovl_root,
                "world.txt",
                &ovl_root,
                "world2.txt",
                false,
                world_ovl.ino(),
                None,
                &ctx,
            ),
            Err(FsError::Overflow)
        );

        // Neither upperdir nor workdir may have any leftover files.
        assert!(is_directory_empty(&upper_dir).expect("upper empty"));
        assert!(is_directory_empty(&work_dir).expect("work empty"));
    }

    #[test]
    fn overlay_xino_listing_does_not_grow_ino_map() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let lower_fs = RamFs::try_new().expect("lower ramfs");
        let upper_fs = RamFs::try_new().expect("upper ramfs");
        let topo = crate::topology::write();
        let ctx = topo.setup(0, 0);
        let upper_dir = upper_fs
            .create(
                &upper_fs.root_inode(),
                "upper",
                FileMode::directory(0o755),
                &ctx,
            )
            .expect("upper dir");
        let work_dir = upper_fs
            .create(
                &upper_fs.root_inode(),
                "work",
                FileMode::directory(0o755),
                &ctx,
            )
            .expect("work dir");
        let lower_root = lower_fs.root_inode();
        for i in 0..256u32 {
            let name = alloc::format!("file_{i:04}");
            let _ = lower_fs
                .create(&lower_root, &name, FileMode::regular(0o644), &ctx)
                .expect("create lower file");
        }
        let mut lowers = AdmittedVec::new(HeapClass::Vfs);
        lowers
            .try_push(OverlayLayer::standalone(
                Arc::clone(&lower_fs) as Arc<dyn FileSystem>,
                Arc::clone(&lower_root),
            ))
            .ok()
            .expect("push lower");
        let ovl = OverlayFs::try_new(
            lowers,
            Some(OverlayLayer::standalone(
                Arc::clone(&upper_fs) as Arc<dyn FileSystem>,
                upper_dir,
            )),
            Some(OverlayLayer::standalone(
                Arc::clone(&upper_fs) as Arc<dyn FileSystem>,
                work_dir,
            )),
        )
        .expect("overlay");

        let ovl_root = ovl.root_inode();
        let mut off = 0usize;
        let mut seen = 0usize;
        while let Some((next, ent)) = ovl_root.readdir(off).expect("readdir") {
            off = next;
            if ent.name != "." && ent.name != ".." {
                seen += 1;
                let looked = ovl.lookup(&ovl_root, &ent.name).expect("lookup");
                assert_eq!(looked.ino(), ent.ino);
            }
        }
        assert_eq!(seen, 256);
        assert_eq!(
            ovl.ino_map.read().len(),
            0,
            "listing and looking up lower files must not grow ino_map"
        );
    }

    #[test]
    fn overlay_unlink_propagates_lower_io_error() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        struct FailOnceLookupFs {
            inner: Arc<RamFs>,
            fail_name: &'static str,
            fail_once: AtomicBool,
        }
        impl FileSystem for FailOnceLookupFs {
            fn fs_id(&self) -> u64 {
                self.inner.fs_id()
            }
            fn fs_type(&self) -> &'static str {
                "fail_once_ramfs"
            }
            fn root_inode(&self) -> Arc<dyn Inode> {
                self.inner.root_inode()
            }
            fn lookup(
                &self,
                parent: &Arc<dyn Inode>,
                name: &str,
            ) -> Result<Arc<dyn Inode>, FsError> {
                if name == self.fail_name && self.fail_once.swap(false, Ordering::AcqRel) {
                    return Err(FsError::Io);
                }
                self.inner.lookup(parent, name)
            }
        }

        let raw_lower = RamFs::try_new().expect("lower ramfs");
        let upper_fs = RamFs::try_new().expect("upper ramfs");
        let topo = crate::topology::write();
        let ctx = topo.setup(0, 0);
        let upper_dir = upper_fs
            .create(
                &upper_fs.root_inode(),
                "upper",
                FileMode::directory(0o755),
                &ctx,
            )
            .expect("upper dir");
        let work_dir = upper_fs
            .create(
                &upper_fs.root_inode(),
                "work",
                FileMode::directory(0o755),
                &ctx,
            )
            .expect("work dir");

        let lf = raw_lower
            .create(
                &raw_lower.root_inode(),
                "victim.txt",
                FileMode::regular(0o644),
                &ctx,
            )
            .expect("create lower victim");
        lf.write_at(0, b"old-lower").expect("write lower");
        let uf = upper_fs
            .create(&upper_dir, "victim.txt", FileMode::regular(0o644), &ctx)
            .expect("create upper victim");
        uf.write_at(0, b"new-upper").expect("write upper");

        let failing_lower = Arc::try_new(FailOnceLookupFs {
            inner: Arc::clone(&raw_lower),
            fail_name: "victim.txt",
            fail_once: AtomicBool::new(true),
        })
        .expect("failing lower");
        let mut lowers = AdmittedVec::new(HeapClass::Vfs);
        lowers
            .try_push(OverlayLayer::standalone(
                Arc::clone(&failing_lower) as Arc<dyn FileSystem>,
                raw_lower.root_inode(),
            ))
            .ok()
            .expect("push lower");
        let ovl = OverlayFs::try_new(
            lowers,
            Some(OverlayLayer::standalone(
                Arc::clone(&upper_fs) as Arc<dyn FileSystem>,
                Arc::clone(&upper_dir),
            )),
            Some(OverlayLayer::standalone(
                Arc::clone(&upper_fs) as Arc<dyn FileSystem>,
                work_dir,
            )),
        )
        .expect("overlay");

        let ovl_root = ovl.root_inode();
        let victim = ovl
            .lookup(&ovl_root, "victim.txt")
            .expect("lookup upper victim");
        // Lower lookup fails with Io: unlink must propagate Io and leave upper intact!
        assert_eq!(
            ovl.unlink(&ovl_root, "victim.txt", victim.ino(), Some(false), &ctx),
            Err(FsError::Io)
        );
        assert!(
            upper_fs.lookup(&upper_dir, "victim.txt").is_ok(),
            "upper file must remain intact when lower existence check returns Io"
        );
    }

    #[test]
    fn overlay_unpriv_userns_creds_dac_groups_and_metacopy_promotion() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let lower_fs = RamFs::try_new().expect("lower ramfs");
        let upper_fs = RamFs::try_new().expect("upper ramfs");
        let lower_root = lower_fs.root_inode();
        let cfg = OverlayConfig {
            metacopy: true,
            redirect_dir: RedirectDirMode::On,
            ..OverlayConfig::default()
        };

        let (upper_dir, work_dir) = {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            let upper_dir = upper_fs
                .create(
                    &upper_fs.root_inode(),
                    "upper",
                    FileMode::directory(0o755),
                    &ctx,
                )
                .expect("upper dir");
            let work_dir = upper_fs
                .create(
                    &upper_fs.root_inode(),
                    "work",
                    FileMode::directory(0o755),
                    &ctx,
                )
                .expect("work dir");

            let make_owned = |name: &str, mode: u16, uid: u32, gid: u32, data: &[u8]| {
                let f = lower_fs
                    .create(&lower_root, name, FileMode::regular(mode), &ctx)
                    .expect("create lower file");
                f.write_at(0, data).expect("write lower file");
                f.setattr(
                    &SetAttr {
                        mode: Some(mode),
                        uid: Some(uid),
                        gid: Some(gid),
                        atime: None,
                        mtime: None,
                        clear_setid: false,
                    },
                    &ctx,
                )
                .expect("chown lower file");
            };

            // Unmapped host-uid-0 0o600 file: unreadable even with DAC caps.
            make_owned("root_secret.txt", 0o600, 0, 0, b"root-secret");
            // Mapped host-uid-1001 0o600 files: readable with cap_dac_read_search, denied without caps.
            make_owned("mapped_peer.txt", 0o600, 1001, 1001, b"peer-secret");
            make_owned("mapped_peer_nocaps.txt", 0o600, 1001, 1001, b"peer-nocaps");
            // Mapped uid-1001 gid-2000 0o040 files: readable via supplementary group 2000 when caps are false.
            make_owned("group_file.txt", 0o040, 1001, 2000, b"group-readable");
            make_owned("group_file_denied.txt", 0o040, 1001, 2000, b"group-denied");
            // Unmapped host-uid-0 0o600 lower backing a pre-existing metacopy upper.
            make_owned("meta_secret.txt", 0o600, 0, 0, b"metacopy-secret");

            let meta_upper = upper_fs
                .create(
                    &upper_dir,
                    "meta_secret.txt",
                    FileMode::regular(0o644),
                    &ctx,
                )
                .expect("create upper metacopy");
            meta_upper
                .setattr(
                    &SetAttr {
                        mode: Some(0o644),
                        uid: Some(1000),
                        gid: Some(1000),
                        atime: None,
                        mtime: None,
                        clear_setid: false,
                    },
                    &ctx,
                )
                .expect("chown upper metacopy");
            mark_file_metacopy_cfg(
                &cfg,
                &(Arc::clone(&upper_fs) as Arc<dyn FileSystem>),
                &meta_upper,
            )
            .expect("mark metacopy xattr");

            (upper_dir, work_dir)
        };

        let root_user_ns = kernel_core::user_namespace::root_user_namespace();
        let child_user_ns =
            kernel_core::user_namespace::UserNamespace::new_child(root_user_ns.clone())
                .expect("child user_ns");
        // Map host uid/gid 1000..1002 and 2000 into child_user_ns (leaving host 0 unmapped).
        let mappings = || {
            // lint-fallible: BOUNDED(test-only fixture)
            alloc::vec![
                kernel_core::user_namespace::UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 2,
                },
                kernel_core::user_namespace::UidGidMapping {
                    ns_id: 1000,
                    host_id: 2000,
                    count: 1,
                },
            ]
        };
        child_user_ns
            .set_uid_map_from_parent(mappings(), &root_user_ns, 0, true, true)
            .expect("uid_map");
        child_user_ns
            .set_gid_map_from_parent(mappings(), &root_user_ns, 0, true, true)
            .expect("gid_map");

        let ovl = OverlayFs::try_new_with_config(
            layers(&[OverlayLayer::standalone(
                Arc::clone(&lower_fs) as Arc<dyn FileSystem>,
                Arc::clone(&lower_root),
            )]),
            Some(OverlayLayer::standalone(
                Arc::clone(&upper_fs) as Arc<dyn FileSystem>,
                Arc::clone(&upper_dir),
            )),
            Some(OverlayLayer::standalone(
                Arc::clone(&upper_fs) as Arc<dyn FileSystem>,
                Arc::clone(&work_dir),
            )),
            cfg,
        )
        .expect("overlay");

        // 1. Both cap_dac_override and cap_dac_read_search enabled: unmapped uid-0
        //    0o600 lower file MUST still fail PermDenied on both full copy-up and
        //    metacopy data promotion (`copy_up_data_with_context` & `has_metacopy_upper`).
        ovl.set_unpriv_userns_creds(1000, 1000, &[2000], Arc::clone(&child_user_ns), true, true)
            .expect("set_unpriv_userns_creds with caps");

        let ovl_root = ovl.root_inode();
        let root_secret = ovl
            .lookup(&ovl_root, "root_secret.txt")
            .expect("lookup root_secret");
        let root_secret_node = root_secret
            .as_any()
            .downcast_ref::<OverlayInode>()
            .expect("OverlayInode");
        {
            let topo = crate::topology::write();
            let ctx = topo.setup(1000, 1000);
            assert_eq!(
                ovl.copy_up_full_with_context(root_secret_node, &ctx).err(),
                Some(FsError::PermDenied),
                "unmapped host-uid-0 0o600 lower file must fail PermDenied despite DAC caps"
            );
        }
        assert_eq!(
            ovl.copy_up_data_standalone(root_secret_node, false).err(),
            Some(FsError::PermDenied),
            "standalone copy-up of unmapped host-uid-0 0o600 lower file must fail PermDenied"
        );

        let meta_secret = ovl
            .lookup(&ovl_root, "meta_secret.txt")
            .expect("lookup meta_secret");
        let meta_secret_node = meta_secret
            .as_any()
            .downcast_ref::<OverlayInode>()
            .expect("OverlayInode");
        {
            let inner = meta_secret_node.inner.read();
            assert!(
                inner.upper.is_some() && inner.metacopy,
                "meta_secret.txt must have has_metacopy_upper == true"
            );
        }
        {
            let topo = crate::topology::write();
            let ctx = topo.setup(1000, 1000);
            assert_eq!(
                ovl.copy_up_data_with_context(meta_secret_node, false, &ctx)
                    .err(),
                Some(FsError::PermDenied),
                "copy_up_data_with_context must enforce ensure_mounter_can_read_lower on lower_data_stat"
            );
        }
        assert_eq!(
            ovl.copy_up_data_standalone(meta_secret_node, false).err(),
            Some(FsError::PermDenied),
            "unlocked has_metacopy_upper promotion must enforce ensure_mounter_can_read_lower"
        );
        assert!(
            meta_secret_node.inner.read().metacopy,
            "failed metacopy promotion must keep metacopy flag intact"
        );

        // 2. Mapped host-uid-1001 0o600 file succeeds via cap_dac_read_search alone.
        ovl.set_unpriv_userns_creds(1000, 1000, &[2000], Arc::clone(&child_user_ns), false, true)
            .expect("set_unpriv_userns_creds read_search only");
        let mapped_peer = ovl
            .lookup(&ovl_root, "mapped_peer.txt")
            .expect("lookup mapped_peer");
        let mapped_peer_node = mapped_peer
            .as_any()
            .downcast_ref::<OverlayInode>()
            .expect("OverlayInode");
        let promoted_peer = ovl
            .copy_up_data_standalone(mapped_peer_node, false)
            .expect("mapped host-uid-1001 0o600 copy-up must succeed via cap_dac_read_search");
        assert_eq!(read_all(&promoted_peer), b"peer-secret");
        let peer_st = promoted_peer.stat().expect("peer stat");
        assert_eq!(peer_st.uid, 1001);
        assert_eq!(peer_st.gid, 1001);

        // 3. With both DAC caps false: 0o600 peer file fails, while 0o040 gid-2000
        //    file succeeds via supplementary group 2000.
        ovl.set_unpriv_userns_creds(
            1000,
            1000,
            &[2000],
            Arc::clone(&child_user_ns),
            false,
            false,
        )
        .expect("set_unpriv_userns_creds no caps");
        let peer_nocaps = ovl
            .lookup(&ovl_root, "mapped_peer_nocaps.txt")
            .expect("lookup peer_nocaps");
        let peer_nocaps_node = peer_nocaps
            .as_any()
            .downcast_ref::<OverlayInode>()
            .expect("OverlayInode");
        assert_eq!(
            ovl.copy_up_data_standalone(peer_nocaps_node, false).err(),
            Some(FsError::PermDenied),
            "0o600 peer file must fail PermDenied when DAC caps are false"
        );

        let group_file = ovl
            .lookup(&ovl_root, "group_file.txt")
            .expect("lookup group_file");
        let group_file_node = group_file
            .as_any()
            .downcast_ref::<OverlayInode>()
            .expect("OverlayInode");
        let promoted_group = ovl.copy_up_data_standalone(group_file_node, false).expect(
            "0o040 gid-2000 file must succeed via supplementary groups when caps are false",
        );
        assert_eq!(read_all(&promoted_group), b"group-readable");
        let grp_st = promoted_group.stat().expect("group stat");
        assert_eq!(grp_st.uid, 1001);
        assert_eq!(grp_st.gid, 2000);

        // Dropping supplementary group 2000 denies the same 0o040 gid-2000 file.
        ovl.set_unpriv_userns_creds(1000, 1000, &[], child_user_ns, false, false)
            .expect("set_unpriv_userns_creds no groups");
        let group_denied = ovl
            .lookup(&ovl_root, "group_file_denied.txt")
            .expect("lookup group_file_denied");
        let group_denied_node = group_denied
            .as_any()
            .downcast_ref::<OverlayInode>()
            .expect("OverlayInode");
        assert_eq!(
            ovl.copy_up_data_standalone(group_denied_node, false).err(),
            Some(FsError::PermDenied),
            "0o040 gid-2000 file must fail PermDenied without supplementary group 2000"
        );
    }

    #[test]
    fn overlay_xino_high_ino_fallback_and_opaque_root_backing_keys() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        const HIGH_INO: u64 = (1u64 << 56) + 7;

        struct HighInoInode {
            inner: Arc<dyn Inode>,
            fs_id: u64,
            override_ino: Option<u64>,
            target_child_name: &'static str,
        }

        impl Inode for HighInoInode {
            fn ino(&self) -> u64 {
                self.override_ino.unwrap_or_else(|| self.inner.ino())
            }
            fn fs_id(&self) -> u64 {
                self.fs_id
            }
            fn is_file(&self) -> bool {
                self.inner.is_file()
            }
            fn is_dir(&self) -> bool {
                self.inner.is_dir()
            }
            fn stat(&self) -> Result<Stat, FsError> {
                let mut st = self.inner.stat()?;
                st.dev = self.fs_id;
                if let Some(ino) = self.override_ino {
                    st.ino = ino;
                }
                Ok(st)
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
                self.inner.read_at(offset, buf)
            }
            fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
                self.inner.write_at(offset, data)
            }
            fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
                let Some((next, mut ent)) = self.inner.readdir(offset)? else {
                    return Ok(None);
                };
                if ent.name == self.target_child_name {
                    ent.ino = HIGH_INO;
                }
                Ok(Some((next, ent)))
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }

        struct HighInoFs {
            inner: Arc<RamFs>,
            fs_id: u64,
            target_child_name: &'static str,
        }

        impl FileSystem for HighInoFs {
            fn fs_id(&self) -> u64 {
                self.fs_id
            }
            fn fs_type(&self) -> &'static str {
                "high_ino_ramfs"
            }
            fn root_inode(&self) -> Arc<dyn Inode> {
                Arc::try_new(HighInoInode {
                    inner: self.inner.root_inode(),
                    fs_id: self.fs_id,
                    override_ino: None,
                    target_child_name: self.target_child_name,
                })
                .expect("high ino root")
            }
            fn lookup(
                &self,
                parent: &Arc<dyn Inode>,
                name: &str,
            ) -> Result<Arc<dyn Inode>, FsError> {
                let inner_parent = parent
                    .as_any()
                    .downcast_ref::<HighInoInode>()
                    .map(|p| Arc::clone(&p.inner))
                    .ok_or(FsError::Invalid)?;
                let child = self.inner.lookup(&inner_parent, name)?;
                let override_ino = (name == self.target_child_name).then_some(HIGH_INO);
                Ok(Arc::try_new(HighInoInode {
                    inner: child,
                    fs_id: self.fs_id,
                    override_ino,
                    target_child_name: self.target_child_name,
                })
                .map_err(|_| FsError::NoMem)?)
            }
        }

        // Part 1: backing ino = (1 << 56) + 7 overflows 56-bit XINO encoding and
        // must fall back deterministically into `ino_map` without `XINO_FLAG`.
        let raw_lower = RamFs::try_new().expect("raw lower");
        make_ramfs_file(&raw_lower, &raw_lower.root_inode(), "big.txt", b"high-ino");
        let lower_fs_id = raw_lower.fs_id();
        let high_lower: Arc<dyn FileSystem> = Arc::try_new(HighInoFs {
            inner: Arc::clone(&raw_lower),
            fs_id: lower_fs_id,
            target_child_name: "big.txt",
        })
        .expect("high lower fs");

        let upper_fs = RamFs::try_new().expect("upper ramfs");
        let upper_dir = make_ramfs_dir(&upper_fs, &upper_fs.root_inode(), "upper");
        let work_dir = make_ramfs_dir(&upper_fs, &upper_fs.root_inode(), "work");

        let ovl = OverlayFs::try_new(
            layers(&[OverlayLayer::standalone(
                Arc::clone(&high_lower),
                high_lower.root_inode(),
            )]),
            Some(OverlayLayer::standalone(
                Arc::clone(&upper_fs) as Arc<dyn FileSystem>,
                upper_dir,
            )),
            Some(OverlayLayer::standalone(
                Arc::clone(&upper_fs) as Arc<dyn FileSystem>,
                work_dir,
            )),
        )
        .expect("overlay high ino");

        assert_eq!(
            ovl.derive_xino(lower_fs_id, HIGH_INO),
            None,
            "backing ino >= 2^56 must not produce a XINO encoding"
        );

        let ovl_root = ovl.root_inode();
        let looked = ovl.lookup(&ovl_root, "big.txt").expect("lookup big.txt");
        let fallback_ino = looked.ino();
        assert_eq!(
            fallback_ino & XINO_FLAG,
            0,
            "fallback ino must not set XINO_FLAG"
        );
        assert_eq!(
            ovl.ino_map.read().get(&(lower_fs_id, HIGH_INO)).copied(),
            Some(fallback_ino),
            "fallback ino must be persisted in ino_map"
        );
        assert_eq!(ovl.ino_map.read().len(), 1);

        // Readdir and repeat lookup must deterministically observe the exact same fallback ino.
        let mut off = 0usize;
        let mut found_readdir_ino = None;
        while let Some((next, ent)) = ovl_root.readdir(off).expect("readdir") {
            off = next;
            if ent.name == "big.txt" {
                found_readdir_ino = Some(ent.ino);
            }
        }
        assert_eq!(found_readdir_ino, Some(fallback_ino));
        let looked_again = ovl.lookup(&ovl_root, "big.txt").expect("re-lookup big.txt");
        assert_eq!(looked_again.ino(), fallback_ino);
        assert_eq!(ovl.ino_map.read().len(), 1);

        // Part 2: opaque upper root shadows the lower root, so the lower root's
        // `(fs_id, ino)` MUST be absent from `root_backing_keys`.
        let lower2 = RamFs::try_new().expect("lower2");
        make_ramfs_file(&lower2, &lower2.root_inode(), "shadowed.txt", b"hidden");
        let upper2 = RamFs::try_new().expect("upper2");
        let opaque_upper_dir = make_ramfs_dir(&upper2, &upper2.root_inode(), "upper");
        let work2_dir = make_ramfs_dir(&upper2, &upper2.root_inode(), "work");
        mark_dir_opaque_cfg(
            &OverlayConfig::default(),
            &(Arc::clone(&upper2) as Arc<dyn FileSystem>),
            &opaque_upper_dir,
        )
        .expect("mark upper root opaque");

        let ovl_opaque = OverlayFs::try_new(
            layers(&[OverlayLayer::standalone(
                Arc::clone(&lower2) as Arc<dyn FileSystem>,
                lower2.root_inode(),
            )]),
            Some(OverlayLayer::standalone(
                Arc::clone(&upper2) as Arc<dyn FileSystem>,
                Arc::clone(&opaque_upper_dir),
            )),
            Some(OverlayLayer::standalone(
                Arc::clone(&upper2) as Arc<dyn FileSystem>,
                work2_dir,
            )),
        )
        .expect("opaque root overlay");

        let upper_root_key = (upper2.fs_id(), opaque_upper_dir.ino());
        let shadowed_lower_root_key = (lower2.fs_id(), lower2.root_inode().ino());
        assert!(
            ovl_opaque
                .root_backing_keys
                .as_slice()
                .contains(&upper_root_key),
            "opaque upper root key must be present in root_backing_keys"
        );
        assert!(
            !ovl_opaque
                .root_backing_keys
                .as_slice()
                .contains(&shadowed_lower_root_key),
            "shadowed lower root key must be absent from root_backing_keys when upper root is opaque"
        );
        assert!(
            !ovl_opaque.is_root_backing(shadowed_lower_root_key.0, shadowed_lower_root_key.1),
            "is_root_backing must return false for shadowed lower root"
        );
        assert_eq!(
            ovl_opaque
                .lookup(&ovl_opaque.root_inode(), "shadowed.txt")
                .err(),
            Some(FsError::NotFound),
            "opaque upper root must hide lower root entries"
        );
    }
}
