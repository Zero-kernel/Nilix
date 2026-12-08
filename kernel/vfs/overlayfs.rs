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
use core::sync::atomic::{AtomicU64, Ordering};
use kernel_core::FileDescriptor;
use mm::{
    arc_charge_bytes, try_reserve_heap, AdmittedMap, AdmittedString, AdmittedVec, HeapCharge,
    HeapClass,
};
use spin::RwLock;

use crate::topology::MutationContext;
use crate::traits::{DirectoryParent, FileSystem, Inode, PreparedFileHandle};
use crate::types::{DirEntry, FileMode, FileType, FsError, FsStat, OpenFlags, SetAttr, Stat};

/// Linux `OVERLAYFS_SUPER_MAGIC`.
pub const OVERLAYFS_SUPER_MAGIC: i64 = 0x794c_7630;

/// Maximum number of colon-separated `lowerdir` entries allowed per mount.
pub const MAX_LOWER_LAYERS: usize = 128;

/// Maximum stacked OverlayFS nesting depth (`FILESYSTEM_MAX_STACK_DEPTH = 2`).
pub const MAX_OVERLAY_STACK_DEPTH: u8 = 2;

/// Maximum length of a single directory entry name.
const MAX_NAME_LEN: usize = 255;

/// Upper bound on directory ancestry walks to guard against corrupt cycles.
const MAX_ANCESTRY_WALK: usize = 4096;

/// Extended attribute marking an upper directory as opaque (blocking lowers).
const OPAQUE_XATTR_NAME: &str = "trusted.overlay.opaque";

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

/// OverlayFS mount instance implementing `FileSystem`.
pub struct OverlayFs {
    fs_id: u64,
    stack_depth: u8,
    upper: Option<OverlayLayer>,
    work: Option<OverlayLayer>,
    lowers: AdmittedVec<OverlayLayer>,
    next_ino: AtomicU64,
    next_work_seq: AtomicU64,
    /// Persistent mapping from `(backing_fs_id, backing_ino)` to canonical overlay `ino`.
    /// Preserves stable `st_ino` across transient `OverlayInode` eviction, copy-up,
    /// hardlinks, and `readdir`/`stat` agreement.
    ino_map: RwLock<AdmittedMap<(u64, u64), u64>>,
    root: Arc<OverlayInode>,
    self_weak: spin::Once<Weak<OverlayFs>>,
    /// Active writer guards on `upper` (and `work` when on a distinct bind mount)
    /// so backing mounts cannot be remounted `MS_RDONLY` while mounted writable.
    _upper_writer_guard: Option<crate::path::MountWriterGuard>,
    _work_writer_guard: Option<crate::path::MountWriterGuard>,
    _heap_charge: Option<HeapCharge>,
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

/// A `(filesystem, inode)` pair referencing a single lower-layer backing inode.
type LowerBacking = (Arc<dyn FileSystem>, Arc<dyn Inode>);

/// Mutable state of a single overlay inode.
struct OverlayInodeState {
    /// Strong parent link and entry name inside the overlay (`None` for root or detached).
    /// Keeping `parent` strong while `children` holds `Weak` guarantees every live
    /// child pins its full ancestor chain up to root (preserving copy-up and `getcwd`)
    /// without creating reference cycles.
    parent: Option<(Arc<OverlayInode>, EntryName)>,
    /// Upper-layer backing inode if present or copied up.
    upper: Option<Arc<dyn Inode>>,
    /// Lower-layer backing inodes visible at this path (topmost-first).
    /// Directories may span multiple lower layers; non-directories hold at most one.
    lowers: AdmittedVec<LowerBacking>,
    /// True when the upper directory carries `trusted.overlay.opaque = "y"`.
    opaque: bool,
    /// True once a directory inode has been unlinked or overwritten via `rename`.
    /// Prevents open `dirfd`s from resurrecting lower entries while keeping
    /// `lowers[0]` intact so `fstat(dirfd)` remains valid.
    removed: bool,
    /// Weak cache of live child overlay inodes for copy-up and parent-link coherence.
    children: AdmittedMap<EntryName, Weak<OverlayInode>>,
    /// Exact lower backing inode and count of active read-only `MAP_SHARED`
    /// attachments made before copy-up, ensuring `munmap` detaches from the
    /// same backing inode even if a concurrent writable open copied the file up.
    ro_mmap_lower: Option<Arc<dyn Inode>>,
    ro_mmap_lower_count: usize,
}

/// An inode inside an OverlayFS mount.
pub struct OverlayInode {
    fs: spin::Once<Weak<OverlayFs>>,
    self_weak: spin::Once<Weak<OverlayInode>>,
    fs_id: u64,
    ino: u64,
    file_type: FileType,
    inner: RwLock<OverlayInodeState>,
    _heap_charge: Option<HeapCharge>,
}

impl Drop for OverlayInode {
    fn drop(&mut self) {
        let mut next_parent = self.inner.get_mut().parent.take();
        let mut dying_weak = self.self_weak.get().cloned();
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
    for (fs, ino) in src {
        dst.try_push((Arc::clone(fs), Arc::clone(ino)))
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

/// Returns `true` when `inode` carries the `trusted.overlay.opaque = "y"` xattr.
fn is_opaque_dir(fs: &Arc<dyn FileSystem>, inode: &Arc<dyn Inode>) -> bool {
    let mut buf = [0u8; 4];
    match crate::xattr::store_getxattr(fs.fs_id(), inode.ino(), OPAQUE_XATTR_NAME, Some(&mut buf)) {
        Ok(1) => buf[0] == b'y',
        _ => false,
    }
}

/// Mark an upper directory inode as opaque via `trusted.overlay.opaque = "y"`.
fn mark_dir_opaque(fs: &Arc<dyn FileSystem>, inode: &Arc<dyn Inode>) -> Result<(), FsError> {
    crate::xattr::store_setxattr(fs.fs_id(), inode.ino(), OPAQUE_XATTR_NAME, b"y", 0)
        .map_err(|_| FsError::NoSpace)
}

/// Remove the opaque xattr from an upper directory inode (best-effort cleanup).
fn clear_dir_opaque(fs: &Arc<dyn FileSystem>, inode: &Arc<dyn Inode>) {
    let _ = crate::xattr::store_removexattr(fs.fs_id(), inode.ino(), OPAQUE_XATTR_NAME);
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

impl OverlayFs {
    /// Construct a new OverlayFS mount from validated backing layers without mount writer guards.
    pub fn try_new(
        lowers: AdmittedVec<OverlayLayer>,
        upper: Option<OverlayLayer>,
        work: Option<OverlayLayer>,
    ) -> Result<Arc<Self>, FsError> {
        Self::try_new_with_guards(lowers, upper, work, None, None)
    }

    /// Construct a new OverlayFS mount from validated backing layers and optional
    /// mount writer guards pinning the backing upper/work mounts writable.
    ///
    /// - `lowers` must be non-empty (`1..=MAX_LOWER_LAYERS`), ordered topmost-first.
    /// - `upper` and `work` must either both be `Some(...)` (writable mount) or both
    ///   be `None` (read-only lower-only mount).
    /// - When `upper` and `work` are `Some`, they must live on the same upper-capable
    ///   filesystem, must not overlap with each other, and must not overlap with any lower.
    /// - Overlay nesting depth must not exceed `MAX_OVERLAY_STACK_DEPTH`.
    pub(crate) fn try_new_with_guards(
        lowers: AdmittedVec<OverlayLayer>,
        upper: Option<OverlayLayer>,
        work: Option<OverlayLayer>,
        upper_writer_guard: Option<crate::path::MountWriterGuard>,
        work_writer_guard: Option<crate::path::MountWriterGuard>,
    ) -> Result<Arc<Self>, FsError> {
        if lowers.is_empty() || lowers.len() > MAX_LOWER_LAYERS {
            return Err(FsError::Invalid);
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
            .is_some_and(|u| is_opaque_dir(&u.fs, &u.root));
        let mut root_lowers = AdmittedVec::new(HeapClass::Vfs);
        if !root_opaque {
            root_lowers
                .try_reserve_exact(lowers.len())
                .map_err(|_| FsError::NoMem)?;
            for lower in lowers.as_slice() {
                root_lowers
                    .try_push((Arc::clone(&lower.fs), Arc::clone(&lower.root)))
                    .map_err(|_| FsError::NoMem)?;
                if is_opaque_dir(&lower.fs, &lower.root) {
                    break;
                }
            }
        }

        let mut ino_map = AdmittedMap::new(HeapClass::Vfs);
        if let Some(ref up) = upper {
            ino_map
                .try_insert((up.fs.fs_id(), up.root.ino()), 1)
                .map_err(|_| FsError::NoMem)?;
        }
        for (lower_fs, lower_root) in root_lowers.as_slice() {
            ino_map
                .try_insert((lower_fs.fs_id(), lower_root.ino()), 1)
                .map_err(|_| FsError::NoMem)?;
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
            inner: RwLock::new(OverlayInodeState {
                parent: None,
                upper: root_upper,
                lowers: root_lowers,
                opaque: root_opaque,
                removed: false,
                children: AdmittedMap::new(HeapClass::Vfs),
                ro_mmap_lower: None,
                ro_mmap_lower_count: 0,
            }),
            _heap_charge: Some(root_charge),
        })
        .map_err(|_| FsError::NoMem)?;
        root.self_weak.call_once(|| Arc::downgrade(&root));

        let fs = Arc::try_new(Self {
            fs_id,
            stack_depth,
            upper,
            work,
            lowers,
            next_ino: AtomicU64::new(2),
            next_work_seq: AtomicU64::new(1),
            ino_map: RwLock::new(ino_map),
            root,
            self_weak: spin::Once::new(),
            _upper_writer_guard: upper_writer_guard,
            _work_writer_guard: work_writer_guard,
            _heap_charge: Some(fs_charge),
        })
        .map_err(|_| FsError::NoMem)?;
        let weak_fs = Arc::downgrade(&fs);
        fs.self_weak.call_once(|| weak_fs.clone());
        fs.root.fs.call_once(|| weak_fs);
        Ok(fs)
    }

    #[inline]
    pub fn is_readonly(&self) -> bool {
        self.upper.is_none()
    }

    fn alloc_ino(&self) -> Result<u64, FsError> {
        self.next_ino
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                cur.checked_add(1)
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

    /// Look up or allocate the persistent overlay inode number for `(backing_fs_id, backing_ino)`.
    fn resolve_or_alloc_ino(&self, backing_fs_id: u64, backing_ino: u64) -> Result<u64, FsError> {
        let key = (backing_fs_id, backing_ino);
        if let Some(&ino) = self.ino_map.read().get(&key) {
            return Ok(ino);
        }
        let mut map = self.ino_map.write();
        if let Some(&ino) = map.get(&key) {
            return Ok(ino);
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
    }

    fn downcast_inode<'a>(&self, inode: &'a Arc<dyn Inode>) -> Result<&'a OverlayInode, FsError> {
        if inode.fs_id() != self.fs_id {
            return Err(FsError::CrossDev);
        }
        inode
            .as_any()
            .downcast_ref::<OverlayInode>()
            .ok_or(FsError::Invalid)
    }

    fn alloc_inode(
        &self,
        ino: u64,
        parent: Option<(Arc<OverlayInode>, EntryName)>,
        file_type: FileType,
        upper: Option<Arc<dyn Inode>>,
        lowers: AdmittedVec<LowerBacking>,
        opaque: bool,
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
            inner: RwLock::new(OverlayInodeState {
                parent,
                upper,
                lowers,
                opaque,
                removed: false,
                children: AdmittedMap::new(HeapClass::Vfs),
                ro_mmap_lower: None,
                ro_mmap_lower_count: 0,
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

    /// Look up `name` in `parent_node`, returning a live cached or freshly constructed
    /// `Arc<OverlayInode>` with a stable canonical inode number.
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

        let mut upper_child: Option<Arc<dyn Inode>> = None;
        let mut upper_opaque = false;
        let mut resolved_type: Option<FileType> = None;

        if let (Some(upper_layer), Some(upper_dir)) = (&self.upper, &parent_upper) {
            match upper_layer.fs.lookup(upper_dir, name) {
                Ok(child) => {
                    if is_whiteout_inode(&child) {
                        return Err(FsError::NotFound);
                    }
                    let st = child.stat()?;
                    resolved_type = Some(st.mode.file_type);
                    if st.mode.is_dir() {
                        upper_opaque = is_opaque_dir(&upper_layer.fs, &child);
                    }
                    upper_child = Some(child);
                }
                Err(FsError::NotFound) => {}
                Err(e) => return Err(e),
            }
        }

        let mut lower_children: AdmittedVec<LowerBacking> = AdmittedVec::new(HeapClass::Vfs);
        let search_lowers = !parent_opaque
            && !upper_opaque
            && match resolved_type {
                None => true,
                Some(FileType::Directory) => true,
                Some(_) => false,
            };

        if search_lowers {
            for (lower_fs, lower_dir) in parent_lowers.as_slice() {
                match lower_fs.lookup(lower_dir, name) {
                    Ok(child) => {
                        if is_whiteout_inode(&child) {
                            break;
                        }
                        let st = child.stat()?;
                        match resolved_type {
                            None => {
                                resolved_type = Some(st.mode.file_type);
                                let child_is_dir = st.mode.is_dir();
                                let child_opaque = child_is_dir && is_opaque_dir(lower_fs, &child);
                                lower_children
                                    .try_push((Arc::clone(lower_fs), child))
                                    .map_err(|_| FsError::NoMem)?;
                                if !child_is_dir || child_opaque {
                                    break;
                                }
                            }
                            Some(FileType::Directory) => {
                                if !st.mode.is_dir() {
                                    // Higher directory shadows lower non-directory.
                                    break;
                                }
                                let child_opaque = is_opaque_dir(lower_fs, &child);
                                lower_children
                                    .try_push((Arc::clone(lower_fs), child))
                                    .map_err(|_| FsError::NoMem)?;
                                if child_opaque {
                                    break;
                                }
                            }
                            Some(_) => break,
                        }
                    }
                    Err(FsError::NotFound) => continue,
                    Err(e) => return Err(e),
                }
            }
        }

        let file_type = resolved_type.ok_or(FsError::NotFound)?;

        // Determine canonical persistent overlay inode number from the primary backing inode.
        let (primary_fs_id, primary_ino) =
            if let (Some(ref up_layer), Some(ref up_child)) = (&self.upper, &upper_child) {
                (up_layer.fs.fs_id(), up_child.ino())
            } else if let Some((ref low_fs, ref low_child)) = lower_children.as_slice().first() {
                (low_fs.fs_id(), low_child.ino())
            } else {
                return Err(FsError::NotFound);
            };
        let ino = self.resolve_or_alloc_ino(primary_fs_id, primary_ino)?;

        let owned_name = try_vfs_string(name)?;
        let cache_key = try_vfs_string(name)?;

        let child_node = self.alloc_inode(
            ino,
            Some((Arc::clone(parent_arc), owned_name)),
            file_type,
            upper_child,
            lower_children,
            upper_opaque,
        )?;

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
        let mut missing: AdmittedVec<(Arc<OverlayInode>, EntryName)> =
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
                .try_push((cur, entry_name))
                .map_err(|_| FsError::NoMem)?;
            cur = parent_arc;
        }
        let mut parent_upper = base_upper.ok_or(FsError::SymlinkLoop)?;

        // Create missing upper directories top-down.
        for (node_arc, entry_name) in missing.into_iter().rev() {
            let name = entry_name.as_str();
            if let Some(existing) = node_arc.inner.read().upper.clone() {
                parent_upper = existing;
                continue;
            }

            // Snapshot lower inode without holding `node_arc.inner` across `stat()`.
            let lower_inode = {
                let guard = node_arc.inner.read();
                guard
                    .lowers
                    .as_slice()
                    .first()
                    .map(|(_, ino)| Arc::clone(ino))
                    .ok_or(FsError::NotFound)?
            };
            let lower_stat = lower_inode.stat()?;

            let (created_upper, newly_created, replaced_whiteout) =
                match upper_layer.fs.lookup(&parent_upper, name) {
                    Ok(existing) => {
                        if is_whiteout_inode(&existing) {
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
                                    if let Err(e) = dir.setattr(
                                        &SetAttr {
                                            mode: Some(lower_stat.mode.perm),
                                            uid: Some(lower_stat.uid),
                                            gid: Some(lower_stat.gid),
                                            atime: Some(lower_stat.atime),
                                            mtime: Some(lower_stat.mtime),
                                            clear_setid: false,
                                        },
                                        context,
                                    ) {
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
                        let dir = upper_layer.fs.create(
                            &parent_upper,
                            name,
                            FileMode::directory(lower_stat.mode.perm),
                            context,
                        )?;
                        if let Err(e) = dir.setattr(
                            &SetAttr {
                                mode: Some(lower_stat.mode.perm),
                                uid: Some(lower_stat.uid),
                                gid: Some(lower_stat.gid),
                                atime: Some(lower_stat.atime),
                                mtime: Some(lower_stat.mtime),
                                clear_setid: false,
                            },
                            context,
                        ) {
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

    /// Perform copy-up of `node` from its topmost lower layer into `upperdir`,
    /// returning the upper backing inode.
    ///
    /// For regular files, symlinks, FIFOs, and sockets, stages the copied object
    /// in `workdir` before atomically renaming it into `upperdir` so a partially
    /// copied entry is never visible.
    fn copy_up_with_context(
        &self,
        node: &OverlayInode,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        if let Some(existing) = node.inner.read().upper.clone() {
            return Ok(existing);
        }
        if node.file_type == FileType::Directory {
            return self.ensure_upper_dir(node, context);
        }

        let upper_layer = self.upper_layer()?;
        let work_layer = self.work_layer()?;

        let (parent_arc, name, lower_inode) = {
            let guard = node.inner.read();
            if let Some(existing) = guard.upper.clone() {
                return Ok(existing);
            }
            let (parent_strong, ref entry_name) = guard.parent.as_ref().ok_or(FsError::NotFound)?;
            let owned = try_vfs_string(entry_name.as_str())?;
            let lower = guard
                .lowers
                .as_slice()
                .first()
                .map(|(_, ino)| Arc::clone(ino))
                .ok_or(FsError::NotFound)?;
            (Arc::clone(parent_strong), owned, lower)
        };

        let lower_stat = lower_inode.stat()?;
        if matches!(
            lower_stat.mode.file_type,
            FileType::CharDevice | FileType::BlockDevice
        ) {
            return Err(FsError::NotSupported);
        }

        let parent_upper = self.ensure_upper_dir(&parent_arc, context)?;
        let entry_name = name.as_str();

        let upper_inode: Arc<dyn Inode> = match lower_stat.mode.file_type {
            FileType::Regular => {
                // Stage in `workdir` under a unique temporary name.
                let seq = self.alloc_work_seq()?;
                let tmp_name = try_work_tmp_name(".copyup-", seq)?;

                let staged = work_layer.fs.create(
                    &work_layer.root,
                    tmp_name.as_str(),
                    FileMode::regular(lower_stat.mode.perm),
                    context,
                )?;

                // Heap-allocate a 4 KiB staging buffer fallibly to stay stack-safe.
                let mut buf = match AdmittedVec::<u8>::try_zeroed(HeapClass::Vfs, 4096) {
                    Ok(v) => v,
                    Err(_) => {
                        let _ = work_layer.fs.unlink(
                            &work_layer.root,
                            tmp_name.as_str(),
                            staged.ino(),
                            Some(false),
                            context,
                        );
                        return Err(FsError::NoMem);
                    }
                };
                let buf_slice = buf.as_mut_slice();
                let mut offset = 0u64;
                let copy_res = loop {
                    match lower_inode.read_at(offset, buf_slice) {
                        Ok(0) => break Ok(()),
                        Ok(n) => {
                            let mut written = 0usize;
                            while written < n {
                                match staged
                                    .write_at(offset + written as u64, &buf_slice[written..n])
                                {
                                    Ok(0) => break,
                                    Ok(w) => written += w,
                                    Err(e) => {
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
                            }
                            if written < n {
                                let _ = work_layer.fs.unlink(
                                    &work_layer.root,
                                    tmp_name.as_str(),
                                    staged.ino(),
                                    Some(false),
                                    context,
                                );
                                return Err(FsError::Io);
                            }
                            offset = offset.saturating_add(n as u64);
                        }
                        Err(e) => break Err(e),
                    }
                };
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

                // Preserve mode, owner, and timestamps on the staged copy before publishing.
                if let Err(e) = staged.setattr(
                    &SetAttr {
                        mode: Some(lower_stat.mode.perm),
                        uid: Some(lower_stat.uid),
                        gid: Some(lower_stat.gid),
                        atime: Some(lower_stat.atime),
                        mtime: Some(lower_stat.mtime),
                        clear_setid: false,
                    },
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
                if let Err(e) = staged.setattr(
                    &SetAttr {
                        mode: None,
                        uid: Some(lower_stat.uid),
                        gid: Some(lower_stat.gid),
                        atime: Some(lower_stat.atime),
                        mtime: Some(lower_stat.mtime),
                        clear_setid: false,
                    },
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
                if let Err(e) = staged.setattr(
                    &SetAttr {
                        mode: Some(lower_stat.mode.perm),
                        uid: Some(lower_stat.uid),
                        gid: Some(lower_stat.gid),
                        atime: Some(lower_stat.atime),
                        mtime: Some(lower_stat.mtime),
                        clear_setid: false,
                    },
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
        Ok(upper_inode)
    }

    /// Copy-up helper for paths that do not already hold `topology::write()`
    /// (`open(O_WRONLY|O_RDWR)`, `write_at`, `append_write`, `truncate`, `fallocate`).
    fn copy_up_standalone(&self, node: &OverlayInode) -> Result<Arc<dyn Inode>, FsError> {
        if let Some(existing) = node.inner.read().upper.clone() {
            return Ok(existing);
        }
        let _ = self.upper_layer()?;
        let (uid, gid) = node.stat().map(|st| (st.uid, st.gid)).unwrap_or((0, 0));
        let topology = crate::topology::write();
        let mutation = topology.setup(uid, gid);
        self.copy_up_with_context(node, &mutation)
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
                    let overlay_ino = self.resolve_or_alloc_ino(layer_fs.fs_id(), entry.ino)?;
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
            for (lower_fs, lower_dir) in lowers.as_slice() {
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
        for (lower_fs, lower_dir) in lowers.as_slice() {
            match lower_fs.lookup(lower_dir, name) {
                Ok(child) => return Ok(!is_whiteout_inode(&child)),
                Err(FsError::NotFound) => continue,
                Err(_) => continue,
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

    fn supports_in_memory_xattr(&self) -> bool {
        // OverlayFS does not expose the volatile per-fs_id in-memory xattr store
        // directly; internal `trusted.overlay.opaque` lives on the upper backing fs_id.
        false
    }

    fn is_inherently_readonly(&self) -> bool {
        self.upper.is_none()
    }

    fn is_loop_backed(&self) -> bool {
        self.upper.as_ref().is_some_and(|u| u.fs.is_loop_backed())
            || self.lowers.as_slice().iter().any(|l| l.fs.is_loop_backed())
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
                if let Err(e) = mark_dir_opaque(&upper_layer.fs, &dir_or_file) {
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
                    clear_dir_opaque(&upper_layer.fs, &created_upper);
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
            AdmittedVec::new(HeapClass::Vfs),
            make_opaque,
        ) {
            Ok(c) => c,
            Err(e) => {
                self.forget_ino(upper_layer.fs.fs_id(), created_upper.ino());
                if make_opaque {
                    clear_dir_opaque(&upper_layer.fs, &created_upper);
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
                clear_dir_opaque(&upper_layer.fs, &created_upper);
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
                    self.forget_ino(upper_layer.fs.fs_id(), upper_target.ino());
                }
            }
            (Some(upper_target), true, true) => {
                // Pre-stage whiteout before removing the upper directory so installing
                // the whiteout after `rmdir` needs no new inode allocation.
                let (wh_tmp, wh_inode) = self.stage_whiteout(context)?;
                let was_opaque = is_opaque_dir(&upper_layer.fs, upper_target);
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
                clear_dir_opaque(&upper_layer.fs, upper_target);
                if let Err(e) = upper_layer.fs.unlink(
                    &parent_upper,
                    name,
                    upper_target.ino(),
                    Some(true),
                    context,
                ) {
                    if was_opaque {
                        let _ = mark_dir_opaque(&upper_layer.fs, upper_target);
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
                let was_opaque = is_dir && is_opaque_dir(&upper_layer.fs, upper_target);
                let purged = if is_dir {
                    let p = self.purge_upper_whiteouts(upper_target, context)?;
                    clear_dir_opaque(&upper_layer.fs, upper_target);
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
                        let _ = mark_dir_opaque(&upper_layer.fs, upper_target);
                    }
                    for wh in purged {
                        let _ = self.create_whiteout(upper_target, wh.as_str(), context);
                    }
                    return Err(e);
                }
                if is_dir || upper_target.stat().map(|s| s.nlink == 0).unwrap_or(false) {
                    self.forget_ino(upper_layer.fs.fs_id(), upper_target.ino());
                }
            }
            (None, true, _) => {
                self.create_whiteout(&parent_upper, name, context)?;
            }
            (None, false, _) => {}
        }

        parent_node.inner.write().children.remove(name);
        {
            let mut tguard = target.inner.write();
            tguard.parent = None;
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

        // Standard Linux OverlayFS (without redirect_dir=on) returns EXDEV when
        // renaming a merged or lower-layer directory.
        if src_is_dir && !src.inner.read().lowers.is_empty() {
            return Err(FsError::CrossDev);
        }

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

        // Copy up source file/symlink if it only exists in a lower layer.
        let src_upper = self.copy_up_with_context(&src, context)?;
        let old_upper_parent = self.ensure_upper_dir(old_pnode, context)?;
        let new_upper_parent = self.ensure_upper_dir(new_pnode, context)?;

        // Validate directory-into-self ancestry loop BEFORE mutating destination state.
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

        // If destination is an upper directory containing hidden whiteouts, purge them
        // while keeping the purged list + opaque state for rollback if rename fails.
        let mut purged_dest_wh: AdmittedVec<EntryName> = AdmittedVec::new(HeapClass::Vfs);
        let mut dest_was_opaque = false;
        if let Some(ref dest_upper) = overwritten_upper {
            if existing_dest
                .as_ref()
                .is_some_and(|d| d.file_type == FileType::Directory)
            {
                dest_was_opaque = is_opaque_dir(&upper_layer.fs, dest_upper);
                match self.purge_upper_whiteouts(dest_upper, context) {
                    Ok(p) => purged_dest_wh = p,
                    Err(e) => {
                        cleanup_staged_wh(staged_old_wh);
                        return Err(e);
                    }
                }
                clear_dir_opaque(&upper_layer.fs, dest_upper);
            }
        }

        let restore_dest_dir = |purged: AdmittedVec<EntryName>| {
            if let Some(ref dest_upper) = overwritten_upper {
                if dest_was_opaque {
                    let _ = mark_dir_opaque(&upper_layer.fs, dest_upper);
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

        // If moving a pure-upper directory onto a lower-backed name or whiteout, mark opaque.
        let prev_opaque = src.inner.read().opaque;
        let newly_marked_opaque =
            src_is_dir && (dest_had_lower || removed_dest_whiteout) && !prev_opaque;
        if newly_marked_opaque {
            if let Err(e) = mark_dir_opaque(&upper_layer.fs, &src_upper) {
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
            if newly_marked_opaque {
                clear_dir_opaque(&upper_layer.fs, &src_upper);
            }
            if removed_dest_whiteout {
                let _ = self.create_whiteout(&new_upper_parent, new_name, context);
            }
            restore_dest_dir(purged_dest_wh);
            cleanup_staged_wh(staged_old_wh);
            return Err(e);
        }

        // Rename committed! Immediately reclaim overwritten upper `ino_map` entry
        // and update in-memory parent/children caches so caches never desync.
        if let Some(ref dest_upper) = overwritten_upper {
            if src_is_dir || dest_upper.stat().map(|s| s.nlink == 0).unwrap_or(false) {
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
        if let Some(dest) = existing_dest {
            let dest_is_dir = dest.file_type == FileType::Directory;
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
            AdmittedVec::new(HeapClass::Vfs),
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

        let target_upper = self.copy_up_with_context(target_node, context)?;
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
            upper.fs.shutdown_sync()
        } else {
            Ok(())
        }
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

    /// Return the active backing inode (upper if present, else topmost lower).
    fn active_backing(&self) -> Result<Arc<dyn Inode>, FsError> {
        let guard = self.inner.read();
        if let Some(ref upper) = guard.upper {
            return Ok(Arc::clone(upper));
        }
        guard
            .lowers
            .as_slice()
            .first()
            .map(|(_, ino)| Arc::clone(ino))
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
}

impl Inode for OverlayInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let (backing, is_merged_dir, is_removed) = {
            let guard = self.inner.read();
            let backing = if let Some(ref upper) = guard.upper {
                Arc::clone(upper)
            } else {
                guard
                    .lowers
                    .as_slice()
                    .first()
                    .map(|(_, ino)| Arc::clone(ino))
                    .ok_or(FsError::NotFound)?
            };
            let merged = self.file_type == FileType::Directory
                && !guard.removed
                && !guard.opaque
                && !guard.lowers.is_empty()
                && (guard.upper.is_some() || guard.lowers.len() > 1);
            (backing, merged, guard.removed)
        };
        let mut st = backing.stat()?;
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
            let inode: Arc<dyn Inode> = self;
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
                let end = self.open_fifo_end(flags)?;
                let inode: Arc<dyn Inode> = self;
                return Ok(prepared.finalize_fifo(inode, flags, end));
            }
            FileType::Regular => {
                // Only writable opens of regular files trigger copy-up.
                if flags.is_writable() {
                    let fs = self.upgrade_fs()?;
                    fs.copy_up_standalone(&self)?;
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

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if self.file_type != FileType::Directory {
            return Err(FsError::NotDir);
        }
        if offset == 0 {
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
            let parent_ino = self
                .inner
                .read()
                .parent
                .as_ref()
                .map(|(p, _)| p.ino)
                .unwrap_or(self.ino);
            return Ok(Some((
                2,
                DirEntry {
                    name: crate::types::try_dirent_name("..")?,
                    ino: parent_ino,
                    file_type: FileType::Directory,
                },
            )));
        }

        let fs = self.upgrade_fs()?;
        let entries = fs.collect_merged_entries(self)?;
        let idx = offset - 2;
        let Some((name, &(ino, file_type))) = entries.iter().nth(idx) else {
            return Ok(None);
        };
        Ok(Some((
            offset + 1,
            DirEntry {
                name: crate::types::try_dirent_name(name.as_str())?,
                ino,
                file_type,
            },
        )))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let backing = self.active_backing()?;
        backing.read_at(offset, buf)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_standalone(self)?;
        upper.write_at(offset, data)
    }

    fn write_buffered_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_standalone(self)?;
        upper.write_buffered_at(offset, data)
    }

    fn append_write(&self, data: &[u8]) -> Result<(usize, u64), FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_standalone(self)?;
        upper.append_write(data)
    }

    fn append_write_buffered(&self, data: &[u8]) -> Result<(usize, u64), FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_standalone(self)?;
        upper.append_write_buffered(data)
    }

    fn truncate(&self, len: u64) -> Result<(), FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_standalone(self)?;
        upper.truncate(len)
    }

    fn fallocate(&self, mode: i32, offset: u64, len: u64) -> Result<(), FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let fs = self.upgrade_fs()?;
        let upper = fs.copy_up_standalone(self)?;
        upper.fallocate(mode, offset, len)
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
        let upper = fs.copy_up_with_context(self, context)?;
        upper.setattr(attr, context)
    }

    fn mmap_get_page(&self, page_index: u64) -> Result<Arc<mm::PageCacheEntry>, FsError> {
        self.active_backing()?.mmap_get_page(page_index)
    }

    fn mmap_sync_page(
        &self,
        page_index: u64,
        page: &mm::PageCacheEntry,
        sync_to_disk: bool,
    ) -> Result<(), FsError> {
        self.active_backing()?
            .mmap_sync_page(page_index, page, sync_to_disk)
    }

    fn mmap_sync_file(&self) -> Result<(), FsError> {
        if let Some(upper) = self.inner.read().upper.clone() {
            upper.mmap_sync_file()
        } else {
            Ok(())
        }
    }

    fn try_mmap_shared_attach(&self, writable: bool) -> Result<(), FsError> {
        if writable {
            // Writable MAP_SHARED requires an already-copied-up upper inode
            // (guaranteed by `OverlayInode::open` for `O_RDWR`); never acquire
            // `topology::write()` here because callers may hold mm/PCB locks.
            let upper = self.inner.read().upper.clone().ok_or(FsError::ReadOnly)?;
            upper.try_mmap_shared_attach(true)
        } else {
            let mut guard = self.inner.write();
            if let Some(ref upper) = guard.upper {
                let upper = Arc::clone(upper);
                drop(guard);
                upper.try_mmap_shared_attach(false)
            } else {
                let lower = guard
                    .lowers
                    .as_slice()
                    .first()
                    .map(|(_, ino)| Arc::clone(ino))
                    .ok_or(FsError::NotFound)?;
                lower.try_mmap_shared_attach(false)?;
                guard.ro_mmap_lower = Some(lower);
                guard.ro_mmap_lower_count = guard.ro_mmap_lower_count.saturating_add(1);
                Ok(())
            }
        }
    }

    fn try_mmap_shared_upgrade_writable(&self) -> Result<(), FsError> {
        let upper = self.inner.read().upper.clone().ok_or(FsError::ReadOnly)?;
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
                } else {
                    guard
                        .upper
                        .clone()
                        .or_else(|| guard.lowers.as_slice().first().map(|(_, i)| Arc::clone(i)))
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

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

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
        assert_eq!(
            ovl.ino_map.read().len(),
            ino_map_before,
            "ino_map must reclaim overwritten upper entries on rename"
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
}
