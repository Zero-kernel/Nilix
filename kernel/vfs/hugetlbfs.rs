//! Linux `hugetlbfs` Virtual Filesystem (`mount -t hugetlbfs`)
//!
//! Provides a mountable huge-page-backed virtual filesystem supporting both
//! `2 MiB` (default) and `1 GiB` (`pagesize=1G`) huge-page granularity:
//! - Reserves and releases hugepage quotas against [`mm::hugetlb`] on file growth,
//!   truncation, and inode deletion.
//! - Reports hugepage-aligned `st_blksize` (`2 MiB` or `1 GiB`) in `stat(2)`.
//! - Uses strictly fallible `mm::AdmittedMap` / `mm::AdmittedVec` allocations under
//!   `HeapClass::Vfs` to satisfy the VFS fallibility contract.

use alloc::sync::Arc;
use core::any::Any;
use core::sync::atomic::{AtomicU64, Ordering};
use kernel_core::FileDescriptor;
use mm::hugetlb::{release_hugepages, reserve_hugepages, HugePage2MBacking, HugePageSize};
use mm::{AdmittedMap, AdmittedString, AdmittedVec, HeapClass};
use spin::{Mutex, RwLock};

use crate::topology::{Edge, MutationContext, Retirement};
use crate::traits::{DacMeta, FileSystem, Inode, PreparedFileHandle, SleepableInodeLock};
use crate::types::{
    DirEntry, FileMode, FileType, FsError, FsStat, OpenFlags, SetAttr, Stat, TimeSpec,
};

/// Linux `HUGETLBFS_MAGIC` for both statfs and statmount.
pub(crate) const HUGETLBFS_MAGIC: u32 = 0x9584_58f6;

#[derive(Debug)]
struct HugeNameKey(AdmittedString);

impl HugeNameKey {
    fn try_from_str(s: &str) -> Result<Self, FsError> {
        AdmittedString::try_from_str(HeapClass::Vfs, s)
            .map(Self)
            .map_err(|_| FsError::NoMem)
    }

    #[inline]
    fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

impl core::borrow::Borrow<str> for HugeNameKey {
    #[inline]
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl PartialEq for HugeNameKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for HugeNameKey {}

impl PartialOrd for HugeNameKey {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HugeNameKey {
    #[inline]
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.as_str().cmp(other.as_str())
    }
}

struct HugeTlbMeta {
    dac: DacMeta,
    atime: TimeSpec,
    mtime: TimeSpec,
    ctime: TimeSpec,
    nlink: u32,
}

impl HugeTlbMeta {
    fn new(perm: u16, uid: u32, gid: u32, nlink: u32) -> Self {
        let now = TimeSpec::now();
        Self {
            dac: DacMeta {
                perm: perm & 0o7777,
                uid,
                gid,
            },
            atime: now,
            mtime: now,
            ctime: now,
            nlink,
        }
    }

    fn setattr(&mut self, attr: &SetAttr, is_dir: bool) {
        self.dac.apply_setattr(attr, is_dir);
        if let Some(atime) = attr.atime {
            self.atime = atime;
        }
        if let Some(mtime) = attr.mtime {
            self.mtime = mtime;
        }
        self.ctime = TimeSpec::now();
    }

    fn modified(&mut self) {
        self.ctime = TimeSpec::now();
        self.mtime = self.ctime;
    }

    fn add_subdir(&mut self) {
        self.nlink = self.nlink.saturating_add(1);
        self.modified();
    }

    fn remove_subdir(&mut self) {
        self.nlink = self.nlink.saturating_sub(1).max(2);
        self.modified();
    }

    fn unlinked(&mut self) {
        self.nlink = 0;
        self.ctime = TimeSpec::now();
    }

    fn stat(
        &self,
        dev: u64,
        ino: u64,
        kind: FileType,
        page_size: HugePageSize,
        len: usize,
    ) -> Stat {
        let bytes = page_size.bytes();
        Stat {
            dev,
            ino,
            mode: FileMode::new(kind, self.dac.perm),
            nlink: self.nlink,
            uid: self.dac.uid,
            gid: self.dac.gid,
            rdev: 0,
            size: len as u64,
            blksize: bytes as u32,
            blocks: (len.div_ceil(bytes) * (bytes / 512)) as u64,
            atime: self.atime,
            mtime: self.mtime,
            ctime: self.ctime,
        }
    }
}

/// Maximum single `hugetlbfs` file size (16 GiB ceiling; physical 2 MiB
/// hugepage files are further bounded by the live `mm::hugetlb` pool, while
/// sparse 1 GiB fallback files are bounded by `HeapClass::Vfs` admission).
const MAX_HUGETLB_FILE_BYTES: usize = 16 * 1024 * 1024 * 1024;
const MAX_HUGETLB_INODES: usize = 4096;

static NEXT_HUGETLB_FS_ID: AtomicU64 = AtomicU64::new(0x4855_4745_0000_0001);

/// Mountable `hugetlbfs` instance (`pagesize=2M` or `pagesize=1G`).
pub struct HugeTlbFs {
    fs_id: u64,
    page_size: HugePageSize,
    next_ino: AtomicU64,
    root: Arc<HugeTlbDirInode>,
}

impl HugeTlbFs {
    /// Create a new `hugetlbfs` instance with the requested hugepage size (`2 MiB` or `1 GiB`).
    pub fn try_new(page_size: HugePageSize) -> Result<Arc<Self>, FsError> {
        Self::try_new_with_root_attrs(page_size, 0o1777, 0, 0)
    }

    pub(crate) fn try_new_with_root_attrs(
        page_size: HugePageSize,
        mode: u16,
        uid: u32,
        gid: u32,
    ) -> Result<Arc<Self>, FsError> {
        let fs_id = NEXT_HUGETLB_FS_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            .map_err(|_| FsError::NoSpace)?;
        let root = Arc::try_new(HugeTlbDirInode {
            fs_id,
            ino: 1,
            page_size,
            meta: RwLock::new(HugeTlbMeta::new(mode, uid, gid, 2)),
            retirement: Retirement::try_new(HeapClass::Vfs)?,
            children: RwLock::new(Some(AdmittedMap::new(HeapClass::Vfs))),
        })
        .map_err(|_| FsError::NoMem)?;
        Arc::try_new(Self {
            fs_id,
            page_size,
            next_ino: AtomicU64::new(2),
            root,
        })
        .map_err(|_| FsError::NoMem)
    }

    #[inline]
    pub fn page_size(&self) -> HugePageSize {
        self.page_size
    }

    fn alloc_ino(&self) -> Result<u64, FsError> {
        self.next_ino
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            .map_err(|_| FsError::NoSpace)
    }
}

impl FileSystem for HugeTlbFs {
    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "hugetlbfs"
    }

    fn statfs(&self) -> Result<FsStat, FsError> {
        let block_size = self.page_size.bytes() as i64;
        // There is no per-mount block or inode quota. The hugepage pool is shared.
        Ok(FsStat {
            f_type: i64::from(HUGETLBFS_MAGIC),
            f_bsize: block_size,
            f_frsize: block_size,
            f_fsid: [self.fs_id as i32, (self.fs_id >> 32) as i32],
            f_namelen: 255,
            ..FsStat::default()
        })
    }

    fn supports_idmap(&self) -> bool {
        true
    }

    fn sync(&self) -> Result<(), FsError> {
        // Volatile in-memory hugepage filesystem; no backing storage to flush.
        Ok(())
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        self.root.clone()
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        let dir = parent
            .as_any()
            .downcast_ref::<HugeTlbDirInode>()
            .ok_or(FsError::NotDir)?;
        let children = dir.children.read();
        children
            .as_ref()
            .and_then(|entries| entries.get(name))
            .map(|edge| Arc::clone(edge.target()))
            .ok_or(FsError::NotFound)
    }

    fn create(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        if name.is_empty() || name.contains('/') || name == "." || name == ".." {
            return Err(FsError::Invalid);
        }
        let dir = parent
            .as_any()
            .downcast_ref::<HugeTlbDirInode>()
            .ok_or(FsError::NotDir)?;
        context.defer(&dir.retirement)?;
        let mut state = dir.children.write();
        let children = state.as_mut().ok_or(FsError::NotFound)?;
        if children.contains_key(name) {
            return Err(FsError::Exists);
        }
        if children.len() >= MAX_HUGETLB_INODES {
            return Err(FsError::NoSpace);
        }
        let key = HugeNameKey::try_from_str(name)?;
        let ino = self.alloc_ino()?;
        let inode: Arc<dyn Inode> = if mode.is_dir() {
            Arc::try_new(HugeTlbDirInode {
                fs_id: self.fs_id,
                ino,
                page_size: self.page_size,
                meta: RwLock::new(HugeTlbMeta::new(mode.perm, context.uid, context.gid, 2)),
                retirement: Arc::clone(&dir.retirement),
                children: RwLock::new(Some(AdmittedMap::new(HeapClass::Vfs))),
            })
            .map_err(|_| FsError::NoMem)?
        } else {
            Arc::try_new(HugeTlbFileInode {
                fs_id: self.fs_id,
                ino,
                page_size: self.page_size,
                meta: RwLock::new(HugeTlbMeta::new(mode.perm, context.uid, context.gid, 1)),
                io: SleepableInodeLock::new(),
                inner: Mutex::new(HugeTlbFileState::new(self.page_size)),
            })
            .map_err(|_| FsError::NoMem)?
        };
        let edge = Edge::try_new(Arc::clone(&inode), &dir.retirement)?;
        children.try_insert(key, edge).map_err(|_| FsError::NoMem)?;
        if mode.is_dir() {
            dir.meta.write().add_subdir();
        } else {
            dir.meta.write().modified();
        }
        Ok(inode)
    }

    fn unlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        expected_ino: u64,
        must_be_dir: Option<bool>,
        context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        let dir = parent
            .as_any()
            .downcast_ref::<HugeTlbDirInode>()
            .ok_or(FsError::NotDir)?;
        context.defer(&dir.retirement)?;
        let mut state = dir.children.write();
        let children = state.as_mut().ok_or(FsError::NotFound)?;
        let Some(existing) = children.get(name) else {
            return Err(FsError::NotFound);
        };
        if expected_ino != 0 && existing.ino() != expected_ino {
            return Err(FsError::NotFound);
        }
        match must_be_dir {
            Some(true) if !existing.is_dir() => return Err(FsError::NotDir),
            Some(false) if existing.is_dir() => return Err(FsError::IsDir),
            _ => {}
        }
        // Only create installs children, and it cannot create a cycle.
        // Lock parent before child. Detach the empty map under the same
        // lock as create so a retained directory fd cannot repopulate it.
        let detached = if existing.is_dir() {
            let child = existing
                .target()
                .as_any()
                .downcast_ref::<HugeTlbDirInode>()
                .ok_or(FsError::Io)?;
            let mut entries = child.children.write();
            if !entries.as_ref().ok_or(FsError::NotFound)?.is_empty() {
                return Err(FsError::NotEmpty);
            }
            child.meta.write().unlinked();
            entries.take()
        } else {
            let child = existing
                .target()
                .as_any()
                .downcast_ref::<HugeTlbFileInode>()
                .ok_or(FsError::Io)?;
            child.meta.write().unlinked();
            None
        };
        let removed_is_dir = existing.is_dir();
        // The name was checked under this same parent write guard.
        let removed = children
            .remove_entry_retaining_capacity(name)
            .ok_or(FsError::NotFound)?;
        if removed_is_dir {
            dir.meta.write().remove_subdir();
        } else {
            dir.meta.write().modified();
        }
        let retired = children.take_empty_capacity();
        drop(state);
        drop(detached);
        drop(retired);
        // The topology guard releases its retirement hold after unlocking.
        drop(removed);
        Ok(())
    }
}

struct HugeTlbDirInode {
    fs_id: u64,
    ino: u64,
    page_size: HugePageSize,
    meta: RwLock<HugeTlbMeta>,
    // The entire tree shares a drainer. Each child edge supplies its own
    // worklist link, so dropping a subtree needs no allocation or recursion.
    retirement: Arc<Retirement<dyn Inode>>,
    // None after rmdir, including while an open descriptor pins the inode.
    children: RwLock<Option<AdmittedMap<HugeNameKey, Edge<dyn Inode>>>>,
}

impl Inode for HugeTlbDirInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn dac_meta(&self) -> Result<DacMeta, FsError> {
        Ok(self.meta.read().dac)
    }

    fn setattr(&self, attr: &SetAttr, _context: &MutationContext<'_>) -> Result<(), FsError> {
        self.meta.write().setattr(attr, true);
        Ok(())
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(self
            .meta
            .read()
            .stat(self.fs_id, self.ino, FileType::Directory, self.page_size, 0))
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let children = self.children.read();
        let Some(entries) = children.as_ref() else {
            return Ok(None);
        };
        let Some((name, inode)) = entries.iter().nth(offset) else {
            return Ok(None);
        };
        Ok(Some((
            offset + 1,
            DirEntry {
                name: crate::types::try_dirent_name(name.as_str())?,
                ino: inode.ino(),
                file_type: if inode.is_dir() {
                    FileType::Directory
                } else {
                    FileType::Regular
                },
            },
        )))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// The 1 GiB pool accounts logical huge pages. Only written portions need
// backing in the VFS heap, at base-page granularity.
const SPARSE_BLOCK: usize = 4096;
type SparseBlocks = AdmittedMap<usize, AdmittedVec<u8>>;

enum HugeTlbStorage {
    Physical2M(AdmittedVec<HugePage2MBacking>),
    Sparse1G(SparseBlocks),
}

struct HugeTlbFileState {
    storage: HugeTlbStorage,
    len: usize,
}

impl HugeTlbFileState {
    fn new(page_size: HugePageSize) -> Self {
        let storage = match page_size {
            HugePageSize::Size2M => HugeTlbStorage::Physical2M(AdmittedVec::new(HeapClass::Vfs)),
            HugePageSize::Size1G => HugeTlbStorage::Sparse1G(AdmittedMap::new(HeapClass::Vfs)),
        };
        Self { storage, len: 0 }
    }

    fn try_resize(&mut self, new_len: usize) -> Result<(), FsError> {
        if new_len > MAX_HUGETLB_FILE_BYTES {
            return Err(FsError::NoSpace);
        }
        let old_len = self.len;
        match &mut self.storage {
            HugeTlbStorage::Physical2M(pages) => {
                let need = new_len.div_ceil(HugePageSize::Size2M.bytes());
                let ps = HugePageSize::Size2M.bytes();
                if need > pages.len() {
                    let add = need - pages.len();
                    pages.try_reserve(add).map_err(|_| FsError::NoMem)?;
                    let old_pages = pages.len();
                    for _ in 0..add {
                        match HugePage2MBacking::try_alloc() {
                            Ok(backing) => {
                                if pages.try_push(backing).is_err() {
                                    while pages.len() > old_pages {
                                        let _ = pages.pop();
                                    }
                                    return Err(FsError::NoMem);
                                }
                            }
                            Err(()) => {
                                while pages.len() > old_pages {
                                    let _ = pages.pop();
                                }
                                return Err(FsError::NoSpace);
                            }
                        }
                    }
                } else if need < pages.len() {
                    while pages.len() > need {
                        let _ = pages.pop();
                    }
                }
                if new_len < old_len && new_len > 0 {
                    let last_idx = (new_len - 1) / ps;
                    let tail_off = new_len % ps;
                    if tail_off != 0 {
                        if let Some(last_page) = pages.as_mut_slice().get_mut(last_idx) {
                            last_page.zero_range(tail_off, ps);
                        }
                    }
                }
            }
            HugeTlbStorage::Sparse1G(blocks) => {
                let size = HugePageSize::Size1G;
                let old = old_len.div_ceil(size.bytes());
                let need = new_len.div_ceil(size.bytes());
                if need > old {
                    reserve_hugepages(size, need - old).map_err(|_| FsError::NoSpace)?;
                }
                if new_len < old_len {
                    // retain releases both removed pages and the map backing
                    // when empty. Zero the retained tail before any regrowth.
                    let keep = new_len.div_ceil(SPARSE_BLOCK);
                    blocks.retain(|&idx, _| idx < keep);
                    let tail = new_len % SPARSE_BLOCK;
                    if tail != 0 {
                        if let Some(last) = blocks.get_mut(&(new_len / SPARSE_BLOCK)) {
                            last.as_mut_slice()[tail..].fill(0);
                        }
                    }
                }
                if need < old {
                    release_hugepages(size, old - need);
                }
            }
        }
        self.len = new_len;
        Ok(())
    }

    fn read(&self, off: usize, buf: &mut [u8]) -> Result<usize, FsError> {
        let total = self.len.saturating_sub(off).min(buf.len());
        match &self.storage {
            HugeTlbStorage::Physical2M(pages) => {
                let ps = HugePageSize::Size2M.bytes();
                let mut done = 0usize;
                while done < total {
                    let pos = off + done;
                    let page_idx = pos / ps;
                    let page_off = pos % ps;
                    let chunk = (total - done).min(ps - page_off);
                    pages.as_slice()[page_idx]
                        .read_at(page_off, &mut buf[done..done + chunk])
                        .map_err(|_| FsError::Invalid)?;
                    done += chunk;
                }
            }
            HugeTlbStorage::Sparse1G(blocks) => {
                let mut done = 0;
                while done < total {
                    let pos = off + done;
                    let start = pos % SPARSE_BLOCK;
                    let n = (total - done).min(SPARSE_BLOCK - start);
                    let dst = &mut buf[done..done + n];
                    if let Some(block) = blocks.get(&(pos / SPARSE_BLOCK)) {
                        dst.copy_from_slice(&block.as_slice()[start..start + n]);
                    } else {
                        dst.fill(0);
                    }
                    done += n;
                }
            }
        }
        Ok(total)
    }

    // Stage only missing pages before modifying existing data. If admission
    // fails, dropping the staging vector rolls back every new block.
    fn prepare_blocks(blocks: &mut SparseBlocks, off: usize, end: usize) -> Result<(), FsError> {
        let mut pending = AdmittedVec::new(HeapClass::Vfs);
        for idx in off / SPARSE_BLOCK..end.div_ceil(SPARSE_BLOCK) {
            if !blocks.contains_key(&idx) {
                let block = AdmittedVec::try_zeroed(HeapClass::Vfs, SPARSE_BLOCK)
                    .map_err(|_| FsError::NoMem)?;
                pending.try_push((idx, block)).map_err(|_| FsError::NoMem)?;
            }
        }
        blocks
            .try_reserve(pending.len())
            .map_err(|_| FsError::NoMem)?;
        for (idx, block) in pending {
            blocks
                .insert_unique_reserved(idx, block)
                .map_err(|_| FsError::Io)?;
        }
        Ok(())
    }

    fn write(&mut self, off: usize, data: &[u8]) -> Result<usize, FsError> {
        if data.is_empty() {
            return Ok(0);
        }
        let end = off.checked_add(data.len()).ok_or(FsError::NoSpace)?;
        let old_len = self.len;
        if end > old_len {
            self.try_resize(end)?;
        }
        match &mut self.storage {
            HugeTlbStorage::Physical2M(pages) => {
                let ps = HugePageSize::Size2M.bytes();
                let mut done = 0usize;
                while done < data.len() {
                    let pos = off + done;
                    let page_idx = pos / ps;
                    let page_off = pos % ps;
                    let chunk = (data.len() - done).min(ps - page_off);
                    pages.as_mut_slice()[page_idx]
                        .write_at(page_off, &data[done..done + chunk])
                        .map_err(|_| FsError::NoMem)?;
                    done += chunk;
                }
            }
            HugeTlbStorage::Sparse1G(blocks) => {
                if let Err(err) = Self::prepare_blocks(blocks, off, end) {
                    // Shrinking the counter-backed pool cannot allocate.
                    self.try_resize(old_len)?;
                    return Err(err);
                }
                let mut done = 0;
                while done < data.len() {
                    let pos = off + done;
                    let start = pos % SPARSE_BLOCK;
                    let n = (data.len() - done).min(SPARSE_BLOCK - start);
                    let block = blocks.get_mut(&(pos / SPARSE_BLOCK)).ok_or(FsError::Io)?;
                    block.as_mut_slice()[start..start + n].copy_from_slice(&data[done..done + n]);
                    done += n;
                }
            }
        }
        Ok(data.len())
    }
}

pub(crate) struct HugeTlbFileInode {
    fs_id: u64,
    ino: u64,
    page_size: HugePageSize,
    meta: RwLock<HugeTlbMeta>,
    io: SleepableInodeLock,
    inner: Mutex<HugeTlbFileState>,
}

impl Drop for HugeTlbFileInode {
    fn drop(&mut self) {
        // Physical backings return their spans through their own destructors.
        if self.page_size == HugePageSize::Size1G {
            let pages = self.inner.get_mut().len.div_ceil(self.page_size.bytes());
            release_hugepages(self.page_size, pages);
        }
    }
}

impl HugeTlbFileInode {
    /// Serialize data operations, including append offset selection, with a
    /// sleepable lock. Transfer storage out of the spinlock for allocation,
    /// copying and reclamation. Stat can still read the last committed length.
    fn with_storage<R>(&self, f: impl FnOnce(&mut HugeTlbFileState) -> R) -> R {
        let _io = self.io.lock();
        let mut local = HugeTlbFileState::new(self.page_size);
        {
            let mut state = self.inner.lock();
            core::mem::swap(&mut local.storage, &mut state.storage);
            local.len = state.len;
        }
        let result = f(&mut local);
        *self.inner.lock() = local;
        result
    }
}

impl Inode for HugeTlbFileInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn dac_meta(&self) -> Result<DacMeta, FsError> {
        Ok(self.meta.read().dac)
    }

    fn setattr(&self, attr: &SetAttr, _context: &MutationContext<'_>) -> Result<(), FsError> {
        self.meta.write().setattr(attr, false);
        Ok(())
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let len = self.inner.lock().len;
        Ok(self
            .meta
            .read()
            .stat(self.fs_id, self.ino, FileType::Regular, self.page_size, len))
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
        self.with_storage(|st| st.read(offset as usize, buf))
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let written = self.with_storage(|st| st.write(offset as usize, data))?;
        if written != 0 {
            self.meta.write().modified();
        }
        Ok(written)
    }

    fn append_write(&self, data: &[u8]) -> Result<(usize, u64), FsError> {
        self.append_write_limited(data, u64::MAX, None, false)?
            .ok_or(FsError::FileTooBig)
    }

    fn append_write_limited(
        &self,
        data: &[u8],
        max_file_size: u64,
        direct_align: Option<usize>,
        _sync: bool,
    ) -> Result<Option<(usize, u64)>, FsError> {
        self.with_storage(|st| {
            let off = st.len;
            let Some(allowed) = crate::traits::rlimit_fsize_clamp_len(
                max_file_size,
                off as u64,
                data.len(),
                direct_align,
            ) else {
                return Ok(None);
            };
            let n = st.write(off, &data[..allowed])?;
            if n != 0 {
                self.meta.write().modified();
            }
            Ok(Some((n, st.len as u64)))
        })
    }

    fn truncate(&self, length: u64) -> Result<(), FsError> {
        self.with_storage(|st| st.try_resize(length as usize))?;
        self.meta.write().modified();
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) struct HugeTlbOptions {
    pub page_size: HugePageSize,
    pub mode: u16,
    pub uid: Option<u32>,
    pub gid: Option<u32>,
}

impl HugeTlbOptions {
    pub(crate) fn parse(options: Option<&str>) -> Result<Self, FsError> {
        let mut opts = Self {
            page_size: HugePageSize::Size2M,
            mode: 0o1777,
            uid: None,
            gid: None,
        };
        for token in options.unwrap_or_default().split(',').map(str::trim) {
            if let Some(val) = token.strip_prefix("pagesize=") {
                opts.page_size = match val {
                    "2M" | "2m" | "2097152" => HugePageSize::Size2M,
                    "1G" | "1g" | "1073741824" => HugePageSize::Size1G,
                    _ => return Err(FsError::Invalid),
                };
            } else if let Some(val) = token.strip_prefix("mode=") {
                opts.mode = u16::from_str_radix(val, 8).map_err(|_| FsError::Invalid)?;
                if opts.mode > 0o7777 {
                    return Err(FsError::Invalid);
                }
            } else if let Some(val) = token.strip_prefix("uid=") {
                opts.uid = Some(val.parse().map_err(|_| FsError::Invalid)?);
            } else if let Some(val) = token.strip_prefix("gid=") {
                opts.gid = Some(val.parse().map_err(|_| FsError::Invalid)?);
            }
        }
        if opts.uid == Some(u32::MAX) || opts.gid == Some(u32::MAX) {
            return Err(FsError::Invalid);
        }
        Ok(opts)
    }
}

/// Parse the huge-page granularity from hugetlbfs mount options.
pub fn parse_hugetlbfs_pagesize(options: Option<&str>) -> Result<HugePageSize, FsError> {
    Ok(HugeTlbOptions::parse(options)?.page_size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hugetlbfs_owners_setattr_and_unlinked_file() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        for invalid in [
            "mode=0888",
            "mode=10000",
            "uid=-1",
            "gid=bad",
            "uid=4294967295",
        ] {
            assert!(matches!(
                HugeTlbOptions::parse(Some(invalid)),
                Err(FsError::Invalid)
            ));
        }
        let fs = HugeTlbFs::try_new_with_root_attrs(HugePageSize::Size2M, 0o1750, 21, 22).unwrap();
        let root = fs.root_inode();
        assert_eq!(
            root.dac_meta().unwrap(),
            DacMeta {
                perm: 0o1750,
                uid: 21,
                gid: 22
            }
        );
        let guard = crate::topology::write();
        let ctx = guard.setup(501, 502);
        assert_eq!(root.stat().unwrap().nlink, 2);
        let dir = fs
            .create(&root, "d", FileMode::directory(0o2750), &ctx)
            .unwrap();
        assert_eq!(root.stat().unwrap().nlink, 3);
        let file = fs
            .create(&dir, "f", FileMode::regular(0o6751), &ctx)
            .unwrap();
        assert_eq!(dir.stat().unwrap().nlink, 2);
        for (inode, mode, expected_perm_after_chown) in [
            (&dir, FileMode::directory(0o2750), 0o6740),
            (&file, FileMode::regular(0o6751), 0o740),
        ] {
            let st = inode.stat().unwrap();
            assert_eq!((st.mode, st.uid, st.gid), (mode, 501, 502));
            inode
                .setattr(
                    &SetAttr {
                        mode: Some(0o16740),
                        atime: Some(TimeSpec::new(123, 456)),
                        mtime: Some(TimeSpec::new(456, 789)),
                        ..SetAttr::default()
                    },
                    &ctx,
                )
                .unwrap();
            assert_eq!(inode.stat().unwrap().mode.perm, 0o6740);
            inode
                .setattr(
                    &SetAttr {
                        uid: Some(777),
                        gid: Some(888),
                        clear_setid: true,
                        ..SetAttr::default()
                    },
                    &ctx,
                )
                .unwrap();
            let st = inode.stat().unwrap();
            assert_eq!(
                st.mode,
                FileMode::new(mode.file_type, expected_perm_after_chown)
            );
            assert_eq!((st.uid, st.gid), (777, 888));
            assert_eq!((st.atime.sec, st.atime.nsec), (123, 456));
            assert_eq!((st.mtime.sec, st.mtime.nsec), (456, 789));
            assert_eq!(
                inode.dac_meta().unwrap(),
                DacMeta {
                    perm: expected_perm_after_chown,
                    uid: 777,
                    gid: 888
                }
            );
        }
        assert_eq!(file.stat().unwrap().nlink, 1);
        assert_eq!(
            fs.unlink(&dir, "f", file.ino() + 1, Some(false), &ctx),
            Err(FsError::NotFound)
        );
        assert_eq!(file.stat().unwrap().nlink, 1);
        fs.unlink(&dir, "f", file.ino(), Some(false), &ctx).unwrap();
        assert_eq!(file.stat().unwrap().nlink, 0);
    }

    #[test]
    fn hugetlbfs_sparse_1g_holes_tail_zeroing_and_reclaim() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let size = HugePageSize::Size1G;
        let pool_before = mm::hugetlb::pool_stats(size);
        let fs = HugeTlbFs::try_new(size).unwrap();
        let file = {
            let guard = crate::topology::write();
            fs.create(
                &fs.root_inode(),
                "sparse",
                FileMode::regular(0o600),
                &guard.setup(1, 2),
            )
            .unwrap()
        };
        let heap = || mm::heap_class_snapshot(HeapClass::Vfs);
        let before = heap();
        let gib = size.bytes() as u64;
        file.truncate(gib).unwrap();
        assert_eq!(heap(), before);
        assert_eq!(file.write_at(gib - 2, b"abcd"), Ok(4));
        assert_eq!(file.append_write(b"ef"), Ok((2, gib + 4)));
        let st = file.stat().unwrap();
        assert_eq!((st.size, st.blocks), (gib + 4, 2 * gib / 512));
        assert_eq!(
            mm::hugetlb::pool_stats(size).reserved,
            pool_before.reserved + 2
        );
        let after = heap();
        assert!((2 * SPARSE_BLOCK..32 * 1024)
            .contains(&(after.committed_bytes - before.committed_bytes)));
        let mut buf = [0xff; 8];
        assert_eq!(file.read_at(gib / 2, &mut buf), Ok(8));
        assert_eq!(buf, [0; 8]);
        assert_eq!(file.read_at(gib - 4, &mut buf), Ok(8));
        assert_eq!(&buf, b"\0\0abcdef");
        file.truncate(gib - 1).unwrap();
        assert!(heap().committed_bytes < after.committed_bytes);
        file.truncate(gib + 4).unwrap();
        assert_eq!(file.read_at(gib - 4, &mut buf), Ok(8));
        assert_eq!(&buf, b"\0\0a\0\0\0\0\0");
        file.truncate(0).unwrap();
        assert_eq!(heap(), before);
        assert_eq!(mm::hugetlb::pool_stats(size), pool_before);
        assert_eq!(file.stat().unwrap().blocks, 0);
        assert_eq!(file.write_at(u64::MAX, b"x"), Err(FsError::NoSpace));

        #[cfg(feature = "host_harness")]
        for fail_at in [0, 1, 2] {
            crate::allocation_probe::fail_allocations_from(fail_at);
            let failed = file.write_at(gib - 1, b"ab");
            assert!(crate::allocation_probe::finish_failure());
            assert_eq!(failed, Err(FsError::NoMem));
            assert_eq!(file.stat().unwrap().size, 0);
            assert_eq!(heap(), before);
            assert_eq!(mm::hugetlb::pool_stats(size), pool_before);
        }

        #[cfg(feature = "host_harness")]
        {
            // Growing across a boundary must not overwrite existing bytes
            // until the second page has also been admitted.
            assert_eq!(file.write_at(gib - 1, b"x"), Ok(1));
            let saved = (heap(), mm::hugetlb::pool_stats(size));
            crate::allocation_probe::fail_allocations_from(0);
            let failed = file.write_at(gib - 1, b"ab");
            assert!(crate::allocation_probe::finish_failure());
            assert_eq!(failed, Err(FsError::NoMem));
            assert_eq!(file.stat().unwrap().size, gib);
            assert_eq!(file.read_at(gib - 1, &mut buf), Ok(1));
            assert_eq!(buf[0], b'x');
            assert_eq!((heap(), mm::hugetlb::pool_stats(size)), saved);
        }
    }

    #[test]
    fn hugetlbfs_sparse_1g_concurrent_appends_keep_distinct_offsets() {
        extern crate std;
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let size = HugePageSize::Size1G;
        let fs = HugeTlbFs::try_new(size).unwrap();
        let file = {
            let guard = crate::topology::write();
            fs.create(
                &fs.root_inode(),
                "append",
                FileMode::regular(0o600),
                &guard.setup(1, 2),
            )
            .unwrap()
        };
        let base = size.bytes() as u64 - 4;
        file.truncate(base).unwrap();
        std::thread::scope(|threads| {
            for id in 1u8..=4 {
                let file = &file;
                threads.spawn(move || {
                    let mut buf = [0; 8];
                    for _ in 0..128 {
                        let (n, end) = file.append_write(&[id; 8]).unwrap();
                        assert_eq!(n, 8);
                        assert_eq!(file.read_at(end - 8, &mut buf), Ok(8));
                        assert_eq!(buf, [id; 8]);
                    }
                });
            }
        });
        assert_eq!(file.stat().unwrap().size, base + 4 * 128 * 8);
    }

    #[test]
    fn hugetlbfs_deep_tree_retirement_preserves_open_descendants() {
        extern crate std;

        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let guard = crate::topology::write();
        let ctx = guard.setup(0, 0);
        let before = mm::heap_class_snapshot(HeapClass::Vfs);
        let fs = HugeTlbFs::try_new(HugePageSize::Size2M).unwrap();
        let mut current = fs.root_inode();
        let mut retained = None;
        // Exercise both last-owner paths within the hosted VFS heap budget.
        for depth in 1..=384 {
            current = fs
                .create(&current, "d", FileMode::directory(0o755), &ctx)
                .unwrap();
            if depth == 192 {
                retained = Some(Arc::clone(&current));
            }
        }
        let leaf = Arc::downgrade(&current);
        drop(current);
        drop(guard);

        std::thread::Builder::new()
            .stack_size(32 * 1024)
            .spawn(move || {
                #[cfg(feature = "host_harness")]
                crate::allocation_probe::begin_counting();
                drop(fs);
                assert!(leaf.upgrade().is_some());
                drop(retained);
                assert!(leaf.upgrade().is_none());
                #[cfg(feature = "host_harness")]
                assert_eq!(crate::allocation_probe::end_counting(), 0);
            })
            .unwrap()
            // lint-fallible: INFALLIBLE-OK(hosted JoinHandle wait)
            .join()
            .unwrap();
        assert_eq!(mm::heap_class_snapshot(HeapClass::Vfs), before);
    }

    #[test]
    fn hugetlbfs_create_write_stat_and_release_pool() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        assert_eq!(
            parse_hugetlbfs_pagesize(Some("pagesize=1G")),
            Ok(HugePageSize::Size1G)
        );
        let before = mm::hugetlb::pool_stats(HugePageSize::Size2M);
        let fs = HugeTlbFs::try_new(HugePageSize::Size2M).expect("create hugetlbfs");
        assert_eq!(fs.sync(), Ok(()));
        assert_eq!(fs.shutdown_sync(), Ok(()));
        let root = fs.root_inode();
        let guard = crate::topology::write();
        let ctx = guard.setup(0, 0);
        let dir = fs
            .create(&root, "d", FileMode::directory(0o700), &ctx)
            .unwrap();
        let file = fs
            .create(&dir, "huge.bin", FileMode::regular(0o600), &ctx)
            .expect("create huge file");
        assert_eq!(file.write_at(0, b"hello hugepage"), Ok(14));
        let st = file.stat().expect("stat huge file");
        assert_eq!(st.blksize, 2 * 1024 * 1024);
        assert_eq!(st.size, 14);
        assert_eq!(st.blocks, (2 * 1024 * 1024) / 512);
        let after_write = mm::hugetlb::pool_stats(HugePageSize::Size2M);
        // Writing consumes 1 physical 2 MiB hugepage (in-use = total - free increases by 1),
        // while `reserved` (HugePages_Rsvd) tracks only unfulfilled reservations.
        assert_eq!(
            after_write.total.saturating_sub(after_write.free),
            before.total.saturating_sub(before.free) + 1
        );
        assert_eq!(after_write.reserved, before.reserved);

        for required in [Some(true), None] {
            assert_eq!(
                fs.unlink(&root, "d", dir.ino(), required, &ctx),
                Err(FsError::NotEmpty)
            );
        }
        assert_eq!(
            fs.unlink(&root, "d", dir.ino(), Some(false), &ctx),
            Err(FsError::IsDir)
        );
        let found = fs.lookup(&root, "d").unwrap();
        assert_eq!(found.ino(), dir.ino());
        assert_eq!(fs.lookup(&found, "huge.bin").unwrap().ino(), st.ino);
        let mut buf = [0u8; 32];
        assert_eq!(file.read_at(0, &mut buf), Ok(14));
        assert_eq!(&buf[..14], b"hello hugepage");

        // Unlink and drop releases the hugepage back to the pool/buddy cleanly.
        fs.unlink(&dir, "huge.bin", st.ino, Some(false), &ctx)
            .expect("unlink");
        fs.unlink(&root, "d", dir.ino(), Some(true), &ctx).unwrap();
        assert!(matches!(fs.lookup(&root, "d"), Err(FsError::NotFound)));
        assert_eq!(dir.stat().unwrap().nlink, 0);
        assert!(dir.readdir(0).unwrap().is_none());
        let replacement = fs
            .create(&root, "d", FileMode::directory(0o700), &ctx)
            .unwrap();
        assert_ne!(dir.ino(), replacement.ino());
        assert!(matches!(
            fs.create(&dir, "late", FileMode::regular(0o600), &ctx),
            Err(FsError::NotFound)
        ));
        fs.unlink(&root, "d", replacement.ino(), Some(true), &ctx)
            .unwrap();
        let pending = Arc::downgrade(&file);
        drop(file);
        assert!(pending.upgrade().is_some());
        drop(guard);
        assert!(pending.upgrade().is_none());
        let after_drop = mm::hugetlb::pool_stats(HugePageSize::Size2M);
        assert_eq!(
            after_drop.total.saturating_sub(after_drop.free),
            before.total.saturating_sub(before.free)
        );
        assert_eq!(after_drop.reserved, before.reserved);
    }
}
