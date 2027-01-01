//! Linux `hugetlbfs` Virtual Filesystem (`mount -t hugetlbfs`)
//!
//! Provides a mountable huge-page-backed virtual filesystem supporting both
//! `2 MiB` (default) and `1 GiB` (`pagesize=1G`) huge-page granularity:
//! - Reserves and releases hugepage quotas against [`mm::hugetlb`] on file growth,
//!   truncation, and inode deletion.
//! - Reports hugepage-aligned `st_blksize` (`2 MiB` or `1 GiB`) in `stat(2)`.
//! - Uses strictly fallible `mm::AdmittedMap` / `mm::AdmittedVec` allocations under
//!   `HeapClass::Vfs` to satisfy the VFS fallibility contract.

use alloc::string::String;
use alloc::sync::Arc;
use core::any::Any;
use core::sync::atomic::{AtomicU64, Ordering};
use kernel_core::FileDescriptor;
use mm::hugetlb::{release_hugepages, reserve_hugepages, HugePage2MBacking, HugePageSize};
use mm::{AdmittedMap, AdmittedString, AdmittedVec, HeapClass};
use spin::{Mutex, RwLock};

use crate::topology::{Edge, MutationContext, Retirement};
use crate::traits::{FileSystem, Inode, PreparedFileHandle};
use crate::types::{DirEntry, FileMode, FileType, FsError, FsStat, OpenFlags, Stat, TimeSpec};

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

fn resize_admitted_bytes(buf: &mut AdmittedVec<u8>, new_len: usize) -> Result<(), FsError> {
    if new_len <= buf.len() {
        while buf.len() > new_len {
            let _ = buf.pop();
        }
        return Ok(());
    }
    let add = new_len - buf.len();
    buf.try_reserve(add).map_err(|_| FsError::NoMem)?;
    for _ in 0..add {
        buf.try_push(0).map_err(|_| FsError::NoMem)?;
    }
    Ok(())
}

/// Maximum single `hugetlbfs` file size (16 GiB ceiling; physical 2 MiB
/// hugepage files are further bounded by the live `mm::hugetlb` pool, while
/// inline 1 GiB fallback files are bounded by `HeapClass::Vfs` admission).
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
        let fs_id = NEXT_HUGETLB_FS_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            .map_err(|_| FsError::NoSpace)?;
        let root = Arc::try_new(HugeTlbDirInode {
            fs_id,
            ino: 1,
            page_size,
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
                retirement: Arc::clone(&dir.retirement),
                children: RwLock::new(Some(AdmittedMap::new(HeapClass::Vfs))),
            })
            .map_err(|_| FsError::NoMem)?
        } else {
            Arc::try_new(HugeTlbFileInode {
                fs_id: self.fs_id,
                ino,
                page_size: self.page_size,
                mode: FileMode::regular(mode.perm),
                inner: Mutex::new(HugeTlbFileState::new(self.page_size)),
            })
            .map_err(|_| FsError::NoMem)?
        };
        let edge = Edge::try_new(Arc::clone(&inode), &dir.retirement)?;
        children.try_insert(key, edge).map_err(|_| FsError::NoMem)?;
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
            entries.take()
        } else {
            None
        };
        // The name was checked under this same parent write guard.
        let removed = children
            .remove_entry_retaining_capacity(name)
            .ok_or(FsError::NotFound)?;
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

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::directory(0o1777),
            nlink: if self.children.read().is_some() { 2 } else { 0 },
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: self.page_size.bytes() as u32,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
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

enum HugeTlbStorage {
    /// Direct physical 2 MiB huge-page spans from `mm::hugetlb` (1 huge page =
    /// 1 physical 2 MiB allocation, zero duplicate kernel-heap copy).
    Physical2M {
        pages: AdmittedVec<HugePage2MBacking>,
        len: usize,
    },
    /// Counter-backed 1 GiB storage (above buddy `MAX_ORDER`).
    Inline1G {
        data: AdmittedVec<u8>,
        reserved_hugepages: usize,
    },
}

struct HugeTlbFileState {
    storage: HugeTlbStorage,
}

impl HugeTlbFileState {
    fn new(page_size: HugePageSize) -> Self {
        let storage = match page_size {
            HugePageSize::Size2M => HugeTlbStorage::Physical2M {
                pages: AdmittedVec::new(HeapClass::Vfs),
                len: 0,
            },
            HugePageSize::Size1G => HugeTlbStorage::Inline1G {
                data: AdmittedVec::new(HeapClass::Vfs),
                reserved_hugepages: 0,
            },
        };
        Self { storage }
    }

    #[inline]
    fn byte_len(&self) -> usize {
        match &self.storage {
            HugeTlbStorage::Physical2M { len, .. } => *len,
            HugeTlbStorage::Inline1G { data, .. } => data.len(),
        }
    }

    #[inline]
    fn reserved_pages(&self) -> usize {
        match &self.storage {
            HugeTlbStorage::Physical2M { pages, .. } => pages.len(),
            HugeTlbStorage::Inline1G {
                reserved_hugepages, ..
            } => *reserved_hugepages,
        }
    }
}

struct HugeTlbFileInode {
    fs_id: u64,
    ino: u64,
    page_size: HugePageSize,
    mode: FileMode,
    inner: Mutex<HugeTlbFileState>,
}

impl Drop for HugeTlbFileInode {
    fn drop(&mut self) {
        let st = self.inner.get_mut();
        match &mut st.storage {
            // `HugePage2MBacking::drop` automatically returns/frees each physical 2 MiB span.
            HugeTlbStorage::Physical2M { pages, len } => {
                while pages.pop().is_some() {}
                *len = 0;
            }
            HugeTlbStorage::Inline1G {
                reserved_hugepages, ..
            } => {
                if *reserved_hugepages > 0 {
                    release_hugepages(self.page_size, *reserved_hugepages);
                    *reserved_hugepages = 0;
                }
            }
        }
    }
}

impl HugeTlbFileInode {
    fn pages_needed(&self, byte_len: usize) -> usize {
        if byte_len == 0 {
            0
        } else {
            let ps = self.page_size.bytes();
            byte_len.saturating_add(ps - 1) / ps
        }
    }

    fn resize_file(&self, st: &mut HugeTlbFileState, new_len: usize) -> Result<(), FsError> {
        let need = self.pages_needed(new_len);
        match &mut st.storage {
            HugeTlbStorage::Physical2M { pages, len } => {
                let ps = HugePageSize::Size2M.bytes();
                let old_len = *len;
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
                *len = new_len;
                Ok(())
            }
            HugeTlbStorage::Inline1G {
                data,
                reserved_hugepages,
            } => {
                let old_reserved = *reserved_hugepages;
                if need > *reserved_hugepages {
                    let add = need - *reserved_hugepages;
                    reserve_hugepages(self.page_size, add).map_err(|_| FsError::NoSpace)?;
                    *reserved_hugepages = need;
                } else if need < *reserved_hugepages {
                    let free = *reserved_hugepages - need;
                    release_hugepages(self.page_size, free);
                    *reserved_hugepages = need;
                }
                if let Err(err) = resize_admitted_bytes(data, new_len) {
                    let rollback = reserved_hugepages.saturating_sub(old_reserved);
                    if rollback > 0 {
                        release_hugepages(self.page_size, rollback);
                        *reserved_hugepages = old_reserved;
                    }
                    return Err(err);
                }
                Ok(())
            }
        }
    }
}

impl Inode for HugeTlbFileInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let st = self.inner.lock();
        let size = st.byte_len() as u64;
        let blocks =
            (st.reserved_pages() as u64).saturating_mul((self.page_size.bytes() / 512) as u64);
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: self.mode,
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size,
            blksize: self.page_size.bytes() as u32,
            blocks,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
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
        let st = self.inner.lock();
        let off = offset as usize;
        let file_len = st.byte_len();
        if off >= file_len || buf.is_empty() {
            return Ok(0);
        }
        let total = (file_len - off).min(buf.len());
        match &st.storage {
            HugeTlbStorage::Physical2M { pages, .. } => {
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
            HugeTlbStorage::Inline1G { data, .. } => {
                buf[..total].copy_from_slice(&data.as_slice()[off..off + total]);
            }
        }
        Ok(total)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let off = offset as usize;
        let end = off.checked_add(data.len()).ok_or(FsError::NoSpace)?;
        if end > MAX_HUGETLB_FILE_BYTES {
            return Err(FsError::NoSpace);
        }
        let mut st = self.inner.lock();
        if end > st.byte_len() {
            self.resize_file(&mut st, end)?;
        }
        match &mut st.storage {
            HugeTlbStorage::Physical2M { pages, .. } => {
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
            HugeTlbStorage::Inline1G { data: buf, .. } => {
                buf.as_mut_slice()[off..end].copy_from_slice(data);
            }
        }
        Ok(data.len())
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
        let mut st = self.inner.lock();
        let off = st.byte_len();
        let Some(allowed) = crate::traits::rlimit_fsize_clamp_len(
            max_file_size,
            off as u64,
            data.len(),
            direct_align,
        ) else {
            return Ok(None);
        };
        let slice = &data[..allowed];
        let end = off.checked_add(slice.len()).ok_or(FsError::NoSpace)?;
        if end > MAX_HUGETLB_FILE_BYTES {
            return Err(FsError::NoSpace);
        }
        if end > off {
            self.resize_file(&mut st, end)?;
        }
        match &mut st.storage {
            HugeTlbStorage::Physical2M { pages, .. } => {
                let ps = HugePageSize::Size2M.bytes();
                let mut done = 0usize;
                while done < slice.len() {
                    let pos = off + done;
                    let page_idx = pos / ps;
                    let page_off = pos % ps;
                    let chunk = (slice.len() - done).min(ps - page_off);
                    pages.as_mut_slice()[page_idx]
                        .write_at(page_off, &slice[done..done + chunk])
                        .map_err(|_| FsError::NoMem)?;
                    done += chunk;
                }
            }
            HugeTlbStorage::Inline1G { data: buf, .. } => {
                buf.as_mut_slice()[off..end].copy_from_slice(slice);
            }
        }
        Ok(Some((slice.len(), end as u64)))
    }

    fn truncate(&self, length: u64) -> Result<(), FsError> {
        let new_len = length as usize;
        if new_len > MAX_HUGETLB_FILE_BYTES {
            return Err(FsError::NoSpace);
        }
        let mut st = self.inner.lock();
        self.resize_file(&mut st, new_len)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Parse `hugetlbfs` mount option string (supports `pagesize=2M` and `pagesize=1G`).
pub fn parse_hugetlbfs_pagesize(options: Option<&str>) -> Result<HugePageSize, FsError> {
    let Some(opts) = options else {
        return Ok(HugePageSize::Size2M);
    };
    let mut size = HugePageSize::Size2M;
    for tok in opts.split(',') {
        let tok = tok.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some(val) = tok.strip_prefix("pagesize=") {
            size = match val {
                "2M" | "2m" | "2097152" => HugePageSize::Size2M,
                "1G" | "1g" | "1073741824" => HugePageSize::Size1G,
                _ => return Err(FsError::Invalid),
            };
        }
    }
    Ok(size)
}

#[cfg(test)]
mod tests {
    use super::*;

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
