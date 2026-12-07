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
use mm::hugetlb::{release_hugepages, reserve_hugepages, HugePageSize};
use mm::{AdmittedMap, AdmittedString, AdmittedVec, HeapClass};
use spin::{Mutex, RwLock};

use crate::topology::MutationContext;
use crate::traits::{FileSystem, Inode, PreparedFileHandle};
use crate::types::{DirEntry, FileMode, FileType, FsError, OpenFlags, Stat, TimeSpec};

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

/// Maximum single file payload stored inline in hosted/kernel `hugetlbfs` (16 MiB).
const MAX_HUGETLB_FILE_BYTES: usize = 16 * 1024 * 1024;
const MAX_HUGETLB_INODES: usize = 256;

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
            children: RwLock::new(AdmittedMap::new(HeapClass::Vfs)),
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

    fn root_inode(&self) -> Arc<dyn Inode> {
        self.root.clone()
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        let dir = parent
            .as_any()
            .downcast_ref::<HugeTlbDirInode>()
            .ok_or(FsError::NotDir)?;
        let children = dir.children.read();
        children.get(name).map(Arc::clone).ok_or(FsError::NotFound)
    }

    fn create(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        _context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        if name.is_empty() || name.contains('/') || name == "." || name == ".." {
            return Err(FsError::Invalid);
        }
        let dir = parent
            .as_any()
            .downcast_ref::<HugeTlbDirInode>()
            .ok_or(FsError::NotDir)?;
        let mut children = dir.children.write();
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
                children: RwLock::new(AdmittedMap::new(HeapClass::Vfs)),
            })
            .map_err(|_| FsError::NoMem)?
        } else {
            Arc::try_new(HugeTlbFileInode {
                fs_id: self.fs_id,
                ino,
                page_size: self.page_size,
                mode: FileMode::regular(mode.perm),
                inner: Mutex::new(HugeTlbFileState {
                    data: AdmittedVec::new(HeapClass::Vfs),
                    reserved_hugepages: 0,
                }),
            })
            .map_err(|_| FsError::NoMem)?
        };
        children
            .try_insert(key, Arc::clone(&inode))
            .map_err(|_| FsError::NoMem)?;
        Ok(inode)
    }

    fn unlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        expected_ino: u64,
        must_be_dir: Option<bool>,
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        let dir = parent
            .as_any()
            .downcast_ref::<HugeTlbDirInode>()
            .ok_or(FsError::NotDir)?;
        let mut children = dir.children.write();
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
        children.remove(name).map(|_| ()).ok_or(FsError::NotFound)
    }
}

struct HugeTlbDirInode {
    fs_id: u64,
    ino: u64,
    page_size: HugePageSize,
    children: RwLock<AdmittedMap<HugeNameKey, Arc<dyn Inode>>>,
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
            nlink: 2,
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
        let Some((name, inode)) = children.iter().nth(offset) else {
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

struct HugeTlbFileState {
    data: AdmittedVec<u8>,
    reserved_hugepages: usize,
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
        if st.reserved_hugepages > 0 {
            release_hugepages(self.page_size, st.reserved_hugepages);
            st.reserved_hugepages = 0;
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

    fn adjust_reservation(&self, st: &mut HugeTlbFileState, new_len: usize) -> Result<(), FsError> {
        let need = self.pages_needed(new_len);
        if need > st.reserved_hugepages {
            let add = need - st.reserved_hugepages;
            reserve_hugepages(self.page_size, add).map_err(|_| FsError::NoSpace)?;
            st.reserved_hugepages = need;
        } else if need < st.reserved_hugepages {
            let free = st.reserved_hugepages - need;
            release_hugepages(self.page_size, free);
            st.reserved_hugepages = need;
        }
        Ok(())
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
        let size = st.data.len() as u64;
        let blocks =
            (st.reserved_hugepages as u64).saturating_mul((self.page_size.bytes() / 512) as u64);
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
        if off >= st.data.len() {
            return Ok(0);
        }
        let avail = &st.data.as_slice()[off..];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        Ok(n)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let off = offset as usize;
        let end = off.checked_add(data.len()).ok_or(FsError::NoSpace)?;
        if end > MAX_HUGETLB_FILE_BYTES {
            return Err(FsError::NoSpace);
        }
        let mut st = self.inner.lock();
        if end > st.data.len() {
            let old_reserved = st.reserved_hugepages;
            self.adjust_reservation(&mut st, end)?;
            if let Err(err) = resize_admitted_bytes(&mut st.data, end) {
                let rollback = st.reserved_hugepages.saturating_sub(old_reserved);
                if rollback > 0 {
                    release_hugepages(self.page_size, rollback);
                    st.reserved_hugepages = old_reserved;
                }
                return Err(err);
            }
        }
        st.data.as_mut_slice()[off..end].copy_from_slice(data);
        Ok(data.len())
    }

    fn truncate(&self, length: u64) -> Result<(), FsError> {
        let new_len = length as usize;
        if new_len > MAX_HUGETLB_FILE_BYTES {
            return Err(FsError::NoSpace);
        }
        let mut st = self.inner.lock();
        let old_reserved = st.reserved_hugepages;
        self.adjust_reservation(&mut st, new_len)?;
        if let Err(err) = resize_admitted_bytes(&mut st.data, new_len) {
            let rollback = st.reserved_hugepages.saturating_sub(old_reserved);
            if rollback > 0 {
                release_hugepages(self.page_size, rollback);
                st.reserved_hugepages = old_reserved;
            }
            return Err(err);
        }
        Ok(())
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
    fn hugetlbfs_create_write_stat_and_release_pool() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        assert_eq!(
            parse_hugetlbfs_pagesize(Some("pagesize=1G")),
            Ok(HugePageSize::Size1G)
        );
        let before = mm::hugetlb::pool_stats(HugePageSize::Size2M);
        let fs = HugeTlbFs::try_new(HugePageSize::Size2M).expect("create hugetlbfs");
        let root = fs.root_inode();
        let guard = crate::topology::write();
        let ctx = guard.setup(0, 0);
        let file = fs
            .create(&root, "huge.bin", FileMode::regular(0o600), &ctx)
            .expect("create huge file");
        assert_eq!(file.write_at(0, b"hello hugepage"), Ok(14));
        let st = file.stat().expect("stat huge file");
        assert_eq!(st.blksize, 2 * 1024 * 1024);
        assert_eq!(st.size, 14);
        let after_write = mm::hugetlb::pool_stats(HugePageSize::Size2M);
        assert_eq!(after_write.reserved, before.reserved + 1);

        let mut buf = [0u8; 32];
        assert_eq!(file.read_at(0, &mut buf), Ok(14));
        assert_eq!(&buf[..14], b"hello hugepage");

        // Unlink and drop releases the hugepage pool reservation cleanly.
        fs.unlink(&root, "huge.bin", st.ino, Some(false), &ctx)
            .expect("unlink");
        drop(file);
        let after_drop = mm::hugetlb::pool_stats(HugePageSize::Size2M);
        assert_eq!(after_drop.reserved, before.reserved);
    }
}
