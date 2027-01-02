//! Linux-compatible `bpffs` pseudo-filesystem (mounted at `/sys/fs/bpf`).
//!
//! Stores pinned eBPF maps, programs, and links by path so independent processes
//! can retrieve shared eBPF objects via `bpf(BPF_OBJ_GET)`.
//!
//! # Invariants
//! - All allocations are fallible and accounted under `HeapClass::Vfs`.
//! - Directory entry count and subdirectory depth are strictly bounded.
//! - Pinned inodes hold an `Arc<dyn Any + Send + Sync>` to the underlying
//!   `kernel_core` eBPF state; unlinking drops the inode's reference cleanly.

use alloc::sync::{Arc, Weak};
use core::any::Any;
use core::borrow::Borrow;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use kernel_core::FileDescriptor;
use mm::{AdmittedMap, AdmittedString, HeapCharge, HeapClass};
use spin::RwLock;

/// Ordered, heap-admitted directory entry key for `bpffs`.
struct BpfEntryName(AdmittedString);

impl BpfEntryName {
    fn try_from_str(name: &str) -> Result<Self, FsError> {
        AdmittedString::try_from_str(HeapClass::Vfs, name)
            .map(Self)
            .map_err(|_| FsError::NoMem)
    }

    #[inline]
    fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

impl PartialEq for BpfEntryName {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for BpfEntryName {}

impl PartialOrd for BpfEntryName {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BpfEntryName {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl Borrow<str> for BpfEntryName {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

use crate::topology::MutationContext;
use crate::traits::{DacMeta, DirectoryParent, FileSystem, Inode, OpenStat, PreparedFileHandle};
use crate::types::{
    alloc_arc_vfs, DirEntry, FileMode, FileType, FsError, OpenFlags, SetAttr, Stat, TimeSpec,
};

/// Linux `BPF_FS_MAGIC` (`0xcafe_4a11`).
pub const BPF_FS_MAGIC: u64 = 0xcafe_4a11;

/// Maximum pinned entries/subdirectories per bpffs directory.
const MAX_BPFFS_DIR_ENTRIES: usize = 4096;
/// Maximum nested subdirectory depth inside bpffs (root = 0).
const MAX_BPFFS_DEPTH: u8 = 16;

static NEXT_BPFFS_ID: AtomicU64 = AtomicU64::new(0x0000_0000_000b_0000);

fn alloc_bpffs_id() -> Result<u64, FsError> {
    NEXT_BPFFS_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| FsError::NoSpace)
}

#[derive(Clone)]
enum BpfEntry {
    Dir(Arc<BpfDirInode>),
    Pinned(Arc<BpfPinnedInode>),
}

impl BpfEntry {
    fn ino(&self) -> u64 {
        match self {
            Self::Dir(d) => d.ino,
            Self::Pinned(p) => p.ino,
        }
    }

    fn as_inode(&self) -> Arc<dyn Inode> {
        match self {
            Self::Dir(d) => Arc::clone(d) as Arc<dyn Inode>,
            Self::Pinned(p) => Arc::clone(p) as Arc<dyn Inode>,
        }
    }

    fn file_type(&self) -> FileType {
        match self {
            Self::Dir(_) => FileType::Directory,
            Self::Pinned(_) => FileType::Regular,
        }
    }
}

/// Directory inode in `bpffs` (root or user-created subdirectory).
pub(crate) struct BpfDirInode {
    fs_id: u64,
    ino: u64,
    depth: u8,
    parent: Option<Weak<dyn Inode>>,
    name: AdmittedString,
    dac: RwLock<DacMeta>,
    unlinked: AtomicBool,
    next_ino: Arc<AtomicU64>,
    entries: RwLock<AdmittedMap<BpfEntryName, BpfEntry>>,
    _heap_charge: HeapCharge,
}

impl BpfDirInode {
    fn alloc_ino(&self) -> Result<u64, FsError> {
        self.next_ino
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                cur.checked_add(1)
            })
            .map_err(|_| FsError::NoSpace)
    }

    /// Pin an eBPF object under `name` inside this `bpffs` directory.
    pub(crate) fn pin_object(
        &self,
        name: &str,
        obj: Arc<dyn Any + Send + Sync>,
        uid: u32,
        gid: u32,
    ) -> Result<(), FsError> {
        if name.is_empty() || name == "." || name == ".." || name.contains('/') || name.len() > 255
        {
            return Err(FsError::Invalid);
        }
        let key = BpfEntryName::try_from_str(name)?;
        let ino = self.alloc_ino()?;
        let pinned = alloc_arc_vfs(|charge| BpfPinnedInode {
            fs_id: self.fs_id,
            ino,
            uid,
            gid,
            mode: 0o600,
            unlinked: AtomicBool::new(false),
            obj,
            _heap_charge: charge,
        })?;
        let mut map = self.entries.write();
        if map.contains_key(&key) {
            return Err(FsError::Exists);
        }
        if map.len() >= MAX_BPFFS_DIR_ENTRIES {
            return Err(FsError::NoSpace);
        }
        map.try_insert(key, BpfEntry::Pinned(pinned))
            .map_err(|_| FsError::NoMem)?;
        Ok(())
    }
}

/// Leaf inode holding a pinned eBPF object (`BpfMapState`, `BpfProgState`, or `BpfLinkState`).
pub(crate) struct BpfPinnedInode {
    fs_id: u64,
    ino: u64,
    uid: u32,
    gid: u32,
    mode: u16,
    unlinked: AtomicBool,
    obj: Arc<dyn Any + Send + Sync>,
    _heap_charge: HeapCharge,
}

impl BpfPinnedInode {
    pub(crate) fn pinned_object(&self) -> Arc<dyn Any + Send + Sync> {
        Arc::clone(&self.obj)
    }
}

impl Inode for BpfDirInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn is_file(&self) -> bool {
        false
    }

    fn dac_meta(&self) -> Result<DacMeta, FsError> {
        Ok(*self.dac.read())
    }

    fn open_stat(&self) -> Result<OpenStat, FsError> {
        Ok(OpenStat {
            dev: self.fs_id,
            ino: self.ino,
            file_type: FileType::Directory,
            dac: self.dac_meta()?,
        })
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let now = TimeSpec::now();
        let dac = self.dac_meta()?;
        let nlink = if self.unlinked.load(Ordering::Acquire) {
            0
        } else {
            2u32.saturating_add(
                self.entries
                    .read()
                    .values()
                    .filter(|e| matches!(e, BpfEntry::Dir(_)))
                    .count() as u32,
            )
        };
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::directory(dac.perm),
            nlink,
            uid: dac.uid,
            gid: dac.gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: now,
            mtime: now,
            ctime: now,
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

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let map = self.entries.read();
        let Some((name, entry)) = map.iter().nth(offset) else {
            return Ok(None);
        };
        Ok(Some((
            offset + 1,
            DirEntry {
                name: crate::types::try_dirent_name(name.as_str())?,
                ino: entry.ino(),
                file_type: entry.file_type(),
            },
        )))
    }

    fn setattr(&self, attr: &SetAttr, _context: &MutationContext<'_>) -> Result<(), FsError> {
        self.dac.write().apply_setattr(attr, true);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Inode for BpfPinnedInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn is_dir(&self) -> bool {
        false
    }

    fn is_file(&self) -> bool {
        true
    }

    fn dac_meta(&self) -> Result<DacMeta, FsError> {
        Ok(DacMeta {
            perm: self.mode,
            uid: self.uid,
            gid: self.gid,
        })
    }

    fn open_stat(&self) -> Result<OpenStat, FsError> {
        Ok(OpenStat {
            dev: self.fs_id,
            ino: self.ino,
            file_type: FileType::Regular,
            dac: self.dac_meta()?,
        })
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let now = TimeSpec::now();
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::regular(self.mode),
            nlink: if self.unlinked.load(Ordering::Acquire) {
                0
            } else {
                1
            },
            uid: self.uid,
            gid: self.gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: now,
            mtime: now,
            ctime: now,
        })
    }

    fn open(
        self: Arc<Self>,
        _flags: OpenFlags,
        _prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        // Linux bpffs rejects direct open(2) on pinned BPF objects; callers use bpf(BPF_OBJ_GET).
        Err(FsError::NoDevice)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Linux `bpffs` filesystem instance.
pub struct BpfFs {
    fs_id: u64,
    root: Arc<BpfDirInode>,
    next_ino: Arc<AtomicU64>,
}

impl BpfFs {
    pub fn try_new() -> Result<Arc<Self>, FsError> {
        let fs_id = alloc_bpffs_id()?;
        let next_ino = Arc::try_new(AtomicU64::new(2)).map_err(|_| FsError::NoMem)?;
        let root_name =
            AdmittedString::try_from_str(HeapClass::Vfs, "").map_err(|_| FsError::NoMem)?;
        let root = alloc_arc_vfs(|charge| BpfDirInode {
            fs_id,
            ino: 1,
            depth: 0,
            parent: None,
            name: root_name,
            dac: RwLock::new(DacMeta {
                perm: 0o755,
                uid: 0,
                gid: 0,
            }),
            unlinked: AtomicBool::new(false),
            next_ino: Arc::clone(&next_ino),
            entries: RwLock::new(AdmittedMap::new(HeapClass::Vfs)),
            _heap_charge: charge,
        })?;
        Arc::try_new(Self {
            fs_id,
            root,
            next_ino,
        })
        .map_err(|_| FsError::NoMem)
    }
}

impl FileSystem for BpfFs {
    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "bpf"
    }

    fn supports_file_handle_export(&self, _inode: &Arc<dyn Inode>) -> bool {
        true
    }

    fn is_inode_unlinked(&self, inode: &Arc<dyn Inode>) -> bool {
        if let Some(dir) = inode.as_any().downcast_ref::<BpfDirInode>() {
            return dir.unlinked.load(Ordering::Acquire);
        }
        if let Some(pinned) = inode.as_any().downcast_ref::<BpfPinnedInode>() {
            return pinned.unlinked.load(Ordering::Acquire);
        }
        false
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        Arc::clone(&self.root) as Arc<dyn Inode>
    }

    fn directory_parent(&self, inode: &Arc<dyn Inode>) -> Result<Option<DirectoryParent>, FsError> {
        let dir = inode
            .as_any()
            .downcast_ref::<BpfDirInode>()
            .ok_or(FsError::NotDir)?;
        let Some(ref parent) = dir.parent else {
            return Ok(None);
        };
        let Some(parent_arc) = parent.upgrade() else {
            return Ok(None);
        };
        Ok(Some(DirectoryParent {
            inode: parent_arc,
            name: crate::types::try_dirent_name(dir.name.as_str())?,
            attached: !dir.unlinked.load(Ordering::Acquire),
        }))
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        let dir = parent
            .as_any()
            .downcast_ref::<BpfDirInode>()
            .ok_or(FsError::NotDir)?;
        let map = dir.entries.read();
        map.get(name)
            .map(BpfEntry::as_inode)
            .ok_or(FsError::NotFound)
    }

    fn create(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        // Only directory creation (`mkdir`) is allowed via regular VFS syscalls;
        // regular pinned BPF objects are created via `bpf(BPF_OBJ_PIN)`.
        if !mode.is_dir() {
            return Err(FsError::PermDenied);
        }
        let dir = parent
            .as_any()
            .downcast_ref::<BpfDirInode>()
            .ok_or(FsError::NotDir)?;
        if dir.depth >= MAX_BPFFS_DEPTH {
            return Err(FsError::NoSpace);
        }
        let key = BpfEntryName::try_from_str(name)?;
        let name_copy =
            AdmittedString::try_from_str(HeapClass::Vfs, name).map_err(|_| FsError::NoMem)?;
        let ino = self
            .next_ino
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                cur.checked_add(1)
            })
            .map_err(|_| FsError::NoSpace)?;
        let child = alloc_arc_vfs(|charge| BpfDirInode {
            fs_id: self.fs_id,
            ino,
            depth: dir.depth + 1,
            parent: Some(Arc::downgrade(parent)),
            name: name_copy,
            dac: RwLock::new(DacMeta {
                perm: mode.perm,
                uid: context.uid,
                gid: context.gid,
            }),
            unlinked: AtomicBool::new(false),
            next_ino: Arc::clone(&self.next_ino),
            entries: RwLock::new(AdmittedMap::new(HeapClass::Vfs)),
            _heap_charge: charge,
        })?;
        let mut map = dir.entries.write();
        if map.contains_key(&key) {
            return Err(FsError::Exists);
        }
        if map.len() >= MAX_BPFFS_DIR_ENTRIES {
            return Err(FsError::NoSpace);
        }
        map.try_insert(key, BpfEntry::Dir(Arc::clone(&child)))
            .map_err(|_| FsError::NoMem)?;
        Ok(child as Arc<dyn Inode>)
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
            .downcast_ref::<BpfDirInode>()
            .ok_or(FsError::NotDir)?;
        let mut map = dir.entries.write();
        let entry = map.get(name).ok_or(FsError::NotFound)?;
        if expected_ino != 0 && entry.ino() != expected_ino {
            return Err(FsError::NotFound);
        }
        match (must_be_dir, entry) {
            (Some(true), BpfEntry::Pinned(_)) => return Err(FsError::NotDir),
            (Some(false), BpfEntry::Dir(_)) => return Err(FsError::IsDir),
            (_, BpfEntry::Dir(sub)) if !sub.entries.read().is_empty() => {
                return Err(FsError::NotEmpty)
            }
            _ => {}
        }
        let removed = map.remove(name);
        if let Some(ref entry) = removed {
            match entry {
                BpfEntry::Dir(sub) => sub.unlinked.store(true, Ordering::Release),
                BpfEntry::Pinned(pinned) => pinned.unlinked.store(true, Ordering::Release),
            }
        }
        drop(map);
        drop(removed);
        Ok(())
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
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::NotSupported)
    }

    fn symlink(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _target: &str,
        _context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        Err(FsError::NotSupported)
    }

    fn link(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _target: &Arc<dyn Inode>,
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::NotSupported)
    }

    fn sync(&self) -> Result<(), FsError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpffs_setattr_clears_setid_in_one_dac_update() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = BpfFs::try_new().unwrap();
        let guard = crate::topology::write();
        let ctx = guard.setup(41, 42);
        let dir = fs
            .create(&fs.root_inode(), "sub", FileMode::directory(0o7750), &ctx)
            .unwrap();
        assert_eq!(
            dir.dac_meta().unwrap(),
            DacMeta {
                perm: 0o7750,
                uid: 41,
                gid: 42
            }
        );
        dir.setattr(
            &SetAttr {
                uid: Some(99),
                gid: Some(100),
                clear_setid: true,
                ..SetAttr::default()
            },
            &ctx,
        )
        .unwrap();
        // Directories must preserve S_ISUID/S_ISGID on chown (`clear_setid`).
        let expected = DacMeta {
            perm: 0o7750,
            uid: 99,
            gid: 100,
        };
        assert_eq!(dir.dac_meta().unwrap(), expected);
        assert_eq!(dir.open_stat().unwrap().dac, expected);
        dir.setattr(
            &SetAttr {
                mode: Some(0o16755),
                clear_setid: true,
                ..SetAttr::default()
            },
            &ctx,
        )
        .unwrap();
        let st = dir.stat().unwrap();
        assert_eq!(
            (st.mode, st.uid, st.gid),
            (FileMode::directory(0o6755), 99, 100)
        );
        // Non-directory DacMeta::apply_setattr still strips S_ISUID/S_ISGID.
        let mut reg_dac = DacMeta {
            perm: 0o7750,
            uid: 41,
            gid: 42,
        };
        reg_dac.apply_setattr(
            &SetAttr {
                uid: Some(99),
                gid: Some(100),
                clear_setid: true,
                ..SetAttr::default()
            },
            false,
        );
        assert_eq!(
            reg_dac,
            DacMeta {
                perm: 0o1750,
                uid: 99,
                gid: 100
            }
        );
    }
}
