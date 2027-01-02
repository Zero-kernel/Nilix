//! Initramfs (CPIO "newc") read-only filesystem
//!
//! - Parses an in-memory CPIO newc archive (070701 magic)
//! - Builds a tree of files, directories, and symlinks
//! - Implements FileSystem/Inode; all mutating ops return ReadOnly

use alloc::string::{String, ToString};
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::any::Any;
use core::convert::TryFrom;
use core::sync::atomic::{AtomicU64, Ordering};
use mm::fallible_map::FallibleOrderedMap;
use spin::RwLock;

use crate::topology::{Edge, Retirement};
use crate::traits::{FileSystem, Inode, PreparedFileHandle};
use crate::types::{DirEntry, FileMode, FileType, FsError, OpenFlags, SetAttr, Stat, TimeSpec};
use kernel_core::FileDescriptor;

/// CPIO "newc" magic number
const CPIO_MAGIC: &[u8; 6] = b"070701";
/// CPIO header length (fixed 110 bytes)
const CPIO_HEADER_LEN: usize = 110;
/// Start of generated inode numbers (for implicit directories)
const GENERATED_INO_START: u64 = 1 << 32;
/// Maximum per-file size from initramfs to prevent OOM during boot
const MAX_INITRAMFS_FILE_SIZE: usize = 64 * 1024 * 1024; // 64 MiB

/// Next generated inode number
static NEXT_GENERATED_INO: AtomicU64 = AtomicU64::new(GENERATED_INO_START);

// ============================================================================
// CPIO Header Parsing
// ============================================================================

/// Parsed CPIO header
#[derive(Debug, Clone, Copy)]
struct CpioHeader {
    ino: u64,
    mode: u32,
    uid: u32,
    gid: u32,
    nlink: u32,
    mtime: u32,
    filesize: u32,
    #[allow(dead_code)]
    devmajor: u32,
    #[allow(dead_code)]
    devminor: u32,
    #[allow(dead_code)]
    rdevmajor: u32,
    #[allow(dead_code)]
    rdevminor: u32,
    namesize: u32,
    #[allow(dead_code)]
    check: u32,
}

/// Parse an 8-character hex field
fn parse_hex_u32(field: &[u8]) -> Result<u32, FsError> {
    let s = core::str::from_utf8(field).map_err(|_| FsError::Invalid)?;
    u32::from_str_radix(s, 16).map_err(|_| FsError::Invalid)
}

/// Parse a CPIO newc header from raw bytes
fn parse_header(raw: &[u8]) -> Result<CpioHeader, FsError> {
    if raw.len() < CPIO_HEADER_LEN {
        return Err(FsError::Invalid);
    }
    if &raw[..6] != CPIO_MAGIC {
        return Err(FsError::Invalid);
    }

    let mut pos = 6;
    let mut next = |pos: &mut usize| -> Result<u32, FsError> {
        let end = *pos + 8;
        let val = parse_hex_u32(&raw[*pos..end])?;
        *pos = end;
        Ok(val)
    };

    Ok(CpioHeader {
        ino: next(&mut pos)? as u64,
        mode: next(&mut pos)?,
        uid: next(&mut pos)?,
        gid: next(&mut pos)?,
        nlink: next(&mut pos)?,
        mtime: next(&mut pos)?,
        filesize: next(&mut pos)?,
        devmajor: next(&mut pos)?,
        devminor: next(&mut pos)?,
        rdevmajor: next(&mut pos)?,
        rdevminor: next(&mut pos)?,
        namesize: next(&mut pos)?,
        check: next(&mut pos)?,
    })
}

/// Align offset to 4-byte boundary
fn align4(x: usize) -> usize {
    (x + 3) & !3
}

/// Convert CPIO mode to FileType
fn file_type_from_mode(mode: u32) -> Option<FileType> {
    match mode & 0o170000 {
        0o010000 => Some(FileType::Fifo),
        0o020000 => Some(FileType::CharDevice),
        0o040000 => Some(FileType::Directory),
        0o060000 => Some(FileType::BlockDevice),
        0o100000 => Some(FileType::Regular),
        0o120000 => Some(FileType::Symlink),
        0o140000 => Some(FileType::Socket),
        _ => None,
    }
}

/// Allocate a new generated inode number (R112-2: overflow-safe)
fn alloc_generated_ino() -> u64 {
    NEXT_GENERATED_INO
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_add(1))
        .expect("initramfs: NEXT_GENERATED_INO overflow")
}

// ============================================================================
// Initramfs Filesystem
// ============================================================================

/// In-memory initramfs loaded from a CPIO archive
pub struct Initramfs {
    fs_id: u64,
    root: Arc<InitramfsInode>,
}

impl Initramfs {
    /// Parse a CPIO "newc" archive from a memory buffer
    pub fn from_cpio(buf: &[u8]) -> Result<Arc<Self>, FsError> {
        // overflow-safe ID allocation
        let fs_id = crate::identity::allocate_fs_id()?;
        let now = TimeSpec::now();
        let retirement = Retirement::try_new(mm::HeapClass::Vfs)?;

        // Create root directory with a generated ino to avoid colliding with archive inodes
        let root = InitramfsInode::new_dir(
            fs_id,
            alloc_generated_ino(),
            FileMode::directory(0o755),
            2,
            0,
            0,
            now,
            &retirement,
        );

        // Track regular files by the full CPIO identity tuple. Inode numbers
        // are only unique within a device.
        // The hardlink-tracking map uses the allocation-fallible
        // FallibleOrderedMap (like ramfs) so a crafted/oversized CPIO archive returns NoSpace at
        // boot instead of aborting the kernel via handle_alloc_error. (File-data and inode
        // allocations on this path stay infallible — this closes the map-slot abort, not every
        // from_cpio OOM abort.)
        let mut regular_by_key: FallibleOrderedMap<(u32, u32, u64), Arc<InitramfsInode>> =
            FallibleOrderedMap::new();

        let mut offset = 0usize;

        while offset + CPIO_HEADER_LEN <= buf.len() {
            let header = parse_header(&buf[offset..offset + CPIO_HEADER_LEN])?;
            offset += CPIO_HEADER_LEN;

            let name_len = usize::try_from(header.namesize).map_err(|_| FsError::Invalid)?;
            let name_end = offset.checked_add(name_len).ok_or(FsError::Invalid)?;
            if name_len == 0 || name_end > buf.len() {
                return Err(FsError::Invalid);
            }

            let name_bytes = &buf[offset..name_end];
            offset = align4(name_end);

            // Strip trailing NUL and normalize path
            let trimmed = if let Some((&last, rest)) = name_bytes.split_last() {
                if last == 0 {
                    rest
                } else {
                    name_bytes
                }
            } else {
                name_bytes
            };
            let mut name = core::str::from_utf8(trimmed).map_err(|_| FsError::Invalid)?;

            // Strip leading "./" if present
            if let Some(stripped) = name.strip_prefix("./") {
                name = stripped;
            }
            let name = name.trim_matches('/');

            // Check for end-of-archive marker
            if name == "TRAILER!!!" {
                break;
            }

            // Skip empty or root entries
            if name.is_empty() || name == "." {
                offset = align4(offset);
                continue;
            }

            // Read file data
            let data_len = usize::try_from(header.filesize).map_err(|_| FsError::Invalid)?;
            // Reject files larger than MAX_INITRAMFS_FILE_SIZE to prevent OOM
            if data_len > MAX_INITRAMFS_FILE_SIZE {
                return Err(FsError::Invalid);
            }
            let data_end = offset.checked_add(data_len).ok_or(FsError::Invalid)?;
            if data_end > buf.len() {
                return Err(FsError::Invalid);
            }
            let data = &buf[offset..data_end];
            offset = align4(data_end);

            // Determine file type
            let file_type = file_type_from_mode(header.mode).ok_or(FsError::Invalid)?;

            // Only support regular files, directories, and symlinks
            if !matches!(
                file_type,
                FileType::Regular | FileType::Directory | FileType::Symlink
            ) {
                // Skip unsupported entry types (char/block devices, fifos, sockets)
                continue;
            }

            let mode = FileMode::new(file_type, (header.mode & 0o7777) as u16);
            let mtime = TimeSpec::new(header.mtime as i64, 0);
            let nlink = core::cmp::max(header.nlink, 1);

            // Every regular-file hardlink shares the exact inode Arc.
            // CPIO may place the sole data-bearing payload in any record, so install
            // later payloads into that object instead of replacing only the map entry.
            let inode = if file_type == FileType::Regular {
                let key = (header.devmajor, header.devminor, header.ino);
                if let Some(existing) = regular_by_key.get(&key).cloned() {
                    if !data.is_empty() {
                        existing.install_file_data(data, mtime)?;
                    }
                    existing
                } else {
                    let inode = InitramfsInode::new_file(
                        fs_id, header.ino, mode, nlink, header.uid, header.gid, mtime, data,
                    );
                    regular_by_key
                        .try_insert(key, inode.clone())
                        .map_err(|_| FsError::NoSpace)?;
                    inode
                }
            } else {
                match file_type {
                    FileType::Directory => InitramfsInode::new_dir(
                        fs_id,
                        header.ino,
                        mode,
                        core::cmp::max(nlink, 2),
                        header.uid,
                        header.gid,
                        mtime,
                        &retirement,
                    ),
                    FileType::Symlink => InitramfsInode::new_symlink(
                        fs_id, header.ino, mode, nlink, header.uid, header.gid, mtime, data,
                    ),
                    _ => unreachable!(),
                }
            };

            // Attach to directory tree
            attach_node(&root, name, inode)?;
        }

        Ok(Arc::new(Self { fs_id, root }))
    }

    /// Downcast a generic Inode to InitramfsInode
    fn downcast<'a>(&self, inode: &'a Arc<dyn Inode>) -> Result<&'a InitramfsInode, FsError> {
        inode
            .as_any()
            .downcast_ref::<InitramfsInode>()
            .ok_or(FsError::Invalid)
    }
}

impl FileSystem for Initramfs {
    /// RAM-backed and volatile; success says nothing about persistent media.
    fn sync(&self) -> Result<(), FsError> {
        Ok(())
    }

    fn supports_file_handle_export(&self, _inode: &Arc<dyn Inode>) -> bool {
        true
    }

    fn directory_parent(
        &self,
        inode: &Arc<dyn Inode>,
    ) -> Result<Option<crate::traits::DirectoryParent>, FsError> {
        let inode = self.downcast(inode)?;
        if !inode.is_dir() {
            return Err(FsError::NotDir);
        }
        if inode.ino == self.root.ino {
            return Ok(None);
        }
        let metadata = inode.parent.read();
        let (parent, name) = metadata.as_ref().ok_or(FsError::NotFound)?;
        let parent = parent.upgrade().ok_or(FsError::NotFound)?;
        Ok(Some(crate::traits::DirectoryParent {
            inode: parent,
            name: crate::types::try_dirent_name(name.as_str())?,
            attached: true,
        }))
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "initramfs"
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        self.root.clone()
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        let parent = self.downcast(parent)?;
        let child = parent.lookup_child(name)?;
        Ok(child)
    }

    fn create(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _mode: FileMode,
        _context: &crate::topology::MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        Err(FsError::ReadOnly)
    }

    fn unlink(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _expected_ino: u64,
        _must_be_dir: Option<bool>,
        _context: &crate::topology::MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    #[allow(clippy::too_many_arguments)]
    fn rename(
        &self,
        _old_parent: &Arc<dyn Inode>,
        _old_name: &str,
        _new_parent: &Arc<dyn Inode>,
        _new_name: &str,
        _noreplace: bool,
        _expected_src_ino: u64,
        _expected_dest_ino: Option<u64>,
        _context: &crate::topology::MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }
}

// ============================================================================
// Initramfs Inode
// ============================================================================

/// Inode metadata
struct NodeMeta {
    mode: FileMode,
    nlink: u32,
    uid: u32,
    gid: u32,
    size: u64,
    atime: TimeSpec,
    mtime: TimeSpec,
    ctime: TimeSpec,
}

/// Inode content type
enum NodeKind {
    Directory {
        children: RwLock<FallibleOrderedMap<String, Edge<InitramfsInode>>>,
    },
    File {
        /// Mutable only while the archive is being assembled. All hardlink
        /// directory entries share this inode and therefore this content slot.
        data: RwLock<Arc<[u8]>>,
    },
    Symlink {
        target: Arc<[u8]>,
    },
}

/// Initramfs inode
pub struct InitramfsInode {
    fs_id: u64,
    ino: u64,
    /// Inode number of the containing directory.  Published atomically when
    /// the node is attached so `readdir("..")` reports the real parent even
    /// for generated intermediate directories.
    parent_ino: AtomicU64,
    meta: RwLock<NodeMeta>,
    /// Sorted directory-name index used by getdents resume cookies.  Keeping
    /// an indexed side table avoids `BTreeMap::iter().nth(offset)` rescans on
    /// every call, while the map remains authoritative for lookup.
    readdir_order: RwLock<Vec<String>>,
    kind: NodeKind,
    self_weak: spin::Once<Weak<InitramfsInode>>,
    parent: RwLock<Option<(Weak<InitramfsInode>, mm::AdmittedString)>>,
    retirement: Option<Arc<Retirement<InitramfsInode>>>,
}

impl InitramfsInode {
    /// Create a new directory inode
    fn new_dir(
        fs_id: u64,
        ino: u64,
        mode: FileMode,
        nlink: u32,
        uid: u32,
        gid: u32,
        mtime: TimeSpec,
        retirement: &Arc<Retirement<InitramfsInode>>,
    ) -> Arc<Self> {
        // lint-fallible: INFALLIBLE-OK(boot CPIO unpack; boot-fatal on OOM by policy)
        let inode = Arc::new(Self {
            fs_id,
            ino,
            parent_ino: AtomicU64::new(ino),
            meta: RwLock::new(NodeMeta {
                mode,
                nlink,
                uid,
                gid,
                size: 0,
                atime: mtime,
                mtime,
                ctime: mtime,
            }),
            readdir_order: RwLock::new(Vec::new()),
            kind: NodeKind::Directory {
                children: RwLock::new(FallibleOrderedMap::new()),
            },
            self_weak: spin::Once::new(),
            parent: RwLock::new(None),
            retirement: Some(retirement.clone()),
        });
        inode.self_weak.call_once(|| Arc::downgrade(&inode));
        inode
    }

    /// Create a new regular file inode
    fn new_file(
        fs_id: u64,
        ino: u64,
        mode: FileMode,
        nlink: u32,
        uid: u32,
        gid: u32,
        mtime: TimeSpec,
        data: &[u8],
    ) -> Arc<Self> {
        // lint-fallible: INFALLIBLE-OK(boot CPIO unpack; boot-fatal on OOM by policy)
        let buf: Arc<[u8]> = data.to_vec().into();
        let size = buf.len() as u64;
        Arc::new(Self {
            fs_id,
            ino,
            parent_ino: AtomicU64::new(ino),
            meta: RwLock::new(NodeMeta {
                mode,
                nlink,
                uid,
                gid,
                size,
                atime: mtime,
                mtime,
                ctime: mtime,
            }),
            readdir_order: RwLock::new(Vec::new()),
            kind: NodeKind::File {
                data: RwLock::new(buf),
            },
            self_weak: spin::Once::new(),
            parent: RwLock::new(None),
            retirement: None,
        })
    }

    /// Install a later CPIO hardlink payload into the already
    /// attached inode. Conflicting non-empty payloads are a malformed archive.
    fn install_file_data(&self, bytes: &[u8], mtime: TimeSpec) -> Result<(), FsError> {
        // lint-fallible: INFALLIBLE-OK(boot CPIO unpack; boot-fatal on OOM by policy)
        let replacement: Arc<[u8]> = bytes.to_vec().into();
        match &self.kind {
            NodeKind::File { data } => {
                let mut current = data.write();
                if !current.is_empty() && current.as_ref() != bytes {
                    return Err(FsError::Invalid);
                }
                if current.is_empty() {
                    *current = replacement;
                    drop(current);
                    let mut meta = self.meta.write();
                    meta.size = bytes.len() as u64;
                    meta.mtime = mtime;
                    meta.ctime = mtime;
                }
                Ok(())
            }
            _ => Err(FsError::Invalid),
        }
    }

    /// Create a new symlink inode
    fn new_symlink(
        fs_id: u64,
        ino: u64,
        mode: FileMode,
        nlink: u32,
        uid: u32,
        gid: u32,
        mtime: TimeSpec,
        data: &[u8],
    ) -> Arc<Self> {
        // lint-fallible: INFALLIBLE-OK(boot CPIO unpack; boot-fatal on OOM by policy)
        let target: Arc<[u8]> = data.to_vec().into();
        let size = target.len() as u64;
        Arc::new(Self {
            fs_id,
            ino,
            parent_ino: AtomicU64::new(ino),
            meta: RwLock::new(NodeMeta {
                mode,
                nlink,
                uid,
                gid,
                size,
                atime: mtime,
                mtime,
                ctime: mtime,
            }),
            readdir_order: RwLock::new(Vec::new()),
            kind: NodeKind::Symlink { target },
            self_weak: spin::Once::new(),
            parent: RwLock::new(None),
            retirement: None,
        })
    }

    /// Look up a child by name
    fn lookup_child(&self, name: &str) -> Result<Arc<InitramfsInode>, FsError> {
        match &self.kind {
            NodeKind::Directory { children } => children
                .read()
                .get(name)
                .map(|edge| edge.target().clone())
                .ok_or(FsError::NotFound),
            _ => Err(FsError::NotDir),
        }
    }

    /// Insert a child entry
    fn insert_child(&self, name: &str, child: Arc<InitramfsInode>) -> Result<(), FsError> {
        if name.is_empty() || name.contains('/') {
            return Err(FsError::Invalid);
        }

        match &self.kind {
            NodeKind::Directory { children } => {
                child.parent_ino.store(self.ino, Ordering::Release);
                let metadata = if child.is_dir() {
                    Some((
                        self.self_weak.get().ok_or(FsError::NotDir)?.clone(),
                        mm::AdmittedString::try_from_str(mm::HeapClass::Vfs, name)
                            .map_err(|_| FsError::NoMem)?,
                    ))
                } else {
                    None
                };
                let edge = Edge::try_new(
                    child.clone(),
                    self.retirement.as_ref().ok_or(FsError::NotDir)?,
                )?;
                let mut order = self.readdir_order.write();
                if order.iter().any(|existing| existing == name) {
                    // Allow replacing existing entry for hardlink support.
                    return Ok(());
                }
                order.try_reserve(1).map_err(|_| FsError::NoSpace)?;
                let mut ordered_name = String::new();
                ordered_name
                    .try_reserve(name.len())
                    .map_err(|_| FsError::NoSpace)?;
                ordered_name.push_str(name);
                let mut guard = children.write();
                // Fallible key build + try_insert -> NoSpace (was an infallible
                // BTreeMap::insert that aborts the kernel on OOM).
                let mut key = String::new();
                key.try_reserve(name.len()).map_err(|_| FsError::NoSpace)?;
                key.push_str(name);
                guard.try_insert(key, edge).map_err(|_| FsError::NoSpace)?;
                *child.parent.write() = metadata;
                let position = order
                    .binary_search_by(|existing| existing.as_str().cmp(name))
                    .unwrap_or_else(|position| position);
                order.insert(position, ordered_name);
                Ok(())
            }
            _ => Err(FsError::NotDir),
        }
    }
}

/// Attach a node to the directory tree, creating intermediate directories as needed
fn attach_node(
    root: &Arc<InitramfsInode>,
    path: &str,
    node: Arc<InitramfsInode>,
) -> Result<(), FsError> {
    let mut current = root.clone();
    let mut components = path.split('/').filter(|c| !c.is_empty()).peekable();

    while let Some(segment) = components.next() {
        let is_last = components.peek().is_none();
        if is_last {
            return current.insert_child(segment, node);
        }

        // Navigate or create intermediate directory
        let next = match current.lookup_child(segment) {
            Ok(child) => child,
            Err(FsError::NotFound) => {
                // Create implicit directory
                let dir = InitramfsInode::new_dir(
                    current.fs_id,
                    alloc_generated_ino(),
                    FileMode::directory(0o755),
                    2,
                    0,
                    0,
                    TimeSpec::now(),
                    current.retirement.as_ref().ok_or(FsError::NotDir)?,
                );
                current.insert_child(segment, dir.clone())?;
                dir
            }
            Err(e) => return Err(e),
        };
        current = next;
    }

    Ok(())
}

impl Inode for InitramfsInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let meta = self.meta.read();
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: meta.mode,
            nlink: meta.nlink,
            uid: meta.uid,
            gid: meta.gid,
            rdev: 0,
            size: meta.size,
            blksize: 4096,
            blocks: (meta.size + 511) / 512,
            atime: meta.atime,
            mtime: meta.mtime,
            ctime: meta.ctime,
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let is_dir = matches!(&self.kind, NodeKind::Directory { .. });
        if is_dir && (flags.is_writable() || flags.is_truncate()) {
            return Err(FsError::IsDir);
        }
        if flags.is_writable() || flags.is_truncate() || flags.is_append() {
            return Err(FsError::ReadOnly);
        }

        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, !is_dir))
    }

    fn is_dir(&self) -> bool {
        matches!(&self.kind, NodeKind::Directory { .. })
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        match &self.kind {
            NodeKind::Directory { children } => {
                let order = self.readdir_order.read();

                // "." entry at offset 0
                if offset == 0 {
                    return Ok(Some((
                        1,
                        DirEntry {
                            // Fallible name construction (see types.rs).
                            name: crate::types::try_dirent_name(".")?,
                            ino: self.ino,
                            file_type: FileType::Directory,
                        },
                    )));
                }

                // ".." entry at offset 1
                if offset == 1 {
                    return Ok(Some((
                        2,
                        DirEntry {
                            name: crate::types::try_dirent_name("..")?,
                            ino: self.parent_ino.load(Ordering::Acquire),
                            file_type: FileType::Directory,
                        },
                    )));
                }

                // Real entries start at offset 2
                let real_offset = offset - 2;
                if let Some(name) = order.get(real_offset) {
                    let guard = children.read();
                    let Some(child) = guard.get(name) else {
                        return Err(FsError::Invalid);
                    };
                    let ft = match &child.kind {
                        NodeKind::Directory { .. } => FileType::Directory,
                        NodeKind::File { .. } => FileType::Regular,
                        NodeKind::Symlink { .. } => FileType::Symlink,
                    };
                    return Ok(Some((
                        offset + 1,
                        DirEntry {
                            // Fallible name copy (was String::clone).
                            name: crate::types::try_dirent_name(name)?,
                            ino: child.ino,
                            file_type: ft,
                        },
                    )));
                }

                Ok(None)
            }
            _ => Err(FsError::NotDir),
        }
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        match &self.kind {
            NodeKind::File { data } => {
                let data = data.read();
                let start = usize::try_from(offset).map_err(|_| FsError::Invalid)?;
                if start >= data.len() {
                    return Ok(0);
                }
                let to_copy = core::cmp::min(buf.len(), data.len() - start);
                buf[..to_copy].copy_from_slice(&data[start..start + to_copy]);
                Ok(to_copy)
            }
            NodeKind::Symlink { target } => {
                let start = usize::try_from(offset).map_err(|_| FsError::Invalid)?;
                if start >= target.len() {
                    return Ok(0);
                }
                let to_copy = core::cmp::min(buf.len(), target.len() - start);
                buf[..to_copy].copy_from_slice(&target[start..start + to_copy]);
                Ok(to_copy)
            }
            NodeKind::Directory { .. } => Err(FsError::IsDir),
        }
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::ReadOnly)
    }

    fn truncate(&self, _len: u64) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Write a full byte slice into an inode at offset 0.
fn write_full_inode(inode: &Arc<dyn Inode>, data: &[u8]) -> Result<(), FsError> {
    let mut written = 0usize;
    while written < data.len() {
        let n = inode.write_at(written as u64, &data[written..])?;
        if n == 0 {
            return Err(FsError::Io);
        }
        written += n;
    }
    Ok(())
}

/// Extract a CPIO `newc` (`070701`) archive directly into a writable [`RamFs`]
/// (analogous to Linux `populate_rootfs()`).
///
/// Existing mount-point directories (such as `/dev`, `/proc`, `/sys`, `/mnt`)
/// are preserved in place; regular files, directories, symlinks, and multi-link
/// regular-file hardlinks are created with their archive permission bits.
/// Returns the number of extracted entries.
pub fn extract_into_ramfs(buf: &[u8], target: &Arc<crate::ramfs::RamFs>) -> Result<usize, FsError> {
    let topology = crate::topology::write();
    let setup = topology.setup(0, 0);
    let root = target.root_inode();

    let mut regular_by_key: FallibleOrderedMap<(u32, u32, u64), Arc<dyn Inode>> =
        FallibleOrderedMap::new();
    let mut offset = 0usize;
    let mut extracted = 0usize;
    let mut saw_trailer = false;

    while offset + CPIO_HEADER_LEN <= buf.len() {
        let header = parse_header(&buf[offset..offset + CPIO_HEADER_LEN])?;
        offset += CPIO_HEADER_LEN;

        let name_len = usize::try_from(header.namesize).map_err(|_| FsError::Invalid)?;
        let name_end = offset.checked_add(name_len).ok_or(FsError::Invalid)?;
        if name_len == 0 || name_end > buf.len() {
            return Err(FsError::Invalid);
        }

        let name_bytes = &buf[offset..name_end];
        offset = align4(name_end);

        let nul_pos = name_bytes
            .iter()
            .position(|&b| b == 0)
            .ok_or(FsError::Invalid)?;
        if name_bytes[nul_pos + 1..].iter().any(|&b| b != 0) {
            return Err(FsError::Invalid);
        }
        let trimmed = &name_bytes[..nul_pos];
        let mut name = core::str::from_utf8(trimmed).map_err(|_| FsError::Invalid)?;
        while let Some(stripped) = name.strip_prefix("./") {
            name = stripped;
        }
        let name = name.trim_matches('/');

        if name == "TRAILER!!!" {
            saw_trailer = true;
            break;
        }

        let data_len = usize::try_from(header.filesize).map_err(|_| FsError::Invalid)?;
        if data_len > MAX_INITRAMFS_FILE_SIZE {
            return Err(FsError::Invalid);
        }
        let data_end = offset.checked_add(data_len).ok_or(FsError::Invalid)?;
        if data_end > buf.len() {
            return Err(FsError::Invalid);
        }
        let data = &buf[offset..data_end];
        offset = align4(data_end);

        if name.is_empty() || name == "." {
            continue;
        }

        let file_type = file_type_from_mode(header.mode).ok_or(FsError::Invalid)?;
        if !matches!(
            file_type,
            FileType::Regular | FileType::Directory | FileType::Symlink
        ) {
            continue;
        }

        // Split and validate path components; reject `..` traversal.
        let mut components: Vec<&str> = Vec::new();
        for comp in name.split('/') {
            if comp.is_empty() || comp == "." {
                continue;
            }
            if comp == ".." {
                return Err(FsError::Invalid);
            }
            components.try_reserve(1).map_err(|_| FsError::NoMem)?;
            components.push(comp);
        }
        if components.is_empty() {
            continue;
        }

        // Ensure all parent directories exist.
        let mut parent = root.clone();
        for &dir_name in &components[..components.len() - 1] {
            parent = match target.lookup(&parent, dir_name) {
                Ok(existing) => {
                    if !existing.stat()?.mode.is_dir() {
                        return Err(FsError::NotDir);
                    }
                    existing
                }
                Err(FsError::NotFound) => {
                    target.create(&parent, dir_name, FileMode::directory(0o755), &setup)?
                }
                Err(e) => return Err(e),
            };
        }

        let leaf = components[components.len() - 1];
        let perm = (header.mode & 0o7777) as u16;
        let is_preexisting_mount_dir =
            components.len() == 1 && matches!(leaf, "dev" | "proc" | "sys" | "mnt");
        let entry_attr = SetAttr {
            mode: Some(perm),
            uid: Some(header.uid),
            gid: Some(header.gid),
            mtime: Some(TimeSpec::new(header.mtime as i64, 0)),
            ..Default::default()
        };
        let owner_setup = topology.setup(header.uid, header.gid);

        match file_type {
            FileType::Directory => match target.lookup(&parent, leaf) {
                Ok(existing) => {
                    if !existing.stat()?.mode.is_dir() {
                        return Err(FsError::Exists);
                    }
                    if !is_preexisting_mount_dir {
                        existing.setattr(&entry_attr, &owner_setup)?;
                    }
                }
                Err(FsError::NotFound) => {
                    let dir =
                        target.create(&parent, leaf, FileMode::directory(perm), &owner_setup)?;
                    dir.setattr(&entry_attr, &owner_setup)?;
                    extracted += 1;
                }
                Err(e) => return Err(e),
            },
            FileType::Regular => {
                if let Ok(existing) = target.lookup(&parent, leaf) {
                    if existing.stat()?.mode.is_dir() {
                        return Err(FsError::IsDir);
                    }
                    target.unlink(&parent, leaf, existing.ino(), Some(false), &setup)?;
                }
                let key = (header.devmajor, header.devminor, header.ino);
                if header.nlink > 1 {
                    if let Some(existing) = regular_by_key.get(&key).cloned() {
                        target.link(&parent, leaf, &existing, &owner_setup)?;
                        if !data.is_empty() {
                            write_full_inode(&existing, data)?;
                        }
                        existing.setattr(&entry_attr, &owner_setup)?;
                        extracted += 1;
                        continue;
                    }
                }
                let inode = target.create(&parent, leaf, FileMode::regular(perm), &owner_setup)?;
                if !data.is_empty() {
                    write_full_inode(&inode, data)?;
                }
                inode.setattr(&entry_attr, &owner_setup)?;
                if header.nlink > 1 {
                    regular_by_key
                        .try_insert(key, inode)
                        .map_err(|_| FsError::NoSpace)?;
                }
                extracted += 1;
            }
            FileType::Symlink => {
                if let Ok(existing) = target.lookup(&parent, leaf) {
                    if existing.stat()?.mode.is_dir() {
                        return Err(FsError::IsDir);
                    }
                    target.unlink(&parent, leaf, existing.ino(), Some(false), &setup)?;
                }
                let link_target = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
                if link_target.is_empty() {
                    return Err(FsError::Invalid);
                }
                let _ = target.symlink(&parent, leaf, link_target, &owner_setup)?;
                extracted += 1;
            }
            _ => {}
        }
    }

    if !saw_trailer {
        return Err(FsError::Invalid);
    }

    crate::cache::invalidate_fs(target.fs_id());
    Ok(extracted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ramfs::RamFs;
    use alloc::format;

    // lint-fallible-fn: INFALLIBLE-OK(test fixture builder)
    fn append_cpio_entry(
        out: &mut Vec<u8>,
        ino: u32,
        mode: u32,
        nlink: u32,
        name: &str,
        data: &[u8],
    ) {
        let name_with_nul = name.len() + 1;
        let hdr = format!(
            "070701{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}",
            ino,
            mode,
            0u32,
            0u32,
            nlink,
            0u32,
            data.len(),
            0u32,
            0u32,
            0u32,
            0u32,
            name_with_nul,
            0u32
        );
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(name.as_bytes());
        out.push(0);
        while out.len() % 4 != 0 {
            out.push(0);
        }
        out.extend_from_slice(data);
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }

    #[test]
    fn issue_910_read_only_directory_open_and_readdir() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut archive = Vec::new();
        append_cpio_entry(&mut archive, 1, 0o040755, 2, "sbin", &[]);
        append_cpio_entry(&mut archive, 2, 0o100755, 1, "sbin/init", b"init");
        append_cpio_entry(&mut archive, 0, 0, 1, "TRAILER!!!", &[]);
        let fs = Initramfs::from_cpio(&archive).unwrap();
        let root = fs.root_inode();
        let dir = fs.lookup(&root, "sbin").unwrap();
        let open = |flags| {
            dir.clone().open(
                OpenFlags::new(flags),
                PreparedFileHandle::try_new()
                    .unwrap()
                    .bind_filesystem(fs.clone()),
            )
        };
        for flags in [OpenFlags::O_RDONLY, OpenFlags::O_DIRECTORY] {
            let fd = open(flags).unwrap();
            let handle = fd
                .as_any()
                .downcast_ref::<crate::traits::FileHandle>()
                .unwrap();
            assert!(!handle.seekable);
            assert!(handle.flags().allows_readdir());
            let mut offset = 0;
            for (name, ino) in [(".", dir.ino()), ("..", root.ino()), ("init", 2)] {
                let (next, entry) = handle.inode.readdir(offset).unwrap().unwrap();
                assert_eq!((entry.name.as_str(), entry.ino), (name, ino));
                offset = next;
            }
            assert!(handle.inode.readdir(offset).unwrap().is_none());
        }
        for flags in [OpenFlags::O_WRONLY, OpenFlags::O_RDWR, OpenFlags::O_TRUNC] {
            assert_eq!(open(flags).err(), Some(FsError::IsDir));
        }
        assert_eq!(open(OpenFlags::O_APPEND).err(), Some(FsError::ReadOnly));
    }

    #[test]
    fn extract_into_ramfs_populates_files_dirs_symlinks_and_rejects_dotdot() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        let ramfs = RamFs::try_new().expect("ramfs");
        {
            let topology = crate::topology::write();
            let setup = topology.setup(0, 0);
            ramfs
                .create(
                    &ramfs.root_inode(),
                    "dev",
                    FileMode::directory(0o755),
                    &setup,
                )
                .expect("preexisting dev dir");
        }

        let mut archive = Vec::new();
        append_cpio_entry(&mut archive, 1, 0o040755, 2, "dev", &[]);
        append_cpio_entry(&mut archive, 2, 0o040755, 2, "sbin", &[]);
        append_cpio_entry(&mut archive, 3, 0o100755, 1, "sbin/init", b"#!/bin/sh\n");
        append_cpio_entry(&mut archive, 4, 0o120777, 1, "init", b"sbin/init");
        append_cpio_entry(&mut archive, 5, 0o100644, 2, "etc/a.conf", &[]);
        append_cpio_entry(&mut archive, 5, 0o100644, 2, "etc/b.conf", b"ok=1\n");
        append_cpio_entry(&mut archive, 0, 0, 1, "TRAILER!!!", &[]);

        let count = extract_into_ramfs(&archive, &ramfs).expect("extract_into_ramfs");
        assert!(count >= 5);

        let root = ramfs.root_inode();
        let sbin = ramfs.lookup(&root, "sbin").expect("sbin");
        let init_bin = ramfs.lookup(&sbin, "init").expect("sbin/init");
        assert_eq!(init_bin.stat().unwrap().mode.perm, 0o755);
        let mut buf = [0u8; 16];
        let n = init_bin.read_at(0, &mut buf).expect("read");
        assert_eq!(&buf[..n], b"#!/bin/sh\n");

        let link = ramfs.lookup(&root, "init").expect("init symlink");
        assert!(link.is_symlink());

        let etc = ramfs.lookup(&root, "etc").expect("etc");
        let a = ramfs.lookup(&etc, "a.conf").expect("a.conf");
        let b = ramfs.lookup(&etc, "b.conf").expect("b.conf");
        assert_eq!(a.ino(), b.ino(), "hardlinked CPIO files must share inode");
        let n = a.read_at(0, &mut buf).expect("read hardlink");
        assert_eq!(&buf[..n], b"ok=1\n");

        // Reject path traversal outside root.
        let mut bad = Vec::new();
        append_cpio_entry(&mut bad, 9, 0o100644, 1, "../escape", b"nope");
        append_cpio_entry(&mut bad, 0, 0, 1, "TRAILER!!!", &[]);
        assert_eq!(extract_into_ramfs(&bad, &ramfs), Err(FsError::Invalid));

        // Reject truncated archive missing TRAILER!!! (including partial header tail).
        let mut trunc = Vec::new();
        append_cpio_entry(&mut trunc, 10, 0o100644, 1, "etc/partial", b"abc");
        trunc.extend_from_slice(b"070701");
        assert_eq!(extract_into_ramfs(&trunc, &ramfs), Err(FsError::Invalid));

        // Accept multi-NUL padded CPIO name field (Linux initramfs alignment rule).
        let mut nul_padded = Vec::new();
        append_cpio_entry(&mut nul_padded, 11, 0o100644, 1, "etc/padded\0", b"ok");
        append_cpio_entry(&mut nul_padded, 0, 0, 1, "TRAILER!!!", &[]);
        assert_eq!(extract_into_ramfs(&nul_padded, &ramfs), Ok(1));
        assert!(ramfs.lookup(&etc, "padded").is_ok());
    }
}
