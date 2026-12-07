//! VirtIO-FS (`mount -t virtiofs <tag> <target>`) VFS Filesystem Driver.
//!
//! Resolves `tag` to a live registered [`drivers::virtio_fs::VirtioFsTransport`],
//! performs a real `FUSE_INIT` handshake over the transport, and fails closed
//! with `FsError::NoDevice` (`ENODEV`) when no live VirtIO-FS transport exists
//! for the requested tag (never fabricating an empty in-memory filesystem).

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicU64, Ordering};
use spin::Mutex;

use drivers::virtio_fs::{
    lookup_virtio_fs_transport, VirtioFsConfig, VirtioFsSession, VirtioFsTransport, FUSE_FSYNC,
    FUSE_FSYNCDIR, FUSE_INIT, FUSE_LOOKUP, FUSE_OPEN, FUSE_OPENDIR, FUSE_READ, FUSE_READDIR,
    FUSE_RELEASE, FUSE_RELEASEDIR, FUSE_SYNCFS, FUSE_WRITE,
};

use kernel_core::FileDescriptor;

use crate::topology::MutationContext;
use crate::traits::{FileSystem, Inode, PreparedFileHandle};
use crate::types::{
    try_dirent_name, DirEntry, FileMode, FileType, FsError, OpenFlags, Stat, TimeSpec,
};

/// Linux `FUSE_SUPER_MAGIC` (`0x6573_5546`, shared by `virtiofs`).
pub const VIRTIOFS_SUPER_MAGIC: u64 = 0x6573_5546;

const FUSE_ROOT_ID: u64 = 1;
const FOPEN_NONSEEKABLE: u32 = 1 << 2;
/// Maximum serialized FUSE frame size supported by the VirtIO-FS PCI bounce buffers (64 KiB).
const VIRTIOFS_MAX_FRAME_BYTES: usize = 65_536;
/// Max FUSE_READ payload leaving room for the 16-byte `FuseOutHeader`.
const VIRTIOFS_MAX_READ_CHUNK: usize = VIRTIOFS_MAX_FRAME_BYTES - 16;
/// Max FUSE_WRITE payload leaving room for 40-byte `FuseInHeader` + 40-byte `fuse_write_in`.
const VIRTIOFS_MAX_WRITE_CHUNK: usize = VIRTIOFS_MAX_FRAME_BYTES - 80;

#[inline]
fn caller_fuse_creds() -> (u32, u32, u32) {
    let (uid, gid) = kernel_core::process::current_host_euid_egid().unwrap_or((0, 0));
    let pid = kernel_core::current_pid().unwrap_or(0) as u32;
    (uid, gid, pid)
}

fn fuse_dtype_to_file_type(dtype: u32) -> FileType {
    match dtype {
        4 => FileType::Directory,
        2 => FileType::CharDevice,
        6 => FileType::BlockDevice,
        10 => FileType::Symlink,
        1 => FileType::Fifo,
        12 => FileType::Socket,
        _ => FileType::Regular,
    }
}

fn fuse_raw_mode_to_file_mode(raw_mode: u32) -> FileMode {
    let perm = (raw_mode & 0o7777) as u16;
    match raw_mode & 0o170000 {
        0o040000 => FileMode::directory(perm),
        0o120000 => FileMode::symlink(perm),
        0o020000 => FileMode::char_device(perm),
        0o060000 => FileMode::block_device(perm),
        0o010000 => FileMode::fifo(perm),
        0o140000 => FileMode::socket(perm),
        _ => FileMode::regular(perm),
    }
}

struct VirtioFsCore {
    session: Mutex<VirtioFsSession>,
    transport: Arc<dyn VirtioFsTransport>,
}

impl VirtioFsCore {
    // lint-fallible-fn: BOUNDED(FUSE wire header + bounded request/response chunk <= 64 KiB)
    fn round_trip_fuse(&self, opcode: u32, nodeid: u64, body: &[u8]) -> Result<Vec<u8>, FsError> {
        let (uid, gid, pid) = caller_fuse_creds();
        let (unique, req_frame) = {
            let mut sess = self.session.lock();
            sess.build_request(opcode, nodeid, uid, gid, pid, body)
                .map_err(|_| FsError::Busy)?
        };
        let resp_frame = match self.transport.submit_fuse_request(&req_frame) {
            Ok(frame) => frame,
            Err(()) => {
                self.session.lock().cancel_request(unique);
                return Err(FsError::Io);
            }
        };
        let mut sess = self.session.lock();
        let (out_hdr, out_body) = sess
            .complete_response_for(unique, &resp_frame)
            .map_err(|_| FsError::Io)?;
        if out_hdr.error != 0 {
            return Err(fuse_errno_to_fs_error(out_hdr.error));
        }
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(out_body.len())
            .map_err(|_| FsError::NoMem)?;
        payload.extend_from_slice(out_body);
        Ok(payload)
    }

    fn fuse_open_with_opcode(
        &self,
        opcode: u32,
        nodeid: u64,
        open_flags: u32,
    ) -> Result<(u64, u32), FsError> {
        let mut body = [0u8; 8];
        body[0..4].copy_from_slice(&open_flags.to_le_bytes());
        let resp = self.round_trip_fuse(opcode, nodeid, &body)?;
        if resp.len() < 16 {
            return Err(FsError::Io);
        }
        let fh = u64::from_le_bytes(resp[0..8].try_into().map_err(|_| FsError::Io)?);
        let resp_open_flags = u32::from_le_bytes(resp[8..12].try_into().map_err(|_| FsError::Io)?);
        Ok((fh, resp_open_flags))
    }

    fn fuse_release_with_opcode(&self, opcode: u32, nodeid: u64, fh: u64, open_flags: u32) {
        let mut body = [0u8; 24];
        body[0..8].copy_from_slice(&fh.to_le_bytes());
        body[8..12].copy_from_slice(&open_flags.to_le_bytes());
        let _ = self.round_trip_fuse(opcode, nodeid, &body);
    }

    fn fuse_fsync_with_opcode(&self, opcode: u32, nodeid: u64, fh: u64) -> Result<(), FsError> {
        let mut body = [0u8; 16];
        body[0..8].copy_from_slice(&fh.to_le_bytes());
        let _ = self.round_trip_fuse(opcode, nodeid, &body)?;
        Ok(())
    }

    fn fuse_read(
        &self,
        nodeid: u64,
        fh: u64,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, FsError> {
        if buf.is_empty() {
            return Ok(0);
        }
        let req_len = buf.len().min(VIRTIOFS_MAX_READ_CHUNK);
        let mut body = [0u8; 40];
        body[0..8].copy_from_slice(&fh.to_le_bytes());
        body[8..16].copy_from_slice(&offset.to_le_bytes());
        body[16..20].copy_from_slice(&(req_len as u32).to_le_bytes());
        let resp = self.round_trip_fuse(FUSE_READ, nodeid, &body)?;
        let n = resp.len().min(req_len);
        buf[..n].copy_from_slice(&resp[..n]);
        Ok(n)
    }

    // lint-fallible-fn: BOUNDED(FUSE_WRITE header + chunk <= negotiated max_write <= 65456)
    fn fuse_write(&self, nodeid: u64, fh: u64, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if data.is_empty() {
            return Ok(0);
        }
        let max_write =
            (self.session.lock().negotiated_max_write as usize).clamp(1, VIRTIOFS_MAX_WRITE_CHUNK);
        let req_len = data.len().min(max_write);
        let mut body = Vec::new();
        body.try_reserve_exact(40 + req_len)
            .map_err(|_| FsError::NoMem)?;
        let mut hdr = [0u8; 40];
        hdr[0..8].copy_from_slice(&fh.to_le_bytes());
        hdr[8..16].copy_from_slice(&offset.to_le_bytes());
        hdr[16..20].copy_from_slice(&(req_len as u32).to_le_bytes());
        body.extend_from_slice(&hdr);
        body.extend_from_slice(&data[..req_len]);
        let resp = self.round_trip_fuse(FUSE_WRITE, nodeid, &body)?;
        if resp.len() < 8 {
            return Err(FsError::Io);
        }
        let written = u32::from_le_bytes(resp[0..4].try_into().map_err(|_| FsError::Io)?) as usize;
        Ok(written.min(req_len))
    }

    /// Issue one `FUSE_READDIR` at `offset` and decode the first `struct fuse_dirent`.
    fn fuse_readdir_one(
        &self,
        nodeid: u64,
        fh: u64,
        offset: usize,
    ) -> Result<Option<(usize, DirEntry)>, FsError> {
        let mut body = [0u8; 40];
        body[0..8].copy_from_slice(&fh.to_le_bytes());
        body[8..16].copy_from_slice(&(offset as u64).to_le_bytes());
        body[16..20].copy_from_slice(&4096u32.to_le_bytes());
        let resp = self.round_trip_fuse(FUSE_READDIR, nodeid, &body)?;
        if resp.is_empty() {
            return Ok(None);
        }
        // struct fuse_dirent (24-byte header + name[namelen], padded to 8 bytes):
        //   0..8: ino (u64), 8..16: off (u64), 16..20: namelen (u32), 20..24: type (u32)
        if resp.len() < 24 {
            return Err(FsError::Io);
        }
        let ino = u64::from_le_bytes(resp[0..8].try_into().map_err(|_| FsError::Io)?);
        let next_off_u64 = u64::from_le_bytes(resp[8..16].try_into().map_err(|_| FsError::Io)?);
        let namelen =
            u32::from_le_bytes(resp[16..20].try_into().map_err(|_| FsError::Io)?) as usize;
        let dtype = u32::from_le_bytes(resp[20..24].try_into().map_err(|_| FsError::Io)?);
        if namelen == 0 || 24usize.saturating_add(namelen) > resp.len() {
            return Err(FsError::Io);
        }
        let name_str = core::str::from_utf8(&resp[24..24 + namelen]).map_err(|_| FsError::Io)?;
        let name = try_dirent_name(name_str)?;
        let next_off = usize::try_from(next_off_u64)
            .ok()
            .filter(|&n| n > offset)
            .unwrap_or_else(|| offset.saturating_add(1));
        Ok(Some((
            next_off,
            DirEntry {
                name,
                ino,
                file_type: fuse_dtype_to_file_type(dtype),
            },
        )))
    }
}

/// Mounted `virtiofs` filesystem instance bound to a live VirtIO-FS transport.
pub struct VirtioFs {
    fs_id: u64,
    core: Arc<VirtioFsCore>,
    root: Arc<VirtioFsInode>,
}

struct VirtioFsInode {
    core: Arc<VirtioFsCore>,
    fs_id: u64,
    nodeid: u64,
    uid: u32,
    gid: u32,
    mode: FileMode,
    size: AtomicU64,
}

impl Inode for VirtioFsInode {
    fn ino(&self) -> u64 {
        self.nodeid
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let now = TimeSpec::now();
        let size = self.size.load(Ordering::Relaxed);
        Ok(Stat {
            dev: self.fs_id,
            ino: self.nodeid,
            mode: self.mode,
            nlink: if self.mode.is_dir() { 2 } else { 1 },
            uid: self.uid,
            gid: self.gid,
            rdev: 0,
            size,
            blksize: 4096,
            blocks: size.div_ceil(512),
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
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        let raw_flags = flags.0;
        if self.mode.is_dir() {
            let (fh, resp_open_flags) =
                self.core
                    .fuse_open_with_opcode(FUSE_OPENDIR, self.nodeid, raw_flags)?;
            let seekable = (resp_open_flags & FOPEN_NONSEEKABLE) == 0;
            let opened = Arc::try_new(VirtioFsOpenDirInode {
                core: self.core.clone(),
                fs_id: self.fs_id,
                nodeid: self.nodeid,
                fh,
                open_flags: raw_flags,
                uid: self.uid,
                gid: self.gid,
                mode: self.mode,
                size: self.size.load(Ordering::Relaxed),
            })
            .map_err(|_| {
                self.core
                    .fuse_release_with_opcode(FUSE_RELEASEDIR, self.nodeid, fh, raw_flags);
                FsError::NoMem
            })?;
            let inode: Arc<dyn Inode> = opened;
            return Ok(prepared.finalize(inode, flags, seekable));
        }

        let (fh, resp_open_flags) =
            self.core
                .fuse_open_with_opcode(FUSE_OPEN, self.nodeid, raw_flags)?;
        let seekable = (resp_open_flags & FOPEN_NONSEEKABLE) == 0;
        let opened = Arc::try_new(VirtioFsOpenInode {
            core: self.core.clone(),
            fs_id: self.fs_id,
            nodeid: self.nodeid,
            fh,
            open_flags: raw_flags,
            uid: self.uid,
            gid: self.gid,
            mode: self.mode,
            size: AtomicU64::new(self.size.load(Ordering::Relaxed)),
        })
        .map_err(|_| {
            self.core
                .fuse_release_with_opcode(FUSE_RELEASE, self.nodeid, fh, raw_flags);
            FsError::NoMem
        })?;
        let inode: Arc<dyn Inode> = opened;
        Ok(prepared.finalize(inode, flags, seekable))
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if !self.mode.is_dir() {
            return Err(FsError::NotDir);
        }
        let (fh, _) =
            self.core
                .fuse_open_with_opcode(FUSE_OPENDIR, self.nodeid, OpenFlags::O_RDONLY)?;
        let res = self.core.fuse_readdir_one(self.nodeid, fh, offset);
        self.core
            .fuse_release_with_opcode(FUSE_RELEASEDIR, self.nodeid, fh, OpenFlags::O_RDONLY);
        res
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        if self.mode.is_dir() {
            return Err(FsError::IsDir);
        }
        let (fh, _) =
            self.core
                .fuse_open_with_opcode(FUSE_OPEN, self.nodeid, OpenFlags::O_RDONLY)?;
        let res = self.core.fuse_read(self.nodeid, fh, offset, buf);
        self.core
            .fuse_release_with_opcode(FUSE_RELEASE, self.nodeid, fh, OpenFlags::O_RDONLY);
        res
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if self.mode.is_dir() {
            return Err(FsError::IsDir);
        }
        let (fh, _) =
            self.core
                .fuse_open_with_opcode(FUSE_OPEN, self.nodeid, OpenFlags::O_WRONLY)?;
        let res = self.core.fuse_write(self.nodeid, fh, offset, data);
        self.core
            .fuse_release_with_opcode(FUSE_RELEASE, self.nodeid, fh, OpenFlags::O_WRONLY);
        if let Ok(written) = res {
            let new_end = offset.saturating_add(written as u64);
            let _ = self.size.fetch_max(new_end, Ordering::Relaxed);
        }
        res
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Per-open VirtIO-FS regular file handle holding a live FUSE `fh` released on `Drop`.
struct VirtioFsOpenInode {
    core: Arc<VirtioFsCore>,
    fs_id: u64,
    nodeid: u64,
    fh: u64,
    open_flags: u32,
    uid: u32,
    gid: u32,
    mode: FileMode,
    size: AtomicU64,
}

impl Drop for VirtioFsOpenInode {
    fn drop(&mut self) {
        self.core
            .fuse_release_with_opcode(FUSE_RELEASE, self.nodeid, self.fh, self.open_flags);
    }
}

impl Inode for VirtioFsOpenInode {
    fn ino(&self) -> u64 {
        self.nodeid
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let now = TimeSpec::now();
        let size = self.size.load(Ordering::Relaxed);
        Ok(Stat {
            dev: self.fs_id,
            ino: self.nodeid,
            mode: self.mode,
            nlink: 1,
            uid: self.uid,
            gid: self.gid,
            rdev: 0,
            size,
            blksize: 4096,
            blocks: size.div_ceil(512),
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
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn flush_buffered(&self) -> Result<(), FsError> {
        self.core
            .fuse_fsync_with_opcode(FUSE_FSYNC, self.nodeid, self.fh)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        self.core.fuse_read(self.nodeid, self.fh, offset, buf)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let written = self.core.fuse_write(self.nodeid, self.fh, offset, data)?;
        let new_end = offset.saturating_add(written as u64);
        let _ = self.size.fetch_max(new_end, Ordering::Relaxed);
        Ok(written)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Per-open VirtIO-FS directory handle holding a live FUSE directory `fh` released on `Drop`.
struct VirtioFsOpenDirInode {
    core: Arc<VirtioFsCore>,
    fs_id: u64,
    nodeid: u64,
    fh: u64,
    open_flags: u32,
    uid: u32,
    gid: u32,
    mode: FileMode,
    size: u64,
}

impl Drop for VirtioFsOpenDirInode {
    fn drop(&mut self) {
        self.core
            .fuse_release_with_opcode(FUSE_RELEASEDIR, self.nodeid, self.fh, self.open_flags);
    }
}

impl Inode for VirtioFsOpenDirInode {
    fn ino(&self) -> u64 {
        self.nodeid
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let now = TimeSpec::now();
        Ok(Stat {
            dev: self.fs_id,
            ino: self.nodeid,
            mode: self.mode,
            nlink: 2,
            uid: self.uid,
            gid: self.gid,
            rdev: 0,
            size: self.size,
            blksize: 4096,
            blocks: self.size.div_ceil(512),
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
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn flush_buffered(&self) -> Result<(), FsError> {
        match self
            .core
            .fuse_fsync_with_opcode(FUSE_FSYNCDIR, self.nodeid, self.fh)
        {
            Ok(()) | Err(FsError::NotSupported) => Ok(()),
            Err(e) => Err(e),
        }
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        self.core.fuse_readdir_one(self.nodeid, self.fh, offset)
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

fn fuse_errno_to_fs_error(err: i32) -> FsError {
    match -err {
        2 => FsError::NotFound,
        13 => FsError::PermDenied,
        17 => FsError::Exists,
        19 => FsError::NoDevice,
        20 => FsError::NotDir,
        21 => FsError::IsDir,
        22 => FsError::Invalid,
        28 => FsError::NoSpace,
        30 => FsError::ReadOnly,
        38 | 95 => FsError::NotSupported,
        _ => FsError::Io,
    }
}

impl VirtioFs {
    /// Mount a `virtiofs` filesystem identified by `tag`.
    ///
    /// Fails closed with `FsError::NoDevice` (`ENODEV`) when no live VirtIO-FS
    /// transport is registered for `tag`, or `FsError::Io` when the host does
    /// not complete the `FUSE_INIT` handshake.
    // lint-fallible-fn: BOUNDED(mount-time tag <= 36 bytes and single FUSE_INIT round-trip)
    pub fn try_new(tag: &str) -> Result<Arc<Self>, FsError> {
        if tag.is_empty() || tag.len() > 36 {
            return Err(FsError::Invalid);
        }
        let transport = lookup_virtio_fs_transport(tag).ok_or(FsError::NoDevice)?;
        let fs_id = crate::identity::allocate_fs_id()?;
        let mut owned_tag = String::new();
        owned_tag
            .try_reserve_exact(tag.len())
            .map_err(|_| FsError::NoMem)?;
        owned_tag.push_str(tag);

        let mut session = VirtioFsSession::new(VirtioFsConfig {
            tag: owned_tag,
            num_request_queues: transport.num_request_queues().max(1),
        });

        // Perform a real FUSE 7.31 handshake against the live VirtIO-FS transport.
        let mut init_body = [0u8; 16];
        init_body[0..4].copy_from_slice(&7u32.to_le_bytes()); // major
        init_body[4..8].copy_from_slice(&31u32.to_le_bytes()); // minor
        let (unique, req_frame) = session
            .build_request(FUSE_INIT, 0, 0, 0, 0, &init_body)
            .map_err(|_| FsError::Io)?;
        let resp_frame = match transport.submit_fuse_request(&req_frame) {
            Ok(frame) => frame,
            Err(()) => {
                session.cancel_request(unique);
                return Err(FsError::Io);
            }
        };
        let (out_hdr, out_body) = session
            .complete_response_for(unique, &resp_frame)
            .map_err(|_| FsError::Io)?;
        if out_hdr.error != 0 {
            return Err(fuse_errno_to_fs_error(out_hdr.error));
        }
        if out_body.len() < 8 {
            return Err(FsError::Io);
        }
        let host_major = u32::from_le_bytes([out_body[0], out_body[1], out_body[2], out_body[3]]);
        let host_minor = u32::from_le_bytes([out_body[4], out_body[5], out_body[6], out_body[7]]);
        if host_major != 7 {
            return Err(FsError::NotSupported);
        }
        session.negotiated_major = host_major;
        session.negotiated_minor = host_minor;
        // struct fuse_init_out: max_write is u32 at offset 16..20.
        if out_body.len() >= 20 {
            let host_max_write =
                u32::from_le_bytes([out_body[16], out_body[17], out_body[18], out_body[19]]);
            if host_max_write > 0 {
                session.negotiated_max_write =
                    host_max_write.clamp(4096, VIRTIOFS_MAX_WRITE_CHUNK as u32);
            }
        }

        let core = Arc::try_new(VirtioFsCore {
            session: Mutex::new(session),
            transport,
        })
        .map_err(|_| FsError::NoMem)?;

        let root = Arc::try_new(VirtioFsInode {
            core: core.clone(),
            fs_id,
            nodeid: FUSE_ROOT_ID,
            uid: 0,
            gid: 0,
            mode: FileMode::directory(0o755),
            size: AtomicU64::new(0),
        })
        .map_err(|_| FsError::NoMem)?;

        Arc::try_new(Self { fs_id, core, root }).map_err(|_| FsError::NoMem)
    }

    /// Return the configured VirtIO-FS mount tag.
    pub fn tag(&self) -> String {
        let sess = self.core.session.lock();
        let mut out = String::new();
        if out.try_reserve_exact(sess.config.tag.len()).is_ok() {
            out.push_str(&sess.config.tag);
        }
        out
    }

    fn round_trip_fuse(&self, opcode: u32, nodeid: u64, body: &[u8]) -> Result<Vec<u8>, FsError> {
        self.core.round_trip_fuse(opcode, nodeid, body)
    }
}

impl FileSystem for VirtioFs {
    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "virtiofs"
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        self.root.clone()
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        if name.is_empty() || name.len() > 255 {
            return Err(FsError::Invalid);
        }
        let mut req_name = [0u8; 256];
        req_name[..name.len()].copy_from_slice(name.as_bytes());
        req_name[name.len()] = 0; // NUL-terminated FUSE_LOOKUP name
        let body = self.round_trip_fuse(FUSE_LOOKUP, parent.ino(), &req_name[..=name.len()])?;
        // Linux struct fuse_entry_out (128 bytes):
        //   0..8:   nodeid (u64)
        //  40..128: struct fuse_attr (88 bytes):
        //           +8  (48..56):   size (u64)
        //           +60 (100..104): mode (u32)
        //           +68 (108..112): uid  (u32)
        //           +72 (112..116): gid  (u32)
        if body.len() < 128 {
            return Err(FsError::Io);
        }
        let nodeid = u64::from_le_bytes(body[0..8].try_into().map_err(|_| FsError::Io)?);
        let size = u64::from_le_bytes(body[48..56].try_into().map_err(|_| FsError::Io)?);
        let raw_mode = u32::from_le_bytes(body[100..104].try_into().map_err(|_| FsError::Io)?);
        let uid = u32::from_le_bytes(body[108..112].try_into().map_err(|_| FsError::Io)?);
        let gid = u32::from_le_bytes(body[112..116].try_into().map_err(|_| FsError::Io)?);
        let mode = fuse_raw_mode_to_file_mode(raw_mode);
        let inode = Arc::try_new(VirtioFsInode {
            core: self.core.clone(),
            fs_id: self.fs_id,
            nodeid,
            uid,
            gid,
            mode,
            size: AtomicU64::new(size),
        })
        .map_err(|_| FsError::NoMem)?;
        Ok(inode)
    }

    fn create(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _mode: FileMode,
        _ctx: &MutationContext,
    ) -> Result<Arc<dyn Inode>, FsError> {
        Err(FsError::NotSupported)
    }

    fn unlink(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _expected_ino: u64,
        _must_be_dir: Option<bool>,
        _ctx: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::NotSupported)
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
        Err(FsError::NotSupported)
    }

    fn sync(&self) -> Result<(), FsError> {
        // Issue filesystem-wide FUSE_SYNCFS (individual open files also issue
        // FUSE_FSYNC via `VirtioFsOpenInode::flush_buffered` on `fsync(2)`).
        let body = [0u8; 8];
        match self.round_trip_fuse(FUSE_SYNCFS, FUSE_ROOT_ID, &body) {
            Ok(_) | Err(FsError::NotSupported) => Ok(()),
            Err(e) => Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicBool;
    use drivers::virtio_fs::{
        register_virtio_fs_transport, unregister_virtio_fs_transport, FuseInHeader, FuseOutHeader,
    };

    struct MockFuseTransport {
        tag: &'static str,
        file_data: Mutex<Vec<u8>>,
        released_fhs: Mutex<Vec<u64>>,
        fsync_fhs: Mutex<Vec<u64>>,
        fail_next: AtomicBool,
    }

    impl VirtioFsTransport for MockFuseTransport {
        fn tag(&self) -> &str {
            self.tag
        }

        // lint-fallible-fn: BOUNDED(test mock FUSE reply)
        fn submit_fuse_request(&self, req_frame: &[u8]) -> Result<Vec<u8>, ()> {
            if self.fail_next.swap(false, Ordering::AcqRel) {
                return Err(());
            }
            let hdr = FuseInHeader::decode(req_frame).ok_or(())?;
            let req_body = &req_frame[40..];
            let mut out = Vec::new();
            match hdr.opcode {
                FUSE_INIT => {
                    let resp = FuseOutHeader {
                        len: 36,
                        error: 0,
                        unique: hdr.unique,
                    };
                    out.extend_from_slice(&resp.encode());
                    out.extend_from_slice(&7u32.to_le_bytes()); // major
                    out.extend_from_slice(&31u32.to_le_bytes()); // minor
                    out.extend_from_slice(&0u32.to_le_bytes()); // max_readahead
                    out.extend_from_slice(&0u32.to_le_bytes()); // flags
                    out.extend_from_slice(&8192u32.to_le_bytes()); // max_write
                }
                FUSE_LOOKUP => {
                    if req_body == b"hello.txt\0" {
                        let resp = FuseOutHeader {
                            len: 144,
                            error: 0,
                            unique: hdr.unique,
                        };
                        out.extend_from_slice(&resp.encode());
                        let mut entry = [0u8; 128];
                        entry[0..8].copy_from_slice(&42u64.to_le_bytes()); // nodeid
                        entry[48..56]
                            .copy_from_slice(&(self.file_data.lock().len() as u64).to_le_bytes()); // attr.size
                        entry[96..100].copy_from_slice(&999_999u32.to_le_bytes()); // attr.ctimensec
                        entry[100..104].copy_from_slice(&0o104644u32.to_le_bytes()); // attr.mode (setuid)
                        entry[108..112].copy_from_slice(&1000u32.to_le_bytes()); // attr.uid
                        entry[112..116].copy_from_slice(&1001u32.to_le_bytes()); // attr.gid
                        out.extend_from_slice(&entry);
                    } else if req_body == b"subdir\0" {
                        let resp = FuseOutHeader {
                            len: 144,
                            error: 0,
                            unique: hdr.unique,
                        };
                        out.extend_from_slice(&resp.encode());
                        let mut entry = [0u8; 128];
                        entry[0..8].copy_from_slice(&43u64.to_le_bytes());
                        entry[100..104].copy_from_slice(&0o040755u32.to_le_bytes()); // directory
                        entry[108..112].copy_from_slice(&500u32.to_le_bytes());
                        entry[112..116].copy_from_slice(&501u32.to_le_bytes());
                        out.extend_from_slice(&entry);
                    } else {
                        let resp = FuseOutHeader {
                            len: 16,
                            error: -2, // ENOENT
                            unique: hdr.unique,
                        };
                        out.extend_from_slice(&resp.encode());
                    }
                }
                FUSE_OPEN | FUSE_OPENDIR => {
                    let resp = FuseOutHeader {
                        len: 32,
                        error: 0,
                        unique: hdr.unique,
                    };
                    out.extend_from_slice(&resp.encode());
                    let mut open_out = [0u8; 16];
                    let fh = if hdr.opcode == FUSE_OPENDIR {
                        88u64
                    } else {
                        77u64
                    };
                    open_out[0..8].copy_from_slice(&fh.to_le_bytes());
                    out.extend_from_slice(&open_out);
                }
                FUSE_READ => {
                    let off = u64::from_le_bytes(req_body[8..16].try_into().unwrap()) as usize;
                    let size = u32::from_le_bytes(req_body[16..20].try_into().unwrap()) as usize;
                    let data = self.file_data.lock();
                    let slice = if off < data.len() {
                        &data[off..data.len().min(off + size)]
                    } else {
                        &[]
                    };
                    let resp = FuseOutHeader {
                        len: (16 + slice.len()) as u32,
                        error: 0,
                        unique: hdr.unique,
                    };
                    out.extend_from_slice(&resp.encode());
                    out.extend_from_slice(slice);
                }
                FUSE_READDIR => {
                    let off = u64::from_le_bytes(req_body[8..16].try_into().unwrap());
                    if off == 0 {
                        let name = b"hello.txt";
                        let padded = (24 + name.len() + 7) & !7;
                        let resp = FuseOutHeader {
                            len: (16 + padded) as u32,
                            error: 0,
                            unique: hdr.unique,
                        };
                        out.extend_from_slice(&resp.encode());
                        let mut de = [0u8; 40];
                        de[0..8].copy_from_slice(&42u64.to_le_bytes());
                        de[8..16].copy_from_slice(&1u64.to_le_bytes());
                        de[16..20].copy_from_slice(&(name.len() as u32).to_le_bytes());
                        de[20..24].copy_from_slice(&8u32.to_le_bytes()); // DT_REG
                        de[24..24 + name.len()].copy_from_slice(name);
                        out.extend_from_slice(&de[..padded]);
                    } else {
                        let resp = FuseOutHeader {
                            len: 16,
                            error: 0,
                            unique: hdr.unique,
                        };
                        out.extend_from_slice(&resp.encode());
                    }
                }
                FUSE_WRITE => {
                    let off = u64::from_le_bytes(req_body[8..16].try_into().unwrap()) as usize;
                    let size = u32::from_le_bytes(req_body[16..20].try_into().unwrap()) as usize;
                    let payload = &req_body[40..40 + size];
                    let mut data = self.file_data.lock();
                    if off + payload.len() > data.len() {
                        data.resize(off + payload.len(), 0);
                    }
                    data[off..off + payload.len()].copy_from_slice(payload);
                    let resp = FuseOutHeader {
                        len: 24,
                        error: 0,
                        unique: hdr.unique,
                    };
                    out.extend_from_slice(&resp.encode());
                    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                    out.extend_from_slice(&0u32.to_le_bytes());
                }
                FUSE_FSYNC | FUSE_FSYNCDIR => {
                    let fh = u64::from_le_bytes(req_body[0..8].try_into().unwrap());
                    self.fsync_fhs.lock().push(fh);
                    let resp = FuseOutHeader {
                        len: 16,
                        error: 0,
                        unique: hdr.unique,
                    };
                    out.extend_from_slice(&resp.encode());
                }
                FUSE_RELEASE | FUSE_RELEASEDIR => {
                    let fh = u64::from_le_bytes(req_body[0..8].try_into().unwrap());
                    self.released_fhs.lock().push(fh);
                    let resp = FuseOutHeader {
                        len: 16,
                        error: 0,
                        unique: hdr.unique,
                    };
                    out.extend_from_slice(&resp.encode());
                }
                _ => {
                    let resp = FuseOutHeader {
                        len: 16,
                        error: 0,
                        unique: hdr.unique,
                    };
                    out.extend_from_slice(&resp.encode());
                }
            }
            Ok(out)
        }
    }

    #[test]
    fn virtiofs_mount_lookup_and_fuse_session_init() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        // Fail closed when no live transport backs the requested tag.
        assert!(matches!(
            VirtioFs::try_new("missing"),
            Err(FsError::NoDevice)
        ));
        assert!(matches!(VirtioFs::try_new(""), Err(FsError::Invalid)));

        // Register a live transport and verify real FUSE_INIT + FUSE_LOOKUP + FUSE I/O round-trips.
        let mock = Arc::new(MockFuseTransport {
            tag: "hostshare",
            file_data: Mutex::new(b"hello virtiofs!".to_vec()),
            released_fhs: Mutex::new(Vec::new()),
            fsync_fhs: Mutex::new(Vec::new()),
            fail_next: AtomicBool::new(false),
        });
        register_virtio_fs_transport(mock.clone());
        let fs = VirtioFs::try_new("hostshare").expect("mount virtiofs with live transport");
        assert_eq!(fs.fs_type(), "virtiofs");
        assert_eq!(fs.tag(), "hostshare");
        assert_eq!(fs.core.session.lock().negotiated_major, 7);
        assert_eq!(fs.core.session.lock().negotiated_minor, 31);
        assert_eq!(fs.core.session.lock().negotiated_max_write, 8192);
        assert_eq!(fs.core.session.lock().in_flight_count(), 0);

        let root = fs.root_inode();
        // Verify failed round-trip releases its in-flight slot cleanly.
        mock.fail_next.store(true, Ordering::Release);
        assert!(matches!(fs.lookup(&root, "hello.txt"), Err(FsError::Io)));
        assert_eq!(fs.core.session.lock().in_flight_count(), 0);

        let file = fs.lookup(&root, "hello.txt").expect("FUSE_LOOKUP hit");
        assert_eq!(file.ino(), 42);
        let st = file.stat().unwrap();
        assert_eq!(st.size, 15);
        assert!(st.mode.is_file());
        assert_eq!(st.mode.perm, 0o4644);
        assert_eq!((st.uid, st.gid), (1000, 1001));

        let subdir = fs.lookup(&root, "subdir").expect("FUSE_LOOKUP subdir");
        let sub_st = subdir.stat().unwrap();
        assert!(sub_st.mode.is_dir());
        assert_eq!(sub_st.mode.perm, 0o755);
        assert_eq!((sub_st.uid, sub_st.gid), (500, 501));

        // Verify directory reading via FUSE_OPENDIR / FUSE_READDIR / FUSE_RELEASEDIR.
        let (next_off, de) = root.readdir(0).expect("readdir").expect("entry");
        assert_eq!(next_off, 1);
        assert_eq!(de.name.as_str(), "hello.txt");
        assert_eq!(de.ino, 42);
        assert!(root.readdir(next_off).expect("readdir eof").is_none());
        assert!(mock.released_fhs.lock().contains(&88));

        let mut buf = [0u8; 32];
        let n = file.read_at(0, &mut buf).expect("FUSE_READ");
        assert_eq!(&buf[..n], b"hello virtiofs!");
        assert_eq!(file.write_at(6, b"Nilix!!!").expect("FUSE_WRITE"), 8);
        let n2 = file.read_at(0, &mut buf).expect("FUSE_READ after write");
        assert_eq!(&buf[..n2], b"hello Nilix!!!!");
        assert!(mock.released_fhs.lock().contains(&77));
        assert!(matches!(fs.lookup(&root, "absent"), Err(FsError::NotFound)));

        unregister_virtio_fs_transport("hostshare");
        assert!(matches!(
            VirtioFs::try_new("hostshare"),
            Err(FsError::NoDevice)
        ));
    }
}
