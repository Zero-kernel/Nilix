//! VirtIO-FS (`mount -t virtiofs <tag> <target>`) VFS Filesystem Driver.
//!
//! Resolves `tag` to a live registered [`drivers::virtio_fs::VirtioFsTransport`],
//! performs a real `FUSE_INIT` handshake over the transport, and fails closed
//! with `FsError::NoDevice` (`ENODEV`) when no live VirtIO-FS transport exists
//! for the requested tag (never fabricating an empty in-memory filesystem).

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use mm::{try_reserve_heap, AdmittedVec, HeapCharge, HeapClass};
use spin::{Mutex, RwLock};

use drivers::virtio_fs::{
    lookup_virtio_fs_transport, VirtioFsConfig, VirtioFsSession, VirtioFsTransport, FUSE_FSYNC,
    FUSE_FSYNCDIR, FUSE_GETATTR, FUSE_INIT, FUSE_LOOKUP, FUSE_OPEN, FUSE_OPENDIR, FUSE_READ,
    FUSE_READDIR, FUSE_READLINK, FUSE_RELEASE, FUSE_RELEASEDIR, FUSE_SETATTR, FUSE_SYNCFS,
    FUSE_WRITE,
};

use kernel_core::FileDescriptor;

use crate::topology::MutationContext;
use crate::traits::{
    DirReadCycleState, DirectoryParent, FileSystem, Inode, OpaqueCookieCycleDetector,
    PreparedFileHandle,
};
use crate::types::{
    alloc_arc_vfs, try_dirent_name, DirEntry, FileMode, FileType, FsError, OpenFlags, Stat,
};

/// Linux `FUSE_SUPER_MAGIC` (`0x6573_5546`, shared by `virtiofs`).
pub const VIRTIOFS_SUPER_MAGIC: u64 = 0x6573_5546;

const FUSE_ROOT_ID: u64 = 1;
const FOPEN_NONSEEKABLE: u32 = 1 << 2;
/// Linux `<linux/fuse.h>`: `FOPEN_CACHE_DIR = (1 << 3)` permits retaining
/// unread directory batch entries across separate `getdents` syscalls.
const FOPEN_CACHE_DIR: u32 = 1 << 3;
const FUSE_GETATTR_FH: u32 = 1 << 0;
const FATTR_SIZE: u32 = 1 << 3;
/// Linux `<linux/fuse.h>`: `FATTR_FH = (1 << 6)` (bit 7 is `FATTR_ATIME_NOW`).
const FATTR_FH: u32 = 1 << 6;
/// Maximum serialized FUSE frame size supported by the VirtIO-FS PCI bounce buffers (64 KiB).
const VIRTIOFS_MAX_FRAME_BYTES: usize = 65_536;
/// Max FUSE_READ payload leaving room for the 16-byte `FuseOutHeader`.
const VIRTIOFS_MAX_READ_CHUNK: usize = VIRTIOFS_MAX_FRAME_BYTES - 16;
/// Max FUSE_WRITE payload leaving room for 40-byte `FuseInHeader` + 40-byte `fuse_write_in`.
const VIRTIOFS_MAX_WRITE_CHUNK: usize = VIRTIOFS_MAX_FRAME_BYTES - 80;

#[inline]
fn caller_fuse_creds() -> (u32, u32, u32) {
    crate::traits::current_dir_caller_ids()
}

#[inline]
fn monotonic_now_ns() -> u64 {
    kernel_core::current_timestamp_ms().saturating_mul(1_000_000)
}

#[inline]
fn compute_valid_until_ns(valid_sec: u64, valid_nsec: u32) -> u64 {
    if valid_sec == 0 && valid_nsec == 0 {
        return 0;
    }
    let delta = valid_sec
        .saturating_mul(1_000_000_000)
        .saturating_add(valid_nsec as u64);
    monotonic_now_ns().saturating_add(delta).max(1)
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

/// A digital search tree keyed by the low bits of the FUSE node ID. Each
/// descent consumes one more bit, so even adversarial IDs require at most
/// 65 probes. Entries never own a strong reference to their node.
#[derive(Default)]
struct NodeIndex {
    root: Option<NodeLink>,
    #[cfg(test)]
    probes: usize,
}

// Field order keeps the allocation charged until after deallocation.
struct NodeLink {
    entry: Box<NodeEntry>,
    _charge: HeapCharge,
}

struct NodeEntry {
    nodeid: u64,
    state: Weak<VirtioFsNodeState>,
    children: [Option<NodeLink>; 2],
}

impl NodeIndex {
    /// Return the matching entry or the vacant link at which to publish it.
    fn slot(&mut self, nodeid: u64) -> &mut Option<NodeLink> {
        let mut link = &mut self.root;
        let mut bits = nodeid;
        loop {
            #[cfg(test)]
            {
                self.probes = self.probes.checked_add(1).unwrap();
            }
            if link
                .as_ref()
                .is_some_and(|link| link.entry.nodeid == nodeid)
            {
                return link;
            }
            let Some(child) = link else { return link };
            link = &mut child.entry.children[(bits & 1) as usize];
            bits >>= 1;
        }
    }

    fn retire(&mut self, node: &VirtioFsNodeState) -> Option<NodeLink> {
        let slot = self.slot(node.nodeid);
        // A lookup can replace an expired Weak before its destructor gets
        // this lock. Never unlink that newer incarnation of the same ID.
        if !core::ptr::eq(slot.as_ref()?.entry.state.as_ptr(), node) {
            return None;
        }
        let mut retired = slot.take()?;
        // Any descendant leaf shares the prefix of this slot. Promote one
        // without changing the depth of either remaining subtree.
        let mut children = &mut retired.entry.children;
        #[cfg(test)]
        let mut extra = 0usize;
        while let Some(link) = children.iter_mut().find(|link| link.is_some()) {
            #[cfg(test)]
            {
                extra = extra.checked_add(1).unwrap();
            }
            if link.as_ref()?.entry.children.iter().all(Option::is_none) {
                let mut leaf = link.take()?;
                core::mem::swap(&mut leaf.entry.children, &mut retired.entry.children);
                *slot = Some(leaf);
                break;
            }
            children = &mut link.as_mut()?.entry.children;
        }
        #[cfg(test)]
        {
            self.probes = self.probes.checked_add(extra).unwrap();
        }
        Some(retired)
    }
}

impl Drop for NodeIndex {
    fn drop(&mut self) {
        // Live nodes pin the core through retire(), so the last core normally
        // sees an empty index. Even a detached, populated index must not drop
        // a chain of boxes recursively on the kernel stack. Rotate left
        // children to the root until it has only a right child, then pop it.
        while let Some(mut root) = self.root.take() {
            if let Some(mut left) = root.entry.children[0].take() {
                root.entry.children[0] = left.entry.children[1].take();
                left.entry.children[1] = Some(root);
                self.root = Some(left);
            } else {
                self.root = root.entry.children[1].take();
            }
        }
    }
}

struct VirtioFsCore {
    session: Mutex<VirtioFsSession>,
    transport: Arc<dyn VirtioFsTransport>,
    nodes: Mutex<NodeIndex>,
    /// Monotonic mutation epoch bumped on local write/truncate operations so
    /// delayed `FUSE_LOOKUP` responses cannot overwrite newer cached attributes.
    attr_write_epoch: AtomicU64,
}

impl VirtioFsCore {
    // lint-fallible-fn: BOUNDED(FUSE wire header + bounded request/response chunk <= 64 KiB)
    fn round_trip_fuse(&self, opcode: u32, nodeid: u64, body: &[u8]) -> Result<Vec<u8>, FsError> {
        self.round_trip_fuse_as(opcode, nodeid, caller_fuse_creds(), body)
    }

    // lint-fallible-fn: BOUNDED(FUSE wire header + bounded request/response chunk <= 64 KiB)
    fn round_trip_fuse_as(
        &self,
        opcode: u32,
        nodeid: u64,
        (uid, gid, pid): (u32, u32, u32),
        body: &[u8],
    ) -> Result<Vec<u8>, FsError> {
        let (unique, req_frame) = {
            let mut sess = self.session.lock();
            sess.build_request(opcode, nodeid, uid, gid, pid, body)
                .map_err(|_| FsError::Busy)?
        };
        let mut resp_frame = match self.transport.submit_fuse_request(&req_frame) {
            Ok(frame) => frame,
            Err(()) => {
                self.session.lock().cancel_request(unique);
                return Err(FsError::Io);
            }
        };
        let body_len = {
            let mut sess = self.session.lock();
            let (out_hdr, out_body) = sess
                .complete_response_for(unique, &resp_frame)
                .map_err(|_| FsError::Io)?;
            if out_hdr.error != 0 {
                return Err(fuse_errno_to_fs_error(out_hdr.error));
            }
            out_body.len()
        };
        // Strip the 16-byte `fuse_out_header` in-place inside the owned transport
        // buffer with ZERO post-reply allocation so state-changing ops (`FUSE_OPEN`,
        // `FUSE_LOOKUP`) can never OOM after the daemon already succeeded.
        resp_frame.drain(..16);
        resp_frame.truncate(body_len);
        Ok(resp_frame)
    }

    fn send_forget_raw(&self, nodeid: u64, nlookup: u64) {
        if nodeid == 0 || nlookup == 0 {
            return;
        }
        let creds = caller_fuse_creds();
        let header =
            self.session
                .lock()
                .detached_header(drivers::virtio_fs::FUSE_FORGET, nodeid, creds, 48);
        let mut frame = [0u8; 48];
        frame[..40].copy_from_slice(&header.encode());
        frame[40..].copy_from_slice(&nlookup.to_le_bytes());
        let _ = self.transport.submit_fuse_forget(&frame);
    }

    fn send_forget(&self, nodeid: u64, nlookup: u64) {
        if nodeid == FUSE_ROOT_ID {
            return;
        }
        self.send_forget_raw(nodeid, nlookup);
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
        let creds = caller_fuse_creds();
        let header = self
            .session
            .lock()
            .detached_header(opcode, nodeid, creds, 64);
        let mut frame = [0u8; 64];
        frame[..40].copy_from_slice(&header.encode());
        frame[40..48].copy_from_slice(&fh.to_le_bytes());
        frame[48..52].copy_from_slice(&open_flags.to_le_bytes());
        let _ = self.transport.submit_fuse_release(&frame);
    }

    fn fuse_fsync_with_opcode(&self, opcode: u32, nodeid: u64, fh: u64) -> Result<(), FsError> {
        let mut body = [0u8; 16];
        body[0..8].copy_from_slice(&fh.to_le_bytes());
        let _ = self.round_trip_fuse(opcode, nodeid, &body)?;
        Ok(())
    }

    fn fuse_getattr(&self, nodeid: u64, fh: Option<u64>) -> Result<FuseAttrDecoded, FsError> {
        // struct fuse_getattr_in (16 bytes): getattr_flags(u32), dummy(u32), fh(u64)
        let mut body = [0u8; 16];
        if let Some(handle) = fh {
            body[0..4].copy_from_slice(&FUSE_GETATTR_FH.to_le_bytes());
            body[8..16].copy_from_slice(&handle.to_le_bytes());
        }
        let resp = self.round_trip_fuse(FUSE_GETATTR, nodeid, &body)?;
        // struct fuse_attr_out (104 bytes):
        //   0..8:   attr_valid (u64)
        //   8..12:  attr_valid_nsec (u32)
        //  16..104: struct fuse_attr (88 bytes)
        decode_fuse_attr_out(&resp)
    }

    fn fuse_setattr_size(
        &self,
        nodeid: u64,
        fh: Option<u64>,
        size: u64,
    ) -> Result<Option<FuseAttrDecoded>, FsError> {
        // struct fuse_setattr_in (88 bytes):
        //   0..4:  valid (u32)
        //   8..16: fh (u64)
        //  16..24: size (u64)
        let mut body = [0u8; 88];
        let mut valid = FATTR_SIZE;
        if let Some(handle) = fh {
            valid |= FATTR_FH;
            body[8..16].copy_from_slice(&handle.to_le_bytes());
        }
        body[0..4].copy_from_slice(&valid.to_le_bytes());
        body[16..24].copy_from_slice(&size.to_le_bytes());
        let resp = self.round_trip_fuse(FUSE_SETATTR, nodeid, &body)?;
        if resp.is_empty() {
            Ok(None)
        } else {
            decode_fuse_attr_out(&resp).map(Some)
        }
    }

    fn fuse_readlink(&self, nodeid: u64, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let resp = self.round_trip_fuse(FUSE_READLINK, nodeid, &[])?;
        let off = usize::try_from(offset).unwrap_or(usize::MAX);
        if off >= resp.len() || buf.is_empty() {
            return Ok(0);
        }
        let n = (resp.len() - off).min(buf.len());
        buf[..n].copy_from_slice(&resp[off..off + n]);
        Ok(n)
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
        let resp = self.fuse_readdir_raw_as(nodeid, fh, offset, caller_fuse_creds())?;
        let Some(validated) = (!resp.is_empty())
            .then(|| validate_virtiofs_dirent_batch(offset, &resp))
            .transpose()?
            .flatten()
        else {
            return Ok(None);
        };
        let name_str =
            core::str::from_utf8(&resp[validated.first_name_start..validated.first_name_end])
                .map_err(|_| FsError::Io)?;
        let name = try_dirent_name(name_str)?;
        Ok(Some((
            validated.first_next,
            DirEntry {
                name,
                ino: validated.first_ino,
                file_type: validated.first_type,
            },
        )))
    }

    /// Issue one 4 KiB `FUSE_READDIR` at `offset` using the caller's exact
    /// pre-captured `(uid, gid, pid)` tuple and return the raw reply payload.
    fn fuse_readdir_raw_as(
        &self,
        nodeid: u64,
        fh: u64,
        offset: usize,
        creds: (u32, u32, u32),
    ) -> Result<Vec<u8>, FsError> {
        let mut body = [0u8; 40];
        body[0..8].copy_from_slice(&fh.to_le_bytes());
        body[8..16].copy_from_slice(&(offset as u64).to_le_bytes());
        body[16..20].copy_from_slice(&(VIRTIOFS_READDIR_BATCH_BYTES as u32).to_le_bytes());
        let resp = self.round_trip_fuse_as(FUSE_READDIR, nodeid, creds, &body)?;
        if resp.len() > VIRTIOFS_READDIR_BATCH_BYTES {
            return Err(FsError::Io);
        }
        Ok(resp)
    }
}

const VIRTIOFS_READDIR_BATCH_BYTES: usize = 4096;
const VIRTIOFS_READDIR_MAX_BATCH_ENTRIES: usize = VIRTIOFS_READDIR_BATCH_BYTES / 32;

struct ValidatedVirtioBatch {
    valid_bytes: usize,
    first_end_pos: usize,
    first_next: usize,
    first_ino: u64,
    first_type: FileType,
    first_name_start: usize,
    first_name_end: usize,
}

/// Validate every `struct fuse_dirent` record structurally in a VirtIO-FS
/// `FUSE_READDIR` reply with zero heap allocations, rejecting names containing
/// `'/'`, NUL, or > 255 bytes and preserving any non-zero non-repeating opaque
/// FUSE cookie. UTF-8 decoding is deferred to per-record consumption so a
/// later unrepresentable sibling never invalidates an earlier valid prefix.
fn validate_virtiofs_dirent_batch(
    start_offset: usize,
    resp: &[u8],
) -> Result<Option<ValidatedVirtioBatch>, FsError> {
    const FUSE_DIRENT_HDR: usize = 24;
    const MAX_NAME_LEN: usize = 255;

    let mut pos = 0usize;
    let mut cur_offset = start_offset;
    let mut next_offsets = [0usize; VIRTIOFS_READDIR_MAX_BATCH_ENTRIES];
    let mut next_count = 0usize;
    let mut first_end_pos = 0usize;
    let mut first_next = 0usize;
    let mut first_ino = 0u64;
    let mut first_type = FileType::Regular;
    let mut first_name_start = 0usize;
    let mut first_name_end = 0usize;

    while pos < resp.len() {
        let remaining = resp.len() - pos;
        if remaining < FUSE_DIRENT_HDR {
            if next_count == 0 {
                return Err(FsError::Io);
            }
            break;
        }
        let rec = &resp[pos..];
        let ino = u64::from_le_bytes(rec[0..8].try_into().map_err(|_| FsError::Io)?);
        let next_off_u64 = u64::from_le_bytes(rec[8..16].try_into().map_err(|_| FsError::Io)?);
        let namelen = u32::from_le_bytes(rec[16..20].try_into().map_err(|_| FsError::Io)?) as usize;
        let dtype = u32::from_le_bytes(rec[20..24].try_into().map_err(|_| FsError::Io)?);
        let padded = FUSE_DIRENT_HDR
            .checked_add(namelen)
            .and_then(|end| end.checked_add(7))
            .map(|end| end & !7);
        if namelen == 0 || namelen > MAX_NAME_LEN || padded.is_none_or(|step| step > remaining) {
            if next_count == 0 {
                return Err(FsError::Io);
            }
            break;
        }
        let step = padded.unwrap();
        let name_bytes = &rec[FUSE_DIRENT_HDR..FUSE_DIRENT_HDR + namelen];
        if name_bytes.contains(&0) || name_bytes.contains(&b'/') {
            if next_count == 0 {
                return Err(FsError::Io);
            }
            break;
        }
        let Ok(next_off) = usize::try_from(next_off_u64) else {
            if next_count == 0 {
                return Err(FsError::Io);
            }
            break;
        };
        if next_off == 0
            || next_off == start_offset
            || next_off == cur_offset
            || next_offsets[..next_count].contains(&next_off)
            || next_count >= VIRTIOFS_READDIR_MAX_BATCH_ENTRIES
        {
            if next_count == 0 {
                return Err(FsError::Io);
            }
            break;
        }
        next_offsets[next_count] = next_off;
        if next_count == 0 {
            first_end_pos = pos + step;
            first_next = next_off;
            first_ino = ino;
            first_type = fuse_dtype_to_file_type(dtype);
            first_name_start = pos + FUSE_DIRENT_HDR;
            first_name_end = first_name_start + namelen;
        }
        next_count += 1;
        pos += step;
        cur_offset = next_off;
    }

    if next_count == 0 {
        return Ok(None);
    }
    Ok(Some(ValidatedVirtioBatch {
        valid_bytes: pos,
        first_end_pos,
        first_next,
        first_ino,
        first_type,
        first_name_start,
        first_name_end,
    }))
}

fn decode_validated_virtiofs_dirent_at(
    buf: &[u8],
    pos: usize,
) -> Result<Option<(usize, usize, DirEntry)>, FsError> {
    const FUSE_DIRENT_HDR: usize = 24;
    if pos >= buf.len() {
        return Ok(None);
    }
    let remaining = buf.len() - pos;
    if remaining < FUSE_DIRENT_HDR {
        return Ok(None);
    }
    let rec = &buf[pos..];
    let ino = u64::from_le_bytes(rec[0..8].try_into().map_err(|_| FsError::Io)?);
    let next_off_u64 = u64::from_le_bytes(rec[8..16].try_into().map_err(|_| FsError::Io)?);
    let namelen = u32::from_le_bytes(rec[16..20].try_into().map_err(|_| FsError::Io)?) as usize;
    let dtype = u32::from_le_bytes(rec[20..24].try_into().map_err(|_| FsError::Io)?);
    let name_end = FUSE_DIRENT_HDR + namelen;
    if name_end > remaining {
        return Err(FsError::Io);
    }
    let name_str =
        core::str::from_utf8(&rec[FUSE_DIRENT_HDR..name_end]).map_err(|_| FsError::Io)?;
    let name = try_dirent_name(name_str)?;
    let next_off = usize::try_from(next_off_u64).map_err(|_| FsError::Io)?;
    let padded = (FUSE_DIRENT_HDR + namelen + 7) & !7;
    let next_pos = pos + padded.min(remaining);
    Ok(Some((
        next_pos,
        next_off,
        DirEntry {
            name,
            ino,
            file_type: fuse_dtype_to_file_type(dtype),
        },
    )))
}

struct VirtioFsDirReadCache {
    /// Heap-admitted (`HeapClass::Vfs`) raw validated `FUSE_READDIR` reply
    /// buffer (<= 4 KiB). Replaced with an empty `AdmittedVec` on seek,
    /// `offset == 0`, or EOF so retained capacity drops to 0 immediately.
    raw_reply: AdmittedVec<u8>,
    batch_start_offset: usize,
    cursor_pos: usize,
    cursor_offset: usize,
    /// Caller `(uid, gid, pid)` that populated `raw_reply` so a different
    /// caller sharing the open directory description cannot bypass daemon-side
    /// credential checks via cached entries.
    cached_caller: Option<(u32, u32, u32)>,
    /// Monotonic invalidation generation bumped on every cache mutation or
    /// reset so an in-flight `FUSE_READDIR` reply never repopulates stale cache
    /// state after a concurrent seek, rewind, or newer batch publication.
    generation: u64,
    /// Committed cross-call Brent cycle detector state updated atomically with
    /// the descriptor's file offset by `getdents`/`getdents64` and reset only
    /// on explicit seek/rewind (`on_dir_seek`).
    cycle_state: DirReadCycleState,
}

impl VirtioFsDirReadCache {
    const fn new() -> Self {
        Self {
            raw_reply: AdmittedVec::new(HeapClass::Vfs),
            batch_start_offset: 0,
            cursor_pos: 0,
            cursor_offset: 0,
            cached_caller: None,
            generation: 0,
            cycle_state: DirReadCycleState::new(),
        }
    }

    /// Release only the cached raw reply (e.g. on EOF or `offset == 0`) while
    /// preserving committed cross-call cycle history until an explicit seek.
    #[must_use]
    fn clear_reply(&mut self) -> AdmittedVec<u8> {
        self.generation = self.generation.wrapping_add(1);
        let old = core::mem::replace(&mut self.raw_reply, AdmittedVec::new(HeapClass::Vfs));
        self.batch_start_offset = 0;
        self.cursor_pos = 0;
        self.cursor_offset = 0;
        self.cached_caller = None;
        old
    }

    #[must_use]
    fn reset(&mut self) -> AdmittedVec<u8> {
        let old = self.clear_reply();
        self.cycle_state = DirReadCycleState::new();
        old
    }

    fn lookup(
        &mut self,
        offset: usize,
        caller: (u32, u32, u32),
    ) -> Option<Result<Option<(usize, DirEntry)>, FsError>> {
        if self.cached_caller != Some(caller) || self.raw_reply.is_empty() {
            return None;
        }
        let decoded = {
            let buf = self.raw_reply.as_slice();
            if self.cursor_pos < buf.len() && self.cursor_offset == offset {
                decode_validated_virtiofs_dirent_at(buf, self.cursor_pos)
            } else {
                const FUSE_DIRENT_HDR: usize = 24;
                let mut pos = 0usize;
                let mut cur_off = self.batch_start_offset;
                let mut found = Ok(None);
                while pos < buf.len() {
                    let remaining = buf.len() - pos;
                    if remaining < FUSE_DIRENT_HDR {
                        break;
                    }
                    if cur_off == offset {
                        found = decode_validated_virtiofs_dirent_at(buf, pos);
                        break;
                    }
                    let rec = &buf[pos..];
                    let Ok(next_raw) = rec[8..16].try_into() else {
                        break;
                    };
                    let Ok(next_off) = usize::try_from(u64::from_le_bytes(next_raw)) else {
                        break;
                    };
                    let Ok(name_raw) = rec[16..20].try_into() else {
                        break;
                    };
                    let namelen = u32::from_le_bytes(name_raw) as usize;
                    let padded = (FUSE_DIRENT_HDR + namelen + 7) & !7;
                    pos += padded.min(remaining);
                    cur_off = next_off;
                }
                found
            }
        };
        match decoded {
            Ok(Some((next_pos, next_off, entry))) => {
                self.generation = self.generation.wrapping_add(1);
                self.cursor_pos = next_pos;
                self.cursor_offset = next_off;
                Some(Ok(Some((next_off, entry))))
            }
            Ok(None) => None,
            Err(e) => Some(Err(e)),
        }
    }
}

#[derive(Clone)]
struct FuseAttrDecoded {
    stat: Stat,
    valid_until_ns: u64,
}

/// VirtIO-FS requires a complete 88-byte fuse_attr. Share FUSE's strict
/// S_IFMT validation, device number and block-size decoding.
fn decode_fuse_attr_slice(
    attr_slice: &[u8],
    attr_valid: u64,
    attr_valid_nsec: u32,
) -> Result<FuseAttrDecoded, FsError> {
    if attr_slice.len() < 88 {
        return Err(FsError::Io);
    }
    Ok(FuseAttrDecoded {
        stat: crate::fuse::parse_fuse_attr(0, 0, attr_slice)?,
        valid_until_ns: compute_valid_until_ns(attr_valid, attr_valid_nsec),
    })
}

fn decode_fuse_attr_out(resp: &[u8]) -> Result<FuseAttrDecoded, FsError> {
    if resp.len() < 104 {
        return Err(FsError::Io);
    }
    let attr_valid = u64::from_le_bytes(resp[0..8].try_into().map_err(|_| FsError::Io)?);
    let attr_valid_nsec = u32::from_le_bytes(resp[8..12].try_into().map_err(|_| FsError::Io)?);
    decode_fuse_attr_slice(&resp[16..104], attr_valid, attr_valid_nsec)
}

/// Shared per-node state across lookup inodes and all open handles for a FUSE `nodeid`.
///
/// Tracks `nlookup` across lookups and emits `FUSE_FORGET` when the final reference
/// to a non-root node drops, preventing host `virtiofsd` inode table leaks.
struct VirtioFsNodeState {
    core: Arc<VirtioFsCore>,
    fs_id: u64,
    nodeid: u64,
    file_type: FileType,
    // Publish the complete response and its expiry in a single critical section.
    attrs: RwLock<Option<FuseAttrDecoded>>,
    /// Monotonic per-node attribute mutation generation. Bumped before and on
    /// completion of every mutating operation (`write_at`, `truncate`) so an
    /// in-flight `FUSE_GETATTR` started before the mutation cannot overwrite
    /// newer cached attributes or regress `st.size`.
    attr_gen: AtomicU64,
    nlookup: AtomicU64,
    /// Per-inode sleepable lock serializing concurrent `O_APPEND`
    /// `stat() + rlimit_clamp + write_at()` sequences across threads.
    append_lock: crate::traits::SleepableInodeLock,
}

impl VirtioFsNodeState {
    #[inline]
    fn bump_attr_gen(&self) -> u64 {
        // Monotonic 64-bit generation counter (cannot wrap in practical uptime).
        // lint-fetch-add: allow
        let next = self.attr_gen.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        // lint-fetch-add: allow
        self.core.attr_write_epoch.fetch_add(1, Ordering::AcqRel);
        next
    }

    fn apply_attrs(&self, attr: FuseAttrDecoded) -> Result<(), FsError> {
        if attr.stat.mode.file_type != self.file_type {
            return Err(FsError::Io);
        }
        *self.attrs.write() = Some(attr);
        Ok(())
    }

    fn apply_attrs_if_gen(
        &self,
        expected_gen: u64,
        attr: FuseAttrDecoded,
    ) -> Result<bool, FsError> {
        if attr.stat.mode.file_type != self.file_type {
            return Err(FsError::Io);
        }
        let mut guard = self.attrs.write();
        if self.attr_gen.load(Ordering::Acquire) != expected_gen {
            return Ok(false);
        }
        *guard = Some(attr);
        Ok(true)
    }

    fn apply_attrs_if_epoch(
        &self,
        expected_epoch: u64,
        attr: FuseAttrDecoded,
    ) -> Result<(), FsError> {
        if attr.stat.mode.file_type != self.file_type {
            return Err(FsError::Io);
        }
        let mut guard = self.attrs.write();
        if self.core.attr_write_epoch.load(Ordering::Acquire) == expected_epoch {
            *guard = Some(attr);
        }
        Ok(())
    }

    fn stat_with_fh(&self, fh: Option<u64>) -> Result<Stat, FsError> {
        let mut stat = None;
        for _ in 0..3 {
            let now = monotonic_now_ns();
            if let Some(cached) = self
                .attrs
                .read()
                .as_ref()
                .filter(|attr| now < attr.valid_until_ns)
                .map(|attr| attr.stat.clone())
            {
                stat = Some(cached);
                break;
            }
            // No spin guard may span the transport round trip. Snapshot
            // `attr_gen` before issuing `FUSE_GETATTR` so a concurrent write or
            // truncate invalidates any stale response instead of regressing size.
            let gen_before = self.attr_gen.load(Ordering::Acquire);
            let refreshed = self.core.fuse_getattr(self.nodeid, fh)?;
            let refreshed_stat = refreshed.stat.clone();
            if self.apply_attrs_if_gen(gen_before, refreshed)? {
                stat = Some(refreshed_stat);
                break;
            }
            // A concurrent mutation advanced `attr_gen` while `FUSE_GETATTR`
            // was in flight; never cache the stale response. Prefer any fresher
            // cached stat (extended by the writer) or retry `FUSE_GETATTR`.
            let now_after = monotonic_now_ns();
            if let Some(fresher) = self
                .attrs
                .read()
                .as_ref()
                .filter(|attr| now_after < attr.valid_until_ns)
                .map(|attr| attr.stat.clone())
            {
                stat = Some(fresher);
                break;
            }
        }
        let mut stat = match stat {
            Some(s) => s,
            None => {
                // Concurrent mutations kept advancing across retries; issue one
                // final uncached read without overwriting the newer cache.
                let refreshed = self.core.fuse_getattr(self.nodeid, fh)?;
                if refreshed.stat.mode.file_type != self.file_type {
                    return Err(FsError::Io);
                }
                refreshed.stat
            }
        };
        // The VFS identity is the mount and nodeid, never the backend's st_ino.
        stat.dev = self.fs_id;
        stat.ino = self.nodeid;
        Ok(stat)
    }

    fn invalidate_attrs(&self) {
        let mut guard = self.attrs.write();
        self.bump_attr_gen();
        *guard = None;
    }

    fn finish_write_size(&self, expected_gen: u64, end: u64) {
        let mut guard = self.attrs.write();
        let raced = self.attr_gen.load(Ordering::Acquire) != expected_gen;
        self.bump_attr_gen();
        if raced {
            *guard = None;
        } else if let Some(attr) = guard.as_mut() {
            attr.stat.size = attr.stat.size.max(end);
        }
    }

    fn truncate_with_fh(&self, fh: Option<u64>, len: u64) -> Result<(), FsError> {
        if self.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let gen_req = self.bump_attr_gen();
        match self.core.fuse_setattr_size(self.nodeid, fh, len) {
            Ok(Some(attr)) => {
                if attr.stat.mode.file_type != self.file_type {
                    self.invalidate_attrs();
                    return Err(FsError::Io);
                }
                let mut guard = self.attrs.write();
                let raced = self.attr_gen.load(Ordering::Acquire) != gen_req;
                self.bump_attr_gen();
                if raced {
                    *guard = None;
                } else {
                    *guard = Some(attr);
                }
                Ok(())
            }
            Ok(None) => {
                self.invalidate_attrs();
                Ok(())
            }
            Err(err) => {
                self.invalidate_attrs();
                Err(err)
            }
        }
    }
}

impl Drop for VirtioFsNodeState {
    fn drop(&mut self) {
        if self.nodeid == FUSE_ROOT_ID {
            return;
        }
        // Only a published node owns the accumulated host lookup count.
        let n = self.nlookup.swap(0, Ordering::AcqRel);
        if n != 0 {
            let retired = self.core.nodes.lock().retire(self);
            drop(retired);
            self.core.send_forget(self.nodeid, n);
        }
    }
}

/// Mounted `virtiofs` filesystem instance bound to a live VirtIO-FS transport.
pub struct VirtioFs {
    fs_id: u64,
    core: Arc<VirtioFsCore>,
    root: Arc<VirtioFsInode>,
}

struct VirtioFsInode {
    node: Arc<VirtioFsNodeState>,
    _heap_charge: HeapCharge,
}

impl Inode for VirtioFsInode {
    fn ino(&self) -> u64 {
        self.node.nodeid
    }

    fn fs_id(&self) -> u64 {
        self.node.fs_id
    }

    fn is_dir(&self) -> bool {
        self.node.file_type == FileType::Directory
    }

    fn is_file(&self) -> bool {
        self.node.file_type == FileType::Regular
    }

    fn is_symlink(&self) -> bool {
        self.node.file_type == FileType::Symlink
    }

    fn stat(&self) -> Result<Stat, FsError> {
        self.node.stat_with_fh(None)
    }

    fn truncate(&self, len: u64) -> Result<(), FsError> {
        self.node.truncate_with_fh(None, len)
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
        let node = Arc::clone(&self.node);
        let persistent: Arc<dyn Inode> = self;
        open_virtiofs_node(&node, Some(persistent), flags, prepared)
    }

    fn open_dir_scan(&self, pin: &Arc<dyn Inode>) -> Result<Arc<dyn Inode>, FsError> {
        if !self.is_dir() {
            return Err(FsError::NotDir);
        }
        let opened = alloc_arc_vfs(|charge| VirtioFsOpenDirInode {
            node: Arc::clone(&self.node),
            persistent: Arc::clone(pin),
            open_state: Mutex::new(None),
            dir_cache: Mutex::new(VirtioFsDirReadCache::new()),
            cache_dir: AtomicBool::new(false),
            _heap_charge: charge,
        })?;
        let (fh, resp_open_flags) = self.node.core.fuse_open_with_opcode(
            FUSE_OPENDIR,
            self.node.nodeid,
            OpenFlags::O_RDONLY,
        )?;
        opened
            .cache_dir
            .store((resp_open_flags & FOPEN_CACHE_DIR) != 0, Ordering::Release);
        *opened.open_state.lock() = Some((fh, OpenFlags::O_RDONLY));
        Ok(opened)
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if self.node.file_type != FileType::Directory {
            return Err(FsError::NotDir);
        }
        let (fh, _) = self.node.core.fuse_open_with_opcode(
            FUSE_OPENDIR,
            self.node.nodeid,
            OpenFlags::O_RDONLY,
        )?;
        let res = self
            .node
            .core
            .fuse_readdir_one(self.node.nodeid, fh, offset);
        self.node.core.fuse_release_with_opcode(
            FUSE_RELEASEDIR,
            self.node.nodeid,
            fh,
            OpenFlags::O_RDONLY,
        );
        res
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        if self.node.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        if self.node.file_type == FileType::Symlink {
            return self.node.core.fuse_readlink(self.node.nodeid, offset, buf);
        }
        let (fh, _) = self.node.core.fuse_open_with_opcode(
            FUSE_OPEN,
            self.node.nodeid,
            OpenFlags::O_RDONLY,
        )?;
        let res = self.node.core.fuse_read(self.node.nodeid, fh, offset, buf);
        self.node.core.fuse_release_with_opcode(
            FUSE_RELEASE,
            self.node.nodeid,
            fh,
            OpenFlags::O_RDONLY,
        );
        res
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if self.node.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let (fh, _) = self.node.core.fuse_open_with_opcode(
            FUSE_OPEN,
            self.node.nodeid,
            OpenFlags::O_WRONLY,
        )?;
        let gen_req = self.node.bump_attr_gen();
        let res = self
            .node
            .core
            .fuse_write(self.node.nodeid, fh, offset, data);
        self.node.core.fuse_release_with_opcode(
            FUSE_RELEASE,
            self.node.nodeid,
            fh,
            OpenFlags::O_WRONLY,
        );
        if let Ok(written) = res {
            let new_end = offset.saturating_add(written as u64);
            self.node.finish_write_size(gen_req, new_end);
        } else {
            self.node.invalidate_attrs();
        }
        res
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
        if self.node.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        let _append_guard = self.node.append_lock.lock();
        let st = self.stat()?;
        let Some(allowed) =
            crate::traits::rlimit_fsize_clamp_len(max_file_size, st.size, data.len(), direct_align)
        else {
            return Ok(None);
        };
        crate::traits::advance_file_offset(st.size, allowed)?;
        let n = self.write_at(st.size, &data[..allowed])?;
        let new_end = crate::traits::advance_file_offset(st.size, n)?;
        Ok(Some((n, new_end)))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Issue a fresh `FUSE_OPEN` / `FUSE_OPENDIR` for `node` and honor the server's
/// `FOPEN_NONSEEKABLE` flag. Used both for initial opens and `/dev/fd/<N>` reopens
/// so reopened descriptions get an independent FUSE handle and accurate seekability.
fn open_virtiofs_node(
    node: &Arc<VirtioFsNodeState>,
    existing_persistent: Option<Arc<dyn Inode>>,
    flags: OpenFlags,
    prepared: PreparedFileHandle,
) -> Result<FileDescriptor, FsError> {
    // Strip O_TRUNC on FUSE_OPEN so VFS controls truncation via explicit
    // FUSE_SETATTR(FATTR_SIZE) only after all permission/lease checks pass.
    let wire_flags = flags.0 & !OpenFlags::O_TRUNC;
    if node.file_type == FileType::Directory {
        let persistent: Arc<dyn Inode> = match existing_persistent {
            Some(p) => p,
            None => alloc_arc_vfs(|charge| VirtioFsInode {
                node: Arc::clone(node),
                _heap_charge: charge,
            })?,
        };
        // Reserve VFS heap admission and pre-allocate the directory wrapper
        // BEFORE issuing `FUSE_OPENDIR` so OOM cannot happen after the host
        // has granted a live directory handle.
        let opened = alloc_arc_vfs(|charge| VirtioFsOpenDirInode {
            node: Arc::clone(node),
            persistent,
            open_state: Mutex::new(None),
            dir_cache: Mutex::new(VirtioFsDirReadCache::new()),
            cache_dir: AtomicBool::new(false),
            _heap_charge: charge,
        })?;
        let (fh, resp_open_flags) =
            node.core
                .fuse_open_with_opcode(FUSE_OPENDIR, node.nodeid, wire_flags)?;
        opened
            .cache_dir
            .store((resp_open_flags & FOPEN_CACHE_DIR) != 0, Ordering::Release);
        *opened.open_state.lock() = Some((fh, wire_flags));
        let seekable = (resp_open_flags & FOPEN_NONSEEKABLE) == 0;
        let inode: Arc<dyn Inode> = opened;
        return Ok(prepared.finalize(inode, flags, seekable));
    }

    let (fh, resp_open_flags) =
        node.core
            .fuse_open_with_opcode(FUSE_OPEN, node.nodeid, wire_flags)?;
    let seekable = (resp_open_flags & FOPEN_NONSEEKABLE) == 0;
    // On OOM, `Arc::try_new` drops `VirtioFsOpenInode`, whose `Drop`
    // emits the single matching `FUSE_RELEASE`.
    let opened = Arc::try_new(VirtioFsOpenInode {
        node: Arc::clone(node),
        fh,
        open_flags: wire_flags,
    })
    .map_err(|_| FsError::NoMem)?;
    let inode: Arc<dyn Inode> = opened;
    Ok(prepared.finalize(inode, flags, seekable))
}

/// Per-open VirtIO-FS regular file handle holding a live FUSE `fh` released on `Drop`.
struct VirtioFsOpenInode {
    node: Arc<VirtioFsNodeState>,
    fh: u64,
    open_flags: u32,
}

impl Drop for VirtioFsOpenInode {
    fn drop(&mut self) {
        self.node.core.fuse_release_with_opcode(
            FUSE_RELEASE,
            self.node.nodeid,
            self.fh,
            self.open_flags,
        );
    }
}

impl Inode for VirtioFsOpenInode {
    fn ino(&self) -> u64 {
        self.node.nodeid
    }

    fn fs_id(&self) -> u64 {
        self.node.fs_id
    }

    fn is_dir(&self) -> bool {
        self.node.file_type == FileType::Directory
    }

    fn is_file(&self) -> bool {
        self.node.file_type == FileType::Regular
    }

    fn is_symlink(&self) -> bool {
        self.node.file_type == FileType::Symlink
    }

    fn stat(&self) -> Result<Stat, FsError> {
        self.node.stat_with_fh(Some(self.fh))
    }

    fn truncate(&self, len: u64) -> Result<(), FsError> {
        self.node.truncate_with_fh(Some(self.fh), len)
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
        open_virtiofs_node(&self.node, None, flags, prepared)
    }

    fn flush_buffered(&self) -> Result<(), FsError> {
        self.node
            .core
            .fuse_fsync_with_opcode(FUSE_FSYNC, self.node.nodeid, self.fh)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        self.node
            .core
            .fuse_read(self.node.nodeid, self.fh, offset, buf)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let gen_req = self.node.bump_attr_gen();
        let res = self
            .node
            .core
            .fuse_write(self.node.nodeid, self.fh, offset, data);
        match res {
            Ok(written) => {
                let new_end = offset.saturating_add(written as u64);
                self.node.finish_write_size(gen_req, new_end);
                Ok(written)
            }
            Err(err) => {
                self.node.invalidate_attrs();
                Err(err)
            }
        }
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
        if self.is_dir() {
            return Err(FsError::IsDir);
        }
        let _append_guard = self.node.append_lock.lock();
        let st = self.stat()?;
        let Some(allowed) =
            crate::traits::rlimit_fsize_clamp_len(max_file_size, st.size, data.len(), direct_align)
        else {
            return Ok(None);
        };
        crate::traits::advance_file_offset(st.size, allowed)?;
        let n = self.write_at(st.size, &data[..allowed])?;
        let new_end = crate::traits::advance_file_offset(st.size, n)?;
        Ok(Some((n, new_end)))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Per-open VirtIO-FS directory handle holding a live FUSE directory `fh`
/// (released on `Drop`) plus a 4 KiB `HeapClass::Vfs`-admitted `FUSE_READDIR`
/// batch cache.
struct VirtioFsOpenDirInode {
    node: Arc<VirtioFsNodeState>,
    persistent: Arc<dyn Inode>,
    open_state: Mutex<Option<(u64, u32)>>,
    dir_cache: Mutex<VirtioFsDirReadCache>,
    cache_dir: AtomicBool,
    _heap_charge: HeapCharge,
}

impl VirtioFsOpenDirInode {
    #[inline]
    fn fh(&self) -> u64 {
        self.open_state.lock().map_or(0, |(fh, _)| fh)
    }

    fn readdir_as(
        &self,
        offset: usize,
        caller: (u32, u32, u32),
    ) -> Result<Option<(usize, DirEntry)>, FsError> {
        let (start_gen, hit, displaced) = {
            let mut cache = self.dir_cache.lock();
            if offset == 0 {
                let old = cache.clear_reply();
                (cache.generation, None, Some(old))
            } else if let Some(res) = cache.lookup(offset, caller) {
                let old = if res.is_err() {
                    Some(cache.clear_reply())
                } else {
                    None
                };
                (cache.generation, Some(res), old)
            } else {
                (cache.generation, None, None)
            }
        };
        drop(displaced);
        if let Some(res) = hit {
            return res;
        }

        let resp =
            self.node
                .core
                .fuse_readdir_raw_as(self.node.nodeid, self.fh(), offset, caller)?;
        let Some(validated) = (!resp.is_empty())
            .then(|| validate_virtiofs_dirent_batch(offset, &resp))
            .transpose()?
            .flatten()
        else {
            // Do not cache nonzero EOF indefinitely: release cached capacity
            // while preserving committed cycle history so alternating callers
            // cannot reset cycle detection by hitting EOF between steps.
            let old = {
                let mut cache = self.dir_cache.lock();
                if cache.generation == start_gen {
                    Some(cache.clear_reply())
                } else {
                    None
                }
            };
            drop(old);
            return Ok(None);
        };
        let first_name_str =
            core::str::from_utf8(&resp[validated.first_name_start..validated.first_name_end])
                .map_err(|_| FsError::Io)?;
        let first_name = try_dirent_name(first_name_str)?;

        let mut admitted_reply: Option<AdmittedVec<u8>> = None;
        if validated.valid_bytes > 0 {
            let mut buf = AdmittedVec::new(HeapClass::Vfs);
            if buf.try_reserve_exact(validated.valid_bytes).is_ok() {
                let mut ok = true;
                for &b in &resp[..validated.valid_bytes] {
                    if buf.push_reserved(b).is_err() {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    admitted_reply = Some(buf);
                }
            }
        }
        drop(resp);

        let mut old_buf: Option<AdmittedVec<u8>> = None;
        {
            let mut cache = self.dir_cache.lock();
            if cache.generation == start_gen {
                cache.generation = cache.generation.wrapping_add(1);
                let replacement = admitted_reply
                    .take()
                    .unwrap_or_else(|| AdmittedVec::new(HeapClass::Vfs));
                let has_cached = !replacement.is_empty();
                old_buf = Some(core::mem::replace(&mut cache.raw_reply, replacement));
                if has_cached {
                    cache.batch_start_offset = offset;
                    cache.cursor_pos = validated.first_end_pos;
                    cache.cursor_offset = validated.first_next;
                    cache.cached_caller = Some(caller);
                } else {
                    cache.batch_start_offset = 0;
                    cache.cursor_pos = 0;
                    cache.cursor_offset = 0;
                    cache.cached_caller = None;
                }
            }
        }
        drop(old_buf);
        drop(admitted_reply);
        Ok(Some((
            validated.first_next,
            DirEntry {
                name: first_name,
                ino: validated.first_ino,
                file_type: validated.first_type,
            },
        )))
    }
}

impl Drop for VirtioFsOpenDirInode {
    fn drop(&mut self) {
        let open_state = self.open_state.lock().take();
        if let Some((fh, open_flags)) = open_state {
            self.node.core.fuse_release_with_opcode(
                FUSE_RELEASEDIR,
                self.node.nodeid,
                fh,
                open_flags,
            );
        }
    }
}

impl Inode for VirtioFsOpenDirInode {
    fn ino(&self) -> u64 {
        self.node.nodeid
    }

    fn fs_id(&self) -> u64 {
        self.node.fs_id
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

    fn stat(&self) -> Result<Stat, FsError> {
        self.node.stat_with_fh(Some(self.fh()))
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = Arc::clone(&self.persistent) as Arc<dyn Inode>;
            return Ok(prepared.finalize(inode, flags, false));
        }
        open_virtiofs_node(
            &self.node,
            Some(Arc::clone(&self.persistent)),
            flags,
            prepared,
        )
    }

    fn flush_buffered(&self) -> Result<(), FsError> {
        self.node
            .core
            .fuse_fsync_with_opcode(FUSE_FSYNCDIR, self.node.nodeid, self.fh())
    }

    fn persistent_inode(&self) -> Option<Arc<dyn Inode>> {
        Some(Arc::clone(&self.persistent))
    }

    fn has_dir_read_cache(&self) -> bool {
        true
    }

    fn on_dir_seek(&self) {
        let old = self.dir_cache.lock().reset();
        drop(old);
    }

    fn on_readdir_syscall_done(&self) {
        if !self.cache_dir.load(Ordering::Acquire) {
            let old = self.dir_cache.lock().clear_reply();
            drop(old);
        }
    }

    fn snapshot_dir_cycle(&self) -> Option<DirReadCycleState> {
        Some(self.dir_cache.lock().cycle_state)
    }

    fn commit_dir_cycle(&self, state: DirReadCycleState) {
        self.dir_cache.lock().cycle_state = state;
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        self.readdir_as(offset, caller_fuse_creds())
    }

    fn readdir_for_caller(
        &self,
        offset: usize,
        caller: (u32, u32, u32),
    ) -> Result<Option<(usize, DirEntry)>, FsError> {
        self.readdir_as(offset, caller)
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

/// Loop devices can also be bound without a mount handle. Never put a
/// daemon-backed operation under a synchronous block caller's spinlock.
pub(crate) fn is_virtiofs_inode(inode: &dyn Inode) -> bool {
    let node = inode.as_any();
    node.is::<VirtioFsInode>()
        || node.is::<VirtioFsOpenInode>()
        || node.is::<VirtioFsOpenDirInode>()
}

/// Execute per-handle `FUSE_FSYNC` / `FUSE_FSYNCDIR` directly for `fsync(2)` on
/// an open VirtIO-FS file or directory without falling through to filesystem-wide
/// `FUSE_SYNCFS` (which requires FUSE 7.34+).
pub(crate) fn virtiofs_inode_fsync(inode: &dyn Inode) -> Option<Result<(), FsError>> {
    if let Some(open_file) = inode.as_any().downcast_ref::<VirtioFsOpenInode>() {
        return Some(open_file.flush_buffered());
    }
    if let Some(open_dir) = inode.as_any().downcast_ref::<VirtioFsOpenDirInode>() {
        return Some(open_dir.flush_buffered());
    }
    None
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

        // Perform a real FUSE 7.34 handshake against the live VirtIO-FS transport.
        let mut init_body = [0u8; 16];
        init_body[0..4].copy_from_slice(&7u32.to_le_bytes()); // major
        init_body[4..8].copy_from_slice(&34u32.to_le_bytes()); // minor (supports FUSE_SYNCFS)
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
        // Linux struct fuse_init_out:
        //   0..4:   major (u32)
        //   4..8:   minor (u32)
        //   8..12:  max_readahead (u32)
        //  12..16:  flags (u32)
        //  16..18:  max_background (u16)
        //  18..20:  congestion_threshold (u16)
        //  20..24:  max_write (u32)
        if out_body.len() >= 24 {
            let host_max_write =
                u32::from_le_bytes([out_body[20], out_body[21], out_body[22], out_body[23]]);
            if host_max_write > 0 {
                session.negotiated_max_write =
                    host_max_write.clamp(4096, VIRTIOFS_MAX_WRITE_CHUNK as u32);
            }
        }

        let core = Arc::try_new(VirtioFsCore {
            session: Mutex::new(session),
            transport,
            nodes: Mutex::new(NodeIndex::default()),
            attr_write_epoch: AtomicU64::new(0),
        })
        .map_err(|_| FsError::NoMem)?;

        let root_node = Arc::try_new(VirtioFsNodeState {
            core: core.clone(),
            fs_id,
            nodeid: FUSE_ROOT_ID,
            file_type: FileType::Directory,
            // Fetch the real root metadata on first stat.
            attrs: RwLock::new(None),
            attr_gen: AtomicU64::new(0),
            nlookup: AtomicU64::new(1),
            append_lock: crate::traits::SleepableInodeLock::new(),
        })
        .map_err(|_| FsError::NoMem)?;

        let root = alloc_arc_vfs(|charge| VirtioFsInode {
            node: root_node,
            _heap_charge: charge,
        })?;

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

    fn get_or_insert_node(
        &self,
        nodeid: u64,
        attr: FuseAttrDecoded,
        lookup_epoch: u64,
    ) -> Result<Arc<VirtioFsNodeState>, FsError> {
        if nodeid == FUSE_ROOT_ID {
            self.root.node.apply_attrs_if_epoch(lookup_epoch, attr)?;
            return Ok(self.root.node.clone());
        }
        // A miss allocates outside the lock and rechecks the same ID once.
        // A racing publisher wins, and the unused candidate drops with zero
        // lookups after releasing the lock.
        let mut prepared: Option<(NodeLink, Arc<VirtioFsNodeState>)> = None;
        loop {
            let mut nodes = self.core.nodes.lock();
            let slot = nodes.slot(nodeid);
            if let Some(node) = slot.as_ref().and_then(|link| link.entry.state.upgrade()) {
                if node.file_type != attr.stat.mode.file_type
                    || node
                        .nlookup
                        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1))
                        .is_err()
                {
                    drop(nodes);
                    self.core.send_forget(nodeid, 1);
                    return Err(FsError::Io);
                }
                drop(nodes);
                node.apply_attrs_if_epoch(lookup_epoch, attr)?;
                self.core.transport.release_duplicate_lookup();
                return Ok(node);
            }
            if let Some((mut link, node)) = prepared {
                if self.core.attr_write_epoch.load(Ordering::Acquire) == lookup_epoch {
                    *node.attrs.write() = Some(attr);
                }
                if let Some(expired) = slot {
                    core::mem::swap(&mut link.entry.children, &mut expired.entry.children);
                }
                node.nlookup.store(1, Ordering::Release);
                let retired = slot.replace(link);
                drop(nodes);
                drop(retired);
                return Ok(node);
            }
            drop(nodes);
            prepared = Some(
                self.prepare_node(nodeid, attr.stat.mode.file_type)
                    .inspect_err(|_| {
                        self.core.send_forget(nodeid, 1);
                    })?,
            );
        }
    }

    fn prepare_node(
        &self,
        nodeid: u64,
        file_type: FileType,
    ) -> Result<(NodeLink, Arc<VirtioFsNodeState>), FsError> {
        let bytes = mm::allocation_charge_bytes(
            core::mem::size_of::<NodeEntry>(),
            core::mem::align_of::<NodeEntry>(),
        )
        .map_err(|_| FsError::NoMem)?;
        let reservation = try_reserve_heap(HeapClass::Vfs, bytes).map_err(|_| FsError::NoMem)?;
        let candidate = Arc::try_new(VirtioFsNodeState {
            core: self.core.clone(),
            fs_id: self.fs_id,
            nodeid,
            file_type,
            attrs: RwLock::new(None),
            attr_gen: AtomicU64::new(0),
            nlookup: AtomicU64::new(0),
            append_lock: crate::traits::SleepableInodeLock::new(),
        })
        .map_err(|_| FsError::NoMem)?;
        let entry = Box::try_new(NodeEntry {
            nodeid,
            state: Arc::downgrade(&candidate),
            children: [None, None],
        })
        .map_err(|_| FsError::NoMem)?;
        let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
        Ok((
            NodeLink {
                entry,
                _charge: charge,
            },
            candidate,
        ))
    }
}

impl FileSystem for VirtioFs {
    // VFS must release topology and mount guards before contacting virtiofsd.
    fn is_userspace_blocking(&self) -> bool {
        true
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "virtiofs"
    }

    fn supports_idmap(&self) -> bool {
        true
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        self.root.clone()
    }

    fn directory_parent(&self, inode: &Arc<dyn Inode>) -> Result<Option<DirectoryParent>, FsError> {
        if inode.fs_id() != self.fs_id() {
            return Err(FsError::CrossDev);
        }
        if !inode.is_dir() {
            return Err(FsError::NotDir);
        }
        if inode.ino() == self.root.ino() {
            return Ok(None);
        }
        let parent = self.lookup(inode, "..")?;
        if parent.fs_id() != self.fs_id() || parent.ino() == inode.ino() {
            return Err(FsError::Invalid);
        }
        if !parent.is_dir() {
            return Err(FsError::NotDir);
        }

        struct TempDirGuard<'a> {
            core: &'a VirtioFsCore,
            nodeid: u64,
            fh: u64,
        }
        impl Drop for TempDirGuard<'_> {
            fn drop(&mut self) {
                self.core.fuse_release_with_opcode(
                    FUSE_RELEASEDIR,
                    self.nodeid,
                    self.fh,
                    OpenFlags::O_RDONLY,
                );
            }
        }

        let caller = caller_fuse_creds();
        let target_ino = inode.ino();
        const FUSE_DIRENT_HDR: usize = 24;
        const DT_UNKNOWN: u32 = 0;
        const DT_DIR: u32 = 4;

        // Single-handle batched scan (never rewinds `FOPEN_NONSEEKABLE`
        // handles): for each validated batch, verify `dirent.ino == target_ino`
        // hint entries first, then verify any remaining `DT_DIR`/`DT_UNKNOWN`
        // entries in that same batch before fetching the next batch so an I/O
        // error on a later batch can never hide a valid child already returned.
        let (fh, _) =
            self.core
                .fuse_open_with_opcode(FUSE_OPENDIR, parent.ino(), OpenFlags::O_RDONLY)?;
        let guard = TempDirGuard {
            core: &self.core,
            nodeid: parent.ino(),
            fh,
        };
        let mut first_lookup_err: Option<FsError> = None;
        let mut offset = 0usize;
        let mut cycle = OpaqueCookieCycleDetector::new();
        loop {
            if kernel_core::current_pid()
                .is_some_and(kernel_core::syscall::should_interrupt_blocking_wait)
            {
                return Err(FsError::Interrupted);
            }
            kernel_core::reschedule_if_needed();

            let resp = self
                .core
                .fuse_readdir_raw_as(parent.ino(), guard.fh, offset, caller)?;
            if resp.is_empty() {
                break;
            }
            let Some(validated) = validate_virtiofs_dirent_batch(offset, &resp)? else {
                break;
            };
            let buf = &resp[..validated.valid_bytes];
            for check_hint_matches in [true, false] {
                let mut pos = 0usize;
                while pos < buf.len() {
                    let remaining = buf.len() - pos;
                    if remaining < FUSE_DIRENT_HDR {
                        break;
                    }
                    let rec = &buf[pos..];
                    let ino = u64::from_le_bytes(rec[0..8].try_into().map_err(|_| FsError::Io)?);
                    let next_off_u64 =
                        u64::from_le_bytes(rec[8..16].try_into().map_err(|_| FsError::Io)?);
                    let namelen =
                        u32::from_le_bytes(rec[16..20].try_into().map_err(|_| FsError::Io)?)
                            as usize;
                    let dtype =
                        u32::from_le_bytes(rec[20..24].try_into().map_err(|_| FsError::Io)?);
                    let name_end = FUSE_DIRENT_HDR + namelen;
                    let padded = (FUSE_DIRENT_HDR + namelen + 7) & !7;
                    if padded > remaining {
                        return Err(FsError::Io);
                    }
                    if check_hint_matches {
                        let next_off = usize::try_from(next_off_u64).map_err(|_| FsError::Io)?;
                        if !cycle.step(offset, next_off) {
                            return Err(FsError::Io);
                        }
                        offset = next_off;
                    }
                    pos += padded;

                    if dtype != DT_DIR && dtype != DT_UNKNOWN {
                        continue;
                    }
                    let hint_matches = ino == target_ino;
                    if check_hint_matches != hint_matches {
                        continue;
                    }
                    let name_bytes = &rec[FUSE_DIRENT_HDR..name_end];
                    if name_bytes == b"." || name_bytes == b".." {
                        continue;
                    }
                    if kernel_core::current_pid()
                        .is_some_and(kernel_core::syscall::should_interrupt_blocking_wait)
                    {
                        return Err(FsError::Interrupted);
                    }
                    let Ok(name_str) = core::str::from_utf8(name_bytes) else {
                        continue;
                    };
                    match self.lookup(&parent, name_str) {
                        Ok(resolved) => {
                            if resolved.fs_id() == self.fs_id()
                                && resolved.ino() == target_ino
                                && resolved.is_dir()
                            {
                                let name = try_dirent_name(name_str)?;
                                return Ok(Some(DirectoryParent {
                                    inode: parent,
                                    name,
                                    attached: true,
                                }));
                            }
                        }
                        Err(FsError::Interrupted) => return Err(FsError::Interrupted),
                        Err(FsError::NoMem) => return Err(FsError::NoMem),
                        Err(FsError::NotFound) => {}
                        Err(e) => {
                            if first_lookup_err.is_none() {
                                first_lookup_err = Some(e);
                            }
                        }
                    }
                }
            }
        }
        Err(first_lookup_err.unwrap_or(FsError::NotFound))
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        if name.is_empty() || name.len() > 255 {
            return Err(FsError::Invalid);
        }
        let mut req_name = [0u8; 256];
        req_name[..name.len()].copy_from_slice(name.as_bytes());
        req_name[name.len()] = 0; // NUL-terminated FUSE_LOOKUP name
        let lookup_epoch = self.core.attr_write_epoch.load(Ordering::Acquire);
        let body = self.round_trip_fuse(FUSE_LOOKUP, parent.ino(), &req_name[..=name.len()])?;
        // Linux struct fuse_entry_out (128 bytes):
        //   0..8:   nodeid (u64)
        //  24..32:  attr_valid (u64)
        //  36..40:  attr_valid_nsec (u32)
        //  40..128: struct fuse_attr (88 bytes):
        //           +8  (48..56):   size (u64)
        //           +60 (100..104): mode (u32)
        //           +68 (108..112): uid  (u32)
        //           +72 (112..116): gid  (u32)
        if body.len() < 128 {
            return Err(FsError::Io);
        }
        let nodeid = u64::from_le_bytes(body[0..8].try_into().map_err(|_| FsError::Io)?);
        // Linux FUSE ABI: a successful LOOKUP reply with `nodeid == 0` encodes a
        // negative entry (missing name) and must not be cached or forgotten.
        if nodeid == 0 {
            return Err(FsError::NotFound);
        }
        let attr_valid = u64::from_le_bytes(body[24..32].try_into().map_err(|_| FsError::Io)?);
        let attr_valid_nsec = u32::from_le_bytes(body[36..40].try_into().map_err(|_| FsError::Io)?);
        let attr = match decode_fuse_attr_slice(&body[40..128], attr_valid, attr_valid_nsec) {
            Ok(attr) => attr,
            Err(e) => {
                // Balance the host lookup reference (and transport forget
                // reservation) whenever a nonzero nodeid reply fails decoding.
                self.core.send_forget_raw(nodeid, 1);
                return Err(e);
            }
        };
        // Permit `FUSE_ROOT_ID` specifically for `".."` lookups from a direct
        // child of the mount root when the reply confirms directory mode,
        // returning the existing root inode without overwriting its cached
        // attributes; reject root aliasing on any other child name or mode.
        if nodeid == FUSE_ROOT_ID {
            // Balance the extra lookup reference the host daemon granted for
            // this FUSE_LOOKUP reply while retaining the mount's permanent
            // root reference.
            self.core.send_forget_raw(FUSE_ROOT_ID, 1);
            if name == ".." && attr.stat.mode.is_dir() {
                return Ok(self.root.clone());
            }
            return Err(FsError::Io);
        }
        let node = self.get_or_insert_node(nodeid, attr, lookup_epoch)?;
        let inode = alloc_arc_vfs(|charge| VirtioFsInode {
            node,
            _heap_charge: charge,
        })?;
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
        // FUSE_SYNCFS was introduced in FUSE protocol 7.34.
        let (major, minor) = {
            let sess = self.core.session.lock();
            (sess.negotiated_major, sess.negotiated_minor)
        };
        if major < 7 || (major == 7 && minor < 34) {
            return Err(FsError::NotSupported);
        }
        let body = [0u8; 8];
        let _ = self.round_trip_fuse(FUSE_SYNCFS, FUSE_ROOT_ID, &body)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicBool;
    use drivers::virtio_fs::{
        register_virtio_fs_transport, unregister_virtio_fs_transport, FuseInHeader, FuseOutHeader,
    };

    #[derive(Default)]
    struct MockFuseTransport {
        tag: &'static str,
        file_data: Mutex<Vec<u8>>,
        released_fhs: Mutex<Vec<u64>>,
        fsync_fhs: Mutex<Vec<u64>>,
        open_flags_seen: Mutex<Vec<u32>>,
        setattr_seen: Mutex<Vec<(u32, u64)>>,
        forgets: Mutex<Vec<(u64, u64)>>,
        duplicates: Mutex<usize>,
        #[cfg(feature = "host_harness")]
        fail_after_lookup: Mutex<Option<usize>>,
        fail_next: AtomicBool,
        reply_mode: Mutex<Option<u32>>,
        #[cfg(feature = "host_harness")]
        on_getattr_after_read: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    }

    impl VirtioFsTransport for MockFuseTransport {
        fn tag(&self) -> &str {
            self.tag
        }

        fn release_duplicate_lookup(&self) {
            let mut duplicates = self.duplicates.lock();
            *duplicates = duplicates.checked_add(1).unwrap();
        }

        // lint-fallible-fn: BOUNDED(test mock FUSE_FORGET recorder)
        fn submit_fuse_forget(&self, req_frame: &[u8]) -> Result<(), ()> {
            let hdr = FuseInHeader::decode(req_frame).ok_or(())?;
            if req_frame.len() < 48 {
                return Err(());
            }
            let nlookup = u64::from_le_bytes(req_frame[40..48].try_into().unwrap());
            self.forgets.lock().push((hdr.nodeid, nlookup));
            Ok(())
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
                        len: 40,
                        error: 0,
                        unique: hdr.unique,
                    };
                    out.extend_from_slice(&resp.encode());
                    out.extend_from_slice(&7u32.to_le_bytes()); // 0..4: major
                    out.extend_from_slice(&31u32.to_le_bytes()); // 4..8: minor
                    out.extend_from_slice(&0u32.to_le_bytes()); // 8..12: max_readahead
                    out.extend_from_slice(&0u32.to_le_bytes()); // 12..16: flags
                    out.extend_from_slice(&12u16.to_le_bytes()); // 16..18: max_background
                    out.extend_from_slice(&9u16.to_le_bytes()); // 18..20: congestion_threshold
                    out.extend_from_slice(&8192u32.to_le_bytes()); // 20..24: max_write
                }
                FUSE_LOOKUP => {
                    let numeric_id = req_body
                        .strip_suffix(&[0])
                        .and_then(|name| core::str::from_utf8(name).ok())
                        .and_then(|name| name.parse::<u64>().ok());
                    if req_body == b"hello.txt\0" || numeric_id.is_some() {
                        let resp = FuseOutHeader {
                            len: 144,
                            error: 0,
                            unique: hdr.unique,
                        };
                        out.extend_from_slice(&resp.encode());
                        let mut entry = [0u8; 128];
                        entry[0..8].copy_from_slice(&numeric_id.unwrap_or(42).to_le_bytes());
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
                    } else if req_body == b"link.txt\0" {
                        let resp = FuseOutHeader {
                            len: 144,
                            error: 0,
                            unique: hdr.unique,
                        };
                        out.extend_from_slice(&resp.encode());
                        let mut entry = [0u8; 128];
                        entry[0..8].copy_from_slice(&44u64.to_le_bytes());
                        entry[48..56].copy_from_slice(&9u64.to_le_bytes());
                        entry[100..104].copy_from_slice(&0o120777u32.to_le_bytes()); // symlink
                        out.extend_from_slice(&entry);
                    } else if req_body == b"negative\0" {
                        // FUSE negative entry: error == 0 with nodeid == 0.
                        let resp = FuseOutHeader {
                            len: 144,
                            error: 0,
                            unique: hdr.unique,
                        };
                        out.extend_from_slice(&resp.encode());
                        out.extend_from_slice(&[0u8; 128]);
                    } else if req_body == b"badroot\0" {
                        // Malformed server reply attempting to return FUSE_ROOT_ID for a child.
                        let resp = FuseOutHeader {
                            len: 144,
                            error: 0,
                            unique: hdr.unique,
                        };
                        out.extend_from_slice(&resp.encode());
                        let mut entry = [0u8; 128];
                        entry[0..8].copy_from_slice(&FUSE_ROOT_ID.to_le_bytes());
                        entry[100..104].copy_from_slice(&0o100777u32.to_le_bytes());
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
                FUSE_GETATTR => {
                    let resp = FuseOutHeader {
                        len: 120,
                        error: 0,
                        unique: hdr.unique,
                    };
                    out.extend_from_slice(&resp.encode());
                    let mut attr_out = [0u8; 104];
                    match hdr.nodeid {
                        42 => {
                            let cur_len = self.file_data.lock().len() as u64;
                            #[cfg(feature = "host_harness")]
                            {
                                let hook = self.on_getattr_after_read.lock().take();
                                if let Some(f) = hook {
                                    f();
                                }
                            }
                            attr_out[24..32].copy_from_slice(&cur_len.to_le_bytes());
                            attr_out[32..40].copy_from_slice(&8u64.to_le_bytes()); // blocks
                            attr_out[40..48].copy_from_slice(&1_700_000_001u64.to_le_bytes()); // atime
                            attr_out[48..56].copy_from_slice(&1_700_000_002u64.to_le_bytes()); // mtime
                            attr_out[56..64].copy_from_slice(&1_700_000_003u64.to_le_bytes()); // ctime
                            attr_out[64..68].copy_from_slice(&111u32.to_le_bytes()); // atimensec
                            attr_out[68..72].copy_from_slice(&222u32.to_le_bytes()); // mtimensec
                            attr_out[72..76].copy_from_slice(&333u32.to_le_bytes()); // ctimensec
                            attr_out[76..80].copy_from_slice(&0o104644u32.to_le_bytes());
                            attr_out[80..84].copy_from_slice(&3u32.to_le_bytes()); // nlink
                            attr_out[84..88].copy_from_slice(&1000u32.to_le_bytes());
                            attr_out[88..92].copy_from_slice(&1001u32.to_le_bytes());
                        }
                        43 => {
                            attr_out[76..80].copy_from_slice(&0o040755u32.to_le_bytes());
                            attr_out[84..88].copy_from_slice(&500u32.to_le_bytes());
                            attr_out[88..92].copy_from_slice(&501u32.to_le_bytes());
                        }
                        44 => {
                            attr_out[24..32].copy_from_slice(&9u64.to_le_bytes());
                            attr_out[76..80].copy_from_slice(&0o120777u32.to_le_bytes());
                        }
                        _ => {
                            // Exported root directory attributes (FUSE_ROOT_ID = 1).
                            attr_out[40..48].copy_from_slice(&1_700_000_010u64.to_le_bytes());
                            attr_out[48..56].copy_from_slice(&1_700_000_020u64.to_le_bytes());
                            attr_out[56..64].copy_from_slice(&1_700_000_030u64.to_le_bytes());
                            attr_out[64..68].copy_from_slice(&444u32.to_le_bytes());
                            attr_out[68..72].copy_from_slice(&555u32.to_le_bytes());
                            attr_out[72..76].copy_from_slice(&666u32.to_le_bytes());
                            attr_out[76..80].copy_from_slice(&0o040700u32.to_le_bytes());
                            attr_out[84..88].copy_from_slice(&2000u32.to_le_bytes());
                            attr_out[88..92].copy_from_slice(&2001u32.to_le_bytes());
                        }
                    }
                    out.extend_from_slice(&attr_out);
                }
                FUSE_SETATTR => {
                    let valid = u32::from_le_bytes(req_body[0..4].try_into().unwrap());
                    let fh = u64::from_le_bytes(req_body[8..16].try_into().unwrap());
                    self.setattr_seen.lock().push((valid, fh));
                    if (valid & FATTR_SIZE) != 0 {
                        let new_size =
                            u64::from_le_bytes(req_body[16..24].try_into().unwrap()) as usize;
                        self.file_data.lock().resize(new_size, 0);
                    }
                    let resp = FuseOutHeader {
                        len: 120,
                        error: 0,
                        unique: hdr.unique,
                    };
                    out.extend_from_slice(&resp.encode());
                    let mut attr_out = [0u8; 104];
                    attr_out[24..32]
                        .copy_from_slice(&(self.file_data.lock().len() as u64).to_le_bytes());
                    attr_out[76..80].copy_from_slice(&0o104644u32.to_le_bytes());
                    attr_out[84..88].copy_from_slice(&1000u32.to_le_bytes());
                    attr_out[88..92].copy_from_slice(&1001u32.to_le_bytes());
                    out.extend_from_slice(&attr_out);
                }
                FUSE_READLINK => {
                    let target = b"hello.txt";
                    let resp = FuseOutHeader {
                        len: (16 + target.len()) as u32,
                        error: 0,
                        unique: hdr.unique,
                    };
                    out.extend_from_slice(&resp.encode());
                    out.extend_from_slice(target);
                }
                FUSE_OPEN | FUSE_OPENDIR => {
                    let flags = u32::from_le_bytes(req_body[0..4].try_into().unwrap());
                    self.open_flags_seen.lock().push(flags);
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
                        de[8..16].copy_from_slice(&40u64.to_le_bytes());
                        de[16..20].copy_from_slice(&(name.len() as u32).to_le_bytes());
                        de[20..24].copy_from_slice(&8u32.to_le_bytes()); // DT_REG
                        de[24..24 + name.len()].copy_from_slice(name);
                        out.extend_from_slice(&de[..padded]);
                    } else if off == 40 {
                        // Exercise an opaque decreasing FUSE directory cookie (40 -> 13).
                        let name = b"subdir";
                        let padded = (24 + name.len() + 7) & !7;
                        let resp = FuseOutHeader {
                            len: (16 + padded) as u32,
                            error: 0,
                            unique: hdr.unique,
                        };
                        out.extend_from_slice(&resp.encode());
                        let mut de = [0u8; 40];
                        de[0..8].copy_from_slice(&43u64.to_le_bytes());
                        de[8..16].copy_from_slice(&13u64.to_le_bytes());
                        de[16..20].copy_from_slice(&(name.len() as u32).to_le_bytes());
                        de[20..24].copy_from_slice(&4u32.to_le_bytes()); // DT_DIR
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
            if let Some(mode) = *self.reply_mode.lock() {
                let start = match hdr.opcode {
                    FUSE_LOOKUP => 16 + 40,
                    FUSE_GETATTR | FUSE_SETATTR => 16 + 16,
                    _ => unreachable!(),
                };
                out[start + 60..start + 64].copy_from_slice(&mode.to_le_bytes());
                out[start + 76..start + 80].copy_from_slice(&0x1234u32.to_le_bytes());
                out[start + 80..start + 84].copy_from_slice(&8192u32.to_le_bytes());
            }
            #[cfg(feature = "host_harness")]
            if hdr.opcode == FUSE_LOOKUP {
                if let Some(index) = self.fail_after_lookup.lock().take() {
                    crate::allocation_probe::fail_allocations_from(index);
                }
            }
            Ok(out)
        }
    }

    fn mount_node_test() -> (Arc<VirtioFs>, Arc<MockFuseTransport>) {
        mm::publish_heap_budgets();
        let mock = Arc::new(MockFuseTransport {
            tag: "node-index",
            ..Default::default()
        });
        register_virtio_fs_transport(mock.clone());
        let fs = VirtioFs::try_new(mock.tag).unwrap();
        unregister_virtio_fs_transport(mock.tag);
        (fs, mock)
    }

    fn node_of(inode: &Arc<dyn Inode>) -> &Arc<VirtioFsNodeState> {
        &inode.as_any().downcast_ref::<VirtioFsInode>().unwrap().node
    }

    #[test]
    fn virtiofs_rejects_invalid_and_changed_types_without_publishing_attrs() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let (fs, mock) = mount_node_test();
        let root = fs.root_inode();
        for mode in [0o777, 0o030600, 0o170777] {
            *mock.reply_mode.lock() = Some(mode);
            assert!(matches!(fs.lookup(&root, "hello.txt"), Err(FsError::Io)));
        }
        assert_eq!(mock.forgets.lock().as_slice(), &[(42, 1); 3]);
        *mock.reply_mode.lock() = Some(0o020660);
        let device = fs.lookup(&root, "hello.txt").unwrap();
        let st = device.stat().unwrap();
        assert_eq!(st.mode, FileMode::char_device(0o660));
        assert_eq!((st.rdev, st.blksize), (0x1234, 8192));
        *mock.reply_mode.lock() = Some(0o040755);
        assert!(matches!(device.stat(), Err(FsError::Io)));
        assert!(matches!(fs.lookup(&root, "hello.txt"), Err(FsError::Io)));
        assert!(!device.is_dir());
        let node = node_of(&device);
        {
            let saved = node.attrs.read();
            let saved = &saved.as_ref().unwrap().stat;
            assert_eq!((saved.mode, saved.size), (st.mode, st.size));
        }
        assert_eq!(device.truncate(1), Err(FsError::Io));
        assert!(node.attrs.read().is_none());
        assert!(matches!(fs.lookup(&root, "hello.txt"), Err(FsError::Io)));
        assert!(node.attrs.read().is_none());
        assert_eq!(node.nlookup.load(Ordering::Acquire), 1);
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn virtiofs_stale_getattr_does_not_regress_size_after_write() {
        extern crate std;
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let (fs, mock) = mount_node_test();
        *mock.file_data.lock() = alloc::vec![b'a'; 4];
        let file = fs.lookup(&fs.root_inode(), "hello.txt").unwrap();
        let node = node_of(&file);
        // Seed valid cached attrs with size=4, then expire cache so thread A
        // must issue a FUSE_GETATTR that reads size=4 BEFORE thread B writes.
        let mut init_attr = node.attrs.read().clone().unwrap();
        init_attr.stat.size = 4;
        init_attr.valid_until_ns = 0;
        *node.attrs.write() = Some(init_attr);

        let entered = Arc::new(std::sync::Barrier::new(2));
        let write_done = Arc::new(std::sync::Barrier::new(2));
        let entered_cb = Arc::clone(&entered);
        let write_done_cb = Arc::clone(&write_done);
        *mock.on_getattr_after_read.lock() = Some(Arc::new(move || {
            // Thread A has already read the stale length (4) from backend;
            // let thread B complete its extending write before thread A returns.
            entered_cb.wait();
            write_done_cb.wait();
        }));

        let file_a = Arc::clone(&file);
        let stat_res = std::thread::scope(|s| {
            let t = s.spawn(move || file_a.stat().unwrap());
            entered.wait();
            // Seed a fresh valid cache before write so extend_size updates it.
            {
                let mut cur = node.attrs.write();
                if let Some(a) = cur.as_mut() {
                    a.valid_until_ns = u64::MAX;
                }
            }
            assert_eq!(file.write_at(4, b"0123456789").unwrap(), 10);
            assert_eq!(node.attrs.read().as_ref().unwrap().stat.size, 14);
            write_done.wait();
            t.join().unwrap()
        });

        assert_eq!(
            stat_res.size, 14,
            "concurrent stat() must not return stale pre-write size 4"
        );
        assert_eq!(
            node.attrs.read().as_ref().unwrap().stat.size,
            14,
            "stale GETATTR response must not overwrite cached size 14 with 4"
        );
        // Subsequent append must use size 14, not regressed size 4.
        let (written, end) = file.append_write(b"!!").unwrap();
        assert_eq!((written, end), (2, 16));
        assert_eq!(mock.file_data.lock().len(), 16);
    }

    #[test]
    fn virtiofs_stat_and_dac_are_complete_snapshots() {
        extern crate std;
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let (fs, _mock) = mount_node_test();
        let file = fs.lookup(&fs.root_inode(), "hello.txt").unwrap();
        let node = node_of(&file);
        let make = |id: u32| {
            let mut wire = [0u8; 88];
            wire[8..16].copy_from_slice(&u64::from(id).to_le_bytes());
            wire[60..64].copy_from_slice(&(0o100000 | id).to_le_bytes());
            wire[68..72].copy_from_slice(&id.to_le_bytes());
            wire[72..76].copy_from_slice(&id.to_le_bytes());
            wire[76..80].copy_from_slice(&id.to_le_bytes());
            wire[80..84].copy_from_slice(&id.to_le_bytes());
            decode_fuse_attr_slice(&wire, u64::MAX, 0).unwrap()
        };
        let updates = [make(1), make(2)];
        node.apply_attrs(updates[0].clone()).unwrap();
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|threads| {
            threads.spawn(|| {
                start.wait();
                for i in 0..4096 {
                    node.apply_attrs(updates[i % 2].clone()).unwrap();
                }
            });
            start.wait();
            for _ in 0..4096 {
                let st = file.stat().unwrap();
                let id = st.uid;
                assert!(matches!(id, 1 | 2));
                assert_eq!((st.dev, st.ino), (fs.fs_id(), 42));
                assert_eq!(
                    (st.mode.perm, st.gid, st.size, st.rdev, st.blksize),
                    (id as u16, id, u64::from(id), id, id)
                );
                let dac = file.dac_meta().unwrap();
                assert_eq!((dac.perm, dac.gid), (dac.uid as u16, dac.uid));
            }
        });
    }

    #[test]
    // lint-fallible-fn: BOUNDED(hosted test retaining 192 simultaneous FUSE nodes)
    fn virtiofs_live_node_index_bounds_lookup_and_retirement_work() {
        use alloc::string::ToString;
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let (fs, mock) = mount_node_test();
        let root = fs.root_inode();
        const COUNT: usize = 192;
        // Consecutive IDs split evenly by low bit at each level. Allow a
        // final probe of the vacant slot, including the recheck on misses.
        const MAX_DEPTH: usize = COUNT.ilog2() as usize + 2;
        let mut live = Vec::new();
        // Retain every node, then retire internal entries before leaves.
        for id in (2..COUNT + 2).rev() {
            live.push(fs.lookup(&root, &id.to_string()).unwrap());
        }
        let misses = core::mem::take(&mut fs.core.nodes.lock().probes);
        assert!(
            (2 * COUNT..=2 * COUNT * MAX_DEPTH).contains(&misses),
            "{misses}"
        );
        assert!(mock.forgets.lock().is_empty());

        let mut hits = 0usize;
        let mut retired = 0usize;
        for (i, file) in live.into_iter().enumerate() {
            let id = file.ino();
            let other = fs.lookup(&root, &id.to_string()).unwrap();
            assert!(Arc::ptr_eq(node_of(&file), node_of(&other)));
            hits = hits
                .checked_add(core::mem::take(&mut fs.core.nodes.lock().probes))
                .unwrap();
            drop(file);
            assert_eq!(mock.forgets.lock().len(), i);
            drop(other);
            assert_eq!(mock.forgets.lock()[i], (id, 2));
            retired = retired
                .checked_add(core::mem::take(&mut fs.core.nodes.lock().probes))
                .unwrap();
        }
        assert!((COUNT..=COUNT * MAX_DEPTH).contains(&hits), "{hits}");
        assert!((COUNT..=COUNT * MAX_DEPTH).contains(&retired), "{retired}");
        assert_eq!(*mock.duplicates.lock(), COUNT);
        assert_eq!(mock.forgets.lock().len(), COUNT);
        assert!(fs.core.nodes.lock().root.is_none());
    }

    #[test]
    // lint-fallible-fn: BOUNDED(hosted test retaining a full 64-bit index path)
    fn virtiofs_deep_index_teardown_preserves_owner_accounting() {
        use alloc::string::ToString;
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let (fs, mock) = mount_node_test();
        let root = fs.root_inode();
        let mut live = Vec::new();
        // Each successive ID agrees with the final ID for one more low bit.
        let last = 3u64 << 62;
        for bit in 0..64 {
            let id = last ^ (1u64 << bit);
            live.push(fs.lookup(&root, &id.to_string()).unwrap());
        }
        fs.core.nodes.lock().probes = 0;
        live.push(fs.lookup(&root, &last.to_string()).unwrap());
        assert_eq!(fs.core.nodes.lock().probes, 2 * 65);
        let core = Arc::downgrade(&fs.core);
        drop(root);
        drop(fs);
        // Live inodes keep the core alive after unmount. Explicitly detach
        // the populated index to exercise its otherwise defensive Drop path.
        let index = core::mem::take(&mut *core.upgrade().unwrap().nodes.lock());
        drop(index);
        for file in &live {
            assert_eq!(Arc::weak_count(node_of(file)), 0);
        }
        assert!(mock.forgets.lock().is_empty());
        drop(live);
        assert!(core.upgrade().is_none());
        assert_eq!(mock.forgets.lock().len(), 65);
        assert!(mock.forgets.lock().iter().all(|&(_, n)| n == 1));
    }

    #[test]
    fn virtiofs_duplicate_lookup_pins_the_same_node_through_final_close() {
        extern crate std;
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let (fs, mock) = mount_node_test();
        let root = fs.root_inode();
        let start = std::sync::Barrier::new(2);
        let lookup = || {
            start.wait();
            fs.lookup(&root, "hello.txt").unwrap()
        };
        let (file, alias) = std::thread::scope(|scope| {
            let worker = scope.spawn(lookup);
            (lookup(), worker.join().unwrap())
        });
        assert!(Arc::ptr_eq(node_of(&file), node_of(&alias)));
        assert_eq!(*mock.duplicates.lock(), 1);
        let prepared = PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(fs.clone());
        let fd = file.open(OpenFlags(OpenFlags::O_RDONLY), prepared).unwrap();
        drop(alias);
        assert!(mock.forgets.lock().is_empty());
        assert!(fs.core.nodes.lock().root.is_some());
        drop(fd);
        assert_eq!(&*mock.forgets.lock(), &[(42, 2)]);
        assert!(fs.core.nodes.lock().root.is_none());

        // A disagreeing type must balance only the new lookup.
        let directory = fs.lookup(&root, "subdir").unwrap();
        assert!(matches!(fs.lookup(&root, "43"), Err(FsError::Io)));
        assert!(directory.is_dir());
        assert_eq!(&*mock.forgets.lock(), &[(42, 2), (43, 1)]);
        drop(directory);
        assert_eq!(&*mock.forgets.lock(), &[(42, 2), (43, 1), (43, 1)]);
        assert_eq!(*mock.duplicates.lock(), 1);
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn virtiofs_post_lookup_allocation_failures_balance_forget() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let (fs, mock) = mount_node_test();
        let root = fs.root_inode();
        mock.forgets.lock().try_reserve_exact(3).unwrap();
        // Candidate Arc, index Box, and inode wrapper after publication.
        for index in 0..3 {
            *mock.fail_after_lookup.lock() = Some(index);
            let result = fs.lookup(&root, "hello.txt");
            assert!(crate::allocation_probe::finish_failure());
            assert!(matches!(result, Err(FsError::NoMem)));
            assert!(fs.core.nodes.lock().root.is_none());
            assert_eq!(mock.forgets.lock().len(), index + 1);
            assert_eq!(mock.forgets.lock()[index], (42, 1));
        }
        assert_eq!(*mock.duplicates.lock(), 0);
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
            ..Default::default()
        });
        register_virtio_fs_transport(mock.clone());
        let fs = VirtioFs::try_new("hostshare").expect("mount virtiofs with live transport");
        assert_eq!(fs.fs_type(), "virtiofs");
        assert!(fs.is_userspace_blocking());
        assert!(is_virtiofs_inode(fs.root_inode().as_ref()));
        assert_eq!(fs.tag(), "hostshare");
        assert_eq!(fs.core.session.lock().negotiated_major, 7);
        assert_eq!(fs.core.session.lock().negotiated_minor, 31);
        assert_eq!(fs.core.session.lock().negotiated_max_write, 8192);
        assert_eq!(fs.core.session.lock().in_flight_count(), 0);
        // FUSE 7.31 does not support FUSE_SYNCFS.
        assert!(matches!(fs.sync(), Err(FsError::NotSupported)));

        let root = fs.root_inode();
        let root_st = root.stat().expect("FUSE_GETATTR root");
        assert!(root_st.mode.is_dir());
        assert_eq!(root_st.mode.perm, 0o700);
        assert_eq!((root_st.uid, root_st.gid), (2000, 2001));
        assert_eq!(
            (root_st.atime.sec, root_st.atime.nsec),
            (1_700_000_010, 444)
        );
        assert_eq!(
            (root_st.mtime.sec, root_st.mtime.nsec),
            (1_700_000_020, 555)
        );
        assert_eq!(
            (root_st.ctime.sec, root_st.ctime.nsec),
            (1_700_000_030, 666)
        );
        assert!(matches!(
            fs.lookup(&root, "negative"),
            Err(FsError::NotFound)
        ));
        assert!(matches!(fs.lookup(&root, "badroot"), Err(FsError::Io)));
        assert_eq!(root.stat().unwrap().mode.perm, 0o700);
        assert!(!mock.forgets.lock().iter().any(|(ino, _)| *ino == 0));
        // Verify failed round-trip releases its in-flight slot cleanly.
        mock.fail_next.store(true, Ordering::Release);
        assert!(matches!(fs.lookup(&root, "hello.txt"), Err(FsError::Io)));
        assert_eq!(fs.core.session.lock().in_flight_count(), 0);

        let file = fs.lookup(&root, "hello.txt").expect("FUSE_LOOKUP hit");
        assert_eq!(file.ino(), 42);
        let st = file.stat().unwrap();
        assert_eq!(st.size, 15);
        assert_eq!(st.blocks, 8);
        assert_eq!(st.nlink, 3);
        assert!(st.mode.is_file());
        assert_eq!(st.mode.perm, 0o4644);
        assert_eq!((st.uid, st.gid), (1000, 1001));
        assert_eq!((st.atime.sec, st.atime.nsec), (1_700_000_001, 111));
        assert_eq!((st.mtime.sec, st.mtime.nsec), (1_700_000_002, 222));
        assert_eq!((st.ctime.sec, st.ctime.nsec), (1_700_000_003, 333));
        // Verify Linux FUSE wire bit for FATTR_FH is bit 6 (0x40), not bit 7 (FATTR_ATIME_NOW),
        // including on a handle-backed FUSE_SETATTR wire request.
        assert_eq!(FATTR_FH, 1 << 6);
        fs.core
            .fuse_setattr_size(42, Some(77), 12)
            .expect("handle-backed FUSE_SETATTR");
        assert!(mock
            .setattr_seen
            .lock()
            .contains(&(FATTR_SIZE | (1 << 6), 77)));
        fs.core
            .fuse_setattr_size(42, None, 15)
            .expect("restore size");

        // Second lookup shares node state and increments nlookup.
        let file2 = fs.lookup(&root, "hello.txt").expect("second FUSE_LOOKUP");
        file.truncate(5).expect("FUSE_SETATTR truncate");
        assert_eq!(file2.stat().unwrap().size, 5);
        file.write_at(5, b" virtiofs!").expect("restore length");

        let link = fs.lookup(&root, "link.txt").expect("FUSE_LOOKUP symlink");
        let mut target_buf = [0u8; 32];
        let link_n = link.read_at(0, &mut target_buf).expect("FUSE_READLINK");
        assert_eq!(&target_buf[..link_n], b"hello.txt");
        drop(link);
        assert!(mock.forgets.lock().contains(&(44, 1)));

        let subdir = fs.lookup(&root, "subdir").expect("FUSE_LOOKUP subdir");
        let sub_st = subdir.stat().unwrap();
        assert!(sub_st.mode.is_dir());
        assert_eq!(sub_st.mode.perm, 0o755);
        assert_eq!((sub_st.uid, sub_st.gid), (500, 501));

        // Verify directory reading via FUSE_OPENDIR / FUSE_READDIR / FUSE_RELEASEDIR,
        // including opaque decreasing directory cookies (0 -> 40 -> 13 -> EOF).
        let (next_off, de) = root.readdir(0).expect("readdir").expect("entry");
        assert_eq!(next_off, 40);
        assert_eq!(de.name.as_str(), "hello.txt");
        assert_eq!(de.ino, 42);
        let (next_off2, de2) = root.readdir(next_off).expect("readdir 2").expect("entry 2");
        assert_eq!(next_off2, 13);
        assert_eq!(de2.name.as_str(), "subdir");
        assert_eq!(de2.ino, 43);
        assert!(root.readdir(next_off2).expect("readdir eof").is_none());
        assert!(mock.released_fhs.lock().contains(&88));

        let mut buf = [0u8; 32];
        let n = file.read_at(0, &mut buf).expect("FUSE_READ");
        assert_eq!(&buf[..n], b"hello virtiofs!");
        assert_eq!(file.write_at(6, b"Nilix!!!").expect("FUSE_WRITE"), 8);
        let n2 = file.read_at(0, &mut buf).expect("FUSE_READ after write");
        assert_eq!(&buf[..n2], b"hello Nilix!!!!");
        assert!(mock.released_fhs.lock().contains(&77));
        assert!(matches!(fs.lookup(&root, "absent"), Err(FsError::NotFound)));

        drop(file);
        drop(file2);
        assert!(mock.forgets.lock().contains(&(42, 2)));

        unregister_virtio_fs_transport("hostshare");
        assert!(matches!(
            VirtioFs::try_new("hostshare"),
            Err(FsError::NoDevice)
        ));
    }

    struct BatchReaddirTransport {
        tag: &'static str,
        total_entries: usize,
        inject_bad_name: Mutex<Option<&'static [u8]>>,
        opendir_count: core::sync::atomic::AtomicUsize,
        readdir_count: core::sync::atomic::AtomicUsize,
        releasedir_count: core::sync::atomic::AtomicUsize,
    }

    impl VirtioFsTransport for BatchReaddirTransport {
        fn tag(&self) -> &str {
            self.tag
        }

        // lint-fallible-fn: INFALLIBLE-OK(hosted unit test mock virtiofs transport)
        fn submit_fuse_request(&self, req: &[u8]) -> Result<Vec<u8>, ()> {
            let hdr = FuseInHeader::decode(req).ok_or(())?;
            let req_body = &req[40..];
            let mut out = Vec::new();
            match hdr.opcode {
                FUSE_INIT => {
                    let resp = FuseOutHeader {
                        len: 40,
                        error: 0,
                        unique: hdr.unique,
                    };
                    out.extend_from_slice(&resp.encode());
                    out.extend_from_slice(&7u32.to_le_bytes());
                    out.extend_from_slice(&31u32.to_le_bytes());
                    out.extend_from_slice(&0u32.to_le_bytes());
                    out.extend_from_slice(&0u32.to_le_bytes());
                    out.extend_from_slice(&12u16.to_le_bytes());
                    out.extend_from_slice(&9u16.to_le_bytes());
                    out.extend_from_slice(&8192u32.to_le_bytes());
                }
                FUSE_OPENDIR => {
                    // lint-fetch-add: allow (test opendir counter)
                    self.opendir_count.fetch_add(1, Ordering::SeqCst);
                    let resp = FuseOutHeader {
                        len: 32,
                        error: 0,
                        unique: hdr.unique,
                    };
                    out.extend_from_slice(&resp.encode());
                    out.extend_from_slice(&99u64.to_le_bytes());
                    out.extend_from_slice(&0u32.to_le_bytes());
                    out.extend_from_slice(&0u32.to_le_bytes());
                }
                FUSE_RELEASEDIR => {
                    // lint-fetch-add: allow (test releasedir counter)
                    self.releasedir_count.fetch_add(1, Ordering::SeqCst);
                    let resp = FuseOutHeader {
                        len: 16,
                        error: 0,
                        unique: hdr.unique,
                    };
                    out.extend_from_slice(&resp.encode());
                }
                FUSE_READDIR => {
                    // lint-fetch-add: allow (test readdir counter)
                    self.readdir_count.fetch_add(1, Ordering::SeqCst);
                    let off = u64::from_le_bytes(req_body[8..16].try_into().unwrap()) as usize;
                    let max_sz = u32::from_le_bytes(req_body[16..20].try_into().unwrap()) as usize;
                    let mut payload = Vec::new();
                    if let Some(bad) = *self.inject_bad_name.lock() {
                        let rec_len = (24 + bad.len() + 7) & !7;
                        payload.resize(rec_len, 0);
                        payload[0..8].copy_from_slice(&500u64.to_le_bytes());
                        payload[8..16].copy_from_slice(&1u64.to_le_bytes());
                        payload[16..20].copy_from_slice(&(bad.len() as u32).to_le_bytes());
                        payload[20..24].copy_from_slice(&8u32.to_le_bytes());
                        payload[24..24 + bad.len()].copy_from_slice(bad);
                    } else {
                        let mut idx = off;
                        while idx < self.total_entries {
                            let name = alloc::format!("vfile_{:04}", idx);
                            let rec_len = (24 + name.len() + 7) & !7;
                            if payload.len() + rec_len > max_sz {
                                break;
                            }
                            let start = payload.len();
                            payload.resize(start + rec_len, 0);
                            payload[start..start + 8]
                                .copy_from_slice(&((2000 + idx) as u64).to_le_bytes());
                            payload[start + 8..start + 16]
                                .copy_from_slice(&((idx + 1) as u64).to_le_bytes());
                            payload[start + 16..start + 20]
                                .copy_from_slice(&(name.len() as u32).to_le_bytes());
                            payload[start + 20..start + 24].copy_from_slice(&8u32.to_le_bytes());
                            payload[start + 24..start + 24 + name.len()]
                                .copy_from_slice(name.as_bytes());
                            idx += 1;
                        }
                    }
                    let resp = FuseOutHeader {
                        len: (16 + payload.len()) as u32,
                        error: 0,
                        unique: hdr.unique,
                    };
                    out.extend_from_slice(&resp.encode());
                    out.extend_from_slice(&payload);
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
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test verifying virtiofs batched readdir and name validation)
    fn virtiofs_open_dir_batches_1000_entries_and_rejects_bad_dirent_names() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        const TOTAL: usize = 1000;
        let mock = Arc::new(BatchReaddirTransport {
            tag: "batchdir",
            total_entries: TOTAL,
            inject_bad_name: Mutex::new(None),
            opendir_count: core::sync::atomic::AtomicUsize::new(0),
            readdir_count: core::sync::atomic::AtomicUsize::new(0),
            releasedir_count: core::sync::atomic::AtomicUsize::new(0),
        });
        register_virtio_fs_transport(mock.clone());
        let fs = VirtioFs::try_new("batchdir").expect("mount batchdir");
        let root = fs.root_inode();
        let prepared = PreparedFileHandle::try_new()
            .expect("prepared")
            .bind_filesystem(fs.clone());
        let fd = root
            .clone()
            .open(OpenFlags(OpenFlags::O_RDONLY), prepared)
            .expect("open virtiofs dir");
        let fh = fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("FileHandle");
        let open_dir = fh.inode();

        let mut names = Vec::new();
        let mut off = 0usize;
        while let Some((next, ent)) = open_dir.readdir(off).expect("virtiofs readdir") {
            names.push(ent.name);
            off = next;
        }
        assert_eq!(names.len(), TOTAL);
        assert_eq!(names[0], "vfile_0000");
        assert_eq!(names[TOTAL - 1], "vfile_0999");

        drop(fd);
        assert_eq!(mock.opendir_count.load(Ordering::SeqCst), 1);
        assert_eq!(mock.releasedir_count.load(Ordering::SeqCst), 1);
        let rcnt = mock.readdir_count.load(Ordering::SeqCst);
        assert!(
            rcnt <= 12,
            "expected ~11 virtiofs FUSE_READDIR batches for 1,000 entries, got {}",
            rcnt
        );

        // Verify dirent names containing '/' or NUL are rejected fail-closed (#466 vfs-otherfs-24).
        for bad in [b"evil/slash".as_slice(), b"evil\0nul".as_slice()] {
            *mock.inject_bad_name.lock() = Some(bad);
            assert!(matches!(root.readdir(0), Err(FsError::Io)));
        }

        unregister_virtio_fs_transport("batchdir");
    }
}
