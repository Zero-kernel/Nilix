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
use spin::Mutex;

use drivers::virtio_fs::{
    lookup_virtio_fs_transport, VirtioFsConfig, VirtioFsSession, VirtioFsTransport, FUSE_GETATTR,
    FUSE_INIT, FUSE_LOOKUP,
};

use kernel_core::FileDescriptor;

use crate::topology::MutationContext;
use crate::traits::{FileSystem, Inode, PreparedFileHandle};
use crate::types::{FileMode, FsError, OpenFlags, Stat, TimeSpec};

/// Linux `FUSE_SUPER_MAGIC` (`0x6573_5546`, shared by `virtiofs`).
pub const VIRTIOFS_SUPER_MAGIC: u64 = 0x6573_5546;

const FUSE_ROOT_ID: u64 = 1;

/// Mounted `virtiofs` filesystem instance bound to a live VirtIO-FS transport.
pub struct VirtioFs {
    fs_id: u64,
    session: Mutex<VirtioFsSession>,
    transport: Arc<dyn VirtioFsTransport>,
    root: Arc<VirtioFsInode>,
}

struct VirtioFsInode {
    fs_id: u64,
    nodeid: u64,
    mode: FileMode,
    size: u64,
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
        Ok(Stat {
            dev: self.fs_id,
            ino: self.nodeid,
            mode: self.mode,
            nlink: if self.mode.is_dir() { 2 } else { 1 },
            uid: 0,
            gid: 0,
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
        Ok(prepared.finalize(inode, flags, false))
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        if self.mode.is_dir() {
            return Err(FsError::IsDir);
        }
        Err(FsError::NotSupported)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        if self.mode.is_dir() {
            return Err(FsError::IsDir);
        }
        Err(FsError::NotSupported)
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
        let (_unique, req_frame) = session
            .build_request(FUSE_INIT, 0, 0, 0, 0, &init_body)
            .map_err(|_| FsError::Io)?;
        let resp_frame = transport
            .submit_fuse_request(&req_frame)
            .map_err(|_| FsError::Io)?;
        let (out_hdr, out_body) = session
            .complete_response(&resp_frame)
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

        let root = Arc::try_new(VirtioFsInode {
            fs_id,
            nodeid: FUSE_ROOT_ID,
            mode: FileMode::directory(0o755),
            size: 0,
        })
        .map_err(|_| FsError::NoMem)?;

        Arc::try_new(Self {
            fs_id,
            session: Mutex::new(session),
            transport,
            root,
        })
        .map_err(|_| FsError::NoMem)
    }

    /// Return the configured VirtIO-FS mount tag.
    pub fn tag(&self) -> String {
        let sess = self.session.lock();
        let mut out = String::new();
        if out.try_reserve_exact(sess.config.tag.len()).is_ok() {
            out.push_str(&sess.config.tag);
        }
        out
    }

    // lint-fallible-fn: BOUNDED(FUSE wire header + bounded name/request slice)
    fn round_trip_fuse(&self, opcode: u32, nodeid: u64, body: &[u8]) -> Result<Vec<u8>, FsError> {
        let req_frame = {
            let mut sess = self.session.lock();
            sess.build_request(opcode, nodeid, 0, 0, 0, body)
                .map_err(|_| FsError::Busy)?
                .1
        };
        let resp_frame = self
            .transport
            .submit_fuse_request(&req_frame)
            .map_err(|_| FsError::Io)?;
        let mut sess = self.session.lock();
        let (out_hdr, out_body) = sess
            .complete_response(&resp_frame)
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
        // struct fuse_entry_out: nodeid at offset 0 (u64), attr at offset 40:
        // attr.size at 40+8=48 (u64), attr.mode at 40+56=96 (u32).
        if body.len() < 100 {
            return Err(FsError::Io);
        }
        let nodeid = u64::from_le_bytes(body[0..8].try_into().map_err(|_| FsError::Io)?);
        let size = u64::from_le_bytes(body[48..56].try_into().map_err(|_| FsError::Io)?);
        let raw_mode = u32::from_le_bytes(body[96..100].try_into().map_err(|_| FsError::Io)?);
        let perm = (raw_mode & 0o7777) as u16;
        let mode = if (raw_mode & 0o170000) == 0o040000 {
            FileMode::directory(perm)
        } else {
            FileMode::regular(perm)
        };
        let inode = Arc::try_new(VirtioFsInode {
            fs_id: self.fs_id,
            nodeid,
            mode,
            size,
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
        let _ = self.round_trip_fuse(FUSE_GETATTR, FUSE_ROOT_ID, &[])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use drivers::virtio_fs::{
        register_virtio_fs_transport, unregister_virtio_fs_transport, FuseInHeader, FuseOutHeader,
    };

    struct MockFuseTransport {
        tag: &'static str,
    }

    impl VirtioFsTransport for MockFuseTransport {
        fn tag(&self) -> &str {
            self.tag
        }

        // lint-fallible-fn: BOUNDED(test mock FUSE reply <= 116 bytes)
        fn submit_fuse_request(&self, req_frame: &[u8]) -> Result<Vec<u8>, ()> {
            let hdr = FuseInHeader::decode(req_frame).ok_or(())?;
            let mut out = Vec::new();
            match hdr.opcode {
                FUSE_INIT => {
                    let resp = FuseOutHeader {
                        len: 24,
                        error: 0,
                        unique: hdr.unique,
                    };
                    out.extend_from_slice(&resp.encode());
                    out.extend_from_slice(&7u32.to_le_bytes());
                    out.extend_from_slice(&31u32.to_le_bytes());
                }
                FUSE_LOOKUP => {
                    let name = &req_frame[40..];
                    if name == b"hello.txt\0" {
                        let resp = FuseOutHeader {
                            len: 116,
                            error: 0,
                            unique: hdr.unique,
                        };
                        out.extend_from_slice(&resp.encode());
                        let mut entry = [0u8; 100];
                        entry[0..8].copy_from_slice(&42u64.to_le_bytes()); // nodeid
                        entry[48..56].copy_from_slice(&123u64.to_le_bytes()); // size
                        entry[96..100].copy_from_slice(&0o100644u32.to_le_bytes()); // regular mode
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

        // Register a live transport and verify real FUSE_INIT + FUSE_LOOKUP round-trips.
        register_virtio_fs_transport(Arc::new(MockFuseTransport { tag: "hostshare" }));
        let fs = VirtioFs::try_new("hostshare").expect("mount virtiofs with live transport");
        assert_eq!(fs.fs_type(), "virtiofs");
        assert_eq!(fs.tag(), "hostshare");
        assert_eq!(fs.session.lock().negotiated_major, 7);
        assert_eq!(fs.session.lock().negotiated_minor, 31);
        assert_eq!(fs.session.lock().in_flight_count(), 0);

        let root = fs.root_inode();
        let file = fs.lookup(&root, "hello.txt").expect("FUSE_LOOKUP hit");
        assert_eq!(file.ino(), 42);
        assert_eq!(file.stat().unwrap().size, 123);
        assert!(matches!(fs.lookup(&root, "absent"), Err(FsError::NotFound)));

        unregister_virtio_fs_transport("hostshare");
        assert!(matches!(
            VirtioFs::try_new("hostshare"),
            Err(FsError::NoDevice)
        ));
    }
}
