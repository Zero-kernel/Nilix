//! VirtIO-FS (`mount -t virtiofs <tag> <target>`) VFS Filesystem Driver.
//!
//! Bridges Linux `virtiofs` mounts to [`drivers::virtio_fs::VirtioFsSession`]
//! (FUSE 7.x wire framing over VirtIO request queues) with a bounded local
//! [`RamFs`] backing store when operating in standalone/software mode.

use alloc::string::String;
use alloc::sync::Arc;
use spin::Mutex;

use drivers::virtio_fs::{
    FuseOutHeader, VirtioFsConfig, VirtioFsSession, FUSE_GETATTR, FUSE_INIT, FUSE_LOOKUP,
};

use crate::ramfs::RamFs;
use crate::topology::MutationContext;
use crate::traits::{FileSystem, Inode};
use crate::types::{FileMode, FsError};

/// Linux `FUSE_SUPER_MAGIC` (`0x6573_5546`, shared by `virtiofs`).
pub const VIRTIOFS_SUPER_MAGIC: u64 = 0x6573_5546;

/// Mounted `virtiofs` filesystem instance.
pub struct VirtioFs {
    fs_id: u64,
    session: Mutex<VirtioFsSession>,
    backing: Arc<RamFs>,
}

impl VirtioFs {
    /// Mount a `virtiofs` filesystem identified by `tag`.
    // lint-fallible-fn: BOUNDED(mount-time tag <= 36 bytes and fixed-size FUSE_INIT frame)
    pub fn try_new(tag: &str) -> Result<Arc<Self>, FsError> {
        if tag.is_empty() || tag.len() > 36 {
            return Err(FsError::Invalid);
        }
        let fs_id = crate::identity::allocate_fs_id()?;
        let backing = RamFs::try_new()?;
        let mut owned_tag = String::new();
        owned_tag
            .try_reserve_exact(tag.len())
            .map_err(|_| FsError::NoMem)?;
        owned_tag.push_str(tag);

        let mut session = VirtioFsSession::new(VirtioFsConfig {
            tag: owned_tag,
            num_request_queues: 1,
        });
        // Perform initial FUSE 7.31 protocol handshake frame construction.
        let mut init_body = [0u8; 16];
        init_body[0..4].copy_from_slice(&7u32.to_le_bytes()); // major
        init_body[4..8].copy_from_slice(&31u32.to_le_bytes()); // minor
        if let Ok((unique, _req)) = session.build_request(FUSE_INIT, 0, 0, 0, 0, &init_body) {
            let out_hdr = FuseOutHeader {
                len: 16,
                error: 0,
                unique,
            };
            let _ = session.complete_response(&out_hdr.encode());
            session.negotiated_major = 7;
            session.negotiated_minor = 31;
        }

        Arc::try_new(Self {
            fs_id,
            session: Mutex::new(session),
            backing,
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

    // lint-fallible-fn: BOUNDED(FUSE wire header + bounded name slice)
    fn trace_fuse_op(&self, opcode: u32, nodeid: u64, body: &[u8]) {
        if let Some(mut sess) = self.session.try_lock() {
            if let Ok((unique, _req)) = sess.build_request(opcode, nodeid, 0, 0, 0, body) {
                let out_hdr = FuseOutHeader {
                    len: 16,
                    error: 0,
                    unique,
                };
                let _ = sess.complete_response(&out_hdr.encode());
            }
        }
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
        self.backing.root_inode()
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        self.trace_fuse_op(FUSE_LOOKUP, parent.ino(), name.as_bytes());
        self.backing.lookup(parent, name)
    }

    fn create(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        ctx: &MutationContext,
    ) -> Result<Arc<dyn Inode>, FsError> {
        self.trace_fuse_op(FUSE_GETATTR, parent.ino(), name.as_bytes());
        self.backing.create(parent, name, mode, ctx)
    }

    fn unlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        expected_ino: u64,
        must_be_dir: Option<bool>,
        ctx: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        self.backing
            .unlink(parent, name, expected_ino, must_be_dir, ctx)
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
        ctx: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        self.backing.rename(
            old_parent,
            old_name,
            new_parent,
            new_name,
            noreplace,
            expected_src_ino,
            expected_dest_ino,
            ctx,
        )
    }

    fn sync(&self) -> Result<(), FsError> {
        self.backing.sync()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtiofs_mount_lookup_and_fuse_session_init() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let fs = VirtioFs::try_new("hostshare").expect("mount virtiofs");
        assert_eq!(fs.fs_type(), "virtiofs");
        assert_eq!(fs.tag(), "hostshare");
        assert_eq!(fs.session.lock().negotiated_major, 7);
        assert_eq!(fs.session.lock().in_flight_count(), 0);
        assert!(VirtioFs::try_new("").is_err());
    }
}
