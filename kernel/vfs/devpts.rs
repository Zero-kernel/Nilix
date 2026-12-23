//! Pseudo-terminal slave filesystem (`devpts`, mounted at `/dev/pts`).
//!
//! Dynamically exposes live PTY slave character device nodes `/dev/pts/<N>`
//! (major 136, minor `N`) backed by `kernel_core::pty`.

use crate::topology::MutationContext;
use crate::traits::{FileSystem, Inode, PreparedFileHandle};
use crate::types::{DirEntry, FileMode, FileType, FsError, OpenFlags, SetAttr, Stat, TimeSpec};
use alloc::string::String;
use alloc::sync::{Arc, Weak};
use core::any::Any;
use core::fmt::Write as _;
use kernel_core::pty::{self, DEVPTS_MAJOR, MAX_PTYS};
use kernel_core::FileDescriptor;
use mm::{arc_charge_bytes, try_reserve_heap, HeapCharge, HeapClass};

static PRIMARY_DEVPTS: spin::Mutex<Weak<DevPtsFs>> = spin::Mutex::new(Weak::new());

/// `devpts` virtual filesystem exposing `/dev/pts/<N>` slave nodes.
pub struct DevPtsFs {
    fs_id: u64,
    root: Arc<DevPtsRootInode>,
}

impl DevPtsFs {
    /// Fallibly allocate a new `devpts` filesystem instance.
    pub fn try_new() -> Result<Arc<Self>, FsError> {
        let fs_id = crate::identity::allocate_fs_id()?;
        let root_charge_bytes =
            arc_charge_bytes::<DevPtsRootInode>().map_err(|_| FsError::NoMem)?;
        let fs_charge_bytes = arc_charge_bytes::<Self>().map_err(|_| FsError::NoMem)?;
        let total = root_charge_bytes
            .checked_add(fs_charge_bytes)
            .ok_or(FsError::NoMem)?;
        let reservation = try_reserve_heap(HeapClass::Vfs, total).map_err(|_| FsError::NoMem)?;
        let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
        let root = Arc::try_new(DevPtsRootInode {
            fs_id,
            ino: 1,
            _heap_charge: charge,
        })
        .map_err(|_| FsError::NoMem)?;
        let fs = Arc::try_new(Self { fs_id, root }).map_err(|_| FsError::NoMem)?;
        let mut primary = PRIMARY_DEVPTS.lock();
        if primary.strong_count() == 0 {
            *primary = Arc::downgrade(&fs);
        }
        Ok(fs)
    }

    /// Boot-time infallible wrapper (matches `DevFs::new` / `CgroupFs::new`).
    pub fn new() -> Arc<Self> {
        Self::try_new().expect("devpts: boot initialization failed")
    }
}

/// Open a PTY slave descriptor directly from `(index, generation, raw_flags)` for
/// `ioctl(master_fd, TIOCGPTPEER, flags)` without resolving `/dev/pts/<N>`.
pub fn open_slave_peer(
    index: u32,
    generation: u64,
    raw_flags: u32,
) -> Result<FileDescriptor, kernel_core::syscall::SyscallError> {
    use kernel_core::syscall::SyscallError;
    let devpts = PRIMARY_DEVPTS.lock().upgrade();
    let fs_id = devpts.as_ref().map(|fs| fs.fs_id).unwrap_or(0);
    let charge_bytes = arc_charge_bytes::<DevPtsSlaveInode>().map_err(|_| SyscallError::ENOMEM)?;
    let reservation =
        try_reserve_heap(HeapClass::Vfs, charge_bytes).map_err(|_| SyscallError::ENOMEM)?;
    let charge = reservation.commit().map_err(|_| SyscallError::ENOMEM)?;
    let inode = Arc::try_new(DevPtsSlaveInode {
        fs_id,
        index,
        generation,
        _heap_charge: charge,
    })
    .map_err(|_| SyscallError::ENOMEM)?;
    let mut prepared = PreparedFileHandle::try_new().map_err(|_| SyscallError::ENOMEM)?;
    if let Some(fs) = devpts {
        prepared = prepared.bind_filesystem(fs);
    }
    let open_flags = OpenFlags::new(raw_flags);
    inode.open(open_flags, prepared).map_err(|e| match e {
        FsError::NoMem => SyscallError::ENOMEM,
        FsError::NotFound => SyscallError::ENODEV,
        FsError::PermDenied => SyscallError::EACCES,
        FsError::NotPermitted => SyscallError::EPERM,
        FsError::Io => SyscallError::EIO,
        FsError::Invalid => SyscallError::EINVAL,
        _ => SyscallError::EIO,
    })
}

impl FileSystem for DevPtsFs {
    fn sync(&self) -> Result<(), FsError> {
        Ok(())
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "devpts"
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        Arc::clone(&self.root) as Arc<dyn Inode>
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        if parent.ino() != 1 {
            return Err(FsError::NotDir);
        }
        let index = parse_canonical_pty_index(name).ok_or(FsError::NotFound)?;
        let info = pty::lookup_active_pty(index).ok_or(FsError::NotFound)?;
        let charge_bytes = arc_charge_bytes::<DevPtsSlaveInode>().map_err(|_| FsError::NoMem)?;
        let reservation =
            try_reserve_heap(HeapClass::Vfs, charge_bytes).map_err(|_| FsError::NoMem)?;
        let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
        let inode = Arc::try_new(DevPtsSlaveInode {
            fs_id: self.fs_id,
            index: info.index,
            generation: info.generation,
            _heap_charge: charge,
        })
        .map_err(|_| FsError::NoMem)?;
        Ok(inode as Arc<dyn Inode>)
    }
}

/// Parse a strict canonical decimal PTY index (`"0"`, `"1"`, ..., `< MAX_PTYS`).
/// Rejects leading zeros (`"00"`, `"01"`), signs (`"+0"`), and non-ASCII digits.
fn parse_canonical_pty_index(name: &str) -> Option<u32> {
    if name.is_empty() || name.len() > 10 {
        return None;
    }
    let bytes = name.as_bytes();
    if bytes.len() > 1 && bytes[0] == b'0' {
        return None;
    }
    if !bytes.iter().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let index: u32 = name.parse().ok()?;
    if (index as usize) >= MAX_PTYS {
        return None;
    }
    Some(index)
}

#[inline]
fn make_dev(major: u32, minor: u32) -> u32 {
    ((major & 0xFFF) << 8) | (minor & 0xFF) | ((minor & 0xFFF00) << 12)
}

/// Root directory inode of `devpts` (`/dev/pts`).
struct DevPtsRootInode {
    fs_id: u64,
    ino: u64,
    _heap_charge: HeapCharge,
}

impl Inode for DevPtsRootInode {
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
            mode: FileMode::directory(0o755),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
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
        let Some(index) = pty::nth_active_pty(offset) else {
            return Ok(None);
        };
        let mut name = String::new();
        name.try_reserve(12).map_err(|_| FsError::NoMem)?;
        let _ = write!(&mut name, "{index}");
        Ok(Some((
            offset + 1,
            DirEntry {
                name,
                ino: 2 + index as u64,
                file_type: FileType::CharDevice,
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

/// Dynamic slave character device inode (`/dev/pts/<index>`).
pub(crate) struct DevPtsSlaveInode {
    fs_id: u64,
    index: u32,
    generation: u64,
    _heap_charge: HeapCharge,
}

impl Inode for DevPtsSlaveInode {
    fn ino(&self) -> u64 {
        2 + self.index as u64
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let (uid, gid, mode) = match pty::lookup_active_pty(self.index) {
            Some(info) if info.generation == self.generation => (info.uid, info.gid, info.mode),
            _ => (0, 0, 0o600),
        };
        Ok(Stat {
            dev: self.fs_id,
            ino: 2 + self.index as u64,
            mode: FileMode::char_device(mode),
            nlink: 1,
            uid,
            gid,
            rdev: make_dev(DEVPTS_MAJOR, self.index),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn setattr(&self, attr: &SetAttr, _context: &MutationContext<'_>) -> Result<(), FsError> {
        if attr.atime.is_some() || attr.mtime.is_some() {
            return Err(FsError::NotSupported);
        }
        pty::set_slave_attrs(
            self.index,
            self.generation,
            attr.mode,
            attr.uid,
            attr.gid,
            attr.clear_setid,
        )
        .map_err(syscall_to_fs_error)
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
        let prepared = prepared.try_reserve_extra()?;
        let endpoint = pty::open_slave(self.index, self.generation).map_err(syscall_to_fs_error)?;
        let inode: Arc<dyn Inode> = self;
        prepared.finalize_pty(inode, flags, endpoint)
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::Io)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::Io)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) fn syscall_to_fs_error(err: kernel_core::syscall::SyscallError) -> FsError {
    use kernel_core::syscall::SyscallError;
    match err {
        SyscallError::EAGAIN => FsError::Again,
        SyscallError::EINTR => FsError::Interrupted,
        SyscallError::ENOMEM => FsError::NoMem,
        SyscallError::ENOSPC => FsError::NoSpace,
        SyscallError::ENXIO => FsError::NoDevice,
        SyscallError::EACCES => FsError::PermDenied,
        SyscallError::EPERM => FsError::NotPermitted,
        SyscallError::EINVAL => FsError::Invalid,
        SyscallError::EBADF => FsError::BadFd,
        SyscallError::EPIPE => FsError::Pipe,
        _ => FsError::Io,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::FileHandle;

    #[test]
    fn devpts_lists_and_opens_unlocked_slave() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let devpts = DevPtsFs::try_new().expect("devpts");
        let root = devpts.root_inode();

        // Allocate a PTY master directly via kernel_core::pty.
        let master = pty::allocate_pty(1000, 1000).expect("allocate pty");
        let idx = master.index();
        let name = alloc::format!("{idx}");

        // Lookup succeeds and reports char device 136:<idx>.
        let slave_inode = devpts.lookup(&root, &name).expect("lookup /dev/pts/<N>");
        let st = slave_inode.stat().expect("stat slave");
        assert!(st.mode.is_char_device());
        assert_eq!(st.rdev, make_dev(DEVPTS_MAJOR, idx));
        assert_eq!(st.uid, 1000);

        // Leading-zero or invalid names are rejected.
        assert_eq!(devpts.lookup(&root, "00").err(), Some(FsError::NotFound));
        assert_eq!(devpts.lookup(&root, "abc").err(), Some(FsError::NotFound));

        // Readdir lists our active PTY.
        let mut found = false;
        let mut off = 0usize;
        while let Some((next, entry)) = root.readdir(off).expect("readdir") {
            if entry.name == name {
                assert_eq!(entry.file_type, FileType::CharDevice);
                found = true;
            }
            off = next;
        }
        assert!(found, "devpts readdir must contain active PTY {name}");

        // Opening locked slave fails with FsError::Io.
        let prepared_locked = PreparedFileHandle::try_new()
            .expect("prep")
            .bind_filesystem(devpts.clone());
        assert_eq!(
            Arc::clone(&slave_inode)
                .open(OpenFlags::new(OpenFlags::O_RDWR), prepared_locked)
                .err(),
            Some(FsError::Io)
        );

        // Unlock via PtyPair and open slave through devpts.
        let pair = pty::get_pty_by_generation(master.generation()).expect("pair");
        pair.set_locked(false);
        let prepared = PreparedFileHandle::try_new()
            .expect("prep")
            .bind_filesystem(devpts.clone());
        let slave_fd = slave_inode
            .open(
                OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK | OpenFlags::O_NOCTTY),
                prepared,
            )
            .expect("open unlocked slave");
        let slave_fh = slave_fd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle");
        assert!(slave_fh.is_pty());

        // Round-trip through master -> slave -> master.
        assert_eq!(master.write(b"ping\n", true).unwrap(), 5);
        let mut buf = [0u8; 32];
        let n = slave_fh.read(&mut buf).expect("slave read");
        assert_eq!(&buf[..n], b"ping\n");
        assert_eq!(slave_fh.write(b"pong\n").expect("slave write"), 5);

        let mut master_out = alloc::vec![0u8; 32];
        let mut collected = alloc::vec::Vec::new();
        let m = master
            .read_with_commit(&mut master_out, true, &mut |b| {
                collected.extend_from_slice(b);
                Ok(())
            })
            .expect("master read");
        assert_eq!(m, collected.len());
        // Contains echoed "ping\r\n" + slave output "pong\r\n".
        assert_eq!(collected.as_slice(), b"ping\r\npong\r\n");

        use kernel_core::process::FileOps as _;
        let (first_gen, _first_pin) = slave_fh
            .landlock_inode_pin(st.dev, st.ino)
            .expect("pin live devpts slave");
        assert_eq!(first_gen, master.generation());

        drop(slave_fd);
        drop(master);
        drop(pair);
        assert_eq!(devpts.lookup(&root, &name).err(), Some(FsError::NotFound));

        // Recycling the same PTY index while the old Landlock rule pin is alive
        // reuses `(dev, ino)` but MUST carry a distinct `landlock_generation()`.
        let reused_master = pty::allocate_pty(1000, 1000).expect("reallocate pty");
        if reused_master.index() == idx {
            let reused_slave = devpts
                .lookup(&root, &name)
                .expect("lookup recycled /dev/pts/<N>");
            assert_eq!(reused_slave.fs_id(), st.dev);
            assert_eq!(reused_slave.ino(), st.ino);
            assert_eq!(
                reused_slave.landlock_generation(),
                Some(reused_master.generation())
            );
            assert_ne!(reused_slave.landlock_generation(), Some(first_gen));
        }
        drop(reused_master);
    }
}
