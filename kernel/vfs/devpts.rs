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
use kernel_core::pty::{self, DEVPTS_MAJOR, MAX_PTYS, PTMX_MAJOR, PTMX_MINOR};
use kernel_core::FileDescriptor;
use mm::{arc_charge_bytes, try_reserve_heap, AdmittedVec, HeapCharge, HeapClass};

/// Non-colliding inode number for `<devpts>/ptmx` (root is `1`, slaves are `2..2+MAX_PTYS`).
const DEVPTS_PTMX_INO: u64 = 2 + MAX_PTYS as u64;

/// Mount options governing a single `devpts` filesystem instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevPtsOptions {
    /// Optional forced host UID for newly allocated PTY slave nodes (`uid=`).
    pub uid: Option<u32>,
    /// Optional forced host GID for newly allocated PTY slave nodes (`gid=`).
    pub gid: Option<u32>,
    /// Permission bits for newly allocated PTY slave nodes (`mode=`, default `0o600`).
    pub mode: u16,
    /// Permission bits for `<devpts>/ptmx` (`ptmxmode=`, default `0o000`).
    pub ptmxmode: u16,
    /// Per-instance PTY cap (`max=`, default `MAX_PTYS`).
    pub max_ptys: usize,
}

impl Default for DevPtsOptions {
    fn default() -> Self {
        Self {
            uid: None,
            gid: None,
            mode: 0o600,
            ptmxmode: 0o000,
            max_ptys: MAX_PTYS,
        }
    }
}

static PRIMARY_DEVPTS: spin::Mutex<Weak<DevPtsFs>> = spin::Mutex::new(Weak::new());
static DEVPTS_INSTANCES: spin::Mutex<AdmittedVec<Weak<DevPtsFs>>> =
    spin::Mutex::new(AdmittedVec::new(HeapClass::Vfs));

/// Return the boot/primary `DevPtsFs` instance if still live.
pub(crate) fn primary_devpts() -> Option<Arc<DevPtsFs>> {
    PRIMARY_DEVPTS.lock().upgrade()
}

/// Look up a live `DevPtsFs` instance by its `fs_id`.
pub(crate) fn find_devpts_instance(fs_id: u64) -> Option<Arc<DevPtsFs>> {
    let mut instances = DEVPTS_INSTANCES.lock();
    let mut found = None;
    instances.retain(|w| {
        if let Some(arc) = w.upgrade() {
            if arc.fs_id == fs_id {
                found = Some(arc);
            }
            true
        } else {
            false
        }
    });
    found
}

/// `devpts` virtual filesystem exposing `/dev/pts/<N>` slave nodes and `/dev/pts/ptmx`.
pub struct DevPtsFs {
    fs_id: u64,
    options: DevPtsOptions,
    root: Arc<DevPtsRootInode>,
}

impl DevPtsFs {
    /// Fallibly allocate a new `devpts` filesystem instance with explicit mount options.
    pub fn try_new_with_options(options: DevPtsOptions) -> Result<Arc<Self>, FsError> {
        let options = DevPtsOptions {
            uid: options.uid,
            gid: options.gid,
            mode: options.mode & 0o777,
            ptmxmode: options.ptmxmode & 0o777,
            max_ptys: options.max_ptys,
        };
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
            options,
            _heap_charge: charge,
        })
        .map_err(|_| FsError::NoMem)?;
        let fs = Arc::try_new(Self {
            fs_id,
            options,
            root,
        })
        .map_err(|_| FsError::NoMem)?;
        {
            let mut instances = DEVPTS_INSTANCES.lock();
            instances.retain(|w| w.strong_count() > 0);
            instances
                .try_push(Arc::downgrade(&fs))
                .map_err(|_| FsError::NoMem)?;
        }
        let mut primary = PRIMARY_DEVPTS.lock();
        if primary.strong_count() == 0 {
            *primary = Arc::downgrade(&fs);
        }
        Ok(fs)
    }

    /// Fallibly allocate a new `devpts` filesystem instance with default options.
    pub fn try_new() -> Result<Arc<Self>, FsError> {
        Self::try_new_with_options(DevPtsOptions::default())
    }

    /// Boot-time infallible wrapper (matches `DevFs::new` / `CgroupFs::new`).
    pub fn new() -> Arc<Self> {
        Self::try_new().expect("devpts: boot initialization failed")
    }

    /// Return this instance's configured mount options.
    pub fn options(&self) -> DevPtsOptions {
        self.options
    }

    /// Allocate a PTY master endpoint scoped to this `devpts` instance, applying
    /// `uid=`, `gid=`, `mode=`, and `max=` mount options.
    pub fn allocate_master(
        &self,
        caller_uid: u32,
        caller_gid: u32,
    ) -> Result<pty::PtyEndpoint, FsError> {
        pty::allocate_pty_with_options(pty::PtyAllocOptions {
            devpts_instance: self.fs_id,
            owner_uid: self.options.uid.unwrap_or(caller_uid),
            owner_gid: self.options.gid.unwrap_or(caller_gid),
            mode: self.options.mode,
            max_ptys: self.options.max_ptys,
        })
        .map_err(syscall_to_fs_error)
    }
}

impl Drop for DevPtsFs {
    fn drop(&mut self) {
        if let Some(mut instances) = DEVPTS_INSTANCES.try_lock() {
            instances.retain(|w| w.strong_count() > 0);
        }
    }
}

/// Open a PTY slave descriptor directly from `(devpts_instance, index, generation, raw_flags)`
/// for `ioctl(master_fd, TIOCGPTPEER, flags)` without resolving `/dev/pts/<N>`.
pub fn open_slave_peer(
    devpts_instance: u64,
    index: u32,
    generation: u64,
    raw_flags: u32,
) -> Result<FileDescriptor, kernel_core::syscall::SyscallError> {
    use kernel_core::syscall::SyscallError;
    let devpts = if devpts_instance != pty::DEFAULT_DEVPTS_INSTANCE {
        find_devpts_instance(devpts_instance)
    } else {
        PRIMARY_DEVPTS.lock().upgrade()
    };
    let charge_bytes = arc_charge_bytes::<DevPtsSlaveInode>().map_err(|_| SyscallError::ENOMEM)?;
    let reservation =
        try_reserve_heap(HeapClass::Vfs, charge_bytes).map_err(|_| SyscallError::ENOMEM)?;
    let charge = reservation.commit().map_err(|_| SyscallError::ENOMEM)?;
    let inode = Arc::try_new(DevPtsSlaveInode {
        fs_id: devpts_instance,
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
        if name == "ptmx" {
            let charge_bytes = arc_charge_bytes::<DevPtsPtmxInode>().map_err(|_| FsError::NoMem)?;
            let reservation =
                try_reserve_heap(HeapClass::Vfs, charge_bytes).map_err(|_| FsError::NoMem)?;
            let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
            let inode = Arc::try_new(DevPtsPtmxInode {
                fs_id: self.fs_id,
                options: self.options,
                _heap_charge: charge,
            })
            .map_err(|_| FsError::NoMem)?;
            return Ok(inode as Arc<dyn Inode>);
        }
        let index = parse_canonical_pty_index(name).ok_or(FsError::NotFound)?;
        let info =
            pty::lookup_active_pty_in_instance(self.fs_id, index).ok_or(FsError::NotFound)?;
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
    options: DevPtsOptions,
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
        let pty_offset = if self.options.ptmxmode != 0 {
            if offset == 0 {
                let mut name = String::new();
                name.try_reserve(4).map_err(|_| FsError::NoMem)?;
                let _ = write!(&mut name, "ptmx");
                return Ok(Some((
                    1,
                    DirEntry {
                        name,
                        ino: DEVPTS_PTMX_INO,
                        file_type: FileType::CharDevice,
                    },
                )));
            }
            offset - 1
        } else {
            offset
        };
        let Some(index) = pty::nth_active_pty_in_instance(self.fs_id, pty_offset) else {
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

/// Per-instance PTY master multiplexer character device node (`<devpts>/ptmx`, 5:2).
pub(crate) struct DevPtsPtmxInode {
    fs_id: u64,
    options: DevPtsOptions,
    _heap_charge: HeapCharge,
}

impl Inode for DevPtsPtmxInode {
    fn ino(&self) -> u64 {
        DEVPTS_PTMX_INO
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: DEVPTS_PTMX_INO,
            mode: FileMode::char_device(self.options.ptmxmode),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(PTMX_MAJOR, PTMX_MINOR),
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
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        let prepared = prepared.try_reserve_extra()?;
        let (uid, gid) =
            crate::context::ptmx_owner(kernel_core::current_pid().ok_or(FsError::PermDenied)?)?;
        let endpoint = pty::allocate_pty_with_options(pty::PtyAllocOptions {
            devpts_instance: self.fs_id,
            owner_uid: self.options.uid.unwrap_or(uid),
            owner_gid: self.options.gid.unwrap_or(gid),
            mode: self.options.mode,
            max_ptys: self.options.max_ptys,
        })
        .map_err(syscall_to_fs_error)?;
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
        let (uid, gid, mode) = match pty::lookup_active_pty_in_instance(self.fs_id, self.index) {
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
        pty::set_slave_attrs_in_instance(
            self.fs_id,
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
        let endpoint = pty::open_slave_in_instance(self.fs_id, self.index, self.generation)
            .map_err(syscall_to_fs_error)?;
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

        // Allocate a PTY master scoped to this devpts instance.
        let master = devpts.allocate_master(1000, 1000).expect("allocate pty");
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
        let reused_master = devpts.allocate_master(1000, 1000).expect("reallocate pty");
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

    #[test]
    fn devpts_instances_isolate_ptys_and_honor_options() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let boot_pts = DevPtsFs::try_new().expect("boot devpts");
        let container_pts = DevPtsFs::try_new_with_options(DevPtsOptions {
            uid: Some(2000),
            gid: Some(5),
            mode: 0o620,
            ptmxmode: 0o666,
            max_ptys: 2,
        })
        .expect("container devpts");
        let plain_newinstance = DevPtsFs::try_new().expect("plain newinstance devpts");

        // Allocate a PTY on the boot instance (gets index 0).
        let boot_master = boot_pts.allocate_master(0, 0).expect("allocate boot pty");
        assert_eq!(boot_master.index(), 0);
        assert!(boot_pts.lookup(&boot_pts.root_inode(), "0").is_ok());

        // Plain newinstance (ptmxmode=0) has an empty readdir and cannot see boot PTY 0.
        assert!(plain_newinstance
            .root_inode()
            .readdir(0)
            .expect("readdir")
            .is_none());
        assert_eq!(
            plain_newinstance
                .lookup(&plain_newinstance.root_inode(), "0")
                .err(),
            Some(FsError::NotFound)
        );
        // Even with ptmxmode=0, lookup("ptmx") still exposes 5:2 with mode 0o000.
        let plain_ptmx = plain_newinstance
            .lookup(&plain_newinstance.root_inode(), "ptmx")
            .expect("lookup ptmx");
        let plain_ptmx_st = plain_ptmx.stat().expect("stat plain ptmx");
        assert_eq!(plain_ptmx_st.mode.perm, 0o000);
        assert_eq!(plain_ptmx_st.rdev, make_dev(PTMX_MAJOR, PTMX_MINOR));

        // Container devpts cannot see boot PTY 0, exposes ptmx (mode 0666) in readdir.
        assert_eq!(
            container_pts.lookup(&container_pts.root_inode(), "0").err(),
            Some(FsError::NotFound)
        );
        let (next_off, first_entry) = container_pts
            .root_inode()
            .readdir(0)
            .expect("readdir")
            .expect("ptmx entry");
        assert_eq!(first_entry.name, "ptmx");
        assert!(container_pts
            .root_inode()
            .readdir(next_off)
            .expect("readdir end")
            .is_none());
        let c_ptmx = container_pts
            .lookup(&container_pts.root_inode(), "ptmx")
            .expect("lookup container ptmx");
        assert_eq!(c_ptmx.stat().expect("stat").mode.perm, 0o666);

        // Container allocates its own PTY 0 with uid=2000, gid=5, mode=0620, and enforces max=2.
        let c_master0 = container_pts
            .allocate_master(1000, 1000)
            .expect("container pty 0");
        assert_eq!(c_master0.index(), 0);
        let c_slave0 = container_pts
            .lookup(&container_pts.root_inode(), "0")
            .expect("lookup container 0");
        let c_st0 = c_slave0.stat().expect("stat container 0");
        assert_eq!(c_st0.uid, 2000);
        assert_eq!(c_st0.gid, 5);
        assert_eq!(c_st0.mode.perm, 0o620);

        let c_master1 = container_pts
            .allocate_master(1000, 1000)
            .expect("container pty 1");
        assert_eq!(c_master1.index(), 1);
        assert_eq!(
            container_pts.allocate_master(1000, 1000).err(),
            Some(FsError::NoSpace)
        );

        // Boot instance still sees ONLY its own PTY 0 (not container's PTY 1).
        assert_eq!(
            boot_pts.lookup(&boot_pts.root_inode(), "1").err(),
            Some(FsError::NotFound)
        );

        // Cross-instance open_slave_in_instance is rejected even with valid generation.
        let boot_pair = pty::get_pty_by_generation(boot_master.generation()).expect("boot pair");
        boot_pair.set_locked(false);
        assert_eq!(
            pty::open_slave_in_instance(container_pts.fs_id(), 0, boot_master.generation()).err(),
            Some(kernel_core::syscall::SyscallError::EIO)
        );

        drop(boot_pair);
        drop(c_master1);
        drop(c_master0);
        drop(boot_master);
    }
}
