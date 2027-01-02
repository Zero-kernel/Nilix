//! FUSE (Filesystem in Userspace) VFS driver (`mount -t fuse` / `fuse.<subtype>`).
//!
//! Bridges Nilix VFS [`FileSystem`] and [`Inode`] traits to a userspace FUSE
//! daemon over [`kernel_core::fuse_channel::FuseChannel`] (`/dev/fuse`).

use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

static ACTIVE_FUSE_MOUNTS: AtomicUsize = AtomicUsize::new(0);

/// Fast lock-free check indicating whether any FUSE filesystem is currently
/// mounted, so VFS mutators only take the releasable preflight path when needed.
#[inline]
pub(crate) fn has_active_fuse_mounts() -> bool {
    ACTIVE_FUSE_MOUNTS.load(Ordering::Acquire) != 0
}

use kernel_core::fuse_channel::{
    FuseChannel, FuseFinalForgetNode, FuseForgetReservation, FuseOpenFileState,
    FuseReleaseReservation, FUSE_CREATE, FUSE_DESTROY, FUSE_DEV_IOC_CLONE, FUSE_FSYNC,
    FUSE_GETATTR, FUSE_LINK, FUSE_LOOKUP, FUSE_MKDIR, FUSE_MKNOD, FUSE_OPEN, FUSE_OPENDIR,
    FUSE_READ, FUSE_READDIR, FUSE_READLINK, FUSE_RELEASE, FUSE_RELEASEDIR, FUSE_RENAME,
    FUSE_RENAME2, FUSE_RMDIR, FUSE_ROOT_ID, FUSE_SETATTR, FUSE_STATFS, FUSE_SYMLINK, FUSE_UNLINK,
    FUSE_WRITE,
};
use kernel_core::process::{current_host_fsuid_fsgid_mapped, current_pid, FileDescriptor};
use kernel_core::syscall::{SyscallError, SyscallResult};
use kernel_core::usercopy::copy_from_user_safe;
use mm::fallible_map::FallibleOrderedMap;
use mm::{arc_charge_bytes, try_reserve_heap, AdmittedVec, HeapCharge, HeapClass};
use spin::Mutex;

use crate::topology::MutationContext;
use crate::traits::{DirReadCycleState, FileHandle, FileSystem, Inode, PreparedFileHandle};
use crate::types::{
    try_dirent_name, DirEntry, FileMode, FileType, FsError, FsStat, OpenFlags, SetAttr, Stat,
    TimeSpec,
};

/// Linux `FUSE_SUPER_MAGIC` (`statfs(2)`).
pub const FUSE_SUPER_MAGIC: i64 = 0x6573_5546;

const FATTR_MODE: u32 = 1 << 0;
const FATTR_UID: u32 = 1 << 1;
/// Linux `<linux/fuse.h>`: `FOPEN_CACHE_DIR = (1 << 3)` permits retaining
/// unread directory batch entries across separate `getdents` syscalls.
const FOPEN_CACHE_DIR: u32 = 1 << 3;
const FATTR_GID: u32 = 1 << 2;
const FATTR_SIZE: u32 = 1 << 3;
const FATTR_ATIME: u32 = 1 << 4;
const FATTR_MTIME: u32 = 1 << 5;
const RENAME_NOREPLACE: u32 = 1 << 0;
const RENAME_EXCHANGE: u32 = 1 << 1;
const RENAME_WHITEOUT: u32 = 1 << 2;

const FUSE_ATTR_LEN: usize = 88;
const FUSE_ATTR_COMPAT_LEN: usize = 80;
const FUSE_ENTRY_OUT_LEN: usize = 40 + FUSE_ATTR_LEN; // 128
const FUSE_ENTRY_OUT_COMPAT_LEN: usize = 40 + FUSE_ATTR_COMPAT_LEN; // 120
const FUSE_ATTR_OUT_LEN: usize = 16 + FUSE_ATTR_LEN; // 104
const FUSE_ATTR_OUT_COMPAT_LEN: usize = 16 + FUSE_ATTR_COMPAT_LEN; // 96
const FUSE_OPEN_OUT_LEN: usize = 16;
const FUSE_DIRENT_HEADER_LEN: usize = 24;
const MAX_DIRENT_NAME_LEN: usize = 255;
const MAX_SYMLINK_TARGET_LEN: usize = 4096;

/// Parsed FUSE mount options (`fd=N,rootmode=M,user_id=U,group_id=G,...`).
#[derive(Debug, Clone, Copy)]
pub struct FuseMountOptions {
    pub fd: i32,
    pub root_mode: u32,
    pub user_id: u32,
    pub group_id: u32,
    pub max_read: u32,
    pub allow_other: bool,
    pub default_permissions: bool,
    pub readonly: bool,
}

impl Default for FuseMountOptions {
    fn default() -> Self {
        Self {
            fd: -1,
            root_mode: 0o040755,
            user_id: 0,
            group_id: 0,
            max_read: 64 * 1024,
            allow_other: false,
            default_permissions: false,
            readonly: false,
        }
    }
}

/// Parse Linux FUSE mount data string (`fd=<N>,rootmode=<octal>,user_id=<U>,group_id=<G>`).
pub fn parse_fuse_mount_options(data: &str) -> Result<FuseMountOptions, SyscallError> {
    let mut opts = FuseMountOptions::default();
    let mut saw_fd = false;

    for tok in data.split(',').filter(|t| !t.is_empty()) {
        if let Some(val) = tok.strip_prefix("fd=") {
            let fd = val.parse::<i32>().map_err(|_| SyscallError::EINVAL)?;
            if fd < 0 {
                return Err(SyscallError::EINVAL);
            }
            opts.fd = fd;
            saw_fd = true;
        } else if let Some(val) = tok.strip_prefix("rootmode=") {
            opts.root_mode = u32::from_str_radix(val, 8).map_err(|_| SyscallError::EINVAL)?;
        } else if let Some(val) = tok.strip_prefix("user_id=") {
            opts.user_id = val.parse::<u32>().map_err(|_| SyscallError::EINVAL)?;
        } else if let Some(val) = tok.strip_prefix("group_id=") {
            opts.group_id = val.parse::<u32>().map_err(|_| SyscallError::EINVAL)?;
        } else if let Some(val) = tok.strip_prefix("max_read=") {
            opts.max_read = val
                .parse::<u32>()
                .map_err(|_| SyscallError::EINVAL)?
                .clamp(4096, 128 * 1024);
        } else if tok.starts_with("blksize=") || tok.starts_with("subtype=") {
            // Accepted for compatibility with libfuse mount options.
        } else if tok == "allow_other" {
            opts.allow_other = true;
        } else if tok == "default_permissions" {
            opts.default_permissions = true;
        } else if tok == "ro" {
            opts.readonly = true;
        } else if tok == "rw" {
            opts.readonly = false;
        } else if matches!(tok, "nosuid" | "nodev" | "noexec") {
            // Handled by mount flags.
        } else {
            return Err(SyscallError::EINVAL);
        }
    }

    if !saw_fd {
        return Err(SyscallError::EINVAL);
    }
    if (opts.root_mode & 0o170000) != 0o040000 {
        return Err(SyscallError::EINVAL);
    }
    Ok(opts)
}

fn map_fuse_errno(errno: i32) -> FsError {
    match -errno {
        1 => FsError::NotPermitted,
        2 => FsError::NotFound,
        4 => FsError::Interrupted,
        5 => FsError::Io,
        6 => FsError::NoDevice,
        9 => FsError::BadFd,
        11 => FsError::Again,
        12 => FsError::NoMem,
        13 => FsError::PermDenied,
        16 => FsError::Busy,
        17 => FsError::Exists,
        18 => FsError::CrossDev,
        20 => FsError::NotDir,
        21 => FsError::IsDir,
        22 => FsError::Invalid,
        28 => FsError::NoSpace,
        29 => FsError::Seek,
        30 => FsError::ReadOnly,
        32 => FsError::Pipe,
        36 => FsError::NameTooLong,
        38 => FsError::NotSupported,
        39 => FsError::NotEmpty,
        40 => FsError::SymlinkLoop,
        95 => FsError::OpNotSupp,
        107 => FsError::Io,
        _ => FsError::Io,
    }
}

fn current_caller_ids() -> (u32, u32, u32) {
    crate::traits::current_dir_caller_ids()
}

fn file_type_from_mode(mode: u32) -> Result<FileType, FsError> {
    match mode & 0o170000 {
        0o100000 => Ok(FileType::Regular),
        0o040000 => Ok(FileType::Directory),
        0o120000 => Ok(FileType::Symlink),
        0o020000 => Ok(FileType::CharDevice),
        0o060000 => Ok(FileType::BlockDevice),
        0o010000 => Ok(FileType::Fifo),
        0o140000 => Ok(FileType::Socket),
        _ => Err(FsError::Io),
    }
}

fn file_type_from_dt(dt: u32) -> FileType {
    match dt {
        4 => FileType::Directory,
        10 => FileType::Symlink,
        2 => FileType::CharDevice,
        6 => FileType::BlockDevice,
        1 => FileType::Fifo,
        12 => FileType::Socket,
        _ => FileType::Regular,
    }
}

fn mode_bits_from_file_mode(mode: FileMode) -> u32 {
    let ftype: u32 = match mode.file_type {
        FileType::Regular => 0o100000,
        FileType::Directory => 0o040000,
        FileType::CharDevice => 0o020000,
        FileType::BlockDevice => 0o060000,
        FileType::Symlink => 0o120000,
        FileType::Fifo => 0o010000,
        FileType::Socket => 0o140000,
    };
    ftype | u32::from(mode.perm & 0o7777)
}

pub(super) fn parse_fuse_attr(fs_id: u64, fallback_ino: u64, raw: &[u8]) -> Result<Stat, FsError> {
    if raw.len() < FUSE_ATTR_COMPAT_LEN {
        return Err(FsError::Io);
    }
    let ino = u64::from_le_bytes(raw[0..8].try_into().unwrap());
    let size = u64::from_le_bytes(raw[8..16].try_into().unwrap());
    let blocks = u64::from_le_bytes(raw[16..24].try_into().unwrap());
    let atime_s = u64::from_le_bytes(raw[24..32].try_into().unwrap()) as i64;
    let mtime_s = u64::from_le_bytes(raw[32..40].try_into().unwrap()) as i64;
    let ctime_s = u64::from_le_bytes(raw[40..48].try_into().unwrap()) as i64;
    let atime_ns = u32::from_le_bytes(raw[48..52].try_into().unwrap()) as i64;
    let mtime_ns = u32::from_le_bytes(raw[52..56].try_into().unwrap()) as i64;
    let ctime_ns = u32::from_le_bytes(raw[56..60].try_into().unwrap()) as i64;
    let mode_raw = u32::from_le_bytes(raw[60..64].try_into().unwrap());
    let nlink = u32::from_le_bytes(raw[64..68].try_into().unwrap());
    let uid = u32::from_le_bytes(raw[68..72].try_into().unwrap());
    let gid = u32::from_le_bytes(raw[72..76].try_into().unwrap());
    let rdev = u32::from_le_bytes(raw[76..80].try_into().unwrap());
    let blksize = if raw.len() >= FUSE_ATTR_LEN {
        let bs = u32::from_le_bytes(raw[80..84].try_into().unwrap());
        if bs == 0 {
            4096
        } else {
            bs
        }
    } else {
        4096
    };

    let ftype = file_type_from_mode(mode_raw)?;
    let perm = (mode_raw & 0o7777) as u16;
    Ok(Stat {
        dev: fs_id,
        ino: if ino == 0 { fallback_ino } else { ino },
        mode: FileMode::new(ftype, perm),
        nlink,
        uid,
        gid,
        rdev,
        size,
        blksize,
        blocks,
        atime: TimeSpec::new(atime_s, atime_ns),
        mtime: TimeSpec::new(mtime_s, mtime_ns),
        ctime: TimeSpec::new(ctime_s, ctime_ns),
    })
}

fn parse_fuse_entry_out_raw(fs_id: u64, raw: &[u8]) -> Result<(u64, Stat), FsError> {
    if raw.len() < FUSE_ENTRY_OUT_COMPAT_LEN {
        return Err(FsError::Io);
    }
    let nodeid = u64::from_le_bytes(raw[0..8].try_into().unwrap());
    if nodeid == 0 {
        return Err(FsError::NotFound);
    }
    let attr_slice = if raw.len() >= FUSE_ENTRY_OUT_LEN {
        &raw[40..FUSE_ENTRY_OUT_LEN]
    } else {
        &raw[40..FUSE_ENTRY_OUT_COMPAT_LEN]
    };
    let stat = parse_fuse_attr(fs_id, nodeid, attr_slice)?;
    Ok((nodeid, stat))
}

fn parse_fuse_entry_out(fs_id: u64, raw: &[u8]) -> Result<(u64, Stat), FsError> {
    let (nodeid, stat) = parse_fuse_entry_out_raw(fs_id, raw)?;
    // Malicious daemon must never return FUSE_ROOT_ID for a child entry.
    if nodeid == FUSE_ROOT_ID {
        return Err(FsError::Io);
    }
    Ok((nodeid, stat))
}

/// Mounted FUSE filesystem backed by a userspace daemon on `/dev/fuse`.
pub struct FuseFs {
    fs_id: u64,
    channel: Arc<FuseChannel>,
    opts: FuseMountOptions,
    inodes: Mutex<FallibleOrderedMap<u64, Weak<FuseInode>>>,
    self_ref: Mutex<Option<Weak<FuseFs>>>,
    root: Mutex<Option<Arc<FuseInode>>>,
    destroyed: core::sync::atomic::AtomicBool,
    channel_bound: core::sync::atomic::AtomicBool,
}

/// A VFS inode representing a remote node served by a FUSE daemon.
pub struct FuseInode {
    fs: Weak<FuseFs>,
    fs_id: u64,
    nodeid: u64,
    /// Immutable inode file type (Linux FUSE rejects `S_IFMT` changes on a live nodeid).
    file_type: FileType,
    nlookup: AtomicU64,
    /// Pre-allocated final `FUSE_FORGET` node owned by every live non-root
    /// inode so `Drop` never loses a `FORGET` behind `FUSE_RELEASE` barriers
    /// and never allocates heap on drop.
    final_forget: Option<FuseFinalForgetNode>,
    /// Set when VFS confirms final removal (unlink of last link, rmdir, or
    /// overwrite), so `Drop` retires inode-scoped `inotify`/`fanotify` watches
    /// at actual final reclamation even if an open FD survived publication.
    unlinked: AtomicBool,
    /// Per-inode sleepable lock serializing concurrent `O_APPEND`
    /// `stat() + rlimit_clamp + write_at()` sequences across threads.
    append_lock: crate::traits::SleepableInodeLock,
    /// Per-inode sleepable lock serializing `setattr` (`GETATTR` + `SETATTR`
    /// setid-clearing read-modify-write) and `truncate` requests.
    setattr_lock: crate::traits::SleepableInodeLock,
}

impl FuseFs {
    /// Prepare a `FuseFs` and pre-allocate its `FUSE_INIT` request without
    /// irreversibly marking the `/dev/fuse` channel mounted, so a pre-commit
    /// retry (`EAGAIN`) can drop the unpublished `FuseFs` without aborting the
    /// channel.
    pub fn prepare(
        channel: Arc<FuseChannel>,
        opts: FuseMountOptions,
    ) -> Result<(Arc<Self>, kernel_core::fuse_channel::PreparedFuseMount), FsError> {
        let root_ftype = file_type_from_mode(opts.root_mode).map_err(|_| FsError::Invalid)?;
        if root_ftype != FileType::Directory {
            return Err(FsError::Invalid);
        }
        let fs_id = crate::identity::allocate_fs_id()?;
        let prepared = channel.prepare_mount().map_err(|e| match e {
            SyscallError::ENOMEM => FsError::NoMem,
            SyscallError::EBUSY => FsError::Busy,
            _ => FsError::Invalid,
        })?;

        // Increment `ACTIVE_FUSE_MOUNTS` BEFORE constructing `Self` inside
        // fallible `Arc::try_new`: if allocation fails, Rust drops `Self` and
        // `FuseFs::drop` balances the counter back to its exact prior value.
        let _ = ACTIVE_FUSE_MOUNTS
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1));
        let fs = Arc::try_new(Self {
            fs_id,
            channel,
            opts,
            inodes: Mutex::new(FallibleOrderedMap::new()),
            self_ref: Mutex::new(None),
            root: Mutex::new(None),
            destroyed: core::sync::atomic::AtomicBool::new(false),
            channel_bound: core::sync::atomic::AtomicBool::new(false),
        })
        .map_err(|_| FsError::NoMem)?;

        let root = Arc::try_new(FuseInode {
            fs: Arc::downgrade(&fs),
            fs_id,
            nodeid: FUSE_ROOT_ID,
            file_type: FileType::Directory,
            nlookup: AtomicU64::new(1),
            final_forget: None,
            unlinked: AtomicBool::new(false),
            append_lock: crate::traits::SleepableInodeLock::new(),
            setattr_lock: crate::traits::SleepableInodeLock::new(),
        })
        .map_err(|_| FsError::NoMem)?;

        {
            let mut map = fs.inodes.lock();
            map.try_insert(FUSE_ROOT_ID, Arc::downgrade(&root))
                .map_err(|_| FsError::NoMem)?;
        }
        *fs.self_ref.lock() = Some(Arc::downgrade(&fs));
        *fs.root.lock() = Some(root);

        Ok((fs, prepared))
    }

    /// Exclusively reserve this `FuseFs`'s channel for mount publication
    /// without making `FUSE_INIT` visible to the daemon yet. Dropping the
    /// returned reservation cancels cleanly if VFS mount insertion or
    /// propagation fails.
    pub fn reserve_prepared_mount(
        &self,
        prepared: kernel_core::fuse_channel::PreparedFuseMount,
    ) -> Result<kernel_core::fuse_channel::ReservedFuseMount, FsError> {
        self.channel
            .reserve_mount_commit(prepared)
            .map_err(|e| match e {
                SyscallError::ENOMEM => FsError::NoMem,
                SyscallError::EBUSY => FsError::Busy,
                _ => FsError::Invalid,
            })
    }

    /// Infallibly finalize a reserved mount immediately before VFS lifecycle
    /// publication, marking `channel_bound` and exposing `FUSE_INIT` to the
    /// daemon. Enforces channel identity in all builds.
    pub fn finalize_reserved_mount(&self, reserved: kernel_core::fuse_channel::ReservedFuseMount) {
        assert!(
            reserved.belongs_to(&self.channel),
            "FuseFs::finalize_reserved_mount called with reservation from another FuseChannel"
        );
        self.channel_bound.store(true, Ordering::Release);
        reserved.finalize();
    }

    /// Commit a reservation returned by [`Self::prepare`], marking the channel
    /// mounted and enqueuing `FUSE_INIT`.
    pub fn commit_prepared_mount(
        &self,
        prepared: kernel_core::fuse_channel::PreparedFuseMount,
    ) -> Result<(), FsError> {
        let reserved = self.reserve_prepared_mount(prepared)?;
        self.finalize_reserved_mount(reserved);
        Ok(())
    }

    /// Mount a FUSE filesystem on an already-opened `/dev/fuse` channel.
    ///
    /// Enqueues `FUSE_INIT` asynchronously without blocking so single-process
    /// daemons can enter their `/dev/fuse` read loop immediately after `mount(2)`.
    pub fn mount(channel: Arc<FuseChannel>, opts: FuseMountOptions) -> Result<Arc<Self>, FsError> {
        let (fs, prepared) = Self::prepare(channel, opts)?;
        fs.commit_prepared_mount(prepared)?;
        Ok(fs)
    }

    /// Enforce FUSE `allow_other` access control (by default only the mounting
    /// `user_id` may enter a FUSE mount unless `allow_other` was specified).
    fn check_caller_access(&self, caller_uid: u32) -> Result<(), FsError> {
        if !self.opts.allow_other && caller_uid != self.opts.user_id {
            return Err(FsError::PermDenied);
        }
        Ok(())
    }

    fn call_daemon(&self, opcode: u32, nodeid: u64, payload: &[u8]) -> Result<Vec<u8>, FsError> {
        let (uid, gid, pid) = current_caller_ids();
        self.check_caller_access(uid)?;
        self.channel
            .call(opcode, nodeid, uid, gid, pid, payload)
            .map_err(map_fuse_errno)
    }

    fn call_daemon_as(
        &self,
        opcode: u32,
        nodeid: u64,
        (uid, gid, pid): (u32, u32, u32),
        payload: &[u8],
    ) -> Result<Vec<u8>, FsError> {
        self.check_caller_access(uid)?;
        self.channel
            .call(opcode, nodeid, uid, gid, pid, payload)
            .map_err(map_fuse_errno)
    }

    fn call_daemon_for_open(
        &self,
        opcode: u32,
        nodeid: u64,
        payload: &[u8],
        open_id: u64,
    ) -> Result<Vec<u8>, FsError> {
        let (uid, gid, pid) = current_caller_ids();
        self.check_caller_access(uid)?;
        self.channel
            .call_for_open(opcode, nodeid, uid, gid, pid, payload, open_id)
            .map_err(map_fuse_errno)
    }

    fn call_daemon_as_for_open(
        &self,
        opcode: u32,
        nodeid: u64,
        (uid, gid, pid): (u32, u32, u32),
        payload: &[u8],
        open_id: u64,
    ) -> Result<Vec<u8>, FsError> {
        self.check_caller_access(uid)?;
        self.channel
            .call_for_open(opcode, nodeid, uid, gid, pid, payload, open_id)
            .map_err(map_fuse_errno)
    }

    fn call_daemon_with_creds(
        &self,
        opcode: u32,
        nodeid: u64,
        uid: u32,
        gid: u32,
        payload: &[u8],
    ) -> Result<Vec<u8>, FsError> {
        self.check_caller_access(uid)?;
        let pid = current_pid().unwrap_or(0) as u32;
        self.channel
            .call(opcode, nodeid, uid, gid, pid, payload)
            .map_err(map_fuse_errno)
    }

    fn call_daemon_with_creds_and_late_callback(
        &self,
        opcode: u32,
        nodeid: u64,
        uid: u32,
        gid: u32,
        payload: &[u8],
        late_cb: Option<crate::topology::LateCompletionCallback>,
    ) -> Result<Vec<u8>, FsError> {
        self.check_caller_access(uid)?;
        let pid = current_pid().unwrap_or(0) as u32;
        self.channel
            .call_with_late_callback(opcode, nodeid, uid, gid, pid, payload, late_cb)
            .map_err(map_fuse_errno)
    }

    fn reserve_forget_slot(&self) -> Result<FuseForgetReservation<'_>, FsError> {
        self.channel.reserve_forget_slot().map_err(|e| match e {
            SyscallError::EAGAIN => FsError::Again,
            SyscallError::ENOMEM => FsError::NoMem,
            _ => FsError::Io,
        })
    }

    fn reserve_release_slot(&self) -> Result<FuseReleaseReservation, FsError> {
        self.channel.reserve_release_slot().map_err(|e| match e {
            SyscallError::EAGAIN => FsError::Again,
            SyscallError::ENOMEM => FsError::NoMem,
            _ => FsError::Io,
        })
    }

    fn reserve_forget_node(&self) -> Result<FuseFinalForgetNode, FsError> {
        self.channel.reserve_forget_node().map_err(|e| match e {
            SyscallError::EAGAIN => FsError::Again,
            SyscallError::ENOMEM => FsError::NoMem,
            _ => FsError::Io,
        })
    }

    #[allow(clippy::type_complexity)]
    fn call_daemon_create_with_creds(
        &self,
        parent_id: u64,
        uid: u32,
        gid: u32,
        payload: &[u8],
        release_res: FuseReleaseReservation,
        forget_node: FuseFinalForgetNode,
        late_cb: Option<crate::topology::LateCompletionCallback>,
    ) -> Result<
        (Vec<u8>, FuseReleaseReservation, FuseFinalForgetNode),
        (FsError, Option<crate::topology::LateCompletionCallback>),
    > {
        if let Err(e) = self.check_caller_access(uid) {
            return Err((e, late_cb));
        }
        let pid = current_pid().unwrap_or(0) as u32;
        self.channel
            .call_create_with_late_callback(
                parent_id,
                uid,
                gid,
                pid,
                payload,
                FUSE_ENTRY_OUT_LEN,
                release_res,
                forget_node,
                late_cb,
            )
            .map_err(|(e, cb)| (map_fuse_errno(e), cb))
    }

    fn call_daemon_entry<'a>(
        &'a self,
        opcode: u32,
        nodeid: u64,
        uid: u32,
        gid: u32,
        pid: u32,
        payload: &[u8],
        forget: FuseForgetReservation<'a>,
    ) -> Result<(Vec<u8>, FuseForgetReservation<'a>), FsError> {
        self.call_daemon_entry_with_late_callback(
            opcode, nodeid, uid, gid, pid, payload, forget, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn call_daemon_entry_with_late_callback<'a>(
        &'a self,
        opcode: u32,
        nodeid: u64,
        uid: u32,
        gid: u32,
        pid: u32,
        payload: &[u8],
        forget: FuseForgetReservation<'a>,
        late_cb: Option<crate::topology::LateCompletionCallback>,
    ) -> Result<(Vec<u8>, FuseForgetReservation<'a>), FsError> {
        self.check_caller_access(uid)?;
        self.channel
            .call_entry_with_late_callback(opcode, nodeid, uid, gid, pid, payload, forget, late_cb)
            .map_err(map_fuse_errno)
    }

    fn call_daemon_open(
        &self,
        opcode: u32,
        nodeid: u64,
        payload: &[u8],
        release_opcode: u32,
        release_flags: u32,
        release_res: FuseReleaseReservation,
    ) -> Result<(Vec<u8>, FuseReleaseReservation), FsError> {
        let (uid, gid, pid) = current_caller_ids();
        self.check_caller_access(uid)?;
        self.channel
            .call_open(
                opcode,
                nodeid,
                uid,
                gid,
                pid,
                payload,
                release_opcode,
                release_flags,
                release_res,
            )
            .map_err(map_fuse_errno)
    }

    #[cfg(test)]
    pub(crate) fn get_or_create_inode(
        &self,
        nodeid: u64,
        ftype: FileType,
    ) -> Result<Arc<FuseInode>, FsError> {
        let forget = self.reserve_forget_slot()?;
        self.get_or_create_inode_with_reservation(nodeid, ftype, forget)
    }

    fn get_or_create_inode_with_reservation(
        &self,
        nodeid: u64,
        ftype: FileType,
        forget: FuseForgetReservation<'_>,
    ) -> Result<Arc<FuseInode>, FsError> {
        self.get_or_create_inode_with_reservation_and_node(nodeid, ftype, forget, None)
    }

    fn get_or_create_inode_with_reservation_and_node(
        &self,
        nodeid: u64,
        ftype: FileType,
        forget: FuseForgetReservation<'_>,
        preallocated_forget_node: Option<FuseFinalForgetNode>,
    ) -> Result<Arc<FuseInode>, FsError> {
        self.get_or_create_inode_with_reservation_deferred(
            nodeid,
            ftype,
            forget,
            preallocated_forget_node,
            None,
        )
    }

    fn get_or_create_inode_with_reservation_deferred(
        &self,
        nodeid: u64,
        ftype: FileType,
        forget: FuseForgetReservation<'_>,
        preallocated_forget_node: Option<FuseFinalForgetNode>,
        defer_context: Option<&MutationContext<'_>>,
    ) -> Result<Arc<FuseInode>, FsError> {
        if nodeid == FUSE_ROOT_ID {
            return Err(FsError::Io);
        }
        // The daemon has granted one lookup. If we cannot retain it, either
        // defer compensating `FUSE_FORGET` onto `defer_context` so VFS publishes
        // the committed creation strictly BEFORE the daemon can reuse `nodeid`,
        // or return it immediately when no VFS publication context is present.
        match self.cache_lookup(nodeid, ftype, preallocated_forget_node) {
            Ok(inode) => Ok(inode),
            Err(err) => {
                if let Some(ctx) = defer_context {
                    ctx.defer_post_publish_cleanup(
                        crate::topology::PostPublishCleanup::FuseReservedForget {
                            reservation: forget.into_owned(Arc::clone(&self.channel)),
                            nodeid,
                        },
                    );
                } else {
                    forget.commit_forget(nodeid, 1);
                }
                Err(err)
            }
        }
    }

    fn cache_lookup(
        &self,
        nodeid: u64,
        ftype: FileType,
        preallocated_forget_node: Option<FuseFinalForgetNode>,
    ) -> Result<Arc<FuseInode>, FsError> {
        // Fast check under `inodes` lock before allocating a per-inode forget node
        // so duplicate lookups of an existing inode do zero extra heap allocation.
        {
            let map = self.inodes.lock();
            if let Some(existing) = map.get(&nodeid).and_then(Weak::upgrade) {
                drop(map);
                if existing.file_type != ftype {
                    return Err(FsError::Io);
                }
                existing
                    .nlookup
                    .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_add(1))
                    .map_err(|_| FsError::Io)?;
                return Ok(existing);
            }
        }
        // Pre-allocate the per-inode final `FUSE_FORGET` node strictly OUTSIDE
        // `self.inodes.lock()` so `FuseInode::drop` never hits a fixed queue cap.
        let final_forget = match preallocated_forget_node {
            Some(node) => node,
            None => self.reserve_forget_node()?,
        };
        let mut map = self.inodes.lock();
        if let Some(existing) = map.get(&nodeid).and_then(Weak::upgrade) {
            // This upgrade can be the last strong reference on rejection.
            drop(map);
            drop(final_forget);
            if existing.file_type != ftype {
                return Err(FsError::Io);
            }
            existing
                .nlookup
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_add(1))
                .map_err(|_| FsError::Io)?;
            return Ok(existing);
        }
        let weak_fs = self.self_ref.lock().clone().ok_or(FsError::Io)?;
        let inode = Arc::try_new(FuseInode {
            fs: weak_fs,
            fs_id: self.fs_id,
            nodeid,
            file_type: ftype,
            // Both try_new and try_insert may drop this value under the
            // map lock. Only published inodes own lookup references.
            nlookup: AtomicU64::new(0),
            final_forget: Some(final_forget),
            unlinked: AtomicBool::new(false),
            append_lock: crate::traits::SleepableInodeLock::new(),
            setattr_lock: crate::traits::SleepableInodeLock::new(),
        })
        .map_err(|_| FsError::NoMem)?;
        map.try_insert(nodeid, Arc::downgrade(&inode))
            .map_err(|_| FsError::NoMem)?;
        inode.nlookup.store(1, Ordering::Release);
        Ok(inode)
    }

    fn require_nodeid(&self, inode: &Arc<dyn Inode>) -> Result<u64, FsError> {
        if inode.fs_id() != self.fs_id {
            return Err(FsError::CrossDev);
        }
        if let Some(fuse_ino) = inode.as_any().downcast_ref::<FuseInode>() {
            return Ok(fuse_ino.nodeid);
        }
        if let Some(open_dir) = inode.as_any().downcast_ref::<FuseOpenDirInode>() {
            return Ok(open_dir.inode.nodeid);
        }
        Err(FsError::Invalid)
    }

    fn make_cstr_payload(prefix: &[u8], name: &str) -> Result<Vec<u8>, FsError> {
        if name.is_empty() || name.contains('\0') {
            return Err(FsError::Invalid);
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(prefix.len() + name.len() + 1)
            .map_err(|_| FsError::NoMem)?;
        buf.extend_from_slice(prefix);
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        Ok(buf)
    }
}

impl FileSystem for FuseFs {
    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "fuse"
    }

    fn supports_idmap(&self) -> bool {
        true
    }

    fn is_inherently_readonly(&self) -> bool {
        self.opts.readonly
    }

    fn is_userspace_blocking(&self) -> bool {
        true
    }

    fn directory_parent(
        &self,
        _dir: &Arc<dyn Inode>,
    ) -> Result<Option<crate::traits::DirectoryParent>, FsError> {
        // Never inherit the blocking default `lookup("..")` + `readdir` walk;
        // callers such as Landlock ancestor walks, `/proc/mounts`, and
        // `statmount` must remain strictly non-blocking on FUSE mounts.
        Ok(None)
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        self.root
            .lock()
            .as_ref()
            .expect("fuse: root inode missing")
            .clone()
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        let parent_id = self.require_nodeid(parent)?;
        if name == "." {
            return Ok(parent.clone());
        }
        let payload = Self::make_cstr_payload(&[], name)?;
        let (uid, gid, pid) = current_caller_ids();
        let forget = self.reserve_forget_slot()?;
        let (reply, forget) =
            self.call_daemon_entry(FUSE_LOOKUP, parent_id, uid, gid, pid, &payload, forget)?;
        let (nodeid, stat) = match parse_fuse_entry_out_raw(self.fs_id, &reply) {
            Ok(parsed) => parsed,
            Err(err) => {
                if reply.len() >= 8 {
                    let raw_nodeid = u64::from_le_bytes(reply[0..8].try_into().unwrap());
                    if raw_nodeid != 0 {
                        forget.commit_lookup_forget(raw_nodeid, 1);
                    }
                }
                return Err(err);
            }
        };
        // Permit `FUSE_ROOT_ID` specifically for `".."` lookups from a child of
        // the mount root when the reply confirms directory mode, balancing the
        // extra daemon lookup reference while keeping the permanent root ref.
        if nodeid == FUSE_ROOT_ID {
            forget.commit_lookup_forget(FUSE_ROOT_ID, 1);
            if name == ".." && stat.mode.file_type == FileType::Directory {
                return Ok(self.root_inode());
            }
            return Err(FsError::Io);
        }
        let inode =
            self.get_or_create_inode_with_reservation(nodeid, stat.mode.file_type, forget)?;
        Ok(inode)
    }

    fn create(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        if self.opts.readonly {
            return Err(FsError::ReadOnly);
        }
        let parent_id = self.require_nodeid(parent)?;
        let raw_mode = mode_bits_from_file_mode(mode);

        match mode.file_type {
            FileType::Directory => {
                let mut hdr = [0u8; 8];
                hdr[0..4].copy_from_slice(&raw_mode.to_le_bytes());
                let payload = Self::make_cstr_payload(&hdr, name)?;
                let pid = current_pid().unwrap_or(0) as u32;
                let forget = self.reserve_forget_slot()?;
                let (reply, forget) = self.call_daemon_entry_with_late_callback(
                    FUSE_MKDIR,
                    parent_id,
                    context.uid,
                    context.gid,
                    pid,
                    &payload,
                    forget,
                    context.take_late_completion(),
                )?;
                context.mark_create_succeeded();
                let (nodeid, stat) = match parse_fuse_entry_out(self.fs_id, &reply) {
                    Ok(parsed) => parsed,
                    Err(err) => {
                        if reply.len() >= 8 {
                            let raw_nodeid = u64::from_le_bytes(reply[0..8].try_into().unwrap());
                            if raw_nodeid != 0 && raw_nodeid != FUSE_ROOT_ID {
                                context.mark_create_committed(raw_nodeid);
                                context.defer_post_publish_cleanup(
                                    crate::topology::PostPublishCleanup::FuseReservedForget {
                                        reservation: forget.into_owned(Arc::clone(&self.channel)),
                                        nodeid: raw_nodeid,
                                    },
                                );
                            }
                        }
                        return Err(err);
                    }
                };
                if nodeid != FUSE_ROOT_ID {
                    context.mark_create_committed(nodeid);
                }
                Ok(self.get_or_create_inode_with_reservation_deferred(
                    nodeid,
                    stat.mode.file_type,
                    forget,
                    None,
                    Some(context),
                )?)
            }
            FileType::Regular => {
                let mut hdr = [0u8; 16];
                // VFS create() must return a new inode. A concurrent creator
                // can win while the topology lock is dropped for the daemon.
                let flags = OpenFlags::O_RDWR | OpenFlags::O_CREAT | OpenFlags::O_EXCL;
                hdr[0..4].copy_from_slice(&flags.to_le_bytes());
                hdr[4..8].copy_from_slice(&raw_mode.to_le_bytes());
                let payload = Self::make_cstr_payload(&hdr, name)?;
                let forget = self.reserve_forget_slot()?;
                let release_res = self.reserve_release_slot()?;
                let cancel_forget = self.reserve_forget_node()?;
                match self.call_daemon_create_with_creds(
                    parent_id,
                    context.uid,
                    context.gid,
                    &payload,
                    release_res,
                    cancel_forget,
                    context.take_late_completion(),
                ) {
                    Ok((reply, release_res, cancel_forget)) => {
                        context.mark_create_succeeded();
                        let pid = current_pid().unwrap_or(0) as u32;
                        if reply.len() < FUSE_ENTRY_OUT_LEN + FUSE_OPEN_OUT_LEN {
                            // Even on a truncated successful FUSE_CREATE reply,
                            // release any recoverable `fh` and forget any
                            // recoverable non-zero `nodeid` so daemon resources
                            // never leak (and never emit invalid nodeid=0 ops).
                            if reply.len() >= 8 {
                                let raw_nodeid =
                                    u64::from_le_bytes(reply[0..8].try_into().unwrap());
                                if raw_nodeid != 0 {
                                    if raw_nodeid != FUSE_ROOT_ID {
                                        context.mark_create_committed(raw_nodeid);
                                    }
                                    if reply.len() >= FUSE_ENTRY_OUT_LEN + 8 {
                                        let fh = u64::from_le_bytes(
                                            reply[FUSE_ENTRY_OUT_LEN..FUSE_ENTRY_OUT_LEN + 8]
                                                .try_into()
                                                .unwrap(),
                                        );
                                        release_res.commit_release_with_creds(
                                            FUSE_RELEASE,
                                            raw_nodeid,
                                            fh,
                                            0,
                                            context.uid,
                                            context.gid,
                                            pid,
                                        );
                                    }
                                    if raw_nodeid != FUSE_ROOT_ID {
                                        context.defer_post_publish_cleanup(
                                            crate::topology::PostPublishCleanup::FuseOwnedForget {
                                                node: cancel_forget,
                                                nodeid: raw_nodeid,
                                            },
                                        );
                                    }
                                }
                            }
                            return Err(FsError::Io);
                        }
                        let fh = u64::from_le_bytes(
                            reply[FUSE_ENTRY_OUT_LEN..FUSE_ENTRY_OUT_LEN + 8]
                                .try_into()
                                .unwrap(),
                        );
                        let (nodeid, stat) = match parse_fuse_entry_out(self.fs_id, &reply) {
                            Ok(parsed) => parsed,
                            Err(err) => {
                                let raw_nodeid =
                                    u64::from_le_bytes(reply[0..8].try_into().unwrap());
                                if raw_nodeid != 0 {
                                    if raw_nodeid != FUSE_ROOT_ID {
                                        context.mark_create_committed(raw_nodeid);
                                    }
                                    release_res.commit_release_with_creds(
                                        FUSE_RELEASE,
                                        raw_nodeid,
                                        fh,
                                        0,
                                        context.uid,
                                        context.gid,
                                        pid,
                                    );
                                    if raw_nodeid != FUSE_ROOT_ID {
                                        context.defer_post_publish_cleanup(
                                            crate::topology::PostPublishCleanup::FuseOwnedForget {
                                                node: cancel_forget,
                                                nodeid: raw_nodeid,
                                            },
                                        );
                                    }
                                }
                                return Err(err);
                            }
                        };
                        // Route the temporary FUSE_CREATE handle through the
                        // guaranteed release-node queue + daemon reply barrier
                        // (preserving the initiating caller's uid/gid/pid) so
                        // FUSE_FORGET for `nodeid` can never overtake
                        // FUSE_RELEASE and queue saturation never drops it.
                        if nodeid != FUSE_ROOT_ID {
                            context.mark_create_committed(nodeid);
                        }
                        release_res.commit_release_with_creds(
                            FUSE_RELEASE,
                            nodeid,
                            fh,
                            0,
                            context.uid,
                            context.gid,
                            pid,
                        );
                        Ok(self.get_or_create_inode_with_reservation_deferred(
                            nodeid,
                            stat.mode.file_type,
                            forget,
                            Some(cancel_forget),
                            Some(context),
                        )?)
                    }
                    Err((FsError::NotSupported, returned_cb)) => {
                        let mut mhdr = [0u8; 16];
                        mhdr[0..4].copy_from_slice(&raw_mode.to_le_bytes());
                        let mpayload = Self::make_cstr_payload(&mhdr, name)?;
                        let pid = current_pid().unwrap_or(0) as u32;
                        let (reply, forget) = self.call_daemon_entry_with_late_callback(
                            FUSE_MKNOD,
                            parent_id,
                            context.uid,
                            context.gid,
                            pid,
                            &mpayload,
                            forget,
                            returned_cb,
                        )?;
                        context.mark_create_succeeded();
                        let (nodeid, stat) = match parse_fuse_entry_out(self.fs_id, &reply) {
                            Ok(parsed) => parsed,
                            Err(err) => {
                                if reply.len() >= 8 {
                                    let raw_nodeid =
                                        u64::from_le_bytes(reply[0..8].try_into().unwrap());
                                    if raw_nodeid != 0 && raw_nodeid != FUSE_ROOT_ID {
                                        context.mark_create_committed(raw_nodeid);
                                        context.defer_post_publish_cleanup(
                                            crate::topology::PostPublishCleanup::FuseReservedForget {
                                                reservation: forget
                                                    .into_owned(Arc::clone(&self.channel)),
                                                nodeid: raw_nodeid,
                                            },
                                        );
                                    }
                                }
                                return Err(err);
                            }
                        };
                        if nodeid != FUSE_ROOT_ID {
                            context.mark_create_committed(nodeid);
                        }
                        Ok(self.get_or_create_inode_with_reservation_deferred(
                            nodeid,
                            stat.mode.file_type,
                            forget,
                            None,
                            Some(context),
                        )?)
                    }
                    Err((e, _)) => Err(e),
                }
            }
            _ => {
                let mut mhdr = [0u8; 16];
                mhdr[0..4].copy_from_slice(&raw_mode.to_le_bytes());
                let mpayload = Self::make_cstr_payload(&mhdr, name)?;
                let pid = current_pid().unwrap_or(0) as u32;
                let forget = self.reserve_forget_slot()?;
                let (reply, forget) = self.call_daemon_entry_with_late_callback(
                    FUSE_MKNOD,
                    parent_id,
                    context.uid,
                    context.gid,
                    pid,
                    &mpayload,
                    forget,
                    context.take_late_completion(),
                )?;
                context.mark_create_succeeded();
                let (nodeid, stat) = match parse_fuse_entry_out(self.fs_id, &reply) {
                    Ok(parsed) => parsed,
                    Err(err) => {
                        if reply.len() >= 8 {
                            let raw_nodeid = u64::from_le_bytes(reply[0..8].try_into().unwrap());
                            if raw_nodeid != 0 && raw_nodeid != FUSE_ROOT_ID {
                                context.mark_create_committed(raw_nodeid);
                                context.defer_post_publish_cleanup(
                                    crate::topology::PostPublishCleanup::FuseReservedForget {
                                        reservation: forget.into_owned(Arc::clone(&self.channel)),
                                        nodeid: raw_nodeid,
                                    },
                                );
                            }
                        }
                        return Err(err);
                    }
                };
                if nodeid != FUSE_ROOT_ID {
                    context.mark_create_committed(nodeid);
                }
                Ok(self.get_or_create_inode_with_reservation_deferred(
                    nodeid,
                    stat.mode.file_type,
                    forget,
                    None,
                    Some(context),
                )?)
            }
        }
    }

    fn unlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        _expected_ino: u64,
        must_be_dir: Option<bool>,
        context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        if self.opts.readonly {
            return Err(FsError::ReadOnly);
        }
        let parent_id = self.require_nodeid(parent)?;
        let payload = Self::make_cstr_payload(&[], name)?;
        let opcode = match must_be_dir {
            Some(true) => FUSE_RMDIR,
            Some(false) => FUSE_UNLINK,
            None => match self.lookup(parent, name) {
                Ok(target) if target.is_dir() => FUSE_RMDIR,
                Ok(_) => FUSE_UNLINK,
                Err(e) => return Err(e),
            },
        };
        let _ = self.call_daemon_with_creds_and_late_callback(
            opcode,
            parent_id,
            context.uid,
            context.gid,
            &payload,
            context.take_late_completion(),
        )?;
        Ok(())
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
        context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        if self.opts.readonly {
            return Err(FsError::ReadOnly);
        }
        if noreplace && expected_dest_ino.is_some() {
            return Err(FsError::Exists);
        }
        let old_dir_id = self.require_nodeid(old_parent)?;
        let new_dir_id = self.require_nodeid(new_parent)?;
        if old_name.is_empty()
            || new_name.is_empty()
            || old_name.contains('\0')
            || new_name.contains('\0')
        {
            return Err(FsError::Invalid);
        }
        if !noreplace && expected_dest_ino == Some(expected_src_ino) {
            return Ok(());
        }

        if noreplace {
            // struct fuse_rename2_in: newdir(8), flags(4), padding(4) + oldname\0 + newname\0
            let mut payload = Vec::new();
            payload
                .try_reserve_exact(16 + old_name.len() + 1 + new_name.len() + 1)
                .map_err(|_| FsError::NoMem)?;
            payload.extend_from_slice(&new_dir_id.to_le_bytes());
            payload.extend_from_slice(&RENAME_NOREPLACE.to_le_bytes());
            payload.extend_from_slice(&0u32.to_le_bytes());
            payload.extend_from_slice(old_name.as_bytes());
            payload.push(0);
            payload.extend_from_slice(new_name.as_bytes());
            payload.push(0);
            let _ = self
                .call_daemon_with_creds_and_late_callback(
                    FUSE_RENAME2,
                    old_dir_id,
                    context.uid,
                    context.gid,
                    &payload,
                    context.take_late_completion(),
                )
                .map_err(|err| match err {
                    FsError::NotSupported => FsError::Invalid,
                    other => other,
                })?;
            return Ok(());
        }

        // struct fuse_rename_in: newdir(8) + oldname\0 + newname\0
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(8 + old_name.len() + 1 + new_name.len() + 1)
            .map_err(|_| FsError::NoMem)?;
        payload.extend_from_slice(&new_dir_id.to_le_bytes());
        payload.extend_from_slice(old_name.as_bytes());
        payload.push(0);
        payload.extend_from_slice(new_name.as_bytes());
        payload.push(0);

        let _ = self.call_daemon_with_creds_and_late_callback(
            FUSE_RENAME,
            old_dir_id,
            context.uid,
            context.gid,
            &payload,
            context.take_late_completion(),
        )?;
        Ok(())
    }

    fn rename_whiteout(
        &self,
        old_parent: &Arc<dyn Inode>,
        old_name: &str,
        new_parent: &Arc<dyn Inode>,
        new_name: &str,
        noreplace: bool,
        expected_src_ino: u64,
        expected_dest_ino: Option<u64>,
        context: &MutationContext<'_>,
    ) -> Result<Option<Arc<dyn Inode>>, FsError> {
        if self.opts.readonly {
            return Err(FsError::ReadOnly);
        }
        if noreplace && expected_dest_ino.is_some() {
            return Err(FsError::Exists);
        }
        let old_dir_id = self.require_nodeid(old_parent)?;
        let new_dir_id = self.require_nodeid(new_parent)?;
        if old_name.is_empty()
            || new_name.is_empty()
            || old_name.contains('\0')
            || new_name.contains('\0')
        {
            return Err(FsError::Invalid);
        }
        if !noreplace && expected_dest_ino == Some(expected_src_ino) {
            return Ok(None);
        }
        let flags = RENAME_WHITEOUT | if noreplace { RENAME_NOREPLACE } else { 0 };
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(16 + old_name.len() + 1 + new_name.len() + 1)
            .map_err(|_| FsError::NoMem)?;
        payload.extend_from_slice(&new_dir_id.to_le_bytes());
        payload.extend_from_slice(&flags.to_le_bytes());
        payload.extend_from_slice(&0u32.to_le_bytes());
        payload.extend_from_slice(old_name.as_bytes());
        payload.push(0);
        payload.extend_from_slice(new_name.as_bytes());
        payload.push(0);
        let _ = self
            .call_daemon_with_creds_and_late_callback(
                FUSE_RENAME2,
                old_dir_id,
                context.uid,
                context.gid,
                &payload,
                context.take_late_completion(),
            )
            .map_err(|err| match err {
                FsError::NotSupported => FsError::Invalid,
                other => other,
            })?;
        Ok(None)
    }

    fn rename_exchange(
        &self,
        old_parent: &Arc<dyn Inode>,
        old_name: &str,
        new_parent: &Arc<dyn Inode>,
        new_name: &str,
        _expected_src_ino: u64,
        _expected_dest_ino: u64,
        context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        if self.opts.readonly {
            return Err(FsError::ReadOnly);
        }
        let old_dir_id = self.require_nodeid(old_parent)?;
        let new_dir_id = self.require_nodeid(new_parent)?;
        if old_name.is_empty()
            || new_name.is_empty()
            || old_name.contains('\0')
            || new_name.contains('\0')
        {
            return Err(FsError::Invalid);
        }
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(16 + old_name.len() + 1 + new_name.len() + 1)
            .map_err(|_| FsError::NoMem)?;
        payload.extend_from_slice(&new_dir_id.to_le_bytes());
        payload.extend_from_slice(&RENAME_EXCHANGE.to_le_bytes());
        payload.extend_from_slice(&0u32.to_le_bytes());
        payload.extend_from_slice(old_name.as_bytes());
        payload.push(0);
        payload.extend_from_slice(new_name.as_bytes());
        payload.push(0);
        let _ = self
            .call_daemon_with_creds_and_late_callback(
                FUSE_RENAME2,
                old_dir_id,
                context.uid,
                context.gid,
                &payload,
                context.take_late_completion(),
            )
            .map_err(|err| match err {
                FsError::NotSupported => FsError::Invalid,
                other => other,
            })?;
        Ok(())
    }

    fn symlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        target: &str,
        context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        if self.opts.readonly {
            return Err(FsError::ReadOnly);
        }
        let parent_id = self.require_nodeid(parent)?;
        if name.is_empty() || target.is_empty() || name.contains('\0') || target.contains('\0') {
            return Err(FsError::Invalid);
        }
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(name.len() + 1 + target.len() + 1)
            .map_err(|_| FsError::NoMem)?;
        payload.extend_from_slice(name.as_bytes());
        payload.push(0);
        payload.extend_from_slice(target.as_bytes());
        payload.push(0);
        let pid = current_pid().unwrap_or(0) as u32;
        let forget = self.reserve_forget_slot()?;
        let (reply, forget) = self.call_daemon_entry_with_late_callback(
            FUSE_SYMLINK,
            parent_id,
            context.uid,
            context.gid,
            pid,
            &payload,
            forget,
            context.take_late_completion(),
        )?;
        context.mark_create_succeeded();
        let (nodeid, stat) = match parse_fuse_entry_out(self.fs_id, &reply) {
            Ok(parsed) => parsed,
            Err(err) => {
                if reply.len() >= 8 {
                    let raw_nodeid = u64::from_le_bytes(reply[0..8].try_into().unwrap());
                    if raw_nodeid != 0 && raw_nodeid != FUSE_ROOT_ID {
                        context.mark_create_committed(raw_nodeid);
                        context.defer_post_publish_cleanup(
                            crate::topology::PostPublishCleanup::FuseReservedForget {
                                reservation: forget.into_owned(Arc::clone(&self.channel)),
                                nodeid: raw_nodeid,
                            },
                        );
                    }
                }
                return Err(err);
            }
        };
        if nodeid != FUSE_ROOT_ID {
            context.mark_create_committed(nodeid);
        }
        Ok(self.get_or_create_inode_with_reservation_deferred(
            nodeid,
            stat.mode.file_type,
            forget,
            None,
            Some(context),
        )?)
    }

    fn link(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        target: &Arc<dyn Inode>,
        context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        if self.opts.readonly {
            return Err(FsError::ReadOnly);
        }
        let parent_id = self.require_nodeid(parent)?;
        let oldnodeid = self.require_nodeid(target)?;
        let payload = Self::make_cstr_payload(&oldnodeid.to_le_bytes(), name)?;
        let pid = current_pid().unwrap_or(0) as u32;
        let forget = self.reserve_forget_slot()?;
        let (reply, forget) = self.call_daemon_entry_with_late_callback(
            FUSE_LINK,
            parent_id,
            context.uid,
            context.gid,
            pid,
            &payload,
            forget,
            context.take_late_completion(),
        )?;
        context.mark_create_succeeded();
        let (nodeid, stat) = match parse_fuse_entry_out(self.fs_id, &reply) {
            Ok(parsed) => parsed,
            Err(err) => {
                if oldnodeid != FUSE_ROOT_ID {
                    context.mark_create_committed(oldnodeid);
                }
                if reply.len() >= 8 {
                    let raw_nodeid = u64::from_le_bytes(reply[0..8].try_into().unwrap());
                    if raw_nodeid != 0 && raw_nodeid != FUSE_ROOT_ID {
                        context.defer_post_publish_cleanup(
                            crate::topology::PostPublishCleanup::FuseReservedForget {
                                reservation: forget.into_owned(Arc::clone(&self.channel)),
                                nodeid: raw_nodeid,
                            },
                        );
                    }
                }
                return Err(err);
            }
        };
        if nodeid != FUSE_ROOT_ID {
            context.mark_create_committed(nodeid);
        }
        let _ = self.get_or_create_inode_with_reservation_deferred(
            nodeid,
            stat.mode.file_type,
            forget,
            None,
            Some(context),
        )?;
        Ok(())
    }

    fn statfs(&self) -> Result<FsStat, FsError> {
        let fsid_lo = (self.fs_id & 0xFFFF_FFFF) as i32;
        let fsid_hi = ((self.fs_id >> 32) & 0xFFFF_FFFF) as i32;
        match self.call_daemon(FUSE_STATFS, FUSE_ROOT_ID, &[]) {
            Ok(reply) if reply.len() >= 48 => {
                let blocks = u64::from_le_bytes(reply[0..8].try_into().unwrap());
                let bfree = u64::from_le_bytes(reply[8..16].try_into().unwrap());
                let bavail = u64::from_le_bytes(reply[16..24].try_into().unwrap());
                let files = u64::from_le_bytes(reply[24..32].try_into().unwrap());
                let ffree = u64::from_le_bytes(reply[32..40].try_into().unwrap());
                let bsize = u32::from_le_bytes(reply[40..44].try_into().unwrap()).max(512);
                let namelen = u32::from_le_bytes(reply[44..48].try_into().unwrap()).max(255);
                let frsize = if reply.len() >= 52 {
                    let f = u32::from_le_bytes(reply[48..52].try_into().unwrap());
                    if f == 0 {
                        bsize
                    } else {
                        f
                    }
                } else {
                    bsize
                };
                Ok(FsStat {
                    f_type: FUSE_SUPER_MAGIC,
                    f_bsize: i64::from(bsize),
                    f_blocks: blocks,
                    f_bfree: bfree,
                    f_bavail: bavail,
                    f_files: files,
                    f_ffree: ffree,
                    f_fsid: [fsid_lo, fsid_hi],
                    f_namelen: i64::from(namelen),
                    f_frsize: i64::from(frsize),
                    f_flags: if self.opts.readonly { 1 } else { 0 },
                })
            }
            Ok(_) | Err(FsError::NotSupported) => Ok(FsStat {
                f_type: FUSE_SUPER_MAGIC,
                f_bsize: 4096,
                f_blocks: 0,
                f_bfree: 0,
                f_bavail: 0,
                f_files: 0,
                f_ffree: 0,
                f_fsid: [fsid_lo, fsid_hi],
                f_namelen: 255,
                f_frsize: 4096,
                f_flags: if self.opts.readonly { 1 } else { 0 },
            }),
            Err(e) => Err(e),
        }
    }

    fn sync(&self) -> Result<(), FsError> {
        Ok(())
    }

    fn shutdown_sync(&self) -> Result<(), FsError> {
        if !self.channel_bound.load(Ordering::Acquire) {
            return Ok(());
        }
        if !self.destroyed.swap(true, Ordering::AcqRel) {
            self.channel
                .enqueue_async(FUSE_DESTROY, FUSE_ROOT_ID, 0, 0, 0, &[]);
            self.channel.abort();
        }
        Ok(())
    }

    fn is_shutdown(&self) -> bool {
        self.destroyed.load(Ordering::Acquire) || self.channel.is_aborted()
    }
}

impl Drop for FuseFs {
    fn drop(&mut self) {
        let _ = ACTIVE_FUSE_MOUNTS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
            Some(c.saturating_sub(1))
        });
        if self.channel_bound.load(Ordering::Acquire) {
            self.channel.abort();
        }
    }
}

impl Drop for FuseInode {
    fn drop(&mut self) {
        if self.nodeid == FUSE_ROOT_ID {
            return;
        }
        let nlookup = self.nlookup.swap(0, Ordering::AcqRel);
        if nlookup == 0 {
            // Failed construction or insertion. No map entry to retire.
            return;
        }
        // Retire inotify/fanotify watches strictly BEFORE queuing the final
        // FUSE_FORGET so the daemon can never reuse `self.nodeid` before
        // destruction notification completes.
        if self.unlinked.swap(false, Ordering::AcqRel) {
            kernel_core::fs_notify::notify_inode_destroyed(self.fs_id, self.nodeid);
        }
        if let Some(fs) = self.fs.upgrade() {
            {
                let mut map = fs.inodes.lock();
                let dead = map
                    .get(&self.nodeid)
                    .map(|w| w.strong_count() == 0)
                    .unwrap_or(true);
                if dead {
                    map.remove(&self.nodeid);
                }
            }
            if let Some(forget_node) = self.final_forget.take() {
                forget_node.commit_forget(self.nodeid, nlookup);
            } else if fs.channel.queue_forget(self.nodeid, nlookup).is_err() {
                debug_assert!(
                    false,
                    "non-root FuseInode dropped without pre-allocated final_forget"
                );
            }
        }
    }
}

const FUSE_READDIR_BATCH_BYTES: usize = 4096;
/// Linux FUSE opcode for directory fsync (`FUSE_FSYNCDIR = 30`).
const FUSE_FSYNCDIR: u32 = 30;
/// Maximum number of `struct fuse_dirent` records that can fit inside a
/// 4096-byte `FUSE_READDIR` reply (each record is >= 24 + 8 = 32 bytes, or
/// >= 25 bytes for the final unpadded record: 127 * 32 + 25 = 4089 <= 4096).
const FUSE_READDIR_MAX_BATCH_ENTRIES: usize = FUSE_READDIR_BATCH_BYTES / 32;

struct ValidatedFuseBatch {
    valid_bytes: usize,
    first_end_pos: usize,
    first_next: usize,
    first_ino: u64,
    first_type: FileType,
    first_name_start: usize,
    first_name_end: usize,
}

/// Validate every `struct fuse_dirent` record in a `FUSE_READDIR` reply buffer
/// with zero heap allocations. Accepts any valid non-zero, non-repeating opaque
/// FUSE cookie (including decreasing hash cookies) and rejects names containing
/// `'/'`, NUL, or invalid UTF-8.
fn validate_fuse_dirent_batch(
    start_offset: usize,
    reply: &[u8],
) -> Result<Option<ValidatedFuseBatch>, FsError> {
    let mut pos = 0usize;
    let mut cur_offset = start_offset;
    let mut next_offsets = [0usize; FUSE_READDIR_MAX_BATCH_ENTRIES];
    let mut next_count = 0usize;
    let mut first_end_pos = 0usize;
    let mut first_next = 0usize;
    let mut first_ino = 0u64;
    let mut first_type = FileType::Regular;
    let mut first_name_start = 0usize;
    let mut first_name_end = 0usize;

    while pos < reply.len() {
        let remaining = reply.len() - pos;
        if remaining < FUSE_DIRENT_HEADER_LEN {
            if next_count == 0 {
                return Err(FsError::Io);
            }
            break;
        }
        let rec = &reply[pos..];
        let ino = u64::from_le_bytes(rec[0..8].try_into().unwrap());
        let next_off = u64::from_le_bytes(rec[8..16].try_into().unwrap());
        let namelen = u32::from_le_bytes(rec[16..20].try_into().unwrap()) as usize;
        let dtype = u32::from_le_bytes(rec[20..24].try_into().unwrap());
        let padded = FUSE_DIRENT_HEADER_LEN
            .checked_add(namelen)
            .and_then(|end| end.checked_add(7))
            .map(|end| end & !7);
        if namelen == 0
            || namelen > MAX_DIRENT_NAME_LEN
            || padded.is_none_or(|step| step > remaining)
        {
            if next_count == 0 {
                return Err(FsError::Io);
            }
            break;
        }
        let step = padded.unwrap();
        let name_bytes = &rec[FUSE_DIRENT_HEADER_LEN..FUSE_DIRENT_HEADER_LEN + namelen];
        if name_bytes.contains(&0) || name_bytes.contains(&b'/') {
            if next_count == 0 {
                return Err(FsError::Io);
            }
            break;
        }

        let Ok(next) = usize::try_from(next_off) else {
            if next_count == 0 {
                return Err(FsError::Io);
            }
            break;
        };
        if next == 0
            || next == start_offset
            || next == cur_offset
            || next_offsets[..next_count].contains(&next)
            || next_count >= FUSE_READDIR_MAX_BATCH_ENTRIES
        {
            if next_count == 0 {
                return Err(FsError::Io);
            }
            break;
        }
        next_offsets[next_count] = next;
        if next_count == 0 {
            first_end_pos = pos + step;
            first_next = next;
            first_ino = ino;
            first_type = file_type_from_dt(dtype);
            first_name_start = pos + FUSE_DIRENT_HEADER_LEN;
            first_name_end = first_name_start + namelen;
        }
        next_count += 1;
        pos += step;
        cur_offset = next;
    }

    if next_count == 0 {
        return Ok(None);
    }
    Ok(Some(ValidatedFuseBatch {
        valid_bytes: pos,
        first_end_pos,
        first_next,
        first_ino,
        first_type,
        first_name_start,
        first_name_end,
    }))
}

fn decode_validated_fuse_dirent_at(
    buf: &[u8],
    pos: usize,
) -> Result<Option<(usize, usize, DirEntry)>, FsError> {
    if pos >= buf.len() {
        return Ok(None);
    }
    let remaining = buf.len() - pos;
    if remaining < FUSE_DIRENT_HEADER_LEN {
        return Ok(None);
    }
    let rec = &buf[pos..];
    let ino = u64::from_le_bytes(rec[0..8].try_into().unwrap());
    let next_off = u64::from_le_bytes(rec[8..16].try_into().unwrap());
    let namelen = u32::from_le_bytes(rec[16..20].try_into().unwrap()) as usize;
    let dtype = u32::from_le_bytes(rec[20..24].try_into().unwrap());
    let name_end = FUSE_DIRENT_HEADER_LEN + namelen;
    if name_end > remaining {
        return Err(FsError::Io);
    }
    let name_str =
        core::str::from_utf8(&rec[FUSE_DIRENT_HEADER_LEN..name_end]).map_err(|_| FsError::Io)?;
    let name = try_dirent_name(name_str)?;
    let next = usize::try_from(next_off).map_err(|_| FsError::Io)?;
    let padded = (FUSE_DIRENT_HEADER_LEN + namelen + 7) & !7;
    let next_pos = pos + padded.min(remaining);
    Ok(Some((
        next_pos,
        next,
        DirEntry {
            name,
            ino,
            file_type: file_type_from_dt(dtype),
        },
    )))
}

struct FuseDirReadCache {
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

impl FuseDirReadCache {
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
                decode_validated_fuse_dirent_at(buf, self.cursor_pos)
            } else {
                // Handle partial-buffer retries / rewinding within the cached 4 KiB batch.
                let mut pos = 0usize;
                let mut cur_off = self.batch_start_offset;
                let mut found = Ok(None);
                while pos < buf.len() {
                    let remaining = buf.len() - pos;
                    if remaining < FUSE_DIRENT_HEADER_LEN {
                        break;
                    }
                    if cur_off == offset {
                        found = decode_validated_fuse_dirent_at(buf, pos);
                        break;
                    }
                    let rec = &buf[pos..];
                    let Ok(next_off) =
                        usize::try_from(u64::from_le_bytes(rec[8..16].try_into().unwrap()))
                    else {
                        break;
                    };
                    let namelen = u32::from_le_bytes(rec[16..20].try_into().unwrap()) as usize;
                    let padded = (FUSE_DIRENT_HEADER_LEN + namelen + 7) & !7;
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

/// Per-open FUSE directory wrapper retaining the opened directory `open_state`
/// (whose `Drop` emits the single matching `FUSE_RELEASEDIR` only after every
/// `Arc<FuseOpenDirInode>` reference drops) and a `HeapClass::Vfs`-admitted
/// 4 KiB `FUSE_READDIR` batch cache so listing N entries issues a single
/// `FUSE_OPENDIR`, ~`bytes / 4096` `FUSE_READDIR` requests, and a single
/// `FUSE_RELEASEDIR`.
// Field drop order is significant: `open_state` MUST be declared before `inode`
// so `FUSE_RELEASEDIR` is queued while the `FuseInode` is still pinned, before
// `inode`'s `Drop` can queue `FUSE_FORGET`.
struct FuseOpenDirInode {
    open_state: Mutex<Option<FuseOpenFileState>>,
    dir_cache: Mutex<FuseDirReadCache>,
    cache_dir: AtomicBool,
    inode: Arc<FuseInode>,
    _heap_charge: HeapCharge,
}

fn fuse_readdir_cached_as(
    fs: &FuseFs,
    nodeid: u64,
    fh: u64,
    open_id: u64,
    dir_cache: &Mutex<FuseDirReadCache>,
    offset: usize,
    caller: (u32, u32, u32),
) -> Result<Option<(usize, DirEntry)>, FsError> {
    // Thread the caller credentials tuple through access checks,
    // `FUSE_READDIR` RPC headers, and cache publication.
    fs.check_caller_access(caller.0)?;
    if fs.channel.is_aborted() {
        let old = dir_cache.lock().reset();
        drop(old);
        return Err(FsError::Io);
    }

    let (start_gen, hit, displaced) = {
        let mut cache = dir_cache.lock();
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

    let mut req = [0u8; 40];
    req[0..8].copy_from_slice(&fh.to_le_bytes());
    req[8..16].copy_from_slice(&(offset as u64).to_le_bytes());
    req[16..20].copy_from_slice(&(FUSE_READDIR_BATCH_BYTES as u32).to_le_bytes());
    let reply = fs.call_daemon_as_for_open(FUSE_READDIR, nodeid, caller, &req, open_id)?;
    if reply.len() > FUSE_READDIR_BATCH_BYTES {
        return Err(FsError::Io);
    }
    let Some(validated) = (!reply.is_empty())
        .then(|| validate_fuse_dirent_batch(offset, &reply))
        .transpose()?
        .flatten()
    else {
        // Do not cache nonzero EOF indefinitely: release cached capacity
        // while preserving committed cycle history so alternating callers
        // cannot reset cycle detection by hitting EOF between steps.
        let old = {
            let mut cache = dir_cache.lock();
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
        core::str::from_utf8(&reply[validated.first_name_start..validated.first_name_end])
            .map_err(|_| FsError::Io)?;
    let first_name = try_dirent_name(first_name_str)?;

    // Allocate the HeapClass::Vfs-admitted cache buffer strictly outside
    // `dir_cache`. If Vfs admission denies the cache copy, degrade
    // gracefully without caching rather than failing a valid readdir.
    let mut admitted_reply: Option<AdmittedVec<u8>> = None;
    if validated.valid_bytes > 0 {
        let mut buf = AdmittedVec::new(HeapClass::Vfs);
        if buf.try_reserve_exact(validated.valid_bytes).is_ok() {
            let mut ok = true;
            for &b in &reply[..validated.valid_bytes] {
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
    drop(reply);

    let mut old_buf: Option<AdmittedVec<u8>> = None;
    {
        let mut cache = dir_cache.lock();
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

/// Temporary single-handle FUSE directory scan view returned by
/// `FuseInode::open_dir_scan` for internal multi-step scans (`Vfs::readdir`,
/// default `directory_parent`). Field order ensures `open_state` drops
/// (`FUSE_RELEASEDIR`) before `_pin` can drop (`FUSE_FORGET`).
struct FuseDirScanInode {
    open_state: Mutex<Option<FuseOpenFileState>>,
    dir_cache: Mutex<FuseDirReadCache>,
    fs: Weak<FuseFs>,
    nodeid: u64,
    fs_id: u64,
    _pin: Arc<dyn Inode>,
    _heap_charge: HeapCharge,
}

impl Inode for FuseDirScanInode {
    fn ino(&self) -> u64 {
        self.nodeid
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

    fn is_symlink(&self) -> bool {
        false
    }

    fn stat(&self) -> Result<Stat, FsError> {
        self._pin.stat()
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        Arc::clone(&self._pin).open(flags, prepared)
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let (fh, open_id) = self
            .open_state
            .lock()
            .as_ref()
            .map(|s| (s.fh(), s.open_id()))
            .unwrap_or((0, 0));
        fuse_readdir_cached_as(
            &fs,
            self.nodeid,
            fh,
            open_id,
            &self.dir_cache,
            offset,
            current_caller_ids(),
        )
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

impl FuseOpenDirInode {
    #[inline]
    fn fh_and_open_id(&self) -> (u64, u64) {
        self.open_state
            .lock()
            .as_ref()
            .map(|s| (s.fh(), s.open_id()))
            .unwrap_or((0, 0))
    }

    fn readdir_cached_as(
        &self,
        offset: usize,
        caller: (u32, u32, u32),
    ) -> Result<Option<(usize, DirEntry)>, FsError> {
        let fs = self.inode.fs.upgrade().ok_or(FsError::Io)?;
        let (fh, open_id) = self.fh_and_open_id();
        fuse_readdir_cached_as(
            &fs,
            self.inode.nodeid,
            fh,
            open_id,
            &self.dir_cache,
            offset,
            caller,
        )
    }
}

impl Inode for FuseOpenDirInode {
    fn ino(&self) -> u64 {
        self.inode.nodeid
    }

    fn fs_id(&self) -> u64 {
        self.inode.fs_id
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

    fn is_fsync_eligible(&self) -> bool {
        true
    }

    fn stat(&self) -> Result<Stat, FsError> {
        self.inode.stat()
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        self.inode.clone().open(flags, prepared)
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        self.readdir_cached_as(offset, current_caller_ids())
    }

    fn readdir_for_caller(
        &self,
        offset: usize,
        caller: (u32, u32, u32),
    ) -> Result<Option<(usize, DirEntry)>, FsError> {
        self.readdir_cached_as(offset, caller)
    }

    fn persistent_inode(&self) -> Option<Arc<dyn Inode>> {
        Some(Arc::clone(&self.inode) as Arc<dyn Inode>)
    }

    fn has_dir_read_cache(&self) -> bool {
        true
    }

    fn on_dir_seek(&self) {
        let old = self.dir_cache.lock().reset();
        drop(old);
    }

    fn snapshot_dir_cycle(&self) -> Option<DirReadCycleState> {
        Some(self.dir_cache.lock().cycle_state)
    }

    fn commit_dir_cycle(&self, state: DirReadCycleState) {
        self.dir_cache.lock().cycle_state = state;
    }

    fn on_readdir_syscall_done(&self) {
        if !self.cache_dir.load(Ordering::Acquire) {
            let old = self.dir_cache.lock().clear_reply();
            drop(old);
        }
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::IsDir)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::IsDir)
    }

    fn setattr(&self, attr: &SetAttr, context: &MutationContext<'_>) -> Result<(), FsError> {
        self.inode.setattr(attr, context)
    }

    fn flush_buffered(&self) -> Result<(), FsError> {
        let (fh, open_id) = self.fh_and_open_id();
        self.inode.fsync_with_fh(fh, open_id)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl FuseInode {
    fn decode_getattr(&self, reply: &[u8]) -> Result<Stat, FsError> {
        if reply.len() < FUSE_ATTR_OUT_COMPAT_LEN {
            return Err(FsError::Io);
        }
        let attr_slice = if reply.len() >= FUSE_ATTR_OUT_LEN {
            &reply[16..FUSE_ATTR_OUT_LEN]
        } else {
            &reply[16..FUSE_ATTR_OUT_COMPAT_LEN]
        };
        let st = parse_fuse_attr(self.fs_id, self.nodeid, attr_slice)?;
        if st.mode.file_type != self.file_type {
            return Err(FsError::Io);
        }
        Ok(st)
    }

    fn read_at_with_fh(
        &self,
        fh: u64,
        open_id: u64,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, FsError> {
        if self.is_dir() {
            return Err(FsError::IsDir);
        }
        if buf.is_empty() {
            return Ok(0);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let max_chunk = (fs.opts.max_read as usize).clamp(4096, 64 * 1024);
        let mut total = 0usize;
        while total < buf.len() {
            let cur_off = offset.checked_add(total as u64).ok_or(FsError::Invalid)?;
            let want = (buf.len() - total).min(max_chunk);
            let mut req = [0u8; 40];
            req[0..8].copy_from_slice(&fh.to_le_bytes());
            req[8..16].copy_from_slice(&cur_off.to_le_bytes());
            req[16..20].copy_from_slice(&(want as u32).to_le_bytes());

            let reply = fs.call_daemon_for_open(FUSE_READ, self.nodeid, &req, open_id)?;
            if reply.is_empty() {
                break;
            }
            let take = reply.len().min(want);
            buf[total..total + take].copy_from_slice(&reply[..take]);
            total += take;
            if take < want {
                break;
            }
        }
        Ok(total)
    }

    fn write_at_with_fh(
        &self,
        fh: u64,
        open_id: u64,
        offset: u64,
        data: &[u8],
    ) -> Result<usize, FsError> {
        if self.is_dir() {
            return Err(FsError::IsDir);
        }
        if data.is_empty() {
            return Ok(0);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        if fs.opts.readonly {
            return Err(FsError::ReadOnly);
        }
        let max_chunk = fs.channel.max_write().clamp(4096, 64 * 1024);
        let write_chunk = |total: usize, chunk: &[u8]| -> Result<usize, FsError> {
            // Never ask the daemon to commit a chunk whose end cannot be
            // represented in loff_t. Earlier acknowledgements still count.
            let cur_off = crate::traits::advance_file_offset(offset, total)?;
            crate::traits::advance_file_offset(cur_off, chunk.len())?;
            let mut req = Vec::new();
            req.try_reserve_exact(40 + chunk.len())
                .map_err(|_| FsError::NoMem)?;
            let mut hdr = [0u8; 40];
            hdr[0..8].copy_from_slice(&fh.to_le_bytes());
            hdr[8..16].copy_from_slice(&cur_off.to_le_bytes());
            hdr[16..20].copy_from_slice(&(chunk.len() as u32).to_le_bytes());
            req.extend_from_slice(&hdr);
            req.extend_from_slice(chunk);

            let reply = fs.call_daemon_for_open(FUSE_WRITE, self.nodeid, &req, open_id)?;
            if reply.len() < 4 {
                return Err(FsError::Io);
            }
            let written = u32::from_le_bytes(reply[0..4].try_into().unwrap()) as usize;
            Ok(written.min(chunk.len()))
        };

        let mut total = 0usize;
        for chunk in data.chunks(max_chunk) {
            // Only an error before the first acknowledgement can fail the whole write.
            let written = match write_chunk(total, chunk) {
                Ok(n) => n,
                Err(_) if total != 0 => break,
                Err(err) => return Err(err),
            };
            total += written;
            if written < chunk.len() {
                break;
            }
        }
        Ok(total)
    }

    fn append_write_with_fh(
        &self,
        fh: u64,
        open_id: u64,
        data: &[u8],
    ) -> Result<(usize, u64), FsError> {
        if self.is_dir() {
            return Err(FsError::IsDir);
        }
        let _append_guard = self.append_lock.lock();
        let st = self.stat()?;
        let n = self.write_at_with_fh(fh, open_id, st.size, data)?;
        let new_end = crate::traits::advance_file_offset(st.size, n)?;
        Ok((n, new_end))
    }

    fn fsync_with_fh(&self, fh: u64, open_id: u64) -> Result<(), FsError> {
        self.fsync_with_fh_mode(fh, open_id, false)
    }

    fn fsync_with_fh_mode(
        &self,
        fh: u64,
        open_id: u64,
        fail_on_enosys: bool,
    ) -> Result<(), FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let mut req = [0u8; 16];
        req[0..8].copy_from_slice(&fh.to_le_bytes());
        let opcode = if self.is_dir() {
            FUSE_FSYNCDIR
        } else {
            FUSE_FSYNC
        };
        match fs.call_daemon_for_open(opcode, self.nodeid, &req, open_id) {
            Ok(_) => Ok(()),
            Err(FsError::NotSupported) if !fail_on_enosys => Ok(()),
            Err(e) => Err(e),
        }
    }

    fn readdir_entry_at(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if !self.is_dir() {
            return Err(FsError::NotDir);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;

        let mut dir_fh = 0u64;
        let mut release_guard: Option<FuseOpenFileState> = None;
        let open_in = [0u8; 8];
        let release_res = fs.reserve_release_slot()?;
        match fs.call_daemon_open(
            FUSE_OPENDIR,
            self.nodeid,
            &open_in,
            FUSE_RELEASEDIR,
            0,
            release_res,
        ) {
            Ok((rep, release_res)) if rep.len() >= 16 => {
                dir_fh = u64::from_le_bytes(rep[0..8].try_into().unwrap());
                release_guard = Some(FuseOpenFileState::new_with_reservation(
                    Arc::downgrade(&fs.channel),
                    self.nodeid,
                    dir_fh,
                    0,
                    true,
                    release_res,
                ));
            }
            Ok((rep, release_res)) => {
                if rep.len() >= 8 {
                    let fh = u64::from_le_bytes(rep[0..8].try_into().unwrap());
                    let _release = FuseOpenFileState::new_with_reservation(
                        Arc::downgrade(&fs.channel),
                        self.nodeid,
                        fh,
                        0,
                        true,
                        release_res,
                    );
                }
                return Err(FsError::Io);
            }
            Err(FsError::NotSupported) => {}
            Err(e) => return Err(e),
        }

        let open_id = release_guard.as_ref().map_or(0, FuseOpenFileState::open_id);
        let mut req = [0u8; 40];
        req[0..8].copy_from_slice(&dir_fh.to_le_bytes());
        req[8..16].copy_from_slice(&(offset as u64).to_le_bytes());
        req[16..20].copy_from_slice(&(4096u32).to_le_bytes());
        let reply = fs.call_daemon_for_open(FUSE_READDIR, self.nodeid, &req, open_id);

        drop(release_guard);

        let reply = reply?;
        if reply.len() > FUSE_READDIR_BATCH_BYTES {
            return Err(FsError::Io);
        }
        if reply.is_empty() {
            return Ok(None);
        }
        if reply.len() < FUSE_DIRENT_HEADER_LEN {
            return Err(FsError::Io);
        }
        let ino = u64::from_le_bytes(reply[0..8].try_into().unwrap());
        let next_off = u64::from_le_bytes(reply[8..16].try_into().unwrap());
        let namelen = u32::from_le_bytes(reply[16..20].try_into().unwrap()) as usize;
        let dtype = u32::from_le_bytes(reply[20..24].try_into().unwrap());
        if namelen == 0
            || namelen > MAX_DIRENT_NAME_LEN
            || FUSE_DIRENT_HEADER_LEN
                .checked_add(namelen)
                .is_none_or(|end| end > reply.len())
        {
            return Err(FsError::Io);
        }
        let name_bytes = &reply[FUSE_DIRENT_HEADER_LEN..FUSE_DIRENT_HEADER_LEN + namelen];
        if name_bytes.contains(&0) || name_bytes.contains(&b'/') {
            return Err(FsError::Io);
        }
        let name_str = core::str::from_utf8(name_bytes).map_err(|_| FsError::Io)?;
        let name = try_dirent_name(name_str)?;

        let next = usize::try_from(next_off).map_err(|_| FsError::Io)?;
        if next == 0 || next == offset {
            return Err(FsError::Io);
        }
        Ok(Some((
            next,
            DirEntry {
                name,
                ino,
                file_type: file_type_from_dt(dtype),
            },
        )))
    }
}

impl Inode for FuseInode {
    fn ino(&self) -> u64 {
        self.nodeid
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn is_dir(&self) -> bool {
        self.file_type == FileType::Directory
    }

    fn mark_unlinked_for_watch_retire(&self) -> bool {
        if self.nodeid == FUSE_ROOT_ID {
            return false;
        }
        self.unlinked.store(true, Ordering::Release);
        true
    }

    fn is_file(&self) -> bool {
        self.file_type == FileType::Regular
    }

    fn is_symlink(&self) -> bool {
        self.file_type == FileType::Symlink
    }

    fn is_fsync_eligible(&self) -> bool {
        true
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        if self.nodeid == FUSE_ROOT_ID && fs.channel.is_aborted() {
            let perm = (fs.opts.root_mode & 0o7777) as u16;
            return Ok(Stat {
                dev: self.fs_id,
                ino: FUSE_ROOT_ID,
                mode: FileMode::new(FileType::Directory, perm),
                nlink: 2,
                uid: fs.opts.user_id,
                gid: fs.opts.group_id,
                rdev: 0,
                size: 4096,
                blksize: 4096,
                blocks: 0,
                atime: TimeSpec::new(0, 0),
                mtime: TimeSpec::new(0, 0),
                ctime: TimeSpec::new(0, 0),
            });
        }
        let req = [0u8; 16]; // fuse_getattr_in
        let reply = fs.call_daemon(FUSE_GETATTR, self.nodeid, &req)?;
        self.decode_getattr(&reply)
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let is_dir = self.is_dir();
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, !is_dir));
        }

        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let prepared = prepared.try_reserve_extra()?;
        // Strip O_TRUNC/O_CREAT/O_EXCL from the wire FUSE_OPEN flags so the daemon
        // never truncates before `finish_open_using` runs DAC, Landlock, and LSM
        // truncate authorization; `flags` itself is preserved on the new FileHandle.
        let wire_flags = flags.0 & !(OpenFlags::O_TRUNC | OpenFlags::O_CREAT | OpenFlags::O_EXCL);
        let mut open_in = [0u8; 8];
        open_in[0..4].copy_from_slice(&wire_flags.to_le_bytes());
        if is_dir {
            // Reserve VFS heap admission and pre-allocate the directory wrapper
            // BEFORE issuing `FUSE_OPENDIR` so OOM can never occur after the
            // daemon has granted a live handle (avoiding any lossy post-OOM
            // `FUSE_RELEASEDIR` enqueue path).
            let open_dir_bytes =
                arc_charge_bytes::<FuseOpenDirInode>().map_err(|_| FsError::NoMem)?;
            let open_dir_res =
                try_reserve_heap(HeapClass::Vfs, open_dir_bytes).map_err(|_| FsError::NoMem)?;
            let open_dir_charge = open_dir_res.commit().map_err(|_| FsError::NoMem)?;
            let open_dir = Arc::try_new(FuseOpenDirInode {
                inode: self,
                open_state: Mutex::new(None),
                dir_cache: Mutex::new(FuseDirReadCache::new()),
                cache_dir: AtomicBool::new(false),
                _heap_charge: open_dir_charge,
            })
            .map_err(|_| FsError::NoMem)?;

            let release_res = fs.reserve_release_slot()?;
            let (open_state, cache_dir) = match fs.call_daemon_open(
                FUSE_OPENDIR,
                open_dir.inode.nodeid,
                &open_in,
                FUSE_RELEASEDIR,
                flags.0,
                release_res,
            ) {
                Ok((reply, release_res)) if reply.len() >= 16 => {
                    let fh = u64::from_le_bytes(reply[0..8].try_into().unwrap());
                    let resp_open_flags = u32::from_le_bytes(reply[8..12].try_into().unwrap());
                    (
                        Some(FuseOpenFileState::new_with_reservation(
                            Arc::downgrade(&fs.channel),
                            open_dir.inode.nodeid,
                            fh,
                            flags.0,
                            true,
                            release_res,
                        )),
                        (resp_open_flags & FOPEN_CACHE_DIR) != 0,
                    )
                }
                Ok((reply, release_res)) => {
                    if reply.len() >= 8 {
                        let fh = u64::from_le_bytes(reply[0..8].try_into().unwrap());
                        let _release = FuseOpenFileState::new_with_reservation(
                            Arc::downgrade(&fs.channel),
                            open_dir.inode.nodeid,
                            fh,
                            flags.0,
                            true,
                            release_res,
                        );
                    }
                    return Err(FsError::Io);
                }
                Err(FsError::NotSupported) => (None, false),
                Err(e) => return Err(e),
            };

            open_dir.cache_dir.store(cache_dir, Ordering::Release);
            *open_dir.open_state.lock() = open_state;
            let inode: Arc<dyn Inode> = open_dir;
            return Ok(prepared.finalize(inode, flags, false));
        }

        let release_res = fs.reserve_release_slot()?;
        let open_state = match fs.call_daemon_open(
            FUSE_OPEN,
            self.nodeid,
            &open_in,
            FUSE_RELEASE,
            flags.0,
            release_res,
        ) {
            Ok((reply, release_res)) if reply.len() >= FUSE_OPEN_OUT_LEN => {
                let fh = u64::from_le_bytes(reply[0..8].try_into().unwrap());
                FuseOpenFileState::new_with_reservation(
                    Arc::downgrade(&fs.channel),
                    self.nodeid,
                    fh,
                    flags.0,
                    false,
                    release_res,
                )
            }
            Ok((reply, release_res)) => {
                if reply.len() >= 8 {
                    let fh = u64::from_le_bytes(reply[0..8].try_into().unwrap());
                    let _release = FuseOpenFileState::new_with_reservation(
                        Arc::downgrade(&fs.channel),
                        self.nodeid,
                        fh,
                        flags.0,
                        false,
                        release_res,
                    );
                }
                return Err(FsError::Io);
            }
            Err(FsError::NotSupported) => {
                FuseOpenFileState::new_no_release(self.nodeid, 0, flags.0, false)
            }
            Err(e) => return Err(e),
        };
        prepared.finalize_fuse_file(self, flags, true, open_state)
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        self.readdir_entry_at(offset)
    }

    fn open_dir_scan(&self, pin: &Arc<dyn Inode>) -> Result<Arc<dyn Inode>, FsError> {
        if !self.is_dir() {
            return Err(FsError::NotDir);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let scan_bytes = arc_charge_bytes::<FuseDirScanInode>().map_err(|_| FsError::NoMem)?;
        let scan_res = try_reserve_heap(HeapClass::Vfs, scan_bytes).map_err(|_| FsError::NoMem)?;
        let scan_charge = scan_res.commit().map_err(|_| FsError::NoMem)?;
        let scan = Arc::try_new(FuseDirScanInode {
            open_state: Mutex::new(None),
            dir_cache: Mutex::new(FuseDirReadCache::new()),
            fs: Weak::clone(&self.fs),
            nodeid: self.nodeid,
            fs_id: self.fs_id,
            _pin: Arc::clone(pin),
            _heap_charge: scan_charge,
        })
        .map_err(|_| FsError::NoMem)?;

        let mut open_in = [0u8; 8];
        open_in[0..4].copy_from_slice(&OpenFlags::O_RDONLY.to_le_bytes());
        let release_res = fs.reserve_release_slot()?;
        let open_state = match fs.call_daemon_open(
            FUSE_OPENDIR,
            self.nodeid,
            &open_in,
            FUSE_RELEASEDIR,
            OpenFlags::O_RDONLY,
            release_res,
        ) {
            Ok((reply, release_res)) if reply.len() >= 16 => {
                let fh = u64::from_le_bytes(reply[0..8].try_into().unwrap());
                Some(FuseOpenFileState::new_with_reservation(
                    Arc::downgrade(&fs.channel),
                    self.nodeid,
                    fh,
                    OpenFlags::O_RDONLY,
                    true,
                    release_res,
                ))
            }
            Ok((reply, release_res)) => {
                if reply.len() >= 8 {
                    let fh = u64::from_le_bytes(reply[0..8].try_into().unwrap());
                    let _release = FuseOpenFileState::new_with_reservation(
                        Arc::downgrade(&fs.channel),
                        self.nodeid,
                        fh,
                        OpenFlags::O_RDONLY,
                        true,
                        release_res,
                    );
                }
                return Err(FsError::Io);
            }
            Err(FsError::NotSupported) => None,
            Err(e) => return Err(e),
        };
        *scan.open_state.lock() = open_state;
        Ok(scan)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        if self.is_dir() {
            return Err(FsError::IsDir);
        }
        if self.is_symlink() {
            let fs = self.fs.upgrade().ok_or(FsError::Io)?;
            let reply = fs.call_daemon(FUSE_READLINK, self.nodeid, &[])?;
            if reply.is_empty() || reply.len() > MAX_SYMLINK_TARGET_LEN || reply.contains(&0) {
                return Err(FsError::Io);
            }
            let off = usize::try_from(offset).unwrap_or(reply.len());
            if off >= reply.len() {
                return Ok(0);
            }
            let take = buf.len().min(reply.len() - off);
            buf[..take].copy_from_slice(&reply[off..off + take]);
            return Ok(take);
        }
        self.read_at_with_fh(0, 0, offset, buf)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if self.is_dir() {
            return Err(FsError::IsDir);
        }
        self.write_at_with_fh(0, 0, offset, data)
    }

    fn append_write(&self, data: &[u8]) -> Result<(usize, u64), FsError> {
        self.append_write_with_fh(0, 0, data)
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
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        if fs.opts.readonly {
            return Err(FsError::ReadOnly);
        }
        let _append_guard = self.append_lock.lock();
        let st = self.stat()?;
        let Some(allowed) =
            crate::traits::rlimit_fsize_clamp_len(max_file_size, st.size, data.len(), direct_align)
        else {
            return Ok(None);
        };
        let n = self.write_at_with_fh(0, 0, st.size, &data[..allowed])?;
        let new_end = st.size.checked_add(n as u64).ok_or(FsError::Invalid)?;
        Ok(Some((n, new_end)))
    }

    fn truncate(&self, len: u64) -> Result<(), FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        if fs.opts.readonly {
            return Err(FsError::ReadOnly);
        }
        let _setattr_guard = self.setattr_lock.lock();
        let mut req = [0u8; 88];
        req[0..4].copy_from_slice(&FATTR_SIZE.to_le_bytes());
        req[16..24].copy_from_slice(&len.to_le_bytes());
        let _ = fs.call_daemon(FUSE_SETATTR, self.nodeid, &req)?;
        Ok(())
    }

    fn setattr(&self, attr: &SetAttr, context: &MutationContext<'_>) -> Result<(), FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        if fs.opts.readonly {
            return Err(FsError::ReadOnly);
        }
        let _setattr_guard = self.setattr_lock.lock();
        let mut valid = 0u32;
        let mut req = [0u8; 88];
        // The channel does not negotiate FUSE_HANDLE_KILLPRIV_V2. Ask
        // for the current mode with the same credentials as SETATTR, then
        // send the cleared bits and new ownership in one request.
        let mode = if attr.clear_setid && !self.is_dir() {
            match attr.mode {
                Some(mode) => Some(mode & !0o6000),
                None => {
                    let reply = fs.call_daemon_with_creds(
                        FUSE_GETATTR,
                        self.nodeid,
                        context.uid,
                        context.gid,
                        &[0; 16],
                    )?;
                    let perm = self.decode_getattr(&reply)?.mode.perm;
                    (perm & 0o6000 != 0).then_some(perm & !0o6000)
                }
            }
        } else {
            attr.mode
        };
        if let Some(mode) = mode {
            valid |= FATTR_MODE;
            let full_mode = mode_bits_from_file_mode(FileMode::new(self.file_type, mode));
            req[68..72].copy_from_slice(&full_mode.to_le_bytes());
        }
        if let Some(uid) = attr.uid {
            valid |= FATTR_UID;
            req[76..80].copy_from_slice(&uid.to_le_bytes());
        }
        if let Some(gid) = attr.gid {
            valid |= FATTR_GID;
            req[80..84].copy_from_slice(&gid.to_le_bytes());
        }
        if let Some(atime) = attr.atime {
            valid |= FATTR_ATIME;
            req[32..40].copy_from_slice(&(atime.sec as u64).to_le_bytes());
            req[56..60].copy_from_slice(&(atime.nsec as u32).to_le_bytes());
        }
        if let Some(mtime) = attr.mtime {
            valid |= FATTR_MTIME;
            req[40..48].copy_from_slice(&(mtime.sec as u64).to_le_bytes());
            req[60..64].copy_from_slice(&(mtime.nsec as u32).to_le_bytes());
        }
        if valid == 0 {
            return Ok(());
        }
        req[0..4].copy_from_slice(&valid.to_le_bytes());
        let _ =
            fs.call_daemon_with_creds(FUSE_SETATTR, self.nodeid, context.uid, context.gid, &req)?;
        Ok(())
    }

    fn flush_buffered(&self) -> Result<(), FsError> {
        self.fsync_with_fh(0, 0)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Dispatch `read_at` with an explicit FUSE `(fh, open_id)` from a [`FileHandle`].
pub(crate) fn fuse_inode_read_fh(
    inode: &dyn Inode,
    fh: u64,
    open_id: u64,
    offset: u64,
    buf: &mut [u8],
) -> Option<Result<usize, FsError>> {
    inode
        .as_any()
        .downcast_ref::<FuseInode>()
        .map(|fi| fi.read_at_with_fh(fh, open_id, offset, buf))
}

/// Dispatch `write_at` with an explicit FUSE `(fh, open_id)` from a [`FileHandle`].
pub(crate) fn fuse_inode_write_fh(
    inode: &dyn Inode,
    fh: u64,
    open_id: u64,
    offset: u64,
    data: &[u8],
) -> Option<Result<usize, FsError>> {
    inode
        .as_any()
        .downcast_ref::<FuseInode>()
        .map(|fi| fi.write_at_with_fh(fh, open_id, offset, data))
}

/// Dispatch `append_write` with an explicit FUSE `(fh, open_id)` from a [`FileHandle`].
pub(crate) fn fuse_inode_append_write_fh(
    inode: &dyn Inode,
    fh: u64,
    open_id: u64,
    data: &[u8],
) -> Option<Result<(usize, u64), FsError>> {
    inode
        .as_any()
        .downcast_ref::<FuseInode>()
        .map(|fi| fi.append_write_with_fh(fh, open_id, data))
}

/// Dispatch `fsync` with an explicit FUSE `(fh, open_id)` from a [`FileHandle`].
pub(crate) fn fuse_inode_fsync_fh(
    inode: &dyn Inode,
    fh: u64,
    open_id: u64,
) -> Option<Result<(), FsError>> {
    if let Some(fi) = inode.as_any().downcast_ref::<FuseInode>() {
        return Some(fi.fsync_with_fh(fh, open_id));
    }
    inode
        .as_any()
        .downcast_ref::<FuseOpenDirInode>()
        .map(|od| od.inode.fsync_with_fh(fh, open_id))
}

/// Dispatch strict `fsync` for synchronous-write barriers (`O_SYNC`/`O_DSYNC`/
/// `RWF_SYNC`/`RWF_DSYNC`), preserving daemon `ENOSYS` (`FsError::NotSupported`)
/// so synchronous writes fail closed instead of succeeding without durability.
pub(crate) fn fuse_inode_fsync_fh_strict(
    inode: &dyn Inode,
    fh: u64,
    open_id: u64,
) -> Option<Result<(), FsError>> {
    if let Some(fi) = inode.as_any().downcast_ref::<FuseInode>() {
        return Some(fi.fsync_with_fh_mode(fh, open_id, true));
    }
    inode
        .as_any()
        .downcast_ref::<FuseOpenDirInode>()
        .map(|od| od.inode.fsync_with_fh_mode(fh, open_id, true))
}

/// True if `inode` belongs to a userspace-blocking [`FuseFs`].
pub(crate) fn is_fuse_inode(inode: &dyn Inode) -> bool {
    inode.as_any().is::<FuseInode>() || inode.as_any().is::<FuseOpenDirInode>()
}

/// Handle `/dev/fuse` ioctls (`FUSE_DEV_IOC_CLONE`).
pub fn handle_fuse_dev_ioctl(handle: &FileHandle, cmd: u32, arg: u64) -> SyscallResult {
    if cmd != FUSE_DEV_IOC_CLONE {
        return Err(SyscallError::ENOTTY);
    }
    if arg == 0 {
        return Err(SyscallError::EFAULT);
    }
    let dst_end = handle.fuse_endpoint().ok_or(SyscallError::EBADF)?;
    let mut fd_bytes = [0u8; 4];
    copy_from_user_safe(&mut fd_bytes, arg as *const u8).map_err(|()| SyscallError::EFAULT)?;
    let src_fd = u32::from_le_bytes(fd_bytes) as i32;
    if src_fd < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let src_fh = kernel_core::process::with_process_ref(pid, |p| {
        let proc = p.lock();
        let desc = proc.get_fd(src_fd).ok_or(SyscallError::EBADF)?;
        desc.as_any()
            .downcast_ref::<FileHandle>()
            .cloned()
            .ok_or(SyscallError::EINVAL)
    })
    .ok_or(SyscallError::ESRCH)??;
    let src_end = src_fh.fuse_endpoint().ok_or(SyscallError::EINVAL)?;
    dst_end.clone_from(src_end)?;
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kernel_core::fuse_channel::{
        FuseDevEndpoint, FUSE_INIT, FUSE_IN_HEADER_LEN, FUSE_KERNEL_MINOR_VERSION,
        FUSE_KERNEL_VERSION, FUSE_OUT_HEADER_LEN,
    };

    fn make_test_reply(unique: u64, error: i32, payload: &[u8]) -> Vec<u8> {
        let len = (FUSE_OUT_HEADER_LEN + payload.len()) as u32;
        let mut out = Vec::with_capacity(len as usize);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&error.to_le_bytes());
        out.extend_from_slice(&unique.to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    fn make_fuse_attr(ino: u64, size: u64, mode: u32) -> [u8; FUSE_ATTR_LEN] {
        let mut a = [0u8; FUSE_ATTR_LEN];
        a[0..8].copy_from_slice(&ino.to_le_bytes());
        a[8..16].copy_from_slice(&size.to_le_bytes());
        a[60..64].copy_from_slice(&mode.to_le_bytes());
        a[64..68].copy_from_slice(&1u32.to_le_bytes());
        a[80..84].copy_from_slice(&4096u32.to_le_bytes());
        a
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn fuse_setattr_clear_setid_sends_one_mode_and_owner_update() {
        extern crate std;
        use std::time::{Duration, Instant};

        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = FuseDevEndpoint::open_new().unwrap();
        let fs = FuseFs::mount(
            dev.channel(),
            FuseMountOptions {
                user_id: 71,
                ..Default::default()
            },
        )
        .unwrap();
        let inode = fs.get_or_create_inode(42, FileType::Regular).unwrap();
        let daemon = std::thread::spawn(move || {
            let mut buf = [0u8; 8192];
            for (expected, mode) in [
                (FUSE_INIT, 0),
                (FUSE_GETATTR, 0o106751),
                (FUSE_SETATTR, 0o100751),
                (FUSE_GETATTR, 0o100640),
                (FUSE_SETATTR, 0),
                (FUSE_SETATTR, 0o100600),
                (FUSE_GETATTR, 0o046777),
            ] {
                let until = Instant::now() + Duration::from_secs(5);
                let n = loop {
                    match dev.read(&mut buf, true) {
                        Ok(n) => break n,
                        Err(SyscallError::EAGAIN) if Instant::now() < until => {
                            std::thread::yield_now()
                        }
                        Err(err) => panic!("waiting for FUSE request: {err:?}"),
                    }
                };
                let opcode = u32::from_le_bytes(buf[4..8].try_into().unwrap());
                assert_eq!(opcode, expected);
                let id = u64::from_le_bytes(buf[8..16].try_into().unwrap());
                if opcode != FUSE_INIT {
                    assert_eq!(&buf[24..28], &71u32.to_le_bytes());
                    assert_eq!(&buf[28..32], &72u32.to_le_bytes());
                }
                let body = &buf[FUSE_IN_HEADER_LEN..n];
                let reply = match opcode {
                    FUSE_INIT => {
                        let mut init = [0u8; 64];
                        init[..4].copy_from_slice(&FUSE_KERNEL_VERSION.to_le_bytes());
                        init[4..8].copy_from_slice(&FUSE_KERNEL_MINOR_VERSION.to_le_bytes());
                        init[20..24].copy_from_slice(&4096u32.to_le_bytes());
                        make_test_reply(id, 0, &init)
                    }
                    FUSE_GETATTR => {
                        let mut out = [0u8; FUSE_ATTR_OUT_LEN];
                        out[16..].copy_from_slice(&make_fuse_attr(42, 0, mode));
                        make_test_reply(id, 0, &out)
                    }
                    FUSE_SETATTR => {
                        let valid = FATTR_UID | FATTR_GID | if mode != 0 { FATTR_MODE } else { 0 };
                        assert_eq!(&body[..4], &valid.to_le_bytes());
                        assert_eq!(&body[68..72], &mode.to_le_bytes());
                        assert_eq!(&body[76..80], &80u32.to_le_bytes());
                        assert_eq!(&body[80..84], &81u32.to_le_bytes());
                        make_test_reply(id, 0, &[0; FUSE_ATTR_OUT_LEN])
                    }
                    _ => unreachable!(),
                };
                dev.write(&reply).unwrap();
            }
        });
        let guard = crate::topology::write();
        let ctx = guard.setup(71, 72);
        let change = |mode| {
            inode.setattr(
                &SetAttr {
                    uid: Some(80),
                    gid: Some(81),
                    mode,
                    clear_setid: true,
                    ..SetAttr::default()
                },
                &ctx,
            )
        };
        change(None).unwrap();
        change(None).unwrap();
        change(Some(0o6600)).unwrap();
        assert_eq!(change(None), Err(FsError::Io));
        // lint-fallible: INFALLIBLE-OK(hosted JoinHandle wait)
        daemon.join().unwrap();
    }

    #[cfg(feature = "host_harness")]
    mod chunked_write {
        extern crate std;

        use super::*;
        use kernel_core::fs_notify;
        use std::time::{Duration, Instant};

        const CHUNK: usize = 4096;
        const FH: u64 = 97;

        enum Operation {
            Write,
            Append(u64),
            Pwrite(u64),
        }

        enum Reply {
            Count(u32),
            NoSpace,
            Truncated,
        }

        use Operation::*;
        use Reply::*;

        // lint-fallible-fn: INFALLIBLE-OK(hosted mock daemon records at most 8 KiB and joins its thread)
        fn check(op: Operation, script: &'static [Reply], expected: Result<usize, FsError>) {
            let _lock = crate::HEAP_TEST_LOCK.lock();
            mm::publish_heap_budgets();
            let dev = FuseDevEndpoint::open_new().unwrap();
            let fs = FuseFs::mount(dev.channel(), FuseMountOptions::default()).unwrap();
            let inode = fs.get_or_create_inode(42, FileType::Regular).unwrap();
            let start = match op {
                Write => 0,
                Append(size) | Pwrite(size) => size,
            };
            let daemon = std::thread::spawn(move || {
                let mut buf = [0u8; 8192];
                let mut accepted = Vec::new();
                let mut replies = script.iter();
                loop {
                    let until = Instant::now() + Duration::from_secs(5);
                    let n = loop {
                        match dev.read(&mut buf, true) {
                            Ok(n) => break n,
                            Err(SyscallError::EAGAIN) if Instant::now() < until => {
                                std::thread::yield_now();
                            }
                            Err(err) => panic!("waiting for FUSE request: {err:?}"),
                        }
                    };
                    let opcode = u32::from_le_bytes(buf[4..8].try_into().unwrap());
                    let id = u64::from_le_bytes(buf[8..16].try_into().unwrap());
                    let body = &buf[FUSE_IN_HEADER_LEN..n];
                    let reply = match opcode {
                        FUSE_INIT => {
                            let mut init = [0u8; 64];
                            init[..4].copy_from_slice(&FUSE_KERNEL_VERSION.to_le_bytes());
                            init[4..8].copy_from_slice(&FUSE_KERNEL_MINOR_VERSION.to_le_bytes());
                            init[20..24].copy_from_slice(&(CHUNK as u32).to_le_bytes());
                            make_test_reply(id, 0, &init)
                        }
                        FUSE_OPEN => {
                            let mut out = [0u8; FUSE_OPEN_OUT_LEN];
                            out[..8].copy_from_slice(&FH.to_le_bytes());
                            make_test_reply(id, 0, &out)
                        }
                        FUSE_GETATTR => {
                            let mut out = [0u8; FUSE_ATTR_OUT_LEN];
                            let size = start + accepted.len() as u64;
                            out[16..].copy_from_slice(&make_fuse_attr(42, size, 0o100644));
                            make_test_reply(id, 0, &out)
                        }
                        FUSE_WRITE => {
                            assert_eq!(&body[..8], &FH.to_le_bytes());
                            let offset = u64::from_le_bytes(body[8..16].try_into().unwrap());
                            assert_eq!(offset, start + accepted.len() as u64);
                            assert_eq!(&body[16..20], &(CHUNK as u32).to_le_bytes());
                            assert_eq!(body.len(), 40 + CHUNK);
                            match replies.next().expect("unexpected extra FUSE_WRITE") {
                                Count(n) => {
                                    accepted.extend_from_slice(&body[40..40 + *n as usize]);
                                    make_test_reply(id, 0, &u64::from(*n).to_le_bytes())
                                }
                                NoSpace => make_test_reply(id, -28, &[]),
                                Truncated => make_test_reply(id, 0, &[0; 3]),
                            }
                        }
                        FUSE_RELEASE => {
                            assert!(replies.next().is_none(), "missing FUSE_WRITE");
                            dev.write(&make_test_reply(id, 0, &[])).unwrap();
                            return accepted;
                        }
                        _ => panic!("unexpected FUSE opcode {opcode}"),
                    };
                    dev.write(&reply).unwrap();
                }
            });

            let prepared = PreparedFileHandle::try_new()
                .unwrap()
                .bind_filesystem(fs.clone());
            let mut flags = OpenFlags::O_WRONLY;
            if matches!(op, Append(_)) {
                flags |= OpenFlags::O_APPEND;
            }
            let fd = inode.open(OpenFlags(flags), prepared).unwrap();
            let file = fd.as_any().downcast_ref::<FileHandle>().unwrap();
            let id = fs_notify::create_inotify(fs_notify::IN_NONBLOCK).unwrap();
            let watch = fs_notify::get_inotify(id).unwrap();
            watch
                .add_watch(fs.fs_id(), 42, fs_notify::IN_MODIFY)
                .unwrap();

            let mut input = [1u8; 2 * CHUNK];
            input[CHUNK..].fill(2);
            let result = match op {
                Pwrite(offset) => file.pwrite(offset, &input),
                _ => file.write(&input),
            };
            let position = file.current_offset();
            let events = watch.read_with_commit(64, |wire| {
                assert_eq!(&wire[4..8], &fs_notify::IN_MODIFY.to_ne_bytes());
                Ok(())
            });
            fs_notify::close_inotify(id);
            drop(fd);
            let accepted = daemon.join().unwrap();

            assert_eq!(result, expected);
            let count = expected.unwrap_or(0);
            assert_eq!(accepted, &input[..count]);
            if count == 0 {
                assert_eq!(events, Err(SyscallError::EAGAIN));
            } else {
                assert_eq!(events, Ok(fs_notify::INOTIFY_EVENT_HDR_SIZE));
            }
            let end = match (op, expected) {
                (Pwrite(_), _) | (_, Err(_)) => 0,
                _ => start + count as u64,
            };
            assert_eq!(position, end);
        }

        #[test]
        fn later_error_preserves_progress() {
            check(Write, &[Count(4096), NoSpace], Ok(4096));
            check(Pwrite(37), &[Count(4096), Truncated], Ok(4096));
        }

        #[test]
        fn first_error_preserves_errno() {
            check(Write, &[NoSpace], Err(FsError::NoSpace));
            check(Write, &[Truncated], Err(FsError::Io));
        }

        #[test]
        fn short_reply_stops_at_acknowledged_bytes() {
            check(Write, &[Count(4096), Count(1024)], Ok(5120));
            check(Write, &[Count(4096), Count(0)], Ok(4096));
            check(Write, &[Count(1024)], Ok(1024));
            check(Write, &[Count(0)], Ok(0));
        }

        #[test]
        fn append_offset_tracks_progress() {
            check(Append(123), &[NoSpace], Err(FsError::NoSpace));
            check(Append(123), &[Count(4096), NoSpace], Ok(4096));
            check(Append(i64::MAX as u64 - 4096), &[Count(4096)], Ok(4096));
        }

        #[test]
        fn issue_910_append_overflow_sends_no_write() {
            check(Append(i64::MAX as u64 - 4095), &[], Err(FsError::Overflow));
            check(Append(u64::MAX - 4096), &[], Err(FsError::Overflow));
        }
    }

    #[test]
    fn test_fuse_mount_options_parser() {
        let opts = parse_fuse_mount_options(
            "fd=5,rootmode=40755,user_id=1000,group_id=1000,allow_other,max_read=32768",
        )
        .expect("parse fuse opts");
        assert_eq!(opts.fd, 5);
        assert_eq!(opts.root_mode, 0o40755);
        assert_eq!(opts.user_id, 1000);
        assert_eq!(opts.group_id, 1000);
        assert!(opts.allow_other);
        assert_eq!(opts.max_read, 32768);

        assert!(parse_fuse_mount_options("rootmode=40755").is_err());
        assert!(parse_fuse_mount_options("fd=-1").is_err());
        // Non-directory rootmode must be rejected.
        assert!(parse_fuse_mount_options("fd=5,rootmode=100644").is_err());
    }

    #[test]
    fn test_fuse_init_handshake_and_abort_on_close() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = FuseDevEndpoint::open_new().expect("open /dev/fuse");
        let ch = dev.channel();
        let opts = FuseMountOptions::default();

        // Mount enqueues FUSE_INIT without blocking.
        let fs = FuseFs::mount(ch.clone(), opts).expect("mount fuse");
        assert_eq!(fs.fs_type(), "fuse");
        assert!(fs.is_userspace_blocking());
        assert!(dev.poll_status().readable);

        // Daemon reads FUSE_INIT from /dev/fuse.
        let mut req_buf = alloc::vec![0u8; 4096];
        let n = dev.read(&mut req_buf, true).expect("read FUSE_INIT");
        assert!(n >= FUSE_IN_HEADER_LEN);
        let opcode = u32::from_le_bytes(req_buf[4..8].try_into().unwrap());
        let unique = u64::from_le_bytes(req_buf[8..16].try_into().unwrap());
        assert_eq!(opcode, FUSE_INIT);

        // Daemon replies with FUSE_INIT_OUT.
        let mut init_out = [0u8; 64];
        init_out[0..4].copy_from_slice(&FUSE_KERNEL_VERSION.to_le_bytes());
        init_out[4..8].copy_from_slice(&FUSE_KERNEL_MINOR_VERSION.to_le_bytes());
        init_out[8..12].copy_from_slice(&(65536u32).to_le_bytes());
        init_out[20..24].copy_from_slice(&(32768u32).to_le_bytes());
        let reply = make_test_reply(unique, 0, &init_out);
        assert_eq!(
            dev.write(&reply).expect("write FUSE_INIT reply"),
            reply.len()
        );
        assert_eq!(ch.max_write(), 32768);

        check_lookup_lifetime(&fs, &dev, &mut req_buf);

        // Dropping the last /dev/fuse endpoint aborts the channel cleanly (no hang):
        // root stat still succeeds so umount2 can resolve the mountpoint, while
        // child operations fail immediately with Io.
        drop(dev);
        assert!(fs.root_inode().stat().is_ok());
        assert!(matches!(fs.lookup(&fs.root_inode(), "x"), Err(FsError::Io)));
    }

    fn check_lookup_lifetime(fs: &FuseFs, dev: &FuseDevEndpoint, req: &mut [u8]) {
        extern crate std;
        use kernel_core::fuse_channel::FUSE_FORGET;

        let inode = fs.get_or_create_inode(42, FileType::Regular).unwrap();
        let same = fs.get_or_create_inode(42, FileType::Regular).unwrap();
        assert!(Arc::ptr_eq(&inode, &same));
        assert!(matches!(
            fs.get_or_create_inode(42, FileType::Directory),
            Err(FsError::Io)
        ));
        assert_eq!(inode.nlookup.load(Ordering::Acquire), 2);
        drop((inode, same));
        let n = dev.read(req, true).expect("coalesced lookup forget");
        assert_eq!(n, FUSE_IN_HEADER_LEN + 8);
        assert_eq!(
            u32::from_le_bytes(req[4..8].try_into().unwrap()),
            FUSE_FORGET
        );
        assert_eq!(u64::from_le_bytes(req[16..24].try_into().unwrap()), 42);
        assert_eq!(&req[FUSE_IN_HEADER_LEN..n], &3u64.to_le_bytes());

        #[cfg(feature = "host_harness")]
        {
            // Fill the existing backing so the next lookup must allocate
            // first the Arc, then a larger map. Fail each in turn and verify
            // each OOM failure still emits a compensating FUSE_FORGET(42, 1).
            let capacity = fs.inodes.lock().capacity();
            let mut held = Vec::new();
            held.try_reserve_exact(capacity - 1).unwrap();
            for id in 1..capacity {
                // lint-fallible: PREALLOCATED(capacity - 1 non-root inodes above)
                held.push(
                    fs.get_or_create_inode(100 + id as u64, FileType::Regular)
                        .unwrap(),
                );
            }
            assert_eq!(fs.inodes.lock().len(), capacity);
            for fail_at in [0, 1] {
                crate::allocation_probe::fail_allocations_from(fail_at);
                let result = fs.get_or_create_inode(42, FileType::Regular);
                assert!(crate::allocation_probe::finish_failure());
                assert!(matches!(result, Err(FsError::NoMem)));
                assert!(!fs.inodes.lock().contains_key(&42));
                let n = dev.read(req, true).expect("compensating oom forget");
                assert_eq!(n, FUSE_IN_HEADER_LEN + 8);
                assert_eq!(
                    u32::from_le_bytes(req[4..8].try_into().unwrap()),
                    FUSE_FORGET
                );
                assert_eq!(u64::from_le_bytes(req[16..24].try_into().unwrap()), 42);
                assert_eq!(&req[FUSE_IN_HEADER_LEN..n], &1u64.to_le_bytes());
            }
            drop(held);
            while dev.read(req, true).is_ok() {}
        }

        // Race the final owner against a different type for the same id.
        // Either the live type is rejected or a fresh inode is installed.
        {
            let barrier = std::sync::Barrier::new(2);
            std::thread::scope(|workers| {
                workers.spawn(|| {
                    for _ in 0..64 {
                        let file = fs.get_or_create_inode(42, FileType::Regular).unwrap();
                        barrier.wait();
                        drop(file);
                        barrier.wait();
                    }
                });
                for _ in 0..64 {
                    barrier.wait();
                    let result = fs.get_or_create_inode(42, FileType::Directory);
                    let valid = matches!(&result, Ok(node) if node.file_type == FileType::Directory)
                        || matches!(&result, Err(FsError::Io));
                    drop(result);
                    barrier.wait();
                    assert!(valid);
                }
            });
        }
        assert!(!fs.inodes.lock().contains_key(&42));
    }

    #[test]
    fn test_fuse_attr_and_entry_parsing() {
        let attr = make_fuse_attr(42, 1234, 0o100644);
        let mut entry = alloc::vec![0u8; FUSE_ENTRY_OUT_LEN];
        entry[0..8].copy_from_slice(&42u64.to_le_bytes());
        entry[40..40 + FUSE_ATTR_LEN].copy_from_slice(&attr);
        let (nodeid, st) = parse_fuse_entry_out(7, &entry).expect("parse entry");
        assert_eq!(nodeid, 42);
        assert_eq!(st.ino, 42);
        assert_eq!(st.size, 1234);
        assert_eq!(st.mode.file_type, FileType::Regular);
        assert_eq!(st.mode.perm, 0o644);

        // Child entry with FUSE_ROOT_ID must be rejected.
        entry[0..8].copy_from_slice(&FUSE_ROOT_ID.to_le_bytes());
        assert!(matches!(parse_fuse_entry_out(7, &entry), Err(FsError::Io)));

        // Invalid S_IFMT == 0 must be rejected.
        let bad_attr = make_fuse_attr(42, 0, 0o000644);
        assert!(matches!(
            parse_fuse_attr(7, 42, &bad_attr),
            Err(FsError::Io)
        ));
    }

    #[test]
    fn test_acct_rejects_userspace_backed_and_non_regular_targets() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = FuseDevEndpoint::open_new().expect("open /dev/fuse");
        let fuse_fs =
            FuseFs::mount(dev.channel(), FuseMountOptions::default()).expect("mount fuse");
        let fuse_file = fuse_fs
            .get_or_create_inode(7, FileType::Regular)
            .expect("fuse inode");
        assert!(crate::manager::is_userspace_backed_inode(
            fuse_file.as_ref()
        ));

        let acct_flags =
            OpenFlags(OpenFlags::O_WRONLY | OpenFlags::O_APPEND | OpenFlags::O_NONBLOCK);
        let fuse_fd = crate::traits::PreparedFileHandle::try_new()
            .expect("prepared fuse handle")
            .bind_filesystem(Arc::clone(&fuse_fs) as Arc<dyn FileSystem>)
            .finalize(Arc::clone(&fuse_file) as Arc<dyn Inode>, acct_flags, true);
        let fuse_handle = fuse_fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("file handle");
        assert_eq!(
            crate::manager::validate_acct_file_handle(fuse_handle),
            Err(SyscallError::EACCES)
        );

        // OverlayFS stacked over a FUSE lower layer must propagate
        // `is_userspace_blocking()` and be rejected by `validate_acct_file_handle`.
        let mut lowers = mm::AdmittedVec::new(mm::HeapClass::Vfs);
        lowers
            .try_push(crate::overlayfs::OverlayLayer::standalone(
                Arc::clone(&fuse_fs) as Arc<dyn FileSystem>,
                fuse_fs.root_inode(),
            ))
            .ok()
            .expect("push lower");
        let ovl_fs =
            crate::overlayfs::OverlayFs::try_new(lowers, None, None).expect("overlay over fuse");
        assert!(ovl_fs.is_userspace_blocking());
        assert!(crate::manager::is_userspace_backed_inode(
            ovl_fs.root_inode().as_ref()
        ));
        let ovl_fd = crate::traits::PreparedFileHandle::try_new()
            .expect("prepared ovl handle")
            .bind_filesystem(Arc::clone(&ovl_fs) as Arc<dyn FileSystem>)
            .finalize(ovl_fs.root_inode(), acct_flags, false);
        let ovl_handle = ovl_fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("ovl handle");
        assert_eq!(
            crate::manager::validate_acct_file_handle(ovl_handle),
            Err(SyscallError::EACCES)
        );
        drop(ovl_fd);
        drop(ovl_fs);
        drop(fuse_fd);
        drop(fuse_file);
        drop(fuse_fs);
        drop(dev);

        // Kernel-backed ramfs regular file is accepted; directory -> EISDIR; FIFO -> EACCES
        // (and nonblocking write-only FIFO open fails with NoDevice instead of blocking).
        let ramfs = crate::ramfs::RamFs::try_new().expect("ramfs");
        let ram_root = ramfs.root_inode();
        let ram_file = ramfs
            .create(
                &ram_root,
                "pacct",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .expect("ramfs file");
        assert!(!crate::manager::is_userspace_backed_inode(
            ram_file.as_ref()
        ));
        let ram_fd = crate::traits::PreparedFileHandle::try_new()
            .expect("prepared ram handle")
            .bind_filesystem(Arc::clone(&ramfs) as Arc<dyn FileSystem>)
            .finalize(Arc::clone(&ram_file), acct_flags, true);
        let ram_handle = ram_fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("ram handle");
        assert_eq!(
            crate::manager::validate_acct_file_handle(ram_handle),
            Ok(())
        );

        let dir_fd = crate::traits::PreparedFileHandle::try_new()
            .expect("prepared dir handle")
            .bind_filesystem(Arc::clone(&ramfs) as Arc<dyn FileSystem>)
            .finalize(Arc::clone(&ram_root), acct_flags, false);
        let dir_handle = dir_fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("dir handle");
        assert_eq!(
            crate::manager::validate_acct_file_handle(dir_handle),
            Err(SyscallError::EISDIR)
        );

        let fifo_inode = ramfs
            .create(
                &ram_root,
                "pacct.fifo",
                FileMode::fifo(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .expect("ramfs fifo");
        // Readerless FIFO open with O_NONBLOCK must return NoDevice (ENXIO), never block.
        let fifo_prepared = crate::traits::PreparedFileHandle::try_new()
            .expect("prepared fifo open")
            .bind_filesystem(Arc::clone(&ramfs) as Arc<dyn FileSystem>);
        assert!(matches!(
            Arc::clone(&fifo_inode).open(acct_flags, fifo_prepared),
            Err(FsError::NoDevice)
        ));
        // Even if a FIFO handle is already open (e.g. a reader exists), acct rejects it.
        let fifo_fd = crate::traits::PreparedFileHandle::try_new()
            .expect("prepared fifo handle")
            .bind_filesystem(Arc::clone(&ramfs) as Arc<dyn FileSystem>)
            .finalize(fifo_inode, acct_flags, false);
        let fifo_handle = fifo_fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("fifo handle");
        assert_eq!(
            crate::manager::validate_acct_file_handle(fifo_handle),
            Err(SyscallError::EACCES)
        );

        // Pseudo-filesystems that expose writable regular control files (e.g.
        // cgroupfs) do not implement `supports_acct_target()` and are rejected.
        let cgroupfs = crate::cgroupfs::CgroupFs::new();
        let cg_procs = cgroupfs
            .lookup(&cgroupfs.root_inode(), "cgroup.procs")
            .expect("cgroup.procs");
        assert!(!cgroupfs.supports_acct_target());
        let cg_fd = crate::traits::PreparedFileHandle::try_new()
            .expect("prepared cgroup handle")
            .bind_filesystem(cgroupfs as Arc<dyn FileSystem>)
            .finalize(cg_procs, acct_flags, true);
        let cg_handle = cg_fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("cgroup handle");
        assert_eq!(
            crate::manager::validate_acct_file_handle(cg_handle),
            Err(SyscallError::EACCES)
        );

        // Any misaligned accounting file (e.g. left at 32 bytes by a prior
        // partial write, across one or multiple files, or via same-inode
        // rotation before append) is rejected by BOTH open validation AND
        // append until restored to a 64-byte boundary.
        let ram_file2 = ramfs
            .create(
                &ram_root,
                "pacct2",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .expect("ramfs file 2");
        let ram_fd2 = crate::traits::PreparedFileHandle::try_new()
            .expect("prepared ram handle 2")
            .bind_filesystem(Arc::clone(&ramfs) as Arc<dyn FileSystem>)
            .finalize(Arc::clone(&ram_file2), acct_flags, true);
        let ram_handle2 = ram_fd2
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("ram handle 2");

        let _ = ram_file.write_at(0, &[0xAB; 32]).expect("partial write 1");
        let _ = ram_file2.write_at(0, &[0xCD; 17]).expect("partial write 2");
        assert_eq!(
            crate::manager::validate_acct_file_handle(ram_handle),
            Err(SyscallError::EIO)
        );
        assert_eq!(
            crate::manager::validate_acct_file_handle(ram_handle2),
            Err(SyscallError::EIO)
        );
        // Even an already-validated handle refuses to append onto a misaligned
        // file because alignment is checked atomically under the inode lock.
        assert_eq!(
            crate::manager::append_acct_record_to_handle(ram_handle, &[0x55; 64]),
            Err(SyscallError::EIO)
        );
        assert_eq!(ram_file.stat().expect("stat").size, 32);

        // Truncating back to a 64-byte boundary restores both validation and append.
        ram_file.truncate(0).expect("truncate realign");
        assert_eq!(
            crate::manager::validate_acct_file_handle(ram_handle),
            Ok(())
        );
        assert_eq!(
            crate::manager::append_acct_record_to_handle(ram_handle, &[0x55; 64]),
            Ok(64)
        );
        assert_eq!(ram_file.stat().expect("stat after append").size, 64);
    }

    mod acct_test_support {
        extern crate std;
        use core::sync::atomic::Ordering;

        pub(super) struct HungFuseWatchdog {
            done: std::sync::Arc<core::sync::atomic::AtomicBool>,
            timed_out: std::sync::Arc<core::sync::atomic::AtomicBool>,
            handle: Option<std::thread::JoinHandle<()>>,
        }

        impl HungFuseWatchdog {
            // lint-fallible-fn: INFALLIBLE-OK(hosted unit test watchdog aborting hung FUSE channel on regression)
            pub(super) fn arm(
                ch: alloc::sync::Arc<kernel_core::fuse_channel::FuseChannel>,
                timeout: std::time::Duration,
            ) -> Self {
                let done = std::sync::Arc::new(core::sync::atomic::AtomicBool::new(false));
                let timed_out = std::sync::Arc::new(core::sync::atomic::AtomicBool::new(false));
                let d_done = done.clone();
                let d_to = timed_out.clone();
                let handle = std::thread::spawn(move || {
                    let deadline = std::time::Instant::now() + timeout;
                    while !d_done.load(Ordering::Acquire) {
                        if std::time::Instant::now() >= deadline {
                            d_to.store(true, Ordering::Release);
                            ch.abort();
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                });
                Self {
                    done,
                    timed_out,
                    handle: Some(handle),
                }
            }
        }

        impl Drop for HungFuseWatchdog {
            // lint-fallible-fn: INFALLIBLE-OK(hosted unit test watchdog teardown)
            fn drop(&mut self) {
                self.done.store(true, Ordering::Release);
                if let Some(h) = self.handle.take() {
                    let _ = h.join();
                }
                if !std::thread::panicking() {
                    assert!(
                        !self.timed_out.load(Ordering::Acquire),
                        "hung FUSE regression: operation blocked until watchdog aborted channel"
                    );
                }
            }
        }

        pub(super) struct AcctMutatorGuard {
            pub(super) stop: std::sync::Arc<core::sync::atomic::AtomicBool>,
            pub(super) req_tx: Option<std::sync::mpsc::Sender<Option<u64>>>,
            pub(super) handle: Option<std::thread::JoinHandle<()>>,
        }

        impl Drop for AcctMutatorGuard {
            // lint-fallible-fn: INFALLIBLE-OK(hosted unit test unwind guard joining mutator thread)
            fn drop(&mut self) {
                // Disconnect any pending handshake channel BEFORE setting `stop`
                // and joining so a panic in either thread never deadlocks Drop.
                drop(self.req_tx.take());
                self.stop.store(true, Ordering::Release);
                if let Some(h) = self.handle.take() {
                    let _ = h.join();
                }
            }
        }
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test verifying non-blocking hung-FUSE rejection, zero-copyup OverlayFS validation, and atomic aligned append)
    fn test_acct_open_rejects_hung_fuse_avoids_overlay_copyup_and_appends_atomically() {
        extern crate std;
        use std::sync::Arc as StdArc;

        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let vfs = crate::manager::Vfs::new();
        let root_ns = &*kernel_core::ROOT_MNT_NAMESPACE;
        let root_fs = crate::ramfs::RamFs::try_new().expect("root ramfs");
        let root_dir = root_fs.root_inode();
        vfs.mount_in_namespace(root_ns, "/", root_fs.clone())
            .expect("mount root");

        let _ = root_fs
            .create(
                &root_dir,
                "fuse",
                FileMode::directory(0o755),
                &crate::topology::write().setup(0, 0),
            )
            .expect("mkdir /fuse");
        let _ = root_fs
            .create(
                &root_dir,
                "ovl",
                FileMode::directory(0o755),
                &crate::topology::write().setup(0, 0),
            )
            .expect("mkdir /ovl");

        // 1. Mount a FUSE filesystem whose daemon NEVER replies. `open_acct_target`
        // must fail immediately with `PermDenied` without issuing blocking RPCs.
        // Armed with a bounded watchdog so a regression aborts the channel and
        // fails promptly instead of stalling while holding `HEAP_TEST_LOCK`.
        let hung_dev = FuseDevEndpoint::open_new().expect("open hung /dev/fuse");
        let hung_ch = hung_dev.channel();
        let _hung_watchdog = acct_test_support::HungFuseWatchdog::arm(
            hung_ch.clone(),
            std::time::Duration::from_secs(5),
        );
        let hung_fuse =
            FuseFs::mount(hung_ch, FuseMountOptions::default()).expect("mount hung fuse");
        vfs.mount_in_namespace(root_ns, "/fuse", hung_fuse)
            .expect("mount /fuse");
        let ctx = vfs.trusted_context(root_ns).expect("trusted ctx");
        assert_eq!(
            vfs.open_acct_target_with_context("/fuse/pacct", ctx).err(),
            Some(FsError::PermDenied)
        );
        drop(_hung_watchdog);

        // 2. Kernel-backed OverlayFS: a lower-only misaligned file must be
        // rejected with `FsError::Io` WITHOUT copying up to the upper layer.
        let upper_fs = crate::ramfs::RamFs::try_new().expect("ovl upper ramfs");
        let lower_fs = crate::ramfs::RamFs::try_new().expect("ovl lower ramfs");
        let lower_root = lower_fs.root_inode();
        let lower_misaligned = lower_fs
            .create(
                &lower_root,
                "misaligned",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .expect("lower misaligned");
        lower_misaligned
            .write_at(0, &[0x11; 32])
            .expect("write misaligned lower");
        let lower_aligned = lower_fs
            .create(
                &lower_root,
                "aligned",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .expect("lower aligned");
        lower_aligned
            .write_at(0, &[0x22; 64])
            .expect("write aligned lower");

        let mut lowers = mm::AdmittedVec::new(mm::HeapClass::Vfs);
        lowers
            .try_push(crate::overlayfs::OverlayLayer::standalone(
                Arc::clone(&lower_fs) as Arc<dyn FileSystem>,
                lower_root,
            ))
            .ok()
            .expect("push lower");
        let upper_root = upper_fs.root_inode();
        let upper_dir = upper_fs
            .create(
                &upper_root,
                "upper",
                FileMode::directory(0o755),
                &crate::topology::write().setup(0, 0),
            )
            .expect("mkdir upper");
        let work_dir = upper_fs
            .create(
                &upper_root,
                "work",
                FileMode::directory(0o755),
                &crate::topology::write().setup(0, 0),
            )
            .expect("mkdir work");
        let ovl_fs = crate::overlayfs::OverlayFs::try_new(
            lowers,
            Some(crate::overlayfs::OverlayLayer::standalone(
                Arc::clone(&upper_fs) as Arc<dyn FileSystem>,
                Arc::clone(&upper_dir),
            )),
            Some(crate::overlayfs::OverlayLayer::standalone(
                Arc::clone(&upper_fs) as Arc<dyn FileSystem>,
                work_dir,
            )),
        )
        .expect("overlayfs");
        vfs.mount_in_namespace(root_ns, "/ovl", ovl_fs)
            .expect("mount /ovl");

        let ctx_ovl_bad = vfs.trusted_context(root_ns).expect("trusted ctx");
        assert_eq!(
            vfs.open_acct_target_with_context("/ovl/misaligned", ctx_ovl_bad)
                .err(),
            Some(FsError::Io)
        );
        // Upper layer must remain untouched (no persistent copy-up on rejection).
        assert!(matches!(
            upper_fs.lookup(&upper_dir, "misaligned"),
            Err(FsError::NotFound)
        ));

        // Aligned lower-only file opens cleanly and appends atomically to 128 bytes.
        let ctx_ovl_ok = vfs.trusted_context(root_ns).expect("trusted ctx");
        let ovl_fd = vfs
            .open_acct_target_with_context("/ovl/aligned", ctx_ovl_ok)
            .expect("open aligned overlay acct target");
        let ovl_handle = ovl_fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("ovl handle");
        assert_eq!(
            crate::manager::append_acct_record_to_handle(ovl_handle, &[0x33; 64]),
            Ok(64)
        );
        assert_eq!(ovl_handle.inode().stat().expect("ovl stat").size, 128);

        // 3. Read-only mount/filesystem errno consistency: directories return
        // `IsDir` (`EISDIR`) even on a read-only overlay/mount, and regular
        // files on inherently read-only or read-only-mounted filesystems return
        // `ReadOnly` (`EROFS`) rather than `PermDenied` (`EACCES`).
        let _ = root_fs
            .create(
                &root_dir,
                "ro_ovl",
                FileMode::directory(0o755),
                &crate::topology::write().setup(0, 0),
            )
            .expect("mkdir /ro_ovl");
        let mut ro_lowers = mm::AdmittedVec::new(mm::HeapClass::Vfs);
        ro_lowers
            .try_push(crate::overlayfs::OverlayLayer::standalone(
                Arc::clone(&lower_fs) as Arc<dyn FileSystem>,
                lower_fs.root_inode(),
            ))
            .ok()
            .expect("push ro lower");
        let ro_ovl_fs =
            crate::overlayfs::OverlayFs::try_new(ro_lowers, None, None).expect("ro overlayfs");
        vfs.mount_in_namespace(root_ns, "/ro_ovl", ro_ovl_fs)
            .expect("mount /ro_ovl");
        let ctx_ro_dir = vfs.trusted_context(root_ns).expect("trusted ctx");
        assert_eq!(
            vfs.open_acct_target_with_context("/ro_ovl", ctx_ro_dir)
                .err(),
            Some(FsError::IsDir)
        );
        let ctx_ro_file = vfs.trusted_context(root_ns).expect("trusted ctx");
        assert_eq!(
            vfs.open_acct_target_with_context("/ro_ovl/aligned", ctx_ro_file)
                .err(),
            Some(FsError::ReadOnly)
        );

        // 4. Deterministic pre-phase + unwind-safe concurrent truncate vs
        // atomic aligned append: verifies both aligned and misaligned outcomes
        // occur and every successful append lands strictly on a 64-byte boundary.
        let race_inode = root_fs
            .create(
                &root_dir,
                "race_pacct",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .expect("race file");

        // Deterministic pre-phase establishing both aligned and misaligned cases.
        race_inode.truncate(64).expect("align truncate");
        assert_eq!(
            race_inode.append_write_aligned(&[0x99; 64], 64),
            Ok((64, 128))
        );
        race_inode.truncate(33).expect("misalign truncate");
        assert_eq!(
            race_inode.append_write_aligned(&[0x99; 64], 64),
            Err(FsError::Io)
        );

        let stop = StdArc::new(core::sync::atomic::AtomicBool::new(false));
        let mutator_ops = StdArc::new(core::sync::atomic::AtomicUsize::new(0));
        let (req_tx, req_rx) = std::sync::mpsc::channel::<Option<u64>>();
        let (ack_tx, ack_rx) = std::sync::mpsc::channel::<()>();
        let stop_t = StdArc::clone(&stop);
        let ops_t = StdArc::clone(&mutator_ops);
        let inode_t = Arc::clone(&race_inode);
        let mut guard = acct_test_support::AcctMutatorGuard {
            stop: StdArc::clone(&stop),
            req_tx: Some(req_tx),
            handle: Some(std::thread::spawn(move || {
                // Coordinated handshake phase via disconnectable channels:
                // deterministically expose both aligned (64) and misaligned (33)
                // EOF states from the live mutator thread without barrier
                // deadlocks on unwind. `None` transitions to unconstrained stress.
                while let Ok(cmd) = req_rx.recv() {
                    match cmd {
                        Some(len) => {
                            inode_t.truncate(len).expect("handshake truncate");
                            if ack_tx.send(()).is_err() {
                                return;
                            }
                        }
                        None => break,
                    }
                }
                if stop_t.load(Ordering::Acquire) {
                    return;
                }

                // Unconstrained concurrent stress phase.
                let mut i = 0u32;
                while !stop_t.load(Ordering::Acquire) {
                    let target = if (i & 1) == 0 { 33 } else { 64 };
                    inode_t
                        .truncate(target)
                        .expect("concurrent truncate must succeed");
                    i = i.wrapping_add(1);
                    // lint-fetch-add: allow (test op counter)
                    ops_t.fetch_add(1, Ordering::Release);
                    std::thread::yield_now();
                }
            })),
        };

        let handshake_timeout = std::time::Duration::from_secs(2);
        // Handshake 1: observe aligned EOF set by mutator thread.
        guard
            .req_tx
            .as_ref()
            .expect("req_tx")
            .send(Some(64))
            .expect("send aligned handshake");
        ack_rx
            .recv_timeout(handshake_timeout)
            .expect("aligned handshake ack");
        assert_eq!(
            race_inode.append_write_aligned(&[0x99; 64], 64),
            Ok((64, 128))
        );

        // Handshake 2: observe misaligned EOF set by mutator thread.
        guard
            .req_tx
            .as_ref()
            .expect("req_tx")
            .send(Some(33))
            .expect("send misaligned handshake");
        ack_rx
            .recv_timeout(handshake_timeout)
            .expect("misaligned handshake ack");
        assert_eq!(
            race_inode.append_write_aligned(&[0x99; 64], 64),
            Err(FsError::Io)
        );

        // Release mutator into unconstrained concurrent stress phase.
        guard
            .req_tx
            .take()
            .expect("req_tx")
            .send(None)
            .expect("start stress phase");

        // Unconstrained concurrent stress phase: verify every append either
        // lands on a 64-byte boundary or cleanly fails with `FsError::Io`,
        // regardless of scheduler interleaving.
        let mut stress_iters = 0usize;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            match race_inode.append_write_aligned(&[0x99; 64], 64) {
                Ok((n, end_off)) => {
                    assert_eq!(n, 64);
                    assert_eq!(
                        end_off % 64,
                        0,
                        "atomic aligned append landed at misaligned end_off={}",
                        end_off
                    );
                }
                Err(FsError::Io) => {}
                Err(other) => panic!("unexpected aligned append error: {:?}", other),
            }
            stress_iters += 1;
            if stress_iters >= 200 && mutator_ops.load(Ordering::Acquire) >= 20 {
                break;
            }
            if (stress_iters & 31) == 0 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            } else {
                std::thread::yield_now();
            }
        }
        guard.stop.store(true, Ordering::Release);
        guard
            .handle
            .take()
            .expect("mutator handle")
            .join()
            .expect("mutator join");
        assert!(
            mutator_ops.load(Ordering::Acquire) >= 20,
            "mutator must complete meaningful concurrent truncations"
        );
        assert!(
            stress_iters >= 200,
            "appender must complete meaningful concurrent appends"
        );
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test verifying batched FUSE readdir)
    fn test_fuse_open_dir_batches_1000_entries_single_opendir_releasedir() {
        extern crate std;
        use core::sync::atomic::{AtomicBool, AtomicUsize};
        use std::sync::Arc as StdArc;

        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        const TOTAL: usize = 1000;
        const DIR_FH: u64 = 0x55AA_1234;

        let dev = FuseDevEndpoint::open_new().expect("open /dev/fuse");
        let ch = dev.channel();
        let fs = FuseFs::mount(ch, FuseMountOptions::default()).expect("mount fuse");

        let opendir_cnt = StdArc::new(AtomicUsize::new(0));
        let readdir_cnt = StdArc::new(AtomicUsize::new(0));
        let releasedir_cnt = StdArc::new(AtomicUsize::new(0));
        let stop = StdArc::new(AtomicBool::new(false));

        let d_open = opendir_cnt.clone();
        let d_read = readdir_cnt.clone();
        let d_rel = releasedir_cnt.clone();
        let d_stop = stop.clone();

        // Non-monotonic non-zero cookie mapping to verify FUSE accepts decreasing opaque cookies.
        let cookie_for_index = |idx: usize| -> u64 { (((idx + 1) as u64) ^ 0xFF) + 1 };
        let index_for_offset = |off: u64| -> usize {
            if off == 0 {
                0
            } else {
                ((off - 1) ^ 0xFF) as usize
            }
        };

        let daemon = std::thread::spawn(move || {
            let mut req_buf = alloc::vec![0u8; 4096];
            loop {
                match dev.read(&mut req_buf, true) {
                    Ok(n) if n >= FUSE_IN_HEADER_LEN => {
                        let opcode = u32::from_le_bytes(req_buf[4..8].try_into().unwrap());
                        let unique = u64::from_le_bytes(req_buf[8..16].try_into().unwrap());
                        let body = &req_buf[FUSE_IN_HEADER_LEN..n];
                        match opcode {
                            FUSE_INIT => {
                                let mut init_out = [0u8; 64];
                                init_out[0..4].copy_from_slice(&FUSE_KERNEL_VERSION.to_le_bytes());
                                init_out[4..8]
                                    .copy_from_slice(&FUSE_KERNEL_MINOR_VERSION.to_le_bytes());
                                init_out[8..12].copy_from_slice(&(65536u32).to_le_bytes());
                                init_out[20..24].copy_from_slice(&(32768u32).to_le_bytes());
                                let reply = make_test_reply(unique, 0, &init_out);
                                let _ = dev.write(&reply);
                            }
                            FUSE_OPENDIR => {
                                // lint-fetch-add: allow (test opendir counter)
                                d_open.fetch_add(1, Ordering::SeqCst);
                                let mut out = [0u8; 16];
                                out[0..8].copy_from_slice(&DIR_FH.to_le_bytes());
                                let reply = make_test_reply(unique, 0, &out);
                                let _ = dev.write(&reply);
                            }
                            FUSE_READDIR => {
                                // lint-fetch-add: allow (test readdir counter)
                                d_read.fetch_add(1, Ordering::SeqCst);
                                let fh = u64::from_le_bytes(body[0..8].try_into().unwrap());
                                assert_eq!(fh, DIR_FH);
                                let off = u64::from_le_bytes(body[8..16].try_into().unwrap());
                                let max_sz =
                                    u32::from_le_bytes(body[16..20].try_into().unwrap()) as usize;
                                let mut payload = Vec::new();
                                let mut idx = index_for_offset(off);
                                while idx < TOTAL {
                                    let name = std::format!("entry_{:04}", idx);
                                    let rec_len = (FUSE_DIRENT_HEADER_LEN + name.len() + 7) & !7;
                                    if payload.len() + rec_len > max_sz {
                                        break;
                                    }
                                    let start = payload.len();
                                    payload.resize(start + rec_len, 0);
                                    let ino = (1000 + idx) as u64;
                                    let next = cookie_for_index(idx);
                                    payload[start..start + 8].copy_from_slice(&ino.to_le_bytes());
                                    payload[start + 8..start + 16]
                                        .copy_from_slice(&next.to_le_bytes());
                                    payload[start + 16..start + 20]
                                        .copy_from_slice(&(name.len() as u32).to_le_bytes());
                                    payload[start + 20..start + 24]
                                        .copy_from_slice(&8u32.to_le_bytes()); // DT_REG
                                    payload[start + 24..start + 24 + name.len()]
                                        .copy_from_slice(name.as_bytes());
                                    idx += 1;
                                }
                                let reply = make_test_reply(unique, 0, &payload);
                                let _ = dev.write(&reply);
                            }
                            FUSE_RELEASEDIR => {
                                // lint-fetch-add: allow (test releasedir counter)
                                d_rel.fetch_add(1, Ordering::SeqCst);
                                let reply = make_test_reply(unique, 0, &[]);
                                let _ = dev.write(&reply);
                            }
                            _ => {
                                let reply = make_test_reply(unique, 0, &[]);
                                let _ = dev.write(&reply);
                            }
                        }
                    }
                    _ => {
                        if d_stop.load(Ordering::Acquire) {
                            break;
                        }
                        std::thread::yield_now();
                    }
                }
            }
        });

        let root = fs.root_inode();
        let prepared = PreparedFileHandle::try_new()
            .expect("prepared handle")
            .bind_filesystem(fs.clone());
        let fd = root
            .open(OpenFlags(OpenFlags::O_RDONLY), prepared)
            .expect("open fuse root dir");
        let fh = fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("FileHandle");
        let open_dir = fh.inode();

        let mut names = Vec::new();
        let mut off = 0usize;
        while let Some((next, ent)) = open_dir.readdir(off).expect("fuse readdir") {
            names.push(ent.name);
            off = next;
        }
        assert_eq!(names.len(), TOTAL);
        assert_eq!(names[0], "entry_0000");
        assert_eq!(names[TOTAL - 1], "entry_0999");

        drop(fd);
        // Allow async FUSE_RELEASEDIR to be read by daemon thread.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while releasedir_cnt.load(Ordering::SeqCst) < 1 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        stop.store(true, Ordering::Release);
        drop(fs);
        daemon.join().expect("daemon join");

        assert_eq!(opendir_cnt.load(Ordering::SeqCst), 1);
        assert_eq!(releasedir_cnt.load(Ordering::SeqCst), 1);
        let rcnt = readdir_cnt.load(Ordering::SeqCst);
        // 1,000 * 40 bytes = 40,000 bytes -> ~10 full 4 KiB batches + 1 EOF = 11.
        assert!(
            rcnt <= 12,
            "expected ~11 FUSE_READDIR batches for 1,000 entries, got {}",
            rcnt
        );
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test verifying fail-closed identity-checked unlink on FUSE)
    fn test_fuse_unlink_if_same_inode_fails_closed_and_preserves_replacement() {
        extern crate std;
        use core::sync::atomic::{AtomicBool, AtomicUsize};
        use std::sync::Arc as StdArc;

        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        const REPL_INO: u64 = 99;
        const ORIG_INO: u64 = 42;

        let dev = FuseDevEndpoint::open_new().expect("open /dev/fuse");
        let ch = dev.channel();
        let fs = FuseFs::mount(ch, FuseMountOptions::default()).expect("mount fuse");

        let total_post_init_rpcs = StdArc::new(AtomicUsize::new(0));
        let getattr_cnt = StdArc::new(AtomicUsize::new(0));
        let unlink_cnt = StdArc::new(AtomicUsize::new(0));
        let lookup_cnt = StdArc::new(AtomicUsize::new(0));
        let file_exists = StdArc::new(AtomicBool::new(true));
        let stop = StdArc::new(AtomicBool::new(false));

        let d_total = total_post_init_rpcs.clone();
        let d_getattr = getattr_cnt.clone();
        let d_unlink = unlink_cnt.clone();
        let d_lookup = lookup_cnt.clone();
        let d_exists = file_exists.clone();
        let d_stop = stop.clone();

        let daemon = std::thread::spawn(move || {
            let mut req_buf = alloc::vec![0u8; 4096];
            loop {
                match dev.read(&mut req_buf, true) {
                    Ok(n) if n >= FUSE_IN_HEADER_LEN => {
                        let opcode = u32::from_le_bytes(req_buf[4..8].try_into().unwrap());
                        let unique = u64::from_le_bytes(req_buf[8..16].try_into().unwrap());
                        let nodeid = u64::from_le_bytes(req_buf[16..24].try_into().unwrap());
                        match opcode {
                            FUSE_INIT => {
                                let mut init_out = [0u8; 64];
                                init_out[0..4].copy_from_slice(&FUSE_KERNEL_VERSION.to_le_bytes());
                                init_out[4..8]
                                    .copy_from_slice(&FUSE_KERNEL_MINOR_VERSION.to_le_bytes());
                                init_out[8..12].copy_from_slice(&(65536u32).to_le_bytes());
                                init_out[20..24].copy_from_slice(&(32768u32).to_le_bytes());
                                let reply = make_test_reply(unique, 0, &init_out);
                                let _ = dev.write(&reply);
                            }
                            FUSE_GETATTR => {
                                // lint-fetch-add: allow (test rpc counters)
                                d_total.fetch_add(1, Ordering::SeqCst);
                                // lint-fetch-add: allow (test getattr counter)
                                d_getattr.fetch_add(1, Ordering::SeqCst);
                                let attr = if nodeid == FUSE_ROOT_ID {
                                    make_fuse_attr(FUSE_ROOT_ID, 0, 0o040755)
                                } else {
                                    make_fuse_attr(nodeid, 128, 0o100600)
                                };
                                let mut out = [0u8; FUSE_ATTR_OUT_LEN];
                                out[16..FUSE_ATTR_OUT_LEN].copy_from_slice(&attr);
                                let reply = make_test_reply(unique, 0, &out);
                                let _ = dev.write(&reply);
                            }
                            FUSE_LOOKUP => {
                                // lint-fetch-add: allow (test rpc counters)
                                d_total.fetch_add(1, Ordering::SeqCst);
                                // lint-fetch-add: allow (test lookup counter)
                                d_lookup.fetch_add(1, Ordering::SeqCst);
                                if d_exists.load(Ordering::Acquire) {
                                    let attr = make_fuse_attr(REPL_INO, 128, 0o100600);
                                    let mut entry = [0u8; FUSE_ENTRY_OUT_LEN];
                                    entry[0..8].copy_from_slice(&REPL_INO.to_le_bytes());
                                    entry[40..40 + FUSE_ATTR_LEN].copy_from_slice(&attr);
                                    let reply = make_test_reply(unique, 0, &entry);
                                    let _ = dev.write(&reply);
                                } else {
                                    let reply = make_test_reply(unique, -2, &[]);
                                    let _ = dev.write(&reply);
                                }
                            }
                            FUSE_UNLINK => {
                                // lint-fetch-add: allow (test rpc counters)
                                d_total.fetch_add(1, Ordering::SeqCst);
                                // lint-fetch-add: allow (test unlink counter)
                                d_unlink.fetch_add(1, Ordering::SeqCst);
                                d_exists.store(false, Ordering::Release);
                                let reply = make_test_reply(unique, 0, &[]);
                                let _ = dev.write(&reply);
                            }
                            _ => {
                                // lint-fetch-add: allow (test rpc counters)
                                d_total.fetch_add(1, Ordering::SeqCst);
                                let reply = make_test_reply(unique, 0, &[]);
                                let _ = dev.write(&reply);
                            }
                        }
                    }
                    _ => {
                        if d_stop.load(Ordering::Acquire) {
                            break;
                        }
                        std::thread::yield_now();
                    }
                }
            }
        });

        struct DaemonGuard {
            stop: StdArc<AtomicBool>,
            handle: Option<std::thread::JoinHandle<()>>,
        }
        impl Drop for DaemonGuard {
            // lint-fallible-fn: INFALLIBLE-OK(hosted unit test unwind guard joining FUSE daemon)
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                if let Some(h) = self.handle.take() {
                    let _ = h.join();
                }
            }
        }
        let _daemon_guard = DaemonGuard {
            stop: stop.clone(),
            handle: Some(daemon),
        };

        // Also mount a completely unresponsive (hung) FUSE filesystem whose
        // daemon never replies to any request, guarded by a bounded watchdog so
        // any blocking regression aborts the channel and fails promptly instead
        // of stalling while holding `HEAP_TEST_LOCK`.
        let hung_dev = FuseDevEndpoint::open_new().expect("open hung /dev/fuse");
        let hung_ch = hung_dev.channel();
        let _hung_watchdog = acct_test_support::HungFuseWatchdog::arm(
            hung_ch.clone(),
            std::time::Duration::from_secs(5),
        );
        let hung_fs = FuseFs::mount(hung_ch, FuseMountOptions::default()).expect("mount hung");

        let vfs = crate::manager::Vfs::new();
        let root_ns = &*kernel_core::ROOT_MNT_NAMESPACE;
        let root_fs = crate::ramfs::RamFs::try_new().expect("root ramfs");
        let root_dir = root_fs.root_inode();
        vfs.mount_in_namespace(root_ns, "/", root_fs.clone())
            .expect("mount root");
        {
            let topo = crate::topology::write();
            let setup = topo.setup(0, 0);
            let _ = root_fs
                .create(&root_dir, "fuse", FileMode::directory(0o755), &setup)
                .expect("mkdir /fuse");
            let _ = root_fs
                .create(&root_dir, "hung_fuse", FileMode::directory(0o755), &setup)
                .expect("mkdir /hung_fuse");
        }
        drop(root_dir);
        let fuse_fs_id = fs.fs_id();
        let hung_fs_id = hung_fs.fs_id();
        vfs.mount_in_namespace(root_ns, "/fuse", fs.clone())
            .expect("mount fuse");
        vfs.mount_in_namespace(root_ns, "/hung_fuse", hung_fs.clone())
            .expect("mount hung fuse");

        // Identity-checked coredump cleanup on FUSE MUST fail closed with
        // `NotSupported` BEFORE issuing ANY FUSE RPC (FUSE_GETATTR, FUSE_LOOKUP,
        // or FUSE_UNLINK) — for direct root children, nested subdirectories,
        // mismatched or matching inodes, and completely hung daemons.
        let ctx1 = vfs.trusted_context(root_ns).expect("ctx 1");
        assert_eq!(
            vfs.unlink_if_same_inode_with_context("/fuse/core.123", fuse_fs_id, ORIG_INO, ctx1),
            Err(FsError::NotSupported),
            "identity-checked unlink on FUSE must fail closed for mismatched inode"
        );
        let ctx2 = vfs.trusted_context(root_ns).expect("ctx 2");
        assert_eq!(
            vfs.unlink_if_same_inode_with_context("/fuse/core.123", fuse_fs_id, REPL_INO, ctx2),
            Err(FsError::NotSupported),
            "identity-checked unlink on FUSE must fail closed even for matching inode (non-atomic RPC)"
        );
        let ctx3 = vfs.trusted_context(root_ns).expect("ctx 3");
        assert_eq!(
            vfs.unlink_if_same_inode_with_context(
                "/fuse/subdir/core.123",
                fuse_fs_id,
                ORIG_INO,
                ctx3
            ),
            Err(FsError::NotSupported),
            "identity-checked unlink on nested FUSE path must fail closed before lookup/stat"
        );
        let ctx4 = vfs.trusted_context(root_ns).expect("ctx 4");
        assert_eq!(
            vfs.unlink_if_same_inode_with_context(
                "/hung_fuse/core.123",
                hung_fs_id,
                ORIG_INO,
                ctx4
            ),
            Err(FsError::NotSupported),
            "identity-checked unlink on hung FUSE root child must not block"
        );
        let ctx5 = vfs.trusted_context(root_ns).expect("ctx 5");
        assert_eq!(
            vfs.unlink_if_same_inode_with_context(
                "/hung_fuse/subdir/core.123",
                hung_fs_id,
                ORIG_INO,
                ctx5
            ),
            Err(FsError::NotSupported),
            "identity-checked unlink on hung nested FUSE path must not block"
        );
        assert_eq!(
            total_post_init_rpcs.load(Ordering::SeqCst),
            0,
            "identity-checked unlink must issue ZERO post-init FUSE RPCs"
        );
        assert_eq!(
            getattr_cnt.load(Ordering::SeqCst),
            0,
            "identity-checked unlink must never emit FUSE_GETATTR"
        );
        assert_eq!(
            unlink_cnt.load(Ordering::SeqCst),
            0,
            "identity-checked unlink must never emit FUSE_UNLINK"
        );
        assert_eq!(
            lookup_cnt.load(Ordering::SeqCst),
            0,
            "identity-checked unlink must fail closed before issuing FUSE_LOOKUP"
        );
        assert!(
            file_exists.load(Ordering::Acquire),
            "replacement file on FUSE must remain intact"
        );

        // Ordinary unlink on FUSE still operates normally.
        vfs.unlink_trusted("/fuse/core.123", Some(false))
            .expect("ordinary FUSE unlink still succeeds");
        assert_eq!(unlink_cnt.load(Ordering::SeqCst), 1);
        assert!(!file_exists.load(Ordering::Acquire));

        drop((vfs, fs, hung_fs, hung_dev));
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn test_fuse_prepare_oom_preserves_active_fuse_mounts_counter() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Keep one live `FuseFs` mounted/prepared so `ACTIVE_FUSE_MOUNTS` is
        // non-zero (preventing saturating_sub(1) at 0 from masking an underflow!).
        let base_count = ACTIVE_FUSE_MOUNTS.load(Ordering::Acquire);
        let dev1 = FuseDevEndpoint::open_new().expect("open /dev/fuse 1");
        let ch1 = dev1.channel();
        let (fs1, prep1) = FuseFs::prepare(Arc::clone(&ch1), FuseMountOptions::default())
            .expect("prepare live fs1");
        assert_eq!(ACTIVE_FUSE_MOUNTS.load(Ordering::Acquire), base_count + 1);
        assert!(has_active_fuse_mounts());

        // Inject allocation failure at successive allocation indices `k` during
        // a second `FuseFs::prepare()` with a FRESH `/dev/fuse` endpoint and
        // channel per iteration (so channel request-tracking capacity is never
        // reused across probes), deterministically hitting EVERY fallible step
        // (`prepare_mount`, `Arc::try_new(Self)`, `Arc::try_new(FuseInode)`,
        // `inodes.try_insert`) and confirming `ACTIVE_FUSE_MOUNTS` remains
        // EXACTLY `base_count + 1` after every failed prepare!
        let mut hit_oom_count = 0usize;
        let mut eventually_succeeded = false;
        for fail_at in 0..16usize {
            let dev2 = FuseDevEndpoint::open_new().expect("open /dev/fuse 2");
            let ch2 = dev2.channel();
            crate::allocation_probe::begin_counting();
            crate::allocation_probe::fail_allocations_from(fail_at);
            let res = FuseFs::prepare(Arc::clone(&ch2), FuseMountOptions::default());
            let failed_alloc = crate::allocation_probe::finish_failure();
            let _ = crate::allocation_probe::end_counting();
            match res {
                Err(FsError::NoMem) => {
                    assert!(
                        failed_alloc,
                        "NoMem at fail_at={fail_at} must come from OOM probe"
                    );
                    hit_oom_count += 1;
                    assert_eq!(
                        ACTIVE_FUSE_MOUNTS.load(Ordering::Acquire),
                        base_count + 1,
                        "failed FuseFs::prepare at fail_at={fail_at} must leave ACTIVE_FUSE_MOUNTS strictly unchanged"
                    );
                    assert!(has_active_fuse_mounts());
                }
                Ok((fs2, prep2)) => {
                    assert_eq!(ACTIVE_FUSE_MOUNTS.load(Ordering::Acquire), base_count + 2);
                    drop((prep2, fs2));
                    assert_eq!(ACTIVE_FUSE_MOUNTS.load(Ordering::Acquire), base_count + 1);
                    eventually_succeeded = true;
                    drop((ch2, dev2));
                    break;
                }
                Err(other) => {
                    panic!("unexpected FuseFs::prepare error at fail_at={fail_at}: {other:?}")
                }
            }
            drop((ch2, dev2));
        }
        assert!(
            hit_oom_count >= 4 && eventually_succeeded,
            "fresh-channel probe must exercise all fallible FuseFs::prepare steps (prepare_mount, Arc::try_new(Self), Arc::try_new(FuseInode), inodes.try_insert) before succeeding (hit_oom_count={hit_oom_count})"
        );
        drop((prep1, fs1, ch1, dev1));
        assert_eq!(ACTIVE_FUSE_MOUNTS.load(Ordering::Acquire), base_count);
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test verifying FUSE O_SYNC write and chunk barrier per-open FUSE_FSYNC)
    fn test_fuse_sync_write_and_chunk_barrier_sends_per_open_fsync() {
        extern crate std;
        use core::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize};
        use kernel_core::process::FileOps;
        use std::sync::Arc as StdArc;

        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        const FILE_INO: u64 = 77;
        const OPEN_FH: u64 = 0x1234_5678;

        let dev = FuseDevEndpoint::open_new().expect("open /dev/fuse");
        let ch = dev.channel();
        let fs = FuseFs::mount(ch, FuseMountOptions::default()).expect("mount fuse");

        let fsync_count = StdArc::new(AtomicUsize::new(0));
        let fsync_fh = StdArc::new(core::sync::atomic::AtomicU64::new(0));
        let fsync_err = StdArc::new(AtomicI32::new(0));
        let stop = StdArc::new(AtomicBool::new(false));

        let d_fsync = fsync_count.clone();
        let d_fh = fsync_fh.clone();
        let d_err = fsync_err.clone();
        let d_stop = stop.clone();

        let daemon = std::thread::spawn(move || {
            let mut req_buf = alloc::vec![0u8; 4096];
            loop {
                match dev.read(&mut req_buf, true) {
                    Ok(n) if n >= FUSE_IN_HEADER_LEN => {
                        let opcode = u32::from_le_bytes(req_buf[4..8].try_into().unwrap());
                        let unique = u64::from_le_bytes(req_buf[8..16].try_into().unwrap());
                        let nodeid = u64::from_le_bytes(req_buf[16..24].try_into().unwrap());
                        match opcode {
                            FUSE_INIT => {
                                let mut init_out = [0u8; 64];
                                init_out[0..4].copy_from_slice(&FUSE_KERNEL_VERSION.to_le_bytes());
                                init_out[4..8]
                                    .copy_from_slice(&FUSE_KERNEL_MINOR_VERSION.to_le_bytes());
                                init_out[8..12].copy_from_slice(&(65536u32).to_le_bytes());
                                init_out[20..24].copy_from_slice(&(32768u32).to_le_bytes());
                                let reply = make_test_reply(unique, 0, &init_out);
                                let _ = dev.write(&reply);
                            }
                            FUSE_GETATTR => {
                                let attr = if nodeid == FUSE_ROOT_ID {
                                    make_fuse_attr(FUSE_ROOT_ID, 0, 0o040755)
                                } else {
                                    make_fuse_attr(nodeid, 16, 0o100644)
                                };
                                let mut out = [0u8; FUSE_ATTR_OUT_LEN];
                                out[16..FUSE_ATTR_OUT_LEN].copy_from_slice(&attr);
                                let reply = make_test_reply(unique, 0, &out);
                                let _ = dev.write(&reply);
                            }
                            FUSE_LOOKUP => {
                                let attr = make_fuse_attr(FILE_INO, 0, 0o100644);
                                let mut out = [0u8; FUSE_ENTRY_OUT_LEN];
                                out[0..8].copy_from_slice(&FILE_INO.to_le_bytes());
                                out[40..40 + FUSE_ATTR_LEN].copy_from_slice(&attr);
                                let reply = make_test_reply(unique, 0, &out);
                                let _ = dev.write(&reply);
                            }
                            FUSE_OPEN => {
                                let mut out = [0u8; 16];
                                out[0..8].copy_from_slice(&OPEN_FH.to_le_bytes());
                                let reply = make_test_reply(unique, 0, &out);
                                let _ = dev.write(&reply);
                            }
                            FUSE_WRITE => {
                                let body_off = FUSE_IN_HEADER_LEN;
                                let write_size = u32::from_le_bytes(
                                    req_buf[body_off + 16..body_off + 20].try_into().unwrap(),
                                );
                                let mut out = [0u8; 8];
                                out[0..4].copy_from_slice(&write_size.to_le_bytes());
                                let reply = make_test_reply(unique, 0, &out);
                                let _ = dev.write(&reply);
                            }
                            FUSE_FSYNC => {
                                let body_off = FUSE_IN_HEADER_LEN;
                                let fh = u64::from_le_bytes(
                                    req_buf[body_off..body_off + 8].try_into().unwrap(),
                                );
                                d_fh.store(fh, Ordering::SeqCst);
                                // lint-fetch-add: allow (test fsync counter)
                                d_fsync.fetch_add(1, Ordering::SeqCst);
                                let err = d_err.load(Ordering::Acquire);
                                let reply = make_test_reply(unique, err, &[]);
                                let _ = dev.write(&reply);
                            }
                            _ => {
                                let reply = make_test_reply(unique, 0, &[]);
                                let _ = dev.write(&reply);
                            }
                        }
                    }
                    Err(kernel_core::SyscallError::EAGAIN) => {
                        if d_stop.load(Ordering::Acquire) {
                            break;
                        }
                        std::thread::yield_now();
                    }
                    _ => break,
                }
            }
        });

        let root = fs.root_inode();
        let file = fs.lookup(&root, "sync.bin").expect("lookup sync.bin");
        let prepared = PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(fs.clone());
        let fd = file
            .clone()
            .open(
                OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_SYNC),
                prepared,
            )
            .expect("open O_SYNC fuse file");
        let fh_handle = fd.as_any().downcast_ref::<FileHandle>().unwrap();

        // 1) Ordinary `FileHandle::write` on `O_SYNC` FUSE file sends one per-open FUSE_FSYNC.
        assert_eq!(fh_handle.write(b"hello"), Ok(5));
        assert_eq!(fsync_count.load(Ordering::SeqCst), 1);
        assert_eq!(fsync_fh.load(Ordering::SeqCst), OPEN_FH);

        // 2) Multi-chunk `write_file_chunk` defers barrier until one trailing `sync_write_barrier`.
        assert_eq!(fd.write_file_chunk(b"chunk1"), Some(Ok(6)));
        assert_eq!(fd.write_file_chunk(b"chunk2"), Some(Ok(6)));
        assert_eq!(
            fsync_count.load(Ordering::SeqCst),
            1,
            "write_file_chunk must not emit per-chunk FUSE_FSYNC"
        );
        assert_eq!(fd.sync_write_barrier(0), Ok(()));
        assert_eq!(fsync_count.load(Ordering::SeqCst), 2);
        assert_eq!(fsync_fh.load(Ordering::SeqCst), OPEN_FH);

        // 3) Failing per-open FUSE_FSYNC surfaces EIO on both `write` and `sync_write_barrier`.
        fsync_err.store(-5, Ordering::Release); // -EIO
        assert_eq!(fh_handle.write(b"fail"), Err(FsError::Io));
        assert_eq!(fsync_count.load(Ordering::SeqCst), 3);
        assert_eq!(
            fd.sync_write_barrier(0),
            Err(kernel_core::syscall::SyscallError::EIO)
        );
        assert_eq!(fsync_count.load(Ordering::SeqCst), 4);

        // 4) [A-M3] Daemon `ENOSYS` (-38) on FUSE_FSYNC MUST fail closed with EIO
        //    on synchronous-write barriers (`O_SYNC` write & `sync_write_barrier`),
        //    while ordinary `fsync()` continues to accept `ENOSYS`.
        fsync_err.store(-38, Ordering::Release); // -ENOSYS
        assert_eq!(fh_handle.write(b"enosys"), Err(FsError::Io));
        assert_eq!(
            fd.sync_write_barrier(0),
            Err(kernel_core::syscall::SyscallError::EIO)
        );
        assert_eq!(fh_handle.fsync(), Ok(()));

        // 5) [C48] FUSE-backed handle constructed WITHOUT per-open `FuseOpenFileState`
        //    (`PreparedFileHandle::finalize`): strict synchronous writes MUST still
        //    issue `FUSE_FSYNC` with `fh == 0` and fail closed with `EIO` on `ENOSYS`,
        //    while ordinary `fsync()` preserves `ENOSYS` compatibility.
        let prepared_no_open = PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(fs.clone());
        let fd_no_open = prepared_no_open.finalize(
            file.clone(),
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_SYNC),
            true,
        );
        let fh_no_open = fd_no_open.as_any().downcast_ref::<FileHandle>().unwrap();
        fsync_err.store(0, Ordering::Release);
        fsync_fh.store(u64::MAX, Ordering::Release);
        let c_before = fsync_count.load(Ordering::SeqCst);
        assert_eq!(fh_no_open.write(b"noopen"), Ok(6));
        assert_eq!(fsync_count.load(Ordering::SeqCst), c_before + 1);
        assert_eq!(
            fsync_fh.load(Ordering::SeqCst),
            0,
            "strict fallback without FuseOpenFileState must send FUSE_FSYNC with fh = 0"
        );
        fsync_err.store(-38, Ordering::Release); // -ENOSYS
        assert_eq!(fh_no_open.write(b"failno"), Err(FsError::Io));
        assert_eq!(
            fd_no_open.sync_write_barrier(0),
            Err(kernel_core::syscall::SyscallError::EIO)
        );
        assert_eq!(fh_no_open.fsync(), Ok(()));

        drop((fd_no_open, fd, file, root, fs));
        stop.store(true, Ordering::Release);
        let _ = daemon.join();
    }
}

#[cfg(test)]
#[path = "regression_tests/fuse_lookup_open.rs"]
mod fuse_regression_tests;
