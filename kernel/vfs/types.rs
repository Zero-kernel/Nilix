//! VFS type definitions
//!
//! Core types for the Virtual File System layer including:
//! - File types and modes
//! - Stat structure for file metadata
//! - VFS error types
//! - Open flags

use alloc::string::String;
use alloc::sync::Arc;
use kernel_core::{SyscallError, VfsStat};
use mm::{arc_charge_bytes, try_reserve_heap, HeapCharge, HeapClass};

/// Admit the entire Arc allocation and keep its charge in the object.
pub(crate) fn alloc_arc_vfs<T>(build: impl FnOnce(HeapCharge) -> T) -> Result<Arc<T>, FsError> {
    let bytes = arc_charge_bytes::<T>().map_err(|_| FsError::NoMem)?;
    let res = try_reserve_heap(HeapClass::Vfs, bytes).map_err(|_| FsError::NoMem)?;
    let charge = res.commit().map_err(|_| FsError::NoMem)?;
    Arc::try_new(build(charge)).map_err(|_| FsError::NoMem)
}

/// File type enumeration
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FileType {
    /// Regular file
    Regular = 0,
    /// Directory
    Directory = 1,
    /// Character device (e.g., /dev/null, /dev/console)
    CharDevice = 2,
    /// Block device (e.g., /dev/sda)
    BlockDevice = 3,
    /// Symbolic link
    Symlink = 4,
    /// Named pipe (FIFO)
    Fifo = 5,
    /// Unix domain socket
    Socket = 6,
}

impl FileType {
    /// Convert to mode bits (upper 4 bits of st_mode)
    pub fn to_mode_bits(self) -> u32 {
        match self {
            FileType::Regular => 0o100000,
            FileType::Directory => 0o040000,
            FileType::CharDevice => 0o020000,
            FileType::BlockDevice => 0o060000,
            FileType::Symlink => 0o120000,
            FileType::Fifo => 0o010000,
            FileType::Socket => 0o140000,
        }
    }
}

/// File mode (type + permissions)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileMode {
    /// File type
    pub file_type: FileType,
    /// Permission bits (lower 12 bits: rwxrwxrwx + setuid/setgid/sticky)
    pub perm: u16,
}

impl FileMode {
    /// Create a new file mode
    pub const fn new(file_type: FileType, perm: u16) -> Self {
        Self {
            file_type,
            perm: perm & 0o7777,
        }
    }

    /// Create mode for regular file with given permissions
    pub const fn regular(perm: u16) -> Self {
        Self::new(FileType::Regular, perm)
    }

    /// Create mode for directory with given permissions
    pub const fn directory(perm: u16) -> Self {
        Self::new(FileType::Directory, perm)
    }

    /// Create mode for character device with given permissions
    pub const fn char_device(perm: u16) -> Self {
        Self::new(FileType::CharDevice, perm)
    }

    /// Create mode for block device with given permissions
    pub const fn block_device(perm: u16) -> Self {
        Self::new(FileType::BlockDevice, perm)
    }

    /// Create mode for symbolic link with given permissions
    pub const fn symlink(perm: u16) -> Self {
        Self::new(FileType::Symlink, perm)
    }

    /// Create mode for FIFO (named pipe) with given permissions
    pub const fn fifo(perm: u16) -> Self {
        Self::new(FileType::Fifo, perm)
    }

    /// Create mode for Unix domain socket (`S_IFSOCK`) with given permissions
    pub const fn socket(perm: u16) -> Self {
        Self::new(FileType::Socket, perm)
    }

    /// Convert to raw st_mode value
    pub fn to_raw(&self) -> u32 {
        self.file_type.to_mode_bits() | (self.perm as u32)
    }

    /// Check if this is a directory
    pub fn is_dir(&self) -> bool {
        self.file_type == FileType::Directory
    }

    /// Check if this is a regular file
    pub fn is_file(&self) -> bool {
        self.file_type == FileType::Regular
    }

    /// Check if this is a character device
    pub fn is_char_device(&self) -> bool {
        self.file_type == FileType::CharDevice
    }

    /// Check if this is a symbolic link
    pub fn is_symlink(&self) -> bool {
        self.file_type == FileType::Symlink
    }

    /// Check if this is a FIFO (named pipe)
    pub fn is_fifo(&self) -> bool {
        self.file_type == FileType::Fifo
    }

    /// Check if this is a Unix domain socket (`S_IFSOCK`)
    pub fn is_socket(&self) -> bool {
        self.file_type == FileType::Socket
    }
}

/// Inode attribute update payload for `chmod`/`chown`/`utimensat`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SetAttr {
    /// New permission + special bits (`0o7777` mask).
    pub mode: Option<u16>,
    /// New host-mapped owner UID.
    pub uid: Option<u32>,
    /// New host-mapped owner GID.
    pub gid: Option<u32>,
    /// New access timestamp.
    pub atime: Option<TimeSpec>,
    /// New modification timestamp.
    pub mtime: Option<TimeSpec>,
    /// Clear setuid/setgid bits on ownership change (POSIX non-directory chown).
    pub clear_setid: bool,
}

/// Filesystem statistics for `statfs(2)` / `fstatfs(2)` (Linux x86_64 ABI).
#[derive(Debug, Clone, Copy, Default)]
pub struct FsStat {
    pub f_type: i64,
    pub f_bsize: i64,
    pub f_blocks: u64,
    pub f_bfree: u64,
    pub f_bavail: u64,
    pub f_files: u64,
    pub f_ffree: u64,
    pub f_fsid: [i32; 2],
    pub f_namelen: i64,
    pub f_frsize: i64,
    pub f_flags: i64,
}

/// Timestamp for file metadata
#[derive(Debug, Clone, Copy, Default)]
pub struct TimeSpec {
    /// Seconds since epoch
    pub sec: i64,
    /// Nanoseconds (0-999999999)
    pub nsec: i64,
}

impl TimeSpec {
    /// Create a new timestamp
    pub const fn new(sec: i64, nsec: i64) -> Self {
        Self { sec, nsec }
    }

    /// Create timestamp from milliseconds
    pub fn from_ms(ms: u64) -> Self {
        Self {
            sec: (ms / 1000) as i64,
            nsec: ((ms % 1000) * 1_000_000) as i64,
        }
    }

    /// Get current wall-clock POSIX epoch time (`CLOCK_REALTIME`) for filesystem timestamps.
    #[inline]
    pub fn now() -> Self {
        Self::realtime_now()
    }

    /// Get wall-clock POSIX epoch time (`CLOCK_REALTIME`) for filesystem timestamps.
    #[inline]
    pub fn realtime_now() -> Self {
        let ns = kernel_core::time::realtime_ns();
        Self {
            sec: (ns / 1_000_000_000) as i64,
            nsec: (ns % 1_000_000_000) as i64,
        }
    }
}

/// File status structure (similar to POSIX struct stat)
#[derive(Debug, Clone)]
pub struct Stat {
    /// Device ID containing file
    pub dev: u64,
    /// Inode number
    pub ino: u64,
    /// File mode (type + permissions)
    pub mode: FileMode,
    /// Number of hard links
    pub nlink: u32,
    /// Owner user ID
    pub uid: u32,
    /// Owner group ID
    pub gid: u32,
    /// Device ID (for special files)
    pub rdev: u32,
    /// File size in bytes
    pub size: u64,
    /// Block size for filesystem I/O
    pub blksize: u32,
    /// Number of 512-byte blocks allocated
    pub blocks: u64,
    /// Last access time
    pub atime: TimeSpec,
    /// Last modification time
    pub mtime: TimeSpec,
    /// Last status change time
    pub ctime: TimeSpec,
}

impl Default for Stat {
    fn default() -> Self {
        let now = TimeSpec::now();
        Self {
            dev: 0,
            ino: 0,
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: now,
            mtime: now,
            ctime: now,
        }
    }
}

/// VFS error types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsError {
    /// The operation requires authority the caller does not possess (EPERM).
    NotPermitted,
    /// Entry not found
    NotFound,
    /// Not a directory
    NotDir,
    /// Is a directory (when file expected)
    IsDir,
    /// Entry already exists
    Exists,
    /// Operation not supported
    NotSupported,
    /// I/O error
    Io,
    /// Invalid argument
    Invalid,
    /// Out of memory
    NoMem,
    /// Broken pipe
    Pipe,
    /// Bad file descriptor
    BadFd,
    /// Permission denied
    PermDenied,
    /// Read-only filesystem
    ReadOnly,
    /// No space left on device
    NoSpace,
    /// Name too long
    NameTooLong,
    /// Not empty (for directory removal)
    NotEmpty,
    /// Device or resource busy (EBUSY)
    Busy,
    /// Cross-device link
    CrossDev,
    /// Too many symbolic links or symlink traversal disallowed
    SymlinkLoop,
    /// Illegal seek (e.g., on pipe)
    Seek,
    /// A requested cached-only lookup cannot be completed without I/O/work.
    Again,
    /// No such device or address (ENXIO, e.g., /dev/tty without a controlling terminal).
    NoDevice,
    /// No such device (ENODEV, e.g., /dev/ptmx without a sibling devpts mount).
    NoSuchDevice,
    /// Interrupted system call (EINTR, e.g., blocking FIFO open/read/write).
    Interrupted,
    /// Operation not supported on this object/flag combination (EOPNOTSUPP).
    OpNotSupp,
    /// Numerical result out of range (ERANGE).
    Range,
    /// Value too large for defined data type (EOVERFLOW, e.g. unmapped UID/GID on inode create).
    Overflow,
    /// File too large (EFBIG, e.g. `RLIMIT_FSIZE` exceeded).
    FileTooBig,
}

impl FsError {
    /// Convert to syscall error number (negative errno)
    pub fn to_errno(self) -> i64 {
        match self {
            FsError::NotFound => -2,      // ENOENT
            FsError::NotDir => -20,       // ENOTDIR
            FsError::IsDir => -21,        // EISDIR
            FsError::Exists => -17,       // EEXIST
            FsError::NotSupported => -38, // ENOSYS
            FsError::Io => -5,            // EIO
            FsError::Invalid => -22,      // EINVAL
            FsError::NoMem => -12,        // ENOMEM
            FsError::Pipe => -32,         // EPIPE
            FsError::BadFd => -9,         // EBADF
            FsError::PermDenied => -13,   // EACCES
            FsError::NotPermitted => -1,  // EPERM
            FsError::ReadOnly => -30,     // EROFS
            FsError::NoSpace => -28,      // ENOSPC
            FsError::NameTooLong => -36,  // ENAMETOOLONG
            FsError::NotEmpty => -39,     // ENOTEMPTY
            FsError::Busy => -16,         // EBUSY
            FsError::CrossDev => -18,     // EXDEV
            FsError::SymlinkLoop => -40,  // ELOOP
            FsError::Seek => -29,         // ESPIPE
            FsError::Again => -11,        // EAGAIN
            FsError::NoDevice => -6,      // ENXIO
            FsError::NoSuchDevice => -19, // ENODEV
            FsError::Interrupted => -4,   // EINTR
            FsError::OpNotSupp => -95,    // EOPNOTSUPP
            FsError::Range => -34,        // ERANGE
            FsError::Overflow => -75,     // EOVERFLOW
            FsError::FileTooBig => -27,   // EFBIG
        }
    }
}

// ============================================================================
// Type conversions for fstat support
// ============================================================================

/// Convert VFS Stat to kernel_core VfsStat for syscall interface.
///
/// The target is the Linux x86-64 `struct stat` wire
/// layout (nlink/rdev widen to u64; size/blksize/blocks are signed). Every
/// in-tree filesystem's maximum file size/block count is orders of magnitude
/// below `i64::MAX` (ext2 ≤ 2 TiB, ramfs/initramfs bounded by RAM), but the
/// bound is ENFORCED fail-closed here rather than assumed: an oversized value
/// (future fs, malformed metadata) maps to `EOVERFLOW` exactly as Linux stat
/// does — never a silently negative ABI value, never a panic.
impl TryFrom<Stat> for VfsStat {
    type Error = SyscallError;

    fn try_from(stat: Stat) -> Result<Self, SyscallError> {
        if stat.size > i64::MAX as u64 || stat.blocks > i64::MAX as u64 {
            return Err(SyscallError::EOVERFLOW);
        }
        Ok(VfsStat {
            dev: stat.dev,
            ino: stat.ino,
            nlink: u64::from(stat.nlink),
            mode: stat.mode.to_raw(),
            uid: stat.uid,
            gid: stat.gid,
            pad0: 0,
            rdev: u64::from(stat.rdev),
            size: stat.size as i64,
            blksize: i64::from(stat.blksize),
            blocks: stat.blocks as i64,
            atime_sec: stat.atime.sec,
            atime_nsec: stat.atime.nsec,
            mtime_sec: stat.mtime.sec,
            mtime_nsec: stat.mtime.nsec,
            ctime_sec: stat.ctime.sec,
            ctime_nsec: stat.ctime.nsec,
            unused0: 0,
            unused1: 0,
            unused2: 0,
        })
    }
}

/// Convert FsError to SyscallError for unified error handling.
impl From<FsError> for SyscallError {
    fn from(err: FsError) -> Self {
        match err {
            FsError::NotFound => SyscallError::ENOENT,
            FsError::PermDenied => SyscallError::EACCES,
            FsError::NotPermitted => SyscallError::EPERM,
            FsError::Exists => SyscallError::EEXIST,
            FsError::NotDir => SyscallError::ENOTDIR,
            FsError::IsDir => SyscallError::EISDIR,
            // Errno fidelity — NotEmpty=>ENOTEMPTY (Linux rmdir/rename of a
            // non-empty dir), ReadOnly=>EROFS, NameTooLong=>ENAMETOOLONG. Cross-checked
            // against FsError::to_errno (the correct reference: -39/-30/-36). The cgroupfs
            // EBUSY case is preserved by mapping its producer to FsError::Busy instead.
            FsError::NotEmpty => SyscallError::ENOTEMPTY,
            FsError::Busy => SyscallError::EBUSY,
            FsError::ReadOnly => SyscallError::EROFS,
            FsError::NoSpace => SyscallError::ENOSPC,
            FsError::NoMem => SyscallError::ENOMEM,
            FsError::Io => SyscallError::EIO,
            FsError::NameTooLong => SyscallError::ENAMETOOLONG,
            FsError::Invalid | FsError::Seek => SyscallError::EINVAL,
            FsError::Again => SyscallError::EAGAIN,
            FsError::NoDevice => SyscallError::ENXIO,
            FsError::NoSuchDevice => SyscallError::ENODEV,
            FsError::Interrupted => SyscallError::EINTR,
            FsError::OpNotSupp => SyscallError::EOPNOTSUPP,
            FsError::Range => SyscallError::ERANGE,
            FsError::Overflow => SyscallError::EOVERFLOW,
            FsError::FileTooBig => SyscallError::EFBIG,
            FsError::CrossDev => SyscallError::EXDEV,
            FsError::SymlinkLoop => SyscallError::ELOOP,
            FsError::NotSupported => SyscallError::ENOSYS,
            FsError::BadFd => SyscallError::EBADF,
            FsError::Pipe => SyscallError::EPIPE,
        }
    }
}

/// File open flags
#[derive(Debug, Clone, Copy, Default)]
pub struct OpenFlags(pub u32);

impl OpenFlags {
    /// Open for reading only
    pub const O_RDONLY: u32 = 0;
    /// Open for writing only
    pub const O_WRONLY: u32 = 1;
    /// Open for reading and writing
    pub const O_RDWR: u32 = 2;
    /// Access mode mask
    pub const O_ACCMODE: u32 = 3;
    /// Create file if it doesn't exist
    pub const O_CREAT: u32 = 0o100;
    /// Fail if file exists (with O_CREAT)
    pub const O_EXCL: u32 = 0o200;
    /// Do not assign controlling terminal on open (Linux x86-64 ABI)
    pub const O_NOCTTY: u32 = 0o400;
    /// Truncate file to zero length
    pub const O_TRUNC: u32 = 0o1000;
    /// Append mode
    pub const O_APPEND: u32 = 0o2000;
    /// Non-blocking mode
    pub const O_NONBLOCK: u32 = 0o4000;
    /// Synchronized data I/O (Linux x86-64 ABI)
    pub const O_DSYNC: u32 = 0o10000;
    /// Direct I/O bypassing page cache (Linux x86-64 ABI)
    pub const O_DIRECT: u32 = 0o40000;
    /// Open directory
    pub const O_DIRECTORY: u32 = 0o200000;
    /// Do not follow the final symlink in path
    pub const O_NOFOLLOW: u32 = 0o400000;
    /// Synchronized file I/O (Linux x86-64 ABI: O_DSYNC | __O_SYNC)
    pub const O_SYNC: u32 = 0o4010000;
    /// Path-only open (no read/write operations allowed)
    pub const O_PATH: u32 = 0o10000000;
    /// Internal kernel flag bit for `O_TMPFILE` (Linux x86-64 `__O_TMPFILE`)
    pub const __O_TMPFILE: u32 = 0o20000000;
    /// Unnamed temporary regular file in target directory (`__O_TMPFILE | O_DIRECTORY`)
    pub const O_TMPFILE: u32 = Self::__O_TMPFILE | Self::O_DIRECTORY;
    /// Mask checked when `__O_TMPFILE` is present (rejects missing `O_DIRECTORY` or `O_CREAT`)
    pub const O_TMPFILE_MASK: u32 = Self::__O_TMPFILE | Self::O_DIRECTORY | Self::O_CREAT;
    /// Internal kernel-only bit (Linux `FMODE_NONOTIFY` equivalent): suppresses
    /// inotify/fanotify emission on fanotify-delivered event file descriptors so
    /// a fanotify listener never enters a self-notification feedback loop.
    pub const FMODE_NONOTIFY: u32 = 0x8000_0000;

    /// Only lookup constraints survive O_PATH. Internal kernel-only flags
    /// (`FMODE_NONOTIFY`) are always stripped on open entry; fanotify event
    /// delivery sets `FMODE_NONOTIFY` directly via `open_fanotify_event_fd`.
    pub(crate) fn normalized_for_open(self) -> Result<Self, FsError> {
        if self.is_path() {
            let mask = Self::O_PATH | Self::O_DIRECTORY | Self::O_NOFOLLOW;
            return Ok(Self(self.0 & mask));
        }
        if self.is_create() && self.is_directory() {
            return Err(FsError::Invalid);
        }
        self.validate_access_mode()?;
        self.validate_tmpfile()?;
        Ok(Self(self.0 & !Self::FMODE_NONOTIFY))
    }

    /// Create new flags
    pub const fn new(flags: u32) -> Self {
        Self(flags)
    }

    /// Check whether this handle suppresses fs-notify events (`FMODE_NONOTIFY`).
    #[inline]
    pub const fn is_nonotify(&self) -> bool {
        (self.0 & Self::FMODE_NONOTIFY) != 0
    }

    /// Create from raw bits
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Check if readable
    pub fn is_readable(&self) -> bool {
        // O_PATH fds are path-only references — no read/write
        // operations allowed (only fstat, close, dup per POSIX).
        if self.is_path() {
            return false;
        }
        let mode = self.0 & Self::O_ACCMODE;
        mode == Self::O_RDONLY || mode == Self::O_RDWR
    }

    /// Check if writable
    pub fn is_writable(&self) -> bool {
        // O_PATH fds are path-only references — no write allowed.
        if self.is_path() {
            return false;
        }
        let mode = self.0 & Self::O_ACCMODE;
        mode == Self::O_WRONLY || mode == Self::O_RDWR
    }

    /// Check if create flag set
    pub fn is_create(&self) -> bool {
        (self.0 & Self::O_CREAT) != 0
    }

    /// Check if truncate flag set
    pub fn is_truncate(&self) -> bool {
        (self.0 & Self::O_TRUNC) != 0
    }

    /// Check if append flag set
    pub fn is_append(&self) -> bool {
        (self.0 & Self::O_APPEND) != 0
    }

    /// Check if non-blocking flag set
    pub fn is_nonblock(&self) -> bool {
        (self.0 & Self::O_NONBLOCK) != 0
    }

    /// Check if synchronous write durability (O_SYNC or O_DSYNC) is requested
    pub fn is_sync(&self) -> bool {
        (self.0 & (Self::O_DSYNC | Self::O_SYNC)) != 0
    }

    /// Check if direct I/O bypassing the page cache (O_DIRECT) is requested
    #[inline]
    pub fn is_direct(&self) -> bool {
        (self.0 & Self::O_DIRECT) != 0
    }

    /// Check if exclusive creation is requested (O_EXCL)
    pub fn is_exclusive(&self) -> bool {
        (self.0 & Self::O_EXCL) != 0
    }

    /// Check if O_NOCTTY is set
    pub fn is_noctty(&self) -> bool {
        (self.0 & Self::O_NOCTTY) != 0
    }

    /// Check if final symlink should not be followed (O_NOFOLLOW)
    pub fn is_nofollow(&self) -> bool {
        (self.0 & Self::O_NOFOLLOW) != 0
    }

    /// Check if this is a path-only open (O_PATH)
    pub fn is_path(&self) -> bool {
        (self.0 & Self::O_PATH) != 0
    }

    /// Raw access-mode bits (`O_ACCMODE`).
    #[inline]
    pub const fn accmode(self) -> u32 {
        self.0 & Self::O_ACCMODE
    }

    /// Reject reserved access mode 3 for non-`O_PATH` opens.
    ///
    /// Linux: without `O_PATH`, access mode must be `O_RDONLY`/`O_WRONLY`/`O_RDWR`.
    /// Mode 3 made both `is_readable` and `is_writable` false, so open DAC was
    /// skipped and getdents could enumerate without read permission.
    pub fn validate_access_mode(self) -> Result<(), FsError> {
        if self.is_path() {
            return Ok(());
        }
        match self.accmode() {
            Self::O_RDONLY | Self::O_WRONLY | Self::O_RDWR => Ok(()),
            _ => Err(FsError::Invalid),
        }
    }

    /// Whether this description may perform directory enumeration (`getdents`).
    ///
    /// Requires a readable (non-`O_PATH`) description — generalizes the
    /// earlier O_PATH-only getdents reject.
    #[inline]
    pub fn allows_readdir(self) -> bool {
        !self.is_path() && self.is_readable()
    }

    /// Check if directory is required (O_DIRECTORY)
    pub fn is_directory(&self) -> bool {
        (self.0 & Self::O_DIRECTORY) != 0
    }

    /// Check if the raw `__O_TMPFILE` bit is set.
    #[inline]
    pub const fn has_tmpfile_bit(self) -> bool {
        (self.0 & Self::__O_TMPFILE) != 0
    }

    /// Check if this is a valid non-`O_PATH` `O_TMPFILE` open.
    #[inline]
    pub const fn is_tmpfile(self) -> bool {
        (self.0 & Self::O_PATH) == 0 && (self.0 & Self::O_TMPFILE) == Self::O_TMPFILE
    }

    /// Validate `O_TMPFILE` flag combinations per Linux `fs/open.c::build_open_flags`.
    ///
    /// When `!O_PATH` and `__O_TMPFILE` is set:
    /// - `O_DIRECTORY` must be set and `O_CREAT` must NOT be set (`O_TMPFILE_MASK`),
    /// - access mode must be `O_WRONLY` or `O_RDWR` (rejects `O_RDONLY` and mode `3`).
    pub fn validate_tmpfile(self) -> Result<(), FsError> {
        if self.is_path() || !self.has_tmpfile_bit() {
            return Ok(());
        }
        if (self.0 & Self::O_TMPFILE_MASK) != Self::O_TMPFILE || !self.is_writable() {
            return Err(FsError::Invalid);
        }
        Ok(())
    }
}

// ============================================================================
// Path Resolution Flags (openat2-compatible)
// ============================================================================

/// Path resolution flags for openat2-style operations
///
/// These flags control how symbolic links and mount boundaries
/// are handled during path resolution. Compatible with Linux openat2(2).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResolveFlags(pub u64);

impl ResolveFlags {
    /// Disallow crossing mount points during resolution
    pub const RESOLVE_NO_XDEV: u64 = 0x01;
    /// Reject /proc-style "magic" symlinks (e.g., /proc/self/fd/N)
    pub const RESOLVE_NO_MAGICLINKS: u64 = 0x02;
    /// Reject all symbolic links (fail with ELOOP if any symlink encountered)
    pub const RESOLVE_NO_SYMLINKS: u64 = 0x04;
    /// Reject paths that escape the starting directory (go above via ..)
    pub const RESOLVE_BENEATH: u64 = 0x08;
    /// Treat the starting directory as the filesystem root
    pub const RESOLVE_IN_ROOT: u64 = 0x10;
    /// Resolve strictly from in-memory caches (fail with EAGAIN on cache miss or fallback)
    pub const RESOLVE_CACHED: u64 = 0x20;

    /// Empty flag set (default behavior)
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Create from raw bits
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    /// Get raw bits
    pub const fn bits(&self) -> u64 {
        self.0
    }

    /// Check if no symlinks allowed
    pub const fn no_symlinks(&self) -> bool {
        (self.0 & Self::RESOLVE_NO_SYMLINKS) != 0
    }

    /// Check if no mount crossing allowed
    pub const fn no_xdev(&self) -> bool {
        (self.0 & Self::RESOLVE_NO_XDEV) != 0
    }

    /// Check if magic links blocked
    pub const fn no_magiclinks(&self) -> bool {
        (self.0 & Self::RESOLVE_NO_MAGICLINKS) != 0
    }

    /// Check if path must stay beneath starting point
    pub const fn beneath(&self) -> bool {
        (self.0 & Self::RESOLVE_BENEATH) != 0
    }

    /// Check if starting directory is treated as root
    pub const fn in_root(&self) -> bool {
        (self.0 & Self::RESOLVE_IN_ROOT) != 0
    }

    /// Check if any resolve flags are set
    pub const fn is_empty(&self) -> bool {
        self.0 == 0
    }
}

/// Seek origin for lseek
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum SeekWhence {
    /// Seek from beginning of file
    Set = 0,
    /// Seek from current position
    Cur = 1,
    /// Seek from end of file
    End = 2,
    /// Seek to next data byte >= offset (Linux 3.1+ SEEK_DATA)
    Data = 3,
    /// Seek to next hole >= offset (Linux 3.1+ SEEK_HOLE)
    Hole = 4,
}

impl SeekWhence {
    /// Convert from raw value
    pub fn from_raw(val: i32) -> Option<Self> {
        match val {
            0 => Some(SeekWhence::Set),
            1 => Some(SeekWhence::Cur),
            2 => Some(SeekWhence::End),
            3 => Some(SeekWhence::Data),
            4 => Some(SeekWhence::Hole),
            _ => None,
        }
    }
}

/// Directory entry for readdir
#[derive(Debug, Clone)]
pub struct DirEntry {
    /// Entry name
    pub name: String,
    /// Inode number
    pub ino: u64,
    /// File type
    pub file_type: FileType,
}

/// Fallibly build a `DirEntry` name from a `&str`.
///
/// `DirEntry::name` is a heap `String`, so every `Inode::readdir` implementation
/// allocates once per entry. Those allocations used `to_string` / `String::from` /
/// `String::clone`, all of which abort the kernel on failure — reachable by any
/// unprivileged directory enumeration under heap pressure. Directory enumeration
/// must return ENOMEM instead.
///
/// A single shared constructor matters beyond deduplication: the per-filesystem
/// copies were individually "obviously bounded" (a static entry name, a decimal
/// pid) and each was therefore annotated as exempt from the fallibility lint. The
/// bound is real but irrelevant — a small allocation still aborts when the heap is
/// exhausted, and boundedness is not fallibility.
pub fn try_dirent_name(name: &str) -> Result<String, FsError> {
    let mut out = String::new();
    out.try_reserve_exact(name.len())
        .map_err(|_| FsError::NoMem)?;
    out.push_str(name);
    Ok(out)
}

/// Fallibly render an unsigned integer as a `DirEntry` name.
///
/// Replaces `format!("{}", n)` in the procfs/cgroupfs readdir bodies. `format!`
/// allocates infallibly and cannot be made fallible in place, so the digits are
/// rendered into a stack buffer first and only the exact final length is
/// reserved on the heap. `u64::MAX` is 20 digits, so 20 bytes always suffices and
/// the formatting step itself cannot fail.
pub fn try_dirent_name_from_u64(value: u64) -> Result<String, FsError> {
    let mut digits = [0u8; 20];
    let mut len = 0usize;
    let mut remaining = value;
    loop {
        // Fill from the end so the digits come out most-significant first.
        len += 1;
        digits[digits.len() - len] = b'0' + (remaining % 10) as u8;
        remaining /= 10;
        if remaining == 0 {
            break;
        }
    }
    let start = digits.len() - len;
    // The buffer holds only ASCII digits by construction.
    let rendered = core::str::from_utf8(&digits[start..]).map_err(|_| FsError::Invalid)?;
    try_dirent_name(rendered)
}
