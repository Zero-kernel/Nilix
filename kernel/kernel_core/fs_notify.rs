//! Linux-compatible `inotify(7)` and `fanotify(7)` core engines.
//!
//! Integrates with Nilix's unified [`WaitKey`] notification hub so `poll(2)`,
//! `select(2)`, `epoll_wait(2)`, and blocking `read(2)` all wake with
//! event-driven latency and zero overhead when no watches/marks are active.

use alloc::sync::Arc;
use core::any::Any;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use mm::{
    arc_charge_bytes, try_reserve_heap, AdmittedDeque, AdmittedMap, AdmittedString, AdmittedVec,
    HeapCharge, HeapClass,
};
use spin::{Mutex, RwLock};

use crate::poll::PollStatus;
use crate::process::{current_pid, get_process, FileDescriptor};
use crate::syscall::{get_vfs_xattr_notify_callbacks, FdPublicationReservation, SyscallError};
use crate::wait_key::{self, WaitKey};

// ============================================================================
// Linux x86-64 inotify(7) ABI Constants
// ============================================================================

pub const IN_NONBLOCK: u32 = 0o4000;
pub const IN_CLOEXEC: u32 = 0o200_0000;
pub const IN_VALID_INIT_FLAGS: u32 = IN_NONBLOCK | IN_CLOEXEC;

pub const IN_ACCESS: u32 = 0x0000_0001;
pub const IN_MODIFY: u32 = 0x0000_0002;
pub const IN_ATTRIB: u32 = 0x0000_0004;
pub const IN_CLOSE_WRITE: u32 = 0x0000_0008;
pub const IN_CLOSE_NOWRITE: u32 = 0x0000_0010;
pub const IN_OPEN: u32 = 0x0000_0020;
pub const IN_MOVED_FROM: u32 = 0x0000_0040;
pub const IN_MOVED_TO: u32 = 0x0000_0080;
pub const IN_CREATE: u32 = 0x0000_0100;
pub const IN_DELETE: u32 = 0x0000_0200;
pub const IN_DELETE_SELF: u32 = 0x0000_0400;
pub const IN_MOVE_SELF: u32 = 0x0000_0800;

pub const IN_ALL_EVENTS: u32 = IN_ACCESS
    | IN_MODIFY
    | IN_ATTRIB
    | IN_CLOSE_WRITE
    | IN_CLOSE_NOWRITE
    | IN_OPEN
    | IN_MOVED_FROM
    | IN_MOVED_TO
    | IN_CREATE
    | IN_DELETE
    | IN_DELETE_SELF
    | IN_MOVE_SELF;

pub const IN_UNMOUNT: u32 = 0x0000_2000;
pub const IN_Q_OVERFLOW: u32 = 0x0000_4000;
pub const IN_IGNORED: u32 = 0x0000_8000;

pub const IN_ONLYDIR: u32 = 0x0100_0000;
pub const IN_DONT_FOLLOW: u32 = 0x0200_0000;
pub const IN_EXCL_UNLINK: u32 = 0x0400_0000;
pub const IN_MASK_CREATE: u32 = 0x1000_0000;
pub const IN_MASK_ADD: u32 = 0x2000_0000;
pub const IN_ISDIR: u32 = 0x4000_0000;
pub const IN_ONESHOT: u32 = 0x8000_0000;

pub const IN_VALID_WATCH_MASK: u32 = IN_ALL_EVENTS
    | IN_ONLYDIR
    | IN_DONT_FOLLOW
    | IN_EXCL_UNLINK
    | IN_MASK_CREATE
    | IN_MASK_ADD
    | IN_ONESHOT;

/// Wire size of `struct inotify_event` header (without trailing `name[]`).
pub const INOTIFY_EVENT_HDR_SIZE: usize = 16;

// ============================================================================
// Linux x86-64 fanotify(7) ABI Constants
// ============================================================================

pub const FAN_CLOEXEC: u32 = 0x0000_0001;
pub const FAN_NONBLOCK: u32 = 0x0000_0002;
pub const FAN_CLASS_NOTIF: u32 = 0x0000_0000;
pub const FAN_CLASS_CONTENT: u32 = 0x0000_0004;
pub const FAN_CLASS_PRE_CONTENT: u32 = 0x0000_0008;
pub const FAN_ALL_CLASS_BITS: u32 = FAN_CLASS_NOTIF | FAN_CLASS_CONTENT | FAN_CLASS_PRE_CONTENT;
pub const FAN_UNLIMITED_QUEUE: u32 = 0x0000_0010;
pub const FAN_UNLIMITED_MARKS: u32 = 0x0000_0020;
pub const FAN_ENABLE_AUDIT: u32 = 0x0000_0040;
pub const FAN_REPORT_PIDFD: u32 = 0x0000_0080;
pub const FAN_REPORT_TID: u32 = 0x0000_0200;
pub const FAN_REPORT_FID: u32 = 0x0000_0200 << 0; // Linux: FAN_REPORT_FID = 0x0000_0200, FAN_REPORT_DIR_FID = 0x0000_0400, FAN_REPORT_NAME = 0x0000_0800, FAN_REPORT_TID = 0x0000_0100
pub const FAN_REPORT_TID_BIT: u32 = 0x0000_0100;
pub const FAN_REPORT_FID_BIT: u32 = 0x0000_0200;
pub const FAN_REPORT_DIR_FID_BIT: u32 = 0x0000_0400;
pub const FAN_REPORT_NAME_BIT: u32 = 0x0000_0800;
pub const FAN_VALID_INIT_FLAGS: u32 = FAN_CLOEXEC
    | FAN_NONBLOCK
    | FAN_ALL_CLASS_BITS
    | FAN_UNLIMITED_QUEUE
    | FAN_UNLIMITED_MARKS
    | FAN_ENABLE_AUDIT
    | FAN_REPORT_PIDFD
    | FAN_REPORT_TID_BIT
    | FAN_REPORT_FID_BIT
    | FAN_REPORT_DIR_FID_BIT
    | FAN_REPORT_NAME_BIT;

pub const FAN_MARK_ADD: u32 = 0x0000_0001;
pub const FAN_MARK_REMOVE: u32 = 0x0000_0002;
pub const FAN_MARK_DONT_FOLLOW: u32 = 0x0000_0004;
pub const FAN_MARK_ONLYDIR: u32 = 0x0000_0008;
pub const FAN_MARK_MOUNT: u32 = 0x0000_0010;
pub const FAN_MARK_IGNORED_MASK: u32 = 0x0000_0020;
pub const FAN_MARK_IGNORED_SURV_MODIFY: u32 = 0x0000_0040;
pub const FAN_MARK_FLUSH: u32 = 0x0000_0080;
pub const FAN_MARK_FILESYSTEM: u32 = 0x0000_0100;
pub const FAN_MARK_IGNORE: u32 = 0x0000_0400;
pub const FAN_VALID_MARK_FLAGS: u32 = FAN_MARK_ADD
    | FAN_MARK_REMOVE
    | FAN_MARK_DONT_FOLLOW
    | FAN_MARK_ONLYDIR
    | FAN_MARK_MOUNT
    | FAN_MARK_IGNORED_MASK
    | FAN_MARK_IGNORED_SURV_MODIFY
    | FAN_MARK_FLUSH
    | FAN_MARK_FILESYSTEM
    | FAN_MARK_IGNORE;

pub const FAN_ACCESS: u64 = 0x0000_0001;
pub const FAN_MODIFY: u64 = 0x0000_0002;
pub const FAN_ATTRIB: u64 = 0x0000_0004;
pub const FAN_CLOSE_WRITE: u64 = 0x0000_0008;
pub const FAN_CLOSE_NOWRITE: u64 = 0x0000_0010;
pub const FAN_OPEN: u64 = 0x0000_0020;
pub const FAN_MOVED_FROM: u64 = 0x0000_0040;
pub const FAN_MOVED_TO: u64 = 0x0000_0080;
pub const FAN_CREATE: u64 = 0x0000_0100;
pub const FAN_DELETE: u64 = 0x0000_0200;
pub const FAN_DELETE_SELF: u64 = 0x0000_0400;
pub const FAN_MOVE_SELF: u64 = 0x0000_0800;
pub const FAN_OPEN_EXEC: u64 = 0x0000_1000;
pub const FAN_Q_OVERFLOW: u64 = 0x0000_4000;
pub const FAN_ONDIR: u64 = 0x4000_0000;
pub const FAN_EVENT_ON_CHILD: u64 = 0x0800_0000;

/// Exact Linux x86-64 wire size of `struct fanotify_event_metadata`.
pub const FANOTIFY_METADATA_SIZE: usize = 24;
pub const FANOTIFY_METADATA_VERSION: u8 = 3;
pub const FAN_NOFD: i32 = -1;
pub const FAN_EVENT_INFO_TYPE_FID: u8 = 1;
/// Wire size of `fanotify_event_info_fid` with an 8-byte inode `file_handle`:
/// 4B header (`info_type`, `pad`, `len`) + 8B `__kernel_fsid_t` + 8B `file_handle`
/// header (`handle_bytes`, `handle_type`) + 8B `f_handle` (ino) + 4B align = 32B.
pub const FANOTIFY_FID_INFO_SIZE: usize = 32;
pub const FANOTIFY_FID_RECORD_SIZE: usize = FANOTIFY_METADATA_SIZE + FANOTIFY_FID_INFO_SIZE;

/// Linux 7.x-aligned inotify/fanotify defaults and live sysctl ceilings
/// (all backed by `HeapClass::CoreProcess` `AdmittedMap`/`AdmittedDeque`).
pub const INOTIFY_MAX_INSTANCES: usize = 1024;
pub const INOTIFY_MAX_WATCHES: usize = 65_536;
pub const INOTIFY_MAX_EVENTS: usize = 16_384;
pub const FANOTIFY_MAX_INSTANCES: usize = 1024;
pub const FANOTIFY_MAX_MARKS: usize = 65_536;
pub const FANOTIFY_MAX_EVENTS: usize = 16_384;

pub const INOTIFY_MAX_INSTANCES_CEILING: usize = 65_536;
pub const INOTIFY_MAX_WATCHES_CEILING: usize = 1_048_576;
pub const INOTIFY_MAX_EVENTS_CEILING: usize = 1_048_576;

static SYSCTL_INOTIFY_MAX_INSTANCES: AtomicUsize = AtomicUsize::new(INOTIFY_MAX_INSTANCES);
static SYSCTL_INOTIFY_MAX_WATCHES: AtomicUsize = AtomicUsize::new(INOTIFY_MAX_WATCHES);
static SYSCTL_INOTIFY_MAX_EVENTS: AtomicUsize = AtomicUsize::new(INOTIFY_MAX_EVENTS);

/// Live value of `/proc/sys/fs/inotify/max_user_instances`.
#[inline]
pub fn inotify_max_user_instances() -> usize {
    SYSCTL_INOTIFY_MAX_INSTANCES.load(Ordering::Acquire)
}

/// Update `/proc/sys/fs/inotify/max_user_instances` (root-checked by procfs).
pub fn set_inotify_max_user_instances(val: usize) -> Result<(), SyscallError> {
    if val == 0 || val > INOTIFY_MAX_INSTANCES_CEILING {
        return Err(SyscallError::EINVAL);
    }
    SYSCTL_INOTIFY_MAX_INSTANCES.store(val, Ordering::Release);
    Ok(())
}

/// Live value of `/proc/sys/fs/inotify/max_user_watches`.
#[inline]
pub fn inotify_max_user_watches() -> usize {
    SYSCTL_INOTIFY_MAX_WATCHES.load(Ordering::Acquire)
}

/// Update `/proc/sys/fs/inotify/max_user_watches` (root-checked by procfs).
pub fn set_inotify_max_user_watches(val: usize) -> Result<(), SyscallError> {
    if val == 0 || val > INOTIFY_MAX_WATCHES_CEILING {
        return Err(SyscallError::EINVAL);
    }
    SYSCTL_INOTIFY_MAX_WATCHES.store(val, Ordering::Release);
    Ok(())
}

/// Live value of `/proc/sys/fs/inotify/max_queued_events`.
#[inline]
pub fn inotify_max_queued_events() -> usize {
    SYSCTL_INOTIFY_MAX_EVENTS.load(Ordering::Acquire)
}

/// Update `/proc/sys/fs/inotify/max_queued_events` (root-checked by procfs).
pub fn set_inotify_max_queued_events(val: usize) -> Result<(), SyscallError> {
    if val == 0 || val > INOTIFY_MAX_EVENTS_CEILING {
        return Err(SyscallError::EINVAL);
    }
    SYSCTL_INOTIFY_MAX_EVENTS.store(val, Ordering::Release);
    Ok(())
}

const O_NONBLOCK_FLAG: u32 = 0o4000;
const O_CLOEXEC_FLAG: u32 = 0o200_0000;
/// Cap per-read wire buffer allocation to 64 KiB so a huge user buffer length
/// cannot trigger an OOM in `read_with_commit` pre-allocation.
const MAX_READ_WIRE_BYTES: usize = 64 * 1024;

/// Global count of active inotify watches + fanotify marks.
/// Checked with a single `Relaxed` load in `emit_vfs_event` so normal VFS
/// operations incur zero lock overhead when no watches are active.
static FS_NOTIFY_ACTIVE_WATCHES: AtomicUsize = AtomicUsize::new(0);

/// Fast lock-free check used by VFS fast paths and file I/O hooks to avoid any
/// overhead when no inotify watches or fanotify marks are installed.
#[inline]
pub fn has_active_watches() -> bool {
    FS_NOTIFY_ACTIVE_WATCHES.load(Ordering::Relaxed) != 0
}

#[inline]
fn next_id(counter: &AtomicU64) -> Result<u64, SyscallError> {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
        .map_err(|_| SyscallError::ENOMEM)
}

/// Resolve the calling task's host-mapped effective UID for per-user quota
/// accounting (`None` in an unmapped userns maps to non-root bucket `u32::MAX`;
/// kernel/test contexts with no current task charge UID 0).
#[inline]
fn current_caller_host_uid() -> u32 {
    if current_pid().is_none() {
        return 0;
    }
    crate::process::current_host_euid().unwrap_or(u32::MAX)
}

#[inline]
fn instance_root_reserve(global_limit: usize) -> usize {
    if global_limit >= 4 {
        (global_limit / 8).clamp(1, 128)
    } else {
        0
    }
}

#[inline]
fn instance_per_uid_cap(global_limit: usize) -> usize {
    (global_limit / 4).max(1)
}

#[inline]
fn check_instance_quota(
    total: usize,
    uid_count: usize,
    global_limit: usize,
    host_uid: u32,
) -> Result<(), SyscallError> {
    if total >= global_limit {
        return Err(SyscallError::EMFILE);
    }
    if host_uid != 0 {
        if uid_count >= instance_per_uid_cap(global_limit) {
            return Err(SyscallError::EMFILE);
        }
        let reserve = instance_root_reserve(global_limit);
        if total >= global_limit.saturating_sub(reserve) {
            return Err(SyscallError::EMFILE);
        }
    }
    Ok(())
}

#[inline]
fn check_uid_watch_quota(
    uid_count: usize,
    per_uid_limit: usize,
    host_uid: u32,
) -> Result<(), SyscallError> {
    if host_uid != 0 && uid_count >= per_uid_limit {
        return Err(SyscallError::ENOSPC);
    }
    Ok(())
}

/// Global registry table enforcing a global cap, per-unprivileged-host-UID
/// 1/4 share, and root reserve for `inotify` / `fanotify` instances (#444).
struct NotifyInstanceTable<T> {
    instances: AdmittedMap<u64, Arc<T>>,
    uid_counts: AdmittedMap<u32, usize>,
}

impl<T> NotifyInstanceTable<T> {
    const fn new() -> Self {
        Self {
            instances: AdmittedMap::new(HeapClass::CoreProcess),
            uid_counts: AdmittedMap::new(HeapClass::CoreProcess),
        }
    }

    #[cfg(test)]
    fn uid_count(&self, host_uid: u32) -> usize {
        self.uid_counts.get(&host_uid).copied().unwrap_or(0)
    }

    fn try_register(
        &mut self,
        id: u64,
        inst: Arc<T>,
        host_uid: u32,
        global_limit: usize,
    ) -> Result<(), SyscallError> {
        let cur_uid = self.uid_counts.get(&host_uid).copied().unwrap_or(0);
        check_instance_quota(self.instances.len(), cur_uid, global_limit, host_uid)?;
        if let Some(slot) = self.uid_counts.get_mut(&host_uid) {
            *slot = slot.checked_add(1).ok_or(SyscallError::EMFILE)?;
        } else {
            self.uid_counts
                .try_insert(host_uid, 1)
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        if self.instances.try_insert(id, inst).is_err() {
            if let Some(slot) = self.uid_counts.get_mut(&host_uid) {
                if *slot <= 1 {
                    self.uid_counts.remove(&host_uid);
                } else {
                    *slot -= 1;
                }
            }
            return Err(SyscallError::ENOMEM);
        }
        Ok(())
    }

    fn unregister(&mut self, id: u64, uid_of: impl FnOnce(&T) -> u32) -> Option<Arc<T>> {
        let removed = self.instances.remove(&id)?;
        let host_uid = uid_of(&removed);
        if let Some(slot) = self.uid_counts.get_mut(&host_uid) {
            if *slot <= 1 {
                self.uid_counts.remove(&host_uid);
            } else {
                *slot -= 1;
            }
        }
        Some(removed)
    }
}

/// Leaf-lock per-host-UID counter for cross-instance watch/mark caps (#444).
struct UidCounterTable {
    counts: AdmittedMap<u32, usize>,
}

impl UidCounterTable {
    const fn new() -> Self {
        Self {
            counts: AdmittedMap::new(HeapClass::CoreProcess),
        }
    }

    #[cfg(test)]
    fn count(&self, host_uid: u32) -> usize {
        self.counts.get(&host_uid).copied().unwrap_or(0)
    }

    fn try_charge(&mut self, host_uid: u32, per_uid_limit: usize) -> Result<(), SyscallError> {
        let cur = self.counts.get(&host_uid).copied().unwrap_or(0);
        check_uid_watch_quota(cur, per_uid_limit, host_uid)?;
        if let Some(slot) = self.counts.get_mut(&host_uid) {
            *slot = slot.checked_add(1).ok_or(SyscallError::ENOSPC)?;
        } else {
            self.counts
                .try_insert(host_uid, 1)
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        Ok(())
    }

    fn uncharge(&mut self, host_uid: u32, count: usize) {
        if count == 0 {
            return;
        }
        if let Some(slot) = self.counts.get_mut(&host_uid) {
            if *slot <= count {
                self.counts.remove(&host_uid);
            } else {
                *slot -= count;
            }
        }
    }
}

static INOTIFY_UID_WATCHES: Mutex<UidCounterTable> = Mutex::new(UidCounterTable::new());
static FANOTIFY_UID_MARKS: Mutex<UidCounterTable> = Mutex::new(UidCounterTable::new());

/// Leaf-lock global watch/mark index keyed by `(target, instance_id)` so VFS
/// event delivery and inode teardown only touch instances actually watching the
/// affected `(fs_id, ino)`, `mount_id`, or `fs_id` (#444).
///
/// Lock order: `InotifyInstance::inner` / `FanotifyInstance::inner` ->
/// `FS_NOTIFY_INDEX` (pure leaf lock; NEVER acquires any table or instance lock).
struct FsNotifyIndex {
    inotify_by_inode: AdmittedMap<(u64, u64, u64), ()>,
    fanotify_by_inode: AdmittedMap<(u64, u64, u64), ()>,
    fanotify_by_mount: AdmittedMap<(u64, u64), ()>,
    fanotify_by_fs: AdmittedMap<(u64, u64), ()>,
}

impl FsNotifyIndex {
    const fn new() -> Self {
        Self {
            inotify_by_inode: AdmittedMap::new(HeapClass::CoreProcess),
            fanotify_by_inode: AdmittedMap::new(HeapClass::CoreProcess),
            fanotify_by_mount: AdmittedMap::new(HeapClass::CoreProcess),
            fanotify_by_fs: AdmittedMap::new(HeapClass::CoreProcess),
        }
    }

    fn insert_inotify(&mut self, fs_id: u64, ino: u64, id: u64) -> Result<(), SyscallError> {
        self.inotify_by_inode
            .try_insert((fs_id, ino, id), ())
            .map(|_| ())
            .map_err(|_| SyscallError::ENOMEM)
    }

    fn remove_inotify(&mut self, fs_id: u64, ino: u64, id: u64) {
        let _ = self.inotify_by_inode.remove(&(fs_id, ino, id));
    }

    fn insert_fanotify(&mut self, key: FanotifyMarkKey, id: u64) -> Result<(), SyscallError> {
        match key {
            FanotifyMarkKey::Inode { fs_id, ino } => self
                .fanotify_by_inode
                .try_insert((fs_id, ino, id), ())
                .map(|_| ()),
            FanotifyMarkKey::Mount { mount_id } => self
                .fanotify_by_mount
                .try_insert((mount_id, id), ())
                .map(|_| ()),
            FanotifyMarkKey::Filesystem { fs_id } => {
                self.fanotify_by_fs.try_insert((fs_id, id), ()).map(|_| ())
            }
        }
        .map_err(|_| SyscallError::ENOMEM)
    }

    fn remove_fanotify(&mut self, key: FanotifyMarkKey, id: u64) {
        match key {
            FanotifyMarkKey::Inode { fs_id, ino } => {
                let _ = self.fanotify_by_inode.remove(&(fs_id, ino, id));
            }
            FanotifyMarkKey::Mount { mount_id } => {
                let _ = self.fanotify_by_mount.remove(&(mount_id, id));
            }
            FanotifyMarkKey::Filesystem { fs_id } => {
                let _ = self.fanotify_by_fs.remove(&(fs_id, id));
            }
        }
    }

    fn collect_inotify_ids(&self, fs_id: u64, ino: u64, out: &mut MatchedIdList) {
        if self.inotify_by_inode.is_empty() {
            return;
        }
        for (&(_, _, id), _) in self
            .inotify_by_inode
            .range((fs_id, ino, 0)..=(fs_id, ino, u64::MAX))
        {
            out.push_unique(id);
        }
    }

    fn collect_fanotify_inode_ids(&self, fs_id: u64, ino: u64, out: &mut MatchedIdList) {
        if self.fanotify_by_inode.is_empty() {
            return;
        }
        for (&(_, _, id), _) in self
            .fanotify_by_inode
            .range((fs_id, ino, 0)..=(fs_id, ino, u64::MAX))
        {
            out.push_unique(id);
        }
    }

    fn collect_fanotify_event_ids(
        &self,
        fs_id: u64,
        mount_id: u64,
        ino: u64,
        out: &mut MatchedIdList,
    ) {
        self.collect_fanotify_inode_ids(fs_id, ino, out);
        if mount_id != 0 && !self.fanotify_by_mount.is_empty() {
            for (&(_, id), _) in self
                .fanotify_by_mount
                .range((mount_id, 0)..=(mount_id, u64::MAX))
            {
                out.push_unique(id);
            }
        }
        if !self.fanotify_by_fs.is_empty() {
            for (&(_, id), _) in self.fanotify_by_fs.range((fs_id, 0)..=(fs_id, u64::MAX)) {
                out.push_unique(id);
            }
        }
    }
}

static FS_NOTIFY_INDEX: RwLock<FsNotifyIndex> = RwLock::new(FsNotifyIndex::new());

/// Stack-backed deduplicated ID buffer avoiding heap allocation on the common
/// VFS event delivery path when 0..=16 notify groups match.
struct MatchedIdList {
    inline: [u64; 16],
    inline_len: usize,
    overflow: AdmittedVec<u64>,
}

impl MatchedIdList {
    fn new() -> Self {
        Self {
            inline: [0; 16],
            inline_len: 0,
            overflow: AdmittedVec::new(HeapClass::CoreProcess),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.inline_len == 0
    }

    fn push_unique(&mut self, id: u64) {
        if self.inline[..self.inline_len].contains(&id) || self.overflow.as_slice().contains(&id) {
            return;
        }
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = id;
            self.inline_len += 1;
        } else {
            let _ = self.overflow.try_push(id);
        }
    }

    fn for_each(&self, mut f: impl FnMut(u64)) {
        for &id in &self.inline[..self.inline_len] {
            f(id);
        }
        for &id in self.overflow.as_slice() {
            f(id);
        }
    }
}

// ============================================================================
// 1. Inotify Engine
// ============================================================================

#[derive(Clone, Copy)]
struct InotifyWatch {
    fs_id: u64,
    ino: u64,
    mask: u32,
}

struct InotifyEvent {
    wd: i32,
    mask: u32,
    cookie: u32,
    name: Option<AdmittedString>,
}

impl InotifyEvent {
    #[inline]
    fn wire_name_len(&self) -> usize {
        match &self.name {
            Some(s) if !s.as_str().is_empty() => {
                // Linux pads `name` (including trailing NUL) to align_of::<inotify_event>() (4 bytes).
                (s.len() + 1 + 3) & !3
            }
            _ => 0,
        }
    }

    #[inline]
    fn wire_len(&self) -> usize {
        INOTIFY_EVENT_HDR_SIZE + self.wire_name_len()
    }

    fn encode_into(&self, dst: &mut [u8]) -> usize {
        let name_len = self.wire_name_len();
        let total = INOTIFY_EVENT_HDR_SIZE + name_len;
        debug_assert!(dst.len() >= total);
        dst[0..4].copy_from_slice(&self.wd.to_ne_bytes());
        dst[4..8].copy_from_slice(&self.mask.to_ne_bytes());
        dst[8..12].copy_from_slice(&self.cookie.to_ne_bytes());
        dst[12..16].copy_from_slice(&(name_len as u32).to_ne_bytes());
        if name_len > 0 {
            dst[16..total].fill(0);
            if let Some(ref s) = self.name {
                let bytes = s.as_str().as_bytes();
                dst[16..16 + bytes.len()].copy_from_slice(bytes);
            }
        }
        total
    }
}

/// The listener owns all retained backing. Keep one overflow slot and
/// reserve the positions of events staged for copyout until commit, so
/// failure can restore the original prefix without allocating on the reader.
struct NotificationQueue<T> {
    events: AdmittedDeque<T>,
    reading: usize,
    overflowed: bool,
}

impl<T> NotificationQueue<T> {
    fn new(owner: &HeapCharge) -> Result<Self, SyscallError> {
        let mut events = AdmittedDeque::new(HeapClass::CoreProcess);
        events
            .try_reserve_for(1, owner)
            .map_err(|_| SyscallError::ENOMEM)?;
        Ok(Self {
            events,
            reading: 0,
            overflowed: false,
        })
    }

    fn publish(
        &mut self,
        owner: &HeapCharge,
        limit: usize,
        event: impl FnOnce() -> Option<T>,
        overflow: impl FnOnce() -> T,
    ) -> bool {
        let next = if self.events.len() + self.reading < limit
            && self.events.try_reserve_for(self.reading + 2, owner).is_ok()
        {
            event()
        } else {
            None
        };
        let item = match next {
            Some(event) => event,
            None if self.overflowed => return false,
            None => {
                self.overflowed = true;
                overflow()
            }
        };
        assert!(
            self.events.push_back_reserved(item).is_ok(),
            "reserved notification slot"
        );
        true
    }

    fn stage(&mut self) -> Option<T> {
        let event = self.events.pop_front_retaining_capacity()?;
        self.reading += 1;
        Some(event)
    }

    fn restore(&mut self, event: T) {
        assert!(
            self.events.push_front_reserved(event).is_ok(),
            "reserved read rollback slot"
        );
        self.reading -= 1;
    }

    fn commit(&mut self, count: usize, delivered_overflow: bool) {
        self.reading -= count;
        if delivered_overflow {
            self.overflowed = false;
        }
    }
}

#[cfg(test)]
pub(crate) fn check_notification_overflow_and_rollback() {
    let charge = try_reserve_heap(HeapClass::CoreProcess, 64)
        .unwrap()
        .commit()
        .unwrap();
    let mut queue = NotificationQueue::new(&charge).unwrap();
    let initial = queue.events.capacity();
    let limit = initial + 1;
    assert!(queue.publish(&charge, limit, || Some(1), || 0));
    let first = queue.stage().unwrap();
    // A failed name allocation generates a single recoverable overflow.
    assert!(queue.publish(&charge, limit, || None, || 0));
    let marker = queue.stage().unwrap();
    assert_eq!(marker, 0);
    queue.restore(marker);
    assert!(!queue.publish(&charge, limit, || None, || 0));
    for _ in 2..limit {
        assert!(queue.publish(&charge, limit, || Some(2), || 0));
    }
    assert!(queue.events.capacity() > initial);
    assert_eq!(queue.stage(), Some(0));
    queue.commit(1, true);
    queue.restore(first);
    assert_eq!(queue.events.front(), Some(&1));
    assert!(queue.publish(&charge, limit, || None, || 0));
    assert_eq!(queue.events.back(), Some(&0));
}

struct InotifyInner {
    next_wd: i32,
    watches: AdmittedMap<i32, InotifyWatch>,
    by_inode: AdmittedMap<(u64, u64), i32>,
    queue: NotificationQueue<InotifyEvent>,
    closed: bool,
}

pub struct InotifyInstance {
    pub id: u64,
    quota_host_uid: u32,
    nonblock: AtomicBool,
    refcount: AtomicUsize,
    rx_seq: AtomicU64,
    rx_wait: net::WaitQueue,
    inner: Mutex<InotifyInner>,
    arc_charge: HeapCharge,
}

static NEXT_INOTIFY_ID: AtomicU64 = AtomicU64::new(1);
static INOTIFY_TABLE: RwLock<NotifyInstanceTable<InotifyInstance>> =
    RwLock::new(NotifyInstanceTable::new());

pub fn create_inotify(flags: u32) -> Result<u64, SyscallError> {
    create_inotify_for_host_uid(flags, current_caller_host_uid())
}

pub(crate) fn create_inotify_for_host_uid(flags: u32, host_uid: u32) -> Result<u64, SyscallError> {
    if (flags & !IN_VALID_INIT_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let id = next_id(&NEXT_INOTIFY_ID)?;
    let bytes = arc_charge_bytes::<InotifyInstance>().map_err(|_| SyscallError::ENOMEM)?;
    let charge = try_reserve_heap(HeapClass::CoreProcess, bytes)
        .map_err(|_| SyscallError::ENOMEM)?
        .commit()
        .map_err(|_| SyscallError::ENOMEM)?;
    let inst = Arc::try_new(InotifyInstance {
        id,
        quota_host_uid: host_uid,
        nonblock: AtomicBool::new((flags & IN_NONBLOCK) != 0),
        refcount: AtomicUsize::new(1),
        rx_seq: AtomicU64::new(0),
        rx_wait: net::WaitQueue::new(HeapClass::CoreProcess),
        inner: Mutex::new(InotifyInner {
            next_wd: 1,
            watches: AdmittedMap::new(HeapClass::CoreProcess),
            by_inode: AdmittedMap::new(HeapClass::CoreProcess),
            queue: NotificationQueue::new(&charge)?,
            closed: false,
        }),
        arc_charge: charge,
    })
    .map_err(|_| SyscallError::ENOMEM)?;

    let mut table = INOTIFY_TABLE.write();
    table.try_register(id, inst, host_uid, inotify_max_user_instances())?;
    Ok(id)
}

#[inline]
pub fn get_inotify(id: u64) -> Option<Arc<InotifyInstance>> {
    INOTIFY_TABLE.read().instances.get(&id).cloned()
}

pub fn close_inotify(id: u64) {
    let removed = INOTIFY_TABLE
        .write()
        .unregister(id, |inst| inst.quota_host_uid);
    if let Some(inst) = removed {
        let removed_watches = {
            let mut inner = inst.inner.lock();
            inner.closed = true;
            let count = inner.watches.len();
            if count > 0 {
                let mut idx = FS_NOTIFY_INDEX.write();
                for (_, w) in inner.watches.iter() {
                    idx.remove_inotify(w.fs_id, w.ino, inst.id);
                }
            }
            inner.watches.clear();
            inner.by_inode.clear();
            inner.queue.events.clear_retaining_capacity();
            count
        };
        if removed_watches > 0 {
            INOTIFY_UID_WATCHES
                .lock()
                .uncharge(inst.quota_host_uid, removed_watches);
            FS_NOTIFY_ACTIVE_WATCHES.fetch_sub(removed_watches, Ordering::Release);
        }
        let _ = inst
            .rx_seq
            .fetch_update(Ordering::Release, Ordering::Relaxed, |v| {
                Some(v.wrapping_add(1))
            });
        inst.rx_wait.wake_all();
        wait_key::notify_wait_key(WaitKey::Inotify(id));
        crate::epoll::detach_watches_for_wait_key(WaitKey::Inotify(id));
    }
}

impl InotifyInstance {
    #[inline]
    pub fn increment_refcount(&self) {
        let _ = self
            .refcount
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1));
    }

    #[inline]
    pub fn decrement_refcount(&self) -> usize {
        self.refcount
            .fetch_sub(1, Ordering::AcqRel)
            .saturating_sub(1)
    }

    #[inline]
    pub fn is_nonblock(&self) -> bool {
        self.nonblock.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_nonblock(&self, nb: bool) {
        self.nonblock.store(nb, Ordering::Release);
    }

    #[inline]
    pub fn status_flags(&self) -> u32 {
        if self.is_nonblock() {
            O_NONBLOCK_FLAG
        } else {
            0
        }
    }

    pub fn poll_status(&self) -> PollStatus {
        let inner = self.inner.lock();
        PollStatus {
            readable: !inner.queue.events.is_empty(),
            writable: false,
            hup: inner.closed,
            err: false,
            rdhup: false,
        }
    }

    pub fn add_watch(&self, fs_id: u64, ino: u64, mask: u32) -> Result<i32, SyscallError> {
        if (mask & !IN_VALID_WATCH_MASK) != 0 || (mask & IN_ALL_EVENTS) == 0 {
            return Err(SyscallError::EINVAL);
        }
        let add_bit = (mask & IN_MASK_ADD) != 0;
        let create_bit = (mask & IN_MASK_CREATE) != 0;
        if add_bit && create_bit {
            return Err(SyscallError::EINVAL);
        }
        let effective_mask = mask & !(IN_MASK_ADD | IN_MASK_CREATE);

        let mut inner = self.inner.lock();
        if inner.closed {
            return Err(SyscallError::EBADF);
        }
        let existing_wd = inner.by_inode.get(&(fs_id, ino)).copied();

        if let Some(wd) = existing_wd {
            if create_bit {
                return Err(SyscallError::EEXIST);
            }
            if let Some(w) = inner.watches.get_mut(&wd) {
                if add_bit {
                    w.mask |= effective_mask;
                } else {
                    w.mask = effective_mask;
                }
            }
            return Ok(wd);
        }

        let max_watches = inotify_max_user_watches();
        if inner.watches.len() >= max_watches {
            return Err(SyscallError::ENOSPC);
        }
        let wd = inner.next_wd;
        let next_wd = wd.checked_add(1).ok_or(SyscallError::ENOSPC)?;

        INOTIFY_UID_WATCHES
            .lock()
            .try_charge(self.quota_host_uid, max_watches)?;
        if let Err(err) = FS_NOTIFY_INDEX.write().insert_inotify(fs_id, ino, self.id) {
            INOTIFY_UID_WATCHES.lock().uncharge(self.quota_host_uid, 1);
            return Err(err);
        }
        if inner.by_inode.try_insert((fs_id, ino), wd).is_err() {
            FS_NOTIFY_INDEX.write().remove_inotify(fs_id, ino, self.id);
            INOTIFY_UID_WATCHES.lock().uncharge(self.quota_host_uid, 1);
            return Err(SyscallError::ENOMEM);
        }
        if inner
            .watches
            .try_insert(
                wd,
                InotifyWatch {
                    fs_id,
                    ino,
                    mask: effective_mask,
                },
            )
            .is_err()
        {
            let _ = inner.by_inode.remove(&(fs_id, ino));
            FS_NOTIFY_INDEX.write().remove_inotify(fs_id, ino, self.id);
            INOTIFY_UID_WATCHES.lock().uncharge(self.quota_host_uid, 1);
            return Err(SyscallError::ENOMEM);
        }
        inner.next_wd = next_wd;
        // lint-fetch-add: allow (bounded active watch count <= inotify/fanotify ceilings)
        FS_NOTIFY_ACTIVE_WATCHES.fetch_add(1, Ordering::Release);
        Ok(wd)
    }

    pub fn rm_watch(&self, wd: i32) -> Result<(), SyscallError> {
        if wd <= 0 {
            return Err(SyscallError::EINVAL);
        }
        let wake = {
            let mut inner = self.inner.lock();
            let Some(removed) = inner.watches.remove(&wd) else {
                return Err(SyscallError::EINVAL);
            };
            let _ = inner.by_inode.remove(&(removed.fs_id, removed.ino));
            FS_NOTIFY_INDEX
                .write()
                .remove_inotify(removed.fs_id, removed.ino, self.id);
            INOTIFY_UID_WATCHES.lock().uncharge(self.quota_host_uid, 1);
            FS_NOTIFY_ACTIVE_WATCHES.fetch_sub(1, Ordering::Release);
            self.push_event_locked(&mut inner, wd, IN_IGNORED, 0, None);
            true
        };
        if wake {
            let _ = self
                .rx_seq
                .fetch_update(Ordering::Release, Ordering::Relaxed, |v| {
                    Some(v.wrapping_add(1))
                });
            self.rx_wait.wake_one();
            wait_key::notify_wait_key(WaitKey::Inotify(self.id));
        }
        Ok(())
    }

    fn push_event_locked(
        &self,
        inner: &mut InotifyInner,
        wd: i32,
        mask: u32,
        cookie: u32,
        name: Option<&str>,
    ) {
        inner.queue.publish(
            &self.arc_charge,
            inotify_max_queued_events(),
            || {
                let name = match name {
                    Some(s) if !s.is_empty() => {
                        Some(AdmittedString::try_from_str_for(&self.arc_charge, s).ok()?)
                    }
                    _ => None,
                };
                Some(InotifyEvent {
                    wd,
                    mask,
                    cookie,
                    name,
                })
            },
            || InotifyEvent {
                wd: -1,
                mask: IN_Q_OVERFLOW,
                cookie: 0,
                name: None,
            },
        );
    }

    fn handle_fs_event(
        &self,
        fs_id: u64,
        target_ino: u64,
        parent_ino: Option<u64>,
        mask: u32,
        cookie: u32,
        name: Option<&str>,
    ) -> bool {
        let mut fired = false;
        let mut removed_oneshot = 0usize;
        {
            let mut inner = self.inner.lock();
            if inner.closed || inner.watches.is_empty() {
                return false;
            }
            // At most two watches in one instance can match: `target_ino` and
            // `parent_ino` (deduplicated when equal). O(log W) via `by_inode`.
            let mut matches: [(i32, u64, bool, bool); 2] = [(0, 0, false, false); 2];
            let mut match_cnt = 0usize;
            if let Some(&wd) = inner.by_inode.get(&(fs_id, target_ino)) {
                if let Some(w) = inner.watches.get(&wd) {
                    if (w.mask & mask & IN_ALL_EVENTS) != 0 {
                        matches[match_cnt] = (
                            wd,
                            target_ino,
                            parent_ino == Some(target_ino),
                            (w.mask & IN_ONESHOT) != 0,
                        );
                        match_cnt += 1;
                    }
                }
            }
            if let Some(p_ino) = parent_ino {
                if p_ino != target_ino {
                    if let Some(&wd) = inner.by_inode.get(&(fs_id, p_ino)) {
                        if let Some(w) = inner.watches.get(&wd) {
                            if (w.mask & mask & IN_ALL_EVENTS) != 0 {
                                matches[match_cnt] = (wd, p_ino, true, (w.mask & IN_ONESHOT) != 0);
                                match_cnt += 1;
                            }
                        }
                    }
                }
            }
            for &(wd, w_ino, is_parent, oneshot) in matches.iter().take(match_cnt) {
                let ev_name = if is_parent { name } else { None };
                self.push_event_locked(&mut inner, wd, mask, cookie, ev_name);
                fired = true;
                if oneshot {
                    if inner.watches.remove(&wd).is_some() {
                        let _ = inner.by_inode.remove(&(fs_id, w_ino));
                        FS_NOTIFY_INDEX
                            .write()
                            .remove_inotify(fs_id, w_ino, self.id);
                        removed_oneshot += 1;
                        self.push_event_locked(&mut inner, wd, IN_IGNORED, 0, None);
                    }
                }
            }
        }
        if removed_oneshot > 0 {
            INOTIFY_UID_WATCHES
                .lock()
                .uncharge(self.quota_host_uid, removed_oneshot);
            FS_NOTIFY_ACTIVE_WATCHES.fetch_sub(removed_oneshot, Ordering::Release);
        }
        if fired {
            let _ = self
                .rx_seq
                .fetch_update(Ordering::Release, Ordering::Relaxed, |v| {
                    Some(v.wrapping_add(1))
                });
            self.rx_wait.wake_one();
            wait_key::notify_wait_key(WaitKey::Inotify(self.id));
        }
        fired
    }

    fn retire_inode_watches(&self, fs_id: u64, ino: u64) -> bool {
        let mut fired = false;
        let mut removed_count = 0usize;
        {
            let mut inner = self.inner.lock();
            if inner.closed || inner.watches.is_empty() {
                return false;
            }
            if let Some(wd) = inner.by_inode.remove(&(fs_id, ino)) {
                if let Some(w) = inner.watches.remove(&wd) {
                    FS_NOTIFY_INDEX.write().remove_inotify(fs_id, ino, self.id);
                    removed_count += 1;
                    if (w.mask & IN_DELETE_SELF) != 0 {
                        self.push_event_locked(&mut inner, wd, IN_DELETE_SELF, 0, None);
                    }
                    self.push_event_locked(&mut inner, wd, IN_IGNORED, 0, None);
                    fired = true;
                }
            }
        }
        if removed_count > 0 {
            INOTIFY_UID_WATCHES
                .lock()
                .uncharge(self.quota_host_uid, removed_count);
            FS_NOTIFY_ACTIVE_WATCHES.fetch_sub(removed_count, Ordering::Release);
        }
        if fired {
            let _ = self
                .rx_seq
                .fetch_update(Ordering::Release, Ordering::Relaxed, |v| {
                    Some(v.wrapping_add(1))
                });
            self.rx_wait.wake_one();
            wait_key::notify_wait_key(WaitKey::Inotify(self.id));
        }
        fired
    }

    /// Read one or more queued `inotify_event` records into caller's user buffer
    /// via `commit_fn`, pre-allocating the wire buffer before popping events and
    /// rolling back on EFAULT so no events are ever lost.
    pub fn read_with_commit<F>(&self, max_len: usize, commit_fn: F) -> Result<usize, SyscallError>
    where
        F: FnMut(&[u8]) -> Result<(), SyscallError>,
    {
        self.read_with_commit_mode(max_len, false, commit_fn)
    }

    /// A shared io-wq worker must never park on an empty event queue.
    /// Override blocking for this attempt only, preserving shared file flags.
    pub(crate) fn read_with_commit_mode<F>(
        &self,
        max_len: usize,
        nowait: bool,
        mut commit_fn: F,
    ) -> Result<usize, SyscallError>
    where
        F: FnMut(&[u8]) -> Result<(), SyscallError>,
    {
        if max_len < INOTIFY_EVENT_HDR_SIZE {
            return Err(SyscallError::EINVAL);
        }
        let capped_len = max_len.min(MAX_READ_WIRE_BYTES);
        let mut wire = AdmittedVec::try_zeroed(HeapClass::CoreProcess, capped_len)
            .map_err(|_| SyscallError::ENOMEM)?;
        let nonblock = nowait || self.is_nonblock();
        loop {
            let wait_epoch = self.rx_wait.wake_epoch();
            let mut drained: AdmittedVec<InotifyEvent> = AdmittedVec::new(HeapClass::CoreProcess);
            let mut total_bytes = 0usize;
            {
                let mut inner = self.inner.lock();
                if let Some(front) = inner.queue.events.front() {
                    let first_len = front.wire_len();
                    if max_len < first_len {
                        return Err(SyscallError::EINVAL);
                    }
                    if first_len > wire.len() {
                        drop(inner);
                        wire = AdmittedVec::try_zeroed(HeapClass::CoreProcess, first_len)
                            .map_err(|_| SyscallError::ENOMEM)?;
                        continue;
                    }
                    let budget = wire.len();
                    while let Some(ev) = inner.queue.events.front() {
                        let ev_len = ev.wire_len();
                        if total_bytes + ev_len > budget {
                            break;
                        }
                        if drained.try_reserve(1).is_err() {
                            if drained.is_empty() {
                                return Err(SyscallError::ENOMEM);
                            }
                            break;
                        }
                        if let Some(popped) = inner.queue.stage() {
                            let _ = drained.try_push(popped);
                            total_bytes += ev_len;
                        }
                    }
                } else if inner.closed {
                    return Ok(0);
                }
            }

            if total_bytes > 0 {
                let mut off = 0usize;
                for ev in drained.as_slice() {
                    off += ev.encode_into(&mut wire.as_mut_slice()[off..]);
                }
                if let Err(err) = commit_fn(&wire.as_slice()[..total_bytes]) {
                    // Roll back drained events to front of queue in original order.
                    let mut inner = self.inner.lock();
                    while let Some(ev) = drained.pop() {
                        inner.queue.restore(ev);
                    }
                    drop(inner);
                    self.rx_wait.wake_one();
                    wait_key::notify_wait_key(WaitKey::Inotify(self.id));
                    return Err(err);
                }
                let delivered_overflow = drained.iter().any(|event| event.mask == IN_Q_OVERFLOW);
                self.inner
                    .lock()
                    .queue
                    .commit(drained.len(), delivered_overflow);
                return Ok(total_bytes);
            }

            if nonblock {
                return Err(SyscallError::EAGAIN);
            }
            if let Some(pid) = crate::process::current_pid() {
                if crate::process::wait_should_abort(pid)
                    || crate::signal::has_deliverable_signal(pid)
                {
                    return Err(SyscallError::EINTR);
                }
            }
            let _ = self.rx_wait.wait_since(wait_epoch, None);
        }
    }
}

// ============================================================================
// 2. Fanotify Engine
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum FanotifyMarkKey {
    Inode { fs_id: u64, ino: u64 },
    Mount { mount_id: u64 },
    Filesystem { fs_id: u64 },
}

#[derive(Clone, Copy)]
struct FanotifyMark {
    mask: u64,
    ignored_mask: u64,
    surv_modify: bool,
}

#[derive(Clone)]
struct FanotifyEvent {
    mask: u64,
    pid: i32,
    fs_id: u64,
    ino: u64,
    /// Captured VFS target (`Arc<vfs::FanotifyObjectRef>`) for FD-reporting groups.
    object: Option<Arc<dyn Any + Send + Sync>>,
}

impl FanotifyEvent {
    #[inline]
    fn wire_len(&self, fid_mode: bool) -> usize {
        if fid_mode && self.mask != FAN_Q_OVERFLOW {
            FANOTIFY_FID_RECORD_SIZE
        } else {
            FANOTIFY_METADATA_SIZE
        }
    }

    fn encode_into(&self, dst: &mut [u8], fd: i32, fid_mode: bool) -> usize {
        let with_fid = fid_mode && self.mask != FAN_Q_OVERFLOW;
        let event_len = if with_fid {
            FANOTIFY_FID_RECORD_SIZE
        } else {
            FANOTIFY_METADATA_SIZE
        };
        debug_assert!(dst.len() >= event_len);
        dst[0..4].copy_from_slice(&(event_len as u32).to_ne_bytes());
        dst[4] = FANOTIFY_METADATA_VERSION;
        dst[5] = 0;
        dst[6..8].copy_from_slice(&(FANOTIFY_METADATA_SIZE as u16).to_ne_bytes());
        dst[8..16].copy_from_slice(&self.mask.to_ne_bytes());
        dst[16..20].copy_from_slice(&fd.to_ne_bytes());
        dst[20..24].copy_from_slice(&self.pid.to_ne_bytes());
        if with_fid {
            let fid = &mut dst[FANOTIFY_METADATA_SIZE..FANOTIFY_FID_RECORD_SIZE];
            fid.fill(0);
            // struct fanotify_event_info_header (4 bytes)
            fid[0] = FAN_EVENT_INFO_TYPE_FID;
            fid[1] = 0;
            fid[2..4].copy_from_slice(&(FANOTIFY_FID_INFO_SIZE as u16).to_ne_bytes());
            // __kernel_fsid_t (8 bytes: two i32 halves derived from unique fs_id)
            let fsid_lo = (self.fs_id & 0xffff_ffff) as u32;
            let fsid_hi = (self.fs_id >> 32) as u32;
            fid[4..8].copy_from_slice(&fsid_lo.to_ne_bytes());
            fid[8..12].copy_from_slice(&fsid_hi.to_ne_bytes());
            // struct file_handle: handle_bytes (u32), handle_type (i32), f_handle[8]
            fid[12..16].copy_from_slice(&8u32.to_ne_bytes());
            fid[16..20].copy_from_slice(&1i32.to_ne_bytes());
            fid[20..28].copy_from_slice(&self.ino.to_ne_bytes());
        }
        event_len
    }
}

struct FanotifyInner {
    marks: AdmittedMap<FanotifyMarkKey, FanotifyMark>,
    queue: NotificationQueue<FanotifyEvent>,
    closed: bool,
}

pub struct FanotifyInstance {
    pub id: u64,
    quota_host_uid: u32,
    pub flags: u32,
    pub event_f_flags: u32,
    /// True if created without `CAP_SYS_ADMIN` in root user_ns (unprivileged
    /// `FAN_CLASS_NOTIF | FAN_REPORT_FID` group). Restricts marks to inode-only.
    pub unprivileged: bool,
    nonblock: AtomicBool,
    refcount: AtomicUsize,
    rx_seq: AtomicU64,
    rx_wait: net::WaitQueue,
    inner: Mutex<FanotifyInner>,
    arc_charge: HeapCharge,
}

static NEXT_FANOTIFY_ID: AtomicU64 = AtomicU64::new(1);
static FANOTIFY_TABLE: RwLock<NotifyInstanceTable<FanotifyInstance>> =
    RwLock::new(NotifyInstanceTable::new());

pub fn create_fanotify(
    flags: u32,
    event_f_flags: u32,
    unprivileged: bool,
) -> Result<u64, SyscallError> {
    create_fanotify_for_host_uid(
        flags,
        event_f_flags,
        unprivileged,
        current_caller_host_uid(),
    )
}

pub(crate) fn create_fanotify_for_host_uid(
    flags: u32,
    event_f_flags: u32,
    unprivileged: bool,
    host_uid: u32,
) -> Result<u64, SyscallError> {
    if (flags & !FAN_VALID_INIT_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let class = flags & FAN_ALL_CLASS_BITS;
    if class != FAN_CLASS_NOTIF && class != FAN_CLASS_CONTENT && class != FAN_CLASS_PRE_CONTENT {
        return Err(SyscallError::EINVAL);
    }
    let id = next_id(&NEXT_FANOTIFY_ID)?;
    let bytes = arc_charge_bytes::<FanotifyInstance>().map_err(|_| SyscallError::ENOMEM)?;
    let charge = try_reserve_heap(HeapClass::CoreProcess, bytes)
        .map_err(|_| SyscallError::ENOMEM)?
        .commit()
        .map_err(|_| SyscallError::ENOMEM)?;
    let inst = Arc::try_new(FanotifyInstance {
        id,
        quota_host_uid: host_uid,
        flags,
        event_f_flags,
        unprivileged,
        nonblock: AtomicBool::new((flags & FAN_NONBLOCK) != 0),
        refcount: AtomicUsize::new(1),
        rx_seq: AtomicU64::new(0),
        rx_wait: net::WaitQueue::new(HeapClass::CoreProcess),
        inner: Mutex::new(FanotifyInner {
            marks: AdmittedMap::new(HeapClass::CoreProcess),
            queue: NotificationQueue::new(&charge)?,
            closed: false,
        }),
        arc_charge: charge,
    })
    .map_err(|_| SyscallError::ENOMEM)?;

    let mut table = FANOTIFY_TABLE.write();
    table.try_register(id, inst, host_uid, FANOTIFY_MAX_INSTANCES)?;
    Ok(id)
}

#[inline]
pub fn get_fanotify(id: u64) -> Option<Arc<FanotifyInstance>> {
    FANOTIFY_TABLE.read().instances.get(&id).cloned()
}

pub fn close_fanotify(id: u64) {
    let removed = FANOTIFY_TABLE
        .write()
        .unregister(id, |inst| inst.quota_host_uid);
    if let Some(inst) = removed {
        let removed_marks = {
            let mut inner = inst.inner.lock();
            inner.closed = true;
            let count = inner.marks.len();
            if count > 0 {
                let mut idx = FS_NOTIFY_INDEX.write();
                for (&key, _) in inner.marks.iter() {
                    idx.remove_fanotify(key, inst.id);
                }
            }
            inner.marks.clear();
            inner.queue.events.clear_retaining_capacity();
            count
        };
        if removed_marks > 0 {
            FANOTIFY_UID_MARKS
                .lock()
                .uncharge(inst.quota_host_uid, removed_marks);
            FS_NOTIFY_ACTIVE_WATCHES.fetch_sub(removed_marks, Ordering::Release);
        }
        let _ = inst
            .rx_seq
            .fetch_update(Ordering::Release, Ordering::Relaxed, |v| {
                Some(v.wrapping_add(1))
            });
        inst.rx_wait.wake_all();
        wait_key::notify_wait_key(WaitKey::Fanotify(id));
        crate::epoll::detach_watches_for_wait_key(WaitKey::Fanotify(id));
    }
}

impl FanotifyInstance {
    #[inline]
    pub fn is_fid_mode(&self) -> bool {
        (self.flags & (FAN_REPORT_FID_BIT | FAN_REPORT_DIR_FID_BIT | FAN_REPORT_NAME_BIT)) != 0
    }

    #[inline]
    pub fn increment_refcount(&self) {
        let _ = self
            .refcount
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1));
    }

    #[inline]
    pub fn decrement_refcount(&self) -> usize {
        self.refcount
            .fetch_sub(1, Ordering::AcqRel)
            .saturating_sub(1)
    }

    #[inline]
    pub fn is_nonblock(&self) -> bool {
        self.nonblock.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_nonblock(&self, nb: bool) {
        self.nonblock.store(nb, Ordering::Release);
    }

    #[inline]
    pub fn status_flags(&self) -> u32 {
        if self.is_nonblock() {
            O_NONBLOCK_FLAG
        } else {
            0
        }
    }

    pub fn poll_status(&self) -> PollStatus {
        let inner = self.inner.lock();
        PollStatus {
            readable: !inner.queue.events.is_empty(),
            writable: false,
            hup: inner.closed,
            err: false,
            rdhup: false,
        }
    }

    pub fn apply_mark(
        &self,
        flags: u32,
        mask: u64,
        fs_id: u64,
        mount_id: u64,
        ino: u64,
    ) -> Result<(), SyscallError> {
        let op = flags & (FAN_MARK_ADD | FAN_MARK_REMOVE | FAN_MARK_FLUSH);
        if op.count_ones() != 1 {
            return Err(SyscallError::EINVAL);
        }
        let is_mount = (flags & FAN_MARK_MOUNT) != 0;
        let is_fs = (flags & FAN_MARK_FILESYSTEM) != 0;
        if is_mount && is_fs {
            return Err(SyscallError::EINVAL);
        }
        if self.unprivileged && (is_mount || is_fs) {
            return Err(SyscallError::EPERM);
        }
        let is_ignored = (flags & (FAN_MARK_IGNORED_MASK | FAN_MARK_IGNORE)) != 0;
        let surv_modify = (flags & FAN_MARK_IGNORED_SURV_MODIFY) != 0;
        let key = if is_mount {
            FanotifyMarkKey::Mount { mount_id }
        } else if is_fs {
            FanotifyMarkKey::Filesystem { fs_id }
        } else {
            FanotifyMarkKey::Inode { fs_id, ino }
        };

        let mut inner = self.inner.lock();
        if inner.closed {
            return Err(SyscallError::EBADF);
        }

        if op == FAN_MARK_FLUSH {
            let mut removed = 0usize;
            let mut to_remove: AdmittedVec<FanotifyMarkKey> =
                AdmittedVec::new(HeapClass::CoreProcess);
            for (&k, _) in inner.marks.iter() {
                let matches_scope = if is_mount {
                    matches!(k, FanotifyMarkKey::Mount { .. })
                } else if is_fs {
                    matches!(k, FanotifyMarkKey::Filesystem { .. })
                } else {
                    matches!(k, FanotifyMarkKey::Inode { .. })
                };
                if matches_scope {
                    let _ = to_remove.try_push(k);
                }
            }
            if !to_remove.is_empty() {
                let mut idx = FS_NOTIFY_INDEX.write();
                for &k in to_remove.as_slice() {
                    if inner.marks.remove(&k).is_some() {
                        idx.remove_fanotify(k, self.id);
                        removed += 1;
                    }
                }
            }
            if removed > 0 {
                FANOTIFY_UID_MARKS
                    .lock()
                    .uncharge(self.quota_host_uid, removed);
                FS_NOTIFY_ACTIVE_WATCHES.fetch_sub(removed, Ordering::Release);
            }
            return Ok(());
        }

        if mask == 0 {
            return Err(SyscallError::EINVAL);
        }

        if op == FAN_MARK_ADD {
            if let Some(m) = inner.marks.get_mut(&key) {
                if is_ignored {
                    m.ignored_mask |= mask;
                    m.surv_modify |= surv_modify;
                } else {
                    m.mask |= mask;
                }
            } else {
                if inner.marks.len() >= FANOTIFY_MAX_MARKS {
                    return Err(SyscallError::ENOSPC);
                }
                let entry = if is_ignored {
                    FanotifyMark {
                        mask: 0,
                        ignored_mask: mask,
                        surv_modify,
                    }
                } else {
                    FanotifyMark {
                        mask,
                        ignored_mask: 0,
                        surv_modify: false,
                    }
                };
                FANOTIFY_UID_MARKS
                    .lock()
                    .try_charge(self.quota_host_uid, FANOTIFY_MAX_MARKS)?;
                if let Err(err) = FS_NOTIFY_INDEX.write().insert_fanotify(key, self.id) {
                    FANOTIFY_UID_MARKS.lock().uncharge(self.quota_host_uid, 1);
                    return Err(err);
                }
                if inner.marks.try_insert(key, entry).is_err() {
                    FS_NOTIFY_INDEX.write().remove_fanotify(key, self.id);
                    FANOTIFY_UID_MARKS.lock().uncharge(self.quota_host_uid, 1);
                    return Err(SyscallError::ENOMEM);
                }
                // lint-fetch-add: allow (bounded active mark count <= inotify/fanotify ceilings)
                FS_NOTIFY_ACTIVE_WATCHES.fetch_add(1, Ordering::Release);
            }
            return Ok(());
        }

        // FAN_MARK_REMOVE
        let mut remove_key = false;
        if let Some(m) = inner.marks.get_mut(&key) {
            if is_ignored {
                m.ignored_mask &= !mask;
            } else {
                m.mask &= !mask;
            }
            if m.mask == 0 && m.ignored_mask == 0 {
                remove_key = true;
            }
        } else {
            return Err(SyscallError::ENOENT);
        }
        if remove_key && inner.marks.remove(&key).is_some() {
            FS_NOTIFY_INDEX.write().remove_fanotify(key, self.id);
            FANOTIFY_UID_MARKS.lock().uncharge(self.quota_host_uid, 1);
            FS_NOTIFY_ACTIVE_WATCHES.fetch_sub(1, Ordering::Release);
        }
        Ok(())
    }

    fn retire_inode_marks(&self, fs_id: u64, ino: u64) {
        let key = FanotifyMarkKey::Inode { fs_id, ino };
        let removed = {
            let mut inner = self.inner.lock();
            if inner.closed || inner.marks.is_empty() {
                return;
            }
            if inner.marks.remove(&key).is_some() {
                FS_NOTIFY_INDEX.write().remove_fanotify(key, self.id);
                true
            } else {
                false
            }
        };
        if removed {
            FANOTIFY_UID_MARKS.lock().uncharge(self.quota_host_uid, 1);
            FS_NOTIFY_ACTIVE_WATCHES.fetch_sub(1, Ordering::Release);
        }
    }

    fn handle_fs_event(
        &self,
        fs_id: u64,
        mount_id: u64,
        target_ino: u64,
        fan_mask: u64,
        pid: i32,
        object: Option<&Arc<dyn Any + Send + Sync>>,
    ) -> bool {
        let mut fired = false;
        let fid_mode = self.is_fid_mode();
        {
            let mut inner = self.inner.lock();
            if inner.closed || inner.marks.is_empty() {
                return false;
            }
            let mut matched = false;
            let keys: [Option<FanotifyMarkKey>; 3] = [
                Some(FanotifyMarkKey::Inode {
                    fs_id,
                    ino: target_ino,
                }),
                (mount_id != 0).then_some(FanotifyMarkKey::Mount { mount_id }),
                Some(FanotifyMarkKey::Filesystem { fs_id }),
            ];
            for key in keys.into_iter().flatten() {
                if let Some(m) = inner.marks.get_mut(&key) {
                    if (fan_mask & FAN_MODIFY) != 0 && !m.surv_modify {
                        m.ignored_mask = 0;
                    }
                    let effective = m.mask & !m.ignored_mask;
                    if (effective & fan_mask) != 0 {
                        matched = true;
                        break;
                    }
                }
            }
            if matched {
                fired = inner.queue.publish(
                    &self.arc_charge,
                    FANOTIFY_MAX_EVENTS,
                    || {
                        Some(FanotifyEvent {
                            mask: fan_mask,
                            pid,
                            fs_id,
                            ino: target_ino,
                            object: if fid_mode { None } else { object.cloned() },
                        })
                    },
                    || FanotifyEvent {
                        mask: FAN_Q_OVERFLOW,
                        pid: 0,
                        fs_id: 0,
                        ino: 0,
                        object: None,
                    },
                );
            }
        }
        if fired {
            let _ = self
                .rx_seq
                .fetch_update(Ordering::Release, Ordering::Relaxed, |v| {
                    Some(v.wrapping_add(1))
                });
            self.rx_wait.wake_one();
            wait_key::notify_wait_key(WaitKey::Fanotify(self.id));
        }
        fired
    }

    pub fn read_with_commit<F>(&self, max_len: usize, commit_fn: F) -> Result<usize, SyscallError>
    where
        F: FnMut(&[u8]) -> Result<(), SyscallError>,
    {
        self.read_with_commit_mode(max_len, false, commit_fn)
    }

    /// A shared io-wq worker must never park on an empty event queue.
    /// Override blocking for this attempt only, preserving shared file flags.
    pub(crate) fn read_with_commit_mode<F>(
        &self,
        max_len: usize,
        nowait: bool,
        mut commit_fn: F,
    ) -> Result<usize, SyscallError>
    where
        F: FnMut(&[u8]) -> Result<(), SyscallError>,
    {
        if max_len < FANOTIFY_METADATA_SIZE {
            return Err(SyscallError::EINVAL);
        }
        let fid_mode = self.is_fid_mode();
        let capped_len = max_len.min(MAX_READ_WIRE_BYTES);
        let mut wire = AdmittedVec::try_zeroed(HeapClass::CoreProcess, capped_len)
            .map_err(|_| SyscallError::ENOMEM)?;
        let nonblock = nowait || self.is_nonblock();
        let cloexec = (self.event_f_flags & O_CLOEXEC_FLAG) != 0;
        loop {
            let wait_epoch = self.rx_wait.wake_epoch();
            let mut drained: AdmittedVec<FanotifyEvent> = AdmittedVec::new(HeapClass::CoreProcess);
            let mut total_bytes = 0usize;
            {
                let mut inner = self.inner.lock();
                if let Some(front) = inner.queue.events.front() {
                    let first_len = front.wire_len(fid_mode);
                    if max_len < first_len {
                        return Err(SyscallError::EINVAL);
                    }
                    let budget = wire.len();
                    while let Some(ev) = inner.queue.events.front() {
                        let ev_len = ev.wire_len(fid_mode);
                        if total_bytes + ev_len > budget || drained.len() >= 64 {
                            break;
                        }
                        if drained.try_reserve(1).is_err() {
                            if drained.is_empty() {
                                return Err(SyscallError::ENOMEM);
                            }
                            break;
                        }
                        if let Some(popped) = inner.queue.stage() {
                            let _ = drained.try_push(popped);
                            total_bytes += ev_len;
                        }
                    }
                } else if inner.closed {
                    return Ok(0);
                }
            }

            if !drained.is_empty() {
                // For FD-reporting groups, reserve FD slots and materialize
                // non-notifying read-only FileDescriptors BEFORE copying out.
                // Reservations auto-cancel on Drop if `commit_fn` fails.
                let mut staged_fds: AdmittedVec<
                    Option<(FdPublicationReservation, FileDescriptor)>,
                > = AdmittedVec::new(HeapClass::CoreProcess);
                let mut ready_count = 0usize;
                let mut first_err: Option<SyscallError> = None;

                if !fid_mode {
                    let proc_opt = current_pid().and_then(get_process);
                    let cb_opt = get_vfs_xattr_notify_callbacks().ok();
                    for ev in drained.as_slice() {
                        if staged_fds.try_reserve(1).is_err() {
                            first_err = Some(SyscallError::ENOMEM);
                            break;
                        }
                        if ev.mask == FAN_Q_OVERFLOW {
                            let _ = staged_fds.try_push(None);
                            ready_count += 1;
                            continue;
                        }
                        if let (Some(ref obj), Some(proc_arc), Some(cb)) =
                            (ev.object.as_ref(), proc_opt.as_ref(), cb_opt)
                        {
                            let reservation = match FdPublicationReservation::try_new(
                                Arc::clone(proc_arc),
                                cloexec,
                            ) {
                                Ok(r) => r,
                                Err(e) => {
                                    first_err = Some(e);
                                    break;
                                }
                            };
                            let desc = match (cb.open_fanotify_fd)(obj, self.event_f_flags) {
                                Ok(d) => d,
                                Err(e) => {
                                    drop(reservation);
                                    first_err = Some(e);
                                    break;
                                }
                            };
                            let _ = staged_fds.try_push(Some((reservation, desc)));
                            ready_count += 1;
                        } else {
                            let _ = staged_fds.try_push(None);
                            ready_count += 1;
                        }
                    }
                    if ready_count == 0 {
                        let mut inner = self.inner.lock();
                        while let Some(ev) = drained.pop() {
                            inner.queue.restore(ev);
                        }
                        drop(inner);
                        self.rx_wait.wake_one();
                        wait_key::notify_wait_key(WaitKey::Fanotify(self.id));
                        return Err(first_err.unwrap_or(SyscallError::EMFILE));
                    }
                    // If later events couldn't open FDs (e.g. EMFILE), push the
                    // un-opened tail back to the front of the queue and deliver
                    // the prefix we successfully prepared.
                    if ready_count < drained.len() {
                        let mut inner = self.inner.lock();
                        while drained.len() > ready_count {
                            if let Some(ev) = drained.pop() {
                                inner.queue.restore(ev);
                            }
                        }
                        drop(inner);
                        self.rx_wait.wake_one();
                        wait_key::notify_wait_key(WaitKey::Fanotify(self.id));
                    }
                } else {
                    ready_count = drained.len();
                }

                let mut off = 0usize;
                for i in 0..ready_count {
                    let ev = &drained.as_slice()[i];
                    let fd = if fid_mode {
                        FAN_NOFD
                    } else {
                        staged_fds
                            .as_slice()
                            .get(i)
                            .and_then(|s| s.as_ref())
                            .map(|(r, _)| r.fd())
                            .unwrap_or(FAN_NOFD)
                    };
                    off += ev.encode_into(&mut wire.as_mut_slice()[off..], fd, fid_mode);
                }

                if let Err(err) = commit_fn(&wire.as_slice()[..off]) {
                    drop(staged_fds);
                    let mut inner = self.inner.lock();
                    while let Some(ev) = drained.pop() {
                        inner.queue.restore(ev);
                    }
                    drop(inner);
                    self.rx_wait.wake_one();
                    wait_key::notify_wait_key(WaitKey::Fanotify(self.id));
                    return Err(err);
                }

                let delivered_overflow = drained.iter().any(|event| event.mask == FAN_Q_OVERFLOW);
                self.inner
                    .lock()
                    .queue
                    .commit(drained.len(), delivered_overflow);
                // Copyout succeeded: publish all reserved FDs into the process.
                while let Some(entry) = staged_fds.pop() {
                    if let Some((reservation, desc)) = entry {
                        let _ = reservation.install(desc);
                    }
                }
                return Ok(off);
            }

            if nonblock {
                return Err(SyscallError::EAGAIN);
            }
            if let Some(pid) = crate::process::current_pid() {
                if crate::process::wait_should_abort(pid)
                    || crate::signal::has_deliverable_signal(pid)
                {
                    return Err(SyscallError::EINTR);
                }
            }
            let _ = self.rx_wait.wait_since(wait_epoch, None);
        }
    }
}

// ============================================================================
// 3. Global VFS Event Fan-Out (Zero Overhead When Idle)
// ============================================================================

/// Broadcast a VFS filesystem event to any matching inotify watches and fanotify marks.
///
/// Fast path: single `Relaxed` atomic load returns immediately when no watches or
/// marks exist anywhere in the system.
#[inline]
pub fn emit_vfs_event(
    fs_id: u64,
    target_ino: u64,
    parent_ino: Option<u64>,
    in_mask: u32,
    cookie: u32,
    name: Option<&str>,
) {
    if FS_NOTIFY_ACTIVE_WATCHES.load(Ordering::Relaxed) == 0 {
        return;
    }
    emit_vfs_event_slow(
        fs_id, 0, target_ino, parent_ino, in_mask, cookie, name, None,
    );
}

/// Broadcast a VFS filesystem event carrying both `mount_id` (to distinguish
/// `FAN_MARK_MOUNT` from `FAN_MARK_FILESYSTEM` across bind mounts) and an
/// optional opaque target handle for FD-reporting fanotify groups.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn emit_vfs_event_with_object(
    fs_id: u64,
    mount_id: u64,
    target_ino: u64,
    parent_ino: Option<u64>,
    in_mask: u32,
    cookie: u32,
    name: Option<&str>,
    object: Option<Arc<dyn Any + Send + Sync>>,
) {
    if FS_NOTIFY_ACTIVE_WATCHES.load(Ordering::Relaxed) == 0 {
        return;
    }
    emit_vfs_event_slow(
        fs_id,
        mount_id,
        target_ino,
        parent_ino,
        in_mask,
        cookie,
        name,
        object.as_ref(),
    );
}

/// Retire all inotify watches (emitting `IN_DELETE_SELF` if requested followed
/// by `IN_IGNORED`) and inode-scoped fanotify marks when an inode is reclaimed.
#[inline]
pub fn notify_inode_destroyed(fs_id: u64, ino: u64) {
    if FS_NOTIFY_ACTIVE_WATCHES.load(Ordering::Relaxed) == 0 {
        return;
    }
    notify_inode_destroyed_slow(fs_id, ino);
}

#[inline(never)]
fn notify_inode_destroyed_slow(fs_id: u64, ino: u64) {
    let mut inotify_ids = MatchedIdList::new();
    let mut fanotify_ids = MatchedIdList::new();
    {
        let idx = FS_NOTIFY_INDEX.read();
        idx.collect_inotify_ids(fs_id, ino, &mut inotify_ids);
        idx.collect_fanotify_inode_ids(fs_id, ino, &mut fanotify_ids);
    }

    if !inotify_ids.is_empty() {
        let mut inotify_targets: AdmittedVec<Arc<InotifyInstance>> =
            AdmittedVec::new(HeapClass::CoreProcess);
        {
            let table = INOTIFY_TABLE.read();
            inotify_ids.for_each(|id| {
                if let Some(inst) = table.instances.get(&id) {
                    let _ = inotify_targets.try_push(Arc::clone(inst));
                }
            });
        }
        for inst in inotify_targets.as_slice() {
            let _ = inst.retire_inode_watches(fs_id, ino);
        }
    }

    if !fanotify_ids.is_empty() {
        let mut fanotify_targets: AdmittedVec<Arc<FanotifyInstance>> =
            AdmittedVec::new(HeapClass::CoreProcess);
        {
            let table = FANOTIFY_TABLE.read();
            fanotify_ids.for_each(|id| {
                if let Some(inst) = table.instances.get(&id) {
                    let _ = fanotify_targets.try_push(Arc::clone(inst));
                }
            });
        }
        for inst in fanotify_targets.as_slice() {
            inst.retire_inode_marks(fs_id, ino);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn emit_vfs_event_slow(
    fs_id: u64,
    mount_id: u64,
    target_ino: u64,
    parent_ino: Option<u64>,
    in_mask: u32,
    cookie: u32,
    name: Option<&str>,
    object: Option<&Arc<dyn Any + Send + Sync>>,
) {
    let fan_mask = (in_mask & IN_ALL_EVENTS) as u64;
    let mut inotify_ids = MatchedIdList::new();
    let mut fanotify_ids = MatchedIdList::new();
    {
        let idx = FS_NOTIFY_INDEX.read();
        idx.collect_inotify_ids(fs_id, target_ino, &mut inotify_ids);
        if let Some(p_ino) = parent_ino {
            if p_ino != target_ino {
                idx.collect_inotify_ids(fs_id, p_ino, &mut inotify_ids);
            }
        }
        if fan_mask != 0 {
            idx.collect_fanotify_event_ids(fs_id, mount_id, target_ino, &mut fanotify_ids);
        }
    }

    if !inotify_ids.is_empty() {
        let mut inotify_targets: AdmittedVec<Arc<InotifyInstance>> =
            AdmittedVec::new(HeapClass::CoreProcess);
        {
            let table = INOTIFY_TABLE.read();
            inotify_ids.for_each(|id| {
                if let Some(inst) = table.instances.get(&id) {
                    let _ = inotify_targets.try_push(Arc::clone(inst));
                }
            });
        }
        for inst in inotify_targets.as_slice() {
            let _ = inst.handle_fs_event(fs_id, target_ino, parent_ino, in_mask, cookie, name);
        }
    }

    if !fanotify_ids.is_empty() {
        let mut fanotify_targets: AdmittedVec<Arc<FanotifyInstance>> =
            AdmittedVec::new(HeapClass::CoreProcess);
        {
            let table = FANOTIFY_TABLE.read();
            fanotify_ids.for_each(|id| {
                if let Some(inst) = table.instances.get(&id) {
                    let _ = fanotify_targets.try_push(Arc::clone(inst));
                }
            });
        }
        let pid = crate::process::current_pid().unwrap_or(0) as i32;
        for inst in fanotify_targets.as_slice() {
            let _ = inst.handle_fs_event(fs_id, mount_id, target_ino, fan_mask, pid, object);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression test for #444 (`kc-fs-syscalls-3`): per-host-UID inotify and
    /// fanotify instance quotas (with root reserve and unmapped userns isolation)
    /// plus cross-instance per-UID watch/mark accounting and clean uncharge.
    #[test]
    fn fs_notify_per_uid_instance_and_watch_quotas_and_root_reserve() {
        // 1) Pure instance quota boundaries at default limit (1024).
        let limit = INOTIFY_MAX_INSTANCES;
        let per_uid = instance_per_uid_cap(limit);
        let reserve = instance_root_reserve(limit);
        assert_eq!(per_uid, 256);
        assert_eq!(reserve, 128);
        assert_eq!(
            check_instance_quota(per_uid - 1, per_uid - 1, limit, 1000),
            Ok(())
        );
        assert_eq!(
            check_instance_quota(per_uid, per_uid, limit, 1000),
            Err(SyscallError::EMFILE)
        );
        // Unmapped userns sentinel UID (`u32::MAX`) is enforced as non-root.
        assert_eq!(
            check_instance_quota(per_uid, per_uid, limit, u32::MAX),
            Err(SyscallError::EMFILE)
        );
        // Sibling UID can still allocate when UID 1000 is saturated.
        assert_eq!(check_instance_quota(per_uid, 0, limit, 1001), Ok(()));
        // Root reserve blocks unprivileged UIDs while host root (UID 0) succeeds.
        let unpriv_ceiling = limit - reserve;
        assert_eq!(
            check_instance_quota(unpriv_ceiling - 1, 0, limit, 1002),
            Ok(())
        );
        assert_eq!(
            check_instance_quota(unpriv_ceiling, 0, limit, 1002),
            Err(SyscallError::EMFILE)
        );
        assert_eq!(check_instance_quota(unpriv_ceiling, 0, limit, 0), Ok(()));
        assert_eq!(
            check_instance_quota(limit, limit, limit, 0),
            Err(SyscallError::EMFILE)
        );

        // 2) Pure per-UID watch/mark quota boundaries.
        assert_eq!(
            check_uid_watch_quota(INOTIFY_MAX_WATCHES - 1, INOTIFY_MAX_WATCHES, 1000),
            Ok(())
        );
        assert_eq!(
            check_uid_watch_quota(INOTIFY_MAX_WATCHES, INOTIFY_MAX_WATCHES, 1000),
            Err(SyscallError::ENOSPC)
        );
        assert_eq!(
            check_uid_watch_quota(INOTIFY_MAX_WATCHES, INOTIFY_MAX_WATCHES, u32::MAX),
            Err(SyscallError::ENOSPC)
        );
        assert_eq!(
            check_uid_watch_quota(INOTIFY_MAX_WATCHES, INOTIFY_MAX_WATCHES, 0),
            Ok(())
        );

        // 3) Live end-to-end UID instance & watch/mark accounting across lifecycle.
        let uid_a = 51_001;
        let uid_b = 51_002;
        let in_a1 = create_inotify_for_host_uid(IN_NONBLOCK, uid_a).expect("in_a1");
        let in_a2 = create_inotify_for_host_uid(IN_NONBLOCK, uid_a).expect("in_a2");
        let in_b1 = create_inotify_for_host_uid(IN_NONBLOCK, uid_b).expect("in_b1");
        assert_eq!(INOTIFY_TABLE.read().uid_count(uid_a), 2);
        assert_eq!(INOTIFY_TABLE.read().uid_count(uid_b), 1);

        let inst_a1 = get_inotify(in_a1).expect("get in_a1");
        let inst_a2 = get_inotify(in_a2).expect("get in_a2");
        let wd1 = inst_a1.add_watch(7001, 101, IN_MODIFY).expect("wd1");
        let wd1_dup = inst_a1
            .add_watch(7001, 101, IN_ATTRIB | IN_MASK_ADD)
            .expect("wd1_dup");
        assert_eq!(wd1, wd1_dup);
        let wd2 = inst_a2
            .add_watch(7001, 102, IN_MODIFY | IN_ONESHOT)
            .expect("wd2");
        assert_eq!(INOTIFY_UID_WATCHES.lock().count(uid_a), 2);

        // Oneshot delivery uncharges watch automatically.
        emit_vfs_event(7001, 102, None, IN_MODIFY, 0, None);
        assert_eq!(INOTIFY_UID_WATCHES.lock().count(uid_a), 1);
        assert_eq!(inst_a2.rm_watch(wd2), Err(SyscallError::EINVAL));

        // rm_watch uncharges cleanly.
        inst_a1.rm_watch(wd1).expect("rm wd1");
        assert_eq!(INOTIFY_UID_WATCHES.lock().count(uid_a), 0);

        // Closing instance with live watch uncharges cleanly.
        let _ = inst_a1.add_watch(7001, 103, IN_MODIFY).expect("wd3");
        assert_eq!(INOTIFY_UID_WATCHES.lock().count(uid_a), 1);
        drop(inst_a1);
        drop(inst_a2);
        close_inotify(in_a1);
        close_inotify(in_a2);
        close_inotify(in_b1);
        assert_eq!(INOTIFY_TABLE.read().uid_count(uid_a), 0);
        assert_eq!(INOTIFY_TABLE.read().uid_count(uid_b), 0);
        assert_eq!(INOTIFY_UID_WATCHES.lock().count(uid_a), 0);

        // Fanotify instance + mark lifecycle accounting.
        let fan_a = create_fanotify_for_host_uid(
            FAN_CLASS_NOTIF | FAN_REPORT_FID_BIT | FAN_NONBLOCK,
            0,
            true,
            uid_a,
        )
        .expect("fan_a");
        let fan_b = create_fanotify_for_host_uid(
            FAN_CLASS_NOTIF | FAN_REPORT_FID_BIT | FAN_NONBLOCK,
            0,
            true,
            uid_b,
        )
        .expect("fan_b");
        assert_eq!(FANOTIFY_TABLE.read().uid_count(uid_a), 1);
        assert_eq!(FANOTIFY_TABLE.read().uid_count(uid_b), 1);
        let fan_inst_a = get_fanotify(fan_a).expect("get fan_a");
        fan_inst_a
            .apply_mark(FAN_MARK_ADD, FAN_MODIFY, 7002, 0, 201)
            .expect("mark 201");
        fan_inst_a
            .apply_mark(FAN_MARK_ADD, FAN_ACCESS, 7002, 0, 202)
            .expect("mark 202");
        assert_eq!(FANOTIFY_UID_MARKS.lock().count(uid_a), 2);
        fan_inst_a
            .apply_mark(FAN_MARK_FLUSH, 0, 0, 0, 0)
            .expect("flush marks");
        assert_eq!(FANOTIFY_UID_MARKS.lock().count(uid_a), 0);

        fan_inst_a
            .apply_mark(FAN_MARK_ADD, FAN_MODIFY, 7002, 0, 203)
            .expect("mark 203");
        assert_eq!(FANOTIFY_UID_MARKS.lock().count(uid_a), 1);
        drop(fan_inst_a);
        close_fanotify(fan_a);
        close_fanotify(fan_b);
        assert_eq!(FANOTIFY_TABLE.read().uid_count(uid_a), 0);
        assert_eq!(FANOTIFY_TABLE.read().uid_count(uid_b), 0);
        assert_eq!(FANOTIFY_UID_MARKS.lock().count(uid_a), 0);
    }

    /// Regression test for #444 (`kc-fs-syscalls-2`): global `(fs_id, ino)` /
    /// `mount_id` / `fs_id` watch index routes VFS events and inode destruction
    /// strictly to subscribed groups without touching unrelated groups.
    #[test]
    fn fs_notify_indexed_delivery_skips_unrelated_groups() {
        let uid = 51_010;
        let in_watched_id = create_inotify_for_host_uid(IN_NONBLOCK, uid).expect("in_watched");
        let in_unrelated_id = create_inotify_for_host_uid(IN_NONBLOCK, uid).expect("in_unrelated");
        let fan_watched_id = create_fanotify_for_host_uid(
            FAN_CLASS_NOTIF | FAN_REPORT_FID_BIT | FAN_NONBLOCK,
            0,
            false,
            uid,
        )
        .expect("fan_watched");
        let fan_unrelated_id = create_fanotify_for_host_uid(
            FAN_CLASS_NOTIF | FAN_REPORT_FID_BIT | FAN_NONBLOCK,
            0,
            false,
            uid,
        )
        .expect("fan_unrelated");

        let in_watched = get_inotify(in_watched_id).expect("in_watched");
        let in_unrelated = get_inotify(in_unrelated_id).expect("in_unrelated");
        let fan_watched = get_fanotify(fan_watched_id).expect("fan_watched");
        let fan_unrelated = get_fanotify(fan_unrelated_id).expect("fan_unrelated");

        let fs_id = 88_001u64;
        let watched_ino = 10u64;
        let unrelated_ino = 20u64;
        let _ = in_watched
            .add_watch(fs_id, watched_ino, IN_MODIFY | IN_DELETE_SELF)
            .expect("watch target");
        let _ = in_unrelated
            .add_watch(fs_id, unrelated_ino, IN_MODIFY)
            .expect("watch unrelated");
        fan_watched
            .apply_mark(FAN_MARK_ADD, FAN_MODIFY, fs_id, 0, watched_ino)
            .expect("fan mark target");
        fan_unrelated
            .apply_mark(FAN_MARK_ADD, FAN_MODIFY, fs_id, 0, unrelated_ino)
            .expect("fan mark unrelated");

        // Hold BOTH unrelated group inner locks on the current thread while
        // emitting events and destroying `watched_ino`. If delivery scanned all
        // global notify instances, attempting to re-lock either unrelated group
        // would deadlock immediately.
        {
            let _hold_in = in_unrelated.inner.lock();
            let _hold_fan = fan_unrelated.inner.lock();

            // Completely unwatched inode: zero instances touched.
            emit_vfs_event_with_object(fs_id, 55, 999, Some(998), IN_MODIFY, 0, Some("x"), None);
            // Watched inode: only `in_watched` & `fan_watched` touched.
            emit_vfs_event_with_object(fs_id, 55, watched_ino, None, IN_MODIFY, 0, None, None);
            // Inode destruction: retires only `watched_ino` watches/marks.
            notify_inode_destroyed(fs_id, watched_ino);
        }

        // Verify `in_watched` received IN_MODIFY, IN_DELETE_SELF, IN_IGNORED.
        let mut got_in_masks = [0u32; 4];
        let mut got_in_count = 0usize;
        let _ = in_watched
            .read_with_commit(256, |buf| {
                let mut off = 0usize;
                while off + INOTIFY_EVENT_HDR_SIZE <= buf.len() && got_in_count < 4 {
                    let mask = u32::from_ne_bytes(buf[off + 4..off + 8].try_into().unwrap());
                    let name_len =
                        u32::from_ne_bytes(buf[off + 12..off + 16].try_into().unwrap()) as usize;
                    got_in_masks[got_in_count] = mask;
                    got_in_count += 1;
                    off += INOTIFY_EVENT_HDR_SIZE + name_len;
                }
                Ok(())
            })
            .expect("read in_watched");
        assert_eq!(got_in_count, 3);
        assert_eq!(got_in_masks[0], IN_MODIFY);
        assert_eq!(got_in_masks[1], IN_DELETE_SELF);
        assert_eq!(got_in_masks[2], IN_IGNORED);

        // Verify `fan_watched` received FAN_MODIFY and its inode mark was retired.
        let mut got_fan_mask = 0u64;
        let _ = fan_watched
            .read_with_commit(256, |buf| {
                assert!(buf.len() >= FANOTIFY_FID_RECORD_SIZE);
                got_fan_mask = u64::from_ne_bytes(buf[8..16].try_into().unwrap());
                Ok(())
            })
            .expect("read fan_watched");
        assert_eq!(got_fan_mask, FAN_MODIFY);
        assert!(fan_watched.inner.lock().marks.is_empty());

        drop(in_watched);
        drop(in_unrelated);
        drop(fan_watched);
        drop(fan_unrelated);
        close_inotify(in_watched_id);
        close_inotify(in_unrelated_id);
        close_fanotify(fan_watched_id);
        close_fanotify(fan_unrelated_id);
        assert_eq!(INOTIFY_UID_WATCHES.lock().count(uid), 0);
        assert_eq!(FANOTIFY_UID_MARKS.lock().count(uid), 0);
    }
}
