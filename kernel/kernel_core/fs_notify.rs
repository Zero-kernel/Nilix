//! Wave 6: Linux-compatible `inotify(7)` and `fanotify(7)` core engines.
//!
//! Integrates with Nilix's unified [`WaitKey`] notification hub so `poll(2)`,
//! `select(2)`, `epoll_wait(2)`, and blocking `read(2)` all wake with
//! event-driven latency and zero overhead when no watches/marks are active.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use mm::{
    arc_charge_bytes, try_reserve_heap, AdmittedDeque, AdmittedMap, AdmittedString, AdmittedVec,
    HeapCharge, HeapClass,
};
use spin::{Mutex, RwLock};

use crate::poll::PollStatus;
use crate::syscall::SyscallError;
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

/// DoS caps (matching `event_fd.rs`).
pub const INOTIFY_MAX_INSTANCES: usize = 128;
pub const INOTIFY_MAX_WATCHES: usize = 256;
pub const INOTIFY_MAX_EVENTS: usize = 1024;
pub const FANOTIFY_MAX_INSTANCES: usize = 128;
pub const FANOTIFY_MAX_MARKS: usize = 256;
pub const FANOTIFY_MAX_EVENTS: usize = 1024;

const O_NONBLOCK_FLAG: u32 = 0o4000;

/// Global count of active inotify watches + fanotify marks.
/// Checked with a single `Relaxed` load in `emit_vfs_event` so normal VFS
/// operations incur zero lock overhead when no watches are active.
static FS_NOTIFY_ACTIVE_WATCHES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn next_id(counter: &AtomicU64) -> Result<u64, SyscallError> {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
        .map_err(|_| SyscallError::ENOMEM)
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

struct InotifyInner {
    next_wd: i32,
    watches: AdmittedMap<i32, InotifyWatch>,
    queue: AdmittedDeque<InotifyEvent>,
    overflowed: bool,
    closed: bool,
}

pub struct InotifyInstance {
    pub id: u64,
    nonblock: AtomicBool,
    refcount: AtomicUsize,
    rx_seq: AtomicU64,
    rx_wait: net::WaitQueue,
    inner: Mutex<InotifyInner>,
    _arc_charge: HeapCharge,
}

static NEXT_INOTIFY_ID: AtomicU64 = AtomicU64::new(1);
static INOTIFY_TABLE: RwLock<AdmittedMap<u64, Arc<InotifyInstance>>> =
    RwLock::new(AdmittedMap::new(HeapClass::CoreProcess));

pub fn create_inotify(flags: u32) -> Result<u64, SyscallError> {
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
        nonblock: AtomicBool::new((flags & IN_NONBLOCK) != 0),
        refcount: AtomicUsize::new(1),
        rx_seq: AtomicU64::new(0),
        rx_wait: net::WaitQueue::new(HeapClass::CoreProcess),
        inner: Mutex::new(InotifyInner {
            next_wd: 1,
            watches: AdmittedMap::new(HeapClass::CoreProcess),
            queue: AdmittedDeque::new(HeapClass::CoreProcess),
            overflowed: false,
            closed: false,
        }),
        _arc_charge: charge,
    })
    .map_err(|_| SyscallError::ENOMEM)?;

    let mut table = INOTIFY_TABLE.write();
    if table.len() >= INOTIFY_MAX_INSTANCES {
        return Err(SyscallError::EMFILE);
    }
    table
        .try_insert(id, inst)
        .map_err(|_| SyscallError::ENOMEM)?;
    Ok(id)
}

#[inline]
pub fn get_inotify(id: u64) -> Option<Arc<InotifyInstance>> {
    INOTIFY_TABLE.read().get(&id).cloned()
}

pub fn close_inotify(id: u64) {
    let removed = INOTIFY_TABLE.write().remove(&id);
    if let Some(inst) = removed {
        let removed_watches = {
            let mut inner = inst.inner.lock();
            inner.closed = true;
            let count = inner.watches.len();
            inner.watches.clear();
            inner.queue.clear_retaining_capacity();
            count
        };
        if removed_watches > 0 {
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
            readable: !inner.queue.is_empty(),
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
        let existing_wd = inner
            .watches
            .iter()
            .find_map(|(&wd, w)| (w.fs_id == fs_id && w.ino == ino).then_some(wd));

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

        if inner.watches.len() >= INOTIFY_MAX_WATCHES {
            return Err(SyscallError::ENOSPC);
        }
        let wd = inner.next_wd;
        inner.next_wd = wd.checked_add(1).ok_or(SyscallError::ENOSPC)?;
        inner
            .watches
            .try_insert(
                wd,
                InotifyWatch {
                    fs_id,
                    ino,
                    mask: effective_mask,
                },
            )
            .map_err(|_| SyscallError::ENOMEM)?;
        // lint-fetch-add: allow (bounded active watch count <= 128*256)
        FS_NOTIFY_ACTIVE_WATCHES.fetch_add(1, Ordering::Release);
        Ok(wd)
    }

    pub fn rm_watch(&self, wd: i32) -> Result<(), SyscallError> {
        if wd <= 0 {
            return Err(SyscallError::EINVAL);
        }
        let wake = {
            let mut inner = self.inner.lock();
            if inner.watches.remove(&wd).is_none() {
                return Err(SyscallError::EINVAL);
            }
            FS_NOTIFY_ACTIVE_WATCHES.fetch_sub(1, Ordering::Release);
            Self::push_event_locked(&mut inner, wd, IN_IGNORED, 0, None);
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
        inner: &mut InotifyInner,
        wd: i32,
        mask: u32,
        cookie: u32,
        name: Option<&str>,
    ) {
        if inner.queue.len() >= INOTIFY_MAX_EVENTS {
            if !inner.overflowed {
                inner.overflowed = true;
                let _ = inner.queue.try_push_back(InotifyEvent {
                    wd: -1,
                    mask: IN_Q_OVERFLOW,
                    cookie: 0,
                    name: None,
                });
            }
            return;
        }
        let name_str = match name {
            Some(s) if !s.is_empty() => {
                AdmittedString::try_from_str(HeapClass::CoreProcess, s).ok()
            }
            _ => None,
        };
        let _ = inner.queue.try_push_back(InotifyEvent {
            wd,
            mask,
            cookie,
            name: name_str,
        });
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
            let mut matches: [(i32, bool, bool); 16] = [(0, false, false); 16];
            let mut match_cnt = 0usize;
            for (&wd, w) in inner.watches.iter() {
                if w.fs_id != fs_id {
                    continue;
                }
                let is_self = w.ino == target_ino;
                let is_parent = parent_ino == Some(w.ino);
                if (is_self || is_parent) && (w.mask & mask & IN_ALL_EVENTS) != 0 {
                    if match_cnt < matches.len() {
                        matches[match_cnt] = (wd, is_parent, (w.mask & IN_ONESHOT) != 0);
                        match_cnt += 1;
                    }
                }
            }
            for &(wd, is_parent, oneshot) in matches.iter().take(match_cnt) {
                let ev_name = if is_parent { name } else { None };
                Self::push_event_locked(&mut inner, wd, mask, cookie, ev_name);
                fired = true;
                if oneshot {
                    if inner.watches.remove(&wd).is_some() {
                        removed_oneshot += 1;
                        Self::push_event_locked(&mut inner, wd, IN_IGNORED, 0, None);
                    }
                }
            }
        }
        if removed_oneshot > 0 {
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

    /// Read one or more queued `inotify_event` records into caller's user buffer
    /// via `commit_fn`, with EFAULT rollback so no events are lost.
    pub fn read_with_commit<F>(
        &self,
        max_len: usize,
        mut commit_fn: F,
    ) -> Result<usize, SyscallError>
    where
        F: FnMut(&[u8]) -> Result<(), SyscallError>,
    {
        if max_len < INOTIFY_EVENT_HDR_SIZE {
            return Err(SyscallError::EINVAL);
        }
        let nonblock = self.is_nonblock();
        loop {
            let wait_epoch = self.rx_wait.wake_epoch();
            let mut drained: AdmittedVec<InotifyEvent> = AdmittedVec::new(HeapClass::CoreProcess);
            let mut total_bytes = 0usize;
            {
                let mut inner = self.inner.lock();
                if let Some(front) = inner.queue.front() {
                    let first_len = front.wire_len();
                    if max_len < first_len {
                        return Err(SyscallError::EINVAL);
                    }
                    while let Some(ev) = inner.queue.front() {
                        let ev_len = ev.wire_len();
                        if total_bytes + ev_len > max_len {
                            break;
                        }
                        if drained.try_reserve(1).is_err() {
                            break;
                        }
                        if let Some(popped) = inner.queue.pop_front_retaining_capacity() {
                            let _ = drained.try_push(popped);
                            total_bytes += ev_len;
                        }
                    }
                    if inner.queue.is_empty() {
                        inner.overflowed = false;
                    }
                } else if inner.closed {
                    return Ok(0);
                }
            }

            if total_bytes > 0 {
                let mut wire = AdmittedVec::try_zeroed(HeapClass::CoreProcess, total_bytes)
                    .map_err(|_| SyscallError::ENOMEM)?;
                let mut off = 0usize;
                for ev in drained.as_slice() {
                    off += ev.encode_into(&mut wire.as_mut_slice()[off..]);
                }
                if let Err(err) = commit_fn(wire.as_slice()) {
                    // Roll back drained events to front of queue in original order.
                    let mut inner = self.inner.lock();
                    while let Some(ev) = drained.pop() {
                        let _ = inner.queue.try_push_front(ev);
                    }
                    return Err(err);
                }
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
struct FanotifyMarkKey {
    fs_id: u64,
    /// `0` for mount/filesystem-wide marks; target `ino` for inode marks.
    ino: u64,
}

#[derive(Clone, Copy)]
struct FanotifyMark {
    mask: u64,
    ignored_mask: u64,
    surv_modify: bool,
}

#[derive(Clone, Copy)]
struct FanotifyEvent {
    mask: u64,
    pid: i32,
}

impl FanotifyEvent {
    fn encode(&self) -> [u8; FANOTIFY_METADATA_SIZE] {
        let mut buf = [0u8; FANOTIFY_METADATA_SIZE];
        buf[0..4].copy_from_slice(&(FANOTIFY_METADATA_SIZE as u32).to_ne_bytes());
        buf[4] = FANOTIFY_METADATA_VERSION;
        buf[5] = 0;
        buf[6..8].copy_from_slice(&(FANOTIFY_METADATA_SIZE as u16).to_ne_bytes());
        buf[8..16].copy_from_slice(&self.mask.to_ne_bytes());
        buf[16..20].copy_from_slice(&FAN_NOFD.to_ne_bytes());
        buf[20..24].copy_from_slice(&self.pid.to_ne_bytes());
        buf
    }
}

struct FanotifyInner {
    marks: AdmittedMap<FanotifyMarkKey, FanotifyMark>,
    queue: AdmittedDeque<FanotifyEvent>,
    overflowed: bool,
    closed: bool,
}

pub struct FanotifyInstance {
    pub id: u64,
    pub flags: u32,
    pub event_f_flags: u32,
    nonblock: AtomicBool,
    refcount: AtomicUsize,
    rx_seq: AtomicU64,
    rx_wait: net::WaitQueue,
    inner: Mutex<FanotifyInner>,
    _arc_charge: HeapCharge,
}

static NEXT_FANOTIFY_ID: AtomicU64 = AtomicU64::new(1);
static FANOTIFY_TABLE: RwLock<AdmittedMap<u64, Arc<FanotifyInstance>>> =
    RwLock::new(AdmittedMap::new(HeapClass::CoreProcess));

pub fn create_fanotify(flags: u32, event_f_flags: u32) -> Result<u64, SyscallError> {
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
        flags,
        event_f_flags,
        nonblock: AtomicBool::new((flags & FAN_NONBLOCK) != 0),
        refcount: AtomicUsize::new(1),
        rx_seq: AtomicU64::new(0),
        rx_wait: net::WaitQueue::new(HeapClass::CoreProcess),
        inner: Mutex::new(FanotifyInner {
            marks: AdmittedMap::new(HeapClass::CoreProcess),
            queue: AdmittedDeque::new(HeapClass::CoreProcess),
            overflowed: false,
            closed: false,
        }),
        _arc_charge: charge,
    })
    .map_err(|_| SyscallError::ENOMEM)?;

    let mut table = FANOTIFY_TABLE.write();
    if table.len() >= FANOTIFY_MAX_INSTANCES {
        return Err(SyscallError::EMFILE);
    }
    table
        .try_insert(id, inst)
        .map_err(|_| SyscallError::ENOMEM)?;
    Ok(id)
}

#[inline]
pub fn get_fanotify(id: u64) -> Option<Arc<FanotifyInstance>> {
    FANOTIFY_TABLE.read().get(&id).cloned()
}

pub fn close_fanotify(id: u64) {
    let removed = FANOTIFY_TABLE.write().remove(&id);
    if let Some(inst) = removed {
        let removed_marks = {
            let mut inner = inst.inner.lock();
            inner.closed = true;
            let count = inner.marks.len();
            inner.marks.clear();
            inner.queue.clear_retaining_capacity();
            count
        };
        if removed_marks > 0 {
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
            readable: !inner.queue.is_empty(),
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
        ino: u64,
    ) -> Result<(), SyscallError> {
        let op = flags & (FAN_MARK_ADD | FAN_MARK_REMOVE | FAN_MARK_FLUSH);
        if op.count_ones() != 1 {
            return Err(SyscallError::EINVAL);
        }
        let is_mount_or_fs = (flags & (FAN_MARK_MOUNT | FAN_MARK_FILESYSTEM)) != 0;
        let is_ignored = (flags & (FAN_MARK_IGNORED_MASK | FAN_MARK_IGNORE)) != 0;
        let surv_modify = (flags & FAN_MARK_IGNORED_SURV_MODIFY) != 0;
        let key = FanotifyMarkKey {
            fs_id,
            ino: if is_mount_or_fs { 0 } else { ino },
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
                if is_mount_or_fs {
                    if k.ino == 0 {
                        let _ = to_remove.try_push(k);
                    }
                } else if k.ino != 0 {
                    let _ = to_remove.try_push(k);
                }
            }
            for &k in to_remove.as_slice() {
                if inner.marks.remove(&k).is_some() {
                    removed += 1;
                }
            }
            if removed > 0 {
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
                inner
                    .marks
                    .try_insert(key, entry)
                    .map_err(|_| SyscallError::ENOMEM)?;
                // lint-fetch-add: allow (bounded active mark count <= 128*256)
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
            FS_NOTIFY_ACTIVE_WATCHES.fetch_sub(1, Ordering::Release);
        }
        Ok(())
    }

    fn handle_fs_event(&self, fs_id: u64, target_ino: u64, fan_mask: u64, pid: i32) -> bool {
        let mut fired = false;
        {
            let mut inner = self.inner.lock();
            if inner.closed || inner.marks.is_empty() {
                return false;
            }
            let mut matched = false;
            let keys = [
                FanotifyMarkKey {
                    fs_id,
                    ino: target_ino,
                },
                FanotifyMarkKey { fs_id, ino: 0 },
            ];
            for key in keys {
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
                if inner.queue.len() >= FANOTIFY_MAX_EVENTS {
                    if !inner.overflowed {
                        inner.overflowed = true;
                        let _ = inner.queue.try_push_back(FanotifyEvent {
                            mask: FAN_Q_OVERFLOW,
                            pid: 0,
                        });
                        fired = true;
                    }
                } else if inner
                    .queue
                    .try_push_back(FanotifyEvent {
                        mask: fan_mask,
                        pid,
                    })
                    .is_ok()
                {
                    fired = true;
                }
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

    pub fn read_with_commit<F>(
        &self,
        max_len: usize,
        mut commit_fn: F,
    ) -> Result<usize, SyscallError>
    where
        F: FnMut(&[u8]) -> Result<(), SyscallError>,
    {
        if max_len < FANOTIFY_METADATA_SIZE {
            return Err(SyscallError::EINVAL);
        }
        let max_records = (max_len / FANOTIFY_METADATA_SIZE).min(64);
        let nonblock = self.is_nonblock();
        loop {
            let wait_epoch = self.rx_wait.wake_epoch();
            let mut drained: AdmittedVec<FanotifyEvent> = AdmittedVec::new(HeapClass::CoreProcess);
            {
                let mut inner = self.inner.lock();
                while drained.len() < max_records {
                    if let Some(ev) = inner.queue.pop_front_retaining_capacity() {
                        if drained.try_push(ev).is_err() {
                            let _ = inner.queue.try_push_front(ev);
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if inner.queue.is_empty() {
                    inner.overflowed = false;
                }
                if drained.is_empty() && inner.closed {
                    return Ok(0);
                }
            }

            if !drained.is_empty() {
                let total = drained.len() * FANOTIFY_METADATA_SIZE;
                let mut wire = AdmittedVec::try_zeroed(HeapClass::CoreProcess, total)
                    .map_err(|_| SyscallError::ENOMEM)?;
                for (i, ev) in drained.as_slice().iter().enumerate() {
                    let off = i * FANOTIFY_METADATA_SIZE;
                    wire.as_mut_slice()[off..off + FANOTIFY_METADATA_SIZE]
                        .copy_from_slice(&ev.encode());
                }
                if let Err(err) = commit_fn(wire.as_slice()) {
                    let mut inner = self.inner.lock();
                    while let Some(ev) = drained.pop() {
                        let _ = inner.queue.try_push_front(ev);
                    }
                    return Err(err);
                }
                return Ok(total);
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
    emit_vfs_event_slow(fs_id, target_ino, parent_ino, in_mask, cookie, name);
}

#[inline(never)]
fn emit_vfs_event_slow(
    fs_id: u64,
    target_ino: u64,
    parent_ino: Option<u64>,
    in_mask: u32,
    cookie: u32,
    name: Option<&str>,
) {
    // Snapshot Arcs under read locks, then deliver outside the global tables.
    let mut inotify_targets: AdmittedVec<Arc<InotifyInstance>> =
        AdmittedVec::new(HeapClass::CoreProcess);
    {
        let table = INOTIFY_TABLE.read();
        for (_, inst) in table.iter() {
            if inotify_targets.try_push(Arc::clone(inst)).is_err() {
                break;
            }
        }
    }
    for inst in inotify_targets.as_slice() {
        let _ = inst.handle_fs_event(fs_id, target_ino, parent_ino, in_mask, cookie, name);
    }

    let fan_mask = (in_mask & IN_ALL_EVENTS) as u64;
    if fan_mask != 0 {
        let mut fanotify_targets: AdmittedVec<Arc<FanotifyInstance>> =
            AdmittedVec::new(HeapClass::CoreProcess);
        {
            let table = FANOTIFY_TABLE.read();
            for (_, inst) in table.iter() {
                if fanotify_targets.try_push(Arc::clone(inst)).is_err() {
                    break;
                }
            }
        }
        let pid = crate::process::current_pid().unwrap_or(0) as i32;
        for inst in fanotify_targets.as_slice() {
            let _ = inst.handle_fs_event(fs_id, target_ino, fan_mask, pid);
        }
    }
}
