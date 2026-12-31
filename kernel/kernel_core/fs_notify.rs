//! Linux-compatible `inotify(7)` and `fanotify(7)` core engines.
//!
//! Integrates with Nilix's unified [`WaitKey`] notification hub so `poll(2)`,
//! `select(2)`, `epoll_wait(2)`, and blocking `read(2)` all wake with
//! event-driven latency and zero overhead when no watches/marks are active.

use crate::resource_owner::{current_effective_host_principal, resolve_process_host_euid};
use alloc::sync::Arc;
use core::any::Any;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use mm::resource_ledger::{
    LedgerError, LedgerGuard, OwnerKey, QuotaPolicy, ResourceClass, ResourceLedger,
    ResourcePrincipal,
};
use mm::{
    arc_charge_bytes, try_reserve_heap, AdmittedDeque, AdmittedMap, AdmittedString, AdmittedVec,
    HeapCharge, HeapClass,
};
use spin::{Mutex, RwLock};

use crate::pid_namespace::{pid_in_namespace, PidNamespaceArc, MAX_PID_NS_LEVEL};
use crate::poll::PollStatus;
use crate::process::{
    current_pid, get_process, try_get_process_bounded, try_lock_process_bounded, FileDescriptor,
    ProcessArc, ProcessId,
};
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
pub const FAN_REPORT_TID_BIT: u32 = 0x0000_0100;
pub const FAN_REPORT_FID_BIT: u32 = 0x0000_0200;
pub const FAN_REPORT_DIR_FID_BIT: u32 = 0x0000_0400;
pub const FAN_REPORT_NAME_BIT: u32 = 0x0000_0800;
pub const FAN_REPORT_TID: u32 = FAN_REPORT_TID_BIT;
pub const FAN_REPORT_FID: u32 = FAN_REPORT_FID_BIT;
/// Linux `FANOTIFY_ADMIN_INIT_FLAGS`: flags that require `CAP_SYS_ADMIN` in
/// the initial user namespace.
pub const FAN_ADMIN_INIT_FLAGS: u32 = FAN_UNLIMITED_QUEUE
    | FAN_UNLIMITED_MARKS
    | FAN_ENABLE_AUDIT
    | FAN_REPORT_TID_BIT
    | FAN_REPORT_PIDFD;
/// Linux `FANOTIFY_INIT_ALL_EVENT_F_FLAGS` (`O_ACCMODE | O_APPEND | O_NONBLOCK |
/// O_DSYNC | O_LARGEFILE | O_NOATIME | O_CLOEXEC | O_SYNC`).
pub const FAN_VALID_EVENT_F_FLAGS: u32 =
    0o3 | 0o2000 | 0o4000 | 0o10000 | 0o100_000 | 0o1_000_000 | 0o2_000_000 | 0o4_010_000;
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

const _: () = {
    assert!(FAN_REPORT_PIDFD == 0x0000_0080);
    assert!(FAN_REPORT_TID == 0x0000_0100);
    assert!(FAN_REPORT_FID == 0x0000_0200);
    assert!(FAN_REPORT_DIR_FID_BIT == 0x0000_0400);
    assert!(FAN_REPORT_NAME_BIT == 0x0000_0800);
};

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
///
/// Serializes against `INOTIFY_INSTANCE_LEDGER` so concurrent limit reductions
/// are strictly linearized with in-flight instance quota reservations.
pub fn set_inotify_max_user_instances(val: usize) -> Result<(), SyscallError> {
    if val == 0 || val > INOTIFY_MAX_INSTANCES_CEILING {
        return Err(SyscallError::EINVAL);
    }
    INOTIFY_INSTANCE_LEDGER.with_lock(|| {
        SYSCTL_INOTIFY_MAX_INSTANCES.store(val, Ordering::Release);
    });
    Ok(())
}

/// Live value of `/proc/sys/fs/inotify/max_user_watches`.
#[inline]
pub fn inotify_max_user_watches() -> usize {
    SYSCTL_INOTIFY_MAX_WATCHES.load(Ordering::Acquire)
}

/// Update `/proc/sys/fs/inotify/max_user_watches` (root-checked by procfs).
///
/// Serializes against `INOTIFY_WATCH_LEDGER` so concurrent limit reductions
/// are strictly linearized with in-flight watch quota reservations.
pub fn set_inotify_max_user_watches(val: usize) -> Result<(), SyscallError> {
    if val == 0 || val > INOTIFY_MAX_WATCHES_CEILING {
        return Err(SyscallError::EINVAL);
    }
    INOTIFY_WATCH_LEDGER.with_lock(|| {
        SYSCTL_INOTIFY_MAX_WATCHES.store(val, Ordering::Release);
    });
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
fn instance_quota_policy(global_limit: usize) -> QuotaPolicy {
    QuotaPolicy::global_with_root_reserve(
        global_limit as u64,
        instance_root_reserve(global_limit) as u64,
        instance_per_uid_cap(global_limit) as u64,
    )
}

#[inline]
fn map_notify_instance_err(err: LedgerError) -> SyscallError {
    match err {
        LedgerError::OutOfMemory => SyscallError::ENOMEM,
        _ => SyscallError::EMFILE,
    }
}

#[inline]
fn map_notify_watch_err(err: LedgerError) -> SyscallError {
    match err {
        LedgerError::OutOfMemory => SyscallError::ENOMEM,
        _ => SyscallError::ENOSPC,
    }
}

#[inline]
fn check_instance_quota(
    total: usize,
    uid_count: usize,
    global_limit: usize,
    host_uid: u32,
) -> Result<(), SyscallError> {
    let principal = ResourcePrincipal::effective_host_uid(host_uid, true);
    ResourceLedger::check_policy_only(
        total as u64,
        uid_count as u64,
        principal,
        1,
        instance_quota_policy(global_limit),
    )
    .map_err(map_notify_instance_err)
}

#[inline]
fn check_uid_watch_quota(
    uid_count: usize,
    per_uid_limit: usize,
    host_uid: u32,
) -> Result<(), SyscallError> {
    let principal = ResourcePrincipal::effective_host_uid(host_uid, true);
    ResourceLedger::check_policy_only(
        0,
        uid_count as u64,
        principal,
        1,
        QuotaPolicy::per_owner_only(per_uid_limit as u64, true),
    )
    .map_err(map_notify_watch_err)
}

struct RegisteredNotifyInstance<T> {
    inst: Arc<T>,
    _quota: LedgerGuard<'static>,
}

/// Global registry table enforcing a global cap, per-unprivileged-host-UID
/// 1/4 share, and initial-`user_ns` root reserve via S7 [`ResourceLedger`] (#444, #685).
struct NotifyInstanceTable<T> {
    instances: AdmittedMap<u64, RegisteredNotifyInstance<T>>,
    ledger: &'static ResourceLedger,
}

impl<T> NotifyInstanceTable<T> {
    const fn new(ledger: &'static ResourceLedger) -> Self {
        Self {
            instances: AdmittedMap::new(HeapClass::CoreProcess),
            ledger,
        }
    }

    #[cfg(test)]
    fn uid_count(&self, host_uid: u32) -> usize {
        self.ledger.owner_used(OwnerKey::EffectiveHostUid(host_uid)) as usize
    }

    fn try_register(
        &mut self,
        id: u64,
        inst: Arc<T>,
        reserve_quota: impl FnOnce() -> Result<LedgerGuard<'static>, SyscallError>,
    ) -> Result<
        Option<mm::admitted::RetiredAdmittedMapCapacity<u64, RegisteredNotifyInstance<T>>>,
        SyscallError,
    > {
        let prepared = self
            .instances
            .prepare_capacity_for(1)
            .map_err(|_| SyscallError::ENOMEM)?;
        let quota = reserve_quota()?;
        let retired = if let Some(p) = prepared {
            Some(
                self.instances
                    .install_prepared_deferred(p)
                    .map_err(|_| SyscallError::ENOMEM)?,
            )
        } else {
            None
        };
        self.instances
            .insert_unique_reserved(
                id,
                RegisteredNotifyInstance {
                    inst,
                    _quota: quota,
                },
            )
            .map_err(|_| SyscallError::ENOMEM)?;
        Ok(retired)
    }

    fn unregister(&mut self, id: u64) -> Option<Arc<T>> {
        self.instances.remove(&id).map(|entry| entry.inst)
    }
}

/// Shared S7 ledgers for `inotify`/`fanotify` instances and cross-instance watches/marks.
static INOTIFY_INSTANCE_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::InotifyInstance, HeapClass::CoreProcess);
static FANOTIFY_INSTANCE_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::FanotifyInstance, HeapClass::CoreProcess);
static INOTIFY_WATCH_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::InotifyWatch, HeapClass::CoreProcess);
static FANOTIFY_MARK_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::FanotifyMark, HeapClass::CoreProcess);

#[cfg(test)]
fn inotify_uid_watch_count(host_uid: u32) -> usize {
    INOTIFY_WATCH_LEDGER.owner_used(OwnerKey::EffectiveHostUid(host_uid)) as usize
}

#[cfg(test)]
fn fanotify_uid_mark_count(host_uid: u32) -> usize {
    FANOTIFY_MARK_LEDGER.owner_used(OwnerKey::EffectiveHostUid(host_uid)) as usize
}

/// Leaf-lock global watch/mark index keyed by `(target, instance_id)` so VFS
/// event delivery and inode teardown only touch instances actually watching the
/// affected `(fs_id, ino)`, `mount_id`, or `fs_id` (#444).
///
/// Lock order: `InotifyInstance::inner` / `FanotifyInstance::inner` ->
/// `FS_NOTIFY_INDEX` (pure leaf lock; NEVER acquires any table or instance lock).
enum PreparedFanotifyIndex {
    None,
    Inode(mm::PreparedAdmittedMapCapacity<(u64, u64, u64), ()>),
    Mount(mm::PreparedAdmittedMapCapacity<(u64, u64), ()>),
    Fs(mm::PreparedAdmittedMapCapacity<(u64, u64), ()>),
}

enum RetiredFanotifyIndex {
    None,
    Inode(mm::RetiredAdmittedMapCapacity<(u64, u64, u64), ()>),
    Mount(mm::RetiredAdmittedMapCapacity<(u64, u64), ()>),
    Fs(mm::RetiredAdmittedMapCapacity<(u64, u64), ()>),
}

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

    fn prepare_inotify(
        &self,
    ) -> Result<Option<mm::PreparedAdmittedMapCapacity<(u64, u64, u64), ()>>, SyscallError> {
        self.inotify_by_inode
            .prepare_capacity_for(1)
            .map_err(|_| SyscallError::ENOMEM)
    }

    fn publish_inotify(
        &mut self,
        fs_id: u64,
        ino: u64,
        id: u64,
        prepared: Option<mm::PreparedAdmittedMapCapacity<(u64, u64, u64), ()>>,
    ) -> Option<mm::RetiredAdmittedMapCapacity<(u64, u64, u64), ()>> {
        let retired =
            prepared.and_then(|p| self.inotify_by_inode.install_prepared_deferred(p).ok());
        let _ = self
            .inotify_by_inode
            .insert_unique_reserved((fs_id, ino, id), ());
        retired
    }

    fn remove_inotify(&mut self, fs_id: u64, ino: u64, id: u64) {
        let _ = self.inotify_by_inode.remove(&(fs_id, ino, id));
    }

    fn prepare_fanotify(
        &self,
        key: FanotifyMarkKey,
    ) -> Result<PreparedFanotifyIndex, SyscallError> {
        match key {
            FanotifyMarkKey::Inode { .. } => self
                .fanotify_by_inode
                .prepare_capacity_for(1)
                .map(|p| p.map_or(PreparedFanotifyIndex::None, PreparedFanotifyIndex::Inode)),
            FanotifyMarkKey::Mount { .. } => self
                .fanotify_by_mount
                .prepare_capacity_for(1)
                .map(|p| p.map_or(PreparedFanotifyIndex::None, PreparedFanotifyIndex::Mount)),
            FanotifyMarkKey::Filesystem { .. } => self
                .fanotify_by_fs
                .prepare_capacity_for(1)
                .map(|p| p.map_or(PreparedFanotifyIndex::None, PreparedFanotifyIndex::Fs)),
        }
        .map_err(|_| SyscallError::ENOMEM)
    }

    fn publish_fanotify(
        &mut self,
        key: FanotifyMarkKey,
        id: u64,
        prepared: PreparedFanotifyIndex,
    ) -> RetiredFanotifyIndex {
        match (key, prepared) {
            (FanotifyMarkKey::Inode { fs_id, ino }, PreparedFanotifyIndex::Inode(p)) => {
                let retired = self
                    .fanotify_by_inode
                    .install_prepared_deferred(p)
                    .ok()
                    .map_or(RetiredFanotifyIndex::None, RetiredFanotifyIndex::Inode);
                let _ = self
                    .fanotify_by_inode
                    .insert_unique_reserved((fs_id, ino, id), ());
                retired
            }
            (FanotifyMarkKey::Inode { fs_id, ino }, _) => {
                let _ = self
                    .fanotify_by_inode
                    .insert_unique_reserved((fs_id, ino, id), ());
                RetiredFanotifyIndex::None
            }
            (FanotifyMarkKey::Mount { mount_id }, PreparedFanotifyIndex::Mount(p)) => {
                let retired = self
                    .fanotify_by_mount
                    .install_prepared_deferred(p)
                    .ok()
                    .map_or(RetiredFanotifyIndex::None, RetiredFanotifyIndex::Mount);
                let _ = self
                    .fanotify_by_mount
                    .insert_unique_reserved((mount_id, id), ());
                retired
            }
            (FanotifyMarkKey::Mount { mount_id }, _) => {
                let _ = self
                    .fanotify_by_mount
                    .insert_unique_reserved((mount_id, id), ());
                RetiredFanotifyIndex::None
            }
            (FanotifyMarkKey::Filesystem { fs_id }, PreparedFanotifyIndex::Fs(p)) => {
                let retired = self
                    .fanotify_by_fs
                    .install_prepared_deferred(p)
                    .ok()
                    .map_or(RetiredFanotifyIndex::None, RetiredFanotifyIndex::Fs);
                let _ = self.fanotify_by_fs.insert_unique_reserved((fs_id, id), ());
                retired
            }
            (FanotifyMarkKey::Filesystem { fs_id }, _) => {
                let _ = self.fanotify_by_fs.insert_unique_reserved((fs_id, id), ());
                RetiredFanotifyIndex::None
            }
        }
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

    fn max_inotify_id(&self, fs_id: u64, target_ino: u64, parent_ino: Option<u64>) -> Option<u64> {
        if self.inotify_by_inode.is_empty() {
            return None;
        }
        let mut max_id = self
            .inotify_by_inode
            .range((fs_id, target_ino, 0)..=(fs_id, target_ino, u64::MAX))
            .next_back()
            .map(|(&(_, _, id), _)| id);
        if let Some(p_ino) = parent_ino {
            if p_ino != target_ino {
                if let Some((&(_, _, id), _)) = self
                    .inotify_by_inode
                    .range((fs_id, p_ino, 0)..=(fs_id, p_ino, u64::MAX))
                    .next_back()
                {
                    max_id = Some(max_id.map_or(id, |cur| cur.max(id)));
                }
            }
        }
        max_id
    }

    fn collect_inotify_chunk(
        &self,
        fs_id: u64,
        target_ino: u64,
        parent_ino: Option<u64>,
        cursor: u64,
        max_id: u64,
        out: &mut [u64; DISPATCH_CHUNK],
    ) -> usize {
        if self.inotify_by_inode.is_empty() || cursor > max_id {
            return 0;
        }
        let mut it_a = self
            .inotify_by_inode
            .range((fs_id, target_ino, cursor)..=(fs_id, target_ino, max_id))
            .map(|(&(_, _, id), _)| id)
            .peekable();
        let mut it_b = parent_ino.filter(|&p| p != target_ino).map(|p_ino| {
            self.inotify_by_inode
                .range((fs_id, p_ino, cursor)..=(fs_id, p_ino, max_id))
                .map(|(&(_, _, id), _)| id)
                .peekable()
        });
        let mut n = 0usize;
        while n < out.len() {
            let next_a = it_a.peek().copied();
            let next_b = it_b.as_mut().and_then(|it| it.peek().copied());
            let pick = match (next_a, next_b) {
                (Some(a), Some(b)) => a.min(b),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => break,
            };
            if next_a == Some(pick) {
                let _ = it_a.next();
            }
            if next_b == Some(pick) {
                if let Some(ref mut it) = it_b {
                    let _ = it.next();
                }
            }
            out[n] = pick;
            n += 1;
        }
        n
    }

    fn max_fanotify_id(
        &self,
        fs_id: u64,
        mount_id: u64,
        ino: u64,
        include_mount_and_fs: bool,
    ) -> Option<u64> {
        let mut max_id = if self.fanotify_by_inode.is_empty() {
            None
        } else {
            self.fanotify_by_inode
                .range((fs_id, ino, 0)..=(fs_id, ino, u64::MAX))
                .next_back()
                .map(|(&(_, _, id), _)| id)
        };
        if include_mount_and_fs {
            if mount_id != 0 && !self.fanotify_by_mount.is_empty() {
                if let Some((&(_, id), _)) = self
                    .fanotify_by_mount
                    .range((mount_id, 0)..=(mount_id, u64::MAX))
                    .next_back()
                {
                    max_id = Some(max_id.map_or(id, |cur| cur.max(id)));
                }
            }
            if !self.fanotify_by_fs.is_empty() {
                if let Some((&(_, id), _)) = self
                    .fanotify_by_fs
                    .range((fs_id, 0)..=(fs_id, u64::MAX))
                    .next_back()
                {
                    max_id = Some(max_id.map_or(id, |cur| cur.max(id)));
                }
            }
        }
        max_id
    }

    fn collect_fanotify_chunk(
        &self,
        fs_id: u64,
        mount_id: u64,
        ino: u64,
        include_mount_and_fs: bool,
        cursor: u64,
        max_id: u64,
        out: &mut [u64; DISPATCH_CHUNK],
    ) -> usize {
        if cursor > max_id {
            return 0;
        }
        let mut it_ino = (!self.fanotify_by_inode.is_empty()).then(|| {
            self.fanotify_by_inode
                .range((fs_id, ino, cursor)..=(fs_id, ino, max_id))
                .map(|(&(_, _, id), _)| id)
                .peekable()
        });
        let mut it_mnt = (include_mount_and_fs
            && mount_id != 0
            && !self.fanotify_by_mount.is_empty())
        .then(|| {
            self.fanotify_by_mount
                .range((mount_id, cursor)..=(mount_id, max_id))
                .map(|(&(_, id), _)| id)
                .peekable()
        });
        let mut it_fs = (include_mount_and_fs && !self.fanotify_by_fs.is_empty()).then(|| {
            self.fanotify_by_fs
                .range((fs_id, cursor)..=(fs_id, max_id))
                .map(|(&(_, id), _)| id)
                .peekable()
        });
        let mut n = 0usize;
        while n < out.len() {
            let a = it_ino.as_mut().and_then(|it| it.peek().copied());
            let b = it_mnt.as_mut().and_then(|it| it.peek().copied());
            let c = it_fs.as_mut().and_then(|it| it.peek().copied());
            let mut pick = None;
            for v in [a, b, c].into_iter().flatten() {
                pick = Some(pick.map_or(v, |cur: u64| cur.min(v)));
            }
            let Some(pick) = pick else {
                break;
            };
            if a == Some(pick) {
                if let Some(ref mut it) = it_ino {
                    let _ = it.next();
                }
            }
            if b == Some(pick) {
                if let Some(ref mut it) = it_mnt {
                    let _ = it.next();
                }
            }
            if c == Some(pick) {
                if let Some(ref mut it) = it_fs {
                    let _ = it.next();
                }
            }
            out[n] = pick;
            n += 1;
        }
        n
    }
}

static FS_NOTIFY_INDEX: RwLock<FsNotifyIndex> = RwLock::new(FsNotifyIndex::new());

/// Stack-backed chunk size for zero-allocation VFS event delivery and inode
/// watch/mark teardown (common case `<= 16` watchers completes in one pass).
const DISPATCH_CHUNK: usize = 16;

/// Visit every inotify instance currently watching `(fs_id, target_ino)` or
/// `(fs_id, parent_ino)` (deduplicated, strictly bounded by `max_id`, zero heap
/// allocation so OOM can never silently drop events or leak watches on teardown).
fn for_each_inotify_target(
    fs_id: u64,
    target_ino: u64,
    parent_ino: Option<u64>,
    mut f: impl FnMut(&InotifyInstance),
) {
    let mut ids = [0u64; DISPATCH_CHUNK];
    let (max_id, mut count) = {
        let idx = FS_NOTIFY_INDEX.read();
        let Some(max_id) = idx.max_inotify_id(fs_id, target_ino, parent_ino) else {
            return;
        };
        let count = idx.collect_inotify_chunk(fs_id, target_ino, parent_ino, 0, max_id, &mut ids);
        (max_id, count)
    };

    while count > 0 {
        let mut targets: [Option<Arc<InotifyInstance>>; DISPATCH_CHUNK] =
            core::array::from_fn(|_| None);
        let mut target_len = 0usize;
        {
            let table = INOTIFY_TABLE.read();
            for &id in &ids[..count] {
                if let Some(entry) = table.instances.get(&id) {
                    targets[target_len] = Some(Arc::clone(&entry.inst));
                    target_len += 1;
                }
            }
        }
        for inst in targets.iter().take(target_len).flatten() {
            f(inst);
        }
        let last_id = ids[count - 1];
        if count < DISPATCH_CHUNK || last_id >= max_id {
            break;
        }
        let Some(next_cursor) = last_id.checked_add(1) else {
            break;
        };
        count = FS_NOTIFY_INDEX.read().collect_inotify_chunk(
            fs_id,
            target_ino,
            parent_ino,
            next_cursor,
            max_id,
            &mut ids,
        );
    }
}

/// Visit every fanotify instance currently marking `(fs_id, ino)` (and optionally
/// `mount_id` / `fs_id`), deduplicated, strictly bounded by `max_id`, and with
/// zero heap allocation so OOM never silently drops events or leaks marks.
fn for_each_fanotify_target(
    fs_id: u64,
    mount_id: u64,
    ino: u64,
    include_mount_and_fs: bool,
    mut f: impl FnMut(&FanotifyInstance),
) {
    let mut ids = [0u64; DISPATCH_CHUNK];
    let (max_id, mut count) = {
        let idx = FS_NOTIFY_INDEX.read();
        let Some(max_id) = idx.max_fanotify_id(fs_id, mount_id, ino, include_mount_and_fs) else {
            return;
        };
        let count = idx.collect_fanotify_chunk(
            fs_id,
            mount_id,
            ino,
            include_mount_and_fs,
            0,
            max_id,
            &mut ids,
        );
        (max_id, count)
    };

    while count > 0 {
        let mut targets: [Option<Arc<FanotifyInstance>>; DISPATCH_CHUNK] =
            core::array::from_fn(|_| None);
        let mut target_len = 0usize;
        {
            let table = FANOTIFY_TABLE.read();
            for &id in &ids[..count] {
                if let Some(entry) = table.instances.get(&id) {
                    targets[target_len] = Some(Arc::clone(&entry.inst));
                    target_len += 1;
                }
            }
        }
        for inst in targets.iter().take(target_len).flatten() {
            f(inst);
        }
        let last_id = ids[count - 1];
        if count < DISPATCH_CHUNK || last_id >= max_id {
            break;
        }
        let Some(next_cursor) = last_id.checked_add(1) else {
            break;
        };
        count = FS_NOTIFY_INDEX.read().collect_fanotify_chunk(
            fs_id,
            mount_id,
            ino,
            include_mount_and_fs,
            next_cursor,
            max_id,
            &mut ids,
        );
    }
}

// ============================================================================
// 1. Inotify Engine
// ============================================================================

struct InotifyWatch {
    fs_id: u64,
    ino: u64,
    mask: u32,
    _quota: LedgerGuard<'static>,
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
    quota_principal: ResourcePrincipal,
    nonblock: AtomicBool,
    refcount: AtomicUsize,
    rx_seq: AtomicU64,
    rx_wait: net::WaitQueue,
    inner: Mutex<InotifyInner>,
    arc_charge: HeapCharge,
}

static NEXT_INOTIFY_ID: AtomicU64 = AtomicU64::new(1);
static INOTIFY_TABLE: RwLock<NotifyInstanceTable<InotifyInstance>> =
    RwLock::new(NotifyInstanceTable::new(&INOTIFY_INSTANCE_LEDGER));

pub fn create_inotify(flags: u32) -> Result<u64, SyscallError> {
    create_inotify_for_principal(flags, current_effective_host_principal())
}

pub(crate) fn create_inotify_for_host_uid(flags: u32, host_uid: u32) -> Result<u64, SyscallError> {
    create_inotify_for_principal(flags, ResourcePrincipal::effective_host_uid(host_uid, true))
}

pub(crate) fn create_inotify_for_principal(
    flags: u32,
    principal: ResourcePrincipal,
) -> Result<u64, SyscallError> {
    if (flags & !IN_VALID_INIT_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    INOTIFY_INSTANCE_LEDGER
        .check_reserve_with(principal, 1, || {
            instance_quota_policy(inotify_max_user_instances())
        })
        .map_err(map_notify_instance_err)?;
    let id = next_id(&NEXT_INOTIFY_ID)?;
    let bytes = arc_charge_bytes::<InotifyInstance>().map_err(|_| SyscallError::ENOMEM)?;
    let charge = try_reserve_heap(HeapClass::CoreProcess, bytes)
        .map_err(|_| SyscallError::ENOMEM)?
        .commit()
        .map_err(|_| SyscallError::ENOMEM)?;
    let inst = Arc::try_new(InotifyInstance {
        id,
        quota_principal: principal,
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

    let retired = {
        let mut table = INOTIFY_TABLE.write();
        table.try_register(id, inst, || {
            INOTIFY_INSTANCE_LEDGER
                .try_reserve_with(principal, 1, || {
                    instance_quota_policy(inotify_max_user_instances())
                })
                .map_err(map_notify_instance_err)
        })?
    };
    drop(retired);
    Ok(id)
}

#[inline]
pub fn get_inotify(id: u64) -> Option<Arc<InotifyInstance>> {
    INOTIFY_TABLE
        .read()
        .instances
        .get(&id)
        .map(|entry| Arc::clone(&entry.inst))
}

pub fn close_inotify(id: u64) {
    let removed = INOTIFY_TABLE.write().unregister(id);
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
            // Dropping watches automatically releases every watch's RAII LedgerGuard.
            inner.watches.clear();
            inner.by_inode.clear();
            inner.queue.events.clear_retaining_capacity();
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

        INOTIFY_WATCH_LEDGER
            .check_reserve_with(self.quota_principal, 1, || {
                QuotaPolicy::per_owner_only(inotify_max_user_watches() as u64, true)
            })
            .map_err(map_notify_watch_err)?;
        let prepared_by_inode = inner
            .by_inode
            .prepare_capacity_for(1)
            .map_err(|_| SyscallError::ENOMEM)?;
        let prepared_watches = inner
            .watches
            .prepare_capacity_for(1)
            .map_err(|_| SyscallError::ENOMEM)?;
        // Stage global watch-index capacity BEFORE committing the final quota
        // reservation and publish into `FS_NOTIFY_INDEX` only after quota
        // succeeds, so a quota refusal never leaves an enlarged global index
        // charged to the failing caller.
        let (watch_quota, retired_idx) = {
            let mut idx = FS_NOTIFY_INDEX.write();
            let prepared_idx = idx.prepare_inotify()?;
            let watch_quota = INOTIFY_WATCH_LEDGER
                .try_reserve_with(self.quota_principal, 1, || {
                    QuotaPolicy::per_owner_only(inotify_max_user_watches() as u64, true)
                })
                .map_err(map_notify_watch_err)?;
            let retired_idx = idx.publish_inotify(fs_id, ino, self.id, prepared_idx);
            (watch_quota, retired_idx)
        };
        drop(retired_idx);
        if let Some(p) = prepared_by_inode {
            let _ = inner.by_inode.install_prepared_deferred(p);
        }
        if let Some(p) = prepared_watches {
            let _ = inner.watches.install_prepared_deferred(p);
        }
        let _ = inner.by_inode.insert_unique_reserved((fs_id, ino), wd);
        let _ = inner.watches.insert_unique_reserved(
            wd,
            InotifyWatch {
                fs_id,
                ino,
                mask: effective_mask,
                _quota: watch_quota,
            },
        );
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
            drop(removed);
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

struct FanotifyMark {
    mask: u64,
    ignored_mask: u64,
    surv_modify: bool,
    _quota: LedgerGuard<'static>,
}

const FANOTIFY_PID_PATH_SLOTS: usize = MAX_PID_NS_LEVEL as usize + 1;
const FANOTIFY_EMITTER_LOCK_SPINS: usize = 2048;

/// Exit- and PID-reuse-safe snapshot of an event PID across its PID namespace
/// ancestry (`(pid_ns_id, ns_pid)` from root to leaf).
///
/// Mirrors Linux's retained `struct pid *` on queued fanotify events so
/// `fanotify_read` translates into the **reader's** active PID namespace even
/// after the emitting task exits and its numeric PID is recycled.
enum FanotifyEventNsPids {
    Empty,
    /// Zero-allocation inline storage covering root (`len == 1`) and 1-level
    /// containers (`len == 2`).
    Inline {
        entries: [(u64, u32); 2],
        len: u8,
    },
    /// Deeply nested namespaces (`3..=FANOTIFY_PID_PATH_SLOTS`), charged to the
    /// listener's `arc_charge` so OOM cleanly degrades to `FAN_Q_OVERFLOW`.
    Deep(AdmittedVec<(u64, u32)>),
}

impl FanotifyEventNsPids {
    fn try_from_chain(
        owner: &HeapCharge,
        ns_ids: &[u64; FANOTIFY_PID_PATH_SLOTS],
        pids: &[u32; FANOTIFY_PID_PATH_SLOTS],
        len: usize,
    ) -> Option<Self> {
        let len = len.min(FANOTIFY_PID_PATH_SLOTS);
        match len {
            0 => Some(Self::Empty),
            1 => Some(Self::Inline {
                entries: [(ns_ids[0], pids[0]), (0, 0)],
                len: 1,
            }),
            2 => Some(Self::Inline {
                entries: [(ns_ids[0], pids[0]), (ns_ids[1], pids[1])],
                len: 2,
            }),
            _ => {
                let mut vec = AdmittedVec::new(HeapClass::CoreProcess);
                vec.try_reserve_for(len, owner).ok()?;
                for i in 0..len {
                    vec.push_reserved((ns_ids[i], pids[i])).ok()?;
                }
                Some(Self::Deep(vec))
            }
        }
    }

    fn pid_in(&self, ns_id: u64) -> Option<u32> {
        let slice: &[(u64, u32)] = match self {
            Self::Empty => &[],
            Self::Inline { entries, len } => &entries[..(*len as usize).min(2)],
            Self::Deep(vec) => vec.as_slice(),
        };
        slice
            .iter()
            .find(|&&(id, _)| id == ns_id)
            .map(|&(_, pid)| pid)
            .filter(|&pid| pid != 0 && pid <= i32::MAX as u32)
    }
}

struct FanotifyEventIdentity {
    tgid: ProcessId,
    group_id: u64,
    ns_pids: FanotifyEventNsPids,
}

impl FanotifyEventIdentity {
    fn try_from_emitter(
        owner: &HeapCharge,
        emitter: FanotifyEmitter,
        report_tid: bool,
    ) -> Option<Self> {
        let pids = if report_tid {
            &emitter.tid_pids
        } else {
            &emitter.tgid_pids
        };
        let ns_pids = FanotifyEventNsPids::try_from_chain(
            owner,
            &emitter.ns_ids,
            pids,
            emitter.len as usize,
        )?;
        Some(Self {
            tgid: emitter.tgid,
            group_id: emitter.group_id,
            ns_pids,
        })
    }
}

struct FanotifyEvent {
    mask: u64,
    emitter: Option<FanotifyEventIdentity>,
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

    /// Resolve `fanotify_event_metadata.pid` relative to the **reading** task's
    /// active PID namespace and (for unprivileged groups) thread-group identity,
    /// matching Linux `copy_event_to_user()` (`pid_vnr` + `FANOTIFY_UNPRIV` check).
    fn resolve_pid(&self, reader: Option<FanotifyReader>, unprivileged: bool) -> i32 {
        if self.mask == FAN_Q_OVERFLOW {
            return 0;
        }
        let (Some(reader), Some(emitter)) = (reader, self.emitter.as_ref()) else {
            return 0;
        };
        if unprivileged && (reader.tgid != emitter.tgid || reader.group_id != emitter.group_id) {
            return 0;
        }
        emitter.ns_pids.pid_in(reader.pid_ns_id).unwrap_or(0) as i32
    }

    fn encode_into(&self, dst: &mut [u8], fd: i32, pid: i32, fid_mode: bool) -> usize {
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
        dst[20..24].copy_from_slice(&pid.to_ne_bytes());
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

#[derive(Clone, Copy)]
struct FanotifyReader {
    tgid: ProcessId,
    group_id: u64,
    pid_ns_id: u64,
}

impl FanotifyReader {
    fn from_process(task: &ProcessArc) -> Option<Self> {
        let proc = task.lock();
        let pid_ns_id = proc.pid_ns_chain.last()?.ns.id().raw();
        Some(Self {
            tgid: proc.tgid,
            group_id: proc.thread_group.id(),
            pid_ns_id,
        })
    }
}

#[derive(Clone, Copy)]
pub struct FanotifyEmitter {
    tgid: ProcessId,
    group_id: u64,
    ns_ids: [u64; FANOTIFY_PID_PATH_SLOTS],
    tid_pids: [u32; FANOTIFY_PID_PATH_SLOTS],
    tgid_pids: [u32; FANOTIFY_PID_PATH_SLOTS],
    len: u8,
}

impl FanotifyEmitter {
    #[inline]
    fn sanitize_pid(pid: ProcessId) -> u32 {
        u32::try_from(pid)
            .ok()
            .filter(|&p| p != 0 && p <= i32::MAX as u32)
            .unwrap_or(0)
    }

    #[inline(never)]
    pub fn current() -> Option<Self> {
        let tid = current_pid()?;
        let task = try_get_process_bounded(tid, FANOTIFY_EMITTER_LOCK_SPINS)??;
        Self::from_process(&task, tid)
    }

    #[inline(never)]
    fn from_process(task: &ProcessArc, tid: ProcessId) -> Option<Self> {
        let (tgid, group_id, len, ns_ids, tid_pids, non_root_leader_ns) = {
            let proc = try_lock_process_bounded(task, FANOTIFY_EMITTER_LOCK_SPINS)?;
            let tgid = proc.tgid;
            let group_id = proc.thread_group.id();
            let chain_len = proc.pid_ns_chain.len();
            if chain_len == 0 || chain_len > FANOTIFY_PID_PATH_SLOTS {
                return None;
            }
            let mut ns_ids = [0u64; FANOTIFY_PID_PATH_SLOTS];
            let mut tid_pids = [0u32; FANOTIFY_PID_PATH_SLOTS];
            let need_leader_lookup =
                tid != tgid && !(chain_len == 1 && proc.pid_ns_chain[0].ns.is_root());
            let mut non_root_leader_ns: [Option<PidNamespaceArc>; FANOTIFY_PID_PATH_SLOTS] =
                core::array::from_fn(|_| None);
            for (i, m) in proc.pid_ns_chain.iter().enumerate() {
                ns_ids[i] = m.ns.id().raw();
                tid_pids[i] = Self::sanitize_pid(m.pid);
                if need_leader_lookup && !m.ns.is_root() {
                    non_root_leader_ns[i] = Some(Arc::clone(&m.ns));
                }
            }
            (
                tgid,
                group_id,
                chain_len as u8,
                ns_ids,
                tid_pids,
                non_root_leader_ns,
            )
        };

        // Resolve non-leader TGID namespace mappings outside the PCB lock.
        let mut tgid_pids = [0u32; FANOTIFY_PID_PATH_SLOTS];
        if tid == tgid {
            tgid_pids = tid_pids;
        } else {
            for i in 0..len as usize {
                let resolved = if let Some(ref ns) = non_root_leader_ns[i] {
                    pid_in_namespace(ns, tgid)
                } else {
                    Some(tgid)
                };
                tgid_pids[i] = resolved.map_or(0, Self::sanitize_pid);
            }
        }
        Some(Self {
            tgid,
            group_id,
            ns_ids,
            tid_pids,
            tgid_pids,
            len,
        })
    }
}

pub struct FanotifyInstance {
    pub id: u64,
    quota_principal: ResourcePrincipal,
    pub flags: u32,
    pub event_f_flags: u32,
    /// True if created without `CAP_SYS_ADMIN` in root user_ns (unprivileged
    /// `FAN_CLASS_NOTIF | FAN_REPORT_FID` group). Restricts marks to inode-only
    /// and restricts reported PIDs to the reading task's own thread group.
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
    RwLock::new(NotifyInstanceTable::new(&FANOTIFY_INSTANCE_LEDGER));

/// Validate `fanotify_init(2)` flags, `event_f_flags`, and privilege
/// requirements against Linux `FANOTIFY_ADMIN_INIT_FLAGS` semantics.
pub(crate) fn validate_fanotify_init_flags(
    flags: u32,
    event_f_flags: u32,
    unprivileged: bool,
) -> Result<(), SyscallError> {
    if (flags & !FAN_VALID_INIT_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let class = flags & FAN_ALL_CLASS_BITS;
    if class != FAN_CLASS_NOTIF && class != FAN_CLASS_CONTENT && class != FAN_CLASS_PRE_CONTENT {
        return Err(SyscallError::EINVAL);
    }
    if (event_f_flags & !FAN_VALID_EVENT_F_FLAGS) != 0 || (event_f_flags & 0o3) == 0o3 {
        return Err(SyscallError::EINVAL);
    }
    let fid_flags = flags & (FAN_REPORT_FID_BIT | FAN_REPORT_DIR_FID_BIT | FAN_REPORT_NAME_BIT);
    if (flags & FAN_REPORT_NAME_BIT) != 0 && (flags & FAN_REPORT_DIR_FID_BIT) == 0 {
        return Err(SyscallError::EINVAL);
    }
    if (flags & FAN_REPORT_PIDFD) != 0 && (flags & FAN_REPORT_TID_BIT) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if class != FAN_CLASS_NOTIF && fid_flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    if unprivileged {
        if class != FAN_CLASS_NOTIF
            || (flags & FAN_ADMIN_INIT_FLAGS) != 0
            || (flags & FAN_REPORT_FID_BIT) == 0
        {
            return Err(SyscallError::EPERM);
        }
        // Only plain `FAN_EVENT_INFO_TYPE_FID` wire records are encoded today;
        // do not accept unprivileged DFID/NAME modes that would emit the wrong
        // record type.
        if (flags & (FAN_REPORT_DIR_FID_BIT | FAN_REPORT_NAME_BIT)) != 0 {
            return Err(SyscallError::EINVAL);
        }
    }
    Ok(())
}

pub fn create_fanotify(
    flags: u32,
    event_f_flags: u32,
    unprivileged: bool,
) -> Result<u64, SyscallError> {
    create_fanotify_for_principal(
        flags,
        event_f_flags,
        unprivileged,
        current_effective_host_principal(),
    )
}

pub(crate) fn create_fanotify_for_host_uid(
    flags: u32,
    event_f_flags: u32,
    unprivileged: bool,
    host_uid: u32,
) -> Result<u64, SyscallError> {
    create_fanotify_for_principal(
        flags,
        event_f_flags,
        unprivileged,
        ResourcePrincipal::effective_host_uid(host_uid, true),
    )
}

pub(crate) fn create_fanotify_for_principal(
    flags: u32,
    event_f_flags: u32,
    unprivileged: bool,
    principal: ResourcePrincipal,
) -> Result<u64, SyscallError> {
    validate_fanotify_init_flags(flags, event_f_flags, unprivileged)?;
    FANOTIFY_INSTANCE_LEDGER
        .check_reserve(principal, 1, instance_quota_policy(FANOTIFY_MAX_INSTANCES))
        .map_err(map_notify_instance_err)?;
    let id = next_id(&NEXT_FANOTIFY_ID)?;
    let bytes = arc_charge_bytes::<FanotifyInstance>().map_err(|_| SyscallError::ENOMEM)?;
    let charge = try_reserve_heap(HeapClass::CoreProcess, bytes)
        .map_err(|_| SyscallError::ENOMEM)?
        .commit()
        .map_err(|_| SyscallError::ENOMEM)?;
    let inst = Arc::try_new(FanotifyInstance {
        id,
        quota_principal: principal,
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

    let retired = {
        let mut table = FANOTIFY_TABLE.write();
        table.try_register(id, inst, || {
            FANOTIFY_INSTANCE_LEDGER
                .try_reserve(principal, 1, instance_quota_policy(FANOTIFY_MAX_INSTANCES))
                .map_err(map_notify_instance_err)
        })?
    };
    drop(retired);
    Ok(id)
}

#[inline]
pub fn get_fanotify(id: u64) -> Option<Arc<FanotifyInstance>> {
    FANOTIFY_TABLE
        .read()
        .instances
        .get(&id)
        .map(|entry| Arc::clone(&entry.inst))
}

pub fn close_fanotify(id: u64) {
    let removed = FANOTIFY_TABLE.write().unregister(id);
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
            // Dropping marks automatically releases every mark's RAII LedgerGuard.
            inner.marks.clear();
            inner.queue.events.clear_retaining_capacity();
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
            // Drain matching marks in exact BTreeMap key-range batches (O(log M + K),
            // zero heap allocation) so OOM can never leave stale indexed marks or leak
            // UID quota, and non-matching prefixes are never rescanned.
            let (range_start, range_end) = if is_mount {
                (
                    FanotifyMarkKey::Mount { mount_id: 0 },
                    FanotifyMarkKey::Mount { mount_id: u64::MAX },
                )
            } else if is_fs {
                (
                    FanotifyMarkKey::Filesystem { fs_id: 0 },
                    FanotifyMarkKey::Filesystem { fs_id: u64::MAX },
                )
            } else {
                (
                    FanotifyMarkKey::Inode { fs_id: 0, ino: 0 },
                    FanotifyMarkKey::Inode {
                        fs_id: u64::MAX,
                        ino: u64::MAX,
                    },
                )
            };
            let mut removed = 0usize;
            loop {
                let mut batch: [Option<FanotifyMarkKey>; 32] = [None; 32];
                let mut count = 0usize;
                for (&k, _) in inner.marks.range(range_start..=range_end) {
                    batch[count] = Some(k);
                    count += 1;
                    if count == batch.len() {
                        break;
                    }
                }
                if count == 0 {
                    break;
                }
                let mut idx = FS_NOTIFY_INDEX.write();
                for &k in batch.iter().take(count).flatten() {
                    if inner.marks.remove(&k).is_some() {
                        idx.remove_fanotify(k, self.id);
                        removed += 1;
                    }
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
                let mark_policy = QuotaPolicy::per_owner_only(FANOTIFY_MAX_MARKS as u64, true);
                FANOTIFY_MARK_LEDGER
                    .check_reserve(self.quota_principal, 1, mark_policy)
                    .map_err(map_notify_watch_err)?;
                let prepared_marks = inner
                    .marks
                    .prepare_capacity_for(1)
                    .map_err(|_| SyscallError::ENOMEM)?;
                let (mark_quota, retired_idx) = {
                    let mut idx = FS_NOTIFY_INDEX.write();
                    let prepared_idx = idx.prepare_fanotify(key)?;
                    let mark_quota = FANOTIFY_MARK_LEDGER
                        .try_reserve(self.quota_principal, 1, mark_policy)
                        .map_err(map_notify_watch_err)?;
                    let retired_idx = idx.publish_fanotify(key, self.id, prepared_idx);
                    (mark_quota, retired_idx)
                };
                drop(retired_idx);
                let entry = if is_ignored {
                    FanotifyMark {
                        mask: 0,
                        ignored_mask: mask,
                        surv_modify,
                        _quota: mark_quota,
                    }
                } else {
                    FanotifyMark {
                        mask,
                        ignored_mask: 0,
                        surv_modify: false,
                        _quota: mark_quota,
                    }
                };
                if let Some(p) = prepared_marks {
                    let _ = inner.marks.install_prepared_deferred(p);
                }
                let _ = inner.marks.insert_unique_reserved(key, entry);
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
            FS_NOTIFY_ACTIVE_WATCHES.fetch_sub(1, Ordering::Release);
        }
    }

    fn handle_fs_event(
        &self,
        fs_id: u64,
        mount_id: u64,
        target_ino: u64,
        fan_mask: u64,
        emitter: Option<FanotifyEmitter>,
        object: Option<&Arc<dyn Any + Send + Sync>>,
    ) -> bool {
        let mut fired = false;
        let fid_mode = self.is_fid_mode();
        let report_tid = (self.flags & FAN_REPORT_TID_BIT) != 0;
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
                        let event_emitter = match emitter {
                            Some(e) => Some(FanotifyEventIdentity::try_from_emitter(
                                &self.arc_charge,
                                e,
                                report_tid,
                            )?),
                            None => None,
                        };
                        Some(FanotifyEvent {
                            mask: fan_mask,
                            emitter: event_emitter,
                            fs_id,
                            ino: target_ino,
                            object: if fid_mode { None } else { object.cloned() },
                        })
                    },
                    || FanotifyEvent {
                        mask: FAN_Q_OVERFLOW,
                        emitter: None,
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
        self.read_with_commit_for_process(max_len, false, None, commit_fn)
    }

    /// A shared io-wq worker must never park on an empty event queue.
    /// Override blocking for this attempt only, preserving shared file flags.
    #[allow(dead_code)]
    pub(crate) fn read_with_commit_mode<F>(
        &self,
        max_len: usize,
        nowait: bool,
        commit_fn: F,
    ) -> Result<usize, SyscallError>
    where
        F: FnMut(&[u8]) -> Result<(), SyscallError>,
    {
        self.read_with_commit_for_process(max_len, nowait, None, commit_fn)
    }

    /// Read fanotify events on behalf of `reader_proc` (or the current task when
    /// `None`), translating event PIDs into that reader's active PID namespace
    /// and publishing FD-mode event descriptors into that reader's FD table.
    pub(crate) fn read_with_commit_for_process<F>(
        &self,
        max_len: usize,
        nowait: bool,
        reader_proc: Option<ProcessArc>,
        commit_fn: F,
    ) -> Result<usize, SyscallError>
    where
        F: FnMut(&[u8]) -> Result<(), SyscallError>,
    {
        let mut batch_files = None;
        self.read_with_commit_inner(
            max_len,
            nowait,
            reader_proc,
            None,
            &mut batch_files,
            commit_fn,
        )
    }

    /// Multi-invocation sibling of [`Self::read_with_commit_for_process`] for
    /// `IORING_OP_READV`: shares `batch_files` across every iovec in the same
    /// request so a concurrent `unshare(CLONE_FILES)` cannot split one READV
    /// across two FD tables or emit duplicate FD numbers.
    pub(crate) fn read_with_commit_for_process_in_files<F>(
        &self,
        max_len: usize,
        nowait: bool,
        reader_proc: Option<ProcessArc>,
        batch_files: &mut Option<Arc<crate::process::FilesTable>>,
        commit_fn: F,
    ) -> Result<usize, SyscallError>
    where
        F: FnMut(&[u8]) -> Result<(), SyscallError>,
    {
        self.read_with_commit_inner(max_len, nowait, reader_proc, None, batch_files, commit_fn)
    }

    fn read_with_commit_inner<F>(
        &self,
        max_len: usize,
        nowait: bool,
        explicit_reader_proc: Option<ProcessArc>,
        explicit_reader: Option<FanotifyReader>,
        batch_files: &mut Option<Arc<crate::process::FilesTable>>,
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
                let proc_opt = explicit_reader_proc
                    .as_ref()
                    .map(Arc::clone)
                    .or_else(|| current_pid().and_then(get_process));
                let reader = explicit_reader
                    .or_else(|| proc_opt.as_ref().and_then(FanotifyReader::from_process));

                // For FD-reporting groups, reserve FD slots and materialize
                // non-notifying read-only FileDescriptors BEFORE copying out.
                // Reservations auto-cancel on Drop if `commit_fn` fails.
                let mut staged_fds: AdmittedVec<
                    Option<(FdPublicationReservation, FileDescriptor)>,
                > = AdmittedVec::new(HeapClass::CoreProcess);
                let mut ready_count = 0usize;
                let mut first_err: Option<SyscallError> = None;

                if !fid_mode {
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
                            let reservation = match batch_files.as_ref() {
                                Some(expected_files) => {
                                    FdPublicationReservation::try_new_same_table(
                                        Arc::clone(proc_arc),
                                        expected_files,
                                        cloexec,
                                    )
                                }
                                None => {
                                    FdPublicationReservation::try_new(Arc::clone(proc_arc), cloexec)
                                }
                            };
                            let reservation = match reservation {
                                Ok(r) => {
                                    if batch_files.is_none() {
                                        *batch_files = Some(Arc::clone(r.files()));
                                    }
                                    r
                                }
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
                    let pid = ev.resolve_pid(reader, self.unprivileged);
                    off += ev.encode_into(&mut wire.as_mut_slice()[off..], fd, pid, fid_mode);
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
                // Copyout succeeded: publish all reserved FDs into the reader's
                // pinned FilesTable (dropping any descriptor outside locks if
                // concurrent exit teardown already closed that table).
                while let Some(entry) = staged_fds.pop() {
                    if let Some((reservation, desc)) = entry {
                        if let Err(uninstalled) = reservation.install(desc) {
                            drop(uninstalled);
                        }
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
        fs_id, 0, target_ino, parent_ino, in_mask, cookie, name, None, None,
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
        None,
    );
}

/// Broadcast a VFS filesystem event using a previously captured
/// [`FanotifyEmitter`] (e.g. when a late FUSE daemon completion runs on the
/// daemon's reply-writing thread and must attribute events to the original
/// mutating caller rather than the daemon).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn emit_vfs_event_with_object_and_emitter(
    fs_id: u64,
    mount_id: u64,
    target_ino: u64,
    parent_ino: Option<u64>,
    in_mask: u32,
    cookie: u32,
    name: Option<&str>,
    object: Option<Arc<dyn Any + Send + Sync>>,
    emitter: Option<FanotifyEmitter>,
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
        Some(emitter),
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
    for_each_inotify_target(fs_id, ino, None, |inst| {
        let _ = inst.retire_inode_watches(fs_id, ino);
    });
    for_each_fanotify_target(fs_id, 0, ino, false, |inst| {
        inst.retire_inode_marks(fs_id, ino);
    });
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
    emitter_override: Option<Option<FanotifyEmitter>>,
) {
    let fan_mask = (in_mask & IN_ALL_EVENTS) as u64;
    for_each_inotify_target(fs_id, target_ino, parent_ino, |inst| {
        let _ = inst.handle_fs_event(fs_id, target_ino, parent_ino, in_mask, cookie, name);
    });
    if fan_mask != 0 {
        let mut emitter = emitter_override;
        for_each_fanotify_target(fs_id, mount_id, target_ino, true, |inst| {
            let emitter = *emitter.get_or_insert_with(FanotifyEmitter::current);
            let _ = inst.handle_fs_event(fs_id, mount_id, target_ino, fan_mask, emitter, object);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pid_test_group(flags: u32, unprivileged: bool) -> Arc<FanotifyInstance> {
        let id = create_fanotify_for_principal(
            flags,
            0,
            unprivileged,
            ResourcePrincipal::effective_host_uid(51_012, true),
        )
        .unwrap();
        let group = get_fanotify(id).unwrap();
        group
            .apply_mark(FAN_MARK_ADD, FAN_MODIFY, 88_012, 0, 10)
            .unwrap();
        group
    }

    fn make_emitter(tgid: ProcessId, group_id: u64, chain: &[(u64, u32, u32)]) -> FanotifyEmitter {
        let mut ns_ids = [0u64; FANOTIFY_PID_PATH_SLOTS];
        let mut tid_pids = [0u32; FANOTIFY_PID_PATH_SLOTS];
        let mut tgid_pids = [0u32; FANOTIFY_PID_PATH_SLOTS];
        for (i, &(ns_id, tid_pid, tgid_pid)) in chain.iter().enumerate() {
            ns_ids[i] = ns_id;
            tid_pids[i] = tid_pid;
            tgid_pids[i] = tgid_pid;
        }
        FanotifyEmitter {
            tgid,
            group_id,
            ns_ids,
            tid_pids,
            tgid_pids,
            len: chain.len() as u8,
        }
    }

    fn read_event_pid(
        group: &FanotifyInstance,
        emitter: Option<FanotifyEmitter>,
        reader: Option<FanotifyReader>,
    ) -> i32 {
        assert!(group.handle_fs_event(88_012, 0, 10, FAN_MODIFY, emitter, None));
        let mut pid = None;
        let mut batch_files = None;
        group
            .read_with_commit_inner(
                FANOTIFY_FID_RECORD_SIZE,
                true,
                None,
                reader,
                &mut batch_files,
                |buf| {
                    pid = Some(i32::from_ne_bytes(buf[20..24].try_into().unwrap()));
                    Ok(())
                },
            )
            .unwrap();
        pid.unwrap()
    }

    #[test]
    fn fanotify_unprivileged_filters_by_reader_thread_group_and_tgid_reuse() {
        use crate::pid_namespace::{PidNamespace, ROOT_PID_NAMESPACE};

        let ns = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone()).unwrap();
        let ns_id = ns.id().raw();
        let own = ns.alloc_pid(4100).unwrap() as u32;
        let own_sib = ns.alloc_pid(4101).unwrap() as u32;
        let other_ns_pid = ns.alloc_pid(4200).unwrap() as u32;

        let group = pid_test_group(FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_NONBLOCK, true);
        let reader_a = FanotifyReader {
            tgid: 4100,
            group_id: 7,
            pid_ns_id: ns_id,
        };
        let reader_b = FanotifyReader {
            tgid: 4200,
            group_id: 8,
            pid_ns_id: ns_id,
        };
        let sibling_a = make_emitter(4100, 7, &[(0, 4101, 4100), (ns_id, own_sib, own)]);
        let emitter_b = make_emitter(
            4200,
            8,
            &[(0, 4200, 4200), (ns_id, other_ns_pid, other_ns_pid)],
        );
        let reused_a = make_emitter(4100, 9, &[(0, 4101, 4100), (ns_id, own_sib, own)]);

        // Reader A sees its own sibling thread's TGID, suppresses unrelated B and
        // reused-TGID process (different group_id).
        assert_eq!(read_event_pid(&group, Some(emitter_b), Some(reader_a)), 0);
        assert_eq!(
            read_event_pid(&group, Some(sibling_a), Some(reader_a)),
            own as i32
        );
        assert_eq!(read_event_pid(&group, Some(reused_a), Some(reader_a)), 0);

        // Passed-fd semantics (Linux copy_event_to_user): when reader B reads the
        // same unprivileged group, A's event is anonymized (0) and B sees B's PID.
        assert_eq!(read_event_pid(&group, Some(sibling_a), Some(reader_b)), 0);
        assert_eq!(
            read_event_pid(&group, Some(emitter_b), Some(reader_b)),
            other_ns_pid as i32
        );

        // Missing emitter or missing reader always fails closed to 0.
        assert_eq!(read_event_pid(&group, None, Some(reader_a)), 0);
        assert_eq!(read_event_pid(&group, Some(sibling_a), None), 0);
        close_fanotify(group.id);
    }

    #[test]
    fn fanotify_privileged_translates_by_reader_namespace_and_tid_mode() {
        use crate::pid_namespace::{PidNamespace, ROOT_PID_NAMESPACE};

        let ns_a = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone()).unwrap();
        let ns_b = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone()).unwrap();
        let ns_deep = PidNamespace::new_child(Arc::clone(&ns_a)).unwrap();
        let ns_a_id = ns_a.id().raw();
        let ns_b_id = ns_b.id().raw();
        let ns_deep_id = ns_deep.id().raw();

        let root_reader = FanotifyReader {
            tgid: 100,
            group_id: 1,
            pid_ns_id: 0,
        };
        let reader_a = FanotifyReader {
            tgid: 4100,
            group_id: 2,
            pid_ns_id: ns_a_id,
        };
        let reader_b = FanotifyReader {
            tgid: 4200,
            group_id: 3,
            pid_ns_id: ns_b_id,
        };
        let reader_deep = FanotifyReader {
            tgid: 4300,
            group_id: 4,
            pid_ns_id: ns_deep_id,
        };

        // 3-level nested emitter exercises FanotifyEventNsPids::Deep as well as
        // ancestor / same / sibling / descendant visibility.
        let deep_emitter = make_emitter(
            4300,
            4,
            &[(0, 4301, 4300), (ns_a_id, 21, 20), (ns_deep_id, 2, 1)],
        );
        let root_emitter = make_emitter(500, 5, &[(0, 501, 500)]);

        // Default TGID mode.
        let tgid_group = pid_test_group(FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_NONBLOCK, false);
        // Same namespace sees local TGID.
        assert_eq!(
            read_event_pid(&tgid_group, Some(deep_emitter), Some(reader_deep)),
            1
        );
        // Ancestor namespaces see ancestor-mapped TGIDs.
        assert_eq!(
            read_event_pid(&tgid_group, Some(deep_emitter), Some(reader_a)),
            20
        );
        assert_eq!(
            read_event_pid(&tgid_group, Some(deep_emitter), Some(root_reader)),
            4300
        );
        // Sibling namespace cannot see deep_emitter -> 0.
        assert_eq!(
            read_event_pid(&tgid_group, Some(deep_emitter), Some(reader_b)),
            0
        );
        // Descendant container reading a privileged group created on host cannot
        // see root_emitter -> 0 (no host PID leak).
        assert_eq!(
            read_event_pid(&tgid_group, Some(root_emitter), Some(reader_a)),
            0
        );
        assert_eq!(
            read_event_pid(&tgid_group, Some(root_emitter), Some(root_reader)),
            500
        );
        close_fanotify(tgid_group.id);

        // Privileged FAN_REPORT_TID mode reports worker TIDs in reader's PID namespace.
        let tid_group = pid_test_group(
            FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_REPORT_TID | FAN_NONBLOCK,
            false,
        );
        assert_eq!(
            read_event_pid(&tid_group, Some(deep_emitter), Some(reader_deep)),
            2
        );
        assert_eq!(
            read_event_pid(&tid_group, Some(deep_emitter), Some(reader_a)),
            21
        );
        assert_eq!(
            read_event_pid(&tid_group, Some(deep_emitter), Some(root_reader)),
            4301
        );
        assert_eq!(
            read_event_pid(&tid_group, Some(deep_emitter), Some(reader_b)),
            0
        );
        close_fanotify(tid_group.id);
    }

    #[test]
    fn fanotify_init_flag_and_privilege_validation() {
        assert_eq!(FAN_REPORT_TID, 0x0000_0100);
        assert_eq!(FAN_REPORT_FID, 0x0000_0200);

        // Unprivileged allowed mode (plain FID).
        assert_eq!(
            validate_fanotify_init_flags(FAN_CLASS_NOTIF | FAN_REPORT_FID, 0, true),
            Ok(())
        );
        assert_eq!(
            validate_fanotify_init_flags(
                FAN_CLASS_NOTIF | FAN_REPORT_FID,
                O_CLOEXEC_FLAG | O_NONBLOCK_FLAG,
                true
            ),
            Ok(())
        );

        // Unprivileged admin flags and non-FID / content classes rejected with EPERM.
        for bad_unpriv in [
            FAN_CLASS_NOTIF,
            FAN_CLASS_CONTENT,
            FAN_CLASS_NOTIF | FAN_REPORT_DIR_FID_BIT,
            FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_REPORT_TID,
            FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_REPORT_PIDFD,
            FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_UNLIMITED_QUEUE,
            FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_UNLIMITED_MARKS,
            FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_ENABLE_AUDIT,
        ] {
            assert_eq!(
                validate_fanotify_init_flags(bad_unpriv, 0, true),
                Err(SyscallError::EPERM),
                "unprivileged flags {bad_unpriv:#x} must return EPERM"
            );
        }

        // Unprivileged unsupported DFID+FID combo and structural invalid flags -> EINVAL
        // (including FAN_REPORT_NAME without FAN_REPORT_DIR_FID even when unprivileged).
        for (bad_combo, unpriv) in [
            (FAN_CLASS_NOTIF | FAN_REPORT_NAME_BIT, true),
            (
                FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_REPORT_DIR_FID_BIT,
                true,
            ),
            (FAN_CLASS_NOTIF | FAN_REPORT_PIDFD | FAN_REPORT_TID, false),
            (FAN_CLASS_NOTIF | FAN_REPORT_NAME_BIT, false),
            (FAN_CLASS_CONTENT | FAN_REPORT_FID, false),
            (FAN_CLASS_PRE_CONTENT | FAN_REPORT_DIR_FID_BIT, false),
            (FAN_CLASS_CONTENT | FAN_CLASS_PRE_CONTENT, false),
        ] {
            assert_eq!(
                validate_fanotify_init_flags(bad_combo, 0, unpriv),
                Err(SyscallError::EINVAL),
                "invalid flags {bad_combo:#x} (unpriv={unpriv}) must return EINVAL"
            );
        }

        // Invalid event_f_flags rejected with EINVAL.
        assert_eq!(
            validate_fanotify_init_flags(FAN_CLASS_NOTIF | FAN_REPORT_FID, 0o3, false),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_fanotify_init_flags(FAN_CLASS_NOTIF | FAN_REPORT_FID, 0x8000_0000, false),
            Err(SyscallError::EINVAL)
        );

        // Privileged TID reporting is accepted.
        assert_eq!(
            validate_fanotify_init_flags(FAN_CLASS_NOTIF | FAN_REPORT_TID, 0, false),
            Ok(())
        );
        assert_eq!(
            validate_fanotify_init_flags(
                FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_REPORT_TID,
                0,
                false
            ),
            Ok(())
        );
    }

    #[test]
    fn fanotify_overflow_reports_zero_pid_and_nofd() {
        let group = pid_test_group(FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_NONBLOCK, false);
        let reader = FanotifyReader {
            tgid: 100,
            group_id: 1,
            pid_ns_id: 0,
        };
        {
            let mut inner = group.inner.lock();
            assert!(inner.queue.publish(
                &group.arc_charge,
                FANOTIFY_MAX_EVENTS,
                || None,
                || FanotifyEvent {
                    mask: FAN_Q_OVERFLOW,
                    emitter: None,
                    fs_id: 0,
                    ino: 0,
                    object: None,
                },
            ));
        }
        let mut raw = [0u8; FANOTIFY_METADATA_SIZE];
        let mut batch_files = None;
        let n = group
            .read_with_commit_inner(
                raw.len(),
                true,
                None,
                Some(reader),
                &mut batch_files,
                |buf| {
                    raw.copy_from_slice(buf);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(n, FANOTIFY_METADATA_SIZE);
        assert_eq!(
            u64::from_ne_bytes(raw[8..16].try_into().unwrap()),
            FAN_Q_OVERFLOW
        );
        assert_eq!(
            i32::from_ne_bytes(raw[16..20].try_into().unwrap()),
            FAN_NOFD
        );
        assert_eq!(i32::from_ne_bytes(raw[20..24].try_into().unwrap()), 0);
        close_fanotify(group.id);
    }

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
        assert_eq!(inotify_uid_watch_count(uid_a), 2);

        // Oneshot delivery uncharges watch automatically.
        emit_vfs_event(7001, 102, None, IN_MODIFY, 0, None);
        assert_eq!(inotify_uid_watch_count(uid_a), 1);
        assert_eq!(inst_a2.rm_watch(wd2), Err(SyscallError::EINVAL));

        // rm_watch uncharges cleanly.
        inst_a1.rm_watch(wd1).expect("rm wd1");
        assert_eq!(inotify_uid_watch_count(uid_a), 0);

        // Closing instance with live watch uncharges cleanly.
        let _ = inst_a1.add_watch(7001, 103, IN_MODIFY).expect("wd3");
        assert_eq!(inotify_uid_watch_count(uid_a), 1);
        drop(inst_a1);
        drop(inst_a2);
        close_inotify(in_a1);
        close_inotify(in_a2);
        close_inotify(in_b1);
        assert_eq!(INOTIFY_TABLE.read().uid_count(uid_a), 0);
        assert_eq!(INOTIFY_TABLE.read().uid_count(uid_b), 0);
        assert_eq!(inotify_uid_watch_count(uid_a), 0);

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
        assert_eq!(fanotify_uid_mark_count(uid_a), 2);
        fan_inst_a
            .apply_mark(FAN_MARK_FLUSH, 0, 0, 0, 0)
            .expect("flush marks");
        assert_eq!(fanotify_uid_mark_count(uid_a), 0);

        fan_inst_a
            .apply_mark(FAN_MARK_ADD, FAN_MODIFY, 7002, 0, 203)
            .expect("mark 203");
        assert_eq!(fanotify_uid_mark_count(uid_a), 1);
        drop(fan_inst_a);
        close_fanotify(fan_a);
        close_fanotify(fan_b);
        assert_eq!(FANOTIFY_TABLE.read().uid_count(uid_a), 0);
        assert_eq!(FANOTIFY_TABLE.read().uid_count(uid_b), 0);
        assert_eq!(fanotify_uid_mark_count(uid_a), 0);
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
        assert_eq!(inotify_uid_watch_count(uid), 0);
        assert_eq!(fanotify_uid_mark_count(uid), 0);
    }

    /// Regression test for PR #499: events emitted by tenant UID B into inotify
    /// and fanotify instances owned by listener UID A must charge UID A's
    /// `HeapOwner` (leaving UID B at 0 bytes) and degrade to `IN_Q_OVERFLOW` /
    /// `FAN_Q_OVERFLOW` when UID A's budget is exhausted.
    #[test]
    fn fsnotify_events_charge_listener_owner_not_emitter_and_degrade_to_overflow() {
        use mm::heap_admission::{set_current_owner, try_reserve_owned, HeapOwner};

        let _cpu_lock = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        struct Cleanup {
            in_id: Option<u64>,
            fan_id: Option<u64>,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                set_current_owner(None);
                if let Some(id) = self.in_id.take() {
                    close_inotify(id);
                }
                if let Some(id) = self.fan_id.take() {
                    close_fanotify(id);
                }
            }
        }
        let mut cleanup = Cleanup {
            in_id: None,
            fan_id: None,
        };

        const LISTENER_UID: u32 = 59_499;
        const EMITTER_UID: u32 = 59_500;
        const TEST_FS_ID: u64 = 0x4990_0001;
        const TEST_INO: u64 = 49901;

        let owner_listener = HeapOwner::try_new_for_uid(LISTENER_UID).expect("listener owner");
        let owner_emitter = HeapOwner::try_new_for_uid(EMITTER_UID).expect("emitter owner");
        let listener_principal = ResourcePrincipal::effective_host_uid(LISTENER_UID, false);

        set_current_owner(Some(Arc::clone(&owner_listener)));
        let in_id = create_inotify_for_principal(IN_NONBLOCK, listener_principal)
            .expect("create listener inotify");
        cleanup.in_id = Some(in_id);
        let in_inst = get_inotify(in_id).expect("get listener inotify");
        let _wd = in_inst
            .add_watch(TEST_FS_ID, TEST_INO, IN_CREATE | IN_MODIFY)
            .expect("add listener inotify watch");

        let fan_id = create_fanotify_for_principal(
            FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_NONBLOCK,
            0,
            false,
            listener_principal,
        )
        .expect("create listener fanotify");
        cleanup.fan_id = Some(fan_id);
        let fan_inst = get_fanotify(fan_id).expect("get listener fanotify");
        fan_inst
            .apply_mark(FAN_MARK_ADD, FAN_MODIFY, TEST_FS_ID, 0, TEST_INO)
            .expect("add listener fanotify mark");

        let listener_used_before = owner_listener.snapshot().used_bytes;
        assert_eq!(owner_emitter.snapshot().used_bytes, 0);

        // Switch current owner to UID B and emit a named VFS event.
        set_current_owner(Some(Arc::clone(&owner_emitter)));
        emit_vfs_event_with_object(
            TEST_FS_ID,
            0,
            TEST_INO,
            Some(TEST_INO),
            IN_MODIFY | IN_CREATE,
            0,
            Some("cross_tenant_named_event_payload_for_pr499.txt"),
            None,
        );
        assert_eq!(
            owner_emitter.snapshot().used_bytes,
            0,
            "emitter UID B must not be billed for listener UID A's queued fsnotify events"
        );
        assert!(
            owner_listener.snapshot().used_bytes > listener_used_before,
            "listener UID A must be billed for queued fsnotify event and name storage"
        );

        // Drain the first events so queue capacities are minimal, then saturate
        // listener UID A's CoreProcess budget while keeping emitter UID B active.
        let _ = in_inst.read_with_commit(512, |_| Ok(()));
        let _ = fan_inst.read_with_commit(512, |_| Ok(()));

        // Exhaust listener UID A's per-owner non_exec budget using orthogonal
        // classes (Pipe/RamFs/Coverage) so global CoreProcess headroom remains
        // untouched for concurrent parallel tests.
        let fill_total = mm::heap_admission::runtime_owner_non_exec_bytes()
            .saturating_sub(owner_listener.snapshot().used_bytes);
        let p_part = (fill_total / 2).min(256 * 1024);
        let r_part = (fill_total - p_part) / 2;
        let c_part = fill_total - p_part - r_part;
        let ballast = (
            try_reserve_owned(HeapClass::Pipe, p_part, Some(Arc::clone(&owner_listener)))
                .expect("pipe filler"),
            try_reserve_owned(HeapClass::RamFs, r_part, Some(Arc::clone(&owner_listener)))
                .expect("ramfs filler"),
            try_reserve_owned(
                HeapClass::Coverage,
                c_part,
                Some(Arc::clone(&owner_listener)),
            )
            .expect("cov filler"),
        );
        assert!(
            try_reserve_owned(HeapClass::CoreProcess, 1, Some(Arc::clone(&owner_listener)))
                .is_err(),
            "listener CoreProcess budget must be exhausted"
        );

        // Emit enough distinct events under UID B so both inotify (name alloc)
        // and fanotify (deque growth beyond initial capacity) hit UID A OOM.
        let fan_cap = fan_inst.inner.lock().queue.events.capacity();
        for seq in 0..(fan_cap + 4) {
            emit_vfs_event_with_object(
                TEST_FS_ID,
                0,
                TEST_INO,
                Some(TEST_INO),
                IN_MODIFY,
                seq as u32 + 1,
                Some("overflow_triggering_named_event_pr499.txt"),
                None,
            );
        }
        assert_eq!(
            owner_emitter.snapshot().used_bytes,
            0,
            "emitter UID B must stay at 0 bytes even when listener UID A hits OOM"
        );

        // Release ballast so the listener can serialize its overflow records.
        drop(ballast);
        set_current_owner(Some(Arc::clone(&owner_listener)));

        let mut saw_in_overflow = false;
        while let Ok(n) = in_inst.read_with_commit(512, |buf| {
            let mut off = 0usize;
            while off + INOTIFY_EVENT_HDR_SIZE <= buf.len() {
                let mask = u32::from_ne_bytes(buf[off + 4..off + 8].try_into().unwrap());
                let name_len =
                    u32::from_ne_bytes(buf[off + 12..off + 16].try_into().unwrap()) as usize;
                if (mask & IN_Q_OVERFLOW) != 0 {
                    saw_in_overflow = true;
                }
                off += INOTIFY_EVENT_HDR_SIZE + name_len;
            }
            Ok(())
        }) {
            if n == 0 {
                break;
            }
        }
        assert!(
            saw_in_overflow,
            "listener inotify instance must degrade to IN_Q_OVERFLOW on UID A OOM"
        );

        let mut saw_fan_overflow = false;
        while let Ok(n) = fan_inst.read_with_commit(512, |buf| {
            let mut off = 0usize;
            while off + FANOTIFY_METADATA_SIZE <= buf.len() {
                let rec_len = u32::from_ne_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
                let mask = u64::from_ne_bytes(buf[off + 8..off + 16].try_into().unwrap());
                if (mask & FAN_Q_OVERFLOW) != 0 {
                    saw_fan_overflow = true;
                }
                if rec_len == 0 {
                    break;
                }
                off += rec_len;
            }
            Ok(())
        }) {
            if n == 0 {
                break;
            }
        }
        assert!(
            saw_fan_overflow,
            "listener fanotify instance must degrade to FAN_Q_OVERFLOW on UID A OOM"
        );
    }

    /// Regression test for PR #499: a `FanotifyInstance` `EFAULT` rollback during
    /// `read_with_commit` while a concurrent event is emitted must prepend the
    /// rolled-back event ahead of the newly emitted event, preserving strict FIFO order.
    #[test]
    fn fanotify_efault_rollback_preserves_fifo_order_under_concurrent_emission() {
        mm::publish_heap_budgets();
        const TEST_FS_ID: u64 = 0x4991_0001;

        let id = create_fanotify_for_principal(
            FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_NONBLOCK,
            0,
            false,
            ResourcePrincipal::effective_host_uid(59_498, false),
        )
        .expect("create fanotify");
        struct CloseGuard(u64);
        impl Drop for CloseGuard {
            fn drop(&mut self) {
                close_fanotify(self.0);
            }
        }
        let _close = CloseGuard(id);
        let group = get_fanotify(id).expect("get fanotify");
        group
            .apply_mark(FAN_MARK_ADD, FAN_MODIFY, TEST_FS_ID, 0, 10)
            .expect("mark ino 10");
        group
            .apply_mark(FAN_MARK_ADD, FAN_MODIFY, TEST_FS_ID, 0, 20)
            .expect("mark ino 20");

        // Emit event 1 (ino = 10).
        assert!(group.handle_fs_event(TEST_FS_ID, 0, 10, FAN_MODIFY, None, None));

        // During read_with_commit of event 1, concurrently emit event 2 (ino = 20)
        // and fail the userspace copyout with EFAULT.
        let mut batch_files = None;
        let res = group.read_with_commit_inner(
            FANOTIFY_FID_RECORD_SIZE,
            true,
            None,
            None,
            &mut batch_files,
            |_buf| {
                assert!(group.handle_fs_event(TEST_FS_ID, 0, 20, FAN_MODIFY, None, None));
                Err(SyscallError::EFAULT)
            },
        );
        assert_eq!(res, Err(SyscallError::EFAULT));

        // Next read must return both events in exact FIFO order: ino 10 then ino 20.
        let mut observed_inos = alloc::vec::Vec::new();
        let n = group
            .read_with_commit_inner(
                FANOTIFY_FID_RECORD_SIZE * 2,
                true,
                None,
                None,
                &mut batch_files,
                |buf| {
                    let mut off = 0usize;
                    while off + FANOTIFY_FID_RECORD_SIZE <= buf.len() {
                        let fid =
                            &buf[off + FANOTIFY_METADATA_SIZE..off + FANOTIFY_FID_RECORD_SIZE];
                        let ino = u64::from_ne_bytes(fid[20..28].try_into().unwrap());
                        observed_inos.push(ino);
                        off += FANOTIFY_FID_RECORD_SIZE;
                    }
                    Ok(())
                },
            )
            .expect("read rolled-back + concurrent events");
        assert_eq!(n, FANOTIFY_FID_RECORD_SIZE * 2);
        assert_eq!(
            observed_inos,
            alloc::vec![10u64, 20u64],
            "EFAULT rollback under concurrent emission must preserve FIFO order"
        );
    }
}

#[cfg(all(test, feature = "host_harness"))]
#[path = "regression_tests/fs_notify_dispatch_uid.rs"]
mod fs_notify_dispatch_uid_regression_tests;
