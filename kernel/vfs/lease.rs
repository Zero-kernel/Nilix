//! VFS File Leases (`fcntl(F_SETLEASE)` / `fcntl(F_GETLEASE)`)
//!
//! Lease break notifications and blocking open/truncate waits (with per-inode
//! reader/writer counts replacing `Arc::strong_count`) are not yet wired into
//! all VFS open and truncate paths. Until full lease-break enforcement exists,
//! `F_SETLEASE` fails closed with `EINVAL` (matching Linux on filesystems
//! without lease support) so file servers are never falsely granted unbreakable
//! leases, while `F_GETLEASE` continues returning `F_UNLCK`.

use core::sync::atomic::{AtomicUsize, Ordering};
use kernel_core::process::ProcessId;
use kernel_core::syscall::SyscallError;
use mm::{AdmittedMap, AdmittedVec, HeapClass};
use spin::Mutex;

/// Linux `fcntl(2)` lease commands.
pub const F_SETLEASE: i32 = 1024;
pub const F_GETLEASE: i32 = 1025;

/// Linux lease types (matching `F_RDLCK`, `F_WRLCK`, `F_UNLCK`).
pub const F_RDLCK: i32 = 0;
pub const F_WRLCK: i32 = 1;
pub const F_UNLCK: i32 = 2;

const MAX_LEASES_PER_INODE: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LeaseRecord {
    ofd_id: u64,
    owner_pid: ProcessId,
    owner_group_id: u64,
    owner_mm_exec_gen: u64,
    lease_type: i32,
    breaking_to: Option<i32>,
}

static ACTIVE_LEASES: AtomicUsize = AtomicUsize::new(0);
static LEASE_TABLE: Mutex<AdmittedMap<(u64, u64), AdmittedVec<LeaseRecord>>> =
    Mutex::new(AdmittedMap::new(HeapClass::Vfs));

#[inline]
pub fn has_active_leases() -> bool {
    ACTIVE_LEASES.load(Ordering::Acquire) > 0
}

/// Set or release a file lease (`F_SETLEASE`) on `(fs_id, ino)` for `ofd_id`.
///
/// Fails closed with `EINVAL` until conflicting `open(2)`/`truncate(2)` paths
/// enforce blocking lease breaks and per-inode reader/writer counts replace
/// `Arc::strong_count` heuristics.
pub fn set_lease(
    _fs_id: u64,
    _ino: u64,
    _ofd_id: u64,
    _owner_pid: ProcessId,
    _owner_group_id: u64,
    _owner_mm_exec_gen: u64,
    _lease_type: i32,
    _is_writable_fd: bool,
    _other_openers_exist: bool,
) -> Result<(), SyscallError> {
    Err(SyscallError::EINVAL)
}

/// Query the current lease type (`F_GETLEASE`) held by `ofd_id` on `(fs_id, ino)`.
/// Returns `F_UNLCK` if no lease is held.
pub fn get_lease(fs_id: u64, ino: u64, ofd_id: u64) -> i32 {
    if !has_active_leases() {
        return F_UNLCK;
    }
    let tbl = LEASE_TABLE.lock();
    let Some(list) = tbl.get(&(fs_id, ino)) else {
        return F_UNLCK;
    };
    list.as_slice()
        .iter()
        .find(|r| r.ofd_id == ofd_id)
        .map(|r| r.breaking_to.unwrap_or(r.lease_type))
        .unwrap_or(F_UNLCK)
}

/// Release any lease held by `ofd_id` when the open file description closes.
#[inline]
pub fn release_leases_for_ofd(fs_id: u64, ino: u64, ofd_id: u64) {
    if !has_active_leases() {
        return;
    }
    let _ = set_lease(fs_id, ino, ofd_id, 0, 0, 0, F_UNLCK, false, false);
}

/// Release every lease owned by `ofd_id` across all inodes when the open file
/// description's `SharedFileOffset` drops.
pub fn release_leases_for_owner(ofd_id: u64) {
    if !has_active_leases() || ofd_id == 0 {
        return;
    }
    let mut tbl = LEASE_TABLE.lock();
    let mut empty_keys = AdmittedVec::new(HeapClass::Vfs);
    let mut released = 0usize;
    for (&key, list) in tbl.iter_mut() {
        let mut idx = 0;
        while idx < list.len() {
            if list.as_slice()[idx].ofd_id == ofd_id {
                list.remove(idx);
                released += 1;
            } else {
                idx += 1;
            }
        }
        if list.is_empty() {
            let _ = empty_keys.try_push(key);
        }
    }
    for &key in empty_keys.as_slice() {
        tbl.remove(&key);
    }
    if released > 0 {
        let _ = ACTIVE_LEASES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
            Some(v.saturating_sub(released))
        });
    }
}

/// Notify lease holders when a conflicting `open(2)` occurs on `(fs_id, ino)`.
/// Downgrades `F_WRLCK` -> `F_RDLCK` on read opens or breaks all leases on write opens
/// and signals lease owners with `SIGIO` outside the lease table lock.
pub fn break_leases_on_open(fs_id: u64, ino: u64, opening_for_write: bool) {
    if !has_active_leases() {
        return;
    }
    let mut notify_targets = [(0usize, 0u64, 0u64); MAX_LEASES_PER_INODE];
    let mut notify_len = 0usize;
    {
        let mut tbl = LEASE_TABLE.lock();
        let key = (fs_id, ino);
        let mut remove_inode = false;
        if let Some(list) = tbl.get_mut(&key) {
            let mut idx = 0;
            while idx < list.len() {
                let rec = list.as_slice()[idx];
                let conflicts = opening_for_write || rec.lease_type == F_WRLCK;
                if conflicts {
                    if notify_len < notify_targets.len()
                        && rec.owner_pid != 0
                        && rec.owner_group_id != 0
                    {
                        notify_targets[notify_len] =
                            (rec.owner_pid, rec.owner_group_id, rec.owner_mm_exec_gen);
                        notify_len += 1;
                    }
                    if opening_for_write {
                        list.remove(idx);
                        let _ =
                            ACTIVE_LEASES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                                Some(v.saturating_sub(1))
                            });
                        continue;
                    } else {
                        list.as_mut_slice()[idx].lease_type = F_RDLCK;
                        list.as_mut_slice()[idx].breaking_to = Some(F_RDLCK);
                    }
                }
                idx += 1;
            }
            remove_inode = list.is_empty();
        }
        if remove_inode {
            tbl.remove(&key);
        }
    }
    if let Ok(sigio) = kernel_core::signal::Signal::from_raw(29) {
        for &(pid, group_id, mm_exec_gen) in &notify_targets[..notify_len] {
            let _ = kernel_core::signal::send_signal_kernel_for_identity(
                pid,
                sigio,
                group_id,
                Some(mm_exec_gen),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_lease_setlease_fails_closed_with_einval_until_break_enforced() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let (fs, ino) = (999, 42);

        assert!(!has_active_leases());
        assert_eq!(get_lease(fs, ino, 1), F_UNLCK);
        assert_eq!(
            set_lease(fs, ino, 1, 0, 0, 0, F_WRLCK, true, false),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            set_lease(fs, ino, 1, 0, 0, 0, F_RDLCK, false, false),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            set_lease(fs, ino, 1, 0, 0, 0, F_UNLCK, false, false),
            Err(SyscallError::EINVAL)
        );
        assert!(!has_active_leases());
        assert_eq!(get_lease(fs, ino, 1), F_UNLCK);
        release_leases_for_ofd(fs, ino, 1);
        release_leases_for_owner(1);
        break_leases_on_open(fs, ino, true);
    }
}
