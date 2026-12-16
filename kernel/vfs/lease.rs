//! VFS File Leases (`fcntl(F_SETLEASE)` / `fcntl(F_GETLEASE)`)
//!
//! Implements Linux `fs/locks.c` file lease semantics keyed by canonical
//! `(fs_id, ino)` and open-file-description identity (`ofd_id`):
//! - `F_RDLCK` (0): shared read lease; succeeds when no conflicting write lease
//!   or writable opener exists (else `EAGAIN`).
//! - `F_WRLCK` (1): exclusive write lease; succeeds when no other lease or
//!   external open file description conflicts (else `EAGAIN`).
//! - `F_UNLCK` (2): releases the caller's lease on this open file description.
//! - Zero-overhead atomic fast path (`ACTIVE_LEASES`) skips lock acquisition on
//!   normal FD close/open when no leases exist.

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

const MAX_LEASED_INODES: usize = 1024;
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
/// `other_openers_exist` indicates whether any other open file description
/// currently references this inode (`Arc::strong_count` > 1).
pub fn set_lease(
    fs_id: u64,
    ino: u64,
    ofd_id: u64,
    owner_pid: ProcessId,
    owner_group_id: u64,
    owner_mm_exec_gen: u64,
    lease_type: i32,
    is_writable_fd: bool,
    other_openers_exist: bool,
) -> Result<(), SyscallError> {
    if !matches!(lease_type, F_RDLCK | F_WRLCK | F_UNLCK) {
        return Err(SyscallError::EINVAL);
    }
    // Linux: F_RDLCK cannot be taken on a writable FD unless no writers exist;
    // F_WRLCK requires exclusive access (no other open file descriptions).
    if lease_type == F_WRLCK && other_openers_exist {
        return Err(SyscallError::EAGAIN);
    }
    if lease_type == F_RDLCK && is_writable_fd {
        return Err(SyscallError::EAGAIN);
    }

    let mut tbl = LEASE_TABLE.lock();
    let key = (fs_id, ino);

    if lease_type == F_UNLCK {
        let mut remove_inode = false;
        if let Some(list) = tbl.get_mut(&key) {
            if let Some(pos) = list.as_slice().iter().position(|r| r.ofd_id == ofd_id) {
                list.remove(pos);
                let _ = ACTIVE_LEASES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                    Some(v.saturating_sub(1))
                });
            }
            remove_inode = list.is_empty();
        }
        if remove_inode {
            tbl.remove(&key);
        }
        return Ok(());
    }

    // Check conflicts against existing leases held by OTHER open file descriptions.
    if let Some(list) = tbl.get(&key) {
        for rec in list.as_slice() {
            if rec.ofd_id == ofd_id {
                continue;
            }
            if lease_type == F_WRLCK || rec.lease_type == F_WRLCK {
                return Err(SyscallError::EAGAIN);
            }
        }
    }

    // Update existing lease for `ofd_id` in place if present.
    if let Some(list) = tbl.get_mut(&key) {
        if let Some(rec) = list.as_mut_slice().iter_mut().find(|r| r.ofd_id == ofd_id) {
            rec.lease_type = lease_type;
            rec.owner_pid = owner_pid;
            rec.owner_group_id = owner_group_id;
            rec.owner_mm_exec_gen = owner_mm_exec_gen;
            rec.breaking_to = None;
            return Ok(());
        }
        if list.len() >= MAX_LEASES_PER_INODE {
            return Err(SyscallError::ENOMEM);
        }
        list.try_push(LeaseRecord {
            ofd_id,
            owner_pid,
            owner_group_id,
            owner_mm_exec_gen,
            lease_type,
            breaking_to: None,
        })
        .map_err(|_| SyscallError::ENOMEM)?;
    } else {
        if tbl.len() >= MAX_LEASED_INODES {
            return Err(SyscallError::ENOMEM);
        }
        let mut list = AdmittedVec::new(HeapClass::Vfs);
        list.try_push(LeaseRecord {
            ofd_id,
            owner_pid,
            owner_group_id,
            owner_mm_exec_gen,
            lease_type,
            breaking_to: None,
        })
        .map_err(|_| SyscallError::ENOMEM)?;
        tbl.try_insert(key, list)
            .map_err(|_| SyscallError::ENOMEM)?;
    }

    let _ = ACTIVE_LEASES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| v.checked_add(1));
    Ok(())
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
    fn file_lease_acquire_conflict_downgrade_and_release() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let (fs, ino) = (999, 42);

        assert_eq!(get_lease(fs, ino, 1), F_UNLCK);
        // Exclusive write lease fails if other openers exist.
        assert_eq!(
            set_lease(fs, ino, 1, 0, 0, 0, F_WRLCK, true, true),
            Err(SyscallError::EAGAIN)
        );
        // Succeeds when sole opener.
        assert_eq!(set_lease(fs, ino, 1, 0, 0, 0, F_WRLCK, true, false), Ok(()));
        assert_eq!(get_lease(fs, ino, 1), F_WRLCK);

        // Second OFD cannot take F_RDLCK while F_WRLCK is active.
        assert_eq!(
            set_lease(fs, ino, 2, 0, 0, 0, F_RDLCK, false, true),
            Err(SyscallError::EAGAIN)
        );

        // Read open downgrades F_WRLCK -> F_RDLCK.
        break_leases_on_open(fs, ino, false);
        assert_eq!(get_lease(fs, ino, 1), F_RDLCK);

        // Now second OFD CAN take a shared F_RDLCK.
        assert_eq!(set_lease(fs, ino, 2, 0, 0, 0, F_RDLCK, false, true), Ok(()));
        assert_eq!(get_lease(fs, ino, 2), F_RDLCK);

        // Write open breaks all leases.
        break_leases_on_open(fs, ino, true);
        assert_eq!(get_lease(fs, ino, 1), F_UNLCK);
        assert_eq!(get_lease(fs, ino, 2), F_UNLCK);
    }
}
