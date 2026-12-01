//! BSD advisory file locking (`flock(2)`) bound to open file descriptions.
//!
//! Each open file description (`SharedFileOffset`) lazily obtains a unique,
//! non-reusable monotonic `owner_id` on its first `flock(2)` call. All `dup*`/
//! `fork`/`clone` descriptors sharing that open file description share the same
//! `owner_id`, and dropping the final strong reference to `SharedFileOffset`
//! automatically calls [`release_owner`] to unlock any held locks.

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};
use kernel_core::SyscallError;
use spin::Mutex;

/// Linux `flock(2)` operation bits (`uapi/asm-generic/fcntl.h`).
pub const LOCK_SH: i32 = 1;
pub const LOCK_EX: i32 = 2;
pub const LOCK_NB: i32 = 4;
pub const LOCK_UN: i32 = 8;

/// Uniquely identifies an inode across mounted filesystems.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FlockKey {
    pub fs_id: u64,
    pub ino: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LockKind {
    Shared,
    Exclusive,
}

#[derive(Debug)]
struct InodeFlockState {
    key: FlockKey,
    kind: LockKind,
    owners: Vec<u64>,
}

/// Global BSD advisory lock table using strictly fallible `Vec::try_reserve`
/// storage so OOM returns `ENOMEM` cleanly without aborting the kernel.
struct FlockTable {
    entries: Vec<InodeFlockState>,
}

impl FlockTable {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Attempt a single non-blocking `flock` state transition.
    ///
    /// Returns `Ok(true)` if the operation completed, `Ok(false)` if it would
    /// block on another owner's conflicting lock, or `Err(ENOMEM)` on OOM.
    fn try_apply(
        &mut self,
        key: FlockKey,
        owner_id: u64,
        desired: Option<LockKind>,
    ) -> Result<bool, SyscallError> {
        let Some(kind) = desired else {
            // LOCK_UN: always succeeds immediately (idempotent if not held).
            self.unlock_one(key, owner_id);
            return Ok(true);
        };

        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            let state = &mut self.entries[pos];
            let already_held = state.owners.contains(&owner_id);
            match (state.kind, kind) {
                (LockKind::Shared, LockKind::Shared) => {
                    if already_held {
                        return Ok(true);
                    }
                    state
                        .owners
                        .try_reserve(1)
                        .map_err(|_| SyscallError::ENOMEM)?;
                    state.owners.push(owner_id);
                    Ok(true)
                }
                (LockKind::Exclusive, LockKind::Exclusive) => Ok(already_held),
                (LockKind::Exclusive, LockKind::Shared) => {
                    if already_held {
                        // Atomic downgrade EX -> SH.
                        state.kind = LockKind::Shared;
                        Ok(true)
                    } else {
                        Ok(false)
                    }
                }
                (LockKind::Shared, LockKind::Exclusive) => {
                    if already_held && state.owners.len() == 1 {
                        // Sole shared holder upgrades atomically SH -> EX.
                        state.kind = LockKind::Exclusive;
                        Ok(true)
                    } else {
                        Ok(false)
                    }
                }
            }
        } else {
            let mut owners = Vec::new();
            owners.try_reserve(1).map_err(|_| SyscallError::ENOMEM)?;
            self.entries
                .try_reserve(1)
                .map_err(|_| SyscallError::ENOMEM)?;
            owners.push(owner_id);
            self.entries.push(InodeFlockState { key, kind, owners });
            Ok(true)
        }
    }

    fn unlock_one(&mut self, key: FlockKey, owner_id: u64) {
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            self.entries[pos].owners.retain(|&id| id != owner_id);
            if self.entries[pos].owners.is_empty() {
                self.entries.swap_remove(pos);
            }
        }
    }

    fn release_owner(&mut self, owner_id: u64) {
        let mut idx = 0;
        while idx < self.entries.len() {
            self.entries[idx].owners.retain(|&id| id != owner_id);
            if self.entries[idx].owners.is_empty() {
                self.entries.swap_remove(idx);
            } else {
                idx += 1;
            }
        }
    }
}

static NEXT_FLOCK_OWNER_ID: AtomicU64 = AtomicU64::new(1);
static FLOCK_TABLE: Mutex<FlockTable> = Mutex::new(FlockTable::new());

/// Allocate a globally unique, non-zero monotonic owner ID for an open file
/// description (`SharedFileOffset`), failing closed with `ENOMEM` on wrap.
pub fn alloc_owner_id() -> Result<u64, SyscallError> {
    NEXT_FLOCK_OWNER_ID
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| SyscallError::ENOMEM)
}

/// Release every BSD advisory lock held by `owner_id` (invoked automatically
/// when the final strong reference to a locked `SharedFileOffset` drops).
pub fn release_owner(owner_id: u64) {
    if owner_id == 0 {
        return;
    }
    FLOCK_TABLE.lock().release_owner(owner_id);
}

#[inline]
fn flock_should_interrupt() -> bool {
    if let Some(pid) = kernel_core::current_pid() {
        kernel_core::process::wait_should_abort(pid)
            || kernel_core::signal::has_deliverable_signal(pid)
    } else {
        false
    }
}

/// Apply BSD `flock(2)` operation (`LOCK_SH`, `LOCK_EX`, `LOCK_UN`, optional `LOCK_NB`)
/// on `(key, owner_id)`.
pub fn apply_flock(key: FlockKey, owner_id: u64, operation: i32) -> Result<(), SyscallError> {
    let nonblock = (operation & LOCK_NB) != 0;
    let cmd = operation & !LOCK_NB;
    let desired = match cmd {
        LOCK_SH => Some(LockKind::Shared),
        LOCK_EX => Some(LockKind::Exclusive),
        LOCK_UN => None,
        _ => return Err(SyscallError::EINVAL),
    };

    loop {
        {
            let mut table = FLOCK_TABLE.lock();
            if table.try_apply(key, owner_id, desired)? {
                return Ok(());
            }
            if nonblock {
                return Err(SyscallError::EAGAIN);
            }
            // Linux BSD flock upgrade semantics: if this owner holds a shared
            // lock and must block waiting for an exclusive upgrade, release its
            // shared hold before sleeping to prevent ABBA deadlock with another
            // upgrading reader.
            if desired == Some(LockKind::Exclusive) {
                table.unlock_one(key, owner_id);
            }
        }

        if flock_should_interrupt() {
            return Err(SyscallError::EINTR);
        }
        kernel_core::scheduler_hook::drain_and_force_reschedule();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flock_shared_exclusive_upgrade_downgrade_and_release() {
        let mut table = FlockTable::new();
        let key = FlockKey { fs_id: 7, ino: 42 };

        // Two distinct open file descriptions acquire LOCK_SH concurrently.
        assert_eq!(table.try_apply(key, 1, Some(LockKind::Shared)), Ok(true));
        assert_eq!(table.try_apply(key, 2, Some(LockKind::Shared)), Ok(true));
        // Idempotent re-lock succeeds.
        assert_eq!(table.try_apply(key, 1, Some(LockKind::Shared)), Ok(true));
        // Exclusive lock conflicts while both readers hold LOCK_SH.
        assert_eq!(
            table.try_apply(key, 1, Some(LockKind::Exclusive)),
            Ok(false)
        );
        assert_eq!(
            table.try_apply(key, 3, Some(LockKind::Exclusive)),
            Ok(false)
        );

        // Release owner 2 -> sole remaining reader owner 1 upgrades atomically SH -> EX.
        table.release_owner(2);
        assert_eq!(table.try_apply(key, 1, Some(LockKind::Exclusive)), Ok(true));
        // Exclusive blocks both SH and EX from other owners.
        assert_eq!(table.try_apply(key, 3, Some(LockKind::Shared)), Ok(false));
        assert_eq!(
            table.try_apply(key, 3, Some(LockKind::Exclusive)),
            Ok(false)
        );

        // Downgrade EX -> SH allows owner 3 to acquire SH.
        assert_eq!(table.try_apply(key, 1, Some(LockKind::Shared)), Ok(true));
        assert_eq!(table.try_apply(key, 3, Some(LockKind::Shared)), Ok(true));

        // Explicit unlock + release_owner prunes all entries completely.
        assert_eq!(table.try_apply(key, 1, None), Ok(true));
        table.release_owner(3);
        assert!(table.entries.is_empty());
    }
}
