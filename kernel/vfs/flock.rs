//! BSD advisory file locking (`flock(2)`) bound to open file descriptions.
//!
//! Each open file description (`SharedFileOffset`) lazily obtains a unique,
//! non-reusable monotonic `owner_id` on its first `flock(2)` lock call. All
//! `dup*`/`fork`/`clone` descriptors sharing that open file description share
//! the same `owner_id`, and dropping the final strong reference to
//! `SharedFileOffset` automatically calls [`release_owner`] to unlock any held
//! locks and wake waiting tasks.
//!
//! Storage is bounded and heap-admitted under `HeapClass::Vfs` via
//! `mm::AdmittedVec`, reclaiming empty allocations on unlock/release. Blocking
//! callers park on `kernel_core::wait_key::PollWaitGuard` (`WaitKey::Flock`)
//! rather than spinning, preventing priority-inversion livelocks.

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use kernel_core::wait_key::{self, PollWaitGuard, WaitKey};
use kernel_core::SyscallError;
use mm::{AdmittedVec, HeapClass};
use spin::Mutex;

/// Linux `flock(2)` operation bits (`uapi/asm-generic/fcntl.h`).
pub const LOCK_SH: i32 = 1;
pub const LOCK_EX: i32 = 2;
pub const LOCK_NB: i32 = 4;
pub const LOCK_UN: i32 = 8;

/// Hard upper bounds on concurrent locked inodes and shared owners per inode
/// (in addition to `HeapClass::Vfs` byte admission).
const MAX_FLOCK_INODES: usize = 32_768;
const MAX_FLOCK_OWNERS_PER_INODE: usize = 16_384;

/// Uniquely identifies an inode across mounted filesystems.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FlockKey {
    pub fs_id: u64,
    pub ino: u64,
}

impl FlockKey {
    /// Deterministic 64-bit wait-key hash for `WaitKey::Flock`.
    #[inline]
    pub fn wait_key(self) -> WaitKey {
        let mixed = self
            .fs_id
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(17)
            ^ self.ino.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        WaitKey::Flock(mixed ^ (mixed >> 31))
    }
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
    /// Primary lock holder stored inline (zero heap allocation for exclusive
    /// locks and single-owner shared locks).
    primary_owner: u64,
    /// Additional shared lock holders beyond `primary_owner`.
    extra_owners: AdmittedVec<u64>,
}

impl InodeFlockState {
    #[inline]
    fn contains_owner(&self, owner_id: u64) -> bool {
        self.primary_owner == owner_id || self.extra_owners.as_slice().contains(&owner_id)
    }

    #[inline]
    fn owner_count(&self) -> usize {
        1 + self.extra_owners.len()
    }

    /// Removes `owner_id` if present. Returns `(was_removed, is_now_empty)`.
    #[inline]
    fn remove_owner(&mut self, owner_id: u64) -> (bool, bool) {
        if self.primary_owner == owner_id {
            if let Some(promoted) = self.extra_owners.pop() {
                self.primary_owner = promoted;
                return (true, false);
            }
            return (true, true);
        }
        if !self.extra_owners.is_empty() {
            let before = self.extra_owners.len();
            self.extra_owners.retain(|&id| id != owner_id);
            return (self.extra_owners.len() != before, false);
        }
        (false, false)
    }
}

/// Outcome of a single non-blocking `try_apply` attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ApplyOutcome {
    /// Lock acquired or released; `wake_waiters` is true on unlock or EX->SH downgrade.
    Done { wake_waiters: bool },
    /// Conflicting lock held by another owner.
    WouldBlock,
}

/// Global BSD advisory lock table backed by `mm::AdmittedVec` (`HeapClass::Vfs`).
struct FlockTable {
    entries: AdmittedVec<InodeFlockState>,
}

impl FlockTable {
    const fn new() -> Self {
        Self {
            entries: AdmittedVec::new(HeapClass::Vfs),
        }
    }

    fn try_apply(
        &mut self,
        key: FlockKey,
        owner_id: u64,
        desired: Option<LockKind>,
    ) -> Result<ApplyOutcome, SyscallError> {
        let Some(kind) = desired else {
            // LOCK_UN: always succeeds immediately (idempotent if not held).
            let released = self.unlock_one(key, owner_id);
            return Ok(ApplyOutcome::Done {
                wake_waiters: released,
            });
        };

        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            let state = &mut self.entries[pos];
            let already_held = state.contains_owner(owner_id);
            match (state.kind, kind) {
                (LockKind::Shared, LockKind::Shared) => {
                    if already_held {
                        return Ok(ApplyOutcome::Done {
                            wake_waiters: false,
                        });
                    }
                    if state.owner_count() >= MAX_FLOCK_OWNERS_PER_INODE {
                        return Err(SyscallError::ENOLCK);
                    }
                    state
                        .extra_owners
                        .try_push(owner_id)
                        .map_err(|_| SyscallError::ENOMEM)?;
                    Ok(ApplyOutcome::Done {
                        wake_waiters: false,
                    })
                }
                (LockKind::Exclusive, LockKind::Exclusive) => {
                    if already_held {
                        Ok(ApplyOutcome::Done {
                            wake_waiters: false,
                        })
                    } else {
                        Ok(ApplyOutcome::WouldBlock)
                    }
                }
                (LockKind::Exclusive, LockKind::Shared) => {
                    if already_held {
                        // Atomic downgrade EX -> SH wakes blocked shared waiters.
                        state.kind = LockKind::Shared;
                        Ok(ApplyOutcome::Done { wake_waiters: true })
                    } else {
                        Ok(ApplyOutcome::WouldBlock)
                    }
                }
                (LockKind::Shared, LockKind::Exclusive) => {
                    if already_held && state.owner_count() == 1 {
                        // Sole shared holder upgrades atomically SH -> EX.
                        state.kind = LockKind::Exclusive;
                        Ok(ApplyOutcome::Done {
                            wake_waiters: false,
                        })
                    } else {
                        Ok(ApplyOutcome::WouldBlock)
                    }
                }
            }
        } else {
            if self.entries.len() >= MAX_FLOCK_INODES {
                return Err(SyscallError::ENOLCK);
            }
            self.entries
                .try_push(InodeFlockState {
                    key,
                    kind,
                    primary_owner: owner_id,
                    extra_owners: AdmittedVec::new(HeapClass::Vfs),
                })
                .map_err(|_| SyscallError::ENOMEM)?;
            Ok(ApplyOutcome::Done {
                wake_waiters: false,
            })
        }
    }

    fn unlock_one(&mut self, key: FlockKey, owner_id: u64) -> bool {
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            let (removed, empty) = self.entries[pos].remove_owner(owner_id);
            if empty {
                let _ = self.entries.remove_retaining_capacity(pos);
            }
            return removed;
        }
        false
    }

    /// Release all locks held by `owner_id`, populating up to `wake_out.len()`
    /// released keys so the caller wakes waiters strictly outside `FLOCK_TABLE`.
    /// Returns `(count_written, overflowed)`.
    fn release_owner(&mut self, owner_id: u64, wake_out: &mut [FlockKey]) -> (usize, bool) {
        let mut wake_count = 0usize;
        let mut overflowed = false;
        let mut idx = 0usize;
        while idx < self.entries.len() {
            let key = self.entries[idx].key;
            let (removed, empty) = self.entries[idx].remove_owner(owner_id);
            if removed {
                if wake_count < wake_out.len() {
                    wake_out[wake_count] = key;
                    wake_count += 1;
                } else {
                    overflowed = true;
                }
            }
            if empty {
                let _ = self.entries.remove_retaining_capacity(idx);
            } else {
                idx += 1;
            }
        }
        (wake_count, overflowed)
    }
}

static NEXT_FLOCK_OWNER_ID: AtomicU64 = AtomicU64::new(1);
static FLOCK_TABLE: Mutex<FlockTable> = Mutex::new(FlockTable::new());
static FLOCK_WAITERS: AtomicUsize = AtomicUsize::new(0);

struct FlockWaiterGuard;

impl FlockWaiterGuard {
    #[inline]
    fn enter() -> Self {
        // lint-fetch-add: allow (bounded waiter presence counter, paired with fetch_sub)
        FLOCK_WAITERS.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for FlockWaiterGuard {
    #[inline]
    fn drop(&mut self) {
        FLOCK_WAITERS.fetch_sub(1, Ordering::AcqRel);
    }
}

#[inline]
fn notify_flock_waiters_if_any(key: FlockKey) {
    if FLOCK_WAITERS.load(Ordering::Acquire) != 0 {
        wait_key::notify_wait_key(key.wait_key());
    }
}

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
/// when the final strong reference to a locked `SharedFileOffset` drops) and
/// wake any blocked waiters strictly outside `FLOCK_TABLE`.
pub fn release_owner(owner_id: u64) {
    if owner_id == 0 {
        return;
    }
    let mut keys = [FlockKey { fs_id: 0, ino: 0 }; 32];
    let (count, overflowed) = FLOCK_TABLE.lock().release_owner(owner_id, &mut keys);
    for key in &keys[..count] {
        notify_flock_waiters_if_any(*key);
    }
    if overflowed {
        for key in &keys[..count] {
            notify_flock_waiters_if_any(*key);
        }
    }
}

#[inline]
fn flock_should_interrupt() -> bool {
    if let Some(pid) = kernel_core::current_pid() {
        kernel_core::syscall::should_interrupt_blocking_wait(pid)
    } else {
        false
    }
}

/// Non-blocking / uncontended fast path for `flock(2)`.
///
/// Returns `Some(Ok(()))` or `Some(Err(e))` when the operation settles without
/// blocking, or `None` when the lock is contested and requires blocking.
pub fn try_apply_flock_nonblock(
    key: FlockKey,
    owner_id: u64,
    operation: i32,
) -> Option<Result<(), SyscallError>> {
    let nonblock = (operation & LOCK_NB) != 0;
    let cmd = operation & !LOCK_NB;
    let desired = match cmd {
        LOCK_SH => Some(LockKind::Shared),
        LOCK_EX => Some(LockKind::Exclusive),
        LOCK_UN => None,
        _ => return Some(Err(SyscallError::EINVAL)),
    };
    let mut table = FLOCK_TABLE.lock();
    match table.try_apply(key, owner_id, desired) {
        Ok(ApplyOutcome::Done { wake_waiters }) => {
            drop(table);
            if wake_waiters {
                notify_flock_waiters_if_any(key);
            }
            Some(Ok(()))
        }
        Ok(ApplyOutcome::WouldBlock) => {
            if nonblock {
                Some(Err(SyscallError::EAGAIN))
            } else {
                None
            }
        }
        Err(e) => Some(Err(e)),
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
    let wkey = key.wait_key();

    // Fast uncontended / non-blocking attempt without touching PollWaitGuard.
    {
        let mut table = FLOCK_TABLE.lock();
        match table.try_apply(key, owner_id, desired)? {
            ApplyOutcome::Done { wake_waiters } => {
                drop(table);
                if wake_waiters {
                    notify_flock_waiters_if_any(key);
                }
                return Ok(());
            }
            ApplyOutcome::WouldBlock => {
                if nonblock {
                    return Err(SyscallError::EAGAIN);
                }
            }
        }
    }

    // Event-driven sleep via zero-heap PollWaitGuard (avoids busy-wait livelock).
    let _waiter_guard = FlockWaiterGuard::enter();
    let wait_guard = PollWaitGuard::try_acquire(&[wkey]);

    loop {
        if let Some(ref guard) = wait_guard {
            guard.prepare_scan();
        }

        let wake_on_upgrade_drop = {
            let mut table = FLOCK_TABLE.lock();
            match table.try_apply(key, owner_id, desired)? {
                ApplyOutcome::Done { wake_waiters } => {
                    drop(table);
                    if wake_waiters {
                        wait_key::notify_wait_key(wkey);
                    }
                    return Ok(());
                }
                ApplyOutcome::WouldBlock => {
                    // Linux BSD flock upgrade semantics: if this owner holds a
                    // shared lock and must block waiting for an exclusive upgrade,
                    // release its shared hold before sleeping to prevent ABBA
                    // deadlock with another upgrading reader.
                    if desired == Some(LockKind::Exclusive) {
                        table.unlock_one(key, owner_id)
                    } else {
                        false
                    }
                }
            }
        };

        if wake_on_upgrade_drop {
            wait_key::notify_wait_key(wkey);
        }

        if flock_should_interrupt() {
            return Err(SyscallError::EINTR);
        }

        if let Some(ref guard) = wait_guard {
            // Park in Blocked state until notify_wait_key(wkey) or signal.
            let _ = guard.wait_with_timeout(None);
        } else {
            // All 64 PollWaitGuard slots busy: yield with a bounded backoff.
            kernel_core::scheduler_hook::drain_and_force_reschedule();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flock_shared_exclusive_upgrade_downgrade_and_release() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let mut table = FlockTable::new();
        let key = FlockKey { fs_id: 7, ino: 42 };
        let mut wake_buf = [FlockKey { fs_id: 0, ino: 0 }; 8];

        // Two distinct open file descriptions acquire LOCK_SH concurrently.
        assert_eq!(
            table.try_apply(key, 1, Some(LockKind::Shared)),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );
        assert_eq!(
            table.try_apply(key, 2, Some(LockKind::Shared)),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );
        // Idempotent re-lock succeeds.
        assert_eq!(
            table.try_apply(key, 1, Some(LockKind::Shared)),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );
        // Exclusive lock conflicts while both readers hold LOCK_SH.
        assert_eq!(
            table.try_apply(key, 1, Some(LockKind::Exclusive)),
            Ok(ApplyOutcome::WouldBlock)
        );
        assert_eq!(
            table.try_apply(key, 3, Some(LockKind::Exclusive)),
            Ok(ApplyOutcome::WouldBlock)
        );

        // Release owner 2 -> sole remaining reader owner 1 upgrades atomically SH -> EX.
        let (n, overflow) = table.release_owner(2, &mut wake_buf);
        assert_eq!((n, overflow), (1, false));
        assert_eq!(wake_buf[0], key);
        assert_eq!(
            table.try_apply(key, 1, Some(LockKind::Exclusive)),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );
        // Exclusive blocks both SH and EX from other owners.
        assert_eq!(
            table.try_apply(key, 3, Some(LockKind::Shared)),
            Ok(ApplyOutcome::WouldBlock)
        );
        assert_eq!(
            table.try_apply(key, 3, Some(LockKind::Exclusive)),
            Ok(ApplyOutcome::WouldBlock)
        );

        // Downgrade EX -> SH wakes waiters and allows owner 3 to acquire SH.
        assert_eq!(
            table.try_apply(key, 1, Some(LockKind::Shared)),
            Ok(ApplyOutcome::Done { wake_waiters: true })
        );
        assert_eq!(
            table.try_apply(key, 3, Some(LockKind::Shared)),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );

        // Explicit unlock + release_owner prunes all entries completely.
        assert_eq!(
            table.try_apply(key, 1, None),
            Ok(ApplyOutcome::Done { wake_waiters: true })
        );
        let (n, _) = table.release_owner(3, &mut wake_buf);
        assert_eq!(n, 1);
        assert!(table.entries.is_empty());
    }
}
