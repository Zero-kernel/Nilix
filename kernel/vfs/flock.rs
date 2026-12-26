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
//! `mm::AdmittedMap`, reclaiming empty allocations on unlock/release. Blocking
//! callers park on `kernel_core::wait_key::PollWaitGuard` (`WaitKey::Flock`)
//! rather than spinning, preventing priority-inversion livelocks.

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use kernel_core::wait_key::{self, PollWaitGuard, WaitKey};
use kernel_core::SyscallError;
use mm::heap_admission::FileLockCharge;
use mm::{AdmittedMap, HeapClass};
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

pub(crate) const LOCK_SHARDS: usize = 64;

pub(crate) fn shard_index(fs_id: u64, ino: u64) -> usize {
    let mixed = fs_id.rotate_left(23) ^ ino;
    (mixed.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize
}

/// Preserve the original system-wide inode ceiling across shards without
/// partitioning capacity among them. Failed insertion drops its permit.
pub(crate) struct LockedInode(&'static AtomicUsize);

impl LockedInode {
    pub(crate) fn reserve(count: &'static AtomicUsize, max: usize) -> Result<Self, SyscallError> {
        count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < max).then_some(n + 1)
            })
            .map_err(|_| SyscallError::ENOLCK)?;
        Ok(Self(count))
    }
}

impl Drop for LockedInode {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct InodeFlockState {
    kind: LockKind,
    owners: usize,
    _permit: LockedInode,
}

/// Outcome of a single non-blocking `try_apply` attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ApplyOutcome {
    /// Lock acquired or released; `wake_waiters` is true on unlock or EX->SH downgrade.
    Done { wake_waiters: bool },
    /// Conflicting lock held by another owner.
    WouldBlock,
}

/// Both indexes are owned by one inode shard. Each (owner, key) row
/// pays for one hold, including the first owner of a shared lock.
struct FlockTable {
    entries: AdmittedMap<FlockKey, InodeFlockState>,
    holds: AdmittedMap<(u64, FlockKey), FileLockCharge>,
}

static LOCKED_INODES: AtomicUsize = AtomicUsize::new(0);

impl FlockTable {
    const fn new() -> Self {
        Self {
            entries: AdmittedMap::new(HeapClass::Vfs),
            holds: AdmittedMap::new(HeapClass::Vfs),
        }
    }

    fn try_apply(
        &mut self,
        key: FlockKey,
        owner_id: u64,
        desired: Option<LockKind>,
    ) -> Result<ApplyOutcome, SyscallError> {
        let Some(kind) = desired else {
            return Ok(ApplyOutcome::Done {
                wake_waiters: self.unlock_one(key, owner_id),
            });
        };
        let hold = (owner_id, key);
        if let Some(state) = self.entries.get_mut(&key) {
            if self.holds.contains_key(&hold) {
                if kind == LockKind::Exclusive && state.owners != 1 {
                    return Ok(ApplyOutcome::WouldBlock);
                }
                let wake_waiters = state.kind == LockKind::Exclusive && kind == LockKind::Shared;
                state.kind = kind;
                return Ok(ApplyOutcome::Done { wake_waiters });
            }
            if kind == LockKind::Exclusive || state.kind == LockKind::Exclusive {
                return Ok(ApplyOutcome::WouldBlock);
            }
            if state.owners >= MAX_FLOCK_OWNERS_PER_INODE {
                return Err(SyscallError::ENOLCK);
            }
            let charge = FileLockCharge::try_new().ok_or(SyscallError::ENOLCK)?;
            self.holds
                .try_insert(hold, charge)
                .map_err(|_| SyscallError::ENOMEM)?;
            state.owners += 1;
        } else {
            let permit = LockedInode::reserve(&LOCKED_INODES, MAX_FLOCK_INODES)?;
            let charge = FileLockCharge::try_new().ok_or(SyscallError::ENOLCK)?;
            // Keep the new backing detached until the owner index admits the hold.
            let capacity = self
                .entries
                .prepare_capacity_for(1)
                .map_err(|_| SyscallError::ENOMEM)?;
            self.holds
                .try_insert(hold, charge)
                .map_err(|_| SyscallError::ENOMEM)?;
            if let Some(prepared) = capacity {
                if self.entries.install_prepared(prepared).is_err() {
                    self.holds.remove(&hold);
                    return Err(SyscallError::ENOMEM);
                }
            }
            if self
                .entries
                .insert_unique_reserved(
                    key,
                    InodeFlockState {
                        kind,
                        owners: 1,
                        _permit: permit,
                    },
                )
                .is_err()
            {
                self.holds.remove(&hold);
                return Err(SyscallError::ENOLCK);
            }
        }
        Ok(ApplyOutcome::Done {
            wake_waiters: false,
        })
    }

    fn unlock_one(&mut self, key: FlockKey, owner_id: u64) -> bool {
        if self.holds.remove(&(owner_id, key)).is_none() {
            return false;
        }
        let state = self
            .entries
            .get_mut(&key)
            .expect("flock hold without inode");
        state.owners -= 1;
        if state.owners == 0 {
            self.entries.remove(&key);
        }
        true
    }

    fn release_owner(&mut self, owner: u64, wake: &mut [FlockKey]) -> (usize, bool) {
        let first = (owner, FlockKey { fs_id: 0, ino: 0 });
        let last = (
            owner,
            FlockKey {
                fs_id: u64::MAX,
                ino: u64::MAX,
            },
        );
        let mut count = 0;
        let mut more = false;
        for ((_, key), _) in self.holds.range(first..=last) {
            if count == wake.len() {
                more = true;
                break;
            }
            wake[count] = *key;
            count += 1;
        }
        for &key in &wake[..count] {
            self.unlock_one(key, owner);
        }
        (count, more)
    }
}

static NEXT_FLOCK_OWNER_ID: AtomicU64 = AtomicU64::new(1);
static FLOCK_TABLE: [Mutex<FlockTable>; LOCK_SHARDS] =
    [const { Mutex::new(FlockTable::new()) }; LOCK_SHARDS];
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
    for shard in &FLOCK_TABLE {
        loop {
            let (count, more) = shard.lock().release_owner(owner_id, &mut keys);
            for key in &keys[..count] {
                notify_flock_waiters_if_any(*key);
            }
            if !more {
                break;
            }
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
    let mut table = FLOCK_TABLE[shard_index(key.fs_id, key.ino)].lock();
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
        let mut table = FLOCK_TABLE[shard_index(key.fs_id, key.ino)].lock();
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
    let _wait_charge = FileLockCharge::try_waiter().ok_or(SyscallError::ENOLCK)?;
    let _waiter_guard = FlockWaiterGuard::enter();
    let wait_guard = PollWaitGuard::try_acquire(&[wkey]);

    loop {
        if let Some(ref guard) = wait_guard {
            guard.prepare_scan();
        }

        let wake_on_upgrade_drop = {
            let mut table = FLOCK_TABLE[shard_index(key.fs_id, key.ino)].lock();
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
        for ino in 50..91 {
            let entry = FlockKey { fs_id: 7, ino };
            table.try_apply(entry, 11, Some(LockKind::Shared)).unwrap();
            table.try_apply(entry, 12, Some(LockKind::Shared)).unwrap();
        }
        for owner in [11, 12] {
            let mut woken = 0;
            loop {
                let (n, more) = table.release_owner(owner, &mut wake_buf);
                for w in &wake_buf[..n] {
                    assert_eq!(w.ino, 50 + woken);
                    woken += 1;
                }
                if !more {
                    break;
                }
            }
            assert_eq!(woken, 41);
            if owner == 11 {
                assert_eq!(table.entries.len(), 41);
            }
        }
        assert!(table.entries.is_empty());
        assert!(table.holds.is_empty());
    }

    #[test]
    fn flock_per_uid_quota_isolates_tenants_and_releases_on_unlock() {
        use mm::heap_admission::{set_current_owner, HeapOwner};

        struct CurrentOwnerGuard;
        impl Drop for CurrentOwnerGuard {
            fn drop(&mut self) {
                set_current_owner(None);
            }
        }

        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut table = FlockTable::new();
        let owner_a = HeapOwner::try_new_for_uid(46451).expect("flock tenant A");
        let owner_b = HeapOwner::try_new_for_uid(46452).expect("flock tenant B");
        let key_shared = FlockKey { fs_id: 9, ino: 100 };
        let key_a_extra = FlockKey { fs_id: 9, ino: 101 };
        let key_b_only = FlockKey { fs_id: 9, ino: 200 };

        let _owner_guard = CurrentOwnerGuard;
        set_current_owner(Some(owner_a.clone()));

        // Acquire one lock as tenant A, then exhaust the remaining per-UID flock
        // units for tenant A.
        assert_eq!(
            table.try_apply(key_shared, 1001, Some(LockKind::Shared)),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );
        let mut quota_filler = FileLockCharge::try_new().expect("tenant A filler unit");
        assert!(quota_filler.try_resize(FileLockCharge::MAX_UNITS - 1));

        // Exhausted tenant A fails closed with ENOLCK on both new-inode and
        // existing-inode paths without leaking entries or holds.
        assert_eq!(
            table.try_apply(key_a_extra, 1001, Some(LockKind::Exclusive)),
            Err(SyscallError::ENOLCK)
        );
        assert_eq!(
            table.try_apply(key_shared, 1002, Some(LockKind::Shared)),
            Err(SyscallError::ENOLCK)
        );
        assert_eq!(table.entries.len(), 1);
        assert_eq!(table.holds.len(), 1);

        // Tenant B (separate UID) is completely unaffected by tenant A's quota.
        set_current_owner(Some(owner_b.clone()));
        assert_eq!(
            table.try_apply(key_shared, 2001, Some(LockKind::Shared)),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );
        assert_eq!(
            table.try_apply(key_b_only, 2001, Some(LockKind::Exclusive)),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );

        // Unlocking tenant A's hold immediately returns its unit so tenant A can
        // lock another inode without dropping the rest of its quota.
        set_current_owner(Some(owner_a));
        assert_eq!(
            table.try_apply(key_shared, 1001, None),
            Ok(ApplyOutcome::Done { wake_waiters: true })
        );
        assert_eq!(
            table.try_apply(key_a_extra, 1001, Some(LockKind::Exclusive)),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );

        let mut wake_buf = [FlockKey { fs_id: 0, ino: 0 }; 8];
        let (n_a, more_a) = table.release_owner(1001, &mut wake_buf);
        assert_eq!((n_a, more_a), (1, false));
        let (n_b, more_b) = table.release_owner(2001, &mut wake_buf);
        assert_eq!((n_b, more_b), (2, false));
        assert!(table.entries.is_empty());
        assert!(table.holds.is_empty());

        drop(quota_filler);
        assert!(FileLockCharge::try_new().is_some());
    }
}
