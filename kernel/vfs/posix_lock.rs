//! POSIX (`F_GETLK`/`F_SETLK`/`F_SETLKW`) and Open File Description
//! (`F_OFD_GETLK`/`F_OFD_SETLK`/`F_OFD_SETLKW`) byte-range advisory file locks.
//!
//! # Semantics
//! - **POSIX process locks** (`LockOwner::Process(tgid)`): owned by the calling
//!   thread group (`tgid`), NOT inherited across `fork(2)`, and released on
//!   *any* `close(2)` (or `dup2`/`dup3` overwrite / `O_CLOEXEC` / process exit)
//!   of a descriptor referring to the locked inode by that process.
//! - **OFD locks** (`LockOwner::Ofd(owner_id)`): owned by the open file
//!   description (`SharedFileOffset`), shared across `dup*`/`fork`, conflicting
//!   with other open file descriptions even within the same process, and
//!   released only when the final strong reference to `SharedFileOffset` drops.
//! - **Range operations**: exact inclusive `[start, end]` byte-range splitting,
//!   adjacent/overlapping same-owner coalescing, atomic upgrade/downgrade, and
//!   partial unlock.
//! - **Deadlock detection**: blocking `F_SETLKW` / `F_OFD_SETLKW` requests
//!   traverse the wait-for graph (bounded stack BFS, zero heap allocation) and
//!   immediately return `EDEADLK` if waiting would form a cycle.

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use kernel_core::wait_key::{self, PollWaitGuard, WaitKey};
use kernel_core::SyscallError;
use mm::{AdmittedVec, HeapClass};
use spin::Mutex;

/// Linux x86_64 `fcntl(2)` advisory record-lock commands (`uapi/asm-generic/fcntl.h`).
pub const F_GETLK: i32 = 5;
pub const F_SETLK: i32 = 6;
pub const F_SETLKW: i32 = 7;
pub const F_OFD_GETLK: i32 = 36;
pub const F_OFD_SETLK: i32 = 37;
pub const F_OFD_SETLKW: i32 = 38;

/// Linux `flock.l_type` values (`uapi/asm-generic/fcntl.h`).
pub const F_RDLCK: i16 = 0;
pub const F_WRLCK: i16 = 1;
pub const F_UNLCK: i16 = 2;

/// Linux `flock.l_whence` values (`uapi/linux/fs.h`).
pub const SEEK_SET: i16 = 0;
pub const SEEK_CUR: i16 = 1;
pub const SEEK_END: i16 = 2;

/// Sentinel inclusive upper bound representing "to EOF / infinity" (`l_len == 0`).
pub const OFFSET_MAX: u64 = i64::MAX as u64;

/// Hard upper bounds on concurrent locked inodes, ranges per inode, and active waiters.
const MAX_LOCKED_INODES: usize = 32_768;
const MAX_RANGES_PER_INODE: usize = 16_384;
const MAX_ACTIVE_WAITERS: usize = 8192;
const MAX_DEADLOCK_VISITED: usize = 64;

/// Exact Linux x86_64 `struct flock` ABI layout (32 bytes, 8-byte aligned).
///
/// Explicit zero-initialized padding fields prevent kernel stack leaks when
/// copying `F_GETLK` / `F_OFD_GETLK` results back to userspace.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PosixFlock {
    pub l_type: i16,
    pub l_whence: i16,
    pub _pad0: [u8; 4],
    pub l_start: i64,
    pub l_len: i64,
    pub l_pid: i32,
    pub _pad1: [u8; 4],
}

const _: () = assert!(core::mem::size_of::<PosixFlock>() == 32);
const _: () = assert!(core::mem::align_of::<PosixFlock>() == 8);

impl PosixFlock {
    /// Decode `struct flock` from a 32-byte raw userspace buffer.
    #[inline]
    pub fn from_bytes(raw: &[u8; 32]) -> Self {
        Self {
            l_type: i16::from_ne_bytes([raw[0], raw[1]]),
            l_whence: i16::from_ne_bytes([raw[2], raw[3]]),
            _pad0: [0; 4],
            l_start: i64::from_ne_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]),
            l_len: i64::from_ne_bytes([
                raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
            ]),
            l_pid: i32::from_ne_bytes([raw[24], raw[25], raw[26], raw[27]]),
            _pad1: [0; 4],
        }
    }

    /// Encode `struct flock` into a 32-byte raw userspace buffer with zeroed padding.
    #[inline]
    pub fn to_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..2].copy_from_slice(&self.l_type.to_ne_bytes());
        out[2..4].copy_from_slice(&self.l_whence.to_ne_bytes());
        out[8..16].copy_from_slice(&self.l_start.to_ne_bytes());
        out[16..24].copy_from_slice(&self.l_len.to_ne_bytes());
        out[24..28].copy_from_slice(&self.l_pid.to_ne_bytes());
        out
    }
}

/// Uniquely identifies an inode across mounted filesystems.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct LockKey {
    pub fs_id: u64,
    pub ino: u64,
}

impl LockKey {
    /// Deterministic 64-bit wait-key hash for `WaitKey::PosixLock`.
    #[inline]
    pub fn wait_key(self) -> WaitKey {
        let mixed = self
            .fs_id
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(19)
            ^ self.ino.wrapping_mul(0x94d0_49bb_1331_11eb);
        WaitKey::PosixLock(mixed ^ (mixed >> 31))
    }
}

/// Advisory lock owner identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LockOwner {
    /// POSIX process-associated lock owned by thread group `tgid`.
    Process(u64),
    /// Open File Description lock owned by `SharedFileOffset`'s monotonic `owner_id`.
    Ofd(u64),
}

/// Active lock mode on a byte range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeLockKind {
    Read,
    Write,
}

impl RangeLockKind {
    #[inline]
    pub fn to_l_type(self) -> i16 {
        match self {
            Self::Read => F_RDLCK,
            Self::Write => F_WRLCK,
        }
    }
}

/// Inclusive byte-range lock record `[start, end]` held by `owner`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteRangeLock {
    pub owner: LockOwner,
    pub kind: RangeLockKind,
    pub start: u64,
    pub end: u64,
}

impl ByteRangeLock {
    #[inline]
    fn overlaps(&self, start: u64, end: u64) -> bool {
        self.start <= end && start <= self.end
    }

    #[inline]
    fn conflicts_with(&self, owner: LockOwner, kind: RangeLockKind, start: u64, end: u64) -> bool {
        if self.owner == owner || !self.overlaps(start, end) {
            return false;
        }
        self.kind == RangeLockKind::Write || kind == RangeLockKind::Write
    }
}

/// Normalize `(l_whence, l_start, l_len)` into an inclusive `[start, end]` range
/// matching Linux `flock_to_posix_lock`.
pub fn normalize_byte_range(
    l_whence: i16,
    l_start: i64,
    l_len: i64,
    current_offset: u64,
    file_size: u64,
) -> Result<(u64, u64), SyscallError> {
    let base: i64 = match l_whence {
        SEEK_SET => 0,
        SEEK_CUR => i64::try_from(current_offset).map_err(|_| SyscallError::EOVERFLOW)?,
        SEEK_END => i64::try_from(file_size).map_err(|_| SyscallError::EOVERFLOW)?,
        _ => return Err(SyscallError::EINVAL),
    };

    let start = base.checked_add(l_start).ok_or(SyscallError::EOVERFLOW)?;
    if l_len > 0 {
        if start < 0 {
            return Err(SyscallError::EINVAL);
        }
        let end = start
            .checked_add(l_len - 1)
            .ok_or(SyscallError::EOVERFLOW)?;
        Ok((start as u64, end as u64))
    } else if l_len == 0 {
        if start < 0 {
            return Err(SyscallError::EINVAL);
        }
        Ok((start as u64, OFFSET_MAX))
    } else {
        // Negative l_len locks [start + l_len, start - 1].
        let real_start = start.checked_add(l_len).ok_or(SyscallError::EINVAL)?;
        let real_end = start.checked_sub(1).ok_or(SyscallError::EINVAL)?;
        if real_start < 0 || real_end < 0 {
            return Err(SyscallError::EINVAL);
        }
        Ok((real_start as u64, real_end as u64))
    }
}

struct InodeLockState {
    key: LockKey,
    ranges: AdmittedVec<ByteRangeLock>,
}

/// Active blocking wait edge for wait-for-graph `EDEADLK` cycle detection.
#[derive(Clone, Copy, Debug)]
struct WaitEdge {
    waiter_id: u64,
    waiter: LockOwner,
    target_key: LockKey,
    kind: RangeLockKind,
    start: u64,
    end: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ApplyOutcome {
    Done { wake_waiters: bool },
    WouldBlock,
}

struct PosixLockTable {
    inodes: AdmittedVec<InodeLockState>,
    waiters: AdmittedVec<WaitEdge>,
    process_lock_count: usize,
}

impl PosixLockTable {
    const fn new() -> Self {
        Self {
            inodes: AdmittedVec::new(HeapClass::Vfs),
            waiters: AdmittedVec::new(HeapClass::Vfs),
            process_lock_count: 0,
        }
    }

    #[inline]
    fn sync_active_process_locks(&self) {
        ACTIVE_PROCESS_LOCKS.store(self.process_lock_count, Ordering::Release);
    }

    /// Find the first lock conflicting with `(owner, kind, start, end)` on `key`.
    fn find_conflict(
        &self,
        key: LockKey,
        owner: LockOwner,
        kind: RangeLockKind,
        start: u64,
        end: u64,
    ) -> Option<ByteRangeLock> {
        let state = self.inodes.iter().find(|entry| entry.key == key)?;
        state
            .ranges
            .iter()
            .copied()
            .find(|r| r.conflicts_with(owner, kind, start, end))
    }

    /// Check whether `waiter` blocking on `(key, kind, start, end)` would create
    /// a cycle in the wait-for graph (bounded stack BFS, zero heap allocation).
    fn would_deadlock(
        &self,
        waiter: LockOwner,
        key: LockKey,
        kind: RangeLockKind,
        start: u64,
        end: u64,
    ) -> bool {
        let mut queue = [LockOwner::Process(0); MAX_DEADLOCK_VISITED];
        let mut head = 0usize;
        let mut tail = 0usize;

        let push_owner =
            |owner: LockOwner, q: &mut [LockOwner; MAX_DEADLOCK_VISITED], t: &mut usize| -> bool {
                if owner == waiter {
                    return true;
                }
                if q[..*t].contains(&owner) {
                    return false;
                }
                if *t < MAX_DEADLOCK_VISITED {
                    q[*t] = owner;
                    *t += 1;
                }
                false
            };

        // Seed BFS with every owner currently blocking `waiter` on `key`.
        if let Some(state) = self.inodes.iter().find(|e| e.key == key) {
            for r in state.ranges.iter() {
                if r.conflicts_with(waiter, kind, start, end)
                    && push_owner(r.owner, &mut queue, &mut tail)
                {
                    return true;
                }
            }
        }

        while head < tail {
            let blocker = queue[head];
            head += 1;

            for edge in self.waiters.iter() {
                if edge.waiter != blocker {
                    continue;
                }
                if let Some(state) = self.inodes.iter().find(|e| e.key == edge.target_key) {
                    for r in state.ranges.iter() {
                        if r.conflicts_with(edge.waiter, edge.kind, edge.start, edge.end)
                            && push_owner(r.owner, &mut queue, &mut tail)
                        {
                            return true;
                        }
                    }
                }
            }
        }

        false
    }

    fn register_waiter(&mut self, edge: WaitEdge) -> Result<(), SyscallError> {
        if self.waiters.len() >= MAX_ACTIVE_WAITERS {
            return Err(SyscallError::ENOLCK);
        }
        self.waiters
            .try_push(edge)
            .map_err(|_| SyscallError::ENOLCK)
    }

    fn unregister_waiter(&mut self, waiter_id: u64) {
        if let Some(pos) = self.waiters.iter().position(|w| w.waiter_id == waiter_id) {
            let _ = self.waiters.remove_retaining_capacity(pos);
        }
        if self.waiters.is_empty() {
            self.waiters.clear();
        }
    }

    /// Atomically apply `(owner, desired, start, end)` on `key`.
    ///
    /// On `ENOMEM`, leaves the lock table completely unmodified.
    fn try_apply(
        &mut self,
        key: LockKey,
        owner: LockOwner,
        desired: Option<RangeLockKind>,
        start: u64,
        end: u64,
    ) -> Result<ApplyOutcome, SyscallError> {
        let Some(new_kind) = desired else {
            let released = self.unlock_range(key, owner, start, end)?;
            return Ok(ApplyOutcome::Done {
                wake_waiters: released,
            });
        };

        let Some(inode_idx) = self.inodes.iter().position(|e| e.key == key) else {
            if self.inodes.len() >= MAX_LOCKED_INODES {
                return Err(SyscallError::ENOLCK);
            }
            let mut ranges = AdmittedVec::new(HeapClass::Vfs);
            ranges
                .try_push(ByteRangeLock {
                    owner,
                    kind: new_kind,
                    start,
                    end,
                })
                .map_err(|_| SyscallError::ENOLCK)?;
            self.inodes
                .try_push(InodeLockState { key, ranges })
                .map_err(|_| SyscallError::ENOLCK)?;
            if matches!(owner, LockOwner::Process(_)) {
                self.process_lock_count += 1;
            }
            return Ok(ApplyOutcome::Done {
                wake_waiters: false,
            });
        };

        // Check for conflicting locks held by any other owner.
        if self.inodes[inode_idx]
            .ranges
            .iter()
            .any(|r| r.conflicts_with(owner, new_kind, start, end))
        {
            return Ok(ApplyOutcome::WouldBlock);
        }

        // Compute exact additional range slots needed before mutating:
        // Every overlapping same-owner range is removed during trimming, at most
        // one left remnant (`r.start < start`) and one right remnant (`r.end > end`)
        // can be produced, and one final range is pushed. Peak length at every step
        // is bounded by `cur_len + (remnants + 1).saturating_sub(overlap_count)`.
        let cur_len = self.inodes[inode_idx].ranges.len();
        let mut overlap_count = 0usize;
        let mut has_left_remnant = false;
        let mut has_right_remnant = false;
        for r in self.inodes[inode_idx].ranges.iter() {
            if r.owner == owner && r.overlaps(start, end) {
                overlap_count += 1;
                if r.start < start {
                    has_left_remnant = true;
                }
                if r.end > end {
                    has_right_remnant = true;
                }
            }
        }
        let remnants = usize::from(has_left_remnant) + usize::from(has_right_remnant);
        let extra_needed = (remnants + 1).saturating_sub(overlap_count);
        if cur_len + extra_needed > MAX_RANGES_PER_INODE {
            return Err(SyscallError::ENOLCK);
        }
        if extra_needed > 0 {
            self.inodes[inode_idx]
                .ranges
                .try_reserve(extra_needed)
                .map_err(|_| SyscallError::ENOLCK)?;
        }

        let state = &mut self.inodes[inode_idx];
        let is_proc = matches!(owner, LockOwner::Process(_));
        let before_proc = if is_proc {
            state.ranges.iter().filter(|r| r.owner == owner).count()
        } else {
            0
        };

        let mut downgraded = false;
        let mut idx = 0usize;
        while idx < state.ranges.len() {
            let ex = state.ranges[idx];
            if ex.owner != owner || !ex.overlaps(start, end) {
                idx += 1;
                continue;
            }
            if ex.kind == RangeLockKind::Write && new_kind == RangeLockKind::Read {
                downgraded = true;
            }
            // Remove `ex` and re-insert any non-overlapping left/right remnants.
            let _ = state.ranges.remove_retaining_capacity(idx);
            if ex.start < start {
                let left = ByteRangeLock {
                    owner,
                    kind: ex.kind,
                    start: ex.start,
                    end: start - 1,
                };
                state
                    .ranges
                    .try_push(left)
                    .expect("pre-reserved range capacity");
            }
            if ex.end > end {
                let right = ByteRangeLock {
                    owner,
                    kind: ex.kind,
                    start: end + 1,
                    end: ex.end,
                };
                state
                    .ranges
                    .try_push(right)
                    .expect("pre-reserved range capacity");
            }
        }

        // Insert new range and coalesce with any adjacent/overlapping ranges
        // belonging to the same `(owner, new_kind)`.
        let mut merged_start = start;
        let mut merged_end = end;
        let mut merge_idx = 0usize;
        while merge_idx < state.ranges.len() {
            let ex = state.ranges[merge_idx];
            if ex.owner == owner && ex.kind == new_kind {
                let touches = (ex.end == OFFSET_MAX || ex.end + 1 >= merged_start)
                    && (merged_end == OFFSET_MAX || merged_end + 1 >= ex.start);
                if touches {
                    merged_start = merged_start.min(ex.start);
                    merged_end = merged_end.max(ex.end);
                    let _ = state.ranges.remove_retaining_capacity(merge_idx);
                    continue;
                }
            }
            merge_idx += 1;
        }
        state
            .ranges
            .try_push(ByteRangeLock {
                owner,
                kind: new_kind,
                start: merged_start,
                end: merged_end,
            })
            .expect("pre-reserved range capacity");

        if is_proc {
            let after_proc = state.ranges.iter().filter(|r| r.owner == owner).count();
            self.process_lock_count = self
                .process_lock_count
                .saturating_sub(before_proc)
                .saturating_add(after_proc);
        }

        Ok(ApplyOutcome::Done {
            wake_waiters: downgraded,
        })
    }

    fn unlock_range(
        &mut self,
        key: LockKey,
        owner: LockOwner,
        start: u64,
        end: u64,
    ) -> Result<bool, SyscallError> {
        let Some(inode_idx) = self.inodes.iter().position(|e| e.key == key) else {
            return Ok(false);
        };

        // Splitting an existing lock in the middle can grow `ranges` by +1.
        let needs_split = self.inodes[inode_idx]
            .ranges
            .iter()
            .any(|r| r.owner == owner && r.start < start && r.end > end);
        if needs_split {
            if self.inodes[inode_idx].ranges.len() + 1 > MAX_RANGES_PER_INODE {
                return Err(SyscallError::ENOLCK);
            }
            self.inodes[inode_idx]
                .ranges
                .try_reserve(1)
                .map_err(|_| SyscallError::ENOLCK)?;
        }

        let state = &mut self.inodes[inode_idx];
        let is_proc = matches!(owner, LockOwner::Process(_));
        let before_proc = if is_proc {
            state.ranges.iter().filter(|r| r.owner == owner).count()
        } else {
            0
        };

        let mut modified = false;
        let mut idx = 0usize;
        while idx < state.ranges.len() {
            let ex = state.ranges[idx];
            if ex.owner != owner || !ex.overlaps(start, end) {
                idx += 1;
                continue;
            }
            modified = true;
            let _ = state.ranges.remove_retaining_capacity(idx);
            if ex.start < start {
                state
                    .ranges
                    .try_push(ByteRangeLock {
                        owner,
                        kind: ex.kind,
                        start: ex.start,
                        end: start - 1,
                    })
                    .expect("pre-reserved unlock split capacity");
            }
            if ex.end > end {
                state
                    .ranges
                    .try_push(ByteRangeLock {
                        owner,
                        kind: ex.kind,
                        start: end + 1,
                        end: ex.end,
                    })
                    .expect("pre-reserved unlock split capacity");
            }
        }

        let is_empty = state.ranges.is_empty();
        if is_proc {
            let after_proc = state.ranges.iter().filter(|r| r.owner == owner).count();
            self.process_lock_count = self
                .process_lock_count
                .saturating_sub(before_proc)
                .saturating_add(after_proc);
        }

        if is_empty {
            let _ = self.inodes.remove_retaining_capacity(inode_idx);
            if self.inodes.is_empty() {
                self.inodes.clear();
            }
        }

        Ok(modified)
    }

    fn release_owner_on_inode(&mut self, key: LockKey, owner: LockOwner) -> bool {
        let Some(inode_idx) = self.inodes.iter().position(|e| e.key == key) else {
            return false;
        };
        let state = &mut self.inodes[inode_idx];
        let before = state.ranges.len();
        state.ranges.retain(|r| r.owner != owner);
        let removed = before - state.ranges.len();
        if removed == 0 {
            return false;
        }
        let is_empty = state.ranges.is_empty();
        if matches!(owner, LockOwner::Process(_)) {
            self.process_lock_count = self.process_lock_count.saturating_sub(removed);
        }
        if is_empty {
            let _ = self.inodes.remove_retaining_capacity(inode_idx);
            if self.inodes.is_empty() {
                self.inodes.clear();
            }
        }
        true
    }

    /// Release locks held by `owner` in bounded batches of up to `wake_out.len()`
    /// inodes per call. When `wake_out` is full and more matching inodes remain,
    /// stops BEFORE mutating those remaining inodes and returns `overflowed = true`
    /// so the caller's loop removes and wakes every inode without losing wakeups.
    fn release_owner_all(&mut self, owner: LockOwner, wake_out: &mut [LockKey]) -> (usize, bool) {
        let mut wake_count = 0usize;
        let mut overflowed = false;
        let mut idx = 0usize;
        while idx < self.inodes.len() {
            let has_match = self.inodes[idx].ranges.iter().any(|r| r.owner == owner);
            if !has_match {
                idx += 1;
                continue;
            }
            if wake_count >= wake_out.len() {
                overflowed = true;
                break;
            }
            let key = self.inodes[idx].key;
            let before = self.inodes[idx].ranges.len();
            self.inodes[idx].ranges.retain(|r| r.owner != owner);
            let removed = before - self.inodes[idx].ranges.len();
            if matches!(owner, LockOwner::Process(_)) {
                self.process_lock_count = self.process_lock_count.saturating_sub(removed);
            }
            wake_out[wake_count] = key;
            wake_count += 1;
            if self.inodes[idx].ranges.is_empty() {
                let _ = self.inodes.remove_retaining_capacity(idx);
            } else {
                idx += 1;
            }
        }
        if self.inodes.is_empty() {
            self.inodes.clear();
        }
        (wake_count, overflowed)
    }
}

static POSIX_LOCK_TABLE: Mutex<PosixLockTable> = Mutex::new(PosixLockTable::new());
static ACTIVE_PROCESS_LOCKS: AtomicUsize = AtomicUsize::new(0);
static POSIX_LOCK_WAITERS: AtomicUsize = AtomicUsize::new(0);
static NEXT_WAITER_ID: AtomicU64 = AtomicU64::new(1);

/// Fast lock-free check used by `close`/`dup2`/`exec`/`exit` paths to skip
/// POSIX lock release when no process holds any POSIX byte-range lock.
#[inline]
pub fn has_active_process_locks() -> bool {
    ACTIVE_PROCESS_LOCKS.load(Ordering::Acquire) != 0
}

struct WaiterPresenceGuard {
    waiter_id: u64,
}

impl WaiterPresenceGuard {
    fn enter() -> Result<Self, SyscallError> {
        let waiter_id = NEXT_WAITER_ID
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                cur.checked_add(1)
            })
            .map_err(|_| SyscallError::ENOMEM)?;
        // lint-fetch-add: allow (bounded waiter presence counter, paired with fetch_sub in Drop)
        POSIX_LOCK_WAITERS.fetch_add(1, Ordering::AcqRel);
        Ok(Self { waiter_id })
    }
}

impl Drop for WaiterPresenceGuard {
    fn drop(&mut self) {
        POSIX_LOCK_TABLE.lock().unregister_waiter(self.waiter_id);
        POSIX_LOCK_WAITERS.fetch_sub(1, Ordering::AcqRel);
    }
}

#[inline]
fn notify_lock_waiters_if_any(key: LockKey) {
    if POSIX_LOCK_WAITERS.load(Ordering::Acquire) != 0 {
        wait_key::notify_wait_key(key.wait_key());
    }
}

#[inline]
fn should_interrupt() -> bool {
    if let Some(pid) = kernel_core::current_pid() {
        kernel_core::syscall::should_interrupt_blocking_wait(pid)
    } else {
        false
    }
}

/// Query for a conflicting lock (`F_GETLK` / `F_OFD_GETLK`).
///
/// Returns `Some(conflict)` if another owner holds an overlapping incompatible
/// lock, or `None` if the requested lock could be placed.
pub fn query_conflict(
    key: LockKey,
    owner: LockOwner,
    kind: RangeLockKind,
    start: u64,
    end: u64,
) -> Option<ByteRangeLock> {
    POSIX_LOCK_TABLE
        .lock()
        .find_conflict(key, owner, kind, start, end)
}

/// Acquire, modify, or unlock a POSIX or OFD byte-range advisory lock.
pub fn apply_lock(
    key: LockKey,
    owner: LockOwner,
    desired: Option<RangeLockKind>,
    start: u64,
    end: u64,
    blocking: bool,
) -> Result<(), SyscallError> {
    // Fast uncontended / non-blocking / unlock path.
    {
        let mut table = POSIX_LOCK_TABLE.lock();
        match table.try_apply(key, owner, desired, start, end)? {
            ApplyOutcome::Done { wake_waiters } => {
                table.sync_active_process_locks();
                drop(table);
                if wake_waiters {
                    notify_lock_waiters_if_any(key);
                }
                return Ok(());
            }
            ApplyOutcome::WouldBlock => {
                if !blocking {
                    return Err(SyscallError::EAGAIN);
                }
            }
        }
    }

    let desired_kind = desired.expect("unlock never returns WouldBlock");
    let wkey = key.wait_key();
    let waiter_guard = WaiterPresenceGuard::enter()?;
    let wait_guard = PollWaitGuard::try_acquire(&[wkey]);

    loop {
        if let Some(ref guard) = wait_guard {
            guard.prepare_scan();
        }

        {
            let mut table = POSIX_LOCK_TABLE.lock();
            table.unregister_waiter(waiter_guard.waiter_id);
            match table.try_apply(key, owner, desired, start, end)? {
                ApplyOutcome::Done { wake_waiters } => {
                    table.sync_active_process_locks();
                    drop(table);
                    if wake_waiters {
                        wait_key::notify_wait_key(wkey);
                    }
                    return Ok(());
                }
                ApplyOutcome::WouldBlock => {
                    // Per Linux `posix_locks_deadlock`, deadlock detection applies
                    // exclusively to POSIX process locks, NEVER to OFD locks (whose
                    // open file description can be shared and unlocked by another task).
                    if matches!(owner, LockOwner::Process(_)) {
                        if table.would_deadlock(owner, key, desired_kind, start, end) {
                            return Err(SyscallError::EDEADLK);
                        }
                        table.register_waiter(WaitEdge {
                            waiter_id: waiter_guard.waiter_id,
                            waiter: owner,
                            target_key: key,
                            kind: desired_kind,
                            start,
                            end,
                        })?;
                    }
                }
            }
        }

        if should_interrupt() {
            return Err(SyscallError::EINTR);
        }

        if let Some(ref guard) = wait_guard {
            let _ = guard.wait_with_timeout(None);
        } else {
            kernel_core::scheduler_hook::drain_and_force_reschedule();
        }
    }
}

/// Release all POSIX process locks held by `tgid` on `(fs_id, ino)`.
///
/// Called on ANY `close(2)`, `dup2`/`dup3` overwrite, `close_range`, or
/// `O_CLOEXEC` close of a descriptor referencing `(fs_id, ino)` in `tgid`,
/// strictly outside Process/FilesTable locks.
pub fn release_process_inode(tgid: u64, fs_id: u64, ino: u64) {
    if !has_active_process_locks() {
        return;
    }
    let key = LockKey { fs_id, ino };
    let released = {
        let mut table = POSIX_LOCK_TABLE.lock();
        let released = table.release_owner_on_inode(key, LockOwner::Process(tgid));
        if released {
            table.sync_active_process_locks();
        }
        released
    };
    if released {
        notify_lock_waiters_if_any(key);
    }
}

/// Release every POSIX process lock held by `tgid` across all inodes (on exit).
pub fn release_process_all(tgid: u64) {
    if !has_active_process_locks() {
        return;
    }
    let mut keys = [LockKey { fs_id: 0, ino: 0 }; 32];
    loop {
        let (count, overflowed) = {
            let mut table = POSIX_LOCK_TABLE.lock();
            let res = table.release_owner_all(LockOwner::Process(tgid), &mut keys);
            table.sync_active_process_locks();
            res
        };
        for key in &keys[..count] {
            notify_lock_waiters_if_any(*key);
        }
        if !overflowed {
            break;
        }
    }
}

/// Release every OFD byte-range lock held by `owner_id` (invoked automatically
/// when the final strong reference to `SharedFileOffset` drops).
pub fn release_ofd_owner(owner_id: u64) {
    if owner_id == 0 {
        return;
    }
    let mut keys = [LockKey { fs_id: 0, ino: 0 }; 32];
    loop {
        let (count, overflowed) = POSIX_LOCK_TABLE
            .lock()
            .release_owner_all(LockOwner::Ofd(owner_id), &mut keys);
        for key in &keys[..count] {
            notify_lock_waiters_if_any(*key);
        }
        if !overflowed {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_range_handles_positive_zero_and_negative_len() {
        // Positive length from SEEK_SET.
        assert_eq!(normalize_byte_range(SEEK_SET, 10, 5, 0, 100), Ok((10, 14)));
        // l_len == 0 extends to EOF/infinity.
        assert_eq!(
            normalize_byte_range(SEEK_CUR, 4, 0, 16, 100),
            Ok((20, OFFSET_MAX))
        );
        // Negative length locks [start + l_len, start - 1].
        assert_eq!(normalize_byte_range(SEEK_END, 0, -10, 0, 100), Ok((90, 99)));
        // Underflow below 0 rejected with EINVAL.
        assert_eq!(
            normalize_byte_range(SEEK_SET, 5, -10, 0, 100),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            normalize_byte_range(SEEK_SET, -1, 10, 0, 100),
            Err(SyscallError::EINVAL)
        );
        // Overflow rejected with EOVERFLOW.
        assert_eq!(
            normalize_byte_range(SEEK_SET, i64::MAX, 2, 0, 100),
            Err(SyscallError::EOVERFLOW)
        );
    }

    #[test]
    fn split_coalesce_upgrade_downgrade_and_unlock() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut table = PosixLockTable::new();
        let key = LockKey { fs_id: 7, ino: 42 };
        let p1 = LockOwner::Process(100);
        let p2 = LockOwner::Process(200);

        // p1 takes WRLCK on [0, 99].
        assert_eq!(
            table.try_apply(key, p1, Some(RangeLockKind::Write), 0, 99),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );
        // p2 conflicts on [50, 60].
        assert!(table
            .find_conflict(key, p2, RangeLockKind::Read, 50, 60)
            .is_some());

        // p1 unlocks middle [30, 59] -> splits into [0, 29] and [60, 99].
        assert_eq!(
            table.try_apply(key, p1, None, 30, 59),
            Ok(ApplyOutcome::Done { wake_waiters: true })
        );
        assert_eq!(table.inodes[0].ranges.len(), 2);
        // p2 can now read/write the unlocked hole [30, 59], but still conflicts on [29, 30].
        assert!(table
            .find_conflict(key, p2, RangeLockKind::Write, 30, 59)
            .is_none());
        assert!(table
            .find_conflict(key, p2, RangeLockKind::Read, 29, 30)
            .is_some());

        // p1 re-locks [30, 59] WRLCK -> coalesces back into single [0, 99] range.
        assert_eq!(
            table.try_apply(key, p1, Some(RangeLockKind::Write), 30, 59),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );
        assert_eq!(table.inodes[0].ranges.len(), 1);
        assert_eq!(table.inodes[0].ranges[0].start, 0);
        assert_eq!(table.inodes[0].ranges[0].end, 99);

        // Downgrade [0, 49] to RDLCK wakes waiters and allows p2 shared read on [0, 49].
        assert_eq!(
            table.try_apply(key, p1, Some(RangeLockKind::Read), 0, 49),
            Ok(ApplyOutcome::Done { wake_waiters: true })
        );
        assert_eq!(
            table.try_apply(key, p2, Some(RangeLockKind::Read), 0, 49),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );
        // p2 cannot read [50, 99] (still p1 WRLCK).
        assert_eq!(
            table.try_apply(key, p2, Some(RangeLockKind::Read), 50, 99),
            Ok(ApplyOutcome::WouldBlock)
        );

        // Releasing p1 and p2 prunes the inode entry completely.
        assert!(table.release_owner_on_inode(key, p1));
        assert!(table.release_owner_on_inode(key, p2));
        assert!(table.inodes.is_empty());

        // Partial overlap of opposite lock kind grows ranges by +1 cleanly.
        assert_eq!(
            table.try_apply(key, p1, Some(RangeLockKind::Read), 0, 10),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );
        assert_eq!(
            table.try_apply(key, p1, Some(RangeLockKind::Write), 5, 20),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );
        assert_eq!(table.inodes[0].ranges.len(), 2);
        assert!(table.release_owner_on_inode(key, p1));
        assert!(table.inodes.is_empty());
    }

    #[test]
    fn ofd_and_process_locks_conflict_and_wait_for_graph_detects_deadlock() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut table = PosixLockTable::new();
        let f1 = LockKey { fs_id: 1, ino: 10 };
        let f2 = LockKey { fs_id: 1, ino: 20 };
        let p1 = LockOwner::Process(101);
        let p2 = LockOwner::Process(102);
        let ofd1 = LockOwner::Ofd(1);
        let ofd2 = LockOwner::Ofd(2);

        // OFD locks conflict with other OFD locks and with process locks.
        assert_eq!(
            table.try_apply(f1, ofd1, Some(RangeLockKind::Write), 0, 10),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );
        assert_eq!(
            table.try_apply(f1, ofd2, Some(RangeLockKind::Read), 0, 10),
            Ok(ApplyOutcome::WouldBlock)
        );
        assert_eq!(
            table.try_apply(f1, p1, Some(RangeLockKind::Read), 0, 10),
            Ok(ApplyOutcome::WouldBlock)
        );
        let mut wake = [LockKey { fs_id: 0, ino: 0 }; 8];
        let (n, overflow) = table.release_owner_all(ofd1, &mut wake);
        assert_eq!(n, 1);
        assert!(!overflow);

        // AB-BA deadlock graph: p1 holds f1, p2 holds f2, p1 waits for f2,
        // then p2 tries to wait for f1 -> would_deadlock returns true!
        assert_eq!(
            table.try_apply(f1, p1, Some(RangeLockKind::Write), 0, 10),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );
        assert_eq!(
            table.try_apply(f2, p2, Some(RangeLockKind::Write), 0, 10),
            Ok(ApplyOutcome::Done {
                wake_waiters: false
            })
        );
        assert!(!table.would_deadlock(p1, f2, RangeLockKind::Write, 0, 10));
        table
            .register_waiter(WaitEdge {
                waiter_id: 1,
                waiter: p1,
                target_key: f2,
                kind: RangeLockKind::Write,
                start: 0,
                end: 10,
            })
            .unwrap();
        assert!(table.would_deadlock(p2, f1, RangeLockKind::Write, 0, 10));

        // Removing p1's wait edge clears the cycle.
        table.unregister_waiter(1);
        assert!(!table.would_deadlock(p2, f1, RangeLockKind::Write, 0, 10));

        // Verify batched release_owner_all drains > wake_out.len() inodes without dropping keys.
        for ino in 100u64..140u64 {
            let k = LockKey { fs_id: 9, ino };
            assert!(table
                .try_apply(k, p1, Some(RangeLockKind::Write), 0, 10)
                .is_ok());
        }
        let mut small_batch = [LockKey { fs_id: 0, ino: 0 }; 8];
        let mut total_woken = 0usize;
        loop {
            let (n, overflow) = table.release_owner_all(p1, &mut small_batch);
            total_woken += n;
            if !overflow {
                break;
            }
        }
        assert_eq!(total_woken, 41); // f1 + 40 new inodes
    }
}
