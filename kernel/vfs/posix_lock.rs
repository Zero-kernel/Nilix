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
//! - **Deadlock detection**: blocking process `F_SETLKW` requests
//!   traverse the wait-for graph (bounded stack BFS, zero heap allocation) and
//!   return `EDEADLK` on cycles or `ENOLCK` when the work bound is reached.
//!   OFD locks are transferable and do not participate in this graph.

use crate::flock::{shard_index, LockedInode, LOCK_SHARDS};
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use kernel_core::wait_key::{self, PollWaitGuard, WaitKey};
use kernel_core::SyscallError;
use mm::heap_admission::FileLockCharge;
use mm::{AdmittedMap, AdmittedVec, HeapClass};
use spin::{Mutex, RwLock};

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
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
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
    _permit: LockedInode,
    ranges: AdmittedVec<ByteRangeLock>,
    // Ranges are sorted by start. A long shared read can extend beyond
    // the last entry, so only the maximum end proves a gap at the tail.
    max_end: u64,
}

impl InodeLockState {
    fn retain_ranges(&mut self, mut keep: impl FnMut(&ByteRangeLock) -> bool) {
        let mut max_end = 0;
        self.ranges.retain_capacity(|r| {
            if !keep(r) {
                return false;
            }
            max_end = max_end.max(r.end);
            true
        });
        self.max_end = max_end;
    }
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

/// A request can leave at most two boundary fragments of this owner.
/// Its existing ranges are disjoint, with adjacent equal kinds coalesced.
/// Plan once, reserve the exact growth, compact once and insert at most
/// three sorted pieces. No mutation or charge is visible on refusal.
struct RangeEdit {
    owner: LockOwner,
    kind: Option<RangeLockKind>,
    start: u64,
    end: u64,
    removed: usize,
    pieces: [Option<ByteRangeLock>; 3],
    wake: bool,
}

impl RangeEdit {
    fn replaces(&self, r: &ByteRangeLock) -> bool {
        self.owner == r.owner
            && (r.overlaps(self.start, self.end)
                || (self.kind == Some(r.kind)
                    && r.end.saturating_add(1) >= self.start
                    && self.end.saturating_add(1) >= r.start))
    }

    fn plan(
        ranges: &[ByteRangeLock],
        owner: LockOwner,
        kind: Option<RangeLockKind>,
        start: u64,
        end: u64,
    ) -> Option<Self> {
        let mut edit = Self {
            owner,
            kind,
            start,
            end,
            removed: 0,
            wake: false,
            pieces: [
                None,
                kind.map(|kind| ByteRangeLock {
                    owner,
                    kind,
                    start,
                    end,
                }),
                None,
            ],
        };
        for &r in ranges {
            if kind.is_some_and(|k| r.conflicts_with(owner, k, start, end)) {
                return None;
            }
            if !edit.replaces(&r) {
                continue;
            }
            edit.removed += 1;
            if kind == Some(r.kind) {
                let middle = edit.pieces[1].as_mut().expect("range lock kind");
                middle.start = middle.start.min(r.start);
                middle.end = middle.end.max(r.end);
            } else {
                edit.wake |= kind.is_none() || r.kind == RangeLockKind::Write;
                if r.start < start {
                    edit.pieces[0] = Some(ByteRangeLock {
                        end: start - 1,
                        ..r
                    });
                }
                if r.end > end {
                    edit.pieces[2] = Some(ByteRangeLock {
                        start: end + 1,
                        ..r
                    });
                }
            }
        }
        Some(edit)
    }

    // Return the number of elements visited during compaction and rotation.
    // The count is used by the full-size hosted regression.
    fn commit(&self, state: &mut InodeLockState) -> usize {
        let mut touched = 0;
        if self.removed != 0 {
            touched = state.ranges.len();
            state.retain_ranges(|r| !self.replaces(r));
        }
        let ranges = &mut state.ranges;
        for &r in self.pieces.iter().flatten() {
            let pos = if r.start > state.max_end {
                ranges.len()
            } else {
                ranges.as_slice().partition_point(|e| e.start <= r.start)
            };
            ranges.push_reserved(r).expect("reserved range growth");
            touched += ranges.len() - pos;
            ranges.as_mut_slice()[pos..].rotate_right(1);
            state.max_end = state.max_end.max(r.end);
        }
        touched
    }
}

struct PosixLockTable {
    inodes: AdmittedMap<LockKey, InodeLockState>,
    holds: AdmittedMap<(LockOwner, LockKey), FileLockCharge>,
    process_lock_count: usize,
    // Existing-inode edits: planned, relocated, compacted and rotated records.
    #[cfg(test)]
    range_visits: usize,
}

static LOCKED_INODES: AtomicUsize = AtomicUsize::new(0);

impl PosixLockTable {
    const fn new() -> Self {
        Self {
            inodes: AdmittedMap::new(HeapClass::Vfs),
            holds: AdmittedMap::new(HeapClass::Vfs),
            process_lock_count: 0,
            #[cfg(test)]
            range_visits: 0,
        }
    }

    fn publish_presence(&self, shard: usize) {
        let bit = 1u64 << shard;
        if self.process_lock_count == 0 {
            ACTIVE_PROCESS_LOCKS.fetch_and(!bit, Ordering::Release);
        } else {
            ACTIVE_PROCESS_LOCKS.fetch_or(bit, Ordering::Release);
        }
    }

    fn find_conflict(
        &self,
        key: LockKey,
        owner: LockOwner,
        kind: RangeLockKind,
        start: u64,
        end: u64,
    ) -> Option<ByteRangeLock> {
        self.inodes
            .get(&key)?
            .ranges
            .iter()
            .take_while(|r| r.start <= end)
            .find(|r| r.conflicts_with(owner, kind, start, end))
            .copied()
    }

    fn try_apply(
        &mut self,
        key: LockKey,
        owner: LockOwner,
        desired: Option<RangeLockKind>,
        start: u64,
        end: u64,
    ) -> Result<ApplyOutcome, SyscallError> {
        let hold = (owner, key);
        let Some(state) = self.inodes.get_mut(&key) else {
            let Some(kind) = desired else {
                return Ok(ApplyOutcome::Done {
                    wake_waiters: false,
                });
            };
            let permit = LockedInode::reserve(&LOCKED_INODES, MAX_LOCKED_INODES)?;
            let charge = FileLockCharge::try_new().ok_or(SyscallError::ENOLCK)?;
            let mut ranges = AdmittedVec::new(HeapClass::Vfs);
            ranges
                .try_push(ByteRangeLock {
                    owner,
                    kind,
                    start,
                    end,
                })
                .map_err(|_| SyscallError::ENOLCK)?;
            // Keep the new backing detached until the owner index admits the hold.
            let capacity = self
                .inodes
                .prepare_capacity_for(1)
                .map_err(|_| SyscallError::ENOLCK)?;
            self.holds
                .try_insert(hold, charge)
                .map_err(|_| SyscallError::ENOLCK)?;
            if let Some(prepared) = capacity {
                if self.inodes.install_prepared(prepared).is_err() {
                    self.holds.remove(&hold);
                    return Err(SyscallError::ENOLCK);
                }
            }
            if self
                .inodes
                .insert_unique_reserved(
                    key,
                    InodeLockState {
                        _permit: permit,
                        ranges,
                        max_end: end,
                    },
                )
                .is_err()
            {
                self.holds.remove(&hold);
                return Err(SyscallError::ENOLCK);
            }
            if matches!(owner, LockOwner::Process(_)) {
                self.process_lock_count += 1;
            }
            return Ok(ApplyOutcome::Done {
                wake_waiters: false,
            });
        };
        // A strict gap excludes both conflicts and same-kind coalescing.
        // Append through the usual capacity and original-UID admission path.
        let candidates = if start > state.max_end.saturating_add(1) {
            &[][..]
        } else {
            state.ranges.as_slice()
        };
        let Some(edit) = RangeEdit::plan(candidates, owner, desired, start, end) else {
            return Ok(ApplyOutcome::WouldBlock);
        };
        #[cfg(test)]
        let planned = candidates.len();
        if desired.is_none() && edit.removed == 0 {
            return Ok(ApplyOutcome::Done {
                wake_waiters: false,
            });
        }
        let added = edit.pieces.iter().flatten().count();
        let new_len = state.ranges.len() - edit.removed + added;
        if new_len > MAX_RANGES_PER_INODE {
            return Err(SyscallError::ENOLCK);
        }
        // A split may grow the vector under a different UID than the
        // original holder. Keep the old backing until both budgets agree.
        let capacity = state
            .ranges
            .prepare_capacity_for(new_len.saturating_sub(state.ranges.len()))
            .map_err(|_| SyscallError::ENOLCK)?;
        let previous = if let Some(charge) = self.holds.get_mut(&hold) {
            let previous = charge.units();
            let units = previous - edit.removed + added;
            if units == 0 {
                self.holds.remove(&hold);
            } else if !charge.try_resize(units) {
                return Err(SyscallError::ENOLCK);
            }
            previous
        } else {
            debug_assert_eq!((edit.removed, added), (0, 1));
            let charge = FileLockCharge::try_new().ok_or(SyscallError::ENOLCK)?;
            self.holds
                .try_insert(hold, charge)
                .map_err(|_| SyscallError::ENOLCK)?;
            0
        };
        #[cfg(test)]
        let relocated = if capacity.is_some() {
            state.ranges.len()
        } else {
            0
        };
        if let Some(prepared) = capacity {
            if state.ranges.install_prepared(prepared).is_err() {
                // Only positive growth can need capacity. Returning the
                // extra units to the original UID cannot hit its limit.
                if previous == 0 {
                    self.holds.remove(&hold);
                } else {
                    let restored = self
                        .holds
                        .get_mut(&hold)
                        .expect("range grew without owner")
                        .try_resize(previous);
                    debug_assert!(restored);
                }
                return Err(SyscallError::ENOLCK);
            }
        }
        let _touched = edit.commit(state);
        #[cfg(test)]
        {
            self.range_visits += planned + relocated + _touched;
        }
        if matches!(owner, LockOwner::Process(_)) {
            self.process_lock_count = self.process_lock_count - edit.removed + added;
        }
        if new_len == 0 {
            self.inodes.remove(&key);
        }
        Ok(ApplyOutcome::Done {
            wake_waiters: edit.wake,
        })
    }

    fn release_owner_on_inode(&mut self, key: LockKey, owner: LockOwner) -> bool {
        let Some(charge) = self.holds.remove(&(owner, key)) else {
            return false;
        };
        let state = self
            .inodes
            .get_mut(&key)
            .expect("record lock without inode");
        state.retain_ranges(|r| r.owner != owner);
        if matches!(owner, LockOwner::Process(_)) {
            self.process_lock_count -= charge.units();
        }
        if state.ranges.is_empty() {
            self.inodes.remove(&key);
        }
        true
    }

    fn release_owner_all(&mut self, owner: LockOwner, wake_out: &mut [LockKey]) -> (usize, bool) {
        let first = (owner, LockKey { fs_id: 0, ino: 0 });
        let last = (
            owner,
            LockKey {
                fs_id: u64::MAX,
                ino: u64::MAX,
            },
        );
        let mut count = 0;
        let mut more = false;
        for ((_, key), _) in self.holds.range(first..=last) {
            if count == wake_out.len() {
                more = true;
                break;
            }
            wake_out[count] = *key;
            count += 1;
        }
        for &key in &wake_out[..count] {
            self.release_owner_on_inode(key, owner);
        }
        (count, more)
    }
}

// Ordinary mutations share this gate and lock one shard. A process enrolling
// for blocking F_SETLKW takes it exclusively to see a coherent graph across
// shards. No thread sleeps or calls out to a wake function with either held.
struct WaitGraph {
    edges: AdmittedMap<(LockOwner, u64), WaitEdge>,
}

impl WaitGraph {
    const fn new() -> Self {
        Self {
            edges: AdmittedMap::new(HeapClass::Vfs),
        }
    }

    fn register_waiter(&mut self, edge: WaitEdge) -> Result<(), SyscallError> {
        if self.edges.len() >= MAX_ACTIVE_WAITERS {
            return Err(SyscallError::ENOLCK);
        }
        self.edges
            .try_insert((edge.waiter, edge.waiter_id), edge)
            .map_err(|_| SyscallError::ENOLCK)?;
        Ok(())
    }

    fn unregister_waiter(&mut self, owner: LockOwner, id: u64) {
        self.edges.remove(&(owner, id));
    }

    /// Bound owners AND total work including multi-threaded waiters for
    /// one owner. A truncated walk cannot establish the absence of a cycle.
    fn would_deadlock(
        &self,
        request: WaitEdge,
        shards: &[Mutex<PosixLockTable>],
    ) -> Result<bool, SyscallError> {
        let mut queue = [LockOwner::Process(0); MAX_DEADLOCK_VISITED];
        let mut head = 0;
        let mut tail = 0;
        let mut work = 2 * MAX_RANGES_PER_INODE;
        let mut visit = |edge: &WaitEdge,
                         queue: &mut [LockOwner],
                         tail: &mut usize|
         -> Result<bool, SyscallError> {
            work = work.checked_sub(1).ok_or(SyscallError::ENOLCK)?;
            let key = edge.target_key;
            let shard = shards[shard_index(key.fs_id, key.ino) % shards.len()].lock();
            if let Some(state) = shard.inodes.get(&key) {
                for r in state.ranges.iter().take_while(|r| r.start <= edge.end) {
                    work = work.checked_sub(1).ok_or(SyscallError::ENOLCK)?;
                    if !r.conflicts_with(edge.waiter, edge.kind, edge.start, edge.end) {
                        continue;
                    }
                    if r.owner == request.waiter {
                        return Ok(true);
                    }
                    if matches!(r.owner, LockOwner::Process(_))
                        && !queue[..*tail].contains(&r.owner)
                    {
                        *queue.get_mut(*tail).ok_or(SyscallError::ENOLCK)? = r.owner;
                        *tail += 1;
                    }
                }
            }
            Ok(false)
        };
        if visit(&request, &mut queue, &mut tail)? {
            return Ok(true);
        }
        while head < tail {
            let blocker = queue[head];
            head += 1;
            for (_, edge) in self.edges.range((blocker, 0)..=(blocker, u64::MAX)) {
                if visit(edge, &mut queue, &mut tail)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
}

static POSIX_LOCK_TABLE: [Mutex<PosixLockTable>; LOCK_SHARDS] =
    [const { Mutex::new(PosixLockTable::new()) }; LOCK_SHARDS];
static WAIT_GRAPH: RwLock<WaitGraph> = RwLock::new(WaitGraph::new());
static ACTIVE_PROCESS_LOCKS: AtomicU64 = AtomicU64::new(0);

static POSIX_LOCK_WAITERS: AtomicUsize = AtomicUsize::new(0);
static NEXT_WAITER_ID: AtomicU64 = AtomicU64::new(1);

/// Fast lock-free check used by `close`/`dup2`/`exec`/`exit` paths to skip
/// POSIX lock release when no process holds any POSIX byte-range lock.
#[inline]
pub fn has_active_process_locks() -> bool {
    ACTIVE_PROCESS_LOCKS.load(Ordering::Acquire) != 0
}

struct WaiterPresenceGuard {
    owner: LockOwner,
    waiter_id: u64,
}

impl WaiterPresenceGuard {
    fn enter(owner: LockOwner) -> Result<Self, SyscallError> {
        let waiter_id = NEXT_WAITER_ID
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                cur.checked_add(1)
            })
            .map_err(|_| SyscallError::ENOMEM)?;
        // lint-fetch-add: allow (bounded waiter presence counter, paired with fetch_sub in Drop)
        POSIX_LOCK_WAITERS.fetch_add(1, Ordering::AcqRel);
        Ok(Self { waiter_id, owner })
    }
}

impl Drop for WaiterPresenceGuard {
    fn drop(&mut self) {
        if matches!(self.owner, LockOwner::Process(_)) {
            WAIT_GRAPH
                .write()
                .unregister_waiter(self.owner, self.waiter_id);
        }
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
    POSIX_LOCK_TABLE[shard_index(key.fs_id, key.ino)]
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
    let idx = shard_index(key.fs_id, key.ino);
    let try_update = || {
        let mut table = POSIX_LOCK_TABLE[idx].lock();
        let result = table.try_apply(key, owner, desired, start, end)?;
        if matches!(owner, LockOwner::Process(_)) {
            table.publish_presence(idx);
        }
        Ok::<_, SyscallError>(result)
    };
    let outcome = {
        let _snapshot = WAIT_GRAPH.read();
        try_update()?
    };
    if let ApplyOutcome::Done { wake_waiters } = outcome {
        if wake_waiters {
            notify_lock_waiters_if_any(key);
        }
        return Ok(());
    }
    if !blocking {
        return Err(SyscallError::EAGAIN);
    }

    let _charge = FileLockCharge::try_waiter().ok_or(SyscallError::ENOLCK)?;
    let waiter_guard = WaiterPresenceGuard::enter(owner)?;
    let edge = WaitEdge {
        waiter_id: waiter_guard.waiter_id,
        waiter: owner,
        target_key: key,
        kind: desired.expect("unlock never blocks"),
        start,
        end,
    };
    let wkey = key.wait_key();
    let wait_guard = PollWaitGuard::try_acquire(&[wkey]);
    loop {
        if let Some(ref guard) = wait_guard {
            guard.prepare_scan();
        }
        let outcome = if matches!(owner, LockOwner::Process(_)) {
            let mut graph = WAIT_GRAPH.write();
            graph.unregister_waiter(owner, edge.waiter_id);
            let outcome = try_update()?;
            if outcome == ApplyOutcome::WouldBlock {
                if graph.would_deadlock(edge, &POSIX_LOCK_TABLE)? {
                    return Err(SyscallError::EDEADLK);
                }
                graph.register_waiter(edge)?;
            }
            outcome
        } else {
            let _snapshot = WAIT_GRAPH.read();
            try_update()?
        };
        if let ApplyOutcome::Done { wake_waiters } = outcome {
            if wake_waiters {
                notify_lock_waiters_if_any(key);
            }
            return Ok(());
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

/// Release this owner's POSIX locks when any descriptor for the inode closes.
pub fn release_process_inode(tgid: u64, fs_id: u64, ino: u64) {
    let idx = shard_index(fs_id, ino);
    if ACTIVE_PROCESS_LOCKS.load(Ordering::Acquire) & (1 << idx) == 0 {
        return;
    }
    let key = LockKey { fs_id, ino };
    let released = {
        let _snapshot = WAIT_GRAPH.read();
        let mut table = POSIX_LOCK_TABLE[idx].lock();
        let released = table.release_owner_on_inode(key, LockOwner::Process(tgid));
        if released {
            table.publish_presence(idx);
        }
        released
    };
    if released {
        notify_lock_waiters_if_any(key);
    }
}

fn release_all(owner: LockOwner) {
    let mut keys = [LockKey { fs_id: 0, ino: 0 }; 32];
    for (idx, shard) in POSIX_LOCK_TABLE.iter().enumerate() {
        if matches!(owner, LockOwner::Process(_))
            && ACTIVE_PROCESS_LOCKS.load(Ordering::Acquire) & (1 << idx) == 0
        {
            continue;
        }
        loop {
            let (n, more) = {
                let _snapshot = WAIT_GRAPH.read();
                let mut table = shard.lock();
                let result = table.release_owner_all(owner, &mut keys);
                if matches!(owner, LockOwner::Process(_)) {
                    table.publish_presence(idx);
                }
                result
            };
            for &key in &keys[..n] {
                notify_lock_waiters_if_any(key);
            }
            if !more {
                break;
            }
        }
    }
}

pub fn release_process_all(tgid: u64) {
    if has_active_process_locks() {
        release_all(LockOwner::Process(tgid));
    }
}

pub fn release_ofd_owner(owner_id: u64) {
    if owner_id != 0 {
        release_all(LockOwner::Ofd(owner_id));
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

    fn check_fragmented_edit(owner: LockOwner) {
        // Synthetic input needs more than the small-boot VFS byte budget.
        // Use a larger test buffer to exercise the full range limit.
        let mut ranges = AdmittedVec::new(HeapClass::Exec);
        ranges.try_reserve_exact(MAX_RANGES_PER_INODE).unwrap();
        for i in 0..MAX_RANGES_PER_INODE as u64 {
            ranges
                .try_push(ByteRangeLock {
                    owner,
                    kind: RangeLockKind::Write,
                    start: i * 2,
                    end: i * 2,
                })
                .unwrap();
        }
        let ptr = ranges.as_ptr();
        let edit =
            RangeEdit::plan(&ranges, owner, Some(RangeLockKind::Write), 0, OFFSET_MAX).unwrap();
        assert_eq!(edit.removed, MAX_RANGES_PER_INODE);
        assert_eq!(edit.pieces.iter().flatten().count(), 1);
        let mut state = InodeLockState {
            _permit: LockedInode::reserve(&LOCKED_INODES, MAX_LOCKED_INODES).unwrap(),
            max_end: ranges.last().unwrap().end,
            ranges,
        };
        let touched = edit.commit(&mut state);
        assert_eq!(state.max_end, OFFSET_MAX);
        let ranges = &state.ranges;
        assert_eq!(touched, MAX_RANGES_PER_INODE + 1);
        assert_eq!(ptr, ranges.as_ptr());
        assert_eq!(ranges.len(), 1);
        assert_eq!((ranges[0].start, ranges[0].end), (0, OFFSET_MAX));
    }

    fn check_uid_quota_and_transfer(key: LockKey) {
        use mm::heap_admission::{set_current_owner, HeapOwner};
        let mut table = PosixLockTable::new();
        let a = HeapOwner::try_new_for_uid(71101).unwrap();
        let b = HeapOwner::try_new_for_uid(71102).unwrap();
        let shared = LockOwner::Ofd(85);
        set_current_owner(Some(a.clone()));
        table
            .try_apply(key, shared, Some(RangeLockKind::Read), 0, 99)
            .unwrap();
        let mut used = FileLockCharge::try_new().unwrap();
        assert!(used.try_resize(FileLockCharge::MAX_UNITS - 1));
        assert!(FileLockCharge::try_new().is_none());
        let mut waits = FileLockCharge::try_waiter().unwrap();
        assert!(waits.try_resize(FileLockCharge::MAX_WAITERS));
        assert!(FileLockCharge::try_waiter().is_none());
        set_current_owner(Some(b));
        assert!(FileLockCharge::try_waiter().is_some());
        let other = LockOwner::Process(901);
        table
            .try_apply(key, other, Some(RangeLockKind::Read), 0, 99)
            .unwrap();
        // Fill the current backing so a split really needs a new one.
        let capacity = table.inodes.get(&key).unwrap().ranges.capacity();
        for i in 2..capacity {
            let pos = 100 + (2 * i) as u64;
            table
                .try_apply(key, other, Some(RangeLockKind::Read), pos, pos)
                .unwrap();
        }
        let state = table.inodes.get(&key).unwrap();
        let before = state.ranges.as_ptr();
        let max_end = state.max_end;
        let process_count = table.process_lock_count;
        // A transferred OFD cannot append against B's quota. Refusal must
        // leave the original backing, tail bound and both owners intact.
        assert_eq!(
            table.try_apply(
                key,
                shared,
                Some(RangeLockKind::Read),
                max_end + 2,
                OFFSET_MAX
            ),
            Err(SyscallError::ENOLCK)
        );
        assert_eq!(table.inodes.get(&key).unwrap().max_end, max_end);
        assert_eq!(table.process_lock_count, process_count);
        assert_eq!(
            table.holds.get(&(other, key)).unwrap().units(),
            process_count
        );
        // Splitting a transferred OFD still needs space under A's limit.
        assert_eq!(
            table.try_apply(key, shared, None, 30, 59),
            Err(SyscallError::ENOLCK)
        );
        assert_eq!(table.holds.get(&(shared, key)).unwrap().units(), 1);
        let after = &table.inodes.get(&key).unwrap().ranges;
        assert_eq!(
            (after.as_ptr(), after.len(), after.capacity()),
            (before, capacity, capacity)
        );
        assert!(table.release_owner_on_inode(key, shared));
        set_current_owner(Some(a));
        drop(waits);
        assert!(FileLockCharge::try_waiter().is_some());
        assert!(FileLockCharge::try_new().is_some());
        set_current_owner(None);
    }

    #[test]
    fn independent_appends_then_interior_conversion_and_eof_merge() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut table = PosixLockTable::new();
        let key = LockKey { fs_id: 7, ino: 43 };
        let owner = LockOwner::Process(101);
        let write = Some(RangeLockKind::Write);
        let quiet = Ok(ApplyOutcome::Done {
            wake_waiters: false,
        });
        const COUNT: usize = 1024;
        for i in 0..COUNT {
            let start = i as u64 * 16;
            assert_eq!(table.try_apply(key, owner, write, start, start + 7), quiet);
        }
        // One insertion per edit plus geometric backing growth. Scanning or
        // compacting each prefix would visit 523,776 old records per pass.
        assert!(
            (COUNT - 1..2 * COUNT).contains(&table.range_visits),
            "range visits: {}",
            table.range_visits
        );
        let state = table.inodes.get(&key).unwrap();
        assert_eq!(state.ranges.len(), COUNT);
        assert_eq!(state.max_end, (COUNT as u64 - 1) * 16 + 7);
        assert_eq!(table.holds.get(&(owner, key)).unwrap().units(), COUNT);
        assert_eq!(table.process_lock_count, COUNT);

        let mid = COUNT / 2;
        let base = mid as u64 * 16;
        assert_eq!(
            table.try_apply(key, owner, Some(RangeLockKind::Read), base + 2, base + 5),
            Ok(ApplyOutcome::Done { wake_waiters: true })
        );
        let ranges = &table.inodes.get(&key).unwrap().ranges;
        assert_eq!(ranges.len(), COUNT + 2);
        for (i, kind, start, end) in [
            (mid, RangeLockKind::Write, base, base + 1),
            (mid + 1, RangeLockKind::Read, base + 2, base + 5),
            (mid + 2, RangeLockKind::Write, base + 6, base + 7),
        ] {
            assert_eq!(
                ranges[i],
                ByteRangeLock {
                    owner,
                    kind,
                    start,
                    end
                }
            );
        }
        assert_eq!(table.holds.get(&(owner, key)).unwrap().units(), COUNT + 2);
        assert_eq!(
            table.try_apply(key, owner, write, base + 2, OFFSET_MAX),
            quiet
        );
        let state = table.inodes.get(&key).unwrap();
        assert_eq!(state.ranges.len(), mid + 1);
        assert_eq!(state.max_end, OFFSET_MAX);
        assert_eq!(
            (state.ranges[mid].start, state.ranges[mid].end),
            (base, OFFSET_MAX)
        );
        assert_eq!(table.holds.get(&(owner, key)).unwrap().units(), mid + 1);
        assert_eq!(table.process_lock_count, mid + 1);
    }

    #[test]
    fn tail_bound_covers_earlier_readers_and_shrinks_on_release() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut table = PosixLockTable::new();
        let key = LockKey { fs_id: 7, ino: 44 };
        let reader = LockOwner::Ofd(5);
        let writer = LockOwner::Process(5);
        let read = Some(RangeLockKind::Read);
        let write = Some(RangeLockKind::Write);
        let quiet = Ok(ApplyOutcome::Done {
            wake_waiters: false,
        });
        assert_eq!(table.try_apply(key, reader, read, 0, OFFSET_MAX), quiet);
        assert_eq!(table.try_apply(key, writer, read, 10, 20), quiet);
        assert_eq!(
            table.try_apply(key, writer, write, 40, 60),
            Ok(ApplyOutcome::WouldBlock)
        );
        assert_eq!(table.inodes.get(&key).unwrap().max_end, OFFSET_MAX);
        assert!(table.release_owner_on_inode(key, reader));
        assert_eq!(table.inodes.get(&key).unwrap().max_end, 20);
        assert_eq!(table.try_apply(key, writer, write, 40, 60), quiet);
        assert_eq!(
            table.try_apply(key, writer, None, 45, OFFSET_MAX),
            Ok(ApplyOutcome::Done { wake_waiters: true })
        );
        assert_eq!(table.inodes.get(&key).unwrap().max_end, 44);
        assert_eq!(table.try_apply(key, writer, write, 45, OFFSET_MAX), quiet);
        let state = table.inodes.get(&key).unwrap();
        assert_eq!(state.ranges.len(), 2);
        assert_eq!(
            (state.ranges[1].start, state.ranges[1].end),
            (40, OFFSET_MAX)
        );
        assert_eq!(state.max_end, OFFSET_MAX);
    }

    #[test]
    fn split_coalesce_upgrade_downgrade_and_unlock() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut table = PosixLockTable::new();
        let key = LockKey { fs_id: 7, ino: 42 };
        let p1 = LockOwner::Process(100);
        let p2 = LockOwner::Process(200);

        check_fragmented_edit(p1);
        check_uid_quota_and_transfer(key);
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
        assert_eq!(table.inodes.get(&key).unwrap().ranges.len(), 2);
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
        assert_eq!(table.inodes.get(&key).unwrap().ranges.len(), 1);
        assert_eq!(table.inodes.get(&key).unwrap().ranges[0].start, 0);
        assert_eq!(table.inodes.get(&key).unwrap().ranges[0].end, 99);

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
        assert_eq!(table.inodes.get(&key).unwrap().ranges.len(), 2);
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
        let shards: [Mutex<PosixLockTable>; LOCK_SHARDS] =
            core::array::from_fn(|_| Mutex::new(PosixLockTable::new()));
        let idx = |key: LockKey| shard_index(key.fs_id, key.ino);
        assert_ne!(idx(f1), idx(f2));
        for (k, o) in [(f1, p1), (f2, p2)] {
            shards[idx(k)]
                .lock()
                .try_apply(k, o, Some(RangeLockKind::Write), 0, 10)
                .unwrap();
        }
        let mut graph = WaitGraph::new();
        let e1 = WaitEdge {
            waiter_id: 1,
            waiter: p1,
            target_key: f2,
            kind: RangeLockKind::Write,
            start: 0,
            end: 10,
        };
        let e2 = WaitEdge {
            waiter_id: 2,
            waiter: p2,
            target_key: f1,
            ..e1
        };
        assert_eq!(graph.would_deadlock(e1, &shards), Ok(false));
        graph.register_waiter(e1).unwrap();
        assert_eq!(graph.would_deadlock(e2, &shards), Ok(true));
        graph.unregister_waiter(p1, 1);
        assert_eq!(graph.would_deadlock(e2, &shards), Ok(false));
        let many = LockKey { fs_id: 3, ino: 40 };
        for pid in 500..=500 + MAX_DEADLOCK_VISITED as u64 {
            shards[idx(many)]
                .lock()
                .try_apply(
                    many,
                    LockOwner::Process(pid),
                    Some(RangeLockKind::Read),
                    0,
                    10,
                )
                .unwrap();
        }
        assert_eq!(
            graph.would_deadlock(
                WaitEdge {
                    target_key: many,
                    ..e1
                },
                &shards
            ),
            Err(SyscallError::ENOLCK)
        );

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
