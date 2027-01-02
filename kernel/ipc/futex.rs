//! Futex (Fast Userspace Mutex) 实现
//!
//! 提供用户空间快速互斥锁的内核支持，包括：
//! - FUTEX_WAIT / FUTEX_WAIT_BITSET: 如果 *uaddr == val，阻塞当前进程（可选超时、
//!   位掩码）；否则返回 EAGAIN
//! - FUTEX_WAKE / FUTEX_WAKE_BITSET: 唤醒最多 n 个位掩码相交的等待者
//! - FUTEX_REQUEUE / FUTEX_CMP_REQUEUE: 唤醒一部分等待者，把其余的移到另一个地址
//! - FUTEX_WAKE_OP: 原子修改第二个字并按条件唤醒两个地址上的等待者
//! - FUTEX_LOCK_PI / FUTEX_LOCK_PI2 / FUTEX_TRYLOCK_PI / FUTEX_UNLOCK_PI: PI
//!   互斥锁（带优先级继承），遵循 Linux 用户字协议（见下）
//! - FUTEX_WAIT_REQUEUE_PI / FUTEX_CMP_REQUEUE_PI: 条件变量把等待者重排到 PI 互斥锁
//!
//! 使用全局 FutexTable，以 (address space, vaddr) 为键索引等待桶（GAP-5 futex
//! parity: the key space is the task's `MmState`, see [`FutexSpace`]).
//! 进程退出时自动清理其所有 futex 等待队列。
//!
//! # PI futexes (GAP-5 PI parity)
//!
//! The PI mutex lives in the user word, as on Linux: the owner's TID (the
//! value its `gettid` returns) in bits 0-29, [`FUTEX_OWNER_DIED`] and
//! [`FUTEX_WAITERS`]. User space takes a free lock with a CAS `0 -> tid` and
//! releases it with `tid -> 0`; it enters the kernel only on contention
//! (WAITERS set). The kernel keeps a *PI state* in the bucket ([`PiOwner`] and
//! the PI waiters) only while tasks wait: Linux's `pi_state`. Every kernel
//! update of the word is a fault-safe CAS made under the bucket lock, which
//! serializes it with the other kernel updates of that word. Under a futex
//! lock a word access never resolves a page fault ([`LockedWord`]): the
//! operation drops its locks, faults the word in and retries (review D2-1).
//! A PI state's owner is a user task of the futex's address space; a word
//! naming any other live task is refused with EPERM (R191-1,
//! [`pi_owner_in_space`]).
//!
//! # Plain waiters (GAP-5 futex parity)
//!
//! A FUTEX_WAIT task is attached to two places:
//! - **Physically** to the wait queue of the bucket it called FUTEX_WAIT on (its
//!   *origin*). It sleeps there for the whole wait, and that bucket's
//!   `waiter_count` counts it until its own epilogue. This never changes.
//! - **Logically** through a [`FutexWaiterRecord`] in the `waiters` list of its
//!   *home* bucket, which wakers scan (FIFO, bitset-filtered). A requeue moves
//!   the record to another bucket of the same space; the task stays asleep.
//!
//! A waker removes a record under the home bucket's lock, sets the task's wake
//! mark (one bit per PID, [`set_wake_mark`]) and then readies the task on the
//! origin's queue. The task's arm step reads the mark under that same queue's
//! lock, so a wake that lands before the task is asleep is never lost. Lock
//! order: `FUTEX_TABLE` -> bucket (two buckets: ascending key) -> `WaitQueue`
//! -> `PROCESS_TABLE` -> PCB. Record moves happen with `FUTEX_TABLE` held, so a
//! task that must find its moved record scans its space under that lock.

use alloc::sync::Weak;
use alloc::vec::Vec;
use alloc::{
    alloc::{AllocError, Allocator, Global},
    sync::Arc,
};
use core::alloc::Layout;
use core::mem::{align_of, size_of};
use core::ops::Bound;
use core::ptr::NonNull;
#[cfg(test)]
use core::sync::atomic::AtomicBool;
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use kernel_core::owner_lock::{OwnerCpuMutex, OwnerCpuRwLock};
use kernel_core::process::{self, FutexKey, MmLock, MmState, ProcessId};
use kernel_core::request_resched_from_irq;
use kernel_core::sched_policy::{PiPriority, SchedClass};
use kernel_core::syscall::FutexWakeOp;
use mm::{
    arc_charge_bytes, try_reserve_heap, AdmittedDeque, AdmittedMap, AdmittedVec, HeapCharge,
    HeapClass, PreparedAdmittedDequeCapacity, PreparedAdmittedMapCapacity,
    RetiredAdmittedDequeCapacity, RetiredAdmittedMapCapacity,
};
use spin::Mutex;

use crate::sync::{PrepareWait, WaitOutcome, WaitQueue};

/// FUTEX_WAIT/FUTEX_WAKE match every bit of a bitset waiter.
pub const FUTEX_BITSET_MATCH_ANY: u32 = u32::MAX;

/// Tag bit set on mm-backed key addresses for non-private futex operations
/// targeting a private/anonymous VMA (matching Linux `FUT_OFF_MMSHARED`).
/// Because user futex words are 4-byte aligned (`uaddr & 3 == 0`), bit 0
/// never collides with a `FUTEX_PRIVATE` key while keeping the bucket in the
/// process's `mm` space and leaving `user_uaddr` untouched for memory access.
pub(crate) const FUTEX_KEY_MMSHARED_BIT: usize = 1;

// Linux robust-futex ABI bits.  The low 30 bits carry the owner TID; bit 30
// is FUTEX_OWNER_DIED and bit 31 is FUTEX_WAITERS.  Keep these constants local
// to the futex implementation so user-provided list data can never be treated
// as a kernel pointer or a wider owner identity.
const FUTEX_TID_MASK: u32 = 0x3fff_ffff;
const FUTEX_OWNER_DIED: u32 = 0x4000_0000;
/// The PI word has (or had) kernel waiters: its owner must unlock through
/// FUTEX_UNLOCK_PI, which hands the lock over.
const FUTEX_WAITERS: u32 = 0x8000_0000;

// A hostile task may publish a cyclic or arbitrarily long robust list.  The
// fixed walk bound matches Linux's `ROBUST_LIST_LIMIT` (2048) and is
// additionally clamped to the per-space futex bucket budget below, so exit work
// cannot exceed the metadata budget already admitted for that address space.
// CAS retries are bounded independently to prevent a racing userspace writer
// from turning teardown into an unbounded loop.
const MAX_ROBUST_LIST_ENTRIES: usize = 2048;
/// Inline stack capacity for robust-list release/visited buffers; larger walks
/// pre-allocate a fallible `Vec<usize>` BEFORE entering `IF=0` / CR3 switch.
const ROBUST_INLINE_CAP: usize = 64;
const MAX_ROBUST_CAS_RETRIES: usize = 4;
const ROBUST_LIST_HEAD_SIZE: usize = 24;
const _: () = assert!(MAX_ROBUST_LIST_ENTRIES > 0);
const _: () = assert!(ROBUST_INLINE_CAP > 0 && ROBUST_INLINE_CAP <= MAX_ROBUST_LIST_ENTRIES);
const _: () = assert!(MAX_ROBUST_CAS_RETRIES > 0);

/// Futex 错误类型
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FutexError {
    /// 值不匹配（FUTEX_WAIT 时 *uaddr != val）
    WouldBlock,
    /// 无效的操作码
    InvalidOperation,
    /// 内存访问错误
    Fault,
    /// 无当前进程
    NoProcess,
    /// 等待超时
    TimedOut,
    /// PI: Robust futex - 锁持有者已退出 (EOWNERDEAD). GAP-5 PI parity:
    /// FUTEX_LOCK_PI no longer returns it; as on Linux the kernel keeps
    /// FUTEX_OWNER_DIED in the word and user space reports EOWNERDEAD.
    OwnerDied,
    /// (F3): 等待期间检测到挂起的 kill —— 以 EINTR 中断 futex 等待。
    Interrupted,
    /// Handler signal interrupted a PI wait (`FUTEX_LOCK_PI` / pre-requeue
    /// `FUTEX_WAIT_REQUEUE_PI`): unwind to deliver the handler and restart the
    /// syscall unconditionally (`ERESTARTNOINTR`, never exposed to userspace).
    RestartNoIntr,
    /// Futex metadata admission/allocation failed -> ENOMEM. This includes the
    /// heap-derived global/per-space bucket budget and fallible queue/PI metadata growth.
    TooManyBuckets,
    /// PI parity: FUTEX_UNLOCK_PI by a task the word does not name -> EPERM.
    /// Also a PI word naming a task that cannot own the PI state (a
    /// kernel task, or a task of another address space) -> EPERM.
    NotOwner,
    /// PI parity: the PI word already names the locking task (or, for
    /// FUTEX_CMP_REQUEUE_PI, the waiter it acts for) -> EDEADLK.
    Deadlock,
    /// PI review D2-1, internal: a futex-word access made under a futex
    /// lock faulted ([`LockedWord`] never resolves a fault). The operation
    /// drops its locks, faults the word in ([`fault_in_word`]) and starts
    /// over, so this does not reach user space; lib.rs maps it to EFAULT.
    WordFault,
}

/// The table-residency cap is derived from the futex hard-floor
/// slot. RF180-47 additionally charges every physical Arc and map backing through
/// the runtime ledger, so stale owners that outlive table unlink cannot escape
/// aggregate admission merely because `FUTEX_TABLE.len()` decreased.
const FUTEX_HEAP_BUDGET_BYTES: usize = mm::hard_floor_bytes(mm::HeapBudgetId::Futex);
const ARC_HEADER_BYTES: usize = 2 * size_of::<usize>();
type FutexQueueRef = Arc<WaitQueue, FutexArcAllocator>;
type FutexBucketRef = Arc<Mutex<FutexBucket>, FutexArcAllocator>;
#[cfg(test)]
type FutexWeak<T> = Weak<T, FutexArcAllocator>;
const FUTEX_TABLE_SLOT_BYTES: usize = size_of::<(FutexKey, FutexBucketRef)>();
/// A PI waiter occupies one per-bucket wait-deque entry and one PI-map entry;
/// a plain waiter occupies one wait-deque entry, one two-word
/// `FutexWaiterRecord` and possibly one global timeout-registry entry. Eight
/// words cover either set before the whole bucket estimate is doubled for
/// backing growth, alignment, and allocator metadata. A bucket holds at most
/// this many physically attached waiters (`waiter_count`), at most this many
/// PI waiters, and records under [`MAX_FUTEX_RECORDS_PER_BUCKET`].
///
/// Sized at 512 so high-concurrency Linux thread pools (FFmpeg, HotSpot JVM,
/// Go runtime, `stress-ng --pthread`) contending on a single mutex/condvar do
/// not trip glibc's `futex_fatal_error` (`ENOMEM`).
const MAX_FUTEX_WAITERS_PER_BUCKET: usize = 512;
/// futex parity: a requeue moves records (never the sleeping task) and
/// moves one into a bucket only while that bucket holds fewer than
/// [`MAX_FUTEX_WAITERS_PER_BUCKET`] records, so at most that many are foreign;
/// a waiter attached here adds at most one more, and a direct FUTEX_WAIT is
/// admitted below twice the bound. A requeue-to-mutex broadcast therefore never
/// shuts out the threads that then contend on the mutex with FUTEX_WAIT
/// (Linux has no such bound at all).
const MAX_FUTEX_RECORDS_PER_BUCKET: usize = 2 * MAX_FUTEX_WAITERS_PER_BUCKET;
const FUTEX_PER_WAITER_RAW_BYTES: usize = 8 * size_of::<usize>();
/// Base per-bucket residency estimate (bucket + wait queue + map slot + 1
/// waiter). Additional waiters beyond the first are dynamically charged
/// byte-for-byte against `HeapClass::Futex` by `WaitQueue` and `AdmittedVec`,
/// so empty/single-waiter buckets do not waste budget by pre-charging 64
/// waiters up front (which previously capped a process to ~10 concurrent
/// futex addresses).
const FUTEX_BUCKET_RAW_BYTES: usize = size_of::<Mutex<FutexBucket>>()
    + ARC_HEADER_BYTES
    + size_of::<WaitQueue>()
    + ARC_HEADER_BYTES
    + 2 * FUTEX_TABLE_SLOT_BYTES
    + FUTEX_PER_WAITER_RAW_BYTES;
const FUTEX_BUCKET_CHARGE_BYTES: usize = 2 * FUTEX_BUCKET_RAW_BYTES;
const MAX_FUTEX_BUCKETS_GLOBAL: usize = FUTEX_HEAP_BUDGET_BYTES / FUTEX_BUCKET_CHARGE_BYTES;
/// Upper bound of the RAM-scaled runtime futex byte budget (`8 * 128 KiB = 1 MiB`).
const FUTEX_MAX_RUNTIME_BYTES: usize = FUTEX_HEAP_BUDGET_BYTES * mm::FUTEX_MAX_RUNTIME_SCALE;
const MAX_FUTEX_BUCKETS_GLOBAL_MAX: usize = FUTEX_MAX_RUNTIME_BYTES / FUTEX_BUCKET_CHARGE_BYTES;
/// A single key space (address space, see [`FutexSpace`]) receives at most
/// one quarter of the global futex budget. Before GAP-5 futex parity the key
/// space was the TGID; every thread group lives in one address space, so a
/// group's budget did not shrink.
const MAX_FUTEX_BUCKETS_PER_SPACE: usize = MAX_FUTEX_BUCKETS_GLOBAL / 4;

/// Runtime RAM-scaled global futex bucket cap.
///
/// Equals [`MAX_FUTEX_BUCKETS_GLOBAL`] at the 1x baseline (`scale = 1`) and
/// scales up to [`MAX_FUTEX_BUCKETS_GLOBAL_MAX`] (~1,074 buckets) on RAM-scaled
/// desktop/server guests so multi-threaded browsers and compositors never hit
/// `ENOMEM` (`futex_fatal_error`) on concurrent condvar waits.
#[inline]
fn runtime_max_futex_buckets_global() -> usize {
    (HeapClass::Futex.runtime_limit_bytes() / FUTEX_BUCKET_CHARGE_BYTES)
        .clamp(MAX_FUTEX_BUCKETS_GLOBAL, MAX_FUTEX_BUCKETS_GLOBAL_MAX)
}

/// Runtime RAM-scaled per-address-space futex bucket cap (1/4 of global cap).
#[inline]
fn runtime_max_futex_buckets_per_space() -> usize {
    (runtime_max_futex_buckets_global() / 4).max(MAX_FUTEX_BUCKETS_PER_SPACE)
}

/// Leave at least one full address-space share of the slot count for
/// other host UIDs. The independent global and byte limits still apply.
#[inline]
fn runtime_max_futex_buckets_per_uid() -> usize {
    runtime_max_futex_buckets_global() - runtime_max_futex_buckets_per_space()
}

const _: () = assert!(FUTEX_HEAP_BUDGET_BYTES < mm::memory::HEAP_SIZE_BYTES);
const _: () = assert!(FUTEX_BUCKET_CHARGE_BYTES >= FUTEX_BUCKET_RAW_BYTES);
const _: () = assert!(MAX_FUTEX_BUCKETS_PER_SPACE > 0);
const _: () =
    assert!(MAX_FUTEX_BUCKETS_GLOBAL * FUTEX_BUCKET_CHARGE_BYTES <= FUTEX_HEAP_BUDGET_BYTES);
const _: () = assert!(MAX_FUTEX_BUCKETS_GLOBAL_MAX >= MAX_FUTEX_BUCKETS_GLOBAL);

// ============================================================================
// exact-lifetime futex Arc allocator
// ============================================================================

const FUTEX_QUEUE_ARC_MIN_CHARGE: usize = size_of::<WaitQueue>() + 4 * size_of::<usize>();
const FUTEX_BUCKET_ARC_MIN_CHARGE: usize = size_of::<Mutex<FutexBucket>>() + 4 * size_of::<usize>();
const FUTEX_ARC_MIN_CHARGE: usize = if FUTEX_QUEUE_ARC_MIN_CHARGE < FUTEX_BUCKET_ARC_MIN_CHARGE {
    FUTEX_QUEUE_ARC_MIN_CHARGE
} else {
    FUTEX_BUCKET_ARC_MIN_CHARGE
};
const FUTEX_ARC_CHARGE_SLOTS: usize = FUTEX_MAX_RUNTIME_BYTES / FUTEX_ARC_MIN_CHARGE + 1;
const _: () = assert!(FUTEX_ARC_CHARGE_SLOTS <= u16::MAX as usize);

static FUTEX_ARC_CHARGES: Mutex<[mm::BssChargeSlot; FUTEX_ARC_CHARGE_SLOTS]> =
    Mutex::new([const { mm::BssChargeSlot::empty() }; FUTEX_ARC_CHARGE_SLOTS]);
static FUTEX_ARC_CHARGE_HINT: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);
static NEXT_FUTEX_ARC_GENERATION: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
static FAIL_NEXT_FUTEX_ARC_ALLOCATION: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static FAIL_NEXT_FUTEX_GLOBAL_ALLOCATION: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug)]
struct FutexArcAllocator {
    slot: u16,
    generation: u64,
}

impl FutexArcAllocator {
    fn try_install(charge: HeapCharge) -> Result<Self, HeapCharge> {
        let generation = match NEXT_FUTEX_ARC_GENERATION.fetch_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |current| current.checked_add(1),
        ) {
            Ok(generation) => generation,
            Err(_) => return Err(charge),
        };

        let mut charge = Some(charge);
        let mut slots = FUTEX_ARC_CHARGES.lock();
        let len = slots.len();
        let start = FUTEX_ARC_CHARGE_HINT.load(Ordering::Relaxed) % len;
        for offset in 0..len {
            let index = (start + offset) % len;
            let slot = &mut slots[index];
            if slot.is_empty() {
                slot.install(
                    generation,
                    charge.take().expect("futex Arc charge moved once"),
                );
                FUTEX_ARC_CHARGE_HINT.store((index + 1) % len, Ordering::Relaxed);
                return Ok(Self {
                    slot: index as u16,
                    generation,
                });
            }
        }
        Err(charge.expect("futex Arc slot scan retained charge"))
    }

    fn take_charge(self) -> HeapCharge {
        let mut slots = FUTEX_ARC_CHARGES.lock();
        let slot = slots
            .get_mut(self.slot as usize)
            .expect("RF180-47 futex Arc allocator slot out of range");
        match slot.generation() {
            Some(g) if g == self.generation => {}
            Some(_) => panic!("RF180-47 stale futex Arc allocator generation"),
            None => panic!("RF180-47 futex Arc charge released twice"),
        }
        let charge = slot.take().expect("validated futex Arc charge disappeared");
        FUTEX_ARC_CHARGE_HINT.store(self.slot as usize, Ordering::Relaxed);
        charge
    }

    fn cancel_failed_allocation(self) {
        drop(self.take_charge());
    }

    #[cfg(test)]
    fn charge_is_live_for_test(self) -> bool {
        FUTEX_ARC_CHARGES
            .lock()
            .get(self.slot as usize)
            .is_some_and(|entry| entry.generation() == Some(self.generation))
    }
}

unsafe impl Allocator for FutexArcAllocator {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        #[cfg(test)]
        if FAIL_NEXT_FUTEX_ARC_ALLOCATION.swap(false, Ordering::AcqRel) {
            return Err(AllocError);
        }

        {
            let mut slots = FUTEX_ARC_CHARGES.lock();
            let Some(entry) = slots.get_mut(self.slot as usize) else {
                return Err(AllocError);
            };
            if entry.generation() != Some(self.generation) || entry.is_allocated() {
                return Err(AllocError);
            }
            entry.set_allocated(true);
        }

        #[cfg(test)]
        let allocation = if FAIL_NEXT_FUTEX_GLOBAL_ALLOCATION.swap(false, Ordering::AcqRel) {
            Err(AllocError)
        } else {
            Global.allocate(layout)
        };
        #[cfg(not(test))]
        let allocation = Global.allocate(layout);

        match allocation {
            Ok(allocation) => Ok(allocation),
            Err(error) => {
                let mut slots = FUTEX_ARC_CHARGES.lock();
                if let Some(entry) = slots.get_mut(self.slot as usize) {
                    if entry.generation() == Some(self.generation) {
                        entry.set_allocated(false);
                    }
                }
                Err(error)
            }
        }
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { Global.deallocate(ptr, layout) };
        drop(self.take_charge());
    }
}

fn try_new_futex_arc<T>(value: T) -> Result<Arc<T, FutexArcAllocator>, FutexError> {
    let bytes = arc_charge_bytes::<T>().map_err(|_| FutexError::TooManyBuckets)?;
    let reservation =
        try_reserve_heap(HeapClass::Futex, bytes).map_err(|_| FutexError::TooManyBuckets)?;
    let charge = reservation
        .commit()
        .map_err(|_| FutexError::TooManyBuckets)?;
    let allocator = FutexArcAllocator::try_install(charge).map_err(|charge| {
        drop(charge);
        FutexError::TooManyBuckets
    })?;
    match Arc::try_new_in(value, allocator) {
        Ok(owner) => Ok(owner),
        Err(_) => {
            allocator.cancel_failed_allocation();
            Err(FutexError::TooManyBuckets)
        }
    }
}

/// 单个 futex 地址的等待状态
struct FutexBucket {
    // Only table candidates hold a slot. Tombstoning detaches it for
    // release outside the futex locks even if stale Arcs survive.
    uid_slot: Option<mm::heap_admission::FutexBucketSlot>,
    /// 等待队列（Arc 包装，避免持有桶锁时阻塞导致死锁）。PI waiters and the plain
    /// waiters that called FUTEX_WAIT on this address sleep here.
    queue: FutexQueueRef,
    /// Tasks physically attached to `queue` (PI waiters and plain waiters whose
    /// origin is this bucket) until their own epilogue; pins the bucket
    /// table-resident. 活跃等待者计数（用于判断是否可以清理）
    waiter_count: usize,
    /// futex parity: plain waiters homed here, FIFO. Wakers take from
    /// this list; a requeue moves entries between lists of one space.
    waiters: AdmittedDeque<FutexWaiterRecord>,
    /// futex parity: keeps the key space's `MmState` allocation (or shared-file
    /// key-space pin) alive while this bucket exists, so the space id in the
    /// key cannot be reused while any bucket of that space exists. `None` only
    /// for test buckets and monotonic `SharedAnonPages` spaces.
    space_pin: Option<FutexSpacePin>,
    /// PI parity: the owner of the PI state (Linux `pi_state->owner`).
    /// Present only while the PI futex at this address has kernel waiters, or
    /// while a waiter the kernel handed the lock to after its owner died has
    /// yet to store its TID in the word ([`PiOwner::fixup`]). The user word,
    /// not this field, says who owns an uncontended PI mutex.
    pi_owner: Option<PiOwner>,
    /// PI: PI 等待者列表 (pid -> [`PiWaiter`])。The top waiter is the
    /// highest priority (lowest value), oldest first among equals. Holds the
    /// FUTEX_LOCK_PI waiters sleeping on this bucket's queue and the
    /// FUTEX_WAIT_REQUEUE_PI waiters that FUTEX_CMP_REQUEUE_PI moved here
    /// (they keep sleeping on their source bucket's queue).
    pi_waiters: AdmittedMap<ProcessId, PiWaiter>,
    /// Arrival counter for `PiWaiter::seq`.
    pi_seq: u64,
    /// Tombstone published UNDER the bucket lock atomically with the
    /// bucket's removal from FUTEX_TABLE (see `cleanup_empty_bucket`). `get_or_create_bucket`
    /// drops FUTEX_TABLE before the caller publishes its first state under the bucket lock;
    /// in that gap the reaper (or a thread-group-exit drain) can remove the bucket from the
    /// table while a concurrent thread still holds a stale `Arc` to it. Without the tombstone
    /// that stale `Arc` could be revived (a second LOCK_PI mints a fresh bucket for the same
    /// key -> TWO owners of one PI mutex; or a waiter enqueues on an orphan that no waker can
    /// find). Set-once, never cleared (a tombstoned `Arc` is discarded). A first-publish site
    /// that observes `unlinked` retries `get_or_create_bucket` to obtain the live entry.
    unlinked: bool,
    /// Shard index in `FUTEX_TABLE` while this bucket is table-resident (`None`
    /// before publication, after unlinking, or for standalone test buckets).
    home_shard: Option<u8>,
}

impl FutexBucket {
    fn new(queue: FutexQueueRef, space_pin: Option<FutexSpacePin>) -> Self {
        FutexBucket {
            uid_slot: None,
            queue,
            waiter_count: 0,
            waiters: AdmittedDeque::new(HeapClass::Futex),
            space_pin,
            pi_owner: None,
            pi_waiters: AdmittedMap::new(HeapClass::Futex),
            pi_seq: 0,
            unlinked: false,
            home_shard: None,
        }
    }

    fn set_pi_owner(&mut self, owner: Option<PiOwner>) {
        let old = self.pi_owner;
        self.pi_owner = owner;
        if let Some(shard_idx) = self.home_shard {
            if let Some(prev) = old {
                if owner.is_none_or(|next| next.pid != prev.pid) {
                    pi_owner_account_dec(shard_idx as usize, prev.pid);
                }
            }
            if let Some(next) = owner {
                if old.is_none_or(|prev| prev.pid != next.pid) {
                    pi_owner_account_inc(shard_idx as usize, next.pid);
                }
            }
        }
    }

    fn attach_home_shard(&mut self, shard_idx: usize) {
        debug_assert!(self.home_shard.is_none());
        self.home_shard = Some(shard_idx as u8);
        if let Some(owner) = self.pi_owner {
            pi_owner_account_inc(shard_idx, owner.pid);
        }
    }

    fn detach_home_shard(&mut self) {
        if let Some(shard_idx) = self.home_shard.take() {
            if let Some(owner) = self.pi_owner {
                pi_owner_account_dec(shard_idx as usize, owner.pid);
            }
        }
    }

    fn has_mm_pin(&self) -> bool {
        matches!(self.space_pin, Some(FutexSpacePin::Mm(_)))
    }

    /// PI parity: whether a plain-waiter record belongs to a
    /// FUTEX_WAIT_REQUEUE_PI waiter. Plain wakes and requeues refuse such a
    /// word (EINVAL), as Linux does.
    fn has_requeue_pi_waiters(&self) -> bool {
        self.waiters.iter().any(FutexWaiterRecord::is_requeue_pi)
    }

    /// The next PI arrival number (FIFO among equal priorities).
    fn next_pi_seq(&mut self) -> u64 {
        let seq = self.pi_seq;
        self.pi_seq = self.pi_seq.wrapping_add(1);
        seq
    }

    /// Drop the PI state once nothing needs it: no PI waiter is left and no
    /// fixup is pending (invariant I-PI1, re-established before every PI
    /// bucket-lock release). Returns the owner it dropped.
    fn settle_pi_state(&mut self) -> Option<ProcessId> {
        match self.pi_owner {
            Some(owner) if self.pi_waiters.is_empty() && !owner.fixup => {
                self.set_pi_owner(None);
                Some(owner.pid)
            }
            _ => None,
        }
    }

    /// Whether every task of this bucket's address space is gone. Shared and
    /// test buckets are never swept as dead private spaces.
    fn space_is_dead(&self) -> bool {
        matches!(&self.space_pin, Some(FutexSpacePin::Mm(pin)) if pin.strong_count() == 0)
    }

    fn record_position(&self, pid: u32) -> Option<usize> {
        self.waiters.iter().position(|record| record.pid() == pid)
    }

    fn record_position_waitv(&self, pid: u32, waitv_idx: usize) -> Option<usize> {
        self.waiters
            .iter()
            .position(|record| record.pid() == pid && record.waitv_idx() == Some(waitv_idx))
    }
}

impl Drop for FutexBucket {
    fn drop(&mut self) {
        self.set_pi_owner(None);
        self.detach_home_shard();
    }
}

// ============================================================================
// futex parity: key spaces, waiter records and wake marks
// ============================================================================

/// The key space of private futexes: the task's address space.
///
/// `id` is the address of the shared `MmState` allocation. Every task that
/// shares an address space (CLONE_VM, thread or not) holds the same `Arc`;
/// fork and the initial process allocate a new one; exec keeps it (exec runs
/// only when the caller is the space's sole user). Linux keys private futexes
/// by `mm` for the same reason: a CLONE_VM child that is not a thread can wake
/// its parent.
///
/// An address alone could be reused by a later address space. `pin` is a
/// `Weak` reference: bucket creation stores it, which keeps the allocation
/// (not the `MmState` value, and without touching `Arc::strong_count`, which
/// the address-space sharing checks read) from being freed while any bucket
/// of the space exists. A live space's id therefore never equals the id of a
/// bucket left over from a dead one.
/// Global key-space ID for cross-process shared futexes (`MAP_SHARED` mappings
/// accessed without `FUTEX_PRIVATE_FLAG`). The value `1` is odd and therefore
/// guaranteed never to collide with any aligned `Arc<MmLock>` pointer used as a
/// private [`FutexSpace`] ID.
/// Legacy sentinel constant for cross-process shared futex space IDs.
/// Shared futexes now use per-backing-object odd space IDs:
/// - `SharedAnonPages`: monotonic odd IDs with `(id & 0b11) == 0b01` (`5, 9, 13, ...`)
/// - `MAP_SHARED` files: monotonic odd IDs with `(id & 0b11) == 0b11` (`3, 7, 11, ...`)
/// Both are disjoint from 8-byte-aligned `Arc<MmLock>` pointers (`(id & 0b11) == 0b00`)
/// and from `SHARED_FUTEX_SPACE_ID` (`1`).
pub const SHARED_FUTEX_SPACE_ID: usize = 1;

/// Exact backing identity for a cross-process shared futex (N-21 / N-24).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharedFutexBacking {
    /// `SharedAnonPages` monotonic space ID (`MAP_SHARED | MAP_ANONYMOUS`, SysV SHM, etc.).
    Anon { space_id: usize },
    /// File-backed `MAP_SHARED` inode identity `(fs_id, ino)`.
    File { fs_id: u64, ino: u64 },
}

/// Lifetime pin keeping a `(fs_id, ino) -> space_id` entry live in
/// [`SHARED_FILE_FUTEX_SPACES`] for as long as any in-flight syscall or live
/// `FutexBucket` references that shared file.
struct SharedFileSpacePin {
    dev_ino: (u64, u64),
    space_id: usize,
}

#[derive(Clone)]
enum FutexSpacePin {
    Mm(Weak<MmLock>),
    SharedFile(Arc<SharedFileSpacePin>),
}

static NEXT_SHARED_FILE_FUTEX_ID: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(3);

lazy_static::lazy_static! {
    /// Active `(fs_id, ino) -> (space_id, Weak<SharedFileSpacePin>)` registry for
    /// file-backed `MAP_SHARED` futexes. Entries are automatically pruned when
    /// the last `FutexSpace` and `FutexBucket` referencing that file drop.
    static ref SHARED_FILE_FUTEX_SPACES: Mutex<AdmittedMap<(u64, u64), (usize, Weak<SharedFileSpacePin>)>> =
        Mutex::new(AdmittedMap::new(HeapClass::Futex));
}

impl Drop for SharedFileSpacePin {
    fn drop(&mut self) {
        let retired = {
            let mut map = SHARED_FILE_FUTEX_SPACES.lock();
            let should_remove = map
                .get(&self.dev_ino)
                .is_some_and(|(id, weak)| *id == self.space_id && weak.strong_count() == 0);
            if should_remove {
                let _ = map.remove_retaining_capacity(&self.dev_ino);
            }
            map.take_empty_capacity()
        };
        drop(retired);
    }
}

/// Look up an already-active shared-file futex space ID without allocating.
/// Returns `None` if no live buckets or in-flight syscalls reference `(fs_id, ino)`.
pub fn lookup_shared_file_space(fs_id: u64, ino: u64) -> Option<usize> {
    let map = SHARED_FILE_FUTEX_SPACES.lock();
    map.get(&(fs_id, ino))
        .and_then(|(id, weak)| (weak.strong_count() > 0).then_some(*id))
}

fn get_or_create_shared_file_space(
    fs_id: u64,
    ino: u64,
) -> Result<(usize, Arc<SharedFileSpacePin>), FutexError> {
    let dev_ino = (fs_id, ino);
    {
        let map = SHARED_FILE_FUTEX_SPACES.lock();
        if let Some((id, weak)) = map.get(&dev_ino) {
            if let Some(pin) = weak.upgrade() {
                return Ok((*id, pin));
            }
        }
    }

    // Allocate outside the registry lock.
    // lint-fetch-add: allow (monotonic 64-bit shared file futex space ID, +4 step)
    let new_id = NEXT_SHARED_FILE_FUTEX_ID.fetch_add(4, Ordering::Relaxed);
    let new_pin = Arc::try_new(SharedFileSpacePin {
        dev_ino,
        space_id: new_id,
    })
    .map_err(|_| FutexError::TooManyBuckets)?;

    let mut existing_winner: Option<(usize, Arc<SharedFileSpacePin>)> = None;
    {
        let mut map = SHARED_FILE_FUTEX_SPACES.lock();
        if let Some((id, weak)) = map.get(&dev_ino) {
            if let Some(pin) = weak.upgrade() {
                existing_winner = Some((*id, pin));
            }
        }
        if existing_winner.is_none() {
            if map.get(&dev_ino).is_some() {
                let _ = map.remove_retaining_capacity(&dev_ino);
            }
            if map
                .try_insert(dev_ino, (new_id, Arc::downgrade(&new_pin)))
                .is_err()
            {
                drop(map);
                drop(new_pin);
                return Err(FutexError::TooManyBuckets);
            }
        }
    }
    if let Some(winner) = existing_winner {
        // `new_pin`'s Drop checks `*id == self.space_id` so it won't disturb `winner`.
        drop(new_pin);
        return Ok(winner);
    }
    Ok((new_id, new_pin))
}

#[derive(Clone)]
pub struct FutexSpace {
    id: usize,
    pin: Option<FutexSpacePin>,
    shared_backing: Option<SharedFutexBacking>,
}

impl FutexSpace {
    /// The key space of an address space. The caller holds a strong
    /// reference, so the pin taken here is never the allocation's last.
    pub fn of_mm(mm: &Arc<MmLock>) -> Self {
        Self {
            id: Self::id_of_mm(mm),
            pin: Some(FutexSpacePin::Mm(Arc::downgrade(mm))),
            shared_backing: None,
        }
    }

    /// Shared key space for a `SharedAnonPages` backing (`MAP_SHARED | MAP_ANONYMOUS`,
    /// SysV SHM, `memfd_secret`, etc.), identified by its monotonic odd `space_id`.
    pub const fn shared_anon(space_id: usize) -> Self {
        Self {
            id: space_id,
            pin: None,
            shared_backing: Some(SharedFutexBacking::Anon { space_id }),
        }
    }

    /// Shared key space for a `MAP_SHARED` file inode `(fs_id, ino)`.
    pub fn try_shared_file(fs_id: u64, ino: u64) -> Result<Self, FutexError> {
        let (id, pin) = get_or_create_shared_file_space(fs_id, ino)?;
        Ok(Self {
            id,
            pin: Some(FutexSpacePin::SharedFile(pin)),
            shared_backing: Some(SharedFutexBacking::File { fs_id, ino }),
        })
    }

    /// Lookup-only shared file space (zero allocation; returns `None` if no
    /// bucket or active syscall currently exists for `(fs_id, ino)`).
    pub fn lookup_shared_file(fs_id: u64, ino: u64) -> Option<Self> {
        let map = SHARED_FILE_FUTEX_SPACES.lock();
        let (id, weak) = map.get(&(fs_id, ino))?;
        let pin = weak.upgrade()?;
        Some(Self {
            id: *id,
            pin: Some(FutexSpacePin::SharedFile(pin)),
            shared_backing: Some(SharedFutexBacking::File { fs_id, ino }),
        })
    }

    /// Legacy sentinel shared space (kept for compatibility; PI attach rejects it).
    pub const fn shared() -> Self {
        Self {
            id: SHARED_FUTEX_SPACE_ID,
            pin: None,
            shared_backing: None,
        }
    }

    /// The key space of a task; read it under the task's PCB lock.
    pub fn of_process(proc: &process::Process) -> Self {
        Self::of_mm(&proc.mm)
    }

    /// The space id alone, for lookups that never create a bucket.
    pub fn id_of_mm(mm: &Arc<MmLock>) -> usize {
        Arc::as_ptr(mm) as usize
    }

    pub fn id(&self) -> usize {
        self.id
    }

    pub const fn shared_backing(&self) -> Option<SharedFutexBacking> {
        self.shared_backing
    }

    #[cfg(test)]
    fn unpinned(id: usize) -> Self {
        Self {
            id,
            pin: None,
            shared_backing: None,
        }
    }
}

/// One plain (non-PI) waiter, queued in its home bucket's `waiters`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FutexWaiterRecord {
    /// The `(space_id, addr)` key the task called FUTEX_WAIT on. The task sleeps
    /// on that bucket's queue for the whole wait; a requeue (including across
    /// distinct per-object shared spaces) moves this record but not the task, so
    /// a waker readies the task through this full key.
    origin: FutexKey,
    /// Packed `(waitv_idx << 24) | pid`:
    /// - bits `0..24`: waiter's PID (at most `PID_MAX <= 0x00ff_ffff`).
    /// - bits `24..32`: `futex_waitv` entry index (`0..128`) or `WAITV_IDX_NONE`
    ///   (`0xff`) for non-`waitv` records. Packing keeps `FutexWaiterRecord`
    ///   strictly 24 bytes (3 words) while letting `futex_waitv` unwind identify
    ///   each requeued entry's exact index.
    pid_and_idx: u32,
    /// The wait's bitset; never 0 for a plain waiter (FUTEX_WAIT_BITSET
    /// refuses an empty mask). [`REQUEUE_PI_RECORD`] marks a
    /// FUTEX_WAIT_REQUEUE_PI waiter instead.
    bitset: u32,
}

const WAITV_IDX_SHIFT: u32 = 24;
const WAITV_PID_MASK: u32 = (1u32 << WAITV_IDX_SHIFT) - 1;
const WAITV_IDX_NONE: u8 = u8::MAX;
const FUTEX_WAITV_MAX_ENTRIES: usize = 128;

/// PI parity: the `bitset` of a FUTEX_WAIT_REQUEUE_PI waiter's record.
/// Such a record never moves between plain buckets (plain requeues refuse
/// it), so the task sleeps on the bucket that holds the record, and `origin`
/// is free to carry the PI futex key the waiter expects to be requeued to. An
/// empty mask intersects no wake mask, so bitset wakes skip it by
/// construction; the plain wake and requeue paths refuse the word first.
const REQUEUE_PI_RECORD: u32 = 0;

impl FutexWaiterRecord {
    #[inline]
    fn plain(origin: FutexKey, pid: u32, bitset: u32) -> Self {
        debug_assert!(pid <= WAITV_PID_MASK);
        Self {
            origin,
            pid_and_idx: (pid & WAITV_PID_MASK) | ((WAITV_IDX_NONE as u32) << WAITV_IDX_SHIFT),
            bitset,
        }
    }

    #[inline]
    fn waitv(origin: FutexKey, pid: u32, idx: u8) -> Self {
        debug_assert!(pid <= WAITV_PID_MASK);
        debug_assert!((idx as usize) < FUTEX_WAITV_MAX_ENTRIES);
        Self {
            origin,
            pid_and_idx: (pid & WAITV_PID_MASK) | ((idx as u32) << WAITV_IDX_SHIFT),
            bitset: u32::MAX,
        }
    }

    /// A FUTEX_WAIT_REQUEUE_PI waiter that expects to be requeued to `target`.
    fn requeue_pi(target: FutexKey, pid: u32) -> Self {
        Self::plain(target, pid, REQUEUE_PI_RECORD)
    }

    #[inline]
    fn pid(&self) -> u32 {
        self.pid_and_idx & WAITV_PID_MASK
    }

    #[inline]
    fn waitv_idx(&self) -> Option<usize> {
        let idx = (self.pid_and_idx >> WAITV_IDX_SHIFT) as u8;
        (idx != WAITV_IDX_NONE).then_some(idx as usize)
    }

    fn is_requeue_pi(&self) -> bool {
        self.bitset == REQUEUE_PI_RECORD
    }

    /// The PI futex key a FUTEX_WAIT_REQUEUE_PI waiter named as `uaddr2`.
    fn requeue_pi_target(&self) -> Option<FutexKey> {
        self.is_requeue_pi().then_some(self.origin)
    }

    /// The key of the bucket whose queue the task sleeps on, given the key of
    /// the bucket that holds the record.
    fn sleep_origin(&self, home: FutexKey) -> FutexKey {
        if self.is_requeue_pi() {
            home
        } else {
            self.origin
        }
    }
}

// Three words: see FUTEX_PER_WAITER_RAW_BYTES.
const _: () = assert!(size_of::<FutexWaiterRecord>() <= 3 * size_of::<usize>());
const _: () = assert!(process::PID_MAX <= WAITV_PID_MASK as usize);
const _: () = assert!(process::PID_MAX <= u32::MAX as usize);
const _: () = assert!(process::PID_MAX <= FUTEX_TID_MASK as usize);

/// PI parity: one PI waiter, in `FutexBucket::pi_waiters` (keyed by PID).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PiWaiter {
    /// The key of the bucket whose queue the task sleeps on: the PI futex
    /// itself for FUTEX_LOCK_PI, the source futex for a FUTEX_WAIT_REQUEUE_PI
    /// waiter that FUTEX_CMP_REQUEUE_PI moved here (possibly from another
    /// futex space).
    origin: FutexKey,
    /// Arrival order, for FIFO among equal priorities.
    seq: u64,
    /// The waiter's TID as user space sees it: what a hand-off stores in the
    /// word.
    tid: u32,
    priority: PiPriority,
}

// A PI waiter is one queue entry (two words) plus one PI-map entry; together
// they fit FUTEX_PER_WAITER_RAW_BYTES.
const _: () = assert!(
    size_of::<(ProcessId, PiWaiter)>() + 2 * size_of::<usize>() <= FUTEX_PER_WAITER_RAW_BYTES
);

/// PI parity: the owner of a bucket's PI state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PiOwner {
    pid: ProcessId,
    /// The owner's TID as the word names it.
    tid: u32,
    /// Set when the kernel handed the lock to `pid` because the previous
    /// owner died (Linux `exit_pi_state_list` + `fixup_pi_state_owner`): the
    /// word still names the dead owner (or carries TID 0 after the robust
    /// walk), and `pid` stores its own TID from its own context when it wakes.
    fixup: bool,
}

/// What the kernel's PI state looks like to a word check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PiStateView {
    owner_tid: u32,
    fixup: bool,
}

impl From<PiOwner> for PiStateView {
    fn from(owner: PiOwner) -> Self {
        Self {
            owner_tid: owner.tid,
            fixup: owner.fixup,
        }
    }
}

type PreparedWaiterList = PreparedAdmittedDequeCapacity<FutexWaiterRecord>;
type RetiredWaiterList = RetiredAdmittedDequeCapacity<FutexWaiterRecord>;

/// One bit per PID: "a waker removed this task's record". A waker sets it
/// under the record's home bucket lock, before it readies the task; the task
/// clears it before publishing a record, reads it under its origin queue's
/// lock when it arms (a wake that came first means: do not sleep), and reads
/// it in its epilogue (a set mark means the wait reports a wake, whatever
/// else ended the sleep, because the waker counted it). A task has at most
/// one futex wait in flight, so one bit per PID is exact.
const FUTEX_WAKE_MARK_WORDS: usize = process::PID_MAX / 64 + 1;
static FUTEX_WAKE_MARKS: [AtomicU64; FUTEX_WAKE_MARK_WORDS] =
    [const { AtomicU64::new(0) }; FUTEX_WAKE_MARK_WORDS];

fn wake_mark(pid: ProcessId) -> Option<(&'static AtomicU64, u64)> {
    FUTEX_WAKE_MARKS
        .get(pid / 64)
        .map(|word| (word, 1u64 << (pid % 64)))
}

fn clear_wake_mark(pid: ProcessId) {
    if let Some((word, bit)) = wake_mark(pid) {
        word.fetch_and(!bit, Ordering::SeqCst);
    }
}

fn set_wake_mark(pid: ProcessId) {
    if let Some((word, bit)) = wake_mark(pid) {
        word.fetch_or(bit, Ordering::SeqCst);
    }
}

fn wake_mark_is_set(pid: ProcessId) -> bool {
    wake_mark(pid).is_some_and(|(word, bit)| word.load(Ordering::SeqCst) & bit != 0)
}

/// PI parity: one more bit per PID, for the outcome of a PI wait. A
/// waker sets the outcome mark before the wake mark, under the lock of the
/// bucket that held the waiter, so a task that sees its wake mark also sees
/// the outcome. The task clears every mark before it publishes itself.
struct PidMarkSet([AtomicU64; FUTEX_WAKE_MARK_WORDS]);

impl PidMarkSet {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; FUTEX_WAKE_MARK_WORDS])
    }

    fn slot(&self, pid: ProcessId) -> Option<(&AtomicU64, u64)> {
        self.0.get(pid / 64).map(|word| (word, 1u64 << (pid % 64)))
    }

    fn set(&self, pid: ProcessId) {
        if let Some((word, bit)) = self.slot(pid) {
            word.fetch_or(bit, Ordering::SeqCst);
        }
    }

    fn clear(&self, pid: ProcessId) {
        if let Some((word, bit)) = self.slot(pid) {
            word.fetch_and(!bit, Ordering::SeqCst);
        }
    }

    fn is_set(&self, pid: ProcessId) -> bool {
        self.slot(pid)
            .is_some_and(|(word, bit)| word.load(Ordering::SeqCst) & bit != 0)
    }
}

/// "The kernel made this task the owner of the PI futex it waited for."
static PI_GRANT_MARKS: PidMarkSet = PidMarkSet::new();
/// "FUTEX_CMP_REQUEUE_PI refused to requeue this task: it owns the PI
/// futex" (Linux wakes it with EDEADLK).
static PI_DEADLOCK_MARKS: PidMarkSet = PidMarkSet::new();

/// Per-PID bit set while a task is inside a futex wait (from before publishing
/// its waiter record until its wait epilogue finishes removing itself). Tasks
/// that never entered a futex wait, or returned cleanly from one, have this bit
/// clear so `cleanup_process_futexes` skips scanning `FUTEX_TABLE` in O(1).
static FUTEX_INFLIGHT_WAIT_PIDS: PidMarkSet = PidMarkSet::new();

struct FutexWaitActiveGuard {
    pid: ProcessId,
}

impl FutexWaitActiveGuard {
    #[inline]
    fn new(pid: ProcessId) -> Self {
        FUTEX_INFLIGHT_WAIT_PIDS.set(pid);
        Self { pid }
    }
}

impl Drop for FutexWaitActiveGuard {
    #[inline]
    fn drop(&mut self) {
        FUTEX_INFLIGHT_WAIT_PIDS.clear(self.pid);
    }
}

/// Lock-free hash-bucketed counters of table-resident PI states owned per PID,
/// plus a global active-PI-owner count. Lets `release_pi_states_of(dead)` and
/// `cleanup_process_futexes` skip all shard locks in O(1) whenever the exiting
/// task owns no PI state.
const FUTEX_PID_HASH_BUCKETS: usize = 1024;
static FUTEX_PI_ACTIVE_OWNERS: AtomicUsize = AtomicUsize::new(0);
static FUTEX_PI_OWNER_PID_COUNTS: [AtomicU32; FUTEX_PID_HASH_BUCKETS] =
    [const { AtomicU32::new(0) }; FUTEX_PID_HASH_BUCKETS];

#[inline]
fn pi_owner_pid_slot(pid: ProcessId) -> &'static AtomicU32 {
    &FUTEX_PI_OWNER_PID_COUNTS[pid & (FUTEX_PID_HASH_BUCKETS - 1)]
}

#[inline]
fn pi_owner_account_inc(shard_idx: usize, pid: ProcessId) {
    FUTEX_TABLE[shard_idx]
        .pi_owners
        .fetch_add(1, Ordering::SeqCst);
    pi_owner_pid_slot(pid).fetch_add(1, Ordering::SeqCst);
    FUTEX_PI_ACTIVE_OWNERS.fetch_add(1, Ordering::SeqCst);
}

#[inline]
fn pi_owner_account_dec(shard_idx: usize, pid: ProcessId) {
    FUTEX_PI_ACTIVE_OWNERS.fetch_sub(1, Ordering::SeqCst);
    pi_owner_pid_slot(pid).fetch_sub(1, Ordering::SeqCst);
    FUTEX_TABLE[shard_idx]
        .pi_owners
        .fetch_sub(1, Ordering::SeqCst);
}

#[inline]
fn pi_owner_pid_has_state(pid: ProcessId) -> bool {
    FUTEX_PI_ACTIVE_OWNERS.load(Ordering::SeqCst) > 0
        && pi_owner_pid_slot(pid).load(Ordering::SeqCst) > 0
}

/// Clear every wait-outcome mark of `pid` before it publishes a new wait.
fn clear_wait_marks(pid: ProcessId) {
    clear_wake_mark(pid);
    PI_GRANT_MARKS.clear(pid);
    PI_DEADLOCK_MARKS.clear(pid);
}

/// Origin lookups take table locks, so requeued waiters wake after dropping
/// their home bucket. PI grants also wait until the new owner is boosted.
/// Ordinary wakes and requeues flush full batches between passes. WAKE_OP
/// collects both keys in one pass and reserves any overflow before the CAS.
/// Keep the inline batch near 2 KiB on the 16 KiB kernel stack.
const FUTEX_DEFERRED_WAKES: usize = 64;
const FUTEX_WOKEN_HINTS: usize = 32;

struct FutexDeferredWakes<const N: usize = FUTEX_DEFERRED_WAKES> {
    entries: [(FutexKey, u32); N],
    len: usize,
    /// `(pid, generation)` pairs readied directly under the home bucket lock,
    /// carrying the exact identity captured at wake time so deferred placement
    /// rejects any recycled PID.
    woken: [(u32, u64); FUTEX_WOKEN_HINTS],
    woken_len: usize,
}

impl FutexDeferredWakes {
    const fn new() -> Self {
        Self::new_bounded()
    }
}

impl<const N: usize> FutexDeferredWakes<N> {
    const fn new_bounded() -> Self {
        Self {
            entries: [((0, 0), 0); N],
            len: 0,
            woken: [(0, 0); FUTEX_WOKEN_HINTS],
            woken_len: 0,
        }
    }

    #[inline]
    fn is_full(&self) -> bool {
        self.len >= self.entries.len()
    }

    fn push(&mut self, origin: FutexKey, pid: u32) {
        // A full batch would mean a bucket held more records than its bound,
        // and dropping the wake would strand a task whose record is gone.
        assert!(
            self.len < self.entries.len(),
            "GAP-5 futex: more deferred wakes than one bucket's record bound"
        );
        self.entries[self.len] = (origin, pid);
        self.len += 1;
    }

    fn push_woken(&mut self, pid: u32, generation: u64) {
        if self.woken_len < self.woken.len() {
            self.woken[self.woken_len] = (pid, generation);
            self.woken_len += 1;
        }
    }

    /// Ready each deferred task on its origin bucket's queue, apply wake-affine
    /// placement for all woken tasks, and flush targeted wake kicks right away.
    /// Call with no lock held.
    ///
    /// The origin bucket is table-resident while the task is still asleep
    /// there (its `waiter_count` attachment lasts until the task's own
    /// epilogue). If the lookup finds no bucket, the task has already left.
    /// Every entry's waker set the task's wake mark first, and a wait clears
    /// its mark before it publishes itself and arms; the mark is checked
    /// under the queue lock the arm takes, so a wake that runs after the
    /// task left this wait and started another (on the same word or a newer
    /// bucket for it) does not end the new one.
    fn run(&self) {
        self.run_with_extra(&[]);
    }

    fn run_with_extra(&self, extra: &[(FutexKey, u32)]) {
        let mut any_woken = false;
        for &(pid, generation) in &self.woken[..self.woken_len] {
            kernel_core::wait_kick::note_wake_affine(pid as ProcessId, generation);
            any_woken = true;
        }
        for &(origin, pid) in self.entries[..self.len].iter().chain(extra) {
            let bucket = lookup_bucket(origin);
            if let Some(bucket) = bucket {
                let queue = bucket.lock().queue.clone();
                let pid = pid as ProcessId;
                if let Some(generation) =
                    queue.wake_specific_if_with_generation(pid, || wake_mark_is_set(pid))
                {
                    kernel_core::wait_kick::note_wake_affine(pid, generation);
                    any_woken = true;
                }
            }
        }
        if any_woken {
            kernel_core::flush_wake_kicks_or_preempt();
        }
    }
}

/// Exact count of buckets currently resident across all shards of `FUTEX_TABLE`.
/// Maintained atomically with `SeqCst` so `lookup_bucket()` can return `None`
/// on an empty table without taking any shard mutex while staying sequentially
/// consistent with userspace futex-word stores/loads.
static FUTEX_TABLE_LEN: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Number of cache-line-aligned shards backing `FUTEX_TABLE`.
const FUTEX_TABLE_SHARDS: usize = 64;

#[repr(align(64))]
struct FutexTableShard {
    map: Mutex<AdmittedMap<FutexKey, FutexBucketRef>>,
    len: AtomicUsize,
    pi_owners: AtomicUsize,
}

impl FutexTableShard {
    const fn new() -> Self {
        Self {
            map: Mutex::new(AdmittedMap::new(HeapClass::Futex)),
            len: AtomicUsize::new(0),
            pi_owners: AtomicUsize::new(0),
        }
    }
}

/// Global sharded Futex table keyed by `(space_id, vaddr)`.
static FUTEX_TABLE: [FutexTableShard; FUTEX_TABLE_SHARDS] =
    [const { FutexTableShard::new() }; FUTEX_TABLE_SHARDS];

/// Monotonic seqlock counter incremented under both shard locks whenever a
/// requeue moves waiter records across buckets, ensuring `take_moved_record`
/// never misses an in-flight cross-shard move.
static FUTEX_REQUEUE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Lock order: requeue gate -> shard(s) -> bucket(s). Moves take a shared
/// guard. Only a scan invalidated by a move needs to exclude further moves.
static FUTEX_REQUEUE_GATE: OwnerCpuRwLock<()> = OwnerCpuRwLock::new(());

#[inline]
fn futex_shard_index(key: FutexKey) -> usize {
    let mut x = (key.0 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (key.1 as u64);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    (x as usize) & (FUTEX_TABLE_SHARDS - 1)
}

#[inline]
fn try_reserve_global_futex_slot(limit: usize) -> bool {
    match FUTEX_TABLE_LEN.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |cur| {
        if cur < limit {
            Some(cur + 1)
        } else {
            None
        }
    }) {
        Ok(_) => {
            // Commuting atomic increment cannot be reordered into clobbering
            // `FUTEX_ACTIVE_BUCKETS` to 0 while another shard holds a bucket.
            kernel_core::syscall::inc_futex_active_buckets();
            true
        }
        Err(_) => false,
    }
}

#[inline]
fn release_global_futex_slot_only() {
    kernel_core::syscall::dec_futex_active_buckets();
    FUTEX_TABLE_LEN.fetch_sub(1, Ordering::SeqCst);
}

#[inline]
fn release_global_futex_slot(space: usize, had_mm_pin: bool) -> Option<Weak<MmLock>> {
    let retired_pin = record_space_bucket_removed(space, had_mm_pin);
    release_global_futex_slot_only();
    retired_pin
}

/// Number of cache-line-aligned shards for per-space preparation gates and
/// live-bucket counts.
const FUTEX_SPACE_SHARDS: usize = 64;

/// Bijective on every 64 consecutive integers (for sequential test/shared IDs)
/// while also spreading 64-byte-aligned `MmState` pointers and odd monotonic
/// `SharedAnon` IDs evenly across all 64 shards.
#[inline]
fn futex_space_shard_index(space: usize) -> usize {
    (space ^ (space >> 1) ^ (space >> 6) ^ (space >> 12)) & (FUTEX_SPACE_SHARDS - 1)
}

const FUTEX_SPACE_COUNT_SLOTS_PER_SHARD: usize = 64;

struct FutexSpaceCountEntry {
    space: usize,
    count: usize,
    mm_pin: Option<Weak<MmLock>>,
}

impl FutexSpaceCountEntry {
    const fn empty() -> Self {
        Self {
            space: 0,
            count: 0,
            mm_pin: None,
        }
    }
}

struct FutexSpaceCountShardState {
    entries: [FutexSpaceCountEntry; FUTEX_SPACE_COUNT_SLOTS_PER_SHARD],
    len: usize,
    overflow_buckets: usize,
    overflow_mm_buckets: usize,
}

impl FutexSpaceCountShardState {
    const fn new() -> Self {
        Self {
            entries: [const { FutexSpaceCountEntry::empty() }; FUTEX_SPACE_COUNT_SLOTS_PER_SHARD],
            len: 0,
            overflow_buckets: 0,
            overflow_mm_buckets: 0,
        }
    }
}

#[repr(align(64))]
struct FutexSpaceCountShard {
    state: Mutex<FutexSpaceCountShardState>,
    mm_pinned_spaces: AtomicUsize,
}

impl FutexSpaceCountShard {
    const fn new() -> Self {
        Self {
            state: Mutex::new(FutexSpaceCountShardState::new()),
            mm_pinned_spaces: AtomicUsize::new(0),
        }
    }
}

/// Per-space live-bucket counts and private-MM weak pins, sharded by space ID.
/// Leaf lock (`FUTEX_TABLE` shard -> `FUTEX_SPACE_COUNTS` shard); never drops
/// `Weak<MmLock>` while holding the shard lock.
static FUTEX_SPACE_COUNTS: [FutexSpaceCountShard; FUTEX_SPACE_SHARDS] =
    [const { FutexSpaceCountShard::new() }; FUTEX_SPACE_SHARDS];
static FUTEX_MM_PINNED_SPACES_TOTAL: AtomicUsize = AtomicUsize::new(0);
static FUTEX_OVERFLOW_MM_BUCKETS_TOTAL: AtomicUsize = AtomicUsize::new(0);

/// Record a bucket insertion for `space`. Returns any unconsumed `Weak<MmLock>`
/// so the caller drops it outside both `FUTEX_SPACE_COUNTS` and `FUTEX_TABLE`.
fn record_space_bucket_inserted(
    space: usize,
    mut mm_pin: Option<Weak<MmLock>>,
) -> Option<Weak<MmLock>> {
    let shard = &FUTEX_SPACE_COUNTS[futex_space_shard_index(space)];
    let mut state = shard.state.lock();
    let len = state.len;
    for entry in &mut state.entries[..len] {
        if entry.space == space {
            entry.count += 1;
            if entry.mm_pin.is_none() && mm_pin.is_some() {
                entry.mm_pin = mm_pin.take();
                shard.mm_pinned_spaces.fetch_add(1, Ordering::Release);
                FUTEX_MM_PINNED_SPACES_TOTAL.fetch_add(1, Ordering::Release);
            }
            return mm_pin;
        }
    }
    if state.len < FUTEX_SPACE_COUNT_SLOTS_PER_SHARD {
        let idx = state.len;
        let has_pin = mm_pin.is_some();
        state.entries[idx] = FutexSpaceCountEntry {
            space,
            count: 1,
            mm_pin: mm_pin.take(),
        };
        state.len += 1;
        if has_pin {
            shard.mm_pinned_spaces.fetch_add(1, Ordering::Release);
            FUTEX_MM_PINNED_SPACES_TOTAL.fetch_add(1, Ordering::Release);
        }
    } else {
        state.overflow_buckets += 1;
        if mm_pin.is_some() {
            state.overflow_mm_buckets += 1;
            FUTEX_OVERFLOW_MM_BUCKETS_TOTAL.fetch_add(1, Ordering::Release);
        }
    }
    mm_pin
}

/// Record a bucket removal for `space`. Returns any retired `Weak<MmLock>`
/// so the caller drops it outside both `FUTEX_SPACE_COUNTS` and `FUTEX_TABLE`.
fn record_space_bucket_removed(space: usize, had_mm_pin: bool) -> Option<Weak<MmLock>> {
    let shard = &FUTEX_SPACE_COUNTS[futex_space_shard_index(space)];
    let mut state = shard.state.lock();
    let len = state.len;
    for idx in 0..len {
        if state.entries[idx].space == space {
            state.entries[idx].count -= 1;
            if state.entries[idx].count == 0 {
                let retired_pin = state.entries[idx].mm_pin.take();
                let last = len - 1;
                if idx != last {
                    let moved_space = state.entries[last].space;
                    let moved_count = state.entries[last].count;
                    let moved_pin = state.entries[last].mm_pin.take();
                    state.entries[idx] = FutexSpaceCountEntry {
                        space: moved_space,
                        count: moved_count,
                        mm_pin: moved_pin,
                    };
                }
                state.entries[last] = FutexSpaceCountEntry::empty();
                state.len = last;
                if retired_pin.is_some() {
                    FUTEX_MM_PINNED_SPACES_TOTAL.fetch_sub(1, Ordering::Release);
                    shard.mm_pinned_spaces.fetch_sub(1, Ordering::Release);
                }
                return retired_pin;
            }
            return None;
        }
    }
    if state.overflow_buckets > 0 {
        state.overflow_buckets -= 1;
    }
    if had_mm_pin && state.overflow_mm_buckets > 0 {
        state.overflow_mm_buckets -= 1;
        FUTEX_OVERFLOW_MM_BUCKETS_TOTAL.fetch_sub(1, Ordering::Release);
    }
    None
}

fn count_space_buckets_slow(space: usize) -> usize {
    let mut count = 0usize;
    for shard in &FUTEX_TABLE {
        if shard.len.load(Ordering::Acquire) == 0 {
            continue;
        }
        let table = shard.map.lock();
        count += table.range((space, 0)..=(space, usize::MAX)).count();
    }
    count
}

#[inline]
fn count_space_buckets(space: usize) -> usize {
    let shard = &FUTEX_SPACE_COUNTS[futex_space_shard_index(space)];
    let overflow = {
        let state = shard.state.lock();
        if state.overflow_buckets == 0 {
            for entry in &state.entries[..state.len] {
                if entry.space == space {
                    return entry.count;
                }
            }
            return 0;
        }
        true
    };
    debug_assert!(overflow);
    count_space_buckets_slow(space)
}

fn with_two_futex_shards<R>(
    key1: FutexKey,
    key2: FutexKey,
    lookup_second: bool,
    f: impl FnOnce(Option<FutexBucketRef>, Option<FutexBucketRef>) -> R,
) -> R {
    let i1 = futex_shard_index(key1);
    if !lookup_second {
        let s1 = FUTEX_TABLE[i1].map.lock();
        let b1 = s1.get(&key1).cloned();
        return f(b1, None);
    }
    let _moving = FUTEX_REQUEUE_GATE.read();
    let i2 = futex_shard_index(key2);
    if i1 == i2 {
        let s = FUTEX_TABLE[i1].map.lock();
        let b1 = s.get(&key1).cloned();
        let b2 = s.get(&key2).cloned();
        f(b1, b2)
    } else if i1 < i2 {
        let s1 = FUTEX_TABLE[i1].map.lock();
        let s2 = FUTEX_TABLE[i2].map.lock();
        let b1 = s1.get(&key1).cloned();
        let b2 = s2.get(&key2).cloned();
        f(b1, b2)
    } else {
        let s2 = FUTEX_TABLE[i2].map.lock();
        let s1 = FUTEX_TABLE[i1].map.lock();
        let b1 = s1.get(&key1).cloned();
        let b2 = s2.get(&key2).cloned();
        f(b1, b2)
    }
}

fn lookup_bucket(key: FutexKey) -> Option<FutexBucketRef> {
    if FUTEX_TABLE_LEN.load(Ordering::SeqCst) == 0 {
        return None;
    }
    let shard = &FUTEX_TABLE[futex_shard_index(key)];
    if shard.len.load(Ordering::Acquire) == 0 {
        return None;
    }
    let table = shard.map.lock();
    table.get(&key).cloned()
}

/// Complete a waker's removal of `record` from `bucket` (whose key is
/// `home`): publish the wake mark, then ready the task on its origin queue,
/// now if that is this bucket's queue, else after the lock is dropped.
fn dequeue_record_locked<const N: usize>(
    bucket: &FutexBucket,
    home: FutexKey,
    record: FutexWaiterRecord,
    deferred: &mut FutexDeferredWakes<N>,
) {
    let pid = record.pid();
    set_wake_mark(pid as ProcessId);
    let origin = record.sleep_origin(home);
    if origin == home {
        if let Some(generation) = bucket.queue.wake_specific_with_generation(pid as ProcessId) {
            deferred.push_woken(pid, generation);
        }
    } else {
        deferred.push(origin, pid);
    }
}

/// Under the bucket lock: take up to `max` records, oldest first, whose
/// bitset intersects `mask`, and wake their tasks. Returns how many.
fn take_waiters_locked<const N: usize>(
    bucket: &mut FutexBucket,
    home: FutexKey,
    max: usize,
    mask: u32,
    deferred: &mut FutexDeferredWakes<N>,
) -> usize {
    let mut taken = 0;
    let mut index = 0;
    while taken < max {
        let Some(record) = bucket.waiters.get(index).copied() else {
            break;
        };
        if record.bitset & mask == 0 {
            index += 1;
            continue;
        }
        if record.sleep_origin(home) != home && deferred.is_full() {
            break;
        }
        bucket.waiters.remove_retaining_capacity(index);
        dequeue_record_locked(bucket, home, record, deferred);
        taken += 1;
    }
    taken
}

/// Under the source (and target) bucket locks: wake up to `nr_wake` of the
/// source's waiters, oldest first, then move up to `nr_requeue` more to the
/// target, where they keep sleeping and keep their bitsets. A waiter that
/// cannot be moved (no target, a target holding [`MAX_FUTEX_WAITERS_PER_BUCKET`]
/// records, which keeps the rest of [`MAX_FUTEX_RECORDS_PER_BUCKET`] for its
/// direct waiters, or target backing that a racing growth used up) is woken
/// instead: an early return
/// from FUTEX_WAIT is always allowed, a waiter left behind on the source
/// would miss the wake its waker will send to the target. Returns (woken,
/// requeued); fallback wakes count as requeued, as Linux counts every waiter
/// it handled beyond `nr_wake`.
fn requeue_locked(
    source: &mut FutexBucket,
    source_key: FutexKey,
    mut target: Option<&mut FutexBucket>,
    nr_wake: usize,
    nr_requeue: usize,
    deferred: &mut FutexDeferredWakes,
) -> (usize, usize) {
    let woken = take_waiters_locked(
        source,
        source_key,
        nr_wake,
        FUTEX_BITSET_MATCH_ANY,
        deferred,
    );
    // If `nr_wake` stopped early because the 64-entry deferred-wake batch
    // filled, return immediately so the caller flushes wakes and finishes
    // `nr_wake` BEFORE requeuing subsequent waiters to `target`.
    if woken < nr_wake && deferred.is_full() {
        return (woken, 0);
    }
    let mut requeued = 0;
    while requeued < nr_requeue {
        let Some(&record) = source.waiters.front() else {
            break;
        };
        let can_move = match target.as_deref() {
            Some(target) => {
                target.waiters.len() < MAX_FUTEX_WAITERS_PER_BUCKET
                    && target.waiters.len() < target.waiters.capacity()
            }
            None => false,
        };
        if !can_move && record.sleep_origin(source_key) != source_key && deferred.is_full() {
            break;
        }
        let Some(record) = source.waiters.pop_front_retaining_capacity() else {
            break;
        };
        let moved = match target.as_deref_mut() {
            Some(target) if target.waiters.len() < MAX_FUTEX_WAITERS_PER_BUCKET => {
                target.waiters.push_back_reserved(record).is_ok()
            }
            _ => false,
        };
        if !moved {
            dequeue_record_locked(source, source_key, record, deferred);
        }
        requeued += 1;
    }
    (woken, requeued)
}

/// Prepare waiter-list backing for `additional` more records outside every
/// lock (RF180-42 pattern); `None` when the current backing suffices.
fn prepare_waiter_list_growth(
    len: usize,
    capacity: usize,
    additional: usize,
) -> Result<Option<PreparedWaiterList>, FutexError> {
    let required = len
        .checked_add(additional)
        .ok_or(FutexError::TooManyBuckets)?;
    if required <= capacity {
        return Ok(None);
    }
    let preferred = capacity
        .max(2)
        .checked_mul(2)
        .ok_or(FutexError::TooManyBuckets)?
        .min(MAX_FUTEX_RECORDS_PER_BUCKET)
        .max(required);
    match PreparedWaiterList::try_new(HeapClass::Futex, preferred) {
        Ok(prepared) => Ok(Some(prepared)),
        Err(_) if preferred != required => PreparedWaiterList::try_new(HeapClass::Futex, required)
            .map(Some)
            .map_err(|_| FutexError::TooManyBuckets),
        Err(_) => Err(FutexError::TooManyBuckets),
    }
}

/// Under the bucket lock: make room for `additional` records without
/// allocating. The replaced backing is handed back through `retired` and
/// must be dropped after the lock. False: the snapshot raced, prepare again.
fn ensure_waiter_list_capacity(
    list: &mut AdmittedDeque<FutexWaiterRecord>,
    additional: usize,
    prepared: &mut Option<PreparedWaiterList>,
    retired: &mut Option<RetiredWaiterList>,
) -> bool {
    let Some(required) = list.len().checked_add(additional) else {
        return false;
    };
    if required <= list.capacity() {
        return true;
    }
    install_waiter_list_backing(list, prepared, retired);
    required <= list.capacity()
}

/// Under the bucket lock: install `prepared` if it is larger than the
/// current backing. Never allocates or frees.
fn install_waiter_list_backing(
    list: &mut AdmittedDeque<FutexWaiterRecord>,
    prepared: &mut Option<PreparedWaiterList>,
    retired: &mut Option<RetiredWaiterList>,
) {
    let Some(backing) = prepared.take() else {
        return;
    };
    if retired.is_some()
        || backing.class() != list.class()
        || backing.capacity() <= list.capacity()
        || backing.capacity() < list.len()
    {
        *prepared = Some(backing);
        return;
    }
    *retired = Some(
        list.install_prepared_deferred(backing)
            .expect("GAP-5 futex waiter-list prepared-capacity invariant"),
    );
}

/// Bounded retry count for obtaining a live (non-tombstoned) bucket. A
/// pathological reaper could repeatedly unlink between create and lock; 128
/// avoids spurious `ENOMEM` (`futex_fatal_error`) on high-churn SMP mutexes
/// (e.g., `kselftest timers/threadtest`) while still guaranteeing termination.
const FUTEX_REVALIDATE_RETRIES: usize = 128;

/// Serialize detached futex preparation per key space (the address
/// space since GAP-5 futex parity; the TGID before) from the first
/// resident-cap check through publication. Sharded across 64 cache-line-aligned
/// buckets hashed by key space so unrelated spaces do not contend on a single
/// global lock or scan thousands of slots. Each shard's mutex protects only
/// slot claim/release and is never held across allocation or a futex/table/queue
/// lock.
const FUTEX_PREPARE_GATE_COUNT: usize = MAX_FUTEX_BUCKETS_GLOBAL_MAX;
const FUTEX_PREPARE_GATE_SLOTS_PER_SHARD: usize =
    FUTEX_PREPARE_GATE_COUNT.div_ceil(FUTEX_SPACE_SHARDS) + 16;

struct FutexPrepareGateShardState {
    spaces: [usize; FUTEX_PREPARE_GATE_SLOTS_PER_SHARD],
    len: usize,
}

impl FutexPrepareGateShardState {
    const fn new() -> Self {
        Self {
            spaces: [0; FUTEX_PREPARE_GATE_SLOTS_PER_SHARD],
            len: 0,
        }
    }
}

#[repr(align(64))]
struct FutexPrepareGateShard {
    state: Mutex<FutexPrepareGateShardState>,
}

impl FutexPrepareGateShard {
    const fn new() -> Self {
        Self {
            state: Mutex::new(FutexPrepareGateShardState::new()),
        }
    }
}

static FUTEX_PREPARE_GATES: [FutexPrepareGateShard; FUTEX_SPACE_SHARDS] =
    [const { FutexPrepareGateShard::new() }; FUTEX_SPACE_SHARDS];
static FUTEX_PREPARE_GATES_ACTIVE: AtomicUsize = AtomicUsize::new(0);

struct FutexPreparePermit {
    shard: usize,
    space: usize,
}

/// One attempt to claim a preparation gate.
enum FutexGateClaim {
    Claimed(FutexPreparePermit),
    /// Another task of the same space is inside its prepare/publish window.
    SameTgidBusy,
    /// Every gate is held by some space.
    RegistryFull,
}

/// How long a task yields to a same-TGID sibling that holds
/// the preparation gate before failing with a resource error (timer ticks,
/// about 2 s at the 1 kHz tick). The holder keeps the gate only across
/// bucket admission and publication, never across the sleep. A deadline rather
/// than a retry count: on an otherwise idle CPU each yield returns at once.
const FUTEX_PREPARE_SIBLING_WAIT_TICKS: u64 = 2000;
/// Backstop on yields for contexts whose tick does not advance (the host
/// harness has no timer).
const FUTEX_PREPARE_SIBLING_MAX_YIELDS: usize = 1 << 16;

impl FutexPreparePermit {
    fn try_claim(space: usize) -> FutexGateClaim {
        let shard = futex_space_shard_index(space);
        let mut state = FUTEX_PREPARE_GATES[shard].state.lock();
        if state.spaces[..state.len].contains(&space) {
            return FutexGateClaim::SameTgidBusy;
        }
        if state.len >= FUTEX_PREPARE_GATE_SLOTS_PER_SHARD {
            return FutexGateClaim::RegistryFull;
        }
        if FUTEX_PREPARE_GATES_ACTIVE
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |cur| {
                (cur < FUTEX_PREPARE_GATE_COUNT).then_some(cur + 1)
            })
            .is_err()
        {
            return FutexGateClaim::RegistryFull;
        }
        let idx = state.len;
        state.spaces[idx] = space;
        state.len = idx + 1;
        FutexGateClaim::Claimed(Self { shard, space })
    }

    fn try_acquire(space: usize) -> Result<Self, FutexError> {
        match Self::try_claim(space) {
            FutexGateClaim::Claimed(permit) => Ok(permit),
            FutexGateClaim::SameTgidBusy | FutexGateClaim::RegistryFull => {
                Err(FutexError::TooManyBuckets)
            }
        }
    }

    /// Claim the gate from a syscall entry, bypassing it
    /// whenever `existing()` observes an already-live bucket.
    ///
    /// While waiting on a same-space sibling that holds the preparation gate,
    /// each retry re-checks `existing()` before trying to claim the gate again:
    /// if the sibling just published the target bucket, waiting siblings take
    /// the fast path in parallel instead of serializing one-by-one through
    /// `FUTEX_PREPARE_GATES`.
    /// Callers hold no lock and run in process context with IRQs enabled.
    fn acquire_unless<T>(
        space: usize,
        check_before_first_claim: bool,
        mut existing: impl FnMut() -> Option<T>,
    ) -> Result<PermitOrExisting<T>, FutexError> {
        if check_before_first_claim {
            if let Some(found) = existing() {
                return Ok(PermitOrExisting::Existing(found));
            }
        }
        let deadline = kernel_core::get_ticks().saturating_add(FUTEX_PREPARE_SIBLING_WAIT_TICKS);
        for attempt in 0..FUTEX_PREPARE_SIBLING_MAX_YIELDS {
            if attempt != 0 {
                if let Some(found) = existing() {
                    return Ok(PermitOrExisting::Existing(found));
                }
            }
            match Self::try_claim(space) {
                FutexGateClaim::Claimed(permit) => return Ok(PermitOrExisting::Permit(permit)),
                FutexGateClaim::RegistryFull => return Err(FutexError::TooManyBuckets),
                FutexGateClaim::SameTgidBusy if kernel_core::get_ticks() >= deadline => break,
                FutexGateClaim::SameTgidBusy => kernel_core::force_reschedule(),
            }
        }
        existing()
            .map(PermitOrExisting::Existing)
            .ok_or(FutexError::TooManyBuckets)
    }

    #[cfg(test)]
    fn acquire(space: usize) -> Result<Self, FutexError> {
        match Self::acquire_unless(space, false, || None::<()>)? {
            PermitOrExisting::Permit(permit) => Ok(permit),
            PermitOrExisting::Existing(()) => unreachable!(),
        }
    }

    /// PI review D2-2: killable counterpart of [`Self::acquire_unless`]
    /// for FUTEX_LOCK_PI, which must not fail with ENOMEM because siblings keep
    /// the gate busy. The gate is held only across bucket admission, so it is
    /// waited for without a bound, until a kill (EINTR) or `deadline`
    /// (ETIMEDOUT), short-circuiting immediately if `existing()` finds a live
    /// bucket. A full registry is still a resource failure.
    fn acquire_killable_unless<T>(
        space: usize,
        pid: ProcessId,
        deadline: Option<u64>,
        mut existing: impl FnMut() -> Option<T>,
    ) -> Result<PermitOrExisting<T>, FutexError> {
        if let Some(found) = existing() {
            return Ok(PermitOrExisting::Existing(found));
        }
        let mut round = 0usize;
        loop {
            if round != 0 {
                if let Some(found) = existing() {
                    return Ok(PermitOrExisting::Existing(found));
                }
            }
            match Self::try_claim(space) {
                FutexGateClaim::Claimed(permit) => return Ok(PermitOrExisting::Permit(permit)),
                FutexGateClaim::RegistryFull => return Err(FutexError::TooManyBuckets),
                FutexGateClaim::SameTgidBusy => pi_pause(pid, deadline, &mut round, false)?,
            }
        }
    }
}

enum PermitOrExisting<T> {
    Permit(FutexPreparePermit),
    Existing(T),
}

impl Drop for FutexPreparePermit {
    fn drop(&mut self) {
        let mut state = FUTEX_PREPARE_GATES[self.shard].state.lock();
        let pos = state.spaces[..state.len]
            .iter()
            .position(|&s| s == self.space)
            .expect("RF180-47 futex preparation permit identity mismatch");
        let last = state.len - 1;
        state.len = last;
        state.spaces[pos] = state.spaces[last];
        state.spaces[last] = 0;
        FUTEX_PREPARE_GATES_ACTIVE.fetch_sub(1, Ordering::SeqCst);
    }
}

/// get-or-create a bucket and ensure the returned `Arc` is not already
/// tombstoned. The per-first-publish-site `unlinked` re-check under the bucket lock is the
/// authoritative guard; this just avoids handing out an obviously-dead `Arc`.
fn get_live_bucket_with(
    mut acquire: impl FnMut() -> Result<FutexBucketRef, FutexError>,
) -> Result<FutexBucketRef, FutexError> {
    for _ in 0..FUTEX_REVALIDATE_RETRIES {
        let bucket = acquire()?;
        if !bucket.lock().unlinked {
            return Ok(bucket);
        }
    }
    Err(FutexError::TooManyBuckets)
}

/// Fast path: return an already-resident, non-tombstoned bucket from
/// `FUTEX_TABLE` without touching `FUTEX_PREPARE_GATES`.
///
/// Checking `!unlinked` under the bucket lock avoids handing out an obviously
/// tombstoned `Arc`; callers must still re-verify `!unlinked` under the bucket
/// lock when publishing a waiter or owner.
fn lookup_live_bucket(key: FutexKey) -> Option<FutexBucketRef> {
    let bucket = lookup_bucket(key)?;
    if !bucket.lock().unlinked {
        Some(bucket)
    } else {
        None
    }
}

fn get_or_create_live_bucket(
    key: FutexKey,
    permit: &FutexPreparePermit,
    space_pin: Option<&FutexSpacePin>,
) -> Result<FutexBucketRef, FutexError> {
    get_live_bucket_with(|| get_or_create_bucket_with_permit(key, permit, space_pin))
}

/// Obtain a live bucket for `key`, taking a per-space [`FutexPreparePermit`]
/// only when `key` is not already resident in `FUTEX_TABLE`.
fn get_or_create_live_bucket_fast(
    key: FutexKey,
    space_pin: Option<&FutexSpacePin>,
) -> Result<FutexBucketRef, FutexError> {
    match FutexPreparePermit::acquire_unless(key.0, true, || lookup_live_bucket(key))? {
        PermitOrExisting::Existing(bucket) => Ok(bucket),
        PermitOrExisting::Permit(permit) => get_or_create_live_bucket(key, &permit, space_pin),
    }
}

/// Slow-path continuation after the caller already observed `lookup_bucket(key)`
/// miss: attempts to claim the preparation gate immediately on the first round,
/// then re-checks [`lookup_live_bucket`] after any sibling-busy yield so a
/// racing creator unblocks all waiting siblings in parallel.
///
/// Pre-allocates both the initial plain-waiter list (`capacity == 4`) and the
/// wait queue's internal waiter backing (`capacity == 4`) under the single
/// creation permit before publishing the bucket into `FUTEX_TABLE`, then drops
/// the permit immediately (without spinning in `get_live_bucket_with` while
/// holding the permit). Any post-publish tombstone is handled by
/// `publish_plain_waiter_with`'s killable `PlainPublish::Retry` loop.
fn get_or_create_plain_waiter_bucket_after_miss(
    key: FutexKey,
    space_pin: Option<&FutexSpacePin>,
) -> Result<FutexBucketRef, FutexError> {
    match FutexPreparePermit::acquire_unless(key.0, false, || lookup_live_bucket(key))? {
        PermitOrExisting::Existing(bucket) => Ok(bucket),
        PermitOrExisting::Permit(permit) => {
            get_or_create_bucket_with_permit_inner(key, &permit, space_pin, true)
        }
    }
}

/// Killable counterpart of [`get_or_create_live_bucket_fast`] for PI locks.
fn get_or_create_live_bucket_fast_killable(
    key: FutexKey,
    space_pin: Option<&FutexSpacePin>,
    pid: ProcessId,
    deadline: Option<u64>,
) -> Result<FutexBucketRef, FutexError> {
    match FutexPreparePermit::acquire_killable_unless(key.0, pid, deadline, || {
        lookup_live_bucket(key)
    })? {
        PermitOrExisting::Existing(bucket) => Ok(bucket),
        PermitOrExisting::Permit(permit) => get_or_create_live_bucket(key, &permit, space_pin),
    }
}

fn prepare_futex_map_growth<K: Ord, V>(
    len: usize,
    capacity: usize,
) -> Result<Option<PreparedAdmittedMapCapacity<K, V>>, FutexError> {
    let required = len.checked_add(1).ok_or(FutexError::TooManyBuckets)?;
    if required <= capacity {
        return Ok(None);
    }
    let preferred = capacity
        .max(4)
        .checked_mul(2)
        .map(|doubled| doubled.max(required))
        .ok_or(FutexError::TooManyBuckets)?;
    match PreparedAdmittedMapCapacity::try_new(HeapClass::Futex, preferred) {
        Ok(prepared) => Ok(Some(prepared)),
        Err(_) if preferred != required => {
            PreparedAdmittedMapCapacity::try_new(HeapClass::Futex, required)
                .map(Some)
                .map_err(|_| FutexError::TooManyBuckets)
        }
        Err(_) => Err(FutexError::TooManyBuckets),
    }
}

fn reserve_bucket_waiter(bucket: &mut FutexBucket) -> Result<(), FutexError> {
    if bucket.waiter_count >= MAX_FUTEX_WAITERS_PER_BUCKET {
        return Err(FutexError::TooManyBuckets);
    }
    bucket.waiter_count = bucket
        .waiter_count
        .checked_add(1)
        .ok_or(FutexError::TooManyBuckets)?;
    Ok(())
}

type PreparedPiWaiterCapacity = PreparedAdmittedMapCapacity<ProcessId, PiWaiter>;
type RetiredPiWaiterCapacity = RetiredAdmittedMapCapacity<ProcessId, PiWaiter>;

fn remove_pi_waiter_locked(
    bucket: &mut FutexBucket,
    pid: ProcessId,
) -> (Option<PiWaiter>, Option<RetiredPiWaiterCapacity>) {
    let removed = bucket.pi_waiters.remove_retaining_capacity(&pid);
    let retired = bucket.pi_waiters.take_empty_capacity();
    (removed, retired)
}

/// Prepare PI-waiter map backing for `additional` more entries outside every
/// lock (RF180-42 pattern); `None` when the current backing suffices.
fn prepare_pi_waiter_growth(
    len: usize,
    capacity: usize,
    additional: usize,
) -> Result<Option<PreparedPiWaiterCapacity>, FutexError> {
    let required = len
        .checked_add(additional)
        .ok_or(FutexError::TooManyBuckets)?;
    if required <= capacity {
        return Ok(None);
    }
    let preferred = capacity
        .max(2)
        .checked_mul(2)
        .ok_or(FutexError::TooManyBuckets)?
        .min(MAX_FUTEX_WAITERS_PER_BUCKET)
        .max(required);
    match PreparedPiWaiterCapacity::try_new(HeapClass::Futex, preferred) {
        Ok(prepared) => Ok(Some(prepared)),
        Err(_) if preferred != required => {
            PreparedPiWaiterCapacity::try_new(HeapClass::Futex, required)
                .map(Some)
                .map_err(|_| FutexError::TooManyBuckets)
        }
        Err(_) => Err(FutexError::TooManyBuckets),
    }
}

/// Under the bucket lock: make room for `additional` PI waiters without
/// allocating, installing `prepared` when it is larger than the current
/// backing. The replaced backing goes to `retired`, to be dropped after the
/// lock. False: the snapshot raced, prepare again.
fn ensure_pi_waiter_capacity(
    map: &mut AdmittedMap<ProcessId, PiWaiter>,
    additional: usize,
    prepared: &mut Option<PreparedPiWaiterCapacity>,
    retired: &mut Option<RetiredPiWaiterCapacity>,
) -> bool {
    let Some(required) = map.len().checked_add(additional) else {
        return false;
    };
    if required <= map.capacity() {
        return true;
    }
    let Some(backing) = prepared.take() else {
        return false;
    };
    if retired.is_some()
        || backing.class() != map.class()
        || backing.capacity() <= map.capacity()
        || backing.capacity() < map.len()
    {
        *prepared = Some(backing);
        return false;
    }
    *retired = Some(
        map.install_prepared_deferred(backing)
            .expect("GAP-5 PI waiter prepared-capacity invariant"),
    );
    required <= map.capacity()
}

/// Under the bucket lock: add or refresh `pid` in the PI waiter map. The
/// caller made room with [`ensure_pi_waiter_capacity`].
fn insert_pi_waiter_locked(
    map: &mut AdmittedMap<ProcessId, PiWaiter>,
    pid: ProcessId,
    waiter: PiWaiter,
) -> bool {
    if let Some(existing) = map.get_mut(&pid) {
        *existing = waiter;
        return true;
    }
    map.insert_unique_reserved(pid, waiter).is_ok()
}

/// 从用户空间读取 u32 值
///
/// 验证跨页、使用 SMAP 保护和容错 usercopy. GAP-5 PI review D2-1:
/// this access resolves a fault (it may run the copy-on-write or demand-fault
/// paths), so it is made only with no futex lock held; under a futex lock use
/// [`LockedUserWord`].
fn read_user_u32(uaddr: usize) -> Result<u32, FutexError> {
    use kernel_core::usercopy::{read_user_u32_atomic, UserAddr};
    read_user_u32_atomic(UserAddr::new(uaddr)).map_err(|_| FutexError::Fault)
}

/// PI review D2-1: a futex word as a step made under a futex lock
/// (bucket, `FUTEX_TABLE` or wait queue) reads and CASes it. The kernel's
/// [`LockedUserWord`] never resolves a fault, as Linux disables page faults
/// around `get_futex_value_locked` and `cmpxchg_futex_value_locked`: a
/// copy-on-write or not-present word reports [`FutexError::WordFault`]
/// instead of running PT_LOCK, frame allocation and TLB-shootdown waits under
/// the lock. Hosted tests substitute an in-memory word.
trait LockedWord {
    fn read(&self) -> Result<u32, FutexError>;
    /// Ok(true) when the word held `expected` and now holds `new`.
    fn cas(&self, expected: u32, new: u32) -> Result<bool, FutexError>;
}

/// The user word at this address, accessed without resolving faults.
struct LockedUserWord(usize);

impl LockedWord for LockedUserWord {
    fn read(&self) -> Result<u32, FutexError> {
        use kernel_core::usercopy::{read_user_u32_atomic_nofault, UserAddr};
        read_user_u32_atomic_nofault(UserAddr::new(self.0)).map_err(|()| FutexError::WordFault)
    }

    fn cas(&self, expected: u32, new: u32) -> Result<bool, FutexError> {
        use kernel_core::usercopy::{compare_exchange_user_u32_nofault, UserAddr};
        compare_exchange_user_u32_nofault(UserAddr::new(self.0), expected, new)
            .map_err(|()| FutexError::WordFault)
    }
}

/// PI review D2-1 (Linux `fault_in_user_writeable`): with no futex lock
/// held, make the word at `uaddr` present and, for `write`, writable, so the
/// caller's locked step can be retried. The write is a `lock cmpxchg`, which
/// always performs a write cycle: one that does not match (or stores the
/// value it found) breaks copy-on-write without changing the word. A word
/// that still faults is not mapped (EFAULT). A racing fork can make the page
/// copy-on-write again; the caller then faults it in again.
fn fault_in_word(uaddr: usize, write: bool) -> Result<(), FutexError> {
    use kernel_core::usercopy::{compare_exchange_user_u32, read_user_u32_atomic, UserAddr};
    let addr = UserAddr::new(uaddr);
    let faulted_in = if write {
        compare_exchange_user_u32(addr, 0, 0).map(|_| ())
    } else {
        read_user_u32_atomic(addr).map(|_| ())
    };
    faulted_in.map_err(|()| FutexError::Fault)
}

/// Return whether an address/range satisfies the architectural user-space
/// contract used by robust-list accesses.  The no-fault usercopy helpers perform
/// the final page-table access; this predicate rejects null/near-null,
/// non-canonical, overflowing, and misaligned ranges before reaching assembly.
#[inline]
fn robust_user_range(addr: usize, len: usize, alignment: usize) -> bool {
    alignment != 0
        && addr & (alignment - 1) == 0
        && addr >= kernel_core::usercopy::MMAP_MIN_ADDR
        && addr
            .checked_add(len)
            .is_some_and(|end| end < kernel_core::usercopy::USER_SPACE_TOP)
}

/// Compute the futex word for one robust-list node using the Linux ABI's signed
/// `futex_offset`: `futex = entry + futex_offset`.  (glibc normally publishes a
/// negative offset because the lock word precedes the embedded list node.)  All
/// arithmetic is checked; malformed offsets fail closed instead of wrapping
/// into kernel/low memory.
#[inline]
fn robust_futex_address(entry: usize, futex_offset: i64) -> Option<usize> {
    if futex_offset >= 0 {
        entry.checked_add(futex_offset as usize)
    } else {
        let magnitude = futex_offset.checked_neg()? as usize;
        entry.checked_sub(magnitude)
    }
}

/// Pure robust-futex word transition.  A transition is produced only when the
/// low 30 bits identify the exiting thread; all non-owner bits (including the
/// FUTEX_WAITERS bit) are preserved, the owner TID is cleared, and
/// FUTEX_OWNER_DIED is set according to the Linux ABI.
#[inline]
fn robust_owner_transition(word: u32, owner_tids: [u32; 2]) -> Option<u32> {
    let tid = word & FUTEX_TID_MASK;
    // An already-dead word has been published by an earlier exit.  Do not
    // rewrite or wake it again: a recycled TID must never make a stale
    // OWNER_DIED word look like ownership by the new task.
    if tid == 0 || (tid != owner_tids[0] && tid != owner_tids[1]) || (word & FUTEX_OWNER_DIED) != 0
    {
        return None;
    }
    Some((word & !FUTEX_TID_MASK) | FUTEX_OWNER_DIED)
}

/// Atomically mark one robust futex as owner-dead.  A concurrent userspace
/// owner update is retried a small, fixed number of times; a user-memory fault
/// is returned to the caller so the complete robust walk can stop fail-closed.
fn mark_robust_futex(uaddr: usize, owner_tids: [u32; 2]) -> Result<bool, ()> {
    use kernel_core::usercopy::{compare_exchange_user_u32, read_user_u32_atomic, UserAddr};

    if !robust_user_range(uaddr, size_of::<u32>(), align_of::<u32>()) {
        return Err(());
    }

    for _ in 0..MAX_ROBUST_CAS_RETRIES {
        let current = read_user_u32_atomic(UserAddr::new(uaddr))?;
        let Some(updated) = robust_owner_transition(current, owner_tids) else {
            return Ok(false);
        };
        match compare_exchange_user_u32(UserAddr::new(uaddr), current, updated)? {
            true => return Ok(true),
            false => continue,
        }
    }

    // A continuously racing word is not a fault and must not make teardown
    // spin forever.  The owner can only be released if one bounded CAS wins.
    Ok(false)
}

/// Wake one waiter of a robust futex whose word the walk just marked
/// OWNER_DIED, as Linux's `handle_futex_death` does for a non-PI futex.
///
/// PI parity: the walk never queues a PI futex (the list entry's low
/// bit) here, and a word with a kernel PI state is left alone too: the PI
/// exit pass that follows the walk ([`release_pi_states_of`]) hands such a
/// lock to its top waiter, and Linux's `futex_wake` refuses a PI word
/// (EINVAL). Requeue-PI records have an empty bitset, so the wake below
/// skips them. Runs after the walk, with the caller's address space restored
/// and interrupts enabled (see [`exit_robust_futexes_with_tid`]); it reads
/// no user memory.
#[inline(never)]
fn release_robust_futex(space: usize, uaddr: usize) -> usize {
    let key = (space, uaddr);
    let Some(bucket) = lookup_bucket(key) else {
        // It is valid for a robust mutex to have no kernel bucket until a
        // waiter executes FUTEX_WAIT.  The OWNER_DIED bit in user memory is the
        // durable state for that case.
        return 0;
    };

    let mut deferred = FutexDeferredWakes::<4>::new_bounded();
    let (woken, retired) = {
        let mut b = bucket.lock();
        if b.pi_owner.is_some() {
            return 0;
        }
        // A non-PI robust mutex: wake its oldest FUTEX_WAIT waiter.
        let woken = take_waiters_locked(&mut b, key, 1, FUTEX_BITSET_MATCH_ANY, &mut deferred);
        (woken, b.waiters.take_empty_capacity())
    };
    drop(retired);
    deferred.run();
    cleanup_empty_bucket(key, &bucket);
    woken
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RobustWalkOutcome {
    Complete,
    Limit,
    Fault,
}

/// Hybrid inline + pre-allocated open-addressed set used for `visited` cycle
/// detection in the exit-time robust futex walk (`O(1)` lookup under `IF=0`).
///
/// For walks up to [`ROBUST_INLINE_CAP`] (64), uses the stack array only.
/// For larger walks up to `MAX_ROBUST_LIST_ENTRIES` (2048), pre-allocates a
/// power-of-2 open-addressed hash table (`0` = empty, since robust-list user
/// pointers are always non-zero) BEFORE disabling interrupts. If pre-allocation
/// hits OOM during exit, gracefully degrades to the 64 inline slots.
struct RobustVisitedSet {
    inline: [usize; ROBUST_INLINE_CAP],
    table: Vec<usize>,
    len: usize,
    cap: usize,
}

impl RobustVisitedSet {
    fn with_preallocated_capacity(total_cap: usize) -> Self {
        let mut table = Vec::new();
        let mut cap = ROBUST_INLINE_CAP;
        if total_cap > ROBUST_INLINE_CAP {
            // Load factor <= 0.5 guarantees short linear-probe chains.
            let slots = (total_cap.saturating_mul(2)).next_power_of_two();
            if table.try_reserve_exact(slots).is_ok() {
                table.resize(slots, 0);
                cap = total_cap;
            }
        }
        Self {
            inline: [0; ROBUST_INLINE_CAP],
            table,
            len: 0,
            cap,
        }
    }

    #[inline]
    fn hash_slot(addr: usize, mask: usize) -> usize {
        // SplitMix64-style avalanche for page/word-aligned user pointers.
        let x = (addr as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        ((x ^ (x >> 30)) as usize) & mask
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
        if !self.table.is_empty() {
            self.table.fill(0);
        }
    }

    #[inline]
    fn contains(&self, addr: usize) -> bool {
        debug_assert!(addr != 0);
        if self.table.is_empty() {
            return self.inline[..self.len].contains(&addr);
        }
        let mask = self.table.len() - 1;
        let mut idx = Self::hash_slot(addr, mask);
        loop {
            let slot = self.table[idx];
            if slot == 0 {
                return false;
            }
            if slot == addr {
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Insert a non-zero address without ever allocating. Returns `false` if
    /// capacity is exhausted.
    #[inline]
    fn insert_no_alloc(&mut self, addr: usize) -> bool {
        debug_assert!(addr != 0);
        if self.table.is_empty() {
            if self.inline[..self.len].contains(&addr) {
                return true;
            }
            if self.len >= self.cap {
                return false;
            }
            self.inline[self.len] = addr;
            self.len += 1;
            return true;
        }
        let mask = self.table.len() - 1;
        let mut idx = Self::hash_slot(addr, mask);
        loop {
            let slot = self.table[idx];
            if slot == 0 {
                if self.len >= self.cap {
                    return false;
                }
                self.table[idx] = addr;
                self.len += 1;
                return true;
            }
            if slot == addr {
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }
    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        let inline_slice: &[usize] = if self.table.is_empty() {
            &self.inline[..self.len]
        } else {
            &[]
        };
        inline_slice
            .iter()
            .copied()
            .chain(self.table.iter().copied().filter(|&addr| addr != 0))
    }
}

/// The non-PI robust futexes whose OWNER_DIED transition a walk published.
/// Their waiters are woken after the walk ([`release_robust_futex`]), so the
/// walk itself, which runs with interrupts disabled and possibly under the
/// dying task's page tables, takes no futex table or bucket lock, never
/// allocates, and deduplicates in `O(1)` via [`RobustVisitedSet`].
struct RobustReleases {
    addrs: RobustVisitedSet,
}

impl RobustReleases {
    fn with_preallocated_capacity(cap: usize) -> Self {
        Self {
            addrs: RobustVisitedSet::with_preallocated_capacity(cap),
        }
    }

    #[cfg(test)]
    fn new() -> Self {
        Self::with_preallocated_capacity(MAX_ROBUST_LIST_ENTRIES)
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.addrs.capacity()
    }

    /// Record `uaddr` unless it is a PI futex or already recorded (`O(1)`).
    fn push(&mut self, uaddr: usize, pi: bool) {
        if pi || uaddr == 0 {
            return;
        }
        let _ = self.addrs.insert_no_alloc(uaddr);
    }

    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.addrs.iter()
    }
}

/// Split a robust-list pointer into the node address and its PI flag. As on
/// Linux (`fetch_robust_entry`), bit 0 of every list pointer (the head's
/// `list`, each node's `next` and `list_op_pending`) marks a PI futex; glibc
/// sets it for PTHREAD_PRIO_INHERIT robust mutexes.
#[inline]
fn robust_entry(raw: usize) -> (usize, bool) {
    (raw & !1, raw & 1 != 0)
}

/// Walk one registered robust-list head.  This function performs no allocation:
/// `visited` and `releases` are pre-allocated by the caller before disabling
/// interrupts.  A malformed pointer, usercopy fault, or arithmetic overflow
/// aborts the walk; entries already transitioned remain safely marked
/// OWNER_DIED, matching Linux's fail-closed stop-on-fault behavior.
#[cfg(test)]
fn walk_robust_list(
    head_addr: usize,
    owner_tids: [u32; 2],
    releases: &mut RobustReleases,
) -> (RobustWalkOutcome, usize) {
    let mut visited = RobustVisitedSet::with_preallocated_capacity(MAX_ROBUST_LIST_ENTRIES);
    let (outcome, processed, _) =
        walk_robust_list_with_fault(head_addr, owner_tids, releases, &mut visited);
    (outcome, processed)
}

fn walk_robust_list_with_fault(
    head_addr: usize,
    owner_tids: [u32; 2],
    releases: &mut RobustReleases,
    visited: &mut RobustVisitedSet,
) -> (RobustWalkOutcome, usize, Option<(usize, usize, bool)>) {
    use kernel_core::usercopy::{read_user_u64_atomic, UserAddr};

    visited.clear();

    if !robust_user_range(head_addr, ROBUST_LIST_HEAD_SIZE, align_of::<usize>()) {
        return (RobustWalkOutcome::Fault, 0, None);
    }

    let Some(offset_addr) = head_addr.checked_add(size_of::<usize>()) else {
        return (RobustWalkOutcome::Fault, 0, None);
    };
    let Some(pending_addr) = offset_addr.checked_add(size_of::<usize>()) else {
        return (RobustWalkOutcome::Fault, 0, None);
    };

    let (list, list_pi) = match read_user_u64_atomic(UserAddr::new(head_addr)) {
        Ok(value) => robust_entry(value as usize),
        Err(_) => {
            return (
                RobustWalkOutcome::Fault,
                0,
                Some((head_addr, size_of::<u64>(), false)),
            )
        }
    };
    let futex_offset = match read_user_u64_atomic(UserAddr::new(offset_addr)) {
        Ok(value) => value as i64,
        Err(_) => {
            return (
                RobustWalkOutcome::Fault,
                0,
                Some((offset_addr, size_of::<u64>(), false)),
            )
        }
    };
    let (list_op_pending, pending_pi) = match read_user_u64_atomic(UserAddr::new(pending_addr)) {
        Ok(value) => robust_entry(value as usize),
        Err(_) => {
            return (
                RobustWalkOutcome::Fault,
                0,
                Some((pending_addr, size_of::<u64>(), false)),
            )
        }
    };

    // The per-space metadata budget and BOTH pre-allocated capacities (`visited`
    // and `releases`) are hard upper bounds so the IF=0 walk never allocates
    // and never marks a non-PI futex OWNER_DIED without recording its wakeup.
    let budget = MAX_ROBUST_LIST_ENTRIES
        .min(runtime_max_futex_buckets_per_space())
        .min(visited.capacity())
        .min(releases.capacity());
    // Reserve one bounded work slot for `list_op_pending`.  Otherwise a
    // malicious list containing exactly `budget` linked entries could consume
    // the entire quota and silently skip the in-flight acquisition node that
    // Linux requires us to process separately.
    let pending_slot = if list_op_pending != 0 { 1 } else { 0 };
    let limit = budget.saturating_sub(pending_slot);
    let mut processed = 0usize;
    let mut entry = list;
    let mut entry_pi = list_pi;
    let mut hit_limit = false;

    while entry != 0 && entry != head_addr {
        // This walk runs with IF=0. A sibling may hold PT_LOCK while waiting
        // for this CPU's ACK; keep shootdowns progressing between nodes.
        mm::tlb_shootdown::handle_shootdown_ipi();
        if visited.len() >= limit {
            hit_limit = true;
            break;
        }
        if !robust_user_range(entry, size_of::<usize>(), align_of::<usize>()) {
            return (RobustWalkOutcome::Fault, processed, None);
        }
        if visited.contains(entry) {
            // A cyclic list is bounded and already fully visited up to the
            // cycle; stop without repeatedly waking the same futex.
            break;
        }
        let _ = visited.insert_no_alloc(entry);

        let Some(futex_addr) = robust_futex_address(entry, futex_offset) else {
            return (RobustWalkOutcome::Fault, processed, None);
        };
        if !robust_user_range(futex_addr, size_of::<u32>(), align_of::<u32>()) {
            return (RobustWalkOutcome::Fault, processed, None);
        }
        match mark_robust_futex(futex_addr, owner_tids) {
            Ok(true) => {
                releases.push(futex_addr, entry_pi);
                processed += 1;
            }
            Ok(false) => {}
            Err(_) => {
                return (
                    RobustWalkOutcome::Fault,
                    processed,
                    Some((futex_addr, size_of::<u32>(), true)),
                )
            }
        }

        // Read the link only after processing this node.  A fault here stops
        // the entire walk, but does not undo already-published OWNER_DIED bits.
        (entry, entry_pi) = match read_user_u64_atomic(UserAddr::new(entry)) {
            Ok(next) => robust_entry(next as usize),
            Err(_) => {
                return (
                    RobustWalkOutcome::Fault,
                    processed,
                    Some((entry, size_of::<u64>(), false)),
                )
            }
        };
    }

    // Linux separately handles the node involved in an in-flight lock acquire.
    // It may not be linked yet, so process it after the normal list while
    // retaining the same global bound and duplicate suppression.
    let pending_needs_visit =
        list_op_pending != 0 && list_op_pending != head_addr && !visited.contains(list_op_pending);
    if pending_needs_visit && visited.len() >= budget {
        hit_limit = true;
    } else if pending_needs_visit {
        if !robust_user_range(list_op_pending, size_of::<usize>(), align_of::<usize>()) {
            return (RobustWalkOutcome::Fault, processed, None);
        }
        let Some(futex_addr) = robust_futex_address(list_op_pending, futex_offset) else {
            return (RobustWalkOutcome::Fault, processed, None);
        };
        if !robust_user_range(futex_addr, size_of::<u32>(), align_of::<u32>()) {
            return (RobustWalkOutcome::Fault, processed, None);
        }
        match mark_robust_futex(futex_addr, owner_tids) {
            Ok(true) => {
                releases.push(futex_addr, pending_pi);
                processed += 1;
            }
            Ok(false) => {}
            Err(_) => {
                return (
                    RobustWalkOutcome::Fault,
                    processed,
                    Some((futex_addr, size_of::<u32>(), true)),
                )
            }
        }
    }

    let outcome = if hit_limit {
        RobustWalkOutcome::Limit
    } else {
        RobustWalkOutcome::Complete
    };
    (outcome, processed, None)
}

/// Predicate deciding whether exit-time robust-futex cleanup may run for the
/// inspected PCB snapshot (`Zombie`, or `teardown_claimed` for PID 1's
/// pre-Zombie durability flush).
#[inline]
fn exit_robust_futexes_should_run(
    proc_generation: u64,
    proc_tgid: ProcessId,
    proc_state: process::ProcessState,
    proc_teardown_claimed: bool,
    expected_generation: u64,
    expected_tgid: ProcessId,
) -> bool {
    proc_generation == expected_generation
        && proc_tgid == expected_tgid
        && (proc_state == process::ProcessState::Zombie || proc_teardown_claimed)
}

/// Exit-time robust-futex cleanup entry point with an explicit owner TID. The
/// process subsystem captures the namespace-local TID before detaching the
/// PCB's PID-namespace chain. Normally this runs immediately after publishing
/// `Zombie` (with process accounting enqueued asynchronously to `kacctd`);
/// `terminate_process()` invokes it earlier—strictly after `claim_exit_locked()`
/// publishes `teardown_claimed` (which already classifies the task as `Exiting`
/// in [`pi_owner_liveness`] so no new PI waiters can attach)—on PID 1's
/// pre-Zombie durability flush (before dirty `MAP_SHARED` harvest and
/// `invoke_vfs_shutdown_sync()`, so PID 1 never holds a robust/PI futex across
/// blocking shutdown-sync I/O).
///
/// PI parity: after the robust walk (which publishes OWNER_DIED in the
/// words of the robust mutexes the task held), every PI futex the dying task
/// owns in the kernel's view is handed to its top waiter, as Linux's
/// `futex_cleanup` runs `exit_robust_list` and then `exit_pi_state_list`.
/// This runs whether or not the task registered a robust list, and completes
/// before `futex_cleanup_done` (and `teardown_done`), allowing a
/// `FUTEX_LOCK_PI` caller waiting in [`wait_for_pi_owner_exit`] to proceed as
/// soon as futex ownership has been released.
///
/// PI review D2-1: the release passes spin on `FUTEX_TABLE`, bucket,
/// wait-queue and PCB locks. They run with interrupts enabled on every exit
/// path: `terminate_self_and_halt` enables them before the teardown (an
/// exception exit arrives with IF=0) and the deferred-kill drain runs in
/// process context. With IF=0 this CPU could not acknowledge a TLB shootdown
/// that the holder of one of those locks, directly or through another lock,
/// waits for. No futex lock is held across a resolving page fault.
pub(crate) fn exit_robust_futexes_with_tid(
    pid: ProcessId,
    tgid: ProcessId,
    generation: u64,
    owner_tid: ProcessId,
) {
    let process = match process::get_process(pid) {
        Some(process) => process,
        None => return,
    };
    let (memory_space, space, mm_arc, head_addr, head_len) = {
        let proc = process.lock();
        if !exit_robust_futexes_should_run(
            proc.generation,
            proc.tgid,
            proc.state,
            proc.teardown_claimed.load(Ordering::Acquire),
            generation,
            tgid,
        ) {
            return;
        }
        (
            proc.memory_space,
            // futex parity: the futex key space of the dying task.
            FutexSpace::id_of_mm(&proc.mm),
            Arc::clone(&proc.mm),
            proc.robust_list_head as usize,
            proc.robust_list_len,
        )
    };
    drop(process);

    // A CR3 root must be page aligned.  Reject malformed PCB state rather
    // than rounding it into a potentially unrelated address space.
    let walkable = memory_space != 0
        && memory_space & 0xfff == 0
        && head_addr != 0
        && head_len == ROBUST_LIST_HEAD_SIZE;
    if walkable {
        walk_dying_robust_list(pid, memory_space, space, &mm_arc, head_addr, owner_tid);
    }

    release_pi_states_of(pid);
}

/// Walk the dying task's robust list in its own address space.
#[inline(never)]
fn walk_dying_robust_list(
    pid: ProcessId,
    memory_space: usize,
    space: usize,
    mm_arc: &Arc<MmLock>,
    head_addr: usize,
    owner_tid: ProcessId,
) {
    // Robust futex words contain the TID as returned by `gettid()` in the
    // owning PID namespace (`task_pid_vnr()` in Linux), not the kernel's
    // global PID.  Matching the global PID as a second candidate would be
    // unsafe in nested PID namespaces: it can collide with a different live
    // thread's namespace-local TID and spuriously mark that mutex dead.
    let owner_tids = [(owner_tid as u64 & FUTEX_TID_MASK as u64) as u32, 0];
    let prealloc_cap = MAX_ROBUST_LIST_ENTRIES.min(runtime_max_futex_buckets_per_space());
    let mut releases = RobustReleases::with_preallocated_capacity(prealloc_cap);
    let mut visited = RobustVisitedSet::with_preallocated_capacity(prealloc_cap);
    let Some(target_phys) = x86_64::PhysAddr::try_new(memory_space as u64).ok() else {
        return;
    };
    let target_frame = x86_64::structures::paging::PhysFrame::containing_address(target_phys);
    // Bounded retry loop: `with_temporary_address_space` runs with IF=0, so any
    // swapped-out (or transiently `PTE_SWAP_WP`) robust-list node or futex word
    // unwinds with `Fault` + its faulting VA. Drop out of the IF=0 CR3 scope,
    // swap the page in from schedulable context (`IF=1`), and re-run the walk
    // (`mark_robust_futex` is idempotent on already-marked `OWNER_DIED` words).
    const MAX_SWAP_IN_RETRIES: usize = MAX_ROBUST_LIST_ENTRIES * 2 + 4;
    let mut outcome = RobustWalkOutcome::Complete;
    let mut processed = 0usize;
    for _ in 0..MAX_SWAP_IN_RETRIES {
        let (step_outcome, step_processed, fault_hint) = unsafe {
            mm::tlb_shootdown::with_temporary_address_space(target_frame, || {
                walk_robust_list_with_fault(head_addr, owner_tids, &mut releases, &mut visited)
            })
        };
        outcome = step_outcome;
        processed = processed.saturating_add(step_processed);
        if outcome == RobustWalkOutcome::Fault {
            if let Some((fault_va, fault_len, is_write)) = fault_hint {
                // Only perform blocking swap-in retry when the executing task
                // is NOT the dying Zombie itself (self-exit already pre-resolved
                // its robust-list pages while `Running` under `swap_out_inhibit`).
                let caller_is_schedulable = process::current_pid() != Some(pid);
                #[cfg(all(target_arch = "x86_64", target_os = "none"))]
                let can_swap_in =
                    caller_is_schedulable && x86_64::instructions::interrupts::are_enabled();
                #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
                let can_swap_in = caller_is_schedulable;
                if can_swap_in
                    && (kernel_core::swap::has_active_swap()
                        || mm::thp::has_thp_collapse_wp_started())
                    && kernel_core::swap::try_swap_in_user_range_for_pid_access(
                        pid, fault_va, fault_len, is_write,
                    ) > 0
                {
                    continue;
                }
            }
        }
        break;
    }

    // Wake the marked non-PI futexes' waiters now that interrupts are on and
    // the caller's address space is back (no futex lock was taken inside).
    // For any robust futex residing in a `MAP_SHARED` VMA, also wake cross-process
    // waiters keyed on the backing object's stable `(space_id, byte_offset)` (N-24).
    for uaddr in releases.iter() {
        enum SharedRobustTarget {
            Anon(usize, usize),
            File((u64, u64), usize),
        }
        let shared_target = {
            let mm = mm_arc.lock();
            let is_shared =
                mm.mmap_regions
                    .range(..=uaddr)
                    .next_back()
                    .is_some_and(|(&base, &entry)| {
                        let len = entry.len();
                        len > 0 && uaddr < base.saturating_add(len) && entry.is_shared()
                    });
            if !is_shared {
                None
            } else if let Some(target) =
                mm.shared_regions
                    .range(..=uaddr)
                    .next_back()
                    .and_then(|(&base, region)| {
                        let len = region.page_count.saturating_mul(0x1000);
                        (len > 0 && uaddr < base.saturating_add(len)).then(|| {
                            let byte_offset = region
                                .page_offset
                                .saturating_mul(0x1000)
                                .saturating_add(uaddr - base);
                            SharedRobustTarget::Anon(region.backing_futex_space_id(), byte_offset)
                        })
                    })
            {
                Some(target)
            } else {
                mm.file_regions
                    .range(..=uaddr)
                    .next_back()
                    .and_then(|(&base, fr)| {
                        (fr.shared && fr.len > 0 && uaddr < base.saturating_add(fr.len)).then(
                            || {
                                let off_u64 = fr.file_offset.saturating_add((uaddr - base) as u64);
                                usize::try_from(off_u64)
                                    .ok()
                                    .map(|off| SharedRobustTarget::File(fr.backing.dev_ino(), off))
                            },
                        )?
                    })
            }
        };
        // Linux `handle_futex_death` issues a single non-private wake of 1
        // waiter. Try the non-private bucket first (shared backing for
        // `MAP_SHARED`, or the MMSHARED-tagged mm key for `MAP_PRIVATE`), and
        // fall back to the private untagged key only if no waiter was taken so
        // one robust owner death never wakes two waiters.
        let woken = match shared_target {
            Some(SharedRobustTarget::Anon(shared_space, byte_offset)) => {
                release_robust_futex(shared_space, byte_offset)
            }
            Some(SharedRobustTarget::File((fs_id, ino), byte_offset)) => {
                if let Some(shared_space) = lookup_shared_file_space(fs_id, ino) {
                    release_robust_futex(shared_space, byte_offset)
                } else {
                    0
                }
            }
            None => release_robust_futex(space, uaddr | FUTEX_KEY_MMSHARED_BIT),
        };
        if woken == 0 {
            let _ = release_robust_futex(space, uaddr);
        }
    }

    #[cfg(debug_assertions)]
    match outcome {
        RobustWalkOutcome::Complete => {}
        RobustWalkOutcome::Limit => kprintln!(
            "[FUTEX] robust-list walk capped for pid {} (processed {})",
            pid,
            processed
        ),
        RobustWalkOutcome::Fault => kprintln!(
            "[FUTEX] robust-list walk stopped on user fault for pid {} (processed {})",
            pid,
            processed
        ),
    }
    #[cfg(not(debug_assertions))]
    let _ = (pid, outcome, processed);
}

/// Public compatibility wrapper for callers that still provide only the
/// generation-bound PID/TGID identity.  Normal exit uses the explicit-TID
/// callback above; this wrapper falls back to the global PID when the namespace
/// chain is unavailable (for example, a diagnostic invocation).
pub fn exit_robust_futexes(pid: ProcessId, tgid: ProcessId, generation: u64) {
    let owner_tid = process::get_process(pid)
        .and_then(|proc| {
            let proc = proc.lock();
            kernel_core::pid_in_owning_namespace(&proc.pid_ns_chain)
        })
        .unwrap_or(pid);
    exit_robust_futexes_with_tid(pid, tgid, generation, owner_tid);
}

/// FUTEX_WAIT / FUTEX_WAIT_BITSET 操作
///
/// 如果 *uaddr == expected，则阻塞当前进程；否则返回 WouldBlock。
///
/// # Arguments
///
/// * `space` - futex key space（调用者的地址空间，见 [`FutexSpace`]）
/// * `uaddr` - 用户空间 futex 地址（已验证）
/// * `expected` - 期望的值
/// * `current_value` - 当前从用户空间读取的值（调用者负责验证和读取）
/// * `timeout_ns` - R39-6 FIX: 可选超时时间（纳秒），None 表示无限等待
/// * `bitset` - 等待者的位掩码（FUTEX_WAIT 为 MATCH_ANY），不能为 0
///
/// # Returns
///
/// 被唤醒后返回 Ok(0)，值不匹配返回 WouldBlock，超时返回 TimedOut。A waiter
/// whose record a waker took reports the wake even when a timeout or signal
/// also ended its sleep, because the waker counted it (Linux does the same).
pub fn futex_wait(
    space: &FutexSpace,
    uaddr: usize,
    expected: u32,
    current_value: u32,
    timeout_ns: Option<u64>,
    bitset: u32,
) -> Result<usize, FutexError> {
    futex_wait_with_key(
        space,
        uaddr,
        uaddr,
        expected,
        current_value,
        timeout_ns,
        bitset,
    )
}

/// [`futex_wait`] with separate bucket key address (`key_addr`, e.g. physical
/// address for `MAP_SHARED` cross-process futexes) and caller user virtual
/// address (`user_uaddr`) used for reading/faulting the futex word.
pub fn futex_wait_with_key(
    space: &FutexSpace,
    key_addr: usize,
    user_uaddr: usize,
    expected: u32,
    current_value: u32,
    timeout_ns: Option<u64>,
    bitset: u32,
) -> Result<usize, FutexError> {
    if bitset == 0 {
        return Err(FutexError::InvalidOperation);
    }
    // 值不匹配，立即返回
    if current_value != expected {
        return Err(FutexError::WouldBlock);
    }
    let pid = process::current_pid().ok_or(FutexError::NoProcess)?;
    if pid > process::PID_MAX {
        return Err(FutexError::NoProcess);
    }
    // futex parity: the key is scoped by `space` (private `MmState` or
    // per-object shared futex space for cross-process `MAP_SHARED` futexes).
    let key = (space.id, key_addr);

    let record = FutexWaiterRecord::plain(key, pid as u32, bitset);

    // A mark left by an earlier wait of this task must not end this one. It
    // is cleared before any waker can see the record published below.
    let _wait_active = FutexWaitActiveGuard::new(pid);
    clear_wake_mark(pid);
    let (bucket, queue) = publish_plain_waiter_with(
        key,
        space.pin.as_ref(),
        record,
        expected,
        &LockedUserWord(user_uaddr),
        || fault_in_word(user_uaddr, false),
    )?;

    // Sleep on the origin queue unless a waker has already taken the record.
    // The mark is read under the queue's `waiters` lock, which a waker's
    // `wake_specific` takes after setting it: either this check sees the
    // mark, or the waker finds the task queued.
    //
    // Zero-allocation fast path: arm without claiming `FutexPreparePermit`
    // whenever the queue (and global `TIMED_WAITERS`, if timed) already has
    // spare capacity. Only if backing growth is needed do we serialize
    // detached allocation per space via `FutexPreparePermit`,
    // short-circuiting if a sibling finishes growing it first.
    let prepared = match queue.try_prepare_noalloc_with_timeout_after(timeout_ns, || {
        if wake_mark_is_set(pid) {
            Err(())
        } else {
            Ok(())
        }
    }) {
        Some(done) => Ok(done),
        None => match FutexPreparePermit::acquire_unless(space.id, false, || {
            if wake_mark_is_set(pid) {
                Some(Err(()))
            } else {
                queue.try_prepare_noalloc_with_timeout_after(timeout_ns, || {
                    if wake_mark_is_set(pid) {
                        Err(())
                    } else {
                        Ok(())
                    }
                })
            }
        }) {
            Ok(PermitOrExisting::Existing(done)) => Ok(done),
            Ok(PermitOrExisting::Permit(_permit)) => {
                queue.try_prepare_with_timeout_after(timeout_ns, || {
                    if wake_mark_is_set(pid) {
                        Err(())
                    } else {
                        Ok(())
                    }
                })
            }
            Err(_) => Ok(Ok(PrepareWait::Immediate(WaitOutcome::ResourceExhausted))),
        },
    };
    let outcome = match prepared {
        Ok(Ok(PrepareWait::Armed(ticket))) => queue.finish_prepared(ticket),
        Ok(Ok(PrepareWait::Immediate(outcome))) => outcome,
        Ok(Err(())) => WaitOutcome::Woken,
        Err(_) => WaitOutcome::ResourceExhausted,
    };

    if finish_plain_wait(key, &bucket, &queue, pid) {
        return Ok(0);
    }

    // 根据等待结果返回. A sleep that ended without a waker (a
    // spurious return) reports 0, which FUTEX_WAIT allows.
    match outcome {
        WaitOutcome::Woken => Ok(0),
        WaitOutcome::TimedOut => Err(FutexError::TimedOut),
        WaitOutcome::Closed | WaitOutcome::NoProcess => Err(FutexError::NoProcess),
        // A pending kill interrupted the futex wait (-> EINTR).
        WaitOutcome::Interrupted => Err(FutexError::Interrupted),
        WaitOutcome::ResourceExhausted => Err(FutexError::TooManyBuckets),
    }
}

/// `futex_waitv(449)` — simultaneously register this task on every
/// requested futex key before sleeping once on `entries[0]`'s queue.
///
/// Any `futex_wake` / `futex_wake_bitset` targeting ANY registered key wakes
/// this task via `record.origin == entries[0].0` (even without changing the
/// futex word), and cleanup identifies the exact woken waiter index while
/// removing all remaining registrations.
pub fn futex_waitv(
    space: &FutexSpace,
    entries: &[(usize, u32)],
    timeout_ns: Option<u64>,
) -> Result<usize, FutexError> {
    let mut resolved: mm::AdmittedVec<(FutexSpace, usize, usize, u32)> =
        mm::AdmittedVec::new(mm::HeapClass::Futex);
    resolved
        .try_reserve(entries.len())
        .map_err(|_| FutexError::TooManyBuckets)?;
    for &(uaddr, expected) in entries {
        resolved
            .try_push((space.clone(), uaddr, uaddr, expected))
            .map_err(|_| FutexError::TooManyBuckets)?;
    }
    futex_waitv_with_keys(resolved.as_slice(), timeout_ns)
}

/// Unwind all published `futex_waitv` waiter records (both still-in-place and
/// requeued across shards/buckets) and return the exact index of the lowest
/// entry genuinely popped by a waker, if any.
fn unwind_waitv_published(
    published: &[(usize, FutexKey, FutexBucketRef)],
    origin: FutexKey,
    record_pid: u32,
    origin_queue: Option<&FutexQueueRef>,
) -> Option<usize> {
    if let Some(q) = origin_queue {
        let _ = q.cancel_wait();
    }
    // Phase 1: remove every still-in-place record matching `(record_pid, idx)`
    // FIRST so Phase 2's cross-bucket search for `origin` can never steal an
    // unmoved sibling entry, and so an entry requeued onto a sibling bucket
    // does not confuse that sibling's own record.
    let mut missing_mask: u128 = 0;
    for &(idx, _key, ref bucket) in published {
        let removed_here = {
            let mut b = bucket.lock();
            b.waiter_count = b.waiter_count.saturating_sub(1);
            if let Some(pos) = b.record_position_waitv(record_pid, idx) {
                b.waiters.remove_retaining_capacity(pos);
                true
            } else {
                false
            }
        };
        if !removed_here && idx < FUTEX_WAITV_MAX_ENTRIES {
            missing_mask |= 1u128 << idx;
        }
    }
    // Phase 2: drain ALL requeued records belonging to this wait (`origin` is
    // `entries[0]`'s key for every entry in `futex_waitv`). Each moved record
    // clears its exact `waitv_idx` bit from `missing_mask`, leaving set ONLY
    // the exact entry index(es) genuinely popped by a waker.
    while missing_mask != 0 {
        // A marked wake accounts for at least one missing record. When
        // exactly one bit remains there is no moved record left to find.
        if missing_mask.is_power_of_two() && wake_mark_is_set(record_pid as ProcessId) {
            break;
        }
        let Some((home_key, home, moved_rec)) =
            take_moved_record_matching(origin.0, record_pid, Some((origin, missing_mask)))
        else {
            break;
        };
        // The predicate requires a distinct outstanding index on every hit.
        missing_mask &= !(1u128 << moved_rec.waitv_idx().expect("matched waitv record"));
        cleanup_empty_bucket(home_key, &home);
    }
    for (_idx, key, bucket) in published {
        cleanup_empty_bucket(*key, bucket);
    }
    if missing_mask != 0 {
        Some(missing_mask.trailing_zeros() as usize)
    } else {
        None
    }
}

/// [`futex_waitv`] with per-entry `(space, key_addr, user_uaddr, expected)`.
pub fn futex_waitv_with_keys(
    entries: &[(FutexSpace, usize, usize, u32)],
    timeout_ns: Option<u64>,
) -> Result<usize, FutexError> {
    if entries.is_empty() || entries.len() > FUTEX_WAITV_MAX_ENTRIES {
        return Err(FutexError::InvalidOperation);
    }
    let pid = process::current_pid().ok_or(FutexError::NoProcess)?;
    if pid > process::PID_MAX {
        return Err(FutexError::NoProcess);
    }
    let record_pid = pid as u32;
    let origin_space = &entries[0].0;
    let origin: FutexKey = (origin_space.id, entries[0].1);

    let mut published: mm::AdmittedVec<(usize, FutexKey, FutexBucketRef)> =
        mm::AdmittedVec::new(mm::HeapClass::Futex);
    published
        .try_reserve(entries.len())
        .map_err(|_| FutexError::TooManyBuckets)?;

    let _wait_active = FutexWaitActiveGuard::new(pid);
    clear_wake_mark(pid);

    let mut origin_queue: Option<FutexQueueRef> = None;
    for (idx, (entry_space, key_addr, user_uaddr, expected)) in entries.iter().enumerate() {
        if wake_mark_is_set(pid) {
            let woken = unwind_waitv_published(
                published.as_slice(),
                origin,
                record_pid,
                origin_queue.as_ref(),
            );
            return Ok(woken.unwrap_or(0));
        }
        let key: FutexKey = (entry_space.id, *key_addr);
        // If duplicate key appears in the waiter array, validate its expected
        // value (faulting in demand-paged/CoW pages) without inserting a second
        // record for the same PID in one bucket.
        if published.as_slice().iter().any(|(_, k, _)| *k == key) {
            match read_user_u32(*user_uaddr) {
                Ok(val) if val == *expected => continue,
                Ok(_) => {
                    let woken = unwind_waitv_published(
                        published.as_slice(),
                        origin,
                        record_pid,
                        origin_queue.as_ref(),
                    );
                    if wake_mark_is_set(pid) {
                        return Ok(woken.unwrap_or(0));
                    }
                    return Err(FutexError::WouldBlock);
                }
                Err(e) => {
                    let _ = unwind_waitv_published(
                        published.as_slice(),
                        origin,
                        record_pid,
                        origin_queue.as_ref(),
                    );
                    return Err(e);
                }
            }
        }
        let record = FutexWaiterRecord::waitv(origin, record_pid, idx as u8);
        match publish_plain_waiter_with(
            key,
            entry_space.pin.as_ref(),
            record,
            *expected,
            &LockedUserWord(*user_uaddr),
            || fault_in_word(*user_uaddr, false),
        ) {
            Ok((bucket, queue)) => {
                if origin_queue.is_none() {
                    origin_queue = Some(queue);
                }
                if published.try_push((idx, key, bucket)).is_err() {
                    let _ = unwind_waitv_published(
                        published.as_slice(),
                        origin,
                        record_pid,
                        origin_queue.as_ref(),
                    );
                    return Err(FutexError::TooManyBuckets);
                }
            }
            Err(err) => {
                let woken = unwind_waitv_published(
                    published.as_slice(),
                    origin,
                    record_pid,
                    origin_queue.as_ref(),
                );
                if wake_mark_is_set(pid) {
                    return Ok(woken.unwrap_or(0));
                }
                return Err(err);
            }
        }
    }

    let queue = match origin_queue.as_ref() {
        Some(q) => q,
        None => return Err(FutexError::InvalidOperation),
    };

    let prepared = match queue.try_prepare_noalloc_with_timeout_after(timeout_ns, || {
        if wake_mark_is_set(pid) {
            Err(())
        } else {
            Ok(())
        }
    }) {
        Some(done) => Ok(done),
        None => match FutexPreparePermit::acquire_unless(origin_space.id, false, || {
            if wake_mark_is_set(pid) {
                Some(Err(()))
            } else {
                queue.try_prepare_noalloc_with_timeout_after(timeout_ns, || {
                    if wake_mark_is_set(pid) {
                        Err(())
                    } else {
                        Ok(())
                    }
                })
            }
        }) {
            Ok(PermitOrExisting::Existing(done)) => Ok(done),
            Ok(PermitOrExisting::Permit(_permit)) => {
                queue.try_prepare_with_timeout_after(timeout_ns, || {
                    if wake_mark_is_set(pid) {
                        Err(())
                    } else {
                        Ok(())
                    }
                })
            }
            Err(_) => Ok(Ok(PrepareWait::Immediate(WaitOutcome::ResourceExhausted))),
        },
    };
    let outcome = match prepared {
        Ok(Ok(PrepareWait::Armed(ticket))) => queue.finish_prepared(ticket),
        Ok(Ok(PrepareWait::Immediate(outcome))) => outcome,
        Ok(Err(())) => WaitOutcome::Woken,
        Err(_) => WaitOutcome::ResourceExhausted,
    };

    let woken_idx = unwind_waitv_published(published.as_slice(), origin, record_pid, Some(queue));
    if let Some(idx) = woken_idx {
        return Ok(idx);
    }
    if wake_mark_is_set(pid) {
        return Ok(0);
    }

    match outcome {
        WaitOutcome::Woken => Ok(0),
        WaitOutcome::TimedOut => Err(FutexError::TimedOut),
        WaitOutcome::Closed | WaitOutcome::NoProcess => Err(FutexError::NoProcess),
        WaitOutcome::Interrupted => Err(FutexError::Interrupted),
        WaitOutcome::ResourceExhausted => Err(FutexError::TooManyBuckets),
    }
}

enum PlainPublish {
    Published(FutexQueueRef),
    /// The waiter list needs larger backing; prepare it outside the bucket lock
    /// and retry on the same bucket.
    NeedGrowth(usize, usize),
    Retry,
    /// PI review D2-1: the word faulted under the bucket lock.
    FaultIn,
    Failed(FutexError),
}

/// Attach the caller to the bucket of `key` and queue its record. The futex
/// word is read again under the bucket lock: every waker and requeue holds
/// that lock while it scans the records, so a waker either finds the record
/// or stored its new value before this read (P2-B / RF178-8 lost-wake rule,
/// the Linux hash-bucket rule). That read does not resolve a fault (review
/// The word is faulted in with the lock dropped and the step retried.
///
/// Fast path: when `key` already has a live bucket with spare waiter-list
/// capacity, this publishes in a single `bucket.lock()` acquisition without
/// acquiring a per-space [`FutexPreparePermit`]. Bucket creation on miss (or
/// after an unlinked tombstone) still takes [`FutexPreparePermit`] so
/// bucket-cap serialization is preserved.
fn publish_plain_waiter(
    key: FutexKey,
    space: &FutexSpace,
    record: FutexWaiterRecord,
    expected: u32,
) -> Result<(FutexBucketRef, FutexQueueRef), FutexError> {
    publish_plain_waiter_with(
        key,
        space.pin.as_ref(),
        record,
        expected,
        &LockedUserWord(key.1),
        || fault_in_word(key.1, false),
    )
}

fn publish_plain_waiter_with(
    key: FutexKey,
    space_pin: Option<&FutexSpacePin>,
    record: FutexWaiterRecord,
    expected: u32,
    word: &dyn LockedWord,
    fault_in: impl FnMut() -> Result<(), FutexError>,
) -> Result<(FutexBucketRef, FutexQueueRef), FutexError> {
    publish_plain_waiter_with_acquire(
        key,
        record,
        expected,
        word,
        fault_in,
        || match lookup_bucket(key) {
            Some(bucket) => Ok(bucket),
            None => get_or_create_plain_waiter_bucket_after_miss(key, space_pin),
        },
    )
}

fn publish_plain_waiter_with_acquire(
    key: FutexKey,
    record: FutexWaiterRecord,
    expected: u32,
    word: &dyn LockedWord,
    mut fault_in: impl FnMut() -> Result<(), FutexError>,
    mut acquire_bucket: impl FnMut() -> Result<FutexBucketRef, FutexError>,
) -> Result<(FutexBucketRef, FutexQueueRef), FutexError> {
    let mut current_bucket: Option<FutexBucketRef> = None;
    let mut prepared: Option<PreparedWaiterList> = None;
    // Detached waiter-list growth is serialized per space by holding
    // `FutexPreparePermit` from `prepare_waiter_list_growth` until the prepared
    // backing is either installed or dropped outside `bucket.lock()`.
    let mut growth_permit: Option<FutexPreparePermit> = None;
    let mut last = None;
    let mut faults = 0usize;
    let mut retries = 0usize;
    // Track whether the current lookup/fault-in attempt already grew the waiter
    // list once without a race. Initial cold-bucket growth (`capacity == 0`) or
    // first growth after a `FaultIn` recreates the bucket does not consume the
    // race-retry budget, matching the pre-lock prepare model on `main`.
    let mut grew_this_attempt = false;
    while retries < FUTEX_REVALIDATE_RETRIES {
        let bucket = match current_bucket.take() {
            Some(bucket) => bucket,
            None => acquire_bucket()?,
        };
        let mut retired = None;
        let outcome = {
            let mut b = bucket.lock();
            if b.unlinked {
                // A reaper unlinked it after the lookup.
                PlainPublish::Retry
            } else if !direct_waiter_fits(&b) {
                PlainPublish::Failed(FutexError::TooManyBuckets)
            } else if !ensure_waiter_list_capacity(&mut b.waiters, 1, &mut prepared, &mut retired) {
                PlainPublish::NeedGrowth(b.waiters.len(), b.waiters.capacity())
            } else {
                match word.read() {
                    Ok(value) if value == expected => match reserve_bucket_waiter(&mut b) {
                        // waiter_count >= 1 now pins the bucket
                        // table-resident until this task's epilogue.
                        Ok(()) => {
                            b.waiters
                                .push_back_reserved(record)
                                .expect("GAP-5 futex waiter-list capacity vanished under lock");
                            PlainPublish::Published(b.queue.clone())
                        }
                        Err(error) => PlainPublish::Failed(error),
                    },
                    Ok(_) => PlainPublish::Failed(FutexError::WouldBlock),
                    Err(FutexError::WordFault) => PlainPublish::FaultIn,
                    Err(error) => PlainPublish::Failed(error),
                }
            }
        };
        // Never free replaced backing under the bucket lock, and always drop
        // any detached `prepared` backing before releasing `growth_permit`.
        drop(retired);
        drop(prepared.take());
        drop(growth_permit.take());
        match outcome {
            PlainPublish::Published(queue) => return Ok((bucket, queue)),
            PlainPublish::NeedGrowth(_, _) => {
                if grew_this_attempt {
                    retries += 1;
                    if retries >= FUTEX_REVALIDATE_RETRIES {
                        last = Some(bucket);
                        break;
                    }
                } else {
                    grew_this_attempt = true;
                }
                match FutexPreparePermit::acquire_unless(key.0, false, || {
                    let b = bucket.lock();
                    (b.unlinked || b.waiters.len().saturating_add(1) <= b.waiters.capacity())
                        .then_some(())
                }) {
                    Ok(PermitOrExisting::Existing(())) => {
                        // A sibling already grew the waiter list or tombstoned
                        // the bucket; retry without allocating.
                        current_bucket = Some(bucket);
                    }
                    Ok(PermitOrExisting::Permit(permit)) => {
                        let snapshot = {
                            let b = bucket.lock();
                            if b.unlinked {
                                None
                            } else {
                                Some((b.waiters.len(), b.waiters.capacity()))
                            }
                        };
                        match snapshot {
                            None => {
                                drop(permit);
                                // Already tombstoned and unlinked from FUTEX_TABLE:
                                // release its Arc/heap charge immediately instead of
                                // pinning it in `last` across the next allocation.
                                drop(bucket);
                                last = None;
                                grew_this_attempt = false;
                                retries += 1;
                            }
                            Some((len, capacity)) => {
                                match prepare_waiter_list_growth(len, capacity, 1) {
                                    Ok(Some(next)) => {
                                        prepared = Some(next);
                                        growth_permit = Some(permit);
                                        current_bucket = Some(bucket);
                                    }
                                    Ok(None) => {
                                        drop(permit);
                                        current_bucket = Some(bucket);
                                    }
                                    Err(error) => {
                                        drop(permit);
                                        cleanup_empty_bucket(key, &bucket);
                                        return Err(error);
                                    }
                                }
                            }
                        }
                    }
                    Err(error) => {
                        cleanup_empty_bucket(key, &bucket);
                        return Err(error);
                    }
                }
            }
            PlainPublish::Retry => {
                // Already tombstoned and unlinked from FUTEX_TABLE: drop the dead
                // bucket immediately so its Arc/backing charge is freed before any
                // fault-in, reschedule, or replacement bucket allocation.
                drop(bucket);
                last = None;
                grew_this_attempt = false;
                retries += 1;
                // Re-check the user word immediately after racing a tombstoned
                // bucket: on a hot mutex whose owner already unlocked, return
                // EAGAIN right away instead of chasing more bucket churn.
                match word.read() {
                    Ok(value) if value != expected => return Err(FutexError::WouldBlock),
                    Ok(_) => {}
                    Err(FutexError::WordFault) if faults < FUTEX_REVALIDATE_RETRIES => {
                        faults += 1;
                        fault_in()?;
                    }
                    Err(FutexError::WordFault) => return Err(FutexError::Fault),
                    Err(error) => return Err(error),
                }
                if process::wait_should_abort(record.pid() as ProcessId) {
                    return Err(FutexError::Interrupted);
                }
                core::hint::spin_loop();
                #[cfg(target_os = "none")]
                if (retries & 3) == 3 {
                    kernel_core::force_reschedule();
                }
            }
            // A word that faults again after each fault-in is being unmapped
            // and remapped under the caller: give up with EFAULT eventually.
            PlainPublish::FaultIn if faults < FUTEX_REVALIDATE_RETRIES => {
                faults += 1;
                grew_this_attempt = false;
                cleanup_empty_bucket(key, &bucket);
                fault_in()?;
            }
            PlainPublish::FaultIn => {
                cleanup_empty_bucket(key, &bucket);
                return Err(FutexError::Fault);
            }
            PlainPublish::Failed(error) => {
                cleanup_empty_bucket(key, &bucket);
                return Err(error);
            }
        }
    }
    drop(prepared);
    drop(growth_permit);
    if let Some(bucket) = current_bucket.or(last) {
        cleanup_empty_bucket(key, &bucket);
    }
    // Every genuine resource failure (bucket cap, waiter limit, gate exhaustion,
    // heap OOM) already returned `FutexError::TooManyBuckets` directly above.
    // Reaching here means only concurrent bucket-unlink/growth races exhausted
    // the bounded retry budget: return `WouldBlock` (`-EAGAIN`) so userspace
    // re-checks the futex word instead of tripping glibc's `futex_fatal_error`
    // with a spurious `ENOMEM`.
    Err(FutexError::WouldBlock)
}

/// Whether a task may attach to `bucket` and queue its own record there
/// (FUTEX_WAIT, FUTEX_WAIT_REQUEUE_PI). Records requeued from other words fill
/// at most [`MAX_FUTEX_WAITERS_PER_BUCKET`] slots and the attached tasks' own
/// records fewer than that, so this fails only at the attachment bound.
fn direct_waiter_fits(bucket: &FutexBucket) -> bool {
    bucket.waiter_count < MAX_FUTEX_WAITERS_PER_BUCKET
        && bucket.waiters.len() < MAX_FUTEX_RECORDS_PER_BUCKET
}

/// Epilogue of a plain wait: leave the origin queue and the origin bucket,
/// then remove the record from whichever bucket holds it now, unless a waker
/// already took it. Returns true when a waker took it.
fn finish_plain_wait(
    key: FutexKey,
    bucket: &FutexBucketRef,
    queue: &FutexQueueRef,
    pid: ProcessId,
) -> bool {
    enum Record {
        TakenByWaker,
        RemovedHere,
        Elsewhere,
    }

    // A sleep that a timeout, a signal or nothing at all ended can leave this
    // task's entry on the origin queue; it must not absorb a later wake.
    let _ = queue.cancel_wait();

    let record_pid = pid as u32;
    let record = {
        let mut b = bucket.lock();
        b.waiter_count = b.waiter_count.saturating_sub(1);
        if wake_mark_is_set(pid) {
            Record::TakenByWaker
        } else if let Some(index) = b.record_position(record_pid) {
            b.waiters.remove_retaining_capacity(index);
            Record::RemovedHere
        } else {
            Record::Elsewhere
        }
    };
    let mut moved_to = None;
    let taken_by_waker = match record {
        Record::TakenByWaker => true,
        Record::RemovedHere => false,
        // A requeue moved the record, and a waker may have taken it there.
        Record::Elsewhere if wake_mark_is_set(pid) => true,
        Record::Elsewhere => {
            moved_to = take_moved_record(key.0, record_pid).map(|(k, b, _)| (k, b));
            // Not in any bucket of the space: a waker removed it before the
            // scan locked its bucket, and set the mark under that lock.
            debug_assert!(moved_to.is_some() || wake_mark_is_set(pid));
            moved_to.is_none()
        }
    };
    cleanup_empty_bucket(key, bucket);
    if let Some((home_key, home)) = moved_to {
        cleanup_empty_bucket(home_key, &home);
    }
    taken_by_waker
}

/// One optimistic scan, then at most one stable scan. Returning a miss
/// solely because the sequence keeps changing would strand a moved waiter.
fn with_stable_requeue_scan<T>(mut scan: impl FnMut() -> Option<T>) -> Option<T> {
    let seq = FUTEX_REQUEUE_SEQ.load(Ordering::Acquire);
    let found = scan();
    if found.is_some() || FUTEX_REQUEUE_SEQ.load(Ordering::Acquire) == seq {
        return found;
    }
    let _stable = FUTEX_REQUEUE_GATE.lock();
    scan()
}

fn take_moved_record_matching(
    space: usize,
    pid: u32,
    waitv: Option<(FutexKey, u128)>,
) -> Option<(FutexKey, FutexBucketRef, FutexWaiterRecord)> {
    let take = |key: FutexKey, bucket: &FutexBucketRef| {
        let mut b = bucket.lock();
        let index = b.waiters.iter().position(|r| {
            r.pid() == pid
                && waitv.is_none_or(|(origin, mask)| {
                    r.sleep_origin(key) == origin
                        && r.waitv_idx().is_some_and(|idx| {
                            idx < FUTEX_WAITV_MAX_ENTRIES && mask & (1u128 << idx) != 0
                        })
                })
        })?;
        let removed = b.waiters.remove_retaining_capacity(index)?;
        Some((key, bucket.clone(), removed))
    };
    with_stable_requeue_scan(|| {
        if FUTEX_TABLE_LEN.load(Ordering::SeqCst) == 0 {
            return None;
        }
        // Prefer the original address space, then include cross-object moves.
        for local in [true, false] {
            for shard in &FUTEX_TABLE {
                if shard.len.load(Ordering::Acquire) == 0 {
                    continue;
                }
                let table = shard.map.lock();
                let hit = if local {
                    table
                        .range((space, 0)..=(space, usize::MAX))
                        .find_map(|(key, bucket)| take(*key, bucket))
                } else {
                    table
                        .iter()
                        .filter(|(key, _)| key.0 != space)
                        .find_map(|(key, bucket)| take(*key, bucket))
                };
                if hit.is_some() {
                    return hit;
                }
            }
        }
        None
    })
}

fn take_moved_record(
    space: usize,
    pid: u32,
) -> Option<(FutexKey, FutexBucketRef, FutexWaiterRecord)> {
    take_moved_record_matching(space, pid, None)
}

/// FUTEX_WAKE 操作
///
/// 唤醒最多 n 个在 uaddr 上等待的进程（任意位掩码）。
///
/// # Arguments
///
/// * `space` - futex key-space id（见 [`FutexSpace`]）
/// * `uaddr` - 用户空间 futex 地址
/// * `n` - 最多唤醒的进程数量
///
/// # Returns
///
/// 实际唤醒的进程数量 (0 when the word is a PI futex or has requeue-PI
/// waiters, which a plain wake refuses).
pub fn futex_wake(space: usize, uaddr: usize, n: usize) -> usize {
    wake_key((space, uaddr), n, FUTEX_BITSET_MATCH_ANY).unwrap_or(0)
}

/// FUTEX_WAKE_BITSET: wake up to `n` waiters of `uaddr` whose bitset
/// intersects `mask`, oldest first.
pub fn futex_wake_bitset(
    space: usize,
    uaddr: usize,
    n: usize,
    mask: u32,
) -> Result<usize, FutexError> {
    if mask == 0 {
        return Err(FutexError::InvalidOperation);
    }
    wake_key((space, uaddr), n, mask)
}

/// PI parity: a plain wake or requeue refuses (EINVAL) a word with PI
/// waiters or FUTEX_WAIT_REQUEUE_PI waiters, as Linux's `futex_wake` and
/// `futex_requeue` do when they meet such a waiter. Unlike Linux, the
/// refusal comes before any waiter of the word is woken or moved.
fn plain_op_refused(bucket: &FutexBucket) -> bool {
    !bucket.pi_waiters.is_empty() || bucket.has_requeue_pi_waiters()
}

fn wake_key(key: FutexKey, n: usize, mask: u32) -> Result<usize, FutexError> {
    if n == 0 {
        return Ok(0);
    }
    let Some(bucket) = lookup_bucket(key) else {
        return Ok(0);
    };
    let mut total_woken = 0usize;
    while total_woken < n {
        let mut deferred = FutexDeferredWakes::new();
        let (batch_res, retired) = {
            let mut b = bucket.lock();
            let res = if plain_op_refused(&b) {
                Err(FutexError::InvalidOperation)
            } else {
                Ok(take_waiters_locked(
                    &mut b,
                    key,
                    n - total_woken,
                    mask,
                    &mut deferred,
                ))
            };
            (res, b.waiters.take_empty_capacity())
        };
        drop(retired);
        deferred.run();
        match batch_res {
            Ok(0) => break,
            Ok(batch) => {
                total_woken += batch;
                if !deferred.is_full() {
                    break;
                }
            }
            Err(err) => {
                cleanup_empty_bucket(key, &bucket);
                return Err(err);
            }
        }
    }
    cleanup_empty_bucket(key, &bucket);
    Ok(total_woken)
}

/// FUTEX_REQUEUE / FUTEX_CMP_REQUEUE: wake up to `nr_wake` waiters of
/// `uaddr1`, then move up to `nr_requeue` more onto `uaddr2`, where they keep
/// sleeping until a wake of `uaddr2`, a timeout or a signal. With `compare`,
/// `*uaddr1` must still equal it when checked under the bucket lock that
/// waiters queue under (else WouldBlock, EAGAIN). Returns woken plus moved.
pub fn futex_requeue(
    space: &FutexSpace,
    uaddr1: usize,
    uaddr2: usize,
    nr_wake: usize,
    nr_requeue: usize,
    compare: Option<u32>,
) -> Result<usize, FutexError> {
    futex_requeue_with_keys(
        space, uaddr1, uaddr1, space, uaddr2, nr_wake, nr_requeue, compare,
    )
}

/// [`futex_requeue`] with separate bucket key addresses (`key_addr1`, `key_addr2`)
/// and caller user virtual address (`user_uaddr1`) for optional compare validation.
#[allow(clippy::too_many_arguments)]
pub fn futex_requeue_with_keys(
    space1: &FutexSpace,
    key_addr1: usize,
    user_uaddr1: usize,
    space2: &FutexSpace,
    key_addr2: usize,
    nr_wake: usize,
    nr_requeue: usize,
    compare: Option<u32>,
) -> Result<usize, FutexError> {
    enum Step {
        Done(Result<(usize, usize, bool), FutexError>),
        NoSource,
        Retry,
    }

    let key1: FutexKey = (space1.id, key_addr1);
    let key2: FutexKey = (space2.id, key_addr2);
    if key1 == key2 {
        return requeue_same_key(key1, user_uaddr1, nr_wake, nr_requeue, compare);
    }

    let mut rem_wake = nr_wake;
    let mut rem_requeue = nr_requeue;
    let mut cur_compare = compare;
    let mut total_handled = 0usize;
    let mut attempt = 0;
    let mut faults = 0;
    loop {
        // Phase 1, no lock held across allocation: when the snapshot says
        // waiters will move, make sure the target bucket and room for them
        // exist. Failure is not an error: unmoved waiters are woken instead.
        let queued = lookup_bucket(key1).map_or(0, |bucket| bucket.lock().waiters.len());
        let wanted = rem_requeue
            .min(queued.saturating_sub(rem_wake))
            .min(MAX_FUTEX_WAITERS_PER_BUCKET);
        let (created, mut prepared) = if wanted > 0 {
            prepare_requeue_target(space2, key2, wanted)
        } else {
            (None, None)
        };

        // Phase 2: lock both shards in ascending shard order across the move
        // and bump `FUTEX_REQUEUE_SEQ` before releasing so `take_moved_record`
        // never misses an in-flight cross-shard move.
        let mut retired = None;
        let mut deferred = FutexDeferredWakes::new();
        let mut source: Option<FutexBucketRef> = None;
        let mut target: Option<FutexBucketRef> = None;
        let step = with_two_futex_shards(key1, key2, rem_requeue > 0, |src_opt, tgt_opt| {
            source = src_opt;
            target = tgt_opt;
            match source.as_ref() {
                None => Step::NoSource,
                // The target created above was reaped before the shard locks
                // were taken: create it again instead of waking the waiters.
                Some(_) if created.is_some() && target.is_none() => Step::Retry,
                Some(source) => {
                    let res = requeue_pass(
                        key1,
                        user_uaddr1,
                        key2,
                        source,
                        target.as_ref(),
                        rem_wake,
                        rem_requeue,
                        wanted,
                        cur_compare,
                        &mut prepared,
                        &mut retired,
                        &mut deferred,
                    );
                    if let Ok(Some((_, requeued, _))) = res {
                        if requeued > 0 {
                            FUTEX_REQUEUE_SEQ.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (futex requeue seqlock)
                        }
                    }
                    match res {
                        Ok(None) => Step::Retry,
                        Ok(Some(counts)) => Step::Done(Ok(counts)),
                        Err(error) => Step::Done(Err(error)),
                    }
                }
            }
        });
        drop(retired);
        drop(prepared);
        drop(created);
        match step {
            Step::Retry if attempt < FUTEX_REVALIDATE_RETRIES => {
                attempt += 1;
                continue;
            }
            Step::Retry => {
                deferred.run();
                if let Some(source) = source.as_ref() {
                    cleanup_empty_bucket(key1, source);
                }
                if let Some(target) = target.as_ref() {
                    cleanup_empty_bucket(key2, target);
                }
                return if total_handled > 0 {
                    Ok(total_handled)
                } else {
                    Err(FutexError::TooManyBuckets)
                };
            }
            Step::NoSource => {
                let res = if total_handled > 0 {
                    Ok(total_handled)
                } else {
                    check_requeue_compare_unlocked(user_uaddr1, cur_compare).map(|()| 0)
                };
                deferred.run();
                if let Some(target) = target.as_ref() {
                    cleanup_empty_bucket(key2, target);
                }
                return res;
            }
            // PI review D2-1: the compare faulted under the locks
            // (nothing moved). Fault the word in and start over.
            Step::Done(Err(FutexError::WordFault)) if faults < FUTEX_REVALIDATE_RETRIES => {
                faults += 1;
                if let Some(source) = source.as_ref() {
                    cleanup_empty_bucket(key1, source);
                }
                if let Some(target) = target.as_ref() {
                    cleanup_empty_bucket(key2, target);
                }
                fault_in_word(user_uaddr1, false)?;
                continue;
            }
            Step::Done(Err(FutexError::WordFault)) => {
                deferred.run();
                if let Some(source) = source.as_ref() {
                    cleanup_empty_bucket(key1, source);
                }
                if let Some(target) = target.as_ref() {
                    cleanup_empty_bucket(key2, target);
                }
                return Err(FutexError::Fault);
            }
            Step::Done(Err(err)) => {
                deferred.run();
                if let Some(source) = source.as_ref() {
                    cleanup_empty_bucket(key1, source);
                }
                if let Some(target) = target.as_ref() {
                    cleanup_empty_bucket(key2, target);
                }
                return Err(err);
            }
            Step::Done(Ok((woken, requeued, deferred_full))) => {
                deferred.run();
                total_handled = total_handled.saturating_add(woken.saturating_add(requeued));
                rem_wake = rem_wake.saturating_sub(woken);
                rem_requeue = rem_requeue.saturating_sub(requeued);
                // When the 64-entry deferred-wake batch filled with remaining
                // work, continue in another locked batch (without re-checking
                // compare) instead of truncating at 64 foreign waiters.
                if deferred_full && (rem_wake > 0 || rem_requeue > 0) {
                    cur_compare = None;
                    attempt = 0;
                    continue;
                }
                if let Some(source) = source.as_ref() {
                    cleanup_empty_bucket(key1, source);
                }
                if let Some(target) = target.as_ref() {
                    cleanup_empty_bucket(key2, target);
                }
                return Ok(total_handled);
            }
        }
    }
}

/// Get (or create) the requeue target and backing for `wanted` more records,
/// as many as a requeue may move there (below [`MAX_FUTEX_WAITERS_PER_BUCKET`]
/// records; the rest are woken).
fn prepare_requeue_target(
    space: &FutexSpace,
    key: FutexKey,
    wanted: usize,
) -> (Option<FutexBucketRef>, Option<PreparedWaiterList>) {
    let Ok(target) = get_or_create_live_bucket_fast(key, space.pin.as_ref()) else {
        return (None, None);
    };
    let (len, capacity) = {
        let b = target.lock();
        (b.waiters.len(), b.waiters.capacity())
    };
    let movable = wanted.min(MAX_FUTEX_WAITERS_PER_BUCKET.saturating_sub(len));
    let prepared = if movable == 0 {
        None
    } else {
        prepare_waiter_list_growth(len, capacity, movable)
            .ok()
            .flatten()
    };
    (Some(target), prepared)
}

/// The locked part of a requeue between two distinct keys. The caller holds
/// `FUTEX_TABLE`; the two bucket locks are taken in ascending key order.
/// `Ok(None)` requests fresh preparation without changing any waiter.
#[allow(clippy::too_many_arguments)]
fn requeue_pass(
    key1: FutexKey,
    user_uaddr1: usize,
    key2: FutexKey,
    source: &FutexBucketRef,
    target: Option<&FutexBucketRef>,
    nr_wake: usize,
    nr_requeue: usize,
    prepared_movers: usize,
    compare: Option<u32>,
    prepared: &mut Option<PreparedWaiterList>,
    retired: &mut Option<RetiredWaiterList>,
    deferred: &mut FutexDeferredWakes,
) -> Result<Option<(usize, usize, bool)>, FutexError> {
    let (mut src, mut tgt) = match target {
        Some(target) if key2 < key1 => {
            let tgt = target.lock();
            (source.lock(), Some(tgt))
        }
        Some(target) => {
            let src = source.lock();
            (src, Some(target.lock()))
        }
        None => (source.lock(), None),
    };
    check_requeue_compare(user_uaddr1, compare)?;
    if plain_op_refused(&src) {
        return Err(FutexError::InvalidOperation);
    }
    // A waiter may publish after phase 1 observed an empty/short source.
    // Retry before waking or moving anyone: lack of preparation for these
    // new arrivals is not allocation pressure and must not spuriously wake
    // a waiter that the caller asked to move to the target.
    let movers = nr_requeue.min(src.waiters.len().saturating_sub(nr_wake));
    if movers > prepared_movers {
        return Ok(None);
    }
    if let Some(tgt) = tgt.as_mut() {
        install_waiter_list_backing(&mut tgt.waiters, prepared, retired);
    }
    let (woken, requeued) = requeue_locked(
        &mut src,
        key1,
        tgt.as_deref_mut(),
        nr_wake,
        nr_requeue,
        deferred,
    );
    Ok(Some((woken, requeued, deferred.is_full())))
}

/// Requeue onto the same futex: Linux counts the waiters it would move, and
/// they stay queued where they are.
fn requeue_same_key(
    key: FutexKey,
    user_uaddr: usize,
    nr_wake: usize,
    nr_requeue: usize,
    compare: Option<u32>,
) -> Result<usize, FutexError> {
    let mut rem_wake = nr_wake;
    let mut cur_compare = compare;
    let mut total_woken = 0usize;
    let mut faults = 0usize;
    loop {
        let Some(bucket) = lookup_bucket(key) else {
            return if total_woken > 0 {
                Ok(total_woken)
            } else {
                check_requeue_compare_unlocked(user_uaddr, cur_compare).map(|()| 0)
            };
        };
        let mut deferred = FutexDeferredWakes::new();
        let result = {
            let mut b = bucket.lock();
            check_requeue_compare(user_uaddr, cur_compare).and_then(|()| {
                if plain_op_refused(&b) {
                    return Err(FutexError::InvalidOperation);
                }
                let woken = take_waiters_locked(
                    &mut b,
                    key,
                    rem_wake,
                    FUTEX_BITSET_MATCH_ANY,
                    &mut deferred,
                );
                let deferred_full = deferred.is_full();
                let remaining_waiters = b.waiters.len();
                Ok((woken, deferred_full, remaining_waiters))
            })
        };
        deferred.run();
        match result {
            Ok((woken, deferred_full, remaining_waiters)) => {
                total_woken = total_woken.saturating_add(woken);
                rem_wake = rem_wake.saturating_sub(woken);
                if deferred_full && rem_wake > 0 && remaining_waiters > 0 {
                    cur_compare = None;
                    continue;
                }
                cleanup_empty_bucket(key, &bucket);
                return Ok(total_woken.saturating_add(nr_requeue.min(remaining_waiters)));
            }
            Err(FutexError::WordFault) if faults < FUTEX_REVALIDATE_RETRIES => {
                faults += 1;
                cleanup_empty_bucket(key, &bucket);
                // PI review D2-1: fault the word in with the lock dropped.
                fault_in_word(user_uaddr, false)?;
            }
            Err(FutexError::WordFault) => {
                cleanup_empty_bucket(key, &bucket);
                return Err(FutexError::Fault);
            }
            Err(err) => {
                cleanup_empty_bucket(key, &bucket);
                return Err(err);
            }
        }
    }
}

/// CMP_REQUEUE: `*uaddr` must still equal the expected value. The caller
/// holds a futex lock: the source bucket lock when there is one, which
/// serializes this read with the value check of a queueing waiter, else
/// `FUTEX_TABLE`. The read therefore does not resolve a fault
/// ([`FutexError::WordFault`], review D2-1).
fn check_requeue_compare(uaddr: usize, compare: Option<u32>) -> Result<(), FutexError> {
    let Some(expected) = compare else {
        return Ok(());
    };
    if LockedUserWord(uaddr).read()? == expected {
        Ok(())
    } else {
        Err(FutexError::WouldBlock)
    }
}

/// [`check_requeue_compare`] with no futex lock held: the read may fault the
/// word in.
fn check_requeue_compare_unlocked(uaddr: usize, compare: Option<u32>) -> Result<(), FutexError> {
    match compare {
        Some(expected) if read_user_u32(uaddr)? != expected => Err(FutexError::WouldBlock),
        _ => Ok(()),
    }
}

/// FUTEX_WAKE_OP: atomically replace `*uaddr2` with `op.apply(old)`, wake up
/// to `nr_wake` waiters of `uaddr1`, and, when `op.compare(old)` holds, up to
/// `nr_wake2` waiters of `uaddr2`. Returns the total woken.
///
/// Serialize validation, the no-fault word update and both FIFO removals
/// with requeue. Otherwise a waiter moving from key2 to key1 between the
/// two wakes can miss both. Fault resolution and wake delivery run unlocked.
pub fn futex_wake_op(
    space: usize,
    uaddr1: usize,
    uaddr2: usize,
    nr_wake: usize,
    nr_wake2: usize,
    op: FutexWakeOp,
) -> Result<usize, FutexError> {
    futex_wake_op_with_keys(
        (space, uaddr1),
        (space, uaddr2),
        uaddr2,
        nr_wake,
        nr_wake2,
        op,
    )
}

/// [`futex_wake_op`] with explicit bucket keys and caller user address for `*uaddr2`.
pub fn futex_wake_op_with_keys(
    key1: FutexKey,
    key2: FutexKey,
    user_uaddr2: usize,
    nr_wake: usize,
    nr_wake2: usize,
    op: FutexWakeOp,
) -> Result<usize, FutexError> {
    wake_op_with_word(
        key1,
        key2,
        &LockedUserWord(user_uaddr2),
        nr_wake,
        nr_wake2,
        op,
        || fault_in_word(user_uaddr2, true),
    )
}

/// Compare-and-swap attempts per round, and rounds (a yield between rounds),
/// before FUTEX_WAKE_OP gives up on a word that other threads keep changing.
/// Linux retries without bound; the bound keeps a hostile writer from pinning
/// the kernel. Giving up leaves the word unchanged and reports EAGAIN.
const WAKE_OP_CAS_ATTEMPTS: usize = 64;
const WAKE_OP_CAS_ROUNDS: usize = 64;

fn wake_op_with_word(
    key1: FutexKey,
    key2: FutexKey,
    word: &dyn LockedWord,
    nr_wake: usize,
    nr_wake2: usize,
    op: FutexWakeOp,
    mut fault_in: impl FnMut() -> Result<(), FutexError>,
) -> Result<usize, FutexError> {
    // A broadcast can exceed the inline batch. Releasing the locks between
    // batches would reopen the requeue race, so prepare any overflow before
    // the CAS, outside the locks, and revalidate both queues on retry.
    let mut deferred = FutexDeferredWakes::new();
    let mut extra = AdmittedVec::new(HeapClass::Futex);
    let mut faults = 0;
    let mut rounds = 0;
    loop {
        let mut buckets = [None, None];
        let mut retired = [None, None];
        // Hold the shard locks even for absent buckets: a concurrent first
        // waiter must not publish into a missing key until the CAS is done.
        let step = with_two_futex_shards(key1, key2, key1 != key2, |first, second| {
            buckets = [first, second];
            let lock = |i: usize| buckets[i].as_ref().map(|bucket| bucket.lock());
            let (mut a, mut b) = if key2 < key1 {
                let b = lock(1);
                (lock(0), b)
            } else {
                (lock(0), lock(1))
            };
            if a.as_deref().is_some_and(plain_op_refused)
                || b.as_deref().is_some_and(plain_op_refused)
            {
                return Err(FutexError::InvalidOperation);
            }

            for _ in 0..WAKE_OP_CAS_ATTEMPTS {
                let old = word.read()?;
                let second = if op.compare(old) { nr_wake2 } else { 0 };
                let first = if key1 == key2 {
                    nr_wake.saturating_add(second)
                } else {
                    nr_wake
                };
                let n1 = a.as_ref().map_or(0, |b| first.min(b.waiters.len()));
                let n2 = b.as_ref().map_or(0, |b| second.min(b.waiters.len()));
                let spill = (n1 + n2).saturating_sub(FUTEX_DEFERRED_WAKES);
                if spill > extra.capacity() {
                    return Ok(Some(spill));
                }
                if !word.cas(old, op.apply(old))? {
                    continue;
                }

                // Every plain record matches MATCH_ANY. Publish all marks
                // before either bucket can be observed by another operation.
                for (i, (guard, count)) in
                    [(a.as_mut(), n1), (b.as_mut(), n2)].into_iter().enumerate()
                {
                    let Some(bucket) = guard else { continue };
                    for _ in 0..count {
                        let record = bucket
                            .waiters
                            .pop_front_retaining_capacity()
                            .expect("WAKE_OP counted a locked FIFO entry");
                        let pid = record.pid();
                        set_wake_mark(pid as ProcessId);
                        if deferred.is_full() {
                            extra
                                .push_reserved((record.origin, pid))
                                .expect("WAKE_OP reserved overflow before CAS");
                        } else {
                            deferred.push(record.origin, pid);
                        }
                    }
                    retired[i] = bucket.waiters.take_empty_capacity();
                }
                return Ok(None);
            }
            Err(FutexError::WouldBlock)
        });
        drop(retired);
        if matches!(step, Ok(None)) {
            deferred.run_with_extra(&extra);
        }
        for (key, bucket) in [key1, key2].into_iter().zip(buckets) {
            if let Some(bucket) = bucket {
                cleanup_empty_bucket(key, &bucket);
            }
        }
        match step {
            Ok(None) => return Ok(deferred.len + extra.len()),
            Ok(Some(spill)) => extra
                .try_reserve(spill)
                .map_err(|_| FutexError::TooManyBuckets)?,
            Err(FutexError::WordFault) if faults < FUTEX_REVALIDATE_RETRIES => {
                faults += 1;
                fault_in()?;
            }
            Err(FutexError::WordFault) => return Err(FutexError::Fault),
            Err(FutexError::WouldBlock) if rounds + 1 < WAKE_OP_CAS_ROUNDS => {
                rounds += 1;
                kernel_core::force_reschedule();
            }
            Err(error) => return Err(error),
        }
    }
}

// ============================================================================
// PI parity: the Linux PI user-word protocol and requeue-PI
// ============================================================================

/// Bound on the retries of the PI operations that may give up: the
/// requeue-PI calls (FUTEX_WAIT_REQUEUE_PI's spurious wakes, FUTEX_CMP_
/// REQUEUE_PI's changed or faulting words), for which Linux documents EAGAIN.
/// FUTEX_LOCK_PI, FUTEX_LOCK_PI2, FUTEX_TRYLOCK_PI and FUTEX_UNLOCK_PI retry
/// without a bound (review D2-2, see [`pi_pause`]).
const FUTEX_PI_ATTEMPTS: usize = 1024;
/// CAS attempts per bucket-lock hold on a PI word that user space keeps
/// changing; a pause, with the lock dropped, separates rounds.
const FUTEX_PI_CAS_ATTEMPTS: usize = 64;
/// PI review D2-2: an unbounded PI retry loop yields between rounds
/// and sleeps about one timer tick every this many rounds, so it does not
/// keep a CPU from the task it waits for.
const FUTEX_PI_YIELDS_PER_SLEEP: usize = 16;
/// One tick of the 1 kHz timer: the sleep of a PI retry round.
const FUTEX_PI_PAUSE_NS: u64 = 1_000_000;

/// PI review D2-2: where a PI retry round sleeps. Nobody wakes it: only
/// the timeout or a kill ends such a sleep (a handler signal ends it early).
static PI_PAUSE_QUEUE: WaitQueue = WaitQueue::new(HeapClass::Futex);

/// PI review D2-2: pause between two rounds of an unbounded PI retry
/// loop: an exiting owner, a word user space keeps changing, a word to fault
/// in, an owner-death fixup, a full waiter set. Linux loops in these cases
/// too (`wait_for_owner_exiting`, `cond_resched`, `fault_in_user_writeable`).
/// FUTEX_LOCK_PI must not give up with EAGAIN or EINTR: glibc takes either
/// for "acquired". Only a kill or an exec handoff ends the loop (EINTR, which
/// never reaches user space: the task exits, or the exec's result replaces it)
/// and so does `deadline` (ETIMEDOUT). A handler
/// signal does not: it is delivered when the call returns. `sleep` asks for
/// a tick's sleep instead of a yield.
fn pi_pause(
    pid: ProcessId,
    deadline: Option<u64>,
    round: &mut usize,
    sleep: bool,
) -> Result<(), FutexError> {
    if process::wait_should_abort(pid) {
        return Err(FutexError::Interrupted);
    }
    if deadline.is_some_and(|deadline| futex_now_ns() >= deadline) {
        return Err(FutexError::TimedOut);
    }
    *round = round.wrapping_add(1);
    if sleep || *round % FUTEX_PI_YIELDS_PER_SLEEP == 0 {
        pi_sleep_tick(deadline);
    } else {
        kernel_core::force_reschedule();
    }
    Ok(())
}

/// Sleep about one tick (less when `deadline` is nearer), killably. A sleep
/// that cannot be armed (waiter metadata exhausted) becomes a yield.
fn pi_sleep_tick(deadline: Option<u64>) {
    let timeout =
        remaining_timeout(deadline).map_or(FUTEX_PI_PAUSE_NS, |left| left.min(FUTEX_PI_PAUSE_NS));
    let prepared = PI_PAUSE_QUEUE.try_prepare_killable_with_timeout_after(Some(timeout), || {
        Ok::<(), core::convert::Infallible>(())
    });
    match prepared {
        Ok(Ok(PrepareWait::Armed(ticket))) => {
            let _ = PI_PAUSE_QUEUE.finish_prepared(ticket);
            // A handler signal ends the sleep with the entry still queued.
            let _ = PI_PAUSE_QUEUE.cancel_wait();
        }
        Ok(Ok(PrepareWait::Immediate(_))) | Err(_) => kernel_core::force_reschedule(),
        Ok(Err(never)) => match never {},
    }
}

/// The task making a PI request.
pub struct PiCaller {
    /// Global PID.
    pub pid: ProcessId,
    /// The TID user space sees (`gettid` in the caller's PID namespace),
    /// which it stores in the word when it takes the lock.
    pub tid: u32,
    /// The caller's PID namespace: a TID read from a word is resolved there,
    /// as Linux's `find_get_task_by_vpid` does.
    pub ns: Option<kernel_core::PidNamespaceArc>,
}

impl PiCaller {
    /// The task a word's TID names, with its PCB generation. Called with no
    /// lock held: the namespace lookup takes locks of its own.
    fn resolve(&self, tid: u32) -> Option<(ProcessId, u64)> {
        let ns = self.ns.as_ref()?;
        let pid = kernel_core::resolve_pid_in_namespace(ns, tid as ProcessId)?;
        let proc = process::get_process(pid)?;
        let generation = proc.lock().generation;
        Some((pid, generation))
    }

    fn is_valid(&self) -> bool {
        self.pid != 0 && self.pid <= process::PID_MAX && self.tid != 0 && self.tid <= FUTEX_TID_MASK
    }
}

/// One step of a PI lock attempt on the word read under the PI bucket's
/// lock (Linux `futex_lock_pi_atomic` and `attach_to_pi_state`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PiLockStep {
    /// The word names the taker already: EDEADLK.
    Deadlock,
    /// The word contradicts the kernel's PI state: EINVAL.
    Invalid,
    /// Wait behind the existing PI state.
    Join,
    /// Nobody owns the lock: store `new` (CAS from the word read) and own it.
    Acquire { new: u32 },
    /// Set FUTEX_WAITERS (CAS to `new`), so the owner's unlock enters the
    /// kernel, before looking the owner up.
    SetWaiters { new: u32 },
    /// The word, WAITERS set, names owner `tid`: attach a PI state to it.
    Attach { tid: u32 },
}

fn pi_lock_step(
    word: u32,
    taker_tid: u32,
    state: Option<PiStateView>,
    set_waiters: bool,
) -> PiLockStep {
    let tid = word & FUTEX_TID_MASK;
    if tid == taker_tid {
        return PiLockStep::Deadlock;
    }
    if let Some(state) = state {
        // The word must agree with the PI state. While a hand-off after the
        // owner's death awaits its fixup, the word still names the dead
        // owner, or carries TID 0 with OWNER_DIED after the robust walk.
        let owner_died_in_transit = word & FUTEX_OWNER_DIED != 0 && tid == 0;
        return if state.fixup || owner_died_in_transit || tid == state.owner_tid {
            PiLockStep::Join
        } else {
            PiLockStep::Invalid
        };
    }
    if tid == 0 {
        // Free (a stale WAITERS bit, or OWNER_DIED from the robust walk):
        // take it over. OWNER_DIED stays, so user space sees EOWNERDEAD.
        let waiters = if set_waiters { FUTEX_WAITERS } else { 0 };
        return PiLockStep::Acquire {
            new: (word & FUTEX_OWNER_DIED) | taker_tid | waiters,
        };
    }
    if word & FUTEX_WAITERS == 0 {
        return PiLockStep::SetWaiters {
            new: word | FUTEX_WAITERS,
        };
    }
    PiLockStep::Attach { tid }
}

/// What FUTEX_UNLOCK_PI does with the word read under the bucket lock
/// (Linux `futex_unlock_pi` and `wake_futex_pi`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PiUnlockStep {
    /// The word does not name the caller: EPERM.
    NotOwner,
    /// The kernel PI state belongs to another task (user space rewrote the
    /// word), or awaits an owner-death fixup: EINVAL.
    Invalid,
    /// No kernel waiter: store 0 (WAITERS and OWNER_DIED go, as on Linux).
    Release,
    /// Store `new` for the top waiter and wake it as the owner. WAITERS
    /// stays set while a PI state could exist, as on Linux, so the new
    /// owner's unlock enters the kernel.
    HandOff { new: u32 },
}

fn pi_unlock_step(
    word: u32,
    caller_pid: ProcessId,
    caller_tid: u32,
    state: Option<PiOwner>,
    top_tid: Option<u32>,
) -> PiUnlockStep {
    if word & FUTEX_TID_MASK != caller_tid {
        return PiUnlockStep::NotOwner;
    }
    if state.is_some_and(|owner| owner.pid != caller_pid || owner.fixup) {
        return PiUnlockStep::Invalid;
    }
    match top_tid {
        Some(tid) => PiUnlockStep::HandOff {
            new: tid | FUTEX_WAITERS,
        },
        None => PiUnlockStep::Release,
    }
}

/// The word a task handed the lock after its owner died stores (Linux
/// `__fixup_pi_state_owner`): its TID and WAITERS, and OWNER_DIED. GAP-5 PI
/// review D5: Linux sets OWNER_DIED whenever `exit_pi_state_list` cleared the
/// owner (`if (!pi_state->owner) newtid |= FUTEX_OWNER_DIED`), so the heir of
/// a non-robust owner sees it too; a fixup is pending only after such a
/// death ([`pi_owner_died_locked`]).
fn pi_fixup_word(tid: u32) -> u32 {
    FUTEX_OWNER_DIED | tid | FUTEX_WAITERS
}

/// Highest scheduling class, best priority within that class, then FIFO.
fn select_top_pi_waiter(
    waiters: &AdmittedMap<ProcessId, PiWaiter>,
) -> Option<(ProcessId, PiWaiter)> {
    waiters
        .iter()
        .min_by_key(|(_, waiter)| (waiter.priority, waiter.seq))
        .map(|(pid, waiter)| (*pid, *waiter))
}

/// Under the PI bucket lock: make `pid` (no longer in `pi_waiters`) the
/// owner, publish its grant and wake marks, and queue its wake. The wake
/// runs after the caller has dropped the lock and given the new owner its
/// donation, so the owner runs boosted.
fn grant_pi_waiter_locked<const N: usize>(
    bucket: &mut FutexBucket,
    pid: ProcessId,
    waiter: PiWaiter,
    fixup: bool,
    deferred: &mut FutexDeferredWakes<N>,
) {
    bucket.set_pi_owner(Some(PiOwner {
        pid,
        tid: waiter.tid,
        fixup,
    }));
    PI_GRANT_MARKS.set(pid);
    set_wake_mark(pid);
    deferred.push(waiter.origin, pid as u32);
}

/// Under the PI bucket lock (Linux `exit_pi_state_list`): if `dead` owns
/// this PI state, hand the lock to the top waiter, which stores its own TID
/// in the word when it runs ([`PiOwner::fixup`]), or drop the state when
/// nobody waits. Returns None when `dead` is not the owner, else the new
/// owner, if any.
fn pi_owner_died_locked<const N: usize>(
    bucket: &mut FutexBucket,
    dead: ProcessId,
    deferred: &mut FutexDeferredWakes<N>,
) -> Option<Option<ProcessId>> {
    if !bucket.pi_owner.is_some_and(|owner| owner.pid == dead) {
        return None;
    }
    let Some((pid, waiter)) = select_top_pi_waiter(&bucket.pi_waiters) else {
        bucket.set_pi_owner(None);
        return Some(None);
    };
    bucket.pi_waiters.remove_retaining_capacity(&pid);
    grant_pi_waiter_locked(bucket, pid, waiter, true, deferred);
    Some(Some(pid))
}

/// Hand every PI futex whose kernel PI state `dead` owns to its top waiter.
/// Called from the exit callback right after the robust walk, and again,
/// normally finding nothing, from the reap-time cleanup.
#[inline(never)]
fn release_pi_states_of(dead: ProcessId) {
    if !pi_owner_pid_has_state(dead) {
        return;
    }
    for shard in &FUTEX_TABLE {
        if !pi_owner_pid_has_state(dead) {
            return;
        }
        if shard.len.load(Ordering::Acquire) == 0 || shard.pi_owners.load(Ordering::SeqCst) == 0 {
            continue;
        }
        let mut after: Option<FutexKey> = None;
        while let Some((key, bucket)) = next_bucket_in_shard(shard, after) {
            after = Some(key);
            let mut deferred = FutexDeferredWakes::<4>::new_bounded();
            let (handled, retired) = {
                let mut b = bucket.lock();
                let handled = if b.pi_owner.is_some_and(|owner| owner.pid == dead) {
                    // Never hand the lock to a task that is already dead.
                    prune_dead_pi_waiters_locked(&mut b);
                    pi_owner_died_locked(&mut b, dead, &mut deferred)
                } else {
                    None
                };
                (handled, b.pi_waiters.take_empty_capacity())
            };
            drop(retired);
            if handled.is_some() {
                // The dead owner's own boosts go with its PCB.
                refresh_pi_boosts(key, &bucket, None);
                deferred.run();
                cleanup_empty_bucket(key, &bucket);
                if !pi_owner_pid_has_state(dead) {
                    return;
                }
            }
        }
    }
}

/// A CAS on the PI word made with no futex lock held: it may fault the word
/// in.
fn cas_user_u32(uaddr: usize, expected: u32, new: u32) -> Result<bool, FutexError> {
    use kernel_core::usercopy::{compare_exchange_user_u32, UserAddr};
    compare_exchange_user_u32(UserAddr::new(uaddr), expected, new).map_err(|()| FutexError::Fault)
}

/// The kernel's view of the task a PI word names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PiOwnerLiveness {
    Live,
    /// Alive, but it cannot own a PI state of the futex's key space
    /// ([`pi_owner_in_space`]).
    Foreign,
    /// Exiting (`teardown_claimed` before `Zombie`, or `Zombie`/`Terminated`
    /// while both `futex_cleanup_done` and `teardown_done` remain false):
    /// futex exit work (robust walk and PI hand-off) is in progress or not yet
    /// complete.
    Exiting,
    /// Gone, recycled, or its exit work is done.
    Dead,
}

/// Whether a live user task whose page-table root is `memory_space` and whose
/// private key space is `owner_space` may own a private PI state of key space
/// `space`. Shared PI futexes are validated separately by
/// [`owner_mm_maps_shared_futex`] (N-21) so an attacker cannot target arbitrary
/// unrelated tasks across address spaces.
fn pi_owner_in_space(memory_space: usize, owner_space: usize, space: usize) -> bool {
    memory_space != 0 && owner_space == space
}

/// Verify that `owner_mm` actually maps the shared backing object covering
/// `[byte_offset, byte_offset + 4)` with non-`PROT_NONE` access (N-21).
fn owner_mm_maps_shared_futex(
    owner_mm: &Arc<MmLock>,
    backing: SharedFutexBacking,
    byte_offset: usize,
) -> bool {
    let Some(byte_end) = byte_offset.checked_add(core::mem::size_of::<u32>()) else {
        return false;
    };
    let mm = owner_mm.lock();
    match backing {
        SharedFutexBacking::Anon { space_id } => mm.shared_regions.iter().any(|(&base, region)| {
            if region.backing_futex_space_id() != space_id || region.prot() == 0 {
                return false;
            }
            if mm.mmap_regions.get(&base).is_some_and(|e| e.is_prot_none()) {
                return false;
            }
            let start = region.page_offset.saturating_mul(0x1000);
            let end = start.saturating_add(region.page_count.saturating_mul(0x1000));
            byte_offset >= start && byte_end <= end
        }),
        SharedFutexBacking::File { fs_id, ino } => {
            let off_u64 = byte_offset as u64;
            let end_u64 = byte_end as u64;
            mm.file_regions.iter().any(|(&base, fr)| {
                if !fr.shared || fr.backing.dev_ino() != (fs_id, ino) {
                    return false;
                }
                if mm.mmap_regions.get(&base).is_some_and(|e| e.is_prot_none()) {
                    return false;
                }
                let start = fr.file_offset;
                let end = start.saturating_add(fr.len as u64);
                off_u64 >= start && end_u64 <= end
            })
        }
    }
}

/// Called under a bucket lock (bucket -> PROCESS_TABLE -> PCB; and for shared
/// futexes, after dropping PCB, bucket -> MmLock -> drop -> PCB). A task's exit
/// callback (robust walk, then [`release_pi_states_of`]) runs strictly after
/// `claim_exit_locked()` publishes `teardown_claimed` (either pre-Zombie for
/// PID 1's durability flush, or immediately after publishing `Zombie` for
/// ordinary tasks, before asynchronous `kacctd` accounting enqueue) and strictly
/// before `futex_cleanup_done` / `teardown_done`. Classifying any
/// `teardown_claimed` or `Zombie`/`Terminated` task as `Exiting` until
/// `futex_cleanup_done` or `teardown_done` flips it to `Dead` guarantees that a
/// task seen `Live` here has not started its PI hand-off yet (so no new PI
/// waiter can attach behind an exiting owner after [`release_pi_states_of`] has
/// run), while unblocking `wait_for_pi_owner_exit()` as soon as futex cleanup
/// finishes—preventing a userspace daemon servicing PID 1 shutdown sync from
/// deadlocking waiting on `teardown_done`.
fn pi_owner_liveness(
    pid: ProcessId,
    generation: u64,
    key: FutexKey,
    shared_backing: Option<SharedFutexBacking>,
) -> PiOwnerLiveness {
    let Some(proc_arc) = process::get_process(pid) else {
        return PiOwnerLiveness::Dead;
    };
    let owner_mm = {
        let proc = proc_arc.lock();
        if proc.generation != generation {
            return PiOwnerLiveness::Dead;
        }
        if matches!(
            proc.state,
            process::ProcessState::Zombie | process::ProcessState::Terminated
        ) || proc.teardown_claimed.load(Ordering::Acquire)
        {
            return if proc.teardown_done.load(Ordering::Acquire)
                || proc.futex_cleanup_done.load(Ordering::Acquire)
            {
                PiOwnerLiveness::Dead
            } else {
                PiOwnerLiveness::Exiting
            };
        }
        let owner_space = FutexSpace::id_of_mm(&proc.mm);
        match shared_backing {
            None => {
                return if pi_owner_in_space(proc.memory_space, owner_space, key.0) {
                    PiOwnerLiveness::Live
                } else {
                    PiOwnerLiveness::Foreign
                };
            }
            Some(_) => {
                if proc.memory_space == 0 {
                    return PiOwnerLiveness::Foreign;
                }
                Arc::clone(&proc.mm)
            }
        }
    };
    // Shared PI futex (N-21): verify the candidate owner actually maps the
    // exact backing object and byte offset. Lock order: bucket -> MmLock (PCB
    // is NOT held, avoiding any PCB <-> MmLock inversion).
    let Some(backing) = shared_backing else {
        return PiOwnerLiveness::Foreign;
    };
    if !owner_mm_maps_shared_futex(&owner_mm, backing, key.1) {
        return PiOwnerLiveness::Foreign;
    }
    #[cfg(test)]
    if let Some(cb) = TEST_PI_SHARED_REVALIDATE_HOOK.lock().take() {
        cb();
    }
    // Re-verify task liveness and that `exec()` did not swap `proc.mm` while
    // `PCB` was released.
    let proc = proc_arc.lock();
    if proc.generation != generation {
        return PiOwnerLiveness::Dead;
    }
    if matches!(
        proc.state,
        process::ProcessState::Zombie | process::ProcessState::Terminated
    ) || proc.teardown_claimed.load(Ordering::Acquire)
    {
        if proc.teardown_done.load(Ordering::Acquire)
            || proc.futex_cleanup_done.load(Ordering::Acquire)
        {
            PiOwnerLiveness::Dead
        } else {
            PiOwnerLiveness::Exiting
        }
    } else if proc.memory_space == 0 || !Arc::ptr_eq(&proc.mm, &owner_mm) {
        PiOwnerLiveness::Foreign
    } else {
        PiOwnerLiveness::Live
    }
}

/// Linux `wait_for_owner_exiting`: let an exiting owner finish its futex
/// exit work, then retry. GAP-5 PI review D2-2: no bound and no EAGAIN (the
/// exit work always completes); only a kill or an exec handoff (EINTR) or
/// `deadline` (ETIMEDOUT) ends the wait.
fn wait_for_pi_owner_exit(
    owner: ProcessId,
    generation: u64,
    key: FutexKey,
    shared_backing: Option<SharedFutexBacking>,
    waiter: ProcessId,
    deadline: Option<u64>,
) -> Result<(), FutexError> {
    let mut round = 0usize;
    while pi_owner_liveness(owner, generation, key, shared_backing) == PiOwnerLiveness::Exiting {
        pi_pause(waiter, deadline, &mut round, false)?;
    }
    Ok(())
}

/// Result of [`pi_take_or_attach_locked`].
enum PiTake {
    /// The word now names the taker.
    Taken,
    /// A PI state with a live owner exists; the taker may wait on it.
    Attached,
    /// The word changed: start over.
    Retry,
    /// The owner is exiting: wait for its exit work, then start over.
    OwnerExiting(ProcessId, u64),
}

/// Under the PI bucket lock of a futex of key space `space`: Linux
/// `futex_lock_pi_atomic` for the task `taker_pid`/`taker_tid`. `named` is
/// the owner TID the word held before the lock was taken and `resolved` the
/// task it named then. A word access that faults returns
/// [`FutexError::WordFault`] (review D2-1).
#[allow(clippy::too_many_arguments)]
fn pi_take_or_attach_locked(
    bucket: &mut FutexBucket,
    word: &dyn LockedWord,
    key: FutexKey,
    shared_backing: Option<SharedFutexBacking>,
    taker_pid: ProcessId,
    taker_tid: u32,
    set_waiters: bool,
    named: u32,
    resolved: Option<(ProcessId, u64)>,
) -> Result<PiTake, FutexError> {
    let mut current = word.read()?;
    // At most two rounds: SetWaiters, then Attach.
    for _ in 0..2 {
        let state = bucket.pi_owner.map(PiStateView::from);
        match pi_lock_step(current, taker_tid, state, set_waiters) {
            PiLockStep::Deadlock => return Err(FutexError::Deadlock),
            PiLockStep::Invalid => return Err(FutexError::InvalidOperation),
            PiLockStep::Join => return Ok(PiTake::Attached),
            PiLockStep::Acquire { new } => {
                return Ok(if word.cas(current, new)? {
                    PiTake::Taken
                } else {
                    PiTake::Retry
                });
            }
            PiLockStep::SetWaiters { new } => {
                if !word.cas(current, new)? {
                    return Ok(PiTake::Retry);
                }
                current = new;
            }
            PiLockStep::Attach { tid } => {
                if tid != named {
                    return Ok(PiTake::Retry);
                }
                let Some((owner, generation)) = resolved else {
                    return pi_owner_gone(word, current);
                };
                if owner == taker_pid {
                    // The word names the taker under another namespace's TID.
                    return Err(FutexError::Deadlock);
                }
                // The owner's identity is checked with its liveness under this
                // bucket's lock before publishing PI ownership, then re-checked
                // AFTER `set_pi_owner` publishes the SeqCst PI-owner counters
                // (Dekker ordering). Any concurrent exit/reap either observes
                // the counter and waits on `bucket.lock()`, or the re-check
                // observes the owner no longer `Live` and rolls back `pi_owner`
                // before any waiter queues behind it.
                return match pi_owner_liveness(owner, generation, key, shared_backing) {
                    PiOwnerLiveness::Live => {
                        bucket.set_pi_owner(Some(PiOwner {
                            pid: owner,
                            tid,
                            fixup: false,
                        }));
                        match pi_owner_liveness(owner, generation, key, shared_backing) {
                            PiOwnerLiveness::Live => Ok(PiTake::Attached),
                            PiOwnerLiveness::Foreign => {
                                bucket.set_pi_owner(None);
                                Err(FutexError::NotOwner)
                            }
                            PiOwnerLiveness::Exiting => {
                                bucket.set_pi_owner(None);
                                Ok(PiTake::OwnerExiting(owner, generation))
                            }
                            PiOwnerLiveness::Dead => {
                                bucket.set_pi_owner(None);
                                pi_owner_gone(word, current)
                            }
                        }
                    }
                    PiOwnerLiveness::Foreign => Err(FutexError::NotOwner),
                    PiOwnerLiveness::Exiting => Ok(PiTake::OwnerExiting(owner, generation)),
                    PiOwnerLiveness::Dead => pi_owner_gone(word, current),
                };
            }
        }
    }
    Ok(PiTake::Retry)
}

/// Linux `handle_exit_race`: the owner the word names is gone. Its robust
/// walk may have changed the word meanwhile (retry); otherwise the word names
/// nobody (ESRCH).
fn pi_owner_gone(word: &dyn LockedWord, observed: u32) -> Result<PiTake, FutexError> {
    if word.read()? != observed {
        Ok(PiTake::Retry)
    } else {
        Err(FutexError::NoProcess)
    }
}

/// An absolute deadline, in nanoseconds of the clock `clock_gettime` reads,
/// for a relative timeout.
fn futex_deadline(timeout_ns: Option<u64>) -> Option<u64> {
    timeout_ns.map(|ns| futex_now_ns().saturating_add(ns))
}

fn futex_now_ns() -> u64 {
    kernel_core::current_timestamp_ms().saturating_mul(1_000_000)
}

/// Time left until `deadline`; 0 (an immediate timeout) once it passed.
fn remaining_timeout(deadline: Option<u64>) -> Option<u64> {
    deadline.map(|deadline| deadline.saturating_sub(futex_now_ns()))
}

/// FUTEX_LOCK_PI / FUTEX_LOCK_PI2 (`trylock` false) and FUTEX_TRYLOCK_PI
/// (`trylock` true): take the PI mutex at `uaddr` under the Linux user-word
/// protocol.
///
/// - The word is 0 (or TID 0 with OWNER_DIED, and no kernel waiter): store
///   the caller's TID, keeping OWNER_DIED, and return 0. User space reads
///   OWNER_DIED to report EOWNERDEAD; the kernel returns 0, as Linux does.
/// - The word names the caller: EDEADLK.
/// - Otherwise set FUTEX_WAITERS, find the owner by the TID in the word (in
///   the caller's PID namespace; none: ESRCH), and wait with priority
///   inheritance until the lock is handed over (return 0) or the deadline
///   passes (ETIMEDOUT). FUTEX_TRYLOCK_PI returns EAGAIN instead of waiting.
///
/// PI review D2-2: glibc takes EINTR and EAGAIN from FUTEX_LOCK_PI for
/// "acquired" and aborts on ENOMEM; musl sleeps forever on EAGAIN or ENOMEM.
/// So the wait is killable, not interruptible: a handler signal ends the
/// sleep like a spurious wake and the call goes on (Linux restarts it with
/// ERESTARTNOINTR; here the handler runs when the call returns), and a
/// changed word, an exiting owner, a word to fault in, a busy preparation
/// gate and a full waiter set are retried without a bound. Only a kill or an
/// exec handoff ends the call early (EINTR, never seen by user space). ENOMEM is left for
/// memory and futex-metadata exhaustion, as Linux's pi_state allocation can
/// fail with it.
///
/// `timeout_ns` is the time left until the caller's absolute deadline.
pub fn futex_lock_pi(
    space: &FutexSpace,
    uaddr: usize,
    caller: &PiCaller,
    timeout_ns: Option<u64>,
    trylock: bool,
) -> Result<usize, FutexError> {
    futex_lock_pi_with_key(space, uaddr, uaddr, caller, timeout_ns, trylock)
}

/// [`futex_lock_pi`] with separate bucket key address (`key_addr`) and caller
/// user virtual address (`user_uaddr`).
pub fn futex_lock_pi_with_key(
    space: &FutexSpace,
    key_addr: usize,
    user_uaddr: usize,
    caller: &PiCaller,
    timeout_ns: Option<u64>,
    trylock: bool,
) -> Result<usize, FutexError> {
    if !caller.is_valid() {
        return Err(FutexError::NoProcess);
    }
    let key: FutexKey = (space.id, key_addr);
    let deadline = futex_deadline(timeout_ns);
    let proc_arc = process::get_process(caller.pid).ok_or(FutexError::NoProcess)?;
    // Reserve the boost slot this task needs if it later owns the
    // lock with waiters behind it, so a hand-off never allocates. The wait
    // edge feeds chained PI propagation.
    let priority = {
        let mut proc = proc_arc.lock();
        if !trylock {
            proc.try_reserve_pi_boost(key)
                .map_err(|()| FutexError::TooManyBuckets)?;
            proc.set_waiting_on_futex(Some(key));
        }
        proc.pi_priority()
    };
    let result = lock_pi_attempts(space, key, user_uaddr, caller, priority, deadline, trylock);
    if !trylock {
        let mut proc = proc_arc.lock();
        proc.set_waiting_on_futex(None);
        proc.cancel_pi_boost_reservation(&key);
    }
    result
}

fn lock_pi_attempts(
    space: &FutexSpace,
    key: FutexKey,
    user_uaddr: usize,
    caller: &PiCaller,
    priority: PiPriority,
    deadline: Option<u64>,
    trylock: bool,
) -> Result<usize, FutexError> {
    let _wait_active = FutexWaitActiveGuard::new(caller.pid);
    let mut round = 0usize;
    loop {
        let sleep =
            match pi_lock_attempt(space, key, user_uaddr, caller, priority, deadline, trylock)? {
                PiLockAttempt::Acquired => return Ok(0),
                PiLockAttempt::Queued(bucket, queue) => {
                    if pi_block(key, user_uaddr, &bucket, &queue, caller, deadline)? {
                        return Ok(0);
                    }
                    // The sleep ended without a hand-off, timeout or kill (a
                    // handler signal or a spurious wake). Linux never returns
                    // from LOCK_PI then: try again.
                    false
                }
                PiLockAttempt::Retry => false,
                PiLockAttempt::FaultIn => {
                    fault_in_word(user_uaddr, true)?;
                    false
                }
                PiLockAttempt::OwnerExiting(owner, generation) => {
                    wait_for_pi_owner_exit(
                        owner,
                        generation,
                        key,
                        space.shared_backing,
                        caller.pid,
                        deadline,
                    )?;
                    if kernel_core::signal::has_deliverable_signal(caller.pid) {
                        return Err(FutexError::RestartNoIntr);
                    }
                    false
                }
                // Past the per-futex waiter bound: poll for a slot once a tick.
                PiLockAttempt::Full => {
                    if kernel_core::signal::has_deliverable_signal(caller.pid) {
                        return Err(FutexError::RestartNoIntr);
                    }
                    true
                }
            };
        pi_pause(caller.pid, deadline, &mut round, sleep)?;
    }
}

enum PiLockAttempt {
    Acquired,
    /// The caller is a published PI waiter of the bucket.
    Queued(FutexBucketRef, FutexQueueRef),
    Retry,
    /// PI review D2-1: the word faulted under the bucket lock.
    FaultIn,
    OwnerExiting(ProcessId, u64),
    /// PI review D2-2: the futex has its maximum of waiters.
    Full,
}

enum PiLocked {
    Acquired,
    Queued,
    Retry,
    OwnerExiting(ProcessId, u64),
    Full,
}

#[allow(clippy::too_many_arguments)]
fn pi_lock_attempt(
    space: &FutexSpace,
    key: FutexKey,
    user_uaddr: usize,
    caller: &PiCaller,
    priority: PiPriority,
    deadline: Option<u64>,
    trylock: bool,
) -> Result<PiLockAttempt, FutexError> {
    // Resolve the owner the word names before taking any lock. The locked
    // step re-reads the word and retries if it changed. This read, made
    // with no lock held, also faults the word in.
    let named = read_user_u32(user_uaddr)? & FUTEX_TID_MASK;
    let resolved = if named != 0 && named != caller.tid {
        caller.resolve(named)
    } else {
        None
    };

    let bucket =
        get_or_create_live_bucket_fast_killable(key, space.pin.as_ref(), caller.pid, deadline)?;
    let (mut prepared, growth_permit) = if trylock {
        (None, None)
    } else {
        let needs_growth = {
            let b = bucket.lock();
            !b.unlinked && b.pi_waiters.len().saturating_add(1) > b.pi_waiters.capacity()
        };
        if !needs_growth {
            (None, None)
        } else {
            // Serialize detached PI waiter-map growth per space via
            // `FutexPreparePermit` so concurrent siblings cannot amplify
            // transient `HeapClass::Futex` allocations from the same snapshot.
            let claimed = match FutexPreparePermit::acquire_killable_unless(
                space.id,
                caller.pid,
                deadline,
                || {
                    let b = bucket.lock();
                    (b.unlinked || b.pi_waiters.len().saturating_add(1) <= b.pi_waiters.capacity())
                        .then_some(())
                },
            ) {
                Ok(claimed) => claimed,
                Err(error) => {
                    cleanup_empty_bucket(key, &bucket);
                    return Err(error);
                }
            };
            match claimed {
                PermitOrExisting::Existing(()) => (None, None),
                PermitOrExisting::Permit(permit) => {
                    let snapshot = {
                        let b = bucket.lock();
                        if b.unlinked {
                            None
                        } else {
                            Some((b.pi_waiters.len(), b.pi_waiters.capacity()))
                        }
                    };
                    match snapshot {
                        None => {
                            drop(permit);
                            (None, None)
                        }
                        Some((len, capacity)) => match prepare_pi_waiter_growth(len, capacity, 1) {
                            Ok(Some(next)) => (Some(next), Some(permit)),
                            Ok(None) => {
                                drop(permit);
                                (None, None)
                            }
                            Err(error) => {
                                drop(permit);
                                cleanup_empty_bucket(key, &bucket);
                                return Err(error);
                            }
                        },
                    }
                }
            }
        }
    };
    // A mark left by an earlier wait must not end this one; cleared before
    // any granter can see the waiter published below.
    clear_wait_marks(caller.pid);
    let mut retired = None;
    let (outcome, retired_empty) = {
        let mut b = bucket.lock();
        let outcome = pi_lock_locked(
            &mut b,
            key,
            space.shared_backing,
            &LockedUserWord(user_uaddr),
            caller,
            priority,
            (named, resolved),
            trylock,
            &mut prepared,
            &mut retired,
        );
        (outcome, b.pi_waiters.take_empty_capacity())
    };
    // No backing is freed under the bucket lock, and detached backing is
    // released before dropping `growth_permit`.
    drop(retired_empty);
    drop(retired);
    drop(prepared);
    drop(growth_permit);
    let attempt = match outcome {
        Ok(PiLocked::Queued) => {
            let queue = bucket.lock().queue.clone();
            return Ok(PiLockAttempt::Queued(bucket, queue));
        }
        Ok(PiLocked::Acquired) => Ok(PiLockAttempt::Acquired),
        Ok(PiLocked::Retry) => Ok(PiLockAttempt::Retry),
        Ok(PiLocked::Full) => Ok(PiLockAttempt::Full),
        Ok(PiLocked::OwnerExiting(owner, generation)) => {
            Ok(PiLockAttempt::OwnerExiting(owner, generation))
        }
        Err(FutexError::WordFault) => Ok(PiLockAttempt::FaultIn),
        Err(error) => Err(error),
    };
    cleanup_empty_bucket(key, &bucket);
    attempt
}

/// The locked part of a PI lock attempt: take the lock, or attach to the
/// owner and publish the caller as a PI waiter.
#[allow(clippy::too_many_arguments)]
fn pi_lock_locked(
    b: &mut FutexBucket,
    key: FutexKey,
    shared_backing: Option<SharedFutexBacking>,
    word: &dyn LockedWord,
    caller: &PiCaller,
    priority: PiPriority,
    (named, resolved): (u32, Option<(ProcessId, u64)>),
    trylock: bool,
    prepared: &mut Option<PreparedPiWaiterCapacity>,
    retired: &mut Option<RetiredPiWaiterCapacity>,
) -> Result<PiLocked, FutexError> {
    if b.unlinked {
        // A reaper unlinked it after the lookup.
        return Ok(PiLocked::Retry);
    }
    // PI review D4: the caller already holds this lock, handed over
    // after its owner died, but the call that was handed it could not store
    // its TID (the word was not mapped then). Finish that fixup and report
    // the lock taken (0); before, the caller queued behind itself.
    if b.pi_owner
        .is_some_and(|owner| owner.pid == caller.pid && owner.fixup)
    {
        return Ok(if pi_fixup_locked(b, word, caller)? {
            PiLocked::Acquired
        } else {
            PiLocked::Retry
        });
    }
    match pi_take_or_attach_locked(
        b,
        word,
        key,
        shared_backing,
        caller.pid,
        caller.tid,
        false,
        named,
        resolved,
    )? {
        PiTake::Taken => return Ok(PiLocked::Acquired),
        PiTake::Retry => return Ok(PiLocked::Retry),
        PiTake::OwnerExiting(owner, generation) => {
            return Ok(PiLocked::OwnerExiting(owner, generation))
        }
        PiTake::Attached => {}
    }
    // A PI state exists now; queue behind it (I-PI1 is re-established on
    // every exit below).
    if trylock {
        b.settle_pi_state();
        return Err(FutexError::WouldBlock);
    }
    if b.waiter_count >= MAX_FUTEX_WAITERS_PER_BUCKET
        || b.pi_waiters.len() >= MAX_FUTEX_WAITERS_PER_BUCKET
    {
        // PI review D2-2: not ENOMEM; the caller waits for a slot.
        b.settle_pi_state();
        return Ok(PiLocked::Full);
    }
    if !ensure_pi_waiter_capacity(&mut b.pi_waiters, 1, prepared, retired) {
        b.settle_pi_state();
        return Ok(PiLocked::Retry);
    }
    // waiter_count >= 1 pins the bucket table-resident until
    // this task's epilogue (checked above, so this cannot fail).
    if let Err(error) = reserve_bucket_waiter(b) {
        b.settle_pi_state();
        return Err(error);
    }
    // PI review (third pass) F1: publish the caller's live priority,
    // read under this bucket's lock (bucket -> PROCESS_TABLE -> PCB). The
    // value read at the call's entry lost a boost the caller gained while it
    // waited (a retry re-inserts it) or kept one it lost since, and a chain hop
    // that reached this bucket before the entry existed updated nothing. The
    // entry value stands in only when no PCB is found (hosted tests).
    let priority =
        process::get_process(caller.pid).map_or(priority, |proc_arc| proc_arc.lock().pi_priority());
    let waiter = PiWaiter {
        origin: key,
        seq: b.next_pi_seq(),
        tid: caller.tid,
        priority,
    };
    if !insert_pi_waiter_locked(&mut b.pi_waiters, caller.pid, waiter) {
        b.waiter_count = b.waiter_count.saturating_sub(1);
        b.settle_pi_state();
        return Ok(PiLocked::Retry);
    }
    Ok(PiLocked::Queued)
}

/// Sleep as a published PI waiter. Ok(true): the caller owns the lock;
/// Ok(false): the sleep ended with no hand-off, timeout or kill (retry).
fn pi_block(
    key: FutexKey,
    user_uaddr: usize,
    bucket: &FutexBucketRef,
    queue: &FutexQueueRef,
    caller: &PiCaller,
    deadline: Option<u64>,
) -> Result<bool, FutexError> {
    let pid = caller.pid;
    // Donate to the owner and its chain. GAP-5 PI review D4: a donation that
    // finds no memory is skipped (the owner runs unboosted); it never fails
    // the waiter.
    refresh_pi_boosts(key, bucket, None);
    // Sleep on the bucket's queue unless a granter has already set the
    // mark: it reads the mark under the queue lock that the granter's wake
    // takes after setting it, so a hand-off is never lost. GAP-5 PI review
    // Killable, so a handler signal neither aborts the arm nor ends the
    // sleep as an interruption.
    let prepared =
        queue.try_prepare_killable_with_timeout_after(remaining_timeout(deadline), || {
            if wake_mark_is_set(pid) {
                Err(())
            } else {
                Ok(())
            }
        });
    let outcome = match prepared {
        Ok(Ok(PrepareWait::Armed(ticket))) => queue.finish_prepared(ticket),
        Ok(Ok(PrepareWait::Immediate(outcome))) => outcome,
        Ok(Err(())) => WaitOutcome::Woken,
        Err(_) => WaitOutcome::ResourceExhausted,
    };
    // A hand-off wins over a timeout or kill that also ended the sleep: the
    // lock is the caller's (Linux returns 0 then too).
    if leave_pi_wait(key, user_uaddr, bucket, queue, caller)? {
        return Ok(true);
    }
    match outcome {
        WaitOutcome::Woken => {
            if kernel_core::signal::has_deliverable_signal(pid) {
                Err(FutexError::RestartNoIntr)
            } else {
                Ok(false)
            }
        }
        WaitOutcome::TimedOut => Err(FutexError::TimedOut),
        // A kill (the task is exiting) or an exec handoff (the exec's result
        // replaces this one).
        WaitOutcome::Interrupted => Err(FutexError::Interrupted),
        WaitOutcome::Closed | WaitOutcome::NoProcess => Err(FutexError::NoProcess),
        WaitOutcome::ResourceExhausted => Err(FutexError::TooManyBuckets),
    }
}

/// End a FUTEX_LOCK_PI wait: leave the queue and the bucket. True when the
/// caller was made the owner; it then stores its TID in the word if the
/// lock came from an owner's death.
fn leave_pi_wait(
    key: FutexKey,
    user_uaddr: usize,
    bucket: &FutexBucketRef,
    queue: &FutexQueueRef,
    caller: &PiCaller,
) -> Result<bool, FutexError> {
    let pid = caller.pid;
    // A sleep a timeout, a signal or nothing at all ended can leave this
    // task's entry on the queue; it must not absorb a later wake.
    let _ = queue.cancel_wait();
    let (granted, previous, retired) = {
        let mut b = bucket.lock();
        b.waiter_count = b.waiter_count.saturating_sub(1);
        if PI_GRANT_MARKS.is_set(pid) {
            // The granter removed the PI entry when it set the mark.
            (true, None, None)
        } else {
            let previous = b.pi_owner.map(|owner| owner.pid);
            b.pi_waiters.remove_retaining_capacity(&pid);
            b.settle_pi_state();
            (false, previous, b.pi_waiters.take_empty_capacity())
        }
    };
    drop(retired);
    if granted {
        finish_pi_grant(key, user_uaddr, bucket, caller)?;
    } else {
        refresh_pi_boosts(key, bucket, previous);
        cleanup_empty_bucket(key, bucket);
    }
    Ok(granted)
}

/// Both LOCK_PI and WAIT_REQUEUE_PI must relinquish a grant if they cannot
/// report success. Otherwise the failed waiter pins a pending owner forever.
fn finish_pi_grant(
    key: FutexKey,
    user_uaddr: usize,
    bucket: &FutexBucketRef,
    caller: &PiCaller,
) -> Result<(), FutexError> {
    let fixed = pi_fixup_owner(user_uaddr, bucket, caller);
    let mut deferred = FutexDeferredWakes::<1>::new_bounded();
    if fixed.is_err() {
        let retired = {
            let mut b = bucket.lock();
            // Exit cleanup may already have handed this grant on.
            if b.pi_owner
                .is_some_and(|owner| owner.pid == caller.pid && owner.fixup)
            {
                prune_dead_pi_waiters_locked(&mut b);
                pi_owner_died_locked(&mut b, caller.pid, &mut deferred);
            }
            b.pi_waiters.take_empty_capacity()
        };
        drop(retired);
    }
    refresh_pi_boosts(key, bucket, fixed.is_err().then_some(caller.pid));
    deferred.run();
    cleanup_empty_bucket(key, bucket);
    fixed
}

/// Store the heir's TID after owner death (Linux `fixup_pi_state_owner`).
/// Retry until success, interruption, or an unmapped word. The wait epilogue
/// handles a failed grant with the bucket lock reacquired.
fn pi_fixup_owner(
    user_uaddr: usize,
    bucket: &FutexBucketRef,
    caller: &PiCaller,
) -> Result<(), FutexError> {
    let word = LockedUserWord(user_uaddr);
    let mut round = 0usize;
    loop {
        let fixed = {
            let mut b = bucket.lock();
            pi_fixup_locked(&mut b, &word, caller)
        };
        match fixed {
            Ok(true) => return Ok(()),
            Ok(false) => {}
            Err(FutexError::WordFault) => fault_in_word(user_uaddr, true)?,
            Err(error) => return Err(error),
        }
        pi_pause(caller.pid, None, &mut round, false)?;
    }
}

/// Under the PI bucket lock: if the caller holds the lock by an owner-death
/// hand-off whose fixup is pending, store [`pi_fixup_word`] with a CAS and
/// clear the fixup. Ok(true) once nothing is pending; Ok(false) when user
/// space kept changing the word.
fn pi_fixup_locked(
    b: &mut FutexBucket,
    word: &dyn LockedWord,
    caller: &PiCaller,
) -> Result<bool, FutexError> {
    if !b
        .pi_owner
        .is_some_and(|owner| owner.pid == caller.pid && owner.fixup)
    {
        return Ok(true);
    }
    let new = pi_fixup_word(caller.tid);
    for _ in 0..FUTEX_PI_CAS_ATTEMPTS {
        let current = word.read()?;
        if word.cas(current, new)? {
            b.set_pi_owner(Some(PiOwner {
                pid: caller.pid,
                tid: caller.tid,
                fixup: false,
            }));
            b.settle_pi_state();
            return Ok(true);
        }
    }
    Ok(false)
}

/// FUTEX_UNLOCK_PI: release the PI mutex at `uaddr`, which the word must
/// name as the caller's (else EPERM). With kernel waiters, the top one
/// (highest priority, then oldest) gets `its TID | FUTEX_WAITERS` in the
/// word and is woken as the owner; without, the word becomes 0.
///
/// PI review D2-2: glibc ignores the result of FUTEX_UNLOCK_PI, so a
/// call that gave up would leave the lock held for good. A word user space
/// keeps changing and a word to fault in are retried without a bound, as on
/// Linux; only a kill or an exec handoff ends the call early.
pub fn futex_unlock_pi(space: usize, uaddr: usize, caller: &PiCaller) -> Result<usize, FutexError> {
    futex_unlock_pi_with_key(space, uaddr, uaddr, caller)
}

/// [`futex_unlock_pi`] with separate bucket key address (`key_addr`) and caller
/// user virtual address (`user_uaddr`).
pub fn futex_unlock_pi_with_key(
    space: usize,
    key_addr: usize,
    user_uaddr: usize,
    caller: &PiCaller,
) -> Result<usize, FutexError> {
    if !caller.is_valid() {
        return Err(FutexError::NoProcess);
    }
    let key: FutexKey = (space, key_addr);
    let mut round = 0usize;
    loop {
        // No lock held: this read faults the word in.
        let current = read_user_u32(user_uaddr)?;
        let Some(bucket) = lookup_bucket(key) else {
            if current & FUTEX_TID_MASK != caller.tid {
                return Err(FutexError::NotOwner);
            }
            // No kernel state. A waiter sets WAITERS only under a bucket it
            // created first, so if one raced in, this CAS fails and the next
            // round finds its bucket.
            if cas_user_u32(user_uaddr, current, 0)? {
                // PI review D3: a donation for this key that a refresh
                // left behind goes with the lock.
                drop_pi_boost(caller.pid, key);
                return Ok(0);
            }
            pi_pause(caller.pid, None, &mut round, false)?;
            continue;
        };
        let mut deferred = FutexDeferredWakes::<4>::new_bounded();
        let (step, retired) = {
            let mut b = bucket.lock();
            // Never hand the lock to a dead waiter. Removal
            // retains backing and never allocates.
            prune_dead_pi_waiters_locked(&mut b);
            let step = unlock_pi_locked(&mut b, &LockedUserWord(user_uaddr), caller, &mut deferred);
            (step, b.pi_waiters.take_empty_capacity())
        };
        drop(retired);
        match step {
            Ok(PiUnlocked::Done) => {
                // The caller's donation goes; the new owner, if any, gets
                // the remaining waiters' before it is woken.
                refresh_pi_boosts(key, &bucket, Some(caller.pid));
                deferred.run();
                cleanup_empty_bucket(key, &bucket);
                return Ok(0);
            }
            Ok(PiUnlocked::Retry) => cleanup_empty_bucket(key, &bucket),
            // A completed fixup is safe to revalidate on the next pass.
            Err(FutexError::WordFault) => {
                cleanup_empty_bucket(key, &bucket);
                fault_in_word(user_uaddr, true)?;
            }
            Err(error) => {
                cleanup_empty_bucket(key, &bucket);
                return Err(error);
            }
        }
        pi_pause(caller.pid, None, &mut round, false)?;
    }
}

enum PiUnlocked {
    Done,
    Retry,
}

/// The locked part of FUTEX_UNLOCK_PI (Linux `wake_futex_pi`). The caller
/// has pruned dead waiters. Each transition (fixup and release or handoff)
/// commits only on a successful CAS and can be retried after a word fault.
fn unlock_pi_locked<const N: usize>(
    b: &mut FutexBucket,
    word: &dyn LockedWord,
    caller: &PiCaller,
    deferred: &mut FutexDeferredWakes<N>,
) -> Result<PiUnlocked, FutexError> {
    if b.unlinked {
        return Ok(PiUnlocked::Retry);
    }
    // The user word may already name the heir. Complete the pending
    // handoff under the bucket lock in either case, but only for the exact
    // owner. The ordinary word and PI-state checks still govern the unlock.
    if b.pi_owner
        .is_some_and(|owner| owner.fixup && owner.pid == caller.pid && owner.tid == caller.tid)
        && !pi_fixup_locked(b, word, caller)?
    {
        return Ok(PiUnlocked::Retry);
    }
    b.settle_pi_state();
    let top = select_top_pi_waiter(&b.pi_waiters);
    for _ in 0..FUTEX_PI_CAS_ATTEMPTS {
        let current = word.read()?;
        let step = pi_unlock_step(
            current,
            caller.pid,
            caller.tid,
            b.pi_owner,
            top.map(|(_, waiter)| waiter.tid),
        );
        match step {
            PiUnlockStep::NotOwner => return Err(FutexError::NotOwner),
            PiUnlockStep::Invalid => return Err(FutexError::InvalidOperation),
            PiUnlockStep::Release => {
                if word.cas(current, 0)? {
                    return Ok(PiUnlocked::Done);
                }
            }
            PiUnlockStep::HandOff { new } => {
                let Some((pid, waiter)) = top else {
                    return Ok(PiUnlocked::Retry);
                };
                if word.cas(current, new)? {
                    // Past the word update the hand-off cannot fail.
                    b.pi_waiters.remove_retaining_capacity(&pid);
                    grant_pi_waiter_locked(b, pid, waiter, false, deferred);
                    b.settle_pi_state();
                    return Ok(PiUnlocked::Done);
                }
            }
        }
    }
    Ok(PiUnlocked::Retry)
}

/// FUTEX_WAIT_REQUEUE_PI: wait on the non-PI futex `uaddr` while it holds
/// `expected` (else EAGAIN), for FUTEX_CMP_REQUEUE_PI to make the caller the
/// owner of the PI futex `uaddr2` or to requeue it onto that futex's PI
/// waiters. Returns 0 only once the caller owns `uaddr2`.
///
/// Before a requeue: a timeout is ETIMEDOUT and a sleep that ended for no
/// reason EAGAIN (Linux EWOULDBLOCK). Plain wakes and requeues refuse a word
/// with such a waiter (EINVAL), as on Linux. After a requeue the caller waits
/// for the PI lock: a timeout is ETIMEDOUT and a handler signal EAGAIN (Linux
/// converts that EINTR to EWOULDBLOCK), unless the lock was handed over
/// meanwhile. A requeue that refuses the caller because it owns `uaddr2`
/// wakes it with EDEADLK; one that finds no room on `uaddr2` wakes it with
/// EAGAIN.
///
/// PI review D2-2: the sleep is killable. A handler signal before the
/// requeue keeps the caller waiting on `uaddr` (Linux restarts the call with
/// ERESTARTNOINTR, which waits again; here the handler runs when the call
/// returns). A kill ends the wait (EINTR, never seen by user space).
#[allow(clippy::too_many_arguments)]
pub fn futex_wait_requeue_pi(
    space: &FutexSpace,
    uaddr: usize,
    expected: u32,
    current_value: u32,
    timeout_ns: Option<u64>,
    uaddr2: usize,
    caller: &PiCaller,
) -> Result<usize, FutexError> {
    futex_wait_requeue_pi_with_keys(
        space,
        uaddr,
        uaddr,
        expected,
        current_value,
        timeout_ns,
        space,
        uaddr2,
        uaddr2,
        caller,
    )
}

/// [`futex_wait_requeue_pi`] with separate bucket key spaces/addresses and
/// caller user virtual addresses.
#[allow(clippy::too_many_arguments)]
pub fn futex_wait_requeue_pi_with_keys(
    space1: &FutexSpace,
    key_addr: usize,
    user_uaddr: usize,
    expected: u32,
    current_value: u32,
    timeout_ns: Option<u64>,
    space2: &FutexSpace,
    key_addr2: usize,
    user_uaddr2: usize,
    caller: &PiCaller,
) -> Result<usize, FutexError> {
    let key: FutexKey = (space1.id, key_addr);
    let key2: FutexKey = (space2.id, key_addr2);
    if key == key2 {
        return Err(FutexError::InvalidOperation);
    }
    if current_value != expected {
        return Err(FutexError::WouldBlock);
    }
    if !caller.is_valid() {
        return Err(FutexError::NoProcess);
    }
    let deadline = futex_deadline(timeout_ns);
    let proc_arc = process::get_process(caller.pid).ok_or(FutexError::NoProcess)?;
    // The boost slot needed if this task later owns `uaddr2` with
    // waiters behind it. The requeue sets the wait edge.
    proc_arc
        .lock()
        .try_reserve_pi_boost(key2)
        .map_err(|()| FutexError::TooManyBuckets)?;
    let result = wait_requeue_pi_published(
        space1,
        key,
        user_uaddr,
        key2,
        user_uaddr2,
        expected,
        deadline,
        caller,
    );
    let mut proc = proc_arc.lock();
    proc.set_waiting_on_futex(None);
    proc.cancel_pi_boost_reservation(&key2);
    result
}

#[allow(clippy::too_many_arguments)]
fn wait_requeue_pi_published(
    space: &FutexSpace,
    key: FutexKey,
    user_uaddr: usize,
    key2: FutexKey,
    user_uaddr2: usize,
    expected: u32,
    deadline: Option<u64>,
    caller: &PiCaller,
) -> Result<usize, FutexError> {
    let pid = caller.pid;
    let record = FutexWaiterRecord::requeue_pi(key2, pid as u32);
    let _wait_active = FutexWaitActiveGuard::new(pid);
    clear_wait_marks(pid);
    let (bucket, queue) = publish_plain_waiter_with(
        key,
        space.pin.as_ref(),
        record,
        expected,
        &LockedUserWord(user_uaddr),
        || fault_in_word(user_uaddr, false),
    )?;

    let mut result = Err(FutexError::WouldBlock);
    for attempt in 0..FUTEX_PI_ATTEMPTS {
        let prepared =
            queue.try_prepare_killable_with_timeout_after(remaining_timeout(deadline), || {
                if wake_mark_is_set(pid) {
                    Err(())
                } else {
                    Ok(())
                }
            });
        let outcome = match prepared {
            Ok(Ok(PrepareWait::Armed(ticket))) => queue.finish_prepared(ticket),
            Ok(Ok(PrepareWait::Immediate(outcome))) => outcome,
            Ok(Err(())) => WaitOutcome::Woken,
            Err(_) => WaitOutcome::ResourceExhausted,
        };
        // A handler signal ends a killable sleep like a wake (its
        // sender readies the task); tell the two apart, with no lock held.
        let signal =
            outcome == WaitOutcome::Woken && kernel_core::signal::has_deliverable_signal(pid);
        let give_up = attempt + 1 == FUTEX_PI_ATTEMPTS;
        if let Some(done) =
            requeue_pi_wait_state(&bucket, key2, user_uaddr2, caller, outcome, signal, give_up)
        {
            result = done;
            break;
        }
    }

    // The task slept on the source queue throughout; leave it now.
    let _ = queue.cancel_wait();
    {
        let mut b = bucket.lock();
        b.waiter_count = b.waiter_count.saturating_sub(1);
    }
    cleanup_empty_bucket(key, &bucket);
    result
}

/// Linux `handle_early_requeue_pi_wakeup`: the result of a requeue-PI wait
/// that ended before any requeue.
fn early_requeue_pi_error(outcome: WaitOutcome) -> FutexError {
    match outcome {
        WaitOutcome::TimedOut => FutexError::TimedOut,
        WaitOutcome::Interrupted => FutexError::Interrupted,
        WaitOutcome::Woken => FutexError::WouldBlock,
        WaitOutcome::Closed | WaitOutcome::NoProcess => FutexError::NoProcess,
        WaitOutcome::ResourceExhausted => FutexError::TooManyBuckets,
    }
}

/// After a FUTEX_WAIT_REQUEUE_PI sleep on the source bucket: the result if
/// the wait is over, or None to sleep again: requeued, and the sleep ended
/// for no reason, or (review D2-2) not requeued yet, and a handler `signal`
/// ended it. `give_up` turns that None into EAGAIN.
fn requeue_pi_wait_state(
    source: &FutexBucketRef,
    key2: FutexKey,
    user_uaddr2: usize,
    caller: &PiCaller,
    outcome: WaitOutcome,
    signal: bool,
    give_up: bool,
) -> Option<Result<usize, FutexError>> {
    enum Source {
        Left,
        RestartSignal,
        Moved,
    }

    let pid = caller.pid;
    // Still waiting on the source? A requeue moves the record only under
    // this lock, and a waker sets the mark under it.
    let (source_state, retired) = {
        let mut b = source.lock();
        let state = if wake_mark_is_set(pid) {
            Source::Moved
        } else {
            match b.record_position(pid as u32) {
                // Linux unwinds to deliver the signal handler and restarts the
                // syscall unconditionally via ERESTARTNOINTR (never leaking EINTR).
                Some(index) if signal => {
                    b.waiters.remove_retaining_capacity(index);
                    Source::RestartSignal
                }
                Some(index) => {
                    b.waiters.remove_retaining_capacity(index);
                    Source::Left
                }
                None => Source::Moved,
            }
        };
        (state, b.waiters.take_empty_capacity())
    };
    drop(retired);
    match source_state {
        Source::RestartSignal => return Some(Err(FutexError::RestartNoIntr)),
        Source::Left => return Some(Err(early_requeue_pi_error(outcome))),
        Source::Moved => {}
    }

    if !wake_mark_is_set(pid) {
        // Requeued onto the PI futex: a PI waiter there until a hand-off.
        if let Some(target) = lookup_bucket(key2) {
            let mut left = None;
            let (previous, retired) = {
                let mut b = target.lock();
                if !wake_mark_is_set(pid) && b.pi_waiters.contains_key(&pid) {
                    let error = match outcome {
                        WaitOutcome::Woken if !signal && !give_up => return None,
                        WaitOutcome::TimedOut => FutexError::TimedOut,
                        // A kill (the task is exiting) or an exec handoff.
                        WaitOutcome::Interrupted => FutexError::Interrupted,
                        // Linux: a signal after the requeue cannot restart
                        // the call (the source word changed); EWOULDBLOCK.
                        WaitOutcome::Woken => FutexError::WouldBlock,
                        WaitOutcome::Closed | WaitOutcome::NoProcess => FutexError::NoProcess,
                        WaitOutcome::ResourceExhausted => FutexError::TooManyBuckets,
                    };
                    left = Some(error);
                    let previous = b.pi_owner.map(|owner| owner.pid);
                    b.pi_waiters.remove_retaining_capacity(&pid);
                    b.settle_pi_state();
                    (previous, b.pi_waiters.take_empty_capacity())
                } else {
                    (None, None)
                }
            };
            drop(retired);
            if let Some(error) = left {
                refresh_pi_boosts(key2, &target, previous);
                cleanup_empty_bucket(key2, &target);
                return Some(Err(error));
            }
        }
    }

    // A waker resolved the wait (its marks were set under the lock of the
    // bucket that held the waiter, before it dropped it).
    Some(requeue_pi_resolved(key2, user_uaddr2, caller))
}

fn requeue_pi_resolved(
    key2: FutexKey,
    user_uaddr2: usize,
    caller: &PiCaller,
) -> Result<usize, FutexError> {
    let pid = caller.pid;
    if PI_DEADLOCK_MARKS.is_set(pid) {
        return Err(FutexError::Deadlock);
    }
    if !PI_GRANT_MARKS.is_set(pid) {
        // Woken without the lock: user space takes the mutex itself.
        return Err(FutexError::WouldBlock);
    }
    // The caller owns `uaddr2`: store its TID if the lock came from an
    // owner's death, and take the remaining waiters' donation.
    let Some(target) = lookup_bucket(key2) else {
        return Ok(0);
    };
    finish_pi_grant(key2, user_uaddr2, &target, caller).map(|()| 0)
}

/// FUTEX_CMP_REQUEUE_PI (`nr_wake` is 1, checked at decode): with `*uaddr1
/// == expected` (else EAGAIN), try to take the PI futex `uaddr2` for the
/// oldest waiter of `uaddr1` (Linux `futex_proxy_trylock_atomic`; it then
/// wakes as the owner), then move up to `nr_requeue` more waiters (one more
/// when the lock was not taken) onto `uaddr2`'s PI waiters, where they wait
/// for the lock. Every waiter must have called FUTEX_WAIT_REQUEUE_PI with
/// this `uaddr2` (else EINVAL). Returns the woken owner plus the requeued.
pub fn futex_cmp_requeue_pi(
    space: &FutexSpace,
    uaddr1: usize,
    uaddr2: usize,
    nr_requeue: usize,
    expected: u32,
    caller: &PiCaller,
) -> Result<usize, FutexError> {
    futex_cmp_requeue_pi_with_keys(
        space, uaddr1, uaddr1, space, uaddr2, uaddr2, nr_requeue, expected, caller,
    )
}

/// [`futex_cmp_requeue_pi`] with separate bucket key spaces/addresses and
/// caller user virtual addresses.
#[allow(clippy::too_many_arguments)]
pub fn futex_cmp_requeue_pi_with_keys(
    space1: &FutexSpace,
    key_addr1: usize,
    user_uaddr1: usize,
    space2: &FutexSpace,
    key_addr2: usize,
    user_uaddr2: usize,
    nr_requeue: usize,
    expected: u32,
    caller: &PiCaller,
) -> Result<usize, FutexError> {
    let key1: FutexKey = (space1.id, key_addr1);
    let key2: FutexKey = (space2.id, key_addr2);
    if key1 == key2 {
        return Err(FutexError::InvalidOperation);
    }
    for _ in 0..FUTEX_PI_ATTEMPTS {
        // Phase 1, no lock held: the target bucket and PI-waiter room for
        // the waiters that may move, and the owner the target word names.
        let queued = lookup_bucket(key1).map_or(0, |bucket| bucket.lock().waiters.len());
        let wanted = queued
            .min(nr_requeue.saturating_add(1))
            .min(MAX_FUTEX_WAITERS_PER_BUCKET);
        let named = read_user_u32(user_uaddr2)? & FUTEX_TID_MASK;
        let resolved = if named != 0 {
            caller.resolve(named)
        } else {
            None
        };
        let (created, mut prepared) = if wanted > 0 {
            prepare_requeue_pi_target(space2, key2, wanted)?
        } else {
            (None, None)
        };

        // Phase 2: lock both shards in ascending shard order across the move,
        // and bump `FUTEX_REQUEUE_SEQ` before releasing so a waiter looking for
        // itself on the target never misses an entry in flight.
        let mut retired = None;
        let mut deferred = FutexDeferredWakes::new();
        let mut source: Option<FutexBucketRef> = None;
        let mut target: Option<FutexBucketRef> = None;
        let step = with_two_futex_shards(key1, key2, true, |src_opt, tgt_opt| {
            source = src_opt;
            target = tgt_opt;
            match source.as_ref() {
                None => RequeuePiStep::Done(
                    check_requeue_compare(user_uaddr1, Some(expected)).map(|()| 0),
                ),
                Some(source) => {
                    let step = cmp_requeue_pi_pass(
                        (key1, user_uaddr1, source),
                        (key2, user_uaddr2, target.as_ref()),
                        space2.shared_backing,
                        nr_requeue,
                        expected,
                        (named, resolved),
                        &mut prepared,
                        &mut retired,
                        &mut deferred,
                    );
                    if matches!(
                        step,
                        RequeuePiStep::Done(Ok(n)) if n > 0
                    ) || matches!(step, RequeuePiStep::Continue { .. })
                    {
                        FUTEX_REQUEUE_SEQ.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (futex requeue-pi seqlock)
                    }
                    step
                }
            }
        });
        drop(retired);
        drop(prepared);
        drop(created);
        let (result, mut cont_handled, mut cont_remaining) = match step {
            // PI review D2-1: a word faulted under the locks before
            // anything moved. Fault both in with no lock held and retry.
            RequeuePiStep::Done(Err(FutexError::WordFault)) => (
                fault_in_word(user_uaddr1, false)
                    .and_then(|()| fault_in_word(user_uaddr2, true))
                    .err()
                    .map(Err),
                0usize,
                0usize,
            ),
            RequeuePiStep::Done(result) => (Some(result), 0usize, 0usize),
            RequeuePiStep::Continue { handled, remaining } => (None, handled, remaining),
            RequeuePiStep::Retry => (None, 0usize, 0usize),
            RequeuePiStep::OwnerExiting(owner, generation) => (
                wait_for_pi_owner_exit(
                    owner,
                    generation,
                    key2,
                    space2.shared_backing,
                    caller.pid,
                    None,
                )
                .err()
                .map(Err),
                0usize,
                0usize,
            ),
        };
        if let Some(target) = target.as_ref() {
            // The new owner (or the existing one) gets the requeued
            // waiters' donation before a granted waiter is woken.
            refresh_pi_boosts(key2, target, None);
        }
        deferred.run();
        if cont_remaining > 0 {
            // Drain any remaining requeue-PI waiters across bounded 64-wake
            // continuation passes without overflowing `FutexDeferredWakes` or
            // re-checking `expected` / re-acquiring the top waiter.
            let mut cont_err: Option<FutexError> = None;
            let mut last_cont_src: Option<FutexBucketRef> = None;
            let mut last_cont_tgt: Option<FutexBucketRef> = None;
            while cont_remaining > 0 {
                let mut cont_deferred = FutexDeferredWakes::new();
                let mut cont_src: Option<FutexBucketRef> = None;
                let mut cont_tgt: Option<FutexBucketRef> = None;
                let move_res = with_two_futex_shards(key1, key2, true, |src_opt, tgt_opt| {
                    cont_src = src_opt;
                    cont_tgt = tgt_opt;
                    let (Some(src_ref), Some(tgt_ref)) = (cont_src.as_ref(), cont_tgt.as_ref())
                    else {
                        return Ok((0usize, false));
                    };
                    let (mut src, mut tgt) = if key2 < key1 {
                        let tgt = tgt_ref.lock();
                        (src_ref.lock(), tgt)
                    } else {
                        let src = src_ref.lock();
                        (src, tgt_ref.lock())
                    };
                    let mut lookup = |pid: ProcessId, requeued: bool| {
                        requeue_pi_waiter_info(pid, key2, requeued)
                    };
                    let moved = requeue_pi_move_locked(
                        &mut src,
                        key1,
                        &mut tgt,
                        key2,
                        cont_remaining,
                        &mut lookup,
                        &mut cont_deferred,
                    );
                    tgt.settle_pi_state();
                    if let Ok(n) = moved {
                        if n > 0 {
                            FUTEX_REQUEUE_SEQ.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (futex requeue-pi seqlock)
                        }
                    }
                    moved.map(|n| (n, cont_deferred.is_full()))
                });
                if let Some(t) = cont_tgt.as_ref() {
                    refresh_pi_boosts(key2, t, None);
                }
                cont_deferred.run();
                if cont_src.is_some() {
                    last_cont_src = cont_src;
                }
                if cont_tgt.is_some() {
                    last_cont_tgt = cont_tgt;
                }
                match move_res {
                    Ok((moved, deferred_full)) => {
                        cont_handled = cont_handled.saturating_add(moved);
                        cont_remaining = cont_remaining.saturating_sub(moved);
                        if !deferred_full || moved == 0 {
                            break;
                        }
                    }
                    Err(e) => {
                        cont_err = Some(e);
                        break;
                    }
                }
            }
            if let Some(source) = source.as_ref() {
                cleanup_empty_bucket(key1, source);
            }
            if let Some(last_src) = last_cont_src.as_ref() {
                cleanup_empty_bucket(key1, last_src);
            }
            if let Some(target) = target.as_ref() {
                cleanup_empty_bucket(key2, target);
            }
            if let Some(last_tgt) = last_cont_tgt.as_ref() {
                cleanup_empty_bucket(key2, last_tgt);
            }
            return match cont_err {
                Some(e) => Err(e),
                None => Ok(cont_handled),
            };
        }
        if let Some(source) = source.as_ref() {
            cleanup_empty_bucket(key1, source);
        }
        if let Some(target) = target.as_ref() {
            cleanup_empty_bucket(key2, target);
        }
        if let Some(result) = result {
            return result;
        }
    }
    Err(FutexError::WouldBlock)
}

enum RequeuePiStep {
    Done(Result<usize, FutexError>),
    Continue { handled: usize, remaining: usize },
    Retry,
    OwnerExiting(ProcessId, u64),
}

/// Get (or create) the requeue-PI target and PI-waiter backing for `wanted`
/// more waiters.
fn prepare_requeue_pi_target(
    space: &FutexSpace,
    key: FutexKey,
    wanted: usize,
) -> Result<(Option<FutexBucketRef>, Option<PreparedPiWaiterCapacity>), FutexError> {
    let target = get_or_create_live_bucket_fast(key, space.pin.as_ref())?;
    let (len, capacity) = {
        let b = target.lock();
        (b.pi_waiters.len(), b.pi_waiters.capacity())
    };
    match prepare_pi_waiter_growth(len, capacity, wanted) {
        Ok(prepared) => Ok((Some(target), prepared)),
        Err(error) => {
            cleanup_empty_bucket(key, &target);
            Err(error)
        }
    }
}

/// A requeue-PI waiter's TID and priority, read under its PCB lock, which
/// also points its PI wait edge at `key2` when `requeued` (bucket ->
/// PROCESS_TABLE -> PCB). None: the task is gone or exiting.
fn requeue_pi_waiter_info(
    pid: ProcessId,
    key2: FutexKey,
    requeued: bool,
) -> Option<(u32, PiPriority)> {
    let proc_arc = process::get_process(pid)?;
    let mut proc = proc_arc.lock();
    if matches!(
        proc.state,
        process::ProcessState::Zombie | process::ProcessState::Terminated
    ) {
        return None;
    }
    let tid = kernel_core::pid_in_owning_namespace(&proc.pid_ns_chain)?;
    if requeued {
        proc.set_waiting_on_futex(Some(key2));
    }
    Some((tid as u32 & FUTEX_TID_MASK, proc.pi_priority()))
}

/// The locked part of FUTEX_CMP_REQUEUE_PI. The caller holds `FUTEX_TABLE`;
/// the two bucket locks are taken in ascending key order.
#[allow(clippy::too_many_arguments)]
fn cmp_requeue_pi_pass(
    (key1, user_uaddr1, source): (FutexKey, usize, &FutexBucketRef),
    (key2, user_uaddr2, target): (FutexKey, usize, Option<&FutexBucketRef>),
    shared_backing: Option<SharedFutexBacking>,
    nr_requeue: usize,
    expected: u32,
    (named, resolved): (u32, Option<(ProcessId, u64)>),
    prepared: &mut Option<PreparedPiWaiterCapacity>,
    retired: &mut Option<RetiredPiWaiterCapacity>,
    deferred: &mut FutexDeferredWakes,
) -> RequeuePiStep {
    let Some(target) = target else {
        // No target: fine only if there is nobody to requeue.
        let src = source.lock();
        return match check_requeue_compare(user_uaddr1, Some(expected)) {
            Err(error) => RequeuePiStep::Done(Err(error)),
            Ok(()) if src.waiters.is_empty() => RequeuePiStep::Done(Ok(0)),
            Ok(()) => RequeuePiStep::Retry,
        };
    };
    let (mut src, mut tgt) = if key2 < key1 {
        let tgt = target.lock();
        (source.lock(), tgt)
    } else {
        let src = source.lock();
        (src, target.lock())
    };
    if let Err(error) = check_requeue_compare(user_uaddr1, Some(expected)) {
        return RequeuePiStep::Done(Err(error));
    }
    if tgt.unlinked {
        return RequeuePiStep::Retry;
    }
    // Room for every waiter this pass can move, installed from the backing
    // prepared in phase 1; a snapshot that raced a growth prepares again.
    let movable = src
        .waiters
        .len()
        .min(nr_requeue.saturating_add(1))
        .min(MAX_FUTEX_WAITERS_PER_BUCKET.saturating_sub(tgt.pi_waiters.len()));
    if !ensure_pi_waiter_capacity(&mut tgt.pi_waiters, movable, prepared, retired) {
        return RequeuePiStep::Retry;
    }
    let mut lookup = |pid: ProcessId, requeued: bool| requeue_pi_waiter_info(pid, key2, requeued);
    let result = requeue_pi_locked(
        &mut src,
        key1,
        &mut tgt,
        (key2, &LockedUserWord(user_uaddr2)),
        shared_backing,
        nr_requeue,
        (named, resolved),
        &mut lookup,
        deferred,
    );
    tgt.settle_pi_state();
    result
}

/// Under both bucket locks: the proxy lock for the top waiter of `src`,
/// then the requeue loop (Linux `futex_requeue` with `requeue_pi`). `info`
/// returns a waiter's TID and priority (None: it is gone) and, when asked,
/// points its wait edge at the target.
#[allow(clippy::too_many_arguments)]
fn requeue_pi_locked(
    src: &mut FutexBucket,
    key1: FutexKey,
    tgt: &mut FutexBucket,
    (key2, word2): (FutexKey, &dyn LockedWord),
    shared_backing: Option<SharedFutexBacking>,
    nr_requeue: usize,
    (named, resolved): (u32, Option<(ProcessId, u64)>),
    info: &mut dyn FnMut(ProcessId, bool) -> Option<(u32, PiPriority)>,
    deferred: &mut FutexDeferredWakes,
) -> RequeuePiStep {
    let (top_pid, top_tid, top_priority) = match requeue_pi_top_locked(src, key2, info) {
        Ok(Some(top)) => top,
        Ok(None) => return RequeuePiStep::Done(Ok(0)),
        Err(error) => return RequeuePiStep::Done(Err(error)),
    };

    // Linux futex_proxy_trylock_atomic: take `uaddr2` for the top waiter,
    // setting WAITERS when more waiters may follow it. R191-1: the proxy
    // attach checks the owner's identity like FUTEX_LOCK_PI.
    let take = pi_take_or_attach_locked(
        tgt,
        word2,
        key2,
        shared_backing,
        top_pid,
        top_tid,
        nr_requeue > 0,
        named,
        resolved,
    );
    let acquired = match take {
        Ok(PiTake::Taken) => {
            src.waiters.pop_front_retaining_capacity();
            let waiter = PiWaiter {
                origin: key1,
                seq: tgt.next_pi_seq(),
                tid: top_tid,
                priority: top_priority,
            };
            // The PI state the requeued waiters attach to belongs to the new
            // owner; with none to follow it is dropped again afterwards.
            grant_pi_waiter_locked(tgt, top_pid, waiter, false, deferred);
            true
        }
        Ok(PiTake::Attached) => false,
        Ok(PiTake::Retry) => return RequeuePiStep::Retry,
        Ok(PiTake::OwnerExiting(owner, generation)) => {
            return RequeuePiStep::OwnerExiting(owner, generation)
        }
        // EDEADLK (the word names the top waiter), EINVAL, ESRCH, and a
        // word fault (retried by the caller): the top waiter is left
        // waiting; the error is the requeuer's.
        Err(error) => return RequeuePiStep::Done(Err(error)),
    };

    // Linux requeues up to nr_requeue waiters, one more when the top waiter
    // did not get the lock (it is requeued too).
    let limit = if acquired {
        nr_requeue
    } else {
        nr_requeue.saturating_add(1)
    };
    let moved = requeue_pi_move_locked(src, key1, tgt, key2, limit, info, deferred);
    match moved {
        Ok(requeued) if requeued < limit && deferred.is_full() && !src.waiters.is_empty() => {
            RequeuePiStep::Continue {
                handled: usize::from(acquired) + requeued,
                remaining: limit.saturating_sub(requeued),
            }
        }
        other => RequeuePiStep::Done(other.map(|requeued| usize::from(acquired) + requeued)),
    }
}

/// The top waiter of a requeue-PI source: its oldest record, which must be
/// a FUTEX_WAIT_REQUEUE_PI waiter for `key2` (else EINVAL). Records of
/// tasks that died inside the wait are dropped (reap-time cleanup would drop
/// them too). Returns its PID, TID and priority.
fn requeue_pi_top_locked(
    src: &mut FutexBucket,
    key2: FutexKey,
    info: &mut dyn FnMut(ProcessId, bool) -> Option<(u32, PiPriority)>,
) -> Result<Option<(ProcessId, u32, PiPriority)>, FutexError> {
    loop {
        let Some(record) = src.waiters.front().copied() else {
            return Ok(None);
        };
        if record.requeue_pi_target() != Some(key2) {
            return Err(FutexError::InvalidOperation);
        }
        let pid = record.pid() as ProcessId;
        match info(pid, false) {
            Some((tid, priority)) => return Ok(Some((pid, tid, priority))),
            None => {
                src.waiters.pop_front_retaining_capacity();
            }
        }
    }
}

/// Wake a requeue-PI waiter whose record was taken off `src` (at `key1`,
/// where it sleeps) without making it the owner. The wake runs after every
/// lock is dropped, like a grant's.
fn defer_requeue_pi_wake(pid: ProcessId, key1: FutexKey, deferred: &mut FutexDeferredWakes) {
    set_wake_mark(pid);
    deferred.push(key1, pid as u32);
}

/// The requeue loop: move up to `limit` FUTEX_WAIT_REQUEUE_PI waiters of
/// `src`, oldest first, onto `tgt`'s PI waiters (they keep sleeping on
/// `src`'s queue). Stops with EINVAL at a waiter that is not one for
/// `key2`, and with EDEADLK at a waiter that owns the PI state (woken with
/// EDEADLK). A waiter that finds `tgt` at its PI-waiter bound (or without
/// backing) is woken without the lock (EAGAIN) and still counted, as Linux
/// counts every waiter it handled. Returns how many it handled.
fn requeue_pi_move_locked(
    src: &mut FutexBucket,
    key1: FutexKey,
    tgt: &mut FutexBucket,
    key2: FutexKey,
    limit: usize,
    info: &mut dyn FnMut(ProcessId, bool) -> Option<(u32, PiPriority)>,
    deferred: &mut FutexDeferredWakes,
) -> Result<usize, FutexError> {
    let mut requeued = 0usize;
    while requeued < limit {
        let Some(record) = src.waiters.front().copied() else {
            break;
        };
        if record.requeue_pi_target() != Some(key2) {
            return Err(FutexError::InvalidOperation);
        }
        let pid = record.pid() as ProcessId;
        let is_owner_deadlock = tgt.pi_owner.is_some_and(|owner| owner.pid == pid);
        let fits = tgt.pi_owner.is_some()
            && tgt.pi_waiters.len() < MAX_FUTEX_WAITERS_PER_BUCKET
            && tgt.pi_waiters.len() < tgt.pi_waiters.capacity();
        // Never pop a record that would push into a full `FutexDeferredWakes`
        // buffer; leave it queued so the caller flushes wakes and continues.
        if (is_owner_deadlock || !fits) && deferred.is_full() {
            break;
        }
        src.waiters.pop_front_retaining_capacity();
        if is_owner_deadlock {
            // It owns the PI futex: Linux wakes it with EDEADLK and stops.
            PI_DEADLOCK_MARKS.set(pid);
            defer_requeue_pi_wake(pid, key1, deferred);
            return Err(FutexError::Deadlock);
        }
        let Some((tid, priority)) = info(pid, fits) else {
            // Died inside the wait: drop the stale record.
            continue;
        };
        let waiter = PiWaiter {
            origin: key1,
            seq: tgt.next_pi_seq(),
            tid,
            priority,
        };
        if !(fits && insert_pi_waiter_locked(&mut tgt.pi_waiters, pid, waiter)) {
            // No room on the PI futex: woken without the lock (EAGAIN).
            defer_requeue_pi_wake(pid, key1, deferred);
        }
        requeued += 1;
    }
    Ok(requeued)
}

/// 清理进程的所有 futex 等待队列
///
/// 进程/线程退出时调用，唤醒所有等待者并移除该进程的所有 futex 条目。
///
/// futex parity: buckets are keyed by address space, which the reaped
/// task can share with tasks of other thread groups (CLONE_VM), so the
/// per-task passes walk every bucket (the table holds at most
/// MAX_FUTEX_BUCKETS_GLOBAL) and a space's buckets are unlinked only once no
/// task uses that address space (this replaces the R37-2/R178-19 rule that
/// kept a TGID's buckets while a CLONE_THREAD sibling lived).
///
/// PI / GAP-5 PI parity: 如果退出的线程仍持有内核 PI 状态，把锁交给最高
/// 优先级（同优先级先到先得）的等待者，由它在自己的上下文里把 TID 写进用户字
/// （[`release_pi_states_of`]；通常退出回调已经做过）。只唤醒继任者以保持互斥。
///
/// Accept TGID directly from caller to avoid deadlock.
/// The caller (free_process_resources) already holds the process lock, so we must
/// not try to lock the process again.
///
/// # R72-1 FIX: Waiter Cleanup
///
/// Previously, this function only handled the exiting thread when it was the futex
/// owner. If the thread was a waiter (in pi_waiters and/or WaitQueue), its entry
/// was left behind. This is dangerous because:
///
/// 1. The PID may be reused by a new process
/// 2. When the owner unlocks, `select_top_pi_waiter()` may return the stale PID
/// 3. `wake_specific()` would try to wake the new (unrelated) process
/// 4. The real waiters would never be woken, causing deadlock
///
/// Now we clean up waiter entries first, before handling owner cleanup.
/// Advance to the next bucket strictly after `after` within a single shard.
/// Walking `FUTEX_TABLE` shard-by-shard costs O(shards + buckets) lock
/// acquisitions instead of the O(buckets * 64) cross-shard merge of a global
/// sorted walk.
fn next_bucket_in_shard(
    shard: &FutexTableShard,
    after: Option<FutexKey>,
) -> Option<(FutexKey, FutexBucketRef)> {
    if shard.len.load(Ordering::Acquire) == 0 {
        return None;
    }
    let lower = match after {
        Some(key) => Bound::Excluded(key),
        None => Bound::Unbounded,
    };
    let table = shard.map.lock();
    let next = table
        .range((lower, Bound::Unbounded))
        .next()
        .map(|(&key, bucket)| (key, bucket.clone()));
    next
}

/// Unlink every eligible dead-space bucket belonging to `space` across all
/// shards, waking any queued waiters outside all locks.
fn unlink_dead_buckets_of_space(space: usize) {
    if FUTEX_TABLE_LEN.load(Ordering::SeqCst) == 0 {
        return;
    }
    for shard in &FUTEX_TABLE {
        if shard.len.load(Ordering::Acquire) == 0 {
            continue;
        }
        let mut after: Option<FutexKey> = None;
        loop {
            let lower = match after {
                Some(key) => Bound::Excluded(key),
                None => Bound::Included((space, 0)),
            };
            let mut uid_slot = None;
            let mut retired_pin = None;
            let (advance_to, queue, removed, retired, retired_records) = {
                let mut table = shard.map.lock();
                let Some((&key, bucket)) = table
                    .range((lower, Bound::Included((space, usize::MAX))))
                    .next()
                else {
                    break;
                };
                let unlink = {
                    let mut b = bucket.lock();
                    if b.space_is_dead()
                        && !b.waiters.iter().any(|r| r.sleep_origin(key).0 != key.0)
                        && !b.pi_waiters.iter().any(|(_, w)| w.origin.0 != key.0)
                    {
                        uid_slot = b.uid_slot.take();
                        let had_mm_pin = b.has_mm_pin();
                        b.unlinked = true;
                        b.set_pi_owner(None);
                        b.detach_home_shard();
                        b.waiters.clear_retaining_capacity();
                        Some((b.queue.clone(), b.waiters.take_empty_capacity(), had_mm_pin))
                    } else {
                        None
                    }
                };
                if let Some((queue, retired_records, had_mm_pin)) = unlink {
                    let removed = table.remove_retaining_capacity(&key);
                    shard.len.store(table.len(), Ordering::Release);
                    if removed.is_some() {
                        retired_pin = release_global_futex_slot(key.0, had_mm_pin);
                    }
                    (
                        Some(key),
                        Some(queue),
                        removed,
                        table.take_empty_capacity(),
                        retired_records,
                    )
                } else {
                    (Some(key), None, None, None, None)
                }
            };
            drop(retired_pin);
            drop(uid_slot);
            drop(retired_records);
            drop(retired);
            drop(removed);
            if let Some(queue) = queue {
                queue.wake_all();
            }
            if advance_to.is_some() {
                after = advance_to;
            } else {
                break;
            }
        }
    }
}

/// Sweep buckets belonging to any dead private `MmState` without scanning
/// live buckets in `FUTEX_TABLE`. Uses the per-space `FUTEX_SPACE_COUNTS`
/// index so exiting tasks pay zero `FUTEX_TABLE` / `FutexBucket` lock ops
/// when other processes hold thousands of live futex buckets.
fn sweep_dead_mm_spaces() {
    if FUTEX_OVERFLOW_MM_BUCKETS_TOTAL.load(Ordering::Acquire) > 0 {
        while let Some(queue) = unlink_first_dead_space_bucket() {
            queue.wake_all();
        }
        return;
    }
    if FUTEX_MM_PINNED_SPACES_TOTAL.load(Ordering::Acquire) == 0 {
        return;
    }
    for shard in &FUTEX_SPACE_COUNTS {
        if shard.mm_pinned_spaces.load(Ordering::Acquire) == 0 {
            continue;
        }
        let mut dead_spaces = [0usize; FUTEX_SPACE_COUNT_SLOTS_PER_SHARD];
        let mut dead_len = 0usize;
        {
            let state = shard.state.lock();
            for entry in &state.entries[..state.len] {
                if entry
                    .mm_pin
                    .as_ref()
                    .is_some_and(|weak| weak.strong_count() == 0)
                {
                    dead_spaces[dead_len] = entry.space;
                    dead_len += 1;
                }
            }
        }
        for &space in &dead_spaces[..dead_len] {
            unlink_dead_buckets_of_space(space);
        }
    }
}

/// unlink one bucket whose address space is gone, without a key
/// snapshot Vec. The tombstone and removal remain atomic under the
/// established table->bucket lock order. Its records belong to tasks that no
/// longer exist and go with it.
fn unlink_first_dead_space_bucket() -> Option<FutexQueueRef> {
    if FUTEX_TABLE_LEN.load(Ordering::SeqCst) == 0 {
        return None;
    }
    for shard in &FUTEX_TABLE {
        if shard.len.load(Ordering::Acquire) == 0 {
            continue;
        }
        let uid_slot;
        let mut retired_pin = None;
        let (queue, removed, retired, retired_records) = {
            let mut table = shard.map.lock();
            let Some(key) = table
                .iter()
                .find(|(key, bucket)| {
                    let b = bucket.lock();
                    // Keep dead-space buckets that still hold foreign requeued
                    // records (e.g. a live waiter moved from a shared space
                    // into another process's private space that later exited)
                    // until the originating waits remove them and reap the
                    // empty bucket via `cleanup_empty_bucket`.
                    b.space_is_dead()
                        && !b.waiters.iter().any(|r| r.sleep_origin(**key).0 != key.0)
                        && !b.pi_waiters.iter().any(|(_, w)| w.origin.0 != key.0)
                })
                .map(|(key, _)| *key)
            else {
                continue;
            };
            let (queue, retired_records, had_mm_pin) = {
                let bucket = table
                    .get(&key)
                    .expect("RF180-47 selected futex bucket disappeared under table lock");
                let mut bucket = bucket.lock();
                uid_slot = bucket.uid_slot.take();
                let had_mm_pin = bucket.has_mm_pin();
                bucket.unlinked = true;
                bucket.set_pi_owner(None);
                bucket.detach_home_shard();
                bucket.waiters.clear_retaining_capacity();
                (
                    bucket.queue.clone(),
                    bucket.waiters.take_empty_capacity(),
                    had_mm_pin,
                )
            };
            let removed = table.remove_retaining_capacity(&key);
            shard.len.store(table.len(), Ordering::Release);
            if removed.is_some() {
                retired_pin = release_global_futex_slot(key.0, had_mm_pin);
            }
            let retired = table.take_empty_capacity();
            (queue, removed, retired, retired_records)
        };
        drop(retired_pin);
        drop(uid_slot);
        drop(retired_records);
        drop(retired);
        drop(removed);
        return Some(queue);
    }
    None
}

/// generation-bound process futex cleanup.
///
/// `generation` is the reaped PCB generation captured before the table slot was
/// cleared. If a live PCB at `pid` has a different generation, skip all
/// PID-keyed waiter/owner mutations for that pid (successor already owns it).
/// The dead-address-space sweep still runs: it depends on no PID.
/// Monotonic latch set before any bucket is inserted into `FUTEX_TABLE`.
/// Lets `cleanup_process_futexes` skip both `PROCESS_TABLE` and `FUTEX_TABLE`
/// locks on workloads that never touch futexes.
static FUTEX_EVER_PUBLISHED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

pub fn cleanup_process_futexes(pid: ProcessId, tgid: ProcessId, generation: u64) {
    // futex parity: the key space is the address space, not the TGID;
    // the TGID is no longer needed here.
    let _ = tgid;

    if !FUTEX_EVER_PUBLISHED.load(Ordering::Acquire) {
        return;
    }

    let needs_waiter_walk = pid > process::PID_MAX || FUTEX_INFLIGHT_WAIT_PIDS.is_set(pid);
    let needs_pi_walk = pi_owner_pid_has_state(pid);

    if needs_waiter_walk || needs_pi_walk {
        // if a successor already occupies this PID, do not strip its
        // waiters / PI / ownership. Still drain process-gen-stamped WaitQueue
        // entries for the reaped identity via queue.cleanup_for_identity below.
        let successor_live = process::get_process(pid)
            .map(|p| p.lock().generation != generation)
            .unwrap_or(false);

        // Clean up this PID from waiter lists only when this PID still has an
        // inflight wait (e.g. terminated abnormally mid-wait). Walk shard-by-shard
        // instead of merging across all 64 shards per bucket.
        if needs_waiter_walk {
            for shard in &FUTEX_TABLE {
                if shard.len.load(Ordering::Acquire) == 0 {
                    continue;
                }
                let mut after: Option<FutexKey> = None;
                while let Some((key, bucket)) = next_bucket_in_shard(shard, after) {
                    after = Some(key);
                    if successor_live {
                        // Only generation-bound WaitQueue drain — no pi_waiters / owner
                        // mutation against a live successor.
                        let queue = {
                            let b = bucket.lock();
                            b.queue.clone()
                        };
                        queue.cleanup_for_identity(pid, generation);
                        continue;
                    }

                    // futex parity: a plain-wait record of this task, and its
                    // PI-waiter entry. A task removes its own (or a waker or granter
                    // does) before its wait ends, so only a task that died inside a
                    // wait could leave one. Its waiter_count attachment belongs to
                    // the bucket it slept on: settled with the queue entry below, or
                    // here for a PI entry whose task slept on this bucket.
                    let (queue, previous_owner, attached_pi, retired_records, retired_pi) = {
                        let mut b = bucket.lock();
                        b.waiters
                            .retain_capacity(|record| record.pid() as ProcessId != pid);
                        let retired_records = b.waiters.take_empty_capacity();
                        let previous_owner = b.pi_owner.map(|owner| owner.pid);
                        let (removed, retired_pi) = remove_pi_waiter_locked(&mut b, pid);
                        b.settle_pi_state();
                        let attached_pi = removed.is_some_and(|waiter| waiter.origin == key);
                        (
                            b.queue.clone(),
                            removed.is_some().then_some(previous_owner).flatten(),
                            attached_pi,
                            retired_records,
                            retired_pi,
                        )
                    };
                    drop(retired_records);
                    drop(retired_pi);

                    // Remove from WaitQueue (this handles non-PI waiters too)
                    // wake_specific returns true if the PID was found and removed
                    let was_in_queue = queue.wake_specific(pid);
                    // Also drain process-generation-stamped entries for this identity.
                    queue.cleanup_for_identity(pid, generation);

                    // Only decrement waiter_count once.
                    // A process waiting on a PI futex is counted once in waiter_count,
                    // even though it appears in both pi_waiters and WaitQueue.
                    if attached_pi || was_in_queue {
                        let mut b = bucket.lock();
                        if b.waiter_count > 0 {
                            b.waiter_count -= 1;
                        }
                    }

                    // A removed PI waiter no longer donates to the owner.
                    if previous_owner.is_some() {
                        refresh_pi_boosts(key, &bucket, previous_owner);
                    }

                    // Try to clean up empty bucket
                    cleanup_empty_bucket(key, &bucket);
                }
            }
            if !successor_live {
                FUTEX_INFLIGHT_WAIT_PIDS.clear(pid);
            }
        }

        // PI / GAP-5 PI parity: a PI state this task still owns is handed to
        // its top waiter. The exit callback normally did this already, right
        // after the robust walk; this pass finds a state it could not see.
        // Never transfer PI ownership when a successor already owns the PID.
        if needs_pi_walk && !successor_live {
            release_pi_states_of(pid);
        }
    }

    // futex parity (replaces the R178-19 last-thread-of-TGID unlink):
    // unlink the buckets of every address space no task uses any more,
    // consulting `FUTEX_SPACE_COUNTS` so live buckets of other users are
    // never locked on unrelated task exits.
    sweep_dead_mm_spaces();
}

/// 获取或创建指定键的等待桶
type PreparedFutexTableCapacity = PreparedAdmittedMapCapacity<FutexKey, FutexBucketRef>;
type RetiredFutexTableCapacity = RetiredAdmittedMapCapacity<FutexKey, FutexBucketRef>;

enum FutexBucketPublish {
    Ready(FutexBucketRef),
    RetryCapacity,
    Limit,
}

#[cfg(test)]
fn publish_futex_bucket_candidate(
    table: &Mutex<AdmittedMap<FutexKey, FutexBucketRef>>,
    key: FutexKey,
    candidate: &mut Option<FutexBucketRef>,
    prepared: &mut Option<PreparedFutexTableCapacity>,
    retired: &mut Option<RetiredFutexTableCapacity>,
) -> FutexBucketPublish {
    let mut table = table.lock();
    if let Some(existing) = table.get(&key) {
        return FutexBucketPublish::Ready(existing.clone());
    }

    let space = key.0;
    let space_live = table.range((space, 0)..=(space, usize::MAX)).count();
    if table.len() >= runtime_max_futex_buckets_global()
        || space_live >= runtime_max_futex_buckets_per_space()
    {
        return FutexBucketPublish::Limit;
    }

    if table.len() == table.capacity() {
        let Some(backing) = prepared.take() else {
            return FutexBucketPublish::RetryCapacity;
        };
        if backing.class() != table.class() || backing.capacity() <= table.len() {
            *prepared = Some(backing);
            return FutexBucketPublish::RetryCapacity;
        }
        debug_assert!(retired.is_none());
        *retired = Some(
            table
                .install_prepared_deferred(backing)
                .expect("RF180-47 futex table prepared-capacity invariant"),
        );
    }

    let owner = candidate
        .take()
        .expect("futex bucket candidate consumed once");
    // This fixture uses a private table. It must not publish its length
    // into FUTEX_TABLE_LEN or affect subsequent sharded-table tests.
    match table.insert_unique_reserved(key, owner) {
        Ok(()) => FutexBucketPublish::Ready(
            table
                .get(&key)
                .expect("RF180-47 published futex bucket missing")
                .clone(),
        ),
        Err((_key, owner)) => {
            *candidate = Some(owner);
            FutexBucketPublish::RetryCapacity
        }
    }
}

fn publish_futex_bucket_candidate_sharded(
    shard_idx: usize,
    key: FutexKey,
    space_live_before_lock: usize,
    mm_pin: &mut Option<Weak<MmLock>>,
    candidate: &mut Option<FutexBucketRef>,
    prepared: &mut Option<PreparedFutexTableCapacity>,
    retired: &mut Option<RetiredFutexTableCapacity>,
) -> FutexBucketPublish {
    let shard = &FUTEX_TABLE[shard_idx];
    let mut table = shard.map.lock();
    if let Some(existing) = table.get(&key) {
        return FutexBucketPublish::Ready(existing.clone());
    }

    if space_live_before_lock >= runtime_max_futex_buckets_per_space() {
        return FutexBucketPublish::Limit;
    }

    // Validate capacity BEFORE reserving the global slot, and reserve the
    // global slot BEFORE installing prepared backing into an empty shard so
    // hitting the global cap never leaves empty backing pinned on a shard.
    let need_backing = table.len() == table.capacity();
    if need_backing {
        let Some(backing) = prepared.as_ref() else {
            return FutexBucketPublish::RetryCapacity;
        };
        if backing.class() != table.class() || backing.capacity() <= table.len() {
            return FutexBucketPublish::RetryCapacity;
        }
    }

    if !try_reserve_global_futex_slot(runtime_max_futex_buckets_global()) {
        return FutexBucketPublish::Limit;
    }

    if need_backing {
        let backing = prepared.take().expect("validated prepared futex backing");
        debug_assert!(retired.is_none());
        *retired = Some(
            table
                .install_prepared_deferred(backing)
                .expect("RF180-47 futex table prepared-capacity invariant"),
        );
    }

    let owner = candidate
        .take()
        .expect("futex bucket candidate consumed once");
    owner.lock().attach_home_shard(shard_idx);
    FUTEX_EVER_PUBLISHED.store(true, Ordering::Release);
    match table.insert_unique_reserved(key, owner) {
        Ok(()) => {
            shard.len.store(table.len(), Ordering::Release);
            // Hand back any unconsumed Weak<MmLock> via `mm_pin` so it drops
            // outside both `FUTEX_SPACE_COUNTS` and `FUTEX_TABLE`.
            *mm_pin = record_space_bucket_inserted(key.0, mm_pin.take());
            FutexBucketPublish::Ready(
                table
                    .get(&key)
                    .expect("RF180-47 published futex bucket missing")
                    .clone(),
            )
        }
        Err((_key, owner)) => {
            owner.lock().detach_home_shard();
            release_global_futex_slot_only();
            *candidate = Some(owner);
            FutexBucketPublish::RetryCapacity
        }
    }
}

fn get_or_create_bucket_with_permit(
    key: FutexKey,
    permit: &FutexPreparePermit,
    space_pin: Option<&FutexSpacePin>,
) -> Result<FutexBucketRef, FutexError> {
    get_or_create_bucket_with_permit_inner(key, permit, space_pin, false)
}

fn get_or_create_bucket_with_permit_inner(
    key: FutexKey,
    permit: &FutexPreparePermit,
    space_pin: Option<&FutexSpacePin>,
    prealloc_waiters: bool,
) -> Result<FutexBucketRef, FutexError> {
    debug_assert_eq!(permit.space, key.0);
    let shard_idx = futex_shard_index(key);
    let shard = &FUTEX_TABLE[shard_idx];
    if shard.len.load(Ordering::Acquire) > 0 {
        let table = shard.map.lock();
        if let Some(bucket) = table.get(&key) {
            return Ok(bucket.clone());
        }
    }
    // `permit` serializes all creations for `key.0`, so `count_space_buckets`
    // (O(1) single-shard lookup in `FUTEX_SPACE_COUNTS`) is an exact upper bound.
    let space_live = count_space_buckets(key.0);
    if FUTEX_TABLE_LEN.load(Ordering::SeqCst) >= runtime_max_futex_buckets_global()
        || space_live >= runtime_max_futex_buckets_per_space()
    {
        return Err(FutexError::TooManyBuckets);
    }

    // Existing keys returned above are shared without another charge.
    // An unpublished candidate owns its reservation through all retries.
    let uid_slot =
        mm::heap_admission::FutexBucketSlot::try_reserve(runtime_max_futex_buckets_per_uid())
            .ok_or(FutexError::TooManyBuckets)?;
    let queue_val = if prealloc_waiters {
        WaitQueue::try_new_with_capacity(HeapClass::Futex, 4)
            .map_err(|_| FutexError::TooManyBuckets)?
    } else {
        WaitQueue::new(HeapClass::Futex)
    };
    let queue = try_new_futex_arc(queue_val)?;
    let mut initial_waiters = if prealloc_waiters {
        prepare_waiter_list_growth(0, 0, 1)?
    } else {
        None
    };
    let mut mm_pin_for_space = match space_pin {
        Some(FutexSpacePin::Mm(weak)) => Some(weak.clone()),
        _ => None,
    };
    let mut bucket = FutexBucket::new(queue, space_pin.cloned());
    bucket.uid_slot = Some(uid_slot);
    if initial_waiters.is_some() {
        let mut retired = None;
        install_waiter_list_backing(&mut bucket.waiters, &mut initial_waiters, &mut retired);
        drop(retired);
        drop(initial_waiters);
    }
    let mut candidate = Some(try_new_futex_arc(Mutex::new(bucket))?);

    for _ in 0..FUTEX_REVALIDATE_RETRIES {
        let (len, capacity) = {
            let table = shard.map.lock();
            (table.len(), table.capacity())
        };
        let mut prepared = prepare_futex_map_growth::<FutexKey, FutexBucketRef>(len, capacity)?;
        let mut retired = None;
        let outcome = publish_futex_bucket_candidate_sharded(
            shard_idx,
            key,
            space_live,
            &mut mm_pin_for_space,
            &mut candidate,
            &mut prepared,
            &mut retired,
        );
        drop(retired);
        drop(prepared);
        match outcome {
            FutexBucketPublish::Ready(bucket) => return Ok(bucket),
            FutexBucketPublish::RetryCapacity => continue,
            FutexBucketPublish::Limit => return Err(FutexError::TooManyBuckets),
        }
    }
    Err(FutexError::TooManyBuckets)
}

/// Hosted tests only: a bucket without a space pin, which a live kernel must
/// never create (its space id could be reused by a new address space).
#[cfg(test)]
fn get_or_create_bucket(key: FutexKey) -> Result<FutexBucketRef, FutexError> {
    let permit = FutexPreparePermit::try_acquire(key.0)?;
    get_or_create_bucket_with_permit(key, &permit, None)
}

/// 清理空的等待桶（无等待者时移除）
///
/// PI: 额外检查 owner 和 pi_waiters 是否为空
fn cleanup_empty_bucket(key: FutexKey, bucket: &FutexBucketRef) {
    // TABLE-first then bucket (the established table->bucket lock order, e.g.
    // take_moved_record / futex_drop_space), so publishing the `unlinked`
    // tombstone and removing the table entry are ATOMIC w.r.t. any bucket-lock holder. This
    // closes the get_or_create_bucket(drop table) -> claim-under-bucket-lock window: a
    // first-publish site holding a stale Arc either observes unlinked==false on a still-
    // resident bucket (and its waiter_count++/owner-set then makes the bucket non-empty, so
    // this emptiness gate fails and it is never reaped out from under it), or observes
    // unlinked==true and retries get_or_create_bucket for the live entry. (Previously this
    // took bucket-then-table with the table re-checked separately, leaving the stale-Arc
    // revival gap the audit found.)
    let shard = &FUTEX_TABLE[futex_shard_index(key)];
    let mut uid_slot = None;
    let mut retired_pin = None;
    let mut removed = None;
    let mut retired = None;
    {
        let mut table = shard.map.lock();
        if let Some(existing) = table.get(&key) {
            // 确保是同一个桶（防止竞态条件下移除新创建的桶）
            if Arc::ptr_eq(existing, bucket) {
                let mut b = bucket.lock();
                // PI: 只有当 owner、等待者、队列都为空时才清理. GAP-5 futex
                // parity: also no plain-waiter record; a requeued waiter keeps
                // its origin bucket through the queue entry and waiter_count.
                if b.waiter_count == 0
                    && b.waiters.is_empty()
                    && b.queue.is_empty()
                    && b.pi_owner.is_none()
                    && b.pi_waiters.is_empty()
                {
                    uid_slot = b.uid_slot.take();
                    let had_mm_pin = b.has_mm_pin();
                    b.unlinked = true; // tombstone published atomically with the removal below
                    b.detach_home_shard();
                    drop(b);
                    removed = table.remove_retaining_capacity(&key);
                    shard.len.store(table.len(), Ordering::Release);
                    if removed.is_some() {
                        retired_pin = release_global_futex_slot(key.0, had_mm_pin);
                    }
                    retired = table.take_empty_capacity();
                }
            }
        }
    }
    drop(retired_pin);
    drop(uid_slot);
    drop(retired);
    drop(removed);
}

/// futex parity (exec): unlink every bucket of key space `space` (a
/// [`FutexSpace`] id, `FutexSpace::id_of_mm(&proc.mm)`) that no task waits
/// on, together with any kernel PI state it still holds. Exec keeps the
/// task's `MmState`, so without this a futex word of the new image at an old
/// address would meet the old image's state. The caller runs after exec has
/// ended every other task of the space, so normally every bucket goes; a
/// bucket that a task is still attached to, or that holds a record or a PI
/// waiter, is left in place. Returns how many were left (0 expected).
///
/// Lock order FUTEX_TABLE shard -> bucket, one bucket per shard-lock hold; the
/// unlinked buckets and table backing are freed with no lock held, and no
/// allocation is made. Call from process context with no futex lock held.
pub fn futex_drop_space(space: usize) -> usize {
    if FUTEX_TABLE_LEN.load(Ordering::SeqCst) == 0 {
        return 0;
    }
    let mut left = 0usize;
    for shard in &FUTEX_TABLE {
        if shard.len.load(Ordering::Acquire) == 0 {
            continue;
        }
        let mut after: Option<FutexKey> = None;
        loop {
            let lower = match after {
                Some(key) => Bound::Excluded(key),
                None => Bound::Included((space, 0)),
            };
            let mut deferred = FutexDeferredWakes::new();
            let mut uid_slot = None;
            let mut retired_pin = None;
            let (advance_to, removed, retired, retired_records, retired_pi) = {
                let mut table = shard.map.lock();
                let Some((key, bucket)) = table
                    .range((lower, Bound::Included((space, usize::MAX))))
                    .next()
                    .map(|(key, bucket)| (*key, bucket.clone()))
                else {
                    break;
                };
                let (unlinked, drained_more) = {
                    let mut b = bucket.lock();
                    // A cross-space requeue (e.g. `futex_requeue` from a shared
                    // mapping into this process's private space) can leave
                    // foreign waiter records in `space` even after `execve` has
                    // terminated every other thread of `space`. Drain those
                    // foreign records through the deferred wake path so the
                    // bucket can be unlinked and the new image never inherits
                    // stale foreign waiters at the same virtual address.
                    let can_drain_foreign = b.waiter_count == 0
                        && b.queue.is_empty()
                        && b.pi_waiters.is_empty()
                        && !b.waiters.is_empty()
                        && b.waiters
                            .iter()
                            .all(|r| r.sleep_origin(key).0 != space && r.bitset != 0);
                    let mut drained = 0usize;
                    if can_drain_foreign {
                        drained = take_waiters_locked(
                            &mut b,
                            key,
                            usize::MAX,
                            FUTEX_BITSET_MATCH_ANY,
                            &mut deferred,
                        );
                    }
                    let idle = b.waiter_count == 0
                        && b.waiters.is_empty()
                        && b.queue.is_empty()
                        && b.pi_waiters.is_empty();
                    if idle {
                        // The tombstone is published with the removal below, as
                        // in cleanup_empty_bucket; a pending fixup or an owner
                        // with no waiter left goes with the bucket.
                        uid_slot = b.uid_slot.take();
                        let had_mm_pin = b.has_mm_pin();
                        b.unlinked = true;
                        b.set_pi_owner(None);
                        b.detach_home_shard();
                        (
                            Some((
                                b.waiters.take_empty_capacity(),
                                b.pi_waiters.take_empty_capacity(),
                                had_mm_pin,
                            )),
                            false,
                        )
                    } else {
                        (None, drained > 0)
                    }
                };
                match unlinked {
                    Some((retired_records, retired_pi, had_mm_pin)) => {
                        let removed = table.remove_retaining_capacity(&key);
                        shard.len.store(table.len(), Ordering::Release);
                        if removed.is_some() {
                            retired_pin = release_global_futex_slot(key.0, had_mm_pin);
                        }
                        (
                            Some(key),
                            removed,
                            table.take_empty_capacity(),
                            retired_records,
                            retired_pi,
                        )
                    }
                    None if drained_more => {
                        // More than `MAX_DEFERRED_WAKES` foreign records live
                        // in this bucket; flush this batch outside the locks
                        // and revisit `key` on the next iteration.
                        (None, None, None, None, None)
                    }
                    None => {
                        left += 1;
                        (Some(key), None, None, None, None)
                    }
                }
            };
            if let Some(key) = advance_to {
                after = Some(key);
            }
            drop(retired_pin);
            drop(uid_slot);
            drop(retired_records);
            drop(retired_pi);
            drop(retired);
            drop(removed);
            deferred.run();
        }
    }
    left
}

/// 获取活跃的 futex 地址数量（调试用）
pub fn active_futex_count() -> usize {
    FUTEX_TABLE_LEN.load(Ordering::Acquire)
}

/// FutexTable 类型别名（向后兼容）
pub type FutexTable = ();

// ============================================================================
// PI: 内部辅助函数（优先级继承支持）
// ============================================================================

/// Remove PI waiters whose PCB has already reached a terminal state before a
/// successor is selected.  A task can become `Zombie` between the normal
/// per-PID cleanup pass and the owner's handoff; leaving that entry in
/// `pi_waiters` lets `select_top_pi_waiter` grant the mutex to a dead task and
/// can strand every live waiter behind it.  The scan/removal is entirely
/// allocation-free because the admitted map retains its backing capacity.
fn prune_dead_pi_waiters_locked(bucket: &mut FutexBucket) {
    loop {
        let dead = bucket.pi_waiters.iter().find_map(|(waiter, _)| {
            let is_dead = match process::get_process(*waiter) {
                None => true,
                Some(proc_arc) => matches!(
                    proc_arc.lock().state,
                    process::ProcessState::Zombie | process::ProcessState::Terminated
                ),
            };
            is_dead.then_some(*waiter)
        });
        match dead {
            Some(waiter) => {
                bucket.pi_waiters.remove_retaining_capacity(&waiter);
            }
            None => break,
        }
    }
}

/// Use exactly the same class and priority ordering as ownership handoff.
fn highest_waiter_priority(bucket: &FutexBucket) -> Option<PiPriority> {
    bucket
        .pi_waiters
        .values()
        .map(|waiter| waiter.priority)
        .min()
}

/// PI: Maximum number of distinct owners that can occur in a live chain.
///
/// A live owner PID is admitted in the bounded process table, so using the
/// table's PID ceiling as the walk bound covers every valid acyclic chain. The
/// previous depth-64 cutoff could stop before reaching the CPU holder and leave
/// it unboosted. Cycle detection below keeps malformed cyclic graphs
/// bounded without allocating a heap set.
const MAX_PI_CHAIN_DEPTH: usize = process::PID_MAX;
const PI_VISITED_WORDS: usize = (MAX_PI_CHAIN_DEPTH + 1).div_ceil(64);
const _: () = assert!(PI_VISITED_WORDS * 64 > process::PID_MAX);

/// What one PI-boost step did under its bucket lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PiHop {
    /// Nothing more to do: no owner, the owner is gone, or it waits on no
    /// other PI futex.
    Done,
    /// The owner has no room for a new boost entry: reserve it with no
    /// futex lock held, then redo the step.
    NeedsRoom(ProcessId),
    /// The owner `waiter` waits on the PI futex `key`: carry its priority
    /// there (read live under that bucket's lock, review D3-B).
    Next { waiter: ProcessId, key: FutexKey },
}

/// Give the PI owner of `key` the best remaining donation, take the
/// donation back from `previous` if that task no longer owns the PI state,
/// and carry the owner's new priority along its own wait edge (chained PI).
///
/// PI review D3: each step updates the owner's entry under the lock
/// of the bucket whose waiters it reflects (bucket -> PROCESS_TABLE -> PCB),
/// so refreshes of one bucket apply in the order of the states they read,
/// and the last one matches the final state. Before, a refresh applied its
/// snapshot after the lock, and an older snapshot could land last and leave
/// a stale boost. A chain step also records the waiter's new priority in
/// its `PiWaiter` entry, so a later refresh of that bucket keeps it.
///
/// A removal or a replacement never allocates; an owner that took the
/// lock in user space may have no room for a new entry. Room is then
/// reserved under its PCB lock with no futex lock held and the step redone;
/// without memory the owner runs without the donation (logged), which never
/// fails the waiter.
///
/// The chain has out-degree one (`waiting_on_futex`); a fixed owner
/// bitmap bounds it and stops at a cycle. Nothing is allocated here except
/// that boost room.
/// Compact stack collector of PIDs whose effective priority changed during a
/// PI boost refresh, flushed via `notify_sched_param_changed` strictly after
/// all futex and PCB locks have been released (so Fair tasks boosted into RT
/// are re-bucketed and their home CPU is armed).
struct PiReschedTargets {
    pids: [ProcessId; 32],
    len: usize,
    overflow: bool,
    kick_mask: u64,
}

impl PiReschedTargets {
    const fn new() -> Self {
        Self {
            pids: [0; 32],
            len: 0,
            overflow: false,
            kick_mask: 0,
        }
    }

    fn push(&mut self, pid: ProcessId) {
        if self.pids[..self.len].contains(&pid) {
            return;
        }
        if self.len < self.pids.len() {
            self.pids[self.len] = pid;
            self.len += 1;
        } else {
            self.overflow = true;
        }
    }

    fn push_kick_cpu(&mut self, cpu: usize) {
        if cpu < 64 {
            self.kick_mask |= 1u64 << cpu;
        }
    }

    fn flush(&self) {
        for &pid in &self.pids[..self.len] {
            kernel_core::scheduler_hook::notify_sched_param_changed(pid);
        }
        if self.kick_mask != 0 {
            process::notify_cpuset_kick_cpus(self.kick_mask);
        }
        if self.overflow || self.len > 0 {
            request_resched_from_irq();
        }
    }
}

fn refresh_pi_boosts(key: FutexKey, bucket: &FutexBucketRef, previous: Option<ProcessId>) {
    let mut resched = PiReschedTargets::new();
    let mut previous_hop = PiHop::Done;
    let owner_hop = pi_boost_step(
        key,
        Some(bucket),
        None,
        previous,
        &mut previous_hop,
        &mut resched,
    );
    // PI review D3-B: a task that lost its donation here may itself
    // wait on another PI futex (a waiter that timed out, or one requeued);
    // its lower priority is carried along its own wait edge too.
    if matches!(owner_hop, PiHop::Next { .. }) {
        walk_pi_chain(owner_hop, &mut resched);
    }
    if matches!(previous_hop, PiHop::Next { .. }) {
        walk_pi_chain(previous_hop, &mut resched);
    }
    resched.flush();
}

/// Follow one wait edge of [`refresh_pi_boosts`] owner by owner. Uses a compact
/// 256-byte inline visited buffer on the kernel stack for normal chains (<= 64
/// hops) and spills to a cold fallible heap bitmap only for extraordinarily deep
/// chains (> 64 hops), keeping the 16 KiB kernel stack safe while preserving full
/// cycle detection up to `PID_MAX`.
#[inline(never)]
fn walk_pi_chain(mut next: PiHop, resched: &mut PiReschedTargets) {
    const INLINE_VISITED_CAP: usize = 64;
    let mut inline_visited = [0u32; INLINE_VISITED_CAP];
    let mut steps = 0usize;
    while let PiHop::Next {
        waiter,
        key: next_key,
    } = next
    {
        if waiter == 0 || waiter > process::PID_MAX || steps == MAX_PI_CHAIN_DEPTH {
            return;
        }
        let waiter_u32 = waiter as u32;
        if inline_visited[..steps].contains(&waiter_u32) {
            return;
        }
        if steps == INLINE_VISITED_CAP {
            walk_pi_chain_deep(next, &inline_visited, resched);
            return;
        }
        inline_visited[steps] = waiter_u32;
        steps += 1;
        let mut unused = PiHop::Done;
        next = pi_boost_step(next_key, None, Some(waiter), None, &mut unused, resched);
    }
}

#[cold]
#[inline(never)]
fn walk_pi_chain_deep(
    mut next: PiHop,
    already_visited: &[u32; 64],
    resched: &mut PiReschedTargets,
) {
    // Runs strictly outside all futex/PCB locks; fallibly allocate the full PID
    // cycle bitmap under `HeapClass::Futex` admission rather than placing 4 KiB
    // on the kernel stack or bypassing heap admission.
    let mut visited_owners: mm::AdmittedVec<u64> = mm::AdmittedVec::new(HeapClass::Futex);
    if visited_owners.try_reserve_exact(PI_VISITED_WORDS).is_err() {
        return;
    }
    for _ in 0..PI_VISITED_WORDS {
        if visited_owners.try_push(0).is_err() {
            return;
        }
    }
    let bitmap = visited_owners.as_mut_slice();
    for &pid in already_visited {
        let p = pid as usize;
        if p > 0 && p <= process::PID_MAX {
            bitmap[p / 64] |= 1u64 << (p % 64);
        }
    }
    let mut steps = already_visited.len();
    while let PiHop::Next {
        waiter,
        key: next_key,
    } = next
    {
        if waiter == 0 || waiter > process::PID_MAX || steps == MAX_PI_CHAIN_DEPTH {
            break;
        }
        let (word, bit) = (waiter / 64, 1u64 << (waiter % 64));
        if bitmap[word] & bit != 0 {
            break;
        }
        bitmap[word] |= bit;
        steps += 1;
        let mut unused = PiHop::Done;
        next = pi_boost_step(next_key, None, Some(waiter), None, &mut unused, resched);
    }
}

/// One step of [`refresh_pi_boosts`] on `key` (its bucket, if the caller
/// has it), redone once after reserving room for the owner's entry.
fn pi_boost_step(
    key: FutexKey,
    bucket: Option<&FutexBucketRef>,
    from: Option<ProcessId>,
    previous: Option<ProcessId>,
    previous_hop: &mut PiHop,
    resched: &mut PiReschedTargets,
) -> PiHop {
    let bucket = match bucket {
        Some(bucket) => bucket.clone(),
        None => match lookup_bucket(key) {
            Some(bucket) => bucket,
            None => return PiHop::Done,
        },
    };
    for attempt in 0..2 {
        let hop = {
            let mut b = bucket.lock();
            pi_boost_step_locked(&mut b, key, from, previous, previous_hop, resched)
        };
        match hop {
            PiHop::NeedsRoom(owner) if attempt == 0 && reserve_pi_boost_room(owner, key) => {}
            PiHop::NeedsRoom(_) => break,
            hop => return hop,
        }
    }
    kprintln!(
        "[FUTEX] GAP-5 PI: no memory for the donation to the owner of {:?}",
        key
    );
    PiHop::Done
}

/// Under the bucket lock of `key`: record the chain waiter's priority
/// (`from`), take `previous`'s donation back (its own wait edge goes to
/// `previous_hop`), and give the owner the best waiter's priority.
fn pi_boost_step_locked(
    b: &mut FutexBucket,
    key: FutexKey,
    from: Option<ProcessId>,
    previous: Option<ProcessId>,
    previous_hop: &mut PiHop,
    resched: &mut PiReschedTargets,
) -> PiHop {
    if let Some(waiter) = from {
        let Some(entry) = b.pi_waiters.get_mut(&waiter) else {
            // It left (or owns the lock) meanwhile; whatever changed the
            // bucket refreshes it.
            return PiHop::Done;
        };
        // PI review D3-B: the waiter's live priority, read under this
        // bucket's lock (bucket -> PROCESS_TABLE -> PCB), not a snapshot
        // taken upstream: whichever of several refreshes lands here last
        // records the current value.
        match process::get_process(waiter) {
            Some(proc_arc) => entry.priority = proc_arc.lock().pi_priority(),
            None => return PiHop::Done,
        }
    }
    let owner = b.pi_owner.map(|owner| owner.pid);
    if let Some(previous) = previous.filter(|previous| owner != Some(*previous)) {
        // A removal never needs room.
        *previous_hop = set_pi_boost_locked(previous, key, None, resched);
    }
    match owner {
        Some(owner) => set_pi_boost_locked(owner, key, highest_waiter_priority(b), resched),
        None => PiHop::Done,
    }
}

/// Under a bucket lock (bucket -> PROCESS_TABLE -> PCB): set `pid`'s boost
/// for `key` without allocating, and report its wait edge.
fn set_pi_boost_locked(
    pid: ProcessId,
    key: FutexKey,
    donation: Option<PiPriority>,
    resched: &mut PiReschedTargets,
) -> PiHop {
    let Some(proc_arc) = process::get_process(pid) else {
        return PiHop::Done;
    };
    let mut proc = proc_arc.lock();
    if donation.is_some() && pi_boost_room_needed(&proc, key) > 0 {
        return PiHop::NeedsRoom(pid);
    }
    // Room was checked above, so this cannot fail or allocate.
    // Propagate remote settlement kick obligations even when effective priority
    // did not change (A6-MAJOR-06).
    let (changed, kick_cpu) = proc
        .try_update_pi_boost_with_kick(key, donation)
        .unwrap_or((false, None));
    if changed {
        resched.push(pid);
    }
    if let Some(cpu) = kick_cpu {
        resched.push_kick_cpu(cpu);
    }
    match proc.get_waiting_on_futex() {
        Some(next) if next != key => PiHop::Next {
            waiter: pid,
            key: next,
        },
        _ => PiHop::Done,
    }
}

/// Entries `try_update_pi_boost(key, Some(_))` would have to add room for:
/// none for a replacement or for the insertion that consumes `key`'s
/// reservation, else one plus the slot it keeps for another key's
/// reservation (its `try_reserve`), minus the room already there.
fn pi_boost_room_needed(proc: &process::Process, key: FutexKey) -> usize {
    if proc.pi_boosts.contains_key(&key) {
        return 0;
    }
    let wanted = if proc.pi_boost_reservation == Some(key) {
        1
    } else {
        1 + usize::from(proc.pi_boost_reservation.is_some())
    };
    let spare = proc
        .pi_boosts
        .capacity()
        .saturating_sub(proc.pi_boosts.len());
    wanted.saturating_sub(spare)
}

/// Reserve the boost room `pid` lacks for `key`, under its PCB lock and
/// no futex lock. False when memory is short or the task is gone.
fn reserve_pi_boost_room(pid: ProcessId, key: FutexKey) -> bool {
    let Some(proc_arc) = process::get_process(pid) else {
        return false;
    };
    let mut proc = proc_arc.lock();
    let wanted = if proc.pi_boosts.contains_key(&key) {
        0
    } else if proc.pi_boost_reservation == Some(key) {
        1
    } else {
        1 + usize::from(proc.pi_boost_reservation.is_some())
    };
    proc.pi_boosts.try_reserve(wanted).is_ok()
}

/// Drop `pid`'s donation for `key` once it released that PI futex with
/// no kernel state left. A removal never allocates.
fn drop_pi_boost(pid: ProcessId, key: FutexKey) {
    let (changed, kick_cpu) = process::get_process(pid)
        .and_then(|proc_arc| {
            proc_arc
                .lock()
                .try_update_pi_boost_with_kick(key, None)
                .ok()
        })
        .unwrap_or((false, None));
    if let Some(cpu) = kick_cpu {
        if cpu < 64 {
            process::notify_cpuset_kick_cpus(1u64 << cpu);
        }
    }
    if changed {
        kernel_core::scheduler_hook::notify_sched_param_changed(pid);
        request_resched_from_irq();
    }
}

/// Executable priority-inheritance verification probe.
///
/// Exercises the live futex PI priority-inheritance engine (`select_top_pi_waiter`,
/// `refresh_pi_boosts`, `walk_pi_chain`, `pi_boost_step`, and `drop_pi_boost`)
/// against real `ProcessArc` PCBs registered in `PROCESS_TABLE` and real
/// `FutexBucketRef` buckets in `FUTEX_TABLE`, then tears down all test state
/// cleanly with zero residual buckets or process-table entries.
pub fn run_pi_priority_inheritance_self_test() -> Result<(), &'static str> {
    const TEST_SPACE: usize = 0x1900_9900;
    let key_a: FutexKey = (TEST_SPACE, 0x2000);
    let key_b: FutexKey = (TEST_SPACE, 0x2004);
    let buckets_before = active_futex_count();

    // 1. Within RT, select lowest numeric priority, then oldest seq.
    let mut waiters: AdmittedMap<ProcessId, PiWaiter> = AdmittedMap::new(HeapClass::Futex);
    waiters
        .try_insert(
            101,
            PiWaiter {
                origin: key_a,
                seq: 1,
                tid: 101,
                priority: PiPriority::new(SchedClass::RealTime, 60),
            },
        )
        .map_err(|_| "pi_waiters insert 101 failed")?;
    waiters
        .try_insert(
            102,
            PiWaiter {
                origin: key_a,
                seq: 3,
                tid: 102,
                priority: PiPriority::new(SchedClass::RealTime, 20),
            },
        )
        .map_err(|_| "pi_waiters insert 102 failed")?;
    waiters
        .try_insert(
            103,
            PiWaiter {
                origin: key_a,
                seq: 2,
                tid: 103,
                priority: PiPriority::new(SchedClass::RealTime, 20),
            },
        )
        .map_err(|_| "pi_waiters insert 103 failed")?;
    let best = select_top_pi_waiter(&waiters).ok_or("select_top_pi_waiter returned None")?;
    if best.0 != 103 || best.1.priority.priority() != 20 {
        return Err("select_top_pi_waiter did not pick highest priority with oldest seq");
    }
    waiters.remove(&103);
    let next = select_top_pi_waiter(&waiters).ok_or("select_top_pi_waiter returned None")?;
    if next.0 != 102 || next.1.priority.priority() != 20 {
        return Err("select_top_pi_waiter did not advance to next waiter of priority 20");
    }
    waiters.remove(&102);
    let last = select_top_pi_waiter(&waiters).ok_or("select_top_pi_waiter returned None")?;
    if last.0 != 101 || last.1.priority.priority() != 60 {
        return Err("select_top_pi_waiter did not fall back to priority 60");
    }
    drop(waiters);

    // 2. Register two real PCBs in PROCESS_TABLE (`owner` at base prio 120 and
    //    `mid` at base prio 50) and two live buckets in FUTEX_TABLE to drive
    //    `refresh_pi_boosts`, transitive `walk_pi_chain`, waiter relaxation,
    //    `previous` owner handoff, and `drop_pi_boost` end-to-end.
    struct PiSelfTestGuard {
        pids: [Option<ProcessId>; 2],
        buckets: [Option<(FutexKey, FutexBucketRef)>; 2],
    }

    impl Drop for PiSelfTestGuard {
        fn drop(&mut self) {
            for slot in &mut self.buckets {
                if let Some((key, bucket)) = slot.take() {
                    let retired = {
                        let mut b = bucket.lock();
                        b.set_pi_owner(None);
                        while let Some((pid, _)) = select_top_pi_waiter(&b.pi_waiters) {
                            b.pi_waiters.remove_retaining_capacity(&pid);
                        }
                        b.pi_waiters.take_empty_capacity()
                    };
                    drop(retired);
                    cleanup_empty_bucket(key, &bucket);
                    drop(bucket);
                }
            }
            let mut removed: [Option<process::ProcessArc>; 2] = [None, None];
            let retired_table = {
                let mut table = process::PROCESS_TABLE.lock();
                for (i, pid_slot) in self.pids.iter_mut().enumerate() {
                    if let Some(pid) = pid_slot.take() {
                        if let Some(entry) = table.get_mut(pid) {
                            removed[i] = entry.take();
                        }
                    }
                }
                if table.iter().all(Option::is_none) {
                    table.clear_retaining_capacity();
                    table.take_empty_capacity()
                } else {
                    None
                }
            };
            drop(retired_table);
            drop(removed);
        }
    }

    // Enforce boot-only execution before touching PROCESS_TABLE so a live
    // debug-shell invocation can never collide with an in-flight fork holding
    // NEXT_PID_HINT while its selected PROCESS_TABLE slot is still empty.
    if process::current_pid().is_some() {
        return Err("futex PI self-test requires boot-only context (current_pid is active)");
    }

    let mut guard = PiSelfTestGuard {
        pids: [None, None],
        buckets: [None, None],
    };

    const PID_OWNER: ProcessId = 1;
    const PID_MID: ProcessId = 2;
    let owner_arc = process::Process::try_new_pcb(
        PID_OWNER,
        0,
        process::ProcessNameSnapshot::from_parts("pi_owner", ""),
        120,
    )
    .map_err(|_| "try_new_pcb(owner) failed")?;
    let mid_arc = process::Process::try_new_pcb(
        PID_MID,
        0,
        process::ProcessNameSnapshot::from_parts("pi_mid", ""),
        50,
    )
    .map_err(|_| "try_new_pcb(mid) failed")?;

    let target_len = PID_MID + 1;
    let prepared = mm::PreparedAdmittedVecCapacity::<Option<process::ProcessArc>>::try_new(
        HeapClass::CoreProcess,
        target_len,
    )
    .map_err(|_| "prepare PROCESS_TABLE capacity failed")?;
    let retired_grow = {
        let mut table = process::PROCESS_TABLE.lock();
        if process::current_pid().is_some() || !table.iter().all(Option::is_none) {
            drop(table);
            drop(prepared);
            return Err("futex PI self-test requires boot-only empty PROCESS_TABLE");
        }
        let retired = if table.capacity() < target_len {
            Some(
                table
                    .install_prepared_deferred(prepared)
                    .map_err(|_| "install_prepared_deferred(PROCESS_TABLE) failed")?,
            )
        } else {
            drop(prepared);
            None
        };
        while table.len() < target_len {
            table
                .push_reserved(None)
                .map_err(|_| "PROCESS_TABLE push_reserved failed")?;
        }
        table[PID_OWNER] = Some(owner_arc.clone());
        table[PID_MID] = Some(mid_arc.clone());
        guard.pids = [Some(PID_OWNER), Some(PID_MID)];
        retired
    };
    drop(retired_grow);
    let (pid_owner, pid_mid) = (PID_OWNER, PID_MID);

    let permit =
        FutexPreparePermit::try_acquire(TEST_SPACE).map_err(|_| "FutexPreparePermit failed")?;
    let bucket_a = get_or_create_live_bucket(key_a, &permit, None)
        .map_err(|_| "get_or_create_live_bucket(key_a) failed")?;
    guard.buckets[0] = Some((key_a, bucket_a.clone()));
    let bucket_b = get_or_create_live_bucket(key_b, &permit, None)
        .map_err(|_| "get_or_create_live_bucket(key_b) failed")?;
    guard.buckets[1] = Some((key_b, bucket_b.clone()));
    drop(permit);

    // Verify initial base priorities.
    if owner_arc.lock().effective_priority() != 120 || mid_arc.lock().effective_priority() != 50 {
        return Err("initial PCB base priorities mismatch");
    }

    // 2a. A legacy Fair priority of 50 must never give an ordinary owner RT service.
    {
        let mut b = bucket_a.lock();
        b.set_pi_owner(Some(PiOwner {
            pid: pid_owner,
            tid: pid_owner as u32,
            fixup: false,
        }));
        let seq = b.next_pi_seq();
        let priority = mid_arc.lock().pi_priority();
        b.pi_waiters
            .try_insert(
                pid_mid,
                PiWaiter {
                    origin: key_a,
                    seq,
                    tid: pid_mid as u32,
                    priority,
                },
            )
            .map_err(|_| "insert mid into bucket_a failed")?;
    }
    mid_arc.lock().set_waiting_on_futex(Some(key_a));
    refresh_pi_boosts(key_a, &bucket_a, None);
    {
        let o = owner_arc.lock();
        if o.sched_class() != SchedClass::Fair || o.effective_priority() != 100 {
            return Err("legacy Fair donor escaped the Fair priority range");
        }
    }

    // 2b. Transitive 2-hop PI chain: high-priority waiter (15) waits on bucket_b
    //     owned by mid -> walk_pi_chain must propagate 15 through bucket_a to owner.
    const HIGH_WAITER: ProcessId = 999;
    {
        let mut b = bucket_b.lock();
        b.set_pi_owner(Some(PiOwner {
            pid: pid_mid,
            tid: pid_mid as u32,
            fixup: false,
        }));
        let seq = b.next_pi_seq();
        b.pi_waiters
            .try_insert(
                HIGH_WAITER,
                PiWaiter {
                    origin: key_b,
                    seq,
                    tid: HIGH_WAITER as u32,
                    priority: PiPriority::new(SchedClass::RealTime, 15),
                },
            )
            .map_err(|_| "insert HIGH_WAITER into bucket_b failed")?;
    }
    refresh_pi_boosts(key_b, &bucket_b, None);
    {
        let m = mid_arc.lock();
        let o = owner_arc.lock();
        if m.effective_priority() != 15 || m.sched_class() != SchedClass::RealTime {
            return Err("refresh_pi_boosts did not boost mid to high waiter priority 15");
        }
        if o.effective_priority() != 15 || o.sched_class() != SchedClass::RealTime {
            return Err("walk_pi_chain did not transitively boost owner to priority 15");
        }
    }

    // 2c. Partial relaxation: add direct waiter (prio 30) on bucket_a, remove
    //     HIGH_WAITER from bucket_b, refresh bucket_b -> mid relaxes to 50,
    //     owner relaxes to 30 (retaining bucket_a's remaining waiter donation).
    const MED_WAITER: ProcessId = 998;
    {
        let mut ba = bucket_a.lock();
        let seq = ba.next_pi_seq();
        ba.pi_waiters
            .try_insert(
                MED_WAITER,
                PiWaiter {
                    origin: key_a,
                    seq,
                    tid: MED_WAITER as u32,
                    priority: PiPriority::new(SchedClass::RealTime, 30),
                },
            )
            .map_err(|_| "insert MED_WAITER into bucket_a failed")?;
    }
    {
        let mut bb = bucket_b.lock();
        bb.pi_waiters.remove_retaining_capacity(&HIGH_WAITER);
    }
    refresh_pi_boosts(key_b, &bucket_b, None);
    {
        let m = mid_arc.lock();
        let o = owner_arc.lock();
        if m.effective_priority() != 50 || m.sched_class() != SchedClass::Fair {
            return Err("refresh_pi_boosts did not relax mid to base priority 50");
        }
        if o.effective_priority() != 30 || o.dynamic_priority != 30 {
            return Err("walk_pi_chain did not relax owner to remaining waiter priority 30");
        }
    }

    // 2d. Ownership handoff (`previous = Some(pid_owner)`): mid takes bucket_a
    //     while MED_WAITER (30) still waits -> owner returns to base 120, mid
    //     inherits 30 from MED_WAITER.
    mid_arc.lock().set_waiting_on_futex(None);
    {
        let mut ba = bucket_a.lock();
        ba.pi_waiters.remove_retaining_capacity(&pid_mid);
        ba.set_pi_owner(Some(PiOwner {
            pid: pid_mid,
            tid: pid_mid as u32,
            fixup: false,
        }));
    }
    refresh_pi_boosts(key_a, &bucket_a, Some(pid_owner));
    {
        let o = owner_arc.lock();
        let m = mid_arc.lock();
        if o.effective_priority() != 120 || o.sched_class() != SchedClass::Fair {
            return Err("previous-owner handoff did not restore owner base priority 120");
        }
        if m.effective_priority() != 30 || m.dynamic_priority != 30 {
            return Err("new owner mid did not inherit MED_WAITER priority 30 on handoff");
        }
        if !o.pi_boosts.is_empty() {
            return Err("previous owner still holds stale PI boost entry after handoff");
        }
    }

    // 2e. Final unlock via `drop_pi_boost`: mid restores cleanly to base 50.
    {
        let mut ba = bucket_a.lock();
        ba.pi_waiters.remove_retaining_capacity(&MED_WAITER);
        ba.set_pi_owner(None);
    }
    drop_pi_boost(pid_mid, key_a);
    {
        let m = mid_arc.lock();
        if m.effective_priority() != 50 || m.sched_class() != SchedClass::Fair {
            return Err("drop_pi_boost did not restore mid base priority 50");
        }
        if !m.pi_boosts.is_empty() || m.pi_boost_reservation.is_some() {
            return Err("mid PI boost table or reservation not empty after drop_pi_boost");
        }
    }

    drop(owner_arc);
    drop(mid_arc);
    drop(bucket_a);
    drop(bucket_b);
    drop(guard);

    if active_futex_count() != buckets_before {
        return Err("PI self-test leaked an entry in FUTEX_TABLE");
    }
    Ok(())
}

/// executable probe for the robust-futex exit contract.  The probe is
/// deliberately pure and allocation-free so it can run during the hosted and
/// boot integration suites without manufacturing a live user address space.
/// Hardware-backed fault recovery is exercised by the exception-table helpers;
/// these assertions pin the ABI transition, checked offset arithmetic, bounds,
/// namespace-local TID choice, and the full-PID PI cycle budget.
pub fn run_robust_futex_self_test() {
    const WAITERS: u32 = 0x8000_0000;
    let old = 7u32 | WAITERS;
    let updated = robust_owner_transition(old, [7, 0])
        .expect("R188-U34: matching namespace-local owner must transition");
    assert_eq!(updated & FUTEX_TID_MASK, 0);
    assert_eq!(updated & FUTEX_OWNER_DIED, FUTEX_OWNER_DIED);
    assert_eq!(updated & WAITERS, WAITERS);
    assert!(
        robust_owner_transition(100, [7, 0]).is_none(),
        "R188-U34: a foreign namespace-local TID must not be marked dead"
    );
    assert!(
        robust_owner_transition(7 | FUTEX_OWNER_DIED, [7, 0]).is_none(),
        "R188-U34: an already-dead word must not be woken twice"
    );

    assert_eq!(robust_futex_address(0x2000, -0x20), Some(0x1fe0));
    assert_eq!(robust_futex_address(0x2000, 0x20), Some(0x2020));
    assert!(robust_futex_address(0x10, i64::MIN).is_none());
    assert!(robust_futex_address(usize::MAX, 1).is_none());

    assert!(robust_user_range(
        kernel_core::usercopy::MMAP_MIN_ADDR,
        size_of::<u32>(),
        align_of::<u32>()
    ));
    assert!(!robust_user_range(
        kernel_core::usercopy::MMAP_MIN_ADDR + 1,
        size_of::<u32>(),
        align_of::<u32>()
    ));
    assert!(!robust_user_range(
        kernel_core::usercopy::USER_SPACE_TOP - 2,
        size_of::<u32>(),
        align_of::<u32>()
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;

    fn new_test_bucket() -> FutexBucketRef {
        let queue =
            try_new_futex_arc(WaitQueue::new(HeapClass::Futex)).expect("RF180-47 test queue");
        try_new_futex_arc(Mutex::new(FutexBucket::new(queue, None))).expect("RF180-47 test bucket")
    }

    fn cleanup_global_test_bucket(key: FutexKey) {
        if let Some(bucket) = lookup_bucket(key) {
            cleanup_empty_bucket(key, &bucket);
        }
    }

    #[test]
    fn robust_owner_transition_preserves_waiters_and_sets_owner_died() {
        let owner = 0x1234u32;
        // Only bits 30/31 are outside the owner-TID field.  Bit 29 is part
        // of the low-30-bit TID and would (correctly) make this a foreign
        // owner rather than an auxiliary flag.
        let old = owner | 0x8000_0000;
        let updated = robust_owner_transition(old, [owner, 0]).expect("owner must match");

        assert_eq!(updated & FUTEX_TID_MASK, 0, "owner TID is cleared");
        assert_ne!(updated & FUTEX_OWNER_DIED, 0, "OWNER_DIED is set");
        assert_eq!(
            updated & !(FUTEX_TID_MASK | FUTEX_OWNER_DIED),
            old & !(FUTEX_TID_MASK | FUTEX_OWNER_DIED),
            "non-owner bits other than OWNER_DIED, including FUTEX_WAITERS, are preserved"
        );
    }

    #[test]
    fn robust_owner_transition_rejects_foreign_or_empty_owner() {
        assert!(robust_owner_transition(0, [7, 0]).is_none());
        assert!(robust_owner_transition(8, [7, 0]).is_none());
        assert!(robust_owner_transition(FUTEX_OWNER_DIED, [7, 0]).is_none());
        assert!(robust_owner_transition(7 | FUTEX_OWNER_DIED, [7, 0]).is_none());
    }

    #[test]
    fn robust_futex_address_uses_checked_signed_offset() {
        assert_eq!(robust_futex_address(0x2000, 0x20), Some(0x2020));
        assert_eq!(robust_futex_address(0x2000, -0x20), Some(0x1fe0));
        assert_eq!(robust_futex_address(usize::MAX, 1), None);
        assert_eq!(robust_futex_address(0x10, -0x20), None);
        assert_eq!(robust_futex_address(0x2000, i64::MIN), None);
    }

    #[test]
    fn robust_walk_limit_is_bounded_by_metadata_budget() {
        let expected = MAX_ROBUST_LIST_ENTRIES.min(MAX_FUTEX_BUCKETS_PER_SPACE);
        assert!(expected > 0);
        assert!(expected <= MAX_ROBUST_LIST_ENTRIES);
        assert!(expected <= MAX_FUTEX_BUCKETS_PER_SPACE);
        assert!(expected.saturating_sub(1) < expected);
    }

    #[test]
    fn pi_owner_cycle_bitmap_covers_every_admitted_pid() {
        assert!(PI_VISITED_WORDS * 64 > process::PID_MAX);
        let last = process::PID_MAX;
        assert_eq!(last / 64, PI_VISITED_WORDS - 1);
        assert!(last % 64 < 64);
    }

    #[test]
    fn futex_live_bucket_retry_exhaustion_fails_closed() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        let bucket = new_test_bucket();
        bucket.lock().unlinked = true;
        let calls = Cell::new(0usize);

        assert!(matches!(
            get_live_bucket_with(|| {
                calls.set(calls.get() + 1);
                Ok(Arc::clone(&bucket))
            }),
            Err(FutexError::TooManyBuckets)
        ));
        assert_eq!(calls.get(), FUTEX_REVALIDATE_RETRIES);
        drop(bucket);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_bucket_waiter_limit_is_fail_closed() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        let bucket = new_test_bucket();
        {
            let mut bucket = bucket.lock();
            bucket.waiter_count = MAX_FUTEX_WAITERS_PER_BUCKET - 1;
            assert!(reserve_bucket_waiter(&mut bucket).is_ok());
            assert_eq!(bucket.waiter_count, MAX_FUTEX_WAITERS_PER_BUCKET);
            assert!(matches!(
                reserve_bucket_waiter(&mut bucket),
                Err(FutexError::TooManyBuckets)
            ));
            assert_eq!(bucket.waiter_count, MAX_FUTEX_WAITERS_PER_BUCKET);
        }
        drop(bucket);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_same_tgid_prepublication_is_serialized_and_retryable() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let tgid = 0x1804_7047;
        let permit = FutexPreparePermit::try_acquire(tgid)
            .expect("RF180-47 first same-TGID preparation permit");
        let unrelated = FutexPreparePermit::try_acquire(tgid + 1)
            .expect("RF180-47 unrelated TGIDs must not alias preparation gates");
        assert!(matches!(
            FutexPreparePermit::try_acquire(tgid),
            Err(FutexError::TooManyBuckets)
        ));
        drop(unrelated);
        drop(permit);
        drop(
            FutexPreparePermit::try_acquire(tgid)
                .expect("RF180-47 released preparation permit must be reusable"),
        );
    }

    #[test]
    fn futex_sibling_gate_wait_is_bounded_and_full_registry_fails_fast() {
        use alloc::vec::Vec;

        let _serial = crate::HEAP_TEST_LOCK.lock();
        let tgid = 0x0005_4004;

        // Free gate: claimed on the first attempt.
        drop(FutexPreparePermit::acquire(tgid).expect("G4 free gate"));

        // A sibling that never releases (no scheduler in the host harness)
        // must end in a bounded resource error, not a hang.
        let sibling = FutexPreparePermit::try_acquire(tgid).expect("G4 sibling permit");
        assert!(matches!(
            FutexPreparePermit::acquire(tgid),
            Err(FutexError::TooManyBuckets)
        ));
        drop(sibling);
        drop(FutexPreparePermit::acquire(tgid).expect("G4 gate after sibling release"));

        // Every gate held by other TGIDs: no point waiting.
        let mut held = Vec::new();
        held.try_reserve_exact(FUTEX_PREPARE_GATE_COUNT)
            .expect("G4 permit ledger");
        for index in 0..FUTEX_PREPARE_GATE_COUNT {
            held.push(
                FutexPreparePermit::try_acquire(0x0006_0000 + index as ProcessId)
                    .expect("G4 fill gate registry"),
            );
        }
        assert!(matches!(
            FutexPreparePermit::try_claim(tgid),
            FutexGateClaim::RegistryFull
        ));
        assert!(matches!(
            FutexPreparePermit::acquire(tgid),
            Err(FutexError::TooManyBuckets)
        ));
        drop(held);
        drop(FutexPreparePermit::acquire(tgid).expect("G4 gate after registry drains"));
    }

    #[test]
    fn futex_arc_charges_release_only_after_final_weak() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);

        let queue =
            try_new_futex_arc(WaitQueue::new(HeapClass::Futex)).expect("RF180-47 charged queue");
        let queue_allocator = *Arc::allocator(&queue);
        let queue_weak: FutexWeak<WaitQueue> = Arc::downgrade(&queue);
        let bucket = try_new_futex_arc(Mutex::new(FutexBucket::new(queue, None)))
            .expect("RF180-47 charged bucket");
        let bucket_allocator = *Arc::allocator(&bucket);
        let bucket_weak: FutexWeak<Mutex<FutexBucket>> = Arc::downgrade(&bucket);

        drop(bucket);
        assert!(bucket_allocator.charge_is_live_for_test());
        assert!(queue_allocator.charge_is_live_for_test());

        drop(bucket_weak);
        assert!(!bucket_allocator.charge_is_live_for_test());
        assert!(queue_allocator.charge_is_live_for_test());

        drop(queue_weak);
        assert!(!queue_allocator.charge_is_live_for_test());
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_arc_allocation_failure_rolls_back_charge_and_slot() {
        struct ResetFault;
        impl Drop for ResetFault {
            fn drop(&mut self) {
                FAIL_NEXT_FUTEX_ARC_ALLOCATION.store(false, Ordering::Release);
                FAIL_NEXT_FUTEX_GLOBAL_ALLOCATION.store(false, Ordering::Release);
            }
        }

        let _serial = crate::HEAP_TEST_LOCK.lock();
        let _reset = ResetFault;
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);

        FAIL_NEXT_FUTEX_ARC_ALLOCATION.store(true, Ordering::Release);
        assert!(matches!(
            try_new_futex_arc(WaitQueue::new(HeapClass::Futex)),
            Err(FutexError::TooManyBuckets)
        ));
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);

        FAIL_NEXT_FUTEX_GLOBAL_ALLOCATION.store(true, Ordering::Release);
        assert!(matches!(
            try_new_futex_arc(WaitQueue::new(HeapClass::Futex)),
            Err(FutexError::TooManyBuckets)
        ));
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);

        let queue = try_new_futex_arc(WaitQueue::new(HeapClass::Futex))
            .expect("RF180-47 bucket-failure queue");
        FAIL_NEXT_FUTEX_ARC_ALLOCATION.store(true, Ordering::Release);
        assert!(matches!(
            try_new_futex_arc(Mutex::new(FutexBucket::new(queue, None))),
            Err(FutexError::TooManyBuckets)
        ));
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_named_class_exhaustion_rejects_all_physical_owners() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        assert_eq!(
            crate::sync::timed_waiter_heap_class_for_test(),
            HeapClass::Futex
        );
        let remaining = before
            .capacity_bytes
            .checked_sub(before.committed_bytes + before.reserved_bytes)
            .expect("RF180-47 futex class snapshot overflow");
        let reservation = try_reserve_heap(HeapClass::Futex, remaining)
            .expect("RF180-47 fill exact remaining futex class capacity");
        assert!(matches!(
            try_new_futex_arc(WaitQueue::new(HeapClass::Futex)),
            Err(FutexError::TooManyBuckets)
        ));
        assert!(
            PreparedAdmittedMapCapacity::<FutexKey, FutexBucketRef>::try_new(HeapClass::Futex, 1)
                .is_err()
        );
        drop(reservation);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_per_tgid_bucket_cap_is_enforced() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        let tgid = 0x1804_7000;

        for index in 0..MAX_FUTEX_BUCKETS_PER_SPACE {
            let key = (tgid, 0x1000 + index);
            drop(get_or_create_bucket(key).expect("RF180-47 admitted TGID bucket"));
        }

        let rejected_key = (tgid, 0x2000 + MAX_FUTEX_BUCKETS_PER_SPACE);
        assert!(matches!(
            get_or_create_bucket(rejected_key),
            Err(FutexError::TooManyBuckets)
        ));
        for index in 0..MAX_FUTEX_BUCKETS_PER_SPACE {
            cleanup_global_test_bucket((tgid, 0x1000 + index));
        }
        assert_eq!(active_futex_count(), 0);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_uid_slots_span_spaces_and_return_at_unlink() {
        use mm::heap_admission::{set_current_owner, FutexBucketSlot, HeapOwner};
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        let limit = runtime_max_futex_buckets_per_uid();
        assert_eq!(
            limit + runtime_max_futex_buckets_per_space(),
            runtime_max_futex_buckets_global()
        );
        let owner = HeapOwner::try_new_for_uid(54151).unwrap();
        let sibling = HeapOwner::try_new_for_uid(54151).unwrap();
        set_current_owner(Some(owner.clone()));
        // Leave two slots for table publication without filling the byte
        // ledger. The holders model other spaces of this same host UID.
        let mut held = Vec::new();
        held.try_reserve_exact(limit - 2).unwrap();
        for _ in 0..limit - 2 {
            held.push(FutexBucketSlot::try_reserve(limit).unwrap());
        }
        let a = (0x1804_7120, 0x1000);
        let b = (0x1804_7121, 0x1000);
        let c = (0x1804_7122, 0x1000);
        let d = (0x1804_7123, 0x1000);
        let stale = get_or_create_bucket(a).unwrap();
        set_current_owner(Some(sibling.clone()));
        drop(get_or_create_bucket(b).unwrap());
        assert!(matches!(
            get_or_create_bucket(c),
            Err(FutexError::TooManyBuckets)
        ));
        assert!(Arc::ptr_eq(&stale, &get_or_create_bucket(a).unwrap()));
        // Rebinding the creator moves byte charges, not published slots.
        // A lookup under the new UID must still reuse the original bucket.
        owner.try_rebind_host_uid(54152).unwrap();
        assert!(FutexBucketSlot::try_reserve(limit).is_none());
        set_current_owner(Some(owner));
        assert!(Arc::ptr_eq(&stale, &get_or_create_bucket(a).unwrap()));
        drop(get_or_create_bucket(d).unwrap());
        cleanup_global_test_bucket(a);
        assert!(stale.lock().unlinked);
        set_current_owner(Some(sibling));
        drop(get_or_create_bucket(c).unwrap());
        assert!(FutexBucketSlot::try_reserve(limit).is_none());
        assert_eq!(futex_drop_space(b.0), 0);
        // Allocation failure must also return the candidate slot.
        FAIL_NEXT_FUTEX_ARC_ALLOCATION.store(true, Ordering::Release);
        assert!(matches!(
            get_or_create_bucket(b),
            Err(FutexError::TooManyBuckets)
        ));
        drop(get_or_create_bucket(b).unwrap());
        set_current_owner(None);
        drop(held);
        drop(stale);
        for key in [b, c, d] {
            cleanup_global_test_bucket(key);
        }
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_global_bucket_cap_is_enforced_and_reclaimed() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        let base_tgid = 0x1804_8000;

        for index in 0..MAX_FUTEX_BUCKETS_GLOBAL {
            let group = index / MAX_FUTEX_BUCKETS_PER_SPACE;
            let slot = index % MAX_FUTEX_BUCKETS_PER_SPACE;
            let key = (base_tgid + group, 0x1000 + slot);
            // Exercise the distinct global ceiling with independent UIDs.
            if slot == 0 {
                mm::heap_admission::set_current_owner(Some(
                    mm::heap_admission::HeapOwner::try_new_for_uid(54000 + group as u32).unwrap(),
                ));
            }
            drop(get_or_create_bucket(key).expect("RF180-47 admitted global bucket"));
        }

        mm::heap_admission::set_current_owner(None);
        let rejected_group = MAX_FUTEX_BUCKETS_GLOBAL / MAX_FUTEX_BUCKETS_PER_SPACE + 1;
        assert!(matches!(
            get_or_create_bucket((base_tgid + rejected_group, 0x4000)),
            Err(FutexError::TooManyBuckets)
        ));
        for index in 0..MAX_FUTEX_BUCKETS_GLOBAL {
            let group = index / MAX_FUTEX_BUCKETS_PER_SPACE;
            let slot = index % MAX_FUTEX_BUCKETS_PER_SPACE;
            cleanup_global_test_bucket((base_tgid + group, 0x1000 + slot));
        }
        assert_eq!(active_futex_count(), 0);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_pi_waiter_backing_retires_after_bucket_unlock() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        let bucket = new_test_bucket();

        // Publication installs backing prepared outside the lock.
        let mut prepared = prepare_pi_waiter_growth(0, 0, 1).expect("RF180-47 PI waiter backing");
        let mut installed = None;
        let waiter = pi_waiter((0x1, 0x4000), 0, 7);
        {
            let mut bucket = bucket.lock();
            assert!(ensure_pi_waiter_capacity(
                &mut bucket.pi_waiters,
                1,
                &mut prepared,
                &mut installed
            ));
            assert!(insert_pi_waiter_locked(
                &mut bucket.pi_waiters,
                0x47,
                waiter
            ));
        }
        drop(installed);
        drop(prepared);
        let with_backing = mm::heap_class_snapshot(HeapClass::Futex);
        let retired = {
            let mut bucket = bucket.lock();
            let (removed, retired) = remove_pi_waiter_locked(&mut bucket, 0x47);
            assert_eq!(removed, Some(waiter));
            retired.expect("RF180-47 empty PI backing retirement")
        };
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::Futex),
            with_backing,
            "retired backing must remain charged until its out-of-lock drop"
        );
        drop(retired);
        drop(bucket);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_table_publish_race_retires_loser_outside_lock() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        let active_before = active_futex_count();
        let table = Mutex::new(AdmittedMap::new(HeapClass::Futex));
        let key: FutexKey = (0x1804, 0x0047);

        let mut winner = Some(new_test_bucket());
        let mut winner_backing = prepare_futex_map_growth::<FutexKey, FutexBucketRef>(0, 0)
            .expect("RF180-47 winner table backing");
        let mut winner_retired = None;
        let published = match publish_futex_bucket_candidate(
            &table,
            key,
            &mut winner,
            &mut winner_backing,
            &mut winner_retired,
        ) {
            FutexBucketPublish::Ready(bucket) => bucket,
            FutexBucketPublish::RetryCapacity | FutexBucketPublish::Limit => {
                panic!("RF180-47 winner publish failed")
            }
        };
        drop(winner_retired);
        drop(winner_backing);
        let published_allocator = *Arc::allocator(&published);
        let winner_only = mm::heap_class_snapshot(HeapClass::Futex);

        let mut loser = Some(new_test_bucket());
        let replacement_target = table
            .lock()
            .capacity()
            .checked_add(8)
            .expect("RF180-47 test table target");
        let mut loser_backing = Some(
            PreparedAdmittedMapCapacity::try_new(HeapClass::Futex, replacement_target)
                .expect("RF180-47 loser table backing"),
        );
        let mut loser_retired = None;
        let observed = match publish_futex_bucket_candidate(
            &table,
            key,
            &mut loser,
            &mut loser_backing,
            &mut loser_retired,
        ) {
            FutexBucketPublish::Ready(bucket) => bucket,
            FutexBucketPublish::RetryCapacity | FutexBucketPublish::Limit => {
                panic!("RF180-47 existing winner was not observed")
            }
        };
        assert!(loser.is_some());
        assert!(loser_backing.is_some());
        assert!(loser_retired.is_none());
        drop(observed);
        drop(loser);
        drop(loser_backing);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), winner_only);

        let (removed, retired) = {
            let mut table = table.lock();
            let removed = table.remove_retaining_capacity(&key);
            let retired = table.take_empty_capacity();
            (removed, retired)
        };
        drop(retired);
        drop(removed);
        assert!(
            published_allocator.charge_is_live_for_test(),
            "table unlink must not release a stale strong owner's Arc charge"
        );
        drop(published);
        assert_eq!(active_futex_count(), active_before);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    // ------------------------------------------------------------------
    // futex parity. Each test uses its own PID range: the wake marks
    // are global and the hosted harness runs tests in parallel.
    // ------------------------------------------------------------------

    fn record(origin: FutexKey, pid: u32, bitset: u32) -> FutexWaiterRecord {
        FutexWaiterRecord::plain(origin, pid, bitset)
    }

    /// Queue `records` on a bucket the way publication does, with fresh
    /// marks and one physical attachment each.
    fn queue_records(bucket: &mut FutexBucket, records: &[FutexWaiterRecord]) {
        bucket
            .waiters
            .try_reserve_exact(records.len())
            .expect("GAP-5 futex test record backing");
        for &entry in records {
            clear_wake_mark(entry.pid() as ProcessId);
            bucket
                .waiters
                .push_back_reserved(entry)
                .expect("GAP-5 futex test record capacity");
        }
    }

    /// Empty a test bucket so its drop releases every charge.
    fn drain_test_bucket(bucket: &FutexBucketRef) {
        let retired = {
            let mut bucket = bucket.lock();
            bucket.waiter_count = 0;
            bucket.waiters.clear_retaining_capacity();
            bucket.waiters.take_empty_capacity()
        };
        drop(retired);
    }

    #[test]
    fn futex_parity_bitset_wake_takes_only_intersecting_waiters() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        const HOME: FutexKey = (1, 0x5000);
        // The sleepers were requeued here from ORIGIN, so every wake is
        // deferred: a hosted test cannot run the in-place wake, whose
        // `WaitQueue::wake_specific` disables interrupts.
        const ORIGIN: FutexKey = (1, 0x4000);
        let pids = [0x7101u32, 0x7102, 0x7103, 0x7104];
        let bucket = new_test_bucket();
        {
            let mut b = bucket.lock();
            queue_records(
                &mut b,
                &[
                    record(ORIGIN, pids[0], 0x1),
                    record(ORIGIN, pids[1], 0x2),
                    record(ORIGIN, pids[2], 0x6),
                    record(ORIGIN, pids[3], 0x8),
                ],
            );
            let mut deferred = FutexDeferredWakes::new();

            // FUTEX_WAKE_BITSET 0x2 wakes the second and third waiters only.
            assert_eq!(
                take_waiters_locked(&mut b, HOME, usize::MAX, 0x2, &mut deferred),
                2
            );
            assert_eq!(b.waiters.len(), 2);
            assert_eq!(b.waiters[0], record(ORIGIN, pids[0], 0x1));
            assert_eq!(b.waiters[1], record(ORIGIN, pids[3], 0x8));
            assert!(!wake_mark_is_set(pids[0] as ProcessId));
            assert!(wake_mark_is_set(pids[1] as ProcessId));
            assert!(wake_mark_is_set(pids[2] as ProcessId));
            assert!(!wake_mark_is_set(pids[3] as ProcessId));
            // Both are readied on their origin queue, in FIFO order.
            assert_eq!(deferred.len, 2);
            assert_eq!(deferred.entries[0], (ORIGIN, pids[1]));
            assert_eq!(deferred.entries[1], (ORIGIN, pids[2]));

            // A mask that intersects nobody wakes nobody.
            assert_eq!(
                take_waiters_locked(&mut b, HOME, usize::MAX, 0x10, &mut deferred),
                0
            );
            // MATCH_ANY (plain FUTEX_WAKE) takes the oldest first, up to n.
            assert_eq!(
                take_waiters_locked(&mut b, HOME, 1, FUTEX_BITSET_MATCH_ANY, &mut deferred),
                1
            );
            assert!(wake_mark_is_set(pids[0] as ProcessId));
            assert_eq!(deferred.len, 3);
            assert_eq!(b.waiters.len(), 1);
            assert_eq!(b.waiters[0].pid(), pids[3]);
            // n == 0 takes nothing.
            assert_eq!(
                take_waiters_locked(&mut b, HOME, 0, FUTEX_BITSET_MATCH_ANY, &mut deferred),
                0
            );
            assert_eq!(b.waiters.len(), 1);
        }
        drain_test_bucket(&bucket);
        drop(bucket);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_requeue_moves_records_and_keeps_attachments() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        const SOURCE: FutexKey = (2, 0x6000);
        const TARGET: FutexKey = (3, 0x7000);
        // Sleepers on ORIGIN, requeued across distinct key spaces to SOURCE
        // earlier: every wake below is deferred and must retain the full origin
        // key `(1, 0x5800)` even after moving into space 3.
        const ORIGIN: FutexKey = (1, 0x5800);
        let pids = [0x7201u32, 0x7202, 0x7203, 0x7204, 0x7205];
        let bitsets = [0x1u32, 0x2, 0x4, 0x8, 0x10];
        let source = new_test_bucket();
        let target = new_test_bucket();
        {
            let mut s = source.lock();
            let mut t = target.lock();
            let mut queued = [record((0, 0), 0, 0); 5];
            for (index, slot) in queued.iter_mut().enumerate() {
                *slot = record(ORIGIN, pids[index], bitsets[index]);
            }
            queue_records(&mut s, &queued);
            s.waiter_count = queued.len();
            t.waiters
                .try_reserve_exact(3)
                .expect("GAP-5 futex test target backing");
            let mut deferred = FutexDeferredWakes::new();

            // CMP_REQUEUE(nr_wake = 1, nr_requeue = 3): the oldest is woken,
            // the next three move in FIFO order, the last one stays.
            assert_eq!(
                requeue_locked(&mut s, SOURCE, Some(&mut *t), 1, 3, &mut deferred),
                (1, 3)
            );
            assert!(wake_mark_is_set(pids[0] as ProcessId));
            for pid in &pids[1..] {
                assert!(
                    !wake_mark_is_set(*pid as ProcessId),
                    "a moved waiter keeps sleeping"
                );
            }
            assert_eq!(s.waiters.len(), 1);
            assert_eq!(s.waiters[0], queued[4]);
            assert_eq!(t.waiters.len(), 3);
            for index in 0..3 {
                // Moved records keep their bitset and their origin queue.
                assert_eq!(t.waiters[index], queued[index + 1]);
            }
            // Physical attachments never move: the source still pins all
            // five sleepers' queue, the target none.
            assert_eq!(s.waiter_count, 5);
            assert_eq!(t.waiter_count, 0);
            assert_eq!(deferred.len, 1);
            assert_eq!(deferred.entries[0], (ORIGIN, pids[0]));

            // A wake of the target readies a moved waiter on its origin
            // queue, after the target lock is released.
            assert_eq!(
                take_waiters_locked(&mut t, TARGET, 1, FUTEX_BITSET_MATCH_ANY, &mut deferred),
                1
            );
            assert!(wake_mark_is_set(pids[1] as ProcessId));
            assert_eq!(deferred.len, 2);
            assert_eq!(deferred.entries[1], (ORIGIN, pids[1]));
            // Bitsets still select among moved waiters.
            assert_eq!(
                take_waiters_locked(&mut t, TARGET, usize::MAX, 0x8, &mut deferred),
                1
            );
            assert!(wake_mark_is_set(pids[3] as ProcessId));
            assert!(!wake_mark_is_set(pids[2] as ProcessId));
            assert_eq!(t.waiters.len(), 1);
            assert_eq!(t.waiters[0], queued[2]);
        }
        drain_test_bucket(&source);
        drain_test_bucket(&target);
        drop(source);
        drop(target);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_requeue_revalidates_arrivals_after_preparation() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        const SOURCE: FutexKey = (0x7249, 0x6000);
        const TARGET: FutexKey = (0x7249, 0x7000);
        const PID: u32 = 0x7249;
        let source = new_test_bucket();
        let target = new_test_bucket();
        let mut deferred = FutexDeferredWakes::new();
        let mut retired = None;
        let mut prepared = None;
        // Phase 1 saw no waiters. One arrives before the table/bucket locks
        // for phase 2. There is consequently no prepared target yet.
        queue_records(
            &mut source.lock(),
            &[record((0x7249, 0x5800), PID, FUTEX_BITSET_MATCH_ANY)],
        );
        assert_eq!(
            requeue_pass(
                SOURCE,
                SOURCE.1,
                TARGET,
                &source,
                None,
                0,
                1,
                0,
                None,
                &mut prepared,
                &mut retired,
                &mut deferred
            ),
            Ok(None)
        );
        assert_eq!(source.lock().waiters.len(), 1);
        assert_eq!(deferred.len, 0);
        assert!(!wake_mark_is_set(PID as ProcessId));

        // A second preparation sees the waiter and the next locked pass
        // moves it, leaving it asleep and discoverable on the target.
        prepared = prepare_waiter_list_growth(0, 0, 1).expect("target backing");
        assert_eq!(
            requeue_pass(
                SOURCE,
                SOURCE.1,
                TARGET,
                &source,
                Some(&target),
                0,
                1,
                1,
                None,
                &mut prepared,
                &mut retired,
                &mut deferred
            ),
            Ok(Some((0, 1, false)))
        );
        assert!(source.lock().waiters.is_empty());
        assert_eq!(target.lock().waiters.len(), 1);
        assert_eq!(target.lock().waiters[0].pid(), PID);
        assert_eq!(deferred.len, 0);
        assert!(!wake_mark_is_set(PID as ProcessId));
        drop(retired);
        drop(prepared);
        drain_test_bucket(&source);
        drain_test_bucket(&target);
        drop(source);
        drop(target);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_requeue_wakes_waiters_it_cannot_move() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        const SOURCE: FutexKey = (1, 0x8000);
        const TARGET: FutexKey = (1, 0x9000);
        // Fallback wakes are deferred because the sleepers' origin is not
        // SOURCE (see futex_parity_bitset_wake_takes_only_intersecting_waiters).
        const ORIGIN: FutexKey = (1, 0x7800);
        let movers = [0x7301u32, 0x7302, 0x7303];
        let source = new_test_bucket();
        let target = new_test_bucket();
        {
            let mut s = source.lock();
            let mut t = target.lock();
            queue_records(
                &mut s,
                &[
                    record(ORIGIN, movers[0], FUTEX_BITSET_MATCH_ANY),
                    record(ORIGIN, movers[1], FUTEX_BITSET_MATCH_ANY),
                    record(ORIGIN, movers[2], FUTEX_BITSET_MATCH_ANY),
                ],
            );
            // A target already at its record bound.
            let mut full = [record((0, 0), 0, 0); MAX_FUTEX_WAITERS_PER_BUCKET];
            for (index, slot) in full.iter_mut().enumerate() {
                *slot = record(TARGET, 0x7400 + index as u32, FUTEX_BITSET_MATCH_ANY);
            }
            queue_records(&mut t, &full);
            let mut deferred = FutexDeferredWakes::new();

            // Nothing fits: both waiters to requeue are woken instead and
            // still count as requeued; the third is left alone.
            assert_eq!(
                requeue_locked(&mut s, SOURCE, Some(&mut *t), 0, 2, &mut deferred),
                (0, 2)
            );
            assert!(wake_mark_is_set(movers[0] as ProcessId));
            assert!(wake_mark_is_set(movers[1] as ProcessId));
            assert!(!wake_mark_is_set(movers[2] as ProcessId));
            assert_eq!(t.waiters.len(), MAX_FUTEX_WAITERS_PER_BUCKET);
            assert_eq!(s.waiters.len(), 1);

            // No target bucket at all: the same fallback; the count stops at
            // the waiters that exist.
            assert_eq!(
                requeue_locked(&mut s, SOURCE, None, 0, 5, &mut deferred),
                (0, 1)
            );
            assert!(wake_mark_is_set(movers[2] as ProcessId));
            assert!(s.waiters.is_empty());
            assert_eq!(deferred.len, 3);
            assert_eq!(deferred.entries[2], (ORIGIN, movers[2]));
        }
        // A target whose backing is full (below the record bound) also falls
        // back instead of allocating under the lock.
        let small = new_test_bucket();
        {
            let mut s = source.lock();
            let mut t = small.lock();
            let spare = 0x7350u32;
            queue_records(&mut s, &[record(ORIGIN, spare, 0x1)]);
            queue_records(&mut t, &[record(TARGET, 0x7351, 0x1)]);
            while t.waiters.len() < t.waiters.capacity() {
                t.waiters
                    .push_back_reserved(record(TARGET, 0x7352, 0x1))
                    .expect("GAP-5 futex test filler");
            }
            let mut deferred = FutexDeferredWakes::new();
            if t.waiters.len() < MAX_FUTEX_WAITERS_PER_BUCKET {
                assert_eq!(
                    requeue_locked(&mut s, SOURCE, Some(&mut *t), 0, 1, &mut deferred),
                    (0, 1)
                );
                assert!(wake_mark_is_set(spare as ProcessId));
                assert!(s.waiters.is_empty());
            }
        }
        drain_test_bucket(&source);
        drain_test_bucket(&target);
        drain_test_bucket(&small);
        drop(source);
        drop(target);
        drop(small);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_waiter_list_growth_installs_without_allocating_under_lock() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        let bucket = new_test_bucket();

        // An empty list needs backing for its first record.
        let mut prepared = prepare_waiter_list_growth(0, 0, 1).expect("first backing");
        assert!(prepared
            .as_ref()
            .is_some_and(|backing| backing.capacity() >= 1));
        let mut retired = None;
        {
            let mut b = bucket.lock();
            assert!(ensure_waiter_list_capacity(
                &mut b.waiters,
                1,
                &mut prepared,
                &mut retired
            ));
            assert!(b.waiters.capacity() >= 1);
            // Without prepared backing, a full list reports a retry.
            while b.waiters.len() < b.waiters.capacity() {
                b.waiters
                    .push_back_reserved(record((1, 0xa000), 0x7601, 1))
                    .expect("GAP-5 futex test filler");
            }
            let mut none = None;
            assert!(!ensure_waiter_list_capacity(
                &mut b.waiters,
                1,
                &mut none,
                &mut retired
            ));
        }
        drop(retired);
        drop(prepared);
        // Growth never asks for more than the record bound unless required.
        let grown = prepare_waiter_list_growth(4, 4, 1)
            .expect("grown backing")
            .expect("growth needed");
        assert!(grown.capacity() >= 5);
        drop(grown);
        assert!(prepare_waiter_list_growth(2, 8, 3)
            .expect("no growth")
            .is_none());

        drain_test_bucket(&bucket);
        drop(bucket);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_key_space_follows_the_address_space() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let mm = Arc::new(MmLock::new(MmState::new(0)));
        // A CLONE_VM sharer (thread or not) holds the same Arc.
        let sharer = Arc::clone(&mm);
        // fork gives the child a new MmState.
        let forked = Arc::new(MmLock::new(MmState::new(0)));

        let space = FutexSpace::of_mm(&mm);
        assert_eq!(space.id(), FutexSpace::of_mm(&sharer).id());
        assert_eq!(space.id(), FutexSpace::id_of_mm(&mm));
        assert_ne!(space.id(), FutexSpace::of_mm(&forked).id());
        // Keys of one address in two spaces never collide.
        assert_ne!(
            (space.id(), 0x1000usize),
            (FutexSpace::id_of_mm(&forked), 0x1000usize)
        );
        // The pin holds the allocation, not the address space: the sharing
        // checks that read the strong count are unaffected.
        assert_eq!(Arc::strong_count(&mm), 2);

        let queue = try_new_futex_arc(WaitQueue::new(HeapClass::Futex)).expect("test queue");
        let bucket = FutexBucket::new(queue, space.pin.clone());
        drop(space);
        assert!(!bucket.space_is_dead());
        drop(mm);
        assert!(
            !bucket.space_is_dead(),
            "a remaining sharer keeps the space alive"
        );
        drop(sharer);
        assert!(bucket.space_is_dead());
        // The pinned allocation outlives the address space, so its address
        // (the space id) cannot be handed to a new MmState while the bucket
        // exists.
        assert!(bucket.space_pin.as_ref().is_some_and(|pin| match pin {
            FutexSpacePin::Mm(weak) => weak.strong_count() == 0 && weak.upgrade().is_none(),
            FutexSpacePin::SharedFile(_) => false,
        }));
        drop(bucket);

        // Test buckets carry no pin and are never swept as dead.
        let unpinned = new_test_bucket();
        assert!(!unpinned.lock().space_is_dead());
        drop(unpinned);
        drop(forked);
        assert_eq!(FutexSpace::unpinned(0x42).id(), 0x42);
    }

    #[test]
    fn futex_parity_wake_marks_are_per_pid_and_bounded() {
        let pid = 0x7701;
        clear_wake_mark(pid);
        assert!(!wake_mark_is_set(pid));
        set_wake_mark(pid);
        assert!(wake_mark_is_set(pid));
        assert!(!wake_mark_is_set(pid + 1));
        clear_wake_mark(pid);
        assert!(!wake_mark_is_set(pid));
        // Every admitted PID has a mark; anything beyond is ignored.
        assert!(wake_mark(process::PID_MAX).is_some());
        assert!(wake_mark(process::PID_MAX + 64).is_none());
        set_wake_mark(process::PID_MAX + 64);
        assert!(!wake_mark_is_set(process::PID_MAX + 64));
    }

    #[test]
    fn futex_parity_requeued_records_leave_room_for_direct_waiters() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        const SOURCE: FutexKey = (1, 0xa000);
        const TARGET: FutexKey = (1, 0xb000);
        // The sleepers' origin is neither word, so every wake is deferred.
        const ORIGIN: FutexKey = (1, 0xa800);
        const MOVERS: usize = MAX_FUTEX_WAITERS_PER_BUCKET + 4;
        let source = new_test_bucket();
        let target = new_test_bucket();
        {
            let mut s = source.lock();
            let mut t = target.lock();
            let mut movers = [record((0, 0), 0, 0); MOVERS];
            for (index, slot) in movers.iter_mut().enumerate() {
                *slot = record(ORIGIN, 0x6d00 + index as u32, FUTEX_BITSET_MATCH_ANY);
            }
            queue_records(&mut s, &movers);
            t.waiters
                .try_reserve_exact(MAX_FUTEX_RECORDS_PER_BUCKET)
                .expect("GAP-5 futex test record backing");

            // A broadcast requeue (a condition variable onto its mutex) fills
            // the target up to the attachment bound and wakes the rest; every
            // waiter it handled counts.
            let mut deferred = FutexDeferredWakes::new();
            assert_eq!(
                requeue_locked(&mut s, SOURCE, Some(&mut *t), 0, MOVERS, &mut deferred),
                (0, MOVERS)
            );
            assert_eq!(t.waiters.len(), MAX_FUTEX_WAITERS_PER_BUCKET);
            assert_eq!(deferred.len, MOVERS - MAX_FUTEX_WAITERS_PER_BUCKET);
            assert!(s.waiters.is_empty());

            // Tasks that then contend with FUTEX_WAIT on the target word are
            // admitted up to the attachment bound, whatever was requeued.
            for index in 0..MAX_FUTEX_WAITERS_PER_BUCKET {
                assert!(direct_waiter_fits(&t), "direct waiter {index} refused");
                t.waiter_count += 1;
                t.waiters
                    .push_back_reserved(record(
                        TARGET,
                        0x6e00 + index as u32,
                        FUTEX_BITSET_MATCH_ANY,
                    ))
                    .expect("GAP-5 futex test record capacity");
            }
            assert!(!direct_waiter_fits(&t));
            assert_eq!(t.waiters.len(), MAX_FUTEX_RECORDS_PER_BUCKET);

            // A requeue onto the full target moves nothing and wakes instead.
            queue_records(&mut s, &[record(ORIGIN, 0x6d40, FUTEX_BITSET_MATCH_ANY)]);
            let mut deferred = FutexDeferredWakes::new();
            assert_eq!(
                requeue_locked(&mut s, SOURCE, Some(&mut *t), 0, 1, &mut deferred),
                (0, 1)
            );
            assert_eq!(t.waiters.len(), MAX_FUTEX_RECORDS_PER_BUCKET);
            assert_eq!(deferred.entries[..deferred.len], [(ORIGIN, 0x6d40)]);
        }
        drain_test_bucket(&source);
        drain_test_bucket(&target);
        drop(source);
        drop(target);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_drop_space_unlinks_the_idle_buckets_of_one_space() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        const SPACE: usize = 0x1804_9000;
        const OTHER: usize = SPACE + 1;
        let idle = get_or_create_bucket((SPACE, 0x1000)).expect("GAP-5 exec test bucket");
        let stale_pi = get_or_create_bucket((SPACE, 0x2000)).expect("GAP-5 exec test bucket");
        let busy = get_or_create_bucket((SPACE, 0x3000)).expect("GAP-5 exec test bucket");
        let foreign_requeued =
            get_or_create_bucket((SPACE, 0x4000)).expect("GAP-5 exec foreign requeued bucket");
        let other = get_or_create_bucket((OTHER, 0x1000)).expect("GAP-5 exec test bucket");
        // An owner-death hand-off whose grantee never stored its TID.
        stale_pi.lock().set_pi_owner(Some(PiOwner {
            pid: 0x6f01,
            tid: 0x6f01,
            fixup: true,
        }));
        // A task still attached: kept (exec's drain leaves none).
        busy.lock().waiter_count = 1;
        // A foreign waiter requeued from a shared mapping into this private
        // space: exec must wake/drain it and unlink the bucket so the new
        // image cannot inherit it at the same private virtual address.
        const FOREIGN_PID: u32 = 0x6f99;
        clear_wake_mark(FOREIGN_PID as ProcessId);
        queue_records(
            &mut foreign_requeued.lock(),
            &[record((OTHER, 0x9000), FOREIGN_PID, FUTEX_BITSET_MATCH_ANY)],
        );

        assert_eq!(futex_drop_space(SPACE), 1);
        assert!(idle.lock().unlinked);
        assert!(stale_pi.lock().unlinked && stale_pi.lock().pi_owner.is_none());
        assert!(
            foreign_requeued.lock().unlinked && foreign_requeued.lock().waiters.is_empty(),
            "exec drop must drain foreign requeued waiters and unlink the bucket"
        );
        assert!(wake_mark_is_set(FOREIGN_PID as ProcessId));
        assert!(!busy.lock().unlinked);
        assert!(!other.lock().unlinked);
        assert!(lookup_bucket((SPACE, 0x1000)).is_none());
        assert!(lookup_bucket((SPACE, 0x2000)).is_none());
        assert!(lookup_bucket((SPACE, 0x4000)).is_none());
        assert!(lookup_bucket((SPACE, 0x3000)).is_some());
        assert!(lookup_bucket((OTHER, 0x1000)).is_some());

        busy.lock().waiter_count = 0;
        assert_eq!(futex_drop_space(SPACE), 0);
        assert!(busy.lock().unlinked);
        assert!(lookup_bucket((SPACE, 0x3000)).is_none());
        drop(idle);
        drop(stale_pi);
        drop(busy);
        drop(foreign_requeued);
        cleanup_global_test_bucket((OTHER, 0x1000));
        drop(other);
        assert_eq!(active_futex_count(), 0);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    // ------------------------------------------------------------------
    // PI parity. Pure decision logic and locked bookkeeping only: a
    // hosted test cannot touch user memory or run a WaitQueue wake (both
    // use ring-0 instructions), so the locked steps run on an in-memory word
    // ([`TestWord`]), the user-word CASes themselves are exercised by the
    // ring-3 legs, and every wake here is a deferred one. Each test uses its
    // own PID range: the marks are global and tests run in parallel.
    // ------------------------------------------------------------------

    /// An in-memory PI word for the locked steps. While `fault` is set every
    /// access fails as a copy-on-write or not-present word does under a
    /// futex lock (review D2-1).
    struct TestWord {
        value: Cell<u32>,
        fault: Cell<bool>,
    }

    impl TestWord {
        fn new(value: u32) -> Self {
            Self {
                value: Cell::new(value),
                fault: Cell::new(false),
            }
        }
    }

    impl LockedWord for TestWord {
        fn read(&self) -> Result<u32, FutexError> {
            if self.fault.get() {
                return Err(FutexError::WordFault);
            }
            Ok(self.value.get())
        }

        fn cas(&self, expected: u32, new: u32) -> Result<bool, FutexError> {
            if self.fault.get() {
                return Err(FutexError::WordFault);
            }
            if self.value.get() != expected {
                return Ok(false);
            }
            self.value.set(new);
            Ok(true)
        }
    }

    fn pi_caller(pid: ProcessId, tid: u32) -> PiCaller {
        PiCaller { pid, tid, ns: None }
    }

    fn pi_waiter(origin: FutexKey, seq: u64, priority: u8) -> PiWaiter {
        PiWaiter {
            origin,
            seq,
            tid: 0x100 + seq as u32,
            priority: PiPriority::new(SchedClass::RealTime, priority),
        }
    }

    /// Publish PI waiters on a test bucket, with fresh marks.
    fn queue_pi_waiters(bucket: &mut FutexBucket, waiters: &[(ProcessId, PiWaiter)]) {
        bucket
            .pi_waiters
            .try_reserve(waiters.len())
            .expect("GAP-5 PI test backing");
        for &(pid, waiter) in waiters {
            clear_wait_marks(pid);
            assert!(insert_pi_waiter_locked(&mut bucket.pi_waiters, pid, waiter));
        }
    }

    /// Empty a test bucket's PI state so its drop releases every charge.
    fn drain_pi_test_bucket(bucket: &FutexBucketRef) {
        let retired = {
            let mut b = bucket.lock();
            b.set_pi_owner(None);
            while let Some((pid, _)) = select_top_pi_waiter(&b.pi_waiters) {
                b.pi_waiters.remove_retaining_capacity(&pid);
            }
            b.pi_waiters.take_empty_capacity()
        };
        drop(retired);
        drain_test_bucket(bucket);
    }

    #[test]
    fn futex_parity_wake_op_locks_both_buckets_and_faults_in_unlocked() {
        struct Probe<'a> {
            buckets: [&'a FutexBucketRef; 2],
            word: TestWord,
        }
        impl LockedWord for Probe<'_> {
            fn read(&self) -> Result<u32, FutexError> {
                assert!(self.buckets.iter().all(|b| b.try_lock().is_none()));
                // A readable COW word faults only on the write.
                Ok(self.word.value.get())
            }

            fn cas(&self, old: u32, new: u32) -> Result<bool, FutexError> {
                assert!(self.buckets.iter().all(|b| b.try_lock().is_none()));
                self.word.cas(old, new)
            }
        }

        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        let (k1, k2) = ((0x9021, 0x2000), (0x9020, 0x1000));
        let a = get_or_create_bucket(k1).unwrap();
        let b = get_or_create_bucket(k2).unwrap();
        // A reversed key pair, with more requeued waiters than fit inline.
        let records: [_; FUTEX_DEFERRED_WAKES] =
            core::array::from_fn(|i| record((0x9020, 0x3000), 0x7900 + i as u32, 1));
        queue_records(&mut a.lock(), &records);
        queue_records(&mut b.lock(), &[record(k2, 0x7940, 1)]);
        let probe = Probe {
            buckets: [&a, &b],
            word: TestWord::new(7),
        };
        let op = FutexWakeOp::decode((1 << 28) | (1 << 12) | 7).unwrap(); // ADD 1, EQ 7
                                                                          // Even overflow admission failure must precede the irreversible CAS.
        let usage = mm::heap_class_snapshot(HeapClass::Futex);
        let pressure = try_reserve_heap(
            HeapClass::Futex,
            usage.capacity_bytes - usage.reserved_bytes - usage.committed_bytes,
        )
        .unwrap();
        assert_eq!(
            wake_op_with_word(k1, k2, &probe, usize::MAX, 1, op, || panic!()),
            Err(FutexError::TooManyBuckets)
        );
        drop(pressure);
        assert_eq!(probe.word.value.get(), 7);
        assert_eq!(a.lock().waiters.len(), records.len());
        assert_eq!(b.lock().waiters.len(), 1);

        probe.word.fault.set(true);
        let result = wake_op_with_word(k1, k2, &probe, usize::MAX, 1, op, || {
            assert!(probe.word.fault.replace(false));
            for key in [k1, k2] {
                assert!(FUTEX_TABLE[futex_shard_index(key)].map.try_lock().is_some());
            }
            assert_eq!(a.try_lock().unwrap().waiters.len(), records.len());
            assert_eq!(b.try_lock().unwrap().waiters.len(), 1);
            Ok(())
        });
        assert_eq!(result, Ok(records.len() + 1));
        assert_eq!(probe.word.value.get(), 8);
        assert!(records.iter().all(|r| wake_mark_is_set(r.pid() as usize)));
        assert!(wake_mark_is_set(0x7940));
        assert!(lookup_bucket(k1).is_none() && lookup_bucket(k2).is_none());
        drop((a, b));
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_wake_op_refuses_either_pi_key_before_changes_and_handles_aliases() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let (key, other) = ((0x9022, 0x1000), (0x9022, 0x2000));
        let plain = get_or_create_bucket(key).unwrap();
        let pi = get_or_create_bucket(other).unwrap();
        queue_records(
            &mut plain.lock(),
            &[record(key, 0x7941, 1), record(key, 0x7942, 1)],
        );
        queue_records(
            &mut pi.lock(),
            &[FutexWaiterRecord::requeue_pi(key, 0x7943)],
        );
        let word = TestWord::new(7);
        let op = FutexWakeOp::decode((1 << 28) | (1 << 12) | 7).unwrap();
        for (first, second) in [(key, other), (other, key), (other, other)] {
            assert_eq!(
                wake_op_with_word(first, second, &word, 1, 1, op, || panic!()),
                Err(FutexError::InvalidOperation)
            );
            assert_eq!(word.value.get(), 7);
            assert_eq!(plain.lock().waiters.len(), 2);
            assert!(!wake_mark_is_set(0x7941) && !wake_mark_is_set(0x7943));
        }
        word.value.set(6);
        // Key 2 must be validated even if its conditional wake would be skipped.
        assert_eq!(
            wake_op_with_word(key, other, &word, 1, 1, op, || panic!()),
            Err(FutexError::InvalidOperation)
        );
        assert_eq!(word.value.get(), 6);
        drain_test_bucket(&pi);
        cleanup_empty_bucket(other, &pi);
        assert_eq!(
            wake_op_with_word(key, key, &word, 0, 1, op, || panic!()),
            Ok(0)
        );
        assert_eq!(word.value.get(), 7);
        assert_eq!(plain.lock().waiters.len(), 2);
        // Both requests share one locked FIFO. The second comparison sees
        // the old value even though the CAS already changed it.
        assert_eq!(
            wake_op_with_word(key, key, &word, 1, 1, op, || panic!()),
            Ok(2)
        );
        assert_eq!(word.value.get(), 8);
        assert!(wake_mark_is_set(0x7941) && wake_mark_is_set(0x7942));
        assert!(lookup_bucket(key).is_none());
    }

    #[test]
    fn futex_pi_failed_fixup_hands_off_then_releases_the_last_grant() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        let [live] = process::reserve_test_pids();
        let pcb = process::Process::try_new_pcb(
            live,
            0,
            process::ProcessNameSnapshot::from_parts("pi-heir", ""),
            120,
        )
        .unwrap();
        pcb.lock().state = process::ProcessState::Ready;
        process::insert_process_for_test(live, Arc::clone(&pcb));
        let key = (0x9023, 0x3000);
        let bucket = get_or_create_bucket(key).unwrap();
        let first = pi_waiter(key, 0, 1);
        let next = pi_waiter((0x9023, 0x4000), 2, 3);
        let queue = {
            let mut b = bucket.lock();
            b.waiter_count = 1;
            b.set_pi_owner(Some(PiOwner {
                pid: 0x7944,
                tid: 0x44,
                fixup: false,
            }));
            // The middle waiter has no PCB and must be pruned before handoff.
            queue_pi_waiters(
                &mut b,
                &[
                    (0x7945, first),
                    (0x7946, pi_waiter(key, 1, 2)),
                    (live, next),
                ],
            );
            let mut deferred = FutexDeferredWakes::<1>::new_bounded();
            assert_eq!(
                pi_owner_died_locked(&mut b, 0x7944, &mut deferred),
                Some(Some(0x7945))
            );
            b.queue.clone()
        };
        // Unaligned user address fails both accessors before any usercopy.
        assert_eq!(
            leave_pi_wait(key, 1, &bucket, &queue, &pi_caller(0x7945, first.tid)),
            Err(FutexError::Fault)
        );
        assert_eq!(
            bucket.lock().pi_owner,
            Some(PiOwner {
                pid: live,
                tid: next.tid,
                fixup: true
            })
        );
        assert!(!PI_GRANT_MARKS.is_set(0x7946));
        assert!(PI_GRANT_MARKS.is_set(live) && wake_mark_is_set(live));
        assert_eq!(
            requeue_pi_resolved(key, 1, &pi_caller(live, next.tid)),
            Err(FutexError::Fault)
        );
        assert!(bucket.lock().pi_owner.is_none());
        assert!(lookup_bucket(key).is_none());
        process::remove_process_for_test(live, &pcb);
        clear_wait_marks(live);
        drop((queue, bucket));
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_pi_unlock_fixes_matching_heir_and_rejects_false_owners() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let bucket = new_test_bucket();
        let mut b = bucket.lock();
        let owner = PiOwner {
            pid: 0x7947,
            tid: 0x47,
            fixup: true,
        };
        let mut deferred = FutexDeferredWakes::<1>::new_bounded();
        b.set_pi_owner(Some(owner));
        for wrong in [
            pi_caller(owner.pid + 1, owner.tid),
            pi_caller(owner.pid, owner.tid + 1),
        ] {
            let word = TestWord::new(wrong.tid);
            assert!(matches!(
                unlock_pi_locked(&mut b, &word, &wrong, &mut deferred),
                Err(FutexError::InvalidOperation)
            ));
            assert_eq!(word.value.get(), wrong.tid);
            assert_eq!(b.pi_owner, Some(owner));
        }
        let caller = pi_caller(owner.pid, owner.tid);
        let word = TestWord::new(owner.tid | FUTEX_WAITERS);
        assert!(matches!(
            unlock_pi_locked(&mut b, &word, &caller, &mut deferred),
            Ok(PiUnlocked::Done)
        ));
        assert_eq!(word.value.get(), 0);
        assert!(b.pi_owner.is_none());
        b.set_pi_owner(Some(owner));
        let waiter = pi_waiter((0x9024, 0x4000), 0, 2);
        queue_pi_waiters(&mut b, &[(0x7948, waiter)]);
        word.value.set(owner.tid);
        assert!(matches!(
            unlock_pi_locked(&mut b, &word, &caller, &mut deferred),
            Ok(PiUnlocked::Done)
        ));
        assert_eq!(word.value.get(), waiter.tid | FUTEX_WAITERS);
        assert_eq!(deferred.entries[0], (waiter.origin, 0x7948));
        assert!(b.pi_owner.is_none() && b.pi_waiters.is_empty());
    }

    #[test]
    fn futex_pi_lock_step_follows_the_linux_word_protocol() {
        const ME: u32 = 0x55;
        const OWNER: u32 = 0x77;
        let step = pi_lock_step;

        // Free: take it. OWNER_DIED stays (user space reports EOWNERDEAD);
        // a stale WAITERS bit goes unless a requeue asks for it.
        assert_eq!(step(0, ME, None, false), PiLockStep::Acquire { new: ME });
        assert_eq!(
            step(0, ME, None, true),
            PiLockStep::Acquire {
                new: ME | FUTEX_WAITERS
            }
        );
        assert_eq!(
            step(FUTEX_WAITERS, ME, None, false),
            PiLockStep::Acquire { new: ME }
        );
        assert_eq!(
            step(FUTEX_OWNER_DIED | FUTEX_WAITERS, ME, None, false),
            PiLockStep::Acquire {
                new: FUTEX_OWNER_DIED | ME
            }
        );
        // The caller's own lock: EDEADLK, whatever the flag bits.
        assert_eq!(step(ME, ME, None, false), PiLockStep::Deadlock);
        assert_eq!(
            step(ME | FUTEX_WAITERS | FUTEX_OWNER_DIED, ME, None, false),
            PiLockStep::Deadlock
        );
        // Contended: set WAITERS first, then attach to the named owner.
        assert_eq!(
            step(OWNER, ME, None, false),
            PiLockStep::SetWaiters {
                new: OWNER | FUTEX_WAITERS
            }
        );
        assert_eq!(
            step(OWNER | FUTEX_OWNER_DIED, ME, None, false),
            PiLockStep::SetWaiters {
                new: OWNER | FUTEX_OWNER_DIED | FUTEX_WAITERS
            }
        );
        assert_eq!(
            step(OWNER | FUTEX_WAITERS, ME, None, false),
            PiLockStep::Attach { tid: OWNER }
        );

        // With a PI state the word must agree with it (attach_to_pi_state).
        let state = Some(PiStateView {
            owner_tid: OWNER,
            fixup: false,
        });
        assert_eq!(
            step(OWNER | FUTEX_WAITERS, ME, state, false),
            PiLockStep::Join
        );
        assert_eq!(
            step(FUTEX_OWNER_DIED | FUTEX_WAITERS, ME, state, false),
            PiLockStep::Join
        );
        assert_eq!(
            step(0x99 | FUTEX_WAITERS, ME, state, false),
            PiLockStep::Invalid
        );
        assert_eq!(step(FUTEX_WAITERS, ME, state, false), PiLockStep::Invalid);
        assert_eq!(
            step(ME | FUTEX_WAITERS, ME, state, false),
            PiLockStep::Deadlock
        );
        // While a hand-off after an owner's death awaits its fixup, the word
        // still names the dead owner: lockers queue behind it.
        let fixup = Some(PiStateView {
            owner_tid: OWNER,
            fixup: true,
        });
        assert_eq!(
            step(0x99 | FUTEX_WAITERS, ME, fixup, false),
            PiLockStep::Join
        );
        assert_eq!(step(0, ME, fixup, false), PiLockStep::Join);
    }

    #[test]
    fn futex_pi_owner_must_be_a_user_task_of_the_futex_address_space() {
        // (INV-SEC-04): the task a PI word names may own the PI
        // state only if it shares the futex's key space (a CLONE_VM task
        // does, thread or not) and has a page table of its own. A task of
        // another address space and a kernel task are refused (EPERM); the
        // guest PI owner-identity leg covers the locked attach paths.
        const SPACE: usize = 0x7a00_0000;
        const OTHER: usize = 0x7b00_0000;
        const ROOT: usize = 0x0010_0000;
        assert!(pi_owner_in_space(ROOT, SPACE, SPACE));
        assert!(!pi_owner_in_space(ROOT, OTHER, SPACE));
        assert!(!pi_owner_in_space(0, SPACE, SPACE));
        assert!(!pi_owner_in_space(0, OTHER, SPACE));
        // N-21: Legacy SHARED_FUTEX_SPACE_ID must never wildcard-allow foreign spaces.
        assert!(!pi_owner_in_space(ROOT, OTHER, SHARED_FUTEX_SPACE_ID));
    }

    #[test]
    fn futex_pi_shared_owner_must_map_exact_shared_backing_and_offset() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let owner_mm = Arc::new(MmLock::new(MmState::new(0x1000)));
        let foreign_mm = Arc::new(MmLock::new(MmState::new(0x2000)));

        let backing_a = kernel_core::fork::SharedAnonPages::try_new(0x2000).expect("backing A");
        let backing_b = kernel_core::fork::SharedAnonPages::try_new(0x2000).expect("backing B");
        let region_a = kernel_core::fork::SharedAnonRegion::try_new_from_backing_slice(
            0x4000_0000,
            1, // page offset 1 -> byte range [0x1000, 0x2000)
            1,
            3, // PROT_READ | PROT_WRITE
            Arc::clone(&backing_a),
            None,
        )
        .expect("region A");
        let region_b = kernel_core::fork::SharedAnonRegion::try_new_from_backing_slice(
            0x4000_0000,
            1,
            1,
            3,
            Arc::clone(&backing_b),
            None,
        )
        .expect("region B");
        let prot_none_a = kernel_core::fork::SharedAnonRegion::try_new_from_backing_slice(
            0x5000_0000,
            1,
            1,
            0, // PROT_NONE
            Arc::clone(&backing_a),
            None,
        )
        .expect("prot_none A");

        owner_mm
            .lock()
            .shared_regions
            .try_insert(0x4000_0000, region_a)
            .expect("insert A");
        foreign_mm
            .lock()
            .shared_regions
            .try_insert(0x4000_0000, region_b)
            .expect("insert B");
        foreign_mm
            .lock()
            .shared_regions
            .try_insert(0x5000_0000, prot_none_a)
            .expect("insert prot_none A");

        let target_a = SharedFutexBacking::Anon {
            space_id: backing_a.futex_space_id(),
        };
        assert_eq!(backing_a.futex_space_id() & 0b11, 0b01);
        assert_ne!(backing_a.futex_space_id(), backing_b.futex_space_id());

        // Owner maps backing_a at byte offset [0x1000, 0x2000).
        assert!(owner_mm_maps_shared_futex(&owner_mm, target_a, 0x1000));
        assert!(owner_mm_maps_shared_futex(&owner_mm, target_a, 0x1ffc));
        // Out-of-range offsets within backing_a are rejected.
        assert!(!owner_mm_maps_shared_futex(&owner_mm, target_a, 0x0ff0));
        assert!(!owner_mm_maps_shared_futex(&owner_mm, target_a, 0x2000));
        // Foreign task mapping different backing_b or PROT_NONE backing_a is rejected (N-21).
        assert!(!owner_mm_maps_shared_futex(&foreign_mm, target_a, 0x1000));
    }

    #[test]
    fn futex_pi_shared_file_space_registry_pins_and_prunes_on_drop() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        const FS_ID: u64 = 0x55aa_0001;
        const INO: u64 = 0x1234_5678;
        assert_eq!(lookup_shared_file_space(FS_ID, INO), None);

        let sp1 = FutexSpace::try_shared_file(FS_ID, INO).expect("create shared file space");
        let sp2 = FutexSpace::try_shared_file(FS_ID, INO).expect("join shared file space");
        assert_eq!(sp1.id(), sp2.id());
        assert_eq!(sp1.id() & 0b11, 0b11);
        assert_eq!(lookup_shared_file_space(FS_ID, INO), Some(sp1.id()));

        let first_id = sp1.id();
        drop(sp1);
        assert_eq!(lookup_shared_file_space(FS_ID, INO), Some(first_id));
        drop(sp2);
        // Once all pins drop, registry entry is pruned automatically (zero leak).
        assert_eq!(lookup_shared_file_space(FS_ID, INO), None);

        // Re-opening allocates a fresh monotonic ID (no stale reuse).
        let sp3 = FutexSpace::try_shared_file(FS_ID, INO).expect("recreate shared file space");
        assert_ne!(sp3.id(), first_id);
        drop(sp3);
        assert_eq!(lookup_shared_file_space(FS_ID, INO), None);
    }

    #[test]
    fn futex_pi_unlock_step_checks_the_word_then_the_state() {
        const PID: ProcessId = 0x7810;
        const TID: u32 = 0x31;
        let owner = |pid, fixup| {
            Some(PiOwner {
                pid,
                tid: TID,
                fixup,
            })
        };

        // Only the task the word names may unlock (EPERM).
        assert_eq!(
            pi_unlock_step(0x32 | FUTEX_WAITERS, PID, TID, None, None),
            PiUnlockStep::NotOwner
        );
        assert_eq!(
            pi_unlock_step(0, PID, TID, None, None),
            PiUnlockStep::NotOwner
        );
        // No kernel waiter: the word becomes 0, flags and all.
        assert_eq!(
            pi_unlock_step(TID, PID, TID, None, None),
            PiUnlockStep::Release
        );
        assert_eq!(
            pi_unlock_step(TID | FUTEX_WAITERS | FUTEX_OWNER_DIED, PID, TID, None, None),
            PiUnlockStep::Release
        );
        // A waiter gets its TID with WAITERS; OWNER_DIED goes, the unlocker
        // having owned a consistent lock (Linux wake_futex_pi).
        assert_eq!(
            pi_unlock_step(
                TID | FUTEX_WAITERS | FUTEX_OWNER_DIED,
                PID,
                TID,
                owner(PID, false),
                Some(0x40)
            ),
            PiUnlockStep::HandOff {
                new: 0x40 | FUTEX_WAITERS
            }
        );
        // The PI state of another task, or one awaiting a fixup: EINVAL.
        assert_eq!(
            pi_unlock_step(
                TID | FUTEX_WAITERS,
                PID,
                TID,
                owner(PID + 1, false),
                Some(0x40)
            ),
            PiUnlockStep::Invalid
        );
        assert_eq!(
            pi_unlock_step(TID | FUTEX_WAITERS, PID, TID, owner(PID, true), None),
            PiUnlockStep::Invalid
        );

        // The owner-death fixup stores the heir's TID with WAITERS and
        // OWNER_DIED, whether or not the dead owner was robust (review D5,
        // Linux __fixup_pi_state_owner).
        assert_eq!(pi_fixup_word(0x40), FUTEX_OWNER_DIED | FUTEX_WAITERS | 0x40);

        // A PI caller needs a PID and a TID that fit the word.
        let valid = |pid, tid| PiCaller { pid, tid, ns: None }.is_valid();
        assert!(valid(PID, TID));
        assert!(!valid(0, TID));
        assert!(!valid(process::PID_MAX + 1, TID));
        assert!(!valid(PID, 0));
        assert!(!valid(PID, FUTEX_TID_MASK + 1));
    }

    #[test]
    fn futex_pi_orders_by_class_and_never_donates_rt_from_legacy_fair() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let bucket = new_test_bucket();
        let key = (1, 0x4000);
        let pcb = process::Process::try_new_pcb(
            52210,
            1,
            process::ProcessNameSnapshot::from_parts("pi-fair", ""),
            50,
        )
        .expect("legacy Fair PCB");
        let donor = process::Process::try_new_pcb(
            52211,
            1,
            process::ProcessNameSnapshot::from_parts("pi-donor", ""),
            50,
        )
        .expect("legacy donor PCB");
        let priority = donor.lock().pi_priority();
        {
            let mut b = bucket.lock();
            let mut owner = pcb.lock();
            let fair = PiWaiter {
                priority,
                ..pi_waiter(key, 0, 50)
            };
            let idle = PiWaiter {
                priority: PiPriority::new(SchedClass::Idle, 1),
                ..pi_waiter(key, 1, 1)
            };
            queue_pi_waiters(&mut b, &[(7, fair), (8, idle)]);
            assert_eq!(select_top_pi_waiter(&b.pi_waiters), Some((7, fair)));
            owner
                .try_update_pi_boost(key, highest_waiter_priority(&b))
                .unwrap();
            assert_eq!(owner.sched_class(), SchedClass::Fair);
            let rt = pi_waiter(key, 2, 90);
            queue_pi_waiters(&mut b, &[(9, rt)]);
            assert_eq!(select_top_pi_waiter(&b.pi_waiters), Some((9, rt)));
            assert!(owner
                .try_update_pi_boost(key, highest_waiter_priority(&b))
                .unwrap());
            assert_eq!(owner.sched_class(), SchedClass::RealTime);
            assert_eq!(owner.effective_priority(), 90);
            // Only the class changes when a priority-50 RT donor leaves.
            owner
                .try_update_pi_boost(key, Some(PiPriority::new(SchedClass::RealTime, 50)))
                .unwrap();
            assert!(owner.try_update_pi_boost(key, None).unwrap());
            assert_eq!(owner.effective_priority(), 50);
            assert_eq!(owner.sched_class(), SchedClass::Fair);
        }
        drain_pi_test_bucket(&bucket);
    }

    #[test]
    fn futex_pi_unlock_hands_off_to_the_top_waiter_and_defers_its_wake() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        const HOME: FutexKey = (1, 0xb000);
        // A requeued waiter sleeps on its source futex's queue.
        const ORIGIN: FutexKey = (2, 0xa000);
        let owner: ProcessId = 0x7820;
        let (low, high_old, high_new) = (0x7821, 0x7822, 0x7823);
        let bucket = new_test_bucket();
        {
            let mut b = bucket.lock();
            b.set_pi_owner(Some(PiOwner {
                pid: owner,
                tid: 0x20,
                fixup: false,
            }));
            let w_low = pi_waiter(HOME, b.next_pi_seq(), 20);
            let w_old = pi_waiter(ORIGIN, b.next_pi_seq(), 5);
            let w_new = pi_waiter(HOME, b.next_pi_seq(), 5);
            queue_pi_waiters(
                &mut b,
                &[(high_new, w_new), (low, w_low), (high_old, w_old)],
            );

            // Highest priority (lowest value) first, the oldest among equals.
            assert_eq!(select_top_pi_waiter(&b.pi_waiters), Some((high_old, w_old)));
            assert_eq!(highest_waiter_priority(&b), Some(w_old.priority));
            let mut deferred = FutexDeferredWakes::new();
            let mut unlocker = pi_caller(owner, 0x20);

            // Only the task the word names may unlock.
            let word = TestWord::new(0x21 | FUTEX_WAITERS);
            assert!(matches!(
                unlock_pi_locked(&mut b, &word, &unlocker, &mut deferred),
                Err(FutexError::NotOwner)
            ));

            // Review D2-1: a word that faults under the lock (copy-on-write
            // after a fork) is reported, not resolved, and nothing changes:
            // the caller faults it in with the lock dropped and retries.
            word.value.set(0x20 | FUTEX_WAITERS);
            word.fault.set(true);
            assert!(matches!(
                unlock_pi_locked(&mut b, &word, &unlocker, &mut deferred),
                Err(FutexError::WordFault)
            ));
            assert_eq!(b.pi_waiters.len(), 3);
            assert_eq!(b.pi_owner.map(|o| o.pid), Some(owner));
            assert!(!PI_GRANT_MARKS.is_set(high_old) && !wake_mark_is_set(high_old));
            assert_eq!(deferred.len, 0);

            // Faulted in: the top waiter gets its TID with WAITERS, the
            // grant and wake marks, and the PI state.
            word.fault.set(false);
            assert!(matches!(
                unlock_pi_locked(&mut b, &word, &unlocker, &mut deferred),
                Ok(PiUnlocked::Done)
            ));
            assert_eq!(word.value.get(), w_old.tid | FUTEX_WAITERS);
            assert_eq!(
                b.pi_owner,
                Some(PiOwner {
                    pid: high_old,
                    tid: w_old.tid,
                    fixup: false
                })
            );
            assert!(PI_GRANT_MARKS.is_set(high_old) && wake_mark_is_set(high_old));
            assert!(!PI_GRANT_MARKS.is_set(high_new) && !wake_mark_is_set(high_new));
            // The wake waits until the new owner has its donation, and goes
            // to the queue the waiter sleeps on.
            assert_eq!(deferred.len, 1);
            assert_eq!(deferred.entries[0], (ORIGIN, high_old as u32));
            // The old owner no longer owns it.
            assert!(matches!(
                unlock_pi_locked(&mut b, &word, &unlocker, &mut deferred),
                Err(FutexError::NotOwner)
            ));

            // Each owner unlocks in turn: the other priority-5 waiter, then
            // the low one. Once nobody waits, the PI state goes.
            unlocker = pi_caller(high_old, w_old.tid);
            for (next, next_tid, state_stays) in
                [(high_new, w_new.tid, true), (low, w_low.tid, false)]
            {
                assert!(matches!(
                    unlock_pi_locked(&mut b, &word, &unlocker, &mut deferred),
                    Ok(PiUnlocked::Done)
                ));
                assert_eq!(word.value.get(), next_tid | FUTEX_WAITERS);
                assert!(PI_GRANT_MARKS.is_set(next));
                assert_eq!(b.pi_owner.is_some(), state_stays);
                unlocker = pi_caller(next, next_tid);
            }
            assert_eq!(deferred.len, 3);
            assert_eq!(deferred.entries[2], (HOME, low as u32));
            // The last owner's unlock with no kernel waiter stores 0.
            assert!(matches!(
                unlock_pi_locked(&mut b, &word, &unlocker, &mut deferred),
                Ok(PiUnlocked::Done)
            ));
            assert_eq!(word.value.get(), 0);
            assert_eq!(deferred.len, 3);
        }
        drain_pi_test_bucket(&bucket);
        drop(bucket);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_pi_locked_steps_fault_in_and_wait_for_a_slot() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        const WORD_KEY: FutexKey = (0x7870_0000, 0xb200);
        const OWNER_TID: u32 = 0x77;
        let other_owner: ProcessId = 0x7871;
        let caller = pi_caller(0x7870, 0x70);
        let bucket = new_test_bucket();
        {
            let mut b = bucket.lock();
            let (mut prepared, mut retired) = (None, None);

            // Review D2-1: a free word on a copy-on-write page. The take
            // reports the fault instead of resolving it under the lock, and
            // takes nothing; once faulted in, it takes the lock.
            let word = TestWord::new(0);
            word.fault.set(true);
            assert!(matches!(
                pi_take_or_attach_locked(
                    &mut b, &word, WORD_KEY, None, caller.pid, caller.tid, false, 0, None,
                ),
                Err(FutexError::WordFault)
            ));
            assert_eq!(word.value.get(), 0);
            assert!(b.pi_owner.is_none());
            word.fault.set(false);
            assert!(matches!(
                pi_take_or_attach_locked(
                    &mut b, &word, WORD_KEY, None, caller.pid, caller.tid, false, 0, None,
                ),
                Ok(PiTake::Taken)
            ));
            assert_eq!(word.value.get(), caller.tid);

            // Review D2-2: at the per-futex waiter bound a locker waits for a
            // slot (Full) instead of failing with ENOMEM, and is not queued.
            b.set_pi_owner(Some(PiOwner {
                pid: other_owner,
                tid: OWNER_TID,
                fixup: false,
            }));
            b.waiter_count = MAX_FUTEX_WAITERS_PER_BUCKET;
            word.value.set(OWNER_TID | FUTEX_WAITERS);
            let full = pi_lock_locked(
                &mut b,
                WORD_KEY,
                None,
                &word,
                &caller,
                PiPriority::new(SchedClass::RealTime, 9),
                (OWNER_TID, None),
                false,
                &mut prepared,
                &mut retired,
            );
            assert!(matches!(full, Ok(PiLocked::Full)));
            assert!(b.pi_waiters.is_empty());
            assert_eq!(b.waiter_count, MAX_FUTEX_WAITERS_PER_BUCKET);
            assert_eq!(word.value.get(), OWNER_TID | FUTEX_WAITERS);
            b.waiter_count = 0;

            // Review D4: the caller holds the lock by an owner-death hand-off
            // whose fixup an earlier call could not finish; the word still
            // names the dead owner. LOCK_PI finishes the fixup and reports
            // the lock taken instead of queueing behind itself; a fault is
            // retried like any other.
            b.set_pi_owner(Some(PiOwner {
                pid: caller.pid,
                tid: caller.tid,
                fixup: true,
            }));
            word.value.set(OWNER_TID | FUTEX_WAITERS);
            word.fault.set(true);
            let faulted = pi_lock_locked(
                &mut b,
                WORD_KEY,
                None,
                &word,
                &caller,
                PiPriority::new(SchedClass::RealTime, 9),
                (OWNER_TID, None),
                false,
                &mut prepared,
                &mut retired,
            );
            assert!(matches!(faulted, Err(FutexError::WordFault)));
            assert_eq!(b.pi_owner.map(|o| o.fixup), Some(true));
            word.fault.set(false);
            let fixed = pi_lock_locked(
                &mut b,
                WORD_KEY,
                None,
                &word,
                &caller,
                PiPriority::new(SchedClass::RealTime, 9),
                (OWNER_TID, None),
                false,
                &mut prepared,
                &mut retired,
            );
            assert!(matches!(fixed, Ok(PiLocked::Acquired)));
            assert_eq!(
                word.value.get(),
                FUTEX_OWNER_DIED | caller.tid | FUTEX_WAITERS
            );
            // Nobody waits: the word alone names the owner now.
            assert!(b.pi_owner.is_none() && b.pi_waiters.is_empty());
            assert_eq!(b.waiter_count, 0);
            assert!(prepared.is_none() && retired.is_none());
        }
        drain_pi_test_bucket(&bucket);
        drop(bucket);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_pi_owner_death_hands_the_lock_over_with_a_pending_fixup() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        const HOME: FutexKey = (1, 0xb100);
        const ORIGIN: FutexKey = (2, 0xa100);
        let owner: ProcessId = 0x7830;
        let (pa, pb) = (0x7831, 0x7832);
        let bucket = new_test_bucket();
        {
            let mut b = bucket.lock();
            b.set_pi_owner(Some(PiOwner {
                pid: owner,
                tid: 0x30,
                fixup: false,
            }));
            let wa = pi_waiter(HOME, b.next_pi_seq(), 10);
            let wb = pi_waiter(ORIGIN, b.next_pi_seq(), 3);
            queue_pi_waiters(&mut b, &[(pa, wa), (pb, wb)]);
            let mut deferred = FutexDeferredWakes::new();

            // Another task's death changes nothing.
            assert_eq!(pi_owner_died_locked(&mut b, 0x7839, &mut deferred), None);
            assert_eq!(deferred.len, 0);

            // The owner died: the top waiter owns the lock and stores its
            // own TID in the word when it runs (exit_pi_state_list + fixup).
            assert_eq!(
                pi_owner_died_locked(&mut b, owner, &mut deferred),
                Some(Some(pb))
            );
            assert_eq!(
                b.pi_owner,
                Some(PiOwner {
                    pid: pb,
                    tid: wb.tid,
                    fixup: true
                })
            );
            assert!(PI_GRANT_MARKS.is_set(pb) && wake_mark_is_set(pb));
            assert_eq!(deferred.entries[0], (ORIGIN, pb as u32));
            // Lockers queue behind the pending hand-off whatever the word,
            // still naming the dead owner, says.
            assert_eq!(
                pi_lock_step(
                    0x30 | FUTEX_WAITERS,
                    0x99,
                    b.pi_owner.map(PiStateView::from),
                    false
                ),
                PiLockStep::Join
            );

            // The new owner died before its fixup: the next waiter gets it.
            assert_eq!(
                pi_owner_died_locked(&mut b, pb, &mut deferred),
                Some(Some(pa))
            );
            assert_eq!(b.pi_owner.map(|o| (o.pid, o.fixup)), Some((pa, true)));
            // A pending fixup keeps the state with nobody waiting ...
            assert!(b.pi_waiters.is_empty());
            assert_eq!(b.settle_pi_state(), None);
            assert!(b.pi_owner.is_some());
            // ... until the heir stores its TID. The word still names the
            // first (non-robust) owner; the heir sees OWNER_DIED all the same
            // (review D5). Another task's fixup step changes nothing.
            let word = TestWord::new(0x30 | FUTEX_WAITERS);
            assert!(matches!(
                pi_fixup_locked(&mut b, &word, &pi_caller(pb, wb.tid)),
                Ok(true)
            ));
            assert_eq!(b.pi_owner.map(|o| (o.pid, o.fixup)), Some((pa, true)));
            assert_eq!(word.value.get(), 0x30 | FUTEX_WAITERS);
            assert!(matches!(
                pi_fixup_locked(&mut b, &word, &pi_caller(pa, wa.tid)),
                Ok(true)
            ));
            assert_eq!(word.value.get(), FUTEX_OWNER_DIED | FUTEX_WAITERS | wa.tid);
            assert_eq!(b.pi_owner, None);

            // An owner death with nobody waiting drops the state; the word
            // keeps what the robust walk wrote.
            b.set_pi_owner(Some(PiOwner {
                pid: pa,
                tid: wa.tid,
                fixup: false,
            }));
            assert_eq!(pi_owner_died_locked(&mut b, pa, &mut deferred), Some(None));
            assert_eq!(b.pi_owner, None);
            assert_eq!(deferred.len, 2);
        }
        drain_pi_test_bucket(&bucket);
        drop(bucket);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_pi_requeue_pi_records_are_refused_by_plain_wakes_and_requeues() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        const SOURCE: FutexKey = (1, 0xc000);
        const PI_WORD: FutexKey = (2, 0xd000);
        const ELSEWHERE: FutexKey = (3, 0xe000);
        let (rq_pid, plain_pid, pi_pid) = (0x7841u32, 0x7842u32, 0x7843);

        // A requeue-PI record names the PI futex and sleeps where it is.
        let rq = FutexWaiterRecord::requeue_pi(PI_WORD, rq_pid);
        assert!(rq.is_requeue_pi());
        assert_eq!(rq.requeue_pi_target(), Some(PI_WORD));
        assert_eq!(rq.sleep_origin(SOURCE), SOURCE);
        // A plain record that a requeue moved here sleeps on its origin.
        let plain = record(ELSEWHERE, plain_pid, FUTEX_BITSET_MATCH_ANY);
        assert!(!plain.is_requeue_pi());
        assert_eq!(plain.requeue_pi_target(), None);
        assert_eq!(plain.sleep_origin(SOURCE), ELSEWHERE);

        let bucket = new_test_bucket();
        {
            let mut b = bucket.lock();
            assert!(!plain_op_refused(&b));
            queue_records(&mut b, &[plain, rq]);
            // FUTEX_WAKE, WAKE_OP and the plain requeues refuse the word
            // (Linux: EINVAL on a waiter with an rt_waiter).
            assert!(b.has_requeue_pi_waiters());
            assert!(plain_op_refused(&b));
            // Even a direct bitset scan cannot select it: its mask is empty.
            let mut deferred = FutexDeferredWakes::new();
            assert_eq!(
                take_waiters_locked(
                    &mut b,
                    SOURCE,
                    usize::MAX,
                    FUTEX_BITSET_MATCH_ANY,
                    &mut deferred
                ),
                1
            );
            assert!(wake_mark_is_set(plain_pid as ProcessId));
            assert!(!wake_mark_is_set(rq_pid as ProcessId));
            assert_eq!(b.waiters.len(), 1);
            assert_eq!(deferred.entries[0], (ELSEWHERE, plain_pid));

            // PI waiters on the word refuse plain wakes as well.
            b.waiters.clear_retaining_capacity();
            assert!(!plain_op_refused(&b));
            queue_pi_waiters(&mut b, &[(pi_pid, pi_waiter(SOURCE, 0, 9))]);
            b.set_pi_owner(Some(PiOwner {
                pid: 0x7844,
                tid: 0x44,
                fixup: false,
            }));
            assert!(plain_op_refused(&b));
        }
        drain_pi_test_bucket(&bucket);
        drop(bucket);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_pi_cmp_requeue_pi_moves_only_waiters_for_its_pi_futex() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        // Cross-space requeue-PI: SOURCE, PI_WORD, and OTHER_PI live in
        // distinct futex spaces (with PI_WORD and OTHER_PI sharing the same
        // intra-object byte offset 0xd100 to verify full FutexKey matching).
        const SOURCE: FutexKey = (5, 0xc100);
        const PI_WORD: FutexKey = (9, 0xd100);
        const OTHER_PI: FutexKey = (13, 0xd100);
        let (top, second, third, other, gone, owner_waiter, crowded) =
            (0x7851, 0x7852, 0x7853, 0x7854, 0x7855, 0x7856, 0x7857);
        let src = new_test_bucket();
        let tgt = new_test_bucket();
        {
            let mut s = src.lock();
            let mut t = tgt.lock();
            queue_records(
                &mut s,
                &[
                    FutexWaiterRecord::requeue_pi(PI_WORD, top as u32),
                    FutexWaiterRecord::requeue_pi(PI_WORD, second as u32),
                    FutexWaiterRecord::requeue_pi(PI_WORD, gone as u32),
                    FutexWaiterRecord::requeue_pi(PI_WORD, third as u32),
                    FutexWaiterRecord::requeue_pi(OTHER_PI, other as u32),
                ],
            );
            s.waiter_count = 5;
            t.pi_waiters
                .try_reserve(MAX_FUTEX_WAITERS_PER_BUCKET)
                .expect("GAP-5 PI test target backing");
            // TID = low byte of the PID, priority = its low nibble; `gone`
            // died inside its wait.
            let mut info = |pid: ProcessId, _requeued: bool| {
                (pid != gone).then_some((
                    pid as u32 & 0xff,
                    PiPriority::new(SchedClass::RealTime, (pid & 0xf) as u8),
                ))
            };
            let mut deferred = FutexDeferredWakes::new();

            // The top waiter must have named this PI futex (else EINVAL).
            assert_eq!(
                requeue_pi_top_locked(&mut s, OTHER_PI, &mut info),
                Err(FutexError::InvalidOperation)
            );
            assert_eq!(
                requeue_pi_top_locked(&mut s, PI_WORD, &mut info),
                Ok(Some((top, 0x51, PiPriority::new(SchedClass::RealTime, 1))))
            );

            // The proxy lock took the PI futex for it: it wakes as the owner
            // and the requeued waiters attach to its PI state.
            s.waiters.pop_front_retaining_capacity();
            let granted = PiWaiter {
                origin: SOURCE,
                seq: t.next_pi_seq(),
                tid: 0x51,
                priority: PiPriority::new(SchedClass::RealTime, 1),
            };
            grant_pi_waiter_locked(&mut t, top, granted, false, &mut deferred);
            assert!(PI_GRANT_MARKS.is_set(top));
            assert_eq!(deferred.entries[0], (SOURCE, top as u32));

            // nr_requeue 2: `second` moves, the dead `gone` is dropped
            // uncounted, `third` moves. They keep sleeping on the source.
            assert_eq!(
                requeue_pi_move_locked(
                    &mut s,
                    SOURCE,
                    &mut t,
                    PI_WORD,
                    2,
                    &mut info,
                    &mut deferred
                ),
                Ok(2)
            );
            for (pid, seq) in [(second, 1), (third, 2)] {
                let waiter = t.pi_waiters.get(&pid).copied().expect("requeued waiter");
                assert_eq!((waiter.origin, waiter.seq), (SOURCE, seq));
                assert!(!wake_mark_is_set(pid));
            }
            assert!(!t.pi_waiters.contains_key(&gone));
            assert_eq!(s.waiter_count, 5, "physical attachments stay on the source");
            assert_eq!(deferred.len, 1);

            // A waiter for another PI futex stops the requeue with EINVAL
            // and stays where it is.
            assert_eq!(
                requeue_pi_move_locked(
                    &mut s,
                    SOURCE,
                    &mut t,
                    PI_WORD,
                    5,
                    &mut info,
                    &mut deferred
                ),
                Err(FutexError::InvalidOperation)
            );
            assert_eq!(s.waiters.len(), 1);
            s.waiters.clear_retaining_capacity();

            // A waiter that owns the PI futex is woken with EDEADLK.
            queue_records(
                &mut s,
                &[FutexWaiterRecord::requeue_pi(PI_WORD, owner_waiter as u32)],
            );
            clear_wait_marks(owner_waiter);
            let saved_owner = t.pi_owner;
            t.set_pi_owner(Some(PiOwner {
                pid: owner_waiter,
                tid: 0x56,
                fixup: false,
            }));
            assert_eq!(
                requeue_pi_move_locked(
                    &mut s,
                    SOURCE,
                    &mut t,
                    PI_WORD,
                    1,
                    &mut info,
                    &mut deferred
                ),
                Err(FutexError::Deadlock)
            );
            assert!(PI_DEADLOCK_MARKS.is_set(owner_waiter) && wake_mark_is_set(owner_waiter));
            assert!(!PI_GRANT_MARKS.is_set(owner_waiter));
            assert_eq!(deferred.entries[1], (SOURCE, owner_waiter as u32));
            t.set_pi_owner(saved_owner);

            // A PI futex at its waiter bound: woken without the lock (EAGAIN
            // in the waiter) and still counted.
            let mut filler = 0x7a00;
            while t.pi_waiters.len() < MAX_FUTEX_WAITERS_PER_BUCKET {
                let seq = t.next_pi_seq();
                assert!(insert_pi_waiter_locked(
                    &mut t.pi_waiters,
                    filler,
                    pi_waiter(SOURCE, seq, 30)
                ));
                filler += 1;
            }
            queue_records(
                &mut s,
                &[FutexWaiterRecord::requeue_pi(PI_WORD, crowded as u32)],
            );
            assert_eq!(
                requeue_pi_move_locked(
                    &mut s,
                    SOURCE,
                    &mut t,
                    PI_WORD,
                    1,
                    &mut info,
                    &mut deferred
                ),
                Ok(1)
            );
            assert!(wake_mark_is_set(crowded));
            assert!(!PI_GRANT_MARKS.is_set(crowded) && !PI_DEADLOCK_MARKS.is_set(crowded));
            assert!(!t.pi_waiters.contains_key(&crowded));
            assert_eq!(deferred.entries[2], (SOURCE, crowded as u32));
            assert!(s.waiters.is_empty());
        }
        drain_pi_test_bucket(&src);
        drain_pi_test_bucket(&tgt);
        drop(src);
        drop(tgt);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_pi_requeue_pi_wait_results_follow_linux() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        // Ended before any requeue (handle_early_requeue_pi_wakeup).
        assert_eq!(
            early_requeue_pi_error(WaitOutcome::TimedOut),
            FutexError::TimedOut
        );
        assert_eq!(
            early_requeue_pi_error(WaitOutcome::Woken),
            FutexError::WouldBlock
        );
        assert_eq!(
            early_requeue_pi_error(WaitOutcome::Interrupted),
            FutexError::Interrupted
        );
        // Resolved by a requeuer or a hand-off: owner, EDEADLK, or woken
        // without the lock. (No bucket exists for this key, so a grant needs
        // no fixup.)
        let caller = PiCaller {
            pid: 0x7861,
            tid: 0x61,
            ns: None,
        };
        let key2: FutexKey = (0x7860_0000, 0xd300);
        clear_wait_marks(caller.pid);
        assert_eq!(
            requeue_pi_resolved(key2, key2.1, &caller),
            Err(FutexError::WouldBlock)
        );
        PI_DEADLOCK_MARKS.set(caller.pid);
        assert_eq!(
            requeue_pi_resolved(key2, key2.1, &caller),
            Err(FutexError::Deadlock)
        );
        clear_wait_marks(caller.pid);
        PI_GRANT_MARKS.set(caller.pid);
        assert_eq!(requeue_pi_resolved(key2, key2.1, &caller), Ok(0));
        // A new wait starts with every outcome mark clear.
        clear_wait_marks(caller.pid);
        assert!(!PI_GRANT_MARKS.is_set(caller.pid));
        assert!(!PI_DEADLOCK_MARKS.is_set(caller.pid));
        assert!(!wake_mark_is_set(caller.pid));
    }

    #[test]
    fn futex_pi_requeue_pi_signals_restart_before_the_requeue_and_end_it_after() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        const SOURCE: FutexKey = (0x7880_0001, 0xc300);
        const PI_WORD: usize = 0xd400;
        let key2: FutexKey = (0x7880_0000, PI_WORD);
        let caller = pi_caller(0x7881, 0x81);
        let pid = caller.pid;
        let source = new_test_bucket();
        let on_source = || source.lock().record_position(pid as u32).is_some();
        let wait_state = |outcome, signal, give_up| {
            requeue_pi_wait_state(&source, key2, key2.1, &caller, outcome, signal, give_up)
        };
        clear_wait_marks(pid);
        let record = FutexWaiterRecord::requeue_pi(key2, pid as u32);
        queue_records(&mut source.lock(), &[record]);

        // Before the requeue: a handler signal cleanly unqueues the waiter from
        // the source and returns RestartNoIntr so the kernel delivers the signal
        // handler and unconditionally restarts FUTEX_WAIT_REQUEUE_PI (ERESTARTNOINTR);
        // a wake for no reason is EAGAIN and a timeout ETIMEDOUT.
        assert_eq!(
            wait_state(WaitOutcome::Woken, true, false),
            Some(Err(FutexError::RestartNoIntr))
        );
        assert!(!on_source());
        queue_records(&mut source.lock(), &[record]);
        assert_eq!(
            wait_state(WaitOutcome::Woken, true, true),
            Some(Err(FutexError::RestartNoIntr))
        );
        assert!(!on_source());
        queue_records(&mut source.lock(), &[record]);
        assert_eq!(
            wait_state(WaitOutcome::Woken, false, false),
            Some(Err(FutexError::WouldBlock))
        );
        assert!(!on_source());
        queue_records(&mut source.lock(), &[record]);
        assert_eq!(
            wait_state(WaitOutcome::TimedOut, false, false),
            Some(Err(FutexError::TimedOut))
        );
        assert!(!on_source());

        // After the requeue the waiter is a PI waiter of the target. A wake
        // for no reason keeps it waiting for the lock; a handler signal is
        // EAGAIN (Linux EWOULDBLOCK) and it leaves the PI futex, whose state
        // goes with its last waiter.
        let target = get_or_create_bucket(key2).expect("GAP-5 PI test target");
        {
            let mut t = target.lock();
            t.set_pi_owner(Some(PiOwner {
                pid: 0x7882,
                tid: 0x82,
                fixup: false,
            }));
            queue_pi_waiters(&mut t, &[(pid, pi_waiter(SOURCE, 0, 9))]);
        }
        assert_eq!(wait_state(WaitOutcome::Woken, false, false), None);
        assert!(target.lock().pi_waiters.contains_key(&pid));
        assert_eq!(
            wait_state(WaitOutcome::Woken, true, false),
            Some(Err(FutexError::WouldBlock))
        );
        {
            let t = target.lock();
            assert!(t.pi_waiters.is_empty() && t.pi_owner.is_none());
        }
        assert!(lookup_bucket(key2).is_none());

        drop(target);
        cleanup_global_test_bucket(key2);
        drain_test_bucket(&source);
        drop(source);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_pi_list_pointers_carry_the_pi_bit() {
        // Linux fetch_robust_entry: bit 0 of a list pointer marks a PI
        // futex; the node itself is the pointer without it.
        assert_eq!(robust_entry(0x7000_1000), (0x7000_1000, false));
        assert_eq!(robust_entry(0x7000_1001), (0x7000_1000, true));
        let (node, pi) = robust_entry(0x7000_1001);
        assert!(pi && robust_user_range(node, size_of::<usize>(), align_of::<usize>()));
        assert!(!robust_user_range(
            0x7000_1001,
            size_of::<usize>(),
            align_of::<usize>()
        ));
    }

    #[test]
    fn futex_parity_existing_bucket_fast_path_bypasses_busy_sibling_permit() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        let space = 0x1900_1000;
        let existing_key = (space, 0x1000);
        let missing_key = (space, 0x2000);

        let live = get_or_create_bucket(existing_key).expect("seed live bucket");
        let sibling = FutexPreparePermit::try_acquire(space).expect("sibling holds gate");

        let fast = get_or_create_live_bucket_fast(existing_key, None)
            .expect("existing live bucket must bypass busy sibling permit");
        assert!(Arc::ptr_eq(&live, &fast));

        let fast_pi = get_or_create_live_bucket_fast_killable(existing_key, None, 42, None)
            .expect("killable fast path must bypass busy sibling permit");
        assert!(Arc::ptr_eq(&live, &fast_pi));

        // Creating a brand-new bucket in the same space still serializes on the
        // per-space preparation gate.
        assert!(matches!(
            get_or_create_live_bucket_fast(missing_key, None),
            Err(FutexError::TooManyBuckets)
        ));

        drop(sibling);
        let created = get_or_create_live_bucket_fast(missing_key, None)
            .expect("missing bucket creates once sibling releases gate");
        assert!(!Arc::ptr_eq(&live, &created));

        drop(fast_pi);
        drop(fast);
        drop(live);
        drop(created);
        cleanup_global_test_bucket(existing_key);
        cleanup_global_test_bucket(missing_key);
        assert_eq!(active_futex_count(), 0);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_existing_bucket_fast_path_succeeds_when_prepare_gate_registry_full() {
        use alloc::vec::Vec;

        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        let space = 0x1900_2000;
        let existing_key = (space, 0x1000);
        let missing_key = (space, 0x2000);

        let live = get_or_create_bucket(existing_key).expect("seed live bucket");

        let mut held = Vec::new();
        held.try_reserve_exact(FUTEX_PREPARE_GATE_COUNT)
            .expect("gate ledger");
        for index in 0..FUTEX_PREPARE_GATE_COUNT {
            held.push(
                FutexPreparePermit::try_acquire(0x1910_0000 + index as ProcessId)
                    .expect("fill gate registry"),
            );
        }

        let fast = get_or_create_live_bucket_fast(existing_key, None)
            .expect("existing live bucket must succeed even when gate registry is full");
        assert!(Arc::ptr_eq(&live, &fast));

        assert!(matches!(
            get_or_create_live_bucket_fast(missing_key, None),
            Err(FutexError::TooManyBuckets)
        ));

        drop(held);
        drop(fast);
        drop(live);
        cleanup_global_test_bucket(existing_key);
        assert_eq!(active_futex_count(), 0);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_fast_path_recreates_after_tombstone_and_enforces_per_space_cap() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        let space = 0x1900_3000;
        let key0 = (space, 0x1000);

        let first = get_or_create_live_bucket_fast(key0, None).expect("initial bucket");
        cleanup_empty_bucket(key0, &first);
        assert!(first.lock().unlinked);
        assert!(lookup_live_bucket(key0).is_none());

        let recreated = get_or_create_live_bucket_fast(key0, None)
            .expect("tombstoned key must recreate via slow path");
        assert!(!Arc::ptr_eq(&first, &recreated));
        assert!(!recreated.lock().unlinked);
        drop(first);

        for index in 1..MAX_FUTEX_BUCKETS_PER_SPACE {
            let key = (space, 0x1000 + index);
            drop(get_or_create_live_bucket_fast(key, None).expect("fill per-space cap"));
        }

        // Joining an already-resident key at the per-space cap succeeds without
        // consuming a slot, while a new key beyond the cap is still rejected.
        let at_cap = get_or_create_live_bucket_fast(key0, None)
            .expect("existing bucket at per-space cap must still succeed");
        assert!(Arc::ptr_eq(&recreated, &at_cap));
        assert!(matches!(
            get_or_create_live_bucket_fast((space, 0x2000 + MAX_FUTEX_BUCKETS_PER_SPACE), None),
            Err(FutexError::TooManyBuckets)
        ));

        drop(at_cap);
        drop(recreated);
        for index in 0..MAX_FUTEX_BUCKETS_PER_SPACE {
            cleanup_global_test_bucket((space, 0x1000 + index));
        }
        assert_eq!(active_futex_count(), 0);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_publish_plain_waiter_fast_path_growth_mismatch_and_fault_in() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        let space = 0x1900_4000;
        let uaddr = 0x4000;
        let key = (space, uaddr);
        let word = TestWord::new(7);

        let record = |pid: u32| FutexWaiterRecord::plain(key, pid, FUTEX_BITSET_MATCH_ANY);

        // Waiter 1 creates the bucket via the slow path and grows waiter list 0 -> 4.
        let (bucket, queue) = publish_plain_waiter_with(key, None, record(1), 7, &word, || Ok(()))
            .expect("cold waiter publish");
        assert_eq!(bucket.lock().waiters.capacity(), 4);

        // Hold the space's preparation gate: waiters that fit in existing
        // capacity (2..=4) publish via the zero-alloc single-lock fast path
        // without touching FUTEX_PREPARE_GATES.
        let sibling = FutexPreparePermit::try_acquire(space).expect("sibling holds gate");
        for pid in 2..=4u32 {
            let (b, _) = publish_plain_waiter_with(key, None, record(pid), 7, &word, || Ok(()))
                .expect("spare-capacity fast-path publish without permit");
            assert!(Arc::ptr_eq(&bucket, &b));
        }
        assert_eq!(bucket.lock().waiter_count, 4);
        assert_eq!(bucket.lock().waiters.len(), 4);

        // Waiter 5 needs waiter-list growth (4 -> 8): RF180-47 serializes
        // detached backing allocation on FutexPreparePermit, so while `sibling`
        // holds the gate this must fail bounded without amplifying heap use.
        let before_growth_reject = mm::heap_class_snapshot(HeapClass::Futex);
        assert!(matches!(
            publish_plain_waiter_with(key, None, record(5), 7, &word, || Ok(())),
            Err(FutexError::TooManyBuckets)
        ));
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::Futex),
            before_growth_reject
        );
        assert_eq!(bucket.lock().waiter_count, 4);

        // Release the sibling gate: waiter 5 grows 4 -> 8 under the permit and
        // releases the permit before returning.
        drop(sibling);
        let (b5, _) = publish_plain_waiter_with(key, None, record(5), 7, &word, || Ok(()))
            .expect("growth publish succeeds once permit is free");
        assert!(Arc::ptr_eq(&bucket, &b5));
        assert_eq!(bucket.lock().waiters.capacity(), 8);

        // Re-hold the sibling gate: waiters 6 (spare capacity), mismatch, and
        // fault-in retry on the still-live bucket with spare capacity all
        // bypass FUTEX_PREPARE_GATES cleanly.
        let sibling = FutexPreparePermit::try_acquire(space).expect("sibling re-holds gate");
        let (b6, _) = publish_plain_waiter_with(key, None, record(6), 7, &word, || Ok(()))
            .expect("post-growth fast-path publish without permit");
        assert!(Arc::ptr_eq(&bucket, &b6));
        assert_eq!(bucket.lock().waiter_count, 6);

        assert!(matches!(
            publish_plain_waiter_with(key, None, record(7), 99, &word, || Ok(())),
            Err(FutexError::WouldBlock)
        ));
        assert_eq!(bucket.lock().waiter_count, 6);
        assert_eq!(bucket.lock().waiters.len(), 6);

        word.fault.set(true);
        let mut fault_ins = 0usize;
        let (b_fault, _) = publish_plain_waiter_with(key, None, record(8), 7, &word, || {
            fault_ins += 1;
            word.fault.set(false);
            Ok(())
        })
        .expect("fault-in retry on live bucket with spare capacity without permit");
        assert_eq!(fault_ins, 1);
        assert!(Arc::ptr_eq(&bucket, &b_fault));
        assert_eq!(bucket.lock().waiter_count, 7);
        assert_eq!(bucket.lock().waiters.len(), 7);

        drop(sibling);
        drop(b5);
        drop(b6);
        drop(b_fault);
        {
            let mut b = bucket.lock();
            b.waiter_count = 0;
            b.waiters.clear_retaining_capacity();
            drop(b.waiters.take_empty_capacity());
        }
        cleanup_empty_bucket(key, &bucket);
        drop(queue);
        drop(bucket);
        assert_eq!(active_futex_count(), 0);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_cold_bucket_fault_recovery_does_not_exhaust_revalidate_budget() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        let space = 0x1900_5000;
        let uaddr = 0x5000;
        let key = (space, uaddr);
        let record = FutexWaiterRecord::plain(key, 11, FUTEX_BITSET_MATCH_ANY);

        // Case A: mapping stabilizes on the 16th (final) fault-in callback.
        // Each fault cleans up the cold bucket and forces a fresh 0 -> 4 growth,
        // which must not consume the race-retry budget and falsely yield ENOMEM.
        let word = TestWord::new(42);
        word.fault.set(true);
        let mut fault_ins = 0usize;
        let (bucket, queue) = publish_plain_waiter_with(key, None, record, 42, &word, || {
            fault_ins += 1;
            if fault_ins == FUTEX_REVALIDATE_RETRIES {
                word.fault.set(false);
            }
            Ok(())
        })
        .expect("16th cold-bucket fault-in stabilization must succeed");
        assert_eq!(fault_ins, FUTEX_REVALIDATE_RETRIES);
        assert_eq!(bucket.lock().waiter_count, 1);
        {
            let mut b = bucket.lock();
            b.waiter_count = 0;
            b.waiters.clear_retaining_capacity();
            drop(b.waiters.take_empty_capacity());
        }
        cleanup_empty_bucket(key, &bucket);
        drop(queue);
        drop(bucket);
        assert_eq!(active_futex_count(), 0);

        // Case B: persistent word fault must report EFAULT after
        // FUTEX_REVALIDATE_RETRIES fault-ins, never false ENOMEM.
        let persistent = TestWord::new(42);
        persistent.fault.set(true);
        let mut persistent_fault_ins = 0usize;
        assert!(matches!(
            publish_plain_waiter_with(key, None, record, 42, &persistent, || {
                persistent_fault_ins += 1;
                Ok(())
            }),
            Err(FutexError::Fault)
        ));
        assert_eq!(persistent_fault_ins, FUTEX_REVALIDATE_RETRIES);
        assert_eq!(active_futex_count(), 0);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_plain_waiter_preallocates_and_avoids_spurious_enomem_on_tombstone() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        let space = 0x1900_6000;
        let key = (space, 0x6000);
        let record = FutexWaiterRecord::plain(key, 601, FUTEX_BITSET_MATCH_ANY);

        // 1. Cold creation via `get_or_create_plain_waiter_bucket_after_miss` must
        // publish a bucket whose waiter list AND wait queue backing are both
        // pre-sized (`capacity == 4`), eliminating second-permit round-trips.
        let cold = get_or_create_plain_waiter_bucket_after_miss(key, None)
            .expect("cold plain-waiter bucket creation");
        assert_eq!(cold.lock().waiters.capacity(), 4);
        assert_eq!(cold.lock().queue.waiters_capacity_for_test(), 4);
        cleanup_empty_bucket(key, &cold);
        assert!(cold.lock().unlinked);

        // 2. When `PlainPublish::Retry` encounters a tombstoned (`unlinked == true`)
        // bucket and the user word already changed, it must short-circuit on the
        // first retry with `WouldBlock` (`-EAGAIN`), never spinning or returning ENOMEM.
        let mismatched_word = TestWord::new(1);
        let mut mismatch_calls = 0usize;
        assert!(matches!(
            publish_plain_waiter_with_acquire(
                key,
                record,
                2,
                &mismatched_word,
                || Ok(()),
                || {
                    mismatch_calls += 1;
                    Ok(cold.clone())
                }
            ),
            Err(FutexError::WouldBlock)
        ));
        assert_eq!(mismatch_calls, 1);

        // 3. Even if every attempt observes a tombstoned bucket while `*word == expected`
        // for the full `FUTEX_REVALIDATE_RETRIES` budget, `publish_plain_waiter_with_acquire`
        // must return `WouldBlock` (`-EAGAIN`), never spurious `TooManyBuckets` (`-ENOMEM`).
        let matching_word = TestWord::new(2);
        let mut tombstone_calls = 0usize;
        assert!(matches!(
            publish_plain_waiter_with_acquire(
                key,
                record,
                2,
                &matching_word,
                || Ok(()),
                || {
                    tombstone_calls += 1;
                    Ok(cold.clone())
                }
            ),
            Err(FutexError::WouldBlock)
        ));
        assert_eq!(tombstone_calls, FUTEX_REVALIDATE_RETRIES);

        drop(cold);
        assert_eq!(active_futex_count(), 0);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_bounded_deferred_batch_and_high_concurrency_limits() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        assert!(MAX_FUTEX_WAITERS_PER_BUCKET >= 512);
        assert!(FUTEX_REVALIDATE_RETRIES >= 128);
        assert!(
            core::mem::size_of::<FutexDeferredWakes>() <= 2560,
            "FutexDeferredWakes must stay compact on the 16 KiB kernel stack"
        );

        // Foreign records exceeding FUTEX_DEFERRED_WAKES must stop cleanly without panicking,
        // leaving remaining records in the bucket for the next batch pass in wake_key().
        const HOME: FutexKey = (99, 0x1000);
        const ORIGIN: FutexKey = (99, 0x2000);
        let total = FUTEX_DEFERRED_WAKES + 10;
        let bucket = new_test_bucket();
        {
            let mut b = bucket.lock();
            b.waiters
                .try_reserve_exact(total)
                .expect("reserve foreign records");
            for i in 0..total {
                b.waiters
                    .push_back_reserved(record(ORIGIN, 1000 + i as u32, FUTEX_BITSET_MATCH_ANY))
                    .expect("push foreign record");
            }
            let mut batch1 = FutexDeferredWakes::new();
            let taken1 =
                take_waiters_locked(&mut b, HOME, total, FUTEX_BITSET_MATCH_ANY, &mut batch1);
            assert_eq!(taken1, FUTEX_DEFERRED_WAKES);
            assert!(batch1.is_full());
            assert_eq!(b.waiters.len(), 10);

            let mut batch2 = FutexDeferredWakes::new();
            let taken2 =
                take_waiters_locked(&mut b, HOME, total, FUTEX_BITSET_MATCH_ANY, &mut batch2);
            assert_eq!(taken2, 10);
            assert!(!batch2.is_full());
            assert!(b.waiters.is_empty());
        }
        drain_test_bucket(&bucket);
    }

    #[test]
    fn futex_pi_requeue_pi_move_stops_before_deferred_overflow() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        const SRC: FutexKey = (101, 0x1000);
        const TGT: FutexKey = (101, 0x2000);
        let total = FUTEX_DEFERRED_WAKES + 5;
        let src = new_test_bucket();
        let tgt = new_test_bucket();
        {
            let mut sb = src.lock();
            sb.waiters
                .try_reserve_exact(total)
                .expect("reserve requeue-pi records");
            for i in 0..total {
                sb.waiters
                    .push_back_reserved(FutexWaiterRecord::requeue_pi(TGT, 2000 + i as u32))
                    .expect("push requeue-pi record");
            }
            // Target has a PI owner but zero PI-waiter capacity, so every waiter
            // falls back to a deferred EAGAIN wake.
            let mut tb = tgt.lock();
            tb.set_pi_owner(Some(PiOwner {
                pid: 999,
                tid: 999,
                fixup: false,
            }));
            let mut info = |pid: ProcessId, _fits: bool| {
                Some((pid as u32, PiPriority::new(SchedClass::Fair, 120)))
            };
            let mut batch1 = FutexDeferredWakes::new();
            let moved1 =
                requeue_pi_move_locked(&mut sb, SRC, &mut tb, TGT, total, &mut info, &mut batch1)
                    .expect("batch1 must not panic on >64 fallback wakes");
            assert_eq!(moved1, FUTEX_DEFERRED_WAKES);
            assert!(batch1.is_full());
            assert_eq!(sb.waiters.len(), 5);

            let mut batch2 = FutexDeferredWakes::new();
            let moved2 =
                requeue_pi_move_locked(&mut sb, SRC, &mut tb, TGT, 5, &mut info, &mut batch2)
                    .expect("batch2 drains remaining waiters");
            assert_eq!(moved2, 5);
            assert!(!batch2.is_full());
            assert!(sb.waiters.is_empty());
            tb.set_pi_owner(None);
        }
        drain_test_bucket(&src);
        drain_test_bucket(&tgt);
        drop(src);
        drop(tgt);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_waitv_origin_take_moved_record_sharded() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        const SPACE: usize = 0x5050;
        const ORIG_A: FutexKey = (SPACE, 0x1000);
        const ORIG_B: FutexKey = (SPACE, 0x2000);
        const DEST: FutexKey = (SPACE, 0x3000);
        const PID: u32 = 4242;

        let mut attempts = 0;
        let miss = with_stable_requeue_scan::<()>(|| {
            attempts += 1;
            if attempts == 1 {
                FUTEX_REQUEUE_SEQ.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (simulated move)
            } else {
                assert!(FUTEX_REQUEUE_GATE.try_read().is_none());
            }
            None
        });
        assert!(miss.is_none());
        assert_eq!(attempts, 2);

        let dest_bucket = get_or_create_bucket(DEST).expect("sharded dest bucket");
        {
            let mut b = dest_bucket.lock();
            b.waiters
                .try_reserve_exact(1)
                .expect("reserve moved record");
            b.waiters
                .push_back_reserved(FutexWaiterRecord::waitv(ORIG_B, PID, 1))
                .expect("push moved record");
        }

        // Looking up ORIG_A (which was woken, not moved) must NOT steal ORIG_B's moved record.
        assert!(take_moved_record_matching(SPACE, PID, Some((ORIG_A, 2))).is_none());
        assert!(take_moved_record_matching(SPACE, PID, Some((ORIG_B, 1))).is_none());
        // Looking up ORIG_B must find and remove it from DEST across sharded FUTEX_TABLE.
        let (found_key, found_bucket, found_rec) =
            take_moved_record_matching(SPACE, PID, Some((ORIG_B, 2)))
                .expect("ORIG_B moved record must be found");
        assert_eq!(found_key, DEST);
        assert_eq!(found_rec.pid(), PID);
        assert_eq!(found_rec.waitv_idx(), Some(1));
        assert!(Arc::ptr_eq(&found_bucket, &dest_bucket));
        assert!(dest_bucket.lock().waiters.is_empty());

        drain_test_bucket(&dest_bucket);
        drop(found_bucket);
        cleanup_empty_bucket(DEST, &dest_bucket);
        drop(dest_bucket);

        // Exact waitv woken-index attribution across concurrent FUTEX_REQUEUE:
        // Case 1: entry 0 (ORIG_A) is requeued to DEST while entry 1 (ORIG_B)
        // is woken. Unwind must clear bit 0 when draining DEST and return Some(1).
        let b0 = get_or_create_bucket(ORIG_A).expect("b0");
        let b1 = get_or_create_bucket(ORIG_B).expect("b1");
        let b2 = get_or_create_bucket(DEST).expect("b2");
        {
            let mut g0 = b0.lock();
            g0.waiter_count = 1;
            let mut g1 = b1.lock();
            g1.waiter_count = 1;
            let mut g2 = b2.lock();
            g2.waiters.try_reserve_exact(1).expect("reserve b2");
            g2.waiters
                .push_back_reserved(FutexWaiterRecord::waitv(ORIG_A, PID, 0))
                .expect("push moved idx 0");
        }
        let published = [(0usize, ORIG_A, b0.clone()), (1usize, ORIG_B, b1.clone())];
        assert_eq!(
            unwind_waitv_published(&published, ORIG_A, PID, None),
            Some(1),
            "requeued idx 0 + woken idx 1 must attribute wake to idx 1, not idx 0"
        );
        assert!(b2.lock().waiters.is_empty());
        drop(published);
        drain_test_bucket(&b0);
        drain_test_bucket(&b1);
        drain_test_bucket(&b2);
        cleanup_empty_bucket(ORIG_A, &b0);
        cleanup_empty_bucket(ORIG_B, &b1);
        cleanup_empty_bucket(DEST, &b2);
        drop(b0);
        drop(b1);
        drop(b2);

        // Case 2: entry 0 (ORIG_A) is requeued directly onto sibling bucket ORIG_B
        // (which also holds entry 1) and the wait times out (neither woken).
        // Unwind must remove idx 1 in Phase 1, drain moved idx 0 in Phase 2,
        // and return None.
        let b0 = get_or_create_bucket(ORIG_A).expect("b0");
        let b1 = get_or_create_bucket(ORIG_B).expect("b1");
        {
            let mut g0 = b0.lock();
            g0.waiter_count = 1;
            let mut g1 = b1.lock();
            g1.waiter_count = 1;
            g1.waiters.try_reserve_exact(2).expect("reserve b1");
            g1.waiters
                .push_back_reserved(FutexWaiterRecord::waitv(ORIG_A, PID, 1))
                .expect("push idx 1");
            g1.waiters
                .push_back_reserved(FutexWaiterRecord::waitv(ORIG_A, PID, 0))
                .expect("push requeued idx 0 onto sibling b1");
        }
        let published = [(0usize, ORIG_A, b0.clone()), (1usize, ORIG_B, b1.clone())];
        assert_eq!(
            unwind_waitv_published(&published, ORIG_A, PID, None),
            None,
            "requeuing idx 0 onto sibling bucket b1 without waking must unwind cleanly"
        );
        assert!(b1.lock().waiters.is_empty());
        drop(published);
        drain_test_bucket(&b0);
        drain_test_bucket(&b1);
        cleanup_empty_bucket(ORIG_A, &b0);
        cleanup_empty_bucket(ORIG_B, &b1);
        drop(b0);
        drop(b1);

        // Case 3: entry 0 (ORIG_A) is requeued onto DEST and woken there while
        // entry 1 remains in ORIG_B -> must return Some(0).
        let b0 = get_or_create_bucket(ORIG_A).expect("b0");
        let b1 = get_or_create_bucket(ORIG_B).expect("b1");
        {
            let mut g0 = b0.lock();
            g0.waiter_count = 1;
            let mut g1 = b1.lock();
            g1.waiter_count = 1;
            g1.waiters.try_reserve_exact(1).expect("reserve b1");
            g1.waiters
                .push_back_reserved(FutexWaiterRecord::waitv(ORIG_A, PID, 1))
                .expect("push idx 1");
        }
        let published = [(0usize, ORIG_A, b0.clone()), (1usize, ORIG_B, b1.clone())];
        assert_eq!(
            unwind_waitv_published(&published, ORIG_A, PID, None),
            Some(0),
            "waking requeued idx 0 while idx 1 stays queued must return Some(0)"
        );
        assert!(b1.lock().waiters.is_empty());
        drop(published);
        drain_test_bucket(&b0);
        drain_test_bucket(&b1);
        cleanup_empty_bucket(ORIG_A, &b0);
        cleanup_empty_bucket(ORIG_B, &b1);
        drop(b0);
        drop(b1);

        // Case 4: shared-to-private requeue puts entry 0 into another mm's
        // bucket whose address space subsequently exits (`space_is_dead() == true`).
        // `unlink_first_dead_space_bucket` must keep the bucket while the
        // foreign requeued record is present so entry 1's wake attributes
        // accurately to Some(1) and `unwind_waitv_published` reaps the dead
        // bucket cleanly.
        const DEAD_DEST: FutexKey = (0x8800_dead, 0x3000);
        let b0 = get_or_create_bucket(ORIG_A).expect("b0");
        let b1 = get_or_create_bucket(ORIG_B).expect("b1");
        let b_dead = get_or_create_bucket(DEAD_DEST).expect("b_dead");
        {
            let mut g0 = b0.lock();
            g0.waiter_count = 1;
            let mut g1 = b1.lock();
            g1.waiter_count = 1;
            let mut gd = b_dead.lock();
            gd.space_pin = Some(FutexSpacePin::Mm(alloc::sync::Weak::new()));
            gd.waiters.try_reserve_exact(1).expect("reserve b_dead");
            gd.waiters
                .push_back_reserved(FutexWaiterRecord::waitv(ORIG_A, PID, 0))
                .expect("push foreign requeued idx 0");
            assert!(gd.space_is_dead());
        }
        assert!(
            unlink_first_dead_space_bucket().is_none(),
            "dead-space reaper must retain buckets carrying foreign requeued records"
        );
        let published = [(0usize, ORIG_A, b0.clone()), (1usize, ORIG_B, b1.clone())];
        assert_eq!(
            unwind_waitv_published(&published, ORIG_A, PID, None),
            Some(1),
            "foreign requeued record in dead-space bucket must preserve idx 1 wake attribution"
        );
        assert!(b_dead.lock().waiters.is_empty());
        assert!(b_dead.lock().unlinked);
        drop(published);
        drain_test_bucket(&b0);
        drain_test_bucket(&b1);
        drain_test_bucket(&b_dead);
        cleanup_empty_bucket(ORIG_A, &b0);
        cleanup_empty_bucket(ORIG_B, &b1);
        cleanup_empty_bucket(DEAD_DEST, &b_dead);
        drop(b0);
        drop(b1);
        drop(b_dead);

        assert_eq!(active_futex_count(), 0);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_prepare_gate_shards_independent_spaces_and_tracks_space_counts_o1() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);

        let space_a = 0x1950_1000usize;
        let space_b = 0x1950_1001usize;
        assert_ne!(
            futex_space_shard_index(space_a),
            futex_space_shard_index(space_b),
            "adjacent spaces should hash to distinct gate/count shards"
        );

        let permit_a = FutexPreparePermit::try_acquire(space_a).expect("permit A");
        let permit_b = FutexPreparePermit::try_acquire(space_b).expect("permit B");
        assert!(matches!(
            FutexPreparePermit::try_claim(space_a),
            FutexGateClaim::SameTgidBusy
        ));

        let mut buckets_a = Vec::new();
        for i in 0..8usize {
            let key = (space_a, 0x1000 + i * 4);
            buckets_a.push((
                key,
                get_or_create_bucket_with_permit(key, &permit_a, None).expect("bucket A"),
            ));
        }
        let key_b = (space_b, 0x2000);
        let bucket_b = get_or_create_bucket_with_permit(key_b, &permit_b, None).expect("bucket B");
        drop(permit_a);
        drop(permit_b);

        assert_eq!(count_space_buckets(space_a), 8);
        assert_eq!(
            count_space_buckets(space_a),
            count_space_buckets_slow(space_a)
        );
        assert_eq!(count_space_buckets(space_b), 1);
        assert_eq!(
            count_space_buckets(space_b),
            count_space_buckets_slow(space_b)
        );

        // Removing half via cleanup_empty_bucket and the rest via futex_drop_space
        // must keep the O(1) per-space counter exact down to zero.
        for (key, bucket) in buckets_a.drain(..4) {
            cleanup_empty_bucket(key, &bucket);
        }
        assert_eq!(count_space_buckets(space_a), 4);
        assert_eq!(
            count_space_buckets(space_a),
            count_space_buckets_slow(space_a)
        );

        assert_eq!(futex_drop_space(space_a), 0);
        drop(buckets_a);
        assert_eq!(count_space_buckets(space_a), 0);
        assert_eq!(count_space_buckets_slow(space_a), 0);

        cleanup_empty_bucket(key_b, &bucket_b);
        drop(bucket_b);
        assert_eq!(count_space_buckets(space_b), 0);
        assert_eq!(active_futex_count(), 0);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_pi_exit_release_skips_uninvolved_pids_and_releases_owned_states() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);

        const SPACE: usize = 0x1950_2000;
        const OWNER_PID: ProcessId = 0x1950_0301;
        const OTHER_PID: ProcessId = 0x1950_0302;
        const WAITER_PID: ProcessId = 0x1950_0303;

        let mut parked = Vec::new();
        for i in 0..16usize {
            let key = (SPACE, 0x4000 + i * 4);
            let b = get_or_create_bucket(key).expect("parked bucket");
            parked.push((key, b));
        }

        let pi_key = (SPACE, 0x8000);
        let waiter = pi_waiter(pi_key, 1, 120);
        let pi_bucket = get_or_create_bucket(pi_key).expect("pi bucket");
        {
            let mut b = pi_bucket.lock();
            b.set_pi_owner(Some(PiOwner {
                pid: OWNER_PID,
                tid: OWNER_PID as u32,
                fixup: false,
            }));
            b.pi_waiters.try_reserve(1).expect("reserve pi_waiters");
            assert!(insert_pi_waiter_locked(
                &mut b.pi_waiters,
                WAITER_PID,
                waiter
            ));
        }

        assert!(pi_owner_pid_has_state(OWNER_PID));
        assert!(!pi_owner_pid_has_state(OTHER_PID));

        // Unrelated PID exits: O(1) skip leaves OWNER_PID untouched.
        release_pi_states_of(OTHER_PID);
        assert_eq!(pi_bucket.lock().pi_owner.map(|o| o.pid), Some(OWNER_PID));

        // Direct handoff under the bucket lock updates per-PID and per-shard PI
        // owner tracking from OWNER_PID to WAITER_PID.
        {
            let mut deferred = FutexDeferredWakes::<4>::new_bounded();
            let mut b = pi_bucket.lock();
            assert_eq!(
                pi_owner_died_locked(&mut b, OWNER_PID, &mut deferred),
                Some(Some(WAITER_PID))
            );
        }
        assert!(!pi_owner_pid_has_state(OWNER_PID));
        assert!(pi_owner_pid_has_state(WAITER_PID));
        assert_eq!(
            pi_bucket.lock().pi_owner,
            Some(PiOwner {
                pid: WAITER_PID,
                tid: waiter.tid,
                fixup: true,
            })
        );

        // WAITER_PID exits via release_pi_states_of: clears its PI state, drops
        // active PI owner count to 0, and unlinks the now-empty bucket.
        release_pi_states_of(WAITER_PID);
        assert!(!pi_owner_pid_has_state(WAITER_PID));
        assert!(pi_bucket.lock().pi_owner.is_none());
        assert!(pi_bucket.lock().unlinked);
        clear_wait_marks(WAITER_PID);

        drop(pi_bucket);
        for (key, b) in parked {
            cleanup_empty_bucket(key, &b);
        }
        assert_eq!(active_futex_count(), 0);
        assert_eq!(FUTEX_PI_ACTIVE_OWNERS.load(Ordering::SeqCst), 0);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_cleanup_process_futexes_skips_live_buckets_and_sweeps_dead_mm() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);

        let live_mm = Arc::new(MmLock::new(MmState::new(0x1000_0000)));
        let dying_mm = Arc::new(MmLock::new(MmState::new(0x1000_0000)));
        let live_space = FutexSpace::of_mm(&live_mm);
        let dying_space = FutexSpace::of_mm(&dying_mm);
        let dying_space_id = dying_space.id;

        let live_key = (live_space.id, 0x1000);
        let dying_key = (dying_space_id, 0x2000);
        let live_bucket =
            get_or_create_live_bucket_fast(live_key, live_space.pin.as_ref()).expect("live bucket");
        let dying_bucket = get_or_create_live_bucket_fast(dying_key, dying_space.pin.as_ref())
            .expect("dying bucket");
        // Keep the live bucket pinned as if another UID parked a waiter on it.
        live_bucket.lock().waiter_count = 1;

        // Uninvolved PID exit (within PID_MAX, no inflight wait, no PI owner):
        // must not disturb live_bucket or dying_bucket while dying_mm is alive.
        let uninvolved_pid: ProcessId = 1234;
        assert!(!FUTEX_INFLIGHT_WAIT_PIDS.is_set(uninvolved_pid));
        cleanup_process_futexes(uninvolved_pid, uninvolved_pid, 1);
        assert_eq!(count_space_buckets(live_space.id), 1);
        assert_eq!(count_space_buckets(dying_space_id), 1);

        // Once dying_mm drops, cleanup_process_futexes sweeps dying_space via
        // FUTEX_SPACE_COUNTS without disturbing live_space.
        drop(dying_space);
        drop(dying_mm);
        cleanup_process_futexes(uninvolved_pid, uninvolved_pid, 1);
        assert!(dying_bucket.lock().unlinked);
        assert_eq!(count_space_buckets(live_space.id), 1);
        assert_eq!(count_space_buckets(dying_space_id), 0);

        live_bucket.lock().waiter_count = 0;
        cleanup_empty_bucket(live_key, &live_bucket);
        drop(live_bucket);
        drop(dying_bucket);
        drop(live_space);
        drop(live_mm);
        assert_eq!(active_futex_count(), 0);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn futex_parity_waitv_take_moved_record_bounded_under_concurrent_requeue_churn() {
        extern crate std;

        struct ChurnThreadGuard {
            stop: Arc<AtomicBool>,
            handle: Option<std::thread::JoinHandle<()>>,
        }
        impl Drop for ChurnThreadGuard {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                if let Some(handle) = self.handle.take() {
                    let _ = handle.join();
                }
            }
        }

        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Futex);
        const SPACE: usize = 0x5054;
        const ORIG: FutexKey = (SPACE, 0x1000);
        const DEST: FutexKey = (SPACE, 0x2000);
        const OTHER: FutexKey = (SPACE, 0x3000);
        const PID: u32 = 4394;

        // 1) Deterministic proof: when `FUTEX_REQUEUE_SEQ` changes mid-scan,
        //    `with_stable_requeue_scan` performs exactly one write-locked
        //    fallback pass (bounded at 2 total calls, holding `FUTEX_REQUEUE_GATE`).
        let mut passes = 0usize;
        let fallback_hit = with_stable_requeue_scan(|| {
            passes += 1;
            if passes == 1 {
                // lint-fetch-add: allow (deterministic mid-scan requeue bump)
                FUTEX_REQUEUE_SEQ.fetch_add(1, Ordering::Release);
                None
            } else {
                assert!(
                    FUTEX_REQUEUE_GATE.try_read().is_none(),
                    "fallback scan must hold FUTEX_REQUEUE_GATE exclusively"
                );
                Some(42u32)
            }
        });
        assert_eq!(fallback_hit, Some(42));
        assert_eq!(passes, 2);

        // 2) Live concurrent churn under an RAII join guard so any panic still
        //    stops and joins the background thread before releasing `_serial`.
        let other_bucket = get_or_create_bucket(OTHER).expect("other bucket");
        let start_seq = FUTEX_REQUEUE_SEQ.load(Ordering::Acquire);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let churn_guard = ChurnThreadGuard {
            stop: Arc::clone(&stop),
            handle: Some(std::thread::spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    let _moving = FUTEX_REQUEUE_GATE.read();
                    // lint-fetch-add: allow (concurrent requeue churn regression test)
                    FUTEX_REQUEUE_SEQ.fetch_add(1, Ordering::Release);
                    std::thread::yield_now();
                }
            })),
        };

        // Wait until the churn thread has started running.
        while FUTEX_REQUEUE_SEQ.load(Ordering::Acquire) == start_seq {
            std::thread::yield_now();
        }

        // Snapshot `FUTEX_REQUEUE_SEQ` AFTER startup and assert it advances
        // DURING the miss-scan loop itself (with a live bucket in the table).
        let seq_before_scans = FUTEX_REQUEUE_SEQ.load(Ordering::Acquire);
        let mut miss_scans = 0usize;
        while miss_scans < 64 || FUTEX_REQUEUE_SEQ.load(Ordering::Acquire) == seq_before_scans {
            assert!(take_moved_record_matching(SPACE, PID, Some((ORIG, 1))).is_none());
            miss_scans += 1;
            if miss_scans >= 64 {
                std::thread::yield_now();
            }
        }
        assert_ne!(
            FUTEX_REQUEUE_SEQ.load(Ordering::Acquire),
            seq_before_scans,
            "FUTEX_REQUEUE_SEQ must advance during active miss scans"
        );

        let dest_bucket = get_or_create_bucket(DEST).expect("dest bucket");
        {
            let mut b = dest_bucket.lock();
            b.waiters.try_reserve_exact(1).expect("reserve moved");
            b.waiters
                .push_back_reserved(FutexWaiterRecord::waitv(ORIG, PID, 0))
                .expect("push moved");
        }
        let (found_key, found_bucket, found_rec) =
            take_moved_record_matching(SPACE, PID, Some((ORIG, 1)))
                .expect("moved record must be found under concurrent requeue churn");
        assert_eq!(found_key, DEST);
        assert_eq!(found_rec.pid(), PID);
        assert_eq!(found_rec.waitv_idx(), Some(0));
        assert!(Arc::ptr_eq(&found_bucket, &dest_bucket));

        drop(churn_guard);

        drain_test_bucket(&dest_bucket);
        drop(found_bucket);
        cleanup_empty_bucket(DEST, &dest_bucket);
        drop(dest_bucket);
        cleanup_empty_bucket(OTHER, &other_bucket);
        drop(other_bucket);
        assert_eq!(active_futex_count(), 0);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Futex), before);
    }

    #[test]
    fn robust_exit_cleanup_accepts_teardown_claimed_and_rejects_unclaimed_or_mismatch() {
        use process::ProcessState;
        const GEN: u64 = 77;
        const TGID: ProcessId = 1;

        // Unclaimed running task must be rejected.
        assert!(!exit_robust_futexes_should_run(
            GEN,
            TGID,
            ProcessState::Running,
            false,
            GEN,
            TGID
        ));
        // Teardown-claimed running task (PID 1 pre-Zombie flush) must be accepted.
        assert!(exit_robust_futexes_should_run(
            GEN,
            TGID,
            ProcessState::Running,
            true,
            GEN,
            TGID
        ));
        // Ordinary post-Zombie task must be accepted.
        assert!(exit_robust_futexes_should_run(
            GEN,
            TGID,
            ProcessState::Zombie,
            false,
            GEN,
            TGID
        ));
        // Generation mismatch or TGID mismatch must always be rejected.
        assert!(!exit_robust_futexes_should_run(
            GEN + 1,
            TGID,
            ProcessState::Running,
            true,
            GEN,
            TGID
        ));
        assert!(!exit_robust_futexes_should_run(
            GEN,
            TGID + 1,
            ProcessState::Zombie,
            true,
            GEN,
            TGID
        ));
    }

    #[test]
    fn futex_pi_owner_teardown_claimed_classifies_exiting_before_zombie_and_dead_after_teardown_done(
    ) {
        mm::publish_heap_budgets();
        let _serial = crate::HEAP_TEST_LOCK.lock();

        let [pid] = process::reserve_test_pids();
        let pcb = process::Process::try_new_pcb(
            pid,
            0,
            process::ProcessNameSnapshot::from_parts("pi-teardown-test", ""),
            120,
        )
        .expect("allocate test pcb");
        let (gen, space) = {
            let mut p = pcb.lock();
            p.state = process::ProcessState::Running;
            p.memory_space = 0x4000;
            (p.generation, FutexSpace::id_of_mm(&p.mm))
        };
        process::insert_process_for_test(pid, Arc::clone(&pcb));
        struct CleanupPcb {
            pid: ProcessId,
            pcb: process::ProcessArc,
        }
        impl Drop for CleanupPcb {
            fn drop(&mut self) {
                process::remove_process_for_test(self.pid, &self.pcb);
            }
        }
        let _cleanup = CleanupPcb {
            pid,
            pcb: Arc::clone(&pcb),
        };
        let key: FutexKey = (space, 0x2000);

        // 1) Normal Running task is Live and eligible for PI waiter attachment.
        assert_eq!(
            pi_owner_liveness(pid, gen, key, None),
            PiOwnerLiveness::Live,
            "normal Running task must classify as Live"
        );

        // 2) Once `teardown_claimed` is set (e.g., PID 1 running pre-Zombie
        //    `invoke_vfs_shutdown_sync()` after early robust/PI cleanup),
        //    `pi_owner_liveness` MUST classify it as `Exiting`, blocking new PI
        //    waiter attachment behind the exiting owner.
        pcb.lock().teardown_claimed.store(true, Ordering::Release);
        assert_eq!(
            pi_owner_liveness(pid, gen, key, None),
            PiOwnerLiveness::Exiting,
            "teardown_claimed Running task must classify as Exiting before Zombie"
        );

        // 2b) A-R11-MAJOR-1: Publishing `futex_cleanup_done` while still
        //     `Running` (before `Zombie` / `teardown_done`) MUST immediately
        //     flip liveness to `Dead` so a `FUTEX_LOCK_PI` waiter (e.g. a FUSE
        //     daemon servicing PID 1 shutdown sync) unblocks from
        //     `wait_for_pi_owner_exit()` without waiting for `teardown_done`
        //     across blocking shutdown-sync I/O.
        pcb.lock().futex_cleanup_done.store(true, Ordering::Release);
        assert_eq!(
            pi_owner_liveness(pid, gen, key, None),
            PiOwnerLiveness::Dead,
            "task must classify as Dead once futex_cleanup_done is published before Zombie"
        );
        pcb.lock()
            .futex_cleanup_done
            .store(false, Ordering::Release);

        // 3) Transitioning to Zombie while both `futex_cleanup_done` and
        //    `teardown_done` remain false stays `Exiting`.
        pcb.lock().state = process::ProcessState::Zombie;
        assert_eq!(
            pi_owner_liveness(pid, gen, key, None),
            PiOwnerLiveness::Exiting,
            "Zombie with both futex_cleanup_done and teardown_done false must remain Exiting"
        );

        // 4) Publishing `teardown_done` transitions liveness to `Dead`.
        pcb.lock().teardown_done.store(true, Ordering::Release);
        assert_eq!(
            pi_owner_liveness(pid, gen, key, None),
            PiOwnerLiveness::Dead,
            "task must classify as Dead after teardown_done"
        );

        // 5) Shared-backing revalidation path: task is Running during the first
        //    PCB lock, then sets `teardown_claimed` during the unlocked
        //    `owner_mm_maps_shared_futex` interval; the second PCB re-check
        //    MUST still classify it as `Exiting` (and `Dead` once `teardown_done`).
        {
            let mut p = pcb.lock();
            p.state = process::ProcessState::Running;
            p.teardown_claimed.store(false, Ordering::Release);
            p.futex_cleanup_done.store(false, Ordering::Release);
            p.teardown_done.store(false, Ordering::Release);
        }
        let shared_pages =
            kernel_core::fork::SharedAnonPages::try_new(0x1000).expect("shared anon pages");
        let shared_space_id = shared_pages.futex_space_id();
        let region = kernel_core::fork::SharedAnonRegion::try_new_from_backing_slice(
            0x2000_0000,
            0,
            1,
            3,
            Arc::clone(&shared_pages),
            None,
        )
        .expect("shared anon region");
        pcb.lock()
            .mm
            .lock()
            .shared_regions
            .try_insert(0x2000_0000, region)
            .expect("insert shared region");
        let shared_key: FutexKey = (shared_space_id, 0);
        let shared_backing = Some(SharedFutexBacking::Anon {
            space_id: shared_space_id,
        });
        assert_eq!(
            pi_owner_liveness(pid, gen, shared_key, shared_backing),
            PiOwnerLiveness::Live,
            "Live shared-backing owner must classify as Live when unclaimed"
        );
        struct ClearHook;
        impl Drop for ClearHook {
            fn drop(&mut self) {
                *TEST_PI_SHARED_REVALIDATE_HOOK.lock() = None;
            }
        }
        {
            let _clear = ClearHook;
            let pcb_hook = Arc::clone(&pcb);
            *TEST_PI_SHARED_REVALIDATE_HOOK.lock() = Some(alloc::boxed::Box::new(move || {
                pcb_hook
                    .lock()
                    .teardown_claimed
                    .store(true, Ordering::Release);
            }));
            assert_eq!(
                pi_owner_liveness(pid, gen, shared_key, shared_backing),
                PiOwnerLiveness::Exiting,
                "shared-backing second PCB revalidation must classify teardown_claimed as Exiting"
            );
        }
        {
            let _clear = ClearHook;
            {
                let p = pcb.lock();
                p.teardown_claimed.store(false, Ordering::Release);
                p.futex_cleanup_done.store(false, Ordering::Release);
                p.teardown_done.store(false, Ordering::Release);
            }
            let pcb_hook = Arc::clone(&pcb);
            *TEST_PI_SHARED_REVALIDATE_HOOK.lock() = Some(alloc::boxed::Box::new(move || {
                let p = pcb_hook.lock();
                p.teardown_claimed.store(true, Ordering::Release);
                p.futex_cleanup_done.store(true, Ordering::Release);
            }));
            assert_eq!(
                pi_owner_liveness(pid, gen, shared_key, shared_backing),
                PiOwnerLiveness::Dead,
                "shared-backing second PCB revalidation must classify futex_cleanup_done (with teardown_done=false) as Dead"
            );
        }
        {
            let _clear = ClearHook;
            {
                let p = pcb.lock();
                p.teardown_claimed.store(false, Ordering::Release);
                p.futex_cleanup_done.store(false, Ordering::Release);
                p.teardown_done.store(false, Ordering::Release);
            }
            let pcb_hook = Arc::clone(&pcb);
            *TEST_PI_SHARED_REVALIDATE_HOOK.lock() = Some(alloc::boxed::Box::new(move || {
                let p = pcb_hook.lock();
                p.teardown_claimed.store(true, Ordering::Release);
                p.teardown_done.store(true, Ordering::Release);
            }));
            assert_eq!(
                pi_owner_liveness(pid, gen, shared_key, shared_backing),
                PiOwnerLiveness::Dead,
                "shared-backing second PCB revalidation must classify teardown_done as Dead"
            );
        }
    }
}

#[cfg(test)]
static TEST_PI_SHARED_REVALIDATE_HOOK: Mutex<Option<alloc::boxed::Box<dyn FnOnce() + Send>>> =
    Mutex::new(None);
