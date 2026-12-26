//! Host-UID admission shared by every thread group of the same principal.
//!
//! Slot identities are pinned by HeapOwner, including owners retained by live
//! allocations after exit. Counters and registry storage are static: neither
//! admission nor reclaim needs to allocate, and PID/user-namespace churn cannot
//! create a fresh budget. A slot is reusable only after its last owner dies.
//!
//! # Policy
//!
//! Admission requires BOTH a thread-group budget and this UID aggregate, then
//! the existing class/global ledgers. Local limits preserve progress between
//! groups; the aggregate prevents fork from multiplying the available pool.
//!
//! | Ceiling | Thread group | Host UID |
//! | --- | ---: | ---: |
//! | All classes, including exec | 1152 KiB | 1280 KiB |
//! | Non-exec | 512 KiB | 768 KiB |
//! | Blocking I/O | 128 KiB | 256 KiB |
//! | Each ordinary class | 3/4 of class | 7/8 of class |
//!
//! Exec retains its 1 MiB class transaction ceiling. UID ceilings are not
//! entitlements: another UID can still compete for the global pool. The normal
//! arena guarantees at least 128 KiB of aggregate headroom outside any one UID.
//!
//! Process construction selects host UID 0 for kernel-created root tasks and
//! otherwise inherits the creator's host principal (65534 for taskless
//! construction). Fork gets a fresh LOCAL owner. CLONE_THREAD shares the
//! owner, and exec retains it. A real UID change transfers the group's
//! outstanding reservations and committed charges to the mapped host UID
//! before credential publication. Namespace changes, effective/fs UID changes
//! and cgroup migration alone never create a fresh budget.
//!
//! The UID lease and owner counters move together under the per-owner gate.
//! Slot acquisition and reclaim use a separate IRQ-excluded registry lock
//! outside the transfer. A new UID fails closed at MAX_UID_DOMAINS while
//! existing UIDs can still acquire owners.

use super::{HeapAdmissionError, HeapClass, NsBudgetSnapshot, NsByteBudget, HEAP_CLASS_COUNT};
use crate::resource_ledger::{OwnerKey, TransferPolicy};
use core::sync::atomic::{AtomicU64, Ordering};

pub const UID_NON_EXEC_BYTES: usize = 768 * 1024;
pub const UID_HEAP_BYTES: usize = super::OWNER_HEAP_BYTES + 128 * 1024;
pub const UID_BLOCKING_IO_BYTES: usize = 256 * 1024;
const _: () = assert!(UID_HEAP_BYTES + 128 * 1024 <= super::ADMITTED_HEAP_BYTES);
pub(super) const MAX_UID_DOMAINS: usize = 1024;

/// Runtime per-UID total ceiling (non-exec + exec transaction peak).
///
/// At `admission_scale() == 1` (<=256 MiB RAM, 1408 KiB admitted heap), this
/// stays pinned at `UID_HEAP_BYTES` (1280 KiB) so at least 128 KiB remains
/// outside any one UID. At `admission_scale() >= 2` (>=512 MiB RAM, >=3392 KiB
/// admitted heap), it allows the full `UID_NON_EXEC_BYTES` (768 KiB) to coexist
/// with one `EXEC_TRANSACTION_PEAK_BYTES` (1024 KiB = 1792 KiB total) so
/// multi-stage shell pipelines with >256 KiB of live pipes/buffers never fail
/// `execve` with spurious ENOMEM while `UID_NON_EXEC_BYTES` and
/// `UID_BLOCKING_IO_BYTES` anti-DoS ceilings remain unchanged.
#[inline]
fn runtime_uid_non_exec_bytes() -> usize {
    let scale = super::admission_scale();
    if scale >= 2 {
        UID_NON_EXEC_BYTES
            .saturating_mul(scale.min(96))
            .min(super::runtime_admitted_heap_bytes() * 2 / 3)
    } else {
        UID_NON_EXEC_BYTES
    }
}

#[inline]
pub(super) fn runtime_uid_total_bytes() -> usize {
    if super::admission_scale() >= 2 {
        let admitted = super::runtime_admitted_heap_bytes();
        let cross_uid_headroom = (admitted / 8).max(128 * 1024);
        let exec_budget = runtime_uid_class_limit(HeapClass::Exec);
        runtime_uid_non_exec_bytes()
            .saturating_add(exec_budget)
            .min(admitted.saturating_sub(cross_uid_headroom))
    } else {
        UID_HEAP_BYTES
    }
}

#[inline]
fn runtime_uid_blocking_io_bytes() -> usize {
    let scale = super::admission_scale();
    if scale >= 2 {
        UID_BLOCKING_IO_BYTES
            .saturating_mul(scale.min(32))
            .min(super::runtime_admitted_heap_bytes() / 4)
    } else {
        UID_BLOCKING_IO_BYTES
    }
}

#[inline]
fn runtime_uid_class_limit(class: HeapClass) -> usize {
    if class == HeapClass::Exec {
        if super::admission_scale() >= 2 {
            // Leave exec headroom for other UIDs (e.g. root/init) whenever
            // multiple concurrent exec holders are enabled, while allowing a
            // single giant RAM-scaled argv/envp exec up to 7/8 of Exec class.
            let holders = crate::heap_budget::runtime_exec_max_holders();
            let uid_holders = if holders >= 2 {
                (holders * 3 / 4).max(1)
            } else {
                1
            };
            class
                .limit_bytes()
                .saturating_mul(uid_holders)
                .min(class.runtime_limit_bytes() / 8 * 7)
        } else {
            class.limit_bytes()
        }
    } else if super::admission_scale() >= 2 {
        class.runtime_limit_bytes() / 8 * 7
    } else {
        class.limit_bytes() / 8 * 7
    }
}

struct Budget {
    // Bucket count is independent of byte admission. A UID can own
    // multiple private address spaces and multiple shared memory keys.
    futex_slots: AtomicU64,
    file_locks: AtomicU64,
    file_waiters: AtomicU64,
    total: NsByteBudget,
    non_exec: NsByteBudget,
    blocking_io: NsByteBudget,
    classes: [AtomicU64; HEAP_CLASS_COUNT],
}

impl Budget {
    /// All-zero initializer so the 1024-slot `BUDGETS` array resides in ELF
    /// `.bss` (`SHT_NOBITS`, 0 bytes on disk) instead of `.data`. All reserve
    /// paths pass explicit runtime limits via `try_charge_with_limit`.
    const fn new() -> Self {
        Self {
            futex_slots: AtomicU64::new(0),
            file_locks: AtomicU64::new(0),
            file_waiters: AtomicU64::new(0),
            total: NsByteBudget::new(0),
            non_exec: NsByteBudget::new(0),
            blocking_io: NsByteBudget::new(0),
            classes: [const { AtomicU64::new(0) }; HEAP_CLASS_COUNT],
        }
    }

    fn release_total(&self, class: HeapClass, bytes: usize) {
        if class != HeapClass::Exec {
            self.non_exec.release(bytes);
        }
        self.total.release(bytes);
    }
}

static BUDGETS: [Budget; MAX_UID_DOMAINS] = [const { Budget::new() }; MAX_UID_DOMAINS];
// (host real UID, live HeapOwner count). No Weak tombstones or heap registry.
static IDENTITIES: spin::Mutex<[Option<(u32, usize)>; MAX_UID_DOMAINS]> =
    spin::Mutex::new([None; MAX_UID_DOMAINS]);

fn with_identities<R>(f: impl FnOnce(&mut [Option<(u32, usize)>; MAX_UID_DOMAINS]) -> R) -> R {
    without_interrupts(|| f(&mut IDENTITIES.lock()))
}

// A reservation or final drop can interrupt the same task. Keep IRQs
// excluded for both sides of the short per-owner accounting transaction.
#[inline]
pub(super) fn without_interrupts<R>(access: impl FnOnce() -> R) -> R {
    #[cfg(feature = "host_harness")]
    {
        access()
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(access)
    }
}

// A one-based slot leaves zero available for None. The lock and lease
// together must fit the old 16-byte owner field on x86_64, including for
// the 64-PCB scheduler boot fixture at the minimum CoreProcess budget.
pub(super) struct UidLease {
    slot_plus_one: core::num::NonZeroU32,
    uid: u32,
}

const _: () = assert!(MAX_UID_DOMAINS <= u32::MAX as usize);
const _: () = assert!(core::mem::size_of::<spin::RwLock<Option<UidLease>>>() <= 16);

impl UidLease {
    fn slot(&self) -> usize {
        (self.slot_plus_one.get() - 1) as usize
    }

    pub fn acquire(uid: u32) -> Result<Self, HeapAdmissionError> {
        with_identities(|ids| {
            let slot = ids
                .iter()
                .position(|id| id.is_some_and(|(key, _)| key == uid))
                .or_else(|| ids.iter().position(Option::is_none))
                .ok_or(HeapAdmissionError::UidDomainLimit)?;
            let count = ids[slot]
                .map_or(0, |(_, count)| count)
                .checked_add(1)
                .ok_or(HeapAdmissionError::ArithmeticOverflow)?;
            let slot_plus_one = core::num::NonZeroU32::new((slot + 1) as u32)
                .ok_or(HeapAdmissionError::ArithmeticOverflow)?;
            ids[slot] = Some((uid, count));
            Ok(Self { slot_plus_one, uid })
        })
    }

    pub fn uid(&self) -> u32 {
        self.uid
    }

    /// Canonical S7 owner identity (`OwnerKey::RealHostUid`, transferable on `setuid`).
    #[inline]
    pub const fn owner_key(&self) -> OwnerKey {
        OwnerKey::RealHostUid(self.uid)
    }

    pub fn snapshot(&self) -> NsBudgetSnapshot {
        let mut snap = BUDGETS[self.slot()].total.snapshot();
        snap.limit_bytes = UID_HEAP_BYTES;
        snap
    }

    pub fn reserve(&self, class: HeapClass, bytes: usize) -> Result<(), HeapAdmissionError> {
        let budget = &BUDGETS[self.slot()];
        budget
            .total
            .try_charge_with_limit(bytes, runtime_uid_total_bytes())
            .map_err(|_| HeapAdmissionError::UidLimit)?;
        if class != HeapClass::Exec
            && budget
                .non_exec
                .try_charge_with_limit(bytes, runtime_uid_non_exec_bytes())
                .is_err()
        {
            budget.total.release(bytes);
            return Err(HeapAdmissionError::UidLimit);
        }
        let limit = runtime_uid_class_limit(class);
        if super::add_reserved(&budget.classes[class.index()], bytes, limit).is_err() {
            budget.release_total(class, bytes);
            return Err(HeapAdmissionError::UidClassLimit);
        }
        if class == HeapClass::BlockingIo
            && budget
                .blocking_io
                .try_charge_with_limit(bytes, runtime_uid_blocking_io_bytes())
                .is_err()
        {
            super::subtract_reserved(&budget.classes[class.index()], bytes)
                .expect("UID class rollback");
            budget.release_total(class, bytes);
            return Err(HeapAdmissionError::BlockingIoUidLimit);
        }
        Ok(())
    }

    pub fn release(&self, class: HeapClass, bytes: usize) {
        let budget = &BUDGETS[self.slot()];
        if class == HeapClass::BlockingIo {
            budget.blocking_io.release(bytes);
        }
        super::subtract_reserved(&budget.classes[class.index()], bytes).expect("UID class release");
        budget.release_total(class, bytes);
    }
}

impl Drop for UidLease {
    fn drop(&mut self) {
        with_identities(|ids| {
            let (uid, count) = ids[self.slot()].expect("live UID slot");
            assert_eq!(uid, self.uid);
            assert!(count > 0);
            ids[self.slot()] = if count == 1 {
                assert_eq!(BUDGETS[self.slot()].futex_slots.load(Ordering::Acquire), 0);
                assert_eq!(BUDGETS[self.slot()].file_locks.load(Ordering::Acquire), 0);
                assert_eq!(BUDGETS[self.slot()].file_waiters.load(Ordering::Acquire), 0);
                assert_eq!(
                    self.snapshot().used_bytes,
                    0,
                    "UID released with live charges"
                );
                None
            } else {
                Some((uid, count - 1))
            };
        });
    }
}

/// One futex table slot charged to its creator's real host UID. A
/// shared bucket can outlive its original waiters. Pin this UID until
/// unlink, independent of task exit, later setuid or address-space reuse.
///
/// S7 contract: `OwnerKey::RealHostUid`, `TransferPolicy::CreationOwnerOnly`,
/// static IRQ-safe slot table.
pub struct FutexBucketSlot(UidLease);

impl FutexBucketSlot {
    /// Canonical S7 owner key for this futex bucket charge.
    #[inline]
    pub const fn owner_key(&self) -> OwnerKey {
        self.0.owner_key()
    }

    /// Explicit S7 transfer policy (`CreationOwnerOnly`).
    #[inline]
    pub const fn transfer_policy() -> TransferPolicy {
        TransferPolicy::CreationOwnerOnly
    }

    /// Reserve before taking a futex shard or bucket lock. Contexts
    /// without a task owner share the existing taskless principal.
    pub fn try_reserve(limit: usize) -> Option<Self> {
        let lease = UidLease::acquire(super::current_host_uid().unwrap_or(65534)).ok()?;
        BUDGETS[lease.slot()]
            .futex_slots
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                if n < limit as u64 {
                    n.checked_add(1)
                } else {
                    None
                }
            })
            .ok()?;
        Some(Self(lease))
    }
}

impl Drop for FutexBucketSlot {
    fn drop(&mut self) {
        BUDGETS[self.0.slot()]
            .futex_slots
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
            .expect("futex UID slot released twice");
    }
}

/// One charge per (lock owner, inode), or per sleeping advisory-lock
/// request. Keep the original real host UID through FD passing and exit.
/// Every locked inode consumes at least one unit across all shards.
///
/// S7 contract: `OwnerKey::RealHostUid`, `TransferPolicy::CreationOwnerOnly`,
/// static IRQ-safe slot table.
pub struct FileLockCharge {
    lease: UidLease,
    units: usize,
    waiting: bool,
}

impl FileLockCharge {
    pub const MAX_UNITS: usize = 8192;
    pub const MAX_WAITERS: usize = 2048;

    /// Canonical S7 owner key for this advisory file-lock charge.
    #[inline]
    pub const fn owner_key(&self) -> OwnerKey {
        self.lease.owner_key()
    }

    /// Explicit S7 transfer policy (`CreationOwnerOnly`).
    #[inline]
    pub const fn transfer_policy() -> TransferPolicy {
        TransferPolicy::CreationOwnerOnly
    }

    pub fn try_new() -> Option<Self> {
        Self::acquire(super::current_host_uid().unwrap_or(65534), false)
    }

    pub fn try_waiter() -> Option<Self> {
        Self::acquire(super::current_host_uid().unwrap_or(65534), true)
    }

    fn acquire(uid: u32, waiting: bool) -> Option<Self> {
        let mut charge = Self {
            lease: UidLease::acquire(uid).ok()?,
            units: 0,
            waiting,
        };
        charge.try_resize(1).then_some(charge)
    }

    pub fn units(&self) -> usize {
        self.units
    }

    pub fn try_resize(&mut self, units: usize) -> bool {
        if units == self.units {
            return true;
        }
        let budget = &BUDGETS[self.lease.slot()];
        let (counter, limit) = if self.waiting {
            (&budget.file_waiters, Self::MAX_WAITERS)
        } else {
            (&budget.file_locks, Self::MAX_UNITS)
        };
        if counter
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                n.checked_sub(self.units as u64)?
                    .checked_add(units as u64)
                    .filter(|&total| total <= limit as u64)
            })
            .is_err()
        {
            return false;
        }
        self.units = units;
        true
    }
}

impl Drop for FileLockCharge {
    fn drop(&mut self) {
        assert!(self.try_resize(0), "advisory lock UID charge underflow");
    }
}
