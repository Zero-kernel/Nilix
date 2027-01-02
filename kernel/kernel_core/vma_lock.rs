//! Per-VMA Fine-Grained Locking (`MmLock` + `VmaLockTable`)
//!
//! Models Linux 6.4+ per-VMA locks (`mm->mm_lock_seq`, `vma_start_read`,
//! `vma_start_write`) on top of Nilix's `MmState`:
//!
//! - **Lockless concurrent page faults**: Multiple `CLONE_VM` threads faulting
//!   on the same VMA or different VMAs acquire only the target VMA's atomic
//!   reader count (`VmaReadGuard`) after validating `mm_lock_seq` (even) with
//!   Dekker `SeqCst` ordering — completely bypassing `OwnerCpuMutex<MmState>`.
//! - **Per-VMA write isolation**: `VmaWriteGuard` (`try_lock_vma_write` /
//!   `lock_vma_write`) exclusively serializes a single VMA (`rw_lock < 0`)
//!   while concurrent faults on all other VMAs in the same `MmLock` proceed
//!   unblocked.
//! - **Automatic structural quiesce & publication**: `MmLock::lock()` returns
//!   `MmLockGuard`, whose first `DerefMut` atomically flips `mm_lock_seq` odd,
//!   drains active per-VMA readers and per-VMA writers, folds lockless
//!   `pending_lazy_anon_resident_bytes` into `MmState::lazy_anon_resident_bytes`,
//!   and republishes the sorted fault-eligible VMA table on `Drop`.
//! - **Compile-time deadlock freedom for `#PF` / IRQ**: `MmLock::try_lock()`
//!   returns a read-only `MmReadGuard` (never calls `DerefMut`, never spins),
//!   while `MmLock::try_lock_mut()` fails non-blockingly (`None`) if any
//!   per-VMA reader or writer is active.
//!
//! Lock ordering: `Process` -> `MmLock` (or `VmaReadGuard`) -> `PT_LOCK` -> `Buddy`.
//! Never acquire `MmLock` while holding `VmaReadGuard` or `VmaWriteGuard`.

use alloc::boxed::Box;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::ptr;
use core::sync::atomic::{
    fence, AtomicI32, AtomicPtr, AtomicU16, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering,
};

use crate::owner_lock::{OwnerCpuLock, OwnerCpuMutex, OwnerCpuMutexGuard};
use crate::process::{MmState, HUGE_POLICY_HUGETLB, HUGE_POLICY_NOHUGE, HUGE_POLICY_THP};
use crate::syscall::MmapEntry;

/// Number of hot fault-eligible VMAs cached inline per `MmLock`.
///
/// Each `VmaLockSlot` is 32 bytes (32 * 32 = 1024 bytes inline), keeping
/// `MmLock` compact under tight per-process heap admission budgets while
/// covering virtually all active anonymous working sets. Overflow VMAs fall
/// back transparently to `MmLock::try_lock_mut_for_fault()`.
pub const VMA_LOCK_SLOTS: usize = 32;

/// Hard upper bound on `MmState::mmap_regions` entries scanned during a single
/// `VmaLockTable` rebuild so publication latency stays strictly O(1) even in
/// address spaces with thousands of non-lazy mappings.
const VMA_LOCK_MAX_SCAN: usize = 128;

/// Per-VMA policy flag bits stored in `VmaLockSlot::meta_seq[3:0]`.
pub const VMA_POLICY_HAS_HUGE: u8 = 1 << 0;
pub const VMA_POLICY_NOHUGE: u8 = 1 << 1;
pub const VMA_POLICY_HAS_MBIND: u8 = 1 << 2;
pub const VMA_POLICY_HAS_UFFD: u8 = 1 << 3;
const VMA_POLICY_MASK: u32 = 0x0f;
const VMA_SEQ_STEP: u32 = 1 << 4;

/// Global MM-level flags stored in `VmaLockTable::mm_flags`.
const MM_VMA_BUSY: u8 = 1 << 0;
const MM_VMA_OVERFLOW: u8 = 1 << 1;

// ============================================================================
// `/proc/vmstat` Per-VMA Lock Telemetry (Linux 6.4+ naming)
// ============================================================================

static VMA_LOCK_SUCCESS: AtomicU64 = AtomicU64::new(0);
static VMA_LOCK_ABORT: AtomicU64 = AtomicU64::new(0);
static VMA_LOCK_RETRY: AtomicU64 = AtomicU64::new(0);
static VMA_LOCK_MISS: AtomicU64 = AtomicU64::new(0);

/// Point-in-time snapshot of per-VMA lock telemetry for `/proc/vmstat`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VmaLockStats {
    /// Page faults resolved under a per-VMA read lock without `MmLock`.
    pub vma_lock_success: u64,
    /// Per-VMA read attempts that fell back to `MmLock` (e.g. missing PT,
    /// unfaulted VMA, THP/hugetlb/uffd/mbind, or structural writer active).
    pub vma_lock_abort: u64,
    /// Per-VMA read attempts that encountered an exclusive per-VMA writer and
    /// retried via `SharedFaultResult::Busy`.
    pub vma_lock_retry: u64,
    /// Per-VMA lookup misses (address not present in the hot VMA lock table).
    pub vma_lock_miss: u64,
}

#[inline]
pub fn record_vma_lock_success() {
    // Monotonic VM telemetry counter. lint-fetch-add: allow
    VMA_LOCK_SUCCESS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn record_vma_lock_abort() {
    // Monotonic VM telemetry counter. lint-fetch-add: allow
    VMA_LOCK_ABORT.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn record_vma_lock_retry() {
    // Monotonic VM telemetry counter. lint-fetch-add: allow
    VMA_LOCK_RETRY.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn record_vma_lock_miss() {
    // Monotonic VM telemetry counter. lint-fetch-add: allow
    VMA_LOCK_MISS.fetch_add(1, Ordering::Relaxed);
}

/// Snapshot global per-VMA lock statistics for `/proc/vmstat`.
#[inline]
pub fn vma_lock_stats() -> VmaLockStats {
    VmaLockStats {
        vma_lock_success: VMA_LOCK_SUCCESS.load(Ordering::Relaxed),
        vma_lock_abort: VMA_LOCK_ABORT.load(Ordering::Relaxed),
        vma_lock_retry: VMA_LOCK_RETRY.load(Ordering::Relaxed),
        vma_lock_miss: VMA_LOCK_MISS.load(Ordering::Relaxed),
    }
}

// ============================================================================
// Per-VMA Slot & Snapshot
// ============================================================================

/// Immutable value snapshot captured while holding a [`VmaReadGuard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmaSnapshot {
    pub base: usize,
    pub end: usize,
    pub entry: MmapEntry,
    pub policy_flags: u8,
}

impl VmaSnapshot {
    #[inline]
    pub fn len(&self) -> usize {
        self.end.saturating_sub(self.base)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn has_huge_policy(&self) -> bool {
        (self.policy_flags & VMA_POLICY_HAS_HUGE) != 0
    }

    #[inline]
    pub fn is_nohuge(&self) -> bool {
        (self.policy_flags & VMA_POLICY_NOHUGE) != 0
    }

    #[inline]
    pub fn has_mbind(&self) -> bool {
        (self.policy_flags & VMA_POLICY_HAS_MBIND) != 0
    }

    #[inline]
    pub fn has_uffd(&self) -> bool {
        (self.policy_flags & VMA_POLICY_HAS_UFFD) != 0
    }
}

/// Compact 32-byte atomic VMA lock slot.
struct VmaLockSlot {
    base: AtomicUsize,
    end: AtomicUsize,
    entry_raw: AtomicUsize,
    /// Zero is free, positive values count readers, and `-(cpu + 1)` owns a write.
    rw_lock: AtomicI32,
    /// Bits `[3:0]`: `VMA_POLICY_*`; bits `[31:4]`: per-VMA seqlock counter
    /// (bit 4 == 1 while an in-place per-VMA writer is updating fields).
    meta_seq: AtomicU32,
}

impl VmaLockSlot {
    // Publish ownership in the same CAS as exclusion. A fault on another
    // slot must not be mistaken for reentry just because we hold a guard.
    #[inline]
    fn writer_tag() -> i32 {
        -(cpu_local::current_cpu_id() as i32 + 1)
    }

    #[inline]
    fn try_write(&self) -> bool {
        self.rw_lock
            .compare_exchange(0, Self::writer_tag(), Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    const fn empty() -> Self {
        Self {
            base: AtomicUsize::new(0),
            end: AtomicUsize::new(0),
            entry_raw: AtomicUsize::new(0),
            rw_lock: AtomicI32::new(0),
            meta_seq: AtomicU32::new(0),
        }
    }

    #[inline]
    fn write_quiesced(&self, base: usize, end: usize, entry: MmapEntry, policy_flags: u8) {
        self.base.store(base, Ordering::Relaxed);
        self.end.store(end, Ordering::Relaxed);
        self.entry_raw.store(entry.raw(), Ordering::Relaxed);
        self.rw_lock.store(0, Ordering::Relaxed);
        let prev_seq = self.meta_seq.load(Ordering::Relaxed) & !VMA_POLICY_MASK;
        let next_seq = prev_seq.wrapping_add(VMA_SEQ_STEP * 2);
        self.meta_seq.store(
            next_seq | u32::from(policy_flags & (VMA_POLICY_MASK as u8)),
            Ordering::Release,
        );
    }
}

// ============================================================================
// VmaLockTable + RAII Read / Write Guards
// ============================================================================

/// Result of attempting a lockless per-VMA read lock (`vma_start_read`).
pub enum VmaReadTry<'a> {
    /// Acquired per-VMA read lock without taking `MmLock::inner`.
    Locked(VmaReadGuard<'a>),
    /// Another CPU holds the slot or its snapshot changed. Retry the fault.
    Contended,
    /// This CPU owns the target slot exclusively. Retrying cannot make progress.
    Reentry,
    /// Structural writer active, MM busy (`fork`/`swap_out`), or address not in
    /// the hot VMA lock table — caller should fall back to `MmLock::try_lock_mut()`.
    Fallback,
}

/// A fault cannot wait out any local VMA hold while quiescing the whole MM.
/// Count nested holds across slots, including the interval spent acquiring a
/// slot after registering with the structural writer.
struct VmaOwner<'a> {
    depth: &'a AtomicU32,
    _no_send: PhantomData<*const ()>,
}

impl Drop for VmaOwner<'_> {
    #[inline]
    fn drop(&mut self) {
        self.depth.fetch_sub(1, Ordering::Release);
        #[cfg(target_os = "none")]
        cpu_local::current_cpu().preempt_enable();
    }
}

/// Per-VMA shared read guard (non-`Send` so it always unlocks on the acquiring CPU).
pub struct VmaReadGuard<'a> {
    table: &'a VmaLockTable,
    slot_idx: usize,
    snapshot: VmaSnapshot,
    _owner: VmaOwner<'a>,
}

impl<'a> VmaReadGuard<'a> {
    #[inline]
    pub fn snapshot(&self) -> VmaSnapshot {
        self.snapshot
    }

    #[inline]
    pub fn slot_index(&self) -> usize {
        self.slot_idx
    }
}

impl Drop for VmaReadGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.table.slots[self.slot_idx]
            .rw_lock
            .fetch_sub(1, Ordering::Release);
        self.table.active_readers.fetch_sub(1, Ordering::Release);
    }
}

/// Per-VMA exclusive write guard (non-`Send`).
///
/// Serializes only readers of the target VMA while allowing concurrent page
/// faults on every other VMA in the same `MmLock`. Global structural writers
/// (`MmLockGuard::deref_mut`) wait for `active_vma_writers == 0`.
///
/// Note: authoritative VMA metadata always lives in `MmState::mmap_regions`;
/// `VmaWriteGuard` strictly serializes per-VMA access without mutating the
/// cache out of band.
pub struct VmaWriteGuard<'a> {
    table: &'a VmaLockTable,
    slot_idx: usize,
    _owner: VmaOwner<'a>,
}

impl<'a> VmaWriteGuard<'a> {
    #[inline]
    pub fn slot_index(&self) -> usize {
        self.slot_idx
    }
}

impl Drop for VmaWriteGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.table.slots[self.slot_idx]
            .rw_lock
            .store(0, Ordering::Release);
        self.table
            .active_vma_writers
            .fetch_sub(1, Ordering::Release);
    }
}

/// Heap-admitted lock-free per-MM VMA lock table attached lazily to [`MmLock`].
///
/// Allocated on demand in process context only once an address space actually
/// has a lazy-anonymous VMA, keeping `MmLock` inline overhead to a single
/// 8-byte `AtomicPtr<VmaLockTable>` for kernel threads, zombie placeholders,
/// and dummy PCBs.
pub struct VmaLockTable {
    mm_lock_seq: AtomicU64,
    active_readers: AtomicU32,
    active_vma_writers: AtomicU32,
    owner_depth: [AtomicU32; cpu_local::MAX_CPUS],
    slot_count: AtomicU16,
    mm_flags: AtomicU8,
    pending_lazy_anon_resident_bytes: AtomicU64,
    slots: [VmaLockSlot; VMA_LOCK_SLOTS],
    _charge: mm::HeapCharge,
}

impl core::fmt::Debug for VmaLockTable {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("VmaLockTable")
            .field("mm_lock_seq", &self.mm_lock_seq.load(Ordering::Relaxed))
            .field(
                "active_readers",
                &self.active_readers.load(Ordering::Relaxed),
            )
            .field(
                "active_vma_writers",
                &self.active_vma_writers.load(Ordering::Relaxed),
            )
            .field("slot_count", &self.slot_count.load(Ordering::Relaxed))
            .field("mm_flags", &self.mm_flags.load(Ordering::Relaxed))
            .finish()
    }
}

impl VmaLockTable {
    fn try_new_boxed() -> Result<Box<Self>, ()> {
        let bytes = mm::allocation_charge_bytes(
            core::mem::size_of::<Self>(),
            core::mem::align_of::<Self>(),
        )
        .map_err(|_| ())?;
        let reservation =
            mm::try_reserve_heap(mm::HeapClass::CoreProcess, bytes).map_err(|_| ())?;
        let mut uninit = Box::<Self>::try_new_uninit().map_err(|_| ())?;
        let charge = reservation.commit().map_err(|_| ())?;
        let ptr = uninit.as_mut_ptr();
        // SAFETY: `ptr` points to uninitialized, properly aligned storage owned by
        // `uninit`; every field is written below before `assume_init()`.
        unsafe {
            ptr::addr_of_mut!((*ptr).mm_lock_seq).write(AtomicU64::new(0));
            ptr::addr_of_mut!((*ptr).active_readers).write(AtomicU32::new(0));
            ptr::addr_of_mut!((*ptr).active_vma_writers).write(AtomicU32::new(0));
            ptr::addr_of_mut!((*ptr).owner_depth)
                .write([const { AtomicU32::new(0) }; cpu_local::MAX_CPUS]);
            ptr::addr_of_mut!((*ptr).slot_count).write(AtomicU16::new(0));
            ptr::addr_of_mut!((*ptr).mm_flags).write(AtomicU8::new(0));
            ptr::addr_of_mut!((*ptr).pending_lazy_anon_resident_bytes).write(AtomicU64::new(0));
            let slots_ptr = ptr::addr_of_mut!((*ptr).slots) as *mut VmaLockSlot;
            for i in 0..VMA_LOCK_SLOTS {
                slots_ptr.add(i).write(VmaLockSlot::empty());
            }
            ptr::addr_of_mut!((*ptr)._charge).write(charge);
            Ok(uninit.assume_init())
        }
    }

    #[inline]
    fn has_any_lazy_anon_vma(mm: &MmState) -> bool {
        if mm.fork_in_progress || mm.swap_out_in_progress || mm.swap_out_inhibit > 0 {
            return false;
        }
        mm.mmap_regions
            .values()
            .take(VMA_LOCK_MAX_SCAN)
            .any(|e| e.len() > 0 && e.is_lazy_anon() && !e.is_shared() && !e.is_prot_none())
    }

    #[inline]
    pub fn mm_lock_seq(&self) -> u64 {
        self.mm_lock_seq.load(Ordering::Acquire)
    }

    #[inline]
    pub fn slot_count(&self) -> usize {
        usize::from(self.slot_count.load(Ordering::Acquire))
    }

    #[inline]
    pub fn has_overflow(&self) -> bool {
        (self.mm_flags.load(Ordering::Acquire) & MM_VMA_OVERFLOW) != 0
    }

    #[inline]
    pub fn record_resident_bytes(&self, bytes: u64) {
        if bytes > 0 {
            // Monotonic byte delta folded into MmState::lazy_anon_resident_bytes. lint-fetch-add: allow
            self.pending_lazy_anon_resident_bytes
                .fetch_add(bytes, Ordering::Release);
        }
    }

    #[inline]
    pub fn take_pending_resident_bytes(&self) -> u64 {
        if self
            .pending_lazy_anon_resident_bytes
            .load(Ordering::Relaxed)
            == 0
        {
            return 0;
        }
        self.pending_lazy_anon_resident_bytes
            .swap(0, Ordering::AcqRel)
    }

    /// Binary-search `slots[..count]` for the VMA covering `addr` (`base <= addr < end`).
    /// Caller MUST have stabilized `slots[..count]` via `active_readers` or `active_vma_writers`.
    #[inline]
    fn find_slot_containing(
        slots: &[VmaLockSlot; VMA_LOCK_SLOTS],
        count: usize,
        addr: usize,
    ) -> Option<usize> {
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let base = slots[mid].base.load(Ordering::Relaxed);
            if addr < base {
                hi = mid;
            } else {
                let end = slots[mid].end.load(Ordering::Relaxed);
                if addr < end {
                    return Some(mid);
                }
                lo = mid + 1;
            }
        }
        None
    }

    /// Binary-search `slots[..count]` for exact VMA base `vma_base`.
    #[inline]
    fn find_slot_by_base(
        slots: &[VmaLockSlot; VMA_LOCK_SLOTS],
        count: usize,
        vma_base: usize,
    ) -> Option<usize> {
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let base = slots[mid].base.load(Ordering::Relaxed);
            if vma_base < base {
                hi = mid;
            } else if vma_base > base {
                lo = mid + 1;
            } else {
                return Some(mid);
            }
        }
        None
    }

    #[inline]
    fn track_owner(&self) -> VmaOwner<'_> {
        #[cfg(target_os = "none")]
        cpu_local::current_cpu().preempt_disable();
        let depth = &self.owner_depth[cpu_local::current_cpu_id()];
        // Bounded by nested holds on this CPU, paired with Drop. lint-fetch-add: allow
        depth.fetch_add(1, Ordering::AcqRel);
        VmaOwner {
            depth,
            _no_send: PhantomData,
        }
    }

    #[inline]
    fn held_by_current_cpu(&self) -> bool {
        self.owner_depth[cpu_local::current_cpu_id()].load(Ordering::Acquire) != 0
    }

    /// Attempt to acquire a lockless per-VMA read guard covering `addr` without
    /// acquiring `MmLock::inner` (`OwnerCpuMutex<MmState>`).
    pub fn try_lock_vma_read(&self, addr: usize) -> VmaReadTry<'_> {
        let seq1 = self.mm_lock_seq.load(Ordering::Acquire);
        if (seq1 & 1) != 0 {
            record_vma_lock_abort();
            return VmaReadTry::Fallback;
        }
        if (self.mm_flags.load(Ordering::Relaxed) & MM_VMA_BUSY) != 0 {
            record_vma_lock_abort();
            return VmaReadTry::Fallback;
        }
        // Register as an active reader BEFORE validating `mm_lock_seq` with a
        // SeqCst Dekker barrier matching `begin_write_quiesce`.
        let owner = self.track_owner();
        // Active per-VMA reader refcount. lint-fetch-add: allow
        self.active_readers.fetch_add(1, Ordering::AcqRel);
        fence(Ordering::SeqCst);
        let seq2 = self.mm_lock_seq.load(Ordering::Acquire);
        if seq2 != seq1 {
            self.active_readers.fetch_sub(1, Ordering::Release);
            record_vma_lock_abort();
            return VmaReadTry::Fallback;
        }

        let count = usize::from(self.slot_count.load(Ordering::Acquire)).min(VMA_LOCK_SLOTS);
        if count == 0 {
            self.active_readers.fetch_sub(1, Ordering::Release);
            record_vma_lock_miss();
            return VmaReadTry::Fallback;
        }
        let Some(idx) = Self::find_slot_containing(&self.slots, count, addr) else {
            self.active_readers.fetch_sub(1, Ordering::Release);
            record_vma_lock_miss();
            return VmaReadTry::Fallback;
        };

        let slot = &self.slots[idx];
        // Acquire per-VMA shared read lock (`rw_lock: n -> n + 1`, abort if `< 0`).
        let mut cur = slot.rw_lock.load(Ordering::Acquire);
        loop {
            if cur < 0 || cur == i32::MAX {
                self.active_readers.fetch_sub(1, Ordering::Release);
                record_vma_lock_retry();
                return if cur == VmaLockSlot::writer_tag() {
                    VmaReadTry::Reentry
                } else {
                    VmaReadTry::Contended
                };
            }
            match slot.rw_lock.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }

        let ms1 = slot.meta_seq.load(Ordering::Acquire);
        if (ms1 & VMA_SEQ_STEP) != 0 {
            slot.rw_lock.fetch_sub(1, Ordering::Release);
            self.active_readers.fetch_sub(1, Ordering::Release);
            record_vma_lock_retry();
            return VmaReadTry::Contended;
        }
        let base = slot.base.load(Ordering::Relaxed);
        let end = slot.end.load(Ordering::Relaxed);
        let entry = MmapEntry::from_raw(slot.entry_raw.load(Ordering::Relaxed));
        let policy_flags = (ms1 & VMA_POLICY_MASK) as u8;
        fence(Ordering::Acquire);
        let ms2 = slot.meta_seq.load(Ordering::Relaxed);
        if ms1 != ms2 || addr < base || addr >= end {
            slot.rw_lock.fetch_sub(1, Ordering::Release);
            self.active_readers.fetch_sub(1, Ordering::Release);
            record_vma_lock_retry();
            return VmaReadTry::Contended;
        }

        VmaReadTry::Locked(VmaReadGuard {
            table: self,
            slot_idx: idx,
            snapshot: VmaSnapshot {
                base,
                end,
                entry,
                policy_flags,
            },
            _owner: owner,
        })
    }

    /// Non-blockingly acquire an exclusive per-VMA write lock on `vma_base`.
    /// Returns `None` if a structural writer is active, `vma_base` is not in
    /// the hot VMA table, or the target VMA currently has readers/writer.
    pub fn try_lock_vma_write(&self, vma_base: usize) -> Option<VmaWriteGuard<'_>> {
        let seq1 = self.mm_lock_seq.load(Ordering::Acquire);
        if (seq1 & 1) != 0 {
            return None;
        }
        let owner = self.track_owner();
        // Active per-VMA writer refcount. lint-fetch-add: allow
        self.active_vma_writers.fetch_add(1, Ordering::AcqRel);
        fence(Ordering::SeqCst);
        if self.mm_lock_seq.load(Ordering::Acquire) != seq1 {
            self.active_vma_writers.fetch_sub(1, Ordering::Release);
            return None;
        }
        let count = usize::from(self.slot_count.load(Ordering::Acquire)).min(VMA_LOCK_SLOTS);
        let Some(idx) = Self::find_slot_by_base(&self.slots, count, vma_base) else {
            self.active_vma_writers.fetch_sub(1, Ordering::Release);
            return None;
        };
        if !self.slots[idx].try_write() {
            self.active_vma_writers.fetch_sub(1, Ordering::Release);
            return None;
        }
        Some(VmaWriteGuard {
            table: self,
            slot_idx: idx,
            _owner: owner,
        })
    }

    /// Acquire an exclusive per-VMA write lock on `vma_base`, spinning briefly
    /// to drain active readers of ONLY `vma_base` while unrelated VMAs continue
    /// faulting concurrently. Returns `None` if a structural writer is active,
    /// another per-VMA writer holds `vma_base`, or `vma_base` is not indexed.
    pub fn lock_vma_write(&self, vma_base: usize) -> Option<VmaWriteGuard<'_>> {
        let seq1 = self.mm_lock_seq.load(Ordering::Acquire);
        if (seq1 & 1) != 0 {
            return None;
        }
        let owner = self.track_owner();
        // Active per-VMA writer refcount. lint-fetch-add: allow
        self.active_vma_writers.fetch_add(1, Ordering::AcqRel);
        fence(Ordering::SeqCst);
        if self.mm_lock_seq.load(Ordering::Acquire) != seq1 {
            self.active_vma_writers.fetch_sub(1, Ordering::Release);
            return None;
        }
        let count = usize::from(self.slot_count.load(Ordering::Acquire)).min(VMA_LOCK_SLOTS);
        let Some(idx) = Self::find_slot_by_base(&self.slots, count, vma_base) else {
            self.active_vma_writers.fetch_sub(1, Ordering::Release);
            return None;
        };
        let slot = &self.slots[idx];
        loop {
            let cur = slot.rw_lock.load(Ordering::Acquire);
            if cur < 0 {
                // Another per-VMA writer already owns this slot; back off
                // rather than spinning against another process-context writer.
                self.active_vma_writers.fetch_sub(1, Ordering::Release);
                return None;
            }
            if cur == 0 && slot.try_write() {
                return Some(VmaWriteGuard {
                    table: self,
                    slot_idx: idx,
                    _owner: owner,
                });
            }
            core::hint::spin_loop();
        }
    }

    /// Flip `mm_lock_seq` odd and wait for all active per-VMA readers and
    /// per-VMA writers to finish. Caller MUST hold `MmLock::inner`.
    fn begin_write_quiesce(&self) {
        let seq = self.mm_lock_seq.load(Ordering::Relaxed);
        debug_assert_eq!(seq & 1, 0, "MmLock structural write reentered");
        self.mm_lock_seq
            .store(seq.wrapping_add(1), Ordering::Release);
        fence(Ordering::SeqCst);
        while self.active_readers.load(Ordering::Acquire) != 0
            || self.active_vma_writers.load(Ordering::Acquire) != 0
        {
            core::hint::spin_loop();
        }
    }

    /// Non-blocking variant of [`Self::begin_write_quiesce`] for `#PF` / IRQ
    /// paths (`MmLock::try_lock_mut`). Caller MUST hold `MmLock::inner`.
    fn try_begin_write_quiesce(&self) -> bool {
        let seq = self.mm_lock_seq.load(Ordering::Relaxed);
        debug_assert_eq!(seq & 1, 0, "MmLock try structural write reentered");
        self.mm_lock_seq
            .store(seq.wrapping_add(1), Ordering::Release);
        fence(Ordering::SeqCst);
        if self.active_readers.load(Ordering::Acquire) != 0
            || self.active_vma_writers.load(Ordering::Acquire) != 0
        {
            self.mm_lock_seq.store(seq, Ordering::Release);
            return false;
        }
        true
    }

    /// Republish sorted fault-eligible VMAs from `mm` and flip `mm_lock_seq`
    /// back to even. Caller MUST hold `MmLock::inner` after `begin_write_quiesce`.
    fn publish_and_end_write(&self, mm: &MmState) {
        self.publish_slots_quiesced(mm);
        let seq = self.mm_lock_seq.load(Ordering::Relaxed);
        debug_assert_eq!(seq & 1, 1, "MmLock structural write end without odd seq");
        self.mm_lock_seq
            .store(seq.wrapping_add(1), Ordering::Release);
    }

    /// End a quiesced write section whose indexed VMA metadata did not change
    /// (O(1) single atomic store, skipping any scan of `MmState::mmap_regions`).
    #[inline]
    fn end_write_without_republish(&self) {
        let seq = self.mm_lock_seq.load(Ordering::Relaxed);
        debug_assert_eq!(seq & 1, 1, "MmLock structural write end without odd seq");
        self.mm_lock_seq
            .store(seq.wrapping_add(1), Ordering::Release);
    }

    /// Populate slots directly when no concurrent readers can exist (initial
    /// pre-publication build or after `begin_write_quiesce`).
    fn publish_slots_quiesced(&self, mm: &MmState) {
        let busy = mm.fork_in_progress || mm.swap_out_in_progress || mm.swap_out_inhibit > 0;
        if busy {
            self.slot_count.store(0, Ordering::Relaxed);
            self.mm_flags.store(MM_VMA_BUSY, Ordering::Release);
            return;
        }
        if mm.mmap_regions.is_empty() {
            self.slot_count.store(0, Ordering::Release);
            self.mm_flags.store(0, Ordering::Release);
            return;
        }

        const VMA_LOCK_PUBLISH_WORK_BUDGET: usize = 256;
        let has_huge_map = !mm.huge_ranges.is_empty();
        let has_mbind_list = !mm.mbind_policies.is_empty();
        let has_uffd_list = !mm.uffd_ranges.is_empty();
        let mut written = 0usize;
        let mut scanned = 0usize;
        let mut work_remaining = VMA_LOCK_PUBLISH_WORK_BUDGET;
        let mut overflow = false;

        for (&base, &entry) in mm.mmap_regions.iter() {
            if scanned >= VMA_LOCK_MAX_SCAN || work_remaining == 0 {
                overflow = true;
                break;
            }
            scanned += 1;
            work_remaining -= 1;
            let len = entry.len();
            if len == 0
                || !entry.is_lazy_anon()
                || entry.is_shared()
                || entry.is_prot_none()
                || entry.has_transient()
                || entry.is_unfaulted()
            {
                continue;
            }
            if written >= VMA_LOCK_SLOTS {
                overflow = true;
                break;
            }
            let end = base.saturating_add(len);
            let mut pflags = 0u8;

            if has_huge_map {
                let mut saw_huge = false;
                let mut covered_nohuge = false;
                let mut budget_hit = false;
                if let Some((&h_start, &(h_end, h_pol))) = mm.huge_ranges.range(..=base).next_back()
                {
                    if work_remaining == 0 {
                        budget_hit = true;
                    } else {
                        work_remaining -= 1;
                        if h_end > base {
                            if h_pol == HUGE_POLICY_HUGETLB || h_pol == HUGE_POLICY_THP {
                                saw_huge = true;
                            } else if h_pol == HUGE_POLICY_NOHUGE && h_start <= base && h_end >= end
                            {
                                covered_nohuge = true;
                            }
                        }
                    }
                }
                if !budget_hit && !saw_huge {
                    for (&_h_start, &(_h_end, h_pol)) in mm.huge_ranges.range(base..end) {
                        if work_remaining == 0 {
                            budget_hit = true;
                            break;
                        }
                        work_remaining -= 1;
                        if h_pol == HUGE_POLICY_HUGETLB || h_pol == HUGE_POLICY_THP {
                            saw_huge = true;
                            break;
                        }
                    }
                }
                if budget_hit {
                    overflow = true;
                    break;
                }
                if saw_huge {
                    pflags |= VMA_POLICY_HAS_HUGE;
                } else if covered_nohuge {
                    pflags |= VMA_POLICY_NOHUGE;
                }
            }

            if has_mbind_list {
                let slice = mm.mbind_policies.as_slice();
                if slice.len() > work_remaining {
                    overflow = true;
                    break;
                }
                work_remaining -= slice.len();
                for pol in slice {
                    if pol.start < end && pol.end > base {
                        pflags |= VMA_POLICY_HAS_MBIND;
                        break;
                    }
                }
            }

            if has_uffd_list {
                let uffd_len = mm.uffd_ranges.len();
                if uffd_len > work_remaining {
                    overflow = true;
                    break;
                }
                work_remaining -= uffd_len;
                if mm.range_has_uffd(base, end) {
                    pflags |= VMA_POLICY_HAS_UFFD;
                }
            }

            self.slots[written].write_quiesced(base, end, entry, pflags);
            written += 1;
        }

        self.slot_count.store(written as u16, Ordering::Release);
        self.mm_flags.store(
            if overflow { MM_VMA_OVERFLOW } else { 0 },
            Ordering::Release,
        );
    }
}

// ============================================================================
// MmLock: OwnerCpuMutex<MmState> + Embedded VmaLockTable
// ============================================================================

/// Shared per-process address-space lock combining `OwnerCpuMutex<MmState>`
/// with a lazily allocated lock-free [`VmaLockTable`] for concurrent per-VMA
/// page faults (8-byte inline overhead when no lazy-anon VMAs exist).
#[derive(Debug)]
pub struct MmLock {
    inner: OwnerCpuMutex<MmState>,
    /// Transitions from null to non-null at most once while `self.inner` is
    /// exclusively held in process context; freed only in `Drop for MmLock`.
    vma_table: AtomicPtr<VmaLockTable>,
    /// Lock-free Release/Acquire mirror of `MmState::mm_exec_gen`, published
    /// automatically whenever a mutable `MmLockGuard` drops.
    exec_gen: AtomicU64,
}

impl Drop for MmLock {
    fn drop(&mut self) {
        let ptr = *self.vma_table.get_mut();
        if !ptr.is_null() {
            // SAFETY: `ptr` was allocated via `Box::into_raw` when publishing
            // the per-MM `VmaLockTable` and is exclusively owned by `self`.
            unsafe {
                drop(Box::from_raw(ptr));
            }
        }
    }
}

impl MmLock {
    pub fn new(state: MmState) -> Self {
        let exec_gen = state.mm_exec_gen;
        let inner = OwnerCpuMutex::new(state);
        // Every newly constructed `MmLock` starts with 1 address-space user
        // (its creating task), independent of temporary `Arc<MmLock>` pins
        // held by background workers such as `khugepaged` or `swap`.
        inner.aux_u16().store(1, Ordering::Relaxed);
        Self {
            inner,
            vma_table: AtomicPtr::new(ptr::null_mut()),
            exec_gen: AtomicU64::new(exec_gen),
        }
    }

    /// Current number of tasks (`Process` PCBs) owning a live address-space
    /// reference to this `MmLock` (`mm_users`). Temporary `Arc<MmLock>` clones
    /// held by `khugepaged`, swap-out, or procfs do NOT increment this count.
    #[inline]
    pub fn mm_users(&self) -> usize {
        self.inner.aux_u16().load(Ordering::Acquire) as usize
    }

    /// Increment `mm_users` when another task attaches to this address space
    /// (`CLONE_VM` / `CLONE_THREAD`), returning the updated count.
    #[inline]
    pub fn inc_mm_users(&self) -> usize {
        let prev = self
            .inner
            .aux_u16()
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1))
            .expect("MmLock mm_users overflow");
        (prev as usize) + 1
    }

    /// Decrement `mm_users` when a task detaches from or tears down this
    /// address space, returning the remaining user count (`0` means this
    /// caller is the sole last address-space owner).
    #[inline]
    pub fn dec_mm_users(&self) -> usize {
        let prev = self
            .inner
            .aux_u16()
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                Some(n.saturating_sub(1))
            })
            .unwrap_or(0);
        prev.saturating_sub(1) as usize
    }

    /// Atomically decrement `mm_users` iff `mm_users > 1` (proving at least
    /// one other task still owns this address space). Returns `true` iff the
    /// decrement succeeded.
    #[inline]
    pub fn try_dec_mm_users_if_gt_1(&self) -> bool {
        self.inner
            .aux_u16()
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n > 1).then(|| n - 1)
            })
            .is_ok()
    }

    /// Restore `mm_users = 1` when a uniquely owned `MmLock` is reset for PCB
    /// recycling.
    #[inline]
    pub(crate) fn reset_mm_users_for_recycle(&self) {
        self.inner.aux_u16().store(1, Ordering::Release);
    }

    /// Lock-free read of `MmState::mm_exec_gen` (synchronized with every
    /// `execve` update published on `MmLockGuard::drop`).
    #[inline]
    pub fn exec_gen(&self) -> u64 {
        self.exec_gen.load(Ordering::Acquire)
    }

    #[inline]
    pub fn vma_table(&self) -> Option<&VmaLockTable> {
        let ptr = self.vma_table.load(Ordering::Acquire);
        if ptr.is_null() {
            None
        } else {
            // SAFETY: Once published non-null via Release store under `self.inner`,
            // the `Box<VmaLockTable>` remains alive until `Drop for MmLock`.
            Some(unsafe { &*ptr })
        }
    }

    #[inline]
    pub fn held_by_current_cpu(&self) -> bool {
        self.inner.held_by_current_cpu()
            || self.vma_table().is_some_and(|t| t.held_by_current_cpu())
    }

    /// Acquire the address-space lock in process context.
    ///
    /// Read-only callers (`&MmState`) never stall concurrent per-VMA page
    /// faults. The first `DerefMut` (`&mut MmState`) automatically quiesces
    /// concurrent per-VMA readers, folds lockless resident-page deltas, and
    /// republishes [`VmaLockTable`] on `Drop`.
    #[inline]
    pub fn lock(&self) -> MmLockGuard<'_> {
        let mut guard = self.inner.lock();
        if let Some(table) = self.vma_table() {
            let delta = table.take_pending_resident_bytes();
            if delta > 0 {
                guard.lazy_anon_resident_bytes =
                    guard.lazy_anon_resident_bytes.saturating_add(delta);
            }
        }
        MmLockGuard {
            mm: self,
            guard,
            write_active: false,
            table_quiesced: false,
            needs_republish: false,
            is_fault_guard: false,
        }
    }

    /// Non-blocking read-only acquisition of `MmState` for `#PF` / IRQ / stats
    /// paths. Compile-time read-only (`Deref` without `DerefMut`) so it can
    /// never spin in structural quiesce.
    #[inline]
    pub fn try_lock(&self) -> Option<MmReadGuard<'_>> {
        let mut guard = self.inner.try_lock()?;
        if let Some(table) = self.vma_table() {
            let delta = table.take_pending_resident_bytes();
            if delta > 0 {
                guard.lazy_anon_resident_bytes =
                    guard.lazy_anon_resident_bytes.saturating_add(delta);
            }
        }
        Some(MmReadGuard { guard })
    }

    /// Non-blocking mutable acquisition of `MmState` (republishes `VmaLockTable`
    /// on drop). Fails immediately (`None`) if either `OwnerCpuMutex<MmState>`
    /// is held or any concurrent per-VMA reader/writer is active.
    #[inline]
    pub fn try_lock_mut(&self) -> Option<MmLockGuard<'_>> {
        self.try_lock_mut_inner(true, false)
    }

    /// Non-blocking mutable acquisition for `#PF` / background-scan fallback
    /// paths that mutate only non-indexed accounting (`shared_fault_pt_frames`,
    /// `lazy_anon_resident_bytes`, `khugepaged_sweep_gen`) unless they
    /// explicitly call [`MmLockGuard::mark_vma_dirty`] (e.g. when clearing
    /// `MMAP_REGION_FLAG_UNFAULTED` on a VMA's first fault).
    #[inline]
    pub fn try_lock_mut_for_fault(&self) -> Option<MmLockGuard<'_>> {
        self.try_lock_mut_inner(false, true)
    }

    #[inline]
    fn try_lock_mut_inner(
        &self,
        needs_republish: bool,
        is_fault_guard: bool,
    ) -> Option<MmLockGuard<'_>> {
        let mut guard = self.inner.try_lock()?;
        let table_quiesced = if let Some(table) = self.vma_table() {
            if !table.try_begin_write_quiesce() {
                drop(guard);
                return None;
            }
            let delta = table.take_pending_resident_bytes();
            if delta > 0 {
                guard.lazy_anon_resident_bytes =
                    guard.lazy_anon_resident_bytes.saturating_add(delta);
            }
            true
        } else {
            false
        };
        Some(MmLockGuard {
            mm: self,
            guard,
            write_active: true,
            table_quiesced,
            needs_republish,
            is_fault_guard,
        })
    }

    /// Lockless per-VMA read acquisition for concurrent page faults.
    #[inline]
    pub fn try_lock_vma_read(&self, addr: usize) -> VmaReadTry<'_> {
        let Some(table) = self.vma_table() else {
            record_vma_lock_miss();
            return VmaReadTry::Fallback;
        };
        table.try_lock_vma_read(addr)
    }

    /// Non-blocking per-VMA exclusive write acquisition on `vma_base`.
    #[inline]
    pub fn try_lock_vma_write(&self, vma_base: usize) -> Option<VmaWriteGuard<'_>> {
        self.vma_table()?.try_lock_vma_write(vma_base)
    }

    /// Per-VMA exclusive write acquisition on `vma_base` (drains only readers
    /// of `vma_base` while unrelated VMAs continue faulting concurrently).
    #[inline]
    pub fn lock_vma_write(&self, vma_base: usize) -> Option<VmaWriteGuard<'_>> {
        self.vma_table()?.lock_vma_write(vma_base)
    }

    /// Accumulate resident bytes materialized under a [`VmaReadGuard`].
    #[inline]
    pub fn record_vma_locked_resident_bytes(&self, bytes: u64) {
        if let Some(table) = self.vma_table() {
            table.record_resident_bytes(bytes);
        }
    }
}

impl OwnerCpuLock for MmLock {
    #[inline]
    fn held_by_current_cpu(&self) -> bool {
        MmLock::held_by_current_cpu(self)
    }
}

/// Non-blocking read-only guard returned by [`MmLock::try_lock`].
pub struct MmReadGuard<'a> {
    guard: OwnerCpuMutexGuard<'a, MmState>,
}

impl Deref for MmReadGuard<'_> {
    type Target = MmState;

    #[inline]
    fn deref(&self) -> &MmState {
        &self.guard
    }
}

/// Process-context / mutable guard returned by [`MmLock::lock`] or
/// [`MmLock::try_lock_mut`].
pub struct MmLockGuard<'a> {
    mm: &'a MmLock,
    guard: OwnerCpuMutexGuard<'a, MmState>,
    write_active: bool,
    table_quiesced: bool,
    needs_republish: bool,
    is_fault_guard: bool,
}

impl MmLockGuard<'_> {
    /// Generation before this guard commits. Read-only guards can still fold
    /// pending anonymous fault bytes, so this covers only the VMA maps.
    #[inline]
    pub(crate) fn write_generation(&self) -> u32 {
        self.guard.write_generation()
    }

    /// Explicitly quiesce all concurrent per-VMA fault readers and fold any
    /// pending lockless resident-page deltas into `lazy_anon_resident_bytes`
    /// BEFORE reading placement-sensitive state (such as `MPOL_MF_STRICT`
    /// page-table verification windows in `sys_mbind`).
    #[inline]
    pub fn quiesce_vma_readers(&mut self) {
        if !self.write_active {
            if let Some(table) = self.mm.vma_table() {
                table.begin_write_quiesce();
                let delta = table.take_pending_resident_bytes();
                if delta > 0 {
                    self.guard.lazy_anon_resident_bytes =
                        self.guard.lazy_anon_resident_bytes.saturating_add(delta);
                }
                self.table_quiesced = true;
            }
            self.write_active = true;
        }
    }

    /// Mark indexed VMA metadata as modified so `Drop` republishes `VmaLockTable`.
    #[inline]
    pub fn mark_vma_dirty(&mut self) {
        self.needs_republish = true;
    }
}

impl Deref for MmLockGuard<'_> {
    type Target = MmState;

    #[inline]
    fn deref(&self) -> &MmState {
        &self.guard
    }
}

impl DerefMut for MmLockGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut MmState {
        if !self.write_active {
            self.quiesce_vma_readers();
        }
        if !self.is_fault_guard {
            self.needs_republish = true;
        }
        &mut self.guard
    }
}

impl Drop for MmLockGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.write_active {
            return;
        }
        self.guard.advance_write_generation();
        self.mm
            .exec_gen
            .store(self.guard.mm_exec_gen, Ordering::Release);
        if self.table_quiesced {
            if let Some(table) = self.mm.vma_table() {
                if self.needs_republish {
                    table.publish_and_end_write(&self.guard);
                } else {
                    table.end_write_without_republish();
                }
            }
        } else if self.needs_republish
            && !self.is_fault_guard
            && VmaLockTable::has_any_lazy_anon_vma(&self.guard)
        {
            if let Ok(boxed) = VmaLockTable::try_new_boxed() {
                boxed.publish_slots_quiesced(&self.guard);
                self.mm
                    .vma_table
                    .store(Box::into_raw(boxed), Ordering::Release);
            }
        }
    }
}

// ============================================================================
// Unit & Multi-Threaded Concurrency Tests
// ============================================================================

#[cfg(test)]
mod tests {
    extern crate std;

    use alloc::sync::Arc;
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;
    use crate::process::MbindPolicyRange;
    use crate::syscall::{
        MmapEntry, MMAP_REGION_FLAG_LAZY_ANON, MMAP_REGION_FLAG_PROT_READ,
        MMAP_REGION_FLAG_PROT_WRITE, MMAP_REGION_FLAG_UNFAULTED,
    };

    fn make_lazy_vma(len: usize, extra_flags: usize) -> MmapEntry {
        MmapEntry::from_len_flags(
            len,
            MMAP_REGION_FLAG_LAZY_ANON
                | MMAP_REGION_FLAG_PROT_READ
                | MMAP_REGION_FLAG_PROT_WRITE
                | extra_flags,
        )
    }

    #[test]
    fn vma_guards_report_nested_fault_reentry_until_last_drop() {
        assert!(core::mem::size_of::<MmState>() <= 888);
        let mm = MmLock::new(MmState::new(0x1000_0000));
        let a = 0x2000_0000;
        let b = 0x3000_0000;
        assert!(!mm.held_by_current_cpu());
        {
            let mut state = mm.lock();
            for addr in [a, b] {
                state
                    .mmap_regions
                    .try_insert(addr, make_lazy_vma(4096, 0))
                    .unwrap();
            }
        }
        let assert_reentry = || {
            assert!(mm.try_lock_mut_for_fault().is_none());
            assert!(mm.held_by_current_cpu());
            assert!(OwnerCpuLock::held_by_current_cpu(&mm));
        };
        let VmaReadTry::Locked(first) = mm.try_lock_vma_read(a) else {
            panic!("first reader")
        };
        let VmaReadTry::Locked(second) = mm.try_lock_vma_read(a) else {
            panic!("nested reader")
        };
        assert_reentry();
        drop(first);
        assert_reentry();
        // Simulate a different CPU owning b while this CPU still holds a.
        let slot_b = &mm.vma_table().unwrap().slots[1];
        slot_b.rw_lock.store(-2, Ordering::Release);
        assert!(matches!(mm.try_lock_vma_read(b), VmaReadTry::Contended));
        slot_b.rw_lock.store(0, Ordering::Release);

        let writer = mm.try_lock_vma_write(b).unwrap();
        drop(second);
        assert!(matches!(mm.try_lock_vma_read(b), VmaReadTry::Reentry));
        assert!(mm.try_lock_vma_write(b).is_none());
        assert_reentry();
        drop(writer);
        assert!(!mm.held_by_current_cpu());

        let writer = mm.lock_vma_write(a).unwrap();
        assert_reentry();
        drop(writer);
        assert!(mm.try_lock_mut_for_fault().is_some());
        assert!(!OwnerCpuLock::held_by_current_cpu(&mm));
    }

    #[test]
    fn vma_lock_concurrent_readers_per_vma_write_isolation_and_resident_folding() {
        let mm = MmLock::new(MmState::new(0x1000_0000));
        let vma_a = 0x2000_0000usize;
        let vma_b = 0x3000_0000usize;
        let vma_unfaulted = 0x4000_0000usize;
        let len = 16 * 0x1000;

        {
            let mut guard = mm.lock();
            guard
                .mmap_regions
                .try_insert(vma_a, make_lazy_vma(len, 0))
                .expect("insert vma_a");
            guard
                .mmap_regions
                .try_insert(vma_b, make_lazy_vma(len, 0))
                .expect("insert vma_b");
            guard
                .mmap_regions
                .try_insert(
                    vma_unfaulted,
                    make_lazy_vma(len, MMAP_REGION_FLAG_UNFAULTED),
                )
                .expect("insert unfaulted");
        }

        // Unfaulted VMAs are deliberately excluded so first fault clears UNFAULTED under MmLock.
        assert_eq!(mm.vma_table().unwrap().slot_count(), 2);
        assert!(matches!(
            mm.try_lock_vma_read(vma_unfaulted),
            VmaReadTry::Fallback
        ));

        // Multiple concurrent readers on BOTH the same VMA and different VMAs succeed
        // simultaneously without touching MmLock::inner, and even while read-only MmLock is held.
        let ro_mm = mm.try_lock().expect("read-only try_lock succeeds");
        let r_a1 = match mm.try_lock_vma_read(vma_a + 0x1000) {
            VmaReadTry::Locked(g) => g,
            _ => panic!("expected VmaReadGuard for vma_a #1"),
        };
        let r_a2 = match mm.try_lock_vma_read(vma_a + 0x2000) {
            VmaReadTry::Locked(g) => g,
            _ => panic!("expected VmaReadGuard for vma_a #2"),
        };
        let r_b1 = match mm.try_lock_vma_read(vma_b + 0x3000) {
            VmaReadTry::Locked(g) => g,
            _ => panic!("expected VmaReadGuard for vma_b"),
        };
        assert_eq!(r_a1.snapshot().base, vma_a);
        assert_eq!(r_a2.snapshot().base, vma_a);
        assert_eq!(r_b1.snapshot().base, vma_b);
        drop(ro_mm);

        // Non-blocking mutable MmLock fails cleanly while per-VMA readers are active.
        assert!(mm.try_lock_mut().is_none());

        // Accumulate resident bytes under VmaReadGuard and drop all readers.
        mm.record_vma_locked_resident_bytes(4096);
        mm.record_vma_locked_resident_bytes(4096);
        drop(r_a1);
        drop(r_a2);
        drop(r_b1);

        // Per-VMA exclusive write lock on vma_a blocks ONLY vma_a readers while vma_b stays open.
        let w_a = mm
            .lock_vma_write(vma_a)
            .expect("per-VMA write lock on vma_a");
        assert!(matches!(
            mm.try_lock_vma_read(vma_a + 0x1000),
            VmaReadTry::Reentry
        ));
        {
            let r_b2 = match mm.try_lock_vma_read(vma_b + 0x4000) {
                VmaReadTry::Locked(g) => g,
                _ => panic!("unrelated vma_b must remain readable during vma_a write lock"),
            };
            assert_eq!(r_b2.snapshot().base, vma_b);
        }
        drop(w_a);

        // `quiesce_vma_readers()` blocks concurrent per-VMA reads before mutating or scanning.
        {
            let mut q = mm.lock();
            q.quiesce_vma_readers();
            assert!(matches!(mm.try_lock_vma_read(vma_a), VmaReadTry::Fallback));
            assert!(matches!(mm.try_lock_vma_read(vma_b), VmaReadTry::Fallback));
        }

        // Authoritative protection downgrade through MmLockGuard updates both
        // MmState::mmap_regions and the VmaLockTable slot consistently.
        {
            let mut guard = mm.lock();
            let ro_entry = MmapEntry::from_len_flags(
                len,
                MMAP_REGION_FLAG_LAZY_ANON | MMAP_REGION_FLAG_PROT_READ,
            );
            *guard.mmap_regions.get_mut(&vma_a).unwrap() = ro_entry;
        }

        {
            let r_a3 = match mm.try_lock_vma_read(vma_a) {
                VmaReadTry::Locked(g) => g,
                _ => panic!("vma_a readable after authoritative mprotect commit"),
            };
            assert!(!r_a3.snapshot().entry.prot_write());
        }

        // `try_lock_mut_for_fault` does NOT rebuild the table when VMA metadata is untouched,
        // and DOES republish when `mark_vma_dirty()` is called (e.g. clearing UNFAULTED).
        {
            let mut fg = mm.try_lock_mut_for_fault().expect("fault guard");
            fg.lazy_anon_resident_bytes = fg.lazy_anon_resident_bytes.saturating_add(4096);
        }
        assert_eq!(mm.vma_table().unwrap().slot_count(), 2);
        {
            let mut fg = mm.try_lock_mut_for_fault().expect("fault guard unfaulted");
            fg.mmap_regions
                .get_mut(&vma_unfaulted)
                .unwrap()
                .clear_unfaulted();
            fg.mark_vma_dirty();
        }
        assert_eq!(mm.vma_table().unwrap().slot_count(), 3);

        // Next MmLock::lock() sees the exact folded resident bytes (8192 + 4096 = 12288),
        // and quiesce_vma_readers() followed by mutating PENDING_MPROTECT / mbind
        // MUST still republish the updated VmaLockTable on Drop.
        {
            let mut guard = mm.lock();
            guard.quiesce_vma_readers();
            assert_eq!(guard.lazy_anon_resident_bytes, 12288);
            guard
                .mbind_policies
                .try_push(MbindPolicyRange {
                    start: vma_b,
                    end: vma_b + len,
                    mode: mm::numa::MPOL_BIND,
                    nodemask: 1,
                    home_node: mm::numa::MPOL_HOME_NODE_UNSET,
                })
                .expect("push mbind");
            guard
                .mmap_regions
                .get_mut(&vma_a)
                .unwrap()
                .set_pending_mprotect();
        }
        // vma_a (PENDING_MPROTECT) excluded; vma_b and vma_unfaulted (now faulted) remain indexed.
        assert_eq!(mm.vma_table().unwrap().slot_count(), 2);
        assert!(matches!(mm.try_lock_vma_read(vma_a), VmaReadTry::Fallback));
        match mm.try_lock_vma_read(vma_b) {
            VmaReadTry::Locked(g) => assert!(g.snapshot().has_mbind()),
            _ => panic!("vma_b should remain indexed"),
        }

        // fork_in_progress disables lockless VMA reads immediately.
        {
            let mut guard = mm.lock();
            guard.fork_in_progress = true;
        }
        assert!(matches!(mm.try_lock_vma_read(vma_b), VmaReadTry::Fallback));
    }

    #[test]
    fn vma_lock_multithreaded_concurrent_fault_and_mutation_stress() {
        let mm = Arc::new(MmLock::new(MmState::new(0x1000_0000)));
        let vma_a = 0x2000_0000usize;
        let vma_b = 0x3000_0000usize;
        let len = 64 * 0x1000;

        {
            let mut guard = mm.lock();
            guard
                .mmap_regions
                .try_insert(vma_a, make_lazy_vma(len, 0))
                .expect("insert vma_a");
            guard
                .mmap_regions
                .try_insert(vma_b, make_lazy_vma(len, 0))
                .expect("insert vma_b");
        }

        let stop = Arc::new(AtomicBool::new(false));
        let total_fault_pages = Arc::new(AtomicUsize::new(0));
        let mut handles = std::vec::Vec::new();

        // 4 concurrent faulting threads across vma_a and vma_b.
        for tid in 0..4usize {
            let mm_c = Arc::clone(&mm);
            let total_c = Arc::clone(&total_fault_pages);
            handles.push(std::thread::spawn(move || {
                let target_vma = if tid % 2 == 0 { vma_a } else { vma_b };
                let mut local_ok = 0usize;
                for iter in 0..2000usize {
                    let addr = target_vma + ((iter & 63) * 0x1000);
                    match mm_c.try_lock_vma_read(addr) {
                        VmaReadTry::Locked(g) => {
                            assert_eq!(g.snapshot().base, target_vma);
                            assert!(g.snapshot().entry.is_lazy_anon());
                            mm_c.record_vma_locked_resident_bytes(4096);
                            record_vma_lock_success();
                            local_ok += 1;
                        }
                        // All hosted threads model the same logical CPU.
                        VmaReadTry::Contended | VmaReadTry::Reentry | VmaReadTry::Fallback => {
                            if let Some(mut g) = mm_c.try_lock_mut() {
                                g.lazy_anon_resident_bytes =
                                    g.lazy_anon_resident_bytes.saturating_add(4096);
                                local_ok += 1;
                            } else {
                                std::thread::yield_now();
                            }
                        }
                    }
                }
                total_c.fetch_add(local_ok, Ordering::AcqRel);
            }));
        }

        // Concurrent writer exercising BOTH per-VMA write locks on vma_a and
        // global structural MmLock mutations.
        let mm_w = Arc::clone(&mm);
        let stop_w = Arc::clone(&stop);
        let writer = std::thread::spawn(move || {
            let mut step = 0usize;
            while !stop_w.load(Ordering::Acquire) {
                if step % 3 == 0 {
                    if let Some(wg) = mm_w.lock_vma_write(vma_a) {
                        drop(wg);
                    }
                } else {
                    let mut guard = mm_w.lock();
                    guard.khugepaged_sweep_gen = guard.khugepaged_sweep_gen.wrapping_add(1);
                }
                step += 1;
                std::thread::yield_now();
            }
        });

        for h in handles {
            h.join().expect("reader thread joined");
        }
        stop.store(true, Ordering::Release);
        writer.join().expect("writer thread joined");

        let expected_bytes = (total_fault_pages.load(Ordering::Acquire) as u64) * 4096;
        assert!(expected_bytes > 0);
        let final_guard = mm.lock();
        assert_eq!(
            final_guard.lazy_anon_resident_bytes, expected_bytes,
            "every lockless and fallback fault page must be accounted with zero drift"
        );
        assert!(vma_lock_stats().vma_lock_success > 0);
    }

    #[test]
    fn audit_447_mm_lock_try_dec_mm_users_if_gt_1_no_underflow_at_zero_or_one() {
        let mm = MmLock::new(MmState::new(0x1000_0000));
        assert_eq!(mm.mm_users(), 1);
        assert!(
            !mm.try_dec_mm_users_if_gt_1(),
            "mm_users == 1 must return false and stay 1"
        );
        assert_eq!(mm.mm_users(), 1);

        assert_eq!(mm.dec_mm_users(), 0);
        assert_eq!(mm.mm_users(), 0);
        assert!(
            !mm.try_dec_mm_users_if_gt_1(),
            "mm_users == 0 must return false without underflow panic"
        );
        assert_eq!(mm.mm_users(), 0);

        // Raising mm_users to 2 allows one decrement back to 1, then stops at 1.
        assert_eq!(mm.inc_mm_users(), 1);
        assert_eq!(mm.inc_mm_users(), 2);
        assert!(mm.try_dec_mm_users_if_gt_1());
        assert_eq!(mm.mm_users(), 1);
        assert!(!mm.try_dec_mm_users_if_gt_1());
        assert_eq!(mm.mm_users(), 1);
    }
}
