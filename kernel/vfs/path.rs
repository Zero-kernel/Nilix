//! Object-based mount traversal and process-root confinement.
use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use kernel_core::fs_context::{FsContextState, FsDirectoryHandle};
use mm::{arc_charge_bytes, try_reserve_heap, AdmittedMap, AdmittedVec, HeapCharge, HeapClass};
use spin::RwLock;

use crate::context::OperationContext;
use crate::topology::{Edge, Retirement};
use crate::traits::{FileSystem, Inode};
use crate::types::{FsError, ResolveFlags};

static NEXT_MOUNT: AtomicU64 = AtomicU64::new(1);
static NEXT_ROOT_EPOCH: AtomicU64 = AtomicU64::new(1);
static NEXT_PEER_GROUP: AtomicU64 = AtomicU64::new(1);
pub(crate) const MAX_ANCESTORS: usize = 4096;
pub(crate) const MAX_ROOT_TRANSITIONS: usize = 256;

pub(crate) fn next_root_epoch() -> Result<u64, FsError> {
    allocate_root_epoch(&NEXT_ROOT_EPOCH)
}

fn allocate_root_epoch(counter: &AtomicU64) -> Result<u64, FsError> {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |epoch| {
            epoch.checked_add(1)
        })
        .map_err(|_| FsError::NoMem)
}

fn charge_arc<T>() -> Result<HeapCharge, FsError> {
    try_reserve_heap(
        HeapClass::Vfs,
        arc_charge_bytes::<T>().map_err(|_| FsError::NoMem)?,
    )
    .map_err(|_| FsError::NoMem)?
    .commit()
    .map_err(|_| FsError::NoMem)
}

/// Persistent Linux mount flags stored on each `Mount`.
pub(crate) const MOUNT_FLAG_RDONLY: u64 = 1;
pub(crate) const MOUNT_FLAG_NOSUID: u64 = 2;
pub(crate) const MOUNT_FLAG_NODEV: u64 = 4;
pub(crate) const MOUNT_FLAG_NOEXEC: u64 = 8;
pub(crate) const MOUNT_FLAG_NOSYMFOLLOW: u64 = 256;
pub(crate) const MOUNT_FLAG_NOATIME: u64 = 1024;
pub(crate) const MOUNT_FLAG_NODIRATIME: u64 = 2048;

/// Persistent mount propagation mode stored on each `Mount`.
pub(crate) const MOUNT_PROP_PRIVATE: u32 = 0;
pub(crate) const MOUNT_PROP_UNBINDABLE: u32 = 1;
pub(crate) const MOUNT_PROP_SLAVE: u32 = 2;
pub(crate) const MOUNT_PROP_SHARED: u32 = 3;
/// High bit of `MountState::writer_gate`: set while the mount is read-only so
/// writer admission (`open`, `mmap`, `mprotect`) and `MS_REMOUNT | MS_RDONLY`
/// serialize lock-free without acquiring `topology::read()` under PCB/mm locks.
const WRITER_GATE_RDONLY: u64 = 1u64 << 63;

/// Shared filesystem-wide (superblock-level) read-only state and active-writer
/// counter shared across all bind aliases and namespace clones of the same
/// mounted filesystem instance.
///
/// Ordinary `MS_REMOUNT | MS_RDONLY` operates on `FsWriteState` so an open
/// writer on any bind alias blocks the remount with `EBUSY` and a read-only
/// remount blocks subsequent writes across every alias, while `MS_REMOUNT |
/// MS_BIND` updates only the individual `MountState`.
pub(crate) struct FsWriteState {
    /// Bit 63 = filesystem-wide read-only (`WRITER_GATE_RDONLY`);
    /// bits 0..62 = total active writers across all mounts referencing this FS.
    pub writer_gate: AtomicU64,
    _charge: HeapCharge,
}

impl FsWriteState {
    pub(crate) fn try_new(readonly: bool) -> Result<Arc<Self>, FsError> {
        let initial_gate = if readonly { WRITER_GATE_RDONLY } else { 0 };
        Arc::try_new(Self {
            writer_gate: AtomicU64::new(initial_gate),
            _charge: charge_arc::<Self>()?,
        })
        .map_err(|_| FsError::NoMem)
    }

    #[inline]
    pub(crate) fn is_readonly(&self) -> bool {
        (self.writer_gate.load(Ordering::Acquire) & WRITER_GATE_RDONLY) != 0
    }

    #[inline]
    fn try_inc_writers(&self) -> Result<(), FsError> {
        self.writer_gate
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                if (cur & WRITER_GATE_RDONLY) != 0 {
                    return None;
                }
                let count = cur & !WRITER_GATE_RDONLY;
                let next = count.checked_add(1)?;
                if (next & WRITER_GATE_RDONLY) != 0 {
                    return None;
                }
                Some(next)
            })
            .map(|_| ())
            .map_err(|_| FsError::ReadOnly)
    }

    #[inline]
    fn dec_writers(&self) {
        let _ = self
            .writer_gate
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let rdonly = cur & WRITER_GATE_RDONLY;
                let count = cur & !WRITER_GATE_RDONLY;
                Some(rdonly | count.saturating_sub(1))
            });
    }

    #[inline]
    fn try_set_readonly(&self, readonly: bool) -> Result<bool, FsError> {
        if readonly {
            self.writer_gate
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    if (cur & !WRITER_GATE_RDONLY) != 0 {
                        None
                    } else {
                        Some(WRITER_GATE_RDONLY)
                    }
                })
                .map(|prev| (prev & WRITER_GATE_RDONLY) != 0)
                .map_err(|_| FsError::Busy)
        } else {
            let prev = self
                .writer_gate
                .fetch_and(!WRITER_GATE_RDONLY, Ordering::Release);
            Ok((prev & WRITER_GATE_RDONLY) != 0)
        }
    }
}

const LIFECYCLE_PHASE_SHIFT: u32 = 62;
const LIFECYCLE_REBOOT_BIT: u64 = 1u64 << 61;
const LIFECYCLE_PUBLISHED_BIT: u64 = 1u64 << 60;
/// Set exclusively on `PENDING -> FINALIZING` claims ([`FsLifecycle::try_claim_pending`])
/// so [`crate::manager::Vfs::drain_pending_fs_shutdowns`] distinguishes pending-derived finalizers
/// (which carry a live FIFO `pending_seq`) from direct `ACTIVE -> FINALIZING` batch
/// claims (ordinary `umount` / idle `MNT_DETACH`).
const LIFECYCLE_FROM_PENDING_BIT: u64 = 1u64 << 59;
const LIFECYCLE_OWNER_MASK: u64 = (1u64 << 59) - 1;
const LIFECYCLE_PHASE_MASK: u64 = 3u64 << LIFECYCLE_PHASE_SHIFT;
const LIFECYCLE_PHASE_ACTIVE: u64 = 0u64 << LIFECYCLE_PHASE_SHIFT;
const LIFECYCLE_PHASE_FINALIZING: u64 = 1u64 << LIFECYCLE_PHASE_SHIFT;
const LIFECYCLE_PHASE_FINALIZED: u64 = 2u64 << LIFECYCLE_PHASE_SHIFT;
const LIFECYCLE_PHASE_PENDING: u64 = 3u64 << LIFECYCLE_PHASE_SHIFT;

/// Heap-charged shared counter tracking how many published lifecycles on a
/// [`crate::manager::Vfs`] are currently in `PENDING(0)` awaiting deferred shutdown.
pub(crate) struct PendingShutdownCounter {
    count: AtomicUsize,
    _charge: HeapCharge,
}

impl PendingShutdownCounter {
    pub(crate) fn try_new() -> Result<Arc<Self>, FsError> {
        let charge = charge_arc::<Self>()?;
        Arc::try_new(Self {
            count: AtomicUsize::new(0),
            _charge: charge,
        })
        .map_err(|_| FsError::NoMem)
    }

    #[inline]
    pub(crate) fn load(&self, ordering: Ordering) -> usize {
        self.count.load(ordering)
    }

    #[inline]
    fn inc(&self) {
        let _ = self
            .count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                Some(n.saturating_add(1))
            });
    }

    #[inline]
    fn dec(&self) {
        let _ = self
            .count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                Some(n.saturating_sub(1))
            });
    }
}

/// Unique heap-allocation identity for a live `Arc<dyn FileSystem>` object.
#[inline]
pub(crate) fn fs_identity(fs: &Arc<dyn FileSystem>) -> usize {
    Arc::as_ptr(fs) as *const () as usize
}

/// Result of an atomic ordinary-unmount batch ownership claim on [`FsLifecycle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BatchClaim {
    /// Other logical owners remain; `batch_owners` were atomically released.
    NonFinal,
    /// This transaction owns the sole remaining logical owners and transitioned
    /// the lifecycle to `FINALIZING(batch_owners)`.
    Finalizer,
    /// A system-shutdown sweep is currently flushing this filesystem; caller
    /// should release `topology::write()`, wait sleepably, and retry.
    WaitReboot,
}

/// Result of an atomic lazy-detach (`MNT_DETACH`) ownership claim on [`FsLifecycle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DetachBatchClaim {
    /// Other logical owners remain; `idle_owners` were atomically released.
    NonFinal,
    /// This `MNT_DETACH` batch owned the sole remaining logical owners and
    /// transitioned the lifecycle directly to `FINALIZING(0)` (preserving any
    /// active `REBOOT_BIT` until the in-flight reboot flush clears it). Neither
    /// background `drain_pending_fs_shutdowns()` nor a concurrent reboot sweep
    /// can claim and finalize this ancestor out of topological order before its
    /// detached descendants finish (A-R23-MAJOR-1 / B-R24-1). Caller MUST call
    /// [`FsLifecycle::wait_until_not_reboot_syncing`] before invoking
    /// `shutdown_sync()`.
    ClaimedFinalizer,
    /// The lifecycle was not in `ACTIVE` with `>= idle_owners` (e.g., already
    /// transitioning or busy), or an external `MNT_DETACH` ancestor ordering
    /// barrier (`detach_defer_count > self_order_holds`) is active; leave
    /// detached mounts' `FsOwnerGuard`s armed so dropping them handles any
    /// remaining release cleanly.
    DeferToDrop,
}

/// Result of attempting to claim a `PENDING` lifecycle for deferred finalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PendingClaim {
    Claimed,
    WaitBusy,
    AlreadyDone,
    StillActive,
}

/// Result of coordinating a reboot/halt flush with [`FsLifecycle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RebootSyncClaim {
    ClaimedActive,
    DrainPending,
    Wait,
    AlreadyFinalized,
}

/// Shared superblock-wide logical ownership and finalization coordinator for a
/// single mounted filesystem instance.
///
/// Separate from [`FsWriteState`] (which tracks read-only/writer policy and may
/// be split for detached read-only `open_tree` overrides), and independent of
/// `Arc::strong_count(&fs)` so transient snapshots (`sync(2)`, writeback,
/// diagnostics) never suppress final `shutdown_sync()`.
/// Monotonic ordering sequence stamped when an [`FsLifecycle`] transitions into
/// `PENDING(0)` so `drain_pending_fs_shutdowns()` finalizes deferred filesystems
/// strictly in FIFO (child-before-parent) order.
static NEXT_PENDING_SHUTDOWN_SEQ: AtomicU64 = AtomicU64::new(1);

/// Non-zero token identifying the current task/thread executing `shutdown_sync()`
/// so concurrent `drain_pending_fs_shutdowns()` callers wait for earlier
/// `FINALIZING` children while re-entrant calls on the same thread bail out
/// without self-deadlocking.
#[inline]
pub(crate) fn current_finalizer_token() -> u64 {
    #[cfg(target_os = "none")]
    {
        kernel_core::current_pid()
            .map(|p| (p as u64).wrapping_add(1))
            .unwrap_or(1)
    }
    #[cfg(not(target_os = "none"))]
    {
        extern crate std;
        static NEXT_HOST_THREAD_TOKEN: AtomicU64 = AtomicU64::new(1);
        std::thread_local! {
            static HOST_THREAD_TOKEN: u64 = NEXT_HOST_THREAD_TOKEN
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| cur.checked_add(1))
                .expect("hosted thread finalizer token counter exhausted");
        }
        HOST_THREAD_TOKEN.with(|&t| t)
    }
}

/// Atomic single-load classification of [`FsLifecycle::state`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LifecyclePhaseSnapshot {
    Active,
    Pending,
    Finalizing,
    Finalized,
}

/// RAII guard registering [`current_finalizer_token`] as the active owner of
/// an [`FsLifecycle`] during `shutdown_sync()` / `on_finalized()` so reentrant
/// pending-shutdown drains or foreign-detach waits on the same task/thread bail
/// out cleanly instead of self-deadlocking.
pub(crate) struct FinalizerOwnerGuard<'a> {
    lifecycle: &'a FsLifecycle,
    token: u64,
}

impl Drop for FinalizerOwnerGuard<'_> {
    fn drop(&mut self) {
        let _ = self.lifecycle.finalizer_owner.compare_exchange(
            self.token,
            0,
            Ordering::Release,
            Ordering::Relaxed,
        );
    }
}

pub(crate) struct FsLifecycle {
    state: AtomicU64,
    /// Ordering sequence assigned upon entering `PENDING(0)` (`0` until pending).
    pending_seq: AtomicU64,
    /// Non-zero [`current_finalizer_token`] of the task currently executing
    /// `shutdown_sync()` in `FINALIZING` phase (`0` when idle).
    finalizer_owner: AtomicU64,
    /// Number of active `MNT_DETACH` finalizers currently finalizing detached
    /// descendants of this filesystem before releasing this ancestor for
    /// deferred `PENDING(0)` finalization (A-R25-2 / B-R25-2). Unlike logical
    /// owners, this barrier does NOT inflate `owners` and is only acquired once
    /// `attached_owners == 0` (via a `SeqCst` Dekker handshake with
    /// [`Self::try_acquire_owner`]), guaranteeing zero live mounts or attachable
    /// trees can concurrently reference this lifecycle while the hold is active.
    detach_defer_count: core::sync::atomic::AtomicU32,
    /// Number of live attached/attachable [`FsOwnerGuard`] tokens (mounted in a
    /// `NamespaceMountTable` or held in a `PinnedMountTree`). Decremented under
    /// `topology::write()` when a mount is detached or disarmed; dropping an
    /// already-detached mount's FD never mutates this counter.
    attached_owners: AtomicU64,
    #[cfg(test)]
    reboot_wait_count: core::sync::atomic::AtomicUsize,
    pending_counter: Option<Arc<PendingShutdownCounter>>,
    _charge: HeapCharge,
}

/// RAII barrier preventing background `drain_pending_fs_shutdowns()`, reboot
/// `DrainPending`, or a competing `MNT_DETACH` from claiming a `PENDING(0)`
/// ancestor lifecycle while the holding `MNT_DETACH` is still finalizing its
/// detached descendants (A-R25-2 / B-R25-2).
pub(crate) struct DetachOrderHoldGuard {
    lifecycle: Arc<FsLifecycle>,
    armed: bool,
}

impl DetachOrderHoldGuard {
    /// Release this ancestor ordering barrier without waking waiters when
    /// protection has already been handed off atomically to `FINALIZING(0)`
    /// under `topology::write()` (avoiding premature waiter wakeup under lock:
    /// A-R27-2). Clears `armed` so normal destruction releases `self.lifecycle`
    /// without leaking its `Arc<FsLifecycle>` or `HeapCharge` (A-R28-1).
    #[inline]
    pub(crate) fn transfer_to_finalizing(mut self) {
        if self.armed {
            self.armed = false;
            self.lifecycle
                .detach_defer_count
                .fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for DetachOrderHoldGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let prev = self
            .lifecycle
            .detach_defer_count
            .fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            self.lifecycle.notify_waiters();
            if self.lifecycle.is_pending() {
                kernel_core::bdi_flush::note_pending_fs_shutdown();
            }
        }
    }
}

impl FsLifecycle {
    /// Allocate a brand-new unpublished lifecycle with 1 initial logical owner.
    /// Until [`Self::mark_published`] is called, dropping that sole owner
    /// transitions directly `ACTIVE(1) -> FINALIZED(0)` without publishing
    /// `PENDING(0)` or waking deferred shutdown workers.
    pub(crate) fn try_new_with_owner(
        pending_counter: Option<Arc<PendingShutdownCounter>>,
    ) -> Result<(Arc<Self>, FsOwnerGuard), FsError> {
        let lc = Arc::try_new(Self {
            state: AtomicU64::new(LIFECYCLE_PHASE_ACTIVE | 1),
            pending_seq: AtomicU64::new(0),
            finalizer_owner: AtomicU64::new(0),
            detach_defer_count: core::sync::atomic::AtomicU32::new(0),
            attached_owners: AtomicU64::new(0),
            #[cfg(test)]
            reboot_wait_count: core::sync::atomic::AtomicUsize::new(0),
            pending_counter,
            _charge: charge_arc::<Self>()?,
        })
        .map_err(|_| FsError::NoMem)?;
        let guard = FsOwnerGuard::new(Arc::clone(&lc));
        Ok((lc, guard))
    }

    pub(crate) fn try_new_standalone_owner() -> Result<FsOwnerGuard, FsError> {
        let (lc, guard) = Self::try_new_with_owner(None)?;
        lc.mark_published();
        Ok(guard)
    }

    /// Mark a newly constructed mount or detached mount-tree lifecycle as
    /// published so subsequent owner acquisitions, reboot coordination, and
    /// deferred `PENDING(0)` shutdown apply to it.
    pub(crate) fn mark_published(&self) {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            if (cur & LIFECYCLE_PHASE_MASK) != LIFECYCLE_PHASE_ACTIVE {
                return;
            }
            let next = cur | LIFECYCLE_PUBLISHED_BIT;
            if next == cur {
                return;
            }
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    pub(crate) fn is_published(&self) -> bool {
        (self.state.load(Ordering::Acquire) & LIFECYCLE_PUBLISHED_BIT) != 0
    }

    #[inline]
    pub(crate) fn wait_key(&self) -> kernel_core::wait_key::WaitKey {
        kernel_core::wait_key::WaitKey::FsShutdown((self as *const Self) as u64)
    }

    #[inline]
    pub(crate) fn notify_waiters(&self) {
        kernel_core::wait_key::notify_wait_key_direct(self.wait_key());
    }

    #[inline]
    pub(crate) fn is_finalizing(&self) -> bool {
        (self.state.load(Ordering::Acquire) & LIFECYCLE_PHASE_MASK) == LIFECYCLE_PHASE_FINALIZING
    }

    #[inline]
    pub(crate) fn is_finalized(&self) -> bool {
        (self.state.load(Ordering::Acquire) & LIFECYCLE_PHASE_MASK) == LIFECYCLE_PHASE_FINALIZED
    }

    #[inline]
    pub(crate) fn is_pending(&self) -> bool {
        (self.state.load(Ordering::Acquire) & LIFECYCLE_PHASE_MASK) == LIFECYCLE_PHASE_PENDING
    }

    #[inline]
    pub(crate) fn current_pending_seq() -> u64 {
        NEXT_PENDING_SHUTDOWN_SEQ.load(Ordering::Acquire)
    }

    /// Classify the lifecycle phase, `LIFECYCLE_REBOOT_BIT`, and
    /// `LIFECYCLE_FROM_PENDING_BIT` from a single `Acquire` load so concurrent
    /// drainers cannot miss a `PENDING -> FINALIZING` transition or confuse a
    /// direct `ACTIVE -> FINALIZING` batch claim with a pending-derived finalizer.
    #[inline]
    pub(crate) fn phase_snapshot(&self) -> (LifecyclePhaseSnapshot, bool, bool) {
        let raw = self.state.load(Ordering::Acquire);
        let phase = match raw & LIFECYCLE_PHASE_MASK {
            LIFECYCLE_PHASE_ACTIVE => LifecyclePhaseSnapshot::Active,
            LIFECYCLE_PHASE_PENDING => LifecyclePhaseSnapshot::Pending,
            LIFECYCLE_PHASE_FINALIZING => LifecyclePhaseSnapshot::Finalizing,
            _ => LifecyclePhaseSnapshot::Finalized,
        };
        (
            phase,
            (raw & LIFECYCLE_REBOOT_BIT) != 0,
            (raw & LIFECYCLE_FROM_PENDING_BIT) != 0,
        )
    }

    #[inline]
    pub(crate) fn pending_seq(&self) -> u64 {
        self.pending_seq.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn enter_finalizer_owner(&self) -> FinalizerOwnerGuard<'_> {
        let token = current_finalizer_token();
        self.finalizer_owner.store(token, Ordering::Release);
        FinalizerOwnerGuard {
            lifecycle: self,
            token,
        }
    }

    #[inline]
    pub(crate) fn is_finalizer_owned_by_current(&self) -> bool {
        let owner = self.finalizer_owner.load(Ordering::Acquire);
        owner != 0 && owner == current_finalizer_token()
    }

    /// Shared CAS helper for publishing `PENDING(0)` with a monotonic
    /// `pending_seq`, balanced `pending_counter` accounting, and background
    /// shutdown notification. Used by both [`Self::release_owner_on_drop`] and
    /// [`Self::abort_finalizing_to_pending`].
    fn try_publish_pending_cas(&self, cur: u64, reboot_bit: u64) -> Result<(), u64> {
        let Some(ref counter) = self.pending_counter else {
            let next = LIFECYCLE_PHASE_FINALIZED | reboot_bit;
            return self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                .map(|_| ());
        };
        // Increment `pending_counter` BEFORE publishing `PENDING(0)` via
        // Release CAS so `pending_counter` never underflows on concurrent claim,
        // and stamp `pending_seq` ONLY AFTER winning the CAS so a losing/failed
        // CAS can never leave a stale non-zero `pending_seq` on an `ACTIVE`
        // lifecycle or overwrite a later winning sequence.
        counter.inc();
        let next = LIFECYCLE_PHASE_PENDING | LIFECYCLE_PUBLISHED_BIT | reboot_bit;
        match self
            .state
            .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => {
                // Order-only FIFO sequence for deferred shutdown draining, never an identity.
                // lint-fetch-add: allow
                let seq = NEXT_PENDING_SHUTDOWN_SEQ.fetch_add(1, Ordering::AcqRel);
                self.pending_seq.store(seq, Ordering::Release);
                kernel_core::bdi_flush::note_pending_fs_shutdown();
                Ok(())
            }
            Err(actual) => {
                counter.dec();
                Err(actual)
            }
        }
    }

    #[inline]
    pub(crate) fn is_reboot_syncing(&self) -> bool {
        (self.state.load(Ordering::Acquire) & LIFECYCLE_REBOOT_BIT) != 0
    }

    #[inline]
    pub(crate) fn has_detach_order_hold(&self) -> bool {
        self.detach_defer_count.load(Ordering::Acquire) != 0
    }

    /// Acquire a zero-owner-impact ancestor ordering barrier iff this lifecycle
    /// has zero remaining attached/attachable mounts (`attached_owners == 0`).
    ///
    /// Uses a `SeqCst` Dekker handshake paired with [`Self::try_acquire_owner`]
    /// so no concurrent mount acquisition and ancestor order-hold can both
    /// succeed: while a returned [`DetachOrderHoldGuard`] is live, zero mount
    /// tables or `PinnedMountTree`s can reference this lifecycle generation,
    /// structurally ruling out AB-BA deadlocks across concurrent `MNT_DETACH`
    /// calls on cross-mounted bind aliases.
    pub(crate) fn try_acquire_detach_order_hold_if_unattached(
        self: &Arc<Self>,
    ) -> Option<DetachOrderHoldGuard> {
        if self.attached_owners.load(Ordering::Acquire) != 0 {
            return None;
        }
        // lint-fetch-add: allow
        self.detach_defer_count.fetch_add(1, Ordering::SeqCst);
        let guard = DetachOrderHoldGuard {
            lifecycle: Arc::clone(self),
            armed: true,
        };
        if self.attached_owners.load(Ordering::SeqCst) != 0 {
            drop(guard);
            return None;
        }
        Some(guard)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn note_reboot_wait_for_test(&self) {
        // lint-fetch-add: allow
        self.reboot_wait_count.fetch_add(1, Ordering::AcqRel);
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn reboot_wait_count_for_test(&self) -> usize {
        self.reboot_wait_count.load(Ordering::Acquire)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn owner_count_for_test(&self) -> u64 {
        self.state.load(Ordering::Acquire) & LIFECYCLE_OWNER_MASK
    }

    /// Sleepably wait (with NO topology, view, or registry spinlocks held) while
    /// `pred` holds on this lifecycle.
    fn wait_while(&self, mut pred: impl FnMut(&Self) -> bool) {
        if !pred(self) {
            return;
        }
        let key = self.wait_key();
        let guard = kernel_core::wait_key::PollWaitGuard::try_acquire(&[key]);
        loop {
            if let Some(ref g) = guard {
                g.prepare_scan();
            }
            if !pred(self) {
                return;
            }
            if let Some(ref g) = guard {
                g.wait_or_yield();
            } else {
                #[cfg(target_os = "none")]
                kernel_core::scheduler_hook::drain_and_force_reschedule();
                #[cfg(not(target_os = "none"))]
                core::hint::spin_loop();
            }
        }
    }

    pub(crate) fn wait_until_not_reboot_syncing(&self) {
        self.wait_while(Self::is_reboot_syncing);
    }

    pub(crate) fn wait_until_not_finalizing_or_rebooting(&self) {
        self.wait_while(|lc| {
            lc.is_finalizing()
                || lc.is_reboot_syncing()
                || (lc.is_pending() && lc.has_detach_order_hold())
        });
    }

    /// Acquire one additional logical owner (`MountState` or `PinnedMountNode`).
    /// Fails with `FsError::Busy` if the lifecycle is unpublished, no longer
    /// `ACTIVE`, or actively held under an unattached ancestor detach barrier.
    pub(crate) fn try_acquire_owner(self: &Arc<Self>) -> Result<FsOwnerGuard, FsError> {
        if self.detach_defer_count.load(Ordering::Acquire) != 0 {
            return Err(FsError::Busy);
        }
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let phase = cur & LIFECYCLE_PHASE_MASK;
            let published_bit = cur & LIFECYCLE_PUBLISHED_BIT;
            if phase != LIFECYCLE_PHASE_ACTIVE || published_bit == 0 {
                return Err(FsError::Busy);
            }
            let reboot_bit = cur & LIFECYCLE_REBOOT_BIT;
            let owners = cur & LIFECYCLE_OWNER_MASK;
            let next_owners = owners.checked_add(1).ok_or(FsError::NoMem)?;
            if (next_owners & !LIFECYCLE_OWNER_MASK) != 0 {
                return Err(FsError::NoMem);
            }
            let next = LIFECYCLE_PHASE_ACTIVE | reboot_bit | published_bit | next_owners;
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    let guard = FsOwnerGuard::new(Arc::clone(self));
                    if self.detach_defer_count.load(Ordering::SeqCst) != 0 {
                        drop(guard);
                        return Err(FsError::Busy);
                    }
                    return Ok(guard);
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Acquire one additional logical owner in detached state (for synthetic
    /// non-attachable mounts synthesized by `fd_file_handle()` on `open_tree` /
    /// `fsmount` descriptors) without transiently incrementing
    /// `attached_owners` (B-R27-1).
    pub(crate) fn try_acquire_detached_owner(self: &Arc<Self>) -> Result<FsOwnerGuard, FsError> {
        if self.detach_defer_count.load(Ordering::Acquire) != 0 {
            return Err(FsError::Busy);
        }
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let phase = cur & LIFECYCLE_PHASE_MASK;
            let published_bit = cur & LIFECYCLE_PUBLISHED_BIT;
            if phase != LIFECYCLE_PHASE_ACTIVE || published_bit == 0 {
                return Err(FsError::Busy);
            }
            let reboot_bit = cur & LIFECYCLE_REBOOT_BIT;
            let owners = cur & LIFECYCLE_OWNER_MASK;
            let next_owners = owners.checked_add(1).ok_or(FsError::NoMem)?;
            if (next_owners & !LIFECYCLE_OWNER_MASK) != 0 {
                return Err(FsError::NoMem);
            }
            let next = LIFECYCLE_PHASE_ACTIVE | reboot_bit | published_bit | next_owners;
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    let guard = FsOwnerGuard::new_detached(Arc::clone(self));
                    if self.detach_defer_count.load(Ordering::SeqCst) != 0 {
                        drop(guard);
                        return Err(FsError::Busy);
                    }
                    return Ok(guard);
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Acquire an additional logical owner token on an `ACTIVE` lifecycle
    /// within the same atomic mount-propagation transaction (before
    /// `mark_published()` has exposed the filesystem to external callers).
    pub(crate) fn try_acquire_owner_in_transaction(
        self: &Arc<Self>,
    ) -> Result<FsOwnerGuard, FsError> {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let phase = cur & LIFECYCLE_PHASE_MASK;
            let published_bit = cur & LIFECYCLE_PUBLISHED_BIT;
            if phase != LIFECYCLE_PHASE_ACTIVE {
                return Err(FsError::Busy);
            }
            let reboot_bit = cur & LIFECYCLE_REBOOT_BIT;
            let owners = cur & LIFECYCLE_OWNER_MASK;
            let next_owners = owners.checked_add(1).ok_or(FsError::NoMem)?;
            if (next_owners & !LIFECYCLE_OWNER_MASK) != 0 {
                return Err(FsError::NoMem);
            }
            let next = LIFECYCLE_PHASE_ACTIVE | reboot_bit | published_bit | next_owners;
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return Ok(FsOwnerGuard::new(Arc::clone(self))),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Atomically decide whether an ordinary unmount releasing `batch_owners`
    /// (`> 0`) idle logical owners is non-final (other owners remain) or final
    /// (sole remaining owners -> transitions to `FINALIZING(batch_owners)`).
    pub(crate) fn try_claim_or_release_batch(
        &self,
        batch_owners: u64,
    ) -> Result<BatchClaim, FsError> {
        if batch_owners == 0 {
            return Err(FsError::Invalid);
        }
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let phase = cur & LIFECYCLE_PHASE_MASK;
            let published_bit = cur & LIFECYCLE_PUBLISHED_BIT;
            if phase != LIFECYCLE_PHASE_ACTIVE || published_bit == 0 {
                return Err(FsError::Busy);
            }
            let reboot_bit = cur & LIFECYCLE_REBOOT_BIT;
            let owners = cur & LIFECYCLE_OWNER_MASK;
            if owners > batch_owners {
                let next =
                    LIFECYCLE_PHASE_ACTIVE | reboot_bit | published_bit | (owners - batch_owners);
                match self.state.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return Ok(BatchClaim::NonFinal),
                    Err(actual) => cur = actual,
                }
            } else if owners == batch_owners {
                if reboot_bit != 0 {
                    return Ok(BatchClaim::WaitReboot);
                }
                let next = LIFECYCLE_PHASE_FINALIZING | published_bit | batch_owners;
                match self.state.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return Ok(BatchClaim::Finalizer),
                    Err(actual) => cur = actual,
                }
            } else {
                return Err(FsError::Invalid);
            }
        }
    }

    /// Revert a failed ordinary unmount from `FINALIZING(batch_owners)` back to
    /// `ACTIVE(batch_owners)`. Caller must call [`Self::notify_waiters`] after
    /// releasing topology and registry locks.
    pub(crate) fn abort_finalizing(&self, batch_owners: u64) {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let phase = cur & LIFECYCLE_PHASE_MASK;
            if phase != LIFECYCLE_PHASE_FINALIZING {
                return;
            }
            let reboot_bit = cur & LIFECYCLE_REBOOT_BIT;
            let published_bit = cur & LIFECYCLE_PUBLISHED_BIT;
            let next = LIFECYCLE_PHASE_ACTIVE
                | reboot_bit
                | published_bit
                | (batch_owners & LIFECYCLE_OWNER_MASK);
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Revert a failed ordinary unmount from `FINALIZING` to `PENDING(0)` when
    /// every namespace owning a victim mount was destroyed or foreign-detached
    /// during unlocked `shutdown_sync()`. Shares [`Self::try_publish_pending_cas`]
    /// with [`Self::release_owner_on_drop`] so `pending_seq`, `pending_counter`,
    /// and deferred-drain wakeup remain identical across both transitions.
    pub(crate) fn abort_finalizing_to_pending(&self) -> bool {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let phase = cur & LIFECYCLE_PHASE_MASK;
            if phase != LIFECYCLE_PHASE_FINALIZING {
                return false;
            }
            let reboot_bit = cur & LIFECYCLE_REBOOT_BIT;
            let published_bit = cur & LIFECYCLE_PUBLISHED_BIT;
            if published_bit != 0 {
                match self.try_publish_pending_cas(cur, reboot_bit) {
                    Ok(()) => return self.pending_counter.is_some(),
                    Err(actual) => {
                        cur = actual;
                        continue;
                    }
                }
            }
            let next = LIFECYCLE_PHASE_FINALIZED | reboot_bit;
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return false,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Atomically claim exclusive `FINALIZING(0)` ownership for a lazy-detach
    /// (`MNT_DETACH`) batch when `idle_owners` accounts for all remaining
    /// logical owners and no external ancestor ordering barrier is held
    /// (`detach_defer_count <= self_order_holds`, preserving any active
    /// `REBOOT_BIT` so the caller waits for an in-flight reboot flush before
    /// issuing final `shutdown_sync()`), release `idle_owners` in place when
    /// other owners survive (`NonFinal`), or return `DeferToDrop` if not
    /// `ACTIVE` with `>= idle_owners` or blocked by an external order hold.
    ///
    /// Prevents a concurrent `drain_pending_fs_shutdowns()` or reboot sweep
    /// from claiming a detached parent filesystem before its detached children
    /// have completed `shutdown_sync()` (A-R23-MAJOR-1 / B-R23-1 / B-R24-1 /
    /// A-R26-1 / B-R26-1).
    pub(crate) fn try_claim_or_release_detach_batch(
        &self,
        idle_owners: u64,
        self_order_holds: u32,
    ) -> DetachBatchClaim {
        debug_assert!(idle_owners > 0);
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let phase = cur & LIFECYCLE_PHASE_MASK;
            let reboot_bit = cur & LIFECYCLE_REBOOT_BIT;
            let published_bit = cur & LIFECYCLE_PUBLISHED_BIT;
            let owners = cur & LIFECYCLE_OWNER_MASK;
            if phase != LIFECYCLE_PHASE_ACTIVE || owners < idle_owners {
                return DetachBatchClaim::DeferToDrop;
            }
            if owners > idle_owners {
                let next = phase | reboot_bit | published_bit | (owners - idle_owners);
                match self.state.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return DetachBatchClaim::NonFinal,
                    Err(actual) => cur = actual,
                }
            } else {
                // Sole remaining logical owners belong to this idle detach
                // batch. If another `MNT_DETACH` holds an external ancestor
                // ordering barrier (`detach_defer_count > self_order_holds`)
                // while finalizing its descendants, defer to drop (`PENDING(0)`)
                // so we wait until that barrier releases. Otherwise transition
                // directly to `FINALIZING(0) | reboot_bit` so neither
                // `drain_pending_fs_shutdowns()` nor a finishing reboot sweep
                // can steal finalization out of topological order.
                if self.detach_defer_count.load(Ordering::Acquire) > self_order_holds {
                    return DetachBatchClaim::DeferToDrop;
                }
                let next = LIFECYCLE_PHASE_FINALIZING | reboot_bit | published_bit;
                match self.state.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return DetachBatchClaim::ClaimedFinalizer,
                    Err(actual) => cur = actual,
                }
            }
        }
    }

    /// Commit terminal finalization (`FINALIZING(_) -> FINALIZED(0)`). Caller
    /// must call [`Self::notify_waiters`] after releasing topology and registry locks.
    pub(crate) fn complete_finalizing(&self) {
        self.state
            .store(LIFECYCLE_PHASE_FINALIZED, Ordering::Release);
    }

    /// Claim a `PENDING(0)` lifecycle for deferred finalization.
    pub(crate) fn try_claim_pending(&self) -> PendingClaim {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let phase = cur & LIFECYCLE_PHASE_MASK;
            let reboot_bit = cur & LIFECYCLE_REBOOT_BIT;
            match phase {
                LIFECYCLE_PHASE_PENDING => {
                    if reboot_bit != 0 || self.has_detach_order_hold() {
                        return PendingClaim::WaitBusy;
                    }
                    // Wait for the sole `-> PENDING` CAS winner's immediate
                    // `pending_seq` stamp before transitioning to `FINALIZING`.
                    if self.pending_seq.load(Ordering::Acquire) == 0 {
                        core::hint::spin_loop();
                        cur = self.state.load(Ordering::Acquire);
                        continue;
                    }
                    match self.state.compare_exchange_weak(
                        cur,
                        LIFECYCLE_PHASE_FINALIZING
                            | LIFECYCLE_PUBLISHED_BIT
                            | LIFECYCLE_FROM_PENDING_BIT,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            if let Some(ref counter) = self.pending_counter {
                                counter.dec();
                            }
                            return PendingClaim::Claimed;
                        }
                        Err(actual) => cur = actual,
                    }
                }
                LIFECYCLE_PHASE_FINALIZING => return PendingClaim::WaitBusy,
                LIFECYCLE_PHASE_FINALIZED => return PendingClaim::AlreadyDone,
                _ => return PendingClaim::StillActive,
            }
        }
    }

    /// Coordinate a system-shutdown/reboot flush with live or finalizing owners.
    pub(crate) fn try_begin_reboot_sync(&self) -> RebootSyncClaim {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let phase = cur & LIFECYCLE_PHASE_MASK;
            let reboot_bit = cur & LIFECYCLE_REBOOT_BIT;
            let published_bit = cur & LIFECYCLE_PUBLISHED_BIT;
            if phase == LIFECYCLE_PHASE_FINALIZED
                || (phase == LIFECYCLE_PHASE_ACTIVE && published_bit == 0)
            {
                return RebootSyncClaim::AlreadyFinalized;
            }
            if phase == LIFECYCLE_PHASE_FINALIZING || reboot_bit != 0 {
                return RebootSyncClaim::Wait;
            }
            if phase == LIFECYCLE_PHASE_PENDING {
                if self.has_detach_order_hold() {
                    return RebootSyncClaim::Wait;
                }
                // Never claim `PENDING` out of `pending_seq` FIFO order: signal
                // the reboot loop to drain pending shutdowns in strict child-
                // before-parent order instead.
                return RebootSyncClaim::DrainPending;
            } else {
                let next = cur | LIFECYCLE_REBOOT_BIT;
                match self.state.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return RebootSyncClaim::ClaimedActive,
                    Err(actual) => cur = actual,
                }
            }
        }
    }

    /// Finish a reboot flush of an `ACTIVE` filesystem. Returns `true` if the
    /// last logical owner transitioned into `PENDING` or `FINALIZING` (e.g.,
    /// via concurrent `MNT_DETACH` claiming `FINALIZING(0) | REBOOT_BIT`) while
    /// reboot was flushing, signalling the reboot loop to claim `PENDING` or
    /// wait for the owning finalizer before returning (B-R24-1).
    pub(crate) fn finish_reboot_sync_active(&self) -> bool {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let next = cur & !LIFECYCLE_REBOOT_BIT;
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    return matches!(
                        next & LIFECYCLE_PHASE_MASK,
                        LIFECYCLE_PHASE_PENDING | LIFECYCLE_PHASE_FINALIZING
                    );
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Cancel an owner acquired during a failed mount construction before publication.
    /// Returns `true` if this was the sole owner (`ACTIVE(1) -> FINALIZED(0)`),
    /// signalling the caller to remove the unpublished entry from `fs_registry`.
    pub(crate) fn cancel_unpublished_owner(&self) -> bool {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let phase = cur & LIFECYCLE_PHASE_MASK;
            let reboot_bit = cur & LIFECYCLE_REBOOT_BIT;
            let published_bit = cur & LIFECYCLE_PUBLISHED_BIT;
            let owners = cur & LIFECYCLE_OWNER_MASK;
            if phase != LIFECYCLE_PHASE_ACTIVE || owners == 0 {
                return false;
            }
            if owners > 1 {
                let next = LIFECYCLE_PHASE_ACTIVE | reboot_bit | published_bit | (owners - 1);
                match self.state.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return false,
                    Err(actual) => cur = actual,
                }
            } else {
                let next = LIFECYCLE_PHASE_FINALIZED | reboot_bit;
                match self.state.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return true,
                    Err(actual) => cur = actual,
                }
            }
        }
    }

    /// Allocation-free destructor release for an armed [`FsOwnerGuard`].
    fn release_owner_on_drop(&self) {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let phase = cur & LIFECYCLE_PHASE_MASK;
            let reboot_bit = cur & LIFECYCLE_REBOOT_BIT;
            let published_bit = cur & LIFECYCLE_PUBLISHED_BIT;
            let owners = cur & LIFECYCLE_OWNER_MASK;
            if phase != LIFECYCLE_PHASE_ACTIVE || owners == 0 {
                return;
            }
            if owners > 1 {
                let next = LIFECYCLE_PHASE_ACTIVE | reboot_bit | published_bit | (owners - 1);
                match self.state.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return,
                    Err(actual) => cur = actual,
                }
            } else if published_bit != 0 {
                match self.try_publish_pending_cas(cur, reboot_bit) {
                    Ok(()) => return,
                    Err(actual) => cur = actual,
                }
            } else {
                // Unpublished mount construction failed before publication:
                // retire directly without publishing `PENDING(0)` or waking
                // deferred shutdown workers.
                let next = LIFECYCLE_PHASE_FINALIZED | reboot_bit;
                match self.state.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return,
                    Err(actual) => cur = actual,
                }
            }
        }
    }
}

const OWNER_GUARD_DISARMED: u8 = 0;
const OWNER_GUARD_ATTACHED: u8 = 1;
const OWNER_GUARD_DETACHED: u8 = 2;

/// RAII logical ownership token attached 1-to-1 to each [`MountState`] and each
/// `PinnedMountNode`. Never implements infallible `Clone`; acquiring another
/// logical owner must go through one of the fallible lifecycle constructors:
/// - [`FsLifecycle::try_acquire_owner`] for attached/attachable mounts and
///   `PinnedMountNode`s (`OWNER_GUARD_ATTACHED`),
/// - [`FsLifecycle::try_acquire_detached_owner`] for synthetic non-attachable
///   mounts synthesized by `fd_file_handle()` (`OWNER_GUARD_DETACHED`), or
/// - [`FsLifecycle::try_acquire_owner_in_transaction`] for provisional
///   multi-mount propagation transactions.
pub(crate) struct FsOwnerGuard {
    lifecycle: Arc<FsLifecycle>,
    state: core::sync::atomic::AtomicU8,
}

impl FsOwnerGuard {
    #[inline]
    fn new(lifecycle: Arc<FsLifecycle>) -> Self {
        // lint-fetch-add: allow
        lifecycle.attached_owners.fetch_add(1, Ordering::SeqCst);
        Self {
            lifecycle,
            state: core::sync::atomic::AtomicU8::new(OWNER_GUARD_ATTACHED),
        }
    }

    #[inline]
    fn new_detached(lifecycle: Arc<FsLifecycle>) -> Self {
        Self {
            lifecycle,
            state: core::sync::atomic::AtomicU8::new(OWNER_GUARD_DETACHED),
        }
    }

    #[inline]
    pub(crate) fn lifecycle(&self) -> &Arc<FsLifecycle> {
        &self.lifecycle
    }

    /// Transition an armed attached mount token to detached state once removed
    /// from its `NamespaceMountTable` under `topology::write()`, decrementing
    /// `attached_owners` immediately while keeping its logical owner armed
    /// until the final `Arc<Mount>` drops.
    #[inline]
    pub(crate) fn mark_detached(&self) {
        if self
            .state
            .compare_exchange(
                OWNER_GUARD_ATTACHED,
                OWNER_GUARD_DETACHED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            self.lifecycle
                .attached_owners
                .fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Disarm this token WITHOUT decrementing `lifecycle` — used only after an
    /// atomic batch transition already accounted for this owner.
    #[inline]
    pub(crate) fn disarm(&self) {
        if self.state.swap(OWNER_GUARD_DISARMED, Ordering::AcqRel) == OWNER_GUARD_ATTACHED {
            self.lifecycle
                .attached_owners
                .fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Cancel an unpublished owner acquired before mount publication failed.
    /// Returns `(lifecycle, was_sole_owner)` so the caller can remove an
    /// unpublished singleton entry from `Vfs::fs_registry`.
    #[inline]
    pub(crate) fn cancel_unpublished(self) -> (Arc<FsLifecycle>, bool) {
        let prev = self.state.swap(OWNER_GUARD_DISARMED, Ordering::AcqRel);
        if prev == OWNER_GUARD_ATTACHED {
            self.lifecycle
                .attached_owners
                .fetch_sub(1, Ordering::SeqCst);
        }
        let sole = if prev != OWNER_GUARD_DISARMED {
            self.lifecycle.cancel_unpublished_owner()
        } else {
            false
        };
        (Arc::clone(&self.lifecycle), sole)
    }
    /// Release this armed ownership token immediately (allocation-free), making
    /// the subsequent `Drop` a no-op. Used by `PinnedMountTree::drop` to
    /// release logical owners strictly in precomputed SCC-condensed
    /// descendant-before-ancestor lifecycle order even when bind aliases share
    /// one lifecycle across multiple depths.
    #[inline]
    pub(crate) fn release_now(&self) {
        let prev = self.state.swap(OWNER_GUARD_DISARMED, Ordering::AcqRel);
        if prev == OWNER_GUARD_ATTACHED {
            self.lifecycle
                .attached_owners
                .fetch_sub(1, Ordering::SeqCst);
        }
        if prev != OWNER_GUARD_DISARMED {
            self.lifecycle.release_owner_on_drop();
        }
    }
}

impl Drop for FsOwnerGuard {
    fn drop(&mut self) {
        self.release_now();
    }
}

/// Admitted, shareable mount source string preserved across bind mounts,
/// `MS_MOVE`, `pivot_root`, and mount-namespace clones for `/proc/mounts`.
pub(crate) struct MountSource {
    text: mm::AdmittedString,
    _charge: HeapCharge,
}

impl MountSource {
    pub(crate) fn try_new(source: &str) -> Result<Arc<Self>, FsError> {
        use core::fmt::Write;
        let mut text = mm::AdmittedString::new(HeapClass::Vfs);
        text.write_str(source).map_err(|_| FsError::NoMem)?;
        Arc::try_new(Self {
            text,
            _charge: charge_arc::<Self>()?,
        })
        .map_err(|_| FsError::NoMem)
    }

    #[inline]
    pub(crate) fn as_str(&self) -> &str {
        self.text.as_str()
    }
}

/// Live per-namespace mount policy and busy/writer accounting.
///
/// Shared across `MS_MOVE` and `pivot_root` representations of the same logical
/// mount within a single namespace (so open FDs and handles always observe live
/// remount flags and contribute to `active_writers` / busy-umount refcounts),
/// while freshly instantiated when cloning a mount namespace so child namespaces
/// cannot mutate a parent namespace's per-mount flags or pin it against unmount.
pub(crate) struct MountState {
    /// Persistent Linux `MS_*` mount flags (`MS_RDONLY`, `MS_NOSUID`, `MS_NODEV`,
    /// `MS_NOEXEC`, `MS_NOSYMFOLLOW`, etc.).
    pub flags: AtomicU64,
    /// Persistent mount propagation mode (`MOUNT_PROP_PRIVATE`, `UNBINDABLE`, `SLAVE`, or `SHARED`).
    pub propagation: AtomicU32,
    /// Shared propagation peer-group ID (`0` when not `SHARED`).
    pub peer_group: AtomicU64,
    /// Upstream master peer-group ID for slave and Linux shared+slave mounts
    /// (`0` when this mount does not receive propagation from a master group).
    pub master_group: AtomicU64,
    /// Propagation transaction sequence number (`0` for non-transactional
    /// mounts; non-zero `tx_seq` while provisionally inserted inside a
    /// propagation transaction). Excluded from filesystem visibility snapshots
    /// (`visible_filesystems`, `all_mounted_filesystems`,
    /// `try_all_mounted_filesystems`) while `tx_seq > vfs.tx_committed_seq`.
    pub tx_seq: AtomicU64,
    /// Two-step `MNT_EXPIRE` probe latch (cleared whenever a non-umount operation uses the mount).
    pub expire_marked: AtomicBool,
    /// Set when this mount is lazily detached (`MNT_DETACH`) or unmounted so `..`
    /// traversal from retained descriptors stops at the detached mount root instead
    /// of escaping through its former parent edge.
    pub detached: AtomicBool,
    /// Permanent retirement flag set on EVERY mount permanently removed from
    /// its owning namespace view (both outermost detached roots AND nested
    /// descendants), ensuring retained descendant FDs stay invalid even if the
    /// owning `NamespaceMountTable` is later destroyed while preserving
    /// `detached` strictly on outermost roots for internal `..` traversal.
    pub retired: AtomicBool,
    /// Set during Phase 1 of an ordinary two-phase unmount while `shutdown_sync()`
    /// runs outside `topology::write()`. Keeps the mountpoint covered against
    /// concurrent `rmdir`/replacement `mount` while rejecting new path crossings
    /// and structural mutations with `FsError::Busy`.
    pub unmounting: AtomicBool,
    /// Set when a committed post-RPC foreign-namespace removal detaches a mount
    /// that was reserved (`unmounting == true`) by an in-flight ordinary unmount.
    /// Ensures foreign-detach out-of-lock finalization waits for the ordinary
    /// unmount's `FINALIZING(0)` lifecycle before finalizing ancestors, and never
    /// double-finalizes or double-disarms the victim.
    pub foreign_detached_while_unmounting: AtomicBool,
    /// Linux `MNT_LOCKED`: set on mounts cloned across a user-namespace privilege
    /// boundary so less-privileged user namespaces cannot unmount or non-recursively
    /// bind-bypass overmounts / masked paths inherited from an ancestor namespace.
    pub locked: AtomicBool,
    /// Owning mount namespace ID (`0` until bound to a `NamespaceMountTable`).
    pub owner_ns_id: AtomicU64,
    /// Weak back-reference to the owning `NamespaceMountTable` so retained directory
    /// FDs from another mount namespace follow crossings in their original mount tree
    /// without forming a reference cycle.
    owner_table: spin::Once<Weak<NamespaceMountTable>>,
    /// Bit 63 = per-mount read-only gate (`WRITER_GATE_RDONLY`); bits 0..62 = number
    /// of active writable file descriptions and writable `MAP_SHARED` mappings
    /// pinned to this mount (gates `MS_REMOUNT | MS_BIND | MS_RDONLY` lock-free).
    pub writer_gate: AtomicU64,
    /// Direct `MS_MOVE` relocation generation counter for this mount instance
    /// (incremented when this mount is relocated via `MS_MOVE`, left unchanged
    /// when an ancestor subtree is rebuilt by `move_mount`).
    pub move_generation: AtomicU64,
    /// Superblock-wide read-only and writer gate shared across bind aliases.
    pub fs_state: Arc<FsWriteState>,
    /// Logical filesystem ownership token keeping `FsLifecycle` alive across
    /// `MS_MOVE`/`pivot_root` replacements until this mount instance and all its
    /// open handles are released.
    pub owner: FsOwnerGuard,
    /// Optional mount source name supplied to `mount(2)` (`None` falls back to `fs_type`).
    pub source: Option<Arc<MountSource>>,
    /// Immutable mount ID mapping attached via `mount_setattr(MOUNT_ATTR_IDMAP)`
    /// or `open_tree_attr(MOUNT_ATTR_IDMAP)`.
    pub idmap: Option<Arc<kernel_core::user_namespace::MountIdmap>>,
    _charge: HeapCharge,
}

pub(crate) fn allocate_peer_group_id() -> Result<u64, FsError> {
    NEXT_PEER_GROUP
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| FsError::NoMem)
}

impl MountState {
    pub(crate) fn try_new(flags: u64, propagation: u32) -> Result<Arc<Self>, FsError> {
        let fs_state = FsWriteState::try_new((flags & MOUNT_FLAG_RDONLY) != 0)?;
        Self::try_new_with_fs_state(flags, propagation, fs_state, None)
    }

    pub(crate) fn try_new_with_fs_state(
        flags: u64,
        propagation: u32,
        fs_state: Arc<FsWriteState>,
        source: Option<Arc<MountSource>>,
    ) -> Result<Arc<Self>, FsError> {
        Self::try_new_with_fs_state_and_idmap(flags, propagation, fs_state, source, None)
    }

    pub(crate) fn try_new_with_fs_state_and_idmap(
        flags: u64,
        propagation: u32,
        fs_state: Arc<FsWriteState>,
        source: Option<Arc<MountSource>>,
        idmap: Option<Arc<kernel_core::user_namespace::MountIdmap>>,
    ) -> Result<Arc<Self>, FsError> {
        let owner = FsLifecycle::try_new_standalone_owner()?;
        Self::try_new_with_fs_state_idmap_and_owner(
            flags,
            propagation,
            fs_state,
            source,
            idmap,
            owner,
        )
    }

    pub(crate) fn try_new_with_fs_state_idmap_and_owner(
        flags: u64,
        propagation: u32,
        fs_state: Arc<FsWriteState>,
        source: Option<Arc<MountSource>>,
        idmap: Option<Arc<kernel_core::user_namespace::MountIdmap>>,
        owner: FsOwnerGuard,
    ) -> Result<Arc<Self>, FsError> {
        let initial_gate = if (flags & MOUNT_FLAG_RDONLY) != 0 {
            WRITER_GATE_RDONLY
        } else {
            0
        };
        let peer_group = if propagation == MOUNT_PROP_SHARED {
            allocate_peer_group_id()?
        } else {
            0
        };
        Arc::try_new(Self {
            flags: AtomicU64::new(flags),
            propagation: AtomicU32::new(propagation),
            peer_group: AtomicU64::new(peer_group),
            master_group: AtomicU64::new(0),
            tx_seq: AtomicU64::new(0),
            expire_marked: AtomicBool::new(false),
            detached: AtomicBool::new(false),
            retired: AtomicBool::new(false),
            unmounting: AtomicBool::new(false),
            foreign_detached_while_unmounting: AtomicBool::new(false),
            locked: AtomicBool::new(false),
            owner_ns_id: AtomicU64::new(0),
            owner_table: spin::Once::new(),
            writer_gate: AtomicU64::new(initial_gate),
            move_generation: AtomicU64::new(0),
            fs_state,
            owner,
            source,
            idmap,
            _charge: charge_arc::<Self>()?,
        })
        .map_err(|_| FsError::NoMem)
    }

    #[inline]
    pub(crate) fn bind_owner_table(&self, ns_id: u64, table: &Arc<NamespaceMountTable>) {
        self.owner_ns_id.store(ns_id, Ordering::Release);
        self.owner_table.call_once(|| Arc::downgrade(table));
    }

    #[inline]
    pub(crate) fn owner_table(&self) -> Option<Arc<NamespaceMountTable>> {
        self.owner_table.get().and_then(Weak::upgrade)
    }

    #[inline]
    pub(crate) fn has_owner(&self) -> bool {
        self.owner_table.get().is_some()
    }

    #[inline]
    pub(crate) fn mark_retired(&self) {
        self.retired.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn is_retired(&self) -> bool {
        self.retired.load(Ordering::Acquire)
    }
}

/// Weak identity handle to a namespace mount that remains valid across
/// ancestor `move_mount` / `pivot_root` subtree rebuilds (which replace
/// `Arc<Mount>` while sharing `Arc<MountState>` and `id`), while still
/// detecting detachment (`detached`) and direct `MS_MOVE` relocations
/// (`move_generation`).
#[derive(Clone)]
pub(crate) struct MountIdentityRef {
    pub(crate) id: u64,
    pub(crate) state: Weak<MountState>,
    pub(crate) move_generation: u64,
}

impl MountIdentityRef {
    #[inline]
    pub(crate) fn from_mount(mount: &Mount) -> Self {
        Self {
            id: mount.id,
            state: Arc::downgrade(&mount.state),
            move_generation: mount.move_generation,
        }
    }

    /// Upgrade the owning `MountState` and namespace mount table, failing closed
    /// if the mount was unmounted or detached.
    #[inline]
    pub(crate) fn upgrade_table(&self) -> Option<(Arc<MountState>, Arc<NamespaceMountTable>)> {
        let state = self.state.upgrade()?;
        if state.detached.load(Ordering::Acquire) || state.retired.load(Ordering::Acquire) {
            return None;
        }
        let table = state.owner_table()?;
        Some((state, table))
    }

    /// Resolve the live `Arc<Mount>` in `view`, requiring exact `MountState`
    /// identity, non-detached and non-unmounting state, and (when
    /// `check_move_gen` is true) unchanged `move_generation`.
    #[inline]
    pub(crate) fn resolve_live(
        &self,
        view: &MountView,
        check_move_gen: bool,
    ) -> Option<Arc<Mount>> {
        let state = self.state.upgrade()?;
        if state.detached.load(Ordering::Acquire)
            || state.retired.load(Ordering::Acquire)
            || state.unmounting.load(Ordering::Acquire)
        {
            return None;
        }
        view.mounts
            .get(&self.id)
            .filter(|m| {
                Arc::ptr_eq(&m.state, &state)
                    && !m.is_detached()
                    && !m.is_retired()
                    && !m.is_unmounting()
                    && (!check_move_gen || m.move_generation == self.move_generation)
            })
            .cloned()
    }
}

/// Exact directory-entry identity `(parent_ino, leaf_name)` covered by a
/// non-directory bind mount, so hardlinks to the same inode are distinguished
/// cleanly for mount crossing, local `EBUSY`, foreign detachment, and renames.
/// Pins `parent_inode` for the lifetime of the covered entry so backends such
/// as FAT32 or FUSE never evict/renumber the parent directory while covered.
#[derive(Clone)]
pub(crate) struct CoveredEntry {
    pub parent_inode: Arc<dyn Inode>,
    pub parent_ino: u64,
    pub name: ExecEntryName,
    pub case_insensitive: bool,
    /// True on single-link filesystems with multiple alias spellings per
    /// directory entry (e.g. FAT32 8.3 short alias + LFN), so once `(fs_id,
    /// covered_ino, parent_ino)` match, any alias spelling refers to the same
    /// covered directory entry.
    pub single_link_aliases: bool,
}

impl CoveredEntry {
    #[inline]
    pub(crate) fn matches_name(&self, name: &str) -> bool {
        self.single_link_aliases
            || entry_name_matches(self.name.as_str(), name, self.case_insensitive)
    }
}

#[inline]
pub(crate) fn entry_name_matches(a: &str, b: &str, case_insensitive: bool) -> bool {
    if case_insensitive {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

pub(crate) struct Mount {
    pub id: u64,
    /// Root inode of this mount (equals `fs.root_inode()` for normal mounts,
    /// or the bound subdirectory/file inode for `MS_BIND` mounts).
    pub root: Arc<dyn Inode>,
    pub fs: Arc<dyn FileSystem>,
    /// Live per-namespace mount policy and writer/busy refcount state.
    ///
    /// **Drop-order invariant**: declared strictly BEFORE `covered`,
    /// `covered_parent`, `covered_entry`, `covered_dir_entry`, and `parent` so
    /// dropping a child `Mount` releases this mount's `FsOwnerGuard` (stamping
    /// child `PENDING(0)` + `pending_seq`) strictly BEFORE releasing parent
    /// inodes and dropping the parent `Edge<Mount>` (stamping parent
    /// `PENDING(0)` with a strictly larger `pending_seq`).
    pub state: Arc<MountState>,
    pub covered: Option<Arc<dyn Inode>>,
    pub parent: Option<Edge<Mount>>,
    /// Cached `(parent_mount_id, covered_fs_id, covered_ino)` for zero-vtable
    /// `cross_down()` mount-point matching (`0` when root mount).
    pub parent_id: u64,
    pub covered_fs_id: u64,
    pub covered_ino: u64,
    /// Snapshot of `state.move_generation` when this `Mount` placement was
    /// created, distinguishing direct `MS_MOVE` from ancestor subtree rebuilds.
    pub move_generation: u64,
    /// Live leaf tracker for `covered` inside its parent directory on
    /// single-file bind mounts (`None` for directory mounts).
    covered_leaf_track: spin::Once<crate::devpts::ExternalPtmxLeafTrack>,
    /// Parent directory inode of `covered` on single-file bind mounts, enabling
    /// recursive `open_tree` + `move_mount` to revalidate descendant single-file
    /// mountpoints before publication.
    covered_parent: spin::Once<Arc<dyn Inode>>,
    /// Covered directory-entry identity `(parent_ino, leaf_name)` for non-directory
    /// mounts (protected by `has_covered_entry` fast-path flag so directory
    /// mounts incur zero lock acquisitions during `cross_down()`).
    has_covered_entry: AtomicBool,
    /// True when this mount is stacked directly over another mount's root
    /// (`covered.inode == parent_mount.root`), so it matches stacked traversal
    /// crossings (`entry == None`) and, when stacked over a file bind mount
    /// whose `root_source_entry` is known, matches ONLY that underlying source
    /// dentry on named mutations (never unrelated hardlinks of that inode).
    covered_is_stacked: AtomicBool,
    covered_entry: RwLock<Option<CoveredEntry>>,
    /// Source directory-entry identity of `self.root` when this mount is a
    /// non-directory bind mount (e.g. bind `/x` -> `/a` records `(/, "x")`).
    /// Propagated to mounts stacked on top of `self.root` so mutating `/x`
    /// still enforces mountpoint busy/foreign-detach without affecting
    /// unrelated hardlinks of `/x`.
    has_root_source_entry: AtomicBool,
    root_source_entry: RwLock<Option<CoveredEntry>>,
    /// Optional placement `(parent_inode, leaf_name)` recorded for directory
    /// mounts so recursive `open_tree(CLONE)` snapshots can revalidate that
    /// pinned directory mountpoints still exist when later attached. Never
    /// affects `matches_covered_entry` (directories have no hardlinks).
    has_covered_dir_entry: AtomicBool,
    covered_dir_entry: RwLock<Option<CoveredEntry>>,
    /// Intrusive singly-linked list slot for zero-allocation deferred mount
    /// teardown outside `topology` (populated at most once when removed from
    /// its active `MountView` under `topology::write()`, drained strictly
    /// outside `topology`).
    pub(crate) detach_next: spin::Mutex<Option<Arc<Mount>>>,
    /// Temporary visitation state used exclusively under `topology::write()` by
    /// the allocation-free foreign-detach fallback (`0 = unvisited`, `1 = keep`,
    /// `2 = detach descendant`, `3 = detach outermost root`).
    pub(crate) detach_mark: AtomicU8,
    /// Temporary tree depth recorded by the allocation-free fallback so
    /// out-of-lock finalization runs strictly child-before-parent in O(K log K).
    pub(crate) detach_depth: AtomicU32,
    /// Intrusive zero-allocation deferred retirement for displaced
    /// `CoveredEntry::parent_inode` references under OOM (drained strictly
    /// outside `topology`).
    pub(crate) retire_inode_queued: AtomicBool,
    pub(crate) retire_inode_next: spin::Mutex<Option<Arc<Mount>>>,
    pub(crate) retire_inode: spin::Mutex<[Option<Arc<dyn Inode>>; 3]>,
    _disk_mount_track: crate::topology::DiskFsMountTrack,
    _charge: HeapCharge,
}

impl Mount {
    pub fn try_new(
        fs: Arc<dyn FileSystem>,
        covered: Option<&ResolvedPath>,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<Arc<Self>, FsError> {
        Self::try_new_with_attrs(fs, covered, 0, MOUNT_PROP_PRIVATE, retirement)
    }

    pub(crate) fn try_new_with_attrs(
        fs: Arc<dyn FileSystem>,
        covered: Option<&ResolvedPath>,
        flags: u64,
        propagation: u32,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<Arc<Self>, FsError> {
        let id = NEXT_MOUNT
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| FsError::NoSpace)?;
        Self::try_represent_with_attrs(id, fs, covered, flags, propagation, retirement)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_new_with_root_fs_state_idmap_and_owner(
        fs: Arc<dyn FileSystem>,
        root: Arc<dyn Inode>,
        covered: Option<&ResolvedPath>,
        flags: u64,
        propagation: u32,
        fs_state: Arc<FsWriteState>,
        source: Option<Arc<MountSource>>,
        idmap: Option<Arc<kernel_core::user_namespace::MountIdmap>>,
        owner: FsOwnerGuard,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<Arc<Self>, FsError> {
        let id = NEXT_MOUNT
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| FsError::NoSpace)?;
        Self::try_represent_with_root_fs_state_idmap_and_owner(
            id,
            fs,
            root,
            covered,
            flags,
            propagation,
            fs_state,
            source,
            idmap,
            owner,
            retirement,
        )
    }

    /// Preserve the mounted object's ID while replacing its immutable ancestry.
    /// The caller supplies only owners from the replacement graph.
    pub(crate) fn try_represent(
        id: u64,
        fs: Arc<dyn FileSystem>,
        covered: Option<&ResolvedPath>,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<Arc<Self>, FsError> {
        Self::try_represent_with_attrs(id, fs, covered, 0, MOUNT_PROP_PRIVATE, retirement)
    }

    pub(crate) fn try_represent_with_attrs(
        id: u64,
        fs: Arc<dyn FileSystem>,
        covered: Option<&ResolvedPath>,
        flags: u64,
        propagation: u32,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<Arc<Self>, FsError> {
        let state = MountState::try_new(flags, propagation)?;
        Self::try_represent_with_state(id, fs, covered, state, retirement)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_represent_with_root_fs_state_idmap_and_owner(
        id: u64,
        fs: Arc<dyn FileSystem>,
        root: Arc<dyn Inode>,
        covered: Option<&ResolvedPath>,
        flags: u64,
        propagation: u32,
        fs_state: Arc<FsWriteState>,
        source: Option<Arc<MountSource>>,
        idmap: Option<Arc<kernel_core::user_namespace::MountIdmap>>,
        owner: FsOwnerGuard,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<Arc<Self>, FsError> {
        let state = MountState::try_new_with_fs_state_idmap_and_owner(
            flags,
            propagation,
            fs_state,
            source,
            idmap,
            owner,
        )?;
        Self::try_represent_with_root_and_state(id, fs, root, covered, state, retirement)
    }

    /// Replace a mount's ancestry within the same namespace while sharing its
    /// live `MountState` (flags, propagation, expire latch, active writers, and
    /// busy-unmount strong refcount) with existing open descriptors/handles.
    pub(crate) fn try_represent_with_state(
        id: u64,
        fs: Arc<dyn FileSystem>,
        covered: Option<&ResolvedPath>,
        state: Arc<MountState>,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<Arc<Self>, FsError> {
        let root = fs.root_inode();
        Self::try_represent_with_root_and_state(id, fs, root, covered, state, retirement)
    }

    pub(crate) fn try_represent_with_root_and_state(
        id: u64,
        fs: Arc<dyn FileSystem>,
        root: Arc<dyn Inode>,
        covered: Option<&ResolvedPath>,
        state: Arc<MountState>,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<Arc<Self>, FsError> {
        let move_generation = state.move_generation.load(Ordering::Acquire);
        Self::try_represent_with_root_state_and_move_gen(
            id,
            fs,
            root,
            covered,
            state,
            move_generation,
            retirement,
        )
    }

    pub(crate) fn try_represent_with_root_state_and_move_gen(
        id: u64,
        fs: Arc<dyn FileSystem>,
        root: Arc<dyn Inode>,
        covered: Option<&ResolvedPath>,
        state: Arc<MountState>,
        move_generation: u64,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<Arc<Self>, FsError> {
        let (parent_id, covered_fs_id, covered_ino) = match covered {
            Some(path) => (path.mount.id, path.inode.fs_id(), path.inode.ino()),
            None => (0, 0, 0),
        };
        let parent = covered
            .map(|path| Edge::try_new(path.mount.clone(), retirement))
            .transpose()?;
        let covered = covered.map(|path| path.inode.clone());
        let charge = charge_arc::<Self>()?;
        let disk_mount_track = crate::topology::DiskFsMountTrack::new(fs.is_disk_backed_fs());
        Arc::try_new(Self {
            id,
            fs,
            root,
            covered,
            parent,
            parent_id,
            covered_fs_id,
            covered_ino,
            move_generation,
            covered_leaf_track: spin::Once::new(),
            covered_parent: spin::Once::new(),
            has_covered_entry: AtomicBool::new(false),
            covered_is_stacked: AtomicBool::new(false),
            covered_entry: RwLock::new(None),
            has_root_source_entry: AtomicBool::new(false),
            root_source_entry: RwLock::new(None),
            has_covered_dir_entry: AtomicBool::new(false),
            covered_dir_entry: RwLock::new(None),
            state,
            detach_next: spin::Mutex::new(None),
            detach_mark: AtomicU8::new(0),
            detach_depth: AtomicU32::new(0),
            retire_inode_queued: AtomicBool::new(false),
            retire_inode_next: spin::Mutex::new(None),
            retire_inode: spin::Mutex::new([None, None, None]),
            _disk_mount_track: disk_mount_track,
            _charge: charge,
        })
        .map_err(|_| FsError::NoMem)
    }

    #[inline]
    pub(crate) fn set_covered_leaf_track(&self, track: crate::devpts::ExternalPtmxLeafTrack) {
        self.covered_leaf_track.call_once(|| track);
    }

    #[inline]
    pub(crate) fn covered_leaf_track(&self) -> Option<crate::devpts::ExternalPtmxLeafTrack> {
        self.covered_leaf_track.get().cloned()
    }

    #[inline]
    pub(crate) fn set_covered_parent(&self, parent: Arc<dyn Inode>) {
        self.covered_parent.call_once(|| parent);
    }

    #[inline]
    pub(crate) fn covered_parent(&self) -> Option<Arc<dyn Inode>> {
        if let Some(entry) = self.covered_entry() {
            return Some(entry.parent_inode);
        }
        self.covered_parent.get().cloned()
    }

    /// Copy placement coverage metadata (`covered_entry`, `covered_is_stacked`,
    /// `covered_dir_entry`) and leaf/parent tracking from `src` onto `self`.
    /// Shared by `move_mount` subtree rebuilds and `MNT_DETACH` overmount
    /// splicing so hardlink-exact coverage is never lost across mount rebuilds.
    pub(crate) fn copy_coverage_meta_from(&self, src: &Mount) {
        if let Some(track) = src.covered_leaf_track() {
            self.set_covered_leaf_track(track);
        }
        if let Some(pdir) = src.covered_parent() {
            self.set_covered_parent(pdir);
        }
        if let Some(entry) = src.covered_entry() {
            self.set_covered_entry(entry);
        }
        if src.is_covered_stacked() {
            self.mark_covered_stacked();
        }
        if let Some(dir_entry) = src.covered_dir_entry() {
            self.set_covered_dir_entry(dir_entry);
        }
    }

    #[inline]
    pub(crate) fn set_covered_entry(&self, entry: CoveredEntry) {
        *self.covered_entry.write() = Some(entry);
        self.has_covered_entry.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn mark_covered_stacked(&self) {
        self.covered_is_stacked.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn is_covered_stacked(&self) -> bool {
        self.covered_is_stacked.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn covered_entry(&self) -> Option<CoveredEntry> {
        if !self.has_covered_entry.load(Ordering::Acquire) {
            return None;
        }
        self.covered_entry.read().clone()
    }

    #[inline]
    pub(crate) fn set_root_source_entry(&self, entry: CoveredEntry) {
        *self.root_source_entry.write() = Some(entry);
        self.has_root_source_entry.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn root_source_entry(&self) -> Option<CoveredEntry> {
        if !self.has_root_source_entry.load(Ordering::Acquire) {
            return None;
        }
        self.root_source_entry.read().clone()
    }

    #[inline]
    pub(crate) fn set_covered_dir_entry(&self, entry: CoveredEntry) {
        *self.covered_dir_entry.write() = Some(entry);
        self.has_covered_dir_entry.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn covered_dir_entry(&self) -> Option<CoveredEntry> {
        if !self.has_covered_dir_entry.load(Ordering::Acquire) {
            return None;
        }
        self.covered_dir_entry.read().clone()
    }

    /// Check whether this mount covers `(fs_id, ino)` — and, when this mount
    /// records a specific non-directory [`CoveredEntry`], whether that entry
    /// matches `entry` (`Some((parent_ino, leaf_name))`).
    #[inline]
    pub(crate) fn matches_covered_entry(
        &self,
        fs_id: u64,
        ino: u64,
        entry: Option<(u64, &str)>,
    ) -> bool {
        if self.covered.is_none() || self.covered_fs_id != fs_id || self.covered_ino != ino {
            return false;
        }
        if self.covered_is_stacked.load(Ordering::Acquire) {
            if entry.is_none() {
                // Stacked traversal crossing (`cross_down` from parent root) or
                // stacked mountpoint duplicate detection.
                return true;
            }
            // Directories have no hardlinks: a mount stacked over a directory
            // bind mount covers that directory inode for all named mutations.
            if self.covered.as_ref().is_some_and(|c| c.is_dir()) {
                return true;
            }
            // Named mutation (`unlink`/`rename`) on a non-directory stacked
            // mount: match ONLY the underlying file bind root's actual source
            // dentry (never unrelated hardlinks of that inode).
            if !self.has_covered_entry.load(Ordering::Acquire) {
                return false;
            }
        } else if !self.has_covered_entry.load(Ordering::Acquire) {
            return true;
        }
        let Some((parent_ino, name)) = entry else {
            return false;
        };
        let guard = self.covered_entry.read();
        guard
            .as_ref()
            .is_some_and(|e| e.parent_ino == parent_ino && e.matches_name(name))
    }

    /// Infallibly update this mount's covered/source/dir entry tracking when an
    /// inode is renamed from `(old_parent_ino, old_name)` to `(new_parent, new_name)`.
    /// Returns any displaced `parent_inode` references whose `Arc` differs from
    /// `old_parent_inode` so callers drop them strictly outside `topology`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn update_covered_entry_on_rename(
        &self,
        fs_id: u64,
        ino: u64,
        old_parent_inode: &Arc<dyn Inode>,
        old_parent_ino: u64,
        old_name: &str,
        new_parent_inode: &Arc<dyn Inode>,
        new_parent_ino: u64,
        new_name: &ExecEntryName,
    ) -> [Option<Arc<dyn Inode>>; 3] {
        let mut displaced = [None, None, None];
        let update_slot = |slot: &RwLock<Option<CoveredEntry>>| -> Option<Arc<dyn Inode>> {
            let mut guard = slot.write();
            if let Some(e) = guard.as_mut() {
                if e.parent_ino == old_parent_ino && e.matches_name(old_name) {
                    e.name = new_name.clone();
                    if e.parent_ino == new_parent_ino {
                        return None;
                    }
                    e.parent_ino = new_parent_ino;
                    let prev =
                        core::mem::replace(&mut e.parent_inode, Arc::clone(new_parent_inode));
                    if !Arc::ptr_eq(&prev, old_parent_inode) {
                        return Some(prev);
                    }
                }
            }
            None
        };
        if self.covered.is_some() && self.covered_fs_id == fs_id && self.covered_ino == ino {
            if self.has_covered_entry.load(Ordering::Acquire) {
                displaced[0] = update_slot(&self.covered_entry);
            }
            if self.has_covered_dir_entry.load(Ordering::Acquire) {
                displaced[1] = update_slot(&self.covered_dir_entry);
            }
        }
        if self.has_root_source_entry.load(Ordering::Acquire)
            && self.root.fs_id() == fs_id
            && self.root.ino() == ino
        {
            displaced[2] = update_slot(&self.root_source_entry);
        }
        displaced
    }

    /// Infallibly update this mount's covered/source/dir entry tracking across a
    /// `RENAME_EXCHANGE`. Returns any displaced `parent_inode` references whose
    /// `Arc` differs from caller-pinned parent inodes so callers drop them
    /// strictly outside `topology`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn update_covered_entry_on_exchange(
        &self,
        fs_id: u64,
        ino_a: u64,
        parent_a_inode: &Arc<dyn Inode>,
        parent_a: u64,
        name_a: &str,
        exec_a: &ExecEntryName,
        ino_b: u64,
        parent_b_inode: &Arc<dyn Inode>,
        parent_b: u64,
        name_b: &str,
        exec_b: &ExecEntryName,
    ) -> [Option<Arc<dyn Inode>>; 3] {
        let mut displaced = [None, None, None];
        let exchange_slot = |slot: &RwLock<Option<CoveredEntry>>,
                             slot_ino: u64|
         -> Option<Arc<dyn Inode>> {
            let mut guard = slot.write();
            if let Some(e) = guard.as_mut() {
                if slot_ino == ino_a && e.parent_ino == parent_a && e.matches_name(name_a) {
                    e.name = exec_b.clone();
                    if e.parent_ino == parent_b {
                        return None;
                    }
                    e.parent_ino = parent_b;
                    let prev = core::mem::replace(&mut e.parent_inode, Arc::clone(parent_b_inode));
                    if !Arc::ptr_eq(&prev, parent_a_inode) {
                        return Some(prev);
                    }
                    return None;
                }
                if slot_ino == ino_b && e.parent_ino == parent_b && e.matches_name(name_b) {
                    e.name = exec_a.clone();
                    if e.parent_ino == parent_a {
                        return None;
                    }
                    e.parent_ino = parent_a;
                    let prev = core::mem::replace(&mut e.parent_inode, Arc::clone(parent_a_inode));
                    if !Arc::ptr_eq(&prev, parent_b_inode) {
                        return Some(prev);
                    }
                    return None;
                }
            }
            None
        };
        if self.covered.is_some()
            && self.covered_fs_id == fs_id
            && (self.covered_ino == ino_a || self.covered_ino == ino_b)
        {
            if self.has_covered_entry.load(Ordering::Acquire) {
                displaced[0] = exchange_slot(&self.covered_entry, self.covered_ino);
            }
            if self.has_covered_dir_entry.load(Ordering::Acquire) {
                displaced[1] = exchange_slot(&self.covered_dir_entry, self.covered_ino);
            }
        }
        if self.has_root_source_entry.load(Ordering::Acquire)
            && self.root.fs_id() == fs_id
            && (self.root.ino() == ino_a || self.root.ino() == ino_b)
        {
            displaced[2] = exchange_slot(&self.root_source_entry, self.root.ino());
        }
        displaced
    }

    #[inline]
    pub(crate) fn root_inode(&self) -> Arc<dyn Inode> {
        self.root.clone()
    }

    #[inline]
    pub(crate) fn is_idmapped(&self) -> bool {
        self.state.idmap.is_some()
    }

    #[inline]
    pub(crate) fn idmap(&self) -> Option<&Arc<kernel_core::user_namespace::MountIdmap>> {
        self.state.idmap.as_ref()
    }

    /// Translate an on-disk filesystem UID into this mount's host VFS UID (`vfsuid`).
    #[inline]
    pub(crate) fn map_uid_from_fs(&self, fs_uid: u32) -> Option<u32> {
        match &self.state.idmap {
            Some(idmap) => idmap.map_uid_from_fs(fs_uid),
            None => Some(fs_uid),
        }
    }

    /// Translate an on-disk filesystem GID into this mount's host VFS GID (`vfsgid`).
    #[inline]
    pub(crate) fn map_gid_from_fs(&self, fs_gid: u32) -> Option<u32> {
        match &self.state.idmap {
            Some(idmap) => idmap.map_gid_from_fs(fs_gid),
            None => Some(fs_gid),
        }
    }

    /// Translate a host VFS UID (`vfsuid`) into an on-disk filesystem UID.
    #[inline]
    pub(crate) fn map_uid_to_fs(&self, host_uid: u32) -> Option<u32> {
        match &self.state.idmap {
            Some(idmap) => idmap.map_uid_to_fs(host_uid),
            None => Some(host_uid),
        }
    }

    /// Translate a host VFS GID (`vfsgid`) into an on-disk filesystem GID.
    #[inline]
    pub(crate) fn map_gid_to_fs(&self, host_gid: u32) -> Option<u32> {
        match &self.state.idmap {
            Some(idmap) => idmap.map_gid_to_fs(host_gid),
            None => Some(host_gid),
        }
    }

    /// Translate `Stat.{uid, gid}` from filesystem IDs into mount-view host VFS IDs,
    /// using `u32::MAX` (`INVALID_UID`/`INVALID_GID`) as the sentinel for unmapped IDs
    /// (translated to `65534` at the syscall ABI boundary).
    #[inline]
    pub(crate) fn map_stat_from_fs(&self, mut stat: crate::types::Stat) -> crate::types::Stat {
        if let Some(idmap) = &self.state.idmap {
            stat.uid = idmap.map_uid_from_fs(stat.uid).unwrap_or(u32::MAX);
            stat.gid = idmap.map_gid_from_fs(stat.gid).unwrap_or(u32::MAX);
        }
        stat
    }

    #[inline]
    pub(crate) fn flags(&self) -> u64 {
        self.state.flags.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn try_set_flags(&self, flags: u64, is_bind_remount: bool) -> Result<(), FsError> {
        let want_ro = (flags & MOUNT_FLAG_RDONLY) != 0;
        if is_bind_remount {
            // Linux `MS_REMOUNT | MS_BIND`: update ONLY this individual mount's
            // flags and read-only gate without changing superblock-wide state.
            if want_ro {
                self.state
                    .writer_gate
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                        if (cur & !WRITER_GATE_RDONLY) != 0 {
                            None
                        } else {
                            Some(WRITER_GATE_RDONLY)
                        }
                    })
                    .map_err(|_| FsError::Busy)?;
                self.state.flags.store(flags, Ordering::Release);
            } else {
                self.state.flags.store(flags, Ordering::Release);
                self.state
                    .writer_gate
                    .fetch_and(!WRITER_GATE_RDONLY, Ordering::Release);
            }
            return Ok(());
        }

        // Ordinary `MS_REMOUNT`: enforce read-only state and active-writer
        // exclusion across the entire filesystem instance (all bind aliases).
        if want_ro {
            let was_fs_readonly = self.state.fs_state.try_set_readonly(true)?;
            if self
                .state
                .writer_gate
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    if (cur & !WRITER_GATE_RDONLY) != 0 {
                        None
                    } else {
                        Some(WRITER_GATE_RDONLY)
                    }
                })
                .is_err()
            {
                if !was_fs_readonly {
                    let _ = self.state.fs_state.try_set_readonly(false);
                }
                return Err(FsError::Busy);
            }
            self.state.flags.store(flags, Ordering::Release);
            Ok(())
        } else {
            self.state.flags.store(flags, Ordering::Release);
            self.state
                .writer_gate
                .fetch_and(!WRITER_GATE_RDONLY, Ordering::Release);
            let _ = self.state.fs_state.try_set_readonly(false);
            Ok(())
        }
    }

    #[inline]
    pub(crate) fn is_readonly(&self) -> bool {
        (self.state.flags.load(Ordering::Acquire) & MOUNT_FLAG_RDONLY) != 0
            || self.state.fs_state.is_readonly()
    }

    #[inline]
    pub(crate) fn is_nosuid(&self) -> bool {
        (self.state.flags.load(Ordering::Acquire) & MOUNT_FLAG_NOSUID) != 0
    }

    #[inline]
    pub(crate) fn is_nodev(&self) -> bool {
        (self.state.flags.load(Ordering::Acquire) & MOUNT_FLAG_NODEV) != 0
    }

    #[inline]
    pub(crate) fn is_noexec(&self) -> bool {
        (self.state.flags.load(Ordering::Acquire) & MOUNT_FLAG_NOEXEC) != 0
    }

    #[inline]
    pub(crate) fn is_nosymfollow(&self) -> bool {
        (self.state.flags.load(Ordering::Acquire) & MOUNT_FLAG_NOSYMFOLLOW) != 0
    }

    #[inline]
    pub(crate) fn mark_detached(&self) {
        self.state.mark_retired();
        self.state.detached.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn is_detached(&self) -> bool {
        self.state.detached.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn mark_retired(&self) {
        self.state.mark_retired();
    }

    #[inline]
    pub(crate) fn is_retired(&self) -> bool {
        self.state.is_retired()
    }

    #[inline]
    pub(crate) fn mark_foreign_detached_while_unmounting(&self) {
        self.state
            .foreign_detached_while_unmounting
            .store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn is_foreign_detached_while_unmounting(&self) -> bool {
        self.state
            .foreign_detached_while_unmounting
            .load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn has_owner(&self) -> bool {
        self.state.has_owner()
    }

    #[inline]
    pub(crate) fn set_unmounting(&self, unmounting: bool) {
        self.state.unmounting.store(unmounting, Ordering::Release);
    }

    #[inline]
    pub(crate) fn is_unmounting(&self) -> bool {
        self.state.unmounting.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn lifecycle(&self) -> &Arc<FsLifecycle> {
        self.state.owner.lifecycle()
    }

    #[inline]
    pub(crate) fn bind_owner_table(&self, ns_id: u64, table: &Arc<NamespaceMountTable>) {
        self.state.bind_owner_table(ns_id, table);
    }

    #[inline]
    pub(crate) fn owner_ns_id(&self) -> u64 {
        self.state.owner_ns_id.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn owner_table(&self) -> Option<Arc<NamespaceMountTable>> {
        self.state.owner_table()
    }

    /// Translate live mount flags (including effective superblock-wide read-only
    /// state shared across bind aliases) into Linux `statfs.f_flags` (`ST_*`).
    #[inline]
    pub(crate) fn statfs_flags(&self) -> i64 {
        const ST_RDONLY: i64 = 0x0001;
        const ST_NOSUID: i64 = 0x0002;
        const ST_NODEV: i64 = 0x0004;
        const ST_NOEXEC: i64 = 0x0008;
        const ST_VALID: i64 = 0x0020;
        const ST_NOATIME: i64 = 0x0400;
        const ST_NODIRATIME: i64 = 0x0800;
        const ST_NOSYMFOLLOW: i64 = 0x2000;

        let flags = self.state.flags.load(Ordering::Acquire);
        let mut out = ST_VALID;
        if (flags & MOUNT_FLAG_RDONLY) != 0 || self.state.fs_state.is_readonly() {
            out |= ST_RDONLY;
        }
        if (flags & MOUNT_FLAG_NOSUID) != 0 {
            out |= ST_NOSUID;
        }
        if (flags & MOUNT_FLAG_NODEV) != 0 {
            out |= ST_NODEV;
        }
        if (flags & MOUNT_FLAG_NOEXEC) != 0 {
            out |= ST_NOEXEC;
        }
        if (flags & MOUNT_FLAG_NOATIME) != 0 {
            out |= ST_NOATIME;
        }
        if (flags & MOUNT_FLAG_NODIRATIME) != 0 {
            out |= ST_NODIRATIME;
        }
        if (flags & MOUNT_FLAG_NOSYMFOLLOW) != 0 {
            out |= ST_NOSYMFOLLOW;
        }
        out
    }

    #[inline]
    pub(crate) fn propagation(&self) -> u32 {
        self.state.propagation.load(Ordering::Acquire)
    }

    /// Promote this mount to `MOUNT_PROP_SHARED`, allocating a fresh peer group
    /// if it does not already belong to one while preserving any existing
    /// upstream `master_group` (for Linux shared+slave mounts). Fails closed
    /// without publishing `MOUNT_PROP_SHARED` if peer-group ID allocation fails.
    /// Demotion and privatization (`MS_SLAVE`, `MS_PRIVATE`, `MS_UNBINDABLE`)
    /// are handled centrally in `Vfs::apply_propagation_change_under_write`.
    #[inline]
    pub(crate) fn promote_shared(&self) -> Result<(), FsError> {
        if self.state.peer_group.load(Ordering::Acquire) == 0 {
            let pg = allocate_peer_group_id()?;
            let _ =
                self.state
                    .peer_group
                    .compare_exchange(0, pg, Ordering::AcqRel, Ordering::Acquire);
        }
        self.state
            .propagation
            .store(MOUNT_PROP_SHARED, Ordering::Release);
        Ok(())
    }

    /// Promote this mount to `MOUNT_PROP_SHARED` using a caller-preallocated
    /// peer-group ID when `peer_group == 0` (infallible once preallocated).
    #[inline]
    pub(crate) fn promote_shared_with_pg(&self, preallocated_pg: u64) {
        if self.state.peer_group.load(Ordering::Acquire) == 0 {
            let _ = self.state.peer_group.compare_exchange(
                0,
                preallocated_pg,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
        self.state
            .propagation
            .store(MOUNT_PROP_SHARED, Ordering::Release);
    }

    #[inline]
    pub(crate) fn restore_propagation_state(&self, prop: u32, peer_group: u64, master_group: u64) {
        self.state.peer_group.store(peer_group, Ordering::Release);
        self.state
            .master_group
            .store(master_group, Ordering::Release);
        self.state.propagation.store(prop, Ordering::Release);
    }

    #[inline]
    pub(crate) fn peer_group(&self) -> u64 {
        self.state.peer_group.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn master_group(&self) -> u64 {
        self.state.master_group.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn is_unbindable(&self) -> bool {
        self.state.propagation.load(Ordering::Acquire) == MOUNT_PROP_UNBINDABLE
    }

    #[inline]
    pub(crate) fn clear_expire_mark(&self) {
        if self.state.expire_marked.load(Ordering::Relaxed) {
            self.state.expire_marked.store(false, Ordering::Release);
        }
    }

    #[inline]
    pub(crate) fn is_locked(&self) -> bool {
        self.state.locked.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn mark_locked(&self) {
        self.state.locked.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn try_mark_or_consume_expire(&self) -> bool {
        self.state.expire_marked.swap(true, Ordering::AcqRel)
    }

    #[inline]
    pub(crate) fn try_inc_active_writers(&self) -> Result<(), FsError> {
        self.state
            .writer_gate
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                if (cur & WRITER_GATE_RDONLY) != 0 {
                    return None;
                }
                let count = cur & !WRITER_GATE_RDONLY;
                let next = count.checked_add(1)?;
                if (next & WRITER_GATE_RDONLY) != 0 {
                    return None;
                }
                Some(next)
            })
            .map_err(|_| FsError::ReadOnly)?;
        if let Err(err) = self.state.fs_state.try_inc_writers() {
            let _ =
                self.state
                    .writer_gate
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                        let rdonly = cur & WRITER_GATE_RDONLY;
                        let count = cur & !WRITER_GATE_RDONLY;
                        Some(rdonly | count.saturating_sub(1))
                    });
            return Err(err);
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn dec_active_writers(&self) {
        self.state.fs_state.dec_writers();
        let _ = self
            .state
            .writer_gate
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let rdonly = cur & WRITER_GATE_RDONLY;
                let count = cur & !WRITER_GATE_RDONLY;
                Some(rdonly | count.saturating_sub(1))
            });
    }

    #[inline]
    pub(crate) fn active_writers(&self) -> usize {
        (self.state.writer_gate.load(Ordering::Acquire) & !WRITER_GATE_RDONLY) as usize
    }

    pub fn root(self: &Arc<Self>, epoch: u64) -> ResolvedPath {
        ResolvedPath {
            mount: self.clone(),
            inode: self.root.clone(),
            epoch,
        }
    }
}

/// RAII reservation of one active writer on a `Mount`'s live `MountState`.
///
/// Atomically serialized against `MS_REMOUNT | MS_RDONLY` via `MountState::writer_gate`
/// without taking any topology lock, eliminating ABBA lock inversions when called
/// under PCB/mm locks (`sys_mprotect`) as well as closing open-vs-remount races.
pub(crate) struct MountWriterGuard {
    mount: Option<Arc<Mount>>,
}

impl MountWriterGuard {
    #[inline]
    pub(crate) fn try_acquire(mount: &Arc<Mount>) -> Result<Self, FsError> {
        mount.try_inc_active_writers()?;
        Ok(Self {
            mount: Some(Arc::clone(mount)),
        })
    }

    /// Transfer ownership of the active-writer count into a finalized
    /// `SharedFileOffset` without decrementing on drop.
    #[inline]
    pub(crate) fn consume(mut self) {
        let _ = self.mount.take();
    }
}

impl Drop for MountWriterGuard {
    fn drop(&mut self) {
        if let Some(mount) = self.mount.take() {
            mount.dec_active_writers();
        }
    }
}

#[cfg(test)]
pub(crate) static TEST_MOUNT_CROSS_ITER_STEPS: AtomicUsize = AtomicUsize::new(0);

pub(crate) struct MountView {
    pub ns_id: u64,
    pub mounts: AdmittedMap<u64, Arc<Mount>>,
    /// Secondary index `(parent_id, mount_id) -> ()` for O(deg + log N) child
    /// enumeration (used by `rbind`, `umount`, locked-child checks, etc.).
    pub children_by_parent: AdmittedMap<(u64, u64), ()>,
    /// Secondary index `(parent_id, covered_fs_id, covered_ino, mount_id) -> ()`
    /// for O(log N) mount crossing and duplicate-mountpoint detection.
    pub children_by_covered: AdmittedMap<(u64, u64, u64, u64), ()>,
    /// Secondary index `(covered_fs_id, covered_ino, mount_id) -> ()` for
    /// O(log N) `covers_inode` / `covers_entry` queries.
    pub by_covered_inode: AdmittedMap<(u64, u64, u64), ()>,
    pub root: Option<u64>,
    pub epoch: u64,
    pub transitions: AdmittedVec<RootTransition>,
    /// 64-bit bloom filter over `mount.covered_ino & 63` for all non-root
    /// mounts in `self.mounts`. Only trusted when `covered_bloom_count ==
    /// self.mounts.len()` (fail-closed against direct map mutation in tests).
    pub covered_ino_bloom: u64,
    /// Per-bit reference counts backing incremental O(1) bloom maintenance.
    pub covered_bloom_counts: [u32; 64],
    pub covered_bloom_count: usize,
    /// True iff secondary indices are synchronized with `self.mounts`.
    pub indices_synced: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct PathIdentity {
    mount: u64,
    filesystem: u64,
    inode: u64,
}

impl PathIdentity {
    fn of(path: &ResolvedPath) -> Self {
        Self {
            mount: path.mount.id,
            filesystem: path.inode.fs_id(),
            inode: path.inode.ino(),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RootTransition {
    pub epoch: u64,
    old: PathIdentity,
    new: PathIdentity,
}

impl RootTransition {
    pub(crate) fn new(epoch: u64, old: &ResolvedPath, new: &ResolvedPath) -> Self {
        Self {
            epoch,
            old: PathIdentity::of(old),
            new: PathIdentity::of(new),
        }
    }
}

impl MountView {
    pub(crate) fn empty(ns_id: u64) -> Self {
        Self {
            ns_id,
            mounts: AdmittedMap::new(HeapClass::Vfs),
            children_by_parent: AdmittedMap::new(HeapClass::Vfs),
            children_by_covered: AdmittedMap::new(HeapClass::Vfs),
            by_covered_inode: AdmittedMap::new(HeapClass::Vfs),
            root: None,
            epoch: 0,
            transitions: AdmittedVec::new(HeapClass::Vfs),
            covered_ino_bloom: 0,
            covered_bloom_counts: [0; 64],
            covered_bloom_count: 0,
            indices_synced: true,
        }
    }

    #[inline]
    pub(crate) fn indices_valid(&self) -> bool {
        self.indices_synced && self.covered_bloom_count == self.mounts.len()
    }

    #[inline]
    fn bloom_add_bits(
        &mut self,
        has_covered: bool,
        covered_ino: u64,
        has_root_source_entry: bool,
        root_ino: u64,
    ) {
        if has_covered {
            let bit = (covered_ino & 63) as usize;
            self.covered_bloom_counts[bit] = self.covered_bloom_counts[bit].saturating_add(1);
            self.covered_ino_bloom |= 1u64 << bit;
        }
        if has_root_source_entry {
            let bit = (root_ino & 63) as usize;
            self.covered_bloom_counts[bit] = self.covered_bloom_counts[bit].saturating_add(1);
            self.covered_ino_bloom |= 1u64 << bit;
        }
    }

    #[inline]
    fn bloom_remove_bits(
        &mut self,
        has_covered: bool,
        covered_ino: u64,
        has_root_source_entry: bool,
        root_ino: u64,
    ) {
        if has_covered {
            let bit = (covered_ino & 63) as usize;
            let next = self.covered_bloom_counts[bit].saturating_sub(1);
            self.covered_bloom_counts[bit] = next;
            if next == 0 {
                self.covered_ino_bloom &= !(1u64 << bit);
            }
        }
        if has_root_source_entry {
            let bit = (root_ino & 63) as usize;
            let next = self.covered_bloom_counts[bit].saturating_sub(1);
            self.covered_bloom_counts[bit] = next;
            if next == 0 {
                self.covered_ino_bloom &= !(1u64 << bit);
            }
        }
    }

    /// Pre-reserve capacity across `mounts` and all secondary indices so
    /// subsequent `insert_mount_reserved` / `replace_mount_reserved` calls
    /// cannot fail with OOM under topology write locks.
    pub(crate) fn try_reserve_mount_insert(&mut self, additional: usize) -> Result<(), FsError> {
        self.mounts
            .try_reserve(additional)
            .map_err(|_| FsError::NoMem)?;
        self.children_by_parent
            .try_reserve(additional)
            .map_err(|_| FsError::NoMem)?;
        self.children_by_covered
            .try_reserve(additional)
            .map_err(|_| FsError::NoMem)?;
        self.by_covered_inode
            .try_reserve(additional)
            .map_err(|_| FsError::NoMem)?;
        Ok(())
    }

    /// Insert `mount` into `self.mounts` and incrementally update secondary
    /// indices + bloom summary in O(log N) without rescanning the full table.
    pub(crate) fn insert_mount_reserved(
        &mut self,
        id: u64,
        mount: Arc<Mount>,
    ) -> Result<(), (u64, Arc<Mount>)> {
        let parent_id = mount.parent_id;
        let has_covered = mount.covered.is_some();
        let covered_fs_id = mount.covered_fs_id;
        let covered_ino = mount.covered_ino;
        let has_root_src = mount.has_root_source_entry.load(Ordering::Acquire);
        let root_ino = mount.root.ino();
        let was_synced = self.indices_synced && self.covered_bloom_count == self.mounts.len();

        self.mounts.insert_unique_reserved(id, mount)?;

        if was_synced {
            let mut ok = true;
            if parent_id != 0 {
                ok &= self
                    .children_by_parent
                    .insert_unique_reserved((parent_id, id), ())
                    .is_ok();
            }
            if has_covered {
                ok &= self
                    .children_by_covered
                    .insert_unique_reserved((parent_id, covered_fs_id, covered_ino, id), ())
                    .is_ok();
                ok &= self
                    .by_covered_inode
                    .insert_unique_reserved((covered_fs_id, covered_ino, id), ())
                    .is_ok();
            }
            if ok {
                self.bloom_add_bits(has_covered, covered_ino, has_root_src, root_ino);
                self.covered_bloom_count = self.mounts.len();
                return Ok(());
            }
        }
        self.recompute_covered_bloom();
        Ok(())
    }

    /// Remove `id` from `self.mounts` and incrementally update secondary
    /// indices + bloom summary without rescanning the full table.
    pub(crate) fn remove_mount(&mut self, id: u64) -> Option<Arc<Mount>> {
        let was_synced = self.indices_synced && self.covered_bloom_count == self.mounts.len();
        let removed = self.mounts.remove(&id)?;
        if was_synced {
            if removed.parent_id != 0 {
                let _ = self.children_by_parent.remove(&(removed.parent_id, id));
            }
            if removed.covered.is_some() {
                let _ = self.children_by_covered.remove(&(
                    removed.parent_id,
                    removed.covered_fs_id,
                    removed.covered_ino,
                    id,
                ));
                let _ =
                    self.by_covered_inode
                        .remove(&(removed.covered_fs_id, removed.covered_ino, id));
            }
            self.bloom_remove_bits(
                removed.covered.is_some(),
                removed.covered_ino,
                removed.has_root_source_entry.load(Ordering::Acquire),
                removed.root.ino(),
            );
            self.covered_bloom_count = self.mounts.len();
        } else {
            self.recompute_covered_bloom();
        }
        Some(removed)
    }

    /// Replace an existing mount entry in place (e.g. `MS_MOVE`) while
    /// maintaining secondary indices and bloom counts incrementally.
    pub(crate) fn replace_mount_reserved(
        &mut self,
        id: u64,
        replacement: Arc<Mount>,
    ) -> Option<Arc<Mount>> {
        let was_synced = self.indices_synced && self.covered_bloom_count == self.mounts.len();
        let new_parent_id = replacement.parent_id;
        let new_has_covered = replacement.covered.is_some();
        let new_covered_fs_id = replacement.covered_fs_id;
        let new_covered_ino = replacement.covered_ino;
        let new_has_root_src = replacement.has_root_source_entry.load(Ordering::Acquire);
        let new_root_ino = replacement.root.ino();

        let slot = self.mounts.get_mut(&id)?;
        let prev = core::mem::replace(slot, replacement);

        if was_synced {
            if prev.parent_id != 0 {
                let _ = self.children_by_parent.remove(&(prev.parent_id, id));
            }
            if prev.covered.is_some() {
                let _ = self.children_by_covered.remove(&(
                    prev.parent_id,
                    prev.covered_fs_id,
                    prev.covered_ino,
                    id,
                ));
                let _ = self
                    .by_covered_inode
                    .remove(&(prev.covered_fs_id, prev.covered_ino, id));
            }
            self.bloom_remove_bits(
                prev.covered.is_some(),
                prev.covered_ino,
                prev.has_root_source_entry.load(Ordering::Acquire),
                prev.root.ino(),
            );
            let mut ok = true;
            if new_parent_id != 0 {
                ok &= self
                    .children_by_parent
                    .insert_unique_reserved((new_parent_id, id), ())
                    .is_ok();
            }
            if new_has_covered {
                ok &= self
                    .children_by_covered
                    .insert_unique_reserved(
                        (new_parent_id, new_covered_fs_id, new_covered_ino, id),
                        (),
                    )
                    .is_ok();
                ok &= self
                    .by_covered_inode
                    .insert_unique_reserved((new_covered_fs_id, new_covered_ino, id), ())
                    .is_ok();
            }
            if ok {
                self.bloom_add_bits(
                    new_has_covered,
                    new_covered_ino,
                    new_has_root_src,
                    new_root_ino,
                );
                self.covered_bloom_count = self.mounts.len();
            } else {
                self.recompute_covered_bloom();
            }
        } else {
            self.recompute_covered_bloom();
        }
        Some(prev)
    }

    /// Rebuild secondary indices and the covered-inode bloom summary from
    /// `self.mounts`. Uses retained capacity where available and fails closed
    /// (`indices_synced = false`) on OOM so lookups fall back cleanly to scans.
    pub(crate) fn recompute_covered_bloom(&mut self) {
        self.children_by_parent.clear_retaining_capacity();
        self.children_by_covered.clear_retaining_capacity();
        self.by_covered_inode.clear_retaining_capacity();
        self.covered_bloom_counts = [0; 64];
        let mut bloom = 0u64;
        let len = self.mounts.len();
        let mut can_index = self.children_by_parent.try_reserve(len).is_ok()
            && self.children_by_covered.try_reserve(len).is_ok()
            && self.by_covered_inode.try_reserve(len).is_ok();
        for (&id, mount) in self.mounts.iter() {
            let has_covered = mount.covered.is_some();
            if has_covered {
                let bit = (mount.covered_ino & 63) as usize;
                self.covered_bloom_counts[bit] = self.covered_bloom_counts[bit].saturating_add(1);
                bloom |= 1u64 << bit;
            }
            if mount.has_root_source_entry.load(Ordering::Acquire) {
                let bit = (mount.root.ino() & 63) as usize;
                self.covered_bloom_counts[bit] = self.covered_bloom_counts[bit].saturating_add(1);
                bloom |= 1u64 << bit;
            }
            if can_index {
                if mount.parent_id != 0 {
                    can_index &= self
                        .children_by_parent
                        .insert_unique_reserved((mount.parent_id, id), ())
                        .is_ok();
                }
                if has_covered {
                    can_index &= self
                        .children_by_covered
                        .insert_unique_reserved(
                            (mount.parent_id, mount.covered_fs_id, mount.covered_ino, id),
                            (),
                        )
                        .is_ok();
                    can_index &= self
                        .by_covered_inode
                        .insert_unique_reserved((mount.covered_fs_id, mount.covered_ino, id), ())
                        .is_ok();
                }
            }
        }
        if !can_index {
            self.children_by_parent.clear_retaining_capacity();
            self.children_by_covered.clear_retaining_capacity();
            self.by_covered_inode.clear_retaining_capacity();
        }
        self.indices_synced = can_index;
        self.covered_ino_bloom = bloom;
        self.covered_bloom_count = len;
    }

    /// O(log N) lookup for a child mount attached on `parent_id` covering
    /// `(fs_id, ino)` (and matching `entry` when non-directory).
    #[inline]
    pub(crate) fn find_crossing_mount(
        &self,
        parent_id: u64,
        fs_id: u64,
        ino: u64,
        entry: Option<(u64, &str)>,
    ) -> Option<&Arc<Mount>> {
        if self.indices_valid() {
            for (&(_, _, _, mount_id), _) in self
                .children_by_covered
                .range((parent_id, fs_id, ino, 0)..=(parent_id, fs_id, ino, u64::MAX))
            {
                #[cfg(test)]
                {
                    // Test-only lookup-step counter. lint-fetch-add: allow
                    TEST_MOUNT_CROSS_ITER_STEPS.fetch_add(1, Ordering::Relaxed);
                }
                if let Some(mount) = self.mounts.get(&mount_id) {
                    if mount.matches_covered_entry(fs_id, ino, entry) {
                        return Some(mount);
                    }
                }
            }
            return None;
        }
        for mount in self.mounts.values() {
            #[cfg(test)]
            {
                // Test-only lookup-step counter. lint-fetch-add: allow
                TEST_MOUNT_CROSS_ITER_STEPS.fetch_add(1, Ordering::Relaxed);
            }
            if mount.parent_id == parent_id && mount.matches_covered_entry(fs_id, ino, entry) {
                return Some(mount);
            }
        }
        None
    }

    /// O(log N) check whether `parent_id` has any attached child mounts.
    #[inline]
    pub(crate) fn has_children(&self, parent_id: u64) -> bool {
        if self.indices_valid() {
            return self
                .children_by_parent
                .range((parent_id, 0)..=(parent_id, u64::MAX))
                .any(|(&(_, cid), _)| cid != parent_id);
        }
        self.mounts
            .values()
            .any(|m| m.parent_id == parent_id && m.id != parent_id)
    }

    /// O(deg + log N) iteration over all direct child mounts of `parent_id`.
    #[inline]
    pub(crate) fn for_each_child_of<E>(
        &self,
        parent_id: u64,
        mut f: impl FnMut(&Arc<Mount>) -> Result<(), E>,
    ) -> Result<(), E> {
        if self.indices_valid() {
            for (&(_, cid), _) in self
                .children_by_parent
                .range((parent_id, 0)..=(parent_id, u64::MAX))
            {
                if cid == parent_id {
                    continue;
                }
                if let Some(m) = self.mounts.get(&cid) {
                    f(m)?;
                }
            }
            return Ok(());
        }
        for m in self.mounts.values() {
            if m.parent_id == parent_id && m.id != parent_id {
                f(m)?;
            }
        }
        Ok(())
    }

    /// O(1)-fast-path + O(log N) check whether any mount in this namespace
    /// covers `(fs_id, ino)`.
    #[inline]
    pub(crate) fn covers_inode(&self, fs_id: u64, ino: u64) -> bool {
        if self.covered_bloom_count == self.mounts.len()
            && (self.covered_ino_bloom & (1u64 << (ino & 63))) == 0
        {
            return false;
        }
        if self.indices_valid() {
            return self
                .by_covered_inode
                .range((fs_id, ino, 0)..=(fs_id, ino, u64::MAX))
                .next()
                .is_some();
        }
        self.mounts
            .values()
            .any(|m| m.covered.is_some() && m.covered_fs_id == fs_id && m.covered_ino == ino)
    }

    /// O(1)-fast-path + O(log N) check whether any mount in this namespace
    /// covers the directory entry `(parent_ino, name)` resolving to `(fs_id, ino)`.
    #[inline]
    pub(crate) fn covers_entry(&self, fs_id: u64, ino: u64, parent_ino: u64, name: &str) -> bool {
        if self.covered_bloom_count == self.mounts.len()
            && (self.covered_ino_bloom & (1u64 << (ino & 63))) == 0
        {
            return false;
        }
        if self.indices_valid() {
            for (&(_, _, mount_id), _) in self
                .by_covered_inode
                .range((fs_id, ino, 0)..=(fs_id, ino, u64::MAX))
            {
                if let Some(m) = self.mounts.get(&mount_id) {
                    if m.matches_covered_entry(fs_id, ino, Some((parent_ino, name))) {
                        return true;
                    }
                }
            }
            return false;
        }
        self.mounts
            .values()
            .any(|m| m.matches_covered_entry(fs_id, ino, Some((parent_ino, name))))
    }

    pub(crate) fn root_path(&self) -> Result<ResolvedPath, FsError> {
        Ok(self
            .mounts
            .get(&self.root.ok_or(FsError::NotFound)?)
            .ok_or(FsError::NotFound)?
            .root(self.epoch))
    }

    #[inline]
    pub(crate) fn root_mount_id_and_ino(&self) -> Option<(u64, u64)> {
        let mount = self.mounts.get(&self.root?)?;
        Some((mount.id, mount.root.ino()))
    }

    /// A removed mount still belongs to its saved handle. Only active IDs are
    /// canonicalized; used when transferring root/cwd bindings across a mount
    /// namespace clone.
    pub(crate) fn canonical(&self, path: &ResolvedPath) -> Result<ResolvedPath, FsError> {
        let mount = self.mounts.get(&path.mount.id).unwrap_or(&path.mount);
        if mount.is_unmounting() {
            return Err(FsError::Busy);
        }
        if !Arc::ptr_eq(&mount.fs, &path.mount.fs) || path.inode.fs_id() != mount.fs.fs_id() {
            return Err(FsError::CrossDev);
        }
        Ok(ResolvedPath {
            mount: mount.clone(),
            inode: path.inode.clone(),
            epoch: self.epoch,
        })
    }

    /// Canonicalize `path` ONLY when this view holds the exact same mount
    /// instance (`Arc::ptr_eq(&active.state, &path.mount.state)`, e.g. after
    /// `MS_MOVE` or `pivot_root` in the same namespace). Descriptors retained
    /// from another mount namespace (e.g. before `unshare(CLONE_NEWNS)`) keep
    /// their original `Mount` and read-only/noexec policy verbatim.
    pub(crate) fn canonical_same_mount(
        &self,
        path: &ResolvedPath,
    ) -> Result<ResolvedPath, FsError> {
        if let Some(active) = self.mounts.get(&path.mount.id) {
            if Arc::ptr_eq(&active.state, &path.mount.state) {
                if active.is_unmounting() {
                    return Err(FsError::Busy);
                }
                if !Arc::ptr_eq(&active.fs, &path.mount.fs)
                    || path.inode.fs_id() != active.fs.fs_id()
                {
                    return Err(FsError::CrossDev);
                }
                return Ok(ResolvedPath {
                    mount: active.clone(),
                    inode: path.inode.clone(),
                    epoch: self.epoch,
                });
            }
        }
        // Retained descriptor from another live mount namespace: canonicalize
        // against its own owning namespace table (different table => deadlock-free
        // under both `topology::read()` and `topology::write()`).
        let owner_ns = path.mount.owner_ns_id();
        if path.mount.owner_table().is_some() && owner_ns != self.ns_id && !path.mount.is_detached()
        {
            if let Some(owner_table) = path.mount.owner_table() {
                let owner_view = owner_table.view.read();
                if let Some(active) = owner_view.mounts.get(&path.mount.id) {
                    if Arc::ptr_eq(&active.state, &path.mount.state) {
                        if active.is_unmounting() {
                            return Err(FsError::Busy);
                        }
                        if !Arc::ptr_eq(&active.fs, &path.mount.fs)
                            || path.inode.fs_id() != active.fs.fs_id()
                        {
                            return Err(FsError::CrossDev);
                        }
                        return Ok(ResolvedPath {
                            mount: active.clone(),
                            inode: path.inode.clone(),
                            epoch: owner_view.epoch,
                        });
                    }
                }
            }
        }
        if path.mount.is_unmounting() {
            return Err(FsError::Busy);
        }
        if path.inode.fs_id() != path.mount.fs.fs_id() {
            return Err(FsError::CrossDev);
        }
        Ok(ResolvedPath {
            mount: path.mount.clone(),
            inode: path.inode.clone(),
            epoch: self.epoch,
        })
    }

    pub(crate) fn prepare_pivot(
        &self,
        new_root: &ResolvedPath,
        put_old: &ResolvedPath,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<Self, FsError> {
        if self.mounts.values().any(|mount| mount.is_unmounting()) {
            return Err(FsError::Busy);
        }
        if self.transitions.len() >= MAX_ROOT_TRANSITIONS {
            return Err(FsError::NoMem);
        }
        let old_root = self.root_path()?;
        let epoch = next_root_epoch()?;
        let mut next = Self::empty(self.ns_id);
        next.try_reserve_mount_insert(self.mounts.len())?;
        next.transitions
            .try_reserve_exact(self.transitions.len() + 1)
            .map_err(|_| FsError::NoMem)?;
        for transition in &self.transitions {
            next.transitions
                .push_reserved(*transition)
                .map_err(|_| FsError::NoMem)?;
        }
        next.transitions
            .push_reserved(RootTransition::new(epoch, &old_root, new_root))
            .map_err(|_| FsError::NoMem)?;
        next.epoch = epoch;
        next.root = Some(new_root.mount.id);
        let root = Mount::try_represent_with_root_and_state(
            new_root.mount.id,
            new_root.mount.fs.clone(),
            new_root.mount.root.clone(),
            None,
            Arc::clone(&new_root.mount.state),
            retirement,
        )?;
        next.mounts
            .try_insert(root.id, root)
            .map_err(|_| FsError::NoMem)?;
        let mut edges: AdmittedVec<(u64, u64)> = AdmittedVec::new(HeapClass::Vfs);
        edges
            .try_reserve(self.mounts.len())
            .map_err(|_| FsError::NoMem)?;
        for (id, source) in self.mounts.iter() {
            if *id == new_root.mount.id {
                continue;
            }
            let parent_id = if *id == old_root.mount.id {
                new_root.mount.id
            } else {
                let parent = source.parent.as_ref().ok_or(FsError::Invalid)?;
                if source.covered.is_none() || parent.id == *id {
                    return Err(FsError::Invalid);
                }
                parent.id
            };
            edges
                .try_push((parent_id, *id))
                .map_err(|_| FsError::NoMem)?;
        }
        edges.as_mut_slice().sort_unstable();
        let mut order: AdmittedVec<u64> = AdmittedVec::new(HeapClass::Vfs);
        order
            .try_reserve(self.mounts.len())
            .map_err(|_| FsError::NoMem)?;
        order
            .try_push(new_root.mount.id)
            .map_err(|_| FsError::NoMem)?;
        let mut idx = 0usize;
        while idx < order.len() {
            let cur_parent_id = order[idx];
            idx += 1;
            let slice = edges.as_slice();
            let start = slice.partition_point(|&(p, _)| p < cur_parent_id);
            for &(p, child_id) in &slice[start..] {
                if p != cur_parent_id {
                    break;
                }
                let source = self.mounts.get(&child_id).ok_or(FsError::Invalid)?;
                let parent = next.mounts.get(&cur_parent_id).ok_or(FsError::Invalid)?;
                let covered = if child_id == old_root.mount.id {
                    put_old.inode.clone()
                } else {
                    source.covered.as_ref().ok_or(FsError::Invalid)?.clone()
                };
                if covered.fs_id() != parent.fs.fs_id() {
                    return Err(FsError::CrossDev);
                }
                let attachment = ResolvedPath {
                    mount: parent.clone(),
                    inode: covered,
                    epoch,
                };
                let replacement = Mount::try_represent_with_root_and_state(
                    child_id,
                    source.fs.clone(),
                    source.root.clone(),
                    Some(&attachment),
                    Arc::clone(&source.state),
                    retirement,
                )?;
                if child_id != old_root.mount.id {
                    if let Some(track) = source.covered_leaf_track() {
                        replacement.set_covered_leaf_track(track);
                    }
                    if let Some(pdir) = source.covered_parent() {
                        replacement.set_covered_parent(pdir);
                    }
                    if let Some(entry) = source.covered_entry() {
                        replacement.set_covered_entry(entry);
                    }
                    if source.is_covered_stacked() {
                        replacement.mark_covered_stacked();
                    }
                    if let Some(dir_entry) = source.covered_dir_entry() {
                        replacement.set_covered_dir_entry(dir_entry);
                    }
                }
                if let Some(src_entry) = source.root_source_entry() {
                    replacement.set_root_source_entry(src_entry);
                }
                next.mounts
                    .try_insert(child_id, replacement)
                    .map_err(|_| FsError::NoMem)?;
                if order.len() >= self.mounts.len() {
                    return Err(FsError::Invalid);
                }
                order.try_push(child_id).map_err(|_| FsError::NoMem)?;
            }
        }
        if next.mounts.len() != self.mounts.len() {
            return Err(FsError::Invalid);
        }
        next.recompute_covered_bloom();
        Ok(next)
    }
}

pub(crate) struct NamespaceMountTable {
    /// Tables can outlive their namespace during deferred retirement. Queries
    /// must acquire a live namespace before inspecting its owner or view.
    pub(crate) namespace: Weak<kernel_core::MountNamespace>,
    pub view: RwLock<MountView>,
    ns_id: u64,
    rcu_epoch: AtomicU64,
    rcu_root_mount_id: AtomicU64,
    rcu_root_ino: AtomicU64,
    rcu_mount_count: AtomicUsize,
    rcu_covered_bloom: AtomicU64,
    rcu_has_transitions: AtomicBool,
    /// Number of active two-phase ordinary unmounts currently reserving mounts
    /// in this namespace while `shutdown_sync()` runs outside `topology::write()`.
    unmounting_count: AtomicUsize,
    /// Guard flag ensuring each namespace table is enqueued for deferred
    /// retirement at most once (prevents intrusive-list cycles on double calls).
    pub(crate) retire_queued: AtomicBool,
    /// Set to `true` under `topology::write()` ONLY after this namespace table
    /// has been unlinked from `mount_tables` AND its vacated peer groups have
    /// been retired by `retire_removed_ns_batch_under_write()`.
    pub(crate) retire_drained: AtomicBool,
    /// Intrusive link for allocation-free deferred namespace retirement when
    /// `remove_namespace_id()` runs while `topology` is contended/re-entered.
    /// Guarded by `Vfs::pending_retired_ns_head`.
    pub(crate) next_pending_retire: spin::Mutex<Option<Arc<NamespaceMountTable>>>,
    _charge: HeapCharge,
}

/// RAII write guard over [`NamespaceMountTable::view`] that automatically
/// synchronizes lockless RCU mount hints (`epoch`, `mount_count`, `covered_bloom`,
/// `has_transitions`) before dropping the write lock.
pub(crate) struct MountViewWriteGuard<'a> {
    table: &'a NamespaceMountTable,
    guard: spin::RwLockWriteGuard<'a, MountView>,
}

impl core::ops::Deref for MountViewWriteGuard<'_> {
    type Target = MountView;

    #[inline]
    fn deref(&self) -> &MountView {
        &self.guard
    }
}

impl core::ops::DerefMut for MountViewWriteGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut MountView {
        &mut self.guard
    }
}

impl Drop for MountViewWriteGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.guard.covered_bloom_count != self.guard.mounts.len() {
            self.guard.recompute_covered_bloom();
        }
        self.table.sync_rcu_hints(&self.guard);
    }
}

impl NamespaceMountTable {
    pub fn try_new(
        ns_id: u64,
        parent: Option<&Self>,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<Arc<Self>, FsError> {
        Self::try_new_with_lock(ns_id, Weak::new(), parent, false, retirement)
    }

    pub fn try_new_with_lock(
        ns_id: u64,
        namespace: Weak<kernel_core::MountNamespace>,
        parent: Option<&Self>,
        lock_inherited: bool,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<Arc<Self>, FsError> {
        let mut view = MountView::empty(ns_id);
        if let Some(parent) = parent {
            let source = parent.view.read();
            if parent.is_unmounting_active()
                || source.mounts.values().any(|mount| mount.is_unmounting())
            {
                return Err(FsError::Busy);
            }
            view.try_reserve_mount_insert(source.mounts.len())?;
            // Clone each mount with an isolated `MountState` (copying current
            // flags and propagation while resetting writer/busy refcounts) and
            // re-link parent edges in parent-first O(N log N) order so MS_MOVE
            // chains never degrade cloning into O(N^2) under the topology lock.
            let mut edges: AdmittedVec<(u64, u64)> = AdmittedVec::new(HeapClass::Vfs);
            edges
                .try_reserve(source.mounts.len())
                .map_err(|_| FsError::NoMem)?;
            let mut order: AdmittedVec<u64> = AdmittedVec::new(HeapClass::Vfs);
            order
                .try_reserve(source.mounts.len())
                .map_err(|_| FsError::NoMem)?;
            for (id, src_mount) in source.mounts.iter() {
                match src_mount.parent.as_ref() {
                    None => {
                        order.try_push(*id).map_err(|_| FsError::NoMem)?;
                    }
                    Some(parent_edge) => {
                        if src_mount.covered.is_none() || parent_edge.id == *id {
                            return Err(FsError::Invalid);
                        }
                        edges
                            .try_push((parent_edge.id, *id))
                            .map_err(|_| FsError::NoMem)?;
                    }
                }
            }
            edges.as_mut_slice().sort_unstable();
            let mut idx = 0usize;
            while idx < order.len() {
                let cur_id = order[idx];
                idx += 1;
                let src_mount = source.mounts.get(&cur_id).ok_or(FsError::Invalid)?;
                let attachment = match (src_mount.parent.as_ref(), src_mount.covered.as_ref()) {
                    (None, _) => None,
                    (Some(parent_edge), Some(covered_inode)) => {
                        let cloned_parent =
                            view.mounts.get(&parent_edge.id).ok_or(FsError::Invalid)?;
                        Some(ResolvedPath {
                            mount: cloned_parent.clone(),
                            inode: covered_inode.clone(),
                            epoch: source.epoch,
                        })
                    }
                    (Some(_), None) => return Err(FsError::Invalid),
                };
                let owner = src_mount.lifecycle().try_acquire_owner()?;
                let src_prop = src_mount.propagation();
                let src_pg = src_mount.peer_group();
                let src_mg = src_mount.master_group();
                // Linux `copy_mnt_ns` (`CL_SLAVE`): mounts cloned across a user
                // namespace boundary cannot propagate events back to the
                // more-privileged parent peer group; downgrade SHARED -> SLAVE
                // (or PRIVATE if no master peer group exists).
                let downgrade_to_slave = lock_inherited && src_prop == MOUNT_PROP_SHARED;
                let slave_master = if src_pg != 0 { src_pg } else { src_mg };
                let effective_prop = if downgrade_to_slave {
                    if slave_master != 0 {
                        MOUNT_PROP_SLAVE
                    } else {
                        MOUNT_PROP_PRIVATE
                    }
                } else {
                    src_prop
                };
                let cloned = Mount::try_represent_with_root_fs_state_idmap_and_owner(
                    cur_id,
                    src_mount.fs.clone(),
                    src_mount.root.clone(),
                    attachment.as_ref(),
                    src_mount.flags(),
                    effective_prop,
                    Arc::clone(&src_mount.state.fs_state),
                    src_mount.state.source.clone(),
                    src_mount.state.idmap.clone(),
                    owner,
                    retirement,
                )?;
                if downgrade_to_slave {
                    cloned.state.peer_group.store(0, Ordering::Release);
                    if slave_master != 0 {
                        cloned
                            .state
                            .master_group
                            .store(slave_master, Ordering::Release);
                    }
                } else {
                    if src_pg != 0 {
                        cloned.state.peer_group.store(src_pg, Ordering::Release);
                    }
                    if src_mg != 0 {
                        cloned.state.master_group.store(src_mg, Ordering::Release);
                    }
                }
                // Linux `copy_mnt_ns`: only non-root child mounts inherit
                // `MNT_LOCKED` so `pivot_root` + `umount2(old_root, MNT_DETACH)`
                // can still detach the inherited namespace root once unlocked.
                if (lock_inherited && src_mount.parent.is_some()) || src_mount.is_locked() {
                    cloned.mark_locked();
                }
                if let Some(track) = src_mount.covered_leaf_track() {
                    cloned.set_covered_leaf_track(track);
                }
                if let Some(pdir) = src_mount.covered_parent() {
                    cloned.set_covered_parent(pdir);
                }
                if let Some(entry) = src_mount.covered_entry() {
                    cloned.set_covered_entry(entry);
                }
                if src_mount.is_covered_stacked() {
                    cloned.mark_covered_stacked();
                }
                if let Some(dir_entry) = src_mount.covered_dir_entry() {
                    cloned.set_covered_dir_entry(dir_entry);
                }
                if let Some(src_entry) = src_mount.root_source_entry() {
                    cloned.set_root_source_entry(src_entry);
                }
                view.mounts
                    .try_insert(cur_id, cloned)
                    .map_err(|_| FsError::NoMem)?;
                let slice = edges.as_slice();
                let start = slice.partition_point(|&(p, _)| p < cur_id);
                for &(p, child_id) in &slice[start..] {
                    if p != cur_id {
                        break;
                    }
                    if order.len() >= source.mounts.len() {
                        return Err(FsError::Invalid);
                    }
                    order.try_push(child_id).map_err(|_| FsError::NoMem)?;
                }
            }
            if view.mounts.len() != source.mounts.len() {
                return Err(FsError::Invalid);
            }
            view.root = source.root;
            view.epoch = source.epoch;
            view.transitions =
                AdmittedVec::try_copy_from_slice(HeapClass::Vfs, &source.transitions)
                    .map_err(|_| FsError::NoMem)?;
            view.recompute_covered_bloom();
        }
        let init_epoch = view.epoch;
        let (init_root_mount_id, init_root_ino) = view.root_mount_id_and_ino().unwrap_or((0, 0));
        let init_mount_count = view.mounts.len();
        let init_covered_bloom = if view.covered_bloom_count == view.mounts.len() {
            view.covered_ino_bloom
        } else {
            u64::MAX
        };
        let init_has_transitions = !view.transitions.is_empty();
        let table = Arc::try_new(Self {
            namespace,
            view: RwLock::new(view),
            ns_id,
            rcu_epoch: AtomicU64::new(init_epoch),
            rcu_root_mount_id: AtomicU64::new(init_root_mount_id),
            rcu_root_ino: AtomicU64::new(init_root_ino),
            rcu_mount_count: AtomicUsize::new(init_mount_count),
            rcu_covered_bloom: AtomicU64::new(init_covered_bloom),
            rcu_has_transitions: AtomicBool::new(init_has_transitions),
            unmounting_count: AtomicUsize::new(0),
            retire_queued: AtomicBool::new(false),
            retire_drained: AtomicBool::new(false),
            next_pending_retire: spin::Mutex::new(None),
            _charge: charge_arc::<Self>()?,
        })
        .map_err(|_| FsError::NoMem)?;
        {
            let guard = table.view.read();
            for mount in guard.mounts.values() {
                mount.bind_owner_table(ns_id, &table);
            }
        }
        Ok(table)
    }

    /// Acquire the mount view write lock with automatic RCU hint synchronization on drop.
    #[inline]
    pub(crate) fn write_view(&self) -> MountViewWriteGuard<'_> {
        MountViewWriteGuard {
            table: self,
            guard: self.view.write(),
        }
    }

    /// Synchronize lockless RCU hints from a held `MountView` guard.
    #[inline]
    pub(crate) fn sync_rcu_hints(&self, view: &MountView) {
        let (root_mnt_id, root_ino) = view.root_mount_id_and_ino().unwrap_or((0, 0));
        self.rcu_root_mount_id.store(root_mnt_id, Ordering::Release);
        self.rcu_root_ino.store(root_ino, Ordering::Release);
        self.rcu_epoch.store(view.epoch, Ordering::Release);
        self.rcu_mount_count
            .store(view.mounts.len(), Ordering::Release);
        let bloom = if view.covered_bloom_count == view.mounts.len() {
            view.covered_ino_bloom
        } else {
            u64::MAX
        };
        self.rcu_covered_bloom.store(bloom, Ordering::Release);
        self.rcu_has_transitions
            .store(!view.transitions.is_empty(), Ordering::Release);
    }

    #[inline]
    pub(crate) fn ns_id(&self) -> u64 {
        self.ns_id
    }

    /// Lockless bloom pre-check: returns `false` only when it is guaranteed that
    /// no mount in this namespace covers `ino`.
    #[inline]
    pub(crate) fn may_cover_ino(&self, ino: u64) -> bool {
        (self.rcu_covered_bloom.load(Ordering::Acquire) & (1u64 << (ino & 63))) != 0
    }

    #[inline]
    pub(crate) fn is_unmounting_active(&self) -> bool {
        self.unmounting_count.load(Ordering::Acquire) > 0
    }

    #[inline]
    pub(crate) fn inc_unmounting(&self) {
        let _ = self
            .unmounting_count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                Some(n.saturating_add(1))
            });
    }

    #[inline]
    pub(crate) fn dec_unmounting(&self) {
        let _ = self
            .unmounting_count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                Some(n.saturating_sub(1))
            });
    }

    #[inline]
    pub(crate) fn rcu_epoch(&self) -> u64 {
        self.rcu_epoch.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn rcu_root_mount_id(&self) -> u64 {
        self.rcu_root_mount_id.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn rcu_root_ino(&self) -> u64 {
        self.rcu_root_ino.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn rcu_mount_count(&self) -> usize {
        self.rcu_mount_count.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn rcu_covered_bloom(&self) -> u64 {
        self.rcu_covered_bloom.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn rcu_has_transitions(&self) -> bool {
        self.rcu_has_transitions.load(Ordering::Acquire)
    }

    pub fn root(&self) -> Result<ResolvedPath, FsError> {
        let view = self.view.read();
        view.root_path()
    }
}

// ============================================================================
// Lockless Per-CPU Root Mount Cache & RCU-Walk Path Lookup
// ============================================================================

const RCU_ROOT_CACHE_CPUS: usize = 64;

struct CachedRcuRoot {
    ns_id: u64,
    epoch: u64,
    dir_meta_gen: u64,
    mount: Arc<Mount>,
    root_ino: u64,
    root_dac: crate::traits::DacMeta,
}

#[repr(align(64))]
struct PerCpuRcuRootSlot {
    slot: spin::Mutex<Option<CachedRcuRoot>>,
}

impl PerCpuRcuRootSlot {
    const fn new() -> Self {
        Self {
            slot: spin::Mutex::new(None),
        }
    }
}

static RCU_ROOT_DIRTY_MASK: AtomicU64 = AtomicU64::new(0);
static RCU_ROOT_CACHE: [PerCpuRcuRootSlot; RCU_ROOT_CACHE_CPUS] =
    [const { PerCpuRcuRootSlot::new() }; RCU_ROOT_CACHE_CPUS];

/// Clear all per-CPU cached RCU root mount handles (invoked under `topology::write()`
/// / `clear_open_path_cache()` so unmounted roots are never pinned).
pub(crate) fn clear_rcu_root_cache() {
    if RCU_ROOT_DIRTY_MASK.load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut mask = RCU_ROOT_DIRTY_MASK.swap(0, Ordering::AcqRel);
    while mask != 0 {
        let cpu = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if cpu >= RCU_ROOT_CACHE_CPUS {
            break;
        }
        let evicted = { RCU_ROOT_CACHE[cpu].slot.lock().take() };
        drop(evicted);
    }
}

#[inline]
fn rcu_root_cache_cpu() -> usize {
    #[cfg(target_os = "none")]
    {
        kernel_core::current_cpu_id()
    }
    #[cfg(not(target_os = "none"))]
    {
        0
    }
}

/// Populate the calling CPU's private RCU root mount slot after a REF-walk.
pub(crate) fn populate_rcu_root_cache(
    ns_id: u64,
    epoch: u64,
    mount: &Arc<Mount>,
    root_ino: u64,
    root_dac: crate::traits::DacMeta,
) {
    if mount.is_detached() || mount.fs.vfs_cache_mode() == crate::traits::VfsCacheMode::Disabled {
        return;
    }
    let cpu = rcu_root_cache_cpu();
    if cpu >= RCU_ROOT_CACHE_CPUS {
        return;
    }
    let dir_meta_gen = crate::topology::dir_meta_gen();
    let entry = CachedRcuRoot {
        ns_id,
        epoch,
        dir_meta_gen,
        mount: Arc::clone(mount),
        root_ino,
        root_dac,
    };
    let evicted = {
        let Some(mut guard) = RCU_ROOT_CACHE[cpu].slot.try_lock() else {
            return;
        };
        let old = guard.replace(entry);
        let bit = 1u64 << cpu;
        if (RCU_ROOT_DIRTY_MASK.load(Ordering::Relaxed) & bit) == 0 {
            RCU_ROOT_DIRTY_MASK.fetch_or(bit, Ordering::Release);
        }
        old
    };
    drop(evicted);
}

#[inline]
fn try_get_rcu_root_cached(
    ns_id: u64,
    epoch: u64,
    dir_meta_gen: u64,
) -> Option<(Arc<Mount>, u64, crate::traits::DacMeta)> {
    let cpu = rcu_root_cache_cpu();
    if cpu >= RCU_ROOT_CACHE_CPUS {
        return None;
    }
    let guard = RCU_ROOT_CACHE[cpu].slot.try_lock()?;
    let entry = guard.as_ref()?;
    if entry.ns_id == ns_id
        && entry.epoch == epoch
        && entry.dir_meta_gen == dir_meta_gen
        && !entry.mount.is_detached()
        && entry.mount.fs.is_cache_healthy()
    {
        Some((Arc::clone(&entry.mount), entry.root_ino, entry.root_dac))
    } else {
        None
    }
}

/// Outcome of a lockless seqlock-validated RCU-walk path lookup.
pub(crate) enum RcuWalkOutcome {
    /// Resolved entirely without `TOPOLOGY.read()` or `MountTable::view.read()`.
    Found(ResolvedPath),
    /// Proved missing via a seqlock-validated negative `dcache` entry.
    NotFound,
    /// Definitive path/permission error validated under `TOPOLOGY_SEQ`.
    Err(FsError),
    /// Could not complete in RCU-walk (cache miss, symlink, `..`, mountpoint
    /// crossing, non-cacheable FS, or concurrent VFS writer) — fall back to
    /// REF-walk (or return `FsError::Again` for `ResolveFlags::RESOLVE_CACHED`).
    Fallback,
}

#[allow(clippy::too_many_arguments)]
fn rcu_walk_components(
    table: &NamespaceMountTable,
    topo_seq: u64,
    dir_meta_gen: u64,
    mount: Arc<Mount>,
    start_inode: Option<Arc<dyn Inode>>,
    start_ino: u64,
    start_dac: crate::traits::DacMeta,
    epoch: u64,
    input: &str,
    final_link: FinalLink,
    no_symlinks: bool,
    euid: u32,
    egid: u32,
    groups: &[u32],
    clear_expire: bool,
    parent_out: Option<&mut Option<Arc<dyn Inode>>>,
) -> RcuWalkOutcome {
    if mount.is_detached()
        || mount.is_idmapped()
        || mount.fs.is_userspace_blocking()
        || mount.fs.vfs_cache_mode() == crate::traits::VfsCacheMode::Disabled
        || !mount.fs.is_cache_healthy()
    {
        return RcuWalkOutcome::Fallback;
    }
    let fs_id = mount.fs.fs_id();
    let has_submounts = table.rcu_mount_count() > 1;
    let covered_bloom = table.rcu_covered_bloom();
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut cursor = 0usize;
    let mut cur_ino = start_ino;
    let mut cur_is_dir = true;
    let mut cur_dac = start_dac;
    let mut last_parent_ino: Option<u64> = None;

    loop {
        while cursor < len && bytes[cursor] == b'/' {
            cursor += 1;
        }
        if cursor == len {
            if len > 0 && bytes[len - 1] == b'/' && !cur_is_dir {
                return if crate::topology::validate_rcu_walk(topo_seq) {
                    RcuWalkOutcome::Err(FsError::NotDir)
                } else {
                    RcuWalkOutcome::Fallback
                };
            }
            break;
        }
        let mut end = cursor;
        while end < len && bytes[end] != b'/' {
            end += 1;
        }
        let component = &input[cursor..end];
        if !cur_is_dir {
            return if crate::topology::validate_rcu_walk(topo_seq) {
                RcuWalkOutcome::Err(FsError::NotDir)
            } else {
                RcuWalkOutcome::Fallback
            };
        }
        if euid != 0
            && !crate::manager::permission_bits_allow_strict(
                Some(euid),
                Some(egid),
                groups,
                cur_dac.perm,
                cur_dac.uid,
                cur_dac.gid,
                false,
                false,
                true,
            )
        {
            return if crate::topology::validate_rcu_walk(topo_seq) {
                RcuWalkOutcome::Err(FsError::PermDenied)
            } else {
                RcuWalkOutcome::Fallback
            };
        }
        if component.len() > 255 {
            return if crate::topology::validate_rcu_walk(topo_seq) {
                RcuWalkOutcome::Err(FsError::NameTooLong)
            } else {
                RcuWalkOutcome::Fallback
            };
        }
        if component == "." {
            cursor = end;
            continue;
        }
        if component == ".." || component.len() > crate::cache::DCACHE_MAX_NAME_LEN {
            return RcuWalkOutcome::Fallback;
        }

        let mut next_rest = end;
        while next_rest < len && bytes[next_rest] == b'/' {
            next_rest += 1;
        }
        let is_last = next_rest == len;
        let trailing_slash = is_last && end < len;

        match crate::cache::probe_dcache_rcu(fs_id, cur_ino, component.as_bytes()) {
            crate::cache::RcuDcacheResult::Miss | crate::cache::RcuDcacheResult::Contended => {
                return RcuWalkOutcome::Fallback;
            }
            crate::cache::RcuDcacheResult::Negative => {
                if !mount.fs.is_cache_healthy() || !crate::topology::validate_rcu_walk(topo_seq) {
                    return RcuWalkOutcome::Fallback;
                }
                crate::cache::record_rcu_walk_neg_hit();
                return RcuWalkOutcome::NotFound;
            }
            crate::cache::RcuDcacheResult::Positive(child_ino) => {
                if has_submounts && (covered_bloom & (1u64 << (child_ino & 63))) != 0 {
                    // Potential mountpoint crossing: hand off to REF-walk.
                    return RcuWalkOutcome::Fallback;
                }
                match crate::cache::probe_icache_meta_rcu(fs_id, child_ino, dir_meta_gen) {
                    crate::cache::RcuIcacheMetaResult::Found(meta) => {
                        if meta.is_symlink() {
                            if is_last && !trailing_slash {
                                if matches!(final_link, FinalLink::Return) {
                                    last_parent_ino = Some(cur_ino);
                                    cur_ino = child_ino;
                                    cur_is_dir = false;
                                    cur_dac = meta.dac();
                                    cursor = end;
                                    continue;
                                }
                                if matches!(final_link, FinalLink::Reject) {
                                    return if crate::topology::validate_rcu_walk(topo_seq) {
                                        RcuWalkOutcome::Err(FsError::SymlinkLoop)
                                    } else {
                                        RcuWalkOutcome::Fallback
                                    };
                                }
                            }
                            if no_symlinks {
                                return if crate::topology::validate_rcu_walk(topo_seq) {
                                    RcuWalkOutcome::Err(FsError::SymlinkLoop)
                                } else {
                                    RcuWalkOutcome::Fallback
                                };
                            }
                            return RcuWalkOutcome::Fallback;
                        }
                        last_parent_ino = Some(cur_ino);
                        cur_ino = child_ino;
                        cur_is_dir = meta.is_dir();
                        cur_dac = meta.dac();
                        cursor = end;
                    }
                    crate::cache::RcuIcacheMetaResult::Miss
                    | crate::cache::RcuIcacheMetaResult::Contended => {
                        return RcuWalkOutcome::Fallback;
                    }
                }
            }
        }
    }

    // Materialize ONLY the final target `Arc<dyn Inode>` (`try_to_unlazy`),
    // plus the immediate parent directory inode when requested (e.g. `O_PATH`).
    let resolved_parent = if parent_out.is_some() {
        if let Some(p_ino) = last_parent_ino {
            let p = if p_ino == start_ino {
                if let Some(ref s) = start_inode {
                    Arc::clone(s)
                } else {
                    Arc::clone(&mount.root)
                }
            } else {
                let Some(p) = crate::cache::probe_icache_try(fs_id, p_ino) else {
                    return RcuWalkOutcome::Fallback;
                };
                p
            };
            if p.fs_id() != fs_id || p.ino() != p_ino || !p.is_dir() {
                return RcuWalkOutcome::Fallback;
            }
            Some(p)
        } else {
            None
        }
    } else {
        None
    };
    let inode = if cur_ino == start_ino {
        if let Some(s) = start_inode {
            s
        } else {
            Arc::clone(&mount.root)
        }
    } else {
        let Some(inode) = crate::cache::probe_icache_try(fs_id, cur_ino) else {
            return RcuWalkOutcome::Fallback;
        };
        inode
    };
    if inode.fs_id() != fs_id || inode.ino() != cur_ino || !mount.fs.is_cache_healthy() {
        return RcuWalkOutcome::Fallback;
    }
    if !crate::topology::validate_rcu_walk(topo_seq) {
        return RcuWalkOutcome::Fallback;
    }
    if let Some(slot) = parent_out {
        *slot = resolved_parent;
    }
    if clear_expire {
        mount.clear_expire_mark();
    }
    crate::cache::record_rcu_walk_hit();
    RcuWalkOutcome::Found(ResolvedPath {
        mount,
        inode,
        epoch,
    })
}

/// Lockless RCU-walk for zero-`OperationContext` fast paths (`fast_stat_at`,
/// `fast_access_at`, `fast_open_rdonly_at`) on root-namespace absolute paths or
/// `dirfd`-relative paths.
///
/// Acquires neither `TOPOLOGY.read()` nor `table.view.read()`; validates
/// `TOPOLOGY_SEQ` and `syscall_slow_event_seq` before returning any result.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_resolve_rcu_walk_fast(
    table: &NamespaceMountTable,
    base_dir: Option<&ResolvedPath>,
    input: &str,
    final_link: FinalLink,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> RcuWalkOutcome {
    try_resolve_rcu_walk_fast_with_parent(
        table, base_dir, input, final_link, euid, egid, event_seq, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_resolve_rcu_walk_fast_with_parent(
    table: &NamespaceMountTable,
    base_dir: Option<&ResolvedPath>,
    input: &str,
    final_link: FinalLink,
    euid: u32,
    egid: u32,
    event_seq: u64,
    parent_out: Option<&mut Option<Arc<dyn Inode>>>,
) -> RcuWalkOutcome {
    if kernel_core::process::syscall_slow_event_seq() != event_seq {
        crate::cache::record_rcu_walk_fallback();
        return RcuWalkOutcome::Fallback;
    }
    if validate_path(input).is_err() {
        return RcuWalkOutcome::Fallback;
    }
    let Some((topo_seq, dir_meta_gen)) = crate::topology::try_begin_rcu_walk() else {
        crate::cache::record_rcu_walk_fallback();
        return RcuWalkOutcome::Fallback;
    };
    if table.rcu_has_transitions() {
        crate::cache::record_rcu_walk_fallback();
        return RcuWalkOutcome::Fallback;
    }
    if kernel_core::process::syscall_slow_event_seq() != event_seq {
        crate::cache::record_rcu_walk_fallback();
        return RcuWalkOutcome::Fallback;
    }
    let epoch = table.rcu_epoch();
    let (mount, start_inode, start_ino, start_dac) = if input.starts_with('/') {
        let Some((mount, root_ino, root_dac)) =
            try_get_rcu_root_cached(table.ns_id(), epoch, dir_meta_gen)
        else {
            crate::cache::record_rcu_walk_fallback();
            return RcuWalkOutcome::Fallback;
        };
        (mount, None, root_ino, root_dac)
    } else if let Some(dir) = base_dir {
        if dir.epoch != epoch
            || dir.mount.is_detached()
            || dir.mount.owner_ns_id() != table.ns_id()
            || dir.mount.fs.is_userspace_blocking()
            || dir.mount.fs.vfs_cache_mode() == crate::traits::VfsCacheMode::Disabled
            || !dir.mount.fs.is_cache_healthy()
            || !dir.inode.is_dir()
        {
            crate::cache::record_rcu_walk_fallback();
            return RcuWalkOutcome::Fallback;
        }
        let Ok(dac) = dir.inode.dac_meta() else {
            crate::cache::record_rcu_walk_fallback();
            return RcuWalkOutcome::Fallback;
        };
        (
            Arc::clone(&dir.mount),
            Some(Arc::clone(&dir.inode)),
            dir.inode.ino(),
            dac,
        )
    } else {
        crate::cache::record_rcu_walk_fallback();
        return RcuWalkOutcome::Fallback;
    };

    let outcome = rcu_walk_components(
        table,
        topo_seq,
        dir_meta_gen,
        mount,
        start_inode,
        start_ino,
        start_dac,
        epoch,
        input,
        final_link,
        false,
        euid,
        egid,
        &[],
        true,
        parent_out,
    );
    if kernel_core::process::syscall_slow_event_seq() != event_seq {
        crate::cache::record_rcu_walk_fallback();
        return RcuWalkOutcome::Fallback;
    }
    if matches!(outcome, RcuWalkOutcome::Fallback) {
        crate::cache::record_rcu_walk_fallback();
    }
    outcome
}

/// Lockless RCU-walk for full `OperationContext` callers (`lookup_using_raw_tracked`,
/// `open_with_resolve`, `openat2(..., RESOLVE_CACHED)`).
///
/// Honors `ResolveFlags` (`RESOLVE_BENEATH`, `RESOLVE_IN_ROOT`, `RESOLVE_NO_XDEV`,
/// `RESOLVE_NO_SYMLINKS`, `RESOLVE_NO_MAGICLINKS`, `RESOLVE_CACHED`), chroot
/// confinement, supplementary groups, and `OperationContext::revalidate()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_resolve_rcu_walk_context(
    context: &OperationContext,
    table: &NamespaceMountTable,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    clear_expire: bool,
) -> RcuWalkOutcome {
    try_resolve_rcu_walk_context_inner(
        context,
        table,
        base,
        input,
        flags,
        final_link,
        clear_expire,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_resolve_rcu_walk_context_with_parent(
    context: &OperationContext,
    table: &NamespaceMountTable,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    clear_expire: bool,
    parent_out: Option<&mut Option<Arc<dyn Inode>>>,
) -> RcuWalkOutcome {
    try_resolve_rcu_walk_context_inner(
        context,
        table,
        base,
        input,
        flags,
        final_link,
        clear_expire,
        parent_out,
    )
}

#[allow(clippy::too_many_arguments)]
fn try_resolve_rcu_walk_context_inner(
    context: &OperationContext,
    table: &NamespaceMountTable,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    clear_expire: bool,
    parent_out: Option<&mut Option<Arc<dyn Inode>>>,
) -> RcuWalkOutcome {
    if let Err(err) = validate_path(input) {
        return RcuWalkOutcome::Err(err);
    }
    if flags.bits() & !0x3f != 0 || (flags.beneath() && flags.in_root()) {
        return RcuWalkOutcome::Err(FsError::Invalid);
    }
    if flags.beneath() && input.starts_with('/') {
        return RcuWalkOutcome::Err(FsError::CrossDev);
    }
    if !lsm::is_permissive_noop()
        || context
            .landlock_domain
            .as_deref()
            .is_some_and(|d| d.has_fs_restrictions())
    {
        crate::cache::record_rcu_walk_fallback();
        return RcuWalkOutcome::Fallback;
    }
    if context.revalidate().is_err() {
        crate::cache::record_rcu_walk_fallback();
        return RcuWalkOutcome::Fallback;
    }
    let Some((topo_seq, dir_meta_gen)) = crate::topology::try_begin_rcu_walk() else {
        crate::cache::record_rcu_walk_fallback();
        return RcuWalkOutcome::Fallback;
    };
    if table.rcu_has_transitions() {
        crate::cache::record_rcu_walk_fallback();
        return RcuWalkOutcome::Fallback;
    }
    let epoch = table.rcu_epoch();
    let ns_id = table.ns_id();

    fn extract_dir_handle(h: &Option<Arc<dyn FsDirectoryHandle>>) -> Option<&ResolvedPath> {
        h.as_ref()
            .and_then(|d| d.as_any().downcast_ref::<DirectoryHandle>())
            .map(|d| &d.path)
    }

    let start_ref: &ResolvedPath = if let Some(dir) = base {
        if input.starts_with('/') && !flags.in_root() {
            let Some(root) = extract_dir_handle(&context.fs.root) else {
                crate::cache::record_rcu_walk_fallback();
                return RcuWalkOutcome::Fallback;
            };
            root
        } else {
            if !dir.inode.is_dir() {
                return RcuWalkOutcome::Err(FsError::NotDir);
            }
            dir
        }
    } else if input.starts_with('/') && !flags.in_root() {
        let Some(root) = extract_dir_handle(&context.fs.root) else {
            crate::cache::record_rcu_walk_fallback();
            return RcuWalkOutcome::Fallback;
        };
        root
    } else {
        let Some(cwd) = extract_dir_handle(&context.fs.cwd) else {
            crate::cache::record_rcu_walk_fallback();
            return RcuWalkOutcome::Fallback;
        };
        let Some(root) = extract_dir_handle(&context.fs.root) else {
            crate::cache::record_rcu_walk_fallback();
            return RcuWalkOutcome::Fallback;
        };
        if !cwd.same(root)
            && !cwd.mount.is_detached()
            && (context.fs.chrooted
                || root.mount.parent.is_some()
                || root.inode.ino() != root.mount.root_inode().ino()
                || !Arc::ptr_eq(&cwd.mount.state, &root.mount.state))
        {
            crate::cache::record_rcu_walk_fallback();
            return RcuWalkOutcome::Fallback;
        }
        cwd
    };

    if start_ref.epoch != epoch
        || start_ref.mount.is_detached()
        || start_ref.mount.owner_ns_id() != ns_id
        || start_ref.mount.fs.is_userspace_blocking()
        || start_ref.mount.fs.vfs_cache_mode() == crate::traits::VfsCacheMode::Disabled
        || !start_ref.mount.fs.is_cache_healthy()
        || !start_ref.inode.is_dir()
    {
        crate::cache::record_rcu_walk_fallback();
        return RcuWalkOutcome::Fallback;
    }
    let Ok(start_dac) = start_ref.inode.dac_meta() else {
        crate::cache::record_rcu_walk_fallback();
        return RcuWalkOutcome::Fallback;
    };

    let effective_final_link = if flags.no_symlinks() && !matches!(final_link, FinalLink::Return) {
        FinalLink::Reject
    } else {
        final_link
    };

    // RCU-walk requires mapped host `(fsuid, fsgid)` and assumes `(fsuid == 0)`
    // iff caller holds full DAC search caps. Whenever credentials are unmapped
    // (new user namespace) or effective capabilities diverge, fall back to full
    // `context.permits_dac` evaluation.
    let (Some(fsuid), Some(fsgid)) = (context.fsuid, context.fsgid) else {
        crate::cache::record_rcu_walk_fallback();
        return RcuWalkOutcome::Fallback;
    };
    const CAP_DAC_OVERRIDE: u32 = 1;
    const CAP_DAC_READ_SEARCH: u32 = 2;
    let fsuid_is_root = fsuid == 0;
    if context.has_root_cap(CAP_DAC_OVERRIDE) != fsuid_is_root
        || context.has_root_cap(CAP_DAC_READ_SEARCH) != fsuid_is_root
    {
        crate::cache::record_rcu_walk_fallback();
        return RcuWalkOutcome::Fallback;
    }

    let outcome = rcu_walk_components(
        table,
        topo_seq,
        dir_meta_gen,
        Arc::clone(&start_ref.mount),
        Some(Arc::clone(&start_ref.inode)),
        start_ref.inode.ino(),
        start_dac,
        epoch,
        input,
        effective_final_link,
        flags.no_symlinks(),
        fsuid,
        fsgid,
        &context.groups,
        clear_expire,
        parent_out,
    );
    if context.revalidate().is_err() {
        crate::cache::record_rcu_walk_fallback();
        return RcuWalkOutcome::Fallback;
    }
    if matches!(outcome, RcuWalkOutcome::Fallback) {
        crate::cache::record_rcu_walk_fallback();
    }
    outcome
}

#[derive(Clone)]
pub(crate) struct ResolvedPath {
    pub mount: Arc<Mount>,
    pub inode: Arc<dyn Inode>,
    /// Epoch of the guarded namespace view that selected this path.
    pub epoch: u64,
}

impl ResolvedPath {
    pub fn same(&self, other: &Self) -> bool {
        self.mount.id == other.mount.id
            && self.inode.fs_id() == other.inode.fs_id()
            && self.inode.ino() == other.inode.ino()
    }

    /// Match the underlying filesystem and inode identity regardless of which
    /// mount of the same filesystem was used to reach it.
    pub fn same_inode(&self, other: &Self) -> bool {
        self.inode.fs_id() == other.inode.fs_id() && self.inode.ino() == other.inode.ino()
    }

    pub fn directory_handle(&self) -> Result<Arc<dyn FsDirectoryHandle>, FsError> {
        if !self.inode.is_dir() {
            return Err(FsError::NotDir);
        }
        let handle = DirectoryHandle {
            path: self.clone(),
            _charge: charge_arc::<DirectoryHandle>()?,
        };
        Arc::try_new(handle)
            .map(|handle| handle as Arc<dyn FsDirectoryHandle>)
            .map_err(|_| FsError::NoMem)
    }
}

struct DirectoryHandle {
    path: ResolvedPath,
    _charge: HeapCharge,
}

impl FsDirectoryHandle for DirectoryHandle {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[inline]
pub(crate) fn directory_handle_same_inode(
    handle: &Arc<dyn FsDirectoryHandle>,
    inode: &Arc<dyn Inode>,
) -> bool {
    handle
        .as_any()
        .downcast_ref::<DirectoryHandle>()
        .is_some_and(|dir| Arc::ptr_eq(&dir.path.inode, inode))
}

/// N4: Fallibly heap-admitted shared directory-entry name for [`ExecFileHandle`].
/// Prepared BEFORE a filesystem rename commits so post-commit rename
/// publication is allocation-free and infallible. Charges BOTH the `Arc`
/// wrapper and the retained string backing buffer to `HeapClass::Vfs`.
#[derive(Clone)]
pub(crate) struct ExecEntryName {
    inner: Arc<ExecEntryNameInner>,
}

struct ExecEntryNameInner {
    name: mm::AdmittedString,
    _charge: HeapCharge,
}

impl ExecEntryName {
    pub(crate) fn try_new(name: &str) -> Result<Self, FsError> {
        let owned =
            mm::AdmittedString::try_from_str(HeapClass::Vfs, name).map_err(|_| FsError::NoMem)?;
        let inner = ExecEntryNameInner {
            name: owned,
            _charge: charge_arc::<ExecEntryNameInner>()?,
        };
        Ok(Self {
            inner: Arc::try_new(inner).map_err(|_| FsError::NoMem)?,
        })
    }

    #[inline]
    pub(crate) fn as_str(&self) -> &str {
        self.inner.name.as_str()
    }
}

#[derive(Clone)]
pub(crate) struct ExecLocation {
    pub parent: ResolvedPath,
    pub name: ExecEntryName,
    pub unlinked: bool,
}

/// N4: Pinned VFS identity for a process's executed binary (`/proc/[pid]/exe`).
/// Keeps the exact `ResolvedPath` (`Mount` + `Inode`) alive across rename,
/// replacement, and unlink, and tracks `(parent_dir, leaf_name, unlinked)`
/// across directory mutations (including through another mount of the same
/// filesystem) even when other hard links keep `nlink > 0`.
pub(crate) struct ExecFileHandle {
    pub target: ResolvedPath,
    location: RwLock<Option<ExecLocation>>,
    /// Intrusive zero-allocation deferred retirement links used when
    /// `ForeignDetachGuard` hits OOM on post-RPC publication (guarded by
    /// `VfsSharedRegistry::deferred_exec_retire`).
    pub(crate) retire_queued: AtomicBool,
    pub(crate) retire_next: spin::Mutex<Option<Arc<ExecFileHandle>>>,
    pub(crate) retire_inode: spin::Mutex<Option<Arc<dyn Inode>>>,
    _charge: HeapCharge,
}

impl ExecFileHandle {
    pub(crate) fn try_new(
        target: ResolvedPath,
        location: Option<(ResolvedPath, ExecEntryName)>,
    ) -> Result<Arc<Self>, FsError> {
        let initial = location.map(|(parent, name)| ExecLocation {
            parent,
            name,
            unlinked: false,
        });
        let handle = Self {
            target,
            location: RwLock::new(initial),
            retire_queued: AtomicBool::new(false),
            retire_next: spin::Mutex::new(None),
            retire_inode: spin::Mutex::new(None),
            _charge: charge_arc::<Self>()?,
        };
        Arc::try_new(handle).map_err(|_| FsError::NoMem)
    }

    pub(crate) fn location(&self) -> Option<ExecLocation> {
        self.location.read().clone()
    }

    pub(crate) fn mark_unlinked_if_matches(
        &self,
        parent: &ResolvedPath,
        name: &str,
        expected_ino: Option<u64>,
    ) {
        if let Some(ino) = expected_ino {
            if self.target.inode.fs_id() != parent.inode.fs_id() || self.target.inode.ino() != ino {
                return;
            }
        }
        let ci = parent.mount.fs.is_case_insensitive();
        let alias_match =
            expected_ino.is_some() && parent.mount.fs.uses_single_link_entry_aliases();
        let mut guard = self.location.write();
        if let Some(loc) = guard.as_mut() {
            if !loc.unlinked
                && loc.parent.same_inode(parent)
                && (entry_name_matches(loc.name.as_str(), name, ci) || alias_match)
            {
                loc.unlinked = true;
            }
        }
    }

    /// Infallibly apply a committed rename to this handle's tracked directory
    /// entry using a pre-allocated [`ExecEntryName`], returning any displaced
    /// parent `Arc<dyn Inode>` (only when its `Arc` pointer differs from the
    /// caller-pinned `old_parent.inode`) so callers drop it strictly outside
    /// spinlocks:
    /// - Matches by `(fs_id, parent_ino, name)` (honoring filesystem case-
    ///   insensitivity, e.g. FAT32) so renames through another mount of the
    ///   same filesystem still update this handle while retaining its original
    ///   mount for rendering.
    /// - If this handle was attached to the overwritten destination entry,
    ///   mark it unlinked even when other hard links keep `nlink > 0`.
    /// - If this handle was attached to the moved source entry, move its
    ///   tracked `(parent_inode, name)` to the destination (including case-only
    ///   spelling updates on case-insensitive filesystems and 8.3 short-alias
    ///   renames on single-link filesystems such as FAT32).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_rename(
        &self,
        old_parent: &ResolvedPath,
        old_name: &str,
        new_parent: &ResolvedPath,
        new_name: &ExecEntryName,
        moved_inode: &Arc<dyn Inode>,
        expected_overwritten_ino: Option<u64>,
    ) -> Option<Arc<dyn Inode>> {
        let same_exact_entry = old_parent.same_inode(new_parent) && old_name == new_name.as_str();
        if same_exact_entry {
            return None;
        }
        let ci = old_parent.mount.fs.is_case_insensitive();
        let single_link_aliases = old_parent.mount.fs.uses_single_link_entry_aliases();
        let mut guard = self.location.write();
        let loc = guard.as_mut()?;
        if loc.unlinked {
            return None;
        }
        if loc.parent.same_inode(old_parent)
            && (entry_name_matches(loc.name.as_str(), old_name, ci) || single_link_aliases)
            && self.target.inode.fs_id() == moved_inode.fs_id()
            && self.target.inode.ino() == moved_inode.ino()
        {
            loc.name = new_name.clone();
            if loc.parent.same_inode(new_parent) {
                loc.parent.epoch = new_parent.epoch;
                return None;
            }
            loc.parent.epoch = new_parent.epoch;
            let displaced = core::mem::replace(&mut loc.parent.inode, new_parent.inode.clone());
            if !Arc::ptr_eq(&displaced, &old_parent.inode) {
                return Some(displaced);
            }
            return None;
        }
        if loc.parent.same_inode(new_parent)
            && (entry_name_matches(loc.name.as_str(), new_name.as_str(), ci) || single_link_aliases)
            && expected_overwritten_ino.is_some_and(|ino| {
                self.target.inode.fs_id() == new_parent.inode.fs_id()
                    && self.target.inode.ino() == ino
            })
        {
            loc.unlinked = true;
        }
        None
    }

    /// Atomically update a live handle's tracked `(parent, name)` across a
    /// `RENAME_EXCHANGE` swap without marking either live entry unlinked,
    /// returning any displaced parent `Arc<dyn Inode>` for out-of-lock drop.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_rename_exchange(
        &self,
        parent_a: &ResolvedPath,
        name_a: &str,
        name_a_exec: &ExecEntryName,
        inode_a: &Arc<dyn Inode>,
        parent_b: &ResolvedPath,
        name_b: &str,
        name_b_exec: &ExecEntryName,
        inode_b: &Arc<dyn Inode>,
    ) -> Option<Arc<dyn Inode>> {
        if parent_a.same_inode(parent_b) && name_a == name_b {
            return None;
        }
        let ci = parent_a.mount.fs.is_case_insensitive();
        let mut guard = self.location.write();
        let loc = guard.as_mut()?;
        if loc.unlinked {
            return None;
        }
        if loc.parent.same_inode(parent_a)
            && entry_name_matches(loc.name.as_str(), name_a, ci)
            && self.target.inode.fs_id() == inode_a.fs_id()
            && self.target.inode.ino() == inode_a.ino()
        {
            loc.name = name_b_exec.clone();
            if loc.parent.same_inode(parent_b) {
                loc.parent.epoch = parent_b.epoch;
                return None;
            }
            loc.parent.epoch = parent_b.epoch;
            let displaced = core::mem::replace(&mut loc.parent.inode, parent_b.inode.clone());
            if !Arc::ptr_eq(&displaced, &parent_a.inode) {
                return Some(displaced);
            }
            return None;
        }
        if loc.parent.same_inode(parent_b)
            && entry_name_matches(loc.name.as_str(), name_b, ci)
            && self.target.inode.fs_id() == inode_b.fs_id()
            && self.target.inode.ino() == inode_b.ino()
        {
            loc.name = name_a_exec.clone();
            if loc.parent.same_inode(parent_a) {
                loc.parent.epoch = parent_a.epoch;
                return None;
            }
            loc.parent.epoch = parent_a.epoch;
            let displaced = core::mem::replace(&mut loc.parent.inode, parent_a.inode.clone());
            if !Arc::ptr_eq(&displaced, &parent_b.inode) {
                return Some(displaced);
            }
            return None;
        }
        None
    }
}

impl kernel_core::fs_context::FsExecFileHandle for ExecFileHandle {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_arc(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> {
        self
    }
}

/// Zero-clone `(mount_id, inode_ino)` identity extraction for the caller's root
/// directory handle when the mount view has no pending pivot transitions and
/// the stored epoch is current (used by the per-CPU open path cache).
#[inline]
pub(crate) fn root_identity(
    handle: &Option<Arc<dyn FsDirectoryHandle>>,
    view: &MountView,
) -> Option<(u64, u64)> {
    if !view.transitions.is_empty() {
        return None;
    }
    let dir = handle
        .as_ref()?
        .as_any()
        .downcast_ref::<DirectoryHandle>()?;
    if dir.path.epoch == view.epoch {
        Some((dir.path.mount.id, dir.path.inode.ino()))
    } else {
        None
    }
}

/// Returns `true` when `handle` is a saved `DirectoryHandle` whose stored
/// `(mount, inode, epoch)` is redirected by `view.transitions` to `target`
/// (e.g., an old `/` root or cwd handle redirected to the active namespace
/// root after `pivot_root`).
pub(crate) fn handle_is_redirected_to(
    handle: &Arc<dyn FsDirectoryHandle>,
    target: &Arc<dyn FsDirectoryHandle>,
    view: &MountView,
) -> bool {
    if view.transitions.is_empty() {
        return false;
    }
    let Some(target_dir) = target.as_any().downcast_ref::<DirectoryHandle>() else {
        return false;
    };
    let Some(dir) = handle.as_any().downcast_ref::<DirectoryHandle>() else {
        return false;
    };
    let original = &dir.path;
    let start = PathIdentity::of(original);
    let mut identity = start;
    for transition in &view.transitions {
        if transition.epoch > original.epoch && transition.old == identity {
            identity = transition.new;
        }
    }
    identity != start && identity == PathIdentity::of(&target_dir.path)
}

pub(crate) fn handle_path(
    handle: &Option<Arc<dyn FsDirectoryHandle>>,
    view: &MountView,
) -> Result<ResolvedPath, FsError> {
    let original = handle
        .as_ref()
        .and_then(|handle| handle.as_any().downcast_ref::<DirectoryHandle>())
        .map(|handle| &handle.path)
        .ok_or(FsError::PermDenied)?;
    if view.transitions.is_empty() && original.epoch == view.epoch {
        // Canonicalize against `view.mounts` even at matching epoch so a handle
        // inherited across a cloned mount namespace resolves to the child
        // namespace's isolated `Mount` rather than aliasing the parent's `Mount`.
        return view.canonical(original);
    }
    let mut identity = PathIdentity::of(original);
    for transition in &view.transitions {
        if transition.epoch > original.epoch && transition.old == identity {
            identity = transition.new;
        }
    }
    if identity != PathIdentity::of(original) {
        // Once a saved root transforms, every later pivot remaps that root
        // again. The final identity is always the active namespace root; the
        // bounded history needs no owners of obsolete mount graphs.
        let root = view.root_path()?;
        if identity != PathIdentity::of(&root) {
            return Err(FsError::CrossDev);
        }
        return Ok(root);
    }
    view.canonical(original)
}

pub(crate) fn initial_state(path: &ResolvedPath) -> Result<FsContextState, FsError> {
    let root = path.directory_handle()?;
    Ok(FsContextState {
        root: Some(root.clone()),
        cwd: Some(root),
        generation: 0,
        chrooted: false,
    })
}

#[derive(Clone, Copy)]
pub(crate) enum FinalLink {
    Follow,
    Return,
    Reject,
}

pub(crate) enum Resolution {
    Found(ResolvedPath),
    Missing { parent: ResolvedPath, name: String },
}

impl Resolution {
    pub fn found(self) -> Result<ResolvedPath, FsError> {
        match self {
            Self::Found(path) => Ok(path),
            Self::Missing { .. } => Err(FsError::NotFound),
        }
    }
}

fn validate_path(path: &str) -> Result<(), FsError> {
    if path.is_empty() {
        return Err(FsError::NotFound);
    }
    if path.len() > 4096 {
        return Err(FsError::NameTooLong);
    }
    if path.contains('\0') {
        return Err(FsError::Invalid);
    }
    Ok(())
}

fn cross_down_in_view(
    mut path: ResolvedPath,
    mut entry: Option<(u64, &str)>,
    view: &MountView,
    context: &OperationContext,
    no_xdev: bool,
    clear_expire: bool,
) -> Result<ResolvedPath, FsError> {
    if view.mounts.len() <= 1 {
        return Ok(path);
    }
    let bloom_valid = view.covered_bloom_count == view.mounts.len();
    for _ in 0..crate::mount_namespace::MAX_MOUNTS_PER_NS {
        let cur_ino = path.inode.ino();
        if bloom_valid && (view.covered_ino_bloom & (1u64 << (cur_ino & 63))) == 0 {
            return Ok(path);
        }
        let cur_mount_id = path.mount.id;
        let cur_fs_id = path.inode.fs_id();
        let crossing = view.find_crossing_mount(cur_mount_id, cur_fs_id, cur_ino, entry);
        let Some(mount) = crossing else {
            return Ok(path);
        };
        if mount.is_unmounting() {
            return Err(FsError::Busy);
        }
        if no_xdev {
            return Err(FsError::CrossDev);
        }
        if path.inode.is_dir()
            && !context.permits_dac_on_mount(
                &path.mount,
                &path.inode.dac_meta()?,
                false,
                false,
                true,
            )
        {
            return Err(FsError::PermDenied);
        }
        if clear_expire {
            mount.clear_expire_mark();
        }
        path = mount.root(view.epoch);
        entry = None;
    }
    Err(FsError::SymlinkLoop)
}

/// Lock wrapper allowing path resolution to hold `TOPOLOGY` + `MountTable::view`
/// for zero-overhead non-blocking walks while releasing BOTH spinlocks around
/// any userspace-blocking filesystem RPC (FUSE) to prevent deadlocks.
pub(crate) enum ViewLock<'a> {
    Borrowed(&'a MountView),
    /// Borrowed view that immediately rejects any userspace-blocking filesystem
    /// (`FUSE`, `virtiofs`, userspace-backed `OverlayFS`) with the given
    /// `FsError` before issuing any blocking lookup/getattr RPC.
    BorrowedRejectBlocking(&'a MountView, FsError),
    Releasable {
        table: &'a NamespaceMountTable,
        // Drop `view` strictly BEFORE `topo: ReadGuard` so `ReadGuard::drop()`
        // post-unlock namespace retirement handoff never executes while
        // `table.view` is still locked.
        view: Option<spin::RwLockReadGuard<'a, MountView>>,
        topo: Option<crate::topology::ReadGuard>,
        touched_blocking: bool,
        /// When `Some(err)`, any userspace-blocking filesystem (`FUSE`,
        /// `virtiofs`, userspace-backed `OverlayFS`) fails closed with `err`
        /// BEFORE releasing locks or issuing any RPC, while pure in-kernel
        /// magic-link FD lookups (`/proc/self/fd/N`, `/dev/fd/N`) still release
        /// topology/view locks cleanly to inspect the caller's FD table.
        reject_userspace_blocking: Option<FsError>,
        #[cfg(test)]
        parent_visits: usize,
    },
}

impl<'a> ViewLock<'a> {
    pub(crate) fn new_releasable(table: &'a NamespaceMountTable) -> Self {
        let topo = crate::topology::read();
        let view = table.view.read();
        Self::Releasable {
            table,
            topo: Some(topo),
            view: Some(view),
            touched_blocking: false,
            reject_userspace_blocking: None,
            #[cfg(test)]
            parent_visits: 0,
        }
    }

    pub(crate) fn new_releasable_reject_blocking(
        table: &'a NamespaceMountTable,
        reject_err: FsError,
    ) -> Self {
        let topo = crate::topology::read();
        let view = table.view.read();
        Self::Releasable {
            table,
            topo: Some(topo),
            view: Some(view),
            touched_blocking: false,
            reject_userspace_blocking: Some(reject_err),
            #[cfg(test)]
            parent_visits: 0,
        }
    }

    #[inline]
    pub(crate) fn touched_blocking(&self) -> bool {
        match self {
            Self::Borrowed(_) | Self::BorrowedRejectBlocking(_, _) => false,
            Self::Releasable {
                touched_blocking, ..
            } => *touched_blocking,
        }
    }

    #[inline]
    pub(crate) fn view(&self) -> &MountView {
        match self {
            Self::Borrowed(v) | Self::BorrowedRejectBlocking(v, _) => v,
            Self::Releasable { view, .. } => view
                .as_ref()
                .expect("ViewLock::view called while locks released"),
        }
    }

    #[inline]
    pub(crate) fn reject_blocking_if_borrowed(&self, blocking: bool) -> Result<(), FsError> {
        if !blocking {
            return Ok(());
        }
        match self {
            Self::Borrowed(_) => Err(FsError::Again),
            Self::BorrowedRejectBlocking(_, err)
            | Self::Releasable {
                reject_userspace_blocking: Some(err),
                ..
            } => Err(*err),
            Self::Releasable {
                reject_userspace_blocking: None,
                ..
            } => Ok(()),
        }
    }

    /// Reject immediately when this walk forbids userspace-blocking filesystems
    /// (both `BorrowedRejectBlocking` and `Releasable { reject_userspace_blocking: Some(_) }`),
    /// while leaving ordinary `Borrowed` / `Releasable` walks untouched.
    #[inline]
    pub(crate) fn reject_if_userspace_blocking_disallowed(
        &self,
        blocking: bool,
    ) -> Result<(), FsError> {
        if !blocking {
            return Ok(());
        }
        match self {
            Self::BorrowedRejectBlocking(_, err)
            | Self::Releasable {
                reject_userspace_blocking: Some(err),
                ..
            } => Err(*err),
            Self::Borrowed(_)
            | Self::Releasable {
                reject_userspace_blocking: None,
                ..
            } => Ok(()),
        }
    }

    #[inline]
    pub(crate) fn with_released_if<T>(
        &mut self,
        blocking: bool,
        f: impl FnOnce() -> Result<T, FsError>,
    ) -> Result<T, FsError> {
        if !blocking {
            return f();
        }
        match self {
            // Fail closed when a non-releasable topology/view lock encounters a
            // userspace-blocking filesystem (e.g., symlink swap or concurrent mount
            // TOCTOU), forcing the caller to retry on the releasable lock path.
            Self::Borrowed(_) => Err(FsError::Again),
            Self::BorrowedRejectBlocking(_, err)
            | Self::Releasable {
                reject_userspace_blocking: Some(err),
                ..
            } => Err(*err),
            Self::Releasable {
                table,
                topo,
                view,
                touched_blocking,
                reject_userspace_blocking: None,
                ..
            } => {
                *touched_blocking = true;
                *view = None;
                *topo = None;
                let res = f();
                *topo = Some(crate::topology::read());
                *view = Some(table.view.read());
                res
            }
        }
    }

    /// Release topology/view locks around a pure in-kernel magic-link FD table
    /// lookup (`/proc/self/fd/N`, `/dev/fd/N`) without treating it as a
    /// userspace-blocking filesystem RPC. Non-releasable views return `Again` so
    /// callers retry through a releasable lock (preserving any
    /// `reject_userspace_blocking` policy on the resolved target).
    #[inline]
    pub(crate) fn with_released_for_magic_fd<T>(
        &mut self,
        f: impl FnOnce() -> Result<T, FsError>,
    ) -> Result<T, FsError> {
        match self {
            Self::Borrowed(_) | Self::BorrowedRejectBlocking(_, _) => Err(FsError::Again),
            Self::Releasable {
                table,
                topo,
                view,
                touched_blocking,
                ..
            } => {
                *touched_blocking = true;
                *view = None;
                *topo = None;
                let res = f();
                *topo = Some(crate::topology::read());
                *view = Some(table.view.read());
                res
            }
        }
    }
}

fn cross_down_with_locks(
    mut path: ResolvedPath,
    mut entry: Option<(u64, &str)>,
    locks: &mut ViewLock<'_>,
    context: &OperationContext,
    no_xdev: bool,
    clear_expire: bool,
) -> Result<ResolvedPath, FsError> {
    let in_current_view = {
        let view = locks.view();
        view.mounts
            .get(&path.mount.id)
            .is_some_and(|m| Arc::ptr_eq(&m.state, &path.mount.state))
    };
    if in_current_view {
        for _ in 0..crate::mount_namespace::MAX_MOUNTS_PER_NS {
            let crossing_opt = {
                let view = locks.view();
                if view.mounts.len() <= 1 {
                    return Ok(path);
                }
                let bloom_valid = view.covered_bloom_count == view.mounts.len();
                let cur_ino = path.inode.ino();
                if bloom_valid && (view.covered_ino_bloom & (1u64 << (cur_ino & 63))) == 0 {
                    return Ok(path);
                }
                let cur_mount_id = path.mount.id;
                let cur_fs_id = path.inode.fs_id();
                view.find_crossing_mount(cur_mount_id, cur_fs_id, cur_ino, entry)
                    .cloned()
            };
            let Some(mount) = crossing_opt else {
                return Ok(path);
            };
            if mount.is_unmounting() {
                return Err(FsError::Busy);
            }
            if no_xdev {
                return Err(FsError::CrossDev);
            }
            if path.inode.is_dir() {
                let blocking = path.mount.fs.is_userspace_blocking();
                let dac = locks.with_released_if(blocking, || path.inode.dac_meta())?;
                if !context.permits_dac_on_mount(&path.mount, &dac, false, false, true) {
                    return Err(FsError::PermDenied);
                }
            }
            if mount.is_unmounting() {
                return Err(FsError::Busy);
            }
            if clear_expire {
                mount.clear_expire_mark();
            }
            let epoch = locks.view().epoch;
            path = mount.root(epoch);
            entry = None;
            locks.reject_blocking_if_borrowed(path.mount.fs.is_userspace_blocking())?;
        }
        return Err(FsError::SymlinkLoop);
    }
    // Cross-namespace retained directory FD: resolve mount crossings through the
    // owner namespace table while releasing BOTH `owner_view` and `locks`
    // around any userspace-blocking `dac_meta()` RPC.
    let owner_ns = path.mount.owner_ns_id();
    let cur_ns = locks.view().ns_id;
    if owner_ns != cur_ns && !path.mount.is_detached() {
        if let Some(owner_table) = path.mount.owner_table() {
            for _ in 0..crate::mount_namespace::MAX_MOUNTS_PER_NS {
                let crossing_opt = {
                    let owner_view = owner_table.view.read();
                    if !owner_view
                        .mounts
                        .get(&path.mount.id)
                        .is_some_and(|m| Arc::ptr_eq(&m.state, &path.mount.state))
                    {
                        return Ok(path);
                    }
                    if owner_view.mounts.len() <= 1 {
                        return Ok(path);
                    }
                    let bloom_valid = owner_view.covered_bloom_count == owner_view.mounts.len();
                    let cur_ino = path.inode.ino();
                    if bloom_valid && (owner_view.covered_ino_bloom & (1u64 << (cur_ino & 63))) == 0
                    {
                        return Ok(path);
                    }
                    let cur_mount_id = path.mount.id;
                    let cur_fs_id = path.inode.fs_id();
                    let found = owner_view
                        .find_crossing_mount(cur_mount_id, cur_fs_id, cur_ino, entry)
                        .map(|m| (m.clone(), owner_view.epoch));
                    found
                };
                let Some((mount, owner_epoch)) = crossing_opt else {
                    return Ok(path);
                };
                if mount.is_unmounting() {
                    return Err(FsError::Busy);
                }
                if no_xdev {
                    return Err(FsError::CrossDev);
                }
                if path.inode.is_dir() {
                    let blocking = path.mount.fs.is_userspace_blocking();
                    let dac = locks.with_released_if(blocking, || path.inode.dac_meta())?;
                    if !context.permits_dac_on_mount(&path.mount, &dac, false, false, true) {
                        return Err(FsError::PermDenied);
                    }
                }
                if mount.is_unmounting() {
                    return Err(FsError::Busy);
                }
                if clear_expire {
                    mount.clear_expire_mark();
                }
                path = mount.root(owner_epoch);
                entry = None;
                locks.reject_blocking_if_borrowed(path.mount.fs.is_userspace_blocking())?;
            }
            return Err(FsError::SymlinkLoop);
        }
    }
    Ok(path)
}

/// One budget for the starting cwd, bind root, confinement boundary and
/// the parent steps themselves. Symlink expansion does not renew it.
/// Only resolve_at_inner opts into restart, before it publishes a result.
struct ParentWork {
    remaining: usize,
    stable: bool,
    restartable: bool,
}

impl ParentWork {
    fn new(restartable: bool) -> Self {
        Self {
            remaining: if restartable {
                4 * MAX_ANCESTORS
            } else {
                usize::MAX
            },
            stable: true,
            restartable,
        }
    }

    fn same_chain(&self, from: &ResolvedPath, to: &ResolvedPath, locks: &ViewLock<'_>) -> bool {
        self.restartable
            && self.stable
            && !locks.touched_blocking()
            && !to.mount.is_detached()
            && Arc::ptr_eq(&from.mount, &to.mount)
    }

    fn visit(&mut self) -> Result<(), FsError> {
        self.remaining = self.remaining.checked_sub(1).ok_or(FsError::NameTooLong)?;
        if self.restartable && self.remaining % 64 == 0 && crate::topology::should_restart_walk() {
            return Err(FsError::Again);
        }
        Ok(())
    }
}

fn parent_with_locks_raw(
    work: &mut ParentWork,
    path: &ResolvedPath,
    boundary: &ResolvedPath,
    locks: &mut ViewLock<'_>,
    visible: bool,
    allow_deleted: bool,
    no_xdev: bool,
) -> Result<Option<(ResolvedPath, String, bool)>, FsError> {
    if path.same(boundary) && Arc::ptr_eq(&path.mount.state, &boundary.mount.state) {
        return Ok(None);
    }
    work.visit()?;
    #[cfg(test)]
    if let ViewLock::Releasable { parent_visits, .. } = locks {
        *parent_visits += 1;
    }
    let mut path = locks.view().canonical_same_mount(path)?;
    for _ in 0..crate::mount_namespace::MAX_MOUNTS_PER_NS {
        if path.inode.ino() != path.mount.root_inode().ino() {
            break;
        }
        if path.mount.is_detached() {
            return Ok(None);
        }
        let Some(edge) = path.mount.parent.as_ref() else {
            return Ok(None);
        };
        if no_xdev {
            return Err(FsError::CrossDev);
        }
        work.visit()?;
        let view = locks.view();
        if visible
            && !view
                .mounts
                .get(&path.mount.id)
                .is_some_and(|m| Arc::ptr_eq(&m.state, &path.mount.state))
        {
            return Err(FsError::NotFound);
        }
        let covered = path.mount.covered.as_ref().ok_or(FsError::Invalid)?.clone();
        let next = ResolvedPath {
            mount: edge.target().clone(),
            inode: covered,
            epoch: view.epoch,
        };
        path = view.canonical_same_mount(&next)?;
        if path.same(boundary) && Arc::ptr_eq(&path.mount.state, &boundary.mount.state) {
            return Ok(Some((path, String::new(), true)));
        }
    }
    if path.inode.ino() == path.mount.root_inode().ino() {
        return Err(FsError::SymlinkLoop);
    }
    if work.restartable && !is_static_topology_fs(&path.mount.fs) {
        work.stable = false;
    }
    let blocking = path.mount.fs.is_userspace_blocking();
    let Some(observed) =
        locks.with_released_if(blocking, || path.mount.fs.directory_parent(&path.inode))?
    else {
        return Ok(None);
    };
    if visible && !allow_deleted && !observed.attached {
        return Err(FsError::NotFound);
    }
    let epoch = locks.view().epoch;
    Ok(Some((
        ResolvedPath {
            mount: path.mount,
            inode: observed.inode,
            epoch,
        },
        observed.name,
        observed.attached,
    )))
}

pub(crate) fn parent_with_locks(
    path: &ResolvedPath,
    boundary: &ResolvedPath,
    locks: &mut ViewLock<'_>,
    visible: bool,
    no_xdev: bool,
) -> Result<Option<(ResolvedPath, String, bool)>, FsError> {
    let mut work = ParentWork::new(false);
    let Some((up, name, attached)) =
        parent_with_locks_raw(&mut work, path, boundary, locks, visible, false, no_xdev)?
    else {
        return Ok(None);
    };
    check_bind_parent(&mut work, path, &up, locks)?;
    Ok(Some((up, name, attached)))
}

fn check_bind_parent(
    work: &mut ParentWork,
    path: &ResolvedPath,
    up: &ResolvedPath,
    locks: &mut ViewLock<'_>,
) -> Result<(), FsError> {
    // Enforce Linux `path_connected()` for subtree bind mounts: if `up` stayed
    // on a bind mount whose root is a strict subdirectory of its underlying FS,
    // verify `up` is still connected beneath `up.mount.root` so a concurrent
    // rename outside the bind subtree cannot let `..` escape to the host root.
    if up.mount.id == path.mount.id && up.mount.root_inode().ino() != up.mount.fs.root_inode().ino()
    {
        let mount_root = up.mount.root(locks.view().epoch);
        if !is_beneath_counted(work, up, &mount_root, locks, false)? {
            return Err(FsError::NotFound);
        }
    }
    Ok(())
}

/// Bounded forward BFS checking whether directory `dir` is reachable beneath
/// `mount_root` on `fs`. Used as a fallback on both full-filesystem mounts and
/// subtree bind mounts when `directory_parent()` returns `Ok(None)`,
/// `Err(FsError::NotSupported)`, or `Err(FsError::NotFound)` (such as FUSE,
/// DevFs, or test wrappers without `..` metadata). Returns `Err(FsError::Again)`
/// if the bounded directory budget is exhausted without reaching `dir`.
fn is_dir_reachable_from_root_unlocked(
    fs: &Arc<dyn FileSystem>,
    mount_root: &Arc<dyn Inode>,
    dir: &Arc<dyn Inode>,
) -> Result<bool, FsError> {
    const DEFAULT_MAX_SCAN_DIRS: usize = 512;
    #[cfg(test)]
    let max_scan_dirs = {
        let override_limit = TEST_PARENT_SEARCH_MAX_DIRS.load(Ordering::Acquire);
        if override_limit > 0 {
            override_limit
        } else {
            DEFAULT_MAX_SCAN_DIRS
        }
    };
    #[cfg(not(test))]
    let max_scan_dirs = DEFAULT_MAX_SCAN_DIRS;

    let target_fs_id = dir.fs_id();
    let target_ino = dir.ino();
    if !mount_root.is_dir() || mount_root.fs_id() != target_fs_id {
        return Ok(false);
    }
    if mount_root.ino() == target_ino {
        return Ok(true);
    }
    let blocking = fs.is_userspace_blocking();
    let mut queue: mm::AdmittedVec<Arc<dyn Inode>> = mm::AdmittedVec::new(mm::HeapClass::Vfs);
    let mut visited: mm::AdmittedSet<u64> = mm::AdmittedSet::new(mm::HeapClass::Vfs);
    visited
        .try_insert(mount_root.ino())
        .map_err(|_| FsError::NoMem)?;
    queue
        .try_push(Arc::clone(mount_root))
        .map_err(|_| FsError::NoMem)?;
    let mut cursor = 0usize;
    let mut hit_limit = false;
    while cursor < queue.len() {
        let cur = Arc::clone(&queue.as_slice()[cursor]);
        cursor += 1;
        let scan_dir = match cur.open_dir_scan(&cur) {
            Ok(d) => d,
            Err(FsError::NotFound | FsError::NotDir) => continue,
            Err(err) => return Err(err),
        };
        let mut offset = 0usize;
        let mut cycle = crate::traits::OpaqueCookieCycleDetector::new();
        loop {
            match scan_dir.readdir(offset) {
                Ok(Some((next_off, entry))) => {
                    if !cycle.step(offset, next_off) {
                        hit_limit = true;
                        break;
                    }
                    offset = next_off;
                    if entry.name == "." || entry.name == ".." {
                        continue;
                    }
                    let maybe_dir = blocking
                        || entry.file_type == crate::types::FileType::Directory
                        || entry.ino == target_ino
                        || entry.ino == 0
                        || entry.ino == u64::MAX;
                    if !maybe_dir {
                        continue;
                    }
                    match fs.lookup(&cur, &entry.name) {
                        Ok(resolved) => {
                            if resolved.fs_id() == target_fs_id && resolved.ino() == target_ino {
                                return Ok(true);
                            }
                            if resolved.is_dir()
                                && resolved.fs_id() == target_fs_id
                                && !visited.contains(&resolved.ino())
                            {
                                if queue.len() < max_scan_dirs {
                                    visited
                                        .try_insert(resolved.ino())
                                        .map_err(|_| FsError::NoMem)?;
                                    queue.try_push(resolved).map_err(|_| FsError::NoMem)?;
                                } else {
                                    hit_limit = true;
                                }
                            }
                        }
                        Err(FsError::NotFound) => continue,
                        Err(err) => return Err(err),
                    }
                }
                Ok(None) => break,
                Err(FsError::NotFound | FsError::NotDir) => break,
                Err(err) => return Err(err),
            }
        }
    }
    if hit_limit {
        Err(FsError::Again)
    } else {
        Ok(false)
    }
}

/// Verify that directory `dir` remains connected beneath `mount_root` on `fs`
/// without holding topology/view locks (safe for blocking filesystems when
/// called outside spinlocks, or for non-blocking filesystems under locks).
///
/// - For full-filesystem mounts (`mount_root == fs.root`), checks
///   `is_inode_unlinked(dir)`, `stat().nlink > 0` (accepting
///   `Err(FsError::NotSupported)`), and `DirectoryParent::attached` when
///   `directory_parent()` returns `Ok(Some(_))`; when `directory_parent()`
///   returns `Ok(None)`, `Err(FsError::NotSupported)`, or `Err(FsError::NotFound)`,
///   falls back to bounded forward reachability from `mount_root` (returning
///   `Err(FsError::Again)` if the scan budget is exhausted).
/// - For subtree bind mounts (`mount_root != fs.root`), walks `..` up to
///   `MAX_ANCESTORS` via `fs.directory_parent()` (requiring `attached == true`)
///   so unlinked directories and host-side renames escaping the bind subtree are
///   rejected; when `directory_parent()` returns `Ok(None)`,
///   `Err(FsError::NotSupported)`, or `Err(FsError::NotFound)`, falls back to
///   bounded forward reachability from `mount_root` (returning
///   `Err(FsError::Again)` if the walk or scan budget is exhausted).
pub(crate) fn is_dir_beneath_root_unlocked(
    fs: &Arc<dyn FileSystem>,
    mount_root: &Arc<dyn Inode>,
    dir: &Arc<dyn Inode>,
) -> Result<bool, FsError> {
    let mount_root_ino = mount_root.ino();
    if !dir.is_dir() || dir.fs_id() != fs.fs_id() || mount_root.fs_id() != fs.fs_id() {
        return Ok(false);
    }
    if dir.ino() == mount_root_ino {
        return Ok(true);
    }
    if fs.is_inode_unlinked(dir) {
        return Ok(false);
    }
    match dir.stat() {
        Ok(st) if st.nlink == 0 => return Ok(false),
        Ok(_) | Err(FsError::NotSupported) => {}
        Err(FsError::NotFound) => return Ok(false),
        Err(err) => return Err(err),
    }
    let fs_root_ino = fs.root_inode().ino();
    if mount_root_ino == fs_root_ino {
        return match fs.directory_parent(dir) {
            Ok(Some(parent)) => Ok(parent.attached),
            Ok(None) | Err(FsError::NotSupported | FsError::NotFound) => {
                is_dir_reachable_from_root_unlocked(fs, mount_root, dir)
            }
            Err(FsError::NotDir) => Ok(false),
            Err(err) => Err(err),
        };
    }
    let mut cur = Arc::clone(dir);
    for _ in 0..MAX_ANCESTORS {
        match fs.directory_parent(&cur) {
            Ok(Some(parent)) => {
                if !parent.attached || parent.inode.fs_id() != fs.fs_id() {
                    return Ok(false);
                }
                if parent.inode.ino() == mount_root_ino {
                    return Ok(true);
                }
                if parent.inode.ino() == fs_root_ino || parent.inode.ino() == cur.ino() {
                    return Ok(false);
                }
                cur = parent.inode;
            }
            Ok(None) | Err(FsError::NotSupported | FsError::NotFound) => {
                return is_dir_reachable_from_root_unlocked(fs, mount_root, dir);
            }
            Err(FsError::NotDir) => return Ok(false),
            Err(err) => return Err(err),
        }
    }
    Err(FsError::Again)
}

/// Verify that directory `dir` remains connected beneath `mount`'s root inode.
///
/// Releases `locks` around blocking filesystem calls via `with_released_if`.
/// For both full-filesystem mounts and subtree bind mounts, checks
/// `is_inode_unlinked()`, `stat().nlink > 0` (accepting
/// `Err(FsError::NotSupported)`), and `directory_parent()`, falling back to
/// bounded forward reachability from `mount.root` whenever `directory_parent()`
/// returns `Ok(None)`, `Err(FsError::NotSupported)`, or `Err(FsError::NotFound)`
/// (returning `Err(FsError::Again)` if the bounded budget is exhausted).
pub(crate) fn is_inode_beneath_mount_root_locks(
    mount: &Arc<Mount>,
    dir: &Arc<dyn Inode>,
    locks: &mut ViewLock<'_>,
) -> Result<bool, FsError> {
    let mount_root = mount.root_inode();
    let blocking = mount.fs.is_userspace_blocking();
    locks.with_released_if(blocking, || {
        is_dir_beneath_root_unlocked(&mount.fs, &mount_root, dir)
    })
}

fn cross_down(
    path: ResolvedPath,
    entry: Option<(u64, &str)>,
    view: &MountView,
    context: &OperationContext,
    no_xdev: bool,
    clear_expire: bool,
) -> Result<ResolvedPath, FsError> {
    if view
        .mounts
        .get(&path.mount.id)
        .is_some_and(|m| Arc::ptr_eq(&m.state, &path.mount.state))
    {
        return cross_down_in_view(path, entry, view, context, no_xdev, clear_expire);
    }
    // Cross-namespace retained directory FD (e.g., opened on `/` before
    // `unshare(CLONE_NEWNS)`): resolve crossings through the mount tree
    // associated with the retained descriptor so submounts like `/proc`
    // remain reachable through that FD even if the child namespace differs.
    let owner_ns = path.mount.owner_ns_id();
    if owner_ns != view.ns_id && !path.mount.is_detached() {
        if let Some(owner_table) = path.mount.owner_table() {
            let owner_view = owner_table.view.read();
            if owner_view
                .mounts
                .get(&path.mount.id)
                .is_some_and(|m| Arc::ptr_eq(&m.state, &path.mount.state))
            {
                return cross_down_in_view(
                    path,
                    entry,
                    &owner_view,
                    context,
                    no_xdev,
                    clear_expire,
                );
            }
        }
    }
    Ok(path)
}

/// Return current parent/name, including the *covered object's current* ancestry
/// at a mount root. Retained detached parents are usable for `..`, but getcwd
/// demands every edge be attached and visible in the pinned namespace view.
pub(crate) fn parent(
    path: &ResolvedPath,
    boundary: &ResolvedPath,
    view: &MountView,
    visible: bool,
    no_xdev: bool,
) -> Result<Option<(ResolvedPath, String, bool)>, FsError> {
    if path.same(boundary) && Arc::ptr_eq(&path.mount.state, &boundary.mount.state) {
        return Ok(None);
    }
    let mut path = view.canonical_same_mount(path)?;
    // Climb through any number of stacked mount roots (e.g. a fresh procfs
    // mounted over an inherited `/proc`) before querying the underlying
    // directory's parent entry.
    for _ in 0..crate::mount_namespace::MAX_MOUNTS_PER_NS {
        if path.inode.ino() != path.mount.root_inode().ino() {
            break;
        }
        // Lazy unmount (`MNT_DETACH`) disconnects the mount's parent edge so
        // `..` from a retained descriptor stays at the detached mount root.
        if path.mount.is_detached() {
            return Ok(None);
        }
        let Some(edge) = path.mount.parent.as_ref() else {
            return Ok(None);
        };
        if no_xdev {
            return Err(FsError::CrossDev);
        }
        if visible
            && !view
                .mounts
                .get(&path.mount.id)
                .is_some_and(|m| Arc::ptr_eq(&m.state, &path.mount.state))
        {
            return Err(FsError::NotFound);
        }
        let covered = path.mount.covered.as_ref().ok_or(FsError::Invalid)?.clone();
        path = ResolvedPath {
            mount: edge.target().clone(),
            inode: covered,
            epoch: view.epoch,
        };
        path = view.canonical_same_mount(&path)?;
        if path.same(boundary) && Arc::ptr_eq(&path.mount.state, &boundary.mount.state) {
            return Ok(Some((path, String::new(), true)));
        }
    }
    if path.inode.ino() == path.mount.root_inode().ino() {
        return Err(FsError::SymlinkLoop);
    }
    let Some(observed) = path.mount.fs.directory_parent(&path.inode)? else {
        return Ok(None);
    };
    if visible && !observed.attached {
        return Err(FsError::NotFound);
    }
    Ok(Some((
        ResolvedPath {
            mount: path.mount,
            inode: observed.inode,
            epoch: view.epoch,
        },
        observed.name,
        observed.attached,
    )))
}

/// Walk up through stacked non-directory (single-file) bind mounts starting at
/// `mount`, returning the bottom-most single-file bind mount whose parent in
/// `view.mounts` is a directory mount (or `None` if detached, missing, or cyclic).
pub(crate) fn base_single_file_bind_mount(
    view: &MountView,
    mount: &Arc<Mount>,
) -> Option<Arc<Mount>> {
    if mount.root_inode().is_dir() || mount.is_detached() {
        return None;
    }
    let mut cur = view
        .mounts
        .get(&mount.id)
        .filter(|m| Arc::ptr_eq(&m.state, &mount.state))
        .cloned()?;
    for _ in 0..crate::mount_namespace::MAX_MOUNTS_PER_NS {
        let parent = view.mounts.get(&cur.parent_id)?;
        if parent.is_detached() {
            return None;
        }
        if parent.root_inode().is_dir() {
            return Some(cur);
        }
        cur = parent.clone();
    }
    None
}

/// Like [`base_single_file_bind_mount`], falling back to `mount.owner_table()`
/// when `mount` belongs to a different mount namespace than `view` (e.g. a
/// retained `O_PATH` descriptor reopened across mount namespaces).
pub(crate) fn base_single_file_bind_mount_with_parent(
    view: &MountView,
    mount: &Arc<Mount>,
) -> Option<(Arc<Mount>, Arc<Mount>)> {
    if let Some(base_bm) = base_single_file_bind_mount(view, mount) {
        let parent_mount = view.mounts.get(&base_bm.parent_id)?.clone();
        return Some((base_bm, parent_mount));
    }
    if mount.owner_ns_id() != view.ns_id && !mount.is_detached() {
        if let Some(owner_table) = mount.owner_table() {
            let owner_view = owner_table.view.read();
            let base_bm = base_single_file_bind_mount(&owner_view, mount)?;
            let parent_mount = owner_view.mounts.get(&base_bm.parent_id)?.clone();
            return Some((base_bm, parent_mount));
        }
    }
    None
}

/// Revalidate under the held VFS topology lock that `parent_dir` still contains a
/// directory entry resolving to `child` (preventing stale pre-rename parent grants
/// in Landlock when reopening a regular file through an existing fd).
pub(crate) fn parent_still_contains_child(
    mount: &Arc<Mount>,
    parent_dir: &Arc<dyn Inode>,
    child: &Arc<dyn Inode>,
) -> bool {
    if child.is_dir() {
        return true;
    }
    if mount.fs.is_userspace_blocking() || !parent_dir.is_dir() {
        return false;
    }
    let child_fs_id = child.fs_id();
    let child_ino = child.ino();
    if parent_dir.fs_id() != child_fs_id {
        return false;
    }
    if let Some(found) = parent_dir.contains_child_ino(child_ino) {
        return found;
    }
    let Ok(scan_dir) = parent_dir.open_dir_scan(parent_dir) else {
        return false;
    };
    let mut offset = 0usize;
    let mut cycle = crate::traits::OpaqueCookieCycleDetector::new();
    loop {
        match scan_dir.readdir(offset) {
            Ok(Some((next_off, entry))) => {
                if !cycle.step(offset, next_off) {
                    break;
                }
                offset = next_off;
                if entry.name == "." || entry.name == ".." {
                    continue;
                }
                if entry.ino == child_ino {
                    if let Ok(resolved) = mount.fs.lookup(parent_dir, &entry.name) {
                        if resolved.fs_id() == child_fs_id && resolved.ino() == child_ino {
                            return true;
                        }
                    }
                }
            }
            _ => break,
        }
    }
    false
}

/// Find a verified directory entry name (excluding `.` and `..`) in `parent_dir`
/// that resolves to `child`. Propagates operational errors (`NoMem`, `Io`,
/// `PermDenied`) and returns `Ok(None)` for blocking filesystems, cycles, or
/// when no matching entry exists.
pub(crate) fn find_child_leaf_in_parent(
    mount: &Arc<Mount>,
    parent_dir: &Arc<dyn Inode>,
    child: &Arc<dyn Inode>,
) -> Result<Option<crate::traits::PinnedLeafName>, FsError> {
    if mount.fs.is_userspace_blocking() {
        return Ok(None);
    }
    find_child_leaf_in_parent_unlocked(mount, parent_dir, child)
}

/// Find a verified directory entry name (excluding `.` and `..`) in `parent_dir`
/// that resolves to `child`, permitting blocking filesystems when the caller has
/// already released all VFS topology/mount locks.
pub(crate) fn find_child_leaf_in_parent_unlocked(
    mount: &Arc<Mount>,
    parent_dir: &Arc<dyn Inode>,
    child: &Arc<dyn Inode>,
) -> Result<Option<crate::traits::PinnedLeafName>, FsError> {
    if !parent_dir.is_dir() {
        return Ok(None);
    }
    let child_fs_id = child.fs_id();
    let child_ino = child.ino();
    if parent_dir.fs_id() != child_fs_id {
        return Ok(None);
    }
    let blocking = mount.fs.is_userspace_blocking();
    let scan_dir = match parent_dir.open_dir_scan(parent_dir) {
        Ok(dir) => dir,
        Err(err @ (FsError::NoMem | FsError::Io | FsError::PermDenied)) => return Err(err),
        Err(_) => return Ok(None),
    };
    let mut offset = 0usize;
    let mut cycle = crate::traits::OpaqueCookieCycleDetector::new();
    loop {
        match scan_dir.readdir(offset) {
            Ok(Some((next_off, entry))) => {
                if !cycle.step(offset, next_off) {
                    return Ok(None);
                }
                offset = next_off;
                if entry.name == "." || entry.name == ".." {
                    continue;
                }
                if blocking || entry.ino == child_ino || entry.ino == 0 || entry.ino == u64::MAX {
                    match mount.fs.lookup(parent_dir, &entry.name) {
                        Ok(resolved) => {
                            if resolved.fs_id() == child_fs_id && resolved.ino() == child_ino {
                                return Ok(crate::traits::PinnedLeafName::from_path(&entry.name));
                            }
                        }
                        Err(err @ (FsError::NoMem | FsError::Io | FsError::PermDenied)) => {
                            return Err(err);
                        }
                        Err(FsError::NotFound) => continue,
                        Err(_) => return Ok(None),
                    }
                }
            }
            Ok(None) => return Ok(None),
            Err(err @ (FsError::NoMem | FsError::Io | FsError::PermDenied)) => return Err(err),
            Err(_) => return Ok(None),
        }
    }
}

/// Outcome of recovering the covered `(parent_dir, leaf)` identity for a
/// non-directory empty-path mount destination.
pub(crate) enum ParentLeafSearch {
    Found(Arc<dyn Inode>, crate::traits::PinnedLeafName),
    /// Destination inode is not linked anywhere in the searched scope (e.g., unlinked FD).
    NotFound,
    /// Destination inode has multiple hard links without a verified pinned `(parent, leaf)`.
    Ambiguous,
    /// Bounded directory search exhausted its directory budget before finding
    /// the destination or before proving a single match is unique (for example,
    /// when `stat()` cannot confirm `nlink == 1` or on a blocking filesystem).
    LimitExceeded,
}

#[cfg(test)]
pub(crate) static TEST_PARENT_SEARCH_MAX_DIRS: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Scan `parent_dir` for a unique verified directory entry resolving to `child`.
/// Distinguishes a single unambiguous match from `NotFound` and `Ambiguous`
/// (multiple hard links to `child` inside `parent_dir`), propagating operational
/// errors such as `Interrupted`, `Again`, `Io`, `NoMem`, and `PermDenied`.
pub(crate) fn find_unique_child_leaf_in_parent_unlocked(
    mount: &Arc<Mount>,
    parent_dir: &Arc<dyn Inode>,
    child: &Arc<dyn Inode>,
) -> Result<ParentLeafSearch, FsError> {
    if !parent_dir.is_dir() {
        return Ok(ParentLeafSearch::NotFound);
    }
    let child_fs_id = child.fs_id();
    let child_ino = child.ino();
    if parent_dir.fs_id() != child_fs_id {
        return Ok(ParentLeafSearch::NotFound);
    }
    let blocking = mount.fs.is_userspace_blocking();
    let scan_dir = match parent_dir.open_dir_scan(parent_dir) {
        Ok(dir) => dir,
        Err(FsError::NotFound | FsError::NotDir) => return Ok(ParentLeafSearch::NotFound),
        Err(err) => return Err(err),
    };
    let mut offset = 0usize;
    let mut cycle = crate::traits::OpaqueCookieCycleDetector::new();
    let mut found: Option<crate::traits::PinnedLeafName> = None;
    loop {
        match scan_dir.readdir(offset) {
            Ok(Some((next_off, entry))) => {
                if !cycle.step(offset, next_off) {
                    return Ok(ParentLeafSearch::LimitExceeded);
                }
                offset = next_off;
                if entry.name == "." || entry.name == ".." {
                    continue;
                }
                if blocking || entry.ino == child_ino || entry.ino == 0 || entry.ino == u64::MAX {
                    match mount.fs.lookup(parent_dir, &entry.name) {
                        Ok(resolved) => {
                            if resolved.fs_id() == child_fs_id && resolved.ino() == child_ino {
                                let Some(leaf) =
                                    crate::traits::PinnedLeafName::from_path(&entry.name)
                                else {
                                    return Ok(ParentLeafSearch::LimitExceeded);
                                };
                                if found.is_some() {
                                    return Ok(ParentLeafSearch::Ambiguous);
                                }
                                found = Some(leaf);
                            }
                        }
                        Err(FsError::NotFound) => continue,
                        Err(err) => return Err(err),
                    }
                }
            }
            Ok(None) => {
                return Ok(match found {
                    Some(leaf) => ParentLeafSearch::Found(Arc::clone(parent_dir), leaf),
                    None => ParentLeafSearch::NotFound,
                });
            }
            Err(FsError::NotFound | FsError::NotDir) => return Ok(ParentLeafSearch::NotFound),
            Err(err) => return Err(err),
        }
    }
}

/// Recover a unique verified `(parent_dir, leaf)` for non-directory `child`
/// beneath `root` on `fs` when a single-file destination lacks a verified
/// single-link proof (e.g., `O_RDONLY` FD without saved parent or a filesystem
/// whose `stat()` returns `NotSupported`).
///
/// Rejects unlinked inodes (`NotFound`), multi-hard-link inodes (`Ambiguous`),
/// and search-budget exhaustion (`LimitExceeded`), and propagates operational
/// errors (`Interrupted`, `Again`, `Io`, `NoMem`, `PermDenied`, etc.).
/// Early-returns on the first match ONLY when `stat()` explicitly confirmed
/// `nlink == 1` on a non-blocking filesystem; otherwise scans the full bounded
/// tree to prove uniqueness.
pub(crate) fn find_parent_and_leaf_in_root_unlocked(
    fs: &Arc<dyn FileSystem>,
    root: &Arc<dyn Inode>,
    child: &Arc<dyn Inode>,
) -> Result<ParentLeafSearch, FsError> {
    if child.is_dir() {
        return Ok(ParentLeafSearch::NotFound);
    }
    let child_fs_id = child.fs_id();
    let child_ino = child.ino();
    if !root.is_dir() || root.fs_id() != child_fs_id {
        return Ok(ParentLeafSearch::NotFound);
    }
    let verified_single_link = match child.stat() {
        Ok(st) => {
            if st.nlink == 0 {
                return Ok(ParentLeafSearch::NotFound);
            }
            if st.nlink > 1 {
                return Ok(ParentLeafSearch::Ambiguous);
            }
            true
        }
        Err(FsError::NotFound) => return Ok(ParentLeafSearch::NotFound),
        Err(FsError::NotSupported) => false,
        Err(err) => return Err(err),
    };
    const DEFAULT_MAX_SCAN_DIRS: usize = 512;
    #[cfg(test)]
    let max_scan_dirs = {
        let override_limit = TEST_PARENT_SEARCH_MAX_DIRS.load(Ordering::Acquire);
        if override_limit > 0 {
            override_limit
        } else {
            DEFAULT_MAX_SCAN_DIRS
        }
    };
    #[cfg(not(test))]
    let max_scan_dirs = DEFAULT_MAX_SCAN_DIRS;

    let blocking = fs.is_userspace_blocking();
    let mut queue: mm::AdmittedVec<Arc<dyn Inode>> = mm::AdmittedVec::new(mm::HeapClass::Vfs);
    let mut visited: mm::AdmittedSet<u64> = mm::AdmittedSet::new(mm::HeapClass::Vfs);
    visited.try_insert(root.ino()).map_err(|_| FsError::NoMem)?;
    queue
        .try_push(Arc::clone(root))
        .map_err(|_| FsError::NoMem)?;
    let mut cursor = 0usize;
    let mut hit_limit = false;
    let mut found: Option<(Arc<dyn Inode>, crate::traits::PinnedLeafName)> = None;
    while cursor < queue.len() {
        let dir = Arc::clone(&queue.as_slice()[cursor]);
        cursor += 1;
        let scan_dir = match dir.open_dir_scan(&dir) {
            Ok(d) => d,
            Err(FsError::NotFound | FsError::NotDir) => continue,
            Err(err) => return Err(err),
        };
        let mut offset = 0usize;
        let mut cycle = crate::traits::OpaqueCookieCycleDetector::new();
        loop {
            match scan_dir.readdir(offset) {
                Ok(Some((next_off, entry))) => {
                    if !cycle.step(offset, next_off) {
                        hit_limit = true;
                        break;
                    }
                    offset = next_off;
                    if entry.name == "." || entry.name == ".." {
                        continue;
                    }
                    let maybe_child = blocking
                        || entry.ino == child_ino
                        || entry.ino == 0
                        || entry.ino == u64::MAX;
                    let maybe_dir = blocking
                        || entry.file_type == crate::types::FileType::Directory
                        || entry.ino == 0
                        || entry.ino == u64::MAX;
                    if !maybe_child && !maybe_dir {
                        continue;
                    }
                    match fs.lookup(&dir, &entry.name) {
                        Ok(resolved) => {
                            if resolved.fs_id() == child_fs_id && resolved.ino() == child_ino {
                                let Some(leaf) =
                                    crate::traits::PinnedLeafName::from_path(&entry.name)
                                else {
                                    return Ok(ParentLeafSearch::LimitExceeded);
                                };
                                if found.is_some() {
                                    return Ok(ParentLeafSearch::Ambiguous);
                                }
                                found = Some((Arc::clone(&dir), leaf));
                                // Only early-return when `stat()` explicitly
                                // verified `nlink == 1` on a non-blocking FS.
                                if verified_single_link && !blocking {
                                    let (p, l) = found.take().unwrap();
                                    return Ok(ParentLeafSearch::Found(p, l));
                                }
                            } else if resolved.is_dir()
                                && resolved.fs_id() == child_fs_id
                                && !visited.contains(&resolved.ino())
                            {
                                if queue.len() < max_scan_dirs {
                                    visited
                                        .try_insert(resolved.ino())
                                        .map_err(|_| FsError::NoMem)?;
                                    queue.try_push(resolved).map_err(|_| FsError::NoMem)?;
                                } else {
                                    hit_limit = true;
                                }
                            }
                        }
                        Err(FsError::NotFound) => continue,
                        Err(err) => return Err(err),
                    }
                }
                Ok(None) => break,
                Err(FsError::NotFound | FsError::NotDir) => break,
                Err(err) => return Err(err),
            }
        }
    }
    if hit_limit && !verified_single_link {
        Ok(ParentLeafSearch::LimitExceeded)
    } else if let Some((dir, leaf)) = found {
        Ok(ParentLeafSearch::Found(dir, leaf))
    } else if hit_limit {
        Ok(ParentLeafSearch::LimitExceeded)
    } else {
        Ok(ParentLeafSearch::NotFound)
    }
}

/// Convenience wrapper around [`find_parent_and_leaf_in_root_unlocked`] for a
/// mounted [`Mount`].
pub(crate) fn find_parent_and_leaf_in_mount_unlocked(
    mount: &Arc<Mount>,
    child: &Arc<dyn Inode>,
) -> Result<ParentLeafSearch, FsError> {
    let root = mount.root_inode();
    find_parent_and_leaf_in_root_unlocked(&mount.fs, &root, child)
}

/// Locate the exact tracked directory `(target_parent_ino, target_leaf)` inside
/// `mount` resolving to `child`, used after a cross-directory rename of an
/// `O_PATH` file handle so recovery never retargets an unrelated hardlink.
pub(crate) fn find_tracked_parent_and_leaf_in_mount_unlocked(
    mount: &Arc<Mount>,
    target_parent_ino: u64,
    target_leaf: &crate::traits::PinnedLeafName,
    child: &Arc<dyn Inode>,
) -> Result<ParentLeafSearch, FsError> {
    let Some(leaf_str) = target_leaf.as_str() else {
        return Ok(ParentLeafSearch::NotFound);
    };
    let root = mount.root_inode();
    if !root.is_dir() {
        return Ok(ParentLeafSearch::NotFound);
    }
    let child_fs_id = child.fs_id();
    let child_ino = child.ino();
    let max_scan_dirs: usize = 512;
    let mut visited: mm::AdmittedSet<u64> = mm::AdmittedSet::new(HeapClass::Vfs);
    let mut queue: mm::AdmittedVec<Arc<dyn Inode>> = mm::AdmittedVec::new(HeapClass::Vfs);
    visited.try_insert(root.ino()).map_err(|_| FsError::NoMem)?;
    queue.try_push(root).map_err(|_| FsError::NoMem)?;
    let mut q_idx = 0usize;
    let mut hit_limit = false;
    while q_idx < queue.len() {
        let dir = Arc::clone(&queue.as_slice()[q_idx]);
        q_idx += 1;
        if dir.ino() == target_parent_ino {
            match mount.fs.lookup(&dir, leaf_str) {
                Ok(cur) if cur.fs_id() == child_fs_id && cur.ino() == child_ino => {
                    return Ok(ParentLeafSearch::Found(dir, *target_leaf));
                }
                Ok(_) | Err(FsError::NotFound | FsError::NotDir) => {
                    return Ok(ParentLeafSearch::NotFound);
                }
                Err(err) => return Err(err),
            }
        }
        let scan_dir = match dir.open_dir_scan(&dir) {
            Ok(d) => d,
            Err(FsError::NotFound | FsError::NotDir) => continue,
            Err(err) => return Err(err),
        };
        let mut offset = 0usize;
        let mut cycle = crate::traits::OpaqueCookieCycleDetector::new();
        let mut dir_entries_scanned = 0usize;
        loop {
            if dir_entries_scanned >= 4096 {
                hit_limit = true;
                break;
            }
            dir_entries_scanned += 1;
            match scan_dir.readdir(offset) {
                Ok(Some((next_off, entry))) => {
                    if !cycle.step(offset, next_off) {
                        hit_limit = true;
                        break;
                    }
                    offset = next_off;
                    if entry.name == "." || entry.name == ".." {
                        continue;
                    }
                    match mount.fs.lookup(&dir, &entry.name) {
                        Ok(resolved) => {
                            if resolved.is_dir()
                                && resolved.fs_id() == child_fs_id
                                && !visited.contains(&resolved.ino())
                            {
                                if queue.len() < max_scan_dirs {
                                    visited
                                        .try_insert(resolved.ino())
                                        .map_err(|_| FsError::NoMem)?;
                                    queue.try_push(resolved).map_err(|_| FsError::NoMem)?;
                                } else {
                                    hit_limit = true;
                                }
                            }
                        }
                        Err(FsError::NotFound) => continue,
                        Err(err) => return Err(err),
                    }
                }
                Ok(None) => break,
                Err(FsError::NotFound | FsError::NotDir) => break,
                Err(err) => return Err(err),
            }
        }
    }
    if hit_limit {
        Ok(ParentLeafSearch::LimitExceeded)
    } else {
        Ok(ParentLeafSearch::NotFound)
    }
}

pub(crate) fn walk_landlock_ancestors(
    target: &ResolvedPath,
    target_parent: Option<&ResolvedPath>,
    view: &MountView,
    eval: &mut kernel_core::syscall::LandlockFsEvaluator<'_>,
) {
    walk_landlock_ancestors_until(target, target_parent, view, eval, 0);
}

/// Walk the Landlock ancestor chain from `target` up through mounts and parent
/// directories, stopping early as soon as `stop_when_access != 0` is granted in
/// every active layer.
pub(crate) fn walk_landlock_ancestors_until(
    target: &ResolvedPath,
    target_parent: Option<&ResolvedPath>,
    view: &MountView,
    eval: &mut kernel_core::syscall::LandlockFsEvaluator<'_>,
    stop_when_access: u64,
) {
    let mut last_seen = (
        target.inode.fs_id(),
        target.inode.ino(),
        target.inode.landlock_generation(),
    );
    if let Some(gen) = last_seen.2 {
        eval.visit_ancestor(last_seen.0, last_seen.1, gen);
        if stop_when_access != 0 && eval.permits(stop_when_access) {
            return;
        }
    }

    let mut cur = if target.inode.is_dir() {
        match view.canonical_same_mount(target) {
            Ok(c) => c,
            Err(_) => target.clone(),
        }
    } else if let Some(parent_dir) = target_parent {
        let p = match view.canonical_same_mount(parent_dir) {
            Ok(c) => c,
            Err(_) => parent_dir.clone(),
        };
        let key = (
            p.inode.fs_id(),
            p.inode.ino(),
            p.inode.landlock_generation(),
        );
        if key != last_seen {
            if let Some(gen) = key.2 {
                eval.visit_ancestor(key.0, key.1, gen);
                if stop_when_access != 0 && eval.permits(stop_when_access) {
                    return;
                }
            }
            last_seen = key;
        }
        p
    } else {
        return;
    };

    for _ in 0..MAX_ANCESTORS {
        let mut stopped = false;
        for _ in 0..crate::mount_namespace::MAX_MOUNTS_PER_NS {
            if cur.inode.ino() != cur.mount.root_inode().ino() {
                break;
            }
            if cur.mount.is_detached() {
                stopped = true;
                break;
            }
            let Some(edge) = cur.mount.parent.as_ref() else {
                stopped = true;
                break;
            };
            let Some(covered) = cur.mount.covered.as_ref() else {
                stopped = true;
                break;
            };
            let next = ResolvedPath {
                mount: edge.target().clone(),
                inode: covered.clone(),
                epoch: view.epoch,
            };
            cur = match view.canonical_same_mount(&next) {
                Ok(c) => c,
                Err(_) => next,
            };
            let key = (
                cur.inode.fs_id(),
                cur.inode.ino(),
                cur.inode.landlock_generation(),
            );
            if key != last_seen {
                if let Some(gen) = key.2 {
                    eval.visit_ancestor(key.0, key.1, gen);
                    if stop_when_access != 0 && eval.permits(stop_when_access) {
                        return;
                    }
                }
                last_seen = key;
            }
        }
        if stopped
            || cur.inode.ino() == cur.mount.root_inode().ino()
            || cur.mount.fs.is_userspace_blocking()
        {
            break;
        }
        let Ok(Some(observed)) = cur.mount.fs.directory_parent(&cur.inode) else {
            break;
        };
        if !observed.attached {
            break;
        }
        cur = ResolvedPath {
            mount: cur.mount,
            inode: observed.inode,
            epoch: view.epoch,
        };
        let key = (
            cur.inode.fs_id(),
            cur.inode.ino(),
            cur.inode.landlock_generation(),
        );
        if key != last_seen {
            if let Some(gen) = key.2 {
                eval.visit_ancestor(key.0, key.1, gen);
                if stop_when_access != 0 && eval.permits(stop_when_access) {
                    return;
                }
            }
            last_seen = key;
        }
    }
}

pub(crate) fn is_beneath(
    path: &ResolvedPath,
    root: &ResolvedPath,
    view: &MountView,
    visible: bool,
) -> Result<bool, FsError> {
    let mut locks = ViewLock::Borrowed(view);
    is_beneath_locks(path, root, &mut locks, visible)
}

pub(crate) fn is_beneath_locks(
    path: &ResolvedPath,
    root: &ResolvedPath,
    locks: &mut ViewLock<'_>,
    visible: bool,
) -> Result<bool, FsError> {
    is_beneath_counted(&mut ParentWork::new(false), path, root, locks, visible)
}

fn is_beneath_counted(
    work: &mut ParentWork,
    path: &ResolvedPath,
    root: &ResolvedPath,
    locks: &mut ViewLock<'_>,
    visible: bool,
) -> Result<bool, FsError> {
    let mut path = path.clone();
    for _ in 0..MAX_ANCESTORS {
        if path.same(root) {
            return Ok(true);
        }
        let Some((up, _, _)) =
            parent_with_locks_raw(work, &path, root, locks, visible, false, false)?
        else {
            return Ok(false);
        };
        if up.same(&path) {
            return Err(FsError::Invalid);
        }
        path = up;
    }
    Err(FsError::NameTooLong)
}

/// Accumulate leaf-to-root components without repeatedly copying the suffix.
/// Bytes are reversed only inside a Vec; no invalid UTF-8 String is constructed.
/// Geometric growth keeps aggregate copying linear in the final path length.
struct ReversePath(Vec<u8>);

impl ReversePath {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn push_component(&mut self, name: &str) -> Result<(), FsError> {
        if name.is_empty() {
            return Ok(());
        }
        let additional = name.len().checked_add(1).ok_or(FsError::NameTooLong)?;
        let length = self
            .0
            .len()
            .checked_add(additional)
            .ok_or(FsError::NameTooLong)?;
        if length > 4096 {
            return Err(FsError::NameTooLong);
        }
        self.0.try_reserve(additional).map_err(|_| FsError::NoMem)?;
        self.0.extend(name.as_bytes().iter().rev().copied());
        self.0.push(b'/');
        Ok(())
    }

    fn finish(mut self) -> Result<String, FsError> {
        if self.0.is_empty() {
            self.0.try_reserve_exact(1).map_err(|_| FsError::NoMem)?;
            self.0.push(b'/');
        }
        self.0.reverse();
        String::from_utf8(self.0).map_err(|_| FsError::Invalid)
    }
}

pub(crate) fn render_directory(
    start: &ResolvedPath,
    root: &ResolvedPath,
    view: &MountView,
) -> Result<String, FsError> {
    let mut locks = ViewLock::Borrowed(view);
    render_directory_locks(start, root, &mut locks)
}

pub(crate) fn render_directory_locks(
    start: &ResolvedPath,
    root: &ResolvedPath,
    locks: &mut ViewLock<'_>,
) -> Result<String, FsError> {
    render_directory_counted_mode(&mut ParentWork::new(false), start, root, locks, false)
}

/// Render a directory path for `/proc/<pid>/cwd` and `/proc/<pid>/root`,
/// preserving Linux `d_path()` `" (deleted)"` formatting when any edge along
/// the retained directory chain has been unlinked while still enforcing mount
/// view and bind-mount boundaries.
pub(crate) fn render_directory_proc_locks(
    start: &ResolvedPath,
    root: &ResolvedPath,
    locks: &mut ViewLock<'_>,
) -> Result<String, FsError> {
    render_directory_counted_mode(&mut ParentWork::new(false), start, root, locks, true)
}

fn render_directory_counted(
    work: &mut ParentWork,
    start: &ResolvedPath,
    root: &ResolvedPath,
    locks: &mut ViewLock<'_>,
) -> Result<String, FsError> {
    render_directory_counted_mode(work, start, root, locks, false)
}

fn render_directory_counted_mode(
    work: &mut ParentWork,
    start: &ResolvedPath,
    root: &ResolvedPath,
    locks: &mut ViewLock<'_>,
    allow_deleted: bool,
) -> Result<String, FsError> {
    let mut path = start.clone();
    let mut proven_bind = false;
    let mut deleted = false;
    let mut rendered = ReversePath::new();
    for _ in 0..MAX_ANCESTORS {
        if path.same(root) {
            let mut out = rendered.finish()?;
            if deleted {
                const SUFFIX: &str = " (deleted)";
                out.try_reserve(SUFFIX.len()).map_err(|_| FsError::NoMem)?;
                out.push_str(SUFFIX);
            }
            return Ok(out);
        }
        let Some((up, name, attached)) =
            parent_with_locks_raw(work, &path, root, locks, true, allow_deleted, false)?
        else {
            return Err(FsError::NotFound);
        };
        if !attached {
            deleted = true;
        }
        // Check attachment and visibility for every edge. Only reuse a
        // bind proof within one uninterrupted static mount.
        if !proven_bind || !work.same_chain(&path, &up, locks) {
            check_bind_parent(work, &path, &up, locks)?;
        }
        proven_bind = work.same_chain(&path, &up, locks);
        rendered.push_component(&name)?;
        if up.same(&path) {
            return Err(FsError::Invalid);
        }
        path = up;
    }
    Err(FsError::NameTooLong)
}

/// N4: Fallibly render the canonical absolute path of `leaf` inside `parent_dir`
/// relative to the process `root` under the held mount view.
pub(crate) fn render_entry(
    parent_dir: &ResolvedPath,
    leaf: &str,
    root: &ResolvedPath,
    view: &MountView,
) -> Result<String, FsError> {
    let mut locks = ViewLock::Borrowed(view);
    render_entry_locks(parent_dir, leaf, root, &mut locks)
}

pub(crate) fn render_entry_locks(
    parent_dir: &ResolvedPath,
    leaf: &str,
    root: &ResolvedPath,
    locks: &mut ViewLock<'_>,
) -> Result<String, FsError> {
    render_entry_counted(&mut ParentWork::new(false), parent_dir, leaf, root, locks)
}

fn render_entry_counted(
    work: &mut ParentWork,
    parent_dir: &ResolvedPath,
    leaf: &str,
    root: &ResolvedPath,
    locks: &mut ViewLock<'_>,
) -> Result<String, FsError> {
    let mut dir = render_directory_counted(work, parent_dir, root, locks)?;
    let needs_slash = !dir.ends_with('/');
    let length = dir
        .len()
        .checked_add(usize::from(needs_slash))
        .and_then(|n| n.checked_add(leaf.len()))
        .ok_or(FsError::NameTooLong)?;
    if length > 4096 {
        return Err(FsError::NameTooLong);
    }
    dir.try_reserve(length - dir.len())
        .map_err(|_| FsError::NoMem)?;
    if needs_slash {
        dir.push('/');
    }
    dir.push_str(leaf);
    Ok(dir)
}

pub(crate) fn render_cwd(context: &OperationContext, view: &MountView) -> Result<String, FsError> {
    let mut locks = ViewLock::Borrowed(view);
    render_cwd_locks(context, &mut locks)
}

pub(crate) fn render_cwd_locks(
    context: &OperationContext,
    locks: &mut ViewLock<'_>,
) -> Result<String, FsError> {
    let root = handle_path(&context.fs.root, locks.view())?;
    let cwd = handle_path(&context.fs.cwd, locks.view())?;
    render_directory_locks(&cwd, &root, locks)
}

/// Zero-heap `getcwd(2)` renderer: writes the NUL-free path bytes into `dst`
/// (returning the byte length) by walking backwards from `cwd` to `root` inside
/// a stack scratch buffer.
pub(crate) fn render_cwd_into(
    fs: &FsContextState,
    view: &MountView,
    dst: &mut [u8],
) -> Result<usize, FsError> {
    let mut locks = ViewLock::Borrowed(view);
    render_cwd_into_locks(fs, &mut locks, dst)
}

pub(crate) fn render_cwd_into_locks(
    fs: &FsContextState,
    locks: &mut ViewLock<'_>,
    dst: &mut [u8],
) -> Result<usize, FsError> {
    let root = handle_path(&fs.root, locks.view())?;
    let cwd = handle_path(&fs.cwd, locks.view())?;
    if cwd.same(&root) {
        if dst.is_empty() {
            return Err(FsError::NameTooLong);
        }
        dst[0] = b'/';
        return Ok(1);
    }
    let mut scratch = [0u8; 4096];
    let mut write_pos = scratch.len();
    let mut path = cwd;
    for _ in 0..MAX_ANCESTORS {
        if path.same(&root) {
            let len = scratch.len() - write_pos;
            if len == 0 {
                if dst.is_empty() {
                    return Err(FsError::NameTooLong);
                }
                dst[0] = b'/';
                return Ok(1);
            }
            if len > dst.len() {
                return Err(FsError::NameTooLong);
            }
            dst[..len].copy_from_slice(&scratch[write_pos..]);
            return Ok(len);
        }
        let Some((up, name, _)) = parent_with_locks(&path, &root, locks, true, false)? else {
            return Err(FsError::NotFound);
        };
        if !name.is_empty() {
            let bytes = name.as_bytes();
            let need = bytes.len() + 1;
            if need > write_pos {
                return Err(FsError::NameTooLong);
            }
            write_pos -= bytes.len();
            scratch[write_pos..write_pos + bytes.len()].copy_from_slice(bytes);
            write_pos -= 1;
            scratch[write_pos] = b'/';
        }
        if up.same(&path) {
            return Err(FsError::Invalid);
        }
        path = up;
    }
    Err(FsError::NameTooLong)
}

/// Zero-`OperationContext` fast-path resolver for absolute paths in the root
/// mount namespace with default root, root user_ns, empty supplementary groups,
/// and permissive no-op LSM.
///
/// Returns `Ok(None)` whenever symlink traversal or `..` requires the full
/// `resolve_at` state machine.
pub(crate) fn resolve_abs_root_fast(
    view: &MountView,
    input: &str,
    final_link: FinalLink,
    euid: u32,
    egid: u32,
) -> Result<Option<ResolvedPath>, FsError> {
    resolve_abs_root_fast_tracked(view, input, final_link, euid, egid)
        .map(|opt| opt.map(|(resolved, _, _)| resolved))
}

/// Like [`resolve_abs_root_fast`], additionally returning `(all_static, all_volatile)`:
/// - `all_static`: `true` iff every visited mount (root and every mount crossing)
///   belonged to a static VFS-serialized filesystem (`ramfs` / `ext2` / `ext4`)
///   whose entries are safe to cache in `OPEN_PATH_CACHE`.
/// - `all_volatile`: `true` iff every visited mount along the path is a volatile
///   in-memory filesystem (`is_volatile_noop_fsync()`) that cannot experience
///   persistent I/O faults (`io_faulted`), making cached `statfs` lookups safe
///   without re-walking traversed mounts.
pub(crate) fn resolve_abs_root_fast_tracked(
    view: &MountView,
    input: &str,
    final_link: FinalLink,
    euid: u32,
    egid: u32,
) -> Result<Option<(ResolvedPath, bool, bool)>, FsError> {
    resolve_abs_root_fast_tracked_with_parent(view, input, final_link, euid, egid, None)
}

pub(crate) fn resolve_abs_root_fast_tracked_with_parent(
    view: &MountView,
    input: &str,
    final_link: FinalLink,
    euid: u32,
    egid: u32,
    parent_out: Option<&mut Option<Arc<dyn Inode>>>,
) -> Result<Option<(ResolvedPath, bool, bool)>, FsError> {
    if !input.starts_with('/') {
        return Ok(None);
    }
    validate_path(input)?;
    let start = view.root_path()?;
    resolve_from_start_fast_tracked(view, start, input, final_link, euid, egid, parent_out)
}

/// Relative-path analogue of [`resolve_abs_root_fast_tracked`] starting from a
/// validated directory `base` (`dirfd`), sharing the exact same single-pass
/// non-allocating walk, DAC search checks, submount crossing, and fallback rules.
pub(crate) fn resolve_rel_base_fast_tracked(
    view: &MountView,
    base: ResolvedPath,
    input: &str,
    final_link: FinalLink,
    euid: u32,
    egid: u32,
) -> Result<Option<(ResolvedPath, bool, bool)>, FsError> {
    resolve_rel_base_fast_tracked_with_parent(view, base, input, final_link, euid, egid, None)
}

pub(crate) fn resolve_rel_base_fast_tracked_with_parent(
    view: &MountView,
    base: ResolvedPath,
    input: &str,
    final_link: FinalLink,
    euid: u32,
    egid: u32,
    parent_out: Option<&mut Option<Arc<dyn Inode>>>,
) -> Result<Option<(ResolvedPath, bool, bool)>, FsError> {
    if input.is_empty() || input.starts_with('/') {
        return Ok(None);
    }
    validate_path(input)?;
    resolve_from_start_fast_tracked(view, base, input, final_link, euid, egid, parent_out)
}

fn resolve_from_start_fast_tracked(
    view: &MountView,
    mut current: ResolvedPath,
    input: &str,
    final_link: FinalLink,
    euid: u32,
    egid: u32,
    mut parent_out: Option<&mut Option<Arc<dyn Inode>>>,
) -> Result<Option<(ResolvedPath, bool, bool)>, FsError> {
    if current.mount.is_idmapped() {
        return Ok(None);
    }
    current.mount.clear_expire_mark();
    let mut all_static = is_static_topology_fs(&current.mount.fs);
    let mut all_volatile = current.mount.fs.is_volatile_noop_fsync();
    let mut last_parent: Option<Arc<dyn Inode>> = None;
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut cursor = 0usize;
    let bloom_valid = view.mounts.len() > 1 && view.covered_bloom_count == view.mounts.len();
    let has_submounts = view.mounts.len() > 1;

    loop {
        while cursor < len && bytes[cursor] == b'/' {
            cursor += 1;
        }
        if cursor == len {
            if current.mount.fs.is_userspace_blocking() {
                return Ok(None);
            }
            if bytes[len - 1] == b'/' && !current.inode.is_dir() {
                return Err(FsError::NotDir);
            }
            if let Some(slot) = parent_out.as_deref_mut() {
                *slot = last_parent;
            }
            return Ok(Some((current, all_static, all_volatile)));
        }
        if current.mount.fs.is_userspace_blocking() {
            return Ok(None);
        }
        let mut end = cursor;
        while end < len && bytes[end] != b'/' {
            end += 1;
        }
        let component = &input[cursor..end];
        if component.len() > 255 {
            return Err(FsError::NameTooLong);
        }
        if !current.inode.is_dir() {
            return Err(FsError::NotDir);
        }
        if euid != 0 {
            let dac = current.inode.dac_meta()?;
            if !crate::manager::permission_bits_allow_strict(
                Some(euid),
                Some(egid),
                &[],
                dac.perm,
                dac.uid,
                dac.gid,
                false,
                false,
                true,
            ) {
                return Err(FsError::PermDenied);
            }
        }
        if component == "." {
            cursor = end;
            continue;
        }
        if component == ".." {
            return Ok(None);
        }
        let parent_ino = current.inode.ino();
        let inode = crate::cache::lookup_cached(&current.mount.fs, &current.inode, component)?;
        if inode.fs_id() != current.mount.fs.fs_id() {
            return Err(FsError::CrossDev);
        }
        let mut next_rest = end;
        while next_rest < len && bytes[next_rest] == b'/' {
            next_rest += 1;
        }
        let is_last = next_rest == len;
        let trailing_slash = is_last && end < len;
        if inode.is_symlink() {
            if is_last && !trailing_slash && matches!(final_link, FinalLink::Return) {
                if let Some(slot) = parent_out.as_deref_mut() {
                    *slot = Some(Arc::clone(&current.inode));
                }
                current.inode = inode;
                current.epoch = view.epoch;
                return Ok(Some((current, all_static, all_volatile)));
            }
            return Ok(None);
        }
        if is_last && parent_out.is_some() {
            last_parent = Some(Arc::clone(&current.inode));
        }
        current.inode = inode;
        current.epoch = view.epoch;
        if has_submounts {
            let cur_ino = current.inode.ino();
            if !bloom_valid || (view.covered_ino_bloom & (1u64 << (cur_ino & 63))) != 0 {
                let mut cur_entry = Some((parent_ino, component));
                for _ in 0..crate::mount_namespace::MAX_MOUNTS_PER_NS {
                    let cur_ino = current.inode.ino();
                    if bloom_valid && (view.covered_ino_bloom & (1u64 << (cur_ino & 63))) == 0 {
                        break;
                    }
                    let cur_mount_id = current.mount.id;
                    let cur_fs_id = current.inode.fs_id();
                    let crossing =
                        view.find_crossing_mount(cur_mount_id, cur_fs_id, cur_ino, cur_entry);
                    let Some(mount) = crossing else {
                        break;
                    };
                    if mount.is_unmounting() {
                        return Err(FsError::Busy);
                    }
                    cur_entry = None;
                    if current.inode.is_dir() && euid != 0 {
                        let dac = current.inode.dac_meta()?;
                        if !crate::manager::permission_bits_allow_strict(
                            Some(euid),
                            Some(egid),
                            &[],
                            dac.perm,
                            dac.uid,
                            dac.gid,
                            false,
                            false,
                            true,
                        ) {
                            return Err(FsError::PermDenied);
                        }
                    }
                    mount.clear_expire_mark();
                    current = mount.root(view.epoch);
                    if is_last {
                        last_parent = None;
                    }
                    if current.mount.is_idmapped() || current.mount.fs.is_userspace_blocking() {
                        return Ok(None);
                    }
                    all_static &= is_static_topology_fs(&current.mount.fs);
                    all_volatile &= current.mount.fs.is_volatile_noop_fsync();
                }
            }
        }
        cursor = end;
    }
}

/// Zero-heap parent+leaf resolver for simple absolute paths in the root mount
/// namespace. Returns `Ok(None)` whenever relative/`.`/`..`/symlink/edge cases
/// require the full `resolve_parent_at` state machine.
pub(crate) fn resolve_parent_abs_root_fast<'a>(
    view: &MountView,
    input: &'a str,
    euid: u32,
    egid: u32,
) -> Result<Option<(ResolvedPath, &'a str, bool)>, FsError> {
    if !input.starts_with('/') {
        return Ok(None);
    }
    validate_path(input)?;
    let bytes = input.as_bytes();
    let mut end = bytes.len();
    while end > 0 && bytes[end - 1] == b'/' {
        end -= 1;
    }
    if end == 0 {
        return Ok(None);
    }
    let trailing = end < bytes.len();
    let mut slash = end;
    while slash > 0 && bytes[slash - 1] != b'/' {
        slash -= 1;
    }
    let leaf = &input[slash..end];
    if leaf.is_empty() || leaf == "." || leaf == ".." {
        return Ok(None);
    }
    if leaf.len() > 255 {
        return Err(FsError::NameTooLong);
    }
    let parent_str = if slash <= 1 { "/" } else { &input[..slash] };
    let Some(parent) = resolve_abs_root_fast(view, parent_str, FinalLink::Follow, euid, egid)?
    else {
        return Ok(None);
    };
    if parent.mount.is_idmapped() || parent.mount.fs.is_userspace_blocking() {
        return Ok(None);
    }
    if !parent.inode.is_dir() {
        return Err(FsError::NotDir);
    }
    if euid != 0 {
        let dac = parent.inode.dac_meta()?;
        if !crate::manager::permission_bits_allow_strict(
            Some(euid),
            Some(egid),
            &[],
            dac.perm,
            dac.uid,
            dac.gid,
            false,
            false,
            true,
        ) {
            return Err(FsError::PermDenied);
        }
    }
    Ok(Some((parent, leaf, trailing)))
}

/// Encode spaces, tabs, newlines, and backslashes using standard Linux
/// `/proc/mounts` (`mangle_path` / `getmntent`) octal escapes.
fn write_escaped_mount_field(out: &mut mm::AdmittedString, value: &str) -> Result<(), FsError> {
    use core::fmt::Write;
    let mut start = 0usize;
    for (idx, b) in value.bytes().enumerate() {
        let esc = match b {
            b' ' => "\\040",
            b'\t' => "\\011",
            b'\n' => "\\012",
            b'\\' => "\\134",
            _ => continue,
        };
        if start < idx {
            out.write_str(&value[start..idx])
                .map_err(|_| FsError::NoMem)?;
        }
        out.write_str(esc).map_err(|_| FsError::NoMem)?;
        start = idx + 1;
    }
    if start < value.len() {
        out.write_str(&value[start..]).map_err(|_| FsError::NoMem)?;
    }
    Ok(())
}

/// Format active mounts visible under the caller's process root in Linux
/// `/proc/mounts` format: `<source> <target> <fstype> <opts> 0 0\n`.
#[allow(dead_code)]
pub(crate) fn render_mounts(
    context: &OperationContext,
    view: &MountView,
) -> Result<mm::AdmittedString, FsError> {
    let mut locks = ViewLock::Borrowed(view);
    render_mounts_locks(context, &mut locks)
}

pub(crate) fn render_mounts_locks(
    context: &OperationContext,
    locks: &mut ViewLock<'_>,
) -> Result<mm::AdmittedString, FsError> {
    use core::fmt::Write;
    let (root, snapshot) = {
        let view = locks.view();
        let root = handle_path(&context.fs.root, view)?;
        let mut snap: AdmittedVec<(Arc<Mount>, u64)> = AdmittedVec::new(HeapClass::Procfs);
        snap.try_reserve(view.mounts.len())
            .map_err(|_| FsError::NoMem)?;
        for (_, mount) in view.mounts.iter() {
            snap.try_push((mount.clone(), view.epoch))
                .map_err(|_| FsError::NoMem)?;
        }
        (root, snap)
    };
    let mut entries: AdmittedVec<(String, Option<Arc<MountSource>>, &'static str, bool, u64)> =
        AdmittedVec::new(HeapClass::Procfs);
    entries
        .try_reserve(snapshot.len())
        .map_err(|_| FsError::NoMem)?;

    for (mount, epoch) in snapshot.iter() {
        let mut cur = mount.root(*epoch);
        let mut rendered = String::new();
        let mut reached_root = false;
        for _ in 0..MAX_ANCESTORS {
            if cur.same(&root) {
                if rendered.is_empty() {
                    rendered.try_reserve_exact(1).map_err(|_| FsError::NoMem)?;
                    rendered.push('/');
                }
                reached_root = true;
                break;
            }
            let up_res = parent_with_locks(&cur, &root, locks, true, false);
            let Ok(Some((up, name, _))) = up_res else {
                break;
            };
            if !name.is_empty() {
                let length = rendered
                    .len()
                    .checked_add(name.len() + 1)
                    .ok_or(FsError::NameTooLong)?;
                if length > 4096 {
                    return Err(FsError::NameTooLong);
                }
                let mut next = String::new();
                next.try_reserve_exact(length).map_err(|_| FsError::NoMem)?;
                next.push('/');
                next.push_str(&name);
                next.push_str(&rendered);
                rendered = next;
            }
            if up.same(&cur) {
                break;
            }
            cur = up;
        }
        if reached_root {
            entries
                .try_push((
                    rendered,
                    mount.state.source.clone(),
                    mount.fs.fs_type(),
                    mount.is_readonly(),
                    mount.flags(),
                ))
                .map_err(|_| FsError::NoMem)?;
        }
    }

    // Deterministic order: "/" first, then lexicographical mountpoint path.
    entries.sort_unstable_by(|a, b| a.0.as_str().cmp(b.0.as_str()));

    let mut out = mm::AdmittedString::new(HeapClass::Procfs);
    for (target, source, fs_type, readonly, flags) in entries.iter() {
        let source_field = source
            .as_deref()
            .map(MountSource::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(*fs_type);
        write_escaped_mount_field(&mut out, source_field)?;
        out.write_str(" ").map_err(|_| FsError::NoMem)?;
        write_escaped_mount_field(&mut out, target)?;
        out.write_str(" ").map_err(|_| FsError::NoMem)?;
        write_escaped_mount_field(&mut out, fs_type)?;
        write!(&mut out, " {}", if *readonly { "ro" } else { "rw" }).map_err(|_| FsError::NoMem)?;
        if (*flags & MOUNT_FLAG_NOSUID) != 0 {
            write!(&mut out, ",nosuid").map_err(|_| FsError::NoMem)?;
        }
        if (*flags & MOUNT_FLAG_NODEV) != 0 {
            write!(&mut out, ",nodev").map_err(|_| FsError::NoMem)?;
        }
        if (*flags & MOUNT_FLAG_NOEXEC) != 0 {
            write!(&mut out, ",noexec").map_err(|_| FsError::NoMem)?;
        }
        if (*flags & MOUNT_FLAG_NOSYMFOLLOW) != 0 {
            write!(&mut out, ",nosymfollow").map_err(|_| FsError::NoMem)?;
        }
        if (*flags & MOUNT_FLAG_NOATIME) != 0 {
            write!(&mut out, ",noatime").map_err(|_| FsError::NoMem)?;
        }
        if (*flags & MOUNT_FLAG_NODIRATIME) != 0 {
            write!(&mut out, ",nodiratime").map_err(|_| FsError::NoMem)?;
        }
        write!(&mut out, " 0 0\n").map_err(|_| FsError::NoMem)?;
    }
    Ok(out)
}

/// Format active mounts visible under `root_handle` in Linux `/proc/<pid>/mountinfo` format:
/// `<mount_id> <parent_id> 0:<fs_id> / <target> <mount_opts> - <fstype> <source> <super_opts>\n`.
pub(crate) fn render_mountinfo_locks(
    root_handle: &Option<Arc<dyn kernel_core::fs_context::FsDirectoryHandle>>,
    locks: &mut ViewLock<'_>,
) -> Result<mm::AdmittedString, FsError> {
    use core::fmt::Write;
    let (root, snapshot) = {
        let view = locks.view();
        let root = handle_path(root_handle, view)?;
        let mut snap: AdmittedVec<(Arc<Mount>, u64)> = AdmittedVec::new(HeapClass::Procfs);
        snap.try_reserve(view.mounts.len())
            .map_err(|_| FsError::NoMem)?;
        for (_, mount) in view.mounts.iter() {
            snap.try_push((mount.clone(), view.epoch))
                .map_err(|_| FsError::NoMem)?;
        }
        (root, snap)
    };
    struct MountInfoRow {
        target: mm::AdmittedString,
        mount_id: u64,
        parent_id: u64,
        fs_id: u64,
        source: Option<Arc<MountSource>>,
        fs_type: &'static str,
        readonly: bool,
        flags: u64,
        propagation: u32,
        peer_group: u64,
        master_group: u64,
    }
    let mut entries: AdmittedVec<MountInfoRow> = AdmittedVec::new(HeapClass::Procfs);
    entries
        .try_reserve(snapshot.len())
        .map_err(|_| FsError::NoMem)?;

    for (mount, epoch) in snapshot.iter() {
        let mut cur = mount.root(*epoch);
        let mut rendered = mm::AdmittedString::new(HeapClass::Procfs);
        let mut reached_root = false;
        // When the target process is chrooted into a subdirectory of `mount`,
        // `mount.root()` is an ancestor of `root` so walking upward never hits
        // `root`; emit the containing mount as `"/"` (matching Linux `show_mountinfo`).
        if mount.id == root.mount.id {
            rendered.try_push_str("/").map_err(|_| FsError::NoMem)?;
            reached_root = true;
        } else {
            for _ in 0..MAX_ANCESTORS {
                if cur.same(&root) {
                    if rendered.is_empty() {
                        rendered.try_push_str("/").map_err(|_| FsError::NoMem)?;
                    }
                    reached_root = true;
                    break;
                }
                let up_res = parent_with_locks(&cur, &root, locks, true, false);
                let Ok(Some((up, name, _))) = up_res else {
                    break;
                };
                if !name.is_empty() {
                    let length = rendered
                        .len()
                        .checked_add(name.len() + 1)
                        .ok_or(FsError::NameTooLong)?;
                    if length > 4096 {
                        return Err(FsError::NameTooLong);
                    }
                    let mut next = mm::AdmittedString::new(HeapClass::Procfs);
                    next.try_reserve(length).map_err(|_| FsError::NoMem)?;
                    next.try_push_str("/").map_err(|_| FsError::NoMem)?;
                    next.try_push_str(&name).map_err(|_| FsError::NoMem)?;
                    next.try_push_str(rendered.as_str())
                        .map_err(|_| FsError::NoMem)?;
                    rendered = next;
                }
                if up.same(&cur) {
                    break;
                }
                cur = up;
            }
        }
        if reached_root {
            let parent_id = if mount.parent_id == 0 {
                mount.id
            } else {
                mount.parent_id
            };
            entries
                .try_push(MountInfoRow {
                    target: rendered,
                    mount_id: mount.id,
                    parent_id,
                    fs_id: mount.fs.fs_id(),
                    source: mount.state.source.clone(),
                    fs_type: mount.fs.fs_type(),
                    readonly: mount.is_readonly(),
                    flags: mount.flags(),
                    propagation: mount.propagation(),
                    peer_group: mount.peer_group(),
                    master_group: mount.master_group(),
                })
                .map_err(|_| FsError::NoMem)?;
        }
    }

    entries.sort_unstable_by(|a, b| {
        a.target
            .as_str()
            .cmp(b.target.as_str())
            .then_with(|| a.mount_id.cmp(&b.mount_id))
    });

    let write_mount_opts =
        |out: &mut mm::AdmittedString, readonly: bool, flags: u64| -> Result<(), FsError> {
            out.write_str(if readonly { "ro" } else { "rw" })
                .map_err(|_| FsError::NoMem)?;
            if (flags & MOUNT_FLAG_NOSUID) != 0 {
                out.write_str(",nosuid").map_err(|_| FsError::NoMem)?;
            }
            if (flags & MOUNT_FLAG_NODEV) != 0 {
                out.write_str(",nodev").map_err(|_| FsError::NoMem)?;
            }
            if (flags & MOUNT_FLAG_NOEXEC) != 0 {
                out.write_str(",noexec").map_err(|_| FsError::NoMem)?;
            }
            if (flags & MOUNT_FLAG_NOSYMFOLLOW) != 0 {
                out.write_str(",nosymfollow").map_err(|_| FsError::NoMem)?;
            }
            if (flags & MOUNT_FLAG_NOATIME) != 0 {
                out.write_str(",noatime").map_err(|_| FsError::NoMem)?;
            }
            if (flags & MOUNT_FLAG_NODIRATIME) != 0 {
                out.write_str(",nodiratime").map_err(|_| FsError::NoMem)?;
            }
            Ok(())
        };

    let mut out = mm::AdmittedString::new(HeapClass::Procfs);
    for row in entries.iter() {
        let source_field = row
            .source
            .as_deref()
            .map(MountSource::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(row.fs_type);
        write!(
            &mut out,
            "{} {} 0:{} / ",
            row.mount_id, row.parent_id, row.fs_id
        )
        .map_err(|_| FsError::NoMem)?;
        write_escaped_mount_field(&mut out, &row.target)?;
        out.write_str(" ").map_err(|_| FsError::NoMem)?;
        write_mount_opts(&mut out, row.readonly, row.flags)?;
        match row.propagation {
            MOUNT_PROP_SHARED => {
                if row.peer_group != 0 {
                    write!(&mut out, " shared:{}", row.peer_group).map_err(|_| FsError::NoMem)?;
                }
                if row.master_group != 0 {
                    write!(&mut out, " master:{}", row.master_group).map_err(|_| FsError::NoMem)?;
                }
            }
            MOUNT_PROP_SLAVE if row.master_group != 0 => {
                write!(&mut out, " master:{}", row.master_group).map_err(|_| FsError::NoMem)?;
            }
            MOUNT_PROP_UNBINDABLE => {
                out.write_str(" unbindable").map_err(|_| FsError::NoMem)?;
            }
            _ => {}
        }
        out.write_str(" - ").map_err(|_| FsError::NoMem)?;
        write_escaped_mount_field(&mut out, row.fs_type)?;
        out.write_str(" ").map_err(|_| FsError::NoMem)?;
        write_escaped_mount_field(&mut out, source_field)?;
        out.write_str(" ").map_err(|_| FsError::NoMem)?;
        write_mount_opts(&mut out, row.readonly, row.flags)?;
        out.write_str("\n").map_err(|_| FsError::NoMem)?;
    }
    Ok(out)
}

pub(crate) fn resolve(
    context: &OperationContext,
    view: &MountView,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    allow_missing: bool,
) -> Result<Resolution, FsError> {
    resolve_with_expire_policy(context, view, input, flags, final_link, allow_missing, true)
}

pub(crate) fn resolve_locks(
    context: &OperationContext,
    locks: &mut ViewLock<'_>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    allow_missing: bool,
) -> Result<Resolution, FsError> {
    resolve_with_expire_policy_locks(
        context,
        locks,
        input,
        flags,
        final_link,
        allow_missing,
        true,
    )
}

pub(crate) fn resolve_with_expire_policy(
    context: &OperationContext,
    view: &MountView,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    allow_missing: bool,
    clear_expire: bool,
) -> Result<Resolution, FsError> {
    let mut locks = ViewLock::Borrowed(view);
    resolve_with_expire_policy_locks(
        context,
        &mut locks,
        input,
        flags,
        final_link,
        allow_missing,
        clear_expire,
    )
}

pub(crate) fn resolve_with_expire_policy_locks(
    context: &OperationContext,
    locks: &mut ViewLock<'_>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    allow_missing: bool,
    clear_expire: bool,
) -> Result<Resolution, FsError> {
    resolve_at_inner(
        context,
        locks,
        None,
        input,
        flags,
        final_link,
        allow_missing,
        false,
        clear_expire,
        false,
    )
    .map(|(res, _, _, _, _, _)| res)
}

/// N4: How a resolved executable maps to an [`ExecFileHandle`].
pub(crate) enum ExecBinding {
    /// Ordinary pathname resolution: create and register a new handle at the
    /// captured `(parent_dir, leaf_name)` while the lookup topology guard is held.
    NewLocation(Option<(ResolvedPath, ExecEntryName)>),
    /// Re-exec through `/proc/[pid]/exe` magiclink: reuse the original pinned
    /// [`ExecFileHandle`] (already registered for rename/unlink tracking).
    ReusedHandle(Arc<ExecFileHandle>),
}

/// N4: Resolve `input` and return `(target, optional_display_path, exec_binding)`.
///
/// The display path is bounded to 4096 bytes; if a process reaches a deep
/// directory (>4096-byte absolute spelling) via relative `chdir`, display-path
/// rendering yields `None` without failing executable lookup, while still
/// returning the exact pinned executable binding.
pub(crate) fn resolve_with_canonical_path(
    context: &OperationContext,
    view: &MountView,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
) -> Result<(ResolvedPath, Option<String>, ExecBinding), FsError> {
    let mut locks = ViewLock::Borrowed(view);
    let (res, canonical, binding, _, _, _) = resolve_at_inner(
        context, &mut locks, None, input, flags, final_link, false, true, true, false,
    )?;
    Ok((res.found()?, canonical, binding))
}

/// Resolve relative to an optional pinned `dirfd`
/// base while also rendering the canonical path and executable binding.
pub(crate) fn resolve_at_with_canonical_path(
    context: &OperationContext,
    view: &MountView,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
) -> Result<(ResolvedPath, Option<String>, ExecBinding), FsError> {
    let mut locks = ViewLock::Borrowed(view);
    let (res, canonical, binding, _, _, _) = resolve_at_inner(
        context, &mut locks, base, input, flags, final_link, false, true, true, false,
    )?;
    Ok((res.found()?, canonical, binding))
}

/// Like [`resolve_at_with_canonical_path`], also returning the final parent directory
/// stepped from when Landlock filesystem restrictions are active.
pub(crate) fn resolve_at_with_canonical_path_and_parent(
    context: &OperationContext,
    view: &MountView,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
) -> Result<
    (
        ResolvedPath,
        Option<String>,
        ExecBinding,
        Option<ResolvedPath>,
    ),
    FsError,
> {
    let mut locks = ViewLock::Borrowed(view);
    resolve_at_with_canonical_path_and_parent_locks(
        context, &mut locks, base, input, flags, final_link,
    )
}

pub(crate) fn resolve_at_with_canonical_path_and_parent_locks(
    context: &OperationContext,
    locks: &mut ViewLock<'_>,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
) -> Result<
    (
        ResolvedPath,
        Option<String>,
        ExecBinding,
        Option<ResolvedPath>,
    ),
    FsError,
> {
    let (res, canonical, binding, _, parent_dir, _) = resolve_at_inner(
        context, locks, base, input, flags, final_link, false, true, true, false,
    )?;
    Ok((res.found()?, canonical, binding, parent_dir))
}

/// Returns `true` iff `fs` is a VFS-serialized static filesystem whose every
/// structural and metadata mutation acquires `topology::write()`.
#[inline]
fn is_static_topology_fs(fs: &Arc<dyn FileSystem>) -> bool {
    matches!(fs.fs_type(), "ramfs" | "ext2" | "ext4")
}

/// General path resolution starting either from `cwd` (`base == None`,
/// i.e. `AT_FDCWD`) or from a pinned `dirfd` directory (`base == Some(...)`).
pub(crate) fn resolve_at(
    context: &OperationContext,
    view: &MountView,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    allow_missing: bool,
) -> Result<Resolution, FsError> {
    let mut locks = ViewLock::Borrowed(view);
    resolve_at_locks(
        context,
        &mut locks,
        base,
        input,
        flags,
        final_link,
        allow_missing,
    )
}

pub(crate) fn resolve_at_locks(
    context: &OperationContext,
    locks: &mut ViewLock<'_>,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    allow_missing: bool,
) -> Result<Resolution, FsError> {
    resolve_at_inner(
        context,
        locks,
        base,
        input,
        flags,
        final_link,
        allow_missing,
        false,
        true,
        false,
    )
    .map(|(res, _, _, _, _, _)| res)
}

/// Like [`resolve_at`], additionally returning the final parent directory stepped
/// from when Landlock filesystem restrictions are active.
pub(crate) fn resolve_at_with_parent(
    context: &OperationContext,
    view: &MountView,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    allow_missing: bool,
) -> Result<(Resolution, Option<ResolvedPath>), FsError> {
    let mut locks = ViewLock::Borrowed(view);
    resolve_at_with_parent_locks(
        context,
        &mut locks,
        base,
        input,
        flags,
        final_link,
        allow_missing,
    )
}

pub(crate) fn resolve_at_with_parent_locks(
    context: &OperationContext,
    locks: &mut ViewLock<'_>,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    allow_missing: bool,
) -> Result<(Resolution, Option<ResolvedPath>), FsError> {
    resolve_at_inner(
        context,
        locks,
        base,
        input,
        flags,
        final_link,
        allow_missing,
        false,
        true,
        false,
    )
    .map(|(res, _, _, _, parent_dir, _)| (res, parent_dir))
}

/// Like [`resolve_at_with_parent`], allowing callers (such as `O_PATH` opens)
/// to capture the final parent directory even when Landlock is not yet active.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_at_with_parent_opt(
    context: &OperationContext,
    view: &MountView,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    allow_missing: bool,
    force_parent: bool,
) -> Result<(Resolution, Option<ResolvedPath>), FsError> {
    let mut locks = ViewLock::Borrowed(view);
    resolve_at_with_parent_opt_locks(
        context,
        &mut locks,
        base,
        input,
        flags,
        final_link,
        allow_missing,
        force_parent,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_at_with_parent_opt_locks(
    context: &OperationContext,
    locks: &mut ViewLock<'_>,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    allow_missing: bool,
    force_parent: bool,
) -> Result<(Resolution, Option<ResolvedPath>), FsError> {
    resolve_at_inner(
        context,
        locks,
        base,
        input,
        flags,
        final_link,
        allow_missing,
        false,
        true,
        force_parent,
    )
    .map(|(res, _, _, _, parent_dir, _)| (res, parent_dir))
}

/// Like [`resolve_at_with_parent_opt_locks`], also returning the final resolved
/// component name stepped from `parent_dir` (even after symlink expansion).
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_at_with_parent_and_leaf_locks(
    context: &OperationContext,
    locks: &mut ViewLock<'_>,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    allow_missing: bool,
    force_parent: bool,
) -> Result<
    (
        Resolution,
        Option<ResolvedPath>,
        Option<crate::traits::PinnedLeafName>,
    ),
    FsError,
> {
    resolve_at_inner(
        context,
        locks,
        base,
        input,
        flags,
        final_link,
        allow_missing,
        false,
        true,
        force_parent,
    )
    .map(|(res, _, _, _, parent_dir, leaf)| (res, parent_dir, leaf))
}

/// Like [`resolve_at`], additionally returning `true` iff zero symlinks were
/// traversed and every visited mount belonged to a static VFS-serialized
/// filesystem (`ramfs`/`ext2`), allowing `open_at_authorized` to prove Pass-2
/// invariance via `topology::sequence()` + `view.epoch` + `context.revalidate()`.
pub(crate) fn resolve_at_tracked(
    context: &OperationContext,
    view: &MountView,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    allow_missing: bool,
) -> Result<(Resolution, bool), FsError> {
    let mut locks = ViewLock::Borrowed(view);
    resolve_at_tracked_locks(
        context,
        &mut locks,
        base,
        input,
        flags,
        final_link,
        allow_missing,
    )
}

pub(crate) fn resolve_at_tracked_locks(
    context: &OperationContext,
    locks: &mut ViewLock<'_>,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    allow_missing: bool,
) -> Result<(Resolution, bool), FsError> {
    resolve_at_inner(
        context,
        locks,
        base,
        input,
        flags,
        final_link,
        allow_missing,
        false,
        true,
        false,
    )
    .map(|(res, _, _, stable, _, _)| (res, stable))
}

/// Like [`resolve_at_tracked`], also returning the final parent directory stepped
/// from when Landlock filesystem restrictions are active (or `force_parent` is true).
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_at_tracked_with_parent(
    context: &OperationContext,
    view: &MountView,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    allow_missing: bool,
    force_parent: bool,
) -> Result<(Resolution, bool, Option<ResolvedPath>), FsError> {
    let mut locks = ViewLock::Borrowed(view);
    resolve_at_tracked_with_parent_locks(
        context,
        &mut locks,
        base,
        input,
        flags,
        final_link,
        allow_missing,
        force_parent,
    )
    .map(|(res, stable, parent_dir, _)| (res, stable, parent_dir))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_at_tracked_with_parent_locks(
    context: &OperationContext,
    locks: &mut ViewLock<'_>,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    allow_missing: bool,
    force_parent: bool,
) -> Result<
    (
        Resolution,
        bool,
        Option<ResolvedPath>,
        Option<crate::traits::PinnedLeafName>,
    ),
    FsError,
> {
    resolve_at_inner(
        context,
        locks,
        base,
        input,
        flags,
        final_link,
        allow_missing,
        false,
        true,
        force_parent,
    )
    .map(|(res, _, _, stable, parent_dir, leaf)| (res, stable, parent_dir, leaf))
}

#[allow(clippy::too_many_arguments)]
fn resolve_at_inner(
    context: &OperationContext,
    locks: &mut ViewLock<'_>,
    base: Option<&ResolvedPath>,
    input: &str,
    flags: ResolveFlags,
    final_link: FinalLink,
    allow_missing: bool,
    want_canonical: bool,
    clear_expire: bool,
    force_parent: bool,
) -> Result<
    (
        Resolution,
        Option<String>,
        ExecBinding,
        bool,
        Option<ResolvedPath>,
        Option<crate::traits::PinnedLeafName>,
    ),
    FsError,
> {
    validate_path(input)?;
    if flags.bits() & !0x3f != 0 || (flags.beneath() && flags.in_root()) {
        return Err(FsError::Invalid);
    }
    if flags.bits() & ResolveFlags::RESOLVE_CACHED != 0 {
        return Err(FsError::Again);
    }
    if flags.beneath() && input.starts_with('/') {
        return Err(FsError::CrossDev);
    }
    let root = handle_path(&context.fs.root, locks.view())?;
    let mut work = ParentWork::new(true);
    let mut proven_parent_chain = false;
    let needs_start_dir =
        base.is_some() || !input.starts_with('/') || flags.beneath() || flags.in_root();
    let owned_boundary: Option<ResolvedPath>;
    let (boundary, mut current): (&ResolvedPath, ResolvedPath) = if !needs_start_dir {
        (&root, root.clone())
    } else {
        let start_dir = match base {
            Some(dir) => {
                let canonical = locks.view().canonical_same_mount(dir)?;
                if !canonical.inode.is_dir() {
                    return Err(FsError::NotDir);
                }
                canonical
            }
            None => {
                let cwd = handle_path(&context.fs.cwd, locks.view())?;
                if (!input.starts_with('/') || flags.beneath() || flags.in_root())
                    && !cwd.mount.is_detached()
                    && !is_beneath_counted(&mut work, &cwd, &root, locks, false)?
                {
                    return Err(FsError::PermDenied);
                }
                cwd
            }
        };
        if flags.beneath() || flags.in_root() {
            let initial = start_dir.clone();
            owned_boundary = Some(start_dir);
            (owned_boundary.as_ref().unwrap(), initial)
        } else {
            let initial = if input.starts_with('/') {
                root.clone()
            } else {
                start_dir
            };
            (&root, initial)
        }
    };
    locks.reject_blocking_if_borrowed(current.mount.fs.is_userspace_blocking())?;
    // A stored cwd/root is already an exact mount/inode capability. A later
    // overmount must not retarget it; only a name lookup enters a mount edge.
    // Borrow `input` directly with zero heap allocation; allocate an owned
    // buffer only if a symlink expansion actually occurs.
    if clear_expire {
        current.mount.clear_expire_mark();
    }
    let mut pending_owned: Option<String> = None;
    let mut cursor = 0;
    let mut symlinks = 0;
    let mut all_static_fs = is_static_topology_fs(&current.mount.fs);
    let track_parent = force_parent
        || context
            .landlock_domain
            .as_deref()
            .is_some_and(|d| d.has_fs_restrictions());
    let mut last_parent_dir: Option<ResolvedPath> = None;
    let mut last_leaf: Option<crate::traits::PinnedLeafName> = None;
    let mut last_step: Option<(ResolvedPath, ExecEntryName)> = None;
    let mut carried_exec: Option<(Arc<ExecFileHandle>, String)> = None;
    loop {
        let pending: &str = pending_owned.as_deref().unwrap_or(input);
        while pending.as_bytes().get(cursor) == Some(&b'/') {
            cursor += 1;
        }
        if cursor == pending.len() {
            if pending.ends_with('/') && !current.inode.is_dir() {
                return Err(FsError::NotDir);
            }
            if want_canonical {
                if let Some((orig_handle, orig_fallback)) = carried_exec {
                    let canonical = if let Some(loc) = orig_handle.location() {
                        match render_entry_counted(
                            &mut work,
                            &loc.parent,
                            loc.name.as_str(),
                            &root,
                            locks,
                        ) {
                            Ok(path) => Some(path),
                            Err(FsError::NotFound | FsError::NameTooLong) => {
                                (!orig_fallback.is_empty()).then_some(orig_fallback)
                            }
                            Err(err) => return Err(err),
                        }
                    } else if !orig_fallback.is_empty() {
                        Some(orig_fallback)
                    } else {
                        None
                    };
                    return Ok((
                        Resolution::Found(current),
                        canonical,
                        ExecBinding::ReusedHandle(orig_handle),
                        false,
                        last_parent_dir,
                        last_leaf,
                    ));
                }
            }
            let canonical = if want_canonical {
                if let Some((ref parent_dir, ref leaf)) = last_step {
                    match render_entry_counted(&mut work, parent_dir, leaf.as_str(), &root, locks) {
                        Ok(path) => Some(path),
                        Err(FsError::NotFound | FsError::NameTooLong) => None,
                        Err(err) => return Err(err),
                    }
                } else if current.inode.is_dir() {
                    match render_directory_counted(&mut work, &current, &root, locks) {
                        Ok(path) => Some(path),
                        Err(FsError::NotFound | FsError::NameTooLong) => None,
                        Err(err) => return Err(err),
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let binding = if want_canonical {
                ExecBinding::NewLocation(last_step)
            } else {
                ExecBinding::NewLocation(None)
            };
            return Ok((
                Resolution::Found(current),
                canonical,
                binding,
                all_static_fs && symlinks == 0,
                last_parent_dir,
                last_leaf,
            ));
        }
        let end = pending[cursor..]
            .find('/')
            .map(|end| cursor + end)
            .unwrap_or(pending.len());
        let component = &pending[cursor..end];
        let rest = pending[end..].trim_start_matches('/');
        let is_last = rest.is_empty();
        let trailing_slash = is_last && end < pending.len();
        if !current.inode.is_dir() {
            return Err(FsError::NotDir);
        }
        let cur_blocking = current.mount.fs.is_userspace_blocking();
        {
            let dac = locks.with_released_if(cur_blocking, || current.inode.dac_meta())?;
            if !context.permits_dac_on_mount(&current.mount, &dac, false, false, true) {
                return Err(FsError::PermDenied);
            }
        }
        if component.len() > 255 {
            return Err(FsError::NameTooLong);
        }
        if component == "." {
            last_step = None;
            last_parent_dir = None;
            last_leaf = None;
            carried_exec = None;
            cursor = end;
            continue;
        }
        if component == ".." {
            last_step = None;
            last_parent_dir = None;
            last_leaf = None;
            carried_exec = None;
            if current.same(&boundary) {
                if flags.beneath() {
                    return Err(FsError::CrossDev);
                }
                // The clamp still performed DAC and consumed a component.
                work.visit()?;
            } else if let Some((up, _, _)) = parent_with_locks_raw(
                &mut work,
                &current,
                boundary,
                locks,
                false,
                true,
                flags.no_xdev(),
            )? {
                // A successful same-mount ancestry walk also proved each
                // successive parent on its way to the boundary. Only reuse
                // that suffix for consecutive ".." under uninterrupted
                // topology protection. Always perform DAC and the real
                // parent lookup, including the mount and NO_XDEV checks.
                if !proven_parent_chain || !work.same_chain(&current, &up, locks) {
                    check_bind_parent(&mut work, &current, &up, locks)?;
                    if (flags.beneath()
                        || flags.in_root()
                        || context.fs.chrooted
                        || locks.touched_blocking())
                        && !up.mount.is_detached()
                        && !is_beneath_counted(&mut work, &up, boundary, locks, false)?
                    {
                        return Err(if flags.beneath() || flags.in_root() {
                            FsError::CrossDev
                        } else {
                            FsError::NotFound
                        });
                    }
                }
                proven_parent_chain = work.same_chain(&current, &up, locks);
                current = up;
                if clear_expire {
                    current.mount.clear_expire_mark();
                }
            } else if flags.beneath() {
                return Err(FsError::CrossDev);
            }
            cursor = end;
            continue;
        }
        // A named component, including a symlink or magic link, can
        // select a different parent chain even on the same mount.
        proven_parent_chain = false;
        if lsm::has_path_hash_hooks() {
            lsm::hook_file_lookup(
                &context.subject,
                current.inode.ino(),
                crate::manager::hash_path(component),
            )
            .map_err(|_| FsError::PermDenied)?;
        }
        let inode = match locks.with_released_if(cur_blocking, || {
            crate::cache::lookup_cached(&current.mount.fs, &current.inode, component)
        }) {
            Ok(inode) => inode,
            Err(FsError::NotFound) if allow_missing && is_last && !trailing_slash => {
                return Ok((
                    Resolution::Missing {
                        parent: current,
                        name: crate::types::try_dirent_name(component)?,
                    },
                    None,
                    ExecBinding::NewLocation(None),
                    false,
                    None,
                    None,
                ));
            }
            Err(error) => return Err(error),
        };
        if inode.fs_id() != current.mount.fs.fs_id() {
            return Err(FsError::CrossDev);
        }
        let parent_ino_for_cross = current.inode.ino();
        if !want_canonical && !track_parent && !inode.is_symlink() {
            current.inode = inode;
            current.epoch = locks.view().epoch;
            current = cross_down_with_locks(
                current,
                Some((parent_ino_for_cross, component)),
                locks,
                context,
                flags.no_xdev(),
                clear_expire,
            )?;
            if all_static_fs && !is_static_topology_fs(&current.mount.fs) {
                all_static_fs = false;
            }
            carried_exec = None;
            cursor = end;
            continue;
        }
        let epoch_now = locks.view().epoch;
        let next = cross_down_with_locks(
            ResolvedPath {
                mount: current.mount.clone(),
                inode,
                epoch: epoch_now,
            },
            Some((parent_ino_for_cross, component)),
            locks,
            context,
            flags.no_xdev(),
            clear_expire,
        )?;
        if all_static_fs && !is_static_topology_fs(&next.mount.fs) {
            all_static_fs = false;
        }
        if next.inode.is_symlink() {
            if is_last && !trailing_slash {
                match final_link {
                    FinalLink::Return => {
                        let canonical = if want_canonical {
                            match render_entry_counted(&mut work, &current, component, &root, locks)
                            {
                                Ok(path) => Some(path),
                                Err(FsError::NotFound | FsError::NameTooLong) => None,
                                Err(err) => return Err(err),
                            }
                        } else {
                            None
                        };
                        let binding = if want_canonical {
                            ExecBinding::NewLocation(Some((
                                current.clone(),
                                ExecEntryName::try_new(component)?,
                            )))
                        } else {
                            ExecBinding::NewLocation(None)
                        };
                        let parent_out = if track_parent { Some(current) } else { None };
                        let leaf_out = if track_parent {
                            crate::traits::PinnedLeafName::from_path(component)
                        } else {
                            None
                        };
                        return Ok((
                            Resolution::Found(next),
                            canonical,
                            binding,
                            false,
                            parent_out,
                            leaf_out,
                        ));
                    }
                    FinalLink::Reject => return Err(FsError::SymlinkLoop),
                    FinalLink::Follow => {}
                }
            }
            if flags.no_symlinks() || (flags.no_magiclinks() && next.inode.is_magiclink()) {
                return Err(FsError::SymlinkLoop);
            }
            if next.mount.is_nosymfollow() {
                return Err(FsError::SymlinkLoop);
            }
            // Linux `fs.protected_symlinks = 1`: inside a sticky world-writable
            // directory (e.g. `/tmp`, mode 01777), forbid following symlinks not
            // owned by either the caller (`fsuid`) or the containing directory owner.
            if !next.inode.is_magiclink() {
                let dir_stat = locks
                    .with_released_if(current.mount.fs.is_userspace_blocking(), || {
                        current.inode.stat()
                    })?;
                if (dir_stat.mode.perm & 0o1002) == 0o1002 {
                    let sym_stat = locks
                        .with_released_if(next.mount.fs.is_userspace_blocking(), || {
                            next.inode.stat()
                        })?;
                    let dir_uid = current.mount.map_uid_from_fs(dir_stat.uid);
                    let sym_uid = next.mount.map_uid_from_fs(sym_stat.uid);
                    let allowed = match sym_uid {
                        Some(suid) => context.fsuid == Some(suid) || dir_uid == Some(suid),
                        None => false,
                    };
                    if !allowed {
                        return Err(FsError::PermDenied);
                    }
                }
            }
            symlinks += 1;
            if symlinks > 40 {
                return Err(FsError::SymlinkLoop);
            }
            // N4: Follow `/proc/[pid]/exe` as a Linux magiclink directly to the
            // process's pinned executed file object rather than re-walking its
            // stored pathname, so replacing/renaming/unlinking the path never
            // redirects `open("/proc/pid/exe")` to a different binary.
            if let Some(proc_exe) = next
                .inode
                .as_any()
                .downcast_ref::<crate::procfs::ProcPidExeInode>()
            {
                if flags.beneath() || flags.in_root() {
                    return Err(FsError::CrossDev);
                }
                let (magic_handle, magic_fallback) = proc_exe.resolve_handle()?;
                if flags.no_xdev() && magic_handle.target.mount.id != next.mount.id {
                    return Err(FsError::CrossDev);
                }
                current = locks.view().canonical_same_mount(&magic_handle.target)?;
                locks.reject_if_userspace_blocking_disallowed(
                    current.mount.fs.is_userspace_blocking(),
                )?;
                if clear_expire {
                    current.mount.clear_expire_mark();
                }
                last_step = None;
                last_parent_dir = if track_parent {
                    magic_handle.location().map(|loc| loc.parent.clone())
                } else {
                    None
                };
                last_leaf = None;
                carried_exec = if want_canonical {
                    Some((magic_handle, magic_fallback))
                } else {
                    None
                };
                cursor = end;
                continue;
            }
            // Follow `/proc/[pid]/ns/<type>` as a Linux magiclink directly
            // to an openable nsfs target inode pinned to the target namespace.
            if let Some(proc_ns) = next
                .inode
                .as_any()
                .downcast_ref::<crate::procfs::ProcPidNsEntryInode>()
            {
                if flags.beneath() || flags.in_root() || flags.no_xdev() {
                    return Err(FsError::CrossDev);
                }
                let target_inode = proc_ns.resolve_target_inode()?;
                if track_parent {
                    last_parent_dir = Some(current);
                    last_leaf = None;
                }
                current = ResolvedPath {
                    mount: Arc::clone(&next.mount),
                    inode: target_inode,
                    epoch: locks.view().epoch,
                };
                if clear_expire {
                    current.mount.clear_expire_mark();
                }
                last_step = None;
                carried_exec = None;
                cursor = end;
                continue;
            }
            // Follow `/proc/[pid]/cwd` and `/proc/[pid]/root` as Linux magiclinks
            // directly to the target process's saved directory handle without
            // re-entrantly invoking `VFS::getcwd()` under the held `ViewLock`.
            if let Some(proc_path_link) = next
                .inode
                .as_any()
                .downcast_ref::<crate::procfs::ProcPidPathLinkInode>()
            {
                if flags.beneath() || flags.in_root() {
                    return Err(FsError::CrossDev);
                }
                let dir_handle = proc_path_link.resolve_magic_dir()?;
                let target = handle_path(&dir_handle, locks.view())?;
                if flags.no_xdev() && target.mount.id != next.mount.id {
                    return Err(FsError::CrossDev);
                }
                current = target;
                locks.reject_if_userspace_blocking_disallowed(
                    current.mount.fs.is_userspace_blocking(),
                )?;
                if clear_expire {
                    current.mount.clear_expire_mark();
                }
                all_static_fs = false;
                last_step = None;
                last_parent_dir = None;
                last_leaf = None;
                carried_exec = None;
                cursor = end;
                continue;
            }
            // Follow `/dev/fd/<N>` and `/proc/[pid]/fd/<N>` as Linux magiclinks
            // directly to the FD's pinned `(mount, inode)` (supporting intermediate
            // directory traversal, releasable target `stat`, and reopening regular/
            // FIFO/device targets) or a non-symlink special/anonymous inode (e.g.
            // `memfd_create` for `runc` `execve("/proc/self/fd/N")`, pipes, PTYs).
            // Unwrap any per-open directory wrapper (e.g. FUSE/VirtIO-FS)
            // strictly INSIDE the lock-free `with_released_for_magic_fd`
            // closure so dropping the last strong reference to the wrapper can
            // never issue a blocking `FUSE_RELEASEDIR` while topology or
            // mount-view locks are held.
            let unwrap_magic_target = |target: crate::devfs::DevFdMagicTarget| match target {
                crate::devfs::DevFdMagicTarget::VfsPath {
                    mount,
                    inode,
                    parent_dir,
                    parent_leaf,
                } => {
                    let inode = inode.persistent_inode().unwrap_or(inode);
                    let parent_dir = parent_dir.map(|p| p.persistent_inode().unwrap_or(p));
                    crate::devfs::DevFdMagicTarget::VfsPath {
                        mount,
                        inode,
                        parent_dir,
                        parent_leaf,
                    }
                }
                crate::devfs::DevFdMagicTarget::Special(special) => {
                    let special = special.persistent_inode().unwrap_or(special);
                    crate::devfs::DevFdMagicTarget::Special(special)
                }
            };
            let magic_fd_target = if let Some(dev_fd) =
                next.inode
                    .as_any()
                    .downcast_ref::<crate::devfs::DevFdEntryInode>()
            {
                if flags.beneath() || flags.in_root() {
                    return Err(FsError::CrossDev);
                }
                Some(locks.with_released_for_magic_fd(|| {
                    dev_fd.resolve_magic_target().map(unwrap_magic_target)
                })?)
            } else if let Some(proc_fd) = next
                .inode
                .as_any()
                .downcast_ref::<crate::procfs::ProcPidFdSymlink>()
            {
                if flags.beneath() || flags.in_root() {
                    return Err(FsError::CrossDev);
                }
                Some(locks.with_released_for_magic_fd(|| {
                    proc_fd.resolve_magic_target().map(unwrap_magic_target)
                })?)
            } else {
                None
            };
            if let Some(magic_target) = magic_fd_target {
                match magic_target {
                    crate::devfs::DevFdMagicTarget::VfsPath {
                        mount,
                        inode: target_inode,
                        parent_dir,
                        parent_leaf,
                    } => {
                        if flags.no_xdev() && mount.id != next.mount.id {
                            return Err(FsError::CrossDev);
                        }
                        let target = ResolvedPath {
                            mount,
                            inode: target_inode,
                            epoch: locks.view().epoch,
                        };
                        current = locks.view().canonical_same_mount(&target).unwrap_or(target);
                        // Enforce userspace-blocking rejection IMMEDIATELY upon
                        // landing on the descriptor's target mount, BEFORE any
                        // parent lookup, stat, or directory check can issue an RPC.
                        locks.reject_if_userspace_blocking_disallowed(
                            current.mount.fs.is_userspace_blocking(),
                        )?;
                        if clear_expire {
                            current.mount.clear_expire_mark();
                        }
                        all_static_fs = false;
                        last_step = None;
                        let (resolved_parent, resolved_leaf) = if track_parent {
                            if let Some(p) = parent_dir {
                                if !current.mount.root_inode().is_dir() {
                                    let resolved_bind = base_single_file_bind_mount_with_parent(
                                        locks.view(),
                                        &current.mount,
                                    )
                                    .and_then(|(base_bm, parent_mount)| {
                                        let cov = base_bm.covered.as_ref()?;
                                        let valid = if parent_mount.fs.is_userspace_blocking() {
                                            p.is_dir() && p.fs_id() == cov.fs_id()
                                        } else {
                                            parent_still_contains_child(&parent_mount, &p, cov)
                                        };
                                        valid.then_some(ResolvedPath {
                                            mount: parent_mount,
                                            inode: p,
                                            epoch: current.epoch,
                                        })
                                    });
                                    (resolved_bind, None)
                                } else {
                                    let blocking = current.mount.fs.is_userspace_blocking();
                                    let matched_leaf = parent_leaf
                                        .as_ref()
                                        .and_then(|l| l.as_str())
                                        .is_some_and(|leaf_str| {
                                            locks
                                                .with_released_if(blocking, || {
                                                    current.mount.fs.lookup(&p, leaf_str)
                                                })
                                                .is_ok_and(|cur| {
                                                    cur.ino() == current.inode.ino()
                                                        && cur.fs_id() == current.inode.fs_id()
                                                })
                                        });
                                    if matched_leaf {
                                        (
                                            Some(ResolvedPath {
                                                mount: current.mount.clone(),
                                                inode: p,
                                                epoch: current.epoch,
                                            }),
                                            parent_leaf,
                                        )
                                    } else {
                                        // If a pinned leaf name no longer resolves to `current.inode`,
                                        // only retain `p` when `nlink == 1` (same-directory rename);
                                        // a surviving hard link (`nlink > 1`) must never pin a stale parent.
                                        let allow_inode_fallback = parent_leaf.is_none()
                                            || locks
                                                .with_released_if(blocking, || current.inode.stat())
                                                .is_ok_and(|st| st.nlink == 1);
                                        if allow_inode_fallback
                                            && parent_still_contains_child(
                                                &current.mount,
                                                &p,
                                                &current.inode,
                                            )
                                        {
                                            (
                                                Some(ResolvedPath {
                                                    mount: current.mount.clone(),
                                                    inode: p,
                                                    epoch: current.epoch,
                                                }),
                                                None,
                                            )
                                        } else {
                                            (None, None)
                                        }
                                    }
                                }
                            } else {
                                (None, None)
                            }
                        } else {
                            (None, None)
                        };
                        last_parent_dir = resolved_parent;
                        last_leaf = resolved_leaf;
                        carried_exec = None;
                        cursor = end;
                        continue;
                    }
                    crate::devfs::DevFdMagicTarget::Special(special_inode) => {
                        if flags.no_xdev() {
                            return Err(FsError::CrossDev);
                        }
                        if !is_last || trailing_slash {
                            return Err(FsError::NotDir);
                        }
                        if track_parent {
                            last_parent_dir = Some(current);
                        }
                        current = ResolvedPath {
                            mount: Arc::clone(&next.mount),
                            inode: special_inode,
                            epoch: locks.view().epoch,
                        };
                        if clear_expire {
                            current.mount.clear_expire_mark();
                        }
                        all_static_fs = false;
                        last_step = None;
                        carried_exec = None;
                        cursor = end;
                        continue;
                    }
                }
            }
            let next_blocking = next.mount.fs.is_userspace_blocking();
            let stat = locks.with_released_if(next_blocking, || next.inode.stat())?;
            if stat.size > 4096 {
                return Err(FsError::NameTooLong);
            }
            let mut bytes = alloc::vec::Vec::new();
            bytes.try_reserve_exact(4097).map_err(|_| FsError::NoMem)?;
            bytes.resize(4097, 0);
            let length =
                locks.with_released_if(next_blocking, || next.inode.read_at(0, &mut bytes))?;
            if length >= bytes.len() {
                return Err(FsError::NameTooLong);
            }
            let target = core::str::from_utf8(&bytes[..length]).map_err(|_| FsError::Invalid)?;
            validate_path(target)?;
            if target.starts_with('/') {
                if flags.beneath() {
                    return Err(FsError::CrossDev);
                }
                if flags.no_xdev() && next.mount.id != boundary.mount.id {
                    return Err(FsError::CrossDev);
                }
                current = (*boundary).clone();
            }
            let mut expanded = String::new();
            let length = target
                .len()
                .checked_add(rest.len() + usize::from(end < pending.len()))
                .ok_or(FsError::NameTooLong)?;
            if length > 4096 {
                return Err(FsError::NameTooLong);
            }
            expanded
                .try_reserve_exact(length)
                .map_err(|_| FsError::NoMem)?;
            expanded.push_str(target);
            if end < pending.len() {
                expanded.push('/');
                expanded.push_str(rest);
            }
            last_step = None;
            last_parent_dir = None;
            last_leaf = None;
            carried_exec = None;
            pending_owned = Some(expanded);
            cursor = 0;
        } else {
            if want_canonical {
                last_step = Some((current.clone(), ExecEntryName::try_new(component)?));
            }
            if track_parent {
                last_parent_dir = Some(current);
                last_leaf = crate::traits::PinnedLeafName::from_path(component);
            }
            carried_exec = None;
            current = next;
            cursor = end;
        }
    }
}

pub(crate) fn resolve_parent(
    context: &OperationContext,
    view: &MountView,
    path: &str,
) -> Result<(ResolvedPath, String, bool), FsError> {
    resolve_parent_at(context, view, None, path)
}

pub(crate) fn resolve_parent_locks(
    context: &OperationContext,
    locks: &mut ViewLock<'_>,
    path: &str,
) -> Result<(ResolvedPath, String, bool), FsError> {
    resolve_parent_at_locks(context, locks, None, path)
}

pub(crate) fn resolve_parent_at(
    context: &OperationContext,
    view: &MountView,
    base: Option<&ResolvedPath>,
    path: &str,
) -> Result<(ResolvedPath, String, bool), FsError> {
    let mut locks = ViewLock::Borrowed(view);
    resolve_parent_at_locks(context, &mut locks, base, path)
}

pub(crate) fn resolve_parent_at_locks(
    context: &OperationContext,
    locks: &mut ViewLock<'_>,
    base: Option<&ResolvedPath>,
    path: &str,
) -> Result<(ResolvedPath, String, bool), FsError> {
    validate_path(path)?;
    let trailing = path.ends_with('/');
    let trimmed = path.trim_end_matches('/');
    let (prefix, name) = match trimmed.rsplit_once('/') {
        Some(("", name)) => ("/", name),
        Some(pair) => pair,
        None => (".", trimmed),
    };
    if name.is_empty() {
        return Err(FsError::Busy);
    }
    if name == "." || name == ".." {
        return Err(FsError::Invalid);
    }
    if name.len() > 255 {
        return Err(FsError::NameTooLong);
    }
    let parent = resolve_at_locks(
        context,
        locks,
        base,
        prefix,
        ResolveFlags::empty(),
        FinalLink::Follow,
        false,
    )?
    .found()?;
    if !parent.inode.is_dir() {
        return Err(FsError::NotDir);
    }
    let blocking = parent.mount.fs.is_userspace_blocking();
    let st = locks.with_released_if(blocking, || parent.inode.stat())?;
    if !context.permits_on_mount(&parent.mount, &st, false, false, true) {
        return Err(FsError::PermDenied);
    }
    Ok((parent, crate::types::try_dirent_name(name)?, trailing))
}

/// Parent resolver for directory/node creation (`mkdir`, `mkdirat`, `mknod`).
///
/// Mirrors Linux `fs/namei.c:filename_create()`: when the final component is
/// `"."`, `".."`, or `"/"` (empty after stripping trailing slashes), resolving
/// the target path itself yields `EEXIST` if it already exists, or the true
/// lookup error (`ENOENT` / `ENOTDIR` / `EACCES`) otherwise — never `EINVAL`
/// or `EBUSY` (which `rmdir` still preserves via `resolve_parent_at_locks`).
pub(crate) fn resolve_parent_for_create_at_locks(
    context: &OperationContext,
    locks: &mut ViewLock<'_>,
    base: Option<&ResolvedPath>,
    path: &str,
) -> Result<(ResolvedPath, String, bool), FsError> {
    match resolve_parent_at_locks(context, locks, base, path) {
        Ok(ok) => Ok(ok),
        Err(FsError::Invalid | FsError::Busy) => {
            let trimmed = path.trim_end_matches('/');
            let final_comp = match trimmed.rsplit_once('/') {
                Some((_, name)) => name,
                None => trimmed,
            };
            if final_comp.is_empty() || final_comp == "." || final_comp == ".." {
                let _existing = resolve_at_locks(
                    context,
                    locks,
                    base,
                    path,
                    ResolveFlags::empty(),
                    FinalLink::Follow,
                    false,
                )?
                .found()?;
                return Err(FsError::Exists);
            }
            Err(FsError::Invalid)
        }
        Err(err) => Err(err),
    }
}

pub(crate) fn resolve_parent_for_create_locks(
    context: &OperationContext,
    locks: &mut ViewLock<'_>,
    path: &str,
) -> Result<(ResolvedPath, String, bool), FsError> {
    resolve_parent_for_create_at_locks(context, locks, None, path)
}

pub(crate) fn resolve_parent_for_create(
    context: &OperationContext,
    view: &MountView,
    path: &str,
) -> Result<(ResolvedPath, String, bool), FsError> {
    let mut locks = ViewLock::Borrowed(view);
    resolve_parent_for_create_at_locks(context, &mut locks, None, path)
}

pub(crate) fn resolve_parent_for_create_at(
    context: &OperationContext,
    view: &MountView,
    base: Option<&ResolvedPath>,
    path: &str,
) -> Result<(ResolvedPath, String, bool), FsError> {
    let mut locks = ViewLock::Borrowed(view);
    resolve_parent_for_create_at_locks(context, &mut locks, base, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parent_work_budget_cannot_wrap_or_reset_on_recheck() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let mut work = ParentWork::new(true);
        work.remaining = 1;
        assert_eq!(work.visit(), Ok(()));
        assert_eq!(work.visit(), Err(FsError::NameTooLong));
        assert_eq!(work.visit(), Err(FsError::NameTooLong));
    }

    #[test]
    fn reverse_path_matches_prepend_reference() {
        let mut rng = 0x5eed_u64;
        for case in 0..2048 {
            let mut actual = ReversePath::new();
            let mut expected = String::new();
            for step in 0..80 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let names = ["", "a", "文件", "café", "🦀", "long-component"];
                let name = names[rng as usize % names.len()].repeat((rng >> 8) as usize % 32);
                let result = actual.push_component(&name);
                if name.is_empty() {
                    assert_eq!(result, Ok(()));
                } else if expected.len() + name.len() + 1 > 4096 {
                    assert_eq!(result, Err(FsError::NameTooLong));
                } else {
                    assert_eq!(result, Ok(()));
                    expected = alloc::format!("/{name}{expected}");
                }
                // Continue after rejected additions to verify atomic failure.
                assert_eq!(actual.0.len(), expected.len(), "case {case} step {step}");
            }
            if expected.is_empty() {
                expected.push('/');
            }
            assert_eq!(actual.finish().unwrap(), expected, "case {case}");
        }
    }

    #[test]
    fn reverse_path_preserves_utf8_root_and_length_limit() {
        assert_eq!(ReversePath::new().finish().unwrap(), "/");
        let mut path = ReversePath::new();
        path.push_component("文件").unwrap();
        path.push_component("").unwrap();
        path.push_component("café").unwrap();
        assert_eq!(path.finish().unwrap(), "/café/文件");

        let mut path = ReversePath::new();
        for _ in 0..2048 {
            path.push_component("x").unwrap();
        }
        assert_eq!(path.push_component("y"), Err(FsError::NameTooLong));
        let rendered = path.finish().unwrap();
        assert_eq!(rendered.len(), 4096);
        assert!(rendered.as_bytes().chunks_exact(2).all(|p| p == b"/x"));

        let mut path = ReversePath::new();
        assert_eq!(
            path.push_component(&"x".repeat(4096)),
            Err(FsError::NameTooLong)
        );
        assert_eq!(path.finish().unwrap(), "/");
    }

    #[test]
    fn root_epoch_exhaustion_never_wraps_or_reuses_a_selection() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let counter = AtomicU64::new(u64::MAX - 1);
        assert_eq!(allocate_root_epoch(&counter), Ok(u64::MAX - 1));
        for _ in 0..3 {
            assert_eq!(allocate_root_epoch(&counter), Err(FsError::NoMem));
            assert_eq!(counter.load(Ordering::Relaxed), u64::MAX);
        }

        let mut escaped = mm::AdmittedString::new(HeapClass::Procfs);
        write_escaped_mount_field(&mut escaped, "/mnt/build cache\tline\nback\\slash")
            .expect("escape mount field");
        assert_eq!(
            escaped.as_str(),
            "/mnt/build\\040cache\\011line\\012back\\134slash"
        );
    }
}
