//! S7: Shared Resource Accounting Ledger (Contract Frozen — Issue #685).
//!
//! Single fallible, generation- and RAII-checked resource accounting primitive
//! shared across `mm`, `kernel_core`, `vfs`, `ipc`, `net`, and kernel drivers.
//!
//! # Frozen Contract
//!
//! ## 1. Owner-Key Taxonomy ([`OwnerKey`] / [`ResourcePrincipal`])
//! - [`OwnerKey::RealHostUid`]: `user_struct`-scoped rlimits & MM/IPC/VFS ownership
//!   (MM heap owner budget, futex buckets, advisory `flock`, `RLIMIT_MSGQUEUE`,
//!   `RLIMIT_SIGPENDING`).
//! - [`OwnerKey::EffectiveHostUid`]: per-user DoS quotas on descriptor/socket/backing
//!   objects (namespaces, `epoll`, `eventfd`/`timerfd`/`signalfd`/`pidfd`,
//!   `inotify`/`fanotify` instances & watches/marks, `AF_UNIX` & `SCM_RIGHTS`,
//!   `AF_NETLINK`, `AF_VSOCK`, DRM dumb/PRIME backings).
//! - [`OwnerKey::FsHostUid`]: VFS metadata quotas (VFS `xattr`).
//! - [`OwnerKey::UserNsUid`]: namespace-scoped `(user_ns_id, uid)` rlimits (`RLIMIT_NPROC`).
//! - [`OwnerKey::IpcNamespace`]: per-IPC-namespace object caps (`shmmni`/`semmni`/`msgmni`/`queues_max`).
//! - [`OwnerKey::CgroupId`]: cgroup-scoped budgets.
//! - [`OwnerKey::KernelInternal`]: internal metadata (e.g. OverlayFS xattr markers),
//!   charged only against global ceilings, never per-owner quotas.
//!
//! ## 2. Root-Reserve Policy
//! [`ResourcePrincipal::eligible_for_root_reserve`] is `true` **only** for host UID `0`
//! operating directly inside the initial user namespace (`in_initial_user_ns == true`)
//! or [`OwnerKey::KernelInternal`]. Nested `user_ns` root (even when mapped to host UID 0
//! or created by host UID 0) and unmapped UIDs ([`UNMAPPED_HOST_UID`]) are strictly
//! excluded from emergency root reserves.
//!
//! ## 3. Lock Ordering (S6 Coordination)
//! [`ResourceLedger`] sits at a pure leaf lock level (`LockLevel::ResourceLedger`),
//! strictly below subsystem table and object locks. It never acquires subsystem, PCB,
//! or credential locks; replaced `AdmittedMap` backings are retired outside the ledger
//! spinlock; and guard `Drop` is allocation-free. IRQ-safe / PCB-lock-nested paths
//! (`RLIMIT_SIGPENDING`, `AF_VSOCK`) use [`StaticAtomicLedger`].
//!
//! ## 4. Error Separation & Transfer Policy
//! Internal table growth OOM ([`LedgerError::OutOfMemory`]) is always distinct from
//! quota exhaustion ([`LedgerError::OwnerQuotaExceeded`], [`LedgerError::GlobalLimitExceeded`],
//! [`LedgerError::RootReserveProtected`]). Every guard declares an explicit
//! [`TransferPolicy`] (`CreationOwnerOnly` vs `Transferable`).

use alloc::sync::Arc;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use spin::Mutex;

use crate::admitted::{AdmittedMap, RetiredAdmittedMapCapacity};
use crate::heap_admission::HeapClass;

/// Sentinel host UID assigned when a task's UID has no mapping in its user
/// namespace. Always treated as unprivileged and never eligible for root reserve.
pub const UNMAPPED_HOST_UID: u32 = u32::MAX;

/// Sentinel slot index for [`StaticAtomicLedger`] indicating an uncharged
/// (override-allowed) entry.
pub const STATIC_SLOT_UNCHARGED: u16 = u16::MAX;

/// Canonical owner-identity taxonomy (S7 contract §2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OwnerKey {
    /// Real host UID (`ruid` mapped to the initial user namespace).
    RealHostUid(u32),
    /// Effective host UID (`euid` mapped to the initial user namespace).
    EffectiveHostUid(u32),
    /// Filesystem host UID (`fsuid` mapped to the initial user namespace).
    FsHostUid(u32),
    /// Namespace-scoped `(user_ns_id, ns_uid)` pair (e.g. `RLIMIT_NPROC`).
    UserNsUid { user_ns_id: u64, uid: u32 },
    /// IPC namespace ID (e.g. `shmmni`, `semmni`, `msgmni`, `queues_max`).
    IpcNamespace(u64),
    /// Cgroup ID for cgroup-scoped resource budgets.
    CgroupId(u64),
    /// Kernel-internal metadata (subject to global ceilings only, exempt from
    /// per-owner quotas and per-owner map allocation).
    KernelInternal,
}

impl OwnerKey {
    /// Extract the numeric host UID if this key represents a host-UID principal.
    #[inline]
    pub const fn host_uid(self) -> Option<u32> {
        match self {
            Self::RealHostUid(u) | Self::EffectiveHostUid(u) | Self::FsHostUid(u) => Some(u),
            Self::UserNsUid { .. }
            | Self::IpcNamespace(_)
            | Self::CgroupId(_)
            | Self::KernelInternal => None,
        }
    }

    /// True iff this owner is kernel-internal metadata.
    #[inline]
    pub const fn is_kernel_internal(self) -> bool {
        matches!(self, Self::KernelInternal)
    }
}

/// Canonical charging principal combining an [`OwnerKey`] with explicit
/// initial-`user_ns` provenance for root-reserve eligibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourcePrincipal {
    pub owner: OwnerKey,
    pub in_initial_user_ns: bool,
}

impl ResourcePrincipal {
    /// Construct a principal keyed by effective host UID.
    ///
    /// Unmapped UIDs (`UNMAPPED_HOST_UID`) are forced to `in_initial_user_ns = false`.
    #[inline]
    pub const fn effective_host_uid(uid: u32, in_initial_user_ns: bool) -> Self {
        Self {
            owner: OwnerKey::EffectiveHostUid(uid),
            in_initial_user_ns: in_initial_user_ns && uid != UNMAPPED_HOST_UID,
        }
    }

    /// Construct a principal keyed by real host UID.
    ///
    /// Unmapped UIDs (`UNMAPPED_HOST_UID`) are forced to `in_initial_user_ns = false`.
    #[inline]
    pub const fn real_host_uid(uid: u32, in_initial_user_ns: bool) -> Self {
        Self {
            owner: OwnerKey::RealHostUid(uid),
            in_initial_user_ns: in_initial_user_ns && uid != UNMAPPED_HOST_UID,
        }
    }

    /// Construct a principal keyed by filesystem host UID (`fsuid`).
    ///
    /// Unmapped UIDs (`UNMAPPED_HOST_UID`) are forced to `in_initial_user_ns = false`.
    #[inline]
    pub const fn fs_host_uid(uid: u32, in_initial_user_ns: bool) -> Self {
        Self {
            owner: OwnerKey::FsHostUid(uid),
            in_initial_user_ns: in_initial_user_ns && uid != UNMAPPED_HOST_UID,
        }
    }

    /// Construct a principal keyed by `(user_ns_id, uid)`.
    #[inline]
    pub const fn user_ns_uid(user_ns_id: u64, uid: u32, in_initial_user_ns: bool) -> Self {
        Self {
            owner: OwnerKey::UserNsUid { user_ns_id, uid },
            in_initial_user_ns: in_initial_user_ns && uid != UNMAPPED_HOST_UID,
        }
    }

    /// Construct a principal keyed by IPC namespace ID.
    #[inline]
    pub const fn ipc_namespace(ipc_ns_id: u64) -> Self {
        Self {
            owner: OwnerKey::IpcNamespace(ipc_ns_id),
            in_initial_user_ns: false,
        }
    }

    /// Construct a principal keyed by cgroup ID.
    #[inline]
    pub const fn cgroup(cgroup_id: u64) -> Self {
        Self {
            owner: OwnerKey::CgroupId(cgroup_id),
            in_initial_user_ns: false,
        }
    }

    /// Construct a kernel-internal principal (charged only against global limits).
    #[inline]
    pub const fn kernel_internal() -> Self {
        Self {
            owner: OwnerKey::KernelInternal,
            in_initial_user_ns: true,
        }
    }

    /// Canonical root-reserve rule (S7 contract §3):
    ///
    /// Returns `true` ONLY for host UID 0 operating directly inside the initial
    /// user namespace (`in_initial_user_ns == true`), or `KernelInternal`.
    /// Unprivileged nested `user_ns` root (and even a nested `user_ns` created
    /// by host UID 0) has `in_initial_user_ns == false` and is strictly excluded.
    #[inline]
    pub const fn eligible_for_root_reserve(self) -> bool {
        if !self.in_initial_user_ns {
            return false;
        }
        matches!(
            self.owner,
            OwnerKey::RealHostUid(0)
                | OwnerKey::EffectiveHostUid(0)
                | OwnerKey::FsHostUid(0)
                | OwnerKey::KernelInternal
        )
    }

    /// True iff this principal is kernel-internal metadata.
    #[inline]
    pub const fn is_kernel_internal(self) -> bool {
        self.owner.is_kernel_internal()
    }

    /// Extract the host UID if this principal uses a host-UID key.
    #[inline]
    pub const fn host_uid(self) -> Option<u32> {
        self.owner.host_uid()
    }
}

/// Named resource classes accounted through [`ResourceLedger`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceClass {
    NamespaceUser,
    NamespacePid,
    NamespaceMount,
    NamespaceIpc,
    NamespaceUts,
    NamespaceCgroup,
    NamespaceTime,
    NamespaceNet,
    EpollInstance,
    EventFdInstance,
    TimerFdInstance,
    SignalFdInstance,
    PidFdInstance,
    PtyPair,
    InotifyInstance,
    InotifyWatch,
    FanotifyInstance,
    FanotifyMark,
    SysvShmNs,
    SysvSemNs,
    SysvMsgNs,
    PosixMqNs,
    PosixMqBytes,
    UnixSocket,
    UnixInflightFd,
    NetlinkSocket,
    VsockSocket,
    DrmBackingBytes,
    VfsXattrBytes,
    SignalPending,
    RlimitNproc,
    PerfSampler,
    PosixTimer,
    RealItimer,
    Ext2DirtyPages,
    Ext2MappingBytes,
    Custom(&'static str),
}

/// Explicit ownership transfer policy for a charge guard (S7 contract §6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferPolicy {
    /// Charge stays pinned to the creation-time principal for its entire lifetime.
    CreationOwnerOnly,
    /// Charge may be atomically transferred to another principal via `try_transfer` / `try_update`.
    Transferable,
}

/// Quota enforcement policy supplied on each reservation/resize/transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuotaPolicy {
    /// Optional global ceiling across all owners combined.
    pub global_limit: Option<u64>,
    /// Global slots/bytes reserved exclusively for initial-`user_ns` host root.
    /// Applied only when `global_limit` is `Some(gl)` and `gl > root_reserve`.
    pub root_reserve: u64,
    /// Optional per-owner ceiling.
    pub per_owner_limit: Option<u64>,
    /// When `true`, principals eligible for root reserve bypass `per_owner_limit`
    /// and do not require a per-owner map row (preventing emergency root OOM).
    pub root_bypasses_per_owner: bool,
    /// Ownership transfer rule for the issued guard.
    pub transfer_policy: TransferPolicy,
}

impl QuotaPolicy {
    /// Standard per-UID DoS policy with a global ceiling, root reserve, and
    /// unprivileged per-owner cap (`root_bypasses_per_owner = true`,
    /// `TransferPolicy::CreationOwnerOnly`).
    #[inline]
    pub const fn global_with_root_reserve(
        global_limit: u64,
        root_reserve: u64,
        per_owner_limit: u64,
    ) -> Self {
        Self {
            global_limit: Some(global_limit),
            root_reserve,
            per_owner_limit: Some(per_owner_limit),
            root_bypasses_per_owner: true,
            transfer_policy: TransferPolicy::CreationOwnerOnly,
        }
    }

    /// Pure per-owner limit without a global cap (e.g. `RLIMIT_MSGQUEUE`,
    /// per-IPC-namespace `shmmni`/`semmni`/`msgmni`, per-UID inotify watches).
    #[inline]
    pub const fn per_owner_only(per_owner_limit: u64, root_bypasses_per_owner: bool) -> Self {
        Self {
            global_limit: None,
            root_reserve: 0,
            per_owner_limit: Some(per_owner_limit),
            root_bypasses_per_owner,
            transfer_policy: TransferPolicy::CreationOwnerOnly,
        }
    }

    /// Global ceiling plus per-owner share enforced on all non-kernel-internal
    /// owners (e.g. VFS xattr where UID 0 user writes still obey per-UID share
    /// while `OwnerKey::KernelInternal` obeys only the global ceiling).
    #[inline]
    pub const fn global_and_per_owner_all(global_limit: u64, per_owner_limit: u64) -> Self {
        Self {
            global_limit: Some(global_limit),
            root_reserve: 0,
            per_owner_limit: Some(per_owner_limit),
            root_bypasses_per_owner: false,
            transfer_policy: TransferPolicy::CreationOwnerOnly,
        }
    }

    /// Set the explicit [`TransferPolicy`].
    #[inline]
    pub const fn with_transfer_policy(mut self, transfer_policy: TransferPolicy) -> Self {
        self.transfer_policy = transfer_policy;
        self
    }

    /// Override whether initial-`user_ns` host root bypasses `per_owner_limit`.
    #[inline]
    pub const fn with_root_bypasses_per_owner(mut self, bypass: bool) -> Self {
        self.root_bypasses_per_owner = bypass;
        self
    }

    #[inline]
    const fn tracks_owner(self, principal: ResourcePrincipal) -> bool {
        if principal.is_kernel_internal() {
            return false;
        }
        if self.root_bypasses_per_owner && principal.eligible_for_root_reserve() {
            return false;
        }
        true
    }
}

/// Clean error separation between quota exhaustion and internal heap OOM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LedgerError {
    /// Per-owner quota or rlimit exceeded.
    OwnerQuotaExceeded,
    /// Global subsystem ceiling exceeded.
    GlobalLimitExceeded,
    /// Remaining global headroom is reserved for initial-`user_ns` host root.
    RootReserveProtected,
    /// Internal `AdmittedMap` allocation/growth failed (kernel heap OOM).
    OutOfMemory,
    /// `u64` arithmetic overflow.
    Overflow,
    /// Attempted ownership transfer on a `CreationOwnerOnly` guard.
    TransferNotAllowed,
    /// Fixed-slot [`StaticAtomicLedger`] has no free owner slots.
    SlotTableExhausted,
}

impl LedgerError {
    /// True iff this error is an internal table allocation failure (`ENOMEM`).
    #[inline]
    pub const fn is_oom(self) -> bool {
        matches!(self, Self::OutOfMemory)
    }

    /// True iff this error is a quota/limit refusal (not internal OOM).
    #[inline]
    pub const fn is_quota(self) -> bool {
        matches!(
            self,
            Self::OwnerQuotaExceeded
                | Self::GlobalLimitExceeded
                | Self::RootReserveProtected
                | Self::Overflow
                | Self::SlotTableExhausted
        )
    }
}

struct LedgerInner {
    global: u64,
    heap_class: HeapClass,
    owners: AdmittedMap<OwnerKey, u64>,
}

impl LedgerInner {
    const fn new(heap_class: HeapClass) -> Self {
        Self {
            global: 0,
            heap_class,
            owners: AdmittedMap::new(heap_class),
        }
    }

    #[inline]
    fn dec_owner_saturating(&mut self, owner: OwnerKey, amount: u64) {
        if amount == 0 {
            return;
        }
        let remove = if let Some(slot) = self.owners.get_mut(&owner) {
            *slot = slot.saturating_sub(amount);
            *slot == 0
        } else {
            false
        };
        if remove {
            let _ = self.owners.remove(&owner);
        }
    }

    #[inline]
    fn dec_owner(&mut self, owner: OwnerKey, amount: u64) {
        if amount == 0 {
            return;
        }
        let remove = if let Some(slot) = self.owners.get_mut(&owner) {
            debug_assert!(
                *slot >= amount,
                "resource ledger underflow for owner {:?}: used={} release={}",
                owner,
                *slot,
                amount
            );
            *slot = slot.saturating_sub(amount);
            *slot == 0
        } else {
            debug_assert!(
                false,
                "resource ledger release for missing owner {:?}",
                owner
            );
            false
        };
        if remove {
            let _ = self.owners.remove(&owner);
        }
    }
}

/// Shared leaf-lock resource accounting ledger.
///
/// Lock order: pure leaf lock (`LockLevel::ResourceLedger`). Never acquires any
/// subsystem table, object, credential, or PCB lock. Retired map backings from
/// fallible map growth are dropped strictly after releasing the internal mutex.
pub struct ResourceLedger {
    class: ResourceClass,
    generation: AtomicU64,
    global_used: AtomicU64,
    inner: Mutex<LedgerInner>,
}

impl ResourceLedger {
    /// Create a new `const`-initializable resource ledger backed by `heap_class`.
    pub const fn new(class: ResourceClass, heap_class: HeapClass) -> Self {
        Self {
            class,
            generation: AtomicU64::new(1),
            global_used: AtomicU64::new(0),
            inner: Mutex::new(LedgerInner::new(heap_class)),
        }
    }

    /// Return the resource class accounted by this ledger.
    #[inline]
    pub const fn class(&self) -> ResourceClass {
        self.class
    }

    /// Lock-free read of the current global charge.
    #[inline]
    pub fn global_used(&self) -> u64 {
        self.global_used.load(Ordering::Acquire)
    }

    /// Current charge recorded for `owner` (`0` if absent).
    #[inline]
    pub fn owner_used(&self, owner: OwnerKey) -> u64 {
        self.inner.lock().owners.get(&owner).copied().unwrap_or(0)
    }

    /// Number of currently tracked non-zero owner entries.
    #[inline]
    pub fn tracked_owner_count(&self) -> usize {
        self.inner.lock().owners.len()
    }

    /// Current generation counter of this ledger.
    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Run `f` while holding this ledger's leaf lock. Used by sysctl writers
    /// (e.g. `/proc/sys/user/max_*_namespaces`) to linearize limit reductions
    /// with concurrent `try_reserve` calls.
    #[inline]
    pub fn with_lock<R>(&self, f: impl FnOnce() -> R) -> R {
        let _guard = self.inner.lock();
        f()
    }

    /// Pure stateless policy check sharing the exact decision rules as [`Self::try_reserve`].
    pub fn check_policy_only(
        total_live: u64,
        owner_live: u64,
        principal: ResourcePrincipal,
        amount: u64,
        policy: QuotaPolicy,
    ) -> Result<(), LedgerError> {
        let next_global = total_live
            .checked_add(amount)
            .ok_or(LedgerError::Overflow)?;
        if let Some(gl) = policy.global_limit {
            if next_global > gl {
                return Err(LedgerError::GlobalLimitExceeded);
            }
            if !principal.eligible_for_root_reserve() && policy.root_reserve > 0 {
                let unpriv_cap = gl.saturating_sub(policy.root_reserve);
                if next_global > unpriv_cap {
                    return Err(LedgerError::RootReserveProtected);
                }
            }
        }
        if policy.tracks_owner(principal) {
            let next_owner = owner_live
                .checked_add(amount)
                .ok_or(LedgerError::Overflow)?;
            if let Some(limit) = policy.per_owner_limit {
                if next_owner > limit {
                    return Err(LedgerError::OwnerQuotaExceeded);
                }
            }
        }
        Ok(())
    }

    /// Allocation-free quota preflight matching [`Self::try_reserve`].
    ///
    /// Checks global limit, root reserve, and per-owner ceiling without growing
    /// the internal owner table, so callers can stage heap allocations before
    /// committing owner-table growth while still reporting quota refusals ahead
    /// of `ENOMEM`.
    pub fn check_reserve(
        &self,
        principal: ResourcePrincipal,
        amount: u64,
        policy: QuotaPolicy,
    ) -> Result<(), LedgerError> {
        self.check_reserve_with(principal, amount, || policy)
    }

    /// Variant of [`Self::check_reserve`] that evaluates `policy_fn` while
    /// holding this ledger's leaf lock.
    pub fn check_reserve_with(
        &self,
        principal: ResourcePrincipal,
        amount: u64,
        policy_fn: impl FnOnce() -> QuotaPolicy,
    ) -> Result<(), LedgerError> {
        let inner = self.inner.lock();
        let policy = policy_fn();
        let track_owner = policy.tracks_owner(principal);
        let cur_owner = if track_owner {
            inner.owners.get(&principal.owner).copied().unwrap_or(0)
        } else {
            0
        };
        Self::check_policy_only(inner.global, cur_owner, principal, amount, policy)
    }

    /// Fallibly reserve `amount` units for `principal` under `policy`, returning
    /// an RAII [`LedgerGuard`] that releases the charge automatically on `Drop`.
    pub fn try_reserve<'a>(
        &'a self,
        principal: ResourcePrincipal,
        amount: u64,
        policy: QuotaPolicy,
    ) -> Result<LedgerGuard<'a>, LedgerError> {
        self.try_reserve_with(principal, amount, || policy)
    }

    /// Variant of [`Self::try_reserve`] that evaluates `policy_fn` while holding
    /// this ledger's leaf lock, so live sysctl limit reductions (synchronized via
    /// [`Self::with_lock`]) are strictly linearized with concurrent
    /// check-and-increment transactions.
    pub fn try_reserve_with<'a>(
        &'a self,
        principal: ResourcePrincipal,
        amount: u64,
        policy_fn: impl FnOnce() -> QuotaPolicy,
    ) -> Result<LedgerGuard<'a>, LedgerError> {
        // Declared BEFORE locking so any retired backing is dropped strictly
        // outside `self.inner.lock()`.
        let mut retired: Option<RetiredAdmittedMapCapacity<OwnerKey, u64>> = None;

        let generation = self.generation.load(Ordering::Acquire);
        let track_owner: bool;
        let transfer_policy: TransferPolicy;

        {
            let mut inner = self.inner.lock();
            let policy = policy_fn();
            track_owner = policy.tracks_owner(principal);
            transfer_policy = policy.transfer_policy;
            let cur_owner = if track_owner {
                inner.owners.get(&principal.owner).copied().unwrap_or(0)
            } else {
                0
            };
            Self::check_policy_only(inner.global, cur_owner, principal, amount, policy)?;

            let next_global = inner
                .global
                .checked_add(amount)
                .ok_or(LedgerError::Overflow)?;

            if track_owner && amount > 0 {
                let next_owner = cur_owner.checked_add(amount).ok_or(LedgerError::Overflow)?;
                if let Some(slot) = inner.owners.get_mut(&principal.owner) {
                    *slot = next_owner;
                } else {
                    if let Some(prepared) = inner
                        .owners
                        .prepare_capacity_for(1)
                        .map_err(|_| LedgerError::OutOfMemory)?
                    {
                        retired = Some(
                            inner
                                .owners
                                .install_prepared_deferred(prepared)
                                .map_err(|_| LedgerError::OutOfMemory)?,
                        );
                    }
                    inner
                        .owners
                        .insert_unique_reserved(principal.owner, next_owner)
                        .expect("pre-reserved ledger owner slot must accept unique insert");
                }
            }

            inner.global = next_global;
            self.global_used.store(next_global, Ordering::Release);
        }
        drop(retired);

        Ok(LedgerGuard {
            ledger: self,
            principal,
            amount,
            generation,
            charged_owner: track_owner,
            transfer_policy,
        })
    }

    /// Fallibly reserve `amount` units for `principal` under `policy`, returning
    /// an owned `Arc`-backed RAII [`ArcLedgerGuard`] suitable for per-mount or
    /// dynamically-scoped ledgers whose entries outlive a single stack frame.
    pub fn try_reserve_arc(
        self: &Arc<Self>,
        principal: ResourcePrincipal,
        amount: u64,
        policy: QuotaPolicy,
    ) -> Result<ArcLedgerGuard, LedgerError> {
        let mut retired: Option<RetiredAdmittedMapCapacity<OwnerKey, u64>> = None;
        let generation = self.generation.load(Ordering::Acquire);
        let track_owner = policy.tracks_owner(principal);

        {
            let mut inner = self.inner.lock();
            let cur_owner = if track_owner {
                inner.owners.get(&principal.owner).copied().unwrap_or(0)
            } else {
                0
            };
            Self::check_policy_only(inner.global, cur_owner, principal, amount, policy)?;

            let next_global = inner
                .global
                .checked_add(amount)
                .ok_or(LedgerError::Overflow)?;

            if track_owner && amount > 0 {
                let next_owner = cur_owner.checked_add(amount).ok_or(LedgerError::Overflow)?;
                if let Some(slot) = inner.owners.get_mut(&principal.owner) {
                    *slot = next_owner;
                } else {
                    if let Some(prepared) = inner
                        .owners
                        .prepare_capacity_for(1)
                        .map_err(|_| LedgerError::OutOfMemory)?
                    {
                        retired = Some(
                            inner
                                .owners
                                .install_prepared_deferred(prepared)
                                .map_err(|_| LedgerError::OutOfMemory)?,
                        );
                    }
                    inner
                        .owners
                        .insert_unique_reserved(principal.owner, next_owner)
                        .expect("pre-reserved ledger owner slot must accept unique insert");
                }
            }

            inner.global = next_global;
            self.global_used.store(next_global, Ordering::Release);
        }
        drop(retired);

        Ok(ArcLedgerGuard {
            ledger: Arc::clone(self),
            principal,
            amount,
            generation,
            charged_owner: track_owner,
        })
    }

    /// Record a persistent (disk-backed) charge for `owner` without tying it to
    /// an in-RAM guard lifetime (e.g. on-disk Ext2 mapping blocks that outlive
    /// individual cached inode instances).
    ///
    /// When `ignore_oom` is `true` (used for emergency root / mount-seeded paths),
    /// an owner-table growth OOM still updates `global` rather than failing.
    pub fn try_charge_persistent(
        &self,
        owner: OwnerKey,
        amount: u64,
        ignore_oom: bool,
    ) -> Result<(), LedgerError> {
        if amount == 0 {
            return Ok(());
        }
        let mut retired: Option<RetiredAdmittedMapCapacity<OwnerKey, u64>> = None;
        {
            let mut inner = self.inner.lock();
            let next_global = inner
                .global
                .checked_add(amount)
                .ok_or(LedgerError::Overflow)?;
            if !owner.is_kernel_internal() {
                if let Some(slot) = inner.owners.get_mut(&owner) {
                    *slot = slot.checked_add(amount).ok_or(LedgerError::Overflow)?;
                } else {
                    match inner.owners.prepare_capacity_for(1) {
                        Ok(Some(prepared)) => {
                            match inner.owners.install_prepared_deferred(prepared) {
                                Ok(old) => {
                                    retired = Some(old);
                                    inner
                                        .owners
                                        .insert_unique_reserved(owner, amount)
                                        .expect("pre-reserved persistent owner slot");
                                }
                                Err(_) if ignore_oom => {}
                                Err(_) => return Err(LedgerError::OutOfMemory),
                            }
                        }
                        Ok(None) => {
                            inner
                                .owners
                                .insert_unique_reserved(owner, amount)
                                .expect("pre-reserved persistent owner slot");
                        }
                        Err(_) if ignore_oom => {}
                        Err(_) => return Err(LedgerError::OutOfMemory),
                    }
                }
            }
            inner.global = next_global;
            self.global_used.store(next_global, Ordering::Release);
        }
        drop(retired);
        Ok(())
    }

    /// Release a persistent (disk-backed) charge for `owner`. Allocation-free.
    pub fn release_persistent(&self, owner: OwnerKey, amount: u64) {
        if amount == 0 {
            return;
        }
        let mut inner = self.inner.lock();
        inner.global = inner.global.saturating_sub(amount);
        self.global_used.store(inner.global, Ordering::Release);
        if !owner.is_kernel_internal() {
            inner.dec_owner_saturating(owner, amount);
        }
    }

    /// Pre-reserve capacity in the owner table for `owner` so a subsequent
    /// post-commit `transfer_persistent` or `try_charge_persistent` for `owner`
    /// under an external serializer (e.g. `Ext2Fs::meta_lock`) cannot fail with
    /// OOM. Drops any retired table backing strictly outside the ledger lock.
    pub fn try_reserve_owner_slot(&self, owner: OwnerKey) -> Result<(), LedgerError> {
        if owner.is_kernel_internal() {
            return Ok(());
        }
        let mut retired: Option<RetiredAdmittedMapCapacity<OwnerKey, u64>> = None;
        {
            let mut inner = self.inner.lock();
            if !inner.owners.contains_key(&owner) {
                if let Some(prepared) = inner
                    .owners
                    .prepare_capacity_for(1)
                    .map_err(|_| LedgerError::OutOfMemory)?
                {
                    retired = Some(
                        inner
                            .owners
                            .install_prepared_deferred(prepared)
                            .map_err(|_| LedgerError::OutOfMemory)?,
                    );
                }
            }
        }
        drop(retired);
        Ok(())
    }

    /// Transfer a persistent (disk-backed) charge from `from` to `to` (e.g.
    /// `chown` on a file owning on-disk mapping blocks). Best-effort on table
    /// growth OOM: still debits `from` so ownership cannot leak.
    pub fn transfer_persistent(&self, from: OwnerKey, to: OwnerKey, amount: u64) {
        if amount == 0 || from == to {
            return;
        }
        let mut retired: Option<RetiredAdmittedMapCapacity<OwnerKey, u64>> = None;
        {
            let mut inner = self.inner.lock();
            // Credit destination before debiting source so removing the last
            // source row never discards freshly reserved map capacity.
            if !to.is_kernel_internal() {
                if let Some(slot) = inner.owners.get_mut(&to) {
                    *slot = slot.saturating_add(amount);
                } else if let Ok(prep) = inner.owners.prepare_capacity_for(1) {
                    let installed = match prep {
                        Some(prepared) => match inner.owners.install_prepared_deferred(prepared) {
                            Ok(old) => {
                                retired = Some(old);
                                true
                            }
                            Err(_) => false,
                        },
                        None => true,
                    };
                    if installed {
                        let _ = inner.owners.insert_unique_reserved(to, amount);
                    }
                }
            }
            if !from.is_kernel_internal() {
                inner.dec_owner_saturating(from, amount);
            }
        }
        drop(retired);
    }

    /// Clear all persistent entries and reset counters (dropping old map backing
    /// strictly outside the ledger spinlock).
    pub fn clear_persistent(&self) {
        let old_map = {
            let mut inner = self.inner.lock();
            let heap_class = inner.heap_class;
            inner.global = 0;
            self.global_used.store(0, Ordering::Release);
            core::mem::replace(&mut inner.owners, AdmittedMap::new(heap_class))
        };
        drop(old_map);
    }

    /// Atomically reserve `amount` units against the global counter AND every
    /// owner in `owners` (used for hierarchical namespace ancestor charging).
    ///
    /// Capacity for all new owner rows is pre-reserved BEFORE mutating any
    /// counter, so either every owner is charged or none is charged.
    ///
    /// Root-reserve eligibility holds ONLY when `in_initial_user_ns == true`
    /// and `owners` is empty (matching the S7 §3 nested-`user_ns` exclusion rule).
    pub fn try_reserve_multi<'a, const MAX_OWNERS: usize>(
        &'a self,
        owners: &[OwnerKey],
        in_initial_user_ns: bool,
        amount: u64,
        policy: QuotaPolicy,
    ) -> Result<MultiOwnerLedgerGuard<'a, MAX_OWNERS>, LedgerError> {
        self.try_reserve_multi_with(owners, in_initial_user_ns, amount, || policy)
    }

    /// Variant of [`Self::try_reserve_multi`] that evaluates `policy_fn` while
    /// holding this ledger's leaf lock, so live sysctl limit reductions
    /// (synchronized via [`Self::with_lock`]) are strictly linearized with
    /// concurrent check-and-increment transactions.
    pub fn try_reserve_multi_with<'a, const MAX_OWNERS: usize>(
        &'a self,
        owners: &[OwnerKey],
        in_initial_user_ns: bool,
        amount: u64,
        policy_fn: impl FnOnce() -> QuotaPolicy,
    ) -> Result<MultiOwnerLedgerGuard<'a, MAX_OWNERS>, LedgerError> {
        let mut retired: Option<RetiredAdmittedMapCapacity<OwnerKey, u64>> = None;
        let generation = self.generation.load(Ordering::Acquire);
        let mut dedup = [OwnerKey::KernelInternal; MAX_OWNERS];
        let mut len = 0usize;

        {
            let mut inner = self.inner.lock();
            let policy = policy_fn();
            for &owner in owners {
                if owner.is_kernel_internal() {
                    continue;
                }
                if policy.root_bypasses_per_owner
                    && in_initial_user_ns
                    && matches!(
                        owner,
                        OwnerKey::EffectiveHostUid(0)
                            | OwnerKey::RealHostUid(0)
                            | OwnerKey::FsHostUid(0)
                    )
                {
                    continue;
                }
                if !dedup[..len].contains(&owner) {
                    if len >= MAX_OWNERS {
                        return Err(LedgerError::Overflow);
                    }
                    dedup[len] = owner;
                    len += 1;
                }
            }

            let eligible_for_root_reserve = in_initial_user_ns && len == 0;
            let next_global = inner
                .global
                .checked_add(amount)
                .ok_or(LedgerError::Overflow)?;
            if let Some(gl) = policy.global_limit {
                if next_global > gl {
                    return Err(LedgerError::GlobalLimitExceeded);
                }
                if !eligible_for_root_reserve && policy.root_reserve > 0 {
                    let unpriv_cap = gl.saturating_sub(policy.root_reserve);
                    if next_global > unpriv_cap {
                        return Err(LedgerError::RootReserveProtected);
                    }
                }
            }

            let mut new_rows_needed = 0usize;
            for &owner in &dedup[..len] {
                let cur = inner.owners.get(&owner).copied().unwrap_or(0);
                let next = cur.checked_add(amount).ok_or(LedgerError::Overflow)?;
                if let Some(limit) = policy.per_owner_limit {
                    if next > limit {
                        return Err(LedgerError::OwnerQuotaExceeded);
                    }
                }
                if amount > 0 && !inner.owners.contains_key(&owner) {
                    new_rows_needed += 1;
                }
            }

            if new_rows_needed > 0 {
                if let Some(prepared) = inner
                    .owners
                    .prepare_capacity_for(new_rows_needed)
                    .map_err(|_| LedgerError::OutOfMemory)?
                {
                    retired = Some(
                        inner
                            .owners
                            .install_prepared_deferred(prepared)
                            .map_err(|_| LedgerError::OutOfMemory)?,
                    );
                }
            }

            if amount > 0 {
                for &owner in &dedup[..len] {
                    if let Some(slot) = inner.owners.get_mut(&owner) {
                        *slot += amount;
                    } else {
                        inner
                            .owners
                            .insert_unique_reserved(owner, amount)
                            .expect("multi-owner row pre-reserved");
                    }
                }
            }

            inner.global = next_global;
            self.global_used.store(next_global, Ordering::Release);
        }
        drop(retired);

        Ok(MultiOwnerLedgerGuard {
            ledger: self,
            owners: dedup,
            len,
            in_initial_user_ns,
            amount,
            generation,
        })
    }

    fn release_single(&self, owner: OwnerKey, charged_owner: bool, amount: u64, guard_gen: u64) {
        let cur_gen = self.generation.load(Ordering::Acquire);
        debug_assert_eq!(
            cur_gen, guard_gen,
            "LedgerGuard dropped against mismatched generation"
        );
        let mut inner = self.inner.lock();
        debug_assert!(
            inner.global >= amount,
            "resource ledger global underflow on {:?}: used={} release={}",
            self.class,
            inner.global,
            amount
        );
        inner.global = inner.global.saturating_sub(amount);
        self.global_used.store(inner.global, Ordering::Release);
        if charged_owner {
            inner.dec_owner(owner, amount);
        }
    }

    fn release_multi(&self, owners: &[OwnerKey], amount: u64, guard_gen: u64) {
        let cur_gen = self.generation.load(Ordering::Acquire);
        debug_assert_eq!(
            cur_gen, guard_gen,
            "MultiOwnerLedgerGuard dropped against mismatched generation"
        );
        let mut inner = self.inner.lock();
        debug_assert!(
            inner.global >= amount,
            "resource ledger global underflow on {:?}: used={} release={}",
            self.class,
            inner.global,
            amount
        );
        inner.global = inner.global.saturating_sub(amount);
        self.global_used.store(inner.global, Ordering::Release);
        for &owner in owners {
            inner.dec_owner(owner, amount);
        }
    }
}

/// RAII charge token returned by [`ResourceLedger::try_reserve`].
///
/// Automatically releases its charge when dropped. Allocation-free on `Drop`.
#[must_use = "dropping a LedgerGuard immediately releases the reserved resource quota"]
pub struct LedgerGuard<'a> {
    ledger: &'a ResourceLedger,
    principal: ResourcePrincipal,
    amount: u64,
    generation: u64,
    charged_owner: bool,
    transfer_policy: TransferPolicy,
}

impl core::fmt::Debug for LedgerGuard<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LedgerGuard")
            .field("class", &self.ledger.class)
            .field("principal", &self.principal)
            .field("amount", &self.amount)
            .field("charged_owner", &self.charged_owner)
            .field("transfer_policy", &self.transfer_policy)
            .finish()
    }
}

impl<'a> LedgerGuard<'a> {
    #[inline]
    pub const fn principal(&self) -> ResourcePrincipal {
        self.principal
    }

    #[inline]
    pub const fn amount(&self) -> u64 {
        self.amount
    }

    #[inline]
    pub const fn transfer_policy(&self) -> TransferPolicy {
        self.transfer_policy
    }

    #[inline]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Explicitly release this charge token.
    #[inline]
    pub fn release(self) {
        drop(self);
    }

    /// Split off `sub_amount` units from this guard into a second independent
    /// RAII guard for the same ledger, principal, and transfer policy.
    ///
    /// Lock-free and allocation-free: total charged units remain invariant.
    /// Returns `None` if `sub_amount > self.amount`.
    #[inline]
    pub fn split(&mut self, sub_amount: u64) -> Option<Self> {
        if sub_amount > self.amount {
            return None;
        }
        self.amount -= sub_amount;
        Some(Self {
            ledger: self.ledger,
            principal: self.principal,
            amount: sub_amount,
            generation: self.generation,
            charged_owner: self.charged_owner,
            transfer_policy: self.transfer_policy,
        })
    }

    /// Atomically resize this guard's charge to `new_amount` under `policy`
    /// while keeping the same owner principal.
    pub fn try_resize(&mut self, new_amount: u64, policy: QuotaPolicy) -> Result<(), LedgerError> {
        self.try_update(self.principal, new_amount, policy)
    }

    /// Atomically transfer this guard's charge to `new_principal` under `policy`.
    ///
    /// Fails with [`LedgerError::TransferNotAllowed`] if this guard was issued
    /// with [`TransferPolicy::CreationOwnerOnly`].
    pub fn try_transfer(
        &mut self,
        new_principal: ResourcePrincipal,
        policy: QuotaPolicy,
    ) -> Result<(), LedgerError> {
        self.try_update(new_principal, self.amount, policy)
    }

    /// Check whether `try_update(new_principal, new_amount, policy)` satisfies
    /// transfer, global, root-reserve, and per-owner quota limits without
    /// mutating the ledger or allocating map capacity.
    ///
    /// Callers can use this before performing large heap allocations so quota
    /// refusals (`ENOSPC`) precede heap-class exhaustion (`ENOMEM`).
    pub fn check_update(
        &self,
        new_principal: ResourcePrincipal,
        new_amount: u64,
        policy: QuotaPolicy,
    ) -> Result<(), LedgerError> {
        let same_principal = new_principal == self.principal;
        if !same_principal && self.transfer_policy != TransferPolicy::Transferable {
            return Err(LedgerError::TransferNotAllowed);
        }
        let new_track_owner = policy.tracks_owner(new_principal);
        if same_principal && new_amount == self.amount && new_track_owner == self.charged_owner {
            return Ok(());
        }
        let inner = self.ledger.inner.lock();
        let next_global = inner
            .global
            .saturating_sub(self.amount)
            .checked_add(new_amount)
            .ok_or(LedgerError::Overflow)?;
        if let Some(gl) = policy.global_limit {
            if next_global > gl {
                return Err(LedgerError::GlobalLimitExceeded);
            }
            let losing_root_reserve = self.principal.eligible_for_root_reserve()
                && !new_principal.eligible_for_root_reserve();
            if (new_amount > self.amount || losing_root_reserve)
                && !new_principal.eligible_for_root_reserve()
                && policy.root_reserve > 0
            {
                let unpriv_cap = gl.saturating_sub(policy.root_reserve);
                if next_global > unpriv_cap {
                    return Err(LedgerError::RootReserveProtected);
                }
            }
        }
        if new_track_owner {
            let same_tracked_owner =
                self.charged_owner && self.principal.owner == new_principal.owner;
            let cur_dst = inner.owners.get(&new_principal.owner).copied().unwrap_or(0);
            let base = if same_tracked_owner {
                cur_dst.saturating_sub(self.amount)
            } else {
                cur_dst
            };
            let target = base.checked_add(new_amount).ok_or(LedgerError::Overflow)?;
            if let Some(limit) = policy.per_owner_limit {
                if target > limit {
                    return Err(LedgerError::OwnerQuotaExceeded);
                }
            }
        }
        Ok(())
    }

    /// Atomically update both principal and amount in one transaction.
    ///
    /// On any failure (quota exceeded, transfer disallowed, or map-growth OOM),
    /// the existing charge remains completely unchanged.
    pub fn try_update(
        &mut self,
        new_principal: ResourcePrincipal,
        new_amount: u64,
        policy: QuotaPolicy,
    ) -> Result<(), LedgerError> {
        let same_principal = new_principal == self.principal;
        if !same_principal && self.transfer_policy != TransferPolicy::Transferable {
            return Err(LedgerError::TransferNotAllowed);
        }

        let new_track_owner = policy.tracks_owner(new_principal);
        if same_principal && new_amount == self.amount && new_track_owner == self.charged_owner {
            return Ok(());
        }

        let mut retired: Option<RetiredAdmittedMapCapacity<OwnerKey, u64>> = None;
        {
            let mut inner = self.ledger.inner.lock();

            let next_global = inner
                .global
                .saturating_sub(self.amount)
                .checked_add(new_amount)
                .ok_or(LedgerError::Overflow)?;

            // Check global limit & root reserve whenever global increases or
            // ownership transitions out of the root-reserve privilege class.
            if let Some(gl) = policy.global_limit {
                if next_global > gl {
                    return Err(LedgerError::GlobalLimitExceeded);
                }
                let losing_root_reserve = self.principal.eligible_for_root_reserve()
                    && !new_principal.eligible_for_root_reserve();
                if (new_amount > self.amount || losing_root_reserve)
                    && !new_principal.eligible_for_root_reserve()
                    && policy.root_reserve > 0
                {
                    let unpriv_cap = gl.saturating_sub(policy.root_reserve);
                    if next_global > unpriv_cap {
                        return Err(LedgerError::RootReserveProtected);
                    }
                }
            }

            let same_tracked_owner = self.charged_owner
                && new_track_owner
                && self.principal.owner == new_principal.owner;

            let new_owner_target = if new_track_owner {
                let cur_dst = inner.owners.get(&new_principal.owner).copied().unwrap_or(0);
                let base = if same_tracked_owner {
                    cur_dst.saturating_sub(self.amount)
                } else {
                    cur_dst
                };
                let target = base.checked_add(new_amount).ok_or(LedgerError::Overflow)?;
                if let Some(limit) = policy.per_owner_limit {
                    if target > limit {
                        return Err(LedgerError::OwnerQuotaExceeded);
                    }
                }
                Some(target)
            } else {
                None
            };

            // Pre-reserve destination row BEFORE mutating old owner or global!
            if let Some(target) = new_owner_target {
                if target > 0 && !inner.owners.contains_key(&new_principal.owner) {
                    if let Some(prepared) = inner
                        .owners
                        .prepare_capacity_for(1)
                        .map_err(|_| LedgerError::OutOfMemory)?
                    {
                        retired = Some(
                            inner
                                .owners
                                .install_prepared_deferred(prepared)
                                .map_err(|_| LedgerError::OutOfMemory)?,
                        );
                    }
                }
            }

            // Commit phase (infallible).
            // Credit the destination owner BEFORE debiting the previous owner:
            // if the previous owner held the sole row in `inner.owners`,
            // `dec_owner` calls `AdmittedMap::remove`, which reclaims the
            // entire backing when the map reaches length 0 — destroying the
            // capacity reserved above for the destination row.
            if same_tracked_owner {
                if new_amount > self.amount {
                    let inc = new_amount - self.amount;
                    if let Some(slot) = inner.owners.get_mut(&new_principal.owner) {
                        *slot += inc;
                    } else {
                        inner
                            .owners
                            .insert_unique_reserved(new_principal.owner, new_amount)
                            .expect("same-owner row pre-reserved");
                    }
                } else if self.amount > new_amount {
                    inner.dec_owner(self.principal.owner, self.amount - new_amount);
                }
            } else {
                if let Some(target) = new_owner_target {
                    if target > 0 {
                        if let Some(slot) = inner.owners.get_mut(&new_principal.owner) {
                            *slot = target;
                        } else {
                            inner
                                .owners
                                .insert_unique_reserved(new_principal.owner, target)
                                .expect("destination owner row pre-reserved");
                        }
                    }
                }
                if self.charged_owner && self.amount > 0 {
                    inner.dec_owner(self.principal.owner, self.amount);
                }
            }

            inner.global = next_global;
            self.ledger
                .global_used
                .store(next_global, Ordering::Release);
        }
        drop(retired);

        self.principal = new_principal;
        self.amount = new_amount;
        self.charged_owner = new_track_owner;
        Ok(())
    }
}

impl Drop for LedgerGuard<'_> {
    fn drop(&mut self) {
        self.ledger.release_single(
            self.principal.owner,
            self.charged_owner,
            self.amount,
            self.generation,
        );
    }
}

/// Owned `Arc`-backed RAII charge token returned by [`ResourceLedger::try_reserve_arc`].
///
/// Automatically releases its charge when dropped. Allocation-free on `Drop`.
#[must_use = "dropping an ArcLedgerGuard immediately releases the reserved resource quota"]
pub struct ArcLedgerGuard {
    ledger: Arc<ResourceLedger>,
    principal: ResourcePrincipal,
    amount: u64,
    generation: u64,
    charged_owner: bool,
}

impl core::fmt::Debug for ArcLedgerGuard {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ArcLedgerGuard")
            .field("class", &self.ledger.class)
            .field("principal", &self.principal)
            .field("amount", &self.amount)
            .field("charged_owner", &self.charged_owner)
            .finish()
    }
}

impl ArcLedgerGuard {
    #[inline]
    pub const fn principal(&self) -> ResourcePrincipal {
        self.principal
    }

    #[inline]
    pub const fn amount(&self) -> u64 {
        self.amount
    }
}

impl Drop for ArcLedgerGuard {
    fn drop(&mut self) {
        self.ledger.release_single(
            self.principal.owner,
            self.charged_owner,
            self.amount,
            self.generation,
        );
    }
}

/// Multi-owner RAII charge token returned by [`ResourceLedger::try_reserve_multi`].
#[must_use = "dropping a MultiOwnerLedgerGuard immediately releases all reserved owner quotas"]
pub struct MultiOwnerLedgerGuard<'a, const MAX_OWNERS: usize> {
    ledger: &'a ResourceLedger,
    owners: [OwnerKey; MAX_OWNERS],
    len: usize,
    in_initial_user_ns: bool,
    amount: u64,
    generation: u64,
}

impl<const MAX_OWNERS: usize> core::fmt::Debug for MultiOwnerLedgerGuard<'_, MAX_OWNERS> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MultiOwnerLedgerGuard")
            .field("class", &self.ledger.class)
            .field("owners", &&self.owners[..self.len])
            .field("in_initial_user_ns", &self.in_initial_user_ns)
            .field("amount", &self.amount)
            .finish()
    }
}

impl<'a, const MAX_OWNERS: usize> MultiOwnerLedgerGuard<'a, MAX_OWNERS> {
    #[inline]
    pub fn owners(&self) -> &[OwnerKey] {
        &self.owners[..self.len]
    }

    #[inline]
    pub const fn amount(&self) -> u64 {
        self.amount
    }

    #[inline]
    pub const fn in_initial_user_ns(&self) -> bool {
        self.in_initial_user_ns
    }

    #[inline]
    pub const fn generation(&self) -> u64 {
        self.generation
    }
}

impl<const MAX_OWNERS: usize> Drop for MultiOwnerLedgerGuard<'_, MAX_OWNERS> {
    fn drop(&mut self) {
        self.ledger
            .release_multi(&self.owners[..self.len], self.amount, self.generation);
    }
}

// ============================================================================
// IRQ-Safe, Zero-Allocation Fixed-Slot Atomic Ledger (e.g. RLIMIT_SIGPENDING,
// AF_VSOCK) with Lock-Free Release and Immediate Slot Reclamation
// ============================================================================

/// Packed 64-bit slot state: `(uid << 32) | count`.
///
/// - When `count == 0`, the slot is free (`uid == UNMAPPED_HOST_UID`).
/// - When `count > 0`, `uid` is pinned to the slot until the final release
///   atomically transitions `(uid, 1) -> (UNMAPPED_HOST_UID, 0)`.
/// - Only holders of `alloc_lock` (IRQ-masked) perform `0 -> 1` transitions,
///   so two slots can never simultaneously be live for the same UID.
const STATIC_SLOT_FREE_STATE: u64 = (UNMAPPED_HOST_UID as u64) << 32;

#[inline]
const fn pack_static_slot(uid: u32, count: u32) -> u64 {
    ((uid as u64) << 32) | (count as u64)
}

#[inline]
const fn unpack_static_slot(state: u64) -> (u32, u32) {
    ((state >> 32) as u32, state as u32)
}

struct StaticAtomicSlot {
    state: AtomicU64,
}

impl StaticAtomicSlot {
    const fn empty() -> Self {
        Self {
            state: AtomicU64::new(STATIC_SLOT_FREE_STATE),
        }
    }
}

/// Zero-allocation, IRQ-safe fixed-slot per-UID atomic ledger with automatic
/// slot reclamation once a UID's live count returns to zero.
///
/// Designed for paths that may execute under PCB locks or inside interrupt
/// handlers (such as `RLIMIT_SIGPENDING` and `AF_VSOCK`), where heap
/// allocation is forbidden. Both increments on an already-live UID and all
/// releases (including final `1 -> 0` reclamation) are completely lock-free
/// and IRQ-safe; `0 -> 1` slot acquisition masks interrupts on bare-metal
/// before taking a short leaf spinlock.
pub struct StaticAtomicLedger<const SLOTS: usize> {
    class: ResourceClass,
    alloc_lock: Mutex<()>,
    high_water: AtomicUsize,
    slots: [StaticAtomicSlot; SLOTS],
}

impl<const SLOTS: usize> StaticAtomicLedger<SLOTS> {
    pub const fn new(class: ResourceClass) -> Self {
        Self {
            class,
            alloc_lock: Mutex::new(()),
            high_water: AtomicUsize::new(0),
            slots: [const { StaticAtomicSlot::empty() }; SLOTS],
        }
    }

    #[inline]
    pub const fn class(&self) -> ResourceClass {
        self.class
    }

    #[inline]
    fn with_alloc_lock<R>(&self, f: impl FnOnce() -> R) -> R {
        #[cfg(target_os = "none")]
        {
            x86_64::instructions::interrupts::without_interrupts(|| {
                let _guard = self.alloc_lock.lock();
                f()
            })
        }
        #[cfg(not(target_os = "none"))]
        {
            let _guard = self.alloc_lock.lock();
            f()
        }
    }

    #[inline]
    fn normalize_uid(host_uid: u32) -> u32 {
        if host_uid == UNMAPPED_HOST_UID {
            65534
        } else {
            host_uid
        }
    }

    /// Charge one unit against `host_uid`'s `rlim_cur` ceiling, returning a
    /// compact `u16` slot index (`STATIC_SLOT_UNCHARGED` when `override_limit`
    /// is `true` and the slot table or counter is saturated).
    pub fn try_reserve_raw_slot(
        &self,
        host_uid: u32,
        rlim_cur: u64,
        override_limit: bool,
    ) -> Result<u16, LedgerError> {
        let uid = Self::normalize_uid(host_uid);

        // Lock-free fast path: increment an already-live slot for `uid`.
        let hw = self.high_water.load(Ordering::Acquire).min(SLOTS);
        for (idx, slot) in self.slots.iter().enumerate().take(hw) {
            let mut cur = slot.state.load(Ordering::Acquire);
            loop {
                let (slot_uid, count) = unpack_static_slot(cur);
                if slot_uid != uid || count == 0 {
                    break;
                }
                if !override_limit && u64::from(count) >= rlim_cur {
                    return Err(LedgerError::OwnerQuotaExceeded);
                }
                let Some(next_count) = count.checked_add(1) else {
                    return if override_limit {
                        Ok(STATIC_SLOT_UNCHARGED)
                    } else {
                        Err(LedgerError::OwnerQuotaExceeded)
                    };
                };
                match slot.state.compare_exchange_weak(
                    cur,
                    pack_static_slot(uid, next_count),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return Ok(idx as u16),
                    Err(observed) => cur = observed,
                }
            }
        }

        // Slow path: serialize `0 -> 1` slot claims so `uid` never occupies two slots.
        self.with_alloc_lock(|| loop {
            let cur_hw = self.high_water.load(Ordering::Acquire).min(SLOTS);
            let mut free_idx: Option<(usize, u64)> = None;

            for (idx, slot) in self.slots.iter().enumerate().take(cur_hw) {
                let mut cur = slot.state.load(Ordering::Acquire);
                loop {
                    let (slot_uid, count) = unpack_static_slot(cur);
                    if count == 0 {
                        if free_idx.is_none() {
                            free_idx = Some((idx, cur));
                        }
                        break;
                    }
                    if slot_uid != uid {
                        break;
                    }
                    if !override_limit && u64::from(count) >= rlim_cur {
                        return Err(LedgerError::OwnerQuotaExceeded);
                    }
                    let Some(next_count) = count.checked_add(1) else {
                        return if override_limit {
                            Ok(STATIC_SLOT_UNCHARGED)
                        } else {
                            Err(LedgerError::OwnerQuotaExceeded)
                        };
                    };
                    match slot.state.compare_exchange_weak(
                        cur,
                        pack_static_slot(uid, next_count),
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => return Ok(idx as u16),
                        Err(observed) => cur = observed,
                    }
                }
            }

            if !override_limit && rlim_cur == 0 {
                return Err(LedgerError::OwnerQuotaExceeded);
            }

            let target = if let Some((idx, expected)) = free_idx {
                Some((idx, expected, false))
            } else if cur_hw < SLOTS && cur_hw < usize::from(STATIC_SLOT_UNCHARGED) {
                Some((cur_hw, STATIC_SLOT_FREE_STATE, true))
            } else {
                None
            };

            let Some((idx, expected, grow_hw)) = target else {
                return if override_limit {
                    Ok(STATIC_SLOT_UNCHARGED)
                } else {
                    Err(LedgerError::SlotTableExhausted)
                };
            };

            if idx >= usize::from(STATIC_SLOT_UNCHARGED) {
                return if override_limit {
                    Ok(STATIC_SLOT_UNCHARGED)
                } else {
                    Err(LedgerError::SlotTableExhausted)
                };
            }

            if self.slots[idx]
                .state
                .compare_exchange(
                    expected,
                    pack_static_slot(uid, 1),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                if grow_hw {
                    self.high_water.store(idx + 1, Ordering::Release);
                }
                return Ok(idx as u16);
            }
        })
    }

    /// Release one previously charged raw slot (lock-free, IRQ-safe).
    ///
    /// When the final live charge on a slot drops (`1 -> 0`), the slot's UID
    /// identity is atomically cleared so another UID can immediately reuse it.
    #[inline]
    pub fn release_raw_slot(&self, slot: u16) {
        if slot == STATIC_SLOT_UNCHARGED {
            return;
        }
        let idx = slot as usize;
        if idx < SLOTS {
            let res =
                self.slots[idx]
                    .state
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                        let (uid, count) = unpack_static_slot(cur);
                        if count > 1 {
                            Some(pack_static_slot(uid, count - 1))
                        } else if count == 1 {
                            Some(STATIC_SLOT_FREE_STATE)
                        } else {
                            None
                        }
                    });
            debug_assert!(
                res.is_ok(),
                "StaticAtomicLedger ({:?}) underflow on slot {}",
                self.class,
                idx
            );
        }
    }

    /// Charge one unit and wrap it in an RAII [`StaticLedgerGuard`].
    pub fn try_reserve_unit<'a>(
        &'a self,
        host_uid: u32,
        rlim_cur: u64,
        override_limit: bool,
    ) -> Result<StaticLedgerGuard<'a, SLOTS>, LedgerError> {
        let slot = self.try_reserve_raw_slot(host_uid, rlim_cur, override_limit)?;
        Ok(StaticLedgerGuard { ledger: self, slot })
    }

    /// Read the active count for `host_uid`.
    pub fn uid_count(&self, host_uid: u32) -> u32 {
        let uid = Self::normalize_uid(host_uid);
        let len = self.high_water.load(Ordering::Acquire).min(SLOTS);
        for slot in self.slots.iter().take(len) {
            let (slot_uid, count) = unpack_static_slot(slot.state.load(Ordering::Acquire));
            if slot_uid == uid && count > 0 {
                return count;
            }
        }
        0
    }
}

/// RAII token for one unit charged in a [`StaticAtomicLedger`].
#[must_use = "dropping a StaticLedgerGuard immediately releases the charged slot"]
pub struct StaticLedgerGuard<'a, const SLOTS: usize> {
    ledger: &'a StaticAtomicLedger<SLOTS>,
    slot: u16,
}

impl<const SLOTS: usize> StaticLedgerGuard<'_, SLOTS> {
    #[inline]
    pub const fn raw_slot(&self) -> u16 {
        self.slot
    }

    #[inline]
    pub const fn is_charged(&self) -> bool {
        self.slot != STATIC_SLOT_UNCHARGED
    }
}

impl<const SLOTS: usize> Drop for StaticLedgerGuard<'_, SLOTS> {
    fn drop(&mut self) {
        self.ledger.release_raw_slot(self.slot);
    }
}

// ============================================================================
// Bounded Kernel-Owned Resource Ledger (Zero Per-Caller Heap Charge)
// ============================================================================

struct BoundedLedgerInner<const SLOTS: usize> {
    global: u64,
    len: usize,
    owners: [(OwnerKey, u64); SLOTS],
}

impl<const SLOTS: usize> BoundedLedgerInner<SLOTS> {
    const fn new() -> Self {
        Self {
            global: 0,
            len: 0,
            owners: [(OwnerKey::KernelInternal, 0); SLOTS],
        }
    }

    fn find_owner(&self, owner: OwnerKey) -> Option<usize> {
        self.owners[..self.len]
            .iter()
            .position(|(slot_owner, _)| *slot_owner == owner)
    }

    fn owner_used(&self, owner: OwnerKey) -> u64 {
        self.find_owner(owner).map_or(0, |idx| self.owners[idx].1)
    }

    fn dec_owner(&mut self, owner: OwnerKey, amount: u64) {
        if amount == 0 {
            return;
        }
        if let Some(idx) = self.find_owner(owner) {
            debug_assert!(
                self.owners[idx].1 >= amount,
                "bounded resource ledger owner underflow: used={} release={}",
                self.owners[idx].1,
                amount
            );
            let next = self.owners[idx].1.saturating_sub(amount);
            if next == 0 {
                let last = self.len - 1;
                self.owners[idx] = self.owners[last];
                self.owners[last] = (OwnerKey::KernelInternal, 0);
                self.len = last;
            } else {
                self.owners[idx].1 = next;
            }
        }
    }
}

/// Bounded, kernel-owned shared S7 ledger storing active per-owner totals in
/// fixed inline storage (`SLOTS` simultaneously active distinct owners).
///
/// Designed for byte/object ledgers whose admission runs BEFORE fallible
/// external allocations (such as DRM physical page allocation), where table
/// growth must NEVER charge the requesting task's `HeapOwner` if a later step
/// fails and drops the guard. Owner slots are reclaimed immediately when an
/// owner's live usage reaches `0`.
pub struct BoundedResourceLedger<const SLOTS: usize> {
    class: ResourceClass,
    global_used: AtomicU64,
    inner: Mutex<BoundedLedgerInner<SLOTS>>,
}

impl<const SLOTS: usize> BoundedResourceLedger<SLOTS> {
    /// Construct a new empty bounded kernel-owned ledger.
    pub const fn new(class: ResourceClass) -> Self {
        Self {
            class,
            global_used: AtomicU64::new(0),
            inner: Mutex::new(BoundedLedgerInner::new()),
        }
    }

    #[inline]
    pub const fn class(&self) -> ResourceClass {
        self.class
    }

    #[inline]
    pub fn global_used(&self) -> u64 {
        self.global_used.load(Ordering::Acquire)
    }

    #[inline]
    pub fn owner_used(&self, owner: OwnerKey) -> u64 {
        self.inner.lock().owner_used(owner)
    }

    #[inline]
    pub fn tracked_owner_count(&self) -> usize {
        self.inner.lock().len
    }

    /// Allocation-free quota preflight matching [`Self::try_reserve`].
    pub fn check_reserve(
        &self,
        principal: ResourcePrincipal,
        amount: u64,
        policy: QuotaPolicy,
    ) -> Result<(), LedgerError> {
        let track_owner = policy.tracks_owner(principal);
        let inner = self.inner.lock();
        let cur_owner = if track_owner {
            inner.owner_used(principal.owner)
        } else {
            0
        };
        ResourceLedger::check_policy_only(inner.global, cur_owner, principal, amount, policy)
    }

    /// Reserve `amount` units for `principal` under `policy` using fixed
    /// kernel-owned storage (zero heap allocation, zero per-caller heap charge).
    pub fn try_reserve<'a>(
        &'a self,
        principal: ResourcePrincipal,
        amount: u64,
        policy: QuotaPolicy,
    ) -> Result<BoundedLedgerGuard<'a, SLOTS>, LedgerError> {
        let track_owner = policy.tracks_owner(principal);
        let mut inner = self.inner.lock();
        let existing_idx = if track_owner {
            inner.find_owner(principal.owner)
        } else {
            None
        };
        let cur_owner = existing_idx.map_or(0, |idx| inner.owners[idx].1);
        ResourceLedger::check_policy_only(inner.global, cur_owner, principal, amount, policy)?;

        let next_global = inner
            .global
            .checked_add(amount)
            .ok_or(LedgerError::Overflow)?;

        if track_owner && amount > 0 {
            let next_owner = cur_owner.checked_add(amount).ok_or(LedgerError::Overflow)?;
            if let Some(idx) = existing_idx {
                inner.owners[idx].1 = next_owner;
            } else {
                if inner.len >= SLOTS {
                    return Err(LedgerError::OutOfMemory);
                }
                let idx = inner.len;
                inner.owners[idx] = (principal.owner, next_owner);
                inner.len = idx + 1;
            }
        }

        inner.global = next_global;
        self.global_used.store(next_global, Ordering::Release);

        Ok(BoundedLedgerGuard {
            ledger: self,
            owner: principal.owner,
            amount,
            charged_owner: track_owner,
        })
    }

    fn release(&self, owner: OwnerKey, amount: u64, charged_owner: bool) {
        let mut inner = self.inner.lock();
        debug_assert!(
            inner.global >= amount,
            "bounded resource ledger global underflow on {:?}: used={} release={}",
            self.class,
            inner.global,
            amount
        );
        inner.global = inner.global.saturating_sub(amount);
        self.global_used.store(inner.global, Ordering::Release);
        if charged_owner {
            inner.dec_owner(owner, amount);
        }
    }
}

/// RAII charge token returned by [`BoundedResourceLedger::try_reserve`].
#[must_use = "dropping a BoundedLedgerGuard immediately releases the reserved resource quota"]
pub struct BoundedLedgerGuard<'a, const SLOTS: usize> {
    ledger: &'a BoundedResourceLedger<SLOTS>,
    owner: OwnerKey,
    amount: u64,
    charged_owner: bool,
}

impl<const SLOTS: usize> Drop for BoundedLedgerGuard<'_, SLOTS> {
    fn drop(&mut self) {
        self.ledger
            .release(self.owner, self.amount, self.charged_owner);
    }
}

// ============================================================================
// S7 Static Hierarchical Composite-Key Ledger (RLIMIT_NPROC — #685 / #450)
// ============================================================================

/// Maximum number of active `(user_ns_id, host_real_uid)` buckets tracked by
/// [`StaticHierarchicalLedger`] (50% max load factor in
/// [`HIERARCHICAL_LEDGER_CAP`] for bounded-capacity, allocation-free IRQ-off
/// linear probing with backward-shift deletion).
pub const HIERARCHICAL_LEDGER_MAX_KEYS: usize = 4096;
/// Fixed slot capacity of [`StaticHierarchicalLedger`] (must be power of two
/// and `>= 2 * HIERARCHICAL_LEDGER_MAX_KEYS`).
pub const HIERARCHICAL_LEDGER_CAP: usize = 8192;
const HIERARCHICAL_LEDGER_MASK: usize = HIERARCHICAL_LEDGER_CAP - 1;
const _: () = assert!(HIERARCHICAL_LEDGER_CAP.is_power_of_two());
const _: () = assert!(HIERARCHICAL_LEDGER_MAX_KEYS * 2 <= HIERARCHICAL_LEDGER_CAP);

/// Maximum creator-lineage depth in a single [`HierarchicalChain`]
/// (`MAX_USER_NS_LEVEL + 1 = 33`).
pub const HIERARCHICAL_LEDGER_MAX_CHAIN: usize = 33;

/// Unlimited ceiling sentinel matching POSIX `RLIM_INFINITY`.
pub const HIERARCHICAL_UNLIMITED: u64 = u64::MAX;

/// Canonical composite bucket key for [`StaticHierarchicalLedger`] matching
/// [`OwnerKey::UserNsUid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HierarchicalUserNsKey {
    pub user_ns_id: u64,
    pub uid: u32,
}

impl HierarchicalUserNsKey {
    #[inline]
    pub const fn new(user_ns_id: u64, uid: u32) -> Self {
        Self { user_ns_id, uid }
    }

    #[inline]
    pub const fn into_owner_key(self) -> OwnerKey {
        OwnerKey::UserNsUid {
            user_ns_id: self.user_ns_id,
            uid: self.uid,
        }
    }
}

/// SplitMix64 hash of a [`HierarchicalUserNsKey`] into
/// `0..HIERARCHICAL_LEDGER_CAP`.
#[inline]
pub const fn hash_hierarchical_key(key: HierarchicalUserNsKey) -> usize {
    let mut x = key.user_ns_id ^ ((key.uid as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) as usize) & HIERARCHICAL_LEDGER_MASK
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HierarchicalAcquireError {
    /// Current count reached or exceeded the enforced ceiling.
    LimitExceeded,
    /// Fixed-capacity ledger reached [`HIERARCHICAL_LEDGER_MAX_KEYS`].
    RegistryFull,
}

/// One level in a hierarchical namespace accounting chain.
#[derive(Clone, Copy, Debug)]
pub struct HierarchicalChainEntry {
    pub key: HierarchicalUserNsKey,
    pub limit: u64,
}

impl HierarchicalChainEntry {
    pub const ZERO: Self = Self {
        key: HierarchicalUserNsKey::new(0, 0),
        limit: HIERARCHICAL_UNLIMITED,
    };
}

/// Stack-allocated hierarchical chain of `(user_ns_id, uid)` buckets (index 0
/// = leaf, indices `1..len` = ancestor namespaces).
#[derive(Clone, Copy, Debug)]
pub struct HierarchicalChain {
    pub entries: [HierarchicalChainEntry; HIERARCHICAL_LEDGER_MAX_CHAIN],
    pub len: usize,
}

impl HierarchicalChain {
    #[inline]
    pub const fn single(key: HierarchicalUserNsKey, limit: u64) -> Self {
        let mut entries = [HierarchicalChainEntry::ZERO; HIERARCHICAL_LEDGER_MAX_CHAIN];
        entries[0] = HierarchicalChainEntry { key, limit };
        Self { entries, len: 1 }
    }

    #[inline]
    pub fn as_slice(&self) -> &[HierarchicalChainEntry] {
        &self.entries[..self.len]
    }

    #[inline]
    pub fn contains_key(&self, key: HierarchicalUserNsKey) -> bool {
        self.as_slice().iter().any(|e| e.key == key)
    }
}

#[derive(Clone, Copy, Debug)]
struct HierarchicalSlot {
    key: HierarchicalUserNsKey,
    committed: u32,
    reserved: u32,
    pins: u32,
}

impl HierarchicalSlot {
    const EMPTY: Self = Self {
        key: HierarchicalUserNsKey::new(0, 0),
        committed: 0,
        reserved: 0,
        pins: 0,
    };

    #[inline]
    const fn is_empty(&self) -> bool {
        self.committed == 0 && self.reserved == 0 && self.pins == 0
    }

    #[inline]
    const fn total(&self) -> u32 {
        self.committed.saturating_add(self.reserved)
    }
}

/// Inner table state of [`StaticHierarchicalLedger`], supporting atomic
/// hierarchical chain reservations, committed/reserved separation, destination
/// pinning for infallible transfer, and tombstone-free backward-shift deletion.
pub struct StaticHierarchicalTable {
    slots: [HierarchicalSlot; HIERARCHICAL_LEDGER_CAP],
    used: usize,
}

impl Default for StaticHierarchicalTable {
    fn default() -> Self {
        Self::new()
    }
}

impl StaticHierarchicalTable {
    pub const fn new() -> Self {
        Self {
            slots: [HierarchicalSlot::EMPTY; HIERARCHICAL_LEDGER_CAP],
            used: 0,
        }
    }

    #[inline]
    pub fn used_slots(&self) -> usize {
        self.used
    }

    #[inline]
    fn find(&self, key: HierarchicalUserNsKey) -> Option<usize> {
        let mut idx = hash_hierarchical_key(key);
        for _ in 0..HIERARCHICAL_LEDGER_CAP {
            let slot = self.slots[idx];
            if slot.is_empty() {
                return None;
            }
            if slot.key == key {
                return Some(idx);
            }
            idx = (idx + 1) & HIERARCHICAL_LEDGER_MASK;
        }
        None
    }

    #[inline]
    pub fn contains_key(&self, key: HierarchicalUserNsKey) -> bool {
        self.find(key).is_some()
    }

    #[inline]
    pub fn get_total(&self, key: HierarchicalUserNsKey) -> u32 {
        self.find(key).map_or(0, |idx| self.slots[idx].total())
    }

    #[inline]
    pub fn get_committed(&self, key: HierarchicalUserNsKey) -> u32 {
        self.find(key).map_or(0, |idx| self.slots[idx].committed)
    }

    #[inline]
    pub fn get_pins(&self, key: HierarchicalUserNsKey) -> u32 {
        self.find(key).map_or(0, |idx| self.slots[idx].pins)
    }

    #[inline]
    fn insert_new_unchecked(
        &mut self,
        key: HierarchicalUserNsKey,
        committed: u32,
        reserved: u32,
        pins: u32,
    ) {
        debug_assert!(committed > 0 || reserved > 0 || pins > 0);
        debug_assert!(self.used < HIERARCHICAL_LEDGER_MAX_KEYS);
        let mut idx = hash_hierarchical_key(key);
        for _ in 0..HIERARCHICAL_LEDGER_CAP {
            if self.slots[idx].is_empty() {
                self.slots[idx] = HierarchicalSlot {
                    key,
                    committed,
                    reserved,
                    pins,
                };
                self.used += 1;
                return;
            }
            debug_assert!(self.slots[idx].key != key);
            idx = (idx + 1) & HIERARCHICAL_LEDGER_MASK;
        }
        unreachable!("StaticHierarchicalTable invariant violated: no empty slot");
    }

    /// Backward-shift deletion preserving linear-probing invariants across
    /// wraparound boundaries without tombstones.
    fn remove_slot(&mut self, mut hole: usize) {
        debug_assert!(self.used > 0);
        self.slots[hole] = HierarchicalSlot::EMPTY;
        self.used -= 1;
        let mut cur = (hole + 1) & HIERARCHICAL_LEDGER_MASK;
        loop {
            let slot = self.slots[cur];
            if slot.is_empty() {
                break;
            }
            let ideal = hash_hierarchical_key(slot.key);
            let dist_cur = cur.wrapping_sub(ideal) & HIERARCHICAL_LEDGER_MASK;
            let dist_hole = hole.wrapping_sub(ideal) & HIERARCHICAL_LEDGER_MASK;
            if dist_hole < dist_cur {
                self.slots[hole] = slot;
                self.slots[cur] = HierarchicalSlot::EMPTY;
                hole = cur;
            }
            cur = (cur + 1) & HIERARCHICAL_LEDGER_MASK;
        }
    }

    pub fn add_existing_counts_unchecked(
        &mut self,
        key: HierarchicalUserNsKey,
        committed_delta: u32,
        reserved_delta: u32,
    ) {
        if committed_delta == 0 && reserved_delta == 0 {
            return;
        }
        if let Some(idx) = self.find(key) {
            let new_committed = self.slots[idx]
                .committed
                .checked_add(committed_delta)
                .expect("StaticHierarchicalTable committed overflow on pinned/existing bucket");
            let new_reserved = self.slots[idx]
                .reserved
                .checked_add(reserved_delta)
                .expect("StaticHierarchicalTable reserved overflow on pinned/existing bucket");
            new_committed
                .checked_add(new_reserved)
                .expect("StaticHierarchicalTable total overflow on pinned/existing bucket");
            self.slots[idx].committed = new_committed;
            self.slots[idx].reserved = new_reserved;
        } else {
            debug_assert!(
                false,
                "StaticHierarchicalTable missing expected pinned/existing bucket"
            );
            if self.used < HIERARCHICAL_LEDGER_MAX_KEYS {
                self.insert_new_unchecked(key, committed_delta, reserved_delta, 0);
            }
        }
    }

    pub fn decrement_counts(
        &mut self,
        key: HierarchicalUserNsKey,
        committed_delta: u32,
        reserved_delta: u32,
    ) {
        if committed_delta == 0 && reserved_delta == 0 {
            return;
        }
        if let Some(idx) = self.find(key) {
            debug_assert!(
                self.slots[idx].committed >= committed_delta,
                "StaticHierarchicalTable committed underflow on {:?}: committed={} < delta={}",
                key,
                self.slots[idx].committed,
                committed_delta
            );
            debug_assert!(
                self.slots[idx].reserved >= reserved_delta,
                "StaticHierarchicalTable reserved underflow on {:?}: reserved={} < delta={}",
                key,
                self.slots[idx].reserved,
                reserved_delta
            );
            self.slots[idx].committed = self.slots[idx].committed.saturating_sub(committed_delta);
            self.slots[idx].reserved = self.slots[idx].reserved.saturating_sub(reserved_delta);
            if self.slots[idx].is_empty() {
                self.remove_slot(idx);
            }
        } else {
            debug_assert!(
                false,
                "StaticHierarchicalTable release for missing {:?} (committed_delta={}, reserved_delta={})",
                key, committed_delta, reserved_delta
            );
        }
    }

    pub fn pin_chain(&mut self, chain: &HierarchicalChain) -> Result<(), HierarchicalAcquireError> {
        let mut needed_new = 0usize;
        for entry in chain.as_slice() {
            if let Some(idx) = self.find(entry.key) {
                self.slots[idx]
                    .pins
                    .checked_add(1)
                    .ok_or(HierarchicalAcquireError::RegistryFull)?;
            } else {
                needed_new += 1;
            }
        }
        if self
            .used
            .checked_add(needed_new)
            .is_none_or(|n| n > HIERARCHICAL_LEDGER_MAX_KEYS)
        {
            return Err(HierarchicalAcquireError::RegistryFull);
        }
        for entry in chain.as_slice() {
            if let Some(idx) = self.find(entry.key) {
                self.slots[idx].pins += 1;
            } else {
                self.insert_new_unchecked(entry.key, 0, 0, 1);
            }
        }
        Ok(())
    }

    pub fn unpin_chain(&mut self, chain: &HierarchicalChain) {
        for entry in chain.as_slice() {
            if let Some(idx) = self.find(entry.key) {
                debug_assert!(
                    self.slots[idx].pins > 0,
                    "StaticHierarchicalTable unpin underflow"
                );
                self.slots[idx].pins = self.slots[idx].pins.saturating_sub(1);
                if self.slots[idx].is_empty() {
                    self.remove_slot(idx);
                }
            } else {
                debug_assert!(
                    false,
                    "StaticHierarchicalTable unpin missing {:?}",
                    entry.key
                );
            }
        }
    }

    fn try_acquire_chain_inner(
        &mut self,
        chain: &HierarchicalChain,
        bypass_limit: bool,
        as_reserved: bool,
    ) -> Result<(), HierarchicalAcquireError> {
        let mut needed_new = 0usize;
        for entry in chain.as_slice() {
            if let Some(idx) = self.find(entry.key) {
                let slot = self.slots[idx];
                let total = slot.total();
                if !bypass_limit
                    && entry.limit != HIERARCHICAL_UNLIMITED
                    && (total as u64) >= entry.limit
                {
                    return Err(HierarchicalAcquireError::LimitExceeded);
                }
                total
                    .checked_add(1)
                    .ok_or(HierarchicalAcquireError::LimitExceeded)?;
            } else {
                if !bypass_limit && entry.limit == 0 {
                    return Err(HierarchicalAcquireError::LimitExceeded);
                }
                needed_new += 1;
            }
        }
        if self
            .used
            .checked_add(needed_new)
            .is_none_or(|n| n > HIERARCHICAL_LEDGER_MAX_KEYS)
        {
            return Err(HierarchicalAcquireError::RegistryFull);
        }
        for entry in chain.as_slice() {
            if let Some(idx) = self.find(entry.key) {
                if as_reserved {
                    self.slots[idx].reserved += 1;
                } else {
                    self.slots[idx].committed += 1;
                }
            } else if as_reserved {
                self.insert_new_unchecked(entry.key, 0, 1, 0);
            } else {
                self.insert_new_unchecked(entry.key, 1, 0, 0);
            }
        }
        Ok(())
    }

    pub fn try_acquire_chain_committed(
        &mut self,
        chain: &HierarchicalChain,
        bypass_limit: bool,
    ) -> Result<(), HierarchicalAcquireError> {
        self.try_acquire_chain_inner(chain, bypass_limit, false)
    }

    pub fn try_acquire_chain_reserved(
        &mut self,
        chain: &HierarchicalChain,
        bypass_limit: bool,
    ) -> Result<(), HierarchicalAcquireError> {
        self.try_acquire_chain_inner(chain, bypass_limit, true)
    }

    pub fn acquire_chain_committed_unconditional(
        &mut self,
        chain: &HierarchicalChain,
    ) -> Result<(), HierarchicalAcquireError> {
        self.try_acquire_chain_inner(chain, true, false)
    }

    #[inline]
    pub fn check_reserved_commit_allowed(
        &self,
        chain: &HierarchicalChain,
        bypass_limit: bool,
    ) -> bool {
        if bypass_limit {
            return true;
        }
        for entry in chain.as_slice() {
            if entry.limit != HIERARCHICAL_UNLIMITED
                && (self.get_total(entry.key) as u64) > entry.limit
            {
                return false;
            }
        }
        true
    }

    pub fn commit_reserved_chain(&mut self, chain: &HierarchicalChain) {
        for entry in chain.as_slice() {
            if let Some(idx) = self.find(entry.key) {
                debug_assert!(
                    self.slots[idx].reserved > 0,
                    "StaticHierarchicalTable commit_reserved underflow on {:?}",
                    entry.key
                );
                self.slots[idx].reserved = self.slots[idx].reserved.saturating_sub(1);
                self.slots[idx].committed = self.slots[idx]
                    .committed
                    .checked_add(1)
                    .expect("StaticHierarchicalTable commit_reserved overflow");
            } else {
                debug_assert!(
                    false,
                    "StaticHierarchicalTable commit_reserved missing {:?}",
                    entry.key
                );
            }
        }
    }

    pub fn release_committed_chain(&mut self, chain: &HierarchicalChain, delta: u32) {
        if delta == 0 {
            return;
        }
        for entry in chain.as_slice() {
            self.decrement_counts(entry.key, delta, 0);
        }
    }

    pub fn release_reserved_chain(&mut self, chain: &HierarchicalChain, delta: u32) {
        if delta == 0 {
            return;
        }
        for entry in chain.as_slice() {
            self.decrement_counts(entry.key, 0, delta);
        }
    }

    #[inline]
    pub fn is_chain_over_limit(&self, chain: &HierarchicalChain) -> bool {
        for entry in chain.as_slice() {
            if entry.limit != HIERARCHICAL_UNLIMITED
                && (self.get_committed(entry.key) as u64) > entry.limit
            {
                return true;
            }
        }
        false
    }
}

/// S7 IRQ-safe, allocation-free composite-key hierarchical ledger backing
/// [`OwnerKey::UserNsUid`] resource classes (such as [`ResourceClass::RlimitNproc`]).
pub struct StaticHierarchicalLedger {
    class: ResourceClass,
    inner: Mutex<StaticHierarchicalTable>,
}

impl StaticHierarchicalLedger {
    pub const fn new(class: ResourceClass) -> Self {
        Self {
            class,
            inner: Mutex::new(StaticHierarchicalTable::new()),
        }
    }

    #[inline]
    pub const fn class(&self) -> ResourceClass {
        self.class
    }

    #[inline]
    pub fn lock(&self) -> spin::MutexGuard<'_, StaticHierarchicalTable> {
        self.inner.lock()
    }

    #[inline]
    pub fn try_lock(&self) -> Option<spin::MutexGuard<'_, StaticHierarchicalTable>> {
        self.inner.try_lock()
    }
}

// ============================================================================
// Hosted Unit Tests (S7 Work Item 2)
// ============================================================================

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use alloc::sync::Arc;
    use alloc::vec::Vec;
    use std::sync::Barrier;
    use std::thread;

    #[test]
    fn s7_ledger_basic_raii_quota_and_root_reserve() {
        let _serial = crate::heap_admission::TEST_LEDGER_LOCK.lock();
        crate::publish_heap_budgets();
        let ledger = ResourceLedger::new(ResourceClass::Custom("basic"), HeapClass::SocketObject);
        let policy = QuotaPolicy::global_with_root_reserve(10, 2, 4);

        let uid_a = ResourcePrincipal::effective_host_uid(1000, true);
        let uid_b = ResourcePrincipal::effective_host_uid(1001, true);
        let uid_c = ResourcePrincipal::effective_host_uid(1002, true);
        let host_root = ResourcePrincipal::effective_host_uid(0, true);

        // UID A fills its per-owner cap of 4.
        let mut a_guards = Vec::new();
        for _ in 0..4 {
            a_guards.push(ledger.try_reserve(uid_a, 1, policy).expect("uid A slot"));
        }
        assert_eq!(ledger.owner_used(uid_a.owner), 4);
        assert_eq!(ledger.global_used(), 4);
        assert_eq!(
            ledger.try_reserve(uid_a, 1, policy).err(),
            Some(LedgerError::OwnerQuotaExceeded)
        );

        // UID B fills 4 more -> global reaches 8 = (10 - 2 root reserve).
        let mut b_guards = Vec::new();
        for _ in 0..4 {
            b_guards.push(ledger.try_reserve(uid_b, 1, policy).expect("uid B slot"));
        }
        assert_eq!(ledger.global_used(), 8);

        // UID C must be blocked by root reserve (not OOM, not OwnerQuotaExceeded).
        assert_eq!(
            ledger.try_reserve(uid_c, 1, policy).err(),
            Some(LedgerError::RootReserveProtected)
        );

        // Host root in initial user_ns CAN draw the 2 reserved slots.
        let r1 = ledger
            .try_reserve(host_root, 1, policy)
            .expect("root reserve slot 1");
        let r2 = ledger
            .try_reserve(host_root, 1, policy)
            .expect("root reserve slot 2");
        assert_eq!(ledger.global_used(), 10);
        // Root does not allocate a per-owner map row when root_bypasses_per_owner = true.
        assert_eq!(ledger.owner_used(host_root.owner), 0);
        assert_eq!(
            ledger.try_reserve(host_root, 1, policy).err(),
            Some(LedgerError::GlobalLimitExceeded)
        );

        // Dropping all guards returns global and all owners to exact 0 and prunes map rows.
        drop((r1, r2, a_guards, b_guards));
        assert_eq!(ledger.global_used(), 0);
        assert_eq!(ledger.owner_used(uid_a.owner), 0);
        assert_eq!(ledger.owner_used(uid_b.owner), 0);
        assert_eq!(ledger.tracked_owner_count(), 0);
    }

    #[test]
    fn s7_ledger_nested_user_ns_root_and_unmapped_uid_excluded_from_root_reserve() {
        let _serial = crate::heap_admission::TEST_LEDGER_LOCK.lock();
        crate::publish_heap_budgets();
        let ledger =
            ResourceLedger::new(ResourceClass::Custom("nested_uns"), HeapClass::CoreProcess);
        let policy = QuotaPolicy::global_with_root_reserve(6, 2, 2);

        let uid_a = ResourcePrincipal::effective_host_uid(2000, true);
        let uid_b = ResourcePrincipal::effective_host_uid(2001, true);
        let nested_root = ResourcePrincipal::effective_host_uid(0, false);
        let unmapped = ResourcePrincipal::effective_host_uid(UNMAPPED_HOST_UID, true);
        let initial_root = ResourcePrincipal::effective_host_uid(0, true);

        assert!(!nested_root.eligible_for_root_reserve());
        assert!(!unmapped.in_initial_user_ns);
        assert!(!unmapped.eligible_for_root_reserve());
        assert!(initial_root.eligible_for_root_reserve());

        let g_a = ledger.try_reserve(uid_a, 2, policy).expect("uid A");
        let g_b = ledger.try_reserve(uid_b, 2, policy).expect("uid B");
        assert_eq!(ledger.global_used(), 4);

        // Nested user_ns root (even with host UID 0!) MUST be rejected at root reserve.
        assert_eq!(
            ledger.try_reserve(nested_root, 1, policy).err(),
            Some(LedgerError::RootReserveProtected)
        );
        // Unmapped UID MUST be rejected at root reserve.
        assert_eq!(
            ledger.try_reserve(unmapped, 1, policy).err(),
            Some(LedgerError::RootReserveProtected)
        );
        // Initial user_ns host root succeeds.
        let g_r = ledger
            .try_reserve(initial_root, 2, policy)
            .expect("initial root");
        drop((g_r, g_a, g_b));

        // Even with global headroom available, nested user_ns root is subject to per_owner_limit!
        let g1 = ledger
            .try_reserve(nested_root, 2, policy)
            .expect("nested root up to per_owner_limit");
        assert_eq!(ledger.owner_used(nested_root.owner), 2);
        assert_eq!(
            ledger.try_reserve(nested_root, 1, policy).err(),
            Some(LedgerError::OwnerQuotaExceeded)
        );
        drop(g1);
        assert_eq!(ledger.tracked_owner_count(), 0);
    }

    #[test]
    fn s7_ledger_transfer_policy_and_atomic_resize_rollback() {
        let _serial = crate::heap_admission::TEST_LEDGER_LOCK.lock();
        crate::publish_heap_budgets();
        let ledger = ResourceLedger::new(ResourceClass::Custom("transfer"), HeapClass::Vfs);

        // 1. CreationOwnerOnly refuses transfer without mutating counters.
        let fixed_policy = QuotaPolicy::global_and_per_owner_all(100, 60);
        let p_a = ResourcePrincipal::fs_host_uid(3000, true);
        let p_b = ResourcePrincipal::fs_host_uid(3001, true);
        let mut g_fixed = ledger
            .try_reserve(p_a, 40, fixed_policy)
            .expect("reserve A");
        assert_eq!(
            g_fixed.try_transfer(p_b, fixed_policy),
            Err(LedgerError::TransferNotAllowed)
        );
        assert_eq!(ledger.owner_used(p_a.owner), 40);
        assert_eq!(ledger.owner_used(p_b.owner), 0);
        drop(g_fixed);

        // 2. Transferable succeeds atomically and rolls back on destination quota exhaustion.
        let xfer_policy = QuotaPolicy::global_and_per_owner_all(100, 60)
            .with_transfer_policy(TransferPolicy::Transferable);
        let mut g_a = ledger.try_reserve(p_a, 40, xfer_policy).expect("A=40");
        let g_b = ledger.try_reserve(p_b, 30, xfer_policy).expect("B=30");

        // Moving 40 to B would make B=70 > 60 -> must fail and leave A=40, B=30 untouched.
        assert_eq!(
            g_a.try_transfer(p_b, xfer_policy),
            Err(LedgerError::OwnerQuotaExceeded)
        );
        assert_eq!(ledger.owner_used(p_a.owner), 40);
        assert_eq!(ledger.owner_used(p_b.owner), 30);
        assert_eq!(ledger.global_used(), 70);

        // Simultaneous transfer + shrink to 25 makes B=55 <= 60 -> succeeds atomically!
        g_a.try_update(p_b, 25, xfer_policy)
            .expect("transfer + shrink to B");
        assert_eq!(ledger.owner_used(p_a.owner), 0);
        assert_eq!(ledger.owner_used(p_b.owner), 55);
        assert_eq!(ledger.global_used(), 55);
        assert_eq!(ledger.tracked_owner_count(), 1);

        // KernelInternal transfer charges only global, releasing B's per-owner usage.
        g_a.try_update(ResourcePrincipal::kernel_internal(), 25, xfer_policy)
            .expect("transfer to kernel internal");
        assert_eq!(ledger.owner_used(p_b.owner), 30);
        assert_eq!(ledger.global_used(), 55);

        // Resize beyond global ceiling fails cleanly without mutating state.
        assert_eq!(
            g_a.try_resize(80, xfer_policy),
            Err(LedgerError::GlobalLimitExceeded)
        );
        assert_eq!(g_a.amount(), 25);
        assert_eq!(ledger.global_used(), 55);

        drop((g_a, g_b));
        assert_eq!(ledger.global_used(), 0);
        assert_eq!(ledger.tracked_owner_count(), 0);
    }

    #[test]
    fn s7_ledger_transfer_respects_root_reserve_without_blocking_neutral_unpriv_transfers() {
        let _serial = crate::heap_admission::TEST_LEDGER_LOCK.lock();
        crate::publish_heap_budgets();
        let ledger = ResourceLedger::new(ResourceClass::Custom("xfer_res"), HeapClass::CoreProcess);
        let policy = QuotaPolicy::global_with_root_reserve(10, 2, 4)
            .with_transfer_policy(TransferPolicy::Transferable);

        let uid_a = ResourcePrincipal::real_host_uid(1000, true);
        let uid_b = ResourcePrincipal::real_host_uid(1001, true);
        let uid_c = ResourcePrincipal::real_host_uid(1002, true);
        let root = ResourcePrincipal::real_host_uid(0, true);

        // Fill unpriv cap (8) + 1 root reserve slot -> global = 9 > unpriv_cap (8).
        let mut g_a = ledger.try_reserve(uid_a, 1, policy).expect("uid_a");
        let _g_a_rest = ledger.try_reserve(uid_a, 3, policy).expect("uid_a_rest");
        let _g_b = ledger.try_reserve(uid_b, 4, policy).expect("uid_b");
        let mut g_root = ledger.try_reserve(root, 1, policy).expect("root reserve");
        assert_eq!(ledger.global_used(), 9);

        // Ordinary -> ordinary neutral transfer (amount unchanged) must succeed in both
        // check_update and try_transfer, since it does not consume root reserve.
        assert_eq!(g_a.check_update(uid_c, 1, policy), Ok(()));
        assert_eq!(g_a.try_transfer(uid_c, policy), Ok(()));
        assert_eq!(ledger.owner_used(uid_a.owner), 3);
        assert_eq!(ledger.owner_used(uid_c.owner), 1);
        assert_eq!(ledger.global_used(), 9);

        // Ordinary -> ordinary transfer with size increase still blocked by root reserve.
        assert_eq!(
            g_a.check_update(uid_c, 2, policy),
            Err(LedgerError::RootReserveProtected)
        );
        assert_eq!(
            g_a.try_update(uid_c, 2, policy),
            Err(LedgerError::RootReserveProtected)
        );

        // Initial-root -> ordinary transfer while above unpriv_cap must be rejected.
        assert_eq!(
            g_root.check_update(uid_c, 1, policy),
            Err(LedgerError::RootReserveProtected)
        );
        assert_eq!(
            g_root.try_transfer(uid_c, policy),
            Err(LedgerError::RootReserveProtected)
        );
        assert_eq!(g_root.principal(), root);
        assert_eq!(ledger.owner_used(uid_c.owner), 1);

        // Ordinary -> initial-root transfer succeeds and frees ordinary per-owner count.
        assert_eq!(g_a.check_update(root, 1, policy), Ok(()));
        assert_eq!(g_a.try_transfer(root, policy), Ok(()));
        assert_eq!(ledger.owner_used(uid_c.owner), 0);
        assert_eq!(ledger.global_used(), 9);
    }

    #[test]
    fn s7_ledger_fallible_oom_distinguished_from_quota_with_zero_leak() {
        struct CurrentOwnerGuard;
        impl Drop for CurrentOwnerGuard {
            fn drop(&mut self) {
                crate::heap_admission::set_current_owner(None);
            }
        }

        let _serial = crate::heap_admission::TEST_LEDGER_LOCK.lock();
        crate::publish_heap_budgets();
        let owner =
            crate::heap_admission::HeapOwner::try_new_for_uid(59_701).expect("oom test heap owner");
        let _guard = CurrentOwnerGuard;
        crate::heap_admission::set_current_owner(Some(Arc::clone(&owner)));

        // Exhaust this HeapOwner's non-exec budget so any AdmittedMap allocation fails with OOM.
        let remaining = crate::heap_admission::runtime_owner_non_exec_bytes()
            .saturating_sub(owner.snapshot().used_bytes);
        let p_part = (remaining / 2).min(256 * 1024);
        let r_part = (remaining - p_part) / 2;
        let c_part = remaining - p_part - r_part;
        let _fillers = (
            crate::heap_admission::try_reserve_owned(
                HeapClass::Pipe,
                p_part,
                Some(Arc::clone(&owner)),
            )
            .expect("pipe filler"),
            crate::heap_admission::try_reserve_owned(
                HeapClass::RamFs,
                r_part,
                Some(Arc::clone(&owner)),
            )
            .expect("ramfs filler"),
            crate::heap_admission::try_reserve_owned(
                HeapClass::Coverage,
                c_part,
                Some(Arc::clone(&owner)),
            )
            .expect("coverage filler"),
        );

        let ledger = ResourceLedger::new(ResourceClass::Custom("oom"), HeapClass::SocketObject);
        let policy = QuotaPolicy::global_with_root_reserve(100, 10, 20);
        let p_unpriv = ResourcePrincipal::effective_host_uid(59_701, true);
        let p_root = ResourcePrincipal::effective_host_uid(0, true);

        // Unprivileged first insertion needs map backing -> MUST report OutOfMemory (not quota)!
        let err = ledger
            .try_reserve(p_unpriv, 1, policy)
            .expect_err("map growth must fail with OutOfMemory under exhausted HeapOwner");
        assert_eq!(err, LedgerError::OutOfMemory);
        assert!(err.is_oom());
        assert!(!err.is_quota());
        assert_eq!(ledger.global_used(), 0);
        assert_eq!(ledger.tracked_owner_count(), 0);

        // Host root in initial user_ns bypasses per-owner map allocation -> succeeds even under OOM!
        let r = ledger
            .try_reserve(p_root, 1, policy)
            .expect("root reserve must not depend on per-owner map allocation");
        assert_eq!(ledger.global_used(), 1);
        drop(r);
        assert_eq!(ledger.global_used(), 0);
    }

    #[test]
    fn s7_ledger_multi_owner_atomic_rollback_and_concurrency() {
        let _serial = crate::heap_admission::TEST_LEDGER_LOCK.lock();
        crate::publish_heap_budgets();
        let ledger = ResourceLedger::new(ResourceClass::Custom("multi"), HeapClass::CoreProcess);
        let policy = QuotaPolicy::global_with_root_reserve(32, 4, 3);

        let k1 = OwnerKey::EffectiveHostUid(4001);
        let k2 = OwnerKey::EffectiveHostUid(4002);
        let k3 = OwnerKey::EffectiveHostUid(4003);

        // Fill k2 to its cap of 3.
        let g_fill = ledger
            .try_reserve_multi::<4>(&[k2], false, 3, policy)
            .expect("fill k2");
        assert_eq!(ledger.owner_used(k2), 3);

        // Charging [k1, k2, k3] must fail atomically on k2 and NOT charge k1 or k3!
        assert_eq!(
            ledger
                .try_reserve_multi::<4>(&[k1, k2, k3], false, 1, policy)
                .err(),
            Some(LedgerError::OwnerQuotaExceeded)
        );
        assert_eq!(ledger.owner_used(k1), 0);
        assert_eq!(ledger.owner_used(k2), 3);
        assert_eq!(ledger.owner_used(k3), 0);
        assert_eq!(ledger.global_used(), 3);
        drop(g_fill);
        assert_eq!(ledger.global_used(), 0);
        assert_eq!(ledger.tracked_owner_count(), 0);

        // Concurrent stress: 16 threads racing for 8 unprivileged slots on one UID.
        let conc_ledger =
            ResourceLedger::new(ResourceClass::Custom("conc"), HeapClass::SocketObject);
        let conc_policy = QuotaPolicy::global_with_root_reserve(16, 4, 8);
        let principal = ResourcePrincipal::effective_host_uid(5000, true);
        let barrier = Barrier::new(16);
        let granted = AtomicUsize::new(0);

        thread::scope(|s| {
            for _ in 0..16 {
                s.spawn(|| {
                    barrier.wait();
                    let g = conc_ledger.try_reserve(principal, 1, conc_policy);
                    if g.is_ok() {
                        granted.fetch_add(1, Ordering::AcqRel);
                    }
                    barrier.wait();
                    drop(g);
                });
            }
        });
        assert_eq!(granted.load(Ordering::Acquire), 8);
        assert_eq!(conc_ledger.global_used(), 0);
        assert_eq!(conc_ledger.owner_used(principal.owner), 0);
        assert_eq!(conc_ledger.tracked_owner_count(), 0);
    }

    #[test]
    fn s7_static_atomic_ledger_rlimit_and_override() {
        let ledger = StaticAtomicLedger::<8>::new(ResourceClass::SignalPending);
        let g1 = ledger.try_reserve_unit(7001, 2, false).expect("slot 1");
        let g2 = ledger.try_reserve_unit(7001, 2, false).expect("slot 2");
        assert_eq!(ledger.uid_count(7001), 2);
        assert_eq!(
            ledger.try_reserve_unit(7001, 2, false).err(),
            Some(LedgerError::OwnerQuotaExceeded)
        );
        // Kernel-authoritative override still charges into the same counter!
        let g3 = ledger.try_reserve_unit(7001, 2, true).expect("override");
        assert_eq!(ledger.uid_count(7001), 3);
        drop((g1, g2, g3));
        assert_eq!(ledger.uid_count(7001), 0);
    }

    #[test]
    fn s7_ledger_transfer_sole_owner_preserves_destination_charge() {
        let _serial = crate::heap_admission::TEST_LEDGER_LOCK.lock();
        crate::publish_heap_budgets();
        let ledger = ResourceLedger::new(ResourceClass::VfsXattrBytes, HeapClass::Vfs);
        let policy = QuotaPolicy::global_and_per_owner_all(1024, 512)
            .with_transfer_policy(TransferPolicy::Transferable);

        let uid_a = ResourcePrincipal::fs_host_uid(8101, true);
        let uid_b = ResourcePrincipal::fs_host_uid(8102, true);

        // UID A holds the ONLY row in `owners` (len == 1).
        let mut guard = ledger.try_reserve(uid_a, 128, policy).expect("reserve A");
        assert_eq!(ledger.tracked_owner_count(), 1);
        assert_eq!(ledger.owner_used(uid_a.owner), 128);

        // Transferring the sole entry to previously unseen UID B MUST credit B
        // before debiting A so `AdmittedMap::remove` never reclaims the backing
        // before B's row is inserted.
        guard
            .try_update(uid_b, 96, policy)
            .expect("transfer sole entry from A to B");
        assert_eq!(ledger.owner_used(uid_a.owner), 0);
        assert_eq!(ledger.owner_used(uid_b.owner), 96);
        assert_eq!(ledger.global_used(), 96);
        assert_eq!(ledger.tracked_owner_count(), 1);

        // Dropping the transferred guard must cleanly release B's 96 bytes without panicking.
        drop(guard);
        assert_eq!(ledger.owner_used(uid_b.owner), 0);
        assert_eq!(ledger.global_used(), 0);
        assert_eq!(ledger.tracked_owner_count(), 0);
    }

    #[test]
    fn s7_static_atomic_ledger_reclaims_slots_after_last_release() {
        let ledger = StaticAtomicLedger::<4>::new(ResourceClass::VsockSocket);

        // Fill all 4 slots with distinct live UIDs -> 5th live UID fails with SlotTableExhausted.
        let g1 = ledger.try_reserve_unit(9001, 16, false).expect("uid 9001");
        let g2 = ledger.try_reserve_unit(9002, 16, false).expect("uid 9002");
        let g3 = ledger.try_reserve_unit(9003, 16, false).expect("uid 9003");
        let g4 = ledger.try_reserve_unit(9004, 16, false).expect("uid 9004");
        assert_eq!(
            ledger.try_reserve_unit(9005, 16, false).err(),
            Some(LedgerError::SlotTableExhausted)
        );

        // Releasing one UID immediately frees its slot for a brand-new UID.
        drop(g2);
        assert_eq!(ledger.uid_count(9002), 0);
        let g5 = ledger
            .try_reserve_unit(9005, 16, false)
            .expect("reclaimed slot must accept uid 9005");
        assert_eq!(ledger.uid_count(9005), 1);
        drop((g1, g3, g4, g5));

        // Cycling far more sequential UIDs than `SLOTS` must never exhaust the table.
        for uid in 10_000u32..10_128u32 {
            let g = ledger
                .try_reserve_unit(uid, 16, false)
                .expect("sequential UID must reuse reclaimed slot");
            assert_eq!(ledger.uid_count(uid), 1);
            drop(g);
            assert_eq!(ledger.uid_count(uid), 0);
        }

        // Concurrent reserve/release stress across overlapping UIDs on a 4-slot table.
        let conc = StaticAtomicLedger::<4>::new(ResourceClass::VsockSocket);
        let barrier = Barrier::new(8);
        let conc_ref = &conc;
        let barrier_ref = &barrier;
        thread::scope(|s| {
            for tid in 0u32..8u32 {
                s.spawn(move || {
                    barrier_ref.wait();
                    let uid = 20_000 + (tid % 4);
                    for _ in 0..64 {
                        let g = conc_ref
                            .try_reserve_unit(uid, 64, false)
                            .expect("conc slot");
                        drop(g);
                    }
                });
            }
        });
        for uid in 20_000u32..20_004u32 {
            assert_eq!(conc.uid_count(uid), 0);
        }
    }

    #[test]
    fn s7_bounded_resource_ledger_reclaims_slots_without_heap_charge() {
        let ledger = BoundedResourceLedger::<2>::new(ResourceClass::DrmBackingBytes);
        let policy = QuotaPolicy::per_owner_only(8192, true);
        let u1 = ResourcePrincipal::effective_host_uid(1001, true);
        let u2 = ResourcePrincipal::effective_host_uid(1002, true);
        let u3 = ResourcePrincipal::effective_host_uid(1003, true);

        let g1 = ledger.try_reserve(u1, 4096, policy).expect("u1");
        let g2 = ledger.try_reserve(u2, 4096, policy).expect("u2");
        assert_eq!(ledger.tracked_owner_count(), 2);
        assert_eq!(
            ledger.try_reserve(u3, 4096, policy).err(),
            Some(LedgerError::OutOfMemory)
        );
        // Per-owner cap still enforces OwnerQuotaExceeded before slot check.
        assert_eq!(
            ledger.try_reserve(u1, 8192, policy).err(),
            Some(LedgerError::OwnerQuotaExceeded)
        );
        // Dropping u1 immediately reclaims its slot for u3.
        drop(g1);
        assert_eq!(ledger.owner_used(u1.owner), 0);
        assert_eq!(ledger.tracked_owner_count(), 1);
        let g3 = ledger
            .try_reserve(u3, 4096, policy)
            .expect("u3 reuses slot");
        assert_eq!(ledger.owner_used(u3.owner), 4096);
        assert_eq!(ledger.global_used(), 8192);
        drop((g2, g3));
        assert_eq!(ledger.global_used(), 0);
        assert_eq!(ledger.tracked_owner_count(), 0);
    }

    #[test]
    fn s7_static_hierarchical_ledger_wraparound_backward_shift_and_pins() {
        let mut table = StaticHierarchicalTable::new();
        let target_a = HIERARCHICAL_LEDGER_CAP - 1; // 8191
        let target_b = 0usize; // wraps past 8191 -> 0

        let mut keys_at_end = Vec::new();
        let mut keys_at_zero = Vec::new();
        let mut uid = 1u32;
        while keys_at_end.len() < 3 || keys_at_zero.len() < 2 {
            let k = HierarchicalUserNsKey::new(0x7777_0001, uid);
            let h = hash_hierarchical_key(k);
            if h == target_a && keys_at_end.len() < 3 {
                keys_at_end.push(k);
            } else if h == target_b && keys_at_zero.len() < 2 {
                keys_at_zero.push(k);
            }
            uid += 1;
        }

        // Insert a colliding cluster crossing the 8191 -> 0 -> 1 -> 2 -> 3 boundary:
        // slot 8191: end[0] (ideal 8191)
        // slot 0:    end[1] (ideal 8191, wrapped!)
        // slot 1:    zero[0] (ideal 0)
        // slot 2:    end[2] (ideal 8191, wrapped!)
        // slot 3:    zero[1] (ideal 0, pinned zero-count!)
        table
            .try_acquire_chain_committed(&HierarchicalChain::single(keys_at_end[0], 10), false)
            .expect("end[0]");
        table
            .try_acquire_chain_committed(&HierarchicalChain::single(keys_at_end[1], 10), false)
            .expect("end[1]");
        table
            .try_acquire_chain_committed(&HierarchicalChain::single(keys_at_zero[0], 10), false)
            .expect("zero[0]");
        table
            .try_acquire_chain_reserved(&HierarchicalChain::single(keys_at_end[2], 10), false)
            .expect("end[2]");
        table
            .pin_chain(&HierarchicalChain::single(
                keys_at_zero[1],
                HIERARCHICAL_UNLIMITED,
            ))
            .expect("pin zero[1]");
        assert_eq!(table.used_slots(), 5);
        assert_eq!(table.get_total(keys_at_zero[1]), 0);
        assert_eq!(table.get_pins(keys_at_zero[1]), 1);
        assert!(table.contains_key(keys_at_zero[1]));

        // Delete the first element at slot 8191: end[1] MUST wrap backward to 8191,
        // zero[0] MUST move to 0, end[2] MUST stay reachable, and pinned zero[1] MUST stay reachable!
        table.release_committed_chain(&HierarchicalChain::single(keys_at_end[0], 10), 1);
        assert!(!table.contains_key(keys_at_end[0]));
        assert_eq!(table.used_slots(), 4);
        assert_eq!(table.get_committed(keys_at_end[1]), 1);
        assert_eq!(table.get_committed(keys_at_zero[0]), 1);
        assert_eq!(table.get_total(keys_at_end[2]), 1);
        assert_eq!(table.get_pins(keys_at_zero[1]), 1);

        // Delete the middle element zero[0]; survivors and pinned zero-count key remain intact.
        table.release_committed_chain(&HierarchicalChain::single(keys_at_zero[0], 10), 1);
        assert!(!table.contains_key(keys_at_zero[0]));
        assert_eq!(table.used_slots(), 3);
        assert_eq!(table.get_committed(keys_at_end[1]), 1);
        assert_eq!(table.get_total(keys_at_end[2]), 1);
        assert_eq!(table.get_pins(keys_at_zero[1]), 1);

        // Reinsert deleted keys and then tear everything down cleanly.
        table
            .try_acquire_chain_committed(&HierarchicalChain::single(keys_at_end[0], 10), false)
            .expect("reinsert end[0]");
        assert_eq!(table.used_slots(), 4);
        table.release_committed_chain(&HierarchicalChain::single(keys_at_end[0], 10), 1);
        table.release_committed_chain(&HierarchicalChain::single(keys_at_end[1], 10), 1);
        table.release_reserved_chain(&HierarchicalChain::single(keys_at_end[2], 10), 1);
        table.unpin_chain(&HierarchicalChain::single(
            keys_at_zero[1],
            HIERARCHICAL_UNLIMITED,
        ));
        assert_eq!(table.used_slots(), 0);
        assert!(!table.contains_key(keys_at_zero[1]));
    }

    #[test]
    fn s7_ledger_transfer_persistent_noop_normal_and_saturating() {
        let _serial = crate::heap_admission::TEST_LEDGER_LOCK.lock();
        crate::publish_heap_budgets();
        let ledger = ResourceLedger::new(ResourceClass::Ext2MappingBytes, HeapClass::Vfs);

        let uid_a = OwnerKey::FsHostUid(9100);
        let uid_b = OwnerKey::FsHostUid(9200);
        ledger
            .try_charge_persistent(uid_a, 8192, false)
            .expect("charge uid_a");
        assert_eq!(ledger.owner_used(uid_a), 8192);
        assert_eq!(ledger.owner_used(uid_b), 0);
        assert_eq!(ledger.global_used(), 8192);

        // Self-transfer and zero-amount transfer are no-ops.
        ledger.transfer_persistent(uid_a, uid_a, 4096);
        assert_eq!(ledger.owner_used(uid_a), 8192);
        assert_eq!(ledger.global_used(), 8192);
        ledger.transfer_persistent(uid_a, uid_b, 0);
        assert_eq!(ledger.owner_used(uid_a), 8192);
        assert_eq!(ledger.owner_used(uid_b), 0);
        assert_eq!(ledger.global_used(), 8192);

        // Normal partial then full transfer across distinct UIDs.
        ledger.transfer_persistent(uid_a, uid_b, 4096);
        assert_eq!(ledger.owner_used(uid_a), 4096);
        assert_eq!(ledger.owner_used(uid_b), 4096);
        assert_eq!(ledger.global_used(), 8192);

        ledger.transfer_persistent(uid_a, uid_b, 4096);
        assert_eq!(ledger.owner_used(uid_a), 0);
        assert_eq!(ledger.owner_used(uid_b), 8192);
        assert_eq!(ledger.tracked_owner_count(), 1);
        assert_eq!(ledger.global_used(), 8192);

        // Saturating subtraction when debit exceeds source balance (both from 0 and partial).
        ledger.transfer_persistent(uid_a, uid_b, 16_384);
        assert_eq!(ledger.owner_used(uid_a), 0);
        assert_eq!(ledger.owner_used(uid_b), 8192 + 16_384);

        ledger
            .try_charge_persistent(uid_a, 1024, false)
            .expect("recharge uid_a");
        ledger.transfer_persistent(uid_a, uid_b, 4096);
        assert_eq!(ledger.owner_used(uid_a), 0);
        assert_eq!(ledger.owner_used(uid_b), 8192 + 16_384 + 4096);
        assert_eq!(ledger.tracked_owner_count(), 1);

        ledger.clear_persistent();
        assert_eq!(ledger.owner_used(uid_a), 0);
        assert_eq!(ledger.owner_used(uid_b), 0);
        assert_eq!(ledger.global_used(), 0);
        assert_eq!(ledger.tracked_owner_count(), 0);
    }
}
