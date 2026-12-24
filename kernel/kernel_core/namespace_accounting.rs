use alloc::sync::Arc;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use mm::{AdmittedMap, HeapClass};
use spin::Mutex;

/// Namespace types tracked by per-host-UID namespace quotas (`user.max_*_namespaces`).
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NamespaceKind {
    User = 0,
    Pid = 1,
    Mount = 2,
    Ipc = 3,
    Uts = 4,
    Cgroup = 5,
    Time = 6,
    Net = 7,
}

pub const NAMESPACE_KIND_COUNT: usize = 8;

/// Default per-host-UID ceiling per namespace type (well below the 4096 global cap).
pub const DEFAULT_MAX_NS_PER_USER: u32 = 512;

/// Global slots reserved exclusively for host root (`host_uid == 0` in the
/// initial user namespace) whenever `global_limit > ROOT_NS_RESERVE`.
pub const ROOT_NS_RESERVE: u32 = 512;

/// Maximum valid value accepted by `/proc/sys/user/max_*_namespaces`.
pub const MAX_SYSCTL_NS_PER_USER: u32 = 4096;

/// Maximum unique ancestor creator host UIDs charged on a single namespace
/// creation (`MAX_USER_NS_LEVEL` = 32 ancestors + creator itself).
const MAX_CHARGED_UIDS: usize = 33;

/// Live sysctl limits backing `/proc/sys/user/max_*_namespaces`.
static SYSCTL_MAX_NAMESPACES: [AtomicU32; NAMESPACE_KIND_COUNT] =
    [const { AtomicU32::new(DEFAULT_MAX_NS_PER_USER) }; NAMESPACE_KIND_COUNT];

/// Read the active per-host-UID limit for `kind`.
#[inline]
pub fn max_namespaces_per_user(kind: NamespaceKind) -> u32 {
    SYSCTL_MAX_NAMESPACES[kind as usize].load(Ordering::Acquire)
}

/// Update the active per-host-UID limit for `kind` (`0..=MAX_SYSCTL_NS_PER_USER`).
///
/// Serializes against `PER_UID_NS_COUNTS[kind]` so a concurrent limit reduction
/// is strictly linearized with in-flight quota checks.
pub fn set_max_namespaces_per_user(kind: NamespaceKind, value: u32) -> Result<(), ()> {
    if value > MAX_SYSCTL_NS_PER_USER {
        return Err(());
    }
    let _guard = PER_UID_NS_COUNTS[kind as usize].lock();
    SYSCTL_MAX_NAMESPACES[kind as usize].store(value, Ordering::Release);
    Ok(())
}

/// Dynamic, heap-admitted per-host-UID namespace counter table for one
/// `NamespaceKind`. Entries are pruned immediately at zero and capacity is
/// pre-reserved atomically before charging so historical ancestor UIDs can
/// never trigger spurious fixed-table exhaustion.
struct PerUidKindTable {
    counts: AdmittedMap<u32, u16>,
}

impl PerUidKindTable {
    const fn new() -> Self {
        Self {
            counts: AdmittedMap::new(HeapClass::CoreProcess),
        }
    }

    fn count_for(&self, uid: u32) -> u32 {
        self.counts.get(&uid).copied().map(u32::from).unwrap_or(0)
    }

    fn try_charge(&mut self, uids: &[u32], limit: u32) -> Result<(), NamespaceCreateError> {
        if uids.is_empty() {
            return Ok(());
        }
        if limit == 0 {
            return Err(NamespaceCreateError::MaxCount);
        }
        let mut new_rows_needed = 0usize;
        for &uid in uids {
            match self.counts.get(&uid) {
                Some(&cur) => {
                    let cur = u32::from(cur);
                    if cur >= limit || cur >= u32::from(u16::MAX) {
                        return Err(NamespaceCreateError::MaxCount);
                    }
                }
                None => {
                    new_rows_needed += 1;
                }
            }
        }
        if new_rows_needed > 0 {
            self.counts
                .ensure_capacity_for(new_rows_needed)
                .map_err(|_| NamespaceCreateError::OutOfMemory)?;
        }
        for &uid in uids {
            if let Some(cur) = self.counts.get_mut(&uid) {
                *cur += 1;
            } else {
                let _ = self.counts.insert_unique_reserved(uid, 1);
            }
        }
        Ok(())
    }

    fn release(&mut self, uids: &[u32]) {
        for &uid in uids {
            let remove = if let Some(cur) = self.counts.get_mut(&uid) {
                *cur = cur.saturating_sub(1);
                *cur == 0
            } else {
                false
            };
            if remove {
                self.counts.remove(&uid);
            }
        }
    }
}

static PER_UID_NS_COUNTS: [Mutex<PerUidKindTable>; NAMESPACE_KIND_COUNT] =
    [const { Mutex::new(PerUidKindTable::new()) }; NAMESPACE_KIND_COUNT];

/// Resolve the current task's effective host UID consistently across legacy
/// namespace constructors without a pre-captured credential snapshot. Never
/// substitutes the real UID on lock contention; uses blocking credential
/// authorization and fails closed to `u32::MAX` if unmapped.
pub(crate) fn current_effective_host_uid() -> u32 {
    if let Some(pid) = crate::process::current_pid() {
        if let Some((creds_arc, user_ns)) = crate::process::with_process_ref(pid, |proc_arc| {
            let proc = proc_arc.lock();
            (proc.shared_credentials(), proc.user_ns.clone())
        }) {
            let auth = creds_arc.begin_authorization();
            let c = auth.read();
            return c.host_effective_ids(&user_ns).0.unwrap_or(u32::MAX);
        }
    }
    mm::heap_admission::current_host_uid().unwrap_or(0)
}

/// Read the active live namespace count charged to host `uid` for `kind`.
pub fn per_uid_namespace_count(uid: u32, kind: NamespaceKind) -> u32 {
    PER_UID_NS_COUNTS[kind as usize].lock().count_for(uid)
}

/// Deduplicated stack set of non-root host UIDs charged for one namespace
/// creation (creator host UID plus the creator host UID of every ancestor
/// non-root `UserNamespace`). Only host root (`len == 0`) inside the initial
/// user namespace (`in_initial_user_ns == true`) may draw from `ROOT_NS_RESERVE`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NamespaceChargeSet {
    uids: [u32; MAX_CHARGED_UIDS],
    len: u8,
    in_initial_user_ns: bool,
}

impl NamespaceChargeSet {
    pub(crate) const fn empty() -> Self {
        Self {
            uids: [0; MAX_CHARGED_UIDS],
            len: 0,
            in_initial_user_ns: true,
        }
    }

    pub(crate) fn push_uid(&mut self, uid: u32) {
        if uid == 0 {
            return;
        }
        let n = self.len as usize;
        if self.uids[..n].contains(&uid) || n >= MAX_CHARGED_UIDS {
            return;
        }
        self.uids[n] = uid;
        self.len = (n + 1) as u8;
    }

    /// Build the charge set for a namespace owned by `owner_user_ns` created by
    /// `creator_host_uid`, charging both the creator and the creator of each
    /// non-root ancestor `UserNamespace`.
    pub(crate) fn from_user_ns(
        owner_user_ns: &crate::user_namespace::UserNamespace,
        creator_host_uid: u32,
    ) -> Self {
        let mut set = Self {
            uids: [0; MAX_CHARGED_UIDS],
            len: 0,
            in_initial_user_ns: owner_user_ns.is_root(),
        };
        set.push_uid(creator_host_uid);
        if !owner_user_ns.is_root() {
            set.push_uid(owner_user_ns.network_owner_uid());
        }
        let mut cur = owner_user_ns.parent();
        while let Some(ns) = cur {
            if !ns.is_root() {
                set.push_uid(ns.network_owner_uid());
            }
            cur = ns.parent();
        }
        set
    }

    /// Build the charge set for a namespace owned by `owner_user_ns` created by
    /// the current task, charging the current task's effective host UID plus
    /// the creator of each non-root ancestor `UserNamespace`.
    pub(crate) fn for_owner_user_ns(owner_user_ns: &crate::user_namespace::UserNamespace) -> Self {
        Self::from_user_ns(owner_user_ns, current_effective_host_uid())
    }

    /// Build the charge set from the current task's effective host UID (used by
    /// legacy namespace constructors that do not take an explicit `UserNamespace`).
    pub(crate) fn for_current_task() -> Self {
        let mut set = Self::empty();
        set.push_uid(current_effective_host_uid());
        set
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u32] {
        &self.uids[..self.len as usize]
    }

    #[inline]
    pub(crate) fn is_non_root(&self) -> bool {
        self.len > 0
    }

    /// Returns `true` only for host root (`uid == 0`) operating directly inside
    /// the initial user namespace. Nested user namespaces never consume
    /// `ROOT_NS_RESERVE` even when created by host UID 0.
    #[inline]
    pub(crate) fn eligible_for_root_reserve(&self) -> bool {
        self.in_initial_user_ns && self.len == 0
    }
}

#[derive(Debug)]
pub(crate) struct NamespaceCountPermit {
    counter: &'static AtomicU32,
    kind: Option<NamespaceKind>,
    charge_set: NamespaceChargeSet,
}

impl NamespaceCountPermit {
    pub(crate) fn try_acquire(counter: &'static AtomicU32, limit: u32) -> Result<Self, ()> {
        counter
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |count| {
                if count < limit {
                    count.checked_add(1)
                } else {
                    None
                }
            })
            .map_err(|_| ())?;
        Ok(Self {
            counter,
            kind: None,
            charge_set: NamespaceChargeSet::empty(),
        })
    }

    /// Acquire one global slot together with per-host-UID quota charges for
    /// every non-root UID in `charge_set`, preserving `ROOT_NS_RESERVE` global
    /// slots for host root in the initial user namespace.
    pub(crate) fn try_acquire_with_quota(
        counter: &'static AtomicU32,
        limit: u32,
        kind: NamespaceKind,
        charge_set: NamespaceChargeSet,
    ) -> Result<Self, NamespaceCreateError> {
        let effective_global_limit =
            if !charge_set.eligible_for_root_reserve() && limit > ROOT_NS_RESERVE {
                limit - ROOT_NS_RESERVE
            } else {
                limit
            };
        counter
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |count| {
                if count < effective_global_limit {
                    count.checked_add(1)
                } else {
                    None
                }
            })
            .map_err(|_| NamespaceCreateError::MaxCount)?;

        if charge_set.is_non_root() {
            let mut table = PER_UID_NS_COUNTS[kind as usize].lock();
            let per_user_limit = max_namespaces_per_user(kind);
            if let Err(err) = table.try_charge(charge_set.as_slice(), per_user_limit) {
                drop(table);
                counter.fetch_sub(1, Ordering::SeqCst);
                return Err(err);
            }
        }

        Ok(Self {
            counter,
            kind: Some(kind),
            charge_set,
        })
    }
}

impl Drop for NamespaceCountPermit {
    fn drop(&mut self) {
        if let Some(kind) = self.kind {
            if self.charge_set.is_non_root() {
                PER_UID_NS_COUNTS[kind as usize]
                    .lock()
                    .release(self.charge_set.as_slice());
            }
        }
        self.counter.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NamespaceCreateError {
    MaxCount,
    IdOverflow,
    OutOfMemory,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NamespaceCreateStage {
    RootPath,
    ArcLayout,
    HeapReserve,
    ArcAllocation,
    HeapCommit,
}

#[derive(Clone, Copy)]
pub(crate) struct NamespaceCreateContext {
    counter: &'static AtomicU32,
    next_id: &'static AtomicU64,
    limit: u32,
    quota: Option<(NamespaceKind, NamespaceChargeSet)>,
    #[cfg(any(test, feature = "namespace_probe"))]
    fault: Option<NamespaceCreateStage>,
    #[cfg(feature = "namespace_probe")]
    fault_observed: Option<&'static core::sync::atomic::AtomicBool>,
}

impl NamespaceCreateContext {
    pub(crate) const fn new(
        counter: &'static AtomicU32,
        next_id: &'static AtomicU64,
        limit: u32,
    ) -> Self {
        Self {
            counter,
            next_id,
            limit,
            quota: None,
            #[cfg(any(test, feature = "namespace_probe"))]
            fault: None,
            #[cfg(feature = "namespace_probe")]
            fault_observed: None,
        }
    }

    pub(crate) const fn with_quota(
        counter: &'static AtomicU32,
        next_id: &'static AtomicU64,
        limit: u32,
        kind: NamespaceKind,
        charge_set: NamespaceChargeSet,
    ) -> Self {
        Self {
            counter,
            next_id,
            limit,
            quota: Some((kind, charge_set)),
            #[cfg(any(test, feature = "namespace_probe"))]
            fault: None,
            #[cfg(feature = "namespace_probe")]
            fault_observed: None,
        }
    }

    #[cfg(feature = "namespace_probe")]
    pub(crate) fn with_fault(
        mut self,
        stage: NamespaceCreateStage,
        observed: &'static core::sync::atomic::AtomicBool,
    ) -> Self {
        self.fault = Some(stage);
        self.fault_observed = Some(observed);
        self
    }

    #[cfg(any(test, feature = "namespace_probe"))]
    fn observe_injection(&self) {
        #[cfg(feature = "namespace_probe")]
        if let Some(observed) = self.fault_observed {
            observed.store(true, Ordering::Release);
        }
    }

    #[cfg(feature = "namespace_probe")]
    pub(crate) fn with_id_source(mut self, next_id: &'static AtomicU64) -> Self {
        self.next_id = next_id;
        self
    }

    pub(crate) fn reserve_id(&self) -> Result<(NamespaceCountPermit, u64), NamespaceCreateError> {
        let permit = match self.quota {
            Some((kind, charge_set)) => NamespaceCountPermit::try_acquire_with_quota(
                self.counter,
                self.limit,
                kind,
                charge_set,
            )?,
            None => NamespaceCountPermit::try_acquire(self.counter, self.limit)
                .map_err(|_| NamespaceCreateError::MaxCount)?,
        };
        let id = self
            .next_id
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |next| {
                next.checked_add(1)
            })
            .map_err(|_| NamespaceCreateError::IdOverflow)?;
        Ok((permit, id))
    }

    #[inline]
    pub(crate) fn check(&self, _stage: NamespaceCreateStage) -> Result<(), ()> {
        #[cfg(any(test, feature = "namespace_probe"))]
        if self.fault == Some(_stage) {
            self.observe_injection();
            return Err(());
        }
        Ok(())
    }

    pub(crate) fn try_arc<T>(&self, value: T) -> Result<Arc<T>, ()> {
        #[cfg(any(test, feature = "namespace_probe"))]
        if self.fault == Some(NamespaceCreateStage::ArcAllocation) {
            let failed = Arc::try_new_in(value, RejectAllocation);
            assert!(failed.is_err());
            self.observe_injection();
            return Err(());
        }
        Arc::try_new(value).map_err(|_| ())
    }
}

#[cfg(any(test, feature = "namespace_probe"))]
struct RejectAllocation;

#[cfg(any(test, feature = "namespace_probe"))]
unsafe impl core::alloc::Allocator for RejectAllocation {
    fn allocate(
        &self,
        _layout: core::alloc::Layout,
    ) -> Result<core::ptr::NonNull<[u8]>, core::alloc::AllocError> {
        Err(core::alloc::AllocError)
    }

    unsafe fn deallocate(&self, _ptr: core::ptr::NonNull<u8>, _layout: core::alloc::Layout) {
        unreachable!()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    extern crate std;

    use super::*;
    use alloc::boxed::Box;
    use std::sync::Barrier;
    use std::thread;

    fn test_context(limit: u32) -> NamespaceCreateContext {
        NamespaceCreateContext::new(
            Box::leak(Box::new(AtomicU32::new(1))),
            Box::leak(Box::new(AtomicU64::new(1))),
            limit,
        )
    }

    pub(crate) fn check_constructor<T, Error: core::fmt::Debug + PartialEq>(
        create: impl Fn(&NamespaceCreateContext) -> Result<Arc<T>, Error>,
        no_memory: Error,
        max_count: Error,
        id_overflow: Error,
        stages: &[NamespaceCreateStage],
    ) {
        let context = test_context(3);
        let live = create(&context).expect("live sibling");
        assert_eq!(context.counter.load(Ordering::SeqCst), 2);
        for &stage in stages {
            let failing = NamespaceCreateContext {
                fault: Some(stage),
                ..context
            };
            for _attempt in 0..4 {
                assert_eq!(create(&failing).err().as_ref(), Some(&no_memory));
                assert_eq!(context.counter.load(Ordering::SeqCst), 2, "{stage:?}");
            }
        }
        let last_slot = create(&context).expect("last slot");
        assert_eq!(context.counter.load(Ordering::SeqCst), 3);
        assert_eq!(create(&context).err().as_ref(), Some(&max_count));
        assert_eq!(context.counter.load(Ordering::SeqCst), 3);
        let retained = Arc::clone(&last_slot);
        drop(last_slot);
        assert_eq!(context.counter.load(Ordering::SeqCst), 3);
        drop(retained);
        assert_eq!(context.counter.load(Ordering::SeqCst), 2);
        context.next_id.store(u64::MAX, Ordering::SeqCst);
        assert_eq!(create(&context).err().as_ref(), Some(&id_overflow));
        assert_eq!(context.counter.load(Ordering::SeqCst), 2);
        drop(live);
        assert_eq!(context.counter.load(Ordering::SeqCst), 1);
    }

    pub(crate) fn check_depth<T, Error: core::fmt::Debug + PartialEq>(
        root: Arc<T>,
        depth: u8,
        create: impl Fn(Arc<T>, &NamespaceCreateContext) -> Result<Arc<T>, Error>,
        max_depth: Error,
    ) {
        let context = test_context(u32::from(depth) + 2);
        let mut parent = Arc::clone(&root);
        for _level in 0..depth {
            parent = create(parent, &context).expect("child within depth limit");
        }
        assert_eq!(context.counter.load(Ordering::SeqCst), u32::from(depth) + 1);
        assert_eq!(
            create(Arc::clone(&parent), &context).err().as_ref(),
            Some(&max_depth)
        );
        assert_eq!(context.counter.load(Ordering::SeqCst), u32::from(depth) + 1);
        drop(parent);
        assert_eq!(context.counter.load(Ordering::SeqCst), 1);
        assert_eq!(Arc::strong_count(&root), 1);
    }

    pub(crate) fn check_concurrent<T: Send + Sync, Error: core::fmt::Debug>(
        create: impl Fn(&NamespaceCreateContext) -> Result<Arc<T>, Error> + Sync,
    ) {
        const WORKERS: usize = 16;
        const LIMIT: u32 = 4;
        let context = test_context(LIMIT);
        let barrier = Barrier::new(WORKERS + 1);
        let successes = AtomicU32::new(0);
        thread::scope(|scope| {
            for _worker in 0..WORKERS {
                scope.spawn(|| {
                    barrier.wait();
                    let child = create(&context);
                    if child.is_ok() {
                        successes
                            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |count| {
                                count.checked_add(1)
                            })
                            .expect("bounded test success counter");
                    }
                    barrier.wait();
                    barrier.wait();
                    drop(child);
                });
            }
            barrier.wait();
            barrier.wait();
            let observed_count = context.counter.load(Ordering::SeqCst);
            let observed_successes = successes.load(Ordering::SeqCst);
            barrier.wait();
            assert_eq!(observed_count, LIMIT);
            assert_eq!(observed_successes, LIMIT - 1);
        });
        assert_eq!(context.counter.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn permit_rejects_full_counter_without_wrap() {
        let counter = Box::leak(Box::new(AtomicU32::new(u32::MAX)));
        assert!(NamespaceCountPermit::try_acquire(counter, u32::MAX).is_err());
        assert_eq!(counter.load(Ordering::SeqCst), u32::MAX);
    }

    static QUOTA_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

    #[test]
    fn kc_cgroup_ns5_per_user_cap_isolates_uids_and_reserves_root() {
        let _serial = QUOTA_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let prev_limit = max_namespaces_per_user(NamespaceKind::User);
        set_max_namespaces_per_user(NamespaceKind::User, 12).expect("set test user ns cap");

        let root_user_ns = Arc::clone(&crate::user_namespace::ROOT_USER_NAMESPACE);
        let uid_a = 41_001u32;
        let uid_b = 41_002u32;
        let mut uid_a_ns = alloc::vec::Vec::new();

        // As uid A, create user namespaces until refusal: must stop at the exact per-user cap.
        loop {
            match crate::user_namespace::UserNamespace::new_child_with_owner(
                Arc::clone(&root_user_ns),
                Some((uid_a, uid_a)),
            ) {
                Ok(ns) => uid_a_ns.push(ns),
                Err(crate::user_namespace::UserNsError::MaxNamespaces) => break,
                Err(other) => panic!("unexpected error creating user ns for uid A: {:?}", other),
            }
            assert!(
                uid_a_ns.len() <= 16,
                "uid A exceeded configured per-user cap without refusal"
            );
        }
        assert_eq!(uid_a_ns.len(), 12);
        assert_eq!(per_uid_namespace_count(uid_a, NamespaceKind::User), 12);

        // uid B and host root (0) must still be able to create user namespaces.
        let uid_b_ns = crate::user_namespace::UserNamespace::new_child_with_owner(
            Arc::clone(&root_user_ns),
            Some((uid_b, uid_b)),
        )
        .expect("uid B must not be blocked by uid A's namespace cap");
        assert_eq!(per_uid_namespace_count(uid_b, NamespaceKind::User), 1);

        let root_child_ns = crate::user_namespace::UserNamespace::new_child_with_owner(
            Arc::clone(&root_user_ns),
            Some((0, 0)),
        )
        .expect("host root must still be able to create user namespaces");

        drop(root_child_ns);
        drop(uid_b_ns);
        drop(uid_a_ns);
        assert_eq!(per_uid_namespace_count(uid_a, NamespaceKind::User), 0);
        assert_eq!(per_uid_namespace_count(uid_b, NamespaceKind::User), 0);

        set_max_namespaces_per_user(NamespaceKind::User, prev_limit).expect("restore cap");
    }

    #[test]
    fn kc_cgroup_ns5_ancestor_user_ns_charging_and_root_reserve() {
        let _serial = QUOTA_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let prev_limit = max_namespaces_per_user(NamespaceKind::Mount);
        set_max_namespaces_per_user(NamespaceKind::Mount, 4).expect("set test mount cap");

        let root_user_ns = Arc::clone(&crate::user_namespace::ROOT_USER_NAMESPACE);
        let uid_outer = 42_001u32;
        let uid_inner = 42_002u32;
        let outer_ns = crate::user_namespace::UserNamespace::new_child_with_owner(
            Arc::clone(&root_user_ns),
            Some((uid_outer, uid_outer)),
        )
        .expect("create outer user ns");

        let charge_set = NamespaceChargeSet::from_user_ns(&outer_ns, uid_inner);
        assert_eq!(charge_set.as_slice(), &[uid_inner, uid_outer]);

        let counter = Box::leak(Box::new(AtomicU32::new(0)));
        let permit = NamespaceCountPermit::try_acquire_with_quota(
            counter,
            MAX_SYSCTL_NS_PER_USER,
            NamespaceKind::Mount,
            charge_set,
        )
        .expect("charge both inner creator and outer ancestor creator");
        assert_eq!(per_uid_namespace_count(uid_inner, NamespaceKind::Mount), 1);
        assert_eq!(per_uid_namespace_count(uid_outer, NamespaceKind::Mount), 1);
        drop(permit);
        assert_eq!(per_uid_namespace_count(uid_inner, NamespaceKind::Mount), 0);
        assert_eq!(per_uid_namespace_count(uid_outer, NamespaceKind::Mount), 0);

        // Verify ROOT_NS_RESERVE: when global count reaches (limit - ROOT_NS_RESERVE),
        // non-root creation fails closed while host root (empty charge set) still succeeds.
        counter.store(MAX_SYSCTL_NS_PER_USER - ROOT_NS_RESERVE, Ordering::SeqCst);
        let mut non_root = NamespaceChargeSet::empty();
        non_root.push_uid(uid_outer);
        assert!(
            NamespaceCountPermit::try_acquire_with_quota(
                counter,
                MAX_SYSCTL_NS_PER_USER,
                NamespaceKind::Mount,
                non_root,
            )
            .is_err(),
            "non-root must not consume ROOT_NS_RESERVE slots"
        );
        let root_permit = NamespaceCountPermit::try_acquire_with_quota(
            counter,
            MAX_SYSCTL_NS_PER_USER,
            NamespaceKind::Mount,
            NamespaceChargeSet::empty(),
        )
        .expect("host root in initial user ns must be able to draw from ROOT_NS_RESERVE");
        drop(root_permit);

        // Nested user namespace created by host UID 0 must NOT draw from ROOT_NS_RESERVE.
        let nested_root_user_ns = crate::user_namespace::UserNamespace::new_child_with_owner(
            Arc::clone(&root_user_ns),
            Some((0, 0)),
        )
        .expect("create nested uid-0 user ns");
        let nested_uid0_charge = NamespaceChargeSet::from_user_ns(&nested_root_user_ns, 0);
        assert!(
            !nested_uid0_charge.eligible_for_root_reserve(),
            "nested user ns must not be eligible for ROOT_NS_RESERVE even for host UID 0"
        );
        assert!(
            NamespaceCountPermit::try_acquire_with_quota(
                counter,
                MAX_SYSCTL_NS_PER_USER,
                NamespaceKind::Mount,
                nested_uid0_charge,
            )
            .is_err(),
            "nested user ns created by host UID 0 must not consume ROOT_NS_RESERVE"
        );
        drop(nested_root_user_ns);
        drop(outer_ns);

        set_max_namespaces_per_user(NamespaceKind::Mount, prev_limit).expect("restore mount cap");
    }
}
