//! CPU Set (cpuset) Implementation for CPU Isolation
//!
//! Provides CPU isolation by allowing processes to be restricted to a subset of CPUs.
//! This is the foundation for cgroup CPU controller and container CPU isolation.
//!
//! # Architecture
//!
//! ```text
//! +------------------+
//! |   Root Cpuset    |  <- All online CPUs (ID 0)
//! |   cpus_allowed   |
//! +--------+---------+
//!          |
//!     +----+----+
//!     |         |
//!  +--v--+   +--v--+
//!  |Set A|   |Set B|  <- User-created cpusets (subsets of parent)
//!  +-----+   +-----+
//! ```
//!
//! # Effective Affinity
//!
//! The effective CPU mask for a task is:
//! `online_mask ∩ cpuset_mask ∩ task_affinity`
//!
//! This ensures tasks only run on CPUs that are:
//! 1. Currently online
//! 2. In the task's cpuset
//! 3. In the task's personal affinity mask
//!
//! # Usage
//!
//! ```rust,ignore
//! // Create a cpuset limited to CPUs 0-3 (management needs a CpusetAdmin)
//! let admin = CpusetAdmin::authorize()?;
//! let id = cpuset_create(&admin, 0b1111, CpusetId::ROOT)?;
//!
//! // Attach a process to this cpuset
//! cpuset_attach(pid, id)?;
//!
//! // The process is now restricted to CPUs 0-3
//! ```

use crate::lock_ordering::{LockClassKey, LockLevel, LockdepMutex, LockdepRwLock};
use alloc::collections::BTreeMap;
use alloc::sync::{Arc, Weak};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// Unique identifier for a cpuset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CpusetId(pub u32);

impl CpusetId {
    /// Root cpuset ID (contains all CPUs)
    pub const ROOT: CpusetId = CpusetId(0);

    /// Invalid cpuset ID (used for error returns)
    pub const INVALID: CpusetId = CpusetId(u32::MAX);
}

/// A cpuset node representing a set of CPUs.
///
/// Tasks attached to a cpuset can only run on CPUs in its `cpus_allowed` mask.
/// Cpusets form a hierarchy where children are subsets of their parent.
pub struct CpusetNode {
    /// Unique identifier for this cpuset
    pub id: CpusetId,
    /// Bitmask of CPUs allowed (bit N = CPU N)
    cpus_allowed: AtomicU64,
    /// Parent cpuset (None for root)
    parent: Option<Weak<CpusetNode>>,
    /// Cached hierarchy depth. Bounds every scheduler-side ancestry fold.
    depth: u8,
    /// Number of tasks attached to this cpuset
    task_count: AtomicU32,
}

impl CpusetNode {
    /// Create a new cpuset node.
    fn new(id: CpusetId, cpus: u64, parent: Option<Weak<CpusetNode>>, depth: u8) -> Self {
        Self {
            id,
            cpus_allowed: AtomicU64::new(cpus),
            parent,
            depth,
            task_count: AtomicU32::new(0),
        }
    }

    /// Get the CPU mask for this cpuset.
    #[inline]
    pub fn cpus(&self) -> u64 {
        self.cpus_allowed.load(Ordering::Acquire)
    }

    /// Set the CPU mask for this cpuset.
    ///
    /// Note: Caller must ensure the new mask is a subset of the parent's mask.
    /// Internal publication primitive.  Callers outside this module must use
    /// `cpuset_set_cpus`, which validates online/parent masks and rejects an
    /// empty set before reaching the atomic store.
    fn set_cpus(&self, cpus: u64) {
        self.cpus_allowed.store(cpus, Ordering::Release);
    }

    /// Get the number of tasks in this cpuset.
    #[inline]
    pub fn task_count(&self) -> u32 {
        self.task_count.load(Ordering::Relaxed)
    }

    /// Increment task count when a task joins.
    fn task_joined(&self) {
        self.task_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Decrement task count when a task leaves.
    fn task_left(&self) {
        self.task_count.fetch_sub(1, Ordering::Relaxed);
    }

    /// Check if a CPU is allowed by this cpuset.
    #[inline]
    pub fn cpu_allowed(&self, cpu_id: usize) -> bool {
        if cpu_id >= 64 {
            return false;
        }
        let mask = self.cpus_allowed.load(Ordering::Relaxed);
        (mask & (1u64 << cpu_id)) != 0
    }

    /// Get the effective CPU mask considering parent hierarchy.
    ///
    /// Returns the intersection of this cpuset's mask with all ancestors.
    pub fn effective_cpus(&self) -> u64 {
        let mut mask = self.cpus_allowed.load(Ordering::Acquire);
        let mut cursor = self.parent.as_ref().and_then(Weak::upgrade);
        for _ in 0..self.depth {
            let Some(parent) = cursor else { return 0 };
            mask &= parent.cpus_allowed.load(Ordering::Acquire);
            cursor = parent.parent.as_ref().and_then(Weak::upgrade);
        }
        mask
    }
}

/// Global cpuset registry.
struct CpusetRegistry {
    /// Map from cpuset ID to cpuset node
    sets: BTreeMap<CpusetId, Arc<CpusetNode>>,
    /// Next available cpuset ID
    next_id: u32,
}

impl CpusetRegistry {
    fn new() -> Self {
        Self {
            sets: BTreeMap::new(),
            next_id: 1, // 0 is reserved for root
        }
    }
}

/// Global cpuset registry protected by RwLock.
static CPUSET_REGISTRY: LockdepRwLock<Option<CpusetRegistry>> = LockdepRwLock::new(
    None,
    LockClassKey::new("CPUSET_REGISTRY"),
    LockLevel::Process,
);

/// Root cpuset (contains all online CPUs).
static ROOT_CPUSET: LockdepMutex<Option<Arc<CpusetNode>>> =
    LockdepMutex::new(None, LockClassKey::new("ROOT_CPUSET"), LockLevel::Process);

/// Lock-free mirror of the root cpuset's allowed CPU mask (`u64::MAX` before
/// `cpuset::init()`, updated atomically by `init()` and `cpuset_set_cpus()`).
static ROOT_CPUSET_MASK: AtomicU64 = AtomicU64::new(u64::MAX);

/// True once `cpuset::init()` has populated `CPUSET_REGISTRY` and the fast
/// mask cache.
static CPUSET_INITIALIZED: AtomicBool = AtomicBool::new(false);

const CPUSET_FAST_CACHE_SLOTS: usize = 64;

/// Lock-free per-cpuset effective CPU mask cache (`cpuset_id < 64`), updated
/// synchronously under `CPUSET_REGISTRY.write()` on `init`, `cpuset_create`,
/// `cpuset_destroy`, and `cpuset_set_cpus`.
static CPUSET_FAST_MASK_CACHE: [AtomicU64; CPUSET_FAST_CACHE_SLOTS] =
    [const { AtomicU64::new(0) }; CPUSET_FAST_CACHE_SLOTS];

/// Seqlock guarding multi-slot updates across `ROOT_CPUSET_MASK` and
/// `CPUSET_FAST_MASK_CACHE` (odd = write in progress, even = consistent
/// hierarchy snapshot). Prevents any concurrent lock-free reader from observing
/// a torn parent/child mask during simultaneous CPU add+remove mutations.
static CPUSET_CACHE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Monotonic generation bumped on every cpuset topology/mask mutation.
static CPUSET_GENERATION: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
static CPUSET_REGISTRY_READS_TEST: AtomicU64 = AtomicU64::new(0);

#[inline]
fn try_read_fast_cpuset_mask(cpuset_id: CpusetId) -> Option<u64> {
    let seq1 = CPUSET_CACHE_SEQ.load(Ordering::Acquire);
    if (seq1 & 1) != 0 {
        return None;
    }
    let mask = if cpuset_id == CpusetId::ROOT {
        ROOT_CPUSET_MASK.load(Ordering::Acquire)
    } else if (cpuset_id.0 as usize) < CPUSET_FAST_CACHE_SLOTS
        && CPUSET_INITIALIZED.load(Ordering::Acquire)
    {
        CPUSET_FAST_MASK_CACHE[cpuset_id.0 as usize].load(Ordering::Acquire)
    } else {
        return None;
    };
    core::sync::atomic::fence(Ordering::Acquire);
    let seq2 = CPUSET_CACHE_SEQ.load(Ordering::Acquire);
    if seq1 == seq2 {
        Some(mask)
    } else {
        None
    }
}

#[inline]
pub fn root_cpuset_mask() -> u64 {
    ROOT_CPUSET_MASK.load(Ordering::Acquire)
}

#[inline]
pub fn cpuset_generation() -> u64 {
    CPUSET_GENERATION.load(Ordering::Acquire)
}

#[inline]
fn bump_cpuset_generation() {
    // lint-fetch-add: allow (monotonic cpuset cache generation)
    CPUSET_GENERATION.fetch_add(1, Ordering::AcqRel);
}

/// Synchronize `ROOT_CPUSET_MASK` and `CPUSET_FAST_MASK_CACHE` atomically under
/// `CPUSET_REGISTRY.write()` using `CPUSET_CACHE_SEQ` seqlock bracketing so
/// lock-free readers never observe a torn parent/child effective mask.
fn sync_fast_mask_cache_locked(registry: &CpusetRegistry, new_root_mask: Option<u64>) {
    // lint-fetch-add: allow (seqlock writer enter: odd)
    CPUSET_CACHE_SEQ.fetch_add(1, Ordering::AcqRel);
    if let Some(root_mask) = new_root_mask {
        ROOT_CPUSET_MASK.store(root_mask, Ordering::Release);
    }
    for (idx, slot) in CPUSET_FAST_MASK_CACHE.iter().enumerate() {
        let mask = registry
            .sets
            .get(&CpusetId(idx as u32))
            .map(|node| node.effective_cpus())
            .unwrap_or(0);
        slot.store(mask, Ordering::Release);
    }
    // lint-fetch-add: allow (seqlock writer exit: even)
    CPUSET_CACHE_SEQ.fetch_add(1, Ordering::Release);
}

/// Initialize the cpuset subsystem.
///
/// Creates the root cpuset containing all online CPUs.
/// Must be called after CPU enumeration is complete.
pub fn init() {
    let online_mask = online_cpu_mask();

    // Create root cpuset
    let root = Arc::new(CpusetNode::new(CpusetId::ROOT, online_mask, None, 0));

    // Store root cpuset
    *ROOT_CPUSET.lock() = Some(Arc::clone(&root));

    // Initialize registry with root
    let mut registry = CpusetRegistry::new();
    registry.sets.insert(CpusetId::ROOT, root);
    sync_fast_mask_cache_locked(&registry, Some(online_mask));
    *CPUSET_REGISTRY.write() = Some(registry);
    CPUSET_INITIALIZED.store(true, Ordering::Release);
    bump_cpuset_generation();

    // Register cpuset callbacks with kernel_core for fork/exit notifications and cgroup cpuset kicks
    kernel_core::register_cpuset_task_joined(cpuset_task_joined_callback);
    kernel_core::register_cpuset_task_left(cpuset_task_left_callback);
    kernel_core::process::register_task_cpu_mask(crate::enhanced_scheduler::try_task_cpu_mask);
    kernel_core::register_cpuset_kick_cpus(
        crate::enhanced_scheduler::Scheduler::kick_cpus_for_cpuset,
    );

    klog_always!(
        "[CPUSET] Initialized: {} CPU(s) online",
        online_mask.count_ones()
    );
    // I.1 klog containment: Full topology mask only in debug builds.
    #[cfg(debug_assertions)]
    kprintln!("[CPUSET] Root mask: 0x{:016x}", online_mask);
}

/// Get the current online CPU mask.
///
/// Returns the authoritative online-CPU bitmap from cpu_local,
/// not the capacity. Only bits for CPUs that have completed AP initialization
/// and called `mark_cpu_online()` are set. This prevents affinity and cpuset
/// masks from including registered-but-offline CPU IDs.
#[inline]
pub fn online_cpu_mask() -> u64 {
    cpu_local::online_cpu_mask()
}

/// Get the root cpuset.
pub fn root_cpuset() -> Option<Arc<CpusetNode>> {
    ROOT_CPUSET.lock().clone()
}

/// Get a cpuset by ID.
pub fn get_cpuset(id: CpusetId) -> Option<Arc<CpusetNode>> {
    CPUSET_REGISTRY.read().as_ref()?.sets.get(&id).cloned()
}

/// Proof that the caller passed the cpuset management gate.
///
/// Cpuset create/destroy/set_cpus repartition CPUs for every task in the
/// subtree, a host-global effect like cgroup management. They used to be bare
/// `pub fn`s with no authorization layer, leaving the whole check to a syscall
/// wrapper that does not exist yet. Each management entry point now requires
/// a `CpusetAdmin`, which only [`CpusetAdmin::authorize`] constructs, and also
/// calls `lsm::hook_sched_cpuset`. A future syscall therefore cannot reach
/// them without the privilege check and MAC mediation.
pub struct CpusetAdmin {
    subject: lsm::ProcessCtx,
}

impl CpusetAdmin {
    /// Authorize the current context for cpuset management.
    ///
    /// A task must be host root (user-namespace-mapped euid 0) or hold
    /// `CapRights::ADMIN`, the same gate as `sys_cgroup_create` (R93-17,
    /// R133-1). A context with no current task is kernel context (boot
    /// self-tests, kernel threads) and acts as the kernel subject. A task
    /// whose credentials cannot be read fails closed. The token is not bound
    /// to a task: authorize in the requesting task's own context, never in a
    /// deferred worker acting on its behalf.
    pub fn authorize() -> Result<Self, CpusetError> {
        match lsm::ProcessCtx::from_current() {
            Some(subject) => {
                // P-4 (N-5): Cpuset governance matches cgroup governance — requires
                // root-ns CAP_SYS_ADMIN or root-ns CapRights::ADMIN (never bare euid == 0).
                if kernel_core::process::current_has_cgroup_governance_with_proc(
                    kernel_core::CapRights::ADMIN,
                    None,
                )
                .unwrap_or(false)
                {
                    Ok(Self { subject })
                } else {
                    Err(CpusetError::PermissionDenied)
                }
            }
            None if kernel_core::current_pid().is_none() => Ok(Self {
                subject: lsm::ProcessCtx::new(0, 0, 0, 0, 0, 0),
            }),
            None => Err(CpusetError::PermissionDenied),
        }
    }

    /// MAC-mediate one management operation.
    fn mediate(&self, op: u32, cpuset_id: CpusetId, cpus: u64) -> Result<(), CpusetError> {
        lsm::hook_sched_cpuset(&self.subject, op, u64::from(cpuset_id.0), cpus)
            .map_err(|_| CpusetError::PermissionDenied)
    }
}

/// Create a new cpuset with the specified CPU mask.
///
/// # Arguments
/// * `admin` - Proof of the cpuset management privilege
/// * `cpus` - Bitmask of CPUs to allow (must be subset of root)
/// * `parent_id` - Parent cpuset ID (or ROOT for top-level)
///
/// # Returns
/// * `Ok(CpusetId)` - ID of the new cpuset
/// * `Err(CpusetError)` - If creation fails
pub fn cpuset_create(
    admin: &CpusetAdmin,
    cpus: u64,
    parent_id: CpusetId,
) -> Result<CpusetId, CpusetError> {
    admin.mediate(lsm::cpuset_op::CREATE, parent_id, cpus)?;
    let mut registry_guard = CPUSET_REGISTRY.write();
    let registry = registry_guard.as_mut().ok_or(CpusetError::NotInitialized)?;

    // Get parent cpuset
    let parent = registry
        .sets
        .get(&parent_id)
        .ok_or(CpusetError::InvalidParent)?;
    const MAX_CPUSET_DEPTH: u8 = 16;
    let depth = parent.depth.checked_add(1).ok_or(CpusetError::TooDeep)?;
    if depth > MAX_CPUSET_DEPTH {
        return Err(CpusetError::TooDeep);
    }

    // Validate mask is subset of parent's effective mask
    let parent_mask = parent.effective_cpus();
    if (cpus & !parent_mask) != 0 {
        return Err(CpusetError::InvalidMask);
    }

    // Validate mask is not empty
    if cpus == 0 {
        return Err(CpusetError::EmptyMask);
    }

    // Allocate new ID
    let id = CpusetId(registry.next_id);
    registry.next_id = registry
        .next_id
        .checked_add(1)
        .ok_or(CpusetError::TooManySets)?;

    // Create cpuset node
    let node = Arc::new(CpusetNode::new(
        id,
        cpus,
        Some(Arc::downgrade(parent)),
        depth,
    ));
    let eff = node.effective_cpus();
    registry.sets.insert(id, node);
    if (id.0 as usize) < CPUSET_FAST_CACHE_SLOTS {
        CPUSET_FAST_MASK_CACHE[id.0 as usize].store(eff, Ordering::Release);
    }
    bump_cpuset_generation();

    Ok(id)
}

/// Destroy a cpuset.
///
/// The cpuset must have no attached tasks and no child cpusets. `admin` is
/// the R190-4 management proof.
pub fn cpuset_destroy(admin: &CpusetAdmin, id: CpusetId) -> Result<(), CpusetError> {
    if id == CpusetId::ROOT {
        return Err(CpusetError::CannotDestroyRoot);
    }
    admin.mediate(lsm::cpuset_op::DESTROY, id, 0)?;

    let mut registry_guard = CPUSET_REGISTRY.write();
    let registry = registry_guard.as_mut().ok_or(CpusetError::NotInitialized)?;

    // Get cpuset and check task count
    let cpuset = registry.sets.get(&id).ok_or(CpusetError::NotFound)?;
    if cpuset.task_count() > 0 {
        return Err(CpusetError::NotEmpty);
    }

    // Prevent destroying cpusets that still have children
    // This would leave orphaned cpusets that bypass parent mask constraints
    let has_children = registry.sets.values().any(|child| {
        child
            .parent
            .as_ref()
            .and_then(|w| w.upgrade())
            .map(|p| p.id == cpuset.id)
            .unwrap_or(false)
    });
    if has_children {
        return Err(CpusetError::NotEmpty); // Reuse NotEmpty - has child cpusets
    }

    registry.sets.remove(&id);
    if (id.0 as usize) < CPUSET_FAST_CACHE_SLOTS {
        CPUSET_FAST_MASK_CACHE[id.0 as usize].store(0, Ordering::Release);
    }
    bump_cpuset_generation();
    Ok(())
}

/// Legacy cpusets track counts, not member PIDs. On a narrowing with
/// active CBS reservations, check each admitted task's bounded ancestry.
/// Admission takes the configuration lock under the PCB, so never wait on
/// a task here.
fn check_deadline_members<'a>(
    registry: &CpusetRegistry,
    id: CpusetId,
    members: impl Iterator<Item = &'a kernel_core::process::ProcessArc>,
) -> Result<(), CpusetError> {
    for pcb in members {
        let task = pcb.try_lock().ok_or(CpusetError::NotEmpty)?;
        if !kernel_core::sched_policy::dl_requires_root_domain(&task) {
            continue;
        }
        let mut node = registry
            .sets
            .get(&CpusetId(task.cpuset_id))
            .ok_or(CpusetError::InvalidParent)?
            .clone();
        for _ in 0..=node.depth {
            if node.id == id {
                return Err(CpusetError::NotEmpty);
            }
            let Some(parent) = node.parent.as_ref() else {
                break;
            };
            node = parent.upgrade().ok_or(CpusetError::InvalidParent)?;
        }
    }
    Ok(())
}

/// Update the CPU mask of a cpuset.
///
/// # Arguments
/// * `admin` - Proof of the cpuset management privilege
/// * `id` - Cpuset ID
/// * `cpus` - New CPU mask (must be subset of parent)
pub fn cpuset_set_cpus(admin: &CpusetAdmin, id: CpusetId, cpus: u64) -> Result<(), CpusetError> {
    admin.mediate(lsm::cpuset_op::SET_CPUS, id, cpus)?;
    if cpus == 0 {
        return Err(CpusetError::EmptyMask);
    }

    let online = online_cpu_mask();
    let removed = {
        let _config = kernel_core::cgroup::lock_cpuset_config();
        let registry_guard = CPUSET_REGISTRY.write();
        let registry = registry_guard.as_ref().ok_or(CpusetError::NotInitialized)?;

        let cpuset = registry.sets.get(&id).ok_or(CpusetError::NotFound)?;

        // For root, validate against online CPUs
        if id == CpusetId::ROOT {
            if (cpus & !online) != 0 {
                return Err(CpusetError::InvalidMask);
            }
        } else {
            // For non-root, validate against parent's effective mask
            // Return error if parent is missing or dropped
            // This prevents bypassing parent mask constraints after orphaning
            match &cpuset.parent {
                Some(parent_weak) => {
                    match parent_weak.upgrade() {
                        Some(parent) => {
                            let parent_mask = parent.effective_cpus();
                            if (cpus & !parent_mask) != 0 {
                                return Err(CpusetError::InvalidMask);
                            }
                        }
                        None => {
                            // Parent has been destroyed - hierarchy integrity violated
                            return Err(CpusetError::InvalidParent);
                        }
                    }
                }
                None => {
                    // Non-root cpuset without parent reference - should not happen
                    return Err(CpusetError::InvalidParent);
                }
            }
        }

        let old_mask = cpuset.cpus();
        let removed = old_mask & !cpus;
        if removed & online != 0 && kernel_core::sched_policy::dl_total_bw_units() != 0 {
            let table = kernel_core::process::PROCESS_TABLE
                .try_read()
                .ok_or(CpusetError::NotEmpty)?;
            check_deadline_members(registry, id, table.iter().flatten())?;
        }

        // Narrowing a parent must never strand a descendant with an empty effective mask.
        if removed != 0 {
            for candidate in registry.sets.values() {
                if candidate.id == id {
                    continue;
                }
                let mut eff = candidate.cpus() & online;
                let mut cursor = candidate.parent.as_ref().and_then(Weak::upgrade);
                let mut is_descendant = false;
                for _ in 0..candidate.depth {
                    let Some(ancestor) = cursor else {
                        eff = 0;
                        break;
                    };
                    if ancestor.id == id {
                        eff &= cpus;
                        is_descendant = true;
                    } else {
                        eff &= ancestor.cpus();
                    }
                    cursor = ancestor.parent.as_ref().and_then(Weak::upgrade);
                }
                if is_descendant && eff == 0 {
                    return Err(CpusetError::EmptyMask);
                }
            }
        }

        cpuset.set_cpus(cpus);
        sync_fast_mask_cache_locked(registry, (id == CpusetId::ROOT).then_some(cpus));
        bump_cpuset_generation();
        removed
    };

    // C3 (#90): a wider mask can make a queued task dispatchable on a CPU
    // that has ruled its queue out. The tasks of a cpuset are not listed, so
    // every queue is published; each CPU then looks again on its next pass.
    kernel_core::steal_hint::hint().publish_all();

    // Evict any tasks still executing on CPUs removed from this cpuset mask.
    let removed_online = removed & online;
    if removed_online != 0 {
        crate::enhanced_scheduler::Scheduler::kick_cpus_for_cpuset(removed_online);
    }
    Ok(())
}

/// Nonblocking lookup of the raw effective cpuset mask (before intersecting
/// with `online_cpu_mask()` and `task_affinity`).
///
/// For `CpusetId::ROOT` and initialized cpusets with `id < 64`, reads lock-free
/// atomic mirrors directly with ZERO `CPUSET_REGISTRY` locks.
#[inline]
pub fn try_cpuset_effective_mask(cpuset_id: CpusetId) -> Option<u64> {
    if let Some(mask) = try_read_fast_cpuset_mask(cpuset_id) {
        return Some(mask);
    }
    #[cfg(test)]
    // lint-fetch-add: allow (hosted test lock acquisition counter)
    CPUSET_REGISTRY_READS_TEST.fetch_add(1, Ordering::Relaxed);
    let registry = CPUSET_REGISTRY.try_read()?;
    Some(match registry.as_ref() {
        None => online_cpu_mask(),
        Some(registry) => registry
            .sets
            .get(&cpuset_id)
            .map(|cpuset| cpuset.effective_cpus())
            .unwrap_or(0),
    })
}

/// Get the effective CPU mask for a task.
///
/// This computes: `online_mask ∩ cpuset_mask ∩ task_affinity`
///
/// # Arguments
/// * `cpuset_id` - Task's cpuset ID
/// * `task_affinity` - Task's personal affinity mask (0 = all CPUs)
#[inline]
pub fn effective_cpus(cpuset_id: CpusetId, task_affinity: u64) -> u64 {
    let online = online_cpu_mask();

    let cpuset_mask = if let Some(mask) = try_read_fast_cpuset_mask(cpuset_id) {
        mask
    } else {
        #[cfg(test)]
        // lint-fetch-add: allow (hosted test lock acquisition counter)
        CPUSET_REGISTRY_READS_TEST.fetch_add(1, Ordering::Relaxed);
        let registry_guard = CPUSET_REGISTRY.read();
        match registry_guard.as_ref() {
            // Early boot before `cpuset::init()`: no cpuset isolation active yet.
            None => online,
            // Once initialized, a missing/destroyed cpuset MUST fail closed (0),
            // never open to all online CPUs.
            Some(registry) => registry
                .sets
                .get(&cpuset_id)
                .map(|cs| cs.effective_cpus())
                .unwrap_or(0),
        }
    };

    // task_affinity == 0 means "no restriction"
    let affinity = if task_affinity == 0 {
        online
    } else {
        task_affinity
    };

    online & cpuset_mask & affinity
}

/// Nonblocking twin for the timer IRQ-return scheduler path.
///
/// Registry contention is distinct from a missing cpuset: callers must skip
/// the candidate and retry on a later bounded scan rather than escaping the
/// cpuset constraint or blocking with IF=0.
#[inline]
pub fn try_effective_cpus(cpuset_id: CpusetId, task_affinity: u64) -> Option<u64> {
    let online = online_cpu_mask();
    let cpuset_mask = try_cpuset_effective_mask(cpuset_id)?;

    let affinity = if task_affinity == 0 {
        online
    } else {
        task_affinity
    };
    Some(online & cpuset_mask & affinity)
}

/// Check if a CPU is allowed for a task given its cpuset and affinity.
///
/// # Arguments
/// * `cpu_id` - CPU to check
/// * `cpuset_id` - Task's cpuset ID
/// * `task_affinity` - Task's personal affinity mask (0 = all CPUs)
#[inline]
pub fn is_cpu_allowed(cpu_id: usize, cpuset_id: CpusetId, task_affinity: u64) -> bool {
    if cpu_id >= 64 {
        return false;
    }
    let mask = effective_cpus(cpuset_id, task_affinity);
    (mask & (1u64 << cpu_id)) != 0
}

/// Called when a task joins a cpuset.
///
/// Holds `CPUSET_REGISTRY.read()` across the `task_count` increment so a
/// concurrent `cpuset_destroy` (`write()` lock) cannot observe `task_count == 0`
/// and delete the cpuset while a task is joining it.
pub fn task_joined(cpuset_id: CpusetId) {
    let registry_guard = CPUSET_REGISTRY.read();
    if let Some(cpuset) = registry_guard.as_ref().and_then(|r| r.sets.get(&cpuset_id)) {
        cpuset.task_joined();
    }
}

/// Called when a task leaves a cpuset.
pub fn task_left(cpuset_id: CpusetId) {
    let registry_guard = CPUSET_REGISTRY.read();
    if let Some(cpuset) = registry_guard.as_ref().and_then(|r| r.sets.get(&cpuset_id)) {
        cpuset.task_left();
    }
}

/// Callback wrapper for task_joined (used by kernel_core callback system)
///
/// This function matches the CpusetTaskJoinedCallback signature (fn(u32))
/// and is registered during cpuset initialization.
fn cpuset_task_joined_callback(cpuset_id: u32) {
    task_joined(CpusetId(cpuset_id));
}

/// Callback wrapper for task_left (used by kernel_core callback system)
///
/// This function matches the CpusetTaskLeftCallback signature (fn(u32))
/// and is registered during cpuset initialization.
fn cpuset_task_left_callback(cpuset_id: u32) {
    task_left(CpusetId(cpuset_id));
}

/// Errors that can occur during cpuset operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpusetError {
    /// Cpuset subsystem not initialized
    NotInitialized,
    /// Cpuset not found
    NotFound,
    /// Invalid parent cpuset
    InvalidParent,
    /// CPU mask is not a subset of parent
    InvalidMask,
    /// CPU mask is empty
    EmptyMask,
    /// Cannot destroy root cpuset
    CannotDestroyRoot,
    /// Cpuset has attached tasks
    NotEmpty,
    /// Too many cpusets created
    TooManySets,
    /// Cpuset hierarchy exceeds the scheduler's bounded ancestry walk.
    TooDeep,
    /// Permission denied
    PermissionDenied,
}

impl CpusetError {
    /// Convert to errno-style error code.
    pub fn to_errno(&self) -> i32 {
        match self {
            CpusetError::NotInitialized => -22,   // EINVAL
            CpusetError::NotFound => -2,          // ENOENT
            CpusetError::InvalidParent => -22,    // EINVAL
            CpusetError::InvalidMask => -22,      // EINVAL
            CpusetError::EmptyMask => -22,        // EINVAL
            CpusetError::CannotDestroyRoot => -1, // EPERM
            CpusetError::NotEmpty => -16,         // EBUSY
            CpusetError::TooManySets => -12,      // ENOMEM
            CpusetError::TooDeep => -22,          // EINVAL
            CpusetError::PermissionDenied => -1,  // EPERM
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_narrowing_checks_deadline_members_in_descendants() {
        use kernel_core::process::{Process, ProcessNameSnapshot};
        let mut registry = CpusetRegistry::new();
        let root = Arc::new(CpusetNode::new(CpusetId::ROOT, 3, None, 0));
        let child = Arc::new(CpusetNode::new(
            CpusetId(1),
            3,
            Some(Arc::downgrade(&root)),
            1,
        ));
        registry.sets.insert(root.id, root);
        registry.sets.insert(child.id, child);
        let pcb = Process::try_new_pcb(
            30_100,
            0,
            ProcessNameSnapshot::from_parts("legacy-dl", ""),
            120,
        )
        .unwrap();
        {
            let mut task = pcb.lock();
            task.cpuset_id = 1;
            task.sched_policy = kernel_core::sched_policy::SCHED_DEADLINE;
        }
        let narrow = |id| check_deadline_members(&registry, id, core::iter::once(&pcb));
        assert_eq!(narrow(CpusetId::ROOT), Err(CpusetError::NotEmpty));
        assert_eq!(narrow(CpusetId(1)), Err(CpusetError::NotEmpty));
        pcb.lock().cpuset_id = 0;
        assert_eq!(narrow(CpusetId(1)), Ok(()));
    }

    #[test]
    fn test_effective_cpus() {
        // Test with 8 CPUs online
        let online = 0xFF; // CPUs 0-7
        let cpuset = 0x0F; // CPUs 0-3
        let affinity = 0x03; // CPUs 0-1

        // Effective should be intersection
        let eff = online & cpuset & affinity;
        assert_eq!(eff, 0x03); // CPUs 0-1
    }

    #[test]
    fn test_cpu_allowed() {
        let mask = 0b1010u64; // CPUs 1 and 3

        assert!(!is_bit_set(mask, 0));
        assert!(is_bit_set(mask, 1));
        assert!(!is_bit_set(mask, 2));
        assert!(is_bit_set(mask, 3));
    }

    fn is_bit_set(mask: u64, bit: usize) -> bool {
        bit < 64 && (mask & (1u64 << bit)) != 0
    }

    #[test]
    fn root_cpuset_effective_cpus_takes_zero_registry_locks() {
        let reads_before = CPUSET_REGISTRY_READS_TEST.load(Ordering::Acquire);
        for _ in 0..16 {
            let _ = try_effective_cpus(CpusetId::ROOT, 0);
            let _ = effective_cpus(CpusetId::ROOT, 0b1);
        }
        assert_eq!(
            CPUSET_REGISTRY_READS_TEST.load(Ordering::Acquire),
            reads_before,
            "root cpuset affinity checks must not acquire CPUSET_REGISTRY"
        );
    }
}
