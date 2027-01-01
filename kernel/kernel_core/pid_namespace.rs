//! PID Namespace Support
//!
//! Implements Linux-compatible PID namespaces for process isolation.
//!
//! # Overview
//!
//! PID namespaces provide isolated PID number spaces. Each namespace has:
//! - Its own PID numbering starting from 1
//! - A hierarchical relationship with parent namespaces
//! - An "init" process (PID 1) that owns the namespace
//!
//! # Linux Compatibility
//!
//! - Processes have a PID in each ancestor namespace (root has global PID)
//! - Parent namespaces can see child namespace processes (with parent's PID)
//! - Child namespaces cannot see parent namespace processes
//! - When namespace init (PID 1) dies, all processes in namespace are killed
//!
//! # Usage
//!
//! ```rust,ignore
//! // Create a new child namespace
//! let child_ns = PidNamespace::new_child(parent_ns);
//!
//! // Allocate PID chain for a new process
//! let chain = assign_pid_chain(child_ns, global_pid)?;
//!
//! // Translate PID between namespaces
//! let ns_pid = pid_in_namespace(&ns, global_pid);
//! let global = resolve_pid_in_namespace(&ns, ns_pid);
//! ```

use alloc::alloc::{AllocError, Allocator, Global};
use alloc::sync::{Arc, Weak};
use cap::NamespaceId;
use core::alloc::Layout;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use mm::{
    arc_charge_bytes, try_reserve_heap, AdmittedMap, AdmittedVec, HeapCharge, HeapClass,
    PreparedAdmittedMapCapacity, PreparedAdmittedVecCapacity, RetiredAdmittedMapCapacity,
    RetiredAdmittedVecCapacity,
};
use spin::Mutex;

use crate::process::ProcessId;

// ============================================================================
// Constants
// ============================================================================

/// Maximum PID namespace nesting depth (Linux default is 32)
pub const MAX_PID_NS_LEVEL: u8 = 32;

/// Largest namespace-local PID. Namespace PIDs are never reused (`next_pid`
/// only grows), so this is a namespace's lifetime fork budget; they never
/// index kernel stacks. LEAD-KSTACK-WINDOW-1 keeps it at the value the
/// stack-address `process::MAX_PID` had before that bound shrank to the
/// kernel-stack region.
const MAX_NS_PID: ProcessId = 116_508;
const PID_PATH_SLOTS: usize = MAX_PID_NS_LEVEL as usize + 1;

/// Numeric exit identity survives removal of the live namespace memberships.
/// Namespace IDs never wrap/reuse; the PCB owns this snapshot until reap.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExitPidIdentity {
    entries: [(u64, ProcessId); PID_PATH_SLOTS],
    len: usize,
}

impl ExitPidIdentity {
    pub const fn empty() -> Self {
        Self {
            entries: [(0, 0); PID_PATH_SLOTS],
            len: 0,
        }
    }

    pub fn capture(entries: impl IntoIterator<Item = (u64, ProcessId)>) -> Self {
        let mut identity = Self::empty();
        for entry in entries {
            assert!(
                identity.len < PID_PATH_SLOTS,
                "PID namespace chain exceeded its depth bound"
            );
            identity.entries[identity.len] = entry;
            identity.len += 1;
        }
        identity
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn pid_in(&self, namespace_id: u64) -> Option<ProcessId> {
        self.entries[..self.len]
            .iter()
            .find(|entry| entry.0 == namespace_id)
            .map(|entry| entry.1)
    }
}

/// One admitted deep PID path shared by members across fork, group joins and
/// leader reap. A session and its original group share the same allocation.
#[derive(Debug)]
struct AdmittedExitPidIdentity {
    identity: ExitPidIdentity,
    _charge: HeapCharge,
}

/// Compact non-root PID path for a process group or session. Only one of the
/// inline mapping and deep allocation is needed. Keeping each at 16 bytes
/// bounds the cost of retaining both in every job slot.
#[derive(Debug, Clone, Default)]
pub(crate) struct PgidNsIdentity(PidPathStorage);

#[derive(Debug, Clone, Default)]
#[repr(u32)]
enum PidPathStorage {
    #[default]
    Empty,
    Single {
        pid: u32,
        ns_id: u64,
    },
    Deep(Arc<AdmittedExitPidIdentity>),
}

impl PgidNsIdentity {
    pub const fn empty() -> Self {
        Self(PidPathStorage::Empty)
    }

    pub fn try_from_exit_identity(identity: ExitPidIdentity) -> Result<Self, AllocError> {
        let mut non_root_count = 0usize;
        let mut last_ns_id = 0u64;
        let mut last_pgid = 0u32;
        for &(ns_id, pid) in &identity.entries[..identity.len] {
            if ns_id != 0 {
                non_root_count += 1;
                last_ns_id = ns_id;
                last_pgid = pid as u32;
            }
        }
        if non_root_count == 0 {
            return Ok(Self::empty());
        }
        if non_root_count == 1 {
            return Ok(Self(PidPathStorage::Single {
                pid: last_pgid,
                ns_id: last_ns_id,
            }));
        }
        let arc_bytes = arc_charge_bytes::<AdmittedExitPidIdentity>().map_err(|_| AllocError)?;
        let arc_reservation =
            try_reserve_heap(HeapClass::CoreProcess, arc_bytes).map_err(|_| AllocError)?;
        let charge = arc_reservation.commit().map_err(|_| AllocError)?;
        let extra = Arc::try_new(AdmittedExitPidIdentity {
            identity,
            _charge: charge,
        })?;
        Ok(Self(PidPathStorage::Deep(extra)))
    }

    #[cfg(test)]
    pub fn from_exit_identity(identity: ExitPidIdentity) -> Self {
        Self::try_from_exit_identity(identity).expect("test PgidNsIdentity allocation")
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        matches!(self.0, PidPathStorage::Empty)
    }

    #[inline]
    pub fn pid_in(&self, namespace_id: u64) -> Option<ProcessId> {
        if namespace_id == 0 {
            return None;
        }
        match &self.0 {
            PidPathStorage::Single { ns_id, pid } if *ns_id == namespace_id => {
                Some(*pid as ProcessId)
            }
            PidPathStorage::Deep(full) => full.identity.pid_in(namespace_id),
            _ => None,
        }
    }
}

#[cfg(test)]
mod exit_identity_tests {
    use super::*;

    #[test]
    fn detached_identity_preserves_each_namespace_view() {
        let mut live = [(0, 700), (21, 17), (32, 2)];
        let saved = ExitPidIdentity::capture(live);
        live.fill((0, 0));
        assert_eq!(saved.pid_in(0), Some(700));
        assert_eq!(saved.pid_in(21), Some(17));
        assert_eq!(saved.pid_in(32), Some(2));
        assert_eq!(saved.pid_in(33), None);
    }

    #[test]
    fn maximum_depth_and_unrelated_namespace_are_exact() {
        let saved =
            ExitPidIdentity::capture((0..PID_PATH_SLOTS).map(|level| (level as u64, level + 1)));
        assert_eq!(saved.pid_in(MAX_PID_NS_LEVEL as u64), Some(PID_PATH_SLOTS));
        assert_eq!(saved.pid_in(PID_PATH_SLOTS as u64), None);
        assert_eq!(ExitPidIdentity::empty().pid_in(0), None);
    }

    #[test]
    #[should_panic(expected = "PID namespace chain exceeded its depth bound")]
    fn malformed_overdeep_chain_cannot_be_truncated_into_a_valid_identity() {
        let _ =
            ExitPidIdentity::capture((0..=PID_PATH_SLOTS).map(|level| (level as u64, level + 1)));
    }
}

/// Maximum number of PID namespaces allowed system-wide (including root).
/// Prevents DoS via namespace exhaustion. Value chosen to allow reasonable containerization
/// while preventing memory exhaustion attacks.
pub const MAX_PID_NS_COUNT: u32 = 4096;

/// Current PID namespace count (root starts at 1).
/// Atomic counter to enforce MAX_PID_NS_COUNT limit.
static PID_NS_COUNT: AtomicU32 = AtomicU32::new(1);

/// A child namespace owns exactly one live-count permit (global + per-host-UID
/// quota with `ROOT_NS_RESERVE` protection). Moved into the payload before Arc
/// allocation so every failure path and normal destruction releases both counts.
#[derive(Debug)]
struct PidNamespaceCountPermit(crate::mount_namespace::namespace_accounting::NamespaceCountPermit);

impl PidNamespaceCountPermit {
    fn try_acquire(
        charge_set: crate::mount_namespace::namespace_accounting::NamespaceChargeSet,
    ) -> Result<Self, PidNamespaceError> {
        crate::mount_namespace::namespace_accounting::NamespaceCountPermit::try_acquire_with_quota(
            &PID_NS_COUNT,
            MAX_PID_NS_COUNT,
            crate::mount_namespace::namespace_accounting::NamespaceKind::Pid,
            charge_set,
        )
        .map(Self)
        .map_err(|e| match e {
            crate::mount_namespace::namespace_accounting::NamespaceCreateError::OutOfMemory => {
                PidNamespaceError::OutOfMemory
            }
            _ => PidNamespaceError::MaxNamespaces,
        })
    }
}

// ============================================================================
// Exact-lifetime PID namespace Arc admission
// ============================================================================

const PID_NAMESPACE_ARC_SLOTS: usize = MAX_PID_NS_COUNT as usize;
const _: () = assert!(PID_NAMESPACE_ARC_SLOTS <= u16::MAX as usize + 1);

/// All-zero `.bss` slot for exact-lifetime PID namespace `Arc` charges.
/// `generation == 0` marks an empty slot so `[PidNamespaceArcChargeSlot::empty(); N]`
/// lives in ELF `.bss` (0 bytes on disk) even at `MAX_PID_NS_COUNT = 4096`.
struct PidNamespaceArcChargeSlot {
    generation: u64,
    allocated: bool,
    has_charge: bool,
    charge: core::mem::MaybeUninit<HeapCharge>,
}

// SAFETY: `HeapCharge` is `Send`, and access is synchronized by `PID_NAMESPACE_ARC_CHARGES`.
unsafe impl Send for PidNamespaceArcChargeSlot {}

impl PidNamespaceArcChargeSlot {
    const fn empty() -> Self {
        Self {
            generation: 0,
            allocated: false,
            has_charge: false,
            charge: core::mem::MaybeUninit::zeroed(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.generation == 0
    }

    fn install(&mut self, generation: u64, charge: Option<HeapCharge>) {
        assert!(
            generation != 0,
            "PID namespace Arc generation must be non-zero"
        );
        assert!(self.generation == 0, "PID namespace Arc slot overwrite");
        if let Some(c) = charge {
            self.charge.write(c);
            self.has_charge = true;
        } else {
            self.has_charge = false;
        }
        self.allocated = false;
        self.generation = generation;
    }

    fn take_charge(&mut self) -> Option<HeapCharge> {
        if self.generation == 0 {
            return None;
        }
        let had = self.has_charge;
        self.generation = 0;
        self.allocated = false;
        self.has_charge = false;
        if had {
            // SAFETY: `charge` was initialized iff `has_charge` was true; clearing
            // `generation` and `has_charge` first guarantees at-most-once read.
            Some(unsafe { self.charge.assume_init_read() })
        } else {
            None
        }
    }
}

impl Drop for PidNamespaceArcChargeSlot {
    fn drop(&mut self) {
        let _ = self.take_charge();
    }
}

static PID_NAMESPACE_ARC_CHARGES: Mutex<[PidNamespaceArcChargeSlot; PID_NAMESPACE_ARC_SLOTS]> =
    Mutex::new([const { PidNamespaceArcChargeSlot::empty() }; PID_NAMESPACE_ARC_SLOTS]);
static NEXT_PID_NAMESPACE_ARC_GENERATION: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Default)]
struct PidNamespaceCreateFault {
    fail_arc_allocation: bool,
    fail_child_registry_growth: bool,
    check_child_prepare_unlocked: bool,
}

#[derive(Default)]
struct PidMappingPrepareFault {
    fail_second_map: bool,
    check_prepare_unlocked: bool,
}

struct PidNamespaceArcInstallError {
    charge: Option<HeapCharge>,
}

/// Allocator carried by every PID namespace Arc and Weak handle.
///
/// The static slot owns the optional admission charge. `Arc` invokes
/// `deallocate` only after the final strong and weak handles disappear, and the
/// implementation frees the ArcInner first and releases admission second. The
/// root uses a private uncharged slot but the identical allocator type.
#[derive(Clone, Copy, Debug)]
pub struct PidNamespaceArcAllocator {
    slot: u16,
    generation: u64,
    fail_allocation: bool,
}

impl PidNamespaceArcAllocator {
    fn try_install(
        charge: Option<HeapCharge>,
        fail_allocation: bool,
    ) -> Result<Self, PidNamespaceArcInstallError> {
        let generation = match NEXT_PID_NAMESPACE_ARC_GENERATION.fetch_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |current| current.checked_add(1),
        ) {
            Ok(generation) => generation,
            Err(_) => return Err(PidNamespaceArcInstallError { charge }),
        };

        let mut charge = Some(charge);
        let mut slots = PID_NAMESPACE_ARC_CHARGES.lock();
        for (index, slot) in slots.iter_mut().enumerate() {
            if slot.is_empty() {
                slot.install(
                    generation,
                    charge.take().expect("PID namespace Arc charge moved once"),
                );
                return Ok(Self {
                    slot: index as u16,
                    generation,
                    fail_allocation,
                });
            }
        }
        Err(PidNamespaceArcInstallError {
            charge: charge.expect("PID namespace Arc slot scan retained charge"),
        })
    }

    fn take_slot(self, expected_allocated: bool) -> Option<HeapCharge> {
        let mut slots = PID_NAMESPACE_ARC_CHARGES.lock();
        let slot = slots
            .get_mut(self.slot as usize)
            .expect("RF180-43 PID namespace Arc slot out of range");
        if slot.is_empty() {
            panic!("RF180-43 PID namespace Arc slot released twice");
        }
        if slot.generation != self.generation {
            panic!("RF180-43 stale PID namespace Arc allocator generation");
        }
        if slot.allocated != expected_allocated {
            panic!("RF180-43 PID namespace Arc allocator state mismatch");
        }
        slot.take_charge()
    }

    fn cancel_failed_allocation(self) {
        drop(self.take_slot(false));
    }
}

unsafe impl Allocator for PidNamespaceArcAllocator {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        {
            let mut slots = PID_NAMESPACE_ARC_CHARGES.lock();
            let Some(entry) = slots.get_mut(self.slot as usize) else {
                return Err(AllocError);
            };
            if entry.is_empty() || entry.generation != self.generation || entry.allocated {
                return Err(AllocError);
            }
            entry.allocated = true;
        }

        if self.fail_allocation {
            let mut slots = PID_NAMESPACE_ARC_CHARGES.lock();
            if let Some(entry) = slots.get_mut(self.slot as usize) {
                if !entry.is_empty() && entry.generation == self.generation {
                    entry.allocated = false;
                }
            }
            return Err(AllocError);
        }

        match Global.allocate(layout) {
            Ok(allocation) => Ok(allocation),
            Err(error) => {
                let mut slots = PID_NAMESPACE_ARC_CHARGES.lock();
                if let Some(entry) = slots.get_mut(self.slot as usize) {
                    if !entry.is_empty() && entry.generation == self.generation {
                        entry.allocated = false;
                    }
                }
                Err(error)
            }
        }
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // Physical memory first, whole-heap admission second.
        unsafe { Global.deallocate(ptr, layout) };
        drop(self.take_slot(true));
    }
}

fn active_pid_namespace_arc_slots() -> usize {
    PID_NAMESPACE_ARC_CHARGES
        .lock()
        .iter()
        .filter(|slot| !slot.is_empty())
        .count()
}

pub type PidNamespaceArc = Arc<PidNamespace, PidNamespaceArcAllocator>;
pub type PidNamespaceWeak = Weak<PidNamespace, PidNamespaceArcAllocator>;

// ============================================================================
// Error Types
// ============================================================================

/// Errors that can occur during PID namespace operations
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PidNamespaceError {
    /// PID space exhausted in namespace
    PidExhausted,
    /// Init process already set for namespace
    InitAlreadySet,
    /// Maximum namespace nesting depth exceeded
    MaxDepthExceeded,
    /// Maximum system-wide namespace count exceeded
    MaxNamespaces,
    /// Namespace is shutting down
    NamespaceShuttingDown,
    /// Invalid operation on root namespace
    InvalidOnRoot,
    /// Namespace ID counter overflow (u64 exhausted)
    NamespaceIdOverflow,
    /// Whole-heap admission or fallible allocation failed.
    OutOfMemory,
    /// Existing map state conflicts with the requested global/local identity.
    MappingConflict,
    /// Requested `clone3(set_tid)` PID is already occupied in this namespace.
    PidAlreadyExists,
    /// Requested `clone3(set_tid)` PID is out of valid range (`1..=MAX_NS_PID`).
    InvalidPid,
}

// ============================================================================
// PID Namespace Membership
// ============================================================================

/// Represents a process's membership in a PID namespace.
///
/// Each process has a membership entry for every namespace in its hierarchy,
/// from the root namespace down to its owning namespace.
#[derive(Clone)]
pub struct PidNamespaceMembership {
    /// The namespace this membership is in
    pub ns: PidNamespaceArc,
    /// The PID as seen from this namespace
    pub pid: ProcessId,
}

impl core::fmt::Debug for PidNamespaceMembership {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PidNamespaceMembership")
            .field("ns_id", &self.ns.id().raw())
            .field("pid", &self.pid)
            .finish()
    }
}

/// allocation-free snapshot of every non-root namespace whose
/// lifecycle must remain live until a mapped PID is published in PROCESS_TABLE.
///
/// `assign_pid_chain` necessarily installs namespace PID mappings before the
/// PCB can be inserted.  Without a shared linearization lock, namespace init
/// teardown can enumerate that mapping while `get_process(global_pid)` is still
/// absent, skip the victim, and then let the creator publish after the cascade.
/// This fixed-size snapshot pins the exact namespace identities and acquires
/// their `children` locks root-to-leaf around the final PCB publication.  The
/// same locks serialize `mark_shutting_down` and descendant creation.
pub struct PidPublicationSources {
    namespaces: [Option<PidNamespaceArc>; MAX_PID_NS_LEVEL as usize],
    len: usize,
}

impl PidPublicationSources {
    /// Snapshot a canonical root-to-leaf membership chain without heap growth.
    /// Returns `None` for malformed/over-depth input rather than publishing a
    /// PCB under an incomplete lifecycle guard set.
    pub fn from_chain(chain: &[PidNamespaceMembership]) -> Option<Self> {
        let mut namespaces = core::array::from_fn(|_| None);
        let mut len = 0usize;
        let mut previous_level: Option<u8> = None;

        for (index, membership) in chain.iter().enumerate() {
            let level = membership.ns.level();
            if index == 0 {
                if !membership.ns.is_root() || level != 0 {
                    return None;
                }
                previous_level = Some(0);
                continue;
            }
            let Some(previous) = previous_level else {
                return None;
            };
            if membership.ns.is_root()
                || level != previous.saturating_add(1)
                || len >= namespaces.len()
            {
                return None;
            }
            namespaces[len] = Some(Arc::clone(&membership.ns));
            len += 1;
            previous_level = Some(level);
        }

        if chain.is_empty() {
            return None;
        }
        Some(Self { namespaces, len })
    }

    /// Build the canonical root-to-leaf lifecycle lock set for a namespace
    /// that may not yet appear in the caller's own membership chain (the
    /// `unshare(CLONE_NEWPID)` for-children case).
    pub fn from_leaf(leaf: PidNamespaceArc) -> Option<Self> {
        let mut reverse: [Option<PidNamespaceArc>; MAX_PID_NS_LEVEL as usize] =
            core::array::from_fn(|_| None);
        let mut len = 0usize;
        let mut cursor = Some(leaf);
        while let Some(namespace) = cursor {
            if namespace.is_root() {
                let mut namespaces = core::array::from_fn(|_| None);
                for target in 0..len {
                    namespaces[target] = reverse[len - 1 - target].take();
                }
                return Some(Self { namespaces, len });
            }
            if len == reverse.len() {
                return None;
            }
            cursor = namespace.parent();
            reverse[len] = Some(namespace);
            len += 1;
        }
        None
    }

    /// Run the actual PROCESS_TABLE publication while every source namespace
    /// is live. Locks are nested in canonical root-to-leaf order and no PCB or
    /// PROCESS_TABLE lock is held on entry. Once the closure inserts the PCB,
    /// any later init-death cascade waits, then observes both mapping and PCB;
    /// if shutdown won first, the closure never runs.
    pub fn with_live_publication<R>(
        &self,
        publish: impl FnOnce() -> R,
    ) -> Result<R, PidNamespaceError> {
        fn descend<R, F: FnOnce() -> R>(
            sources: &[Option<PidNamespaceArc>],
            index: usize,
            publish: &mut Option<F>,
        ) -> Result<R, PidNamespaceError> {
            if index == sources.len() {
                return Ok((publish
                    .take()
                    .expect("PID publication callback consumed exactly once"))(
                ));
            }

            let ns = sources[index]
                .as_ref()
                .expect("PID publication source prefix must be dense");
            let _children = ns.children.lock();
            if ns.shutting_down.load(Ordering::Acquire) {
                return Err(PidNamespaceError::NamespaceShuttingDown);
            }
            descend(sources, index + 1, publish)
        }

        let mut publish = Some(publish);
        descend(&self.namespaces[..self.len], 0, &mut publish)
    }
}

/// Append a stable snapshot of every live direct child while holding the
/// parent's lifecycle mutex. Capacity is reserved for the complete pruned Weak
/// set before the first upgrade, so an allocation failure cannot drop a newly
/// upgraded last Arc and re-enter `PidNamespace::drop` on the same mutex.
fn append_live_children_with_reservation<E>(
    parent: &PidNamespace,
    stack: &mut AdmittedVec<PidNamespaceArc>,
    mut reserve: impl FnMut(&mut AdmittedVec<PidNamespaceArc>, usize) -> Result<(), E>,
) -> Result<(), E> {
    loop {
        let upper_bound = parent.children.lock().len();
        reserve(stack, upper_bound)?;

        let children = parent.children.lock();
        let available = stack.capacity().saturating_sub(stack.len());
        if available < children.len() {
            drop(children);
            continue;
        }
        for weak in children.iter() {
            if let Some(child) = weak.upgrade() {
                stack
                    .push_reserved(child)
                    .unwrap_or_else(|_| panic!("reserved PID child snapshot capacity vanished"));
            }
        }
        return Ok(());
    }
}

#[inline]
fn append_live_children(
    parent: &PidNamespace,
    stack: &mut AdmittedVec<PidNamespaceArc>,
) -> Result<(), PidNamespaceError> {
    append_live_children_with_reservation(parent, stack, |stack, additional| {
        stack
            .try_reserve(additional)
            .map_err(|_| PidNamespaceError::OutOfMemory)
    })
}

const PID_NAMESPACE_WEAK_BYTES: usize = core::mem::size_of::<PidNamespaceWeak>();
const PID_NAMESPACE_WEAK_VEC_OVERHEAD: usize =
    2 * core::mem::size_of::<usize>() + core::mem::align_of::<PidNamespaceWeak>() - 1;
const MAX_CHILDREN_BY_CLASS_BYTES: usize = (HeapClass::CoreProcess.limit_bytes()
    - PID_NAMESPACE_WEAK_VEC_OVERHEAD)
    / PID_NAMESPACE_WEAK_BYTES;
const MAX_CHILDREN_ENTRIES: usize = if MAX_CHILDREN_BY_CLASS_BYTES < (MAX_PID_NS_COUNT as usize - 1)
{
    MAX_CHILDREN_BY_CLASS_BYTES
} else {
    MAX_PID_NS_COUNT as usize - 1
};
const _: () = assert!(PID_NAMESPACE_WEAK_BYTES > 0);
const _: () = assert!(MAX_CHILDREN_ENTRIES > 0);

/// Register one child through snapshot/allocate/recheck publication. Detached
/// backing is prepared without the lifecycle mutex, installed allocation-free,
/// and obsolete backing is dropped only after the mutex is released.
fn register_child_namespace(
    parent: &PidNamespace,
    child: &PidNamespaceArc,
    fault: PidNamespaceCreateFault,
) -> Result<(), PidNamespaceError> {
    let mut weak = Some(Arc::downgrade(child));
    let mut prepared: Option<PreparedAdmittedVecCapacity<PidNamespaceWeak>> = None;

    loop {
        let mut retired: Option<RetiredAdmittedVecCapacity<PidNamespaceWeak>> = None;
        let mut required_capacity = None;
        let mut failure = None;

        {
            let mut children = parent.children.lock();
            if parent.is_shutting_down() {
                failure = Some(PidNamespaceError::NamespaceShuttingDown);
            } else if children.len() >= MAX_CHILDREN_ENTRIES {
                failure = Some(PidNamespaceError::MaxNamespaces);
            } else {
                let required = children
                    .len()
                    .checked_add(1)
                    .ok_or(PidNamespaceError::OutOfMemory)?;
                if children.capacity() < required {
                    match prepared.take() {
                        Some(candidate) if candidate.capacity() >= required => {
                            retired = Some(
                                children
                                    .install_prepared_deferred(candidate)
                                    .expect("validated PID child backing rejected"),
                            );
                        }
                        Some(candidate) => {
                            prepared = Some(candidate);
                            let amortized = children
                                .capacity()
                                .max(4)
                                .checked_mul(2)
                                .unwrap_or(MAX_CHILDREN_ENTRIES);
                            required_capacity =
                                Some(required.max(amortized).min(MAX_CHILDREN_ENTRIES));
                        }
                        None => {
                            let amortized = children
                                .capacity()
                                .max(4)
                                .checked_mul(2)
                                .unwrap_or(MAX_CHILDREN_ENTRIES);
                            required_capacity =
                                Some(required.max(amortized).min(MAX_CHILDREN_ENTRIES));
                        }
                    }
                }

                if required_capacity.is_none() {
                    children
                        .push_reserved(weak.take().expect("PID child Weak published exactly once"))
                        .unwrap_or_else(|_| panic!("prepared PID child capacity vanished"));
                }
            }
        }

        // Both owners can invoke allocator deallocation; keep them outside the
        // parent lifecycle mutex on every success and failure path.
        drop(retired);
        if let Some(error) = failure {
            return Err(error);
        }
        if weak.is_none() {
            return Ok(());
        }

        let target = required_capacity.expect("PID child registration needs detached backing");
        drop(prepared.take());
        if fault.check_child_prepare_unlocked {
            assert!(
                parent.children.try_lock().is_some(),
                "RF180-43 child backing preparation ran under lifecycle lock"
            );
        }
        if fault.fail_child_registry_growth {
            return Err(PidNamespaceError::OutOfMemory);
        }
        prepared = Some(
            PreparedAdmittedVecCapacity::try_new(HeapClass::CoreProcess, target)
                .map_err(|_| PidNamespaceError::OutOfMemory)?,
        );
    }
}

// ============================================================================
// PID Namespace
// ============================================================================

/// A PID namespace providing isolated process ID numbering.
///
/// # Hierarchy
///
/// PID namespaces form a tree structure:
/// - Root namespace (level 0) has no parent and uses global PIDs
/// - Child namespaces have their own PID counters starting from 1
/// - Processes are visible to all ancestor namespaces with different PIDs
///
/// # Init Process
///
/// The first process in a namespace becomes its init (PID 1).
/// When init exits, all processes in the namespace are killed.
#[derive(Debug)]
pub struct PidNamespace {
    /// Unique namespace identifier
    id: NamespaceId,

    /// Parent namespace (None for root)
    parent: Option<PidNamespaceArc>,

    /// Owning user namespace (Linux `pid_namespace::user_ns`).
    owner_user_ns: Arc<crate::user_namespace::UserNamespace>,

    /// Nesting level (0 = root)
    level: u8,

    /// Next PID to allocate in this namespace
    next_pid: Mutex<ProcessId>,

    /// Namespace PID -> Global PID mapping
    pid_by_ns: Mutex<AdmittedMap<ProcessId, ProcessId>>,

    /// Global PID -> Namespace PID mapping
    pid_by_global: Mutex<AdmittedMap<ProcessId, ProcessId>>,

    /// Init process global PID (PID 1 in this namespace)
    init_global_pid: Mutex<Option<ProcessId>>,

    /// Whether namespace is shutting down (init died)
    shutting_down: AtomicBool,

    /// Child namespaces for cascade kill traversal
    children: Mutex<AdmittedVec<PidNamespaceWeak>>,

    /// Exactly-once live namespace quota ownership (None only for static root).
    _count_permit: Option<PidNamespaceCountPermit>,
}

// ============================================================================
// Global State
// ============================================================================

lazy_static::lazy_static! {
    /// The root PID namespace (level 0, no parent)
    ///
    /// All processes start in the root namespace unless CLONE_NEWPID is used.
    /// The root namespace uses global PIDs directly (no translation needed).
    pub static ref ROOT_PID_NAMESPACE: PidNamespaceArc = {
        let allocator = PidNamespaceArcAllocator::try_install(None, false)
            .unwrap_or_else(|_| panic!("unable to reserve static PID namespace Arc slot"));
        match Arc::try_new_in(PidNamespace::new_root(), allocator) {
            Ok(root) => root,
            Err(_) => {
                allocator.cancel_failed_allocation();
                panic!("unable to allocate static root PID namespace")
            }
        }
    };

    /// Counter for generating unique namespace IDs
    static ref NEXT_NS_ID: AtomicU64 = AtomicU64::new(1);

    /// Serializes capacity preparation and allocation-free publication across
    /// both PID maps. This is never taken with PROCESS_TABLE or a PCB lock.
    static ref PID_MAPPING_TRANSACTION: Mutex<()> = Mutex::new(());
}

type PreparedPidMap = PreparedAdmittedMapCapacity<ProcessId, ProcessId>;
type RetiredPidMap = RetiredAdmittedMapCapacity<ProcessId, ProcessId>;

struct PreparedPidMappingCapacity {
    by_global: Option<PreparedPidMap>,
    by_ns: Option<PreparedPidMap>,
}

struct RetiredPidMappingCapacity {
    by_global: Option<RetiredPidMap>,
    by_ns: Option<RetiredPidMap>,
}

impl RetiredPidMappingCapacity {
    const fn empty() -> Self {
        Self {
            by_global: None,
            by_ns: None,
        }
    }
}

fn pid_mapping_growth_target(
    map: &AdmittedMap<ProcessId, ProcessId>,
) -> Result<Option<usize>, PidNamespaceError> {
    if map.len() < map.capacity() {
        return Ok(None);
    }
    let required = map
        .len()
        .checked_add(1)
        .ok_or(PidNamespaceError::OutOfMemory)?;
    let amortized = map
        .capacity()
        .max(4)
        .checked_mul(2)
        .ok_or(PidNamespaceError::OutOfMemory)?;
    Ok(Some(required.max(amortized)))
}

// ============================================================================
// PidNamespace Implementation
// ============================================================================

impl PidNamespace {
    /// Create the root PID namespace.
    ///
    /// The root namespace:
    /// - Has level 0
    /// - Has no parent
    /// - Uses global PIDs directly (no translation)
    fn new_root() -> Self {
        PidNamespace {
            id: NamespaceId::new(0),
            parent: None,
            owner_user_ns: Arc::clone(&crate::user_namespace::ROOT_USER_NAMESPACE),
            level: 0,
            next_pid: Mutex::new(1),
            pid_by_ns: Mutex::new(AdmittedMap::new(HeapClass::CoreProcess)),
            pid_by_global: Mutex::new(AdmittedMap::new(HeapClass::CoreProcess)),
            init_global_pid: Mutex::new(None),
            shutting_down: AtomicBool::new(false),
            children: Mutex::new(AdmittedVec::new(HeapClass::CoreProcess)),
            _count_permit: None,
        }
    }

    /// Create a new child namespace.
    ///
    /// The child namespace:
    /// - Has its own PID numbering starting from 1
    /// - Can be nested up to MAX_PID_NS_LEVEL deep
    ///
    /// # Arguments
    ///
    /// * `parent` - The parent namespace
    ///
    /// # Returns
    ///
    /// New namespace or error if max depth exceeded
    pub fn new_child(parent: PidNamespaceArc) -> Result<PidNamespaceArc, PidNamespaceError> {
        let charge_set =
            crate::mount_namespace::namespace_accounting::NamespaceChargeSet::for_current_task();
        let owner_user_ns = Arc::clone(&parent.owner_user_ns);
        Self::new_child_with_fault_and_charge(
            parent,
            owner_user_ns,
            PidNamespaceCreateFault::default(),
            charge_set,
        )
    }

    /// Create a new child PID namespace charged against `owner_user_ns` and its
    /// ancestor user-namespace creators.
    pub fn new_child_in_user_ns(
        parent: PidNamespaceArc,
        owner_user_ns: &Arc<crate::user_namespace::UserNamespace>,
        creator_host_uid: u32,
    ) -> Result<PidNamespaceArc, PidNamespaceError> {
        let charge_set =
            crate::mount_namespace::namespace_accounting::NamespaceChargeSet::from_user_ns(
                owner_user_ns,
                creator_host_uid,
            );
        Self::new_child_with_fault_and_charge(
            parent,
            Arc::clone(owner_user_ns),
            PidNamespaceCreateFault::default(),
            charge_set,
        )
    }

    fn new_child_with_fault(
        parent: PidNamespaceArc,
        fault: PidNamespaceCreateFault,
    ) -> Result<PidNamespaceArc, PidNamespaceError> {
        let owner_user_ns = Arc::clone(&parent.owner_user_ns);
        Self::new_child_with_fault_and_charge(
            parent,
            owner_user_ns,
            fault,
            crate::mount_namespace::namespace_accounting::NamespaceChargeSet::for_current_task(),
        )
    }

    fn new_child_with_fault_and_charge(
        parent: PidNamespaceArc,
        owner_user_ns: Arc<crate::user_namespace::UserNamespace>,
        fault: PidNamespaceCreateFault,
        charge_set: crate::mount_namespace::namespace_accounting::NamespaceChargeSet,
    ) -> Result<PidNamespaceArc, PidNamespaceError> {
        if parent.is_shutting_down() {
            return Err(PidNamespaceError::NamespaceShuttingDown);
        }
        // Check nesting depth
        if parent.level >= MAX_PID_NS_LEVEL {
            return Err(PidNamespaceError::MaxDepthExceeded);
        }

        let count_permit = PidNamespaceCountPermit::try_acquire(charge_set)?;

        // Generate unique namespace ID (R112-2: overflow-safe allocation)
        let id = NEXT_NS_ID
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_add(1))
            .map_err(|_| PidNamespaceError::NamespaceIdOverflow)?;

        // Reserve and fallibly allocate the namespace Arc. Empty
        // PID maps allocate only when assign_pid_chain prepares a publication.
        let arc_bytes =
            arc_charge_bytes::<PidNamespace>().map_err(|_| PidNamespaceError::OutOfMemory)?;
        let arc_reservation = try_reserve_heap(HeapClass::CoreProcess, arc_bytes)
            .map_err(|_| PidNamespaceError::OutOfMemory)?;
        let charge = arc_reservation
            .commit()
            .map_err(|_| PidNamespaceError::OutOfMemory)?;
        let allocator =
            PidNamespaceArcAllocator::try_install(Some(charge), fault.fail_arc_allocation)
                .map_err(|error| {
                    drop(error.charge);
                    PidNamespaceError::OutOfMemory
                })?;
        let child_value = PidNamespace {
            id: NamespaceId::new(id),
            parent: Some(Arc::clone(&parent)),
            owner_user_ns,
            level: parent.level.saturating_add(1),
            next_pid: Mutex::new(1),
            pid_by_ns: Mutex::new(AdmittedMap::new(HeapClass::CoreProcess)),
            pid_by_global: Mutex::new(AdmittedMap::new(HeapClass::CoreProcess)),
            init_global_pid: Mutex::new(None),
            shutting_down: AtomicBool::new(false),
            children: Mutex::new(AdmittedVec::new(HeapClass::CoreProcess)),
            _count_permit: Some(count_permit),
        };
        let child = match Arc::try_new_in(child_value, allocator) {
            Ok(child) => child,
            Err(_) => {
                allocator.cancel_failed_allocation();
                return Err(PidNamespaceError::OutOfMemory);
            }
        };

        register_child_namespace(&parent, &child, fault)?;

        Ok(child)
    }

    /// Get the namespace identifier.
    #[inline]
    pub fn id(&self) -> NamespaceId {
        self.id
    }

    /// Return the owning user namespace for this PID namespace.
    #[inline]
    pub fn owner_user_ns(&self) -> &Arc<crate::user_namespace::UserNamespace> {
        &self.owner_user_ns
    }

    /// Get the parent namespace.
    #[inline]
    pub fn parent(&self) -> Option<PidNamespaceArc> {
        self.parent.as_ref().map(Arc::clone)
    }

    /// Get the nesting level (0 = root).
    #[inline]
    pub fn level(&self) -> u8 {
        self.level
    }

    /// Check if this is the root namespace.
    #[inline]
    pub fn is_root(&self) -> bool {
        self.level == 0
    }

    /// Allocate a namespace-local PID for the given global PID.
    ///
    /// # Arguments
    ///
    /// * `global_pid` - The process's global PID
    ///
    /// # Returns
    ///
    /// The namespace-local PID or error if exhausted
    pub fn alloc_pid(&self, global_pid: ProcessId) -> Result<ProcessId, PidNamespaceError> {
        self.alloc_pid_with_fault(global_pid, PidMappingPrepareFault::default())
    }

    fn alloc_pid_with_fault(
        &self,
        global_pid: ProcessId,
        fault: PidMappingPrepareFault,
    ) -> Result<ProcessId, PidNamespaceError> {
        self.with_prepared_mapping_capacity(fault, || self.alloc_pid_reserved(global_pid))
    }

    /// Attach a global PID to the root namespace.
    ///
    /// In the root namespace, global PID == namespace PID (identity mapping).
    ///
    /// # Arguments
    ///
    /// * `global_pid` - The process's global PID
    pub fn attach_root_pid(&self, global_pid: ProcessId) -> Result<(), PidNamespaceError> {
        debug_assert!(
            self.is_root(),
            "attach_root_pid called on non-root namespace"
        );
        self.with_prepared_mapping_capacity(PidMappingPrepareFault::default(), || {
            self.attach_root_pid_reserved(global_pid)
        })
    }

    /// Snapshot and allocate both possible map-growth legs without any
    /// namespace or mapping-transaction lock held.
    fn prepare_mapping_capacity_detached(
        &self,
        fault: &mut PidMappingPrepareFault,
    ) -> Result<PreparedPidMappingCapacity, PidNamespaceError> {
        let (global_target, ns_target) = {
            let by_global = self.pid_by_global.lock();
            let by_ns = self.pid_by_ns.lock();
            if by_global.len() != by_ns.len() {
                return Err(PidNamespaceError::MappingConflict);
            }
            let global_target = pid_mapping_growth_target(&by_global)?;
            let ns_target = pid_mapping_growth_target(&by_ns)?;
            (global_target, ns_target)
        };

        if fault.check_prepare_unlocked {
            fault.check_prepare_unlocked = false;
            let global = self.pid_by_global.try_lock();
            let ns = self.pid_by_ns.try_lock();
            assert!(
                global.is_some() && ns.is_some(),
                "RF180-43 PID map backing prepared under map lock"
            );
        }

        let by_global = match global_target {
            Some(target) => Some(
                PreparedAdmittedMapCapacity::try_new(HeapClass::CoreProcess, target)
                    .map_err(|_| PidNamespaceError::OutOfMemory)?,
            ),
            None => None,
        };

        if ns_target.is_some() && fault.fail_second_map {
            fault.fail_second_map = false;
            return Err(PidNamespaceError::OutOfMemory);
        }
        let by_ns = match ns_target {
            Some(target) => Some(
                PreparedAdmittedMapCapacity::try_new(HeapClass::CoreProcess, target)
                    .map_err(|_| PidNamespaceError::OutOfMemory)?,
            ),
            None => None,
        };

        Ok(PreparedPidMappingCapacity { by_global, by_ns })
    }

    /// Called with PID_MAPPING_TRANSACTION held. It only reads protected map
    /// metadata and never allocates or releases backing.
    fn prepared_mapping_capacity_is_current(&self, prepared: &PreparedPidMappingCapacity) -> bool {
        let by_global = self.pid_by_global.lock();
        let by_ns = self.pid_by_ns.lock();
        if by_global.len() != by_ns.len() {
            return false;
        }
        let global_ready = by_global.len() < by_global.capacity()
            || prepared.by_global.as_ref().is_some_and(|candidate| {
                candidate.capacity() > by_global.len()
                    && candidate.class() == HeapClass::CoreProcess
            });
        let ns_ready = by_ns.len() < by_ns.capacity()
            || prepared.by_ns.as_ref().is_some_and(|candidate| {
                candidate.capacity() > by_ns.len() && candidate.class() == HeapClass::CoreProcess
            });
        global_ready && ns_ready
    }

    /// Allocation-free install after aggregate validation. Obsolete backing is
    /// returned for commit-time drop or failure-time restoration.
    fn install_prepared_mapping_capacity(
        &self,
        prepared: &mut PreparedPidMappingCapacity,
    ) -> RetiredPidMappingCapacity {
        let mut retired = RetiredPidMappingCapacity::empty();
        let mut by_global = self.pid_by_global.lock();
        let mut by_ns = self.pid_by_ns.lock();
        if by_global.len() == by_global.capacity() {
            retired.by_global = Some(
                by_global
                    .install_prepared_deferred(
                        prepared
                            .by_global
                            .take()
                            .expect("validated global PID map preparation disappeared"),
                    )
                    .expect("validated global PID map backing rejected"),
            );
        }
        if by_ns.len() == by_ns.capacity() {
            retired.by_ns = Some(
                by_ns
                    .install_prepared_deferred(
                        prepared
                            .by_ns
                            .take()
                            .expect("validated namespace PID map preparation disappeared"),
                    )
                    .expect("validated namespace PID map backing rejected"),
            );
        }
        retired
    }

    /// Restore exact pre-transaction backing after semantic publication fails.
    /// The newly installed allocations are returned for out-of-lock drop.
    fn restore_mapping_capacity(
        &self,
        retired: RetiredPidMappingCapacity,
    ) -> RetiredPidMappingCapacity {
        let mut displaced = RetiredPidMappingCapacity::empty();
        let mut by_global = self.pid_by_global.lock();
        let mut by_ns = self.pid_by_ns.lock();
        if let Some(old) = retired.by_global {
            displaced.by_global = Some(
                by_global
                    .restore_retired_deferred(old)
                    .unwrap_or_else(|_| panic!("global PID map rollback backing rejected")),
            );
        }
        if let Some(old) = retired.by_ns {
            displaced.by_ns = Some(
                by_ns
                    .restore_retired_deferred(old)
                    .unwrap_or_else(|_| panic!("namespace PID map rollback backing rejected")),
            );
        }
        displaced
    }

    fn take_empty_mapping_capacity(&self) -> RetiredPidMappingCapacity {
        let mut by_global = self.pid_by_global.lock();
        let mut by_ns = self.pid_by_ns.lock();
        RetiredPidMappingCapacity {
            by_global: by_global.take_empty_capacity(),
            by_ns: by_ns.take_empty_capacity(),
        }
    }

    fn with_prepared_mapping_capacity<R>(
        &self,
        mut fault: PidMappingPrepareFault,
        operation: impl FnOnce() -> Result<R, PidNamespaceError>,
    ) -> Result<R, PidNamespaceError> {
        let mut operation = Some(operation);
        loop {
            let mut prepared = self.prepare_mapping_capacity_detached(&mut fault)?;
            let transaction = PID_MAPPING_TRANSACTION.lock();
            if !self.prepared_mapping_capacity_is_current(&prepared) {
                drop(transaction);
                drop(prepared);
                continue;
            }

            let retired = self.install_prepared_mapping_capacity(&mut prepared);
            let result = operation
                .take()
                .expect("PID mapping operation executed exactly once")();
            let retired = if result.is_err() {
                self.restore_mapping_capacity(retired)
            } else {
                retired
            };
            drop(transaction);
            drop(retired);
            drop(prepared);
            return result;
        }
    }

    /// Return the most recently allocated namespace-local PID (`next_pid - 1`),
    /// delegating the root PID namespace to the global PID allocator cursor
    /// (since root PIDs attach via `attach_root_pid_reserved` without advancing
    /// `ROOT_PID_NAMESPACE.next_pid`), or `0` if no PID has been allocated yet.
    pub fn last_allocated_pid(&self) -> ProcessId {
        if self.is_root() {
            return crate::process::last_allocated_global_pid();
        }
        let next = *self.next_pid.lock();
        if next <= 1 {
            0
        } else {
            next - 1
        }
    }

    fn alloc_pid_reserved(&self, global_pid: ProcessId) -> Result<ProcessId, PidNamespaceError> {
        if self.is_shutting_down() {
            return Err(PidNamespaceError::NamespaceShuttingDown);
        }
        let mut next = self.next_pid.lock();
        let mut by_global = self.pid_by_global.lock();
        let mut by_ns = self.pid_by_ns.lock();
        if by_global.contains_key(&global_pid) {
            return Err(PidNamespaceError::MappingConflict);
        }
        let min_pid = if self.init_global_pid().is_some() {
            2
        } else {
            1
        };
        let start = if *next >= min_pid && *next <= MAX_NS_PID {
            *next
        } else {
            min_pid
        };
        // Skip slots reserved via `clone3(set_tid)` without failing with MappingConflict.
        let ns_pid = (start..=MAX_NS_PID)
            .chain(min_pid..start)
            .find(|cand| !by_ns.contains_key(cand))
            .ok_or(PidNamespaceError::PidExhausted)?;
        let following_pid = if ns_pid >= MAX_NS_PID {
            min_pid
        } else {
            ns_pid + 1
        };
        by_global
            .insert_unique_reserved(global_pid, ns_pid)
            .map_err(|_| PidNamespaceError::OutOfMemory)?;
        if by_ns.insert_unique_reserved(ns_pid, global_pid).is_err() {
            by_global.remove_retaining_capacity(&global_pid);
            return Err(PidNamespaceError::OutOfMemory);
        }
        *next = following_pid;
        Ok(ns_pid)
    }

    fn alloc_specific_pid_reserved(
        &self,
        global_pid: ProcessId,
        requested_ns_pid: ProcessId,
    ) -> Result<ProcessId, PidNamespaceError> {
        if self.is_shutting_down() {
            return Err(PidNamespaceError::NamespaceShuttingDown);
        }
        if requested_ns_pid == 0 || requested_ns_pid > MAX_NS_PID {
            return Err(PidNamespaceError::InvalidPid);
        }
        let mut next = self.next_pid.lock();
        let mut by_global = self.pid_by_global.lock();
        let mut by_ns = self.pid_by_ns.lock();
        if by_global.contains_key(&global_pid) {
            return Err(PidNamespaceError::MappingConflict);
        }
        if by_ns.contains_key(&requested_ns_pid) {
            return Err(PidNamespaceError::PidAlreadyExists);
        }
        if self.init_global_pid().is_none() && requested_ns_pid != 1 {
            return Err(PidNamespaceError::InvalidPid);
        }
        if requested_ns_pid == 1 && self.init_global_pid().is_some() {
            return Err(PidNamespaceError::PidAlreadyExists);
        }
        by_global
            .insert_unique_reserved(global_pid, requested_ns_pid)
            .map_err(|_| PidNamespaceError::OutOfMemory)?;
        if by_ns
            .insert_unique_reserved(requested_ns_pid, global_pid)
            .is_err()
        {
            by_global.remove_retaining_capacity(&global_pid);
            return Err(PidNamespaceError::OutOfMemory);
        }
        if *next == requested_ns_pid {
            *next = if requested_ns_pid >= MAX_NS_PID {
                2
            } else {
                requested_ns_pid + 1
            };
        }
        Ok(requested_ns_pid)
    }

    fn attach_root_pid_reserved(&self, global_pid: ProcessId) -> Result<(), PidNamespaceError> {
        let mut by_global = self.pid_by_global.lock();
        let mut by_ns = self.pid_by_ns.lock();
        if by_global.contains_key(&global_pid) || by_ns.contains_key(&global_pid) {
            return Err(PidNamespaceError::MappingConflict);
        }
        by_global
            .insert_unique_reserved(global_pid, global_pid)
            .map_err(|_| PidNamespaceError::OutOfMemory)?;
        if by_ns
            .insert_unique_reserved(global_pid, global_pid)
            .is_err()
        {
            by_global.remove_retaining_capacity(&global_pid);
            return Err(PidNamespaceError::OutOfMemory);
        }
        Ok(())
    }

    /// Remove a process from this namespace.
    ///
    /// # Arguments
    ///
    /// * `global_pid` - The process's global PID
    pub fn remove_pid(&self, global_pid: ProcessId) {
        let transaction = PID_MAPPING_TRANSACTION.lock();
        self.remove_pid_reserved(global_pid);
        let retired = self.take_empty_mapping_capacity();
        drop(transaction);
        drop(retired);
    }

    fn remove_pid_reserved(&self, global_pid: ProcessId) {
        // Lock in same order as alloc_pid to avoid deadlock
        let mut by_global = self.pid_by_global.lock();
        let mut by_ns = self.pid_by_ns.lock();
        if let Some(ns_pid) = by_global.remove_retaining_capacity(&global_pid) {
            by_ns.remove_retaining_capacity(&ns_pid);
        }
    }

    /// Remove `global_pid` and reclaim now-empty map backing in a single
    /// `pid_by_global -> pid_by_ns` lock acquisition.
    fn remove_pid_and_take_empty_reserved(
        &self,
        global_pid: ProcessId,
    ) -> RetiredPidMappingCapacity {
        let mut by_global = self.pid_by_global.lock();
        let mut by_ns = self.pid_by_ns.lock();
        if let Some(ns_pid) = by_global.remove_retaining_capacity(&global_pid) {
            by_ns.remove_retaining_capacity(&ns_pid);
        }
        RetiredPidMappingCapacity {
            by_global: by_global.take_empty_capacity(),
            by_ns: by_ns.take_empty_capacity(),
        }
    }

    /// Lookup global PID from namespace-local PID.
    ///
    /// # Arguments
    ///
    /// * `ns_pid` - The namespace-local PID
    ///
    /// # Returns
    ///
    /// The global PID if found
    pub fn lookup_global(&self, ns_pid: ProcessId) -> Option<ProcessId> {
        self.pid_by_ns.lock().get(&ns_pid).copied()
    }

    /// Lookup namespace-local PID from global PID.
    ///
    /// # Arguments
    ///
    /// * `global_pid` - The global PID
    ///
    /// # Returns
    ///
    /// The namespace-local PID if the process is visible in this namespace
    pub fn lookup_ns_pid(&self, global_pid: ProcessId) -> Option<ProcessId> {
        self.pid_by_global.lock().get(&global_pid).copied()
    }

    /// Return the next `(ns_pid, global_pid)` entry with `ns_pid >= start_ns_pid`
    /// in ascending namespace-local PID order without allocating.
    ///
    /// Returns `None` for the root PID namespace (which indexes `PROCESS_TABLE`
    /// directly by global PID).
    pub fn next_member_from(&self, start_ns_pid: ProcessId) -> Option<(ProcessId, ProcessId)> {
        if self.is_root() {
            return None;
        }
        self.pid_by_ns
            .lock()
            .range(start_ns_pid..)
            .next()
            .map(|(&ns_pid, &global_pid)| (ns_pid, global_pid))
    }

    /// Set the init process for this namespace.
    ///
    /// The first process (PID 1) in a namespace becomes its init.
    /// This can only be set once.
    ///
    /// # Arguments
    ///
    /// * `global_pid` - The init process's global PID
    pub fn set_init(&self, global_pid: ProcessId) -> Result<(), PidNamespaceError> {
        let mut init = self.init_global_pid.lock();
        if init.is_some() {
            return Err(PidNamespaceError::InitAlreadySet);
        }
        *init = Some(global_pid);
        Ok(())
    }

    /// Get the init process's global PID.
    #[inline]
    pub fn init_global_pid(&self) -> Option<ProcessId> {
        *self.init_global_pid.lock()
    }

    /// Clear this namespace's init mapping iff it
    /// currently names `global_pid` (identity-checked; no-op otherwise).
    ///
    /// Called from `detach_pid_chain` on process teardown — which runs AFTER
    /// `handle_namespace_init_death` in `terminate_process`, so the init-death
    /// cascade's init-filter still observes the dying init before this clears it.
    /// Clearing on detach closes the stale-`init_global_pid` ABA window: once a
    /// (non-root) init detaches, a later recycled PID can never be mis-resolved as
    /// this dead namespace's reaper by `reparent_orphans`.
    pub fn clear_init(&self, global_pid: ProcessId) {
        let mut init = self.init_global_pid.lock();
        if *init == Some(global_pid) {
            *init = None;
        }
    }

    /// Check if the given global PID is the init process of this namespace.
    #[inline]
    pub fn is_init(&self, global_pid: ProcessId) -> bool {
        *self.init_global_pid.lock() == Some(global_pid)
    }

    /// Mark the namespace as shutting down.
    ///
    /// Called when init exits. Returns true if this call triggered the transition.
    pub fn mark_shutting_down(&self) -> bool {
        let _children = self.children.lock();
        // A closing ancestor already owns a complete subtree walk.
        if self.is_shutting_down() {
            return false;
        }
        !self.shutting_down.swap(true, Ordering::SeqCst)
    }

    /// Run a publication step while this namespace is still a valid source
    /// for child creation. The children mutex is the shared linearization lock
    /// with `new_child` and `mark_shutting_down`.
    pub fn with_live_child_source<R>(
        &self,
        publish: impl FnOnce() -> R,
    ) -> Result<R, PidNamespaceError> {
        let _children = self.children.lock();
        if self.is_shutting_down() {
            return Err(PidNamespaceError::NamespaceShuttingDown);
        }
        Ok(publish())
    }

    /// Shutdown is inherited immediately, including by an empty descendant
    /// held via a namespace fd. The parent chain is immutable and bounded by
    /// MAX_PID_NS_LEVEL. No child snapshot or nested lifecycle locks are needed.
    #[inline]
    pub fn is_shutting_down(&self) -> bool {
        let mut current = Some(self);
        while let Some(ns) = current {
            if ns.shutting_down.load(Ordering::Acquire) {
                return true;
            }
            current = ns.parent.as_deref();
        }
        false
    }

    /// Walk an already closed namespace without any heap reservation. Every
    /// published descendant has a mapping here (assign_pid_chain), and
    /// with_live_publication checks the ancestor latch before publication.
    /// Use an exclusive key cursor so reaping cannot shift an unvisited PID
    /// behind us. A victim may be detached or its global PID reused after the
    /// snapshot, so the callback must validate membership under the PCB lock.
    pub(crate) fn for_each_shutdown_victim(
        &self,
        dying_pid: ProcessId,
        mut visit: impl FnMut(ProcessId),
    ) {
        use core::ops::Bound::{Excluded, Unbounded};
        const BATCH: usize = 32;
        debug_assert!(self.is_shutting_down());
        let mut start = Unbounded;
        loop {
            let mut batch = [0; BATCH];
            let mut n = 0;
            {
                let _transaction = PID_MAPPING_TRANSACTION.lock();
                let mappings = self.pid_by_global.lock();
                for (&pid, _) in mappings.range((start, Unbounded)).take(BATCH) {
                    batch[n] = pid;
                    n += 1;
                }
            }
            for &pid in &batch[..n] {
                if pid != dying_pid {
                    visit(pid);
                }
            }
            if n < BATCH {
                return;
            }
            start = Excluded(batch[n - 1]);
        }
    }

    /// Get all global PIDs of processes in this namespace.
    ///
    /// Allocating snapshot for callers outside shutdown.
    pub fn members(&self) -> Result<AdmittedVec<ProcessId>, PidNamespaceError> {
        let mut out = AdmittedVec::new(HeapClass::CoreProcess);
        self.members_into(&mut out)?;
        Ok(out)
    }

    /// Fallible sibling of `members()` — appends
    /// every member's global PID into `out` using `try_reserve`, so an OOM during
    /// the init-death cascade cannot panic the dying task before it reaches
    /// `teardown_done` (the abandonment class this slice eliminates).
    fn members_into(&self, out: &mut AdmittedVec<ProcessId>) -> Result<(), PidNamespaceError> {
        loop {
            let upper_bound = self.pid_by_ns.lock().len();
            out.try_reserve(upper_bound)
                .map_err(|_| PidNamespaceError::OutOfMemory)?;

            let transaction = PID_MAPPING_TRANSACTION.lock();
            let map = self.pid_by_ns.lock();
            if out.capacity().saturating_sub(out.len()) < map.len() {
                drop(map);
                drop(transaction);
                continue;
            }
            for &g in map.values() {
                out.push_reserved(g)
                    .map_err(|_| PidNamespaceError::OutOfMemory)?;
            }
            return Ok(());
        }
    }

    /// Get the number of processes in this namespace.
    pub fn member_count(&self) -> usize {
        self.pid_by_ns.lock().len()
    }
}

// ============================================================================
// Public API Functions
// ============================================================================

/// Assign PID chain for a new process.
///
/// Creates membership entries for every namespace from root to the target,
/// allocating namespace-local PIDs in each.
///
/// # Arguments
///
/// * `leaf` - The owning namespace (deepest in hierarchy)
/// * `global_pid` - The process's global PID
///
/// # Returns
///
/// Vec of memberships from root to leaf, or error if PID allocation fails
///
/// # Linux Semantics
///
/// A process is visible in all ancestor namespaces with different PIDs.
/// Example: Process in level-2 namespace has 3 PIDs (root, level-1, level-2).
pub fn assign_pid_chain(
    leaf: PidNamespaceArc,
    global_pid: ProcessId,
) -> Result<AdmittedVec<PidNamespaceMembership>, PidNamespaceError> {
    assign_pid_chain_with_requested(leaf, global_pid, &[])
}

/// Assign PID chain for a new process, honoring optional per-level `clone3(set_tid)`
/// requested PIDs ordered from innermost (`set_tid_leaf_to_root[0]`) to outermost.
/// Any explicit `0` entry is rejected with `PidNamespaceError::InvalidPid`; omitted
/// trailing levels (`index >= set_tid_leaf_to_root.len()`) use normal automatic allocation.
#[inline(never)]
pub fn assign_pid_chain_with_requested(
    leaf: PidNamespaceArc,
    global_pid: ProcessId,
    set_tid_leaf_to_root: &[ProcessId],
) -> Result<AdmittedVec<PidNamespaceMembership>, PidNamespaceError> {
    // Fast path for the dominant root-namespace case when both PID maps already
    // have spare capacity: collapses 4 double-lock roundtrips and 3 stack
    // arrays into a single `PID_MAPPING_TRANSACTION -> pid_by_global -> pid_by_ns`
    // hold with zero allocation under lock. Falls through to the
    // detached-prepare transaction whenever either map is full.
    if leaf.is_root() && set_tid_leaf_to_root.len() <= 1 {
        if let Some(&req) = set_tid_leaf_to_root.first() {
            if req == 0 {
                return Err(PidNamespaceError::InvalidPid);
            }
            if req != global_pid {
                return Err(PidNamespaceError::MappingConflict);
            }
        }
        let mut chain: AdmittedVec<PidNamespaceMembership> =
            AdmittedVec::new(HeapClass::CoreProcess);
        chain
            .try_reserve_exact(1)
            .map_err(|_| PidNamespaceError::OutOfMemory)?;
        let fast_result = {
            let _transaction = PID_MAPPING_TRANSACTION.lock();
            let inserted = {
                let mut by_global = leaf.pid_by_global.lock();
                let mut by_ns = leaf.pid_by_ns.lock();
                if by_global.len() != by_ns.len() {
                    Some(Err(PidNamespaceError::MappingConflict))
                } else if by_global.len() < by_global.capacity() && by_ns.len() < by_ns.capacity() {
                    if by_global.contains_key(&global_pid) || by_ns.contains_key(&global_pid) {
                        Some(Err(PidNamespaceError::MappingConflict))
                    } else if by_global
                        .insert_unique_reserved(global_pid, global_pid)
                        .is_err()
                    {
                        Some(Err(PidNamespaceError::OutOfMemory))
                    } else if by_ns
                        .insert_unique_reserved(global_pid, global_pid)
                        .is_err()
                    {
                        by_global.remove_retaining_capacity(&global_pid);
                        Some(Err(PidNamespaceError::OutOfMemory))
                    } else {
                        Some(Ok(()))
                    }
                } else {
                    None
                }
            };
            if let Some(Ok(())) = inserted {
                if global_pid == 1 {
                    let _ = leaf.set_init(global_pid);
                }
                Some(Ok(()))
            } else {
                inserted
            }
        };
        if let Some(res) = fast_result {
            res?;
            if chain
                .push_reserved(PidNamespaceMembership {
                    ns: leaf,
                    pid: global_pid,
                })
                .is_err()
            {
                return Err(PidNamespaceError::OutOfMemory);
            }
            return Ok(chain);
        }
        drop(chain);
    }

    assign_pid_chain_slow(leaf, global_pid, set_tid_leaf_to_root)
}

/// Detached-prepare multi-level PID assignment slow path.
///
/// Outlined with `#[inline(never)]` and backed by pre-reserved `AdmittedVec`
/// storage for capacity preparations/retirements so neither the root-namespace
/// fast path nor deep `sys_clone3` stacks reserve ~11 KiB of `[Option<_>; 33]`
/// arrays on the 32 KiB per-task kernel stack.
#[inline(never)]
fn assign_pid_chain_slow(
    leaf: PidNamespaceArc,
    global_pid: ProcessId,
    set_tid_leaf_to_root: &[ProcessId],
) -> Result<AdmittedVec<PidNamespaceMembership>, PidNamespaceError> {
    // Hierarchy discovery is bounded and heap-free. The retained
    // membership chain is admitted before the first PID-map mutation.
    let mut path: [Option<PidNamespaceArc>; PID_PATH_SLOTS] = core::array::from_fn(|_| None);
    let mut path_len = 0usize;
    let mut cursor = Some(leaf);
    while let Some(ns) = cursor {
        if path_len == path.len() {
            return Err(PidNamespaceError::MaxDepthExceeded);
        }
        cursor = ns.parent();
        path[path_len] = Some(ns);
        path_len += 1;
    }
    if path_len == 0
        || !path[path_len - 1]
            .as_ref()
            .is_some_and(|namespace| namespace.is_root())
    {
        return Err(PidNamespaceError::MappingConflict);
    }
    if set_tid_leaf_to_root.len() > path_len {
        return Err(PidNamespaceError::InvalidPid);
    }

    let mut chain: AdmittedVec<PidNamespaceMembership> = AdmittedVec::new(HeapClass::CoreProcess);
    chain
        .try_reserve_exact(path_len)
        .map_err(|_| PidNamespaceError::OutOfMemory)?;

    // Pre-reserve retirement slots strictly outside `PID_MAPPING_TRANSACTION`
    // so no heap allocation occurs while holding the transaction lock.
    let mut retired: AdmittedVec<Option<RetiredPidMappingCapacity>> =
        AdmittedVec::new(HeapClass::CoreProcess);
    retired
        .try_reserve_exact(path_len)
        .map_err(|_| PidNamespaceError::OutOfMemory)?;
    for _ in 0..path_len {
        retired
            .push_reserved(None)
            .map_err(|_| PidNamespaceError::OutOfMemory)?;
    }

    // Prepare every dual-map growth leg outside PID/map locks, then validate
    // the complete root-to-leaf set under one writer transaction. If a writer
    // changed a capacity snapshot, discard detached preparation after unlocking
    // and retry; no partial capacity publication is visible.
    let (mut prepared, transaction) = loop {
        let mut candidates: AdmittedVec<Option<PreparedPidMappingCapacity>> =
            AdmittedVec::new(HeapClass::CoreProcess);
        candidates
            .try_reserve_exact(path_len)
            .map_err(|_| PidNamespaceError::OutOfMemory)?;
        for _ in 0..path_len {
            candidates
                .push_reserved(None)
                .map_err(|_| PidNamespaceError::OutOfMemory)?;
        }
        for index in (0..path_len).rev() {
            let ns = path[index].as_ref().expect("PID path prefix must be dense");
            let mut no_fault = PidMappingPrepareFault::default();
            candidates[index] = Some(ns.prepare_mapping_capacity_detached(&mut no_fault)?);
        }

        let transaction = PID_MAPPING_TRANSACTION.lock();
        let all_current = (0..path_len).all(|index| {
            let ns = path[index].as_ref().expect("PID path prefix must be dense");
            ns.prepared_mapping_capacity_is_current(
                candidates[index]
                    .as_ref()
                    .expect("PID map candidate prefix must be dense"),
            )
        });
        if all_current {
            break (candidates, transaction);
        }
        drop(transaction);
        drop(candidates);
    };

    for index in (0..path_len).rev() {
        let ns = path[index].as_ref().expect("PID path prefix must be dense");
        retired[index] = Some(
            ns.install_prepared_mapping_capacity(
                prepared[index]
                    .as_mut()
                    .expect("PID map candidate prefix must be dense"),
            ),
        );
    }

    let mut mapped = [false; PID_PATH_SLOTS];
    let mut prior_next: [Option<ProcessId>; PID_PATH_SLOTS] = [None; PID_PATH_SLOTS];

    let rollback = |mapped: &[bool; PID_PATH_SLOTS],
                    prior_next: &[Option<ProcessId>; PID_PATH_SLOTS],
                    retired: &mut [Option<RetiredPidMappingCapacity>]| {
        for index in 0..path_len {
            if !mapped[index] {
                continue;
            }
            let ns = path[index].as_ref().expect("PID path prefix must be dense");
            ns.clear_init(global_pid);
            ns.remove_pid_reserved(global_pid);
            if let Some(previous) = prior_next[index] {
                *ns.next_pid.lock() = previous;
            }
        }
        for index in (0..path_len).rev() {
            let ns = path[index].as_ref().expect("PID path prefix must be dense");
            let old = retired[index]
                .take()
                .expect("installed PID map retirement prefix must be dense");
            retired[index] = Some(ns.restore_mapping_capacity(old));
        }
    };

    for index in (0..path_len).rev() {
        let ns = Arc::clone(path[index].as_ref().expect("PID path prefix must be dense"));
        if !ns.is_root() {
            prior_next[index] = Some(*ns.next_pid.lock());
        }
        let explicit_req = set_tid_leaf_to_root.get(index).copied();
        let allocation = if let Some(req_pid) = explicit_req {
            if req_pid == 0 {
                Err(PidNamespaceError::InvalidPid)
            } else if ns.is_root() {
                if req_pid != global_pid {
                    Err(PidNamespaceError::MappingConflict)
                } else {
                    ns.attach_root_pid_reserved(global_pid).map(|()| global_pid)
                }
            } else {
                ns.alloc_specific_pid_reserved(global_pid, req_pid)
            }
        } else if ns.is_root() {
            ns.attach_root_pid_reserved(global_pid).map(|()| global_pid)
        } else {
            ns.alloc_pid_reserved(global_pid)
        };
        let ns_pid = match allocation {
            Ok(pid) => pid,
            Err(error) => {
                rollback(&mapped, &prior_next, &mut retired);
                drop(transaction);
                drop(retired);
                drop(prepared);
                return Err(error);
            }
        };
        mapped[index] = true;
        if let Err(unpublished_membership) =
            chain.push_reserved(PidNamespaceMembership { ns, pid: ns_pid })
        {
            rollback(&mapped, &prior_next, &mut retired);
            drop(transaction);
            drop(retired);
            drop(prepared);
            drop(unpublished_membership);
            return Err(PidNamespaceError::OutOfMemory);
        }
    }

    // Now that the full chain succeeded, set init for any namespace where this is PID 1.
    //
    // This ensures we don't leave init_global_pid set for a namespace whose process
    // failed to allocate PIDs further down the chain.
    for membership in &chain {
        if membership.pid != 1 {
            continue;
        }

        if membership.ns.is_root() {
            // Register the ROOT init too, so `reparent_orphans`' ROOT_INIT_PID
            // fallback resolves to a real live reaper instead of relying on the
            // bare numeric constant (the `debug_assert!(false)` boot-hardening
            // TODO in `reparent_orphans` STEP 3).
            //
            // Best-effort, unlike the non-root arm below: `InitAlreadySet` must
            // NOT fail chain allocation here. `clear_init` runs on detach, so a
            // recycled root pid 1 normally finds the slot empty; if it does not,
            // failing the whole PID allocation would be a strictly worse
            // regression than keeping the existing mapping. Root is also exempt
            // from the init-death cascade (`handle_namespace_init_death` skips
            // `is_root()`), so registering it starts no kill cascade.
            let _ = membership.ns.set_init(global_pid);
            continue;
        }

        {
            // Ignore error if init already set (shouldn't happen for fresh namespace)
            if let Err(error) = membership.ns.set_init(global_pid) {
                rollback(&mapped, &prior_next, &mut retired);
                drop(transaction);
                drop(retired);
                drop(prepared);
                return Err(error);
            }
        }
    }

    drop(transaction);
    drop(retired);
    drop(prepared);
    Ok(chain)
}

/// Remove a process from all namespaces it belongs to.
///
/// # Arguments
///
/// * `chain` - The process's namespace membership chain
/// * `global_pid` - The process's global PID
#[inline(never)]
pub fn detach_pid_chain(chain: &[PidNamespaceMembership], global_pid: ProcessId) {
    if chain.is_empty() {
        return;
    }
    if chain.len() == 1 {
        let mut cascade: Option<PidNamespaceArc> = None;
        let retired = {
            let _transaction = PID_MAPPING_TRANSACTION.lock();
            detach_one_membership(&chain[0], global_pid, &mut |ns| {
                cascade = Some(ns);
            })
        };
        drop(retired);
        if let Some(ns) = cascade {
            crate::process::cascade_namespace_shutdown(global_pid, &ns);
        }
        return;
    }
    detach_pid_chain_multi(chain, global_pid);
}

#[inline]
fn detach_one_membership(
    membership: &PidNamespaceMembership,
    global_pid: ProcessId,
    on_cascade: &mut impl FnMut(PidNamespaceArc),
) -> RetiredPidMappingCapacity {
    let ns = &membership.ns;
    // Real init death latches shutdown in handle_namespace_init_death
    // before detach. A failed first fork skips that step.
    let is_child_init = membership.pid == 1 && !ns.is_root() && ns.is_init(global_pid);
    if is_child_init && !ns.is_shutting_down() {
        if ns.member_count() == 1 {
            // Removing the sole member will leave the namespace empty.
            *ns.next_pid.lock() = 1;
        } else if ns.mark_shutting_down() {
            // Block publication of other mapped children before clearing init,
            // and run the init-death victim cascade once PID_MAPPING_TRANSACTION
            // is released so already-published siblings and descendants cannot
            // survive without a namespace init.
            on_cascade(Arc::clone(ns));
        }
    }
    // Clear before removal so a recycled global PID cannot become a stale reaper.
    ns.clear_init(global_pid);
    ns.remove_pid_and_take_empty_reserved(global_pid)
}

/// Outlined multi-level detach path so the dominant single-namespace exit path
/// does not reserve `[Option<RetiredPidMappingCapacity>; 33]` (~8.5 KiB) on
/// the 32 KiB per-task kernel stack. Kept heap-free so process exit remains
/// infallible under OOM.
#[inline(never)]
fn detach_pid_chain_multi(chain: &[PidNamespaceMembership], global_pid: ProcessId) {
    let mut cascade_namespaces: [Option<PidNamespaceArc>; PID_PATH_SLOTS] =
        core::array::from_fn(|_| None);
    let mut cascade_count = 0usize;
    let transaction = PID_MAPPING_TRANSACTION.lock();
    let mut retired: [Option<RetiredPidMappingCapacity>; PID_PATH_SLOTS] =
        core::array::from_fn(|_| None);
    for (index, membership) in chain.iter().enumerate() {
        let removed_backing = detach_one_membership(membership, global_pid, &mut |ns| {
            if cascade_count < cascade_namespaces.len() {
                cascade_namespaces[cascade_count] = Some(ns);
                cascade_count += 1;
            }
        });
        if index < retired.len() {
            retired[index] = Some(removed_backing);
        }
    }
    drop(transaction);
    drop(retired);
    for ns in cascade_namespaces[..cascade_count].iter().flatten() {
        crate::process::cascade_namespace_shutdown(global_pid, ns);
    }
}

/// Translate a namespace-local PID to global PID.
///
/// # Arguments
///
/// * `ns` - The namespace to resolve in
/// * `ns_pid` - The namespace-local PID
///
/// # Returns
///
/// The global PID if the process is visible in the namespace
pub fn resolve_pid_in_namespace(ns: &PidNamespaceArc, ns_pid: ProcessId) -> Option<ProcessId> {
    ns.lookup_global(ns_pid)
}

/// Translate a global PID to namespace-local PID.
///
/// # Arguments
///
/// * `ns` - The namespace to translate for
/// * `global_pid` - The global PID
///
/// # Returns
///
/// The namespace-local PID if the process is visible
pub fn pid_in_namespace(ns: &PidNamespaceArc, global_pid: ProcessId) -> Option<ProcessId> {
    ns.lookup_ns_pid(global_pid)
}

/// Get the owning namespace for a process (deepest/leaf namespace).
///
/// # Arguments
///
/// * `chain` - The process's namespace membership chain
///
/// # Returns
///
/// The owning namespace (last in chain)
pub fn owning_namespace(chain: &[PidNamespaceMembership]) -> Option<PidNamespaceArc> {
    chain.last().map(|m| m.ns.clone())
}

/// Get the PID as seen from the process's owning namespace.
///
/// # Arguments
///
/// * `chain` - The process's namespace membership chain
///
/// # Returns
///
/// The namespace-local PID in the owning namespace
pub fn pid_in_owning_namespace(chain: &[PidNamespaceMembership]) -> Option<ProcessId> {
    chain.last().map(|m| m.pid)
}

/// Check if a process is visible from a namespace.
///
/// Processes are visible in their owning namespace and all ancestors.
///
/// # Arguments
///
/// * `target_ns` - The namespace to check visibility from
/// * `chain` - The process's namespace membership chain
pub fn is_visible_in_namespace(
    target_ns: &PidNamespaceArc,
    chain: &[PidNamespaceMembership],
) -> bool {
    chain.iter().any(|m| Arc::ptr_eq(&m.ns, target_ns))
}

/// Get all namespaces that need cascade kill when init exits.
///
/// When init of a namespace exits, all processes in that namespace
/// and its descendants must be killed.
///
/// # Arguments
///
/// * `ns` - The namespace whose init is exiting
///
/// # Returns
///
/// Global PIDs of all processes to kill
pub fn get_cascade_kill_pids(ns: &PidNamespaceArc) -> AdmittedVec<ProcessId> {
    // Keep the legacy best-effort API, but route it through the fallible
    // traversal so no allocation or upgraded-Arc drop can occur under a
    // namespace lifecycle lock. Teardown uses for_each_shutdown_victim.
    get_cascade_kill_pids_fallible(ns).unwrap_or_else(|_| AdmittedVec::new(HeapClass::CoreProcess))
}

/// Fallible sibling of `get_cascade_kill_pids`.
///
/// This allocating snapshot may fail and is never used by init teardown.
pub fn get_cascade_kill_pids_fallible(
    ns: &PidNamespaceArc,
) -> Result<AdmittedVec<ProcessId>, PidNamespaceError> {
    let mut pids = AdmittedVec::new(HeapClass::CoreProcess);
    let mut stack = AdmittedVec::new(HeapClass::CoreProcess);
    stack
        .try_reserve(1)
        .map_err(|_| PidNamespaceError::OutOfMemory)?;
    stack
        .push_reserved(Arc::clone(ns))
        .map_err(|_| PidNamespaceError::OutOfMemory)?;

    while let Some(cur) = stack.pop() {
        // Get all members of this namespace (except init itself) — same @595 filter.
        let init_pid = cur.init_global_pid();
        let mut tmp = AdmittedVec::new(HeapClass::CoreProcess);
        cur.members_into(&mut tmp)?;
        for g in tmp {
            if init_pid != Some(g) {
                pids.try_reserve(1)
                    .map_err(|_| PidNamespaceError::OutOfMemory)?;
                pids.push_reserved(g)
                    .map_err(|_| PidNamespaceError::OutOfMemory)?;
            }
        }

        // Traverse child namespaces through the reserve-before-upgrade helper.
        append_live_children(&cur, &mut stack)?;
    }

    Ok(pids)
}

// ============================================================================
// Debug Helpers
// ============================================================================

/// Print namespace hierarchy for debugging.
pub fn print_namespace_info(ns: &PidNamespaceArc) {
    kprintln!(
        "[PID NS] id={}, level={}, members={}, init={:?}, shutting_down={}",
        ns.id().raw(),
        ns.level(),
        ns.member_count(),
        ns.init_global_pid(),
        ns.is_shutting_down()
    );
}

/// Print a process's namespace chain for debugging.
pub fn print_pid_chain(chain: &[PidNamespaceMembership]) {
    print!("[PID chain] ");
    for (i, m) in chain.iter().enumerate() {
        if i > 0 {
            print!(" -> ");
        }
        print!("ns{}:pid{}", m.ns.id().raw(), m.pid);
    }
    kprintln!();
}

/// Tear down private namespaces using the same closed-namespace cursor as
/// init exit. No real PID, root mapping or scheduler entry is created.
pub fn run_teardown_storm_probe(rounds: usize) -> Result<(), &'static str> {
    const INIT: ProcessId = 0x894_0000;
    // Cross a shutdown batch boundary while removing visited members.
    const MEMBERS: usize = 35;
    let root = Arc::clone(&ROOT_PID_NAMESPACE);
    let before = mm::heap_class_snapshot(HeapClass::CoreProcess);
    let count = PID_NS_COUNT.load(Ordering::Acquire);
    let slots = active_pid_namespace_arc_slots();
    for _ in 0..rounds {
        {
            let parent = PidNamespace::new_child(Arc::clone(&root))
                .map_err(|_| "parent allocation failed")?;
            let child = PidNamespace::new_child(Arc::clone(&parent))
                .map_err(|_| "child allocation failed")?;
            for (ns, init) in [(&parent, INIT), (&child, INIT + 1)] {
                if ns.alloc_pid(init) != Ok(1) || ns.set_init(init).is_err() {
                    return Err("namespace init did not get local PID 1");
                }
            }
            for i in 1..=MEMBERS {
                parent
                    .alloc_pid(INIT + i)
                    .map_err(|_| "parent PID mapping failed")?;
                if i > 1 {
                    child
                        .alloc_pid(INIT + i)
                        .map_err(|_| "child PID mapping failed")?;
                }
            }
            if !parent.mark_shutting_down()
                || !child.is_shutting_down()
                || child.mark_shutting_down()
                || child.alloc_pid(INIT + MEMBERS + 1)
                    != Err(PidNamespaceError::NamespaceShuttingDown)
                || !matches!(
                    PidNamespace::new_child(Arc::clone(&child)),
                    Err(PidNamespaceError::NamespaceShuttingDown)
                )
            {
                return Err("namespace shutdown failed to close descendants");
            }
            let mut next = INIT + 1;
            let mut exact = true;
            parent.for_each_shutdown_victim(INIT, |pid| {
                exact &= pid == next && child.lookup_global(pid - INIT) == Some(pid);
                child.remove_pid(pid);
                parent.remove_pid(pid);
                next += 1;
            });
            if !exact
                || next != INIT + MEMBERS + 1
                || child.member_count() != 0
                || parent.member_count() != 1
                || parent.lookup_global(1) != Some(INIT)
            {
                return Err("cascade skipped or repeated a PID, or selected the exiting init");
            }
            child.clear_init(INIT + 1);
            parent.clear_init(INIT);
            parent.remove_pid(INIT);
        }
        if PID_NS_COUNT.load(Ordering::Acquire) != count
            || active_pid_namespace_arc_slots() != slots
            || mm::heap_class_snapshot(HeapClass::CoreProcess) != before
        {
            return Err("namespace teardown leaked mappings, references, or admission");
        }
    }
    Ok(())
}

/// executable probe for the child-creation/shutdown linearization
/// contract. Once shutdown wins, neither construction nor commit publication
/// may treat the namespace as a live source.
pub fn run_shutdown_creation_self_test() {
    // An external Weak must retain exactly the outer Arc charge after
    // payload destruction, and the charge may be released only after the Weak
    // triggers physical ArcInner deallocation.
    let lifetime_parent =
        PidNamespace::new_child(ROOT_PID_NAMESPACE.clone()).expect("RF180-43 lifetime-test parent");
    let lifetime_before = mm::heap_class_snapshot(HeapClass::CoreProcess);
    let count_before = PID_NS_COUNT.load(Ordering::SeqCst);
    let slots_before = active_pid_namespace_arc_slots();
    let outer_bytes = arc_charge_bytes::<PidNamespace>()
        .expect("RF180-43 PID namespace Arc charge must be representable");
    let lifetime_child = PidNamespace::new_child(Arc::clone(&lifetime_parent))
        .expect("RF180-43 lifetime-test child");
    let lifetime_weak: PidNamespaceWeak = Arc::downgrade(&lifetime_child);
    drop(lifetime_child);
    assert!(lifetime_weak.upgrade().is_none());
    assert!(lifetime_parent.children.lock().is_empty());
    assert_eq!(PID_NS_COUNT.load(Ordering::SeqCst), count_before);
    assert_eq!(active_pid_namespace_arc_slots(), slots_before + 1);
    let after_strong = mm::heap_class_snapshot(HeapClass::CoreProcess);
    assert_eq!(after_strong.reserved_bytes, lifetime_before.reserved_bytes);
    assert_eq!(
        after_strong.committed_bytes,
        lifetime_before
            .committed_bytes
            .checked_add(outer_bytes)
            .expect("RF180-43 lifetime snapshot arithmetic"),
        "RF180-43 final Weak must retain exactly the outer Arc charge"
    );
    drop(lifetime_weak);
    assert_eq!(
        mm::heap_class_snapshot(HeapClass::CoreProcess),
        lifetime_before,
        "RF180-43 final Weak must deallocate before releasing admission"
    );
    assert_eq!(active_pid_namespace_arc_slots(), slots_before);

    // A forced outer allocation failure exercises the old double-decrement
    // edge twice. Count, allocator slots, registry, and ledger must remain exact.
    let arc_failure_parent =
        PidNamespace::new_child(ROOT_PID_NAMESPACE.clone()).expect("RF180-43 Arc-failure parent");
    let arc_failure_before = mm::heap_class_snapshot(HeapClass::CoreProcess);
    let arc_failure_count = PID_NS_COUNT.load(Ordering::SeqCst);
    let arc_failure_slots = active_pid_namespace_arc_slots();
    for _ in 0..2 {
        assert!(matches!(
            PidNamespace::new_child_with_fault(
                Arc::clone(&arc_failure_parent),
                PidNamespaceCreateFault {
                    fail_arc_allocation: true,
                    ..PidNamespaceCreateFault::default()
                },
            ),
            Err(PidNamespaceError::OutOfMemory)
        ));
        assert_eq!(PID_NS_COUNT.load(Ordering::SeqCst), arc_failure_count);
        assert_eq!(active_pid_namespace_arc_slots(), arc_failure_slots);
        assert!(arc_failure_parent.children.lock().is_empty());
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::CoreProcess),
            arc_failure_before
        );
    }

    // Registry backing failure occurs with the lifecycle mutex available and
    // rolls the fully constructed child Arc/count/charge back exactly.
    let registry_parent = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone())
        .expect("RF180-43 registry-failure parent");
    let registry_before = mm::heap_class_snapshot(HeapClass::CoreProcess);
    let registry_count = PID_NS_COUNT.load(Ordering::SeqCst);
    let registry_slots = active_pid_namespace_arc_slots();
    assert!(matches!(
        PidNamespace::new_child_with_fault(
            Arc::clone(&registry_parent),
            PidNamespaceCreateFault {
                fail_child_registry_growth: true,
                check_child_prepare_unlocked: true,
                ..PidNamespaceCreateFault::default()
            },
        ),
        Err(PidNamespaceError::OutOfMemory)
    ));
    assert!(registry_parent.children.lock().is_empty());
    assert_eq!(PID_NS_COUNT.load(Ordering::SeqCst), registry_count);
    assert_eq!(active_pid_namespace_arc_slots(), registry_slots);
    assert_eq!(
        mm::heap_class_snapshot(HeapClass::CoreProcess),
        registry_before
    );

    // Fail the second detached PID-map leg. Neither first-leg backing nor map,
    // counter, init, or heap state may change.
    let map_failure_ns = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone())
        .expect("RF180-43 map-failure namespace");
    let map_failure_before = mm::heap_class_snapshot(HeapClass::CoreProcess);
    let next_before = *map_failure_ns.next_pid.lock();
    assert_eq!(
        map_failure_ns.alloc_pid_with_fault(
            0x180_4301,
            PidMappingPrepareFault {
                fail_second_map: true,
                check_prepare_unlocked: true,
            },
        ),
        Err(PidNamespaceError::OutOfMemory)
    );
    assert_eq!(*map_failure_ns.next_pid.lock(), next_before);
    assert_eq!(map_failure_ns.pid_by_global.lock().len(), 0);
    assert_eq!(map_failure_ns.pid_by_global.lock().capacity(), 0);
    assert_eq!(map_failure_ns.pid_by_ns.lock().len(), 0);
    assert_eq!(map_failure_ns.pid_by_ns.lock().capacity(), 0);
    assert_eq!(map_failure_ns.init_global_pid(), None);
    assert_eq!(
        mm::heap_class_snapshot(HeapClass::CoreProcess),
        map_failure_before
    );

    let parent = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone())
        .expect("pid namespace self-test parent");
    let descendant = PidNamespace::new_child(Arc::clone(&parent)).expect("shutdown child");
    assert!(parent.mark_shutting_down());
    assert!(descendant.is_shutting_down());
    assert!(!descendant.mark_shutting_down());
    assert!(matches!(
        descendant.with_live_child_source(|| ()),
        Err(PidNamespaceError::NamespaceShuttingDown)
    ));
    assert!(matches!(
        PidNamespace::new_child(descendant),
        Err(PidNamespaceError::NamespaceShuttingDown)
    ));
    assert!(matches!(
        PidNamespace::new_child(Arc::clone(&parent)),
        Err(PidNamespaceError::NamespaceShuttingDown)
    ));
    assert!(matches!(
        parent.with_live_child_source(|| ()),
        Err(PidNamespaceError::NamespaceShuttingDown)
    ));

    // A mapped PID may be published only while every non-root
    // namespace source lock is held. Prove both deterministic orderings:
    // publication-first owns the same mutex shutdown needs, while
    // shutdown-first prevents the publication callback from running.
    let live = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone())
        .expect("pid namespace publication self-test");
    let global_pid = 0x180_2201;
    let chain =
        assign_pid_chain(Arc::clone(&live), global_pid).expect("pid namespace publication chain");
    let sources =
        PidPublicationSources::from_chain(&chain).expect("canonical publication source snapshot");
    let mut published = false;
    sources
        .with_live_publication(|| {
            assert!(
                live.children.try_lock().is_none(),
                "publication must own the shutdown linearization lock"
            );
            published = true;
        })
        .expect("live namespace must permit publication");
    assert!(published);
    assert!(live.mark_shutting_down());
    let mut escaped = false;
    assert!(matches!(
        sources.with_live_publication(|| escaped = true),
        Err(PidNamespaceError::NamespaceShuttingDown)
    ));
    assert!(!escaped, "shutdown-first creator must not publish a PCB");
    detach_pid_chain(&chain, global_pid);

    // Reserve failure occurs outside the parent lifecycle mutex and
    // before any Weak upgrade. Dropping the last child Arc after that failure
    // must therefore never re-enter a lock held by the snapshot path.
    let drop_parent = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone())
        .expect("pid namespace drop-order parent");
    let drop_child =
        PidNamespace::new_child(Arc::clone(&drop_parent)).expect("pid namespace drop-order child");
    let mut snapshot = AdmittedVec::new(HeapClass::CoreProcess);
    let forced_failure =
        append_live_children_with_reservation(&drop_parent, &mut snapshot, |_stack, additional| {
            assert_eq!(additional, 1);
            assert!(drop_parent.children.try_lock().is_some());
            assert_eq!(Arc::strong_count(&drop_child), 1);
            Err::<(), ()>(())
        });
    assert_eq!(forced_failure, Err(()));
    assert!(snapshot.is_empty());
    assert_eq!(Arc::strong_count(&drop_child), 1);
    assert!(drop_parent.children.try_lock().is_some());
    drop(drop_child);
    assert!(drop_parent.children.lock().is_empty());
}

// ============================================================================
// Namespace Resource Cleanup
// ============================================================================

/// Detach the exact child Weak and any now-empty registry backing
/// while protected, then perform all destructors and allocator work after the
/// parent lifecycle mutex is released. The count permit is a payload field and
/// drops exactly once after this custom destructor returns.
impl Drop for PidNamespace {
    fn drop(&mut self) {
        let self_ptr = self as *const PidNamespace;
        if let Some(parent) = self.parent.as_ref() {
            let (removed, retired) = {
                let mut children = parent.children.lock();
                let removed = children
                    .iter()
                    .position(|weak| weak.as_ptr() == self_ptr)
                    .and_then(|index| children.remove_retaining_capacity(index));
                let retired = children.take_empty_capacity();
                (removed, retired)
            };
            drop(removed);
            drop(retired);
        }
    }
}

// ============================================================================
// PID Namespace File Descriptor (for /proc/[pid]/ns/pid and sys_setns)
// ============================================================================

/// File descriptor wrapper for a PID namespace (used by `sys_setns`).
pub struct PidNamespaceFd {
    ns: PidNamespaceArc,
}

impl PidNamespaceFd {
    /// Create a new PID namespace file descriptor.
    pub fn new(ns: PidNamespaceArc) -> Self {
        Self { ns }
    }

    /// Get the underlying PID namespace.
    pub fn namespace(&self) -> PidNamespaceArc {
        Arc::clone(&self.ns)
    }
}

impl crate::FileOps for PidNamespaceFd {
    fn clone_box(&self) -> Result<crate::FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn try_clone_box(&self) -> Result<crate::FileDescriptor, ()> {
        crate::FileDescriptor::try_new(
            Self {
                ns: Arc::clone(&self.ns),
            },
            HeapClass::CoreProcess,
        )
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn cap_id(&self) -> Option<cap::CapId> {
        None
    }

    fn set_cap_id(&self, _id: cap::CapId) {}

    fn type_name(&self) -> &'static str {
        "pid_namespace_fd"
    }

    fn is_namespace_fd(&self) -> bool {
        true
    }

    fn stat(&self) -> Result<crate::VfsStat, crate::SyscallError> {
        Ok(crate::namespace_fd_stat(
            crate::CLONE_NEWPID,
            self.ns.id().raw(),
        ))
    }
}

#[cfg(all(test, feature = "host_harness"))]
#[path = "regression_tests/pidns_init_rollback.rs"]
mod init_detach_tests;

#[cfg(test)]
mod root_fast_path_tests {
    use super::*;

    #[test]
    fn root_pid_chain_fast_path_assign_and_detach() {
        mm::publish_heap_budgets();
        let root = Arc::clone(&ROOT_PID_NAMESPACE);
        let pid_a = 0x190_1001usize;
        let pid_b = 0x190_1002usize;

        // First insert ensures backing exists; second exercises the spare-capacity
        // single-lock fast path; duplicate must reject with MappingConflict.
        let chain_a = assign_pid_chain(Arc::clone(&root), pid_a).expect("assign pid_a");
        assert_eq!(chain_a.len(), 1);
        assert_eq!(chain_a[0].pid, pid_a);
        assert_eq!(root.lookup_ns_pid(pid_a), Some(pid_a));
        assert_eq!(root.lookup_global(pid_a), Some(pid_a));

        let chain_b = assign_pid_chain(Arc::clone(&root), pid_b).expect("assign pid_b");
        assert_eq!(chain_b.len(), 1);
        assert_eq!(chain_b[0].pid, pid_b);
        assert_eq!(
            assign_pid_chain(Arc::clone(&root), pid_b).err(),
            Some(PidNamespaceError::MappingConflict)
        );

        detach_pid_chain(&chain_b, pid_b);
        assert_eq!(root.lookup_ns_pid(pid_b), None);
        assert_eq!(root.lookup_global(pid_b), None);

        detach_pid_chain(&chain_a, pid_a);
        assert_eq!(root.lookup_ns_pid(pid_a), None);
        assert_eq!(root.lookup_global(pid_a), None);

        #[cfg(feature = "host_harness")]
        shutdown_and_detach_nested_chains_without_heap(&root);
    }

    #[cfg(feature = "host_harness")]
    fn shutdown_and_detach_nested_chains_without_heap(root: &PidNamespaceArc) {
        use crate::process::{
            request_namespace_exit_locked, Process, ProcessNameSnapshot, ProcessState,
        };
        use mm::heap_admission::{self, HeapOwner};
        let ns = PidNamespace::new_child(root.clone()).unwrap();
        let nested = PidNamespace::new_child(ns.clone()).unwrap();
        let base = 0x190_2000;
        let init = assign_pid_chain(ns.clone(), base).unwrap();
        let mut chains: [_; 66] = core::array::from_fn(|i| {
            let leaf = if i % 2 == 0 { &nested } else { &ns };
            assign_pid_chain(leaf.clone(), base + i + 1).unwrap()
        });
        let task = Process::try_new_pcb(
            base + 1,
            1,
            ProcessNameSnapshot::from_parts("pid-shutdown", ""),
            120,
        )
        .unwrap();
        let code = crate::signal::signal_exit_code(crate::signal::Signal::SIGKILL);
        // Exhaust just the thread-local owner, leaving unrelated tests alone.
        // Serialize with hosted CPU-context / owner-exhaustion tests so CPU 0
        // stays in ordinary task context and global filler demand stays bounded.
        let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let owner = HeapOwner::try_new().unwrap();
        heap_admission::set_current_owner(Some(owner));
        let remaining = heap_admission::current_owner_non_exec_remaining().unwrap();
        let held = heap_admission::try_reserve(HeapClass::Pipe, remaining).unwrap();
        assert!(heap_admission::try_reserve(HeapClass::CoreProcess, 1).is_err());
        assert!(ns.mark_shutting_down());
        assert!(nested.is_shutting_down());
        let mut visited = 0;
        ns.for_each_shutdown_victim(base, |pid| {
            assert_eq!(pid, base + visited + 1);
            let chain = &mut chains[visited];
            {
                // Reuse one fixture to exercise each mapped identity and
                // the production membership check without a global table.
                let mut proc = task.lock();
                proc.pid = pid;
                proc.state = ProcessState::Stopped;
                proc.stopped = true;
                proc.pending_kill.store(false, Ordering::Release);
                assert_eq!(
                    request_namespace_exit_locked(&mut proc, &ns, code, 0),
                    crate::process::FatalExitPost::None
                );
                assert!(!proc.pending_kill.load(Ordering::Acquire));
                core::mem::swap(&mut proc.pid_ns_chain, chain);
                assert!(request_namespace_exit_locked(&mut proc, &ns, code, 0).kicks());
                assert!(proc.pending_kill.load(Ordering::Acquire));
                assert_eq!(proc.pending_exit_code.load(Ordering::Acquire), code);
                assert!(!proc.stopped);
                core::mem::swap(&mut proc.pid_ns_chain, chain);
            }
            // Reaping inside the callback verifies both unlocked delivery
            // and the exclusive cursor across multiple shrinking batches.
            detach_pid_chain(chain, pid);
            visited += 1;
        });
        assert_eq!(visited, chains.len());
        assert_eq!(ns.member_count(), 1);
        assert_eq!(nested.member_count(), 0);
        drop(held);
        heap_admission::set_current_owner(None);
        detach_pid_chain(&init, base);
    }
}
