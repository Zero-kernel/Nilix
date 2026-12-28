//! Cgroup v2 Resource Controller
//!
//! This module implements a minimal Cgroup v2 style resource controller for Zero-OS.
//! It provides hierarchical resource governance with three controllers:
//! - **CPU**: Weight-based scheduling and quota limits
//! - **Memory**: Hard and soft memory limits
//! - **PIDs**: Maximum process/thread count per cgroup
//!
//! # Architecture
//!
//! ```text
//! ROOT_CGROUP (id=0, depth=0, all controllers)
//!   ├── system.slice (id=1, depth=1)
//!   │   └── sshd.service (id=2, depth=2)
//!   └── user.slice (id=3, depth=1)
//!       └── user-1000.slice (id=4, depth=2)
//! ```
//!
//! # Security Considerations
//!
//! - **Depth Limit (MAX_CGROUP_DEPTH=8)**: Prevents deeply nested hierarchies that could
//!   cause stack overflow during traversal or excessive lock contention.
//! - **Count Limit (MAX_CGROUPS=4096)**: Prevents DoS via unbounded cgroup creation.
//! - **Controller Inheritance**: Child cgroups can only enable a subset of parent's controllers.
//! - **PID Quota Enforcement**: Tasks are rejected when cgroup's pids_max is reached.
//!
//! # References
//!
//! - Linux cgroup v2 documentation: Documentation/admin-guide/cgroup-v2.rst
//! - Phase F.2 in roadmap-enterprise.md

#![allow(dead_code)]

extern crate alloc;

use alloc::{
    alloc::{AllocError, Allocator, Global},
    sync::{Arc, Weak},
};
use core::{
    alloc::Layout,
    fmt,
    ptr::NonNull,
    sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
};
use spin::{Lazy, Mutex, RwLock};

use bitflags::bitflags;
use mm::{
    arc_charge_bytes, try_reserve_heap, AdmittedMap, AdmittedSet, AdmittedVec, HeapCharge,
    HeapClass, PreparedAdmittedMapCapacity, PreparedAdmittedSetCapacity,
    PreparedAdmittedVecCapacity, RetiredAdmittedMapCapacity, RetiredAdmittedSetCapacity,
};

// ============================================================================
// Type Definitions
// ============================================================================

/// Unique identifier for a cgroup node.
///
/// The root cgroup always has ID 0. Child cgroups are assigned
/// monotonically increasing IDs starting from 1.
pub type CgroupId = u64;

/// Identifier for a task/process attached to a cgroup.
///
/// This maps to ProcessId from the process module.
pub type TaskId = u64;

/// Maximum allowed depth for the cgroup hierarchy.
///
/// Root is depth 0, so max depth 8 allows 9 levels total.
/// This prevents stack overflow during recursive operations
/// and limits lock contention in deep hierarchies.
pub const MAX_CGROUP_DEPTH: u32 = 32;

/// Maximum number of cgroups that can exist simultaneously.
///
/// This prevents DoS attacks where an adversary creates
/// unlimited cgroups to exhaust kernel memory.
pub const MAX_CGROUPS: usize = 4096;

// ============================================================================
// Exact-lifetime cgroup Arc admission
// ============================================================================

/// The slot table is the physical cgroup-Arc bound, not merely the registry
/// bound. Deleted payloads whose Arc control blocks remain pinned by stale Weak
/// handles therefore continue consuming one slot and one admitted charge.
const CGROUP_ARC_SLOTS: usize = MAX_CGROUPS;
const _: () = assert!(CGROUP_ARC_SLOTS <= u16::MAX as usize + 1);

static CGROUP_ARC_CHARGES: Mutex<[mm::BssChargeSlot; CGROUP_ARC_SLOTS]> =
    Mutex::new([const { mm::BssChargeSlot::empty() }; CGROUP_ARC_SLOTS]);
static NEXT_CGROUP_ARC_GENERATION: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Default)]
struct CgroupCreateFault {
    fail_arc_allocation: bool,
    fail_registry_prepare: bool,
    fail_children_prepare: bool,
    fail_after_children_insert: bool,
    fail_parent_leaf_full: bool,
    interleave_sibling_once: bool,
    check_prepare_unlocked: bool,
    check_deallocate_unlocked: bool,
}

struct CgroupArcInstallError {
    _charge: HeapCharge,
}

/// Allocator carried by every cgroup strong and weak handle.
///
/// The generation-tagged static slot owns the whole-heap charge until `Arc`
/// invokes `deallocate` after the final strong and weak handles disappear.
/// Deallocation releases physical memory first and admission second.
#[derive(Clone, Copy, Debug)]
pub struct CgroupArcAllocator {
    slot: u16,
    generation: u64,
    fail_allocation: bool,
    check_deallocate_unlocked: bool,
}

impl CgroupArcAllocator {
    fn try_install(
        charge: HeapCharge,
        fail_allocation: bool,
        check_deallocate_unlocked: bool,
    ) -> Result<Self, CgroupArcInstallError> {
        let generation = match NEXT_CGROUP_ARC_GENERATION.fetch_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |current| current.checked_add(1),
        ) {
            Ok(generation) => generation,
            Err(_) => return Err(CgroupArcInstallError { _charge: charge }),
        };

        let mut charge = Some(charge);
        let mut slots = CGROUP_ARC_CHARGES.lock();
        for (index, slot) in slots.iter_mut().enumerate() {
            if slot.is_empty() {
                slot.install(
                    generation,
                    charge.take().expect("cgroup Arc charge moved once"),
                );
                return Ok(Self {
                    slot: index as u16,
                    generation,
                    fail_allocation,
                    check_deallocate_unlocked,
                });
            }
        }
        Err(CgroupArcInstallError {
            _charge: charge.expect("cgroup Arc slot scan retained charge"),
        })
    }

    fn take_slot(self, expected_allocated: bool) -> HeapCharge {
        let mut slots = CGROUP_ARC_CHARGES.lock();
        let slot = slots
            .get_mut(self.slot as usize)
            .expect("RF180-45 cgroup Arc slot out of range");
        match slot.generation() {
            Some(gen) if gen == self.generation && slot.is_allocated() == expected_allocated => {}
            Some(gen) if gen == self.generation => {
                panic!("RF180-45 cgroup Arc allocator state mismatch")
            }
            Some(_) => panic!("RF180-45 stale cgroup Arc allocator generation"),
            None => panic!("RF180-45 cgroup Arc slot released twice"),
        }
        slot.take()
            .expect("validated cgroup Arc charge disappeared")
    }

    fn cancel_failed_allocation(self) {
        drop(self.take_slot(false));
    }
}

unsafe impl Allocator for CgroupArcAllocator {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        {
            let mut slots = CGROUP_ARC_CHARGES.lock();
            let Some(entry) = slots.get_mut(self.slot as usize) else {
                return Err(AllocError);
            };
            if entry.generation() != Some(self.generation) || entry.is_allocated() {
                return Err(AllocError);
            }
            entry.set_allocated(true);
        }

        if self.fail_allocation {
            let mut slots = CGROUP_ARC_CHARGES.lock();
            if let Some(entry) = slots.get_mut(self.slot as usize) {
                if entry.generation() == Some(self.generation) {
                    entry.set_allocated(false);
                }
            }
            return Err(AllocError);
        }

        match Global.allocate(layout) {
            Ok(allocation) => Ok(allocation),
            Err(error) => {
                let mut slots = CGROUP_ARC_CHARGES.lock();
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
        if self.check_deallocate_unlocked {
            assert!(
                CGROUP_REGISTRY.try_write().is_some(),
                "RF180-45 cgroup Arc deallocated under registry lock"
            );
        }
        unsafe { Global.deallocate(ptr, layout) };
        drop(self.take_slot(true));
    }
}

fn active_cgroup_arc_slots() -> usize {
    CGROUP_ARC_CHARGES
        .lock()
        .iter()
        .filter(|slot| !slot.is_empty())
        .count()
}

pub type CgroupArc = Arc<CgroupNode, CgroupArcAllocator>;
pub type CgroupWeak = Weak<CgroupNode, CgroupArcAllocator>;

const CGROUP_CHAIN_CAPACITY: usize = MAX_CGROUP_DEPTH as usize + 1;
const CGROUP_TASK_CAPACITY: usize = crate::process::PID_MAX as usize;

fn bounded_growth_target(
    current_capacity: usize,
    required: usize,
    domain_capacity: usize,
) -> Option<usize> {
    if required > domain_capacity {
        return None;
    }
    let amortized = current_capacity
        .max(4)
        .checked_mul(2)
        .unwrap_or(domain_capacity)
        .min(domain_capacity);
    Some(required.max(amortized))
}

fn cgroup_metadata_growth_target(
    current_capacity: usize,
    required: usize,
) -> Result<usize, CgroupError> {
    bounded_growth_target(current_capacity, required, MAX_CGROUPS).ok_or(CgroupError::CgroupLimit)
}

fn cgroup_task_growth_target(
    current_capacity: usize,
    required: usize,
) -> Result<usize, CgroupError> {
    bounded_growth_target(current_capacity, required, CGROUP_TASK_CAPACITY)
        .ok_or(CgroupError::PidsLimitExceeded)
}

fn prepare_set_capacity_with_fallback<K: Ord>(
    preferred: usize,
    required: usize,
) -> Result<PreparedAdmittedSetCapacity<K>, CgroupError> {
    match PreparedAdmittedSetCapacity::try_new(HeapClass::Cgroup, preferred) {
        Ok(prepared) => Ok(prepared),
        Err(_) if preferred != required => {
            PreparedAdmittedSetCapacity::try_new(HeapClass::Cgroup, required)
                .map_err(|_| CgroupError::OutOfMemory)
        }
        Err(_) => Err(CgroupError::OutOfMemory),
    }
}

fn prepare_map_capacity_with_fallback<K: Ord, V>(
    preferred: usize,
    required: usize,
) -> Result<PreparedAdmittedMapCapacity<K, V>, CgroupError> {
    match PreparedAdmittedMapCapacity::try_new(HeapClass::Cgroup, preferred) {
        Ok(prepared) => Ok(prepared),
        Err(_) if preferred != required => {
            PreparedAdmittedMapCapacity::try_new(HeapClass::Cgroup, required)
                .map_err(|_| CgroupError::OutOfMemory)
        }
        Err(_) => Err(CgroupError::OutOfMemory),
    }
}

struct CgroupArcChain {
    nodes: [Option<CgroupArc>; CGROUP_CHAIN_CAPACITY],
    len: usize,
}

impl CgroupArcChain {
    fn empty() -> Self {
        Self {
            nodes: core::array::from_fn(|_| None),
            len: 0,
        }
    }

    fn push(&mut self, node: CgroupArc) -> Result<(), CgroupError> {
        if self.len == self.nodes.len() {
            return Err(CgroupError::DepthLimit);
        }
        self.nodes[self.len] = Some(node);
        self.len += 1;
        Ok(())
    }

    fn get(&self, index: usize) -> Option<&CgroupArc> {
        self.nodes.get(index).and_then(Option::as_ref)
    }

    fn iter(&self) -> impl Iterator<Item = &CgroupArc> {
        self.nodes[..self.len].iter().filter_map(Option::as_ref)
    }

    fn index_of(&self, candidate: &CgroupArc) -> Option<usize> {
        self.iter().position(|node| Arc::ptr_eq(node, candidate))
    }
}

fn collect_cgroup_ancestry(origin: &CgroupArc) -> Result<CgroupArcChain, CgroupError> {
    let mut chain = CgroupArcChain::empty();
    let mut cursor = Some(origin.clone());
    for _ in 0..CGROUP_CHAIN_CAPACITY {
        let Some(node) = cursor else {
            return Ok(chain);
        };
        cursor = node.parent();
        chain.push(node)?;
    }
    if cursor.is_some() {
        Err(CgroupError::DepthLimit)
    } else {
        Ok(chain)
    }
}

fn collect_controller_chain(
    origin: &CgroupArc,
    controller: CgroupControllers,
) -> Result<CgroupArcChain, CgroupError> {
    let ancestry = collect_cgroup_ancestry(origin)?;
    let mut selected = CgroupArcChain::empty();
    for node in ancestry.iter() {
        if node.controllers.contains(controller) {
            selected.push(node.clone())?;
        }
    }
    Ok(selected)
}

/// process-wide MEMORY over-uncharge tripwire (in bytes).
///
/// Incremented (by the clamped surplus) whenever an origin MEMORY unpin
/// (`CgroupStats::unpin_origin_mem`) finds its pre-value `< n` and the saturating
/// floor therefore silently absorbs `n - pre` bytes — i.e. an over-uncharge
/// (Σunpin > Σpin). It exists because the SLICE-3 delete-gate witness
/// (`mem_pinned == 0`) is, under saturating unpin, satisfiable by BOTH a true
/// telescope AND an over-uncharge bug; this counter distinguishes the two. It
/// MUST read 0 across every MATCHED charge/uncharge sequence. Production behavior
/// is unchanged — the unpin still saturates; this is a pure observability /
/// proof-artifact aid (asserted by `run_cgroup_pt_kmem_self_test`). It is NEVER
/// sampled by the delete-gate and is reset by the self-test via
/// `mem_unpin_underflow_take`.
static MEM_UNPIN_UNDERFLOW: AtomicU64 = AtomicU64::new(0);

/// read-and-clear the MEMORY over-uncharge tripwire. Used by the
/// self-test to assert a matched sequence left it 0 (true telescope) before the
/// deliberate saturation demonstration. Returns the absorbed-surplus byte total
/// accumulated since the last take.
pub fn mem_unpin_underflow_take() -> u64 {
    MEM_UNPIN_UNDERFLOW.swap(0, Ordering::SeqCst)
}

/// read the MEMORY over-uncharge tripwire WITHOUT clearing it.
pub fn mem_unpin_underflow_peek() -> u64 {
    MEM_UNPIN_UNDERFLOW.load(Ordering::SeqCst)
}

// ============================================================================
// Synchronous, allocation-free #PF memory charging
// ============================================================================

const FAULT_CHARGE_CHAIN_CAPACITY: usize = MAX_CGROUP_DEPTH as usize + 1;

/// Failure modes for the try-only stack-fault charge transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultChargeError {
    Contended,
    NotFound,
    Invalid,
    LimitExceeded,
    Overflow,
    Invariant,
}

/// A hard cgroup charge owned by one synchronous user-stack fault.
///
/// Construction snapshots a fixed ancestry and its memory limits under try-only
/// guards, then charges the complete DATA batch before any PTE can be published.
/// Later PT-frame additions use only the captured Arcs, snapshots, and atomics,
/// so the page-table critical section never reaches a Level-5 lock. Dropping an
/// armed receipt rolls back every unpublished byte without allocating.
pub struct FaultMemoryCharge {
    /// `None` means the static `&*ROOT_CGROUP` singleton (zero Arc clone/drop).
    origin: Option<CgroupArc>,
    chain: [Option<CgroupArc>; FAULT_CHARGE_CHAIN_CAPACITY],
    limits: [(Option<u64>, Option<u64>); FAULT_CHARGE_CHAIN_CAPACITY],
    chain_len: usize,
    /// True when `origin` is `ROOT_CGROUP` and `chain_len == 1` refers directly
    /// to `&*ROOT_CGROUP` without storing an `Arc` clone in `chain[0]`.
    root_only_chain: bool,
    charged_bytes: u64,
    armed: bool,
}

impl FaultMemoryCharge {
    #[inline]
    fn origin_node(&self) -> &CgroupNode {
        match self.origin.as_ref() {
            Some(arc) => arc,
            None => &*ROOT_CGROUP,
        }
    }

    #[inline]
    fn chain_node(&self, index: usize) -> Option<&CgroupNode> {
        if self.root_only_chain {
            (index == 0).then_some(&*ROOT_CGROUP)
        } else {
            self.chain[index].as_deref()
        }
    }

    pub fn try_new(cgroup_id: CgroupId, initial_bytes: u64) -> Result<Self, FaultChargeError> {
        if initial_bytes == 0 || initial_bytes & 0xfff != 0 {
            return Err(FaultChargeError::Invalid);
        }

        // The registry guard pins deletion safety until the origin pin and the
        // initial display charges are visible. No blocking acquire is permitted
        // from #PF, including for the root cgroup.
        let registry = CGROUP_REGISTRY
            .try_read()
            .ok_or(FaultChargeError::Contended)?;
        let origin = registry
            .get(&cgroup_id)
            .cloned()
            .ok_or(FaultChargeError::NotFound)?;
        if origin.deleted.load(Ordering::Acquire) {
            return Err(FaultChargeError::NotFound);
        }

        let mut chain: [Option<CgroupArc>; FAULT_CHARGE_CHAIN_CAPACITY] =
            core::array::from_fn(|_| None);
        let mut limits = [(None, None); FAULT_CHARGE_CHAIN_CAPACITY];
        let mut chain_len = 0usize;
        let mut depth = 0u32;
        let mut cursor = Some(origin.clone());
        while let Some(node) = cursor {
            if node.controllers.contains(CgroupControllers::MEMORY) {
                if chain_len == FAULT_CHARGE_CHAIN_CAPACITY {
                    return Err(FaultChargeError::Invalid);
                }
                let snapshot = node.limits.try_lock().ok_or(FaultChargeError::Contended)?;
                limits[chain_len] = (snapshot.memory_max, snapshot.memory_high);
                drop(snapshot);
                chain[chain_len] = Some(node.clone());
                chain_len += 1;
            }
            if depth >= MAX_CGROUP_DEPTH {
                break;
            }
            depth = depth.saturating_add(1);
            cursor = node.parent();
        }

        let mut receipt = Self {
            origin: Some(origin),
            chain,
            limits,
            chain_len,
            root_only_chain: false,
            charged_bytes: 0,
            armed: true,
        };
        receipt.try_add(initial_bytes)?;
        drop(registry);
        Ok(receipt)
    }

    /// Capture the cgroup memory-controller chain without blocking or charging
    /// any bytes up front. Intended for private anonymous demand faults whose
    /// DATA bytes were already hard-charged at `sys_mmap` time: if `map_page`
    /// allocates 1..=3 intermediate page-table frames, the caller soft-charges
    /// only the actual PT delta via [`Self::try_add_soft`], matching `sys_mmap`
    /// Phase-3's J2-9 forced PT-charge contract without spurious `memory.max`
    /// OOMs on already-admitted mappings.
    pub fn try_new_soft_deferred(cgroup_id: CgroupId) -> Result<Self, FaultChargeError> {
        // Root cgroup fast path: depth == 0, has no parent, and lives in
        // `ROOT_CGROUP` directly — skip `CGROUP_REGISTRY.try_read()`,
        // `limits.try_lock()`, and all `Arc` clones/drops while preserving
        // exact memory.high and deleted checks.
        if cgroup_id == 0 {
            let root = &*ROOT_CGROUP;
            if root.deleted.load(Ordering::Acquire) {
                return Err(FaultChargeError::NotFound);
            }
            let chain: [Option<CgroupArc>; FAULT_CHARGE_CHAIN_CAPACITY] =
                [const { None }; FAULT_CHARGE_CHAIN_CAPACITY];
            let mut limits = [(None, None); FAULT_CHARGE_CHAIN_CAPACITY];
            let (chain_len, root_only_chain) =
                if root.controllers.contains(CgroupControllers::MEMORY) {
                    let (_, high) = root.memory_limits_atomic();
                    limits[0] = (None, high);
                    (1, true)
                } else {
                    (0, false)
                };
            return Ok(Self {
                origin: None,
                chain,
                limits,
                chain_len,
                root_only_chain,
                charged_bytes: 0,
                armed: true,
            });
        }

        let registry = CGROUP_REGISTRY
            .try_read()
            .ok_or(FaultChargeError::Contended)?;
        let origin = registry
            .get(&cgroup_id)
            .cloned()
            .ok_or(FaultChargeError::NotFound)?;
        if origin.deleted.load(Ordering::Acquire) {
            return Err(FaultChargeError::NotFound);
        }

        let mut chain: [Option<CgroupArc>; FAULT_CHARGE_CHAIN_CAPACITY] =
            core::array::from_fn(|_| None);
        let mut limits = [(None, None); FAULT_CHARGE_CHAIN_CAPACITY];
        let mut chain_len = 0usize;
        let mut depth = 0u32;
        let mut cursor = Some(origin.clone());
        while let Some(node) = cursor {
            if node.controllers.contains(CgroupControllers::MEMORY) {
                if chain_len == FAULT_CHARGE_CHAIN_CAPACITY {
                    return Err(FaultChargeError::Invalid);
                }
                let (_, high) = node.memory_limits_atomic();
                limits[chain_len] = (None, high);
                chain[chain_len] = Some(node.clone());
                chain_len += 1;
            }
            if depth >= MAX_CGROUP_DEPTH {
                break;
            }
            depth = depth.saturating_add(1);
            cursor = node.parent();
        }

        drop(registry);
        Ok(Self {
            origin: Some(origin),
            chain,
            limits,
            chain_len,
            root_only_chain: false,
            charged_bytes: 0,
            armed: true,
        })
    }

    /// Soft/forced PT-frame charge using the captured hierarchy snapshot.
    /// Does not reject on `memory.max` (mirrors `charge_memory_forced`),
    /// while still enforcing checked overflow and updating `mem_pinned`,
    /// `memory_current`, and `memory.high` events atomically.
    pub fn try_add_soft(&mut self, bytes: u64) -> Result<(), FaultChargeError> {
        if bytes == 0 {
            return Ok(());
        }
        if bytes & 0xfff != 0 {
            return Err(FaultChargeError::Invalid);
        }
        let new_total = self
            .charged_bytes
            .checked_add(bytes)
            .ok_or(FaultChargeError::Overflow)?;

        self.origin_node()
            .stats
            .mem_pinned
            .fetch_update(Ordering::SeqCst, Ordering::Relaxed, |current| {
                current.checked_add(bytes)
            })
            .map_err(|_| FaultChargeError::Overflow)?;

        let mut charged_len = 0usize;
        let mut charged_len = 0usize;
        let mut high_breached = false;
        for index in 0..self.chain_len {
            let Some(node) = self.chain_node(index) else {
                self.rollback_delta(bytes, charged_len);
                return Err(FaultChargeError::Invariant);
            };
            let (_max, high) = self.limits[index];
            match node.stats.memory_current.fetch_update(
                Ordering::SeqCst,
                Ordering::Relaxed,
                |current| current.checked_add(bytes),
            ) {
                Ok(old) => {
                    charged_len += 1;
                    let new = old.saturating_add(bytes);
                    node.stats.update_memory_peak(new);
                    if high.is_some_and(|limit| new > limit) {
                        node.stats.record_memory_high();
                        note_memory_high_breach(node.id);
                        high_breached = true;
                    }
                }
                Err(_) => {
                    self.rollback_delta(bytes, charged_len);
                    return Err(FaultChargeError::Overflow);
                }
            }
        }
        if high_breached {
            record_psi_stall_hierarchical(self.origin_node(), PsiResource::Memory, 1_000_000, 0);
        }

        self.charged_bytes = new_total;
        Ok(())
    }

    /// Hard-charge an additional PT-frame delta using the transaction snapshot.
    pub fn try_add(&mut self, bytes: u64) -> Result<(), FaultChargeError> {
        if bytes == 0 {
            return Ok(());
        }
        if bytes & 0xfff != 0 {
            return Err(FaultChargeError::Invalid);
        }
        let new_total = self
            .charged_bytes
            .checked_add(bytes)
            .ok_or(FaultChargeError::Overflow)?;

        self.origin_node()
            .stats
            .mem_pinned
            .fetch_update(Ordering::SeqCst, Ordering::Relaxed, |current| {
                current.checked_add(bytes)
            })
            .map_err(|_| FaultChargeError::Overflow)?;

        let mut charged_len = 0usize;
        let mut charged_new_vals = [0u64; CGROUP_CHAIN_CAPACITY];
        let mut high_breached = false;
        for index in 0..self.chain_len {
            let Some(node) = self.chain_node(index) else {
                self.rollback_delta(bytes, charged_len);
                return Err(FaultChargeError::Invariant);
            };
            let (max, high) = self.limits[index];
            match node.stats.memory_current.fetch_update(
                Ordering::SeqCst,
                Ordering::Relaxed,
                |current| {
                    let next = current.checked_add(bytes)?;
                    if max.is_some_and(|limit| next > limit) {
                        return None;
                    }
                    Some(next)
                },
            ) {
                Ok(old) => {
                    let new = old.saturating_add(bytes);
                    charged_new_vals[charged_len] = new;
                    charged_len += 1;
                    if high.is_some_and(|limit| new > limit) {
                        node.stats.record_memory_high();
                        note_memory_high_breach(node.id);
                        high_breached = true;
                    }
                }
                Err(_) => {
                    node.stats.record_memory_max();
                    record_psi_stall_hierarchical(
                        self.origin_node(),
                        PsiResource::Memory,
                        2_000_000,
                        2_000_000,
                    );
                    self.rollback_delta(bytes, charged_len);
                    return Err(FaultChargeError::LimitExceeded);
                }
            }
        }
        if high_breached {
            record_psi_stall_hierarchical(self.origin_node(), PsiResource::Memory, 1_000_000, 0);
        }
        for index in 0..charged_len {
            if let Some(node) = self.chain_node(index) {
                node.stats.update_memory_peak(charged_new_vals[index]);
            }
        }

        self.charged_bytes = new_total;
        Ok(())
    }

    /// Return a known-unpublished suffix of the DATA reservation.
    pub fn refund(&mut self, bytes: u64) -> Result<(), FaultChargeError> {
        if bytes == 0 {
            return Ok(());
        }
        if bytes & 0xfff != 0 || bytes > self.charged_bytes {
            return Err(FaultChargeError::Invalid);
        }
        self.release_bytes(bytes)
    }

    #[inline]
    pub fn charged_bytes(&self) -> u64 {
        self.charged_bytes
    }

    /// Transfer ownership of every remaining byte to the address-space ledger.
    pub fn commit(mut self) {
        self.armed = false;
        self.charged_bytes = 0;
    }

    fn rollback_delta(&self, bytes: u64, charged_len: usize) {
        let mut released_len = 0usize;
        for index in 0..charged_len {
            let Some(node) = self.chain_node(index) else {
                self.restore_display(bytes, released_len);
                return;
            };
            if node
                .stats
                .memory_current
                .fetch_update(Ordering::SeqCst, Ordering::Relaxed, |current| {
                    current.checked_sub(bytes)
                })
                .is_err()
            {
                self.restore_display(bytes, released_len);
                return;
            }
            released_len += 1;
        }
        if self
            .origin_node()
            .stats
            .mem_pinned
            .fetch_update(Ordering::SeqCst, Ordering::Relaxed, |current| {
                current.checked_sub(bytes)
            })
            .is_err()
        {
            // Preserve the origin pin and restore display counters. This leaves
            // fail-closed over-accounting if a pre-existing invariant is broken.
            self.restore_display(bytes, released_len);
        }
    }

    fn release_bytes(&mut self, bytes: u64) -> Result<(), FaultChargeError> {
        let mut released_len = 0usize;
        for index in 0..self.chain_len {
            let Some(node) = self.chain_node(index) else {
                self.restore_display(bytes, released_len);
                return Err(FaultChargeError::Invariant);
            };
            if node
                .stats
                .memory_current
                .fetch_update(Ordering::SeqCst, Ordering::Relaxed, |current| {
                    current.checked_sub(bytes)
                })
                .is_err()
            {
                self.restore_display(bytes, released_len);
                return Err(FaultChargeError::Invariant);
            }
            released_len += 1;
        }

        if self
            .origin_node()
            .stats
            .mem_pinned
            .fetch_update(Ordering::SeqCst, Ordering::Relaxed, |current| {
                current.checked_sub(bytes)
            })
            .is_err()
        {
            self.restore_display(bytes, released_len);
            return Err(FaultChargeError::Invariant);
        }
        self.charged_bytes = self
            .charged_bytes
            .checked_sub(bytes)
            .ok_or(FaultChargeError::Invariant)?;
        Ok(())
    }

    fn restore_display(&self, bytes: u64, released_len: usize) {
        for index in 0..released_len {
            if let Some(node) = self.chain_node(index) {
                let result = node.stats.memory_current.fetch_update(
                    Ordering::SeqCst,
                    Ordering::Relaxed,
                    |current| current.checked_add(bytes),
                );
                debug_assert!(result.is_ok(), "fault charge rollback restore overflow");
            }
        }
    }
}

impl Drop for FaultMemoryCharge {
    fn drop(&mut self) {
        if self.armed && self.charged_bytes != 0 {
            // A failed exact rollback deliberately leaves the origin pin armed:
            // fail-closed over-accounting is safer than a silent limit bypass.
            let _ = self.release_bytes(self.charged_bytes);
        }
    }
}

// ============================================================================
// Controller Flags
// ============================================================================

bitflags! {
    /// Bitflags describing enabled controllers on a cgroup node.
    ///
    /// Controllers can only be enabled if the parent cgroup has them enabled.
    /// This enforces the "no internal processes" rule from cgroup v2.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct CgroupControllers: u32 {
        /// CPU controller: weight-based scheduling and quota limits.
        const CPU    = 0x01;
        /// Memory controller: hard/soft limits and OOM configuration.
        const MEMORY = 0x02;
        /// PIDs controller: maximum number of tasks in the cgroup.
        const PIDS   = 0x04;
        /// IO controller: bandwidth and IOPS limits.
        const IO     = 0x08;
        /// FILES controller — per-cgroup open file-descriptor count limit.
        const FILES  = 0x10;
        /// NET controller — per-cgroup ephemeral-port count limit.
        /// (Bit reserved here so FILES/NET never alias; wired in J.2 item 8.)
        const NET    = 0x20;
    }
}

// ============================================================================
// Resource Limits
// ============================================================================

/// Resource limits supported by the cgroup controllers.
///
/// Each field is optional; `None` denotes "no limit" (inherited from parent
/// or unlimited). Limits are checked at task attach time and during resource
/// consumption.
#[derive(Debug, Clone, Default)]
pub struct CgroupLimits {
    /// CPU weight in the range 1-10000 (default: 100).
    ///
    /// Higher weight means more CPU time relative to siblings.
    /// Maps to `cpu.weight` in cgroup v2.
    pub cpu_weight: Option<u32>,

    /// CPU quota as `(max_microseconds, period_microseconds)`.
    ///
    /// The cgroup can use at most `max` microseconds of CPU time
    /// per `period` microseconds. Maps to `cpu.max` in cgroup v2.
    pub cpu_max: Option<(u64, u64)>,

    /// Hard memory limit in bytes.
    ///
    /// If exceeded, OOM killer is invoked. Maps to `memory.max`.
    pub memory_max: Option<u64>,

    /// Soft memory limit in bytes.
    ///
    /// If exceeded, reclaim is triggered but no OOM. Maps to `memory.high`.
    pub memory_high: Option<u64>,

    /// Hard memory reclaim protection floor in bytes (`memory.min`).
    pub memory_min: Option<u64>,

    /// Best-effort memory reclaim protection floor in bytes (`memory.low`).
    pub memory_low: Option<u64>,

    /// Group OOM kill policy (`memory.oom.group`: `true` kills whole cgroup on OOM).
    pub memory_oom_group: Option<bool>,

    /// Maximum number of tasks (processes + threads) in the cgroup.
    ///
    /// fork/clone fails with EAGAIN when limit is reached.
    /// Maps to `pids.max` in cgroup v2.
    pub pids_max: Option<u64>,

    /// Aggregate I/O bandwidth limit in bytes per second (read + write).
    ///
    /// When exceeded, I/O operations are throttled until tokens refill.
    /// Uses token bucket algorithm with 4-second burst window.
    /// Maps to `io.max` (bps) in cgroup v2.
    pub io_max_bytes_per_sec: Option<u64>,

    /// Aggregate I/O operations per second limit (read + write).
    ///
    /// When exceeded, I/O operations are throttled until tokens refill.
    /// Uses token bucket algorithm with 4-second burst window.
    /// Maps to `io.max` (iops) in cgroup v2.
    pub io_max_iops_per_sec: Option<u64>,

    /// Maximum number of open file descriptors in the cgroup (FILES controller).
    /// Hierarchical, in addition to per-process `RLIMIT_NOFILE`. `None` = unlimited.
    pub fds_max: Option<u64>,

    /// Maximum number of ephemeral ports reserved in the cgroup (NET controller).
    /// `None` = unlimited. (Field reserved here; charge wiring lands in J.2 item 8.)
    pub ports_max: Option<u64>,

    /// Maximum bytes of kernel memory for per-tenant VFS directory enumeration
    /// (MEMORY controller). `None` = unlimited. (Field reserved here; charge wiring
    /// lands in J.2 item 10.)
    pub vfs_dir_max: Option<u64>,
}

// ============================================================================
// Pressure Stall Information (PSI — Linux 4.20+)
// ============================================================================

/// PSI resource family (`cpu`, `memory`, `io`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PsiResource {
    Cpu,
    Memory,
    Io,
}

/// Fixed-point 1.0 (`FIXED_1 = 2048`) and 2-second decay weights matching
/// Linux `kernel/sched/psi.c` (`EXP_10`, `EXP_60`, `EXP_300`).
const PSI_FREQ_NS: u64 = 2_000_000_000;
const PSI_FIXED_1: u64 = 2048;
const PSI_EXP_10: u64 = 1677;
const PSI_EXP_60: u64 = 1981;
const PSI_EXP_300: u64 = 2034;
const PSI_MAX_DECAY_PERIODS: u64 = 512;

/// Linux `psi_trigger_parse` bounds (`window`: 0.5s..=10s in microseconds).
pub const PSI_WINDOW_MIN_US: u64 = 500_000;
pub const PSI_WINDOW_MAX_US: u64 = 10_000_000;

/// Point-in-time snapshot of a PSI resource (`some` and `full` averages + totals).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PsiSnapshot {
    pub some_avg10: (u32, u32),
    pub some_avg60: (u32, u32),
    pub some_avg300: (u32, u32),
    pub some_total_us: u64,
    pub full_avg10: (u32, u32),
    pub full_avg60: (u32, u32),
    pub full_avg300: (u32, u32),
    pub full_total_us: u64,
}

#[derive(Debug)]
struct PsiEwmaState {
    initialized: bool,
    last_update_ns: u64,
    prev_some_ns: u64,
    prev_full_ns: u64,
    avg_some: [u64; 3],
    avg_full: [u64; 3],
}

impl PsiEwmaState {
    const fn new() -> Self {
        Self {
            initialized: false,
            last_update_ns: 0,
            prev_some_ns: 0,
            prev_full_ns: 0,
            avg_some: [0; 3],
            avg_full: [0; 3],
        }
    }
}

#[inline]
fn psi_calc_ewma(prev: u64, exp: u64, sample: u64) -> u64 {
    let decayed = prev.saturating_mul(exp);
    let added = sample.saturating_mul(PSI_FIXED_1 - exp);
    decayed.saturating_add(added) / PSI_FIXED_1
}

#[inline]
fn psi_fixed_to_parts(val: u64) -> (u32, u32) {
    let clamped = val.min(100 * PSI_FIXED_1);
    let whole = (clamped / PSI_FIXED_1) as u32;
    let frac = (((clamped % PSI_FIXED_1) * 100) / PSI_FIXED_1) as u32;
    (whole, frac)
}

/// Maximum number of PSI triggers registered per `(cgroup, resource)`.
const MAX_PSI_TRIGGERS_PER_RESOURCE: usize = 8;

/// Number of rolling sub-window buckets per PSI trigger (matches Linux's
/// 12-slot rolling pressure ring (`bucket_ns = window_ns / 10`), retaining the
/// current partial bucket, 9 complete preceding buckets, plus the straddling
/// oldest bucket(s) so exact `[now_ns - window_ns, now_ns]` window overlap can
/// reach 100% (`threshold_ns == window_ns`) at every nanosecond phase.
const PSI_TRIGGER_BUCKETS: usize = 12;

/// Global monotonic PSI trigger identifier (`0` reserved as unassigned).
static NEXT_PSI_TRIGGER_ID: AtomicU64 = AtomicU64::new(1);

/// Registered PSI threshold trigger (`some`/`full <stall_us> <window_us>`),
/// owned by a single open pressure file description (`trigger_id`).
#[derive(Debug, Clone, Copy)]
struct PsiTriggerEntry {
    id: u64,
    is_full: bool,
    threshold_ns: u64,
    window_ns: u64,
    bucket_ns: u64,
    buckets: [u64; PSI_TRIGGER_BUCKETS],
    /// Earliest stall timestamp recorded inside each ring bucket (`u64::MAX` when empty).
    bucket_min_ns: [u64; PSI_TRIGGER_BUCKETS],
    /// Latest stall timestamp recorded inside each ring bucket.
    bucket_max_ns: [u64; PSI_TRIGGER_BUCKETS],
    last_bucket_idx: u64,
    last_eval_ns: u64,
    last_total_ns: u64,
    last_fire_ns: u64,
    has_fired_once: bool,
    pending_event: bool,
    /// Monotonic per-trigger event generation incremented each time a new
    /// threshold-crossing event is latched, allowing `poll()`/`epoll()`/`io_uring`
    /// to consume only the exact event generation that was delivered.
    event_gen: u64,
    /// Exact duration of the current uninterrupted continuous stall ending at
    /// `last_eval_ns`, guaranteeing 100% (`threshold_ns == window_ns`) triggers
    /// fire even when an earlier disjoint stall shared the oldest bucket.
    continuous_stall_ns: u64,
    /// Durable notification flag: remains `true` until `try_notify_wait_key`
    /// actually delivers the wakeup for `event_gen` (retried from deferred
    /// softirq context independently of trigger cooldown).
    notify_pending: bool,
}

impl PsiTriggerEntry {
    fn new(
        id: u64,
        is_full: bool,
        threshold_ns: u64,
        window_ns: u64,
        base_total: u64,
        now_ns: u64,
    ) -> Self {
        let bucket_ns = (window_ns / 10).max(1);
        Self {
            id,
            is_full,
            threshold_ns,
            window_ns,
            bucket_ns,
            buckets: [0; PSI_TRIGGER_BUCKETS],
            bucket_min_ns: [u64::MAX; PSI_TRIGGER_BUCKETS],
            bucket_max_ns: [0; PSI_TRIGGER_BUCKETS],
            last_bucket_idx: now_ns / bucket_ns,
            last_eval_ns: now_ns,
            last_total_ns: base_total,
            last_fire_ns: 0,
            has_fired_once: false,
            pending_event: false,
            event_gen: 0,
            continuous_stall_ns: 0,
            notify_pending: false,
        }
    }

    /// Advance the rolling window to `now_ns` with cumulative stall `cur_total`,
    /// proportionally distributing elapsed stall across all overlapping buckets
    /// and summing exact `[now_ns - window_ns, now_ns]` window overlap against
    /// each bucket's active stall span `[bucket_min_ns, bucket_max_ns]`,
    /// returning `true` if a new threshold-crossing event was latched.
    fn update(&mut self, cur_total: u64, raw_now_ns: u64) -> bool {
        let now_ns = raw_now_ns.max(self.last_eval_ns);
        let prev_ns = self.last_eval_ns;
        self.last_eval_ns = now_ns;

        let delta_stall = cur_total.saturating_sub(self.last_total_ns);
        self.last_total_ns = self.last_total_ns.max(cur_total);
        let dt_wall = now_ns.saturating_sub(prev_ns);
        if delta_stall == 0 {
            if dt_wall > 0 {
                self.continuous_stall_ns = 0;
            }
        } else if delta_stall >= dt_wall {
            self.continuous_stall_ns = self.continuous_stall_ns.saturating_add(delta_stall);
        } else {
            // Idle prefix followed by trailing continuous stall of `delta_stall`.
            self.continuous_stall_ns = delta_stall;
        }

        let cur_bucket = now_ns / self.bucket_ns;
        let step_delta = cur_bucket.saturating_sub(self.last_bucket_idx);
        if step_delta >= PSI_TRIGGER_BUCKETS as u64 {
            self.buckets = [0; PSI_TRIGGER_BUCKETS];
            self.bucket_min_ns = [u64::MAX; PSI_TRIGGER_BUCKETS];
            self.bucket_max_ns = [0; PSI_TRIGGER_BUCKETS];
            self.last_bucket_idx = cur_bucket;
        } else if step_delta > 0 {
            for s in 1..=step_delta {
                let slot = ((self.last_bucket_idx + s) as usize) % PSI_TRIGGER_BUCKETS;
                self.buckets[slot] = 0;
                self.bucket_min_ns[slot] = u64::MAX;
                self.bucket_max_ns[slot] = 0;
            }
            self.last_bucket_idx = cur_bucket;
        }

        if delta_stall > 0 {
            if now_ns <= prev_ns {
                let slot = (cur_bucket as usize) % PSI_TRIGGER_BUCKETS;
                self.buckets[slot] = self.buckets[slot].saturating_add(delta_stall);
                self.bucket_min_ns[slot] = self.bucket_min_ns[slot].min(now_ns);
                self.bucket_max_ns[slot] = self.bucket_max_ns[slot].max(now_ns);
            } else {
                // Anchor the stall span to `[eff_start, now_ns]` within `[prev_ns, now_ns]`.
                // If a stall started mid-interval between evaluations (e.g. idle eval at 24ms,
                // stall begins at 25ms, next eval at 26ms with delta_stall=1ms), anchoring to
                // `(now_ns - delta_stall).max(prev_ns)` assigns the exact `[25ms, 26ms]` span
                // instead of smearing the stall backward across the idle prefix `[24ms, 25ms]`.
                let eff_start = now_ns.saturating_sub(delta_stall).max(prev_ns);
                let total_elapsed = now_ns - eff_start;
                if total_elapsed == 0 {
                    let slot = (cur_bucket as usize) % PSI_TRIGGER_BUCKETS;
                    self.buckets[slot] = self.buckets[slot].saturating_add(delta_stall);
                    self.bucket_min_ns[slot] = self.bucket_min_ns[slot].min(now_ns);
                    self.bucket_max_ns[slot] = self.bucket_max_ns[slot].max(now_ns);
                } else {
                    let prev_bucket = eff_start / self.bucket_ns;
                    let retain_start_bucket =
                        cur_bucket.saturating_sub((PSI_TRIGGER_BUCKETS - 1) as u64);
                    let start_b = prev_bucket.max(retain_start_bucket);
                    let fully_retained = start_b == prev_bucket;
                    let mut remaining = delta_stall;
                    for b in start_b..=cur_bucket {
                        let b_start = b.saturating_mul(self.bucket_ns).max(eff_start);
                        let b_end = b
                            .saturating_add(1)
                            .saturating_mul(self.bucket_ns)
                            .min(now_ns);
                        let overlap = b_end.saturating_sub(b_start);
                        let share = if fully_retained && b == cur_bucket {
                            remaining
                        } else {
                            ((delta_stall as u128).saturating_mul(overlap as u128)
                                / (total_elapsed as u128)) as u64
                        };
                        let add = share.min(remaining);
                        if add > 0 {
                            let slot = (b as usize) % PSI_TRIGGER_BUCKETS;
                            self.buckets[slot] = self.buckets[slot].saturating_add(add);
                            self.bucket_min_ns[slot] = self.bucket_min_ns[slot].min(b_start);
                            self.bucket_max_ns[slot] = self.bucket_max_ns[slot].max(b_end);
                            remaining = remaining.saturating_sub(add);
                        }
                    }
                }
            }
        }

        // Exact `[win_start, now_ns]` window sum across the 12-slot ring using
        // each bucket's active stall span `[bucket_min_ns, bucket_max_ns]`.
        // This guarantees 100% (`threshold_ns == window_ns`) triggers fire at
        // exact boundaries AND at any nonaligned registration or stall-start
        // phase without double-prorating partial buckets.
        let win_start = now_ns.saturating_sub(self.window_ns);
        let mut rolling_ns = 0u64;
        for age in 0..PSI_TRIGGER_BUCKETS {
            if cur_bucket < age as u64 {
                break;
            }
            let b = cur_bucket - age as u64;
            let slot = (b as usize) % PSI_TRIGGER_BUCKETS;
            let val = self.buckets[slot];
            if val == 0 {
                continue;
            }
            let s_min = self.bucket_min_ns[slot];
            let s_max = self.bucket_max_ns[slot];
            let contrib = if s_max <= s_min {
                if s_min >= win_start && s_min <= now_ns {
                    val
                } else {
                    0
                }
            } else {
                let ov_start = s_min.max(win_start);
                let ov_end = s_max.min(now_ns);
                if ov_end <= ov_start {
                    0
                } else if ov_start == s_min && ov_end == s_max {
                    val
                } else {
                    let span = s_max - s_min;
                    ((val as u128).saturating_mul((ov_end - ov_start) as u128) / (span as u128))
                        as u64
                }
            };
            rolling_ns = rolling_ns.saturating_add(contrib);
        }
        let effective_rolling_ns = rolling_ns.max(self.continuous_stall_ns.min(self.window_ns));
        let cooldown_ok =
            !self.has_fired_once || now_ns.saturating_sub(self.last_fire_ns) >= self.window_ns;
        if effective_rolling_ns >= self.threshold_ns && cooldown_ok {
            self.has_fired_once = true;
            self.last_fire_ns = now_ns;
            self.pending_event = true;
            self.event_gen = self.event_gen.wrapping_add(1).max(1);
            self.notify_pending = true;
            return true;
        }
        false
    }
}

/// Global flag set whenever an IRQ-context stall or contended notification
/// requires deferred task/softirq PSI evaluation or wakeup delivery.
static PSI_DEFERRED_NOTIFY_PENDING: AtomicBool = AtomicBool::new(false);

/// Total number of currently registered PSI triggers across all cgroups
/// (fast-path guard so periodic ticks skip PSI scans when 0).
static PSI_ACTIVE_TRIGGER_COUNT: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Mark deferred PSI / softirq housekeeping pending and raise `IrqPoll`
/// (also used by `io_uring` deferred ring-drop retry when workqueues contend).
#[inline]
pub(crate) fn mark_psi_deferred_notify_pending() {
    PSI_DEFERRED_NOTIFY_PENDING.store(true, Ordering::Release);
    crate::softirq::raise_softirq_irqoff(crate::softirq::SoftirqVec::IrqPoll);
}

/// Returns `true` when deferred PSI trigger evaluation or wake retry is pending.
#[inline]
pub fn has_deferred_psi_notifications() -> bool {
    PSI_DEFERRED_NOTIFY_PENDING.load(Ordering::Acquire)
}

/// Returns `true` when at least one PSI trigger is registered on any cgroup.
#[inline]
pub fn has_active_psi_monitors() -> bool {
    PSI_ACTIVE_TRIGGER_COUNT.load(Ordering::Acquire) != 0
}

/// Allocate a globally unique nonzero per-open PSI identity at `open()` time so
/// epoll/poll watches bound before trigger registration retain the same identity
/// across registration and final open-file-description teardown.
pub fn alloc_psi_open_id() -> Result<u64, CgroupError> {
    NEXT_PSI_TRIGGER_ID
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| CgroupError::OutOfMemory)
}

/// Lock-free stall accumulator + lazily updated 2-second EWMA + bounded trigger
/// table for one PSI resource.
#[derive(Debug)]
pub struct PsiResourceState {
    some_total_ns: AtomicU64,
    full_total_ns: AtomicU64,
    has_triggers: AtomicBool,
    eval_pending: AtomicBool,
    ewma: Mutex<PsiEwmaState>,
    triggers: Mutex<AdmittedVec<PsiTriggerEntry>>,
}

impl Drop for PsiResourceState {
    fn drop(&mut self) {
        let remaining = self.triggers.get_mut().len();
        if remaining > 0 {
            let _ =
                PSI_ACTIVE_TRIGGER_COUNT.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    Some(cur.saturating_sub(remaining))
                });
        }
    }
}

impl PsiResourceState {
    pub const fn new() -> Self {
        Self {
            some_total_ns: AtomicU64::new(0),
            full_total_ns: AtomicU64::new(0),
            has_triggers: AtomicBool::new(false),
            eval_pending: AtomicBool::new(false),
            ewma: Mutex::new(PsiEwmaState::new()),
            triggers: Mutex::new(AdmittedVec::new(HeapClass::Cgroup)),
        }
    }

    #[inline]
    fn schedule_deferred_psi_notify(&self) {
        self.eval_pending.store(true, Ordering::Release);
        PSI_DEFERRED_NOTIFY_PENDING.store(true, Ordering::Release);
        crate::softirq::raise_softirq_irqoff(crate::softirq::SoftirqVec::IrqPoll);
    }

    /// Record stall durations (in nanoseconds). Lock-free and strictly IRQ-safe.
    ///
    /// In interrupt or non-task context (e.g., timer-tick CPU quota accounting),
    /// NEVER acquires trigger locks or invokes `WaitQueue::wake_all()` (which
    /// acquires blocking PCB locks); instead latches `eval_pending` and raises
    /// `SoftirqVec::IrqPoll` for safe deferred evaluation/notification.
    #[inline]
    pub fn record_stall(&self, some_ns: u64, full_ns: u64) {
        if some_ns != 0 {
            self.some_total_ns.fetch_add(some_ns, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
        }
        if full_ns != 0 {
            self.full_total_ns.fetch_add(full_ns, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
        }
        if (some_ns != 0 || full_ns != 0) && self.has_triggers.load(Ordering::Acquire) {
            if cpu_local::try_current_online_cpu_in_non_task_context().unwrap_or(false) {
                self.schedule_deferred_psi_notify();
            } else {
                self.try_evaluate_and_notify(io_throttle_now_ns());
            }
        }
    }

    /// Update stall accumulators without synchronously locking triggers or waking
    /// waiters (used from PCB-locked runnable-transition hooks and inside
    /// `drain_deferred_psi_notifications`). When `defer_notify` is `true` and
    /// triggers are registered, schedules deferred softirq evaluation/notification.
    #[inline]
    fn record_stall_counters_only(&self, some_ns: u64, full_ns: u64) {
        if some_ns != 0 {
            self.some_total_ns.fetch_add(some_ns, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
        }
        if full_ns != 0 {
            self.full_total_ns.fetch_add(full_ns, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
        }
    }

    #[inline]
    fn record_stall_deferred_only(&self, some_ns: u64, full_ns: u64) {
        self.record_stall_counters_only(some_ns, full_ns);
        if (some_ns != 0 || full_ns != 0) && self.has_triggers.load(Ordering::Acquire) {
            self.schedule_deferred_psi_notify();
        }
    }

    /// Wake all surviving registered trigger wait keys when the owning cgroup is
    /// deleted (strictly outside registry and trigger locks) so blocked `poll()`,
    /// `epoll()`, and `io_uring` waiters immediately observe `POLLERR | POLLPRI`.
    fn notify_all_triggers_on_delete(&self) {
        if !self.has_triggers.load(Ordering::Acquire) {
            return;
        }
        let mut ids = [0u64; MAX_PSI_TRIGGERS_PER_RESOURCE];
        let mut len = 0usize;
        {
            let list = self.triggers.lock();
            for trig in list.as_slice() {
                if len < ids.len() {
                    ids[len] = trig.id;
                    len += 1;
                }
            }
        }
        for &id in &ids[..len] {
            crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::CgroupPsi(id));
        }
    }

    /// Non-blocking task-context trigger evaluation and wake notification.
    /// Any lock contention on `self.triggers` or `try_notify_wait_key` latches
    /// durable pending flags and raises `SoftirqVec::IrqPoll` for retry.
    fn try_evaluate_and_notify(&self, now_ns: u64) {
        let mut wake_items = [(0u64, 0u64); MAX_PSI_TRIGGERS_PER_RESOURCE];
        let mut wake_len = 0usize;
        if let Some(mut list) = self.triggers.try_lock() {
            self.eval_pending.store(false, Ordering::Release);
            let some_total = self.some_total_ns.load(Ordering::Relaxed);
            let full_total = self.full_total_ns.load(Ordering::Relaxed);
            for trig in list.as_mut_slice().iter_mut() {
                let cur_total = if trig.is_full { full_total } else { some_total };
                let _ = trig.update(cur_total, now_ns);
                if trig.notify_pending && wake_len < MAX_PSI_TRIGGERS_PER_RESOURCE {
                    wake_items[wake_len] = (trig.id, trig.event_gen);
                    wake_len += 1;
                }
            }
        } else {
            self.schedule_deferred_psi_notify();
            return;
        }
        let mut delivered = [(0u64, 0u64); MAX_PSI_TRIGGERS_PER_RESOURCE];
        let mut delivered_len = 0usize;
        let mut any_failed = false;
        for &(id, gen) in &wake_items[..wake_len] {
            if crate::wait_key::try_notify_wait_key(crate::wait_key::WaitKey::CgroupPsi(id)) {
                delivered[delivered_len] = (id, gen);
                delivered_len += 1;
            } else {
                any_failed = true;
            }
        }
        if delivered_len > 0 {
            if let Some(mut list) = self.triggers.try_lock() {
                for &(id, gen) in &delivered[..delivered_len] {
                    if let Some(trig) = list.as_mut_slice().iter_mut().find(|t| t.id == id) {
                        if trig.event_gen == gen {
                            trig.notify_pending = false;
                        }
                    }
                }
            } else {
                any_failed = true;
            }
        }
        if any_failed {
            self.schedule_deferred_psi_notify();
        }
    }

    /// Deferred task/softirq-context evaluation and wake retry for all triggers
    /// on this resource. Strictly non-blocking (`try_lock` only); returns `true`
    /// if trigger lock contention or any wake delivery requires retry.
    fn drain_deferred_notifications(&self, now_ns: u64) -> bool {
        if !self.has_triggers.load(Ordering::Acquire) {
            self.eval_pending.store(false, Ordering::Release);
            return false;
        }
        let mut wake_items = [(0u64, 0u64); MAX_PSI_TRIGGERS_PER_RESOURCE];
        let mut wake_len = 0usize;
        {
            let Some(mut list) = self.triggers.try_lock() else {
                return true;
            };
            self.eval_pending.store(false, Ordering::Release);
            let some_total = self.some_total_ns.load(Ordering::Relaxed);
            let full_total = self.full_total_ns.load(Ordering::Relaxed);
            for trig in list.as_mut_slice().iter_mut() {
                let cur_total = if trig.is_full { full_total } else { some_total };
                let _ = trig.update(cur_total, now_ns);
                if trig.notify_pending && wake_len < MAX_PSI_TRIGGERS_PER_RESOURCE {
                    wake_items[wake_len] = (trig.id, trig.event_gen);
                    wake_len += 1;
                }
            }
        }
        let mut delivered = [(0u64, 0u64); MAX_PSI_TRIGGERS_PER_RESOURCE];
        let mut delivered_len = 0usize;
        let mut any_failed = false;
        for &(id, gen) in &wake_items[..wake_len] {
            if crate::wait_key::try_notify_wait_key(crate::wait_key::WaitKey::CgroupPsi(id)) {
                delivered[delivered_len] = (id, gen);
                delivered_len += 1;
            } else {
                any_failed = true;
            }
        }
        if delivered_len > 0 {
            if let Some(mut list) = self.triggers.try_lock() {
                for &(id, gen) in &delivered[..delivered_len] {
                    if let Some(trig) = list.as_mut_slice().iter_mut().find(|t| t.id == id) {
                        if trig.event_gen == gen {
                            trig.notify_pending = false;
                        }
                    }
                }
            } else {
                any_failed = true;
            }
        }
        any_failed
    }

    /// Register a validated PSI threshold trigger bound to a caller-allocated
    /// stable per-open `trigger_id`.
    pub fn register_trigger_with_id(
        &self,
        id: u64,
        is_full: bool,
        stall_us: u64,
        window_us: u64,
        now_ns: u64,
    ) -> Result<(), CgroupError> {
        if id == 0 {
            return Err(CgroupError::InvalidLimit);
        }
        let threshold_ns = stall_us.saturating_mul(1_000);
        let window_ns = window_us.saturating_mul(1_000);
        let base_stall = if is_full {
            self.full_total_ns.load(Ordering::Relaxed)
        } else {
            self.some_total_ns.load(Ordering::Relaxed)
        };
        let mut list = self.triggers.lock();
        if list.as_slice().iter().any(|t| t.id == id) {
            return Err(CgroupError::Busy);
        }
        if list.len() >= MAX_PSI_TRIGGERS_PER_RESOURCE {
            return Err(CgroupError::OutOfMemory);
        }
        list.try_push(PsiTriggerEntry::new(
            id,
            is_full,
            threshold_ns,
            window_ns,
            base_stall,
            now_ns,
        ))
        .map_err(|_| CgroupError::OutOfMemory)?;
        self.has_triggers.store(true, Ordering::Release);
        // lint-fetch-add: allow (bounded active PSI trigger count)
        PSI_ACTIVE_TRIGGER_COUNT.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    /// Register a validated PSI threshold trigger on this resource, returning its
    /// unique per-open `trigger_id`.
    /// Fails closed with `OutOfMemory` if the bounded per-resource trigger table
    /// is full or heap admission rejects growth.
    pub fn register_trigger(
        &self,
        is_full: bool,
        stall_us: u64,
        window_us: u64,
        now_ns: u64,
    ) -> Result<u64, CgroupError> {
        let id = alloc_psi_open_id()?;
        self.register_trigger_with_id(id, is_full, stall_us, window_us, now_ns)?;
        Ok(id)
    }

    /// Remove a previously registered trigger by its unique per-open `trigger_id`.
    pub fn unregister_trigger(&self, trigger_id: u64) -> bool {
        let mut list = self.triggers.lock();
        if let Some(pos) = list.as_slice().iter().position(|t| t.id == trigger_id) {
            let _ = list.remove(pos);
            self.has_triggers.store(!list.is_empty(), Ordering::Release);
            let _ =
                PSI_ACTIVE_TRIGGER_COUNT.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    Some(cur.saturating_sub(1))
                });
            true
        } else {
            false
        }
    }

    /// Returns `true` if `trigger_id` is currently registered on this resource.
    pub fn has_trigger(&self, trigger_id: u64) -> bool {
        if trigger_id == 0 || !self.has_triggers.load(Ordering::Acquire) {
            return false;
        }
        let list = self.triggers.lock();
        list.as_slice().iter().any(|t| t.id == trigger_id)
    }

    /// Evaluate all registered triggers against current stall totals at `now_ns`,
    /// notifying any newly fired or retry-pending trigger's `WaitKey::CgroupPsi(id)`,
    /// and return `true` if any trigger has a pending fired event.
    pub fn evaluate_triggers(&self, now_ns: u64) -> bool {
        let some_total = self.some_total_ns.load(Ordering::Relaxed);
        let full_total = self.full_total_ns.load(Ordering::Relaxed);
        let mut wake_items = [(0u64, 0u64); MAX_PSI_TRIGGERS_PER_RESOURCE];
        let mut wake_len = 0usize;
        let mut any_fired = false;
        {
            let mut list = self.triggers.lock();
            self.eval_pending.store(false, Ordering::Release);
            for trig in list.as_mut_slice().iter_mut() {
                let cur_total = if trig.is_full { full_total } else { some_total };
                let _ = trig.update(cur_total, now_ns);
                if trig.notify_pending && wake_len < MAX_PSI_TRIGGERS_PER_RESOURCE {
                    wake_items[wake_len] = (trig.id, trig.event_gen);
                    wake_len += 1;
                }
                if trig.pending_event {
                    any_fired = true;
                }
            }
        }
        let mut delivered = [(0u64, 0u64); MAX_PSI_TRIGGERS_PER_RESOURCE];
        let mut delivered_len = 0usize;
        let mut any_failed = false;
        for &(id, gen) in &wake_items[..wake_len] {
            if cpu_local::try_current_online_cpu_in_non_task_context().unwrap_or(false) {
                any_failed = true;
            } else if crate::wait_key::try_notify_wait_key(crate::wait_key::WaitKey::CgroupPsi(id))
            {
                delivered[delivered_len] = (id, gen);
                delivered_len += 1;
            } else {
                any_failed = true;
            }
        }
        if delivered_len > 0 {
            let mut list = self.triggers.lock();
            for &(id, gen) in &delivered[..delivered_len] {
                if let Some(trig) = list.as_mut_slice().iter_mut().find(|t| t.id == id) {
                    if trig.event_gen == gen {
                        trig.notify_pending = false;
                    }
                }
            }
        }
        if any_failed {
            self.schedule_deferred_psi_notify();
        }
        any_fired
    }

    /// Non-consuming probe of a specific per-open trigger `trigger_id` at `now_ns`.
    /// Returns:
    /// - `None` if `trigger_id` is NOT registered on this resource (unconfigured monitor)
    /// - `Some(None)` if registered and no pending event
    /// - `Some(Some(event_gen))` if registered and a fired event is pending
    pub fn probe_trigger_gen(&self, trigger_id: u64, now_ns: u64) -> Option<Option<u64>> {
        if trigger_id == 0 || !self.has_triggers.load(Ordering::Acquire) {
            return None;
        }
        let some_total = self.some_total_ns.load(Ordering::Relaxed);
        let full_total = self.full_total_ns.load(Ordering::Relaxed);
        let mut list = self.triggers.lock();
        for trig in list.as_mut_slice().iter_mut() {
            if trig.id == trigger_id {
                let cur_total = if trig.is_full { full_total } else { some_total };
                let _ = trig.update(cur_total, now_ns);
                return Some(if trig.pending_event {
                    Some(trig.event_gen)
                } else {
                    None
                });
            }
        }
        None
    }

    /// Consume a pending event for `trigger_id` ONLY if its current generation
    /// matches `expected_gen` (preventing a stale delivery from clearing a newer
    /// event and ensuring failed usercopy never loses an undelivered event).
    pub fn consume_trigger_if_gen(&self, trigger_id: u64, expected_gen: u64) -> bool {
        if trigger_id == 0 || expected_gen == 0 || !self.has_triggers.load(Ordering::Acquire) {
            return false;
        }
        let mut list = self.triggers.lock();
        for trig in list.as_mut_slice().iter_mut() {
            if trig.id == trigger_id {
                if trig.pending_event && trig.event_gen == expected_gen {
                    trig.pending_event = false;
                    return true;
                }
                return false;
            }
        }
        false
    }

    /// Evaluate and query a specific per-open trigger `trigger_id` at `now_ns`.
    /// When `consume` is `true`, clears `pending_event` upon returning `true`
    /// (matching Linux `psi_trigger_poll` edge consumption).
    pub fn poll_trigger(&self, trigger_id: u64, now_ns: u64, consume: bool) -> bool {
        let some_total = self.some_total_ns.load(Ordering::Relaxed);
        let full_total = self.full_total_ns.load(Ordering::Relaxed);
        let mut list = self.triggers.lock();
        for trig in list.as_mut_slice().iter_mut() {
            if trig.id == trigger_id {
                let cur_total = if trig.is_full { full_total } else { some_total };
                let _ = trig.update(cur_total, now_ns);
                let fired = trig.pending_event;
                if consume && fired {
                    trig.pending_event = false;
                }
                return fired;
            }
        }
        false
    }

    /// Number of currently registered triggers (for diagnostics and tests).
    pub fn trigger_count(&self) -> usize {
        self.triggers.lock().len()
    }

    /// Advance the 2-second EWMA to `now_ns` and return a formatted-ready snapshot.
    pub fn snapshot(&self, now_ns: u64) -> PsiSnapshot {
        let some_total = self.some_total_ns.load(Ordering::Relaxed);
        let full_total = self.full_total_ns.load(Ordering::Relaxed);
        let mut ewma = self.ewma.lock();
        let exps = [PSI_EXP_10, PSI_EXP_60, PSI_EXP_300];

        if !ewma.initialized {
            ewma.initialized = true;
            ewma.last_update_ns = now_ns;
            if some_total > 0 || full_total > 0 {
                let some_sample =
                    ((some_total.min(PSI_FREQ_NS) as u128 * 100 * PSI_FIXED_1 as u128)
                        / PSI_FREQ_NS as u128) as u64;
                let full_sample =
                    ((full_total.min(PSI_FREQ_NS) as u128 * 100 * PSI_FIXED_1 as u128)
                        / PSI_FREQ_NS as u128) as u64;
                for i in 0..3 {
                    ewma.avg_some[i] = psi_calc_ewma(ewma.avg_some[i], exps[i], some_sample);
                    ewma.avg_full[i] = psi_calc_ewma(ewma.avg_full[i], exps[i], full_sample);
                }
                ewma.prev_some_ns = some_total;
                ewma.prev_full_ns = full_total;
            }
        } else if now_ns >= ewma.last_update_ns.saturating_add(PSI_FREQ_NS) {
            let elapsed = now_ns - ewma.last_update_ns;
            let total_periods = elapsed / PSI_FREQ_NS;
            let step_ns = total_periods.saturating_mul(PSI_FREQ_NS);
            let delta_some = some_total.saturating_sub(ewma.prev_some_ns);
            let delta_full = full_total.saturating_sub(ewma.prev_full_ns);
            // Mean stall percentage across the elapsed interval in [0..=100 * PSI_FIXED_1].
            let some_sample = ((delta_some.min(elapsed) as u128 * 100 * PSI_FIXED_1 as u128)
                / elapsed as u128) as u64;
            let full_sample = ((delta_full.min(elapsed) as u128 * 100 * PSI_FIXED_1 as u128)
                / elapsed as u128) as u64;

            if total_periods >= PSI_MAX_DECAY_PERIODS {
                // Over >= 512 periods (~17 min), the EWMA converges to the interval mean.
                ewma.avg_some = [some_sample; 3];
                ewma.avg_full = [full_sample; 3];
            } else {
                for _ in 0..total_periods {
                    for i in 0..3 {
                        ewma.avg_some[i] = psi_calc_ewma(ewma.avg_some[i], exps[i], some_sample);
                        ewma.avg_full[i] = psi_calc_ewma(ewma.avg_full[i], exps[i], full_sample);
                    }
                }
            }
            ewma.last_update_ns = ewma.last_update_ns.saturating_add(step_ns);
            ewma.prev_some_ns = some_total;
            ewma.prev_full_ns = full_total;
        }

        PsiSnapshot {
            some_avg10: psi_fixed_to_parts(ewma.avg_some[0]),
            some_avg60: psi_fixed_to_parts(ewma.avg_some[1]),
            some_avg300: psi_fixed_to_parts(ewma.avg_some[2]),
            some_total_us: some_total / 1_000,
            full_avg10: psi_fixed_to_parts(ewma.avg_full[0]),
            full_avg60: psi_fixed_to_parts(ewma.avg_full[1]),
            full_avg300: psi_fixed_to_parts(ewma.avg_full[2]),
            full_total_us: full_total / 1_000,
        }
    }
}

/// Per-cgroup (and global) PSI tracker across CPU, memory, and I/O resources.
#[derive(Debug)]
pub struct CgroupPsi {
    pub cpu: PsiResourceState,
    pub memory: PsiResourceState,
    pub io: PsiResourceState,
}

impl CgroupPsi {
    pub const fn new() -> Self {
        Self {
            cpu: PsiResourceState::new(),
            memory: PsiResourceState::new(),
            io: PsiResourceState::new(),
        }
    }

    #[inline]
    pub fn resource(&self, res: PsiResource) -> &PsiResourceState {
        match res {
            PsiResource::Cpu => &self.cpu,
            PsiResource::Memory => &self.memory,
            PsiResource::Io => &self.io,
        }
    }
}

/// Snapshot system-wide PSI metrics for `/proc/pressure/{cpu,memory,io}`.
/// Shares `ROOT_CGROUP.stats.psi` as the single source of truth with `/sys/fs/cgroup/*.pressure`.
pub fn system_psi_snapshot(resource: PsiResource, now_ns: u64) -> PsiSnapshot {
    ROOT_CGROUP.stats.psi.resource(resource).snapshot(now_ns)
}

/// Record a system-wide PSI stall sample directly on the root cgroup (lock-free, IRQ-safe).
#[inline]
pub fn record_system_psi_stall(resource: PsiResource, some_ns: u64, full_ns: u64) {
    let root_full = if resource == PsiResource::Cpu {
        0
    } else {
        full_ns
    };
    ROOT_CGROUP
        .stats
        .psi
        .resource(resource)
        .record_stall(some_ns, root_full);
}

/// Propagate a PSI stall hierarchically from `origin` up through all ancestors
/// (including `ROOT_CGROUP`, which backs `/proc/pressure/*` and `/sys/fs/cgroup/*.pressure`).
/// Lock-free and IRQ-safe.
///
/// When `registry` is `Some`, walks `parent_id` directly through borrowed
/// `&CgroupNode` references under the caller's held `CGROUP_REGISTRY` read
/// guard so hard-IRQ callers never upgrade `Weak<CgroupNode>` or risk running
/// `CgroupArcAllocator::deallocate` inside a timer interrupt.
fn record_psi_stall_hierarchical_borrowed(
    registry: Option<&AdmittedMap<CgroupId, CgroupArc>>,
    origin: &CgroupNode,
    resource: PsiResource,
    some_ns: u64,
    full_ns: u64,
) {
    let origin_full = if origin.id == 0 && resource == PsiResource::Cpu {
        0
    } else {
        full_ns
    };
    origin
        .stats
        .psi
        .resource(resource)
        .record_stall(some_ns, origin_full);
    let mut depth: u32 = 0;
    let mut next_parent_id = origin.parent_id;
    while let Some(pid) = next_parent_id {
        let ancestor: &CgroupNode = if pid == 0 {
            &ROOT_CGROUP
        } else if let Some(reg) = registry {
            let Some(arc) = reg.get(&pid) else {
                break;
            };
            arc
        } else {
            break;
        };
        let anc_full = if ancestor.id == 0 && resource == PsiResource::Cpu {
            0
        } else {
            full_ns
        };
        ancestor
            .stats
            .psi
            .resource(resource)
            .record_stall(some_ns, anc_full);
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        next_parent_id = ancestor.parent_id;
    }
}

fn record_psi_stall_hierarchical(
    origin: &CgroupNode,
    resource: PsiResource,
    some_ns: u64,
    full_ns: u64,
) {
    let origin_full = if origin.id == 0 && resource == PsiResource::Cpu {
        0
    } else {
        full_ns
    };
    origin
        .stats
        .psi
        .resource(resource)
        .record_stall(some_ns, origin_full);
    let mut depth: u32 = 0;
    let mut cursor = origin.parent();
    while let Some(ancestor) = cursor {
        let anc_full = if ancestor.id == 0 && resource == PsiResource::Cpu {
            0
        } else {
            full_ns
        };
        ancestor
            .stats
            .psi
            .resource(resource)
            .record_stall(some_ns, anc_full);
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = ancestor.parent();
    }
}

/// Validate a Linux PSI trigger specification (`"some <stall_us> <window_us>"` or
/// `"full <stall_us> <window_us>"`). Returns `(is_full, stall_us, window_us)`.
pub fn parse_psi_trigger(input: &str) -> Result<(bool, u64, u64), CgroupError> {
    // Only strip trailing NUL terminators (C string semantics); a leading NUL
    // terminates the string immediately and must be rejected with EINVAL.
    let trimmed = input.trim_end_matches('\0').trim_ascii();
    let mut parts = trimmed.split_ascii_whitespace();
    let kind = parts.next().ok_or(CgroupError::InvalidLimit)?;
    let stall_s = parts.next().ok_or(CgroupError::InvalidLimit)?;
    let window_s = parts.next().ok_or(CgroupError::InvalidLimit)?;
    if parts.next().is_some() {
        return Err(CgroupError::InvalidLimit);
    }
    let is_full = match kind {
        "some" => false,
        "full" => true,
        _ => return Err(CgroupError::InvalidLimit),
    };
    let stall_us: u64 = stall_s.parse().map_err(|_| CgroupError::InvalidLimit)?;
    let window_us: u64 = window_s.parse().map_err(|_| CgroupError::InvalidLimit)?;
    if !(PSI_WINDOW_MIN_US..=PSI_WINDOW_MAX_US).contains(&window_us) {
        return Err(CgroupError::InvalidLimit);
    }
    if stall_us == 0 || stall_us > window_us {
        return Err(CgroupError::InvalidLimit);
    }
    Ok((is_full, stall_us, window_us))
}

/// Linux `sched_prio_to_weight[40]` table (`nice = -20..=19`) used for `cpu.weight.nice`.
const SCHED_PRIO_TO_WEIGHT: [u32; 40] = [
    88761, 71755, 56483, 46273, 36291, 29154, 23254, 18705, 14949, 11916, 9548, 7620, 6100, 4904,
    3906, 3121, 2501, 1991, 1586, 1277, 1024, 820, 655, 526, 423, 335, 272, 215, 172, 137, 110, 87,
    70, 56, 45, 36, 29, 23, 18, 15,
];

/// Convert a cgroup v2 `cpu.weight.nice` value (`-20..=19`) into `cpu.weight` (`1..=10000`),
/// matching Linux `kernel/sched/core.c:cpu_weight_nice_write_s64`.
pub fn cpu_weight_from_nice(nice: i32) -> Result<u32, CgroupError> {
    if !(-20..=19).contains(&nice) {
        return Err(CgroupError::InvalidLimit);
    }
    let load = u64::from(SCHED_PRIO_TO_WEIGHT[(nice + 20) as usize]);
    let weight = ((load * 100) + 512) / 1024;
    Ok((weight as u32).clamp(1, 10_000))
}

/// Convert a cgroup v2 `cpu.weight` (`1..=10000`) into the nearest `cpu.weight.nice`
/// value (`-20..=19`), matching Linux `kernel/sched/core.c:cpu_weight_nice_read_s64`.
pub fn nice_from_cpu_weight(weight: u32) -> i32 {
    let clamped = weight.clamp(1, 10_000);
    let mut best_nice = 0i32;
    let mut best_dist = u32::MAX;
    for idx in 0..40usize {
        let nice = (idx as i32) - 20;
        let w = cpu_weight_from_nice(nice).unwrap_or(100);
        let dist = clamped.abs_diff(w);
        if dist < best_dist {
            best_dist = dist;
            best_nice = nice;
        }
    }
    best_nice
}

/// Fast-path count of currently frozen cgroups (`0` => zero overhead on scheduler hot path).
static ANY_CGROUP_FROZEN: AtomicU32 = AtomicU32::new(0);

/// Fast-path count of cgroups with a finite `cpu.max` configured (`0` => zero
/// lock/registry overhead on tick charging and scheduler throttle probes).
static ACTIVE_CPU_QUOTA_COUNT: AtomicU32 = AtomicU32::new(0);

/// Monotonic generation bumped whenever any cgroup's `cpu.weight` changes or a
/// cgroup is deleted, validating the lock-free hierarchical weight cache.
static CGROUP_WEIGHT_GENERATION: AtomicU64 = AtomicU64::new(1);

const CGROUP_WEIGHT_CACHE_SLOTS: usize = 256;
const CGROUP_WEIGHT_ID48_LIMIT: u64 = 1u64 << 48;

/// Lock-free direct-mapped hierarchical `cpu.weight` cache slot using a
/// full 64-bit generation (no 24-bit wrap collision) and a non-blocking
/// seqlock (`seq` odd = writer active, even = quiescent).
struct WeightCacheSlot {
    seq: AtomicU64,
    gen: AtomicU64,
    /// Packed `(cgroup_id_48 << 16) | (scale_16 & 0xFFFF)`.
    id_and_scale: AtomicU64,
}

impl WeightCacheSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            gen: AtomicU64::new(0),
            id_and_scale: AtomicU64::new(0),
        }
    }
}

/// Lock-free direct-mapped hierarchical `cpu.weight` scale cache (`cgroup_id < 2^48`).
///
/// Readers validate the seqlock sequence and full 64-bit generation atomically,
/// so `set_limit(cpu_weight)` and `delete_cgroup` invalidate every cached entry in
/// one atomic increment without locking, zeroing, or 24-bit generation wrap.
static CGROUP_WEIGHT_SCALE_CACHE: [WeightCacheSlot; CGROUP_WEIGHT_CACHE_SLOTS] =
    [const { WeightCacheSlot::new() }; CGROUP_WEIGHT_CACHE_SLOTS];

#[cfg(test)]
mod hotpath_test_counters {
    extern crate std;
    use core::cell::Cell;

    std::thread_local! {
        static REGISTRY_READS: Cell<u64> = const { Cell::new(0) };
        static QUOTA_LOCKS: Cell<u64> = const { Cell::new(0) };
    }

    pub(super) fn inc_registry_reads() {
        REGISTRY_READS.with(|c| c.set(c.get().saturating_add(1)));
    }

    pub(super) fn inc_quota_locks() {
        QUOTA_LOCKS.with(|c| c.set(c.get().saturating_add(1)));
    }

    pub(super) fn registry_reads() -> u64 {
        REGISTRY_READS.with(|c| c.get())
    }

    pub(super) fn quota_locks() -> u64 {
        QUOTA_LOCKS.with(|c| c.get())
    }
}

/// Returns the current cgroup hierarchical `cpu.weight` cache generation.
#[inline]
pub fn cpu_weight_generation() -> u64 {
    CGROUP_WEIGHT_GENERATION.load(Ordering::Acquire)
}

#[inline]
fn bump_cpu_weight_generation() {
    // lint-fetch-add: allow (monotonic cgroup weight cache generation)
    CGROUP_WEIGHT_GENERATION.fetch_add(1, Ordering::AcqRel);
}

// ============================================================================
// Statistics
// ============================================================================

/// Block device identifier `(major, minor)` used by Linux cgroup v2 `io.max`
/// and `io.stat`. `(0, 0)` (`WILDCARD`) represents aggregate/unspecified device
/// limits (such as syscall-configured `CGROUP_LIMIT_IO_MAX_BPS`/`IOPS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct IoDeviceKey {
    pub major: u32,
    pub minor: u32,
}

impl IoDeviceKey {
    pub const WILDCARD: Self = Self { major: 0, minor: 0 };

    #[inline]
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }
}

/// Maximum number of per-device `io.max` rules stored per cgroup.
pub const MAX_IO_DEVICE_LIMITS: usize = 8;

/// Maximum number of per-device `io.stat` entries stored per cgroup (plus one
/// guaranteed lossless overflow accumulator for `0:0`).
pub const MAX_IO_DEVICE_STATS: usize = 16;

/// Snapshot of one per-device `io.max` directional rule for `cgroupfs` readback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoDeviceLimitSnapshot {
    pub dev: IoDeviceKey,
    pub rbps: Option<u64>,
    pub wbps: Option<u64>,
    pub riops: Option<u64>,
    pub wiops: Option<u64>,
}

/// Snapshot of one per-device `io.stat` entry (Linux `MAJ:MIN rbytes wbytes rios wios dbytes dios`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IoDeviceStatEntry {
    pub dev: IoDeviceKey,
    pub rbytes: u64,
    pub wbytes: u64,
    pub rios: u64,
    pub wios: u64,
    pub dbytes: u64,
    pub dios: u64,
}

impl IoDeviceStatEntry {
    #[inline]
    pub const fn is_zero(&self) -> bool {
        self.rbytes == 0
            && self.wbytes == 0
            && self.rios == 0
            && self.wios == 0
            && self.dbytes == 0
            && self.dios == 0
    }
}

/// Lossless bounded per-device `io.stat` table with a guaranteed overflow
/// accumulator (`0:0`) independent of heap admission.
#[derive(Debug)]
struct IoDeviceStatsTable {
    entries: AdmittedVec<IoDeviceStatEntry>,
    overflow: IoDeviceStatEntry,
}

impl IoDeviceStatsTable {
    const fn new() -> Self {
        Self {
            entries: AdmittedVec::new(HeapClass::Cgroup),
            overflow: IoDeviceStatEntry {
                dev: IoDeviceKey::WILDCARD,
                rbytes: 0,
                wbytes: 0,
                rios: 0,
                wios: 0,
                dbytes: 0,
                dios: 0,
            },
        }
    }
}

/// Maximum number of distinct synchronously stalled task PIDs tracked inline per
/// cgroup; additional concurrent stalled tasks spill into a bounded heap-admitted
/// overflow vector so identity is preserved beyond 16 tasks.
const IO_PSI_STALLED_TASK_CAP: usize = 4;
const IO_PSI_STALLED_OVERFLOW_CAP: usize = 256;

/// Global count of cgroups currently tracking an active IO PSI stall (fast-path
/// guard so task runnable transitions incur a single atomic load when 0).
static ANY_IO_PSI_STALL_ACTIVE: AtomicU32 = AtomicU32::new(0);

/// Interval-based IO PSI stall tracker per cgroup.
///
/// Separates synchronously blocked tasks (`stalled_tasks` + `overflow_tasks`,
/// deduplicated by PID) from parked asynchronous `io-wq` requests (`parked_async`).
/// Overlapping stalls advance `some_total` once per wall-clock interval, while
/// `full_total` advances ONLY when at least one task is synchronously stalled
/// AND no other attached task in the cgroup subtree is runnable.
#[derive(Debug)]
struct IoPsiStallTracker {
    stalled_tasks: [(u64, u32); IO_PSI_STALLED_TASK_CAP],
    stalled_task_len: usize,
    overflow_tasks: AdmittedVec<(u64, u32)>,
    stalled_anon_tasks: u32,
    parked_async: u32,
    last_update_ns: u64,
    /// Cached `full` classification for the currently open stall interval,
    /// updated on stall transitions and mid-interval runnable-state transitions.
    prev_is_full: bool,
    /// Set when full-pressure state requires task-context subtree reconciliation
    /// (e.g. initial sample contention, ring overflow, or untracked stall).
    full_state_dirty: bool,
    /// Elapsed stall nanoseconds already accounted into `some_total_ns` while
    /// `full_state_dirty` was true and full-pressure sampling could not resolve,
    /// pending reconciliation once task-context sampling succeeds.
    unresolved_full_ns: u64,
    /// Incrementally maintained count of other (non-stalled) effectively-runnable
    /// tasks in this subtree (`Some(0)` => `full` pressure). Maintained across
    /// `left_runnable` / `became_runnable` / migration transitions so complete
    /// `runnable -> blocked -> runnable` intervals never disappear between samples
    /// and softirq flushes stay strictly O(1) and allocation-free.
    known_other_runnable: Option<u32>,
    /// Monotonic per-tracker mutation epoch to reject stale out-of-lock samples.
    state_epoch: u64,
    /// Highest global PSI transition sequence number already applied to this tracker.
    last_applied_seq: u64,
    /// Last observed `PENDING_PSI_OVERFLOW_EPOCH` for durable ring-saturation recovery.
    last_overflow_epoch: u64,
}

impl Default for IoPsiStallTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for IoPsiStallTracker {
    fn drop(&mut self) {
        if self.has_any_stall() {
            let _ =
                ANY_IO_PSI_STALL_ACTIVE.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    Some(cur.saturating_sub(1))
                });
        }
    }
}

impl IoPsiStallTracker {
    const fn new() -> Self {
        Self {
            stalled_tasks: [(0, 0); IO_PSI_STALLED_TASK_CAP],
            stalled_task_len: 0,
            overflow_tasks: AdmittedVec::new(HeapClass::Cgroup),
            stalled_anon_tasks: 0,
            parked_async: 0,
            last_update_ns: 0,
            prev_is_full: false,
            full_state_dirty: false,
            unresolved_full_ns: 0,
            known_other_runnable: None,
            state_epoch: 0,
            last_applied_seq: 0,
            last_overflow_epoch: 0,
        }
    }

    #[inline]
    fn is_task_stalled(&self, pid: u64) -> bool {
        if pid == 0 {
            return false;
        }
        self.stalled_tasks[..self.stalled_task_len]
            .iter()
            .any(|&(p, _)| p == pid)
            || self
                .overflow_tasks
                .as_slice()
                .iter()
                .any(|&(p, _)| p == pid)
    }

    #[inline]
    fn has_untracked_stalled(&self) -> bool {
        self.stalled_anon_tasks > 0
    }

    #[inline]
    fn sync_overflow_epoch(&mut self) {
        let cur = PENDING_PSI_OVERFLOW_EPOCH.load(Ordering::Acquire);
        if cur != self.last_overflow_epoch {
            self.last_overflow_epoch = cur;
            self.state_epoch = self.state_epoch.wrapping_add(1);
            if self.has_sync_task_stall() {
                self.known_other_runnable = None;
                self.full_state_dirty = true;
            }
        }
    }

    #[inline]
    fn has_any_stall(&self) -> bool {
        self.stalled_task_len > 0
            || !self.overflow_tasks.is_empty()
            || self.stalled_anon_tasks > 0
            || self.parked_async > 0
    }

    #[inline]
    fn has_sync_task_stall(&self) -> bool {
        self.stalled_task_len > 0 || !self.overflow_tasks.is_empty() || self.stalled_anon_tasks > 0
    }

    fn snapshot_stalled_pids(
        &self,
    ) -> (
        [u64; IO_PSI_STALLED_TASK_CAP],
        usize,
        Option<AdmittedVec<u64>>,
        bool,
    ) {
        let mut inline = [0u64; IO_PSI_STALLED_TASK_CAP];
        let len = self.stalled_task_len;
        for i in 0..len {
            inline[i] = self.stalled_tasks[i].0;
        }
        let overflow = if self.overflow_tasks.is_empty() {
            None
        } else {
            let mut v = AdmittedVec::new(HeapClass::Cgroup);
            if v.try_reserve_exact(self.overflow_tasks.len()).is_ok() {
                for &(p, _) in self.overflow_tasks.as_slice() {
                    let _ = v.try_push(p);
                }
                Some(v)
            } else {
                None
            }
        };
        let has_untracked =
            self.stalled_anon_tasks > 0 || (!self.overflow_tasks.is_empty() && overflow.is_none());
        (inline, len, overflow, has_untracked)
    }

    fn add_task(&mut self, pid: Option<u64>) {
        if let Some(p) = pid.filter(|&v| v != 0) {
            for slot in &mut self.stalled_tasks[..self.stalled_task_len] {
                if slot.0 == p {
                    slot.1 = slot.1.saturating_add(1);
                    return;
                }
            }
            for slot in self.overflow_tasks.as_mut_slice().iter_mut() {
                if slot.0 == p {
                    slot.1 = slot.1.saturating_add(1);
                    return;
                }
            }
            if self.stalled_task_len < IO_PSI_STALLED_TASK_CAP {
                self.stalled_tasks[self.stalled_task_len] = (p, 1);
                self.stalled_task_len += 1;
                return;
            }
            if self.overflow_tasks.len() < IO_PSI_STALLED_OVERFLOW_CAP
                && self.overflow_tasks.try_push((p, 1)).is_ok()
            {
                return;
            }
        }
        self.stalled_anon_tasks = self.stalled_anon_tasks.saturating_add(1);
    }

    fn remove_task(&mut self, pid: Option<u64>) {
        if let Some(p) = pid.filter(|&v| v != 0) {
            for idx in 0..self.stalled_task_len {
                if self.stalled_tasks[idx].0 == p {
                    if self.stalled_tasks[idx].1 > 1 {
                        self.stalled_tasks[idx].1 -= 1;
                    } else {
                        self.stalled_task_len -= 1;
                        self.stalled_tasks[idx] = self.stalled_tasks[self.stalled_task_len];
                        self.stalled_tasks[self.stalled_task_len] = (0, 0);
                        if let Some(promoted) = self.overflow_tasks.pop() {
                            self.stalled_tasks[self.stalled_task_len] = promoted;
                            self.stalled_task_len += 1;
                        }
                    }
                    return;
                }
            }
            if let Some(pos) = self
                .overflow_tasks
                .as_slice()
                .iter()
                .position(|&(tp, _)| tp == p)
            {
                if self.overflow_tasks.as_slice()[pos].1 > 1 {
                    self.overflow_tasks.as_mut_slice()[pos].1 -= 1;
                } else {
                    let _ = self.overflow_tasks.remove(pos);
                }
                return;
            }
        }
        self.stalled_anon_tasks = self.stalled_anon_tasks.saturating_sub(1);
    }
}

/// Per-cgroup coalesced PSI runnable-transition summary used whenever the
/// 64-slot global deferred ring saturates, preserving exact full-pressure
/// durations across arbitrary bursts of alternating departures and arrivals
/// without dynamic allocation or blocking locks.
///
/// Lock order: strict leaf lock (`io_psi_tracker -> psi_overflow`), acquired
/// only via `try_lock()` in IRQ/enqueue paths.
const PSI_OVERFLOW_HIST_LEVELS: usize = 8;

#[derive(Debug, Clone, Copy)]
struct PsiOverflowSummary {
    active: bool,
    out_of_order: bool,
    cur_delta: i32,
    first_ts_ns: u64,
    last_ts_ns: u64,
    first_seq: u64,
    last_seq: u64,
    /// `time_at_le_neg[r]` accumulates nanoseconds spent while `cur_delta <= -(r as i32)`,
    /// i.e. exact `full` duration during the overflow burst when `r` non-stalled
    /// siblings were runnable immediately prior to the first overflow event.
    time_at_le_neg: [u64; PSI_OVERFLOW_HIST_LEVELS],
}

impl PsiOverflowSummary {
    const fn new() -> Self {
        Self {
            active: false,
            out_of_order: false,
            cur_delta: 0,
            first_ts_ns: 0,
            last_ts_ns: 0,
            first_seq: 0,
            last_seq: 0,
            time_at_le_neg: [0; PSI_OVERFLOW_HIST_LEVELS],
        }
    }

    fn record(&mut self, became_runnable: bool, seq: u64, now_ns: u64) {
        let step = if became_runnable { 1 } else { -1 };
        if !self.active {
            self.active = true;
            self.out_of_order = false;
            self.cur_delta = step;
            self.first_ts_ns = now_ns;
            self.last_ts_ns = now_ns;
            self.first_seq = seq;
            self.last_seq = seq;
            self.time_at_le_neg = [0; PSI_OVERFLOW_HIST_LEVELS];
            return;
        }
        if now_ns < self.last_ts_ns || (seq != 0 && seq < self.last_seq) {
            self.out_of_order = true;
        }
        let dt = now_ns.saturating_sub(self.last_ts_ns);
        if dt > 0 {
            for r in 0..PSI_OVERFLOW_HIST_LEVELS {
                if self.cur_delta <= -(r as i32) {
                    self.time_at_le_neg[r] = self.time_at_le_neg[r].saturating_add(dt);
                }
            }
        }
        self.last_ts_ns = self.last_ts_ns.max(now_ns);
        self.last_seq = self.last_seq.max(seq);
        self.cur_delta = self.cur_delta.saturating_add(step);
    }

    fn take(&mut self) -> Self {
        let out = *self;
        *self = Self::new();
        out
    }
}

/// Lock-free statistics for a cgroup node.
///
/// Uses atomic operations to allow updates from interrupt context
/// and non-preemptible scheduler paths without taking locks.
#[derive(Debug)]
pub struct CgroupStats {
    /// Cumulative CPU time consumed in nanoseconds.
    pub cpu_time_ns: AtomicU64,

    /// Current memory usage in bytes (updated by memory controller).
    pub memory_current: AtomicU64,

    /// Number of times memory.low protection was breached under reclaim/OOM pressure.
    pub memory_events_low: AtomicU64,

    /// Number of times memory.high was exceeded.
    pub memory_events_high: AtomicU64,

    /// Number of times memory.max was hit (OOM events).
    pub memory_events_max: AtomicU64,

    /// Number of times a process in this cgroup was killed by the OOM killer.
    pub memory_events_oom_kill: AtomicU64,

    /// Current number of attached tasks.
    pub pids_current: AtomicU64,

    /// Number of times pids.max was hit (fork failures).
    pub pids_events_max: AtomicU32,

    // IO controller statistics
    /// Total bytes read via block I/O.
    pub io_read_bytes: AtomicU64,
    /// Total bytes written via block I/O.
    pub io_write_bytes: AtomicU64,
    /// Total read I/O operations completed.
    pub io_read_ios: AtomicU64,
    /// Total write I/O operations completed.
    pub io_write_ios: AtomicU64,
    /// Total bytes discarded via block discard operations (`dbytes`).
    pub io_discard_bytes: AtomicU64,
    /// Total discard I/O operations completed (`dios`).
    pub io_discard_ios: AtomicU64,
    /// Number of times I/O was throttled due to io.max limit.
    pub io_throttle_events: AtomicU64,
    /// Bounded per-device `io.stat` counters + lossless overflow accumulator.
    io_dev_stats: Mutex<IoDeviceStatsTable>,

    /// Current number of open file descriptors charged to this cgroup.
    pub fds_current: AtomicU64,
    /// Number of times fds.max was hit (EMFILE / fork-EAGAIN events).
    pub fds_events_max: AtomicU32,
    /// Current number of ephemeral ports charged to this cgroup.
    pub ports_current: AtomicU64,
    /// Number of times ports.max was hit.
    pub ports_events_max: AtomicU32,
    /// Number of live FD charges KEYED to this cgroup id —
    /// controller-INDEPENDENT (incremented at the charge ORIGIN even when
    /// this node has the FILES controller disabled and the display counter
    /// `fds_current` therefore stays 0). The `delete_cgroup` gate samples
    /// THIS, not the display counter: the charge walkers push display
    /// counters only to controller-bearing nodes while the stored uncharge
    /// key is the bare origin id, so a FILES-disabled leaf could be deleted
    /// with live ancestor charges keyed to it — the later uncharge then found
    /// no node and silently stranded the ancestors (the R170-2 leak class).
    /// NOT exposed in cgroupfs / the stats snapshot (display semantics are
    /// byte-identical to pre-R170-2). Mutated ONLY by
    /// `try_charge_fds`/`uncharge_fds` (and their migrate composition), so it
    /// cannot drift against a separate mirror (FA-04 inapplicable); a
    /// double-uncharge saturates DOWNWARD → the gate goes transiently
    /// lenient, never permanently blocked.
    pub fds_pinned: AtomicU64,
    /// Number of live ephemeral-port charges KEYED to this cgroup
    /// id — controller-independent twin of `fds_pinned` for the NET family
    /// (see its doc). This is the LIVE R170-2 instance: `PortBinding.
    /// charged_cgroup` stores the bare leaf id while a NET-disabled leaf's
    /// `ports_current` is permanently 0.
    pub ports_pinned: AtomicU64,
    /// Number of live MEMORY charges (in bytes) KEYED to this
    /// cgroup id — controller-INDEPENDENT origin pin (twin of `fds_pinned`/
    /// `ports_pinned`). Incremented at the charge ORIGIN by every
    /// `try_charge_memory`/`charge_memory_forced` and decremented by every
    /// `uncharge_memory`, REGARDLESS of this node's MEMORY controller bit — so a
    /// MEMORY-disabled leaf whose display counter `memory_current` is permanently
    /// 0 still records its live keyed charges here. Pinning EVERY mutation inside
    /// the three primitives (not just the fork lump) makes the pin telescope on
    /// SUM equality (Σpin == Σunpin), defeating the historical FA-04 objection
    /// recorded at the delete-gate (which assumed a naive fork-only pin).
    ///
    /// NOT exposed in cgroupfs / the stats snapshot (display semantics stay
    /// byte-identical, exactly like `fds_pinned`/`ports_pinned`).
    ///
    /// The `delete_cgroup` resource gate NOW samples THIS field
    /// (origin-keyed, controller-independent — exactly like `fds_pinned`/
    /// `ports_pinned`), NOT the display counter `memory_current`. HARD
    /// `memory.max` enforcement still rides `memory_current`; `mem_pinned` is the
    /// delete-gate witness only (display / cgroupfs stay byte-identical). The flip
    /// was justified by the telescoping proof in `run_cgroup_pt_kmem_self_test`
    /// (Σpin == Σunpin with `MEM_UNPIN_UNDERFLOW == 0` across every matched
    /// charge/uncharge sequence) — see `run_cgroup_mem_pinned_delete_gate_self_test`
    /// for the gate behavior itself.
    ///
    /// SATURATION CAVEAT (M2-1 SLICE-2, lens "SATURATING-UNPIN-MASKING"):
    /// unpin is `saturating_sub`, so `mem_pinned == 0` is NECESSARY but NOT
    /// SUFFICIENT to prove reconciliation — it is satisfied by BOTH a true
    /// telescope (Σpin == Σunpin) AND an over-uncharge bug (Σunpin > Σpin), whose
    /// surplus the floor silently absorbs. Saturation is the SAFE (transiently
    /// LENIENT / never-permanently-blocked) direction for the gate, so it stays
    /// in production; but to make `mem_pinned == 0` a SOUND witness the
    /// debug-only `MEM_UNPIN_UNDERFLOW` tripwire (see `unpin_origin_mem`) fires
    /// whenever an unpin's pre-value `< n`. The SLICE-3 gate flip (DONE) was
    /// gated on the self-test asserting that tripwire stayed 0 across every
    /// MATCHED charge/uncharge sequence — NOT merely on observing
    /// `mem_pinned == 0`.
    pub mem_pinned: AtomicU64,
    /// Current bytes of VFS directory-enumeration memory charged to this cgroup.
    pub vfs_dir_current: AtomicU64,
    /// Current bytes of kernel memory charged to this cgroup (observability;
    /// hard enforcement remains via `memory_current`).
    pub kmem_current: AtomicU64,
    /// Peak memory usage watermark in bytes (`memory.peak`).
    pub memory_peak: AtomicU64,
    /// Peak attached task count watermark (`pids.peak`).
    pub pids_peak: AtomicU64,
    /// Per-cgroup Pressure Stall Information (`cpu.pressure`, `memory.pressure`, `io.pressure`).
    pub psi: CgroupPsi,
}

impl CgroupStats {
    /// Creates a new zeroed statistics block.
    pub const fn new() -> Self {
        Self {
            cpu_time_ns: AtomicU64::new(0),
            memory_current: AtomicU64::new(0),
            memory_events_low: AtomicU64::new(0),
            memory_events_high: AtomicU64::new(0),
            memory_events_max: AtomicU64::new(0),
            memory_events_oom_kill: AtomicU64::new(0),
            pids_current: AtomicU64::new(0),
            pids_events_max: AtomicU32::new(0),
            io_read_bytes: AtomicU64::new(0),
            io_write_bytes: AtomicU64::new(0),
            io_read_ios: AtomicU64::new(0),
            io_write_ios: AtomicU64::new(0),
            io_discard_bytes: AtomicU64::new(0),
            io_discard_ios: AtomicU64::new(0),
            io_throttle_events: AtomicU64::new(0),
            io_dev_stats: Mutex::new(IoDeviceStatsTable::new()),
            // J2-7/8/9/10: per-cgroup FD / port / VFS-dir / kmem counters.
            fds_current: AtomicU64::new(0),
            fds_events_max: AtomicU32::new(0),
            ports_current: AtomicU64::new(0),
            ports_events_max: AtomicU32::new(0),
            // origin-keyed pinned counters (delete-gate, not display).
            fds_pinned: AtomicU64::new(0),
            ports_pinned: AtomicU64::new(0),
            // origin-keyed MEMORY pin (delete-gate, not display).
            mem_pinned: AtomicU64::new(0),
            vfs_dir_current: AtomicU64::new(0),
            kmem_current: AtomicU64::new(0),
            memory_peak: AtomicU64::new(0),
            pids_peak: AtomicU64::new(0),
            psi: CgroupPsi::new(),
        }
    }

    /// Produces a consistent point-in-time snapshot of all counters.
    pub fn snapshot(&self) -> CgroupStatsSnapshot {
        let mem_cur = self.memory_current.load(Ordering::Relaxed);
        let mem_peak = self.memory_peak.load(Ordering::Relaxed).max(mem_cur);
        let pids_cur = self.pids_current.load(Ordering::Relaxed);
        let pids_peak = self.pids_peak.load(Ordering::Relaxed).max(pids_cur);
        CgroupStatsSnapshot {
            cpu_time_ns: self.cpu_time_ns.load(Ordering::Relaxed),
            memory_current: mem_cur,
            memory_peak: mem_peak,
            memory_events_low: self.memory_events_low.load(Ordering::Relaxed),
            memory_events_high: self.memory_events_high.load(Ordering::Relaxed),
            memory_events_max: self.memory_events_max.load(Ordering::Relaxed),
            memory_events_oom_kill: self.memory_events_oom_kill.load(Ordering::Relaxed),
            pids_current: pids_cur,
            pids_peak,
            pids_events_max: self.pids_events_max.load(Ordering::Relaxed),
            io_read_bytes: self.io_read_bytes.load(Ordering::Relaxed),
            io_write_bytes: self.io_write_bytes.load(Ordering::Relaxed),
            io_read_ios: self.io_read_ios.load(Ordering::Relaxed),
            io_write_ios: self.io_write_ios.load(Ordering::Relaxed),
            io_throttle_events: self.io_throttle_events.load(Ordering::Relaxed),
            fds_current: self.fds_current.load(Ordering::Relaxed),
            fds_events_max: self.fds_events_max.load(Ordering::Relaxed),
            ports_current: self.ports_current.load(Ordering::Relaxed),
            ports_events_max: self.ports_events_max.load(Ordering::Relaxed),
            vfs_dir_current: self.vfs_dir_current.load(Ordering::Relaxed),
            kmem_current: self.kmem_current.load(Ordering::Relaxed),
            cpu_nr_periods: 0,
            cpu_nr_throttled: 0,
            cpu_throttled_ns: 0,
        }
    }

    /// Update `memory.peak` watermark atomically whenever `memory_current` rises.
    #[inline]
    pub fn update_memory_peak(&self, new_bytes: u64) {
        self.memory_peak.fetch_max(new_bytes, Ordering::AcqRel);
    }

    /// Update `pids.peak` watermark atomically after a full attach/migrate commit.
    #[inline]
    pub fn update_pids_peak(&self, new_pids: u64) {
        self.pids_peak.fetch_max(new_pids, Ordering::AcqRel);
    }

    /// Reset `memory.peak` to current `memory_current` (Linux 6.12 reset-on-write)
    /// without clobbering a concurrent peak rise via compare-exchange + floor repair.
    #[inline]
    pub fn reset_memory_peak(&self) {
        let cur = self.memory_current.load(Ordering::Acquire);
        let prev_peak = self.memory_peak.load(Ordering::Acquire);
        if prev_peak > cur {
            let _ = self.memory_peak.compare_exchange(
                prev_peak,
                cur,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
        let after = self.memory_current.load(Ordering::Acquire);
        self.memory_peak.fetch_max(after, Ordering::AcqRel);
    }

    /// Reset `pids.peak` to current `pids_current` (Linux 6.12 reset-on-write)
    /// without clobbering a concurrent peak rise via compare-exchange + floor repair.
    #[inline]
    pub fn reset_pids_peak(&self) {
        let cur = self.pids_current.load(Ordering::Acquire);
        let prev_peak = self.pids_peak.load(Ordering::Acquire);
        if prev_peak > cur {
            let _ = self.pids_peak.compare_exchange(
                prev_peak,
                cur,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
        let after = self.pids_current.load(Ordering::Acquire);
        self.pids_peak.fetch_max(after, Ordering::AcqRel);
    }

    /// Records additional CPU time consumed by this cgroup.
    #[inline]
    pub fn add_cpu_time(&self, delta_ns: u64) {
        self.cpu_time_ns.fetch_add(delta_ns, Ordering::Relaxed);
    }

    // Removed set_memory_current() which used bare store().
    // Memory accounting is now exclusively through try_charge_memory()/uncharge_memory()
    // to prevent CAS overwrites. Use get_memory_current() for read-only access.

    /// Returns current memory usage (read-only snapshot).
    ///
    /// # R77-2 FIX
    ///
    /// This replaces the old `set_memory_current()` which used bare `store()`
    /// and could overwrite in-flight CAS updates from `try_charge_memory()`.
    /// Memory accounting should only be modified through:
    /// - `try_charge_memory()` for allocations (atomic CAS)
    /// - `uncharge_memory()` for deallocations (atomic fetch_update)
    #[inline]
    pub fn get_memory_current(&self) -> u64 {
        self.memory_current.load(Ordering::Relaxed)
    }

    /// Records a memory.low breach event.
    #[inline]
    pub fn record_memory_low(&self) {
        self.memory_events_low.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
    }

    /// Records a memory.high exceeded event (PSI propagated hierarchically by caller).
    #[inline]
    pub fn record_memory_high(&self) {
        self.memory_events_high.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
    }

    /// Records a memory.max (OOM) event (PSI propagated hierarchically by caller).
    #[inline]
    pub fn record_memory_max(&self) {
        self.memory_events_max.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
    }

    /// Records an OOM kill event in this cgroup.
    #[inline]
    pub fn record_memory_oom_kill(&self) {
        self.memory_events_oom_kill.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
    }

    /// Increments the attached task count and updates `pids.peak`.
    #[inline]
    fn increment_pids(&self) {
        let prev = self.pids_current.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
        self.pids_peak
            .fetch_max(prev.saturating_add(1), Ordering::Relaxed);
    }

    /// Decrements the attached task count (saturating at zero).
    ///
    /// # R110-1 FIX: Saturating decrement via `fetch_update`
    ///
    /// Bare `fetch_sub(1)` could wrap `pids_current` to `u64::MAX` if called
    /// when the counter is already 0 (double-exit race, cgroup migration during
    /// exit).  This matches the `uncharge_memory` pattern used elsewhere.
    #[inline]
    fn decrement_pids(&self) {
        let _ = self
            .pids_current
            .fetch_update(Ordering::SeqCst, Ordering::Relaxed, |current| {
                Some(current.saturating_sub(1))
            });
    }

    /// Records a pids.max exceeded event.
    #[inline]
    fn record_pids_max_event(&self) {
        self.pids_events_max.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
    }

    /// Decrements the FD count (saturating at zero), mirroring
    /// `decrement_pids` so a double-uncharge / migration race can never
    /// wrap `fds_current` to `u64::MAX`.
    #[inline]
    fn decrement_fds(&self, n: u64) {
        let _ = self
            .fds_current
            .fetch_update(Ordering::SeqCst, Ordering::Relaxed, |current| {
                Some(current.saturating_sub(n))
            });
    }

    /// Records an fds.max exceeded event.
    #[inline]
    fn record_fds_max_event(&self) {
        self.fds_events_max.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
    }

    /// Decrements the ephemeral-port count (saturating at zero), mirroring
    /// `decrement_fds` so a double-uncharge / teardown race (the deferred-uncharge
    /// queue can fold the same charge twice if a remove and a reaper both observe
    /// the entry) can never wrap `ports_current` to `u64::MAX`.
    #[inline]
    fn decrement_ports(&self, n: u64) {
        let _ = self
            .ports_current
            .fetch_update(Ordering::SeqCst, Ordering::Relaxed, |current| {
                Some(current.saturating_sub(n))
            });
    }

    /// pin/unpin `n` origin-keyed charges of the given family on THIS
    /// node (controller-independent; saturating on unpin — see the field docs).
    #[inline]
    fn pin_origin(&self, pinned: &AtomicU64, n: u64) {
        let _ = pinned.fetch_update(Ordering::SeqCst, Ordering::Relaxed, |current| {
            Some(current.saturating_add(n))
        });
    }

    /// Saturating unpin (see `pin_origin`).
    #[inline]
    fn unpin_origin(&self, pinned: &AtomicU64, n: u64) {
        let _ = pinned.fetch_update(Ordering::SeqCst, Ordering::Relaxed, |current| {
            Some(current.saturating_sub(n))
        });
    }

    /// Saturating unpin for the MEMORY family with an over-uncharge
    /// TRIPWIRE. Production behavior is IDENTICAL to `unpin_origin` (saturating —
    /// the safe, transiently-lenient direction the delete-gate relies on), but in
    /// addition it observes — in the SAME atomic CAS as the subtract — whether the
    /// pre-value was `< n` (i.e. the saturating floor actually clamped, silently
    /// absorbing `n - pre` bytes of unpin). When it did, `MEM_UNPIN_UNDERFLOW` is
    /// incremented by the clamped surplus.
    ///
    /// WHY a dedicated MEMORY wrapper (not a generic tripwire in `unpin_origin`):
    /// for the fds/ports families a saturating over-uncharge IS the documented,
    /// accepted leniency direction and would trip spuriously. The MEMORY pin is
    /// the one whose `== 0` value is the SLICE-3 delete-gate
    /// witness, and under saturation `mem_pinned == 0` is satisfiable by BOTH a
    /// true telescope (Σpin == Σunpin) AND an over-uncharge bug (Σunpin > Σpin).
    /// This tripwire is what distinguishes the two: across any MATCHED
    /// charge/uncharge sequence it MUST stay 0; a nonzero value is an accounting
    /// regression (e.g. a future double-uncharge) that `mem_pinned == 0` alone
    /// would mask. It does NOT change the production floor — saturation still
    /// protects against permanent un-deletability (FA-04).
    #[inline]
    fn unpin_origin_mem(&self, n: u64) {
        let res = self
            .mem_pinned
            .fetch_update(Ordering::SeqCst, Ordering::Relaxed, |current| {
                Some(current.saturating_sub(n))
            });
        if let Ok(pre) = res {
            if pre < n {
                // The subtract clamped at 0: `n - pre` bytes of unpin had no live
                // pin to cancel ⇒ over-uncharge. Record the absorbed surplus so a
                // matched-sequence self-test can prove Σunpin == Σpin (tripwire 0)
                // rather than merely Σunpin >= Σpin (mem_pinned floored to 0).
                MEM_UNPIN_UNDERFLOW.fetch_add(n - pre, Ordering::Relaxed); // lint-fetch-add: allow (debug tripwire)
            }
        }
    }

    /// Records a ports.max exceeded event.
    #[inline]
    fn record_ports_max_event(&self) {
        self.ports_events_max.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
    }
}

/// Isolated production pids accounting for hosted state-machine/concurrency tests.
#[cfg(feature = "host_harness")]
pub struct HostedPidAdmission(CgroupStats);
#[cfg(feature = "host_harness")]
impl HostedPidAdmission {
    pub fn new(initial: u64) -> Self {
        let stats = CgroupStats::new();
        stats.pids_current.store(initial, Ordering::SeqCst);
        Self(stats)
    }
    pub fn admit(&self, limit: Option<u64>) -> bool {
        if let Ok(new_count) = try_increment_pids(&self.0, limit) {
            self.0.update_pids_peak(new_count);
            true
        } else {
            false
        }
    }
    pub fn release(&self) {
        self.0.decrement_pids();
    }
    pub fn count(&self) -> u64 {
        self.0.pids_current.load(Ordering::SeqCst)
    }
}

fn try_increment_pids(stats: &CgroupStats, limit: Option<u64>) -> Result<u64, ()> {
    stats
        .pids_current
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |current| {
            let next = current.checked_add(1)?;
            if limit.is_some_and(|maximum| next > maximum) {
                None
            } else {
                Some(next)
            }
        })
        .map(|prev| prev.saturating_add(1))
        .map_err(|_| ())
}

/// Point-in-time copy of `CgroupStats`.
///
/// This is returned by `CgroupNode::get_stats()` for safe reading
/// without holding any locks.
#[derive(Debug, Clone, Copy)]
pub struct CgroupStatsSnapshot {
    pub cpu_time_ns: u64,
    pub memory_current: u64,
    pub memory_peak: u64,
    pub memory_events_low: u64,
    pub memory_events_high: u64,
    pub memory_events_max: u64,
    pub memory_events_oom_kill: u64,
    pub pids_current: u64,
    pub pids_peak: u64,
    pub pids_events_max: u32,
    pub io_read_bytes: u64,
    pub io_write_bytes: u64,
    pub io_read_ios: u64,
    pub io_write_ios: u64,
    pub io_throttle_events: u64,
    pub fds_current: u64,
    pub fds_events_max: u32,
    pub ports_current: u64,
    pub ports_events_max: u32,
    pub vfs_dir_current: u64,
    pub kmem_current: u64,
    pub cpu_nr_periods: u64,
    pub cpu_nr_throttled: u64,
    pub cpu_throttled_ns: u64,
}

// ============================================================================
// CPU Quota Tracking (cpu.max enforcement)
// ============================================================================

/// Per-cgroup CPU quota state for cpu.max enforcement.
///
/// Tracks per-period CPU usage and throttle state using lock-free atomics.
/// The quota is enforced by the scheduler: when usage exceeds max within a
/// period, the cgroup is throttled until the next period.
///
/// # Fields
///
/// * `period_start_ns` - Start time of the current accounting period
/// * `period_usage_ns` - Accumulated CPU time used in the current period
/// * `throttled_until_ns` - End of throttle window (0 = not throttled)
/// * `throttle_events` - Counter of throttle events for statistics
/// * `refreshing` - R110-2 FIX: Lock that serializes window refresh with charging
/// Per-CPU lock-free earliest pending CPU-quota throttle expiry timestamp (ns).
///
/// `0` means no throttle wakeup is currently armed on that CPU. Per-CPU slots
/// avoid cross-CPU cache-line contention and ensure one CPU's timer tick never
/// consumes another CPU's throttle-replenishment wakeup on SMP.
static THROTTLE_EXPIRY_TRACKERS: [crate::sched_policy::PerCpuDeadlineTracker; cpu_local::MAX_CPUS] =
    [const { crate::sched_policy::PerCpuDeadlineTracker::new() }; cpu_local::MAX_CPUS];

/// Arm the per-CPU cgroup throttle replenishment tracker on `cpu` for `until_ns`.
#[inline]
pub fn note_throttle_expiry_on_cpu(cpu: usize, until_ns: u64) {
    // Ignore sentinel values: 0 = unthrottled, u64::MAX = frozen-only (woken explicitly on thaw).
    if until_ns == 0 || until_ns == u64::MAX || cpu >= cpu_local::MAX_CPUS {
        return;
    }
    THROTTLE_EXPIRY_TRACKERS[cpu].note(until_ns);
}

#[inline]
fn note_throttle_expiry(until_ns: u64) {
    note_throttle_expiry_on_cpu(cpu_local::current_cpu_id(), until_ns);
}

/// Snapshot the throttle overflow epoch for `cpu` before a full ready-queue scan.
#[inline]
pub fn begin_throttle_full_scan(cpu: usize) -> u64 {
    if cpu >= cpu_local::MAX_CPUS {
        return 0;
    }
    THROTTLE_EXPIRY_TRACKERS[cpu].begin_full_scan()
}

/// Clear `cpu`'s throttle overflow fallback after a complete ready-queue scan.
#[inline]
pub fn finish_throttle_full_scan(cpu: usize, start_epoch: u64) {
    if cpu >= cpu_local::MAX_CPUS {
        return;
    }
    THROTTLE_EXPIRY_TRACKERS[cpu].finish_full_scan(start_epoch);
}

/// Lock-free timer-tick poll returning `true` when any tracked cgroup CPU-quota
/// throttle window on the current CPU has elapsed (or overflow fallback is active).
#[inline]
pub fn poll_throttle_replenishment(now_ns: u64) -> bool {
    let cpu = cpu_local::current_cpu_id();
    if cpu >= cpu_local::MAX_CPUS {
        return false;
    }
    THROTTLE_EXPIRY_TRACKERS[cpu].poll(now_ns)
}

/// Query the earliest pending cgroup CPU-quota throttle replenishment deadline
/// (in monotonic ns) on `cpu` for tickless `NO_HZ_IDLE` planning (`Some(0)`
/// indicates overflow fallback -> cap to 1 ms).
#[inline]
pub fn earliest_throttle_expiry_ns(cpu: usize) -> Option<u64> {
    if cpu >= cpu_local::MAX_CPUS {
        return None;
    }
    THROTTLE_EXPIRY_TRACKERS[cpu].earliest()
}

#[derive(Debug)]
struct CpuQuotaInner {
    /// Whether `period_start_ns` has been initialized for at least one window.
    period_started: bool,
    /// Start of the current quota period in nanoseconds since boot.
    period_start_ns: u64,
    /// CPU time consumed in the current period.
    period_usage_ns: u64,
    /// If non-zero, the cgroup is throttled until this timestamp (ns).
    throttled_until_ns: u64,
    /// Timestamp (ns) when throttling started in the current period (0 if not throttled).
    throttled_start_ns: u64,
    /// Deduplicates `nr_throttled` to at most one increment per quota period.
    throttled_in_period: bool,
    /// Number of times this cgroup has been throttled (per-charge counter).
    throttle_events: u64,
    /// Number of completed quota periods observed for `cpu.stat` (`nr_periods`).
    nr_periods: u64,
    /// Number of periods in which quota was exceeded (`nr_throttled`, once per period).
    nr_throttled: u64,
    /// Cumulative nanoseconds spent throttled across completed periods.
    throttled_ns: u64,
    /// Authoritative configured quota (`None` = unlimited), synchronized under `inner`
    /// from `set_limit` so concurrent `charge_cpu_quota` cannot re-arm a cleared quota.
    configured_max_ns: Option<u64>,
    /// Authoritative configured period in nanoseconds.
    configured_period_ns: u64,
    /// Set by `clear_on_delete()` under `self.inner.lock()` so a concurrent
    /// `apply_limit()` holding an existing `CgroupArc` can never re-register
    /// this deleted cgroup in `ACTIVE_CPU_QUOTA_COUNT`.
    deleted: bool,
}

impl CpuQuotaInner {
    const fn new() -> Self {
        Self {
            period_started: false,
            period_start_ns: 0,
            period_usage_ns: 0,
            throttled_until_ns: 0,
            throttled_start_ns: 0,
            throttled_in_period: false,
            throttle_events: 0,
            nr_periods: 0,
            nr_throttled: 0,
            throttled_ns: 0,
            configured_max_ns: None,
            configured_period_ns: 100_000_000,
            deleted: false,
        }
    }

    #[inline]
    fn finalize_throttle_segment(&mut self, end_ns: u64) {
        if self.throttled_start_ns != 0 {
            let cap = if self.throttled_until_ns != 0 {
                end_ns.min(self.throttled_until_ns)
            } else {
                end_ns
            };
            let delta = cap.saturating_sub(self.throttled_start_ns);
            if delta > 0 {
                self.throttled_ns = self.throttled_ns.saturating_add(delta);
            }
            self.throttled_start_ns = 0;
        }
        self.throttled_until_ns = 0;
    }

    #[inline]
    fn refresh_window_locked(&mut self, now_ns: u64, period_ns: u64) {
        let eff_period = period_ns.max(1);
        if !self.period_started {
            self.period_started = true;
            self.period_start_ns = now_ns;
            self.period_usage_ns = 0;
            self.throttled_until_ns = 0;
            self.throttled_start_ns = 0;
            self.throttled_in_period = false;
            return;
        }
        let period_elapsed = now_ns.saturating_sub(self.period_start_ns) >= eff_period;
        let throttle_expired = self.throttled_until_ns != 0 && now_ns >= self.throttled_until_ns;
        if !period_elapsed && !throttle_expired {
            return;
        }
        self.nr_periods = self.nr_periods.saturating_add(1);
        self.finalize_throttle_segment(now_ns);
        self.period_usage_ns = 0;
        self.throttled_in_period = false;
        self.period_start_ns = now_ns;
    }

    #[inline]
    fn record_throttle_locked(&mut self, now_ns: u64, until_ns: u64) {
        self.throttled_until_ns = until_ns;
        self.throttle_events = self.throttle_events.saturating_add(1);
        if !self.throttled_in_period {
            self.throttled_in_period = true;
            self.nr_throttled = self.nr_throttled.saturating_add(1);
        }
        if self.throttled_start_ns == 0 {
            self.throttled_start_ns = now_ns.max(self.period_start_ns);
        }
    }
}

#[derive(Debug)]
struct CpuQuotaState {
    /// Leaf mutex serializing all quota window transitions, charges, limit
    /// updates, and `cpu.stat` reads. Always acquired with IRQs disabled (or
    /// via `try_lock()` in IRQ/scheduler context); never nests any other lock.
    inner: Mutex<CpuQuotaInner>,
    /// Lock-free mirror of `inner.configured_max_ns.is_some()` so unlimited
    /// nodes skip both `limits.try_lock()` and `inner.try_lock()` on hot paths.
    has_finite_limit: AtomicBool,
    /// Lock-free mirror of `inner.throttled_until_ns` for lock-free scheduler probes.
    cached_throttled_until_ns: AtomicU64,
}

impl Drop for CpuQuotaState {
    fn drop(&mut self) {
        if self.has_finite_limit.swap(false, Ordering::AcqRel) {
            let _ = ACTIVE_CPU_QUOTA_COUNT.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |v| {
                Some(v.saturating_sub(1))
            });
        }
    }
}

#[inline]
fn with_quota_irq_lock<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(f)
    }
    #[cfg(not(target_os = "none"))]
    {
        f()
    }
}

impl CpuQuotaState {
    /// Creates a new quota state with all fields zeroed.
    const fn new() -> Self {
        Self {
            inner: Mutex::new(CpuQuotaInner::new()),
            has_finite_limit: AtomicBool::new(false),
            cached_throttled_until_ns: AtomicU64::new(0),
        }
    }

    #[inline]
    fn has_finite_limit(&self) -> bool {
        self.has_finite_limit.load(Ordering::Acquire)
    }

    /// Clear any active quota registration on cgroup deletion, finalizing any
    /// in-progress throttle interval inside `self.inner.lock()` with a fresh
    /// timestamp so concurrent `cpu.stat` readers never observe `throttled_usec`
    /// decrease.
    fn clear_on_delete(&self) {
        with_quota_irq_lock(|| {
            let mut inner = self.inner.lock();
            let now_ns = crate::get_ticks().saturating_mul(1_000_000);
            inner.deleted = true;
            inner.configured_max_ns = None;
            if inner.period_started {
                inner.nr_periods = inner.nr_periods.saturating_add(1);
                inner.period_started = false;
            }
            inner.period_start_ns = 0;
            inner.period_usage_ns = 0;
            inner.finalize_throttle_segment(now_ns);
            inner.throttled_in_period = false;
            self.cached_throttled_until_ns.store(0, Ordering::Release);
            if self.has_finite_limit.swap(false, Ordering::AcqRel) {
                let _ =
                    ACTIVE_CPU_QUOTA_COUNT.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |v| {
                        Some(v.saturating_sub(1))
                    });
            }
        });
    }

    /// Synchronize configured `(max_us, period_us)` from `set_limit` under IRQ-off
    /// leaf lock. Samples `now_ns` strictly inside `self.inner.lock()` so
    /// concurrent `cpu.stat` readers never observe a later timestamp than a
    /// subsequent window refresh/finalization. Returns `true` if an active
    /// throttle was cleared or moved earlier so the caller can kick parked CPUs
    /// after dropping `limits`.
    fn apply_limit(&self, max_us: u64, period_us: u64) -> bool {
        with_quota_irq_lock(|| {
            let mut inner = self.inner.lock();
            if inner.deleted {
                return false;
            }
            let now_ns = crate::get_ticks().saturating_mul(1_000_000);
            let old_period_ns = inner.configured_period_ns;
            let new_period_ns = period_us.saturating_mul(1_000).max(1);
            if max_us == u64::MAX {
                inner.configured_period_ns = new_period_ns;
                inner.configured_max_ns = None;
                if inner.period_started {
                    inner.nr_periods = inner.nr_periods.saturating_add(1);
                    inner.period_started = false;
                }
                inner.period_start_ns = 0;
                inner.period_usage_ns = 0;
                let was_throttled = inner.throttled_until_ns != 0;
                inner.finalize_throttle_segment(now_ns);
                inner.throttled_in_period = false;
                self.cached_throttled_until_ns.store(0, Ordering::Release);
                if self.has_finite_limit.swap(false, Ordering::AcqRel) {
                    let _ = ACTIVE_CPU_QUOTA_COUNT.fetch_update(
                        Ordering::AcqRel,
                        Ordering::Relaxed,
                        |v| Some(v.saturating_sub(1)),
                    );
                }
                was_throttled
            } else {
                // Refresh any already-expired window under the previous period
                // before installing the new period so stale usage never carries
                // over when `cpu.max` lengthens the period after an unthrottled
                // fast-path probe skipped locking.
                if inner.configured_max_ns.is_some() && inner.period_started {
                    inner.refresh_window_locked(now_ns, old_period_ns);
                }
                inner.configured_period_ns = new_period_ns;
                let new_max_ns = max_us.saturating_mul(1_000);
                inner.configured_max_ns = Some(new_max_ns);
                if !self.has_finite_limit.swap(true, Ordering::AcqRel) {
                    let _ = ACTIVE_CPU_QUOTA_COUNT.fetch_update(
                        Ordering::AcqRel,
                        Ordering::Relaxed,
                        |v| Some(v.saturating_add(1)),
                    );
                }
                if inner.throttled_until_ns != 0 {
                    let old_deadline = inner.throttled_until_ns;
                    // Refresh again against `new_period_ns` in case shortening
                    // `period_us` caused the active window to have elapsed.
                    inner.refresh_window_locked(now_ns, new_period_ns);
                    if inner.throttled_until_ns == 0 {
                        self.cached_throttled_until_ns.store(0, Ordering::Release);
                        true
                    } else if inner.period_usage_ns <= new_max_ns {
                        // Preserve `throttled_in_period` for the remainder of
                        // this period so re-exceeding the raised quota in the
                        // same period does not double-count `nr_throttled`.
                        inner.finalize_throttle_segment(now_ns);
                        self.cached_throttled_until_ns.store(0, Ordering::Release);
                        true
                    } else {
                        // Synchronize the throttle deadline with the updated
                        // period end (both when shortening and when restoring
                        // a longer period before expiry), and kick rescheduling
                        // whenever the deadline moved earlier.
                        let new_deadline = inner
                            .period_start_ns
                            .saturating_add(new_period_ns)
                            .max(now_ns.saturating_add(1));
                        inner.throttled_until_ns = new_deadline;
                        self.cached_throttled_until_ns
                            .store(new_deadline, Ordering::Release);
                        new_deadline < old_deadline
                    }
                } else {
                    self.cached_throttled_until_ns.store(0, Ordering::Release);
                    false
                }
            }
        })
    }

    /// Apply a charge under an already-held `CpuQuotaInner` guard.
    /// Returns `until_ns` (`> 0` if throttled, `0` if allowed or unlimited).
    #[inline]
    fn charge_under_guard(
        &self,
        inner: &mut CpuQuotaInner,
        delta_ns: u64,
        now_ns: u64,
        force_charge_while_throttled: bool,
    ) -> u64 {
        let Some(max_ns) = inner.configured_max_ns else {
            self.cached_throttled_until_ns.store(0, Ordering::Release);
            return 0;
        };
        let period_ns = inner.configured_period_ns;
        inner.refresh_window_locked(now_ns, period_ns);
        if inner.throttled_until_ns != 0 && now_ns < inner.throttled_until_ns {
            let until = inner.throttled_until_ns;
            if force_charge_while_throttled {
                inner.period_usage_ns = inner.period_usage_ns.saturating_add(delta_ns);
            }
            self.cached_throttled_until_ns
                .store(until, Ordering::Release);
            return until;
        }
        inner.period_usage_ns = inner.period_usage_ns.saturating_add(delta_ns);
        if inner.period_usage_ns > max_ns {
            let until = inner
                .period_start_ns
                .saturating_add(period_ns)
                .max(now_ns.saturating_add(1));
            inner.record_throttle_locked(now_ns, until);
            self.cached_throttled_until_ns
                .store(until, Ordering::Release);
            until
        } else {
            self.cached_throttled_until_ns.store(0, Ordering::Release);
            0
        }
    }

    /// Blocking process-context charge used by `flush_cpu_quota_debt`.
    fn charge_blocking_debt(&self, debt_ns: u64, now_ns: u64) -> u64 {
        with_quota_irq_lock(|| {
            let mut inner = self.inner.lock();
            let now_ns = now_ns.max(crate::get_ticks().saturating_mul(1_000_000));
            let Some(max_ns) = inner.configured_max_ns else {
                self.cached_throttled_until_ns.store(0, Ordering::Release);
                return 0;
            };
            let period_ns = inner.configured_period_ns;
            inner.refresh_window_locked(now_ns, period_ns);
            inner.period_usage_ns = inner.period_usage_ns.saturating_add(debt_ns);
            if inner.period_usage_ns > max_ns {
                let until = inner
                    .period_start_ns
                    .saturating_add(period_ns)
                    .max(now_ns.saturating_add(1));
                inner.record_throttle_locked(now_ns, until);
                self.cached_throttled_until_ns
                    .store(until, Ordering::Release);
                until
            } else {
                self.cached_throttled_until_ns
                    .store(inner.throttled_until_ns, Ordering::Release);
                inner.throttled_until_ns
            }
        })
    }

    /// IRQ-safe non-blocking throttle check.
    ///
    /// Reads lock-free mirrors (`has_finite_limit`, `cached_throttled_until_ns`)
    /// first so unthrottled nodes and still-active throttle windows take ZERO
    /// locks. Only acquires `inner.try_lock()` once a throttle deadline has
    /// elapsed and the quota window must be refreshed.
    #[inline]
    fn try_check_throttled(&self, now_ns: u64) -> Option<u64> {
        if !self.has_finite_limit.load(Ordering::Acquire) {
            return None;
        }
        let cached_until = self.cached_throttled_until_ns.load(Ordering::Acquire);
        if cached_until == 0 {
            return None;
        }
        if now_ns < cached_until {
            return Some(cached_until);
        }
        #[cfg(test)]
        hotpath_test_counters::inc_quota_locks();
        if let Some(mut inner) = self.inner.try_lock() {
            let Some(_max_ns) = inner.configured_max_ns else {
                self.cached_throttled_until_ns.store(0, Ordering::Release);
                return None;
            };
            let period_ns = inner.configured_period_ns;
            inner.refresh_window_locked(now_ns, period_ns);
            let until = inner.throttled_until_ns;
            self.cached_throttled_until_ns
                .store(until, Ordering::Release);
            if until != 0 && now_ns < until {
                Some(until)
            } else {
                None
            }
        } else {
            let until = self.cached_throttled_until_ns.load(Ordering::Acquire);
            if until != 0 && now_ns < until {
                Some(until)
            } else {
                None
            }
        }
    }

    /// Monotonic, race-free `cpu.stat` snapshot under the leaf quota lock.
    /// Samples `now_ns` strictly inside `self.inner.lock()` so it is totally
    /// ordered with `apply_limit` and `clear_on_delete`.
    #[inline]
    fn snapshot_stats(&self) -> (u64, u64, u64) {
        with_quota_irq_lock(|| {
            let inner = self.inner.lock();
            let now_ns = crate::get_ticks().saturating_mul(1_000_000);
            let mut periods = inner.nr_periods;
            if inner.period_started {
                periods = periods.saturating_add(1);
            }
            let mut throttled_ns = inner.throttled_ns;
            if inner.throttled_start_ns != 0 && inner.throttled_until_ns != 0 {
                let end = now_ns.min(inner.throttled_until_ns);
                throttled_ns =
                    throttled_ns.saturating_add(end.saturating_sub(inner.throttled_start_ns));
            }
            (periods, inner.nr_throttled, throttled_ns)
        })
    }

    /// Returns the number of throttle events.
    #[allow(dead_code)]
    #[inline]
    fn throttle_count(&self) -> u64 {
        with_quota_irq_lock(|| self.inner.lock().throttle_events)
    }
}

/// Result of charging CPU quota.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuQuotaStatus {
    /// No CPU controller or cpu.max is unlimited.
    Unlimited,
    /// Quota available, time has been charged.
    Allowed,
    /// Quota exceeded; cgroup is throttled until the specified time (ns).
    /// The delta WAS accumulated (or coasted inside a live throttle window).
    Throttled(u64),
    /// NOTHING was accumulated — the registry lookup or a
    /// per-node `limits` lock was contended and `charge_cpu_quota` bailed
    /// BEFORE any `period_usage_ns` motion (guaranteed by its snapshot-first
    /// phase structure). The payload is a retry hint like `Throttled`'s.
    /// Distinct from `Throttled` so the tick handler folds the un-accumulated
    /// delta into the per-PCB quota debt ONLY in this case — folding on a
    /// genuine `Throttled` would double-count a delta that already landed.
    ContentionDeferred(u64),
}

// ============================================================================
// IO Throttling (io.max enforcement)
// ============================================================================

/// I/O direction for bandwidth and IOPS accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoDirection {
    /// Block read operation.
    Read,
    /// Block write operation.
    Write,
}

/// Result of charging I/O bandwidth tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoThrottleStatus {
    /// No IO controller or limits configured.
    Unlimited,
    /// Tokens available, I/O request permitted.
    Allowed,
    /// Tokens exhausted; caller should wait until `until_ns` before retrying.
    Throttled(u64),
    /// Request exceeds an active level's burst capacity (`rate * IO_BURST_SECS`)
    /// and requires incremental reservation via `acquire_io_lease()` / `wait_for_io_window()`.
    NeedsReservation,
    /// Wait aborted because a fatal signal (e.g. `SIGKILL`) or exec handoff is pending.
    Interrupted,
    /// Caller cannot safely sleep in this execution context; any partial reservation
    /// was refunded cleanly and the caller must retry or fail without bypassing limits.
    WouldBlock,
}

/// Maximum burst window for IO token bucket (seconds).
///
/// Allows short bursts of up to 4 seconds worth of tokens, smoothing
/// out bursty workloads while still enforcing long-term average limits.
const IO_BURST_SECS: u64 = 4;

/// Nanoseconds per second constant.
const NS_PER_SEC: u64 = 1_000_000_000;

/// Maximum single sleep/park slice inside `io.max` throttling so dynamic limit
/// updates, owner migrations, and fatal signals are observed promptly.
pub const MAX_IO_THROTTLE_SLEEP_NS: u64 = 100_000_000;

/// Staleness timeout for the fair byte-waiter FIFO queue (ns).
const IO_PRIORITY_WAITER_TTL_NS: u64 = 250_000_000;

/// Maximum concurrent waiters tracked inline in a bucket's FIFO byte-waiter queue.
const IO_BYTE_WAITER_CAP: usize = 8;

/// Monotonic ID generator for active byte waiters participating in the fair turn gate.
static NEXT_IO_WAITER_ID: AtomicU64 = AtomicU64::new(1);

/// Internal token bucket state for IO bandwidth and IOPS throttling.
///
/// Each cgroup owns one bucket whose configured `(bps, iops)` rates are
/// synchronized via `IoThrottleState::apply_limit()` under `limits -> io_throttle.state`.
/// Admission and refunds acquire ancestor bucket locks strictly in root-to-leaf
/// ancestry order without ever locking `cgroup.limits`.
#[derive(Debug)]
struct IoBucketState {
    /// Active byte/sec limit (`None` = unlimited).
    bps: Option<u64>,
    /// Active IOPS limit (`None` = unlimited).
    iops: Option<u64>,
    /// Resource epoch incremented when the byte limit transitions between
    /// unlimited and limited, preventing stale-generation refunds from
    /// manufacturing credit.
    byte_gen: u64,
    /// Resource epoch incremented when the IOPS limit transitions between
    /// unlimited and limited.
    iops_gen: u64,
    /// Whether the byte token bucket has been seeded at least once.
    byte_initialized: bool,
    /// Lower-bound timestamp recorded when the byte limit was activated so an
    /// admission sampling an older clock cannot seed/credit pre-activation time.
    byte_activated_ns: u64,
    /// Last timestamp (ns) accounted by the byte token bucket.
    last_byte_refill_ns: u64,
    /// Exact sub-token numerator remainder in `[0, NS_PER_SEC)` (`elapsed_ns * bps % NS_PER_SEC`).
    byte_rem_num: u64,
    /// Current available byte tokens (decremented on IO, refilled over time).
    byte_tokens: u64,
    /// Whether the IOPS token bucket has been seeded at least once.
    iops_initialized: bool,
    /// Lower-bound timestamp recorded when the IOPS limit was activated.
    iops_activated_ns: u64,
    /// Last timestamp (ns) accounted by the IOPS token bucket.
    last_iops_refill_ns: u64,
    /// Exact sub-token numerator remainder in `[0, NS_PER_SEC)` (`elapsed_ns * iops % NS_PER_SEC`).
    iops_rem_num: u64,
    /// Current available IOPS tokens (decremented on IO, refilled over time).
    iops_tokens: u64,
    /// Bounded ticket-ordered queue of `(turn_ticket, waiter_id, expires_at_ns)`
    /// byte waiters sorted ascending by `turn_ticket` (pre-reserved to
    /// `IO_BYTE_WAITER_CAP` when a finite `bps` limit is configured so unconfigured
    /// cgroups pay zero inline array overhead and hot I/O paths never allocate).
    byte_waiters: AdmittedVec<(u64, u64, u64)>,
    /// Bounded ticket-ordered queue of `(iops_ticket, waiter_id, expires_at_ns)`
    /// IOPS waiters (pre-reserved to `IO_BYTE_WAITER_CAP` on finite `iops` config).
    iops_waiters: AdmittedVec<(u64, u64, u64)>,
}

impl IoBucketState {
    const fn new_unlimited() -> Self {
        Self {
            bps: None,
            iops: None,
            byte_gen: 0,
            iops_gen: 0,
            byte_initialized: false,
            byte_activated_ns: 0,
            last_byte_refill_ns: 0,
            byte_rem_num: 0,
            byte_tokens: u64::MAX,
            iops_initialized: false,
            iops_activated_ns: 0,
            last_iops_refill_ns: 0,
            iops_rem_num: 0,
            iops_tokens: u64::MAX,
            byte_waiters: AdmittedVec::new(HeapClass::Cgroup),
            iops_waiters: AdmittedVec::new(HeapClass::Cgroup),
        }
    }

    #[inline]
    fn byte_burst_cap(bps: u64) -> u64 {
        bps.saturating_mul(IO_BURST_SECS)
    }

    #[inline]
    fn iops_burst_cap(iops: u64) -> u64 {
        iops.saturating_mul(IO_BURST_SECS)
    }

    #[inline]
    fn clear_waiters(&mut self) {
        self.byte_waiters.clear();
    }

    #[inline]
    fn clear_iops_waiters(&mut self) {
        self.iops_waiters.clear();
    }

    #[inline]
    fn has_waiters(&self) -> bool {
        !self.byte_waiters.is_empty()
    }

    #[inline]
    fn has_iops_waiters(&self) -> bool {
        !self.iops_waiters.is_empty()
    }

    #[inline]
    fn head_waiter(&self) -> Option<(u64, u64, u64)> {
        self.byte_waiters.as_slice().first().copied()
    }

    #[inline]
    fn head_iops_waiter(&self) -> Option<(u64, u64, u64)> {
        self.iops_waiters.as_slice().first().copied()
    }

    #[inline]
    fn is_blocked_by_head(&self, waiter_id: u64, turn_ticket: u64) -> bool {
        self.head_waiter().is_some_and(|(head_ticket, head_id, _)| {
            head_id != waiter_id && head_ticket <= turn_ticket
        })
    }

    #[inline]
    fn is_iops_blocked_by_head(&self, waiter_id: u64, iops_ticket: u64) -> bool {
        self.head_iops_waiter()
            .is_some_and(|(head_ticket, head_id, _)| {
                head_id != waiter_id && head_ticket <= iops_ticket
            })
    }

    #[inline]
    fn other_waiters_queued(&self, waiter_id: u64) -> bool {
        self.byte_waiters
            .as_slice()
            .iter()
            .any(|&(_, wid, _)| wid != waiter_id)
    }

    fn prune_expired_waiters(&mut self, now_ns: u64) {
        let mut idx = 0usize;
        while idx < self.byte_waiters.len() {
            if now_ns > self.byte_waiters.as_slice()[idx].2 {
                let _ = self.byte_waiters.remove(idx);
            } else {
                idx += 1;
            }
        }
        let mut iidx = 0usize;
        while iidx < self.iops_waiters.len() {
            if now_ns > self.iops_waiters.as_slice()[iidx].2 {
                let _ = self.iops_waiters.remove(iidx);
            } else {
                iidx += 1;
            }
        }
    }

    fn remove_waiter(&mut self, waiter_id: u64) {
        let mut idx = 0usize;
        while idx < self.byte_waiters.len() {
            if self.byte_waiters.as_slice()[idx].1 == waiter_id {
                let _ = self.byte_waiters.remove(idx);
            } else {
                idx += 1;
            }
        }
    }

    fn remove_iops_waiter(&mut self, waiter_id: u64) {
        let mut idx = 0usize;
        while idx < self.iops_waiters.len() {
            if self.iops_waiters.as_slice()[idx].1 == waiter_id {
                let _ = self.iops_waiters.remove(idx);
            } else {
                idx += 1;
            }
        }
    }

    fn remove_all_waiters(&mut self, waiter_id: u64) {
        self.remove_waiter(waiter_id);
        self.remove_iops_waiter(waiter_id);
    }

    fn enqueue_or_refresh_iops_waiter(
        &mut self,
        iops_ticket: u64,
        waiter_id: u64,
        expires_at_ns: u64,
    ) {
        for slot in self.iops_waiters.as_mut_slice() {
            if slot.1 == waiter_id {
                if slot.0 == iops_ticket {
                    slot.2 = expires_at_ns;
                    return;
                }
                self.remove_iops_waiter(waiter_id);
                break;
            }
        }
        let len = self.iops_waiters.len();
        let insert_pos = self
            .iops_waiters
            .as_slice()
            .iter()
            .position(|&(t, _, _)| iops_ticket < t)
            .unwrap_or(len);
        if len < IO_BYTE_WAITER_CAP {
            if self
                .iops_waiters
                .try_push((iops_ticket, waiter_id, expires_at_ns))
                .is_ok()
            {
                let s = self.iops_waiters.as_mut_slice();
                for i in (insert_pos..len).rev() {
                    s[i + 1] = s[i];
                }
                s[insert_pos] = (iops_ticket, waiter_id, expires_at_ns);
            }
        } else if insert_pos < IO_BYTE_WAITER_CAP {
            let s = self.iops_waiters.as_mut_slice();
            for i in (insert_pos..IO_BYTE_WAITER_CAP - 1).rev() {
                s[i + 1] = s[i];
            }
            s[insert_pos] = (iops_ticket, waiter_id, expires_at_ns);
        }
    }

    fn enqueue_or_refresh_waiter(&mut self, turn_ticket: u64, waiter_id: u64, expires_at_ns: u64) {
        for slot in self.byte_waiters.as_mut_slice() {
            if slot.1 == waiter_id {
                if slot.0 == turn_ticket {
                    slot.2 = expires_at_ns;
                    return;
                }
                self.remove_waiter(waiter_id);
                break;
            }
        }
        let len = self.byte_waiters.len();
        let insert_pos = self
            .byte_waiters
            .as_slice()
            .iter()
            .position(|&(t, _, _)| turn_ticket < t)
            .unwrap_or(len);
        if len < IO_BYTE_WAITER_CAP {
            if self
                .byte_waiters
                .try_push((turn_ticket, waiter_id, expires_at_ns))
                .is_ok()
            {
                let s = self.byte_waiters.as_mut_slice();
                for i in (insert_pos..len).rev() {
                    s[i + 1] = s[i];
                }
                s[insert_pos] = (turn_ticket, waiter_id, expires_at_ns);
            }
        } else if insert_pos < IO_BYTE_WAITER_CAP {
            // Queue full: this waiter has a strictly older (smaller) ticket than
            // the youngest tail waiter, so evict the youngest tail and insert in
            // ticket order so older overflow waiters cannot starve.
            let s = self.byte_waiters.as_mut_slice();
            for i in (insert_pos..IO_BYTE_WAITER_CAP - 1).rev() {
                s[i + 1] = s[i];
            }
            s[insert_pos] = (turn_ticket, waiter_id, expires_at_ns);
        }
    }

    fn rotate_waiter_to_back(&mut self, turn_ticket: u64, waiter_id: u64, expires_at_ns: u64) {
        self.remove_waiter(waiter_id);
        self.enqueue_or_refresh_waiter(turn_ticket, waiter_id, expires_at_ns);
    }

    fn rotate_iops_waiter_to_back(&mut self, iops_ticket: u64, waiter_id: u64, expires_at_ns: u64) {
        self.remove_iops_waiter(waiter_id);
        self.enqueue_or_refresh_iops_waiter(iops_ticket, waiter_id, expires_at_ns);
    }

    /// Refill tokens based on elapsed time strictly against the configured burst
    /// capacity (`rate * IO_BURST_SECS`) without discarding sub-token fractions.
    fn refill(&mut self, now_ns: u64) {
        // Refill byte tokens
        if let Some(bps) = self.bps.filter(|&v| v > 0) {
            let cap = Self::byte_burst_cap(bps);
            if !self.byte_initialized {
                self.byte_initialized = true;
                self.last_byte_refill_ns = now_ns.max(self.byte_activated_ns);
                self.byte_rem_num = 0;
                self.byte_tokens = cap;
            } else {
                if self.byte_tokens >= cap {
                    self.byte_tokens = cap;
                    self.last_byte_refill_ns = self.last_byte_refill_ns.max(now_ns);
                    self.byte_rem_num = 0;
                } else {
                    let elapsed = now_ns.saturating_sub(self.last_byte_refill_ns);
                    if elapsed > 0 {
                        let total_num =
                            (elapsed as u128) * (bps as u128) + (self.byte_rem_num as u128);
                        let add = (total_num / (NS_PER_SEC as u128)).min(u64::MAX as u128) as u64;
                        let rem = (total_num % (NS_PER_SEC as u128)) as u64;
                        self.byte_tokens = self.byte_tokens.saturating_add(add).min(cap);
                        self.last_byte_refill_ns = now_ns;
                        self.byte_rem_num = if self.byte_tokens >= cap { 0 } else { rem };
                    }
                }
            }
        } else {
            self.byte_initialized = false;
            self.last_byte_refill_ns = 0;
            self.byte_rem_num = 0;
            self.byte_tokens = u64::MAX;
            self.clear_waiters();
        }

        // Refill IOPS tokens
        if let Some(iops) = self.iops.filter(|&v| v > 0) {
            let cap = Self::iops_burst_cap(iops);
            if !self.iops_initialized {
                self.iops_initialized = true;
                self.last_iops_refill_ns = now_ns.max(self.iops_activated_ns);
                self.iops_rem_num = 0;
                self.iops_tokens = cap;
            } else {
                if self.iops_tokens >= cap {
                    self.iops_tokens = cap;
                    self.last_iops_refill_ns = self.last_iops_refill_ns.max(now_ns);
                    self.iops_rem_num = 0;
                } else {
                    let elapsed = now_ns.saturating_sub(self.last_iops_refill_ns);
                    if elapsed > 0 {
                        let total_num =
                            (elapsed as u128) * (iops as u128) + (self.iops_rem_num as u128);
                        let add = (total_num / (NS_PER_SEC as u128)).min(u64::MAX as u128) as u64;
                        let rem = (total_num % (NS_PER_SEC as u128)) as u64;
                        self.iops_tokens = self.iops_tokens.saturating_add(add).min(cap);
                        self.last_iops_refill_ns = now_ns;
                        self.iops_rem_num = if self.iops_tokens >= cap { 0 } else { rem };
                    }
                }
            }
        } else {
            self.iops_initialized = false;
            self.iops_activated_ns = 0;
            self.last_iops_refill_ns = 0;
            self.iops_rem_num = 0;
            self.iops_tokens = u64::MAX;
            self.clear_iops_waiters();
        }

        // Expire stale waiter turns so a preempted task cannot wedge siblings.
        self.prune_expired_waiters(now_ns);
    }

    /// Count how many fresh generation allocations `apply_limit` will require so
    /// callers can reject generation exhaustion atomically before mutating.
    fn generations_needed_for(
        &self,
        new_bps: Option<Option<u64>>,
        new_iops: Option<Option<u64>>,
    ) -> u64 {
        let mut needed = 0u64;
        if let Some(target_bps) = new_bps {
            let normalized = target_bps.filter(|&v| v > 0 && v != u64::MAX);
            if normalized != self.bps && (self.bps.is_none() || normalized.is_none()) {
                needed += 1;
            }
        }
        if let Some(target_iops) = new_iops {
            let normalized = target_iops.filter(|&v| v > 0 && v != u64::MAX);
            if normalized != self.iops && (self.iops.is_none() || normalized.is_none()) {
                needed += 1;
            }
        }
        needed
    }

    /// Synchronize rate changes under the bucket lock:
    /// 1. Verify checked `next_gen` headroom BEFORE mutating any state.
    /// 2. Refill elapsed time up to `now_ns` at the OLD rate.
    /// 3. Apply each updated resource (`Some(None)` = unlimited, `Some(Some(rate))` = set).
    /// 4. Allocate strictly fresh monotonic generations from `next_gen` so removing
    ///    and recreating a device rule can NEVER resurrect an older lease's generation.
    /// 5. Clamp existing tokens to the new burst cap (clearing fractional excess at cap).
    /// Returns `Ok(true)` if either limit was raised or removed, or `Err(OutOfMemory)`
    /// Pre-reserve bounded waiter queues BEFORE mutating any bucket state so
    /// multi-field/multi-direction updates stay transactional under heap exhaustion.
    fn reserve_waiter_queues_for(
        &mut self,
        new_bps: Option<Option<u64>>,
        new_iops: Option<Option<u64>>,
    ) -> Result<(), CgroupError> {
        if let Some(Some(bps)) = new_bps {
            if bps > 0 && bps != u64::MAX && self.byte_waiters.capacity() < IO_BYTE_WAITER_CAP {
                self.byte_waiters
                    .try_reserve_exact(IO_BYTE_WAITER_CAP.saturating_sub(self.byte_waiters.len()))
                    .map_err(|_| CgroupError::OutOfMemory)?;
            }
        }
        if let Some(Some(iops)) = new_iops {
            if iops > 0 && iops != u64::MAX && self.iops_waiters.capacity() < IO_BYTE_WAITER_CAP {
                self.iops_waiters
                    .try_reserve_exact(IO_BYTE_WAITER_CAP.saturating_sub(self.iops_waiters.len()))
                    .map_err(|_| CgroupError::OutOfMemory)?;
            }
        }
        Ok(())
    }

    /// Update bps and/or iops limits for this bucket, returning `true` if any
    /// limit was relaxed (raised or cleared to unlimited). Fails atomically
    /// without mutating if `next_gen` would overflow `u64::MAX` or waiter
    /// reservation fails.
    fn apply_limit(
        &mut self,
        new_bps: Option<Option<u64>>,
        new_iops: Option<Option<u64>>,
        now_ns: u64,
        next_gen: &mut u64,
    ) -> Result<bool, CgroupError> {
        let needed = self.generations_needed_for(new_bps, new_iops);
        if needed > 0 && (*next_gen).max(1).checked_add(needed).is_none() {
            return Err(CgroupError::OutOfMemory);
        }
        self.reserve_waiter_queues_for(new_bps, new_iops)?;
        let alloc_gen = |counter: &mut u64| -> u64 {
            let g = (*counter).max(1);
            *counter = g.wrapping_add(1);
            g
        };
        // Settle elapsed time at the old rate before switching rates so raising
        // a limit never retroactively credits past idle time at the new rate.
        let settle_now = now_ns
            .max(self.last_byte_refill_ns)
            .max(self.last_iops_refill_ns);
        if self.byte_initialized || self.iops_initialized {
            self.refill(settle_now);
        }

        let mut relaxed = false;

        if let Some(target_bps) = new_bps {
            let normalized = target_bps.filter(|&v| v > 0 && v != u64::MAX);
            if normalized != self.bps {
                match (self.bps, normalized) {
                    (None, Some(bps)) => {
                        // Unlimited -> limited: allocate a globally monotonic
                        // generation and record activation lower-bound so an older
                        // admission timestamp cannot seed pre-activation credit.
                        self.bps = Some(bps);
                        self.byte_gen = alloc_gen(next_gen);
                        self.byte_initialized = false;
                        self.byte_activated_ns = now_ns;
                        self.last_byte_refill_ns = 0;
                        self.byte_rem_num = 0;
                        self.byte_tokens = 0;
                        self.clear_waiters();
                    }
                    (Some(old_bps), Some(bps)) => {
                        let new_cap = Self::byte_burst_cap(bps);
                        self.bps = Some(bps);
                        if bps > old_bps {
                            relaxed = true;
                        }
                        if self.byte_initialized {
                            if self.byte_tokens >= new_cap {
                                self.byte_tokens = new_cap;
                                self.byte_rem_num = 0;
                                self.last_byte_refill_ns = self.last_byte_refill_ns.max(now_ns);
                            }
                        }
                    }
                    (Some(_), None) => {
                        self.bps = None;
                        self.byte_gen = alloc_gen(next_gen);
                        self.byte_initialized = false;
                        self.byte_activated_ns = 0;
                        self.last_byte_refill_ns = 0;
                        self.byte_rem_num = 0;
                        self.byte_tokens = u64::MAX;
                        self.clear_waiters();
                        relaxed = true;
                    }
                    (None, None) => {}
                }
            }
        }

        if let Some(target_iops) = new_iops {
            let normalized = target_iops.filter(|&v| v > 0 && v != u64::MAX);
            if normalized != self.iops {
                match (self.iops, normalized) {
                    (None, Some(iops)) => {
                        self.iops = Some(iops);
                        self.iops_gen = alloc_gen(next_gen);
                        self.iops_initialized = false;
                        self.iops_activated_ns = now_ns;
                        self.last_iops_refill_ns = 0;
                        self.iops_rem_num = 0;
                        self.iops_tokens = 0;
                        self.clear_iops_waiters();
                    }
                    (Some(old_iops), Some(iops)) => {
                        let new_cap = Self::iops_burst_cap(iops);
                        self.iops = Some(iops);
                        if iops > old_iops {
                            relaxed = true;
                        }
                        if self.iops_initialized {
                            if self.iops_tokens >= new_cap {
                                self.iops_tokens = new_cap;
                                self.iops_rem_num = 0;
                                self.last_iops_refill_ns = self.last_iops_refill_ns.max(now_ns);
                            }
                        }
                    }
                    (Some(_), None) => {
                        self.iops = None;
                        self.iops_gen = alloc_gen(next_gen);
                        self.iops_initialized = false;
                        self.iops_activated_ns = 0;
                        self.last_iops_refill_ns = 0;
                        self.iops_rem_num = 0;
                        self.iops_tokens = u64::MAX;
                        self.clear_iops_waiters();
                        relaxed = true;
                    }
                    (None, None) => {}
                }
            }
        }

        Ok(relaxed)
    }

    fn byte_wait_until(&self, bps: u64, bytes: u64, now_ns: u64) -> u64 {
        let deficit = bytes.saturating_sub(self.byte_tokens);
        if deficit == 0 {
            return 0;
        }
        let needed = (deficit as u128) * (NS_PER_SEC as u128);
        let outstanding = needed.saturating_sub(self.byte_rem_num as u128);
        let wait_ns = outstanding.div_ceil(bps as u128).clamp(1, u64::MAX as u128) as u64;
        now_ns
            .max(self.last_byte_refill_ns)
            .max(self.byte_activated_ns)
            .saturating_add(wait_ns)
    }

    fn iops_wait_until(&self, iops: u64, now_ns: u64) -> u64 {
        if self.iops_tokens > 0 {
            return 0;
        }
        let outstanding = (NS_PER_SEC as u128).saturating_sub(self.iops_rem_num as u128);
        let wait_ns = outstanding
            .div_ceil(iops.max(1) as u128)
            .clamp(1, u64::MAX as u128) as u64;
        now_ns
            .max(self.last_iops_refill_ns)
            .max(self.iops_activated_ns)
            .saturating_add(wait_ns)
    }

    fn refund_bytes(&mut self, amount: u64, expected_gen: u64, now_ns: u64) {
        if amount == 0 || self.byte_gen != expected_gen {
            return;
        }
        let Some(bps) = self.bps.filter(|&v| v > 0) else {
            return;
        };
        self.refill(now_ns);
        let cap = Self::byte_burst_cap(bps);
        self.byte_tokens = self.byte_tokens.saturating_add(amount).min(cap);
        if self.byte_tokens >= cap {
            self.byte_rem_num = 0;
            self.last_byte_refill_ns = self.last_byte_refill_ns.max(now_ns);
        }
    }

    fn refund_iops(&mut self, amount: u64, expected_gen: u64, now_ns: u64) {
        if amount == 0 || self.iops_gen != expected_gen {
            return;
        }
        let Some(iops) = self.iops.filter(|&v| v > 0) else {
            return;
        };
        self.refill(now_ns);
        let cap = Self::iops_burst_cap(iops);
        self.iops_tokens = self.iops_tokens.saturating_add(amount).min(cap);
        if self.iops_tokens >= cap {
            self.iops_rem_num = 0;
            self.last_iops_refill_ns = self.last_iops_refill_ns.max(now_ns);
        }
    }
}

/// Per-device directional token buckets configured via Linux cgroup v2 `io.max`.
#[derive(Debug)]
struct IoDeviceBucketEntry {
    dev: IoDeviceKey,
    read: IoBucketState,
    write: IoBucketState,
}

impl IoDeviceBucketEntry {
    fn new(dev: IoDeviceKey) -> Self {
        Self {
            dev,
            read: IoBucketState::new_unlimited(),
            write: IoBucketState::new_unlimited(),
        }
    }

    #[inline]
    fn bucket_for(&self, op: IoDirection) -> &IoBucketState {
        match op {
            IoDirection::Read => &self.read,
            IoDirection::Write => &self.write,
        }
    }

    #[inline]
    fn bucket_for_mut(&mut self, op: IoDirection) -> &mut IoBucketState {
        match op {
            IoDirection::Read => &mut self.read,
            IoDirection::Write => &mut self.write,
        }
    }

    #[inline]
    fn is_all_unlimited(&self) -> bool {
        self.read.bps.is_none()
            && self.read.iops.is_none()
            && self.write.bps.is_none()
            && self.write.iops.is_none()
    }

    fn snapshot(&self) -> IoDeviceLimitSnapshot {
        IoDeviceLimitSnapshot {
            dev: self.dev,
            rbps: self.read.bps,
            wbps: self.write.bps,
            riops: self.read.iops,
            wiops: self.write.iops,
        }
    }
}

/// Combined per-cgroup IO throttle bucket container holding the legacy aggregate
/// bucket (set by `CgroupLimits`) plus lazily allocated bounded per-device
/// directional buckets (set by cgroupfs `io.max`).
#[derive(Debug)]
struct IoThrottleInner {
    aggregate: IoBucketState,
    devices: AdmittedVec<IoDeviceBucketEntry>,
    /// Persistent monotonic generation allocator for BOTH aggregate and
    /// per-device buckets so deleting and recreating a device rule NEVER
    /// reuses an older generation seen by live leases or reservations.
    next_gen: u64,
}

impl core::ops::Deref for IoThrottleInner {
    type Target = IoBucketState;
    #[inline]
    fn deref(&self) -> &IoBucketState {
        &self.aggregate
    }
}

impl core::ops::DerefMut for IoThrottleInner {
    #[inline]
    fn deref_mut(&mut self) -> &mut IoBucketState {
        &mut self.aggregate
    }
}

#[cfg(test)]
static TEST_FAIL_IO_MAX_WRITE_RESERVE_DEV: AtomicU64 = AtomicU64::new(0);

impl IoThrottleInner {
    const fn new() -> Self {
        Self {
            aggregate: IoBucketState::new_unlimited(),
            devices: AdmittedVec::new(HeapClass::Cgroup),
            next_gen: 1,
        }
    }

    #[inline]
    fn device_bucket_mut(
        &mut self,
        dev: IoDeviceKey,
        op: IoDirection,
    ) -> Option<&mut IoBucketState> {
        if dev == IoDeviceKey::WILDCARD {
            return None;
        }
        self.devices
            .as_mut_slice()
            .iter_mut()
            .find(|e| e.dev == dev)
            .map(|e| e.bucket_for_mut(op))
    }

    #[inline]
    fn device_bucket(&self, dev: IoDeviceKey, op: IoDirection) -> Option<&IoBucketState> {
        if dev == IoDeviceKey::WILDCARD {
            return None;
        }
        self.devices
            .as_slice()
            .iter()
            .find(|e| e.dev == dev)
            .map(|e| e.bucket_for(op))
    }

    #[inline]
    fn both_buckets_mut(
        &mut self,
        dev: IoDeviceKey,
        op: IoDirection,
    ) -> (&mut IoBucketState, Option<&mut IoBucketState>) {
        let agg = &mut self.aggregate;
        let dev_b = if dev == IoDeviceKey::WILDCARD {
            None
        } else {
            self.devices
                .as_mut_slice()
                .iter_mut()
                .find(|e| e.dev == dev)
                .map(|e| e.bucket_for_mut(op))
        };
        (agg, dev_b)
    }

    fn apply_device_limit(
        &mut self,
        dev: IoDeviceKey,
        rbps: Option<Option<u64>>,
        wbps: Option<Option<u64>>,
        riops: Option<Option<u64>>,
        wiops: Option<Option<u64>>,
        now_ns: u64,
    ) -> Result<bool, CgroupError> {
        if let Some(pos) = self.devices.as_slice().iter().position(|e| e.dev == dev) {
            let needed = {
                let entry = &self.devices.as_slice()[pos];
                entry.read.generations_needed_for(rbps, riops)
                    + entry.write.generations_needed_for(wbps, wiops)
            };
            if needed > 0 && self.next_gen.max(1).checked_add(needed).is_none() {
                return Err(CgroupError::OutOfMemory);
            }
            // Preflight BOTH directions' waiter queue allocations BEFORE
            // mutating either bucket so a failed write-side reservation never
            // leaves a partial read-side update committed.
            let entry = &mut self.devices.as_mut_slice()[pos];
            entry.read.reserve_waiter_queues_for(rbps, riops)?;
            #[cfg(test)]
            if (wbps.flatten().is_some() || wiops.flatten().is_some())
                && TEST_FAIL_IO_MAX_WRITE_RESERVE_DEV.load(Ordering::Acquire)
                    == (((dev.major as u64) << 32) | (dev.minor as u64))
            {
                return Err(CgroupError::OutOfMemory);
            }
            entry.write.reserve_waiter_queues_for(wbps, wiops)?;
            let mut next_gen = self.next_gen;
            let r_rel = entry.read.apply_limit(rbps, riops, now_ns, &mut next_gen)?;
            let w_rel = entry
                .write
                .apply_limit(wbps, wiops, now_ns, &mut next_gen)?;
            let remove_entry = entry.is_all_unlimited();
            self.next_gen = next_gen;
            if remove_entry {
                let _ = self.devices.remove(pos);
            }
            return Ok(r_rel || w_rel);
        }
        let mut next_gen = self.next_gen;
        let mut entry = IoDeviceBucketEntry::new(dev);
        let needed = entry.read.generations_needed_for(rbps, riops)
            + entry.write.generations_needed_for(wbps, wiops);
        if needed > 0 && next_gen.max(1).checked_add(needed).is_none() {
            return Err(CgroupError::OutOfMemory);
        }
        let r_rel = entry.read.apply_limit(rbps, riops, now_ns, &mut next_gen)?;
        let w_rel = entry
            .write
            .apply_limit(wbps, wiops, now_ns, &mut next_gen)?;
        if entry.is_all_unlimited() {
            return Ok(r_rel || w_rel);
        }
        if self.devices.len() >= MAX_IO_DEVICE_LIMITS {
            return Err(CgroupError::OutOfMemory);
        }
        self.devices
            .try_push(entry)
            .map_err(|_| CgroupError::OutOfMemory)?;
        self.next_gen = next_gen;
        self.devices.as_mut_slice().sort_unstable_by_key(|e| e.dev);
        Ok(r_rel || w_rel)
    }
}

/// Per-cgroup IO throttle state.
///
/// Wraps `IoThrottleInner` in a mutex for thread-safe access.
/// The mutex is only held during token accounting (microsecond-scale),
/// never while waiting for IO or rescheduling, avoiding deadlock with
/// filesystem/device locks.
#[derive(Debug)]
struct IoThrottleState {
    state: Mutex<IoThrottleInner>,
}

impl IoThrottleState {
    const fn new() -> Self {
        Self {
            state: Mutex::new(IoThrottleInner::new()),
        }
    }

    fn check_apply_limit_capacity(
        &self,
        new_bps: Option<Option<u64>>,
        new_iops: Option<Option<u64>>,
    ) -> Result<(), CgroupError> {
        let mut inner = self.state.lock();
        let needed = inner.aggregate.generations_needed_for(new_bps, new_iops);
        if needed > 0 && inner.next_gen.max(1).checked_add(needed).is_none() {
            return Err(CgroupError::OutOfMemory);
        }
        inner.aggregate.reserve_waiter_queues_for(new_bps, new_iops)
    }

    fn apply_limit(
        &self,
        new_bps: Option<Option<u64>>,
        new_iops: Option<Option<u64>>,
        now_ns: u64,
    ) -> Result<bool, CgroupError> {
        let mut inner = self.state.lock();
        let mut next_gen = inner.next_gen;
        let relaxed = inner
            .aggregate
            .apply_limit(new_bps, new_iops, now_ns, &mut next_gen)?;
        inner.next_gen = next_gen;
        Ok(relaxed)
    }

    fn apply_device_limit(
        &self,
        dev: IoDeviceKey,
        rbps: Option<Option<u64>>,
        wbps: Option<Option<u64>>,
        riops: Option<Option<u64>>,
        wiops: Option<Option<u64>>,
        now_ns: u64,
    ) -> Result<bool, CgroupError> {
        self.state
            .lock()
            .apply_device_limit(dev, rbps, wbps, riops, wiops, now_ns)
    }
}

// ============================================================================
// Error Types
// ============================================================================

/// Errors returned by cgroup operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CgroupError {
    /// Creating child would exceed MAX_CGROUP_DEPTH.
    DepthLimit,
    /// Creating cgroup would exceed MAX_CGROUPS.
    CgroupLimit,
    /// Whole-heap admission or a fallible allocator request rejected metadata.
    OutOfMemory,
    /// An endpoint is pinned by another non-blocking migration transaction.
    Busy,
    /// Requested cgroup ID does not exist.
    NotFound,
    /// Task is already attached to this cgroup.
    TaskAlreadyAttached,
    /// Task is not attached to this cgroup.
    TaskNotAttached,
    /// Provided limit value is invalid (e.g., zero period).
    InvalidLimit,
    /// Requested controller is not enabled on this cgroup.
    ControllerDisabled,
    /// PID limit exceeded - cannot attach more tasks.
    PidsLimitExceeded,
    /// Memory limit exceeded - operation would cause OOM.
    MemoryLimitExceeded,
    /// Permission denied - requires CAP_SYS_ADMIN or cgroup ownership.
    PermissionDenied,
    /// Cannot delete non-empty cgroup (has children or tasks).
    NotEmpty,
    /// FD limit exceeded - cannot open/install more file descriptors.
    FdsLimitExceeded,
    /// Ephemeral-port limit exceeded - cannot reserve more ports.
    PortsLimitExceeded,
}

impl fmt::Display for CgroupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CgroupError::DepthLimit => write!(
                f,
                "cgroup depth exceeds MAX_CGROUP_DEPTH ({})",
                MAX_CGROUP_DEPTH
            ),
            CgroupError::CgroupLimit => {
                write!(f, "cgroup count exceeds MAX_CGROUPS ({})", MAX_CGROUPS)
            }
            CgroupError::OutOfMemory => write!(f, "out of memory for cgroup metadata"),
            CgroupError::Busy => write!(f, "cgroup transaction is busy; retry"),
            CgroupError::NotFound => write!(f, "cgroup not found"),
            CgroupError::TaskAlreadyAttached => write!(f, "task already attached to this cgroup"),
            CgroupError::TaskNotAttached => write!(f, "task not attached to this cgroup"),
            CgroupError::InvalidLimit => write!(f, "invalid resource limit value"),
            CgroupError::ControllerDisabled => write!(f, "controller not enabled on this cgroup"),
            CgroupError::PidsLimitExceeded => write!(f, "pids.max limit exceeded"),
            CgroupError::MemoryLimitExceeded => write!(f, "memory.max limit exceeded"),
            CgroupError::PermissionDenied => write!(f, "permission denied"),
            CgroupError::NotEmpty => write!(f, "cgroup has children or attached tasks"),
            CgroupError::FdsLimitExceeded => write!(f, "files.max limit exceeded"),
            CgroupError::PortsLimitExceeded => write!(f, "ports.max limit exceeded"),
        }
    }
}

// ============================================================================
// Cgroup Node
// ============================================================================

/// A node in the cgroup hierarchy.
///
/// Each node represents a control group with:
/// - Hierarchy metadata (id, parent, children, depth)
/// - Enabled controllers (subset of parent's controllers)
/// - Resource limits (optional per-controller)
/// - Live statistics (lock-free atomics)
/// - Attached processes (protected by mutex)
#[derive(Debug)]
pub struct CgroupNode {
    /// Unique identifier for this cgroup.
    id: CgroupId,

    /// Immutable parent cgroup ID (`None` for root), enabling zero-refcount
    /// ancestor walks under a held `CGROUP_REGISTRY` read guard in hard-IRQ.
    parent_id: Option<CgroupId>,

    /// Weak reference to parent (None for root).
    parent: Option<CgroupWeak>,

    /// IDs of direct children.
    children: Mutex<AdmittedSet<CgroupId>>,

    /// Depth in hierarchy (root = 0).
    depth: u32,

    /// Enabled controllers (subset of parent's).
    controllers: CgroupControllers,

    /// Resource limits for enabled controllers.
    limits: Mutex<CgroupLimits>,

    /// Lock-free mirrors of `limits.memory_max` / `limits.memory_high`
    /// (`u64::MAX` encodes `None`), updated under `limits.lock()` so hot-path
    /// `try_charge_memory` avoids acquiring `limits.lock()`.
    memory_max_atomic: AtomicU64,
    memory_high_atomic: AtomicU64,
    /// Lock-free mirrors of `limits.memory_min` / `limits.memory_low` (`0` = none)
    /// and `limits.memory_oom_group`, used by non-blocking OOM selection/kill paths.
    memory_min_atomic: AtomicU64,
    memory_low_atomic: AtomicU64,
    memory_oom_group_atomic: AtomicBool,
    /// Lock-free mirror of `limits.cpu_weight` (default 100), updated under `limits.lock()`.
    cpu_weight_atomic: AtomicU32,

    /// Lock-free statistics.
    stats: CgroupStats,

    /// Set of attached task IDs.
    processes: Mutex<AdmittedSet<TaskId>>,

    /// Allocation-free pin for a two-cgroup migration transaction.
    /// It excludes overlapping migrations and deletion; ordinary attach/detach
    /// operations continue to serialize on the endpoint task-set mutexes.
    membership_frozen: AtomicBool,

    /// Manual reference count for external tracking.
    ref_count: AtomicU32,

    /// Deletion flag to block late attaches after removal is initiated.
    ///
    /// This prevents the race where a thread holds an old Arc<CgroupNode> and
    /// attempts to attach_task() after delete_cgroup() has verified emptiness
    /// but before removing from the registry. Without this flag, such late
    /// attaches could create orphaned tasks in an unregistered cgroup.
    deleted: AtomicBool,

    /// Delegated owner UID for this cgroup subtree.
    ///
    /// When set, the specified UID may manage this cgroup and all its
    /// descendants (create/delete children, set limits, migrate tasks)
    /// without requiring root.  Delegation is set by root via
    /// `delegate_cgroup()` and inherits downward: `is_delegated_to(uid)`
    /// walks the ancestor chain.
    delegate_uid: Mutex<Option<u32>>,

    /// CPU quota tracking state for cpu.max enforcement.
    ///
    /// Tracks per-period CPU usage and throttle state for the CPU controller.
    cpu_quota: CpuQuotaState,

    /// IO throttle state for io.max enforcement.
    ///
    /// Tracks IO bandwidth and IOPS tokens for the IO controller.
    io_throttle: IoThrottleState,

    /// Interval-based IO PSI stall tracker (avoids overlapping-waiter double-counting
    /// and accounts `full` pressure when all tasks in this cgroup are stalled).
    io_psi_tracker: Mutex<IoPsiStallTracker>,
    /// Lock-free mirror of up to 4 actively stalled PIDs so saturated deferred
    /// overflow recording can ignore transitions by already-stalled tasks without
    /// acquiring `io_psi_tracker`.
    io_psi_stalled_pid_hints: [AtomicU64; 4],
    /// Set when >4 tasks or anonymous tasks are simultaneously stalled (causes
    /// overflow drain to fall back to dirty reconciliation instead of trusting hints).
    io_psi_stalled_hints_overflow: AtomicBool,
    /// Set when `io_psi_overflow` holds unapplied saturated-ring transitions.
    psi_overflow_pending: AtomicBool,
    /// Per-cgroup coalesced overflow transitions when the 64-slot global ring is full.
    io_psi_overflow: Mutex<PsiOverflowSummary>,

    /// Cgroup v2 freezer state (`cgroup.freeze`, hierarchical to all descendants).
    frozen: AtomicBool,
    /// Serializes `self.frozen`, `self.deleted` check, and `ANY_CGROUP_FROZEN` updates
    /// against concurrent `set_frozen()` and `delete_cgroup()` calls (leaf lock).
    freeze_lock: Mutex<()>,

    /// Monotonic origin sequence counter incremented after a `kill_subtree()`
    /// rooted at this node completes its subtree traversal and snapshot
    /// allocations (before signaling). Concurrent `fork()`/`clone()` paths
    /// snapshot ancestry `(kill_seq, active_kills)` before attaching and verify
    /// immediately after attaching so no child can miss a committed `cgroup.kill`.
    kill_seq: AtomicU64,
    /// Number of in-flight `kill_subtree()` calls rooted at this node
    /// (incremented before traversal via an RAII guard and restored on OOM
    /// abort or after all snapshotted tasks receive `post_deferred_sigkill_locked`).
    active_kills: AtomicU32,
    /// Configured `cpuset.cpus` override mask (`0` = inherit parent).
    cpuset_cpus_configured: AtomicU64,
    /// Cached effective `cpuset.cpus` mask (`0` = unrestricted / all online CPUs).
    cpuset_cpus_effective: AtomicU64,
    /// Configured `cpuset.mems` override mask (`0` = inherit parent).
    cpuset_mems_configured: AtomicU64,
    /// Cached effective `cpuset.mems` mask (default `1` = memory node 0).
    cpuset_mems_effective: AtomicU64,
}

impl CgroupNode {
    /// Creates the root cgroup node with all controllers enabled.
    fn try_new_root() -> Result<CgroupArc, CgroupError> {
        let bytes = arc_charge_bytes::<CgroupNode>().map_err(|_| CgroupError::OutOfMemory)?;
        let reservation =
            try_reserve_heap(HeapClass::Cgroup, bytes).map_err(|_| CgroupError::OutOfMemory)?;
        let charge = reservation.commit().map_err(|_| CgroupError::OutOfMemory)?;
        let allocator = CgroupArcAllocator::try_install(charge, false, false)
            .map_err(|_| CgroupError::OutOfMemory)?;
        match Arc::try_new_in(
            Self {
                id: 0,
                parent_id: None,
                parent: None,
                children: Mutex::new(AdmittedSet::new(HeapClass::Cgroup)),
                depth: 0,
                controllers: CgroupControllers::all(),
                limits: Mutex::new(CgroupLimits::default()),
                memory_max_atomic: AtomicU64::new(u64::MAX),
                memory_high_atomic: AtomicU64::new(u64::MAX),
                memory_min_atomic: AtomicU64::new(0),
                memory_low_atomic: AtomicU64::new(0),
                memory_oom_group_atomic: AtomicBool::new(false),
                cpu_weight_atomic: AtomicU32::new(100),
                stats: CgroupStats::new(),
                processes: Mutex::new(AdmittedSet::new(HeapClass::Cgroup)),
                membership_frozen: AtomicBool::new(false),
                ref_count: AtomicU32::new(1),
                deleted: AtomicBool::new(false),
                delegate_uid: Mutex::new(None),
                cpu_quota: CpuQuotaState::new(), // CPU quota tracking
                io_throttle: IoThrottleState::new(), // IO throttle state
                io_psi_tracker: Mutex::new(IoPsiStallTracker::new()),
                io_psi_stalled_pid_hints: [const { AtomicU64::new(0) }; 4],
                io_psi_stalled_hints_overflow: AtomicBool::new(false),
                psi_overflow_pending: AtomicBool::new(false),
                io_psi_overflow: Mutex::new(PsiOverflowSummary::new()),
                frozen: AtomicBool::new(false),
                freeze_lock: Mutex::new(()),
                kill_seq: AtomicU64::new(0),
                active_kills: AtomicU32::new(0),
                cpuset_cpus_configured: AtomicU64::new(0),
                cpuset_cpus_effective: AtomicU64::new(0),
                cpuset_mems_configured: AtomicU64::new(0),
                cpuset_mems_effective: AtomicU64::new(1),
            },
            allocator,
        ) {
            Ok(root) => Ok(root),
            Err(_) => {
                allocator.cancel_failed_allocation();
                Err(CgroupError::OutOfMemory)
            }
        }
    }

    /// Returns this cgroup's unique identifier.
    #[inline]
    pub fn id(&self) -> CgroupId {
        self.id
    }

    /// Returns the depth in the hierarchy (root = 0).
    #[inline]
    pub fn depth(&self) -> u32 {
        self.depth
    }

    /// Returns the enabled controllers for this cgroup.
    #[inline]
    pub fn controllers(&self) -> CgroupControllers {
        self.controllers
    }

    /// Returns a copy of the current limits.
    pub fn limits(&self) -> CgroupLimits {
        self.limits.lock().clone()
    }

    /// Returns the parent cgroup, if any.
    pub fn parent(&self) -> Option<CgroupArc> {
        self.parent.as_ref().and_then(|w| w.upgrade())
    }

    /// Returns the IDs of direct children.
    pub fn children(&self) -> Result<AdmittedVec<CgroupId>, CgroupError> {
        let mut target = self.children.lock().len();
        loop {
            let mut snapshot = AdmittedVec::new(HeapClass::Cgroup);
            if target != 0 {
                let prepared = PreparedAdmittedVecCapacity::try_new(HeapClass::Cgroup, target)
                    .map_err(|_| CgroupError::OutOfMemory)?;
                snapshot
                    .install_prepared(prepared)
                    .map_err(|_| CgroupError::OutOfMemory)?;
            }

            let children = self.children.lock();
            if snapshot.capacity() < children.len() {
                target = children.len();
                drop(children);
                drop(snapshot);
                continue;
            }
            for child in children.iter().copied() {
                snapshot
                    .push_reserved(child)
                    .unwrap_or_else(|_| panic!("prepared cgroup child snapshot capacity vanished"));
            }
            drop(children);
            return Ok(snapshot);
        }
    }

    // ==================================================================
    // Cgroup Delegation
    // ==================================================================

    /// Returns the delegate UID for this cgroup, if any.
    pub fn delegate_uid(&self) -> Option<u32> {
        *self.delegate_uid.lock()
    }

    /// Returns `true` if this cgroup has started deletion (`rmdir`).
    #[inline]
    pub fn is_deleted(&self) -> bool {
        self.deleted.load(Ordering::Acquire)
    }

    /// Returns `true` if this cgroup (or any ancestor) is delegated to `uid`.
    ///
    /// Walks the ancestor chain upward; stops at the first match.
    pub fn is_delegated_to(&self, uid: u32) -> bool {
        self.delegate_uid() == Some(uid) || self.is_delegated_by_ancestor(uid)
    }

    /// Resource controls describe the grant from the parent. A delegation
    /// on this node permits managing descendants, not changing that grant.
    pub fn is_delegated_by_ancestor(&self, uid: u32) -> bool {
        // Bound the ancestor walk by MAX_CGROUP_DEPTH — the backstop
        // every other cgroup ancestor walk uses — so a corrupted/cyclic parent
        // chain cannot spin forever. The hierarchy is depth-capped at create time
        // (MAX_CGROUP_DEPTH), so this never truncates a legitimate chain.
        let mut depth: u32 = 0;
        let mut cursor = self.parent();
        while let Some(node) = cursor {
            if node.delegate_uid() == Some(uid) {
                return true;
            }
            if depth >= MAX_CGROUP_DEPTH {
                break;
            }
            depth = depth.saturating_add(1);
            cursor = node.parent();
        }
        false
    }

    /// Validate that `updated` limits do not exceed the effective ancestor limits.
    ///
    /// Called when a delegated (non-root) user sets limits.  Walks the full
    /// ancestor chain and finds the tightest (most restrictive) configured
    /// limit for each resource.  The delegated user's requested limits must
    /// not exceed those boundaries, preventing privilege escalation through
    /// the delegation mechanism.
    ///
    /// For resources where no ancestor has a configured limit, the check is
    /// skipped (unlimited parent means no boundary constraint).
    pub fn check_limit_boundary(&self, updated: &CgroupLimits) -> Result<(), CgroupError> {
        // Collect effective (tightest) ancestor limits by walking up the chain.
        let mut eff_cpu_max: Option<(u64, u64)> = None;
        let mut eff_memory_max: Option<u64> = None;
        let mut eff_memory_high: Option<u64> = None;
        let mut eff_memory_min: u64 = 0;
        let mut eff_memory_low: u64 = 0;
        let mut has_non_root_ancestor = false;
        let mut eff_pids_max: Option<u64> = None;
        let mut eff_io_bps: Option<u64> = None;
        let mut eff_io_iops: Option<u64> = None;
        let mut eff_fds_max: Option<u64> = None;
        let mut eff_ports_max: Option<u64> = None;
        let mut eff_vfs_dir_max: Option<u64> = None;

        // Bound the ancestor walk by MAX_CGROUP_DEPTH (mirrors the
        // other cgroup ancestor walks) so a corrupted/cyclic parent chain cannot
        // spin forever. Depth-capped at create time, so legitimate chains fit.
        let mut depth: u32 = 0;
        let mut cursor = self.parent();
        while let Some(ancestor) = cursor {
            let al = ancestor.limits();

            // cpu.max: keep the tightest ratio (lowest max/period)
            if let Some((amax, aperiod)) = al.cpu_max {
                if amax != u64::MAX && aperiod != 0 {
                    eff_cpu_max = Some(match eff_cpu_max {
                        None => (amax, aperiod),
                        Some((emax, eperiod)) => {
                            // Compare ratios: amax/aperiod vs emax/eperiod
                            // via cross-multiplication to avoid floating point.
                            let a_val = (amax as u128) * (eperiod as u128);
                            let e_val = (emax as u128) * (aperiod as u128);
                            if a_val < e_val {
                                (amax, aperiod) // ancestor is tighter
                            } else {
                                (emax, eperiod) // existing is tighter
                            }
                        }
                    });
                }
            }

            // Scalar limits: take the minimum non-MAX value
            if let Some(v) = al.memory_max {
                if v != u64::MAX {
                    eff_memory_max = Some(eff_memory_max.map_or(v, |e: u64| e.min(v)));
                }
            }
            if let Some(v) = al.memory_high {
                if v != u64::MAX {
                    eff_memory_high = Some(eff_memory_high.map_or(v, |e: u64| e.min(v)));
                }
            }
            // Hierarchical protection boundary (non-root ancestors only): a delegated
            // cgroup cannot grant itself more memory.min/low protection than every
            // non-root ancestor has granted it (default 0 when no non-root ancestor).
            if ancestor.id != 0 {
                let amin = al.memory_min.unwrap_or(0);
                let alow = al.memory_low.unwrap_or(0);
                if !has_non_root_ancestor {
                    eff_memory_min = amin;
                    eff_memory_low = alow;
                    has_non_root_ancestor = true;
                } else {
                    eff_memory_min = eff_memory_min.min(amin);
                    eff_memory_low = eff_memory_low.min(alow);
                }
            }
            if let Some(v) = al.pids_max {
                if v != u64::MAX {
                    eff_pids_max = Some(eff_pids_max.map_or(v, |e: u64| e.min(v)));
                }
            }
            if let Some(v) = al.io_max_bytes_per_sec {
                if v != u64::MAX {
                    eff_io_bps = Some(eff_io_bps.map_or(v, |e: u64| e.min(v)));
                }
            }
            if let Some(v) = al.io_max_iops_per_sec {
                if v != u64::MAX {
                    eff_io_iops = Some(eff_io_iops.map_or(v, |e: u64| e.min(v)));
                }
            }
            if let Some(v) = al.fds_max {
                if v != u64::MAX {
                    eff_fds_max = Some(eff_fds_max.map_or(v, |e: u64| e.min(v)));
                }
            }
            if let Some(v) = al.ports_max {
                if v != u64::MAX {
                    eff_ports_max = Some(eff_ports_max.map_or(v, |e: u64| e.min(v)));
                }
            }
            if let Some(v) = al.vfs_dir_max {
                if v != u64::MAX {
                    eff_vfs_dir_max = Some(eff_vfs_dir_max.map_or(v, |e: u64| e.min(v)));
                }
            }

            if depth >= MAX_CGROUP_DEPTH {
                break;
            }
            depth = depth.saturating_add(1);
            cursor = ancestor.parent();
        }

        // --- Validate updated limits against effective boundaries ---

        // cpu.max: compare bandwidth ratio
        if let Some((max, period)) = updated.cpu_max {
            if max == 0 || period == 0 {
                return Err(CgroupError::InvalidLimit);
            }
            if let Some((emax, eperiod)) = eff_cpu_max {
                // Child cannot be unlimited if any ancestor is finite.
                if max == u64::MAX {
                    return Err(CgroupError::PermissionDenied);
                }
                // child_ratio = max/period ≤ eff_ratio = emax/eperiod
                let lhs = (max as u128) * (eperiod as u128);
                let rhs = (emax as u128) * (period as u128);
                if lhs > rhs {
                    return Err(CgroupError::PermissionDenied);
                }
            }
        }

        // memory.max
        if let Some(max) = updated.memory_max {
            if let Some(emax) = eff_memory_max {
                if max == u64::MAX || max > emax {
                    return Err(CgroupError::PermissionDenied);
                }
            }
        }

        // memory.high
        if let Some(high) = updated.memory_high {
            if let Some(ehigh) = eff_memory_high {
                if high == u64::MAX || high > ehigh {
                    return Err(CgroupError::PermissionDenied);
                }
            }
        }

        // memory.min / memory.low: delegated callers cannot grant OOM protection
        // beyond their effective non-root ancestor protection (0 on delegation root).
        if let Some(min_val) = updated.memory_min {
            if min_val > eff_memory_min {
                return Err(CgroupError::PermissionDenied);
            }
        }
        if let Some(low_val) = updated.memory_low {
            if low_val > eff_memory_low {
                return Err(CgroupError::PermissionDenied);
            }
        }

        // pids.max
        if let Some(max) = updated.pids_max {
            if let Some(emax) = eff_pids_max {
                if max == u64::MAX || max > emax {
                    return Err(CgroupError::PermissionDenied);
                }
            }
        }

        // io.max bytes per sec (u64::MAX clears limit; delegated child cannot exceed finite ancestor)
        if let Some(bps) = updated.io_max_bytes_per_sec {
            if let Some(ebps) = eff_io_bps {
                if bps == u64::MAX || bps > ebps {
                    return Err(CgroupError::PermissionDenied);
                }
            }
        }

        // io.max IOPS (u64::MAX clears limit; delegated child cannot exceed finite ancestor)
        if let Some(iops) = updated.io_max_iops_per_sec {
            if let Some(eiops) = eff_io_iops {
                if iops == u64::MAX || iops > eiops {
                    return Err(CgroupError::PermissionDenied);
                }
            }
        }

        // files.max / J2-8 net.ports.max / J2-10 vfs_dir.max: a delegated
        // child cannot exceed (or be unlimited beyond) the tightest ancestor cap.
        if let Some(max) = updated.fds_max {
            if let Some(emax) = eff_fds_max {
                if max == u64::MAX || max > emax {
                    return Err(CgroupError::PermissionDenied);
                }
            }
        }
        if let Some(max) = updated.ports_max {
            if let Some(emax) = eff_ports_max {
                if max == u64::MAX || max > emax {
                    return Err(CgroupError::PermissionDenied);
                }
            }
        }
        if let Some(max) = updated.vfs_dir_max {
            if let Some(emax) = eff_vfs_dir_max {
                if max == u64::MAX || max > emax {
                    return Err(CgroupError::PermissionDenied);
                }
            }
        }

        Ok(())
    }

    /// Returns the number of attached tasks.
    pub fn task_count(&self) -> usize {
        self.processes.lock().len()
    }

    /// Checks if a specific task is attached to this cgroup.
    pub fn has_task(&self, task: TaskId) -> bool {
        self.processes.lock().contains(&task)
    }

    /// Snapshot the directly attached global task IDs of this cgroup.
    ///
    /// Reserves capacity strictly outside `self.processes` so Level-4 heap
    /// admission never executes under a Level-5 cgroup mutex, retrying if tasks
    /// attach concurrently.
    pub fn snapshot_tasks(&self) -> Result<AdmittedVec<TaskId>, CgroupError> {
        let mut pids: AdmittedVec<TaskId> = AdmittedVec::new(HeapClass::Cgroup);
        let mut needed = self.processes.lock().len();
        loop {
            if needed != 0 && pids.capacity() < needed {
                let prepared = PreparedAdmittedVecCapacity::try_new(HeapClass::Cgroup, needed)
                    .map_err(|_| CgroupError::OutOfMemory)?;
                pids.install_prepared(prepared)
                    .map_err(|_| CgroupError::OutOfMemory)?;
            }
            let procs = self.processes.lock();
            if procs.len() > pids.capacity() {
                needed = procs.len();
                drop(procs);
                continue;
            }
            for &tid in procs.iter() {
                pids.push_reserved(tid)
                    .map_err(|_| CgroupError::OutOfMemory)?;
            }
            return Ok(pids);
        }
    }

    /// Creates a new child cgroup under this parent.
    ///
    /// # Arguments
    ///
    /// * `parent` - Arc reference to the parent cgroup
    /// * `controllers` - Controllers to enable (must be subset of parent's)
    ///
    /// # Errors
    ///
    /// * `ControllerDisabled` - Requested controllers not enabled on parent
    /// * `DepthLimit` - Would exceed MAX_CGROUP_DEPTH
    /// * `CgroupLimit` - Would exceed MAX_CGROUPS
    pub fn new_child(
        parent: &CgroupArc,
        controllers: CgroupControllers,
    ) -> Result<CgroupArc, CgroupError> {
        Self::new_child_with_fault(parent, controllers, CgroupCreateFault::default())
    }

    fn new_child_with_fault(
        parent: &CgroupArc,
        controllers: CgroupControllers,
        fault: CgroupCreateFault,
    ) -> Result<CgroupArc, CgroupError> {
        // Validate controllers are subset of parent's
        if controllers.is_empty() || !parent.controllers.contains(controllers) {
            return Err(CgroupError::ControllerDisabled);
        }

        // Check depth limit
        let next_depth = parent.depth.saturating_add(1);
        if next_depth > MAX_CGROUP_DEPTH {
            return Err(CgroupError::DepthLimit);
        }

        // Use fetch_update + checked_add to prevent wrapping to 0
        // on u64 overflow.  A bare fetch_add wraps the counter past 0 (root cgroup
        // ID), which would shadow the root cgroup in the registry.  This follows the
        // pattern established for IPC endpoint IDs and socket IDs.
        let id = NEXT_CGROUP_ID
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |id| id.checked_add(1))
            .map_err(|_| CgroupError::CgroupLimit)?;

        // Create the detached node under an Arc reservation. It is not visible
        // until both registry and parent-membership backing are prepared.
        let node_bytes = arc_charge_bytes::<CgroupNode>().map_err(|_| CgroupError::OutOfMemory)?;
        let node_reservation = try_reserve_heap(HeapClass::Cgroup, node_bytes)
            .map_err(|_| CgroupError::OutOfMemory)?;
        let node_charge = node_reservation
            .commit()
            .map_err(|_| CgroupError::OutOfMemory)?;
        let allocator = CgroupArcAllocator::try_install(
            node_charge,
            fault.fail_arc_allocation,
            fault.check_deallocate_unlocked,
        )
        .map_err(|_| CgroupError::OutOfMemory)?;
        let node = match Arc::try_new_in(
            CgroupNode {
                id,
                parent_id: Some(parent.id),
                parent: Some(Arc::downgrade(parent)),
                children: Mutex::new(AdmittedSet::new(HeapClass::Cgroup)),
                depth: next_depth,
                controllers,
                limits: Mutex::new(CgroupLimits::default()),
                memory_max_atomic: AtomicU64::new(u64::MAX),
                memory_high_atomic: AtomicU64::new(u64::MAX),
                memory_min_atomic: AtomicU64::new(0),
                memory_low_atomic: AtomicU64::new(0),
                memory_oom_group_atomic: AtomicBool::new(false),
                cpu_weight_atomic: AtomicU32::new(100),
                stats: CgroupStats::new(),
                processes: Mutex::new(AdmittedSet::new(HeapClass::Cgroup)),
                membership_frozen: AtomicBool::new(false),
                ref_count: AtomicU32::new(1),
                deleted: AtomicBool::new(false),
                delegate_uid: Mutex::new(None),
                cpu_quota: CpuQuotaState::new(), // CPU quota tracking
                io_throttle: IoThrottleState::new(), // IO throttle state
                io_psi_tracker: Mutex::new(IoPsiStallTracker::new()),
                io_psi_stalled_pid_hints: [const { AtomicU64::new(0) }; 4],
                io_psi_stalled_hints_overflow: AtomicBool::new(false),
                psi_overflow_pending: AtomicBool::new(false),
                io_psi_overflow: Mutex::new(PsiOverflowSummary::new()),
                frozen: AtomicBool::new(false),
                freeze_lock: Mutex::new(()),
                kill_seq: AtomicU64::new(0),
                active_kills: AtomicU32::new(0),
                cpuset_cpus_configured: AtomicU64::new(0),
                cpuset_cpus_effective: AtomicU64::new(
                    parent.cpuset_cpus_effective.load(Ordering::Acquire),
                ),
                cpuset_mems_configured: AtomicU64::new(0),
                cpuset_mems_effective: AtomicU64::new(
                    parent.cpuset_mems_effective.load(Ordering::Acquire),
                ),
            },
            allocator,
        ) {
            Ok(node) => node,
            Err(_) => {
                allocator.cancel_failed_allocation();
                return Err(CgroupError::OutOfMemory);
            }
        };

        enum PublishOutcome {
            Retry {
                registry_target: Option<(usize, usize)>,
                children_target: Option<(usize, usize)>,
            },
            Published {
                retired_registry: Option<RetiredAdmittedMapCapacity<CgroupId, CgroupArc>>,
                retired_children: Option<RetiredAdmittedSetCapacity<CgroupId>>,
            },
            Failed {
                retired_registry: Option<RetiredAdmittedMapCapacity<CgroupId, CgroupArc>>,
                retired_children: Option<RetiredAdmittedSetCapacity<CgroupId>>,
                rejected_node: Option<CgroupArc>,
                error: CgroupError,
            },
        }

        // Prepare both detached backings with no cgroup lock held,
        // then revalidate and publish under canonical registry -> children
        // order. Concurrent creators may stale either prepared capacity; the
        // loop retries without mutating membership or dropping an owner under a
        // lock. Publication itself is allocation-free.
        let mut prepared_registry: Option<PreparedAdmittedMapCapacity<CgroupId, CgroupArc>> = None;
        let mut prepared_children: Option<PreparedAdmittedSetCapacity<CgroupId>> = None;
        let mut interleave_sibling = fault.interleave_sibling_once;

        loop {
            let outcome = {
                let mut registry = CGROUP_REGISTRY.write();
                if registry.len() >= MAX_CGROUPS {
                    return Err(CgroupError::CgroupLimit);
                }
                let registered_parent = registry
                    .get(&parent.id)
                    .filter(|candidate| Arc::ptr_eq(candidate, parent))
                    .ok_or(CgroupError::NotFound)?;
                if registered_parent.deleted.load(Ordering::Acquire) {
                    return Err(CgroupError::NotFound);
                }
                let mut children = parent.children.lock();
                if children.contains(&id) || registry.contains_key(&id) {
                    return Err(CgroupError::CgroupLimit);
                }

                let registry_required = registry
                    .len()
                    .checked_add(1)
                    .ok_or(CgroupError::CgroupLimit)?;
                let children_required = children
                    .len()
                    .checked_add(1)
                    .ok_or(CgroupError::CgroupLimit)?;
                let registry_needs_backing = registry.capacity() < registry_required;
                let children_need_backing = children.capacity() < children_required;
                let registry_ready = !registry_needs_backing
                    || prepared_registry
                        .as_ref()
                        .map(|prepared| prepared.capacity() >= registry_required)
                        .unwrap_or(false);
                let children_ready = !children_need_backing
                    || prepared_children
                        .as_ref()
                        .map(|prepared| prepared.capacity() >= children_required)
                        .unwrap_or(false);

                if !registry_ready || !children_ready {
                    PublishOutcome::Retry {
                        registry_target: if !registry_ready {
                            Some((
                                cgroup_metadata_growth_target(
                                    registry.capacity(),
                                    registry_required,
                                )?,
                                registry_required,
                            ))
                        } else {
                            None
                        },
                        children_target: if !children_ready {
                            Some((
                                cgroup_metadata_growth_target(
                                    children.capacity(),
                                    children_required,
                                )?,
                                children_required,
                            ))
                        } else {
                            None
                        },
                    }
                } else {
                    let mut retired_registry = None;
                    let mut retired_children = None;
                    if registry_needs_backing {
                        let prepared = prepared_registry
                            .take()
                            .expect("validated cgroup registry backing disappeared");
                        retired_registry = Some(
                            registry
                                .install_prepared_deferred(prepared)
                                .expect("validated cgroup registry backing rejected"),
                        );
                    }
                    if children_need_backing {
                        let prepared = prepared_children
                            .take()
                            .expect("validated cgroup children backing disappeared");
                        retired_children = Some(
                            children
                                .install_prepared_deferred(prepared)
                                .expect("validated cgroup children backing rejected"),
                        );
                    }

                    children
                        .insert_reserved(id)
                        .unwrap_or_else(|_| panic!("prepared cgroup child slot vanished"));

                    let mut rejected_node = None;
                    let mut fail_error = CgroupError::OutOfMemory;
                    let publication_failed = if fault.fail_after_children_insert {
                        true
                    } else if fault.fail_parent_leaf_full
                        || try_record_cgroup_parent_leaf(id, parent.id).is_err()
                    {
                        fail_error = CgroupError::CgroupLimit;
                        true
                    } else {
                        match registry.insert_unique_reserved(id, node.clone()) {
                            Ok(()) => false,
                            Err((_id, rejected)) => {
                                remove_cgroup_parent_leaf(id);
                                rejected_node = Some(rejected);
                                true
                            }
                        }
                    };

                    if publication_failed {
                        assert!(
                            children.remove_retaining_capacity(&id),
                            "cgroup child rollback lost published id"
                        );
                        let retired_children = retired_children.map(|retired| {
                            children
                                .restore_retired_deferred(retired)
                                .unwrap_or_else(|_| panic!("cgroup child backing rollback failed"))
                        });
                        let retired_registry = retired_registry.map(|retired| {
                            registry
                                .restore_retired_deferred(retired)
                                .unwrap_or_else(|_| {
                                    panic!("cgroup registry backing rollback failed")
                                })
                        });
                        PublishOutcome::Failed {
                            retired_registry,
                            retired_children,
                            rejected_node,
                            error: fail_error,
                        }
                    } else {
                        PublishOutcome::Published {
                            retired_registry,
                            retired_children,
                        }
                    }
                }
            };

            match outcome {
                PublishOutcome::Retry {
                    registry_target,
                    children_target,
                } => {
                    if let Some((target, required)) = registry_target {
                        drop(prepared_registry.take());
                        if fault.check_prepare_unlocked {
                            assert!(
                                CGROUP_REGISTRY.try_write().is_some(),
                                "RF180-45 registry backing prepared under registry lock"
                            );
                            assert!(
                                parent.children.try_lock().is_some(),
                                "RF180-45 registry backing prepared under children lock"
                            );
                        }
                        if fault.fail_registry_prepare {
                            return Err(CgroupError::OutOfMemory);
                        }
                        prepared_registry =
                            Some(prepare_map_capacity_with_fallback(target, required)?);
                    }
                    if let Some((target, required)) = children_target {
                        drop(prepared_children.take());
                        if fault.check_prepare_unlocked {
                            assert!(
                                CGROUP_REGISTRY.try_write().is_some(),
                                "RF180-45 child backing prepared under registry lock"
                            );
                            assert!(
                                parent.children.try_lock().is_some(),
                                "RF180-45 child backing prepared under children lock"
                            );
                        }
                        if fault.fail_children_prepare {
                            return Err(CgroupError::OutOfMemory);
                        }
                        prepared_children =
                            Some(prepare_set_capacity_with_fallback(target, required)?);
                    }

                    if interleave_sibling {
                        interleave_sibling = false;
                        // Fill the just-observed child capacity completely.
                        // The outer candidate is then provably stale and must
                        // take the retry leg on its next revalidation.
                        let sibling_count = prepared_children
                            .as_ref()
                            .map(|prepared| prepared.capacity())
                            .unwrap_or(1)
                            .max(1);
                        for _ in 0..sibling_count {
                            let sibling = Self::new_child_with_fault(
                                parent,
                                controllers,
                                CgroupCreateFault::default(),
                            )?;
                            drop(sibling);
                        }
                    }
                }
                PublishOutcome::Published {
                    retired_registry,
                    retired_children,
                } => {
                    drop(prepared_registry.take());
                    drop(prepared_children.take());
                    drop(retired_registry);
                    drop(retired_children);
                    {
                        let _cpuset_guard = CGROUP_CPUSET_CONFIG_LOCK.lock();
                        if !node.deleted.load(Ordering::Acquire) {
                            node.cpuset_cpus_effective.store(
                                parent.cpuset_cpus_effective.load(Ordering::Acquire),
                                Ordering::Release,
                            );
                            node.cpuset_mems_effective.store(
                                parent.cpuset_mems_effective.load(Ordering::Acquire),
                                Ordering::Release,
                            );
                        }
                    }
                    return Ok(node);
                }
                PublishOutcome::Failed {
                    retired_registry,
                    retired_children,
                    rejected_node,
                    error,
                } => {
                    drop(prepared_registry.take());
                    drop(prepared_children.take());
                    drop(retired_registry);
                    drop(retired_children);
                    drop(rejected_node);
                    return Err(error);
                }
            }
        }
    }

    /// Attaches a task to this cgroup.
    ///
    /// Enforces the pids.max limit if the PIDs controller is enabled.
    ///
    /// # Errors
    ///
    /// * `NotFound` - Cgroup is being deleted
    /// * `TaskAlreadyAttached` - Task is already in this cgroup
    /// * `PidsLimitExceeded` - Would exceed pids.max
    ///
    /// # R90-3 FIX: Atomic pids.max enforcement
    ///
    /// Uses fetch_update CAS to atomically check-and-increment pids counters,
    /// preventing concurrent attach bypassing pids.max limits.
    pub fn attach_task(&self, task: TaskId) -> Result<(), CgroupError> {
        self.attach_task_impl(task)
    }

    fn attach_task_impl(&self, task: TaskId) -> Result<(), CgroupError> {
        let mut prepared_membership: Option<PreparedAdmittedSetCapacity<TaskId>> = None;
        loop {
            // Block attaches once deletion has started. Rechecked
            // under the membership lock after every detached prepare.
            if self.deleted.load(Ordering::Acquire) {
                return Err(CgroupError::NotFound);
            }

            let mut procs = self.processes.lock();
            if self.deleted.load(Ordering::Acquire) {
                return Err(CgroupError::NotFound);
            }
            if procs.contains(&task) {
                return Err(CgroupError::TaskAlreadyAttached);
            }
            let required = procs
                .len()
                .checked_add(1)
                .ok_or(CgroupError::PidsLimitExceeded)?;
            if required > CGROUP_TASK_CAPACITY {
                self.stats.record_pids_max_event();
                return Err(CgroupError::PidsLimitExceeded);
            }
            if procs.capacity() < required
                && !prepared_membership
                    .as_ref()
                    .map(|prepared| prepared.capacity() >= required)
                    .unwrap_or(false)
            {
                let target = cgroup_task_growth_target(procs.capacity(), required)?;
                drop(procs);
                drop(prepared_membership.take());
                prepared_membership = Some(prepare_set_capacity_with_fallback(target, required)?);
                continue;
            }

            // Fast path for root cgroup (`depth == 0`): no parent ancestors exist,
            // avoiding `[Option<CgroupArc>; MAX_CGROUP_DEPTH + 1]` init and parent walk.
            if self.depth == 0 {
                let self_limit = if self.controllers.contains(CgroupControllers::PIDS) {
                    self.limits.lock().pids_max
                } else {
                    None
                };
                if try_increment_pids(&self.stats, self_limit).is_err() {
                    self.stats.record_pids_max_event();
                    drop(procs);
                    return Err(CgroupError::PidsLimitExceeded);
                }
                let mut retired = None;
                if procs.capacity() < required {
                    retired = Some(
                        procs
                            .install_prepared_deferred(
                                prepared_membership
                                    .take()
                                    .expect("validated cgroup task backing disappeared"),
                            )
                            .expect("validated cgroup task backing rejected"),
                    );
                }
                if procs.insert_reserved(task).is_err() {
                    self.stats.decrement_pids();
                    let retired = retired.map(|old| {
                        procs
                            .restore_retired_deferred(old)
                            .unwrap_or_else(|_| panic!("cgroup task backing rollback failed"))
                    });
                    drop(procs);
                    drop(retired);
                    return Err(CgroupError::OutOfMemory);
                }
                drop(procs);
                drop(retired);
                drop(prepared_membership);
                return Ok(());
            }

            // Hierarchical PIDs enforcement with atomic
            // charging. The fixed ancestor storage and all limit snapshots are
            // allocation-free while membership is serialized.
            let mut ancestors: [Option<CgroupArc>; MAX_CGROUP_DEPTH as usize + 1] =
                core::array::from_fn(|_| None);
            let mut ancestor_count = 0usize;
            let mut depth: u32 = 0;
            let mut cursor = self.parent();
            while let Some(parent) = cursor {
                if ancestor_count == ancestors.len() {
                    drop(procs);
                    return Err(CgroupError::DepthLimit);
                }
                ancestors[ancestor_count] = Some(parent.clone());
                ancestor_count += 1;
                if depth >= MAX_CGROUP_DEPTH {
                    break;
                }
                depth = depth.saturating_add(1);
                cursor = parent.parent();
            }

            let self_limit = if self.controllers.contains(CgroupControllers::PIDS) {
                self.limits.lock().pids_max
            } else {
                None
            };
            let mut ancestor_limits = [None; MAX_CGROUP_DEPTH as usize + 1];
            for (index, ancestor) in ancestors[..ancestor_count].iter().enumerate() {
                let Some(ancestor) = ancestor.as_ref() else {
                    drop(procs);
                    return Err(CgroupError::OutOfMemory);
                };
                ancestor_limits[index] = if ancestor.controllers.contains(CgroupControllers::PIDS) {
                    ancestor.limits.lock().pids_max
                } else {
                    None
                };
            }

            let Ok(self_new_pids) = try_increment_pids(&self.stats, self_limit) else {
                self.stats.record_pids_max_event();
                drop(procs);
                return Err(CgroupError::PidsLimitExceeded);
            };

            let mut charged_ancestors = 0usize;
            let mut ancestor_new_pids = [0u64; MAX_CGROUP_DEPTH as usize + 1];
            for index in 0..ancestor_count {
                let Some(ancestor) = ancestors[index].as_ref() else {
                    self.stats.decrement_pids();
                    for rollback in 0..charged_ancestors {
                        if let Some(node) = ancestors[rollback].as_ref() {
                            node.stats.decrement_pids();
                        }
                    }
                    drop(procs);
                    return Err(CgroupError::OutOfMemory);
                };
                match try_increment_pids(&ancestor.stats, ancestor_limits[index]) {
                    Ok(new_pids) => {
                        ancestor_new_pids[index] = new_pids;
                    }
                    Err(()) => {
                        ancestor.stats.record_pids_max_event();
                        self.stats.decrement_pids();
                        for rollback in 0..charged_ancestors {
                            if let Some(node) = ancestors[rollback].as_ref() {
                                node.stats.decrement_pids();
                            }
                        }
                        drop(procs);
                        return Err(CgroupError::PidsLimitExceeded);
                    }
                }
                charged_ancestors += 1;
            }

            let mut retired = None;
            if procs.capacity() < required {
                retired = Some(
                    procs
                        .install_prepared_deferred(
                            prepared_membership
                                .take()
                                .expect("validated cgroup task backing disappeared"),
                        )
                        .expect("validated cgroup task backing rejected"),
                );
            }
            if procs.insert_reserved(task).is_err() {
                self.stats.decrement_pids();
                for index in 0..charged_ancestors {
                    if let Some(node) = ancestors[index].as_ref() {
                        node.stats.decrement_pids();
                    }
                }
                let retired = retired.map(|old| {
                    procs
                        .restore_retired_deferred(old)
                        .unwrap_or_else(|_| panic!("cgroup task backing rollback failed"))
                });
                drop(procs);
                drop(retired);
                return Err(CgroupError::OutOfMemory);
            }

            // Full attach committed across all levels; only now update pids.peak.
            self.stats.update_pids_peak(self_new_pids);
            for index in 0..charged_ancestors {
                if let Some(node) = ancestors[index].as_ref() {
                    node.stats.update_pids_peak(ancestor_new_pids[index]);
                }
            }

            drop(procs);
            drop(retired);
            drop(prepared_membership.take());
            return Ok(());
        }
    }

    /// Detaches a task from this cgroup.
    ///
    /// # Errors
    ///
    /// * `TaskNotAttached` - Task is not in this cgroup
    pub fn detach_task(&self, task: TaskId) -> Result<(), CgroupError> {
        self.detach_task_impl(task)
    }

    fn detach_task_impl(&self, task: TaskId) -> Result<(), CgroupError> {
        // Collect ancestors before detaching for hierarchical count update
        let mut ancestors: [Option<CgroupArc>; MAX_CGROUP_DEPTH as usize + 1] =
            core::array::from_fn(|_| None);
        let mut ancestor_count = 0usize;
        // Bound the ancestor collection by MAX_CGROUP_DEPTH (mirrors
        // the other cgroup ancestor walks) so a corrupted/cyclic parent chain
        // cannot spin forever. Depth-capped at create time, so legitimate chains fit.
        let mut depth: u32 = 0;
        let mut cursor = self.parent();
        while let Some(p) = cursor {
            if ancestor_count == ancestors.len() {
                return Err(CgroupError::DepthLimit);
            }
            ancestors[ancestor_count] = Some(p.clone());
            ancestor_count += 1;
            if depth >= MAX_CGROUP_DEPTH {
                break;
            }
            depth = depth.saturating_add(1);
            cursor = p.parent();
        }

        let mut procs = self.processes.lock();

        if !procs.remove_retaining_capacity(&task) {
            return Err(CgroupError::TaskNotAttached);
        }
        let retired = procs.take_empty_capacity();

        self.stats.decrement_pids();

        // Decrement ancestor counts for hierarchical tracking
        for ancestor in ancestors[..ancestor_count].iter().flatten() {
            ancestor.stats.decrement_pids();
        }

        drop(procs);
        drop(retired);
        Ok(())
    }

    /// Updates resource limits for this cgroup.
    ///
    /// Only fields that are `Some` in the input are updated.
    ///
    /// # Errors
    ///
    /// * `ControllerDisabled` - Limit requires a controller not enabled
    /// * `InvalidLimit` - Value is invalid (e.g., zero weight/period)
    pub fn set_limit(&self, updated: CgroupLimits) -> Result<(), CgroupError> {
        // Validate controller availability
        if updated.cpu_weight.is_some() || updated.cpu_max.is_some() {
            if !self.controllers.contains(CgroupControllers::CPU) {
                return Err(CgroupError::ControllerDisabled);
            }
        }
        if updated.memory_min.is_some()
            || updated.memory_low.is_some()
            || updated.memory_oom_group.is_some()
        {
            // Linux CFTYPE_NOT_ON_ROOT: protection & oom.group apply to non-root cgroups only.
            if self.id == 0 {
                return Err(CgroupError::InvalidLimit);
            }
        }
        if updated.memory_max.is_some()
            || updated.memory_high.is_some()
            || updated.memory_min.is_some()
            || updated.memory_low.is_some()
            || updated.memory_oom_group.is_some()
        {
            if !self.controllers.contains(CgroupControllers::MEMORY) {
                return Err(CgroupError::ControllerDisabled);
            }
        }
        if updated.pids_max.is_some() {
            if !self.controllers.contains(CgroupControllers::PIDS) {
                return Err(CgroupError::ControllerDisabled);
            }
        }
        if updated.io_max_bytes_per_sec.is_some() || updated.io_max_iops_per_sec.is_some() {
            // Linux CFTYPE_NOT_ON_ROOT: io.max applies to non-root cgroups only.
            if self.id == 0 {
                return Err(CgroupError::InvalidLimit);
            }
            if !self.controllers.contains(CgroupControllers::IO) {
                return Err(CgroupError::ControllerDisabled);
            }
        }
        // J2-7/8/10: new resource limits require their controllers to be enabled.
        if updated.fds_max.is_some() {
            if !self.controllers.contains(CgroupControllers::FILES) {
                return Err(CgroupError::ControllerDisabled);
            }
        }
        if updated.ports_max.is_some() {
            if !self.controllers.contains(CgroupControllers::NET) {
                return Err(CgroupError::ControllerDisabled);
            }
        }
        if updated.vfs_dir_max.is_some() {
            if !self.controllers.contains(CgroupControllers::MEMORY) {
                return Err(CgroupError::ControllerDisabled);
            }
        }

        // Validate CPU weight (1-10000)
        if let Some(weight) = updated.cpu_weight {
            if weight == 0 || weight > 10000 {
                return Err(CgroupError::InvalidLimit);
            }
        }

        // Validate CPU quota (period > 0, max > 0, no overflow when converting to ns)
        if let Some((max, period)) = updated.cpu_max {
            if period == 0 || max == 0 {
                return Err(CgroupError::InvalidLimit);
            }
            // Cap values to prevent saturating_mul(1_000) overflow
            // in the enforcement path (charge_cpu_quota). u64::MAX is exempt
            // as it means "unlimited".  1_000_000_000_000 µs ≈ 11.5 days.
            const MAX_CPU_US: u64 = 1_000_000_000_000;
            if max != u64::MAX && max > MAX_CPU_US {
                return Err(CgroupError::InvalidLimit);
            }
            if period > MAX_CPU_US {
                return Err(CgroupError::InvalidLimit);
            }
        }

        // Validate IO limits (must be non-zero if provided)
        if let Some(bps) = updated.io_max_bytes_per_sec {
            if bps == 0 {
                return Err(CgroupError::InvalidLimit);
            }
        }
        if let Some(iops) = updated.io_max_iops_per_sec {
            if iops == 0 {
                return Err(CgroupError::InvalidLimit);
            }
        }

        // Preflight IO generation capacity BEFORE publishing any limit updates
        // so `set_limit` remains transactional on `next_gen` exhaustion.
        if updated.io_max_bytes_per_sec.is_some() || updated.io_max_iops_per_sec.is_some() {
            let bps_update = updated
                .io_max_bytes_per_sec
                .map(|v| (v != u64::MAX).then_some(v));
            let iops_update = updated
                .io_max_iops_per_sec
                .map(|v| (v != u64::MAX).then_some(v));
            self.io_throttle
                .check_apply_limit_capacity(bps_update, iops_update)?;
        }

        // Apply updates
        let mut wake_unthrottled = false;
        {
            let mut limits = self.limits.lock();
            if updated.io_max_bytes_per_sec.is_some() || updated.io_max_iops_per_sec.is_some() {
                let bps_update = updated
                    .io_max_bytes_per_sec
                    .map(|v| (v != u64::MAX).then_some(v));
                let iops_update = updated
                    .io_max_iops_per_sec
                    .map(|v| (v != u64::MAX).then_some(v));
                let io_relaxed =
                    self.io_throttle
                        .apply_limit(bps_update, iops_update, io_throttle_now_ns())?;
                wake_unthrottled |= io_relaxed;
            }
            if let Some(v) = updated.cpu_weight {
                limits.cpu_weight = Some(v);
                self.cpu_weight_atomic.store(v, Ordering::Release);
                bump_cpu_weight_generation();
            }
            if let Some(v) = updated.cpu_max {
                limits.cpu_max = Some(v);
                wake_unthrottled |= self.cpu_quota.apply_limit(v.0, v.1);
            }
            if let Some(v) = updated.memory_max {
                limits.memory_max = Some(v);
                self.memory_max_atomic.store(v, Ordering::Release);
            }
            if let Some(v) = updated.memory_high {
                limits.memory_high = Some(v);
                self.memory_high_atomic.store(v, Ordering::Release);
            }
            if let Some(v) = updated.memory_min {
                limits.memory_min = Some(v);
                self.memory_min_atomic.store(v, Ordering::Release);
            }
            if let Some(v) = updated.memory_low {
                limits.memory_low = Some(v);
                self.memory_low_atomic.store(v, Ordering::Release);
            }
            if let Some(v) = updated.memory_oom_group {
                limits.memory_oom_group = Some(v);
                self.memory_oom_group_atomic.store(v, Ordering::Release);
            }
            if let Some(v) = updated.pids_max {
                limits.pids_max = Some(v);
            }
            if let Some(v) = updated.io_max_bytes_per_sec {
                limits.io_max_bytes_per_sec = if v == u64::MAX { None } else { Some(v) };
            }
            if let Some(v) = updated.io_max_iops_per_sec {
                limits.io_max_iops_per_sec = if v == u64::MAX { None } else { Some(v) };
            }
            if let Some(v) = updated.fds_max {
                limits.fds_max = Some(v);
            }
            if let Some(v) = updated.ports_max {
                limits.ports_max = Some(v);
            }
            if let Some(v) = updated.vfs_dir_max {
                limits.vfs_dir_max = Some(v);
            }
        }
        if wake_unthrottled {
            let _ = crate::signal::kernel_kick_reschedule();
        }

        Ok(())
    }

    /// Lock-free read of `(memory_max, memory_high)` (`u64::MAX` encodes `None`).
    #[inline]
    fn memory_limits_atomic(&self) -> (Option<u64>, Option<u64>) {
        let max_raw = self.memory_max_atomic.load(Ordering::Acquire);
        let high_raw = self.memory_high_atomic.load(Ordering::Acquire);
        (
            (max_raw != u64::MAX).then_some(max_raw),
            (high_raw != u64::MAX).then_some(high_raw),
        )
    }

    /// Returns a snapshot of current statistics (including live CPU quota stats).
    pub fn get_stats(&self) -> CgroupStatsSnapshot {
        let mut snap = self.stats.snapshot();
        let (nr_periods, nr_throttled, throttled_ns) = self.cpu_quota.snapshot_stats();
        snap.cpu_nr_periods = nr_periods;
        snap.cpu_nr_throttled = nr_throttled;
        snap.cpu_throttled_ns = throttled_ns;
        snap
    }

    /// Configure a Linux cgroup v2 per-device directional `io.max` rule.
    ///
    /// Each field is `None` (preserve existing value), `Some(None)` (`"max"` /
    /// clear limit), or `Some(Some(rate))` (set finite rate > 0).
    pub fn set_io_max_device_limit(
        &self,
        dev: IoDeviceKey,
        rbps: Option<Option<u64>>,
        wbps: Option<Option<u64>>,
        riops: Option<Option<u64>>,
        wiops: Option<Option<u64>>,
    ) -> Result<(), CgroupError> {
        if self.id == 0 || dev == IoDeviceKey::WILDCARD {
            return Err(CgroupError::InvalidLimit);
        }
        if !self.controllers.contains(CgroupControllers::IO) {
            return Err(CgroupError::ControllerDisabled);
        }
        for val in [rbps, wbps, riops, wiops].into_iter().flatten().flatten() {
            if val == 0 {
                return Err(CgroupError::InvalidLimit);
            }
        }
        let norm = |opt: Option<Option<u64>>| opt.map(|inner| inner.filter(|&v| v != u64::MAX));
        let relaxed = self.io_throttle.apply_device_limit(
            dev,
            norm(rbps),
            norm(wbps),
            norm(riops),
            norm(wiops),
            io_throttle_now_ns(),
        )?;
        if relaxed {
            let _ = crate::signal::kernel_kick_reschedule();
        }
        Ok(())
    }

    /// Enforce delegated-subtree ancestor boundaries for a per-device directional
    /// `io.max` update: a non-root delegate cannot raise or clear a limit past
    /// any active ancestor's effective limit on that device and direction.
    pub fn check_io_max_device_boundary(
        &self,
        dev: IoDeviceKey,
        rbps: Option<Option<u64>>,
        wbps: Option<Option<u64>>,
        riops: Option<Option<u64>>,
        wiops: Option<Option<u64>>,
    ) -> Result<(), CgroupError> {
        let mut eff_rbps: Option<u64> = None;
        let mut eff_wbps: Option<u64> = None;
        let mut eff_riops: Option<u64> = None;
        let mut eff_wiops: Option<u64> = None;
        let mut depth: u32 = 0;
        let mut cursor = self.parent();
        while let Some(ancestor) = cursor {
            let inner = ancestor.io_throttle.state.lock();
            if let Some(v) = inner.aggregate.bps.filter(|&x| x != u64::MAX) {
                eff_rbps = Some(eff_rbps.map_or(v, |e| e.min(v)));
                eff_wbps = Some(eff_wbps.map_or(v, |e| e.min(v)));
            }
            if let Some(v) = inner.aggregate.iops.filter(|&x| x != u64::MAX) {
                eff_riops = Some(eff_riops.map_or(v, |e| e.min(v)));
                eff_wiops = Some(eff_wiops.map_or(v, |e| e.min(v)));
            }
            if let Some(entry) = inner.devices.as_slice().iter().find(|e| e.dev == dev) {
                if let Some(v) = entry.read.bps.filter(|&x| x != u64::MAX) {
                    eff_rbps = Some(eff_rbps.map_or(v, |e| e.min(v)));
                }
                if let Some(v) = entry.write.bps.filter(|&x| x != u64::MAX) {
                    eff_wbps = Some(eff_wbps.map_or(v, |e| e.min(v)));
                }
                if let Some(v) = entry.read.iops.filter(|&x| x != u64::MAX) {
                    eff_riops = Some(eff_riops.map_or(v, |e| e.min(v)));
                }
                if let Some(v) = entry.write.iops.filter(|&x| x != u64::MAX) {
                    eff_wiops = Some(eff_wiops.map_or(v, |e| e.min(v)));
                }
            }
            drop(inner);
            if depth >= MAX_CGROUP_DEPTH {
                break;
            }
            depth = depth.saturating_add(1);
            cursor = ancestor.parent();
        }
        let check = |req: Option<Option<u64>>, eff: Option<u64>| -> Result<(), CgroupError> {
            let Some(req_val) = req else {
                return Ok(());
            };
            let Some(bound) = eff else {
                return Ok(());
            };
            match req_val {
                None => Err(CgroupError::PermissionDenied),
                Some(v) if v == u64::MAX || v > bound => Err(CgroupError::PermissionDenied),
                Some(_) => Ok(()),
            }
        };
        check(rbps, eff_rbps)?;
        check(wbps, eff_wbps)?;
        check(riops, eff_riops)?;
        check(wiops, eff_wiops)?;
        Ok(())
    }

    /// Snapshot all configured per-device `io.max` rules (sorted by `(major, minor)`).
    pub fn io_max_device_rules(&self) -> [Option<IoDeviceLimitSnapshot>; MAX_IO_DEVICE_LIMITS] {
        let mut out = [None; MAX_IO_DEVICE_LIMITS];
        let inner = self.io_throttle.state.lock();
        for (i, entry) in inner
            .devices
            .as_slice()
            .iter()
            .take(MAX_IO_DEVICE_LIMITS)
            .enumerate()
        {
            out[i] = Some(entry.snapshot());
        }
        out
    }

    /// Snapshot per-device `io.stat` counters (sorted by `(major, minor)`), plus
    /// an optional non-zero `0:0` overflow entry if >16 devices or OOM occurred.
    pub fn io_device_stats_snapshot(&self) -> [Option<IoDeviceStatEntry>; MAX_IO_DEVICE_STATS + 1] {
        let mut out = [None; MAX_IO_DEVICE_STATS + 1];
        let stats = self.stats.io_dev_stats.lock();
        let mut count = 0usize;
        for entry in stats.entries.as_slice().iter().take(MAX_IO_DEVICE_STATS) {
            out[count] = Some(*entry);
            count += 1;
        }
        if !stats.overflow.is_zero() {
            out[count] = Some(stats.overflow);
        }
        out
    }

    /// Register a PSI threshold trigger (`some`/`full <stall_us> <window_us>`) on
    /// this cgroup for `resource`, flushing any active IO stall before taking the
    /// Register a PSI threshold trigger bound to a pre-allocated stable per-open `trigger_id`.
    pub fn register_psi_trigger_with_id(
        &self,
        resource: PsiResource,
        trigger_id: u64,
        is_full: bool,
        stall_us: u64,
        window_us: u64,
    ) -> Result<(), CgroupError> {
        let now_ns = io_throttle_now_ns();
        if resource == PsiResource::Io {
            self.flush_active_io_psi_at(now_ns);
        }
        self.stats
            .psi
            .resource(resource)
            .register_trigger_with_id(trigger_id, is_full, stall_us, window_us, now_ns)
    }

    /// baseline so pre-registration stall time never triggers a new subscription.
    /// Returns the unique per-open `trigger_id`.
    pub fn register_psi_trigger(
        &self,
        resource: PsiResource,
        is_full: bool,
        stall_us: u64,
        window_us: u64,
    ) -> Result<u64, CgroupError> {
        let now_ns = io_throttle_now_ns();
        if resource == PsiResource::Io {
            self.flush_active_io_psi_at(now_ns);
        }
        self.stats
            .psi
            .resource(resource)
            .register_trigger(is_full, stall_us, window_us, now_ns)
    }

    /// Unregister a per-open PSI trigger on final descriptor close and detach
    /// any matching epoll watches.
    pub fn unregister_psi_trigger(&self, resource: PsiResource, trigger_id: u64) -> bool {
        let removed = self
            .stats
            .psi
            .resource(resource)
            .unregister_trigger(trigger_id);
        crate::epoll::detach_watches_for_psi_trigger(trigger_id);
        removed
    }

    /// Returns `true` if `trigger_id` is currently registered on `(self, resource)`.
    pub fn has_psi_trigger(&self, resource: PsiResource, trigger_id: u64) -> bool {
        self.stats.psi.resource(resource).has_trigger(trigger_id)
    }

    /// Non-consuming probe returning `None` (unregistered), `Some(None)` (not fired),
    /// or `Some(Some(event_gen))` (pending fired event generation).
    pub fn probe_psi_trigger_gen(
        &self,
        resource: PsiResource,
        trigger_id: u64,
    ) -> Option<Option<u64>> {
        let now_ns = io_throttle_now_ns();
        if resource == PsiResource::Io {
            self.flush_active_io_psi_at(now_ns);
        }
        self.stats
            .psi
            .resource(resource)
            .probe_trigger_gen(trigger_id, now_ns)
    }

    /// Consume a pending PSI event ONLY if its current generation matches `expected_gen`.
    pub fn consume_psi_trigger_if_gen(
        &self,
        resource: PsiResource,
        trigger_id: u64,
        expected_gen: u64,
    ) -> bool {
        self.stats
            .psi
            .resource(resource)
            .consume_trigger_if_gen(trigger_id, expected_gen)
    }

    /// Evaluate and query a specific per-open PSI trigger (`trigger_id`).
    pub fn poll_psi_trigger(&self, resource: PsiResource, trigger_id: u64, consume: bool) -> bool {
        let now_ns = io_throttle_now_ns();
        if resource == PsiResource::Io {
            self.flush_active_io_psi_at(now_ns);
        }
        self.stats
            .psi
            .resource(resource)
            .poll_trigger(trigger_id, now_ns, consume)
    }

    /// Returns `true` if any registered PSI trigger on `(self, resource)` has fired.
    pub fn has_fired_psi_trigger(&self, resource: PsiResource) -> bool {
        let now_ns = io_throttle_now_ns();
        if resource == PsiResource::Io {
            self.flush_active_io_psi_at(now_ns);
        }
        self.stats.psi.resource(resource).evaluate_triggers(now_ns)
    }

    #[inline]
    fn has_any_psi_trigger(&self) -> bool {
        self.stats.psi.cpu.has_triggers.load(Ordering::Acquire)
            || self.stats.psi.memory.has_triggers.load(Ordering::Acquire)
            || self.stats.psi.io.has_triggers.load(Ordering::Acquire)
    }

    /// Linux-compatible `io.pressure full` subtree count executed strictly
    /// OUTSIDE `self.io_psi_tracker` lock in task context. Returns
    /// `Some(other_runnable_count)` (`0` => full pressure) or `None` if a PCB
    /// lock contended or untracked stalled identities made classification
    /// indeterminate. Uses [`Process::is_effectively_runnable_at`] so sleeping
    /// (`sleep_until_tick`/`sleep_until_ns`) and scheduler-stopped tasks never
    /// suppress `io.pressure full`.
    fn io_psi_count_other_runnable_outside_lock(
        &self,
        inline_stalled: &[u64],
        overflow_stalled: Option<&AdmittedVec<u64>>,
        has_untracked: bool,
    ) -> Option<u32> {
        let is_stalled = |tid: u64| -> bool {
            inline_stalled.contains(&tid)
                || overflow_stalled.is_some_and(|ov| ov.as_slice().contains(&tid))
        };
        let now_tick = crate::get_ticks();
        fn count_other_runnable_in_node(
            node: &CgroupNode,
            is_stalled: &dyn Fn(u64) -> bool,
            has_untracked: bool,
            now_tick: u64,
            depth: u32,
        ) -> Option<u32> {
            let mut stack_pids = [0u64; 32];
            let mut stack_len = 0usize;
            let mut heap_pids: Option<AdmittedVec<u64>> = None;
            {
                let procs = node.processes.lock();
                if procs.len() <= stack_pids.len() {
                    for &tid in procs.iter() {
                        stack_pids[stack_len] = tid;
                        stack_len += 1;
                    }
                } else {
                    let mut v = AdmittedVec::new(HeapClass::Cgroup);
                    v.try_reserve_exact(procs.len()).ok()?;
                    for &tid in procs.iter() {
                        let _ = v.try_push(tid);
                    }
                    heap_pids = Some(v);
                }
            }
            let pid_slice: &[u64] = match heap_pids.as_ref() {
                Some(v) => v.as_slice(),
                None => &stack_pids[..stack_len],
            };
            let mut count = 0u32;
            for &tid in pid_slice {
                if is_stalled(tid) {
                    continue;
                }
                let proc_arc =
                    if cpu_local::try_current_online_cpu_in_irq_context().unwrap_or(false) {
                        crate::process::try_get_process(tid as usize)?
                    } else {
                        crate::process::get_process(tid as usize)
                    };
                if let Some(proc_arc) = proc_arc {
                    let mut locked = None;
                    for _ in 0..8 {
                        if let Some(g) = proc_arc.try_lock() {
                            locked = Some(g);
                            break;
                        }
                        core::hint::spin_loop();
                    }
                    let proc = locked?;
                    if proc.is_effectively_runnable_at(now_tick) {
                        if has_untracked {
                            return None;
                        }
                        count = count.saturating_add(1);
                    }
                }
            }
            let mut stack_children = [0u64; 16];
            let mut child_len = 0usize;
            let mut heap_children: Option<AdmittedVec<u64>> = None;
            {
                let children = node.children.lock();
                if children.is_empty() {
                    return Some(count);
                }
                if children.len() <= stack_children.len() {
                    for &cid in children.iter() {
                        stack_children[child_len] = cid;
                        child_len += 1;
                    }
                } else {
                    let mut v = AdmittedVec::new(HeapClass::Cgroup);
                    v.try_reserve_exact(children.len()).ok()?;
                    for &cid in children.iter() {
                        let _ = v.try_push(cid);
                    }
                    heap_children = Some(v);
                }
            }
            if depth >= MAX_CGROUP_DEPTH {
                return None;
            }
            let child_slice: &[u64] = match heap_children.as_ref() {
                Some(v) => v.as_slice(),
                None => &stack_children[..child_len],
            };
            for &child_id in child_slice {
                let child = if cpu_local::try_current_online_cpu_in_irq_context().unwrap_or(false) {
                    try_lookup_cgroup(child_id)?
                } else {
                    match lookup_cgroup(child_id) {
                        Some(c) => c,
                        None => continue,
                    }
                };
                count = count.saturating_add(count_other_runnable_in_node(
                    &child,
                    is_stalled,
                    has_untracked,
                    now_tick,
                    depth + 1,
                )?);
            }
            Some(count)
        }
        count_other_runnable_in_node(self, &is_stalled, has_untracked, now_tick, 0)
    }

    #[inline]
    fn sync_stalled_pid_hints_locked(&self, tr: &IoPsiStallTracker) {
        let len = tr.stalled_task_len;
        let overflow = len > self.io_psi_stalled_pid_hints.len()
            || !tr.overflow_tasks.is_empty()
            || tr.stalled_anon_tasks > 0;
        self.io_psi_stalled_hints_overflow
            .store(overflow, Ordering::Release);
        for i in 0..self.io_psi_stalled_pid_hints.len() {
            let pid = if i < len { tr.stalled_tasks[i].0 } else { 0 };
            self.io_psi_stalled_pid_hints[i].store(pid, Ordering::Release);
        }
    }

    #[inline]
    fn is_stalled_pid_hint(&self, pid: Option<u64>) -> bool {
        let Some(p) = pid.filter(|&v| v != 0) else {
            return false;
        };
        for slot in &self.io_psi_stalled_pid_hints {
            if slot.load(Ordering::Acquire) == p {
                return true;
            }
        }
        false
    }

    /// Record a runnable-state transition into this node's coalesced overflow
    /// summary without blocking or acquiring `io_psi_tracker`. Returns `true`
    /// if captured cleanly, or `false` on contention / untracked stall overflow.
    fn try_record_psi_overflow_event(
        &self,
        pid: Option<u64>,
        became_runnable: bool,
        seq: u64,
        now_ns: u64,
    ) -> bool {
        if self.io_psi_stalled_hints_overflow.load(Ordering::Acquire) {
            return false;
        }
        if self.is_stalled_pid_hint(pid) {
            return true;
        }
        let Some(mut ov) = self.io_psi_overflow.try_lock() else {
            return false;
        };
        ov.record(became_runnable, seq, now_ns);
        self.psi_overflow_pending.store(true, Ordering::Release);
        true
    }

    /// Drain and settle any coalesced per-node overflow transitions under
    /// `io_psi_tracker.lock()`. Must only run once earlier global ring entries
    /// have been drained (`PENDING_PSI_STATE_COUNT == 0 && !PENDING_PSI_DRAINING`).
    fn drain_psi_overflow_locked(&self, tr: &mut IoPsiStallTracker) {
        if !self.psi_overflow_pending.load(Ordering::Acquire) {
            return;
        }
        if PENDING_PSI_STATE_COUNT.load(Ordering::Acquire) != 0
            || PENDING_PSI_DRAINING.load(Ordering::Acquire)
        {
            return;
        }
        let ov = {
            let mut guard = self.io_psi_overflow.lock();
            let taken = guard.take();
            self.psi_overflow_pending.store(false, Ordering::Release);
            taken
        };
        if !ov.active {
            return;
        }
        tr.state_epoch = tr.state_epoch.wrapping_add(1);
        if ov.last_seq != 0 {
            tr.last_applied_seq = tr.last_applied_seq.max(ov.last_seq);
        }
        if !tr.has_sync_task_stall() {
            return;
        }
        // 1. Settle `[tr.last_update_ns, ov.first_ts_ns]` using the exact state
        //    left by the last global-ring event immediately before overflow began.
        if ov.first_ts_ns > tr.last_update_ns {
            let dt0 = ov.first_ts_ns - tr.last_update_ns;
            let full0 = if tr.prev_is_full {
                let prev_unres = core::mem::take(&mut tr.unresolved_full_ns);
                dt0.saturating_add(prev_unres)
            } else {
                if tr.full_state_dirty {
                    tr.unresolved_full_ns = tr.unresolved_full_ns.saturating_add(dt0);
                }
                0
            };
            self.stats.psi.io.record_stall_deferred_only(dt0, full0);
            tr.last_update_ns = tr.last_update_ns.max(ov.first_ts_ns);
        }
        // 2. Settle `[tr.last_update_ns, ov.last_ts_ns]` from the exact relative-delta
        //    histogram and update `known_other_runnable` / `prev_is_full`.
        let dt_ov = ov.last_ts_ns.saturating_sub(tr.last_update_ns);
        let exact_r0 = tr
            .known_other_runnable
            .filter(|&r| (r as usize) < PSI_OVERFLOW_HIST_LEVELS)
            .filter(|_| !ov.out_of_order && !tr.has_untracked_stalled());
        if let Some(r0) = exact_r0 {
            if dt_ov > 0 {
                let full_ov = ov.time_at_le_neg[r0 as usize].min(dt_ov);
                self.stats.psi.io.record_stall_deferred_only(dt_ov, full_ov);
            }
            let next_signed = (r0 as i64).saturating_add(ov.cur_delta as i64);
            if next_signed < 0 {
                tr.prev_is_full = true;
                tr.known_other_runnable = None;
                tr.full_state_dirty = true;
            } else {
                let next_r = next_signed.min(u32::MAX as i64) as u32;
                tr.known_other_runnable = Some(next_r);
                tr.prev_is_full = next_r == 0;
                tr.full_state_dirty = false;
            }
        } else {
            if dt_ov > 0 {
                tr.unresolved_full_ns = tr.unresolved_full_ns.saturating_add(dt_ov);
                self.stats.psi.io.record_stall_deferred_only(dt_ov, 0);
            }
            tr.known_other_runnable = None;
            tr.full_state_dirty = true;
        }
        tr.last_update_ns = tr.last_update_ns.max(ov.last_ts_ns);
    }

    fn flush_active_io_psi_at(&self, now_ns: u64) {
        self.flush_active_io_psi_inner(now_ns, true);
    }

    /// Strictly O(1), zero-allocation, non-blocking softirq flush: never
    /// allocates, never acquires `PROCESS_TABLE`, and never traverses subtrees.
    /// Relies on incrementally maintained `prev_is_full` / `known_other_runnable`
    /// and accumulates `unresolved_full_ns` if `full_state_dirty` requires
    /// task-context reconciliation.
    fn flush_active_io_psi_softirq_only(&self, now_ns: u64) -> bool {
        let Some(mut tr) = self.io_psi_tracker.try_lock() else {
            return false;
        };
        tr.sync_overflow_epoch();
        if self.psi_overflow_pending.load(Ordering::Acquire) {
            if PENDING_PSI_STATE_COUNT.load(Ordering::Acquire) != 0
                || PENDING_PSI_DRAINING.load(Ordering::Acquire)
            {
                // Cannot settle this node's overflow summary while earlier
                // global-ring events are still pending; do NOT advance
                // `last_update_ns` past unapplied overflow transitions.
                return false;
            }
            if self.io_psi_overflow.try_lock().is_some() {
                self.drain_psi_overflow_locked(&mut tr);
            } else {
                return false;
            }
        }
        if !tr.has_any_stall() || now_ns <= tr.last_update_ns {
            return true;
        }
        let dt = now_ns - tr.last_update_ns;
        let full_ns = if !tr.has_sync_task_stall() {
            0
        } else if tr.full_state_dirty {
            tr.unresolved_full_ns = tr.unresolved_full_ns.saturating_add(dt);
            0
        } else if tr.prev_is_full {
            dt
        } else {
            0
        };
        self.stats.psi.io.record_stall_counters_only(dt, full_ns);
        tr.last_update_ns = tr.last_update_ns.max(now_ns);
        true
    }

    fn flush_active_io_psi_inner(&self, now_ns: u64, notify: bool) {
        let _ = drain_pending_psi_state_events(true);
        let (has_sync, sample_epoch, inline_pids, inline_len, overflow_pids, has_untracked) = {
            let mut tr = self.io_psi_tracker.lock();
            tr.sync_overflow_epoch();
            self.drain_psi_overflow_locked(&mut tr);
            if !tr.has_any_stall() || now_ns <= tr.last_update_ns {
                return;
            }
            let has_sync = tr.has_sync_task_stall();
            let (inl, len, ov, unt) = if has_sync {
                tr.snapshot_stalled_pids()
            } else {
                ([0u64; IO_PSI_STALLED_TASK_CAP], 0, None, false)
            };
            (has_sync, tr.state_epoch, inl, len, ov, unt)
        };
        let sampled_count = if has_sync {
            self.io_psi_count_other_runnable_outside_lock(
                &inline_pids[..inline_len],
                overflow_pids.as_ref(),
                has_untracked,
            )
        } else {
            None
        };
        let recorded;
        {
            let mut tr = self.io_psi_tracker.lock();
            tr.sync_overflow_epoch();
            self.drain_psi_overflow_locked(&mut tr);
            if !tr.has_any_stall() || now_ns <= tr.last_update_ns {
                return;
            }
            let dt = now_ns - tr.last_update_ns;
            let sample_fresh = tr.state_epoch == sample_epoch
                && !self.psi_overflow_pending.load(Ordering::Acquire);
            // Always account `some_ns = dt` independently of whether `full` sampling
            // succeeded under PCB contention so `some_total_ns` is never dropped.
            let full_ns = if !has_sync {
                0
            } else if let Some(cnt) = sampled_count.filter(|_| sample_fresh) {
                let f = cnt == 0;
                tr.known_other_runnable = Some(cnt);
                tr.prev_is_full = f;
                tr.full_state_dirty = false;
                let prev_unresolved = core::mem::take(&mut tr.unresolved_full_ns);
                if f {
                    dt.saturating_add(prev_unresolved)
                } else {
                    0
                }
            } else if tr.full_state_dirty {
                tr.unresolved_full_ns = tr.unresolved_full_ns.saturating_add(dt);
                0
            } else if tr.prev_is_full {
                dt
            } else {
                0
            };
            // Strictly update counters/deferred flags under `io_psi_tracker.lock()`;
            // synchronous trigger evaluation and WaitKey wakeups run strictly AFTER
            // releasing `tr` below so ring teardown can never recursively re-enter
            // `io_psi_tracker`.
            if notify {
                self.stats.psi.io.record_stall_deferred_only(dt, full_ns);
            } else {
                self.stats.psi.io.record_stall_counters_only(dt, full_ns);
            }
            tr.last_update_ns = tr.last_update_ns.max(now_ns);
            recorded = dt != 0 || full_ns != 0;
        }
        if notify
            && recorded
            && self.stats.psi.io.has_triggers.load(Ordering::Acquire)
            && !cpu_local::try_current_online_cpu_in_non_task_context().unwrap_or(false)
        {
            self.stats.psi.io.try_evaluate_and_notify(now_ns);
        }
    }

    fn begin_task_io_psi_stall_at(&self, pid: Option<u64>, now_ns: u64) {
        self.flush_active_io_psi_at(now_ns);
        let (sample_epoch, inline_pids, inline_len, overflow_pids, has_untracked) = {
            let mut tr = self.io_psi_tracker.lock();
            let was_active = tr.has_any_stall();
            tr.add_task(pid);
            self.sync_stalled_pid_hints_locked(&tr);
            tr.state_epoch = tr.state_epoch.wrapping_add(1);
            if !was_active {
                // lint-fetch-add: allow (bounded active IO PSI stall cgroup count)
                ANY_IO_PSI_STALL_ACTIVE.fetch_add(1, Ordering::AcqRel);
                tr.prev_is_full = false;
            }
            // Keep `last_update_ns` strictly monotonic even across idle-to-active
            // transitions so a stale pre-close timestamp cannot double-count time.
            tr.last_update_ns = tr.last_update_ns.max(now_ns);
            tr.last_overflow_epoch = PENDING_PSI_OVERFLOW_EPOCH.load(Ordering::Acquire);
            // Mark unresolved until our initial outside-lock count completes so
            // initial PCB contention can never silently suppress `full` pressure.
            tr.known_other_runnable = None;
            tr.full_state_dirty = true;
            let (inl, len, ov, unt) = tr.snapshot_stalled_pids();
            (tr.state_epoch, inl, len, ov, unt)
        };
        if let Some(cnt) = self.io_psi_count_other_runnable_outside_lock(
            &inline_pids[..inline_len],
            overflow_pids.as_ref(),
            has_untracked,
        ) {
            let mut tr = self.io_psi_tracker.lock();
            tr.sync_overflow_epoch();
            self.drain_psi_overflow_locked(&mut tr);
            if tr.has_sync_task_stall()
                && tr.state_epoch == sample_epoch
                && !self.psi_overflow_pending.load(Ordering::Acquire)
            {
                tr.known_other_runnable = Some(cnt);
                tr.prev_is_full = cnt == 0;
                tr.full_state_dirty = false;
            }
        }
    }

    fn end_task_io_psi_stall_at(&self, pid: Option<u64>, now_ns: u64) {
        let _ = drain_pending_psi_state_events(true);
        let (need_sample, sample_epoch, inline_pids, inline_len, overflow_pids, has_untracked) = {
            let mut tr = self.io_psi_tracker.lock();
            tr.sync_overflow_epoch();
            self.drain_psi_overflow_locked(&mut tr);
            if !tr.has_sync_task_stall() {
                return;
            }
            let need = tr.full_state_dirty
                || tr.unresolved_full_ns > 0
                || (now_ns > tr.last_update_ns && tr.prev_is_full);
            let (inl, len, ov, unt) = if need {
                tr.snapshot_stalled_pids()
            } else {
                ([0u64; IO_PSI_STALLED_TASK_CAP], 0, None, false)
            };
            (need, tr.state_epoch, inl, len, ov, unt)
        };
        let sampled_count = if need_sample {
            self.io_psi_count_other_runnable_outside_lock(
                &inline_pids[..inline_len],
                overflow_pids.as_ref(),
                has_untracked,
            )
        } else {
            None
        };
        let mut recorded = false;
        let mut post_sample: Option<(
            u64,
            [u64; IO_PSI_STALLED_TASK_CAP],
            usize,
            Option<AdmittedVec<u64>>,
            bool,
        )> = None;
        {
            let mut tr = self.io_psi_tracker.lock();
            tr.sync_overflow_epoch();
            self.drain_psi_overflow_locked(&mut tr);
            if tr.has_sync_task_stall() {
                let sample_fresh = tr.state_epoch == sample_epoch
                    && !self.psi_overflow_pending.load(Ordering::Acquire);
                let sampled_full = sampled_count.filter(|_| sample_fresh).map(|c| c == 0);
                let prev_unresolved = core::mem::take(&mut tr.unresolved_full_ns);
                if now_ns > tr.last_update_ns {
                    let dt = now_ns - tr.last_update_ns;
                    let is_full = sampled_full.unwrap_or(tr.prev_is_full);
                    let full_ns = if is_full {
                        dt.saturating_add(prev_unresolved)
                    } else {
                        0
                    };
                    self.stats.psi.io.record_stall_deferred_only(dt, full_ns);
                    recorded = true;
                } else if prev_unresolved > 0 && sampled_full == Some(true) {
                    self.stats
                        .psi
                        .io
                        .record_stall_deferred_only(0, prev_unresolved);
                    recorded = true;
                }
                tr.remove_task(pid);
                self.sync_stalled_pid_hints_locked(&tr);
                tr.state_epoch = tr.state_epoch.wrapping_add(1);
                tr.last_update_ns = tr.last_update_ns.max(now_ns);
                if !tr.has_sync_task_stall() {
                    tr.prev_is_full = false;
                    tr.full_state_dirty = false;
                    tr.unresolved_full_ns = 0;
                    tr.known_other_runnable = None;
                } else {
                    // Remaining synchronous stall(s): clear stale `prev_is_full`
                    // immediately so subsequent transitions cannot mischarge the
                    // newly unblocked task's runnable time as `full`, and re-sample
                    // outside the lock right below.
                    tr.prev_is_full = false;
                    tr.known_other_runnable = None;
                    tr.full_state_dirty = true;
                    let (inl, len, ov, unt) = tr.snapshot_stalled_pids();
                    post_sample = Some((tr.state_epoch, inl, len, ov, unt));
                }
                if !tr.has_any_stall() {
                    let _ = ANY_IO_PSI_STALL_ACTIVE.fetch_update(
                        Ordering::AcqRel,
                        Ordering::Acquire,
                        |cur| Some(cur.saturating_sub(1)),
                    );
                }
            }
        }
        if let Some((post_epoch, inl, len, ov, unt)) = post_sample {
            if let Some(cnt) =
                self.io_psi_count_other_runnable_outside_lock(&inl[..len], ov.as_ref(), unt)
            {
                let mut tr = self.io_psi_tracker.lock();
                tr.sync_overflow_epoch();
                self.drain_psi_overflow_locked(&mut tr);
                if tr.has_sync_task_stall()
                    && tr.state_epoch == post_epoch
                    && !self.psi_overflow_pending.load(Ordering::Acquire)
                {
                    tr.known_other_runnable = Some(cnt);
                    tr.prev_is_full = cnt == 0;
                    tr.full_state_dirty = false;
                }
            }
        }
        if recorded {
            let _ = self.stats.psi.io.evaluate_triggers(now_ns);
        }
    }

    fn begin_async_io_psi_stall_at(&self, now_ns: u64) {
        self.flush_active_io_psi_at(now_ns);
        let mut tr = self.io_psi_tracker.lock();
        let was_active = tr.has_any_stall();
        tr.parked_async = tr.parked_async.saturating_add(1);
        if !was_active {
            // lint-fetch-add: allow (bounded active IO PSI stall cgroup count)
            ANY_IO_PSI_STALL_ACTIVE.fetch_add(1, Ordering::AcqRel);
            tr.prev_is_full = false;
            tr.known_other_runnable = None;
        }
        tr.last_update_ns = tr.last_update_ns.max(now_ns);
    }

    fn end_async_io_psi_stall_at(&self, now_ns: u64) {
        self.flush_active_io_psi_at(now_ns);
        let mut recorded = false;
        {
            let mut tr = self.io_psi_tracker.lock();
            if tr.parked_async > 0 {
                if now_ns > tr.last_update_ns {
                    let dt = now_ns - tr.last_update_ns;
                    let full_ns = if tr.prev_is_full && tr.has_sync_task_stall() {
                        dt
                    } else {
                        0
                    };
                    self.stats.psi.io.record_stall_deferred_only(dt, full_ns);
                    recorded = true;
                }
                tr.parked_async -= 1;
                tr.last_update_ns = tr.last_update_ns.max(now_ns);
                if !tr.has_any_stall() {
                    tr.prev_is_full = false;
                    tr.full_state_dirty = false;
                    tr.unresolved_full_ns = 0;
                    tr.known_other_runnable = None;
                    let _ = ANY_IO_PSI_STALL_ACTIVE.fetch_update(
                        Ordering::AcqRel,
                        Ordering::Acquire,
                        |cur| Some(cur.saturating_sub(1)),
                    );
                }
            }
        }
        if recorded {
            let _ = self.stats.psi.io.evaluate_triggers(now_ns);
        }
    }

    fn note_subtree_task_became_runnable_locked(
        &self,
        tr: &mut IoPsiStallTracker,
        pid: Option<u64>,
        seq: u64,
        now_ns: u64,
    ) {
        tr.sync_overflow_epoch();
        self.drain_psi_overflow_locked(tr);
        if seq != 0 {
            if seq <= tr.last_applied_seq {
                // Out-of-order replay after a concurrent direct transition:
                // invalidate cached runnable count so task-context flush reconciles
                // instead of inflating counts or silently dropping state changes.
                tr.known_other_runnable = None;
                tr.full_state_dirty = true;
                tr.state_epoch = tr.state_epoch.wrapping_add(1);
                return;
            }
            tr.last_applied_seq = seq;
        }
        if !tr.has_any_stall() {
            return;
        }
        if let Some(p) = pid {
            if tr.is_task_stalled(p) {
                return;
            }
        }
        if tr.has_untracked_stalled() {
            tr.state_epoch = tr.state_epoch.wrapping_add(1);
            if tr.prev_is_full && now_ns > tr.last_update_ns {
                let dt = now_ns - tr.last_update_ns;
                let prev_unresolved = core::mem::take(&mut tr.unresolved_full_ns);
                self.stats
                    .psi
                    .io
                    .record_stall_deferred_only(dt, dt.saturating_add(prev_unresolved));
                tr.last_update_ns = tr.last_update_ns.max(now_ns);
            }
            tr.known_other_runnable = None;
            tr.prev_is_full = false;
            tr.full_state_dirty = true;
            return;
        }
        tr.state_epoch = tr.state_epoch.wrapping_add(1);
        if tr.prev_is_full {
            if now_ns > tr.last_update_ns {
                let dt = now_ns - tr.last_update_ns;
                let prev_unresolved = core::mem::take(&mut tr.unresolved_full_ns);
                // Strictly counters-only + deferred notification: callers hold a
                // PCB lock, so we NEVER synchronously lock triggers or call wake_all().
                self.stats
                    .psi
                    .io
                    .record_stall_deferred_only(dt, dt.saturating_add(prev_unresolved));
                tr.last_update_ns = tr.last_update_ns.max(now_ns);
            }
            tr.prev_is_full = false;
            tr.unresolved_full_ns = 0;
        } else if now_ns > tr.last_update_ns {
            let dt = now_ns - tr.last_update_ns;
            if tr.full_state_dirty {
                // Prior interval's full classification was unresolved; keep
                // `unresolved_full_ns` pending for task-context reconciliation.
                tr.unresolved_full_ns = tr.unresolved_full_ns.saturating_add(dt);
            }
            self.stats.psi.io.record_stall_deferred_only(dt, 0);
            tr.last_update_ns = tr.last_update_ns.max(now_ns);
        }
        if let Some(c) = tr.known_other_runnable {
            tr.known_other_runnable = Some(c.saturating_add(1));
            tr.full_state_dirty = false;
        } else if tr.unresolved_full_ns == 0 {
            tr.full_state_dirty = false;
        }
    }

    fn note_subtree_task_left_runnable_locked(
        &self,
        tr: &mut IoPsiStallTracker,
        pid: Option<u64>,
        seq: u64,
        now_ns: u64,
    ) {
        tr.sync_overflow_epoch();
        self.drain_psi_overflow_locked(tr);
        if seq != 0 {
            if seq <= tr.last_applied_seq {
                // Out-of-order replay after a concurrent direct transition:
                // invalidate cached runnable count so task-context flush reconciles.
                tr.known_other_runnable = None;
                tr.full_state_dirty = true;
                tr.state_epoch = tr.state_epoch.wrapping_add(1);
                return;
            }
            tr.last_applied_seq = seq;
        }
        if !tr.has_sync_task_stall() {
            return;
        }
        if let Some(p) = pid {
            if tr.is_task_stalled(p) {
                return;
            }
        }
        if tr.has_untracked_stalled() {
            tr.state_epoch = tr.state_epoch.wrapping_add(1);
            if now_ns > tr.last_update_ns {
                let dt = now_ns - tr.last_update_ns;
                let full_ns = if tr.prev_is_full { dt } else { 0 };
                self.stats.psi.io.record_stall_deferred_only(dt, full_ns);
                tr.last_update_ns = tr.last_update_ns.max(now_ns);
            }
            tr.known_other_runnable = None;
            tr.full_state_dirty = true;
            return;
        }
        tr.state_epoch = tr.state_epoch.wrapping_add(1);
        if now_ns > tr.last_update_ns {
            let dt = now_ns - tr.last_update_ns;
            let full_ns = if tr.full_state_dirty && tr.known_other_runnable.is_none() {
                // A non-stalled task just left runnable state, proving at least
                // one non-stalled sibling was runnable across `[last_update_ns, now_ns]`,
                // so that prior interval was NOT `full`.
                tr.unresolved_full_ns = 0;
                0
            } else if tr.prev_is_full {
                dt
            } else {
                0
            };
            // Strictly counters-only + deferred notification under PCB lock.
            self.stats.psi.io.record_stall_deferred_only(dt, full_ns);
            tr.last_update_ns = tr.last_update_ns.max(now_ns);
        }
        match tr.known_other_runnable {
            Some(c) if c > 0 => {
                let next = c - 1;
                tr.known_other_runnable = Some(next);
                if next == 0 {
                    // Last non-stalled runnable sibling left runnable state:
                    // enter `full` pressure immediately at `now_ns` so a paired
                    // `runnable -> blocked -> runnable` interval is closed
                    // accurately even with zero intervening samples.
                    tr.prev_is_full = true;
                }
                tr.full_state_dirty = false;
            }
            Some(0) => {
                tr.prev_is_full = true;
                tr.known_other_runnable = None;
                tr.full_state_dirty = true;
            }
            None => {
                tr.full_state_dirty = true;
            }
            Some(_) => {}
        }
    }

    /// IRQ-safe leaf-lock notification called when a task attached to this cgroup
    /// subtree becomes runnable (`Blocked` -> `Ready`) mid-interval. Returns
    /// `false` if `io_psi_tracker` was contended so caller queues deferred replay.
    fn note_subtree_task_became_runnable_at(
        &self,
        pid: Option<u64>,
        seq: u64,
        now_ns: u64,
    ) -> bool {
        if let Some(mut tr) = self.io_psi_tracker.try_lock() {
            self.note_subtree_task_became_runnable_locked(&mut tr, pid, seq, now_ns);
            true
        } else {
            false
        }
    }

    /// IRQ-safe leaf-lock notification called when a task attached to this cgroup
    /// subtree leaves runnable state (`Ready`/`Running` -> `Blocked`/`Stopped`/`Zombie`)
    /// mid-interval. Returns `false` if `io_psi_tracker` was contended.
    fn note_subtree_task_left_runnable_at(&self, pid: Option<u64>, seq: u64, now_ns: u64) -> bool {
        if let Some(mut tr) = self.io_psi_tracker.try_lock() {
            self.note_subtree_task_left_runnable_locked(&mut tr, pid, seq, now_ns);
            true
        } else {
            false
        }
    }

    #[cfg(test)]
    pub(crate) fn reset_io_psi_tracker_for_test(&self) {
        let mut tr = self.io_psi_tracker.lock();
        tr.last_update_ns = 0;
        tr.prev_is_full = false;
        tr.full_state_dirty = false;
        tr.unresolved_full_ns = 0;
        tr.known_other_runnable = None;
        tr.state_epoch = 0;
        tr.last_applied_seq = 0;
        tr.last_overflow_epoch = PENDING_PSI_OVERFLOW_EPOCH.load(Ordering::Acquire);
        self.sync_stalled_pid_hints_locked(&tr);
        let _ = self.io_psi_overflow.lock().take();
        self.psi_overflow_pending.store(false, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn record_io_psi_stall_at(&self, some_ns: u64, full_ns: u64, now_ns: u64) {
        self.stats
            .psi
            .io
            .record_stall_deferred_only(some_ns, full_ns);
        let _ = self.stats.psi.io.evaluate_triggers(now_ns);
    }

    /// Snapshot per-cgroup PSI metrics (`cpu.pressure`, `memory.pressure`, `io.pressure`).
    pub fn psi_snapshot(&self, resource: PsiResource) -> PsiSnapshot {
        if matches!(resource, PsiResource::Io) {
            let _ = drain_pending_psi_state_events(true);
        }
        let now_ns = crate::get_ticks().saturating_mul(1_000_000);
        if resource == PsiResource::Io {
            self.flush_active_io_psi_at(io_throttle_now_ns());
        }
        self.stats.psi.resource(resource).snapshot(now_ns)
    }

    /// Reset `memory.peak` watermark to current `memory.current`.
    pub fn reset_memory_peak(&self) {
        self.stats.reset_memory_peak();
    }

    /// Reset `pids.peak` watermark to current `pids.current`.
    pub fn reset_pids_peak(&self) {
        self.stats.reset_pids_peak();
    }

    /// Returns whether this cgroup's own `cgroup.freeze` toggle is set (`1`).
    #[inline]
    pub fn is_self_frozen(&self) -> bool {
        self.frozen.load(Ordering::Acquire)
    }

    /// Returns whether this cgroup or any ancestor is frozen (effective `cgroup.events` state).
    pub fn is_effectively_frozen(&self) -> bool {
        if ANY_CGROUP_FROZEN.load(Ordering::Acquire) == 0 {
            return false;
        }
        if self.frozen.load(Ordering::Acquire) {
            return true;
        }
        let mut depth: u32 = 0;
        let mut cursor = self.parent();
        while let Some(node) = cursor {
            if node.frozen.load(Ordering::Acquire) {
                return true;
            }
            if depth >= MAX_CGROUP_DEPTH {
                break;
            }
            depth = depth.saturating_add(1);
            cursor = node.parent();
        }
        false
    }

    /// Freeze (`true`) or thaw (`false`) this non-root cgroup subtree.
    /// Tasks in frozen subtrees are skipped by `cpu_quota_is_throttled_for_cpu`
    /// until thawed; thawing arms per-CPU wakeup trackers and kicks the scheduler.
    pub fn set_frozen(&self, freeze: bool) -> Result<(), CgroupError> {
        if self.id == 0 {
            return Err(CgroupError::InvalidLimit);
        }
        let changed = {
            // Serialize deleted check, self.frozen store, and ANY_CGROUP_FROZEN update
            // against concurrent set_frozen() and delete_cgroup() calls.
            let _freeze_guard = self.freeze_lock.lock();
            if self.deleted.load(Ordering::Acquire) {
                return Err(CgroupError::NotFound);
            }
            let prev = self.frozen.load(Ordering::Acquire);
            if prev != freeze {
                if freeze {
                    // Increment global counter BEFORE publishing self.frozen = true so
                    // scheduler fast-path never skips a frozen node.
                    let _ =
                        ANY_CGROUP_FROZEN.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |v| {
                            Some(v.saturating_add(1))
                        });
                    self.frozen.store(true, Ordering::Release);
                } else {
                    // Clear self.frozen BEFORE decrementing global counter so another
                    // frozen node can never see ANY_CGROUP_FROZEN dip to 0 prematurely.
                    self.frozen.store(false, Ordering::Release);
                    let _ =
                        ANY_CGROUP_FROZEN.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |v| {
                            Some(v.saturating_sub(1))
                        });
                }
                true
            } else {
                false
            }
        };
        if changed {
            if !freeze {
                for cpu in 0..cpu_local::MAX_CPUS {
                    note_throttle_expiry_on_cpu(cpu, 1);
                }
            }
            let _ = crate::signal::kernel_kick_reschedule();
        }
        Ok(())
    }

    /// Count all live descendant cgroups under `self` (`cgroup.stat` `nr_descendants`).
    pub fn count_descendants(&self) -> usize {
        let mut stack: AdmittedVec<CgroupId> = AdmittedVec::new(HeapClass::Cgroup);
        let Ok(direct) = self.children() else {
            return 0;
        };
        for &cid in direct.as_slice() {
            if stack.len() >= MAX_CGROUPS || stack.try_push(cid).is_err() {
                break;
            }
        }
        let mut count = 0usize;
        while let Some(cid) = stack.pop() {
            if count >= MAX_CGROUPS {
                break;
            }
            count += 1;
            if let Some(node) = lookup_cgroup(cid) {
                if let Ok(grand) = node.children() {
                    for &gid in grand.as_slice() {
                        if stack.len() >= MAX_CGROUPS || stack.try_push(gid).is_err() {
                            break;
                        }
                    }
                }
            }
        }
        count
    }

    /// Returns the monotonic `cgroup.kill` sequence counter for this node.
    #[inline]
    pub fn kill_seq(&self) -> u64 {
        self.kill_seq.load(Ordering::SeqCst)
    }

    /// Returns the number of currently active `kill_subtree()` operations on this node.
    #[inline]
    pub fn active_kills(&self) -> u32 {
        self.active_kills.load(Ordering::SeqCst)
    }

    /// Send `SIGKILL` to every task attached to this non-root cgroup and all of its
    /// descendants (`cgroup.kill`, Linux 5.14+). Publishes deferred fatal exit
    /// atomically under `PROCESS_TABLE -> PCB -> target_node.processes` and runs
    /// scheduler/signalfd wakeups only after all locks are released (never diverging
    /// inline while VFS locks are held).
    ///
    /// Two-phase origin protocol:
    /// 1. Increments `self.active_kills` before traversal (automatically restored on
    ///    any OOM/error exit by `OriginKillGuard`) so ancestry-aware `fork()`/`clone()`
    ///    attach serialization and both-endpoint `migrate_task()` checks exclude races.
    /// 2. Only after the entire subtree snapshot succeeds with zero remaining fallible
    ///    operations, commits `self.kill_seq += 1` on the origin node so an OOM-aborted
    ///    kill never advances the committed generation.
    /// 3. Validates exact membership and publishes `post_deferred_sigkill_locked`
    ///    atomically under `PROCESS_TABLE -> PCB -> target_node.processes` so PID
    ///    recycling or rollback cannot misdirect `SIGKILL` outside the subtree, then
    ///    calls `finish_deferred_sigkill` with all locks dropped.
    pub fn kill_subtree(&self) -> Result<usize, CgroupError> {
        if self.id == 0 {
            return Err(CgroupError::InvalidLimit);
        }

        struct OriginKillGuard<'a>(&'a CgroupNode);
        impl Drop for OriginKillGuard<'_> {
            fn drop(&mut self) {
                self.0.active_kills.fetch_sub(1, Ordering::SeqCst);
            }
        }

        self.active_kills
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_add(1))
            .map_err(|_| CgroupError::Busy)?;
        let _origin_guard = OriginKillGuard(self);

        let mut nodes: AdmittedVec<CgroupId> = AdmittedVec::new(HeapClass::Cgroup);
        let mut visited_nodes: AdmittedVec<CgroupArc> = AdmittedVec::new(HeapClass::Cgroup);
        let mut pids: AdmittedVec<(usize, TaskId)> = AdmittedVec::new(HeapClass::Cgroup);
        nodes
            .try_push(self.id)
            .map_err(|_| CgroupError::OutOfMemory)?;
        let mut visited = 0usize;
        while let Some(cid) = nodes.pop() {
            if visited >= MAX_CGROUPS {
                return Err(CgroupError::OutOfMemory);
            }
            visited += 1;
            let Some(node) = lookup_cgroup(cid) else {
                continue;
            };
            // Pre-reserve geometrically in `visited_nodes` outside `node.processes.lock()`
            // (`try_reserve(1)` uses geometric growth with exact-fit fallback, avoiding
            // O(N^2) copy amplification across deep/wide subtrees).
            visited_nodes
                .try_reserve(1)
                .map_err(|_| CgroupError::OutOfMemory)?;
            // Reserve space in `pids` outside `node.processes.lock()` so we never
            // invoke Level-4 heap admission while holding a Level-5 cgroup mutex.
            let mut needed = node.processes.lock().len();
            loop {
                if needed != 0 {
                    pids.try_reserve(needed)
                        .map_err(|_| CgroupError::OutOfMemory)?;
                }
                let procs = node.processes.lock();
                if pids.capacity().saturating_sub(pids.len()) < procs.len() {
                    needed = procs.len();
                    drop(procs);
                    continue;
                }
                let node_idx = visited_nodes.len();
                visited_nodes
                    .push_reserved(node.clone())
                    .map_err(|_| CgroupError::OutOfMemory)?;
                for &tid in procs.iter() {
                    pids.push_reserved((node_idx, tid))
                        .map_err(|_| CgroupError::OutOfMemory)?;
                }
                break;
            }
            let children = node.children()?;
            for &child_id in children.as_slice() {
                if nodes.try_push(child_id).is_err() {
                    return Err(CgroupError::OutOfMemory);
                }
            }
        }
        // All fallible traversal and snapshot allocations succeeded: commit the
        // origin kill generation strictly before signaling so post-commit fork
        // checks only ever observe committed kills.
        // lint-fetch-add: allow
        self.kill_seq.fetch_add(1, Ordering::SeqCst);

        drop(nodes);
        let current_pid = crate::process::current_pid();
        let mut killed = 0usize;
        let mut kill_self: Option<(usize, TaskId)> = None;
        let signal_member = |node_idx: usize, tid: TaskId| -> bool {
            let Ok(pid) = usize::try_from(tid) else {
                return false;
            };
            if pid == 0 {
                return false;
            }
            let target_node = &visited_nodes.as_slice()[node_idx];
            // Canonical lock order: PROCESS_TABLE -> PCB -> CgroupNode.processes.
            // Validates membership and publishes fatal exit atomically against
            // concurrent rollback, migration, and PID reuse.
            let post = crate::process::with_process_ref(pid, |proc_arc| {
                let mut proc = proc_arc.lock();
                let members = target_node.processes.lock();
                if !members.contains(&tid) {
                    return crate::process::FatalExitPost::None;
                }
                crate::signal::post_deferred_sigkill_locked(&mut proc)
            })
            .unwrap_or(crate::process::FatalExitPost::None);
            crate::signal::finish_deferred_sigkill(post)
        };
        for &(node_idx, tid) in pids.as_slice() {
            let Ok(pid) = usize::try_from(tid) else {
                continue;
            };
            if pid == 0 {
                continue;
            }
            if current_pid == Some(pid) {
                kill_self = Some((node_idx, tid));
                continue;
            }
            if signal_member(node_idx, tid) {
                killed += 1;
            }
        }
        if let Some((node_idx, tid)) = kill_self {
            if signal_member(node_idx, tid) {
                killed += 1;
            }
        }
        Ok(killed)
    }

    /// Increments the manual reference count (R112-2: overflow-safe).
    pub fn inc_ref(&self) {
        self.ref_count
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_add(1))
            .expect("CgroupNode refcount overflow");
    }

    /// Decrements the manual reference count.
    pub fn dec_ref(&self) -> u32 {
        self.ref_count.fetch_sub(1, Ordering::SeqCst)
    }

    /// Returns the current reference count.
    pub fn ref_count(&self) -> u32 {
        self.ref_count.load(Ordering::SeqCst)
    }
}

// ============================================================================
// Global State
// ============================================================================

/// Global registry of all cgroups, keyed by CgroupId.
///
/// Upgraded to per-CPU big-reader [`crate::owner_lock::OwnerCpuRwLock`] so
/// concurrent `mmap`/`munmap`/`cgroup_get_stats2`/`lookup_cgroup` read lookups
/// never bounce a shared reader-count cache line across CPUs.
pub static CGROUP_REGISTRY: Lazy<
    crate::owner_lock::OwnerCpuRwLock<AdmittedMap<CgroupId, CgroupArc>>,
> = Lazy::new(|| crate::owner_lock::OwnerCpuRwLock::new(AdmittedMap::new(HeapClass::Cgroup)));

/// Rotating cursor for zero-allocation bounded softirq PSI monitor sweeps.
static PSI_DRAIN_CURSOR_ID: AtomicU64 = AtomicU64::new(0);

/// Lock-free IRQ-safe deferred buffer for runnable-state transition events
/// that encountered `CGROUP_REGISTRY.try_read()` or `io_psi_tracker.try_lock()`
/// contention under a PCB lock.
///
/// Each slot uses an explicit 4-state atomic ownership machine
/// (`FREE -> WRITING -> READY -> READING -> FREE`) so a consumer NEVER releases
/// a slot before reading and clearing all fields, and `PENDING_PSI_STATE_COUNT`
/// is incremented BEFORE transitioning to `READY`. Every transition carries a
/// global monotonic sequence number (`PENDING_PSI_EVENT_SEQ`) replayed under
/// `PENDING_PSI_DRAIN_LOCK` in strict causal order; if all 64 slots are busy,
/// `PENDING_PSI_OVERFLOW_EPOCH` advances so every active tracker deterministically
/// reconciles its runnable state on the next task-context flush.
const MAX_PENDING_PSI_STATE_EVENTS: usize = 64;
const PSI_SLOT_FREE: u8 = 0;
const PSI_SLOT_WRITING: u8 = 1;
const PSI_SLOT_READY: u8 = 2;
const PSI_SLOT_READING: u8 = 3;

struct PendingPsiEventSlot {
    state: core::sync::atomic::AtomicU8,
    seq: AtomicU64,
    ts_ns: AtomicU64,
    cgroup_id: AtomicU64,
    pid: AtomicU64,
    flags: core::sync::atomic::AtomicU8, // bit 0: became_runnable, bit 1: single_node_only
}

impl PendingPsiEventSlot {
    const fn new() -> Self {
        Self {
            state: core::sync::atomic::AtomicU8::new(PSI_SLOT_FREE),
            seq: AtomicU64::new(0),
            ts_ns: AtomicU64::new(0),
            cgroup_id: AtomicU64::new(0),
            pid: AtomicU64::new(0),
            flags: core::sync::atomic::AtomicU8::new(0),
        }
    }
}

static PENDING_PSI_EVENT_SEQ: AtomicU64 = AtomicU64::new(1);
static PENDING_PSI_OVERFLOW_EPOCH: AtomicU64 = AtomicU64::new(0);
static PENDING_PSI_STATE_COUNT: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);
static PENDING_PSI_DRAINING: AtomicBool = AtomicBool::new(false);
static PENDING_PSI_DRAIN_LOCK: Mutex<()> = Mutex::new(());
static PENDING_PSI_STATE_EVENTS: [PendingPsiEventSlot; MAX_PENDING_PSI_STATE_EVENTS] =
    [const { PendingPsiEventSlot::new() }; MAX_PENDING_PSI_STATE_EVENTS];

struct PendingPsiDrainingGuard;
impl Drop for PendingPsiDrainingGuard {
    fn drop(&mut self) {
        PENDING_PSI_DRAINING.store(false, Ordering::Release);
    }
}

#[inline]
fn next_psi_state_seq() -> u64 {
    // lint-fetch-add: allow (monotonic PSI state transition sequence)
    PENDING_PSI_EVENT_SEQ.fetch_add(1, Ordering::AcqRel)
}

#[inline]
fn record_psi_overflow_for_node_or_chain(
    node: &CgroupNode,
    pid: Option<u64>,
    became_runnable: bool,
    single_node_only: bool,
    seq: u64,
    now_ns: u64,
) -> bool {
    let mut all_captured = node.try_record_psi_overflow_event(pid, became_runnable, seq, now_ns);
    if single_node_only {
        return all_captured;
    }
    let mut depth = 0u32;
    let mut parent = node.parent();
    while let Some(p) = parent {
        if !p.try_record_psi_overflow_event(pid, became_runnable, seq, now_ns) {
            all_captured = false;
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth += 1;
        parent = p.parent();
    }
    all_captured
}

#[inline]
fn enqueue_pending_psi_state_event(
    cgroup_id: CgroupId,
    node_hint: Option<&CgroupNode>,
    pid: Option<u64>,
    became_runnable: bool,
    single_node_only: bool,
    seq: u64,
    now_ns: u64,
    is_replay_retry: bool,
) {
    // If this is a brand-new transition (`!is_replay_retry`) and the node already
    // has coalesced overflow transitions pending, continue appending in strict
    // chronological order so newer events cannot jump ahead of existing overflow.
    // Failed replay retries of older global-ring slots (`is_replay_retry == true`)
    // MUST stay ahead of `PsiOverflowSummary` in the global ring so older `seq`
    // entries are never appended behind newer overflow transitions.
    if !is_replay_retry {
        if let Some(node) = node_hint {
            if node.psi_overflow_pending.load(Ordering::Acquire) {
                if !record_psi_overflow_for_node_or_chain(
                    node,
                    pid,
                    became_runnable,
                    single_node_only,
                    seq,
                    now_ns,
                ) {
                    // lint-fetch-add: allow (monotonic PSI overflow epoch)
                    PENDING_PSI_OVERFLOW_EPOCH.fetch_add(1, Ordering::AcqRel);
                }
                PSI_DEFERRED_NOTIFY_PENDING.store(true, Ordering::Release);
                crate::softirq::raise_softirq_irqoff(crate::softirq::SoftirqVec::IrqPoll);
                return;
            }
        }
    }
    let flags =
        (if single_node_only { 0b10 } else { 0 }) | (if became_runnable { 0b01 } else { 0 });
    for slot in &PENDING_PSI_STATE_EVENTS {
        if slot
            .state
            .compare_exchange(
                PSI_SLOT_FREE,
                PSI_SLOT_WRITING,
                Ordering::AcqRel,
                Ordering::Relaxed,
            )
            .is_ok()
        {
            slot.seq.store(seq, Ordering::Relaxed);
            slot.ts_ns.store(now_ns, Ordering::Relaxed);
            slot.cgroup_id.store(cgroup_id, Ordering::Relaxed);
            slot.pid.store(pid.unwrap_or(0), Ordering::Relaxed);
            slot.flags.store(flags, Ordering::Relaxed);
            // Increment count BEFORE publishing READY so consumers never
            // observe a READY slot before count reflects it.
            // lint-fetch-add: allow (bounded by MAX_PENDING_PSI_STATE_EVENTS)
            PENDING_PSI_STATE_COUNT.fetch_add(1, Ordering::AcqRel);
            slot.state.store(PSI_SLOT_READY, Ordering::Release);
            PSI_DEFERRED_NOTIFY_PENDING.store(true, Ordering::Release);
            crate::softirq::raise_softirq_irqoff(crate::softirq::SoftirqVec::IrqPoll);
            return;
        }
    }
    // Ring saturated: for new transitions, coalesce exact transition deltas into
    // the per-cgroup overflow summary; for a replay retry that couldn't reclaim
    // a ring slot, fall back cleanly to global overflow epoch reconciliation.
    let captured = if is_replay_retry {
        false
    } else if let Some(node) = node_hint {
        record_psi_overflow_for_node_or_chain(
            node,
            pid,
            became_runnable,
            single_node_only,
            seq,
            now_ns,
        )
    } else if let TryLookupCgroup::Found(node) = try_lookup_cgroup_status(cgroup_id) {
        record_psi_overflow_for_node_or_chain(
            &node,
            pid,
            became_runnable,
            single_node_only,
            seq,
            now_ns,
        )
    } else {
        false
    };
    if !captured {
        // lint-fetch-add: allow (monotonic PSI overflow epoch)
        PENDING_PSI_OVERFLOW_EPOCH.fetch_add(1, Ordering::AcqRel);
    }
    PSI_DEFERRED_NOTIFY_PENDING.store(true, Ordering::Release);
    crate::softirq::raise_softirq_irqoff(crate::softirq::SoftirqVec::IrqPoll);
}

/// Drain pending deferred runnable-state transition events in strict global
/// `seq` order. Returns `true` if all observed events were drained cleanly, or
/// `false` if non-blocking softirq drain hit lock contention and requires retry.
fn drain_pending_psi_state_events(blocking: bool) -> bool {
    if PENDING_PSI_STATE_COUNT.load(Ordering::Acquire) == 0 {
        return true;
    }
    if cpu_local::try_current_online_cpu_in_irq_context().unwrap_or(false) {
        return false;
    }
    let _drain_guard = if blocking {
        PENDING_PSI_DRAIN_LOCK.lock()
    } else {
        match PENDING_PSI_DRAIN_LOCK.try_lock() {
            Some(g) => g,
            None => return false,
        }
    };
    PENDING_PSI_DRAINING.store(true, Ordering::Release);
    let draining_guard = PendingPsiDrainingGuard;
    let mut events = [(0u64, 0u64, 0u64, 0u64, 0u8); MAX_PENDING_PSI_STATE_EVENTS];
    let mut len = 0usize;
    for slot in &PENDING_PSI_STATE_EVENTS {
        if slot.state.load(Ordering::Acquire) != PSI_SLOT_READY {
            continue;
        }
        if slot
            .state
            .compare_exchange(
                PSI_SLOT_READY,
                PSI_SLOT_READING,
                Ordering::AcqRel,
                Ordering::Relaxed,
            )
            .is_ok()
        {
            let seq = slot.seq.load(Ordering::Relaxed);
            let ts_ns = slot.ts_ns.load(Ordering::Relaxed);
            let cg_id = slot.cgroup_id.load(Ordering::Relaxed);
            let pid_raw = slot.pid.load(Ordering::Relaxed);
            let flags = slot.flags.load(Ordering::Relaxed);
            slot.seq.store(0, Ordering::Relaxed);
            slot.ts_ns.store(0, Ordering::Relaxed);
            slot.cgroup_id.store(0, Ordering::Relaxed);
            slot.pid.store(0, Ordering::Relaxed);
            slot.flags.store(0, Ordering::Relaxed);
            // Release slot ownership strictly AFTER reading and clearing all fields.
            slot.state.store(PSI_SLOT_FREE, Ordering::Release);
            let _ =
                PENDING_PSI_STATE_COUNT.fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                    Some(c.saturating_sub(1))
                });
            events[len] = (seq, ts_ns, cg_id, pid_raw, flags);
            len += 1;
        }
    }
    if len == 0 {
        return true;
    }
    // Sort by global monotonic sequence number for strict causal replay order.
    events[..len].sort_unstable_by_key(|&(seq, _, _, _, _)| seq);
    let mut all_ok = true;
    let mut overflow_nodes: [Option<CgroupArc>; 16] = [const { None }; 16];
    let mut overflow_node_len = 0usize;
    for &(seq, ts_ns, cgroup_id, pid_raw, flags) in &events[..len] {
        let single_node_only = (flags & 0b10) != 0;
        let became_runnable = (flags & 0b01) != 0;
        let pid = (pid_raw != 0).then_some(pid_raw);
        let cur_opt = if blocking {
            lookup_cgroup(cgroup_id)
        } else {
            match try_lookup_cgroup_status(cgroup_id) {
                TryLookupCgroup::Found(c) => Some(c),
                // Deleted cgroup: cleanly retire the stale deferred event!
                TryLookupCgroup::NotFound => None,
                TryLookupCgroup::Contended => {
                    // Registry write-locked in non-blocking softirq: re-enqueue
                    // with original causal `seq` and request retry.
                    enqueue_pending_psi_state_event(
                        cgroup_id,
                        None,
                        pid,
                        became_runnable,
                        single_node_only,
                        seq,
                        ts_ns,
                        true,
                    );
                    all_ok = false;
                    continue;
                }
            }
        };
        let Some(mut cur) = cur_opt else {
            continue;
        };
        let mut depth = 0u32;
        loop {
            if blocking {
                let mut tr = cur.io_psi_tracker.lock();
                if became_runnable {
                    cur.note_subtree_task_became_runnable_locked(&mut tr, pid, seq, ts_ns);
                } else {
                    cur.note_subtree_task_left_runnable_locked(&mut tr, pid, seq, ts_ns);
                }
            } else {
                let applied = if became_runnable {
                    cur.note_subtree_task_became_runnable_at(pid, seq, ts_ns)
                } else {
                    cur.note_subtree_task_left_runnable_at(pid, seq, ts_ns)
                };
                if !applied {
                    enqueue_pending_psi_state_event(
                        cur.id,
                        Some(&cur),
                        pid,
                        became_runnable,
                        true,
                        seq,
                        ts_ns,
                        true,
                    );
                    all_ok = false;
                }
            }
            if cur.psi_overflow_pending.load(Ordering::Acquire)
                && overflow_node_len < overflow_nodes.len()
                && !overflow_nodes[..overflow_node_len]
                    .iter()
                    .flatten()
                    .any(|n| n.id == cur.id)
            {
                overflow_nodes[overflow_node_len] = Some(cur.clone());
                overflow_node_len += 1;
            }
            if single_node_only || depth >= MAX_CGROUP_DEPTH {
                break;
            }
            depth += 1;
            match cur.parent() {
                Some(p) => cur = p,
                None => break,
            }
        }
    }
    drop(draining_guard);
    // All earlier global ring entries in this batch have now been applied in strict
    // causal order. Settle any per-node coalesced overflow summaries immediately
    // while `PENDING_PSI_STATE_COUNT == 0`.
    for node in overflow_nodes[..overflow_node_len].iter().flatten() {
        if blocking {
            let mut tr = node.io_psi_tracker.lock();
            node.drain_psi_overflow_locked(&mut tr);
        } else if let Some(mut tr) = node.io_psi_tracker.try_lock() {
            if node.io_psi_overflow.try_lock().is_some() {
                node.drain_psi_overflow_locked(&mut tr);
            } else {
                all_ok = false;
            }
        } else {
            all_ok = false;
        }
    }
    all_ok
}

/// Deferred task/softirq-context PSI monitor & notification drain.
///
/// Invoked from `softirq_irq_poll_handler()` and `softirq_timer_handler()`
/// strictly outside interrupt context and outside any task PCB lock:
/// 1. Drains any lock-free deferred runnable-state transition events non-blockingly.
/// 2. Scans monitored cgroups in zero-allocation bounded batches of 16 starting
///    at `PSI_DRAIN_CURSOR_ID` via O(log N) `BTreeMap::range(cursor..)`.
/// 3. Flushes active IO PSI stall intervals in strictly O(1) allocation-free
///    softirq mode (`flush_active_io_psi_softirq_only`) and retries any contended
///    `WaitKey::CgroupPsi` notifications (including `io_uring` async polls).
pub fn drain_deferred_psi_notifications() {
    let had_deferred = PSI_DEFERRED_NOTIFY_PENDING.swap(false, Ordering::AcqRel);
    let has_monitors = PSI_ACTIVE_TRIGGER_COUNT.load(Ordering::Acquire) != 0;
    let has_state_events = PENDING_PSI_STATE_COUNT.load(Ordering::Acquire) != 0;
    if !had_deferred && !has_monitors && !has_state_events {
        return;
    }
    if cpu_local::try_current_online_cpu_in_irq_context().unwrap_or(false) {
        if had_deferred || has_state_events {
            PSI_DEFERRED_NOTIFY_PENDING.store(true, Ordering::Release);
            crate::softirq::raise_softirq_irqoff(crate::softirq::SoftirqVec::IrqPoll);
        }
        return;
    }
    let state_drained = drain_pending_psi_state_events(false);
    let ring_drop_retry = crate::syscall::uring_security::retry_deferred_ring_drop_drain_softirq();
    if !had_deferred && !has_monitors {
        if !state_drained || ring_drop_retry {
            PSI_DEFERRED_NOTIFY_PENDING.store(true, Ordering::Release);
            crate::softirq::raise_softirq_irqoff(crate::softirq::SoftirqVec::IrqPoll);
        }
        return;
    }
    let now_ns = io_throttle_now_ns();
    const BATCH_CAP: usize = 16;
    let mut stack_cgs: [Option<CgroupArc>; BATCH_CAP] = [const { None }; BATCH_CAP];
    let mut stack_len = 0usize;
    let mut truncated = false;
    let mut next_cursor: u64 = 0;
    {
        let Some(registry) = CGROUP_REGISTRY.try_read() else {
            PSI_DEFERRED_NOTIFY_PENDING.store(true, Ordering::Release);
            crate::softirq::raise_softirq_irqoff(crate::softirq::SoftirqVec::IrqPoll);
            return;
        };
        let cursor = PSI_DRAIN_CURSOR_ID.load(Ordering::Acquire);
        for (&id, cg) in registry.range(cursor..) {
            if !cg.has_any_psi_trigger() {
                continue;
            }
            if stack_len < BATCH_CAP {
                stack_cgs[stack_len] = Some(cg.clone());
                stack_len += 1;
            } else {
                truncated = true;
                next_cursor = id;
                break;
            }
        }
    }
    PSI_DRAIN_CURSOR_ID.store(if truncated { next_cursor } else { 0 }, Ordering::Release);

    let mut any_retry = !state_drained
        || ring_drop_retry
        || truncated
        || PENDING_PSI_STATE_COUNT.load(Ordering::Acquire) != 0;
    for cg in stack_cgs[..stack_len].iter().flatten() {
        if cg.stats.psi.io.has_triggers.load(Ordering::Acquire) {
            if !cg.flush_active_io_psi_softirq_only(now_ns) {
                any_retry = true;
            }
            any_retry |= cg.stats.psi.io.drain_deferred_notifications(now_ns);
        }
        if cg.stats.psi.cpu.has_triggers.load(Ordering::Acquire) {
            any_retry |= cg.stats.psi.cpu.drain_deferred_notifications(now_ns);
        }
        if cg.stats.psi.memory.has_triggers.load(Ordering::Acquire) {
            any_retry |= cg.stats.psi.memory.drain_deferred_notifications(now_ns);
        }
    }
    if any_retry {
        PSI_DEFERRED_NOTIFY_PENDING.store(true, Ordering::Release);
        crate::softirq::raise_softirq_irqoff(crate::softirq::SoftirqVec::IrqPoll);
    }
}

/// IRQ-safe fast-path hook invoked when a task attached to `cgroup_id` becomes
/// runnable (`Blocked`/`Sleeping`/`Stopped` -> effectively runnable): settles
/// active `full` IO PSI intervals up to `now_ns` along its ancestor chain
/// without ever locking triggers or waking waiters under a PCB lock.
#[inline]
pub fn on_task_became_runnable_irqsafe(cgroup_id: CgroupId) {
    on_task_became_runnable_pid_irqsafe(cgroup_id, None);
}

/// PID-aware IRQ-safe runnable arrival hook (ignores transitions by tasks that
/// are already excluded as actively stalled on `io.max`).
#[inline]
pub fn on_task_became_runnable_pid_irqsafe(cgroup_id: CgroupId, pid: Option<u64>) {
    if ANY_IO_PSI_STALL_ACTIVE.load(Ordering::Relaxed) == 0 {
        return;
    }
    on_task_became_runnable_pid_at(cgroup_id, pid, io_throttle_now_ns());
}

/// Deterministic timestamp variant of [`on_task_became_runnable_irqsafe`].
pub fn on_task_became_runnable_at(cgroup_id: CgroupId, now_ns: u64) {
    on_task_became_runnable_pid_at(cgroup_id, None, now_ns);
}

/// PID-aware deterministic timestamp runnable arrival hook.
pub fn on_task_became_runnable_pid_at(cgroup_id: CgroupId, pid: Option<u64>, now_ns: u64) {
    if ANY_IO_PSI_STALL_ACTIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let seq = next_psi_state_seq();
    let cur_opt = match try_lookup_cgroup_status(cgroup_id) {
        TryLookupCgroup::Found(c) => Some(c),
        TryLookupCgroup::NotFound => return,
        TryLookupCgroup::Contended => None,
    };
    let Some(mut cur) = cur_opt else {
        enqueue_pending_psi_state_event(cgroup_id, None, pid, true, false, seq, now_ns, false);
        return;
    };
    if PENDING_PSI_STATE_COUNT.load(Ordering::Acquire) != 0
        || PENDING_PSI_DRAINING.load(Ordering::Acquire)
    {
        enqueue_pending_psi_state_event(
            cgroup_id,
            Some(&cur),
            pid,
            true,
            false,
            seq,
            now_ns,
            false,
        );
        return;
    }
    let mut depth = 0u32;
    loop {
        if cur.psi_overflow_pending.load(Ordering::Acquire)
            || !cur.note_subtree_task_became_runnable_at(pid, seq, now_ns)
        {
            enqueue_pending_psi_state_event(
                cur.id,
                Some(&cur),
                pid,
                true,
                true,
                seq,
                now_ns,
                false,
            );
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth += 1;
        match cur.parent() {
            Some(p) => cur = p,
            None => break,
        }
    }
}

/// IRQ-safe fast-path hook invoked when a task attached to `cgroup_id` leaves
/// effective runnable state (`Running`/`Ready` -> `Blocked`/`Stopped`/`Zombie`/
/// armed sleep deadline): settles active IO PSI time up to `now_ns` along its
/// ancestor chain and transitions immediately to `full` when the last non-stalled
/// runnable sibling departs.
#[inline]
pub fn on_task_left_runnable_irqsafe(cgroup_id: CgroupId) {
    on_task_left_runnable_pid_irqsafe(cgroup_id, None);
}

/// PID-aware IRQ-safe runnable departure hook (ignores transitions by tasks that
/// are already excluded as actively stalled on `io.max`).
#[inline]
pub fn on_task_left_runnable_pid_irqsafe(cgroup_id: CgroupId, pid: Option<u64>) {
    if ANY_IO_PSI_STALL_ACTIVE.load(Ordering::Relaxed) == 0 {
        return;
    }
    on_task_left_runnable_pid_at(cgroup_id, pid, io_throttle_now_ns());
}

/// Deterministic timestamp variant of [`on_task_left_runnable_irqsafe`].
pub fn on_task_left_runnable_at(cgroup_id: CgroupId, now_ns: u64) {
    on_task_left_runnable_pid_at(cgroup_id, None, now_ns);
}

/// PID-aware deterministic timestamp runnable departure hook.
pub fn on_task_left_runnable_pid_at(cgroup_id: CgroupId, pid: Option<u64>, now_ns: u64) {
    if ANY_IO_PSI_STALL_ACTIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let seq = next_psi_state_seq();
    let cur_opt = match try_lookup_cgroup_status(cgroup_id) {
        TryLookupCgroup::Found(c) => Some(c),
        TryLookupCgroup::NotFound => return,
        TryLookupCgroup::Contended => None,
    };
    let Some(mut cur) = cur_opt else {
        enqueue_pending_psi_state_event(cgroup_id, None, pid, false, false, seq, now_ns, false);
        return;
    };
    if PENDING_PSI_STATE_COUNT.load(Ordering::Acquire) != 0
        || PENDING_PSI_DRAINING.load(Ordering::Acquire)
    {
        enqueue_pending_psi_state_event(
            cgroup_id,
            Some(&cur),
            pid,
            false,
            false,
            seq,
            now_ns,
            false,
        );
        return;
    }
    let mut depth = 0u32;
    loop {
        if cur.psi_overflow_pending.load(Ordering::Acquire)
            || !cur.note_subtree_task_left_runnable_at(pid, seq, now_ns)
        {
            enqueue_pending_psi_state_event(
                cur.id,
                Some(&cur),
                pid,
                false,
                true,
                seq,
                now_ns,
                false,
            );
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth += 1;
        match cur.parent() {
            Some(p) => cur = p,
            None => break,
        }
    }
}

/// Settle source-exclusive and target-exclusive PSI intervals when a task
/// commits a cgroup migration, leaving shared ancestors untouched.
///
/// Production callers holding the target PCB lock pass `task_is_runnable =
/// Some(proc.is_effectively_runnable_at(now_tick))` so this path NEVER acquires
/// `PROCESS_TABLE` (avoiding `PCB -> PROCESS_TABLE` lock inversion) and NEVER
/// re-locks the caller's already-held PCB.
fn notify_psi_task_migrated(
    task: TaskId,
    source_chain: &CgroupArcChain,
    source_exclusive_len: usize,
    target_chain: &CgroupArcChain,
    target_exclusive_len: usize,
    now_ns: u64,
    task_is_runnable: Option<bool>,
) {
    if ANY_IO_PSI_STALL_ACTIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let is_runnable = match task_is_runnable {
        Some(r) => Some(r),
        None => {
            let now_tick = crate::get_ticks();
            match crate::process::try_get_process(task as usize) {
                Some(Some(proc_arc)) => proc_arc
                    .try_lock()
                    .map(|p| p.is_effectively_runnable_at(now_tick)),
                Some(None) => Some(false),
                None => None,
            }
        }
    };
    let seq = next_psi_state_seq();
    let defer_for_order = PENDING_PSI_STATE_COUNT.load(Ordering::Acquire) != 0
        || PENDING_PSI_DRAINING.load(Ordering::Acquire);
    match is_runnable {
        Some(false) => {}
        Some(true) => {
            for idx in 0..source_exclusive_len {
                if let Some(node) = source_chain.get(idx) {
                    if defer_for_order || node.psi_overflow_pending.load(Ordering::Acquire) {
                        enqueue_pending_psi_state_event(
                            node.id,
                            Some(node),
                            Some(task),
                            false,
                            true,
                            seq,
                            now_ns,
                            false,
                        );
                    } else {
                        let mut tr = node.io_psi_tracker.lock();
                        node.note_subtree_task_left_runnable_locked(
                            &mut tr,
                            Some(task),
                            seq,
                            now_ns,
                        );
                    }
                }
            }
            for idx in 0..target_exclusive_len {
                if let Some(node) = target_chain.get(idx) {
                    if defer_for_order || node.psi_overflow_pending.load(Ordering::Acquire) {
                        enqueue_pending_psi_state_event(
                            node.id,
                            Some(node),
                            Some(task),
                            true,
                            true,
                            seq,
                            now_ns,
                            false,
                        );
                    } else {
                        let mut tr = node.io_psi_tracker.lock();
                        node.note_subtree_task_became_runnable_locked(
                            &mut tr,
                            Some(task),
                            seq,
                            now_ns,
                        );
                    }
                }
            }
        }
        None => {
            for idx in 0..source_exclusive_len {
                if let Some(node) = source_chain.get(idx) {
                    let mut tr = node.io_psi_tracker.lock();
                    if tr.has_sync_task_stall() {
                        tr.known_other_runnable = None;
                        tr.full_state_dirty = true;
                        tr.state_epoch = tr.state_epoch.wrapping_add(1);
                    }
                }
            }
            for idx in 0..target_exclusive_len {
                if let Some(node) = target_chain.get(idx) {
                    let mut tr = node.io_psi_tracker.lock();
                    if tr.has_sync_task_stall() {
                        tr.known_other_runnable = None;
                        tr.full_state_dirty = true;
                        tr.state_epoch = tr.state_epoch.wrapping_add(1);
                    }
                }
            }
        }
    }
}

/// The root cgroup (id=0, all controllers enabled).
pub static ROOT_CGROUP: Lazy<CgroupArc> = Lazy::new(|| {
    let root = CgroupNode::try_new_root().expect("root cgroup heap admission failed");
    let prepared = PreparedAdmittedMapCapacity::try_new(HeapClass::Cgroup, 1)
        .expect("root cgroup registry admission failed");
    let (retired, rejected) = {
        let mut registry = CGROUP_REGISTRY.write();
        let retired = registry
            .install_prepared_deferred(prepared)
            .expect("prepared root cgroup registry backing rejected");
        let rejected = registry
            .insert_unique_reserved(root.id, root.clone())
            .err()
            .map(|(_id, root)| root);
        (retired, rejected)
    };
    drop(retired);
    if let Some(rejected) = rejected {
        drop(rejected);
        panic!("duplicate root cgroup publication");
    }
    root
});

/// Monotonic ID generator for cgroups (starts at 1, root is 0).
static NEXT_CGROUP_ID: AtomicU64 = AtomicU64::new(1);

/// Global cgroup count for quota enforcement.
static CGROUP_COUNT: AtomicU32 = AtomicU32::new(1); // Root counts as 1

/// Exclusive, allocation-free pin for one membership migration.
///
/// Construction runs under `CGROUP_REGISTRY.read()`, so deletion cannot pass
/// between identity validation and publication of the freeze. Once armed, the
/// registry guard is released; delete and overlapping migrations fail closed,
/// while endpoint attach/detach serialize normally on their task-set locks.
struct CgroupMembershipFreeze {
    first: CgroupArc,
    second: Option<CgroupArc>,
}

impl CgroupMembershipFreeze {
    fn try_new(from: &CgroupArc, to: &CgroupArc) -> Option<Self> {
        let same = Arc::ptr_eq(from, to);
        let (first, second) = if same || from.id() <= to.id() {
            (from, (!same).then_some(to))
        } else {
            (to, Some(from))
        };

        first
            .membership_frozen
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()?;
        if let Some(second) = second {
            if second
                .membership_frozen
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                first.membership_frozen.store(false, Ordering::Release);
                return None;
            }
        }

        Some(Self {
            first: first.clone(),
            second: second.cloned(),
        })
    }
}

impl Drop for CgroupMembershipFreeze {
    fn drop(&mut self) {
        if let Some(second) = self.second.as_ref() {
            second.membership_frozen.store(false, Ordering::Release);
        }
        self.first.membership_frozen.store(false, Ordering::Release);
    }
}

// ============================================================================
// Public API
// ============================================================================

/// Initializes the cgroup subsystem.
///
/// This forces initialization of the root cgroup and registry.
/// Should be called during kernel initialization.
pub fn init() {
    // Force lazy initialization
    let _ = ROOT_CGROUP.id();
    klog_always!("[cgroup] Cgroup v2 subsystem initialized (root id=0)");
}

/// Looks up a cgroup by its ID.
///
/// Returns `None` if the cgroup doesn't exist.
pub fn lookup_cgroup(id: CgroupId) -> Option<CgroupArc> {
    if id == 0 {
        return Some(ROOT_CGROUP.clone());
    }
    CGROUP_REGISTRY.read().get(&id).cloned()
}

/// Allocation-free ancestry snapshot of `cgroup.kill` generations captured
/// before `fork()` / `clone()` attaches a child task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CgroupKillToken {
    ancestors: [(CgroupId, u64); CGROUP_CHAIN_CAPACITY],
    len: u8,
    active: bool,
    target_missing: bool,
}

impl CgroupKillToken {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    pub fn is_missing(&self) -> bool {
        self.target_missing
    }
}

/// Capture the `cgroup.kill` state across `id` and all non-root ancestors
/// under one `CGROUP_REGISTRY.read()` guard BEFORE attaching a child task.
///
/// Preserves the asymmetric `kill_seq` -> `active_kills` load order so a
/// concurrent kill that starts and commits mid-snapshot cannot go unobserved.
pub fn snapshot_kill_state(id: CgroupId) -> CgroupKillToken {
    let mut token = CgroupKillToken {
        ancestors: [(0, 0); CGROUP_CHAIN_CAPACITY],
        len: 0,
        active: false,
        target_missing: false,
    };
    if id == 0 {
        return token;
    }
    let reg = CGROUP_REGISTRY.read();
    let mut cur_id = id;
    while cur_id != 0 {
        let idx = token.len as usize;
        if idx >= CGROUP_CHAIN_CAPACITY {
            token.active = true;
            return token;
        }
        let Some(node) = reg.get(&cur_id) else {
            if cur_id == id {
                token.target_missing = true;
            } else {
                token.active = true;
            }
            return token;
        };
        // CRITICAL load order: read `kill_seq` BEFORE `active_kills`.
        let seq = node.kill_seq.load(Ordering::SeqCst);
        let active = node.active_kills.load(Ordering::SeqCst);
        token.ancestors[idx] = (cur_id, seq);
        token.len += 1;
        if active != 0 {
            token.active = true;
        }
        match node.parent_id {
            Some(parent) => cur_id = parent,
            None => break,
        }
    }
    token
}

/// Pre-commit check: return `true` if a tentative or committed `cgroup.kill`
/// overlapped with the `fork()` / `clone()` window on `id` or any ancestor,
/// or if any ancestor disappeared.
///
/// Preserves the reverse `active_kills` -> `kill_seq` load order.
pub fn kill_state_triggered(id: CgroupId, token: CgroupKillToken) -> bool {
    if id == 0 {
        return false;
    }
    if token.active || token.target_missing {
        return true;
    }
    let reg = CGROUP_REGISTRY.read();
    let mut cur_id = id;
    let mut idx = 0usize;
    while cur_id != 0 {
        if idx >= token.len as usize {
            return true;
        }
        let Some(node) = reg.get(&cur_id) else {
            return true;
        };
        let (expected_id, expected_seq) = token.ancestors[idx];
        if expected_id != cur_id {
            return true;
        }
        // CRITICAL load order: read `active_kills` BEFORE `kill_seq`.
        if node.active_kills.load(Ordering::SeqCst) != 0
            || node.kill_seq.load(Ordering::SeqCst) != expected_seq
        {
            return true;
        }
        idx += 1;
        match node.parent_id {
            Some(parent) => cur_id = parent,
            None => break,
        }
    }
    idx != token.len as usize
}

/// Post-commit check: return `true` ONLY if a `cgroup.kill` actually committed
/// (`kill_seq` advanced) on `id` or any snapshotted ancestor since `token`.
/// Never fabricates a fatal signal on tentative `active_kills` (which may abort
/// with OOM before signaling) or transient lookup failures.
pub fn kill_committed_since(id: CgroupId, token: CgroupKillToken) -> bool {
    if id == 0 {
        return false;
    }
    let reg = CGROUP_REGISTRY.read();
    for &(cid, expected_seq) in &token.ancestors[..token.len as usize] {
        if let Some(node) = reg.get(&cid) {
            if node.kill_seq.load(Ordering::SeqCst) != expected_seq {
                return true;
            }
        }
    }
    false
}

/// Error returned when serializing child cgroup attachment against a
/// concurrent `cgroup.kill`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KillSafeAttachError {
    /// Calling parent already has a fatal kill pending (`EINTR`).
    ParentKilled,
    /// `CLONE_INTO_CGROUP` target cgroup does not exist or was deleted (`ENOENT`).
    CgroupNotFound,
    /// Target cgroup `pids.max` / memory limit rejected attachment (`EAGAIN`).
    PidsLimitExceeded,
    /// A tentative `cgroup.kill` remained active past the bounded spin budget (`EAGAIN`).
    KillActive,
}

/// Result of a single production cgroup attach attempt serialized against
/// concurrent `cgroup.kill`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KillSafeAttachStep {
    /// `child_pid` is attached to `target_cgroup_id` ahead of every overlapping
    /// or future `kill_subtree()` snapshot.
    Attached,
    /// An active or committed `cgroup.kill` overlapped `[snapshot, attach]`;
    /// `child_pid` was detached (if attached) so the caller must drop PCB locks,
    /// wait via [`wait_for_active_kills_to_drain`], and retry.
    NeedWaitAndRetry,
}

/// Shared single-attempt production primitive used by BOTH `fork.rs` (under
/// parent PCB lock) and `syscall/proc.rs` (`attach_task_serialized_against_kill`).
///
/// Captures `snapshot_kill_state`, attaches `child_pid`, and immediately
/// verifies `!kill_state_triggered`; if a kill was active or overlapped,
/// detaches `child_pid` and returns `Ok(KillSafeAttachStep::NeedWaitAndRetry)`.
pub fn try_attach_once_against_kill(
    target_cgroup_id: CgroupId,
    child_pid: TaskId,
    strict: bool,
) -> Result<KillSafeAttachStep, KillSafeAttachError> {
    try_attach_once_against_kill_with_hook(target_cgroup_id, child_pid, strict, || {})
}

pub(crate) fn try_attach_once_against_kill_with_hook<H>(
    target_cgroup_id: CgroupId,
    child_pid: TaskId,
    strict: bool,
    mut after_attach_hook: H,
) -> Result<KillSafeAttachStep, KillSafeAttachError>
where
    H: FnMut(),
{
    let token = snapshot_kill_state(target_cgroup_id);
    if token.is_missing() {
        return Err(if strict {
            KillSafeAttachError::CgroupNotFound
        } else {
            KillSafeAttachError::KillActive
        });
    }
    if token.is_active() {
        return Ok(KillSafeAttachStep::NeedWaitAndRetry);
    }
    let attach_res = if strict {
        attach_task_strict(target_cgroup_id, child_pid)
    } else {
        attach_task_by_id(target_cgroup_id, child_pid)
    };
    if let Err(cg_err) = attach_res {
        return Err(match cg_err {
            CgroupError::NotFound => KillSafeAttachError::CgroupNotFound,
            _ => KillSafeAttachError::PidsLimitExceeded,
        });
    }
    after_attach_hook();
    // Immediately verify no `kill_subtree()` overlapped `[snapshot, attach]`
    // and could have snapshotted `target_node` before `child_pid` joined.
    if !kill_state_triggered(target_cgroup_id, token) {
        return Ok(KillSafeAttachStep::Attached);
    }
    detach_task_by_id(target_cgroup_id, child_pid);
    Ok(KillSafeAttachStep::NeedWaitAndRetry)
}

/// Scheduler-aware, fatal-signal-interruptible wait (with NO PCB or cgroup
/// locks held) for any tentative `active_kills` on `id` or its ancestors to
/// drain, mirroring `ForkMmReservation::acquire_waiting`.
pub fn wait_for_active_kills_to_drain<F>(
    id: CgroupId,
    strict: bool,
    parent_pending_kill: F,
) -> Result<(), KillSafeAttachError>
where
    F: FnMut() -> bool,
{
    wait_for_active_kills_to_drain_with_hook(id, strict, parent_pending_kill, || {})
}

fn wait_for_active_kills_to_drain_with_hook<F, H>(
    id: CgroupId,
    strict: bool,
    mut parent_pending_kill: F,
    mut on_active_observed: H,
) -> Result<(), KillSafeAttachError>
where
    F: FnMut() -> bool,
    H: FnMut(),
{
    const MAX_WAIT_MS: u64 = 1_000;
    const FALLBACK_MAX_SPINS: usize = 200_000;
    let start_ms = crate::time::current_timestamp_ms();
    #[cfg(test)]
    let start_instant = {
        extern crate std;
        std::time::Instant::now()
    };
    let mut spins: usize = 0;
    let mut notified_hook = false;
    loop {
        if parent_pending_kill() {
            return Err(KillSafeAttachError::ParentKilled);
        }
        let token = snapshot_kill_state(id);
        if token.is_missing() {
            return Err(if strict {
                KillSafeAttachError::CgroupNotFound
            } else {
                KillSafeAttachError::KillActive
            });
        }
        if !token.is_active() {
            return Ok(());
        }
        if !notified_hook {
            notified_hook = true;
            on_active_observed();
        }
        let now_ms = crate::time::current_timestamp_ms();
        let timed_out = if now_ms != start_ms {
            now_ms.saturating_sub(start_ms) >= MAX_WAIT_MS
        } else {
            #[cfg(test)]
            {
                extern crate std;
                start_instant.elapsed() >= std::time::Duration::from_millis(MAX_WAIT_MS)
            }
            #[cfg(not(test))]
            {
                spins >= FALLBACK_MAX_SPINS
            }
        };
        if timed_out {
            return if parent_pending_kill() {
                Err(KillSafeAttachError::ParentKilled)
            } else {
                Err(KillSafeAttachError::KillActive)
            };
        }
        spins = spins.saturating_add(1);
        core::hint::spin_loop();
        crate::scheduler_hook::force_reschedule();
        #[cfg(test)]
        {
            extern crate std;
            std::thread::yield_now();
        }
    }
}

/// Attach `child_pid` to `target_cgroup_id` serialized against any concurrent
/// `cgroup.kill` covering `target_cgroup_id` or its ancestors (caller holds NO
/// PCB locks).
///
/// Guarantees that upon `Ok(())`, `child_pid` was inserted into
/// `target_node.processes` with zero overlapping pre-existing `kill_subtree()`
/// passes, so every subsequent or overlapping `kill_subtree()` will snapshot
/// `child_pid` and deliver `SIGKILL` exactly once without needing a redundant
/// post-commit fork-side `SIGKILL`.
pub fn attach_task_serialized_against_kill<F>(
    target_cgroup_id: CgroupId,
    child_pid: TaskId,
    strict: bool,
    parent_pending_kill: F,
) -> Result<(), KillSafeAttachError>
where
    F: FnMut() -> bool,
{
    attach_task_serialized_against_kill_with_hooks(
        target_cgroup_id,
        child_pid,
        strict,
        parent_pending_kill,
        || {},
        || {},
    )
}

fn attach_task_serialized_against_kill_with_hooks<F, H1, H2>(
    target_cgroup_id: CgroupId,
    child_pid: TaskId,
    strict: bool,
    mut parent_pending_kill: F,
    mut after_attach_hook: H1,
    mut on_active_observed: H2,
) -> Result<(), KillSafeAttachError>
where
    F: FnMut() -> bool,
    H1: FnMut(),
    H2: FnMut(),
{
    const MAX_WAIT_MS: u64 = 1_000;
    const MAX_ATTEMPTS: usize = 1024;
    let start_ms = crate::time::current_timestamp_ms();
    #[cfg(test)]
    let start_instant = {
        extern crate std;
        std::time::Instant::now()
    };
    for attempt in 0..MAX_ATTEMPTS {
        if parent_pending_kill() {
            return Err(KillSafeAttachError::ParentKilled);
        }
        match try_attach_once_against_kill_with_hook(
            target_cgroup_id,
            child_pid,
            strict,
            &mut after_attach_hook,
        )? {
            KillSafeAttachStep::Attached => return Ok(()),
            KillSafeAttachStep::NeedWaitAndRetry => {
                wait_for_active_kills_to_drain_with_hook(
                    target_cgroup_id,
                    strict,
                    &mut parent_pending_kill,
                    &mut on_active_observed,
                )?;
                let now_ms = crate::time::current_timestamp_ms();
                let timed_out = if now_ms != start_ms {
                    now_ms.saturating_sub(start_ms) >= MAX_WAIT_MS
                } else {
                    #[cfg(test)]
                    {
                        extern crate std;
                        start_instant.elapsed() >= std::time::Duration::from_millis(MAX_WAIT_MS)
                    }
                    #[cfg(not(test))]
                    {
                        attempt + 1 >= MAX_ATTEMPTS
                    }
                };
                if timed_out {
                    break;
                }
            }
        }
    }
    if parent_pending_kill() {
        Err(KillSafeAttachError::ParentKilled)
    } else {
        Err(KillSafeAttachError::KillActive)
    }
}

/// Zero-`Arc::clone` task attach for root cgroup (`id == 0`) on fork/clone hot paths.
#[inline]
pub fn attach_task_by_id(id: CgroupId, task: TaskId) -> Result<(), CgroupError> {
    if id == 0 {
        return ROOT_CGROUP.attach_task(task);
    }
    if let Some(cg) = lookup_cgroup(id) {
        cg.attach_task(task)
    } else {
        Ok(())
    }
}

/// Strict variant of [`attach_task_by_id`] for `clone3(CLONE_INTO_CGROUP)`:
/// fails with [`CgroupError::NotFound`] if the target cgroup was deleted or
/// does not exist rather than silently succeeding.
pub fn attach_task_strict(id: CgroupId, task: TaskId) -> Result<(), CgroupError> {
    if id == 0 {
        return ROOT_CGROUP.attach_task(task);
    }
    let cg = lookup_cgroup(id).ok_or(CgroupError::NotFound)?;
    cg.attach_task(task)
}

/// Zero-`Arc::clone` task detach for root cgroup (`id == 0`) on exit hot paths.
#[inline]
pub fn detach_task_by_id(id: CgroupId, task: TaskId) {
    if id == 0 {
        let _ = ROOT_CGROUP.detach_task(task);
        return;
    }
    if let Some(cg) = lookup_cgroup(id) {
        let _ = cg.detach_task(task);
    }
}

/// Zero-`Arc::clone` stats snapshot for `sys_cgroup_get_stats` / `sys_cgroup_get_stats2`.
#[inline]
pub fn snapshot_cgroup_stats(
    id: CgroupId,
) -> Option<(CgroupId, u32, CgroupControllers, CgroupStatsSnapshot)> {
    if id == 0 {
        let root = &*ROOT_CGROUP;
        return Some((
            root.id(),
            root.depth(),
            root.controllers(),
            root.get_stats(),
        ));
    }
    let registry = CGROUP_REGISTRY.read();
    let node = registry.get(&id)?;
    Some((
        node.id(),
        node.depth(),
        node.controllers(),
        node.get_stats(),
    ))
}

/// true if `target_id` is `ancestor_id` or a descendant of it.
///
/// Shared by both migration front doors (syscall 502 and cgroupfs `cgroup.procs`).
pub fn cgroup_is_descendant_of(target_id: CgroupId, ancestor_id: CgroupId) -> bool {
    if target_id == ancestor_id {
        return true;
    }
    let target = match lookup_cgroup(target_id) {
        Some(cg) => cg,
        None => return false,
    };
    let mut depth: u32 = 0;
    let mut cursor = target.parent();
    while let Some(parent) = cursor {
        if parent.id() == ancestor_id {
            return true;
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = parent.parent();
    }
    false
}

/// CLASS FIX: authorize a task migration from `from_id` → `to_id`.
///
/// Single policy for both front doors (`sys_cgroup_attach` and cgroupfs
/// `cgroup.procs`). Identity is host-mapped.
///
/// Rules (Safety > Efficiency):
/// 1. host root → Allow
/// 2. CAP_SYS_ADMIN (non-root): dest must be descendant-or-self of source
/// 3. delegated manager: **both** endpoints must be `is_delegated_to(euid)`
/// 4. else → PermissionDenied
///
/// Callers must re-invoke under the Process lock with the locked `from_id`
/// immediately before `migrate_task` (TOCTOU class).
pub fn authorize_cgroup_migrate(
    from_id: CgroupId,
    to_id: CgroupId,
    host_euid: Option<u32>,
    is_host_root: bool,
    has_cap_sys_admin: bool,
) -> Result<(), CgroupError> {
    if is_host_root {
        // Host root may re-home anywhere; still require nodes to exist so we
        // do not paper over NotFound with a later migrate_task error.
        let _ = lookup_cgroup(from_id).ok_or(CgroupError::NotFound)?;
        let _ = lookup_cgroup(to_id).ok_or(CgroupError::NotFound)?;
        return Ok(());
    }

    let from = lookup_cgroup(from_id).ok_or(CgroupError::NotFound)?;
    let to = lookup_cgroup(to_id).ok_or(CgroupError::NotFound)?;

    if has_cap_sys_admin {
        if cgroup_is_descendant_of(to_id, from_id) {
            return Ok(());
        }
        // Capabilities and delegation are independent grants.
        // A caller that happens to hold CAP_SYS_ADMIN must not lose a valid
        // delegated source+destination authorization merely because the CAP
        // descendant rule does not apply.
    }

    let euid = host_euid.ok_or(CgroupError::PermissionDenied)?;
    // Linux cgroup v2 common-ancestor delegation rule: a delegated non-root
    // manager may only migrate tasks when BOTH endpoints AND their lowest
    // common ancestor (LCA) are delegated to `euid`, preventing escape across
    // disjoint delegated subtrees under differently constrained parents.
    if to.is_delegated_to(euid) && from.is_delegated_to(euid) {
        let mut from_ancestors: [CgroupId; MAX_CGROUP_DEPTH as usize + 1] =
            [0; MAX_CGROUP_DEPTH as usize + 1];
        let mut from_len = 0usize;
        from_ancestors[from_len] = from.id();
        from_len += 1;
        let mut cursor = from.parent();
        while let Some(node) = cursor {
            if from_len >= from_ancestors.len() {
                break;
            }
            from_ancestors[from_len] = node.id();
            from_len += 1;
            cursor = node.parent();
        }
        // Walk up from `to` until reaching the lowest common ancestor with `from`.
        if from_ancestors[..from_len].contains(&to.id()) {
            // `to` is an ancestor of (or equal to) `from`, so `to` is the LCA
            // and we already verified `to.is_delegated_to(euid)`.
            return Ok(());
        }
        let mut depth: u32 = 0;
        let mut to_cursor = to.parent();
        while let Some(node) = to_cursor {
            if from_ancestors[..from_len].contains(&node.id()) {
                return if node.is_delegated_to(euid) {
                    Ok(())
                } else {
                    Err(CgroupError::PermissionDenied)
                };
            }
            if depth >= MAX_CGROUP_DEPTH {
                break;
            }
            depth = depth.saturating_add(1);
            to_cursor = node.parent();
        }
    }
    Err(CgroupError::PermissionDenied)
}

/// Non-blocking sibling of `lookup_cgroup` for
/// IRQ / IRQ-disabled contexts (the timer-tick CPU accounting at
/// `on_clock_tick`, and the scheduler pick path via `cpu_quota_is_throttled`).
///
/// `lookup_cgroup` takes a BLOCKING `CGROUP_REGISTRY.read()` on a non-reentrant
/// `spin::RwLock`. If a same-CPU process-context writer (`create_cgroup` 1202 /
/// `delete_cgroup` 1639 / `migrate_task` 1708, all IRQs-enabled) is interrupted
/// mid-hold by the timer, the IRQ's blocking read spins forever on the lock the
/// suspended writer can never release → deterministic self-deadlock.
///
/// `try_read()` returns `None` immediately (never spins) on writer contention,
/// so this CANNOT block in an IRQ-off context regardless of writer discipline —
/// eliminating the deadlock class at the single chokepoint every IRQ-unsafe
/// registry read flows through. Mirrors the existing `cgroup.limits.try_lock()`
/// IRQ-safety pattern (2589). Root (id 0) short-circuits to `ROOT_CGROUP` and
/// never touches the registry, so it always resolves even in IRQ context.
enum TryLookupCgroup {
    Found(CgroupArc),
    NotFound,
    Contended,
}

#[inline]
fn try_lookup_cgroup_status(id: CgroupId) -> TryLookupCgroup {
    if id == 0 {
        return TryLookupCgroup::Found(ROOT_CGROUP.clone());
    }
    match CGROUP_REGISTRY.try_read() {
        Some(g) => match g.get(&id) {
            Some(cg) => TryLookupCgroup::Found(cg.clone()),
            None => TryLookupCgroup::NotFound,
        },
        None => TryLookupCgroup::Contended,
    }
}

pub fn try_lookup_cgroup(id: CgroupId) -> Option<CgroupArc> {
    match try_lookup_cgroup_status(id) {
        TryLookupCgroup::Found(cg) => Some(cg),
        TryLookupCgroup::NotFound | TryLookupCgroup::Contended => None,
    }
}

/// Creates a new child cgroup under the specified parent.
///
/// This is a convenience wrapper around `CgroupNode::new_child()`.
/// Fixed-size Level-8 leaf hash mirror of `(child_cgroup_id, parent_cgroup_id)`
/// pairs so net dataplane hooks (`BPF_CGROUP_INET_INGRESS` / `EGRESS`) can walk
/// a socket's cgroup ancestor chain in O(depth) WITHOUT ever acquiring Level-5
/// `CGROUP_REGISTRY`.
///
/// Updates are performed strictly while holding `CGROUP_REGISTRY.write()` inside
/// `CgroupNode::new_child()` and `delete_cgroup()` so create/delete races can
/// never leave permanent stale rows, and a full table fails creation closed with
/// `CgroupError::CgroupLimit`.
const CGROUP_PARENT_LEAF_CAP: usize = MAX_CGROUPS;
const CGROUP_PARENT_LEAF_SLOTS: usize = MAX_CGROUPS * 2;
const CGROUP_PARENT_LEAF_MASK: usize = CGROUP_PARENT_LEAF_SLOTS - 1;
const _: () = assert!(CGROUP_PARENT_LEAF_SLOTS.is_power_of_two());

struct CgroupParentLeafTable {
    slots: [(u64, u64); CGROUP_PARENT_LEAF_SLOTS],
    len: usize,
}

impl CgroupParentLeafTable {
    const fn new() -> Self {
        Self {
            slots: [(0, 0); CGROUP_PARENT_LEAF_SLOTS],
            len: 0,
        }
    }

    #[inline]
    const fn hash_slot(id: u64) -> usize {
        ((id.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 51) as usize & CGROUP_PARENT_LEAF_MASK
    }

    #[inline]
    fn lookup(&self, child_id: u64) -> Option<u64> {
        if child_id == 0 {
            return None;
        }
        let mut idx = Self::hash_slot(child_id);
        for _ in 0..CGROUP_PARENT_LEAF_SLOTS {
            let (cid, pid) = self.slots[idx];
            if cid == 0 {
                return None;
            }
            if cid == child_id {
                return Some(pid);
            }
            idx = (idx + 1) & CGROUP_PARENT_LEAF_MASK;
        }
        None
    }

    fn insert(&mut self, child_id: u64, parent_id: u64) -> Result<(), CgroupError> {
        if child_id == 0 {
            return Ok(());
        }
        let mut idx = Self::hash_slot(child_id);
        for _ in 0..CGROUP_PARENT_LEAF_SLOTS {
            let (cid, pid) = &mut self.slots[idx];
            if *cid == child_id {
                *pid = parent_id;
                return Ok(());
            }
            if *cid == 0 {
                if self.len >= CGROUP_PARENT_LEAF_CAP {
                    return Err(CgroupError::CgroupLimit);
                }
                *cid = child_id;
                *pid = parent_id;
                self.len += 1;
                return Ok(());
            }
            idx = (idx + 1) & CGROUP_PARENT_LEAF_MASK;
        }
        Err(CgroupError::CgroupLimit)
    }

    fn remove(&mut self, child_id: u64) -> bool {
        if child_id == 0 {
            return false;
        }
        let mut idx = Self::hash_slot(child_id);
        for _ in 0..CGROUP_PARENT_LEAF_SLOTS {
            let cid = self.slots[idx].0;
            if cid == 0 {
                return false;
            }
            if cid == child_id {
                // Backward-shift deletion preserves probe chains with zero
                // tombstones across arbitrary create/delete churn.
                let mut hole = idx;
                let mut cur = (hole + 1) & CGROUP_PARENT_LEAF_MASK;
                loop {
                    let entry = self.slots[cur];
                    if entry.0 == 0 {
                        self.slots[hole] = (0, 0);
                        break;
                    }
                    let natural = Self::hash_slot(entry.0);
                    let dist_cur = cur.wrapping_sub(natural) & CGROUP_PARENT_LEAF_MASK;
                    let dist_hole = hole.wrapping_sub(natural) & CGROUP_PARENT_LEAF_MASK;
                    if dist_hole < dist_cur {
                        self.slots[hole] = entry;
                        hole = cur;
                    }
                    cur = (cur + 1) & CGROUP_PARENT_LEAF_MASK;
                }
                self.len -= 1;
                return true;
            }
            idx = (idx + 1) & CGROUP_PARENT_LEAF_MASK;
        }
        false
    }
}

static CGROUP_PARENT_LEAF: spin::RwLock<CgroupParentLeafTable> =
    spin::RwLock::new(CgroupParentLeafTable::new());

pub(crate) fn try_record_cgroup_parent_leaf(
    child_id: CgroupId,
    parent_id: CgroupId,
) -> Result<(), CgroupError> {
    CGROUP_PARENT_LEAF.write().insert(child_id, parent_id)
}

pub(crate) fn record_cgroup_parent_leaf(child_id: CgroupId, parent_id: CgroupId) {
    let _ = try_record_cgroup_parent_leaf(child_id, parent_id);
}

pub(crate) fn remove_cgroup_parent_leaf(child_id: CgroupId) {
    let _ = CGROUP_PARENT_LEAF.write().remove(child_id);
}

/// Populate `out` with `[cgroup_id, parent, ..., 0]` (up to `MAX_CGROUP_DEPTH + 1` = 9
/// entries) using strictly the Level-8 leaf hash mirror (O(depth), never locks
/// `CGROUP_REGISTRY`).
pub(crate) fn cgroup_ancestor_chain_leaf(
    cgroup_id: CgroupId,
    out: &mut [u64; MAX_CGROUP_DEPTH as usize + 1],
) -> usize {
    let mut len = 0usize;
    out[len] = cgroup_id;
    len += 1;
    if cgroup_id == 0 {
        return len;
    }
    let table = CGROUP_PARENT_LEAF.read();
    let mut cur = cgroup_id;
    while cur != 0 && len < out.len() {
        let parent = table.lookup(cur).unwrap_or(0);
        out[len] = parent;
        len += 1;
        if parent == cur {
            break;
        }
        cur = parent;
    }
    len
}

pub fn create_cgroup(
    parent_id: CgroupId,
    controllers: CgroupControllers,
) -> Result<CgroupArc, CgroupError> {
    let parent = lookup_cgroup(parent_id).ok_or(CgroupError::NotFound)?;
    CgroupNode::new_child(&parent, controllers)
}

/// Delegate management of a cgroup subtree to `uid`.
///
/// Root (euid 0), holders of CAP_SYS_ADMIN, or existing delegated managers
/// of this cgroup's subtree may call this.  Delegated managers may sub-delegate
/// within their delegated scope.
///
/// Once delegated, the specified UID may create/delete children, set limits
/// (bounded by the parent), and migrate tasks within this cgroup and all its
/// descendants.
///
/// Pass `uid = None` to revoke delegation.
///
/// # Returns
///
/// On success, returns the previous `delegate_uid` value for audit trail.
///
/// # Errors
///
/// * `PermissionDenied` - Caller lacks root, CAP_SYS_ADMIN, or delegation
/// * `NotFound` - Cgroup ID does not exist
pub fn delegate_cgroup(
    id: CgroupId,
    uid: Option<u32>,
    caller_authorized: bool,
) -> Result<Option<u32>, CgroupError> {
    if !caller_authorized {
        return Err(CgroupError::PermissionDenied);
    }
    let node = lookup_cgroup(id).ok_or(CgroupError::NotFound)?;
    let old_uid = core::mem::replace(&mut *node.delegate_uid.lock(), uid);
    Ok(old_uid)
}

/// Deletes a cgroup by ID.
///
/// The cgroup must be empty (no children, no attached tasks).
///
/// # Errors
///
/// * `NotFound` - Cgroup doesn't exist
/// * `NotEmpty` - Cgroup has children or attached tasks
/// * `PermissionDenied` - Cannot delete root cgroup
///
/// # CODEX FIX: Atomicity
///
/// Previously there was a TOCTOU race between checking emptiness and removing
/// from the registry. Now we hold the registry write lock throughout the operation,
/// preventing new tasks from being attached between the check and removal.
///
/// # R77-1 FIX: Deletion Flag
///
/// Additionally, we set the `deleted` flag before checking emptiness to block
/// any late attaches from threads holding old Arc<CgroupNode> references.
/// The attach_task() method checks this flag and rejects attaches to deleted cgroups.
pub fn delete_cgroup(id: CgroupId) -> Result<(), CgroupError> {
    if id == 0 {
        return Err(CgroupError::PermissionDenied);
    }

    // BEFORE taking the
    // registry write lock, FIRST drain any autoreaped zombie threads/leaders
    // (which releases their remaining user-mm memory charges), sweep dead-`Weak`
    // socket bindings across ALL namespaces, THEN flush the deferred per-cgroup
    // port-uncharge queue in process context.
    // The sweep reclaims a charge stranded by a socket dropped without close() /
    // in a quiescent sibling netns (which the rate-gated reschedule sweep may not
    // have visited yet) so it stops inflating `ports_current` at the emptiness
    // gate below; the drain then applies every enqueued (swept + just-exited)
    // uncharge so the gate samples the true live count. A genuinely LIVE charge
    // (its `Weak` still upgrades) is left intact and correctly fails the delete
    // closed (the R169-3 loud-strand guarantee). ALL steps MUST run before
    // `CGROUP_REGISTRY.write()` is held: `drain_thread_autoreap` and the port
    // drain acquire `CGROUP_REGISTRY.read()` (via `uncharge_memory` /
    // `uncharge_ports`), and the non-reentrant `spin::RwLock` would self-deadlock
    // under a held write guard. `delete_cgroup` runs in process context (cgroupfs
    // rmdir / sys path) with IRQs enabled, so these blocking drains are safe here.
    crate::process::drain_thread_autoreap();
    net::socket_table().sweep_stranded_port_charges();
    net::socket_table().drain_deferred_port_uncharges();

    // CODEX FIX: Hold registry write lock throughout to prevent TOCTOU race
    // This blocks lookup_cgroup() used by attach_task(), ensuring no new
    // tasks can be attached between the emptiness check and removal.
    let mut registry = CGROUP_REGISTRY.write();

    let node = registry.get(&id).cloned().ok_or(CgroupError::NotFound)?;

    // Migration publishes this allocation-free freeze while holding
    // a registry reader, then releases the registry before any detached heap
    // preparation. A writer that arrives afterward must fail closed until the
    // membership transaction commits or rolls back.
    if node.membership_frozen.load(Ordering::Acquire) {
        drop(registry);
        drop(node);
        return Err(CgroupError::NotEmpty);
    }

    // Atomically claim the `deleted` bit BEFORE checking emptiness to block any
    // racing `attach_task()`, `new_child()`, `try_charge_memory()`, or sibling
    // `delete_cgroup()` callers. Only the CAS winner may clear `deleted` on
    // rollback or unlink `node` from the registry (critical because we may drop
    // `CGROUP_REGISTRY.write()` below to reparent surviving cache/shmem/shared
    // memory charges into the parent cgroup).
    if node
        .deleted
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        drop(registry);
        drop(node);
        return Err(CgroupError::NotEmpty);
    }

    // Check if empty while holding registry write lock
    // No new tasks can attach because:
    // 1. lookup_cgroup needs registry read lock (which we hold as write)
    // 2. attach_task() checks deleted flag (which we just set)
    if !node.children.lock().is_empty() {
        // Rollback deleted flag since deletion failed
        node.deleted.store(false, Ordering::Release);
        drop(registry);
        drop(node);
        return Err(CgroupError::NotEmpty);
    }
    if !node.processes.lock().is_empty() {
        // Rollback deleted flag since deletion failed
        node.deleted.store(false, Ordering::Release);
        drop(registry);
        drop(node);
        return Err(CgroupError::NotEmpty);
    }

    // Reject deletion while the cgroup still
    // carries LIVE per-cgroup resource charges. These charges are keyed by a
    // bare `cgid` (e.g. `PortBinding.charged_cgroup`, and the memory/fd ancestor
    // walks); if the node leaves the registry while a charge still references
    // its id, the later `uncharge_*()` -> `lookup_cgroup(id) == None` becomes a
    // SILENT no-op and the `+N` applied to every ancestor at charge time is
    // NEVER reversed → permanent ancestor over-count → eventual
    // ports.max / files.max / memory.max self-DoS of the surviving subtree (the
    // leak; ids are monotonic and never recycled, 1537, so there is no
    // misapply — only the leak). Gating the delete on the live counters (read
    // under the held write lock, `Acquire` to pair with the `SeqCst` charge
    // stores) keeps the id registry-resident until every charge is reconciled,
    // so each uncharge is guaranteed to find the node and actually decrement.
    // The `deleted` flag is already set (blocking new attach_task), and the
    // lifecycle guarantees no NEW charge lands after this gate samples zero:
    // migration is serialized under the Process lock and exit detaches the task
    // before its deferred uncharges, so the only post-gate counter motion is
    // DECREMENTS (the charge helpers themselves do not consult `deleted` — the
    // safety here is lifecycle-based, not flag-enforced).
    //
    // The PORT and FD legs of the gate sample the origin-keyed
    // PINNED counters, NOT the display counters. The display counters are
    // controller-gated (the charge walkers skip controller-disabled nodes,
    // cgroup.rs try_charge_ports/try_charge_fds), while the stored uncharge
    // key is the bare ORIGIN id — so a NET/FILES-disabled leaf's display
    // counter stayed permanently 0, this gate passed, the leaf was deleted
    // with live ancestor charges keyed to it, and the later uncharge found no
    // node and silently stranded the ancestor chain (the R170-2 reopened
    // leak). `ports_pinned`/`fds_pinned` are incremented at the origin node
    // by every charge REGARDLESS of controller bits and decremented by every
    // uncharge of that key, so "gate passes ⇒ no live charge references this
    // id" now holds by construction for both families.
    //
    // The
    // MEMORY leg now ALSO samples the origin-keyed PINNED counter `mem_pinned`,
    // the twin of `ports_pinned`/`fds_pinned`. The identical leak class applied:
    // `memory_current` is the controller-gated DISPLAY counter (the charge walk
    // pushes it only to MEMORY-controller ancestors), so a MEMORY-DISABLED leaf's
    // `memory_current` is permanently 0 while live charges are keyed to its bare
    // origin id — the gate passed, the leaf was removed, and the later
    // `uncharge_memory(id, ..) -> lookup_cgroup(id) == None` became a SILENT
    // no-op, permanently stranding the ancestor over-count (eventual memory.max
    // self-DoS). `mem_pinned` is incremented at the ORIGIN by every
    // `try_charge_memory`/`charge_memory_forced` (rolled back on rejection),
    // decremented by every `uncharge_memory`, and re-homed by
    // `migrate_memory_charges` (= charge-dest + uncharge-source) REGARDLESS of any
    // node's MEMORY controller bit — so "gate passes ⇒ no live memory charge
    // references this id" now holds by construction.
    //
    // Why this is NOW safe (the historical FA-04 objection is DEFEATED): the old
    // worry was that the memory tally is amount/origin-asymmetric (fork charges
    // one aggregated lump to the parent's cgroup; the child's exit uncharges four
    // recomputed sums; migration re-snapshots compute_cgroup_charged_bytes), so a
    // NAIVE fork-only pin would drift nonzero on an empty cgroup → permanently
    // un-deletable. SLICE-2 pins EVERY mutation INSIDE the three primitives (not
    // just the fork lump) and SLICE-1 made the exec charge migration-atomic, so
    // for a reconciled cgroup the pin TELESCOPES exactly (Σpin == Σunpin) — proven
    // by the matched-sequence self-tests that assert `MEM_UNPIN_UNDERFLOW == 0`
    // (run_cgroup_pt_kmem / _coresidency / _exec_after_migrate / _clone_abort).
    // Saturation on unpin only ever floors `mem_pinned` DOWNWARD (the lenient,
    // transiently-leaky direction shared with ports/fds) — it can NEVER drive the
    // witness above true usage, so it cannot manufacture a stuck-positive →
    // permanent un-deletability is impossible. The only residual false-delete now
    // requires a saturating OVER-uncharge (Σunpin > Σpin) to mask a real residual,
    // strictly narrower than today's no-bug-required disabled-leaf strand.
    //
    // EXCLUDED from the gate: `kmem_current` (a currently-unwired/dead stat
    // field, always 0; J2-9 page-table kmem rides `memory_current`) and
    // `vfs_dir_current` (RAII `VfsDirBudgetGuard` Arc-pins the node, so its
    // uncharge always reaches the same node it charged and self-reconciles).
    //
    // Fail-CLOSED: a transient `NotEmpty`/EBUSY (the CAP_SYS_ADMIN / delegated
    // owner retries once in-flight teardown + uncharge settles — promptly,
    // because the deferred port queue was force-drained above and exit-path
    // uncharges run on every syscall-return/idle drain) is strictly safer than
    // a silent, unrecoverable over-count. ids are never recycled, so a deferred
    // delete can never misapply to a different cgroup. A saturating
    // double-uncharge can only under-count a pinned counter (transient
    // leniency, today's risk direction) — never permanently block deletion.
    let live_ports = node.stats.ports_pinned.load(Ordering::Acquire);
    let live_fds = node.stats.fds_pinned.load(Ordering::Acquire);
    if live_ports != 0 || live_fds != 0 {
        node.deleted.store(false, Ordering::Release);
        drop(registry);
        drop(node);
        return Err(CgroupError::NotEmpty);
    }
    // MEMORY leg samples the origin-keyed pinned witness (`mem_pinned`), not
    // the controller-gated display counter `memory_current`. If the cgroup is
    // already empty of tasks and children yet still owns surviving page-cache,
    // tmpfs/ramfs/memfd, or `SharedAnonPages` charges (Linux memcg reparenting
    // on `rmdir`), release `CGROUP_REGISTRY.write()` while keeping `deleted`
    // claimed and `id` linked under `parent.children` (so neither `id` nor
    // `parent` can accept new charges or be deleted concurrently), reparent
    // those backing objects to `parent_id`, then re-acquire the write lock and
    // verify `mem_pinned == 0`. Synthetic/unbacked pins (e.g.
    // `run_cgroup_mem_pinned_delete_gate_self_test`) or live un-reaped process
    // mappings remain non-zero and still fail closed with `NotEmpty`.
    let mut live_mem = node.stats.mem_pinned.load(Ordering::Acquire);
    let need_ramfs_swap_reparent = has_swapped_ramfs_pages();
    if live_mem != 0 || need_ramfs_swap_reparent {
        let Some(parent_id) = node.parent_id else {
            node.deleted.store(false, Ordering::Release);
            drop(registry);
            drop(node);
            return Err(CgroupError::NotFound);
        };
        drop(registry);

        if live_mem != 0 {
            mm::page_cache::PAGE_CACHE.reparent_cgroup(id, parent_id, reparent_memory_charge);
            crate::fork::reparent_shared_anon_cgroup_pages(id, parent_id);
        }
        invoke_ramfs_cgroup_reparent(id, parent_id);

        registry = CGROUP_REGISTRY.write();
        let still_empty = node.children.lock().is_empty() && node.processes.lock().is_empty();
        let recheck_ports = node.stats.ports_pinned.load(Ordering::Acquire);
        let recheck_fds = node.stats.fds_pinned.load(Ordering::Acquire);
        live_mem = node.stats.mem_pinned.load(Ordering::Acquire);
        if !still_empty || recheck_ports != 0 || recheck_fds != 0 || live_mem != 0 {
            node.deleted.store(false, Ordering::Release);
            drop(registry);
            drop(node);
            return Err(CgroupError::NotEmpty);
        }
    }

    // Validate and remove under canonical registry -> children order,
    // but retain both backings until the transaction commits. Every obsolete
    // backing and every removed CgroupArc owner is destroyed after both locks.
    let Some(parent) = node.parent() else {
        node.deleted.store(false, Ordering::Release);
        drop(registry);
        drop(node);
        return Err(CgroupError::NotFound);
    };
    let mut children = parent.children.lock();
    if !children.contains(&id) {
        node.deleted.store(false, Ordering::Release);
        drop(children);
        drop(registry);
        drop(parent);
        drop(node);
        return Err(CgroupError::NotFound);
    }
    assert!(
        children.remove_retaining_capacity(&id),
        "validated cgroup child disappeared during deletion"
    );
    let removed = match registry.remove_retaining_capacity(&id) {
        Some(removed) => removed,
        None => {
            children
                .insert_reserved(id)
                .unwrap_or_else(|_| panic!("cgroup deletion rollback slot vanished"));
            node.deleted.store(false, Ordering::Release);
            drop(children);
            drop(registry);
            drop(parent);
            drop(node);
            return Err(CgroupError::NotFound);
        }
    };
    // Remove the Level-8 parent-mirror row atomically under CGROUP_REGISTRY.write()
    // (same critical section as registry removal) so concurrent create/delete
    // sequences can never leave permanent stale rows behind.
    remove_cgroup_parent_leaf(id);
    let retired_children = children.take_empty_capacity();
    let retired_registry = registry.take_empty_capacity();
    drop(children);
    drop(registry);
    {
        // Acquire freeze_lock AFTER node.deleted=true was published so any
        // concurrent set_frozen(true) either finishes before us (we clear its
        // flag and decrement ANY_CGROUP_FROZEN) or runs after us and observes
        // deleted==true -> NotFound.
        let _freeze_guard = node.freeze_lock.lock();
        if node.frozen.swap(false, Ordering::AcqRel) {
            let _ = ANY_CGROUP_FROZEN.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |v| {
                Some(v.saturating_sub(1))
            });
        }
    }
    {
        // Symmetric cleanup for per-cgroup cpuset overrides so syscall and
        // cgroupfs deletion never leak entries or keep overrides active.
        let _cpuset_guard = CGROUP_CPUSET_CONFIG_LOCK.lock();
        if node.cpuset_cpus_configured.swap(0, Ordering::AcqRel) != 0 {
            let _ = ACTIVE_CGROUP_CPUSET_OVERRIDES.fetch_update(
                Ordering::AcqRel,
                Ordering::Relaxed,
                |v| Some(v.saturating_sub(1)),
            );
        }
        node.cpuset_mems_configured.store(0, Ordering::Release);
    }
    node.cpu_quota.clear_on_delete();
    bump_cpu_weight_generation();
    // Wake all surviving PSI poll/epoll/io_uring waiters outside registry and
    // trigger locks so blocked tasks immediately observe `POLLERR | POLLPRI`.
    node.stats.psi.cpu.notify_all_triggers_on_delete();
    node.stats.psi.memory.notify_all_triggers_on_delete();
    node.stats.psi.io.notify_all_triggers_on_delete();
    drop(retired_children);
    drop(retired_registry);
    drop(removed);
    drop(parent);
    drop(node);
    Ok(())
}

/// Global count of live cgroups with an explicit non-zero `cpuset.cpus` override.
/// Allows the scheduler and affinity fast paths to skip registry lookups when 0.
static ACTIVE_CGROUP_CPUSET_OVERRIDES: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Serializes cgroup `cpuset.cpus`/`cpuset.mems` hierarchy updates, child
/// inheritance sync on creation, and deletion cleanup (ordered strictly outside
/// `CGROUP_REGISTRY.read()` and never taken under `CGROUP_REGISTRY.write()`).
static CGROUP_CPUSET_CONFIG_LOCK: Mutex<()> = Mutex::new(());

/// Online memory-node mask for `cpuset.mems` (single NUMA node 0).
const CGROUP_ONLINE_MEMS_MASK: u64 = 1;

impl CgroupNode {
    /// Configured `cpuset.cpus` override bitmask (`0` = inherit from parent).
    #[inline]
    pub fn cpuset_cpus_configured(&self) -> u64 {
        self.cpuset_cpus_configured.load(Ordering::Acquire)
    }

    /// Effective `cpuset.cpus` bitmask intersected with `online`.
    #[inline]
    pub fn effective_cpuset_cpus_mask(&self, online: u64) -> u64 {
        let online = if online == 0 { 1 } else { online };
        let eff = self.cpuset_cpus_effective.load(Ordering::Acquire);
        if eff == 0 {
            online
        } else {
            eff & online
        }
    }

    /// Configured `cpuset.mems` override bitmask (`0` = inherit from parent).
    #[inline]
    pub fn cpuset_mems_configured(&self) -> u64 {
        self.cpuset_mems_configured.load(Ordering::Acquire)
    }

    /// Effective `cpuset.mems` bitmask.
    #[inline]
    pub fn effective_cpuset_mems_mask(&self) -> u64 {
        let eff = self.cpuset_mems_effective.load(Ordering::Acquire);
        if eff == 0 {
            CGROUP_ONLINE_MEMS_MASK
        } else {
            eff & CGROUP_ONLINE_MEMS_MASK
        }
    }
}

/// Returns `true` if any live cgroup has an active `cpuset.cpus` override.
#[inline]
pub fn has_active_cpuset_overrides() -> bool {
    ACTIVE_CGROUP_CPUSET_OVERRIDES.load(Ordering::Acquire) != 0
}

/// Returns the current number of active `cpuset.cpus` overrides (diagnostic/test helper).
#[inline]
pub fn active_cpuset_override_count() -> usize {
    ACTIVE_CGROUP_CPUSET_OVERRIDES.load(Ordering::Acquire)
}

/// Blocking lookup of a cgroup's effective `cpuset.cpus` mask intersected with `online`.
#[inline]
pub fn effective_cpuset_cpus(cgroup_id: CgroupId, online: u64) -> u64 {
    let online = if online == 0 { 1 } else { online };
    if cgroup_id == 0 || !has_active_cpuset_overrides() {
        return online;
    }
    let registry = CGROUP_REGISTRY.read();
    registry
        .get(&cgroup_id)
        .map(|node| node.effective_cpuset_cpus_mask(online))
        .unwrap_or(0)
}

/// Nonblocking IRQ-safe lookup of a cgroup's effective `cpuset.cpus` mask.
/// Returns `None` on registry lock contention so callers skip/retry rather than escaping.
#[inline]
pub fn try_effective_cpuset_cpus(cgroup_id: CgroupId, online: u64) -> Option<u64> {
    let online = if online == 0 { 1 } else { online };
    if cgroup_id == 0 || !has_active_cpuset_overrides() {
        return Some(online);
    }
    let registry = CGROUP_REGISTRY.try_read()?;
    Some(
        registry
            .get(&cgroup_id)
            .map(|node| node.effective_cpuset_cpus_mask(online))
            .unwrap_or(0),
    )
}

fn validate_descendant_cpuset_cpus(
    registry: &AdmittedMap<CgroupId, CgroupArc>,
    node: &CgroupNode,
    parent_eff_online: u64,
    online: u64,
    depth: u32,
) -> Result<(), CgroupError> {
    if depth >= MAX_CGROUP_DEPTH {
        return Ok(());
    }
    let children = node.children.lock();
    for &child_id in children.iter() {
        if let Some(child) = registry.get(&child_id) {
            let cfg = child.cpuset_cpus_configured.load(Ordering::Acquire);
            let child_eff_online = if cfg == 0 {
                parent_eff_online
            } else {
                let intersected = parent_eff_online & cfg;
                if intersected == 0 {
                    return Err(CgroupError::InvalidLimit);
                }
                intersected
            };
            validate_descendant_cpuset_cpus(registry, child, child_eff_online, online, depth + 1)?;
        }
    }
    Ok(())
}

fn propagate_descendant_cpuset_cpus(
    registry: &AdmittedMap<CgroupId, CgroupArc>,
    node: &CgroupNode,
    parent_eff_raw: u64,
    online: u64,
    depth: u32,
    removed_online: &mut u64,
) {
    if depth >= MAX_CGROUP_DEPTH {
        return;
    }
    let parent_eff_online = if parent_eff_raw == 0 {
        online
    } else {
        parent_eff_raw & online
    };
    let children = node.children.lock();
    for &child_id in children.iter() {
        if let Some(child) = registry.get(&child_id) {
            let cfg = child.cpuset_cpus_configured.load(Ordering::Acquire);
            let child_new_raw = if cfg == 0 {
                parent_eff_raw
            } else {
                parent_eff_online & cfg
            };
            let old_raw = child
                .cpuset_cpus_effective
                .swap(child_new_raw, Ordering::AcqRel);
            let old_online = if old_raw == 0 {
                online
            } else {
                old_raw & online
            };
            let new_online = if child_new_raw == 0 {
                online
            } else {
                child_new_raw & online
            };
            *removed_online |= old_online & !new_online;
            propagate_descendant_cpuset_cpus(
                registry,
                child,
                child_new_raw,
                online,
                depth + 1,
                removed_online,
            );
        }
    }
}

/// Update `cpuset.cpus` for `cgroup_id` (`mask == 0` clears the override to inherit parent).
///
/// Rejects masks with no online CPU in common with the parent cgroup or that would
/// strand any descendant cgroup with an empty effective CPU set. Publishes steal hints
/// and kicks excluded online CPUs so running tasks are evicted immediately.
pub fn set_cpuset_cpus(cgroup_id: CgroupId, mask: u64, online: u64) -> Result<(), CgroupError> {
    if cgroup_id == 0 {
        return Err(CgroupError::InvalidLimit);
    }
    let online = if online == 0 { 1 } else { online };
    let mut removed_online = 0u64;
    {
        let _config_guard = CGROUP_CPUSET_CONFIG_LOCK.lock();
        let registry = CGROUP_REGISTRY.read();
        let node = registry.get(&cgroup_id).ok_or(CgroupError::NotFound)?;
        if node.deleted.load(Ordering::Acquire) {
            return Err(CgroupError::NotFound);
        }
        let parent_id = node.parent_id.ok_or(CgroupError::NotFound)?;
        let parent = registry.get(&parent_id).ok_or(CgroupError::NotFound)?;
        let parent_eff_raw = parent.cpuset_cpus_effective.load(Ordering::Acquire);
        let parent_eff_online = if parent_eff_raw == 0 {
            online
        } else {
            parent_eff_raw & online
        };

        let (new_eff_raw, new_eff_online) = if mask == 0 {
            (parent_eff_raw, parent_eff_online)
        } else {
            let intersected = parent_eff_online & mask;
            if intersected == 0 {
                return Err(CgroupError::InvalidLimit);
            }
            (intersected, intersected)
        };

        // Fail closed before mutating anything if any descendant would lose all CPUs.
        validate_descendant_cpuset_cpus(&registry, node, new_eff_online, online, node.depth)?;

        let old_cfg = node.cpuset_cpus_configured.swap(mask, Ordering::AcqRel);
        if old_cfg == 0 && mask != 0 {
            let _ = ACTIVE_CGROUP_CPUSET_OVERRIDES.fetch_update(
                Ordering::AcqRel,
                Ordering::Relaxed,
                |v| v.checked_add(1),
            );
        } else if old_cfg != 0 && mask == 0 {
            let _ = ACTIVE_CGROUP_CPUSET_OVERRIDES.fetch_update(
                Ordering::AcqRel,
                Ordering::Relaxed,
                |v| Some(v.saturating_sub(1)),
            );
        }

        let old_raw = node
            .cpuset_cpus_effective
            .swap(new_eff_raw, Ordering::AcqRel);
        let old_online = if old_raw == 0 {
            online
        } else {
            old_raw & online
        };
        removed_online |= old_online & !new_eff_online;

        propagate_descendant_cpuset_cpus(
            &registry,
            node,
            new_eff_raw,
            online,
            node.depth,
            &mut removed_online,
        );
    }

    crate::steal_hint::hint().publish_all();
    crate::process::bump_syscall_slow_event_seq();
    if removed_online != 0 {
        crate::process::notify_cpuset_kick_cpus(removed_online);
    }
    Ok(())
}

fn validate_descendant_cpuset_mems(
    registry: &AdmittedMap<CgroupId, CgroupArc>,
    node: &CgroupNode,
    parent_eff: u64,
    depth: u32,
) -> Result<(), CgroupError> {
    if depth >= MAX_CGROUP_DEPTH {
        return Ok(());
    }
    let children = node.children.lock();
    for &child_id in children.iter() {
        if let Some(child) = registry.get(&child_id) {
            let cfg = child.cpuset_mems_configured.load(Ordering::Acquire);
            let child_eff = if cfg == 0 {
                parent_eff
            } else {
                let intersected = parent_eff & cfg;
                if intersected == 0 {
                    return Err(CgroupError::InvalidLimit);
                }
                intersected
            };
            validate_descendant_cpuset_mems(registry, child, child_eff, depth + 1)?;
        }
    }
    Ok(())
}

fn propagate_descendant_cpuset_mems(
    registry: &AdmittedMap<CgroupId, CgroupArc>,
    node: &CgroupNode,
    parent_eff: u64,
    depth: u32,
) {
    if depth >= MAX_CGROUP_DEPTH {
        return;
    }
    let children = node.children.lock();
    for &child_id in children.iter() {
        if let Some(child) = registry.get(&child_id) {
            let cfg = child.cpuset_mems_configured.load(Ordering::Acquire);
            let child_eff = if cfg == 0 {
                parent_eff
            } else {
                parent_eff & cfg
            };
            child
                .cpuset_mems_effective
                .store(child_eff, Ordering::Release);
            propagate_descendant_cpuset_mems(registry, child, child_eff, depth + 1);
        }
    }
}

/// Update `cpuset.mems` for `cgroup_id` (`mask == 0` clears the override to inherit parent).
pub fn set_cpuset_mems(cgroup_id: CgroupId, mask: u64) -> Result<(), CgroupError> {
    if cgroup_id == 0 {
        return Err(CgroupError::InvalidLimit);
    }
    if mask != 0 && (mask & !CGROUP_ONLINE_MEMS_MASK) != 0 {
        return Err(CgroupError::InvalidLimit);
    }
    let _config_guard = CGROUP_CPUSET_CONFIG_LOCK.lock();
    let registry = CGROUP_REGISTRY.read();
    let node = registry.get(&cgroup_id).ok_or(CgroupError::NotFound)?;
    if node.deleted.load(Ordering::Acquire) {
        return Err(CgroupError::NotFound);
    }
    let parent_id = node.parent_id.ok_or(CgroupError::NotFound)?;
    let parent = registry.get(&parent_id).ok_or(CgroupError::NotFound)?;
    let parent_eff = parent.effective_cpuset_mems_mask();
    let new_eff = if mask == 0 {
        parent_eff
    } else {
        let intersected = parent_eff & mask;
        if intersected == 0 {
            return Err(CgroupError::InvalidLimit);
        }
        intersected
    };
    validate_descendant_cpuset_mems(&registry, node, new_eff, node.depth)?;
    node.cpuset_mems_configured.store(mask, Ordering::Release);
    node.cpuset_mems_effective.store(new_eff, Ordering::Release);
    propagate_descendant_cpuset_mems(&registry, node, new_eff, node.depth);
    Ok(())
}

/// Evict/reschedule after a task migrates into `target_cgroup_id` if the target
/// cgroup's effective `cpuset.cpus` excludes any online CPU.
pub fn notify_task_migrated_cpuset(target_cgroup_id: CgroupId, migrated_self: bool) {
    if target_cgroup_id == 0 || !has_active_cpuset_overrides() {
        return;
    }
    let raw_online = crate::process::sched_online_cpu_mask();
    let online = if raw_online == 0 { 1 } else { raw_online };
    let allowed = effective_cpuset_cpus(target_cgroup_id, online);
    let disallowed = online & !allowed;
    if disallowed != 0 {
        crate::steal_hint::hint().publish_all();
        crate::process::notify_cpuset_kick_cpus(disallowed);
        if migrated_self {
            let cur_cpu = cpu_local::current_cpu_id();
            if cur_cpu < 64 && (allowed & (1u64 << cur_cpu)) == 0 {
                cpu_local::current_cpu().set_need_resched();
            }
        }
    }
}

/// Returns the root cgroup.
pub fn root_cgroup() -> CgroupArc {
    ROOT_CGROUP.clone()
}

/// Returns the total number of cgroups.
pub fn cgroup_count() -> usize {
    CGROUP_REGISTRY.read().len()
}

struct CgroupMigrationProbe<'a> {
    sibling: &'a CgroupArc,
    task: TaskId,
}

enum LockedMigrationOutcome {
    Retry {
        preferred: usize,
        required: usize,
    },
    Complete {
        retired_target: Option<RetiredAdmittedSetCapacity<TaskId>>,
        retired_source: Option<RetiredAdmittedSetCapacity<TaskId>>,
    },
    Failed {
        error: CgroupError,
        retired_target: Option<RetiredAdmittedSetCapacity<TaskId>>,
    },
}

fn migration_exclusive_lengths(
    source: &CgroupArcChain,
    target: &CgroupArcChain,
) -> Result<(usize, usize), CgroupError> {
    for target_index in 0..target.len {
        let Some(target_node) = target.get(target_index) else {
            return Err(CgroupError::DepthLimit);
        };
        if let Some(source_index) = source.index_of(target_node) {
            return Ok((source_index, target_index));
        }
    }
    Err(CgroupError::DepthLimit)
}

fn rollback_migration_target_reservations(chain: &CgroupArcChain, charged_len: usize) {
    for index in 0..charged_len {
        if let Some(node) = chain.get(index) {
            node.stats.decrement_pids();
        }
    }
}

fn migrate_task_locked(
    task: TaskId,
    from_procs: &mut AdmittedSet<TaskId>,
    to_procs: &mut AdmittedSet<TaskId>,
    source_chain: &CgroupArcChain,
    target_chain: &CgroupArcChain,
    source_exclusive_len: usize,
    target_exclusive_len: usize,
    prepared_target: &mut Option<PreparedAdmittedSetCapacity<TaskId>>,
    probe: Option<&CgroupMigrationProbe<'_>>,
) -> LockedMigrationOutcome {
    if !from_procs.contains(&task) {
        return LockedMigrationOutcome::Failed {
            error: CgroupError::TaskNotAttached,
            retired_target: None,
        };
    }
    if to_procs.contains(&task) {
        return LockedMigrationOutcome::Failed {
            error: CgroupError::TaskAlreadyAttached,
            retired_target: None,
        };
    }
    // Reject migration both out of and into any actively-killed subtree so a
    // task cannot slip from an unvisited descendant into an already-snapshotted
    // sibling or escape an active `cgroup.kill` pass.
    if source_chain
        .iter()
        .chain(target_chain.iter())
        .any(|node| node.active_kills() != 0)
    {
        return LockedMigrationOutcome::Failed {
            error: CgroupError::Busy,
            retired_target: None,
        };
    }

    let required = match to_procs.len().checked_add(1) {
        Some(required) if required <= CGROUP_TASK_CAPACITY => required,
        _ => {
            return LockedMigrationOutcome::Failed {
                error: CgroupError::PidsLimitExceeded,
                retired_target: None,
            }
        }
    };
    if to_procs.capacity() < required
        && !prepared_target
            .as_ref()
            .map(|prepared| prepared.capacity() >= required)
            .unwrap_or(false)
    {
        let preferred = match cgroup_task_growth_target(to_procs.capacity(), required) {
            Ok(preferred) => preferred,
            Err(error) => {
                return LockedMigrationOutcome::Failed {
                    error,
                    retired_target: None,
                }
            }
        };
        return LockedMigrationOutcome::Retry {
            preferred,
            required,
        };
    }

    let mut reserved_target = 0usize;
    let mut reserved_target_new = [0u64; CGROUP_CHAIN_CAPACITY];
    for index in 0..target_exclusive_len {
        let Some(node) = target_chain.get(index) else {
            rollback_migration_target_reservations(target_chain, reserved_target);
            return LockedMigrationOutcome::Failed {
                error: CgroupError::DepthLimit,
                retired_target: None,
            };
        };
        let limit = if node.controllers.contains(CgroupControllers::PIDS) {
            node.limits.lock().pids_max
        } else {
            None
        };
        match try_increment_pids(&node.stats, limit) {
            Ok(new_pids) => {
                reserved_target_new[index] = new_pids;
            }
            Err(()) => {
                node.stats.record_pids_max_event();
                rollback_migration_target_reservations(target_chain, reserved_target);
                return LockedMigrationOutcome::Failed {
                    error: CgroupError::PidsLimitExceeded,
                    retired_target: None,
                };
            }
        }
        reserved_target += 1;
    }

    if let Some(probe) = probe {
        let has_spare_capacity = {
            let sibling = probe.sibling.processes.lock();
            sibling.capacity() > sibling.len()
        };
        assert!(
            has_spare_capacity,
            "RF180-45 sibling migration probe must be allocation-free"
        );
        assert_eq!(
            probe.sibling.attach_task(probe.task),
            Err(CgroupError::PidsLimitExceeded),
            "RF180-45 common ancestor must expose no transient migration credit"
        );
    }

    let mut retired_target = None;
    if to_procs.capacity() < required {
        retired_target = Some(
            to_procs
                .install_prepared_deferred(
                    prepared_target
                        .take()
                        .expect("validated migration target backing disappeared"),
                )
                .expect("validated migration target backing rejected"),
        );
    }

    assert!(
        from_procs.remove_retaining_capacity(&task),
        "validated migration source task disappeared"
    );
    match to_procs.insert_reserved(task) {
        Ok(true) => {}
        Ok(false) => panic!("validated migration target task appeared during commit"),
        Err(rejected_task) => {
            assert!(
                from_procs
                    .insert_reserved(rejected_task)
                    .unwrap_or_else(|_| panic!("migration source rollback slot vanished")),
                "migration source rollback found an unexpected duplicate"
            );
            rollback_migration_target_reservations(target_chain, reserved_target);
            let retired_target = retired_target.map(|retired| {
                to_procs
                    .restore_retired_deferred(retired)
                    .unwrap_or_else(|_| panic!("migration target backing rollback failed"))
            });
            return LockedMigrationOutcome::Failed {
                error: CgroupError::OutOfMemory,
                retired_target,
            };
        }
    }

    // Migration committed across all target levels; only now update pids.peak.
    for index in 0..reserved_target {
        if let Some(node) = target_chain.get(index) {
            node.stats.update_pids_peak(reserved_target_new[index]);
        }
    }

    for index in 0..source_exclusive_len {
        if let Some(node) = source_chain.get(index) {
            node.stats.decrement_pids();
        }
    }
    let retired_source = from_procs.take_empty_capacity();
    LockedMigrationOutcome::Complete {
        retired_target,
        retired_source,
    }
}

/// Migrates a task from one cgroup to another.
///
/// This is an atomic operation that detaches from the old cgroup
/// and attaches to the new cgroup.
///
/// # R90-4 FIX: Migration/Deletion Race
///
/// Validates both identities and publishes an allocation-free membership
/// freeze under `CGROUP_REGISTRY.read()`. Deletion then fails closed while the
/// registry is released for detached capacity preparation and publication.
///
/// # Errors
///
/// * `NotFound` - Source or target cgroup doesn't exist
/// * `TaskNotAttached` - Task is not in source cgroup
/// * `TaskAlreadyAttached` - Task is already present in the target cgroup
/// * `PidsLimitExceeded` - Target cgroup's pids.max exceeded
/// * `Busy` - Another migration involving either endpoint is active
///
/// # Caller obligations
///
/// This migrates ONLY the task's cgroup MEMBERSHIP and the hierarchical **pids**
/// accounting (`detach_task`/`attach_task`). It does NOT transfer the per-cgroup
/// **FD** or **memory** charges — a caller that re-homes a task between cgroups
/// MUST migrate those separately (see `sys_cgroup_attach`, which moves fd +
/// memory charges under the Process lock); omitting that strands them on the
/// source ancestor chain. Ephemeral-**port** charges are NOT task-migratable by
/// design: each is bound at allocation to the socket's owning cgroup via
/// `PortBinding.charged_cgroup` (and uncharged against that stored id), and
/// deliberately does NOT move on cgroup attach (the J2-8 self-test asserts this).
/// Re-homing the task therefore leaves the port charge with the original cgroup —
/// whether that SHOULD change is the open D2-J2-CHARGE-LIFETIME / R169-7 question,
/// not a caller obligation of this function.
///
/// Historical R90-4 lock discipline held the **non-reentrant** registry reader
/// for the whole window. Callers therefore had to run any
/// charge/uncharge primitive (each does `lookup_cgroup` → a registry read) AFTER
/// `migrate_task` returns. RF180-45 removes that hidden lock from preparation.
/// Callers MUST
/// NOT fold `address_space_share_count()` (which takes PROCESS_TABLE then foreign
/// Process locks) into a "hold the target Process lock across `migrate_task`"
/// obligation — that is the R156-1 child→parent ABBA / self-deadlock footgun.
///
/// Any required target backing is prepared with endpoint freezes
/// released, then publication revalidates and pins both endpoints. It locks both task sets in
/// cgroup-id order, reserves only target-exclusive hierarchical PID deltas,
/// leaves every common ancestor unchanged, commits membership allocation-free,
/// and only then releases source-exclusive accounting. Freeze contention returns
/// [`CgroupError::Busy`] immediately; no caller spins.
pub fn migrate_task(task: TaskId, from_id: CgroupId, to_id: CgroupId) -> Result<(), CgroupError> {
    migrate_task_impl(task, from_id, to_id, None, None)
}

/// Migrates a task while accepting the caller's already-sampled effective
/// runnable state (captured under an existing PCB guard) so PSI settlement
/// never acquires `PROCESS_TABLE` or re-locks the migrating task's PCB.
pub fn migrate_task_with_runnable(
    task: TaskId,
    from_id: CgroupId,
    to_id: CgroupId,
    task_is_runnable: Option<bool>,
) -> Result<(), CgroupError> {
    migrate_task_impl(task, from_id, to_id, None, task_is_runnable)
}

fn migrate_task_impl(
    task: TaskId,
    from_id: CgroupId,
    to_id: CgroupId,
    probe: Option<&CgroupMigrationProbe<'_>>,
    task_is_runnable: Option<bool>,
) -> Result<(), CgroupError> {
    let _ = ROOT_CGROUP.id();
    let registry = CGROUP_REGISTRY.read();
    let from = match registry.get(&from_id).cloned() {
        Some(from) => from,
        None => return Err(CgroupError::NotFound),
    };
    let to = match registry.get(&to_id).cloned() {
        Some(to) => to,
        None => {
            drop(registry);
            drop(from);
            return Err(CgroupError::NotFound);
        }
    };
    if from.deleted.load(Ordering::Acquire) || to.deleted.load(Ordering::Acquire) {
        drop(registry);
        drop(to);
        drop(from);
        return Err(CgroupError::NotFound);
    }
    if Arc::ptr_eq(&from, &to) {
        let attached = from.processes.lock().contains(&task);
        drop(registry);
        return if attached {
            Ok(())
        } else {
            Err(CgroupError::TaskNotAttached)
        };
    }
    drop(registry);

    let mut prepared_target: Option<PreparedAdmittedSetCapacity<TaskId>> = None;
    loop {
        let registry = CGROUP_REGISTRY.read();
        let registered_from = registry
            .get(&from_id)
            .filter(|candidate| Arc::ptr_eq(candidate, &from))
            .ok_or(CgroupError::NotFound)?;
        let registered_to = registry
            .get(&to_id)
            .filter(|candidate| Arc::ptr_eq(candidate, &to))
            .ok_or(CgroupError::NotFound)?;
        if registered_from.deleted.load(Ordering::Acquire)
            || registered_to.deleted.load(Ordering::Acquire)
        {
            return Err(CgroupError::NotFound);
        }
        let freeze = CgroupMembershipFreeze::try_new(&from, &to).ok_or(CgroupError::Busy)?;
        drop(registry);

        let source_chain = collect_cgroup_ancestry(&from)?;
        let target_chain = collect_cgroup_ancestry(&to)?;
        let (source_exclusive_len, target_exclusive_len) =
            migration_exclusive_lengths(&source_chain, &target_chain)?;

        let outcome = if from.id() < to.id() {
            let mut from_procs = from.processes.lock();
            let mut to_procs = to.processes.lock();
            migrate_task_locked(
                task,
                &mut from_procs,
                &mut to_procs,
                &source_chain,
                &target_chain,
                source_exclusive_len,
                target_exclusive_len,
                &mut prepared_target,
                probe,
            )
        } else {
            let mut to_procs = to.processes.lock();
            let mut from_procs = from.processes.lock();
            migrate_task_locked(
                task,
                &mut from_procs,
                &mut to_procs,
                &source_chain,
                &target_chain,
                source_exclusive_len,
                target_exclusive_len,
                &mut prepared_target,
                probe,
            )
        };

        drop(freeze);

        match outcome {
            LockedMigrationOutcome::Retry {
                preferred,
                required,
            } => {
                drop(source_chain);
                drop(target_chain);
                drop(prepared_target.take());
                prepared_target = Some(prepare_set_capacity_with_fallback(preferred, required)?);
            }
            LockedMigrationOutcome::Complete {
                retired_target,
                retired_source,
            } => {
                notify_psi_task_migrated(
                    task,
                    &source_chain,
                    source_exclusive_len,
                    &target_chain,
                    target_exclusive_len,
                    io_throttle_now_ns(),
                    task_is_runnable,
                );
                drop(source_chain);
                drop(target_chain);
                drop(prepared_target.take());
                drop(retired_target);
                drop(retired_source);
                return Ok(());
            }
            LockedMigrationOutcome::Failed {
                error,
                retired_target,
            } => {
                drop(source_chain);
                drop(target_chain);
                drop(prepared_target.take());
                drop(retired_target);
                return Err(error);
            }
        }
    }
}

// ============================================================================
// Scheduler Integration
// ============================================================================

/// Returns the effective CPU weight for a task in the given cgroup.
///
/// If no explicit weight is set, returns the default (100).
///
/// # R170-1 FIX (D-R170-CPU-L5; the 4th IRQ-off L5 reader R169-2 missed)
///
/// Reached in TRUE timer-IRQ context on every time-slice expiry
/// (`on_clock_tick` → `reset_time_slice` → `calculate_time_slice_with_cgroup`),
/// from the scheduler pick paths (`select_next_process`/`steal_one` →
/// `reset_time_slice`, under `without_interrupts`), and from the futex-PI
/// `recompute_effective_priority` chain (FutexBucket + Process locks held).
/// The original BLOCKING `lookup_cgroup` (`CGROUP_REGISTRY.read()`, L5) AND
/// BLOCKING `limits.lock()` here each self-deadlock against a same-CPU
/// process-context holder with IRQs enabled (`create/delete/migrate_cgroup`
/// hold the registry write lock; `set_limits`/`sys_cgroup_set_limit` hold the
/// per-node `limits` mutex) — both acquisitions must be non-blocking, not
/// just the registry read the QA report cited.
///
/// Fail direction: OPEN to `DEFAULT_WEIGHT` on either contention. This is
/// deliberately the OPPOSITE of `charge_cpu_quota` (which fails CLOSED on the
/// same contention): cpu_weight is an advisory slice-length heuristic whose
/// one-tick default-weight slice self-corrects at the next expiry (this also
/// holds for the PI-boost reacher — the recomputed slice is re-derived on
/// every subsequent boost/clear and tick), while cpu.max is a hard
/// enforcement gate that must never be bypassable by induced contention
/// (FX-09 fail-direction rule).
/// Lock-free leaf `cpu.weight` lookup (default 100).
pub fn get_effective_cpu_weight(cgroup_id: CgroupId) -> u32 {
    const DEFAULT_WEIGHT: u32 = 100;

    if let Some(cgroup) = try_lookup_cgroup(cgroup_id) {
        cgroup.cpu_weight_atomic.load(Ordering::Acquire)
    } else {
        DEFAULT_WEIGHT
    }
}

/// Lock-free hierarchical cgroup v2 `cpu.weight` scale for EEVDF scheduling.
///
/// Walks from `cgroup_id` up through its non-root ancestors (bounded by
/// `MAX_CGROUP_DEPTH`), multiplying each CPU-controller node's relative weight
/// (`weight / 100`) so nested cgroups inherit ancestor weight ratios cleanly.
/// Returns a fixed-point scale where `100` == 1.0x, clamped to `[1, 10_000]`.
pub fn effective_cpu_weight_scale(cgroup_id: CgroupId) -> u64 {
    if cgroup_id == 0 {
        return 100;
    }
    let cacheable = cgroup_id < CGROUP_WEIGHT_ID48_LIMIT;
    let cache_idx = (cgroup_id as usize) & (CGROUP_WEIGHT_CACHE_SLOTS - 1);
    let gen_before = CGROUP_WEIGHT_GENERATION.load(Ordering::Acquire);
    if cacheable && gen_before != 0 {
        let slot = &CGROUP_WEIGHT_SCALE_CACHE[cache_idx];
        let s1 = slot.seq.load(Ordering::Acquire);
        if (s1 & 1) == 0 {
            let slot_gen = slot.gen.load(Ordering::Relaxed);
            let id_scale = slot.id_and_scale.load(Ordering::Relaxed);
            core::sync::atomic::fence(Ordering::Acquire);
            let s2 = slot.seq.load(Ordering::Relaxed);
            if s1 == s2 && slot_gen == gen_before && (id_scale >> 16) == cgroup_id {
                return (id_scale & 0xFFFF) as u64;
            }
        }
    }
    #[cfg(test)]
    hotpath_test_counters::inc_registry_reads();
    let Some(registry) = CGROUP_REGISTRY.try_read() else {
        return 100;
    };
    let Some(origin) = registry.get(&cgroup_id) else {
        return 100;
    };
    // Dyadic fixed-point `(mant * 2^exp2)` avoids `u128` overflow across
    // `MAX_CGROUP_DEPTH = 32` without floating-point instructions or premature
    // clamping on deep hierarchies. Walk borrowed `&CgroupNode` references under
    // the held registry read guard to avoid `Arc::clone` / `Weak::upgrade` churn.
    let mut mant: u128 = 100u128 << 50;
    let mut exp2: i32 = -50;
    let mut depth: u32 = 0;
    let mut cursor: Option<&CgroupNode> = Some(&**origin);
    while let Some(cgroup) = cursor {
        if cgroup.depth > 0 && cgroup.controllers.contains(CgroupControllers::CPU) {
            let w = cgroup
                .cpu_weight_atomic
                .load(Ordering::Acquire)
                .clamp(1, 10_000) as u128;
            // `mant < 2^64`, `w <= 10_000 < 2^14`, so `mant * w < 2^78 << u128::MAX`.
            mant = (mant * w) / 100;
            while mant >= (1u128 << 64) {
                mant >>= 1;
                exp2 = exp2.saturating_add(1);
            }
            while mant > 0 && mant < (1u128 << 50) {
                mant <<= 1;
                exp2 = exp2.saturating_sub(1);
            }
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = match cgroup.parent_id {
            Some(0) => Some(&ROOT_CGROUP),
            Some(pid) => registry.get(&pid).map(|arc| &**arc),
            None => None,
        };
    }
    drop(registry);
    let scale = if exp2 >= 64 {
        10_000
    } else if exp2 <= -64 || mant == 0 {
        1
    } else {
        let scaled = if exp2 >= 0 {
            mant.checked_shl(exp2 as u32).unwrap_or(u128::MAX)
        } else {
            mant >> ((-exp2) as u32)
        };
        scaled.clamp(1, 10_000) as u64
    };
    if cacheable && gen_before != 0 {
        let gen_after = CGROUP_WEIGHT_GENERATION.load(Ordering::Acquire);
        if gen_after == gen_before {
            let slot = &CGROUP_WEIGHT_SCALE_CACHE[cache_idx];
            let s = slot.seq.load(Ordering::Acquire);
            if (s & 1) == 0
                && slot
                    .seq
                    .compare_exchange(s, s.wrapping_add(1), Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                slot.gen.store(gen_before, Ordering::Relaxed);
                slot.id_and_scale
                    .store((cgroup_id << 16) | (scale & 0xFFFF), Ordering::Relaxed);
                slot.seq.store(s.wrapping_add(2), Ordering::Release);
            }
        }
    }
    scale
}

/// Checks if a task can be forked based on cgroup pids.max limit.
///
/// Walks the ancestor chain (up to MAX_CGROUP_DEPTH levels) so that
/// a parent or grandparent `pids.max` limit is also checked.  This is a best-effort
/// pre-check — the authoritative hierarchical CAS-based check remains in `attach_task()`.
/// Using `Ordering::Acquire` ensures visibility of concurrent PID counter increments.
///
/// Returns `true` if fork is allowed, `false` if pids.max would be exceeded.
pub fn check_fork_allowed(cgroup_id: CgroupId) -> bool {
    let mut depth: u32 = 0;
    let mut cursor = lookup_cgroup(cgroup_id);
    while let Some(cgroup) = cursor {
        if cgroup.controllers.contains(CgroupControllers::PIDS) {
            let limits = cgroup.limits.lock();
            if let Some(max) = limits.pids_max {
                let current = cgroup.stats.pids_current.load(Ordering::Acquire);
                if current >= max {
                    cgroup.stats.record_pids_max_event();
                    return false;
                }
            }
        }

        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = cgroup.parent();
    }
    true
}

/// Records CPU time for a cgroup (called from scheduler).
///
/// Invoked from `on_clock_tick` in true timer-IRQ
/// context (IRQs disabled), so it MUST NOT take the blocking registry lock. Uses
/// `try_lookup_cgroup` and FAILS OPEN on registry contention: a dropped tick is
/// harmless because CPU-time accounting is monotonic-add-only (no paired
/// uncharge), so it can never underflow, orphan a charge, or breach a limit —
/// the missing tick self-corrects on the next one.
/// Records CPU time hierarchically for a cgroup and its CPU-enabled ancestors.
///
/// Invoked from `on_clock_tick` in timer-IRQ context (`IF=0`).
///
/// Borrows `&CgroupNode` directly under `CGROUP_REGISTRY.try_read()` (or
/// `&ROOT_CGROUP` for `id == 0`) so hard-IRQ execution performs ZERO
/// `Arc::clone`, `Weak::upgrade`, or `CgroupArc::drop` (preventing
/// `CgroupArcAllocator::deallocate` / `CGROUP_ARC_CHARGES.lock()` inside ISR).
pub fn account_cpu_time(cgroup_id: CgroupId, delta_ns: u64) {
    if delta_ns == 0 {
        return;
    }
    if cgroup_id == 0 {
        ROOT_CGROUP.stats.add_cpu_time(delta_ns);
        return;
    }
    let Some(registry) = CGROUP_REGISTRY.try_read() else {
        return;
    };
    let mut depth: u32 = 0;
    let mut cur_id = Some(cgroup_id);
    while let Some(id) = cur_id {
        let cgroup: &CgroupNode = if id == 0 {
            &ROOT_CGROUP
        } else if let Some(arc) = registry.get(&id) {
            arc
        } else {
            break;
        };
        if cgroup.id == 0 || cgroup.controllers.contains(CgroupControllers::CPU) {
            cgroup.stats.add_cpu_time(delta_ns);
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cur_id = cgroup.parent_id;
    }
}

// ============================================================================
// Memory Controller Integration
// ============================================================================

/// Returns current memory usage for a cgroup (read-only snapshot).
///
/// # R77-2 FIX
///
/// This replaces the old `update_memory_usage()` which used bare `store()` and
/// could overwrite in-flight `try_charge_memory()` CAS operations. The memory
/// accounting model is now exclusively charge/uncharge based:
///
/// - **Allocations** (mmap, etc.): Use `try_charge_memory()` with atomic CAS
/// - **Deallocations** (munmap, etc.): Use `uncharge_memory()` with fetch_update
/// - **Monitoring**: Use this function for read-only snapshots
///
/// This eliminates the race where a background sampler's `store()` would
/// overwrite concurrent CAS updates, potentially bypassing memory limits.
pub fn get_memory_usage(cgroup_id: CgroupId) -> Option<u64> {
    lookup_cgroup(cgroup_id).map(|cgroup| cgroup.stats.get_memory_current())
}

/// Checks if memory allocation would exceed cgroup limit.
///
/// Walks the ancestor chain (up to MAX_CGROUP_DEPTH levels) so that
/// a parent or grandparent `memory.max` limit is also checked.  This is a
/// best-effort pre-check — the authoritative hierarchical CAS-based enforcement
/// is in `try_charge_memory()`.  Uses `Ordering::Acquire` to ensure visibility
/// of concurrent memory counter increments.
///
/// Returns `true` if allocation is allowed.
pub fn check_memory_allowed(cgroup_id: CgroupId, allocation_bytes: u64) -> bool {
    let mut depth: u32 = 0;
    let origin = lookup_cgroup(cgroup_id);
    let mut cursor = origin.clone();
    while let Some(cgroup) = cursor {
        if cgroup.controllers.contains(CgroupControllers::MEMORY) {
            let limits = cgroup.limits.lock();
            if let Some(max) = limits.memory_max {
                let current = cgroup.stats.memory_current.load(Ordering::Acquire);
                if current.saturating_add(allocation_bytes) > max {
                    cgroup.stats.record_memory_max();
                    if let Some(ref orig) = origin {
                        record_psi_stall_hierarchical(
                            orig,
                            PsiResource::Memory,
                            2_000_000,
                            2_000_000,
                        );
                    }
                    return false;
                }
            }
        }

        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = cgroup.parent();
    }
    true
}

/// Atomically charges memory usage to a cgroup, enforcing memory.max.
///
/// Hierarchical memory.max enforcement.
///
/// In cgroups v2, ancestor `memory.max` limits apply to all descendants.
/// This function charges `memory_current` on the target cgroup **and** every
/// ancestor with the MEMORY controller enabled.  On failure at any level,
/// all previously charged ancestors are rolled back (saturating subtract).
///
/// This follows the same charge-then-rollback pattern as hierarchical
/// `pids.max` enforcement in `attach_task()`.
///
/// Uses CAS (`fetch_update`) for each cgroup to atomically check the limit
/// and increment the counter, closing the TOCTOU race between concurrent
/// mmap callers (CODEX FIX).
///
/// # Errors
///
/// * `MemoryLimitExceeded` - Adding `allocation_bytes` would exceed memory.max
///   at this cgroup or any ancestor.
/// * `NotFound` - The origin cgroup no longer exists.
pub fn try_charge_memory(cgroup_id: CgroupId, allocation_bytes: u64) -> Result<(), CgroupError> {
    try_charge_memory_inner(cgroup_id, allocation_bytes, true)
}

/// Precharge memory during a migration transaction without bumping `memory.peak`
/// yet; call `commit_memory_peak(cgroup_id)` once membership commits so a rejected
/// migration (e.g. `pids.max`) never inflates the destination's `memory.peak`.
pub fn try_charge_memory_precharge(
    cgroup_id: CgroupId,
    allocation_bytes: u64,
) -> Result<(), CgroupError> {
    try_charge_memory_inner(cgroup_id, allocation_bytes, false)
}

/// Refresh `memory.peak` along the ancestor chain from `cgroup_id` to root
/// after a precharged migration commits.
pub fn commit_memory_peak(cgroup_id: CgroupId) {
    let mut depth: u32 = 0;
    let mut cursor = lookup_cgroup(cgroup_id);
    while let Some(cgroup) = cursor {
        if cgroup.controllers.contains(CgroupControllers::MEMORY) {
            let cur = cgroup.stats.memory_current.load(Ordering::Acquire);
            cgroup.stats.update_memory_peak(cur);
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = cgroup.parent();
    }
}

fn try_charge_memory_inner(
    cgroup_id: CgroupId,
    allocation_bytes: u64,
    update_peak: bool,
) -> Result<(), CgroupError> {
    if allocation_bytes == 0 {
        return Ok(());
    }

    // Collect the chain: target cgroup + ancestors with MEMORY controller.
    let mut depth: u32 = 0;
    // Pin at the ORIGIN node FIRST, controller-independent — twin
    // of try_charge_fds' pin (see CgroupStats::mem_pinned). Captured BEFORE the
    // chain walk consumes `cursor`, and BEFORE any display CAS, so the gate can
    // never observe display motion without the matching pin. The MEMORY family
    // is NOT root-exempt (unlike fds/ports): root.mem_pinned moves too — matching
    // the display counter, which also charges root.
    // Fail closed for a stale/deleting origin. For non-root nodes, keep the
    // registry read guard through the origin pin: otherwise delete_cgroup can
    // take the writer lock after lookup returns but before the pin, sample zero,
    // remove the node, and strand an unaccounted charge on a detached Arc.
    let origin: CgroupArc = if cgroup_id == 0 {
        // Root cgroup fast return: depth 0 with no parent. Pin origin, enforce
        // `memory.max` / `memory.high` when MEMORY controller is enabled, and
        // return without cloning `ROOT_CGROUP` or building a chain array.
        let root = &*ROOT_CGROUP;
        root.stats
            .pin_origin(&root.stats.mem_pinned, allocation_bytes);
        if root.controllers.contains(CgroupControllers::MEMORY) {
            let (root_max, root_high) = root.memory_limits_atomic();
            if root_max.is_none() && root_high.is_none() {
                // Bounded by physical memory; exact paired uncharge. lint-fetch-add: allow
                let old = root
                    .stats
                    .memory_current
                    .fetch_add(allocation_bytes, Ordering::SeqCst);
                if update_peak {
                    root.stats
                        .update_memory_peak(old.saturating_add(allocation_bytes));
                }
            } else {
                match root.stats.memory_current.fetch_update(
                    Ordering::SeqCst,
                    Ordering::Relaxed,
                    |current| {
                        let new = current.saturating_add(allocation_bytes);
                        if let Some(max) = root_max {
                            if new > max {
                                return None;
                            }
                        }
                        Some(new)
                    },
                ) {
                    Ok(old) => {
                        let new = old.saturating_add(allocation_bytes);
                        if update_peak {
                            root.stats.update_memory_peak(new);
                        }
                        if let Some(high) = root_high {
                            if new > high {
                                root.stats.record_memory_high();
                                note_memory_high_breach(root.id);
                                record_psi_stall_hierarchical(
                                    root,
                                    PsiResource::Memory,
                                    1_000_000,
                                    0,
                                );
                            }
                        }
                    }
                    Err(_) => {
                        root.stats.record_memory_max();
                        record_psi_stall_hierarchical(
                            root,
                            PsiResource::Memory,
                            2_000_000,
                            2_000_000,
                        );
                        root.stats.unpin_origin_mem(allocation_bytes);
                        return Err(CgroupError::MemoryLimitExceeded);
                    }
                }
            }
        }
        return Ok(());
    } else {
        // Ensure ROOT_CGROUP is initialized before taking CGROUP_REGISTRY.read()
        // so the depth-1 fast path below can never trigger lazy initialization
        // (which acquires CGROUP_REGISTRY.write()) while holding a read guard.
        let root = &*ROOT_CGROUP;
        let registry = CGROUP_REGISTRY.read();
        let node = registry.get(&cgroup_id).ok_or(CgroupError::NotFound)?;
        if node.deleted.load(Ordering::Acquire) {
            return Err(CgroupError::NotFound);
        }
        node.stats
            .pin_origin(&node.stats.mem_pinned, allocation_bytes);
        if node.depth == 1 {
            let node_mem = node.controllers.contains(CgroupControllers::MEMORY);
            let root_mem = root.controllers.contains(CgroupControllers::MEMORY);
            if !node_mem && !root_mem {
                return Ok(());
            }
            let (node_max, node_high) = if node_mem {
                node.memory_limits_atomic()
            } else {
                (None, None)
            };
            let (root_max, root_high) = if root_mem {
                root.memory_limits_atomic()
            } else {
                (None, None)
            };
            let mut node_charged_new: Option<u64> = None;
            let mut root_charged_new: Option<u64> = None;
            let mut high_breached = false;
            if node_mem {
                match node.stats.memory_current.fetch_update(
                    Ordering::SeqCst,
                    Ordering::Relaxed,
                    |current| {
                        let new = current.saturating_add(allocation_bytes);
                        if let Some(max) = node_max {
                            if new > max {
                                return None;
                            }
                        }
                        Some(new)
                    },
                ) {
                    Ok(old) => {
                        let new = old.saturating_add(allocation_bytes);
                        if let Some(high) = node_high {
                            if new > high {
                                node.stats.record_memory_high();
                                note_memory_high_breach(node.id);
                                high_breached = true;
                            }
                        }
                        node_charged_new = Some(new);
                    }
                    Err(_) => {
                        node.stats.record_memory_max();
                        record_psi_stall_hierarchical(
                            node,
                            PsiResource::Memory,
                            2_000_000,
                            2_000_000,
                        );
                        node.stats.unpin_origin_mem(allocation_bytes);
                        return Err(CgroupError::MemoryLimitExceeded);
                    }
                }
            }
            if root_mem {
                match root.stats.memory_current.fetch_update(
                    Ordering::SeqCst,
                    Ordering::Relaxed,
                    |current| {
                        let new = current.saturating_add(allocation_bytes);
                        if let Some(max) = root_max {
                            if new > max {
                                return None;
                            }
                        }
                        Some(new)
                    },
                ) {
                    Ok(old) => {
                        let new = old.saturating_add(allocation_bytes);
                        root_charged_new = Some(new);
                        if let Some(high) = root_high {
                            if new > high {
                                root.stats.record_memory_high();
                                note_memory_high_breach(root.id);
                                high_breached = true;
                            }
                        }
                    }
                    Err(_) => {
                        root.stats.record_memory_max();
                        record_psi_stall_hierarchical(
                            node,
                            PsiResource::Memory,
                            2_000_000,
                            2_000_000,
                        );
                        if node_charged_new.is_some() {
                            let _ = node.stats.memory_current.fetch_update(
                                Ordering::SeqCst,
                                Ordering::Relaxed,
                                |current| Some(current.saturating_sub(allocation_bytes)),
                            );
                        }
                        node.stats.unpin_origin_mem(allocation_bytes);
                        return Err(CgroupError::MemoryLimitExceeded);
                    }
                }
            }
            if high_breached {
                record_psi_stall_hierarchical(node, PsiResource::Memory, 1_000_000, 0);
            }
            if update_peak {
                if let Some(new) = node_charged_new {
                    node.stats.update_memory_peak(new);
                }
                if let Some(new) = root_charged_new {
                    root.stats.update_memory_peak(new);
                }
            }
            return Ok(());
        }
        let cloned = node.clone();
        drop(registry);
        cloned
    };
    let mut cursor = Some(origin.clone());
    // page-cache admission reaches this function before its own
    // Arc/map births, so the accounting gate itself must not allocate
    // infallibly. The hierarchy depth is hard-bounded; keep the chain and
    // rollback ledger in fixed storage instead of three heap Vecs.
    const CHAIN_CAPACITY: usize = MAX_CGROUP_DEPTH as usize + 1;
    let mut chain: [Option<CgroupArc>; CHAIN_CAPACITY] = core::array::from_fn(|_| None);
    let mut chain_len = 0usize;
    while let Some(cgroup) = cursor {
        if cgroup.controllers.contains(CgroupControllers::MEMORY) {
            debug_assert!(chain_len < CHAIN_CAPACITY);
            if chain_len >= CHAIN_CAPACITY {
                origin.stats.unpin_origin_mem(allocation_bytes);
                return Err(CgroupError::InvalidLimit);
            }
            chain[chain_len] = Some(cgroup.clone());
            chain_len += 1;
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = cgroup.parent();
    }

    if chain_len == 0 {
        // No MEMORY controller anywhere in the chain: the PIN STAYS (the
        // per-process tally's exit/migrate uncharge keys to this id and unpins
        // it symmetrically — uncharge_memory unpins the origin BEFORE its own
        // controller walk). Mirrors try_charge_fds' controller-less chain.
        return Ok(());
    }

    // Snapshot limits to avoid holding multiple locks during CAS charging.
    let mut limits_snapshot = [(None, None); CHAIN_CAPACITY];
    for idx in 0..chain_len {
        let Some(cgroup) = chain[idx].as_ref() else {
            debug_assert!(false, "cgroup charge chain must be contiguous");
            origin.stats.unpin_origin_mem(allocation_bytes);
            return Err(CgroupError::NotFound);
        };
        let limits = cgroup.limits.lock();
        limits_snapshot[idx] = (limits.memory_max, limits.memory_high);
    }

    // Successful charges are always a prefix, so one count is a complete,
    // allocation-free rollback ledger.
    let mut charged_len = 0usize;
    let mut charged_new_vals = [0u64; CHAIN_CAPACITY];
    let mut high_breached = false;

    for idx in 0..chain_len {
        let Some(cgroup) = chain[idx].as_ref() else {
            debug_assert!(false, "cgroup charge chain must be contiguous");
            for charged_idx in 0..charged_len {
                if let Some(charged) = chain[charged_idx].as_ref() {
                    let _ = charged.stats.memory_current.fetch_update(
                        Ordering::SeqCst,
                        Ordering::Relaxed,
                        |current| Some(current.saturating_sub(allocation_bytes)),
                    );
                }
            }
            origin.stats.unpin_origin_mem(allocation_bytes);
            return Err(CgroupError::NotFound);
        };
        let (max, high) = limits_snapshot[idx];

        match cgroup.stats.memory_current.fetch_update(
            Ordering::SeqCst,
            Ordering::Relaxed,
            |current| {
                let new = current.saturating_add(allocation_bytes);
                if let Some(max) = max {
                    if new > max {
                        return None; // Reject: would exceed limit
                    }
                }
                Some(new)
            },
        ) {
            Ok(old) => {
                // Check high watermark event
                let new = old.saturating_add(allocation_bytes);
                if let Some(high) = high {
                    if new > high {
                        cgroup.stats.record_memory_high();
                        note_memory_high_breach(cgroup.id);
                        high_breached = true;
                    }
                }
                charged_new_vals[charged_len] = new;
                charged_len += 1;
            }
            Err(_) => {
                // Limit exceeded at this level — record event, hierarchical PSI, and rollback.
                cgroup.stats.record_memory_max();
                record_psi_stall_hierarchical(&origin, PsiResource::Memory, 2_000_000, 2_000_000);

                // pattern: Rollback with saturating decrement to
                // prevent underflow if a concurrent uncharge raced.
                for j in 0..charged_len {
                    if let Some(charged) = chain[j].as_ref() {
                        let _ = charged.stats.memory_current.fetch_update(
                            Ordering::SeqCst,
                            Ordering::Relaxed,
                            |current| Some(current.saturating_sub(allocation_bytes)),
                        );
                    }
                }

                // Roll back the ORIGIN pin too (the whole charge is
                // rejected, nothing was keyed). Omitting this would strand a
                // permanent pin on every rejected charge (FA-04 undeletability).
                // Mirrors try_charge_fds:2402-2405. The matched-rollback unpin
                // routes through the tripwire so a concurrent over-uncharge that
                // raced our pin below allocation_bytes is still caught.
                origin.stats.unpin_origin_mem(allocation_bytes);

                return Err(CgroupError::MemoryLimitExceeded);
            }
        }
    }

    if high_breached {
        record_psi_stall_hierarchical(&origin, PsiResource::Memory, 1_000_000, 0);
    }

    if update_peak {
        for j in 0..charged_len {
            if let Some(charged) = chain[j].as_ref() {
                charged.stats.update_memory_peak(charged_new_vals[j]);
            }
        }
    }

    Ok(())
}

/// Atomically uncharges memory from a cgroup (saturating at zero).
///
/// Walks the same ancestor chain as `try_charge_memory()` to
/// uncharge `memory_current` at each level.  Without this, ancestor counters
/// would permanently leak, eventually DoS-ing the subtree by "stuck" usage.
///
/// Called when memory is released (munmap, process exit, etc.).
/// Uses fetch_update for atomic subtract-with-floor-at-zero.
pub fn uncharge_memory(cgroup_id: CgroupId, bytes: u64) {
    if bytes == 0 {
        return;
    }

    let root = &*ROOT_CGROUP;
    if cgroup_id == 0 {
        root.stats.unpin_origin_mem(bytes);
        if root.controllers.contains(CgroupControllers::MEMORY) {
            let _ = root.stats.memory_current.fetch_update(
                Ordering::SeqCst,
                Ordering::Relaxed,
                |current| Some(current.saturating_sub(bytes)),
            );
        }
        return;
    }

    let cursor_opt: Option<CgroupArc> = {
        let registry = CGROUP_REGISTRY.read();
        if let Some(node) = registry.get(&cgroup_id) {
            if node.depth == 1 {
                node.stats.unpin_origin_mem(bytes);
                if node.controllers.contains(CgroupControllers::MEMORY) {
                    let _ = node.stats.memory_current.fetch_update(
                        Ordering::SeqCst,
                        Ordering::Relaxed,
                        |current| Some(current.saturating_sub(bytes)),
                    );
                }
                if root.controllers.contains(CgroupControllers::MEMORY) {
                    let _ = root.stats.memory_current.fetch_update(
                        Ordering::SeqCst,
                        Ordering::Relaxed,
                        |current| Some(current.saturating_sub(bytes)),
                    );
                }
                return;
            }
            Some(node.clone())
        } else {
            None
        }
    };

    let mut depth: u32 = 0;
    let mut cursor = cursor_opt;
    // Unpin at the ORIGIN node FIRST, controller-independent,
    // symmetric with the try_charge_memory / charge_memory_forced origin pin
    // (saturating; the tripwire variant records any over-uncharge surplus). This
    // single unpin reverses BOTH primitives' pins (one shared mem_pinned key).
    // Placed BEFORE the controller walk so a controller-less / MEMORY-disabled
    // origin still telescopes (mirrors uncharge_fds:2426-2428).
    if let Some(o) = &cursor {
        o.stats.unpin_origin_mem(bytes);
    }
    while let Some(cgroup) = cursor {
        if cgroup.controllers.contains(CgroupControllers::MEMORY) {
            let _ = cgroup.stats.memory_current.fetch_update(
                Ordering::SeqCst,
                Ordering::Relaxed,
                |current| Some(current.saturating_sub(bytes)),
            );
        }

        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = cgroup.parent();
    }
}

/// Force-charges `bytes` of kernel memory to a cgroup + every
/// MEMORY-controller ancestor WITHOUT rejecting on `memory.max` (saturating add
/// over the same chain `uncharge_memory` walks). This is the SOFT-cap charge for
/// the page-table-frame kmem allocated by `map_to`: that frame count is knowable
/// only AFTER the mapping is built (IM-14 "delta known only after the mutation ⇒
/// soft cap"), and the frames physically exist by then — so accounting must
/// record them even if they push `memory_current` transiently past `memory.max`.
/// The overshoot is bounded by ONE mmap's page-table delta (~1/512 of the data,
/// itself already capped by the HARD Phase-1 DATA gate) and the HARD gate on the
/// NEXT allocation re-enforces the limit. Thus this is the over-count-safe /
/// never-under-count direction — it cannot create a `memory.max` bypass (unlike a
/// reject-then-rollback, which would orphan the already-allocated PT frames
/// uncharged). Root cgroup (id 0) is NOT exempt: page-table memory is real kernel
/// memory and rides `memory.current` exactly like the DATA charge.
pub fn charge_memory_forced(cgroup_id: CgroupId, bytes: u64) {
    if bytes == 0 {
        return;
    }

    if cgroup_id == 0 {
        let root = &*ROOT_CGROUP;
        root.stats.pin_origin(&root.stats.mem_pinned, bytes);
        if root.controllers.contains(CgroupControllers::MEMORY) {
            if let Ok(old) = root.stats.memory_current.fetch_update(
                Ordering::SeqCst,
                Ordering::Relaxed,
                |current| Some(current.saturating_add(bytes)),
            ) {
                root.stats.update_memory_peak(old.saturating_add(bytes));
            }
        }
        return;
    }

    let mut depth: u32 = 0;
    let mut cursor = lookup_cgroup(cgroup_id);
    // Pin at the ORIGIN node FIRST, controller-independent —
    // unconditional saturating add matching the unconditional saturating display
    // charge. The FORCED primitive NEVER rejects, so there is no rollback path
    // and hence NO rollback-unpin here. Its symmetric unpin is supplied by the
    // ordinary uncharge_memory of the same pt lane (munmap / exit). MUST pin, or
    // that later unpin saturates the pin to 0 and under-counts.
    if let Some(o) = &cursor {
        o.stats.pin_origin(&o.stats.mem_pinned, bytes);
    }
    while let Some(cgroup) = cursor {
        if cgroup.controllers.contains(CgroupControllers::MEMORY) {
            // fetch_update (never fetch_add — lint-fetch-add) with a closure that
            // always returns Some never fails: an unconditional saturating add.
            if let Ok(old) = cgroup.stats.memory_current.fetch_update(
                Ordering::SeqCst,
                Ordering::Relaxed,
                |current| Some(current.saturating_add(bytes)),
            ) {
                cgroup.stats.update_memory_peak(old.saturating_add(bytes));
            }
        }

        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = cgroup.parent();
    }
}

/// Atomically transfers cgroup memory charges from one cgroup to another.
///
/// When a process is migrated between cgroups, its existing memory
/// charges must be transferred so that exit-time uncharge targets the correct
/// cgroup. Without this transfer, the source cgroup permanently leaks
/// `memory_current` and the destination under-counts, enabling `memory.max`
/// bypass.
///
/// Charge-destination-first protocol. The previous uncharge-first
/// protocol could permanently lose charges when the destination charge failed
/// and the rollback re-charge also failed under contention (source cgroup's
/// freed budget consumed by concurrent allocators). The new protocol:
///
/// 1. Try to charge `bytes` to destination hierarchy
/// 2. Uncharge `bytes` from source hierarchy (saturating, cannot fail)
///
/// Shared ancestors are transiently over-counted (both source and destination
/// charged) but never under-counted. Over-count is safe (conservative); under-
/// count enables `memory.max` bypass.
///
/// # Errors
///
/// * `NotFound` - Source or target cgroup doesn't exist
/// * `MemoryLimitExceeded` - Destination cgroup (or ancestor) would exceed `memory.max`
pub fn migrate_memory_charges(
    bytes: u64,
    from_id: CgroupId,
    to_id: CgroupId,
) -> Result<(), CgroupError> {
    if bytes == 0 || from_id == to_id {
        return Ok(());
    }

    // Validate both cgroups exist. The returned Arc keeps them alive for the
    // duration of this function even without holding CGROUP_REGISTRY — the Arc
    // prevents deallocation even if a concurrent delete_cgroup removes them
    // from the registry. We intentionally do NOT hold the registry read lock
    // because uncharge_memory/try_charge_memory internally call lookup_cgroup
    // which acquires the same spin::RwLock, and spin::RwLock does not support
    // re-entrant readers on the same CPU (would deadlock on uniprocessor).
    let _from_arc = lookup_cgroup(from_id).ok_or(CgroupError::NotFound)?;
    let _to_arc = lookup_cgroup(to_id).ok_or(CgroupError::NotFound)?;

    // Phase 1: Charge destination hierarchy first. If this fails (memory.max
    // exceeded), return error — source is unchanged, no rollback needed.
    try_charge_memory(to_id, bytes)?;

    // Phase 2: Uncharge source hierarchy (saturating, cannot fail).
    uncharge_memory(from_id, bytes);

    Ok(())
}

/// Callback registered by `vfs` so `delete_cgroup()` can reparent surviving
/// `RamFsPage` / `tmpfs` / `memfd` memory charges to the dying cgroup's parent
/// without introducing a `kernel_core -> vfs` dependency cycle.
pub type RamfsCgroupReparentFn = fn(CgroupId, CgroupId);

/// Lock-free predicate registered by `vfs` reporting whether any swapped-out
/// `RamFsPage::Swapped` entries currently exist (which carry zero `mem_pinned`
/// while swapped out yet still hold a `cgroup_id` tag that must be reparented
/// before `delete_cgroup` removes the node).
pub type RamfsHasSwappedPagesFn = fn() -> bool;

static RAMFS_CGROUP_REPARENT_FN: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);
static RAMFS_HAS_SWAPPED_PAGES_FN: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Register the VFS `ramfs`/`tmpfs` cgroup memory reparenting hooks.
pub fn register_ramfs_cgroup_reparent_callbacks(
    reparent: RamfsCgroupReparentFn,
    has_swapped: RamfsHasSwappedPagesFn,
) {
    RAMFS_CGROUP_REPARENT_FN.store(reparent as usize, Ordering::Release);
    RAMFS_HAS_SWAPPED_PAGES_FN.store(has_swapped as usize, Ordering::Release);
}

#[inline]
fn has_swapped_ramfs_pages() -> bool {
    let raw = RAMFS_HAS_SWAPPED_PAGES_FN.load(Ordering::Acquire);
    if raw == 0 {
        return false;
    }
    // SAFETY: `raw` was published by `register_ramfs_cgroup_reparent_callbacks`.
    let cb: RamfsHasSwappedPagesFn = unsafe { core::mem::transmute(raw) };
    cb()
}

#[inline]
fn invoke_ramfs_cgroup_reparent(from_id: CgroupId, to_parent_id: CgroupId) {
    let raw = RAMFS_CGROUP_REPARENT_FN.load(Ordering::Acquire);
    if raw == 0 {
        return;
    }
    // SAFETY: `raw` was published by `register_ramfs_cgroup_reparent_callbacks`.
    let cb: RamfsCgroupReparentFn = unsafe { core::mem::transmute(raw) };
    cb(from_id, to_parent_id);
}

/// Transfer `bytes` of origin-pinned memory ownership from a dying child cgroup
/// `from_id` directly to its immediate parent `to_parent_id` (Linux memcg
/// reparenting semantics).
///
/// Because `to_parent_id` and all of its ancestors up to root ALREADY include
/// `+bytes` in their hierarchical `memory_current` from the original charge on
/// `from_id`, this transfer:
/// 1. Pins `to_parent_id.stats.mem_pinned += bytes` FIRST (keeping the parent
///    undeletable until the backing object eventually calls `uncharge_memory`),
/// 2. Unpins `from_id.stats.mem_pinned -= bytes` SECOND, and
/// 3. Subtracts `bytes` from `from_id.stats.memory_current` (if `MEMORY` is
///    enabled on `from_id`), leaving `to_parent_id..=root` `memory_current` and
///    `memory_peak` completely untouched (no transient double-count, no false
///    peak inflation, no `memory.max` rejection, exact `MEM_UNPIN_UNDERFLOW == 0`).
pub fn reparent_memory_charge(from_id: CgroupId, to_parent_id: CgroupId, bytes: u64) {
    if bytes == 0 || from_id == 0 || from_id == to_parent_id {
        return;
    }

    // Ensure `ROOT_CGROUP` is initialized before taking `CGROUP_REGISTRY.read()`.
    let root = &*ROOT_CGROUP;
    let registry = CGROUP_REGISTRY.read();
    let Some(from_node) = registry.get(&from_id) else {
        return;
    };
    if from_node.parent_id != Some(to_parent_id) {
        return;
    }
    let parent_node: &CgroupNode = if to_parent_id == 0 {
        root
    } else {
        match registry.get(&to_parent_id) {
            Some(parent) => parent,
            None => return,
        }
    };

    parent_node
        .stats
        .pin_origin(&parent_node.stats.mem_pinned, bytes);
    from_node.stats.unpin_origin_mem(bytes);
    if from_node.controllers.contains(CgroupControllers::MEMORY) {
        let _ = from_node.stats.memory_current.fetch_update(
            Ordering::SeqCst,
            Ordering::Relaxed,
            |current| Some(current.saturating_sub(bytes)),
        );
    }
}

// ============================================================================
// FILES Controller Integration (files.max enforcement)
// ============================================================================

/// Atomically charges `count` open file descriptors to a cgroup, enforcing
/// `files.max` hierarchically (target cgroup + every ancestor with the FILES
/// controller), mirroring `try_charge_memory` (CAS + ancestor rollback).
///
/// Root cgroup (id 0) is EXEMPT via the canonical id-based rule: root is created
/// with `CgroupControllers::all()`, so a controller-based exemption would NOT
/// skip it; the `cgroup_id == 0` short-circuit keeps root counters at 0
/// uniformly across all per-cgroup quota controllers.
///
/// # Errors
/// * `FdsLimitExceeded` - charging `count` would exceed `files.max` at this
///   cgroup or any ancestor. Nothing is charged: every partial charge is rolled
///   back before returning (fail-closed).
/// * `NotFound` / `DepthLimit` - the origin or its bounded ancestry is invalid.
pub fn try_charge_fds(cgroup_id: CgroupId, count: u64) -> Result<(), CgroupError> {
    if count == 0 || cgroup_id == 0 {
        return Ok(());
    }

    // REVIEW FIX: publish the origin pin while the registry read lock
    // still prevents deletion. A lookup followed by a later pin lets delete_cgroup observe
    // zero, remove the node, and strand ancestor charges keyed to its ID.
    let origin = {
        let registry = CGROUP_REGISTRY.read();
        let node = registry.get(&cgroup_id).ok_or(CgroupError::NotFound)?;
        if node.deleted.load(Ordering::Acquire) {
            return Err(CgroupError::NotFound);
        }
        // Pin at the ORIGIN node first, controller-independent —
        // twin of try_charge_ports' pin (see CgroupStats::fds_pinned).
        node.stats.pin_origin(&node.stats.fds_pinned, count);
        if node.depth == 1 {
            let root = &*ROOT_CGROUP;
            let node_fds = node.controllers.contains(CgroupControllers::FILES);
            let root_fds = root.controllers.contains(CgroupControllers::FILES);
            if !node_fds && !root_fds {
                return Ok(());
            }
            let node_max = if node_fds {
                node.limits.lock().fds_max
            } else {
                None
            };
            let root_max = if root_fds {
                root.limits.lock().fds_max
            } else {
                None
            };
            let mut node_charged = false;
            if node_fds {
                match node.stats.fds_current.fetch_update(
                    Ordering::SeqCst,
                    Ordering::Relaxed,
                    |current| {
                        let new = current.saturating_add(count);
                        if let Some(max) = node_max {
                            if new > max {
                                return None;
                            }
                        }
                        Some(new)
                    },
                ) {
                    Ok(_) => node_charged = true,
                    Err(_) => {
                        node.stats.record_fds_max_event();
                        node.stats.unpin_origin(&node.stats.fds_pinned, count);
                        return Err(CgroupError::FdsLimitExceeded);
                    }
                }
            }
            if root_fds {
                if root
                    .stats
                    .fds_current
                    .fetch_update(Ordering::SeqCst, Ordering::Relaxed, |current| {
                        let new = current.saturating_add(count);
                        if let Some(max) = root_max {
                            if new > max {
                                return None;
                            }
                        }
                        Some(new)
                    })
                    .is_err()
                {
                    root.stats.record_fds_max_event();
                    if node_charged {
                        node.stats.decrement_fds(count);
                    }
                    node.stats.unpin_origin(&node.stats.fds_pinned, count);
                    return Err(CgroupError::FdsLimitExceeded);
                }
            }
            return Ok(());
        }
        node.clone()
    };
    // Collect the chain after publication; the pin now keeps the origin
    // registry-resident. Roll it back if the bounded ancestry is invalid.
    let chain = match collect_controller_chain(&origin, CgroupControllers::FILES) {
        Ok(chain) => chain,
        Err(error) => {
            origin.stats.unpin_origin(&origin.stats.fds_pinned, count);
            return Err(error);
        }
    };

    if chain.len == 0 {
        // No FILES controller anywhere: the PIN stays (the per-process FD
        // tallies key their exit/migrate uncharge to this id, which unpins
        // symmetrically) — keeps the delete-gate sound for a controller-less
        // chain. See try_charge_ports.
        return Ok(());
    }

    // Snapshot per-node limits (lock each briefly; never hold two at once).
    let mut limits_snapshot = [None; CGROUP_CHAIN_CAPACITY];
    for index in 0..chain.len {
        let Some(node) = chain.get(index) else {
            origin.stats.unpin_origin(&origin.stats.fds_pinned, count);
            return Err(CgroupError::DepthLimit);
        };
        limits_snapshot[index] = node.limits.lock().fds_max;
    }

    // Successful charges are a prefix, so one count is the rollback ledger.
    let mut charged_len = 0usize;
    for index in 0..chain.len {
        let Some(cgroup) = chain.get(index) else {
            for rollback in 0..charged_len {
                if let Some(node) = chain.get(rollback) {
                    node.stats.decrement_fds(count);
                }
            }
            origin.stats.unpin_origin(&origin.stats.fds_pinned, count);
            return Err(CgroupError::DepthLimit);
        };
        let max = limits_snapshot[index];
        match cgroup.stats.fds_current.fetch_update(
            Ordering::SeqCst,
            Ordering::Relaxed,
            |current| {
                let new = current.saturating_add(count);
                if let Some(max) = max {
                    if new > max {
                        return None; // would exceed files.max
                    }
                }
                Some(new)
            },
        ) {
            Ok(_) => charged_len += 1,
            Err(_) => {
                cgroup.stats.record_fds_max_event();
                // pattern: rollback previously charged levels (saturating).
                for rollback in 0..charged_len {
                    if let Some(node) = chain.get(rollback) {
                        node.stats.decrement_fds(count);
                    }
                }
                // Roll back the origin pin too (nothing was keyed).
                origin.stats.unpin_origin(&origin.stats.fds_pinned, count);
                return Err(CgroupError::FdsLimitExceeded);
            }
        }
    }

    Ok(())
}

/// Atomically uncharges `count` file descriptors from a cgroup (saturating at
/// zero), walking the same ancestor chain as `try_charge_fds`. Root (id 0) is
/// exempt. Called on fd close / cloexec / exec / process exit / migration.
pub fn uncharge_fds(cgroup_id: CgroupId, count: u64) {
    if count == 0 || cgroup_id == 0 {
        return;
    }

    let cursor_opt: Option<CgroupArc> = {
        let registry = CGROUP_REGISTRY.read();
        if let Some(node) = registry.get(&cgroup_id) {
            if node.depth == 1 {
                let root = &*ROOT_CGROUP;
                node.stats.unpin_origin(&node.stats.fds_pinned, count);
                if node.controllers.contains(CgroupControllers::FILES) {
                    node.stats.decrement_fds(count);
                }
                if root.controllers.contains(CgroupControllers::FILES) {
                    root.stats.decrement_fds(count);
                }
                return;
            }
            Some(node.clone())
        } else {
            None
        }
    };

    let mut depth: u32 = 0;
    let mut cursor = cursor_opt;
    // Unpin at the ORIGIN node (controller-independent, symmetric
    // with try_charge_fds' pin; saturating).
    if let Some(o) = &cursor {
        o.stats.unpin_origin(&o.stats.fds_pinned, count);
    }
    while let Some(cgroup) = cursor {
        if cgroup.controllers.contains(CgroupControllers::FILES) {
            cgroup.stats.decrement_fds(count);
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = cgroup.parent();
    }
}

/// Batched `fork()` cgroup charge for both `FILES` and `MEMORY` controllers in
/// one `CGROUP_REGISTRY.read()` hold on the dominant `depth == 1` non-root
/// cgroup path, preserving exact per-controller failure codes (`FdsLimitExceeded`
/// checked first, then `MemoryLimitExceeded` with exact FD rollback).
pub fn try_charge_fork_resources(
    cgroup_id: CgroupId,
    fd_count: u64,
    memory_bytes: u64,
) -> Result<(), CgroupError> {
    if cgroup_id != 0 && fd_count != 0 && memory_bytes != 0 {
        let handled = {
            let registry = CGROUP_REGISTRY.read();
            let node = registry.get(&cgroup_id).ok_or(CgroupError::NotFound)?;
            if node.deleted.load(Ordering::Acquire) {
                return Err(CgroupError::NotFound);
            }
            if node.depth == 1 {
                let root = &*ROOT_CGROUP;
                let node_fds = node.controllers.contains(CgroupControllers::FILES);
                let root_fds = root.controllers.contains(CgroupControllers::FILES);
                let node_mem = node.controllers.contains(CgroupControllers::MEMORY);
                let root_mem = root.controllers.contains(CgroupControllers::MEMORY);

                let (node_fds_max, node_mem_max, node_mem_high) = if node_fds || node_mem {
                    let l = node.limits.lock();
                    (l.fds_max, l.memory_max, l.memory_high)
                } else {
                    (None, None, None)
                };
                let (root_fds_max, root_mem_max, root_mem_high) = if root_fds || root_mem {
                    let l = root.limits.lock();
                    (l.fds_max, l.memory_max, l.memory_high)
                } else {
                    (None, None, None)
                };

                // Phase 1: FDs (mirrors try_charge_fds error precedence).
                node.stats.pin_origin(&node.stats.fds_pinned, fd_count);
                let mut node_fds_charged = false;
                if node_fds {
                    match node.stats.fds_current.fetch_update(
                        Ordering::SeqCst,
                        Ordering::Relaxed,
                        |current| {
                            let new = current.saturating_add(fd_count);
                            if let Some(max) = node_fds_max {
                                if new > max {
                                    return None;
                                }
                            }
                            Some(new)
                        },
                    ) {
                        Ok(_) => node_fds_charged = true,
                        Err(_) => {
                            node.stats.record_fds_max_event();
                            node.stats.unpin_origin(&node.stats.fds_pinned, fd_count);
                            return Err(CgroupError::FdsLimitExceeded);
                        }
                    }
                }
                let mut root_fds_charged = false;
                if root_fds {
                    match root.stats.fds_current.fetch_update(
                        Ordering::SeqCst,
                        Ordering::Relaxed,
                        |current| {
                            let new = current.saturating_add(fd_count);
                            if let Some(max) = root_fds_max {
                                if new > max {
                                    return None;
                                }
                            }
                            Some(new)
                        },
                    ) {
                        Ok(_) => root_fds_charged = true,
                        Err(_) => {
                            root.stats.record_fds_max_event();
                            if node_fds_charged {
                                node.stats.decrement_fds(fd_count);
                            }
                            node.stats.unpin_origin(&node.stats.fds_pinned, fd_count);
                            return Err(CgroupError::FdsLimitExceeded);
                        }
                    }
                }

                // Phase 2: Memory (rollback FDs on failure).
                node.stats.pin_origin(&node.stats.mem_pinned, memory_bytes);
                let mut node_mem_new: Option<u64> = None;
                let mut root_mem_new: Option<u64> = None;
                let mut high_breached = false;
                if node_mem {
                    match node.stats.memory_current.fetch_update(
                        Ordering::SeqCst,
                        Ordering::Relaxed,
                        |current| {
                            let new = current.saturating_add(memory_bytes);
                            if let Some(max) = node_mem_max {
                                if new > max {
                                    return None;
                                }
                            }
                            Some(new)
                        },
                    ) {
                        Ok(old) => {
                            let new = old.saturating_add(memory_bytes);
                            if let Some(high) = node_mem_high {
                                if new > high {
                                    node.stats.record_memory_high();
                                    note_memory_high_breach(node.id);
                                    high_breached = true;
                                }
                            }
                            node_mem_new = Some(new);
                        }
                        Err(_) => {
                            node.stats.record_memory_max();
                            record_psi_stall_hierarchical(
                                node,
                                PsiResource::Memory,
                                2_000_000,
                                2_000_000,
                            );
                            node.stats.unpin_origin_mem(memory_bytes);
                            if root_fds_charged {
                                root.stats.decrement_fds(fd_count);
                            }
                            if node_fds_charged {
                                node.stats.decrement_fds(fd_count);
                            }
                            node.stats.unpin_origin(&node.stats.fds_pinned, fd_count);
                            return Err(CgroupError::MemoryLimitExceeded);
                        }
                    }
                }
                if root_mem {
                    match root.stats.memory_current.fetch_update(
                        Ordering::SeqCst,
                        Ordering::Relaxed,
                        |current| {
                            let new = current.saturating_add(memory_bytes);
                            if let Some(max) = root_mem_max {
                                if new > max {
                                    return None;
                                }
                            }
                            Some(new)
                        },
                    ) {
                        Ok(old) => {
                            let new = old.saturating_add(memory_bytes);
                            root_mem_new = Some(new);
                            if let Some(high) = root_mem_high {
                                if new > high {
                                    root.stats.record_memory_high();
                                    note_memory_high_breach(root.id);
                                    high_breached = true;
                                }
                            }
                        }
                        Err(_) => {
                            root.stats.record_memory_max();
                            record_psi_stall_hierarchical(
                                node,
                                PsiResource::Memory,
                                2_000_000,
                                2_000_000,
                            );
                            if node_mem_new.is_some() {
                                let _ = node.stats.memory_current.fetch_update(
                                    Ordering::SeqCst,
                                    Ordering::Relaxed,
                                    |current| Some(current.saturating_sub(memory_bytes)),
                                );
                            }
                            node.stats.unpin_origin_mem(memory_bytes);
                            if root_fds_charged {
                                root.stats.decrement_fds(fd_count);
                            }
                            if node_fds_charged {
                                node.stats.decrement_fds(fd_count);
                            }
                            node.stats.unpin_origin(&node.stats.fds_pinned, fd_count);
                            return Err(CgroupError::MemoryLimitExceeded);
                        }
                    }
                }
                if high_breached {
                    record_psi_stall_hierarchical(node, PsiResource::Memory, 1_000_000, 0);
                }
                if let Some(new) = node_mem_new {
                    node.stats.update_memory_peak(new);
                }
                if let Some(new) = root_mem_new {
                    root.stats.update_memory_peak(new);
                }
                true
            } else {
                false
            }
        };
        if handled {
            return Ok(());
        }
    }

    if fd_count != 0 {
        try_charge_fds(cgroup_id, fd_count)?;
    }
    if memory_bytes != 0 {
        if let Err(err) = try_charge_memory(cgroup_id, memory_bytes) {
            if fd_count != 0 {
                uncharge_fds(cgroup_id, fd_count);
            }
            return Err(err);
        }
    }
    Ok(())
}

/// Transfers `count` FD charges from one cgroup to another on task migration.
///
/// Charge-destination-first protocol (mirrors `migrate_memory_charges`, R148-1):
/// a failed destination charge leaves the source intact, so no charge is ever
/// lost. Shared ancestors are transiently over-counted but never under-counted
/// (over-count is safe; under-count would enable a `files.max` bypass).
///
/// The returned `Arc`s keep both nodes alive without holding `CGROUP_REGISTRY`
/// across the inner `try_charge_fds`/`uncharge_fds` calls (which re-`lookup`),
/// since `spin::RwLock` is not re-entrant on the same CPU.
///
/// # Errors
/// * `NotFound` - source or destination cgroup doesn't exist.
/// * `FdsLimitExceeded` - destination (or ancestor) would exceed `files.max`.
pub fn migrate_fd_charges(
    count: u64,
    from_id: CgroupId,
    to_id: CgroupId,
) -> Result<(), CgroupError> {
    if count == 0 || from_id == to_id {
        return Ok(());
    }
    let _from_arc = lookup_cgroup(from_id).ok_or(CgroupError::NotFound)?;
    let _to_arc = lookup_cgroup(to_id).ok_or(CgroupError::NotFound)?;

    try_charge_fds(to_id, count)?; // destination first
    uncharge_fds(from_id, count); // source (saturating, cannot fail)
    Ok(())
}

// ============================================================================
// NET controller — per-cgroup ephemeral-port budget (ports.max)
// ============================================================================

/// Atomically charges `count` ephemeral ports against a cgroup and its NET
/// ancestors, hierarchically enforcing `ports.max`. Root (id 0) is exempt.
///
/// This is the verbatim structural twin of `try_charge_fds` (FILES -> NET=0x20,
/// fds_* -> ports_*): it walks the target + ancestors carrying the NET
/// controller, snapshots each node's `ports_max`, then does a saturating
/// `fetch_update` per level and ROLLS BACK every already-charged level on the
/// first rejection (so a deep-ancestor cap never strands a charge at a shallower
/// level). Hierarchical by design: an ancestor's `ports_current` aggregates all
/// descendants' charges, so the leaf invariant "ports_current(leaf) == count of
/// live PortBinding entries charged to leaf" holds per-leaf and the uncharge
/// walks the SAME chain (symmetry).
///
/// # Lock context (J2-SHARED-CORE invariant, lock_ordering.rs)
/// Acquires CGROUP_REGISTRY (L5, via `lookup_cgroup`) + per-node `limits` (L5).
/// MUST NOT be called while any net-binding lock (L8) is held or from IRQ
/// context — the net layer resolves the cgroup and charges BEFORE taking a
/// binding lock, and routes every teardown uncharge through the process-context
/// deferred-uncharge drain.
///
/// # Errors
/// * `PortsLimitExceeded` - the target or an ancestor would exceed `ports.max`.
/// * `NotFound` / `DepthLimit` - the origin or its bounded ancestry is invalid.
pub fn try_charge_ports(cgroup_id: CgroupId, count: u64) -> Result<(), CgroupError> {
    if count == 0 || cgroup_id == 0 {
        return Ok(());
    }

    // Collect the chain: target cgroup + ancestors with the NET controller.
    // Keep the registry read lock across the deleted check and origin pin.
    // Deletion takes the same registry in write mode before setting `deleted`
    // and sampling the pin, so a charge can never publish after the delete
    // gate has observed zero.
    let (origin, chain) = if cgroup_id == 0 {
        let origin = ROOT_CGROUP.clone();
        if origin.deleted.load(Ordering::Acquire) {
            return Err(CgroupError::NotFound);
        }
        let chain = collect_controller_chain(&origin, CgroupControllers::NET)?;
        origin.stats.pin_origin(&origin.stats.ports_pinned, count);
        (origin, chain)
    } else {
        let registry = CGROUP_REGISTRY.read();
        let origin = registry
            .get(&cgroup_id)
            .cloned()
            .ok_or(CgroupError::NotFound)?;
        if origin.deleted.load(Ordering::Acquire) {
            return Err(CgroupError::NotFound);
        }
        let chain = collect_controller_chain(&origin, CgroupControllers::NET)?;
        origin.stats.pin_origin(&origin.stats.ports_pinned, count);
        drop(registry);
        (origin, chain)
    };
    // Pin the charge at the ORIGIN node (the node whose id the
    // caller stores as the uncharge key) FIRST, controller-INDEPENDENT — see
    // `CgroupStats::ports_pinned`. Pinned before the display charges so the
    // delete-gate can never observe display motion without the pin; unpinned
    // on rejection below.
    if chain.len == 0 {
        // No NET controller anywhere: nothing to enforce or display-count,
        // but the PIN stays — the caller still stores this id and the later
        // uncharge_ports(id) unpins symmetrically, keeping the delete-gate
        // sound even for a controller-less chain (and immune to controller
        // flags being enabled between charge and uncharge).
        return Ok(());
    }

    // Snapshot per-node limits (lock each briefly; never hold two at once).
    let mut limits_snapshot = [None; CGROUP_CHAIN_CAPACITY];
    for index in 0..chain.len {
        let Some(node) = chain.get(index) else {
            origin.stats.unpin_origin(&origin.stats.ports_pinned, count);
            return Err(CgroupError::DepthLimit);
        };
        limits_snapshot[index] = node.limits.lock().ports_max;
    }

    let mut charged_len = 0usize;
    for index in 0..chain.len {
        let Some(cgroup) = chain.get(index) else {
            for rollback in 0..charged_len {
                if let Some(node) = chain.get(rollback) {
                    node.stats.decrement_ports(count);
                }
            }
            origin.stats.unpin_origin(&origin.stats.ports_pinned, count);
            return Err(CgroupError::DepthLimit);
        };
        let max = limits_snapshot[index];
        match cgroup.stats.ports_current.fetch_update(
            Ordering::SeqCst,
            Ordering::Relaxed,
            |current| {
                let new = current.saturating_add(count);
                if let Some(max) = max {
                    if new > max {
                        return None; // would exceed ports.max
                    }
                }
                Some(new)
            },
        ) {
            Ok(_) => charged_len += 1,
            Err(_) => {
                cgroup.stats.record_ports_max_event();
                // Rollback previously charged levels (saturating, cannot fail).
                for rollback in 0..charged_len {
                    if let Some(node) = chain.get(rollback) {
                        node.stats.decrement_ports(count);
                    }
                }
                // Roll back the origin pin too (nothing was keyed).
                origin.stats.unpin_origin(&origin.stats.ports_pinned, count);
                return Err(CgroupError::PortsLimitExceeded);
            }
        }
    }

    Ok(())
}

/// Atomically uncharges `count` ephemeral ports from a cgroup (saturating at
/// zero), walking the same NET ancestor chain as `try_charge_ports`. Root (id 0)
/// is exempt. Called from the process-context deferred-uncharge drain and the
/// direct (close / connect-rollback) teardown sites — NEVER under a net-binding
/// lock or from IRQ.
///
/// "Uncharge what you charged": the net layer passes the STORED `charged_cgroup`
/// recorded in the `PortBinding` value at allocation time, never the current
/// task's cgroup (which may have migrated, or whose lookup would re-enter
/// PROCESS_TABLE on the exec/cloexec teardown path).
///
/// The lookup is intentionally blocking. Every production caller is either the
/// process-context deferred-port drain or a direct teardown/rollback path after
/// all net-binding locks have been released; none is reachable from IRQ or an
/// IRQ-disabled scheduler path. Using `try_lookup_cgroup` here would turn a
/// transient registry-writer contention into a dropped accounting operation:
/// the deferred queue removes an entry before invoking this function, so there
/// is no implicit retry once the function returns.
pub fn uncharge_ports(cgroup_id: CgroupId, count: u64) {
    if count == 0 || cgroup_id == 0 {
        return;
    }

    let mut depth: u32 = 0;
    // This function's callers are process-context-only, so
    // wait for a contended registry writer instead of dropping the uncharge.
    // `drain_deferred_port_uncharges` removes each queue slot before calling
    // here; a try-read miss would therefore permanently strand both the origin
    // pin and every ancestor display counter (and make the delete gate fail
    // forever). The IRQ callers use `try_lookup_cgroup` at their own sites; do
    // not propagate that non-blocking policy into this accounting primitive.
    let mut cursor = lookup_cgroup(cgroup_id);
    // Unpin at the ORIGIN node (controller-independent, symmetric
    // with try_charge_ports' pin; saturating).
    if let Some(o) = &cursor {
        o.stats.unpin_origin(&o.stats.ports_pinned, count);
    }
    while let Some(cgroup) = cursor {
        if cgroup.controllers.contains(CgroupControllers::NET) {
            cgroup.stats.decrement_ports(count);
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = cgroup.parent();
    }
}

// ============================================================================
// IO Controller Integration (io.max enforcement)
// ============================================================================

/// Charge IO tokens for a cgroup and return throttle status.
///
/// Called before issuing a block I/O operation. If the cgroup has io.max
/// configured and is out of tokens, returns `Throttled(until_ns)` indicating
/// when the caller should retry.
///
/// # Arguments
///
/// * `cgroup_id` - The cgroup to charge
/// * `bytes` - Number of bytes in this I/O operation
/// * `op` - Read or Write direction
/// * `now_ns` - Current time in nanoseconds since boot
///
/// # Returns
///
/// * `Unlimited` - No IO controller or io.max not configured
/// * `Allowed` - Tokens available, operation permitted
/// * `Throttled(until_ns)` - Tokens exhausted, retry after specified time
/// Per-level debit record stored inline inside [`IoChargeLease`] so refunds
/// restore only the exact debits charged at matching resource generations.
#[derive(Debug, Clone, Copy, Default)]
struct IoLevelDebit {
    byte_debit: u64,
    iops_debit: u64,
    byte_gen: u64,
    iops_gen: u64,
    dev_byte_debit: u64,
    dev_iops_debit: u64,
    dev_byte_gen: u64,
    dev_iops_gen: u64,
}

/// Collect BOTH:
/// 1. `io_chain`: IO-controller ancestry chain from `origin` up to root (`id == 0`),
///    used for `io.max` bucket locking and `io.stat` accounting.
/// 2. `psi_ancestry`: complete ancestry chain from `origin` up to root INCLUDING
///    controller-disabled intermediate nodes so PSI settlement never loses
///    surviving ancestors if an intermediate cgroup is deleted while parked.
fn collect_io_and_psi_chains_to_root(
    origin: &CgroupArc,
) -> Result<(CgroupArcChain, CgroupArcChain), CgroupError> {
    let ancestry = collect_cgroup_ancestry(origin)?;
    if ancestry.len == 0 || ancestry.get(ancestry.len - 1).is_none_or(|n| n.id != 0) {
        return Err(CgroupError::NotFound);
    }
    let mut selected = CgroupArcChain::empty();
    for node in ancestry.iter() {
        if node.id == 0 || node.controllers.contains(CgroupControllers::IO) {
            selected.push(node.clone())?;
        }
    }
    Ok((selected, ancestry))
}

/// Collect the complete IO-controller ancestry chain from `origin` up to root
/// (`id == 0`), failing if the walk does not terminate at root (e.g. an
/// orphaned/deleted ancestor).
fn collect_io_chain_to_root(origin: &CgroupArc) -> Result<CgroupArcChain, CgroupError> {
    collect_io_and_psi_chains_to_root(origin).map(|(io_chain, _)| io_chain)
}

/// Lock all IO throttle containers in `chain` simultaneously in strict
/// **root-to-leaf** ancestry order (`chain.len - 1` down to `0`).
fn lock_io_chain_root_to_leaf(
    chain: &CgroupArcChain,
) -> [Option<spin::MutexGuard<'_, IoThrottleInner>>; CGROUP_CHAIN_CAPACITY] {
    let mut guards: [Option<spin::MutexGuard<'_, IoThrottleInner>>; CGROUP_CHAIN_CAPACITY] =
        core::array::from_fn(|_| None);
    for index in (0..chain.len).rev() {
        if let Some(cg) = chain.get(index) {
            guards[index] = Some(cg.io_throttle.state.lock());
        }
    }
    guards
}

/// Remove any queued byte- or IOPS-waiter turn owned by `waiter_id` across `chain`.
fn clear_io_priority_waiter(chain: &CgroupArcChain, waiter_id: u64) {
    if waiter_id == 0 || chain.len == 0 {
        return;
    }
    let mut guards = lock_io_chain_root_to_leaf(chain);
    for index in (0..chain.len).rev() {
        if let Some(inner) = guards[index].as_deref_mut() {
            inner.aggregate.remove_all_waiters(waiter_id);
            for dev_entry in inner.devices.as_mut_slice().iter_mut() {
                dev_entry.read.remove_all_waiters(waiter_id);
                dev_entry.write.remove_all_waiters(waiter_id);
            }
        }
    }
}

/// Refund byte/IOPS debits along `chain` in canonical root-to-leaf order.
fn refund_io_debits(
    chain: &CgroupArcChain,
    dev: IoDeviceKey,
    op: IoDirection,
    debits: &[IoLevelDebit; CGROUP_CHAIN_CAPACITY],
    refund_bytes: u64,
    refund_iops: u64,
    now_ns: u64,
) {
    if (refund_bytes == 0 && refund_iops == 0) || chain.len == 0 {
        return;
    }
    let any_debit = (0..chain.len).any(|i| {
        (refund_bytes > 0 && (debits[i].byte_debit > 0 || debits[i].dev_byte_debit > 0))
            || (refund_iops > 0 && (debits[i].iops_debit > 0 || debits[i].dev_iops_debit > 0))
    });
    if !any_debit {
        return;
    }
    let mut guards = lock_io_chain_root_to_leaf(chain);
    for index in (0..chain.len).rev() {
        let Some(inner) = guards[index].as_deref_mut() else {
            continue;
        };
        let d = debits[index];
        let b_ref = d.byte_debit.min(refund_bytes);
        if b_ref > 0 {
            inner.aggregate.refund_bytes(b_ref, d.byte_gen, now_ns);
        }
        let i_ref = d.iops_debit.min(refund_iops);
        if i_ref > 0 {
            inner.aggregate.refund_iops(i_ref, d.iops_gen, now_ns);
        }
        if let Some(dev_bucket) = inner.device_bucket_mut(dev, op) {
            let db_ref = d.dev_byte_debit.min(refund_bytes);
            if db_ref > 0 {
                dev_bucket.refund_bytes(db_ref, d.dev_byte_gen, now_ns);
            }
            let di_ref = d.dev_iops_debit.min(refund_iops);
            if di_ref > 0 {
                dev_bucket.refund_iops(di_ref, d.dev_iops_gen, now_ns);
            }
        }
    }
}

/// Update bounded per-device `io.stat` counters on one cgroup node.
///
/// Wildcard (`0:0`) transfers and any device overflowing the 16-entry per-device
/// table (or encountering heap-admission pressure) fold losslessly into the
/// guaranteed `table.overflow` (`0:0`) accumulator.
fn record_device_io_stat(
    cg: &CgroupNode,
    dev: IoDeviceKey,
    rbytes: u64,
    wbytes: u64,
    rios: u64,
    wios: u64,
    dbytes: u64,
    dios: u64,
) {
    let mut table = cg.stats.io_dev_stats.lock();
    if dev != IoDeviceKey::WILDCARD {
        if let Some(entry) = table
            .entries
            .as_mut_slice()
            .iter_mut()
            .find(|e| e.dev == dev)
        {
            entry.rbytes = entry.rbytes.saturating_add(rbytes);
            entry.wbytes = entry.wbytes.saturating_add(wbytes);
            entry.rios = entry.rios.saturating_add(rios);
            entry.wios = entry.wios.saturating_add(wios);
            entry.dbytes = entry.dbytes.saturating_add(dbytes);
            entry.dios = entry.dios.saturating_add(dios);
            return;
        }
        if table.entries.len() < MAX_IO_DEVICE_STATS
            && table
                .entries
                .try_push(IoDeviceStatEntry {
                    dev,
                    rbytes,
                    wbytes,
                    rios,
                    wios,
                    dbytes,
                    dios,
                })
                .is_ok()
        {
            table.entries.as_mut_slice().sort_unstable_by_key(|e| e.dev);
            return;
        }
    }
    // Wildcard, table full, or heap admission declined: fold losslessly into `0:0` overflow.
    table.overflow.rbytes = table.overflow.rbytes.saturating_add(rbytes);
    table.overflow.wbytes = table.overflow.wbytes.saturating_add(wbytes);
    table.overflow.rios = table.overflow.rios.saturating_add(rios);
    table.overflow.wios = table.overflow.wios.saturating_add(wios);
    table.overflow.dbytes = table.overflow.dbytes.saturating_add(dbytes);
    table.overflow.dios = table.overflow.dios.saturating_add(dios);
}

/// Record completed logical I/O statistics along an already-pinned ancestor chain
/// without touching `CGROUP_REGISTRY`.
fn record_io_completion_chain(
    chain: &CgroupArcChain,
    dev: IoDeviceKey,
    bytes: u64,
    op: IoDirection,
) {
    if bytes == 0 {
        return;
    }
    for cgroup in chain.iter() {
        if cgroup.id == 0 || cgroup.controllers.contains(CgroupControllers::IO) {
            match op {
                IoDirection::Read => {
                    cgroup
                        .stats
                        .io_read_bytes
                        .fetch_add(bytes, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                    cgroup.stats.io_read_ios.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                    record_device_io_stat(cgroup, dev, bytes, 0, 1, 0, 0, 0);
                }
                IoDirection::Write => {
                    cgroup
                        .stats
                        .io_write_bytes
                        .fetch_add(bytes, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                    cgroup.stats.io_write_ios.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                    record_device_io_stat(cgroup, dev, 0, bytes, 0, 1, 0, 0);
                }
            }
        }
    }
}

/// Record a completed block discard operation (`dbytes`, `dios`) hierarchically.
pub fn record_io_discard(cgroup_id: CgroupId, dev: IoDeviceKey, bytes: u64) {
    if bytes == 0 {
        return;
    }
    let Some(origin) = lookup_cgroup(cgroup_id) else {
        return;
    };
    let Ok(chain) = collect_io_chain_to_root(&origin) else {
        return;
    };
    for cgroup in chain.iter() {
        if cgroup.id == 0 || cgroup.controllers.contains(CgroupControllers::IO) {
            cgroup
                .stats
                .io_discard_bytes
                .fetch_add(bytes, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
            cgroup.stats.io_discard_ios.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
            record_device_io_stat(cgroup, dev, 0, 0, 0, 0, bytes, 1);
        }
    }
}

/// RAII cgroup I/O charge lease holding strong references to the exact pinned
/// ancestor chain and per-level debits from admission through completion.
///
/// - Call [`IoChargeLease::finish`] after the backing transfer completes to
///   record `io.stat` and refund any unused prefix (e.g. short read/write or EOF).
/// - Dropping the lease without calling `finish()` (e.g. pre-submission validation
///   failure or early `Err(...)`) automatically refunds all charged bytes and IOPS
///   across every debited ancestor level.
///
/// # Lock Discipline
/// Always drop or settle `IoChargeLease` OUTSIDE OFD/filesystem/device/page-cache
/// locks so refunding acquires only `io_throttle.state` locks.
pub struct IoChargeLease {
    origin_id: CgroupId,
    dev: IoDeviceKey,
    chain: CgroupArcChain,
    debits: [IoLevelDebit; CGROUP_CHAIN_CAPACITY],
    reserved_bytes: u64,
    op: IoDirection,
    settled: bool,
}

impl IoChargeLease {
    /// Authoritative origin cgroup ID admitted by this lease (preserved even if
    /// the origin cgroup itself does not have `CgroupControllers::IO` enabled,
    /// e.g. for charging subsequent page-cache memory to the post-migration cgroup).
    #[inline]
    pub fn origin_cgroup_id(&self) -> CgroupId {
        self.origin_id
    }

    /// Device key admitted by this lease (used to match inner VFS scopes).
    #[inline]
    pub fn dev(&self) -> IoDeviceKey {
        self.dev
    }

    /// Number of bytes reserved by this lease.
    #[inline]
    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    /// Shared settlement implementation used by both production `finish()` and
    /// deterministic clock-controlled tests.
    fn finish_at_ns(&mut self, actual_bytes: u64, now_ns: u64) {
        if self.settled {
            return;
        }
        self.settled = true;
        if actual_bytes < self.reserved_bytes {
            let unused_bytes = self.reserved_bytes - actual_bytes;
            let refund_iops = if actual_bytes == 0 { 1 } else { 0 };
            refund_io_debits(
                &self.chain,
                self.dev,
                self.op,
                &self.debits,
                unused_bytes,
                refund_iops,
                now_ns,
            );
        }
        if actual_bytes > 0 {
            record_io_completion_chain(&self.chain, self.dev, actual_bytes, self.op);
        }
    }

    /// Shared cancellation implementation used by both production `Drop` /
    /// post-admission migration rollback and deterministic tests.
    fn cancel_at_ns(&mut self, now_ns: u64) {
        if self.settled {
            return;
        }
        self.settled = true;
        refund_io_debits(
            &self.chain,
            self.dev,
            self.op,
            &self.debits,
            self.reserved_bytes,
            1,
            now_ns,
        );
    }

    /// Settle this lease with the actual number of bytes transferred by the
    /// backing I/O operation (recording `io.stat` and refunding any unused prefix).
    pub fn finish(mut self, actual_bytes: u64) {
        self.finish_at_ns(actual_bytes, io_throttle_now_ns());
    }

    /// Explicitly cancel this lease before submission, refunding all debits.
    pub fn cancel(self) {
        drop(self);
    }

    #[cfg(test)]
    fn finish_at(mut self, actual_bytes: u64, now_ns: u64) {
        self.finish_at_ns(actual_bytes, now_ns);
    }

    #[cfg(test)]
    fn cancel_at(mut self, now_ns: u64) {
        self.cancel_at_ns(now_ns);
    }
}

impl Drop for IoChargeLease {
    fn drop(&mut self) {
        self.cancel_at_ns(io_throttle_now_ns());
    }
}

/// Transactional single-shot hierarchical `io.max` charge for an explicit device.
pub fn charge_io_for_device(
    cgroup_id: CgroupId,
    dev: IoDeviceKey,
    bytes: u64,
    op: IoDirection,
    now_ns: u64,
) -> IoThrottleStatus {
    if bytes == 0 {
        return IoThrottleStatus::Allowed;
    }

    let Some(origin) = lookup_cgroup(cgroup_id) else {
        return IoThrottleStatus::Unlimited;
    };
    let Ok(chain) = collect_io_chain_to_root(&origin) else {
        return IoThrottleStatus::Throttled(u64::MAX);
    };

    let mut guards = lock_io_chain_root_to_leaf(&chain);
    let mut any_limited = false;
    let mut overall_throttle_until: u64 = 0;

    let check_bucket = |bucket: &mut IoBucketState,
                        any_lim: &mut bool,
                        until: &mut u64|
     -> Result<(), IoThrottleStatus> {
        bucket.refill(now_ns);
        if let Some(bps) = bucket.bps.filter(|&v| v > 0) {
            *any_lim = true;
            if bytes > IoBucketState::byte_burst_cap(bps) {
                return Err(IoThrottleStatus::NeedsReservation);
            }
            if bucket.has_waiters() {
                let w = bucket.byte_wait_until(bps, bucket.byte_tokens.saturating_add(1), now_ns);
                *until = (*until).max(w.max(now_ns.saturating_add(1_000)));
            } else if bucket.byte_tokens < bytes {
                *until = (*until).max(bucket.byte_wait_until(bps, bytes, now_ns));
            }
        }
        if let Some(iops) = bucket.iops.filter(|&v| v > 0) {
            *any_lim = true;
            if bucket.has_iops_waiters() {
                let w = bucket.iops_wait_until(iops, now_ns);
                *until = (*until).max(w.max(now_ns.saturating_add(1_000)));
            } else if bucket.iops_tokens == 0 {
                *until = (*until).max(bucket.iops_wait_until(iops, now_ns));
            }
        }
        Ok(())
    };

    for index in (0..chain.len).rev() {
        let Some(inner) = guards[index].as_deref_mut() else {
            continue;
        };
        let (agg, dev_b) = inner.both_buckets_mut(dev, op);
        if let Err(status) = check_bucket(agg, &mut any_limited, &mut overall_throttle_until) {
            return status;
        }
        if let Some(db) = dev_b {
            if let Err(status) = check_bucket(db, &mut any_limited, &mut overall_throttle_until) {
                return status;
            }
        }
    }

    if !any_limited {
        return IoThrottleStatus::Unlimited;
    }
    if overall_throttle_until != 0 {
        return IoThrottleStatus::Throttled(overall_throttle_until);
    }

    // All levels satisfied under their simultaneous locks: commit atomically.
    for index in (0..chain.len).rev() {
        let Some(inner) = guards[index].as_deref_mut() else {
            continue;
        };
        let (agg, dev_b) = inner.both_buckets_mut(dev, op);
        if agg.bps.is_some_and(|v| v > 0) {
            agg.byte_tokens = agg.byte_tokens.saturating_sub(bytes);
        }
        if agg.iops.is_some_and(|v| v > 0) {
            agg.iops_tokens = agg.iops_tokens.saturating_sub(1);
        }
        if let Some(db) = dev_b {
            if db.bps.is_some_and(|v| v > 0) {
                db.byte_tokens = db.byte_tokens.saturating_sub(bytes);
            }
            if db.iops.is_some_and(|v| v > 0) {
                db.iops_tokens = db.iops_tokens.saturating_sub(1);
            }
        }
    }

    IoThrottleStatus::Allowed
}

/// Transactional single-shot hierarchical `io.max` charge (wildcard/aggregate device).
pub fn charge_io(
    cgroup_id: CgroupId,
    bytes: u64,
    op: IoDirection,
    now_ns: u64,
) -> IoThrottleStatus {
    charge_io_for_device(cgroup_id, IoDeviceKey::WILDCARD, bytes, op, now_ns)
}

/// Opportunistic nonblocking admission for speculative I/O (e.g. adaptive
/// readahead) or non-sleeping contexts (e.g. nested demand faults under OFD lock):
/// returns `Some(IoChargeLease)` only if tokens are immediately available across
/// the entire ancestor chain without sleeping.
pub fn try_acquire_io_lease_nonblocking_for_device(
    cgroup_id: CgroupId,
    dev: IoDeviceKey,
    bytes: u64,
    op: IoDirection,
) -> Option<IoChargeLease> {
    if bytes == 0 {
        return None;
    }
    let origin = lookup_cgroup(cgroup_id)?;
    let chain = collect_io_chain_to_root(&origin).ok()?;
    let now_ns = io_throttle_now_ns();
    let mut guards = lock_io_chain_root_to_leaf(&chain);
    let mut debits = [IoLevelDebit::default(); CGROUP_CHAIN_CAPACITY];

    let bucket_ready = |bucket: &mut IoBucketState| -> bool {
        bucket.refill(now_ns);
        if let Some(bps) = bucket.bps.filter(|&v| v > 0) {
            if bytes > IoBucketState::byte_burst_cap(bps)
                || bucket.has_waiters()
                || bucket.byte_tokens < bytes
            {
                return false;
            }
        }
        if bucket.iops.is_some_and(|v| v > 0)
            && (bucket.has_iops_waiters() || bucket.iops_tokens == 0)
        {
            return false;
        }
        true
    };

    for index in (0..chain.len).rev() {
        let inner = guards[index].as_deref_mut()?;
        let (agg, dev_b) = inner.both_buckets_mut(dev, op);
        if !bucket_ready(agg) {
            return None;
        }
        if let Some(db) = dev_b {
            if !bucket_ready(db) {
                return None;
            }
        }
    }

    for index in (0..chain.len).rev() {
        let Some(inner) = guards[index].as_deref_mut() else {
            continue;
        };
        let (agg, dev_b) = inner.both_buckets_mut(dev, op);
        if agg.bps.is_some_and(|v| v > 0) {
            agg.byte_tokens = agg.byte_tokens.saturating_sub(bytes);
            debits[index].byte_debit = bytes;
            debits[index].byte_gen = agg.byte_gen;
        }
        if agg.iops.is_some_and(|v| v > 0) {
            agg.iops_tokens = agg.iops_tokens.saturating_sub(1);
            debits[index].iops_debit = 1;
            debits[index].iops_gen = agg.iops_gen;
        }
        if let Some(db) = dev_b {
            if db.bps.is_some_and(|v| v > 0) {
                db.byte_tokens = db.byte_tokens.saturating_sub(bytes);
                debits[index].dev_byte_debit = bytes;
                debits[index].dev_byte_gen = db.byte_gen;
            }
            if db.iops.is_some_and(|v| v > 0) {
                db.iops_tokens = db.iops_tokens.saturating_sub(1);
                debits[index].dev_iops_debit = 1;
                debits[index].dev_iops_gen = db.iops_gen;
            }
        }
    }
    drop(guards);

    Some(IoChargeLease {
        origin_id: origin.id,
        dev,
        chain,
        debits,
        reserved_bytes: bytes,
        op,
        settled: false,
    })
}

/// Opportunistic nonblocking admission (wildcard/aggregate device).
pub fn try_acquire_io_lease_nonblocking(
    cgroup_id: CgroupId,
    bytes: u64,
    op: IoDirection,
) -> Option<IoChargeLease> {
    try_acquire_io_lease_nonblocking_for_device(cgroup_id, IoDeviceKey::WILDCARD, bytes, op)
}

#[inline]
fn io_throttle_now_ns() -> u64 {
    crate::time::monotonic_ns()
}

#[inline]
fn io_throttle_fatal_signal_pending() -> bool {
    crate::process::current_pid().is_some_and(|pid| {
        crate::process::wait_should_abort(pid) || crate::signal::has_pending_sigkill(pid)
    })
}

#[inline]
#[cfg(not(test))]
fn io_throttle_sleep_should_wake(allow_ptrace_stop: bool) -> bool {
    if io_throttle_fatal_signal_pending() {
        return true;
    }
    if !allow_ptrace_stop {
        return false;
    }
    crate::process::current_pid().is_some_and(|pid| {
        crate::process::with_process_ref(pid, |proc_arc| {
            proc_arc.lock().has_pending_ptrace_wakeup()
        })
        .unwrap_or(false)
    })
}

/// RAII sleep-state guard ensuring `sleep_until_tick` and `sleep_killable` are
/// always cleared on every exit path from `sleep_io_throttle_until`.
#[cfg(not(test))]
struct IoSleepStateGuard {
    pid: Option<crate::process::ProcessId>,
    armed_tick: bool,
}

#[cfg(not(test))]
impl IoSleepStateGuard {
    fn new(pid: Option<crate::process::ProcessId>, allow_ptrace_stop: bool) -> Self {
        if let Some(p) = pid {
            let _ = crate::process::with_process_ref(p, |proc_arc| {
                proc_arc
                    .lock()
                    .set_sleep_killable_with_ptrace(allow_ptrace_stop);
            });
        }
        Self {
            pid,
            armed_tick: false,
        }
    }

    fn arm_tick(&mut self, wake_tick: u64) {
        if let Some(p) = self.pid {
            let now_tick = crate::get_ticks();
            let _ = crate::process::with_process_ref(p, |proc_arc| {
                proc_arc
                    .lock()
                    .set_sleep_until_tick_locked(wake_tick, now_tick);
            });
            crate::process::note_sleep_wake_tick(cpu_local::current_cpu_id(), wake_tick);
            self.armed_tick = true;
        }
    }
}

#[cfg(not(test))]
impl Drop for IoSleepStateGuard {
    fn drop(&mut self) {
        if let Some(p) = self.pid {
            let now_tick = crate::get_ticks();
            let _ = crate::process::with_process_ref(p, |proc_arc| {
                let mut proc = proc_arc.lock();
                if self.armed_tick {
                    proc.clear_sleep_deadlines_locked(now_tick);
                }
                proc.set_sleep_killable(false);
                if !proc.is_sleep_armed() && proc.eevdf.exec_start_ns == 0 {
                    proc.eevdf.exec_start_ns = crate::time::monotonic_ns();
                }
            });
        }
    }
}

fn sleep_io_throttle_until(until_ns: u64, _now_ns: u64, allow_ptrace_stop: bool) {
    #[cfg(not(test))]
    {
        // Defensive caller precondition: never arm sleep or execute `hlt` when
        // interrupts are disabled, preemption is disabled, or in non-task/terminal state.
        if !crate::process::current_task_can_sleep_for_io() {
            return;
        }
        let now_mono = crate::time::monotonic_ns();
        if until_ns <= now_mono {
            return;
        }
        let wait_ns = until_ns
            .saturating_sub(now_mono)
            .clamp(1_000, MAX_IO_THROTTLE_SLEEP_NS);
        let deadline_mono = now_mono.saturating_add(wait_ns);
        let pid = crate::process::current_pid();

        // Declare `sleep_guard` before `hr_guard` so `hr_guard` drops (disarms
        // hrtimer and clears `sleep_until_ns`) BEFORE `sleep_guard` clears
        // `sleep_killable` and `sleep_until_tick`.
        let mut sleep_guard = IoSleepStateGuard::new(pid, allow_ptrace_stop);
        let mut hr_guard = crate::hrtimer::HrTimerSleepGuard::new(pid);
        let slack_ns = (wait_ns / 10).min(crate::hrtimer::DEFAULT_TIMER_SLACK_NS);
        let hr_armed = if crate::hrtimer::is_highres_active() {
            hr_guard.ensure_armed_before_yield(deadline_mono, slack_ns)
        } else {
            false
        };
        if !hr_armed {
            let rem_ticks = (wait_ns / 1_000_000)
                .saturating_add(u64::from(wait_ns % 1_000_000 != 0))
                .max(1);
            let wake_tick = crate::time::get_ticks().saturating_add(rem_ticks);
            sleep_guard.arm_tick(wake_tick);
        }

        // Re-check fatal signals and pending ptrace delivery AFTER publishing
        // sleep deadlines/killable mode so neither SIGKILL nor a traced signal
        // arriving just before arming is ever lost until slice expiry.
        if io_throttle_sleep_should_wake(allow_ptrace_stop) {
            return;
        }

        crate::scheduler_hook::force_reschedule();

        if crate::time::monotonic_ns() < deadline_mono
            && !io_throttle_sleep_should_wake(allow_ptrace_stop)
        {
            if crate::hrtimer::is_highres_active() {
                x86_64::instructions::interrupts::disable();
                // Inside IRQ-disabled window: NEVER acquire blocking locks.
                // On lock contention (`None`), restore IRQs and return to retry.
                let clear_to_halt = crate::time::monotonic_ns() < deadline_mono
                    && crate::process::try_current_io_fatal_pending() == Some(false);
                if clear_to_halt {
                    hr_guard.ensure_armed_on_current_cpu_irq_disabled(deadline_mono, slack_ns);
                    unsafe {
                        core::arch::asm!("sti", "hlt", options(nomem, nostack, preserves_flags));
                    }
                } else {
                    x86_64::instructions::interrupts::enable();
                }
            } else {
                x86_64::instructions::interrupts::disable();
                let clear_to_halt = crate::time::monotonic_ns() < deadline_mono
                    && crate::process::try_current_io_fatal_pending() == Some(false);
                if clear_to_halt {
                    unsafe {
                        core::arch::asm!("sti", "hlt", options(nomem, nostack, preserves_flags));
                    }
                } else {
                    x86_64::instructions::interrupts::enable();
                }
            }
        }
        drop(hr_guard);
        drop(sleep_guard);
    }
    #[cfg(test)]
    {
        let _ = (until_ns, allow_ptrace_stop);
        crate::scheduler_hook::force_reschedule();
    }
}

/// Per-request throttle-event deduplication set: stores up to 33 distinct
/// blocking `CgroupId`s inline without heap allocation and spills up to
/// `MAX_IO_THROTTLE_DEDUP_OVERFLOW` (64) additional migrated cgroup IDs into a
/// bounded heap-admitted `AdmittedVec<CgroupId>` (97 distinct cgroups total per
/// request). Beyond the per-request cap or under heap-admission OOM, fails
/// closed (omits extra increments rather than evicting history and double-counting).
/// All mutations run strictly OUTSIDE the hierarchical bucket lock chain.
const MAX_IO_THROTTLE_DEDUP_OVERFLOW: usize = 64;

struct IoThrottleDedupSet {
    inline: [CgroupId; CGROUP_CHAIN_CAPACITY],
    inline_len: usize,
    overflow: AdmittedVec<CgroupId>,
}

impl IoThrottleDedupSet {
    const fn new() -> Self {
        Self {
            inline: [0; CGROUP_CHAIN_CAPACITY],
            inline_len: 0,
            overflow: AdmittedVec::new(HeapClass::Cgroup),
        }
    }

    fn mark_seen(&mut self, id: CgroupId) -> bool {
        let len = self.inline_len.min(CGROUP_CHAIN_CAPACITY);
        if self.inline[..len].contains(&id) || self.overflow.as_slice().contains(&id) {
            return false;
        }
        if len < CGROUP_CHAIN_CAPACITY {
            self.inline[len] = id;
            self.inline_len = len + 1;
        } else if self.overflow.len() >= MAX_IO_THROTTLE_DEDUP_OVERFLOW
            || self.overflow.try_push(id).is_err()
        {
            // Fail closed at per-request cap or under OOM rather than evicting
            // history and double-counting an already-counted cgroup.
            return false;
        }
        true
    }

    fn note_unique(&mut self, cg: &CgroupNode) {
        if self.mark_seen(cg.id) {
            // lint-fetch-add: allow (statistics counter)
            cg.stats.io_throttle_events.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Fixed-size per-frame table marking tasks currently holding a sleepable OFD
/// position lock (`FileHandle::read_with_commit` / `read_uninit_with_commit`) so
/// any nested demand-paging `io.max` admission NEVER sleeps while holding the
/// OFD lock. Each nested [`NonBlockingIoThrottleGuard`] owns an isolated frame
/// slot keyed by monotonic `frame_id` so nested guards never clobber outer
/// deferred state.
const MAX_NONBLOCK_IO_THROTTLE_SCOPES: usize = 128;
static NEXT_NONBLOCK_IO_SCOPE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy)]
struct NonBlockIoScopeSlot {
    frame_id: u64,
    pid: crate::process::ProcessId,
    hit_would_block: bool,
    wait_until_ns: u64,
    deferred_va: usize,
    deferred_len: usize,
    deferred_write: bool,
    /// Optional remote target `(pid, generation, mm_exec_gen)` when a remote
    /// copy (e.g. `io-wq` worker copying into its owner's address space)
    /// deferred an ELF demand fault under a non-blocking guard.
    deferred_target_pid: usize,
    deferred_target_gen: u64,
    deferred_target_exec_gen: u64,
}
impl NonBlockIoScopeSlot {
    const fn empty() -> Self {
        Self {
            frame_id: 0,
            pid: 0,
            hit_would_block: false,
            wait_until_ns: 0,
            deferred_va: 0,
            deferred_len: 0,
            deferred_write: false,
            deferred_target_pid: 0,
            deferred_target_gen: 0,
            deferred_target_exec_gen: 0,
        }
    }
}
static NONBLOCK_IO_THROTTLE_ACTIVE: AtomicU32 = AtomicU32::new(0);
static NONBLOCK_IO_THROTTLE_SCOPES: Mutex<[NonBlockIoScopeSlot; MAX_NONBLOCK_IO_THROTTLE_SCOPES]> =
    Mutex::new([NonBlockIoScopeSlot::empty(); MAX_NONBLOCK_IO_THROTTLE_SCOPES]);

/// Deferred nested demand-fault throttle state captured while a
/// [`NonBlockingIoThrottleGuard`] prevented sleeping under an OFD lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeferredNestedIoThrottle {
    pub wait_until_ns: u64,
    pub user_range: Option<(usize, usize, bool)>,
    pub target: Option<(usize, u64, u64)>,
}

/// Returns `true` when the current task must NOT enter blocking `io.max` sleep
/// (e.g. while holding a sleepable OFD position lock across `copyout`).
#[inline]
pub fn in_nonblocking_io_throttle_scope() -> bool {
    if NONBLOCK_IO_THROTTLE_ACTIVE.load(Ordering::Acquire) == 0 {
        return false;
    }
    let Some(pid) = crate::process::io_task_slot_pid() else {
        return false;
    };
    let table = NONBLOCK_IO_THROTTLE_SCOPES.lock();
    table.iter().any(|s| s.frame_id != 0 && s.pid == pid)
}

/// Returns `true` when the current task's innermost active
/// [`NonBlockingIoThrottleGuard`] has recorded a deferred `io.max` throttle.
#[inline]
pub fn has_deferred_nonblocking_io_throttle() -> bool {
    if NONBLOCK_IO_THROTTLE_ACTIVE.load(Ordering::Acquire) == 0 {
        return false;
    }
    let Some(pid) = crate::process::io_task_slot_pid() else {
        return false;
    };
    let table = NONBLOCK_IO_THROTTLE_SCOPES.lock();
    table
        .iter()
        .filter(|s| s.frame_id != 0 && s.pid == pid)
        .max_by_key(|s| s.frame_id)
        .is_some_and(|s| s.hit_would_block)
}

/// Record that a nested demand-fault `io.max` admission hit throttling inside
/// a [`NonBlockingIoThrottleGuard`] and deferred sleeping until `wait_until_ns`.
pub fn note_nonblocking_io_throttle_deferred(wait_until_ns: u64) {
    if NONBLOCK_IO_THROTTLE_ACTIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let Some(pid) = crate::process::io_task_slot_pid() else {
        return;
    };
    let mut table = NONBLOCK_IO_THROTTLE_SCOPES.lock();
    if let Some(slot) = table
        .iter_mut()
        .filter(|s| s.frame_id != 0 && s.pid == pid)
        .max_by_key(|s| s.frame_id)
    {
        slot.hit_would_block = true;
        slot.wait_until_ns = slot.wait_until_ns.max(wait_until_ns);
    }
}

/// Record the user virtual address range whose demand fault was deferred inside
/// a [`NonBlockingIoThrottleGuard`] so the outer caller can prefault it after
/// dropping its OFD position lock.
pub fn note_nonblocking_io_throttle_user_range(va: usize, len: usize, write: bool) {
    note_nonblocking_io_throttle_remote_user_range_opt(None, va, len, write);
}

/// Record a remote target process's `(target_pid, target_gen, target_exec_gen)`
/// and virtual address range whose demand fault was deferred inside a
/// [`NonBlockingIoThrottleGuard`] (e.g. `io-wq` worker copying into its owner's
/// address space) so the outer caller prefaults the exact generation- and
/// `mm_exec_gen`-pinned target address space.
pub fn note_nonblocking_io_throttle_remote_user_range(
    target_pid: usize,
    target_gen: u64,
    target_exec_gen: u64,
    va: usize,
    len: usize,
    write: bool,
) {
    note_nonblocking_io_throttle_remote_user_range_opt(
        Some((target_pid, target_gen, target_exec_gen)),
        va,
        len,
        write,
    );
}

fn note_nonblocking_io_throttle_remote_user_range_opt(
    target: Option<(usize, u64, u64)>,
    va: usize,
    len: usize,
    write: bool,
) {
    if NONBLOCK_IO_THROTTLE_ACTIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let Some(pid) = crate::process::io_task_slot_pid() else {
        return;
    };
    let mut table = NONBLOCK_IO_THROTTLE_SCOPES.lock();
    if let Some(slot) = table
        .iter_mut()
        .filter(|s| s.frame_id != 0 && s.pid == pid)
        .max_by_key(|s| s.frame_id)
    {
        if slot.hit_would_block {
            slot.deferred_va = va;
            slot.deferred_len = len;
            slot.deferred_write = write;
            if let Some((tpid, tgen, texec)) = target {
                slot.deferred_target_pid = tpid;
                slot.deferred_target_gen = tgen;
                slot.deferred_target_exec_gen = texec;
            } else {
                slot.deferred_target_pid = 0;
                slot.deferred_target_gen = 0;
                slot.deferred_target_exec_gen = 0;
            }
        }
    }
}

/// Sleep killably for one throttle window outside any VFS/OFD lock (used after
/// releasing an OFD position lock when a nested demand fault deferred throttling).
/// Returns `Ok(())` after the wait slice or `Err(IoThrottleStatus::Interrupted)`
/// if a fatal signal became pending.
pub fn sleep_deferred_io_throttle_outside_locks(
    wait_until_ns: u64,
) -> Result<(), IoThrottleStatus> {
    if io_throttle_fatal_signal_pending() {
        return Err(IoThrottleStatus::Interrupted);
    }
    let now_ns = io_throttle_now_ns();
    if wait_until_ns <= now_ns {
        return Ok(());
    }
    if !crate::process::current_task_can_sleep_for_io() {
        return Err(IoThrottleStatus::WouldBlock);
    }
    sleep_io_throttle_until(wait_until_ns, now_ns, true);
    if io_throttle_fatal_signal_pending() {
        return Err(IoThrottleStatus::Interrupted);
    }
    Ok(())
}

/// RAII guard preventing nested demand-paging `io.max` throttling from sleeping
/// while the caller holds an OFD position lock.
pub struct NonBlockingIoThrottleGuard {
    frame_id: u64,
}

impl NonBlockingIoThrottleGuard {
    pub fn try_enter() -> Result<Self, crate::syscall::SyscallError> {
        let pid = crate::process::io_task_slot_pid().ok_or(crate::syscall::SyscallError::ESRCH)?;
        let frame_id = NEXT_NONBLOCK_IO_SCOPE_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                cur.checked_add(1)
            })
            .map_err(|_| crate::syscall::SyscallError::EAGAIN)?;
        let mut table = NONBLOCK_IO_THROTTLE_SCOPES.lock();
        for slot in table.iter_mut() {
            if slot.frame_id == 0 {
                *slot = NonBlockIoScopeSlot {
                    frame_id,
                    pid,
                    hit_would_block: false,
                    wait_until_ns: 0,
                    deferred_va: 0,
                    deferred_len: 0,
                    deferred_write: false,
                    deferred_target_pid: 0,
                    deferred_target_gen: 0,
                    deferred_target_exec_gen: 0,
                };
                // lint-fetch-add: allow (bounded active scope count <= MAX_NONBLOCK_IO_THROTTLE_SCOPES)
                NONBLOCK_IO_THROTTLE_ACTIVE.fetch_add(1, Ordering::AcqRel);
                return Ok(Self { frame_id });
            }
        }
        Err(crate::syscall::SyscallError::EAGAIN)
    }

    pub fn take_deferred(&self) -> Option<DeferredNestedIoThrottle> {
        let mut table = NONBLOCK_IO_THROTTLE_SCOPES.lock();
        for slot in table.iter_mut() {
            if slot.frame_id == self.frame_id {
                if !slot.hit_would_block {
                    return None;
                }
                let out = DeferredNestedIoThrottle {
                    wait_until_ns: slot.wait_until_ns,
                    user_range: if slot.deferred_len > 0 {
                        Some((slot.deferred_va, slot.deferred_len, slot.deferred_write))
                    } else {
                        None
                    },
                    target: if slot.deferred_target_pid != 0 {
                        Some((
                            slot.deferred_target_pid,
                            slot.deferred_target_gen,
                            slot.deferred_target_exec_gen,
                        ))
                    } else {
                        None
                    },
                };
                slot.hit_would_block = false;
                slot.wait_until_ns = 0;
                slot.deferred_va = 0;
                slot.deferred_len = 0;
                slot.deferred_write = false;
                slot.deferred_target_pid = 0;
                slot.deferred_target_gen = 0;
                slot.deferred_target_exec_gen = 0;
                return Some(out);
            }
        }
        None
    }
}

impl Drop for NonBlockingIoThrottleGuard {
    fn drop(&mut self) {
        let mut table = NONBLOCK_IO_THROTTLE_SCOPES.lock();
        for slot in table.iter_mut() {
            if slot.frame_id == self.frame_id {
                *slot = NonBlockIoScopeSlot::empty();
                NONBLOCK_IO_THROTTLE_ACTIVE.fetch_sub(1, Ordering::AcqRel);
                break;
            }
        }
    }
}

/// Fixed-size per-frame table marking tasks executing an already-admitted
/// `IoChargeLease` (e.g. `io_uring` `io-wq` workers after non-blocking parked
/// admission) so inner VFS `cgroup_io_begin()` neither double-charges nor
/// sleeps synchronously on a shared worker thread.
///
/// Each guard owns a unique monotonic `frame_id` so nested or out-of-order
/// drops never overwrite an active inner frame's device or mismatch state.
const MAX_PRE_ADMITTED_IO_SCOPES: usize = 128;
static NEXT_PRE_ADMITTED_IO_SCOPE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy)]
struct PreAdmittedScopeSlot {
    frame_id: u64,
    pid: crate::process::ProcessId,
    suspend: u32,
    dev: Option<IoDeviceKey>,
    mismatched: bool,
}
impl PreAdmittedScopeSlot {
    const fn empty() -> Self {
        Self {
            frame_id: 0,
            pid: 0,
            suspend: 0,
            dev: None,
            mismatched: false,
        }
    }
}
static PRE_ADMITTED_IO_ACTIVE: AtomicU32 = AtomicU32::new(0);
static PRE_ADMITTED_IO_SCOPES: Mutex<[PreAdmittedScopeSlot; MAX_PRE_ADMITTED_IO_SCOPES]> =
    Mutex::new([PreAdmittedScopeSlot::empty(); MAX_PRE_ADMITTED_IO_SCOPES]);

/// Returns `true` when the current task's innermost active
/// [`PreAdmittedIoScopeGuard`] is unsuspended and its outer `IoChargeLease`
/// covers `dev`. If the innermost active scope targets a different device
/// (e.g. overlay copy-up switched backing devices), marks `mismatched = true`
/// on that frame and returns `false` so the inner VFS acquires a real lease
/// on `dev` and the outer caller refunds its stale lease.
#[inline]
pub fn has_pre_admitted_io_scope_for_device(dev: IoDeviceKey) -> bool {
    if PRE_ADMITTED_IO_ACTIVE.load(Ordering::Acquire) == 0 {
        return false;
    }
    let Some(pid) = crate::process::io_task_slot_pid() else {
        return false;
    };
    let mut table = PRE_ADMITTED_IO_SCOPES.lock();
    let Some(slot) = table
        .iter_mut()
        .filter(|s| s.frame_id != 0 && s.pid == pid)
        .max_by_key(|s| s.frame_id)
    else {
        return false;
    };
    if slot.suspend != 0 {
        return false;
    }
    if slot.dev.map_or(true, |scope_dev| scope_dev == dev) {
        return true;
    }
    slot.mismatched = true;
    false
}

/// Record that an inner VFS op executed against an unthrottled backing (e.g.
/// overlayfs disk-to-RAM copy-up) while an outer device-scoped
/// [`PreAdmittedIoScopeGuard`] was active, marking the innermost active frame
/// mismatched so the stale outer disk lease is refunded rather than charged.
#[inline]
pub fn note_pre_admitted_io_unthrottled() {
    if PRE_ADMITTED_IO_ACTIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let Some(pid) = crate::process::io_task_slot_pid() else {
        return;
    };
    let mut table = PRE_ADMITTED_IO_SCOPES.lock();
    if let Some(slot) = table
        .iter_mut()
        .filter(|s| s.frame_id != 0 && s.pid == pid)
        .max_by_key(|s| s.frame_id)
    {
        if slot.suspend == 0 && slot.dev.is_some() {
            slot.mismatched = true;
        }
    }
}

/// Returns `true` when the current task is executing inside an unsuspended
/// [`PreAdmittedIoScopeGuard`] (any device).
#[inline]
pub fn has_pre_admitted_io_scope() -> bool {
    if PRE_ADMITTED_IO_ACTIVE.load(Ordering::Acquire) == 0 {
        return false;
    }
    let Some(pid) = crate::process::io_task_slot_pid() else {
        return false;
    };
    let table = PRE_ADMITTED_IO_SCOPES.lock();
    table
        .iter()
        .filter(|s| s.frame_id != 0 && s.pid == pid)
        .max_by_key(|s| s.frame_id)
        .is_some_and(|s| s.suspend == 0)
}

/// RAII guard temporarily suspending the current task's innermost active
/// [`PreAdmittedIoScopeGuard`] during user-buffer `copyout` so demand-paging
/// faults into mmap'd user buffers are charged against `io.max` rather than
/// masked by the outer file's pre-admitted lease.
pub struct SuspendPreAdmittedIoGuard {
    frame_id: u64,
}

impl SuspendPreAdmittedIoGuard {
    pub fn enter() -> Option<Self> {
        if PRE_ADMITTED_IO_ACTIVE.load(Ordering::Acquire) == 0 {
            return None;
        }
        let pid = crate::process::io_task_slot_pid()?;
        let mut table = PRE_ADMITTED_IO_SCOPES.lock();
        let slot = table
            .iter_mut()
            .filter(|s| s.frame_id != 0 && s.pid == pid)
            .max_by_key(|s| s.frame_id)?;
        slot.suspend = slot.suspend.checked_add(1)?;
        Some(Self {
            frame_id: slot.frame_id,
        })
    }
}

impl Drop for SuspendPreAdmittedIoGuard {
    fn drop(&mut self) {
        let mut table = PRE_ADMITTED_IO_SCOPES.lock();
        for slot in table.iter_mut() {
            if slot.frame_id == self.frame_id {
                slot.suspend = slot.suspend.saturating_sub(1);
                break;
            }
        }
    }
}

/// Nestable, frame-ID-isolated RAII guard suppressing inner `cgroup_io_begin()`
/// throttling on the current task while an outer pre-admitted [`IoChargeLease`]
/// governs the VFS op.
pub struct PreAdmittedIoScopeGuard {
    frame_id: u64,
}

impl PreAdmittedIoScopeGuard {
    pub fn try_enter() -> Result<Self, crate::syscall::SyscallError> {
        Self::try_enter_inner(None)
    }

    pub fn try_enter_for_device(dev: IoDeviceKey) -> Result<Self, crate::syscall::SyscallError> {
        Self::try_enter_inner(Some(dev))
    }

    /// Returns `true` if an inner `cgroup_io_begin*` observed a different backing
    /// device or an unthrottled backing instead of this scope's admitted `dev`
    /// (e.g. concurrent overlay copy-up), meaning the stale outer lease must
    /// not be charged for that operation.
    pub fn was_mismatched(&self) -> bool {
        let table = PRE_ADMITTED_IO_SCOPES.lock();
        table
            .iter()
            .any(|s| s.frame_id == self.frame_id && s.mismatched)
    }

    fn try_enter_inner(dev: Option<IoDeviceKey>) -> Result<Self, crate::syscall::SyscallError> {
        let pid = crate::process::io_task_slot_pid().ok_or(crate::syscall::SyscallError::ESRCH)?;
        let frame_id = NEXT_PRE_ADMITTED_IO_SCOPE_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                cur.checked_add(1)
            })
            .map_err(|_| crate::syscall::SyscallError::EAGAIN)?;
        let mut table = PRE_ADMITTED_IO_SCOPES.lock();
        for slot in table.iter_mut() {
            if slot.frame_id == 0 {
                *slot = PreAdmittedScopeSlot {
                    frame_id,
                    pid,
                    suspend: 0,
                    dev,
                    mismatched: false,
                };
                // lint-fetch-add: allow (bounded active scope count <= MAX_PRE_ADMITTED_IO_SCOPES)
                PRE_ADMITTED_IO_ACTIVE.fetch_add(1, Ordering::AcqRel);
                return Ok(Self { frame_id });
            }
        }
        Err(crate::syscall::SyscallError::EAGAIN)
    }
}

impl Drop for PreAdmittedIoScopeGuard {
    fn drop(&mut self) {
        let mut table = PRE_ADMITTED_IO_SCOPES.lock();
        for slot in table.iter_mut() {
            if slot.frame_id == self.frame_id {
                *slot = PreAdmittedScopeSlot::empty();
                PRE_ADMITTED_IO_ACTIVE.fetch_sub(1, Ordering::AcqRel);
                break;
            }
        }
    }
}

/// Active partial byte reservation held across throttle sleeps or async parks;
/// automatically refunds any already-reserved bytes and releases any waiter turn on drop.
struct PartialIoReservation {
    origin_id: CgroupId,
    dev: IoDeviceKey,
    op: IoDirection,
    /// Complete pinned ancestry from `origin` up to root (including controller-
    /// disabled intermediate nodes) so PSI settlement never loses surviving
    /// ancestors if an intermediate cgroup is deleted while parked.
    psi_ancestry: CgroupArcChain,
    chain: CgroupArcChain,
    debits: [IoLevelDebit; CGROUP_CHAIN_CAPACITY],
    /// Snapshot of every participating level's `(agg_byte_gen, dev_byte_gen)`
    /// (including unlimited ancestors) captured before bytes are reserved so
    /// enabling a previously unlimited ancestor or device limit mid-reservation
    /// cleanly restarts from zero.
    initial_byte_gens: [(u64, u64); CGROUP_CHAIN_CAPACITY],
    gens_captured: bool,
    reserved_bytes: u64,
    waiter_id: u64,
    settled: bool,
}

impl PartialIoReservation {
    fn new(
        origin_id: CgroupId,
        dev: IoDeviceKey,
        op: IoDirection,
        chain: CgroupArcChain,
        psi_ancestry: CgroupArcChain,
        waiter_id: u64,
    ) -> Self {
        Self {
            origin_id,
            dev,
            op,
            psi_ancestry,
            chain,
            debits: [IoLevelDebit::default(); CGROUP_CHAIN_CAPACITY],
            initial_byte_gens: [(0, 0); CGROUP_CHAIN_CAPACITY],
            gens_captured: false,
            reserved_bytes: 0,
            waiter_id,
            settled: false,
        }
    }

    fn into_lease(mut self, total_bytes: u64) -> IoChargeLease {
        self.settled = true;
        clear_io_priority_waiter(&self.chain, self.waiter_id);
        let chain = core::mem::replace(&mut self.chain, CgroupArcChain::empty());
        IoChargeLease {
            origin_id: self.origin_id,
            dev: self.dev,
            chain,
            debits: self.debits,
            reserved_bytes: total_bytes,
            op: self.op,
            settled: false,
        }
    }

    fn cancel_at(&mut self, now_ns: u64) {
        if !self.settled {
            self.settled = true;
            clear_io_priority_waiter(&self.chain, self.waiter_id);
            if self.reserved_bytes > 0 {
                refund_io_debits(
                    &self.chain,
                    self.dev,
                    self.op,
                    &self.debits,
                    self.reserved_bytes,
                    0,
                    now_ns,
                );
                self.reserved_bytes = 0;
            }
        }
    }
}

impl Drop for PartialIoReservation {
    fn drop(&mut self) {
        self.cancel_at(io_throttle_now_ns());
    }
}

/// Outcome of one non-blocking admission step on an [`AsyncIoReservation`].
#[allow(clippy::large_enum_variant)]
pub enum AsyncIoStep {
    /// Fully funded lease (all bytes + 1 IOPS) ready for backing I/O submission.
    Admitted(IoChargeLease),
    /// Tokens exhausted; caller should park/sleep until `wait_until_ns` and retry.
    Pending { wait_until_ns: u64 },
    /// The requested non-root `cgid` disappeared (concurrent migration + deletion)
    /// or its ancestry chain could not be collected. Any prior partial debit was
    /// refunded; caller MUST re-read authoritative membership and retry rather
    /// than silently admitting under root.
    OriginMissing,
}

/// Non-blocking incremental hierarchical `io.max` reservation state shared by
/// both synchronous `acquire_io_lease*` callers and asynchronous parked
/// `io_uring` `io-wq` jobs.
///
/// Dropping a pending `AsyncIoReservation` automatically settles any active
/// IO PSI stall interval, releases its FIFO waiter turns, and refunds any
/// partially reserved bytes **exactly once**.
static NEXT_IO_TURN_TICKET: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IoPsiStallMode {
    None,
    Async,
    SyncTask(Option<u64>),
}

pub struct AsyncIoReservation {
    bytes: u64,
    op: IoDirection,
    dev: IoDeviceKey,
    partial: Option<PartialIoReservation>,
    waiter_id: u64,
    /// Unified monotonic FIFO priority ticket shared by BOTH byte and IOPS
    /// waiter queues across the entire hierarchy. Rotating this single ticket
    /// on partial byte progress guarantees a strict total order across all
    /// waiters and makes byte/IOPS priority cycles mathematically impossible.
    turn_ticket: u64,
    /// Bounded request-level throttle-event deduplication set keyed by
    /// `CgroupId`, updated strictly outside the hierarchical bucket lock chain.
    counted_throttle_cgroups: IoThrottleDedupSet,
    /// Active IO PSI stall mode across `partial.psi_ancestry`.
    stall_mode: IoPsiStallMode,
}

impl AsyncIoReservation {
    /// Create a fresh reservation for `bytes` in direction `op` on `dev`.
    pub fn new_for_device(bytes: u64, op: IoDirection, dev: IoDeviceKey) -> Self {
        let waiter_id = NEXT_IO_WAITER_ID.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (monotonic waiter ID)
        let turn_ticket = NEXT_IO_TURN_TICKET.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (monotonic fairness ticket)
        Self {
            bytes,
            op,
            dev,
            partial: None,
            waiter_id,
            turn_ticket,
            counted_throttle_cgroups: IoThrottleDedupSet::new(),
            stall_mode: IoPsiStallMode::None,
        }
    }

    /// Create a fresh reservation for `bytes` in direction `op` (wildcard/aggregate device).
    pub fn new(bytes: u64, op: IoDirection) -> Self {
        Self::new_for_device(bytes, op, IoDeviceKey::WILDCARD)
    }

    /// Backing device key targeted by this reservation.
    #[inline]
    pub fn dev(&self) -> IoDeviceKey {
        self.dev
    }

    /// Enter interval-based asynchronous IO PSI stall tracking (e.g. parked `io-wq`
    /// job) across the full pinned ancestry. Async stalls advance `some_total` only
    /// and never count as synchronously stalled tasks for `full_total`.
    pub fn begin_stall_at(&mut self, now_ns: u64) {
        if self.stall_mode != IoPsiStallMode::None {
            return;
        }
        if let Some(ref p) = self.partial {
            for cg in p.psi_ancestry.iter() {
                cg.begin_async_io_psi_stall_at(now_ns);
            }
            self.stall_mode = IoPsiStallMode::Async;
        }
    }

    /// Enter interval-based synchronous task IO PSI stall tracking across the full
    /// pinned ancestry, deduplicated by `pid`. `full_total` advances only while at
    /// least one task is synchronously stalled and no other attached task is runnable.
    pub fn begin_task_stall_at(&mut self, pid: Option<u64>, now_ns: u64) {
        if self.stall_mode != IoPsiStallMode::None {
            return;
        }
        if let Some(ref p) = self.partial {
            for cg in p.psi_ancestry.iter() {
                cg.begin_task_io_psi_stall_at(pid, now_ns);
            }
            self.stall_mode = IoPsiStallMode::SyncTask(pid);
        }
    }

    /// Leave interval-based IO PSI stall tracking at `now_ns`, flushing the final
    /// elapsed stall slice into every pinned ancestor without double-counting.
    pub fn end_stall_at(&mut self, now_ns: u64) {
        let mode = core::mem::replace(&mut self.stall_mode, IoPsiStallMode::None);
        if mode == IoPsiStallMode::None {
            return;
        }
        if let Some(ref p) = self.partial {
            for cg in p.psi_ancestry.iter() {
                match mode {
                    IoPsiStallMode::Async => cg.end_async_io_psi_stall_at(now_ns),
                    IoPsiStallMode::SyncTask(pid) => cg.end_task_io_psi_stall_at(pid, now_ns),
                    IoPsiStallMode::None => {}
                }
            }
        }
    }

    /// Record actual measured monotonic stall time onto the originating cgroup
    /// and its full pinned ancestry's IO PSI (convenience wrapper over interval
    /// tracking for callers passing explicit duration).
    pub fn record_stall_ns(&mut self, stall_ns: u64) {
        if stall_ns == 0 {
            return;
        }
        if self.stall_mode != IoPsiStallMode::None {
            let now_ns = io_throttle_now_ns();
            self.end_stall_at(now_ns);
            return;
        }
        let end_ns = io_throttle_now_ns().max(stall_ns);
        let start_ns = end_ns.saturating_sub(stall_ns);
        self.begin_stall_at(start_ns);
        self.end_stall_at(end_ns);
    }

    /// Relinquish any FIFO waiter turns across the pinned chain without canceling
    /// already-reserved bytes (e.g. before entering a potentially indefinite ptrace stop).
    pub fn release_waiter_turns(&self) {
        if let Some(ref p) = self.partial {
            clear_io_priority_waiter(&p.chain, p.waiter_id);
        }
    }

    /// Explicitly cancel and refund any partial reservation at `now_ns` while
    /// preserving request-level `io_throttle_events` deduplication across retries.
    pub fn cancel_at(&mut self, now_ns: u64) {
        self.end_stall_at(now_ns);
        if let Some(mut p) = self.partial.take() {
            p.cancel_at(now_ns);
        }
    }

    /// Re-target this reservation to a new backing device (e.g. overlayfs copy-up
    /// from lower to upper device while parked), canceling any old partial credits
    /// while preserving request-level throttle-event deduplication.
    pub fn retarget_device_at(&mut self, new_dev: IoDeviceKey, now_ns: u64) {
        if self.dev == new_dev {
            return;
        }
        self.cancel_at(now_ns);
        self.dev = new_dev;
    }

    /// Advance this reservation by one non-blocking step using the live clock.
    pub fn try_advance(&mut self, cgid: CgroupId) -> AsyncIoStep {
        self.try_advance_at(cgid, io_throttle_now_ns())
    }

    /// Advance this reservation by one non-blocking step at explicit `now_ns`,
    /// re-binding cleanly if `cgid` changed due to task migration or if any
    /// participating ancestor's `byte_gen` changed (including enabling a
    /// previously unlimited ancestor or per-device rule).
    pub fn try_advance_at(&mut self, cgid: CgroupId, now_ns: u64) -> AsyncIoStep {
        // Bound same-timestamp restart loops (e.g. concurrent limit reconfig storms).
        for _ in 0..4 {
            if self.partial.as_ref().is_some_and(|p| p.origin_id != cgid) {
                self.end_stall_at(now_ns);
                if let Some(mut old) = self.partial.take() {
                    old.cancel_at(now_ns);
                }
            }

            if self.partial.is_none() {
                let origin = if cgid == 0 {
                    root_cgroup()
                } else {
                    let Some(cg) = lookup_cgroup(cgid) else {
                        return AsyncIoStep::OriginMissing;
                    };
                    cg
                };
                let Ok((chain, psi_ancestry)) = collect_io_and_psi_chains_to_root(&origin) else {
                    return AsyncIoStep::OriginMissing;
                };
                self.partial = Some(PartialIoReservation::new(
                    origin.id,
                    self.dev,
                    self.op,
                    chain,
                    psi_ancestry,
                    self.waiter_id,
                ));
            }

            let res = self
                .partial
                .as_mut()
                .expect("partial reservation initialized");
            let waiter_id = self.waiter_id;
            let mut turn_ticket = self.turn_ticket;
            let bytes = self.bytes;
            let dev = self.dev;
            let op = self.op;
            let mut restart_for_gen_change = false;
            let mut admitted = false;
            let mut wait_until: u64 = 0;
            let mut throttled_level_mask: u64 = 0;

            {
                let mut guards = lock_io_chain_root_to_leaf(&res.chain);

                let mut any_limited = false;
                let mut any_bps_limited = false;
                let mut min_burst_cap = u64::MAX;
                let mut min_avail_bytes = u64::MAX;
                let mut all_iops_ready = true;
                // Smallest `index` (deepest/closest to leaf) currently blocked on IOPS.
                let mut deepest_iops_blocked: Option<usize> = None;
                let mut blocked_by_head_waiter = false;
                let mut agg_fifo_blocked_mask: u64 = 0;
                let mut dev_fifo_blocked_mask: u64 = 0;

                for index in (0..res.chain.len).rev() {
                    let Some(inner) = guards[index].as_deref_mut() else {
                        continue;
                    };
                    let (agg, dev_b) = inner.both_buckets_mut(dev, op);
                    agg.refill(now_ns);
                    let cur_dev_gen = if let Some(db) = dev_b {
                        db.refill(now_ns);
                        db.byte_gen
                    } else {
                        0
                    };

                    if !res.gens_captured || res.reserved_bytes == 0 {
                        res.initial_byte_gens[index] = (agg.byte_gen, cur_dev_gen);
                    } else if res.initial_byte_gens[index] != (agg.byte_gen, cur_dev_gen)
                        || (res.debits[index].byte_debit > 0
                            && res.debits[index].byte_gen != agg.byte_gen)
                        || (res.debits[index].dev_byte_debit > 0
                            && res.debits[index].dev_byte_gen != cur_dev_gen)
                    {
                        // Any participating level (including a previously unlimited
                        // ancestor or per-device rule) changed byte epoch while bytes
                        // were already reserved: cancel and restart cleanly from zero.
                        restart_for_gen_change = true;
                        break;
                    }

                    let mut inspect_bucket = |bucket: &IoBucketState, is_dev: bool| {
                        if let Some(bps) = bucket.bps.filter(|&v| v > 0) {
                            any_limited = true;
                            any_bps_limited = true;
                            let cap = IoBucketState::byte_burst_cap(bps);
                            min_burst_cap = min_burst_cap.min(cap);
                            if bucket.is_blocked_by_head(waiter_id, turn_ticket) {
                                blocked_by_head_waiter = true;
                                if is_dev {
                                    dev_fifo_blocked_mask |= 1u64 << index;
                                } else {
                                    agg_fifo_blocked_mask |= 1u64 << index;
                                }
                                min_avail_bytes = 0;
                            } else {
                                min_avail_bytes = min_avail_bytes.min(bucket.byte_tokens);
                            }
                        }
                        if bucket.iops.is_some_and(|v| v > 0) {
                            any_limited = true;
                            if bucket.iops_tokens == 0
                                || bucket.is_iops_blocked_by_head(waiter_id, turn_ticket)
                            {
                                all_iops_ready = false;
                                deepest_iops_blocked =
                                    Some(deepest_iops_blocked.map_or(index, |cur| cur.min(index)));
                            }
                        }
                    };
                    inspect_bucket(agg, false);
                    if let Some(db) = inner.device_bucket(dev, op) {
                        inspect_bucket(db, true);
                    }
                }

                if !restart_for_gen_change {
                    res.gens_captured = true;
                    if !any_limited || bytes == 0 {
                        for index in (0..res.chain.len).rev() {
                            if let Some(inner) = guards[index].as_deref_mut() {
                                inner.aggregate.remove_all_waiters(waiter_id);
                                if let Some(db) = inner.device_bucket_mut(dev, op) {
                                    db.remove_all_waiters(waiter_id);
                                }
                            }
                        }
                        admitted = true;
                    } else {
                        let mut remaining = bytes.saturating_sub(res.reserved_bytes);
                        let all_bytes_ready = !any_bps_limited || remaining <= min_avail_bytes;

                        // Case 1: Fast path — remaining bytes AND 1 IOPS ready right now.
                        if all_bytes_ready && all_iops_ready {
                            for index in (0..res.chain.len).rev() {
                                let Some(inner) = guards[index].as_deref_mut() else {
                                    continue;
                                };
                                let (agg, dev_b) = inner.both_buckets_mut(dev, op);
                                agg.remove_all_waiters(waiter_id);
                                if agg.bps.is_some_and(|v| v > 0) && remaining > 0 {
                                    agg.byte_tokens = agg.byte_tokens.saturating_sub(remaining);
                                    res.debits[index].byte_debit =
                                        res.debits[index].byte_debit.saturating_add(remaining);
                                    res.debits[index].byte_gen = agg.byte_gen;
                                }
                                if agg.iops.is_some_and(|v| v > 0) {
                                    agg.iops_tokens = agg.iops_tokens.saturating_sub(1);
                                    res.debits[index].iops_debit = 1;
                                    res.debits[index].iops_gen = agg.iops_gen;
                                }
                                if let Some(db) = dev_b {
                                    db.remove_all_waiters(waiter_id);
                                    if db.bps.is_some_and(|v| v > 0) && remaining > 0 {
                                        db.byte_tokens = db.byte_tokens.saturating_sub(remaining);
                                        res.debits[index].dev_byte_debit = res.debits[index]
                                            .dev_byte_debit
                                            .saturating_add(remaining);
                                        res.debits[index].dev_byte_gen = db.byte_gen;
                                    }
                                    if db.iops.is_some_and(|v| v > 0) {
                                        db.iops_tokens = db.iops_tokens.saturating_sub(1);
                                        res.debits[index].dev_iops_debit = 1;
                                        res.debits[index].dev_iops_gen = db.iops_gen;
                                    }
                                }
                            }
                            res.reserved_bytes = bytes;
                            admitted = true;
                        } else if all_bytes_ready && !all_iops_ready {
                            // Case 2: Pure IOPS wait — refund any burst-fitting partial byte
                            // debit and enqueue into FIFO IOPS waiter queues.
                            // - On levels strictly ABOVE `deepest_iops_blocked` (`index > d`),
                            //   ALWAYS release `byte_waiter` so a leaf IOPS wait never blocks
                            //   siblings on an ancestor's byte bucket.
                            // - On levels AT OR BELOW `deepest_iops_blocked` (`index <= d`),
                            //   keep/refresh `byte_waiter` on byte-limited buckets so mixed
                            //   `parent(dev A: iops) -> child(agg: bps)` contention cannot
                            //   ping-pong starve older requests against `dev B` traffic.
                            let refund_prev = if bytes <= min_burst_cap {
                                let prev = res.reserved_bytes;
                                res.reserved_bytes = 0;
                                prev
                            } else {
                                0
                            };
                            for index in (0..res.chain.len).rev() {
                                let Some(inner) = guards[index].as_deref_mut() else {
                                    continue;
                                };
                                let (agg, dev_b) = inner.both_buckets_mut(dev, op);
                                if refund_prev > 0 && res.debits[index].byte_debit > 0 {
                                    let r = res.debits[index].byte_debit.min(refund_prev);
                                    agg.refund_bytes(r, res.debits[index].byte_gen, now_ns);
                                    res.debits[index].byte_debit = 0;
                                }
                                let mut level_throttled = false;
                                if let Some(iops) = agg.iops.filter(|&v| v > 0) {
                                    if agg.iops_tokens == 0
                                        || agg.is_iops_blocked_by_head(waiter_id, turn_ticket)
                                    {
                                        let backoff =
                                            (NS_PER_SEC / iops.max(1)).clamp(1_000, 10_000_000);
                                        let level_until = if agg.iops_tokens == 0 {
                                            agg.iops_wait_until(iops, now_ns)
                                        } else {
                                            now_ns.saturating_add(backoff)
                                        };
                                        let expires_at =
                                            level_until.saturating_add(IO_PRIORITY_WAITER_TTL_NS);
                                        agg.enqueue_or_refresh_iops_waiter(
                                            turn_ticket,
                                            waiter_id,
                                            expires_at,
                                        );
                                        wait_until = wait_until.max(level_until);
                                        level_throttled = true;
                                    } else {
                                        agg.remove_iops_waiter(waiter_id);
                                    }
                                }
                                if let Some(db) = dev_b {
                                    if refund_prev > 0 && res.debits[index].dev_byte_debit > 0 {
                                        let r = res.debits[index].dev_byte_debit.min(refund_prev);
                                        db.refund_bytes(r, res.debits[index].dev_byte_gen, now_ns);
                                        res.debits[index].dev_byte_debit = 0;
                                    }
                                    if let Some(iops) = db.iops.filter(|&v| v > 0) {
                                        if db.iops_tokens == 0
                                            || db.is_iops_blocked_by_head(waiter_id, turn_ticket)
                                        {
                                            let backoff =
                                                (NS_PER_SEC / iops.max(1)).clamp(1_000, 10_000_000);
                                            let level_until = if db.iops_tokens == 0 {
                                                db.iops_wait_until(iops, now_ns)
                                            } else {
                                                now_ns.saturating_add(backoff)
                                            };
                                            let expires_at = level_until
                                                .saturating_add(IO_PRIORITY_WAITER_TTL_NS);
                                            db.enqueue_or_refresh_iops_waiter(
                                                turn_ticket,
                                                waiter_id,
                                                expires_at,
                                            );
                                            wait_until = wait_until.max(level_until);
                                            level_throttled = true;
                                        } else {
                                            db.remove_iops_waiter(waiter_id);
                                        }
                                    }
                                }
                                if level_throttled {
                                    throttled_level_mask |= 1u64 << index;
                                }
                            }
                            let byte_waiter_expires = wait_until
                                .max(now_ns.saturating_add(1_000))
                                .saturating_add(IO_PRIORITY_WAITER_TTL_NS);
                            for index in (0..res.chain.len).rev() {
                                let Some(inner) = guards[index].as_deref_mut() else {
                                    continue;
                                };
                                let keep_sub_iops_byte_turn =
                                    deepest_iops_blocked.is_some_and(|d| index <= d);
                                let (agg, dev_b) = inner.both_buckets_mut(dev, op);
                                if keep_sub_iops_byte_turn && agg.bps.is_some_and(|v| v > 0) {
                                    agg.enqueue_or_refresh_waiter(
                                        turn_ticket,
                                        waiter_id,
                                        byte_waiter_expires,
                                    );
                                } else {
                                    agg.remove_waiter(waiter_id);
                                }
                                if let Some(db) = dev_b {
                                    if keep_sub_iops_byte_turn && db.bps.is_some_and(|v| v > 0) {
                                        db.enqueue_or_refresh_waiter(
                                            turn_ticket,
                                            waiter_id,
                                            byte_waiter_expires,
                                        );
                                    } else {
                                        db.remove_waiter(waiter_id);
                                    }
                                }
                            }
                        } else {
                            // Case 3: Byte deficit, oversized request, or final IOPS wait
                            // after incremental byte reservation. When the request fits
                            // within burst capacity and IOPS is currently unavailable,
                            // transactionally refund any previously reserved partial bytes
                            // so partial credit is never hoarded during simultaneous deficits.
                            let mut made_byte_progress = false;
                            let allow_incremental_byte_debit =
                                all_iops_ready || bytes > min_burst_cap;
                            if !allow_incremental_byte_debit && res.reserved_bytes > 0 {
                                let prev = res.reserved_bytes;
                                res.reserved_bytes = 0;
                                for index in (0..res.chain.len).rev() {
                                    let Some(inner) = guards[index].as_deref_mut() else {
                                        continue;
                                    };
                                    let (agg, dev_b) = inner.both_buckets_mut(dev, op);
                                    if res.debits[index].byte_debit > 0 {
                                        let r = res.debits[index].byte_debit.min(prev);
                                        agg.refund_bytes(r, res.debits[index].byte_gen, now_ns);
                                        res.debits[index].byte_debit = 0;
                                    }
                                    if let Some(db) = dev_b {
                                        if res.debits[index].dev_byte_debit > 0 {
                                            let r = res.debits[index].dev_byte_debit.min(prev);
                                            db.refund_bytes(
                                                r,
                                                res.debits[index].dev_byte_gen,
                                                now_ns,
                                            );
                                            res.debits[index].dev_byte_debit = 0;
                                        }
                                    }
                                }
                                remaining = bytes;
                            }
                            if allow_incremental_byte_debit
                                && any_bps_limited
                                && remaining > 0
                                && min_avail_bytes > 0
                            {
                                let take = remaining.min(min_avail_bytes);
                                for index in (0..res.chain.len).rev() {
                                    let Some(inner) = guards[index].as_deref_mut() else {
                                        continue;
                                    };
                                    let (agg, dev_b) = inner.both_buckets_mut(dev, op);
                                    if agg.bps.is_some_and(|v| v > 0) {
                                        agg.byte_tokens = agg.byte_tokens.saturating_sub(take);
                                        res.debits[index].byte_debit =
                                            res.debits[index].byte_debit.saturating_add(take);
                                        res.debits[index].byte_gen = agg.byte_gen;
                                    }
                                    if let Some(db) = dev_b {
                                        if db.bps.is_some_and(|v| v > 0) {
                                            db.byte_tokens = db.byte_tokens.saturating_sub(take);
                                            res.debits[index].dev_byte_debit = res.debits[index]
                                                .dev_byte_debit
                                                .saturating_add(take);
                                            res.debits[index].dev_byte_gen = db.byte_gen;
                                        }
                                    }
                                }
                                res.reserved_bytes = res.reserved_bytes.saturating_add(take);
                                remaining = bytes.saturating_sub(res.reserved_bytes);
                                made_byte_progress = true;
                            }

                            if remaining == 0 && all_iops_ready {
                                for index in (0..res.chain.len).rev() {
                                    let Some(inner) = guards[index].as_deref_mut() else {
                                        continue;
                                    };
                                    let (agg, dev_b) = inner.both_buckets_mut(dev, op);
                                    agg.remove_all_waiters(waiter_id);
                                    if agg.iops.is_some_and(|v| v > 0) {
                                        agg.iops_tokens = agg.iops_tokens.saturating_sub(1);
                                        res.debits[index].iops_debit = 1;
                                        res.debits[index].iops_gen = agg.iops_gen;
                                    }
                                    if let Some(db) = dev_b {
                                        db.remove_all_waiters(waiter_id);
                                        if db.iops.is_some_and(|v| v > 0) {
                                            db.iops_tokens = db.iops_tokens.saturating_sub(1);
                                            res.debits[index].dev_iops_debit = 1;
                                            res.debits[index].dev_iops_gen = db.iops_gen;
                                        }
                                    }
                                }
                                admitted = true;
                            } else if remaining > 0 && any_bps_limited {
                                // Only rotate oversized requests (`bytes > min_burst_cap`)
                                // behind newly arrived contenders after making byte
                                // progress; burst-fitting requests keep their unified
                                // FIFO turn until complete so sustained small arrivals
                                // can never trigger repeated partial-byte refunds.
                                let rotate_on_progress =
                                    made_byte_progress && bytes > min_burst_cap;
                                if rotate_on_progress {
                                    // Refresh to a fresh monotonic ticket after making byte
                                    // progress so any waiting older contender (including
                                    // overflow contenders beyond IO_BYTE_WAITER_CAP) ranks
                                    // strictly ahead of this reservation on its next retry.
                                    turn_ticket =
                                        NEXT_IO_TURN_TICKET.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (monotonic fairness ticket)
                                    self.turn_ticket = turn_ticket;
                                }
                                // Compute each bucket's (aggregate vs per-device) 1-byte
                                // refill deadline SEPARATELY so a slow device bucket at level
                                // `index` never forces the same level's aggregate bucket to
                                // hold a FIFO byte waiter turn and stall unrelated devices.
                                let mut agg_one_byte_wait = [0u64; CGROUP_CHAIN_CAPACITY];
                                let mut dev_one_byte_wait = [0u64; CGROUP_CHAIN_CAPACITY];
                                let mut highest_bps_blocked: Option<usize> = None;
                                for index in (0..res.chain.len).rev() {
                                    if let Some(inner) = guards[index].as_deref() {
                                        let mut level_bps_blocked = ((agg_fifo_blocked_mask
                                            | dev_fifo_blocked_mask)
                                            & (1u64 << index))
                                            != 0;
                                        if let Some(bps) = inner.aggregate.bps.filter(|&v| v > 0) {
                                            if inner.aggregate.byte_tokens == 0 {
                                                agg_one_byte_wait[index] =
                                                    inner.aggregate.byte_wait_until(bps, 1, now_ns);
                                                level_bps_blocked = true;
                                            } else if inner.aggregate.byte_tokens
                                                < remaining.min(
                                                    IoBucketState::byte_burst_cap(bps)
                                                        .min(min_burst_cap),
                                                )
                                            {
                                                level_bps_blocked = true;
                                            }
                                        }
                                        if let Some(db) = inner.device_bucket(dev, op) {
                                            if let Some(bps) = db.bps.filter(|&v| v > 0) {
                                                if db.byte_tokens == 0 {
                                                    dev_one_byte_wait[index] =
                                                        db.byte_wait_until(bps, 1, now_ns);
                                                    level_bps_blocked = true;
                                                } else if db.byte_tokens
                                                    < remaining.min(
                                                        IoBucketState::byte_burst_cap(bps)
                                                            .min(min_burst_cap),
                                                    )
                                                {
                                                    level_bps_blocked = true;
                                                }
                                            }
                                        }
                                        if level_bps_blocked {
                                            highest_bps_blocked = Some(
                                                highest_bps_blocked.map_or(index, |h| h.max(index)),
                                            );
                                        }
                                    }
                                }
                                for index in (0..res.chain.len).rev() {
                                    let Some(inner) = guards[index].as_deref_mut() else {
                                        continue;
                                    };
                                    let above_deepest_iops =
                                        deepest_iops_blocked.is_some_and(|d| index > d);
                                    // Symmetric hierarchical handoff: when all IOPS buckets are
                                    // currently ready and this request is waiting on an ancestor
                                    // or same-level byte bucket (`index <= highest_bps_blocked`),
                                    // preserve our FIFO IOPS turn at `index` so competing
                                    // other-device traffic cannot steal the child IOPS token
                                    // before the ancestor byte bucket refills (`parent(bps) -> child(iops)`).
                                    let keep_sub_bps_iops_turn = deepest_iops_blocked.is_none()
                                        && highest_bps_blocked.is_some_and(|h| index <= h);
                                    let mut level_throttled = false;

                                    let mut update_bucket_waiters =
                                        |bucket: &mut IoBucketState, is_dev: bool| {
                                            // Maintain FIFO IOPS waiter turn on contended IOPS
                                            // buckets AND on ready descendant IOPS buckets while
                                            // waiting for an ancestor byte bucket, ALWAYS using
                                            // the same unified `turn_ticket` so rotating on
                                            // partial byte progress rotates BOTH queues together
                                            // and can never create a byte/IOPS priority cycle.
                                            if let Some(iops) = bucket.iops.filter(|&v| v > 0) {
                                                if bucket.iops_tokens == 0
                                                    || bucket.is_iops_blocked_by_head(
                                                        waiter_id,
                                                        turn_ticket,
                                                    )
                                                {
                                                    let backoff = (NS_PER_SEC / iops.max(1))
                                                        .clamp(1_000, 10_000_000);
                                                    let iops_until = if bucket.iops_tokens == 0 {
                                                        bucket.iops_wait_until(iops, now_ns)
                                                    } else {
                                                        now_ns.saturating_add(backoff)
                                                    };
                                                    let expires_at = iops_until
                                                        .saturating_add(IO_PRIORITY_WAITER_TTL_NS);
                                                    if rotate_on_progress {
                                                        bucket.rotate_iops_waiter_to_back(
                                                            turn_ticket,
                                                            waiter_id,
                                                            expires_at,
                                                        );
                                                    } else {
                                                        bucket.enqueue_or_refresh_iops_waiter(
                                                            turn_ticket,
                                                            waiter_id,
                                                            expires_at,
                                                        );
                                                    }
                                                    if !allow_incremental_byte_debit {
                                                        wait_until = wait_until.max(iops_until);
                                                    }
                                                    level_throttled = true;
                                                } else if keep_sub_bps_iops_turn {
                                                    let expires_at = wait_until
                                                        .max(now_ns.saturating_add(1_000))
                                                        .saturating_add(IO_PRIORITY_WAITER_TTL_NS);
                                                    if rotate_on_progress {
                                                        bucket.rotate_iops_waiter_to_back(
                                                            turn_ticket,
                                                            waiter_id,
                                                            expires_at,
                                                        );
                                                    } else {
                                                        bucket.enqueue_or_refresh_iops_waiter(
                                                            turn_ticket,
                                                            waiter_id,
                                                            expires_at,
                                                        );
                                                    }
                                                } else {
                                                    bucket.remove_iops_waiter(waiter_id);
                                                }
                                            }

                                            let Some(bps) = bucket.bps.filter(|&v| v > 0) else {
                                                return;
                                            };
                                            if above_deepest_iops {
                                                bucket.remove_waiter(waiter_id);
                                                return;
                                            }
                                            let own_one_byte_wait = if is_dev {
                                                dev_one_byte_wait[index]
                                            } else {
                                                agg_one_byte_wait[index]
                                            };
                                            let mut other_max_one_byte_wait = 0u64;
                                            for j in 0..res.chain.len {
                                                if j != index || is_dev {
                                                    other_max_one_byte_wait =
                                                        other_max_one_byte_wait
                                                            .max(agg_one_byte_wait[j]);
                                                }
                                                if j != index || !is_dev {
                                                    other_max_one_byte_wait =
                                                        other_max_one_byte_wait
                                                            .max(dev_one_byte_wait[j]);
                                                }
                                            }
                                            let other_bucket_fifo_blocked = if is_dev {
                                                agg_fifo_blocked_mask != 0
                                                    || (dev_fifo_blocked_mask & !(1u64 << index))
                                                        != 0
                                            } else {
                                                dev_fifo_blocked_mask != 0
                                                    || (agg_fifo_blocked_mask & !(1u64 << index))
                                                        != 0
                                            };
                                            let cap = IoBucketState::byte_burst_cap(bps);
                                            let eff_cap = cap.min(min_burst_cap);
                                            let target = if remaining > eff_cap {
                                                (bps / 10).max(1).min(eff_cap).min(remaining)
                                            } else {
                                                remaining.min(eff_cap)
                                            };
                                            let own_target_wait = if bucket.byte_tokens < target {
                                                bucket.byte_wait_until(bps, target, now_ns)
                                            } else {
                                                0
                                            };
                                            let own_fifo_blocked =
                                                bucket.is_blocked_by_head(waiter_id, turn_ticket);
                                            let bottlenecked_elsewhere = (other_max_one_byte_wait
                                                > 0
                                                && (bucket.byte_tokens > 0
                                                    || other_max_one_byte_wait
                                                        > own_one_byte_wait))
                                                || (other_bucket_fifo_blocked && !own_fifo_blocked);
                                            if bottlenecked_elsewhere {
                                                bucket.remove_waiter(waiter_id);
                                            } else if rotate_on_progress {
                                                let backoff = (NS_PER_SEC / bps.max(1))
                                                    .clamp(1_000, 10_000_000);
                                                if bucket.other_waiters_queued(waiter_id)
                                                    && bucket.byte_tokens < target
                                                {
                                                    let level_until = own_target_wait
                                                        .max(now_ns.saturating_add(backoff));
                                                    let expires_at = level_until
                                                        .saturating_add(IO_PRIORITY_WAITER_TTL_NS);
                                                    bucket.rotate_waiter_to_back(
                                                        turn_ticket,
                                                        waiter_id,
                                                        expires_at,
                                                    );
                                                    wait_until = wait_until.max(level_until);
                                                    level_throttled = true;
                                                } else {
                                                    bucket.remove_waiter(waiter_id);
                                                    if bucket.byte_tokens < target {
                                                        wait_until =
                                                            wait_until.max(own_target_wait);
                                                        level_throttled = true;
                                                    }
                                                }
                                            } else if own_fifo_blocked {
                                                let backoff = (NS_PER_SEC / bps.max(1))
                                                    .clamp(1_000, 10_000_000);
                                                let level_until = now_ns.saturating_add(backoff);
                                                let expires_at = level_until
                                                    .saturating_add(IO_PRIORITY_WAITER_TTL_NS);
                                                bucket.enqueue_or_refresh_waiter(
                                                    turn_ticket,
                                                    waiter_id,
                                                    expires_at,
                                                );
                                                wait_until = wait_until.max(level_until);
                                                level_throttled = true;
                                            } else if bucket.byte_tokens < target {
                                                let level_until = own_target_wait;
                                                let expires_at = level_until
                                                    .saturating_add(IO_PRIORITY_WAITER_TTL_NS);
                                                bucket.enqueue_or_refresh_waiter(
                                                    turn_ticket,
                                                    waiter_id,
                                                    expires_at,
                                                );
                                                wait_until = wait_until.max(level_until);
                                                level_throttled = true;
                                            } else {
                                                bucket.remove_waiter(waiter_id);
                                            }
                                        };

                                    let (agg, dev_b) = inner.both_buckets_mut(dev, op);
                                    update_bucket_waiters(agg, false);
                                    if let Some(db) = dev_b {
                                        update_bucket_waiters(db, true);
                                    }
                                    if level_throttled {
                                        throttled_level_mask |= 1u64 << index;
                                    }
                                }
                                if wait_until == 0 && (blocked_by_head_waiter || made_byte_progress)
                                {
                                    wait_until = now_ns.saturating_add(1_000_000);
                                }
                            } else {
                                // All bytes reserved (`remaining == 0`), waiting only for final IOPS.
                                for index in (0..res.chain.len).rev() {
                                    let Some(inner) = guards[index].as_deref_mut() else {
                                        continue;
                                    };
                                    let mut level_throttled = false;
                                    let mut update_iops_waiter = |bucket: &mut IoBucketState| {
                                        bucket.remove_waiter(waiter_id);
                                        if let Some(iops) = bucket.iops.filter(|&v| v > 0) {
                                            if bucket.iops_tokens == 0
                                                || bucket
                                                    .is_iops_blocked_by_head(waiter_id, turn_ticket)
                                            {
                                                let backoff = (NS_PER_SEC / iops.max(1))
                                                    .clamp(1_000, 10_000_000);
                                                let level_until = if bucket.iops_tokens == 0 {
                                                    bucket.iops_wait_until(iops, now_ns)
                                                } else {
                                                    now_ns.saturating_add(backoff)
                                                };
                                                let expires_at = level_until
                                                    .saturating_add(IO_PRIORITY_WAITER_TTL_NS);
                                                bucket.enqueue_or_refresh_iops_waiter(
                                                    turn_ticket,
                                                    waiter_id,
                                                    expires_at,
                                                );
                                                wait_until = wait_until.max(level_until);
                                                level_throttled = true;
                                            } else {
                                                bucket.remove_iops_waiter(waiter_id);
                                            }
                                        }
                                    };
                                    let (agg, dev_b) = inner.both_buckets_mut(dev, op);
                                    update_iops_waiter(agg);
                                    if let Some(db) = dev_b {
                                        update_iops_waiter(db);
                                    }
                                    if level_throttled {
                                        throttled_level_mask |= 1u64 << index;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Record deduplicated throttle events strictly OUTSIDE the
            // hierarchical bucket lock chain so overflow growth never allocates
            // while holding bucket locks.
            if throttled_level_mask != 0 {
                let mut mask = throttled_level_mask;
                while mask != 0 {
                    let index = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    if let Some(cg) = res.chain.get(index) {
                        self.counted_throttle_cgroups.note_unique(cg);
                    }
                }
            }

            if restart_for_gen_change {
                self.end_stall_at(now_ns);
                if let Some(mut old) = self.partial.take() {
                    old.cancel_at(now_ns);
                }
                continue;
            }

            if admitted {
                self.end_stall_at(now_ns);
                let p = self.partial.take().expect("partial reservation present");
                return AsyncIoStep::Admitted(p.into_lease(self.bytes));
            }

            return AsyncIoStep::Pending {
                wait_until_ns: wait_until.max(now_ns.saturating_add(1_000)),
            };
        }

        AsyncIoStep::Pending {
            wait_until_ns: now_ns.saturating_add(1_000),
        }
    }
}

impl Drop for AsyncIoReservation {
    fn drop(&mut self) {
        self.end_stall_at(io_throttle_now_ns());
    }
}

/// Core incremental reservation & killable throttle wait engine.
///
/// - Re-reads cgroup membership via `cgid_fn` on every retry (handling migration
///   and deletion cleanly with automatic refund of partial reservations).
/// - Reserves bytes incrementally when requests exceed burst capacity or contend
///   with smaller siblings, using a bounded FIFO round-robin waiter queue so
///   oversized requests never starve and never monopolize ancestors.
/// - Charges 1 IOPS atomically at final admission (when all bytes are reserved)
///   and never hoards parent byte tokens or byte-waiter turns while blocked
///   purely on a leaf IOPS limit.
/// - Counts `io_throttle_events` at most once per blocking cgroup per request
///   and charges IO PSI using actual measured monotonic stall time.
/// - Returns `Err(IoThrottleStatus::WouldBlock)` (cancelling/refunding any
///   partial reservation) whenever `can_sleep_fn()` is false.
#[allow(clippy::too_many_arguments)]
fn acquire_io_lease_inner_with_ptrace<FCgid, FNow, FFatal, FPtrace, FCanSleep, FSleep>(
    bytes: u64,
    op: IoDirection,
    dev: IoDeviceKey,
    mut cgid_fn: FCgid,
    mut now_fn: FNow,
    mut fatal_fn: FFatal,
    mut ptrace_fn: FPtrace,
    mut can_sleep_fn: FCanSleep,
    mut sleep_fn: FSleep,
) -> Result<IoChargeLease, IoThrottleStatus>
where
    FCgid: FnMut() -> CgroupId,
    FNow: FnMut() -> u64,
    FFatal: FnMut() -> bool,
    FPtrace: FnMut(&AsyncIoReservation) -> bool,
    FCanSleep: FnMut() -> bool,
    FSleep: FnMut(u64, u64),
{
    let mut reservation = AsyncIoReservation::new_for_device(bytes, op, dev);
    let mut origin_missing_retries: u32 = 0;
    let mut post_admit_migration_retries: u32 = 0;

    loop {
        if fatal_fn() || ptrace_fn(&reservation) {
            reservation.cancel_at(now_fn());
            return Err(IoThrottleStatus::Interrupted);
        }

        let cgid = cgid_fn();
        let now_ns = now_fn();
        match reservation.try_advance_at(cgid, now_ns) {
            AsyncIoStep::Admitted(mut lease) => {
                // Revalidate authoritative membership after admission so a
                // remote migration completing between membership sampling and
                // bucket debiting cannot commit against the stale cgroup.
                let live_cgid = cgid_fn();
                if live_cgid != lease.origin_cgroup_id() {
                    lease.cancel_at_ns(now_fn());
                    post_admit_migration_retries = post_admit_migration_retries.saturating_add(1);
                    if post_admit_migration_retries <= 8 {
                        continue;
                    }
                    return Err(IoThrottleStatus::WouldBlock);
                }
                return Ok(lease);
            }
            AsyncIoStep::OriginMissing => {
                // Non-root cgroup disappeared between membership read and lookup
                // (e.g. concurrent migration A -> B followed by deleting A):
                // re-read authoritative membership without silently falling back to root.
                origin_missing_retries = origin_missing_retries.saturating_add(1);
                if origin_missing_retries <= 8 {
                    continue;
                }
                reservation.cancel_at(now_fn());
                return Err(IoThrottleStatus::WouldBlock);
            }
            AsyncIoStep::Pending { wait_until_ns } => {
                origin_missing_retries = 0;
                post_admit_migration_retries = 0;
                if fatal_fn() || ptrace_fn(&reservation) {
                    reservation.cancel_at(now_fn());
                    return Err(IoThrottleStatus::Interrupted);
                }
                if !can_sleep_fn() {
                    reservation.cancel_at(now_fn());
                    return Err(IoThrottleStatus::WouldBlock);
                }
                let before_sleep = now_fn();
                reservation.begin_task_stall_at(
                    crate::process::current_pid().map(|p| p as u64),
                    before_sleep,
                );
                sleep_fn(
                    wait_until_ns.max(before_sleep.saturating_add(1_000)),
                    before_sleep,
                );
                let after_sleep = now_fn();
                reservation.end_stall_at(after_sleep);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn acquire_io_lease_inner<FCgid, FNow, FFatal, FPtrace, FCanSleep, FSleep>(
    bytes: u64,
    op: IoDirection,
    cgid_fn: FCgid,
    now_fn: FNow,
    fatal_fn: FFatal,
    mut ptrace_fn: FPtrace,
    can_sleep_fn: FCanSleep,
    sleep_fn: FSleep,
) -> Result<IoChargeLease, IoThrottleStatus>
where
    FCgid: FnMut() -> CgroupId,
    FNow: FnMut() -> u64,
    FFatal: FnMut() -> bool,
    FPtrace: FnMut() -> bool,
    FCanSleep: FnMut() -> bool,
    FSleep: FnMut(u64, u64),
{
    acquire_io_lease_inner_with_ptrace(
        bytes,
        op,
        IoDeviceKey::WILDCARD,
        cgid_fn,
        now_fn,
        fatal_fn,
        |_| ptrace_fn(),
        can_sleep_fn,
        sleep_fn,
    )
}

/// Handle a pending ptrace stop for `io.max` throttling waits.
///
/// Relinquishes any FIFO waiter turns BEFORE entering a potentially indefinite
/// ptrace stop so stopped tracees never block siblings on shared buckets.
#[inline]
fn io_throttle_handle_ptrace_stop(
    allow_ptrace_stop: bool,
    reservation: &AsyncIoReservation,
) -> bool {
    #[cfg(not(test))]
    {
        if let Some(pid) = crate::process::current_pid() {
            if crate::syscall::ptrace::has_pending_ptrace_wait_stop(pid) {
                reservation.release_waiter_turns();
                if !allow_ptrace_stop {
                    return true;
                }
                match crate::syscall::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
                    crate::syscall::ptrace::WaitPtraceAction::AbortToSyscallExit => return true,
                    crate::syscall::ptrace::WaitPtraceAction::None
                    | crate::syscall::ptrace::WaitPtraceAction::ContinueWait => {}
                }
            }
        }
    }
    #[cfg(test)]
    {
        let _ = (allow_ptrace_stop, reservation);
    }
    false
}

/// Strictly non-blocking hierarchical `io.max` admission for the current task's
/// authoritative cgroup and explicit backing device `dev`, with post-admission
/// membership revalidation.
///
/// Never sleeps or yields. Returns `Ok(IoChargeLease)` if tokens are immediately
/// available without throttling, or `Err((IoThrottleStatus::WouldBlock, wait_until_ns))`
/// when throttled or called outside basic task context.
pub fn try_acquire_io_lease_nonblocking_current_for_device(
    bytes: u64,
    op: IoDirection,
    dev: IoDeviceKey,
) -> Result<IoChargeLease, (IoThrottleStatus, u64)> {
    if !crate::process::current_context_is_basic_task_context() {
        return Err((IoThrottleStatus::WouldBlock, 0));
    }
    for _ in 0..4 {
        let cgid = crate::process::current_authoritative_io_cgroup_id();
        if let Some(mut lease) = try_acquire_io_lease_nonblocking_for_device(cgid, dev, bytes, op) {
            let live_cgid = crate::process::current_authoritative_io_cgroup_id();
            if live_cgid == lease.origin_cgroup_id() {
                return Ok(lease);
            }
            lease.cancel_at_ns(io_throttle_now_ns());
            continue;
        }
        let now_ns = io_throttle_now_ns();
        let mut probe = AsyncIoReservation::new_for_device(bytes, op, dev);
        match probe.try_advance_at(cgid, now_ns) {
            AsyncIoStep::Admitted(mut lease) => {
                let live_cgid = crate::process::current_authoritative_io_cgroup_id();
                if live_cgid == lease.origin_cgroup_id() {
                    return Ok(lease);
                }
                lease.cancel_at_ns(io_throttle_now_ns());
                continue;
            }
            AsyncIoStep::Pending { wait_until_ns } => {
                probe.cancel_at(now_ns);
                return Err((IoThrottleStatus::WouldBlock, wait_until_ns));
            }
            AsyncIoStep::OriginMissing => continue,
        }
    }
    Err((
        IoThrottleStatus::WouldBlock,
        io_throttle_now_ns().saturating_add(1_000),
    ))
}

/// Acquire a hierarchical `io.max` charge lease for the current task's
/// authoritative cgroup and explicit backing device `dev`.
///
/// Set `allow_ptrace_stop = true` only from direct syscall contexts (NOT page
/// fault handlers or async workqueue workers).
pub fn acquire_io_lease_current_for_device(
    bytes: u64,
    op: IoDirection,
    dev: IoDeviceKey,
    allow_ptrace_stop: bool,
) -> Result<IoChargeLease, IoThrottleStatus> {
    // Reject non-task / IRQ / softirq / preempt-disabled contexts BEFORE
    // touching any blocking `PROCESS_TABLE` / PCB / cgroup locks.
    if !crate::process::current_context_is_basic_task_context() {
        return Err(IoThrottleStatus::WouldBlock);
    }
    if in_nonblocking_io_throttle_scope() {
        return match try_acquire_io_lease_nonblocking_current_for_device(bytes, op, dev) {
            Ok(lease) => Ok(lease),
            Err((status, wait_until)) => {
                if wait_until > 0 {
                    note_nonblocking_io_throttle_deferred(wait_until);
                }
                Err(status)
            }
        };
    }
    acquire_io_lease_inner_with_ptrace(
        bytes,
        op,
        dev,
        crate::process::current_authoritative_io_cgroup_id,
        io_throttle_now_ns,
        io_throttle_fatal_signal_pending,
        |res| io_throttle_handle_ptrace_stop(allow_ptrace_stop, res),
        crate::process::current_task_can_sleep_for_io,
        |until_ns, now_ns| sleep_io_throttle_until(until_ns, now_ns, allow_ptrace_stop),
    )
}

/// Acquire a hierarchical `io.max` charge lease for the current task's
/// authoritative cgroup (wildcard/aggregate device).
pub fn acquire_io_lease_current(
    bytes: u64,
    op: IoDirection,
    allow_ptrace_stop: bool,
) -> Result<IoChargeLease, IoThrottleStatus> {
    acquire_io_lease_current_for_device(bytes, op, IoDeviceKey::WILDCARD, allow_ptrace_stop)
}

/// Acquire a hierarchical `io.max` charge lease for an explicit `cgroup_id`.
pub fn acquire_io_lease(
    cgroup_id: CgroupId,
    bytes: u64,
    op: IoDirection,
) -> Result<IoChargeLease, IoThrottleStatus> {
    if !crate::process::current_context_is_basic_task_context() {
        return Err(IoThrottleStatus::WouldBlock);
    }
    acquire_io_lease_inner(
        bytes,
        op,
        || cgroup_id,
        io_throttle_now_ns,
        io_throttle_fatal_signal_pending,
        || false,
        crate::process::current_task_can_sleep_for_io,
        |until_ns, now_ns| sleep_io_throttle_until(until_ns, now_ns, false),
    )
}

/// Block until IO tokens are available (process context only, outside device
/// and filesystem locks).
///
/// Sleeps until tokens refill and exits promptly with `IoThrottleStatus::Interrupted`
/// if a fatal signal (e.g. `SIGKILL`) becomes pending.
pub fn wait_for_io_window(cgroup_id: CgroupId, bytes: u64, op: IoDirection) -> IoThrottleStatus {
    match acquire_io_lease(cgroup_id, bytes, op) {
        Ok(mut lease) => {
            // Legacy callers call `record_io_completion()` separately and expect
            // tokens to remain consumed when `Allowed` is returned.
            lease.settled = true;
            IoThrottleStatus::Allowed
        }
        Err(status) => status,
    }
}

/// Record IO completion statistics after a successful transfer along the
/// hierarchical ancestor chain.
pub fn record_io_completion(cgroup_id: CgroupId, bytes: u64, op: IoDirection) {
    if bytes == 0 {
        return;
    }

    let bump = |cgroup: &CgroupNode| {
        if cgroup.id == 0 || cgroup.controllers.contains(CgroupControllers::IO) {
            match op {
                IoDirection::Read => {
                    cgroup
                        .stats
                        .io_read_bytes
                        .fetch_add(bytes, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                    cgroup.stats.io_read_ios.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                    record_device_io_stat(cgroup, IoDeviceKey::WILDCARD, bytes, 0, 1, 0, 0, 0);
                }
                IoDirection::Write => {
                    cgroup
                        .stats
                        .io_write_bytes
                        .fetch_add(bytes, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                    cgroup.stats.io_write_ios.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                    record_device_io_stat(cgroup, IoDeviceKey::WILDCARD, 0, bytes, 0, 1, 0, 0);
                }
            }
        }
    };

    if cgroup_id == 0 {
        bump(&ROOT_CGROUP);
        return;
    }

    // Process-context only (outside device and filesystem locks): use a
    // blocking read lock so completed I/O stats are never silently dropped
    // during concurrent cgroup creation/deletion.
    let registry = CGROUP_REGISTRY.read();
    let mut depth: u32 = 0;
    let mut cur_id = Some(cgroup_id);
    while let Some(id) = cur_id {
        let cgroup: &CgroupNode = if id == 0 {
            &ROOT_CGROUP
        } else if let Some(arc) = registry.get(&id) {
            arc
        } else {
            break;
        };
        bump(cgroup);
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cur_id = cgroup.parent_id;
    }
}

// ============================================================================
// CPU Controller Integration (cpu.max enforcement)
// ============================================================================

/// Charge CPU time and enforce cpu.max quota.
///
/// Called from the scheduler's tick handler to account CPU usage against
/// the cgroup's quota and check for throttling.
///
/// # Safety Note
///
/// This function is called in IRQ context (timer interrupt handler), so it
/// uses `try_lookup_cgroup` for the registry and `try_lock()` on every
/// `limits` mutex (a blocking acquisition would self-deadlock against a
/// same-CPU IRQs-enabled holder). It also must NOT heap-allocate (the
/// allocator lock may be held by the interrupted context) — the chain
/// snapshot below is a fixed `MAX_CGROUP_DEPTH`-bounded stack array.
///
/// # Phase structure (R170-3 FIX — contention can never drop accounting)
///
/// The old single-pass walk could return its contention fallback MID-WALK,
/// after some nodes had already accumulated, and that fallback was
/// indistinguishable from a genuine throttle — so the tick handler silently
/// LOST the tick's delta on every induced registry/limits contention
/// (the R170-3 cpu.max evasion; the prior comment's claim that contention
/// "preserves isolation" was false — it preserved the PREEMPT but dropped
/// the ACCOUNTING). Now:
///
/// * **Phase A** — non-blocking entry lookup; contention ⇒
///   `ContentionDeferred` (nothing accumulated).
/// * **Phase B** — collect the CPU-controller chain (`parent()` Weak
///   upgrades, no registry) and snapshot every `cpu.max` via `try_lock`
///   BEFORE any accumulation; any contention ⇒ `ContentionDeferred`
///   (still nothing accumulated).
/// * **Phase C** — accumulate per node with NO early returns.
///
/// `ContentionDeferred` therefore GUARANTEES zero accumulation, and the tick
/// handler re-folds the delta into the per-PCB quota debt to land on a later
/// tick (see `Process::cpu_quota_debt_ns` / `flush_cpu_quota_debt`), while
/// still preempting exactly like `Throttled`. Residual (documented): a
/// deferred delta can land one quota period later (per-period windows do not
/// carry debt across refresh, mirroring Linux cpu.max semantics), so
/// SUSTAINED multi-period adversarial contention still under-enforces within
/// the contended periods — the durable fix is removing L5 from the tick path
/// entirely (D-R170-CPU-L5 cached `Arc<CgroupNode>` on the PCB).
///
/// # Arguments
///
/// * `cgroup_id` - The cgroup to charge
/// * `delta_ns` - CPU time consumed (nanoseconds)
/// * `now_ns` - Current time (nanoseconds since boot)
///
/// # Returns
///
/// * `Unlimited` - No CPU controller or cpu.max configured
/// * `Allowed` - Quota available, time has been charged
/// * `Throttled(until_ns)` - Quota exceeded/coasting; the delta was accumulated
/// * `ContentionDeferred(retry_ns)` - lock contention; NOTHING was accumulated
pub fn charge_cpu_quota(cgroup_id: CgroupId, delta_ns: u64, now_ns: u64) -> CpuQuotaStatus {
    if delta_ns == 0 {
        return CpuQuotaStatus::Allowed;
    }

    // Global lock-free fast path (sched-4): when no cgroup on the host has a
    // finite `cpu.max` and none is frozen, skip registry and node locks entirely.
    if ACTIVE_CPU_QUOTA_COUNT.load(Ordering::Acquire) == 0
        && ANY_CGROUP_FROZEN.load(Ordering::Acquire) == 0
    {
        return CpuQuotaStatus::Unlimited;
    }

    // Fast path for root cgroup (id=0): borrow `&ROOT_CGROUP` directly without
    // touching `CGROUP_REGISTRY` or cloning/dropping any `CgroupArc`.
    if cgroup_id == 0 {
        return charge_cpu_quota_borrowed(None, &ROOT_CGROUP, delta_ns, now_ns);
    }

    // Phase A (R169-2 FIX, D1-CGROUP-IRQ-L5): hold `CGROUP_REGISTRY.try_read()`
    // across the entire IRQ-context quota walk so every `&CgroupNode` stays
    // pinned in the registry with ZERO `Arc::clone`, `Weak::upgrade`, or
    // `CgroupArc::drop` (avoiding `CgroupArcAllocator::deallocate` in ISR).
    #[cfg(test)]
    hotpath_test_counters::inc_registry_reads();
    let Some(registry) = CGROUP_REGISTRY.try_read() else {
        return CpuQuotaStatus::ContentionDeferred(
            now_ns.saturating_add(LOCK_CONTENTION_THROTTLE_NS),
        );
    };
    let Some(origin) = registry.get(&cgroup_id) else {
        return CpuQuotaStatus::ContentionDeferred(
            now_ns.saturating_add(LOCK_CONTENTION_THROTTLE_NS),
        );
    };

    charge_cpu_quota_borrowed(Some(&registry), origin, delta_ns, now_ns)
}

// Keep the snapshot/charge phases separate from registry admission. This also
// permits deterministic hosted tests of the later locks without a competing
// registry writer obscuring which phase is exercised.
const LOCK_CONTENTION_THROTTLE_NS: u64 = 10_000_000; // 10ms retry hint

fn charge_cpu_quota_borrowed(
    registry: Option<&AdmittedMap<CgroupId, CgroupArc>>,
    origin: &CgroupNode,
    delta_ns: u64,
    now_ns: u64,
) -> CpuQuotaStatus {
    // Phase B: collect the quota-bearing chain and detect hierarchical freeze
    // using lock-free atomic mirrors (`has_finite_limit` / `frozen`) BEFORE any
    // accumulation or mutex acquisition. Fixed-size stack storage — IRQ context,
    // no heap, zero `limits.try_lock()`, zero `CgroupArc` refcount mutations.
    let any_frozen = ANY_CGROUP_FROZEN.load(Ordering::Acquire) != 0;
    let mut is_frozen = false;
    let mut chain: [Option<&CgroupNode>; (MAX_CGROUP_DEPTH as usize) + 1] =
        [None; (MAX_CGROUP_DEPTH as usize) + 1];
    let mut chain_len: usize = 0;
    {
        let mut depth: u32 = 0;
        let mut cur: Option<&CgroupNode> = Some(origin);
        while let Some(cgroup) = cur {
            if any_frozen && cgroup.frozen.load(Ordering::Acquire) {
                is_frozen = true;
            }
            if cgroup.controllers.contains(CgroupControllers::CPU)
                && cgroup.cpu_quota.has_finite_limit()
            {
                chain[chain_len] = Some(cgroup);
                chain_len += 1;
            }
            if depth >= MAX_CGROUP_DEPTH {
                break;
            }
            depth = depth.saturating_add(1);
            cur = match cgroup.parent_id {
                Some(0) => Some(&ROOT_CGROUP),
                Some(pid) => registry.and_then(|reg| reg.get(&pid).map(|arc| &**arc)),
                None => None,
            };
        }
    }

    if chain_len == 0 {
        return if is_frozen {
            CpuQuotaStatus::Throttled(u64::MAX)
        } else {
            CpuQuotaStatus::Unlimited
        };
    }

    // Phase C: pre-acquire ALL `chain_len` leaf `CpuQuotaState::inner` locks
    // in child-to-parent order before mutating any node. Any contention drops
    // all guards with ZERO partial accumulation and returns `ContentionDeferred`.
    let mut guards: [Option<spin::MutexGuard<'_, CpuQuotaInner>>; (MAX_CGROUP_DEPTH as usize) + 1] =
        core::array::from_fn(|_| None);
    for (idx, slot) in chain.iter().take(chain_len).enumerate() {
        let Some(cgroup) = slot else {
            continue;
        };
        #[cfg(test)]
        hotpath_test_counters::inc_quota_locks();
        match cgroup.cpu_quota.inner.try_lock() {
            Some(g) => guards[idx] = Some(g),
            None => {
                drop(guards);
                return CpuQuotaStatus::ContentionDeferred(
                    now_ns.saturating_add(LOCK_CONTENTION_THROTTLE_NS),
                );
            }
        }
    }

    let mut overall_throttle_until: u64 = 0;
    for (idx, slot) in chain.iter().take(chain_len).enumerate() {
        let (Some(cgroup), Some(inner)) = (slot, guards[idx].as_mut()) else {
            continue;
        };
        let until = cgroup
            .cpu_quota
            .charge_under_guard(inner, delta_ns, now_ns, false);
        if until != 0 {
            note_throttle_expiry(until);
            overall_throttle_until = overall_throttle_until.max(until);
        }
    }
    drop(guards);

    if overall_throttle_until != 0 {
        record_psi_stall_hierarchical_borrowed(
            registry,
            origin,
            PsiResource::Cpu,
            delta_ns,
            delta_ns,
        );
        CpuQuotaStatus::Throttled(if is_frozen {
            u64::MAX
        } else {
            overall_throttle_until
        })
    } else if is_frozen {
        CpuQuotaStatus::Throttled(u64::MAX)
    } else {
        CpuQuotaStatus::Allowed
    }
}

#[cfg(test)]
fn charge_cpu_quota_for_origin(origin: CgroupArc, delta_ns: u64, now_ns: u64) -> CpuQuotaStatus {
    // Phase B: collect the quota-bearing chain and detect hierarchical freeze
    // using lock-free atomic mirrors (`has_finite_limit` / `frozen`) BEFORE any
    // accumulation or mutex acquisition.
    let any_frozen = ANY_CGROUP_FROZEN.load(Ordering::Acquire) != 0;
    let mut is_frozen = false;
    let mut chain: [Option<CgroupArc>; (MAX_CGROUP_DEPTH as usize) + 1] =
        core::array::from_fn(|_| None);
    let mut chain_len: usize = 0;
    {
        let mut depth: u32 = 0;
        let mut cursor = Some(origin.clone());
        while let Some(cgroup) = cursor {
            if any_frozen && cgroup.frozen.load(Ordering::Acquire) {
                is_frozen = true;
            }
            if cgroup.controllers.contains(CgroupControllers::CPU)
                && cgroup.cpu_quota.has_finite_limit()
            {
                chain[chain_len] = Some(cgroup.clone());
                chain_len += 1;
            }
            if depth >= MAX_CGROUP_DEPTH {
                break;
            }
            depth = depth.saturating_add(1);
            cursor = cgroup.parent();
        }
    }

    if chain_len == 0 {
        return if is_frozen {
            CpuQuotaStatus::Throttled(u64::MAX)
        } else {
            CpuQuotaStatus::Unlimited
        };
    }

    // Phase C: pre-acquire ALL `chain_len` leaf `CpuQuotaState::inner` locks
    // in child-to-parent order before mutating any node. Any contention drops
    // all guards with ZERO partial accumulation and returns `ContentionDeferred`.
    let mut guards: [Option<spin::MutexGuard<'_, CpuQuotaInner>>; (MAX_CGROUP_DEPTH as usize) + 1] =
        core::array::from_fn(|_| None);
    for (idx, slot) in chain.iter().take(chain_len).enumerate() {
        let Some(cgroup) = slot else {
            continue;
        };
        match cgroup.cpu_quota.inner.try_lock() {
            Some(g) => guards[idx] = Some(g),
            None => {
                drop(guards);
                return CpuQuotaStatus::ContentionDeferred(
                    now_ns.saturating_add(LOCK_CONTENTION_THROTTLE_NS),
                );
            }
        }
    }

    let mut overall_throttle_until: u64 = 0;
    for (idx, slot) in chain.iter().take(chain_len).enumerate() {
        let (Some(cgroup), Some(inner)) = (slot, guards[idx].as_mut()) else {
            continue;
        };
        let until = cgroup
            .cpu_quota
            .charge_under_guard(inner, delta_ns, now_ns, false);
        if until != 0 {
            note_throttle_expiry(until);
            overall_throttle_until = overall_throttle_until.max(until);
        }
    }
    drop(guards);

    if overall_throttle_until != 0 {
        record_psi_stall_hierarchical(&origin, PsiResource::Cpu, delta_ns, delta_ns);
        CpuQuotaStatus::Throttled(if is_frozen {
            u64::MAX
        } else {
            overall_throttle_until
        })
    } else if is_frozen {
        CpuQuotaStatus::Throttled(u64::MAX)
    } else {
        CpuQuotaStatus::Allowed
    }
}

/// Synchronously land a contention-deferred CPU-quota debt on its
/// ORIGIN cgroup's quota windows. PROCESS-CONTEXT ONLY — uses the blocking
/// `lookup_cgroup` and blocking `limits.lock()` (legal under a held Process
/// lock: the established Process → cgroup order).
///
/// Called from the three places a PCB's debt tag would otherwise go stale,
/// each AFTER taking (read + zero) the debt fields under the held Process
/// lock so a concurrent `on_clock_tick` can never re-fold the same ns:
/// `sys_cgroup_attach` and the cgroupfs `cgroup.procs` migration (both before
/// re-pointing `proc.cgroup_id`), and `terminate_process` (exit).
pub fn flush_cpu_quota_debt(cgroup_id: CgroupId, debt_ns: u64, now_ns: u64) {
    if debt_ns == 0 {
        return;
    }
    let mut depth: u32 = 0;
    let mut cursor = lookup_cgroup(cgroup_id);
    while let Some(cgroup) = cursor {
        if cgroup.controllers.contains(CgroupControllers::CPU) {
            let until = cgroup.cpu_quota.charge_blocking_debt(debt_ns, now_ns);
            if until != 0 {
                note_throttle_expiry(until);
            }
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = cgroup.parent();
    }
}

/// Fast-path check if a cgroup (or any ancestor) is currently throttled,
/// optionally arming `note_cpu`'s replenishment deadline tracker.
///
/// Safe to call with interrupts disabled (scheduler context): uses non-blocking
/// `try_lookup_cgroup` and `try_lock` with a lock-free mirror fallback.
pub fn cpu_quota_is_throttled_for_cpu(
    cgroup_id: CgroupId,
    now_ns: u64,
    note_cpu: Option<usize>,
) -> Option<u64> {
    let any_frozen = ANY_CGROUP_FROZEN.load(Ordering::Acquire) != 0;
    match try_cpu_quota_is_throttled_for_cpu(cgroup_id, now_ns, note_cpu, any_frozen) {
        Ok(until) => until,
        Err(()) if any_frozen => {
            // Fail closed when any cgroup is frozen and the registry write
            // lock is transiently held, so a frozen task cannot sneak onto a CPU.
            let retry = now_ns.saturating_add(1_000_000);
            if let Some(cpu) = note_cpu {
                note_throttle_expiry_on_cpu(cpu, retry);
            }
            Some(retry)
        }
        Err(()) => None,
    }
}

// Distinguish registry contention from a completed scheduler probe. The public
// IRQ-facing wrapper alone applies the existing contention fallback and arms
// its retry deadline. A failed probe has no deadline-tracker side effects.
#[inline]
fn try_cpu_quota_is_throttled_for_cpu(
    cgroup_id: CgroupId,
    now_ns: u64,
    note_cpu: Option<usize>,
    any_frozen: bool,
) -> Result<Option<u64>, ()> {
    // Global lock-free fast path (sched-4): when no cgroup has a finite
    // `cpu.max` and none is frozen, zero locks and zero refcount touches.
    if ACTIVE_CPU_QUOTA_COUNT.load(Ordering::Acquire) == 0 && !any_frozen {
        return Ok(None);
    }

    let mut is_frozen = false;
    let mut finite_until: u64 = 0;

    if cgroup_id == 0 {
        // Borrow `&ROOT_CGROUP` directly without `Arc::clone` or registry lock.
        if any_frozen && ROOT_CGROUP.frozen.load(Ordering::Acquire) {
            is_frozen = true;
        }
        if ROOT_CGROUP.controllers.contains(CgroupControllers::CPU) {
            if let Some(until) = ROOT_CGROUP.cpu_quota.try_check_throttled(now_ns) {
                finite_until = finite_until.max(until);
            }
        }
    } else {
        #[cfg(test)]
        hotpath_test_counters::inc_registry_reads();
        let registry = CGROUP_REGISTRY.try_read().ok_or(())?;
        let mut cursor: Option<&CgroupNode> = registry.get(&cgroup_id).map(|arc| &**arc);
        let mut depth: u32 = 0;

        while let Some(cgroup) = cursor {
            if any_frozen && cgroup.frozen.load(Ordering::Acquire) {
                is_frozen = true;
            }
            if cgroup.controllers.contains(CgroupControllers::CPU) {
                if let Some(until) = cgroup.cpu_quota.try_check_throttled(now_ns) {
                    finite_until = finite_until.max(until);
                }
            }

            if depth >= MAX_CGROUP_DEPTH {
                break;
            }
            depth = depth.saturating_add(1);
            cursor = match cgroup.parent_id {
                Some(0) => Some(&ROOT_CGROUP),
                Some(pid) => registry.get(&pid).map(|arc| &**arc),
                None => None,
            };
        }
    }

    Ok(if finite_until != 0 {
        if let Some(cpu) = note_cpu {
            note_throttle_expiry_on_cpu(cpu, finite_until);
        }
        Some(if is_frozen { u64::MAX } else { finite_until })
    } else if is_frozen {
        // Frozen without a finite cpu.max deadline: do NOT arm a periodic timer;
        // `set_frozen(false)` explicitly wakes CPUs on thaw.
        Some(u64::MAX)
    } else {
        None
    })
}

/// Memory protection tier for a cgroup under OOM selection (`memory.min` / `memory.low`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryProtection {
    None,
    LowProtected,
    MinProtected,
}

/// Lock-free, non-blocking check of whether `cgroup_id` is currently protected
/// by hierarchical `memory.min` or `memory.low`.
///
/// Matches Linux cgroup v2 (`mm/page_counter.c`): root (`id == 0`) carries no
/// protection, and effective `emin`/`elow` is hierarchically bounded by EVERY
/// non-root ancestor along the path (`emin = min(self.min, parent.emin)`), so a
/// child cannot grant itself protection unless every non-root ancestor grants it
/// and remains within its own protection threshold.
pub fn memory_protection_state(cgroup_id: CgroupId) -> MemoryProtection {
    if cgroup_id == 0 {
        return MemoryProtection::None;
    }
    let Some(origin) = try_lookup_cgroup(cgroup_id) else {
        return MemoryProtection::None;
    };
    memory_protection_for_origin(origin)
}

fn memory_protection_for_origin(origin: CgroupArc) -> MemoryProtection {
    let origin_cur = origin.stats.memory_current.load(Ordering::Acquire);
    let mut eff_min = u64::MAX;
    let mut eff_low = u64::MAX;
    let mut min_satisfied = true;
    let mut low_satisfied = true;
    let mut cursor = Some(origin);
    let mut depth: u32 = 0;
    while let Some(cgroup) = cursor {
        if cgroup.id == 0 {
            break;
        }
        if !cgroup.controllers.contains(CgroupControllers::MEMORY) {
            return MemoryProtection::None;
        }
        let cur = cgroup.stats.memory_current.load(Ordering::Acquire);
        let min_lim = cgroup.memory_min_atomic.load(Ordering::Acquire);
        let low_lim = cgroup.memory_low_atomic.load(Ordering::Acquire);
        eff_min = eff_min.min(min_lim);
        eff_low = eff_low.min(low_lim);
        if min_lim == 0 || cur > min_lim {
            min_satisfied = false;
        }
        if low_lim == 0 || cur > low_lim {
            low_satisfied = false;
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = cgroup.parent();
    }
    if min_satisfied && eff_min != 0 && origin_cur <= eff_min {
        MemoryProtection::MinProtected
    } else if low_satisfied && eff_low != 0 && origin_cur <= eff_low {
        MemoryProtection::LowProtected
    } else {
        MemoryProtection::None
    }
}

/// Non-blocking hierarchical recording of a `memory.low` protection breach
/// across `cgroup_id` and its `MEMORY`-enabled ancestors up to root.
pub fn record_memory_low_event(cgroup_id: CgroupId) {
    let mut cursor = try_lookup_cgroup(cgroup_id);
    let mut depth: u32 = 0;
    while let Some(cgroup) = cursor {
        if cgroup.controllers.contains(CgroupControllers::MEMORY) {
            cgroup.stats.record_memory_low();
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = cgroup.parent();
    }
}

/// Lock-free queue of cgroup IDs (encoded as `id + 1`, `0` = empty) that have
/// breached `memory.high` and need asynchronous per-memcg reclaim by `kswapd0`.
const HIGH_RECLAIM_QUEUE_LEN: usize = 16;
static HIGH_RECLAIM_SLOTS: [AtomicU64; HIGH_RECLAIM_QUEUE_LEN] =
    [const { AtomicU64::new(0) }; HIGH_RECLAIM_QUEUE_LEN];
static HIGH_RECLAIM_PENDING: AtomicBool = AtomicBool::new(false);
static HIGH_RECLAIM_OVERFLOW: AtomicBool = AtomicBool::new(false);

/// Record an over-`memory.high` breach lock-free (safe from `#PF`, IRQ, or
/// under `CGROUP_REGISTRY.read()`) and wake `kswapd0` asynchronously.
///
/// Retries empty slots on CAS contention and latches `HIGH_RECLAIM_OVERFLOW`
/// if the bounded ring is full so `kswapd0` rescans live cgroups without
/// dropping any over-`memory.high` tenant.
#[inline]
pub fn note_memory_high_breach(cgroup_id: CgroupId) {
    let encoded = cgroup_id.wrapping_add(1);
    if encoded == 0 {
        return;
    }
    let mut inserted = false;
    for _attempt in 0..2 {
        let mut saw_empty = false;
        for slot in &HIGH_RECLAIM_SLOTS {
            let cur = slot.load(Ordering::Acquire);
            if cur == encoded {
                inserted = true;
                break;
            }
            if cur == 0 {
                saw_empty = true;
                if slot
                    .compare_exchange(0, encoded, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    inserted = true;
                    break;
                }
            }
        }
        if inserted || !saw_empty {
            break;
        }
    }
    if !inserted {
        HIGH_RECLAIM_OVERFLOW.store(true, Ordering::Release);
    }
    HIGH_RECLAIM_PENDING.store(true, Ordering::Release);
    let _ = mm::reclaim::wakeup_kswapd();
}

/// Return `true` when at least one cgroup has breached `memory.high` and awaits
/// background per-memcg reclaim in `kswapd0`.
#[inline]
pub fn has_pending_high_reclaim() -> bool {
    HIGH_RECLAIM_PENDING.load(Ordering::Acquire) || HIGH_RECLAIM_OVERFLOW.load(Ordering::Acquire)
}

/// Check whether `node` equals `ancestor_id` or has `ancestor_id` in its parent chain.
#[inline]
fn is_in_cgroup_subtree(node: &CgroupArc, ancestor_id: CgroupId) -> bool {
    if node.id == ancestor_id {
        return true;
    }
    if ancestor_id == 0 {
        return true;
    }
    let mut depth: u32 = 0;
    let mut cursor = node.parent();
    while let Some(cur) = cursor {
        if cur.id == ancestor_id {
            return true;
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = cur.parent();
    }
    false
}

/// Collect the next batch (up to `out.len()`) of live cgroup IDs in
/// `root_cgroup_id`'s subtree with `id > after_id` (or `>= 0` when `None`),
/// advancing `after_id` so callers can traverse arbitrarily wide subtrees
/// (up to `MAX_CGROUPS = 4096`) with zero heap allocation.
fn collect_subtree_ids_batch(
    root_cgroup_id: CgroupId,
    after_id: &mut Option<CgroupId>,
    out: &mut [CgroupId],
) -> usize {
    if out.is_empty() {
        return 0;
    }
    let mut count = 0usize;
    let registry = CGROUP_REGISTRY.read();
    let range = match *after_id {
        Some(prev) => (
            core::ops::Bound::Excluded(prev),
            core::ops::Bound::Unbounded,
        ),
        None => (core::ops::Bound::Unbounded, core::ops::Bound::Unbounded),
    };
    for (&id, node) in registry.range(range) {
        if node.deleted.load(Ordering::Acquire) {
            continue;
        }
        if is_in_cgroup_subtree(node, root_cgroup_id) {
            out[count] = id;
            count += 1;
            *after_id = Some(id);
            if count >= out.len() {
                break;
            }
        }
    }
    count
}

/// Collect `cgroup_id` and its live descendants into `out` without heap allocation.
pub fn collect_subtree_ids(cgroup_id: CgroupId, out: &mut [CgroupId]) -> usize {
    let mut cursor = None;
    collect_subtree_ids_batch(cgroup_id, &mut cursor, out)
}

/// Proactively reclaim up to `target_bytes` from `cgroup_id` and its complete
/// subtree (Linux cgroup v2 `memory.reclaim` / `memory.high` local reclaim),
/// traversing arbitrarily wide subtrees in bounded zero-heap batches.
///
/// Reclaims clean file-cache pages first, then swaps out cold anonymous pages
/// and cold `tmpfs`/shmem pages belonging to the subtree. Returns the number of
/// bytes actually reclaimed.
pub fn reclaim_cgroup_memory(cgroup_id: CgroupId, target_bytes: u64) -> Result<u64, CgroupError> {
    let cgroup = lookup_cgroup(cgroup_id).ok_or(CgroupError::NotFound)?;
    if cgroup.deleted.load(Ordering::Acquire) {
        return Err(CgroupError::NotFound);
    }
    if cgroup_id != 0 && !cgroup.controllers.contains(CgroupControllers::MEMORY) {
        return Err(CgroupError::ControllerDisabled);
    }
    if target_bytes == 0 {
        return Ok(0);
    }

    const MAX_PAGES_PER_RECLAIM: usize = 4096;
    let target_pages = usize::try_from(target_bytes.div_ceil(mm::PAGE_SIZE as u64))
        .unwrap_or(MAX_PAGES_PER_RECLAIM)
        .clamp(1, MAX_PAGES_PER_RECLAIM);

    const SUBTREE_BATCH_CAP: usize = 64;
    let mut ids = [0u64; SUBTREE_BATCH_CAP];
    let mut reclaimed_pages = 0usize;

    // N-23: Run a two-pass hierarchical reclaim across all 3 channels:
    // Pass 0 respects both `memory.min` and `memory.low`; Pass 1 runs only if
    // Pass 0 fell short AND skipped `memory.low`-protected pages (still always
    // honoring `memory.min`).
    let mut any_low_skipped = false;
    for pass in 0..2 {
        let ignore_low = pass == 1;
        if ignore_low && (reclaimed_pages >= target_pages || !any_low_skipped) {
            break;
        }

        // Channel 1: clean page-cache pages across the complete subtree.
        let mut cursor = None;
        loop {
            if reclaimed_pages >= target_pages {
                break;
            }
            let n = collect_subtree_ids_batch(cgroup_id, &mut cursor, &mut ids);
            if n == 0 {
                break;
            }
            let (file_reclaimed, low_skipped) =
                mm::page_cache::reclaim_cgroup_subtree_pages_with_low(
                    &ids[..n],
                    target_pages - reclaimed_pages,
                    ignore_low,
                );
            reclaimed_pages = reclaimed_pages.saturating_add(file_reclaimed);
            if low_skipped > 0 {
                any_low_skipped = true;
            }
            if n < SUBTREE_BATCH_CAP {
                break;
            }
        }

        // Channel 2: if still short and swap is active, swap out cold anonymous pages across the subtree.
        if reclaimed_pages < target_pages && crate::swap::has_active_swap() {
            let mut cursor = None;
            loop {
                if reclaimed_pages >= target_pages || !crate::swap::has_active_swap() {
                    break;
                }
                let n = collect_subtree_ids_batch(cgroup_id, &mut cursor, &mut ids);
                if n == 0 {
                    break;
                }
                let (anon_swapped, low_skipped) = crate::swap::swap_out_cgroup_subtree_anon(
                    &ids[..n],
                    target_pages - reclaimed_pages,
                    ignore_low,
                );
                reclaimed_pages = reclaimed_pages.saturating_add(anon_swapped);
                if low_skipped > 0 {
                    any_low_skipped = true;
                }
                if n < SUBTREE_BATCH_CAP {
                    break;
                }
            }
        }

        // Channel 3: if still short and swap is active, swap out cold tmpfs/shmem pages across the subtree.
        if reclaimed_pages < target_pages && crate::swap::has_active_swap() {
            let mut cursor = None;
            loop {
                if reclaimed_pages >= target_pages || !crate::swap::has_active_swap() {
                    break;
                }
                let n = collect_subtree_ids_batch(cgroup_id, &mut cursor, &mut ids);
                if n == 0 {
                    break;
                }
                let (shmem_swapped, low_skipped) = crate::swap::reclaim_shmem_pages(
                    Some(&ids[..n]),
                    target_pages - reclaimed_pages,
                    ignore_low,
                );
                reclaimed_pages = reclaimed_pages.saturating_add(shmem_swapped);
                if low_skipped > 0 {
                    any_low_skipped = true;
                }
                if n < SUBTREE_BATCH_CAP {
                    break;
                }
            }
        }
    }

    if reclaimed_pages > 0 {
        mm::reclaim::record_memcg_reclaimed(reclaimed_pages as u64);
    }

    Ok((reclaimed_pages as u64).saturating_mul(mm::PAGE_SIZE as u64))
}

fn reclaim_over_high_cgroup(cg_id: CgroupId) -> usize {
    const MAX_HIGH_EXCESS_BYTES: u64 = 16 * 1024 * 1024;
    let Some(cg) = lookup_cgroup(cg_id) else {
        return 0;
    };
    if cg.deleted.load(Ordering::Acquire) {
        return 0;
    }
    let (_, high_opt) = cg.memory_limits_atomic();
    let Some(high) = high_opt else {
        return 0;
    };
    let cur = cg.stats.memory_current.load(Ordering::Acquire);
    if cur <= high {
        return 0;
    }
    let excess = (cur - high).min(MAX_HIGH_EXCESS_BYTES);
    match reclaim_cgroup_memory(cg_id, excess) {
        Ok(reclaimed_bytes) => (reclaimed_bytes / mm::PAGE_SIZE as u64) as usize,
        Err(_) => 0,
    }
}

/// Drain pending over-`memory.high` cgroups in safe lock-free `kswapd0` context,
/// reclaiming each cgroup's excess over `memory.high`. If the lock-free queue
/// overflowed, performs a bounded full-registry rescan so no cgroup is dropped.
pub fn drain_pending_high_reclaim_cgroups() -> usize {
    let had_pending = HIGH_RECLAIM_PENDING.swap(false, Ordering::AcqRel);
    let had_overflow = HIGH_RECLAIM_OVERFLOW.swap(false, Ordering::AcqRel);
    if !had_pending && !had_overflow {
        return 0;
    }
    let mut total_pages = 0usize;
    for slot in &HIGH_RECLAIM_SLOTS {
        let encoded = slot.swap(0, Ordering::AcqRel);
        if encoded == 0 {
            continue;
        }
        let cg_id = encoded.wrapping_sub(1);
        total_pages = total_pages.saturating_add(reclaim_over_high_cgroup(cg_id));
    }
    if had_overflow {
        const SCAN_BATCH: usize = 16;
        let mut after_id: Option<CgroupId> = None;
        loop {
            let mut batch = [0u64; SCAN_BATCH];
            let mut len = 0usize;
            {
                let registry = CGROUP_REGISTRY.read();
                let range = match after_id {
                    Some(prev) => (
                        core::ops::Bound::Excluded(prev),
                        core::ops::Bound::Unbounded,
                    ),
                    None => (core::ops::Bound::Unbounded, core::ops::Bound::Unbounded),
                };
                for (&id, node) in registry.range(range) {
                    after_id = Some(id);
                    if node.deleted.load(Ordering::Acquire) {
                        continue;
                    }
                    let (_, high_opt) = node.memory_limits_atomic();
                    if let Some(high) = high_opt {
                        if node.stats.memory_current.load(Ordering::Acquire) > high {
                            batch[len] = id;
                            len += 1;
                            if len >= SCAN_BATCH {
                                break;
                            }
                        }
                    }
                }
            }
            if len == 0 {
                break;
            }
            for &cg_id in &batch[..len] {
                total_pages = total_pages.saturating_add(reclaim_over_high_cgroup(cg_id));
            }
            if len < SCAN_BATCH {
                break;
            }
        }
    }
    total_pages
}

fn page_cache_memcg_protection_bridge(cgroup_id: u64) -> mm::page_cache::MemcgProtection {
    match memory_protection_state(cgroup_id) {
        MemoryProtection::None => mm::page_cache::MemcgProtection::None,
        MemoryProtection::LowProtected => mm::page_cache::MemcgProtection::Low,
        MemoryProtection::MinProtected => mm::page_cache::MemcgProtection::Min,
    }
}

/// Wire `kernel_core::cgroup`'s `memory.min` / `memory.low` protection state and
/// breach counter into `mm::PAGE_CACHE` global reclaim.
pub fn register_page_cache_protection_hooks() {
    mm::page_cache::register_memcg_protection_hooks(
        page_cache_memcg_protection_bridge,
        record_memory_low_event,
    );
}

/// Handle a cgroup v2 OOM kill event (allocation-free, try-lock only):
/// - increments `memory.events` `oom_kill` along the victim's cgroup chain
/// - records hierarchical memory PSI stall
/// - if `memory.oom.group == 1` on the victim's cgroup or any non-root ancestor,
///   terminates all peer tasks in the highest enabled `memory.oom.group` boundary.
pub fn on_oom_kill_event(cgroup_id: CgroupId, victim_pid: usize, exit_code: i32) {
    let Some(origin) = try_lookup_cgroup(cgroup_id) else {
        return;
    };
    on_oom_kill_event_for_origin(origin, victim_pid, exit_code);
}

fn on_oom_kill_event_for_origin(origin: CgroupArc, victim_pid: usize, exit_code: i32) {
    record_psi_stall_hierarchical(&origin, PsiResource::Memory, 2_000_000, 2_000_000);

    let mut oom_group_root: Option<CgroupArc> = None;
    let mut cursor = Some(origin);
    let mut depth: u32 = 0;
    while let Some(cgroup) = cursor {
        if cgroup.controllers.contains(CgroupControllers::MEMORY) {
            cgroup.stats.record_memory_oom_kill();
            if cgroup.id != 0 && cgroup.memory_oom_group_atomic.load(Ordering::Acquire) {
                oom_group_root = Some(cgroup.clone());
            }
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = cgroup.parent();
    }

    let Some(group_node) = oom_group_root else {
        return;
    };

    // Allocation-free, zero-truncation DFS across the entire oom.group subtree:
    // depth is strictly bounded by `MAX_CGROUP_DEPTH`, so a fixed stack of
    // `(CgroupArc, Option<CgroupId> /* last child cursor */)` visits every
    // descendant cgroup (up to `MAX_CGROUPS`), and each node's processes are
    // drained and killed in 64-PID batches strictly outside `node.processes`.
    const OOM_PEER_BATCH: usize = 64;
    const DFS_STACK_CAP: usize = MAX_CGROUP_DEPTH as usize + 2;
    let mut dfs_stack: [(Option<CgroupArc>, Option<CgroupId>); DFS_STACK_CAP] =
        core::array::from_fn(|_| (None, None));
    let mut stack_len = 1usize;
    let mut visited = 0usize;
    let now_tick = crate::get_ticks();
    dfs_stack[0] = (Some(group_node), None);

    while stack_len > 0 && visited < MAX_CGROUPS {
        let top = stack_len - 1;
        let is_first_visit = dfs_stack[top].1.is_none();
        if is_first_visit {
            visited += 1;
            // Kill every peer task attached directly to this cgroup in bounded batches.
            let mut last_tid: Option<TaskId> = None;
            loop {
                let mut peer_pids = [0usize; OOM_PEER_BATCH];
                let mut peer_count = 0usize;
                let mut more = false;
                if let Some(node) = dfs_stack[top].0.as_ref() {
                    if let Some(procs) = node.processes.try_lock() {
                        for &tid in procs.iter() {
                            if last_tid.is_some_and(|prev| tid <= prev) {
                                continue;
                            }
                            if peer_count >= OOM_PEER_BATCH {
                                more = true;
                                break;
                            }
                            last_tid = Some(tid);
                            if let Ok(pid) = usize::try_from(tid) {
                                if pid > 1 && pid != victim_pid {
                                    peer_pids[peer_count] = pid;
                                    peer_count += 1;
                                }
                            }
                        }
                    }
                }
                for &pid in &peer_pids[..peer_count] {
                    if let Some(Some(proc_arc)) = crate::process::try_get_process(pid) {
                        let post = if let Some(mut proc) = proc_arc.try_lock() {
                            // Match Linux `oom_kill_memcg_member`: never kill init (PID/TGID 1),
                            // kernel threads (`memory_space == 0`), or OOM-immune tasks (`oom_score_adj <= -1000`).
                            if proc.pid <= 1
                                || proc.tgid <= 1
                                || proc.memory_space == 0
                                || proc.oom_score_adj <= -1000
                            {
                                crate::process::FatalExitPost::None
                            } else {
                                let p = crate::process::request_process_exit_locked(
                                    &mut proc, exit_code, now_tick,
                                );
                                if p != crate::process::FatalExitPost::None {
                                    crate::process::record_deferred_sigkill_locked(&mut proc);
                                }
                                p
                            }
                        } else {
                            crate::process::FatalExitPost::None
                        };
                        let _ = crate::process::finish_process_exit_request(post);
                    }
                }
                if !more {
                    break;
                }
            }
        }

        // Advance to the next child cgroup using the sorted `CgroupId` cursor.
        // Snapshot only the next `child_id` under `node.children.try_lock()`,
        // release `node.children`, and THEN resolve via `CGROUP_REGISTRY` so we
        // never nest `CGROUP_REGISTRY` inside `node.children` and never skip a
        // child subtree on transient registry write contention.
        let mut next_child: Option<(CgroupId, CgroupArc)> = None;
        loop {
            let candidate_id: Option<CgroupId> = {
                let last_child = dfs_stack[top].1;
                let mut cid = None;
                if let Some(node) = dfs_stack[top].0.as_ref() {
                    if let Some(children) = node.children.try_lock() {
                        for &child_id in children.iter() {
                            if last_child.is_some_and(|prev| child_id <= prev) {
                                continue;
                            }
                            cid = Some(child_id);
                            break;
                        }
                    }
                }
                cid
            };
            let Some(child_id) = candidate_id else {
                break;
            };
            dfs_stack[top].1 = Some(child_id);
            // Retry briefly if another CPU transiently holds `CGROUP_REGISTRY.write()`.
            let mut resolved = None;
            for _ in 0..8 {
                if let Some(reg) = CGROUP_REGISTRY.try_read() {
                    resolved = reg.get(&child_id).cloned();
                    break;
                }
                core::hint::spin_loop();
            }
            if let Some(child_arc) = resolved {
                next_child = Some((child_id, child_arc));
                break;
            }
        }

        if let Some((_, child_arc)) = next_child {
            if stack_len < DFS_STACK_CAP {
                dfs_stack[stack_len] = (Some(child_arc), None);
                stack_len += 1;
            }
        } else {
            dfs_stack[top] = (None, None);
            stack_len -= 1;
        }
    }
}

/// Convenience wrapper checking `cgroup_id` and arming the current CPU's
/// replenishment tracker when throttled.
#[inline]
pub fn cpu_quota_is_throttled(cgroup_id: CgroupId, now_ns: u64) -> Option<u64> {
    cpu_quota_is_throttled_for_cpu(cgroup_id, now_ns, Some(cpu_local::current_cpu_id()))
}

// ============================================================================
// FILES Controller Self-Test (wired into the boot integration suite)
// ============================================================================

/// In-kernel assertions for the per-cgroup FD budget (`files.max`). Panics on any
/// failure, which `make test` / `make boot-check` detect via the serial log.
///
/// Covers: hierarchical cap enforcement (fail-closed) + ancestor rollback on a
/// deep-level rejection, ancestor propagation, the root `id==0` short-circuit
/// (a root-TARGETED charge is a no-op — note descendant charges still aggregate
/// at root per cgroup-v2 semantics), `migrate_fd_charges` balance across chains,
/// and saturating uncharge. Exercises `try_charge_fds`/`uncharge_fds` directly
/// (no real fd_table) so the engine is validated independently of syscall wiring.
pub fn run_cgroup_fd_budget_self_test() {
    let fds = |n: &CgroupArc| n.stats.fds_current.load(Ordering::SeqCst);

    // Fresh, empty, task-less cgroups under root: A(fds_max=10) ⊃ B(fds_max=4),
    // plus sibling C(fds_max=20). Their counters start at 0 (isolated from any
    // real boot processes in root).
    let a = create_cgroup(0, CgroupControllers::FILES).expect("create A");
    let a_id = a.id();
    a.set_limit(CgroupLimits {
        fds_max: Some(10),
        ..Default::default()
    })
    .expect("set A.files.max");
    let b = create_cgroup(a_id, CgroupControllers::FILES).expect("create B");
    let b_id = b.id();
    b.set_limit(CgroupLimits {
        fds_max: Some(4),
        ..Default::default()
    })
    .expect("set B.files.max");
    let c = create_cgroup(0, CgroupControllers::FILES).expect("create C");
    let c_id = c.id();
    c.set_limit(CgroupLimits {
        fds_max: Some(20),
        ..Default::default()
    })
    .expect("set C.files.max");

    // 1) Charge 3 under B (within B's cap): B and ancestor A both increment.
    try_charge_fds(b_id, 3).expect("charge 3 under B");
    assert_eq!(fds(&b), 3, "B after charge 3");
    assert_eq!(fds(&a), 3, "A (ancestor) after charge 3 under B");

    // 2) Over B's cap (3+2 > 4) → FdsLimitExceeded, and A is NOT left over-charged
    //    (deep-level rejection rolls back the already-charged ancestor).
    assert_eq!(
        try_charge_fds(b_id, 2),
        Err(CgroupError::FdsLimitExceeded),
        "B over-cap must fail-closed"
    );
    assert_eq!(fds(&b), 3, "B unchanged after rejected charge");
    assert_eq!(fds(&a), 3, "A rolled back after B rejection");

    // 3) Charge exactly to B's cap.
    try_charge_fds(b_id, 1).expect("charge 1 to B's cap");
    assert_eq!(fds(&b), 4, "B at cap");
    assert_eq!(fds(&a), 4, "A after B at cap");

    // 4) Root id==0 short-circuit: a root-TARGETED charge changes nothing.
    let root = lookup_cgroup(0).expect("root");
    let root_before = root.stats.fds_current.load(Ordering::SeqCst);
    try_charge_fds(0, 100).expect("root-targeted charge is Ok");
    uncharge_fds(0, 100);
    assert_eq!(
        root.stats.fds_current.load(Ordering::SeqCst),
        root_before,
        "root id=0 charge/uncharge are no-ops"
    );

    // 5) migrate_fd_charges B -> C: move the 4 fds. B's chain (B, A) drops by 4;
    //    C's chain (C) gains 4. (Both chains share root, so root nets 0.)
    migrate_fd_charges(4, b_id, c_id).expect("migrate B->C");
    assert_eq!(fds(&b), 0, "B drained after migrate");
    assert_eq!(fds(&a), 0, "A (B's ancestor) drained after migrate");
    assert_eq!(fds(&c), 4, "C charged after migrate");

    // 6) Saturating uncharge: uncharging more than charged floors at 0.
    uncharge_fds(c_id, 999);
    assert_eq!(fds(&c), 0, "C saturates at 0");

    // Cleanup: delete children before parents (no tasks attached).
    let _ = delete_cgroup(b_id);
    let _ = delete_cgroup(a_id);
    let _ = delete_cgroup(c_id);
}

/// in-kernel self-test for the per-cgroup ephemeral-port budget ARITHMETIC
/// (NET controller, ports.max): hierarchical charge, deep-rejection rollback of
/// the already-charged ancestor, root id==0 exemption, and saturating uncharge.
/// Mirrors the FILES test minus migration — port charges deliberately do NOT
/// migrate on cgroup_attach (they stick to the alloc-time cgroup via
/// "uncharge what you charged"; the net-side MECHANISM is tested in
/// `net::SocketTable::run_per_cgroup_port_budget_self_test`).
pub fn run_cgroup_ports_budget_self_test() {
    let ports = |n: &CgroupArc| n.stats.ports_current.load(Ordering::SeqCst);

    // Fresh, task-less NET cgroups under root: A(ports_max=10) ⊃ B(ports_max=4).
    let a = create_cgroup(0, CgroupControllers::NET).expect("create A");
    let a_id = a.id();
    a.set_limit(CgroupLimits {
        ports_max: Some(10),
        ..Default::default()
    })
    .expect("set A.ports.max");
    let b = create_cgroup(a_id, CgroupControllers::NET).expect("create B");
    let b_id = b.id();
    b.set_limit(CgroupLimits {
        ports_max: Some(4),
        ..Default::default()
    })
    .expect("set B.ports.max");

    // 1) Charge 3 under B (within cap): B and ancestor A both increment.
    try_charge_ports(b_id, 3).expect("charge 3 under B");
    assert_eq!(ports(&b), 3, "B after charge 3");
    assert_eq!(ports(&a), 3, "A (ancestor) after charge 3 under B");

    // 2) Over B's cap (3+2 > 4) -> PortsLimitExceeded; A is NOT left over-charged
    //    (deep-level rejection rolls back the already-charged ancestor).
    assert_eq!(
        try_charge_ports(b_id, 2),
        Err(CgroupError::PortsLimitExceeded),
        "B over-cap must fail-closed"
    );
    assert_eq!(ports(&b), 3, "B unchanged after rejected charge");
    assert_eq!(ports(&a), 3, "A rolled back after B rejection");

    // 3) Charge exactly to B's cap.
    try_charge_ports(b_id, 1).expect("charge 1 to B's cap");
    assert_eq!(ports(&b), 4, "B at cap");
    assert_eq!(ports(&a), 4, "A after B at cap");

    // 4) Root id==0 short-circuit: a root-TARGETED charge/uncharge is a no-op.
    let root = lookup_cgroup(0).expect("root");
    let root_before = root.stats.ports_current.load(Ordering::SeqCst);
    try_charge_ports(0, 100).expect("root-targeted charge is Ok");
    uncharge_ports(0, 100);
    assert_eq!(
        root.stats.ports_current.load(Ordering::SeqCst),
        root_before,
        "root id=0 port charge/uncharge are no-ops"
    );

    // 5) Uncharge what you charged: drop B's 4 — B and ancestor A both decrement.
    uncharge_ports(b_id, 4);
    assert_eq!(ports(&b), 0, "B drained");
    assert_eq!(ports(&a), 0, "A (B's ancestor) drained");

    // 6) Saturating uncharge: over-uncharge floors at 0 (never wraps).
    uncharge_ports(b_id, 999);
    assert_eq!(ports(&b), 0, "B saturates at 0");

    // Cleanup: delete children before parents (no tasks attached).
    let _ = delete_cgroup(b_id);
    let _ = delete_cgroup(a_id);
}

/// in-kernel self-test for the ORIGIN-PINNED delete-gate counters
/// (`ports_pinned`/`fds_pinned`) — the controller-DISABLED-leaf configuration
/// the R169-3 display-counter gate was blind to.
///
/// Covers: (1) a charge keyed to a NET/FILES-disabled leaf pins the LEAF
/// (controller-independent) while the display counters land only on the
/// controller-bearing parent (display semantics unchanged); (2) the
/// delete-gate REJECTS the pinned leaf (`NotEmpty`) even though every display
/// counter on it is 0 — the exact R170-2 leak interleaving, now fail-closed;
/// (3) uncharge keyed to the leaf unpins it and drains the parent's display
/// counters; (4) the drained leaf then deletes cleanly; (5) a rejected charge
/// rolls its pin back; (6) saturating unpin never wraps.
pub fn run_cgroup_disabled_leaf_gate_self_test() {
    let ports_disp = |n: &CgroupArc| n.stats.ports_current.load(Ordering::SeqCst);
    let fds_disp = |n: &CgroupArc| n.stats.fds_current.load(Ordering::SeqCst);
    let ports_pin = |n: &CgroupArc| n.stats.ports_pinned.load(Ordering::SeqCst);
    let fds_pin = |n: &CgroupArc| n.stats.fds_pinned.load(Ordering::SeqCst);

    // P carries NET+FILES+PIDS (with limits); C is a NET/FILES-DISABLED leaf
    // under P — it enables only the PIDS subset (new_child rejects an empty
    // controller set, so "controller-disabled" here means disabled for the
    // NET/FILES families the gate samples — exactly the blind configuration).
    let p = create_cgroup(
        0,
        CgroupControllers::NET | CgroupControllers::FILES | CgroupControllers::PIDS,
    )
    .expect("create P");
    let p_id = p.id();
    p.set_limit(CgroupLimits {
        ports_max: Some(10),
        fds_max: Some(10),
        ..Default::default()
    })
    .expect("set P limits");
    let c = create_cgroup(p_id, CgroupControllers::PIDS).expect("create C");
    let c_id = c.id();

    // 1) Charges keyed to C: display lands on P only; the PIN lands on C.
    try_charge_ports(c_id, 2).expect("charge 2 ports keyed to C");
    try_charge_fds(c_id, 3).expect("charge 3 fds keyed to C");
    assert_eq!(ports_disp(&c), 0, "C display ports stay 0 (controller off)");
    assert_eq!(fds_disp(&c), 0, "C display fds stay 0 (controller off)");
    assert_eq!(ports_disp(&p), 2, "P (NET ancestor) display ports");
    assert_eq!(fds_disp(&p), 3, "P (FILES ancestor) display fds");
    assert_eq!(ports_pin(&c), 2, "C pinned ports (origin-keyed)");
    assert_eq!(fds_pin(&c), 3, "C pinned fds (origin-keyed)");
    assert_eq!(ports_pin(&p), 0, "P not pinned by a C-keyed charge");

    // 2) The delete-gate must REJECT C while pinned (every display counter on
    //    C is 0 — this exact configuration silently leaked before R170-2).
    assert_eq!(
        delete_cgroup(c_id),
        Err(CgroupError::NotEmpty),
        "pinned controller-disabled leaf must be undeletable"
    );
    assert!(lookup_cgroup(c_id).is_some(), "C still registry-resident");

    // 3) Uncharge keyed to C: unpins C and drains P's display counters —
    //    exactly what the pre-R170-2 gate let the delete skip forever.
    uncharge_ports(c_id, 2);
    uncharge_fds(c_id, 3);
    assert_eq!(ports_pin(&c), 0, "C unpinned after port uncharge");
    assert_eq!(fds_pin(&c), 0, "C unpinned after fd uncharge");
    assert_eq!(ports_disp(&p), 0, "P display ports drained");
    assert_eq!(fds_disp(&p), 0, "P display fds drained");

    // 4) The drained leaf deletes cleanly.
    delete_cgroup(c_id).expect("delete drained C");

    // 5) A REJECTED charge rolls its pin back (overcharge through a fresh
    //    NET-disabled leaf: P's ports_max=10 rejects 11).
    let d = create_cgroup(p_id, CgroupControllers::PIDS).expect("create D");
    let d_id = d.id();
    assert_eq!(
        try_charge_ports(d_id, 11),
        Err(CgroupError::PortsLimitExceeded),
        "over-cap charge keyed to D fails closed"
    );
    assert_eq!(ports_pin(&d), 0, "D pin rolled back on rejection");
    assert_eq!(ports_disp(&p), 0, "P display rolled back on rejection");
    delete_cgroup(d_id).expect("delete D");

    // 6) Saturating unpin: over-uncharge floors at 0 (never wraps).
    uncharge_ports(p_id, 999);
    assert_eq!(ports_pin(&p), 0, "P pin saturates at 0");

    let _ = delete_cgroup(p_id);
}

/// in-kernel self-test for the MEMORY delete-gate flip — the
/// memory twin of `run_cgroup_disabled_leaf_gate_self_test` (ports/fds).
///
/// Proves the `delete_cgroup` resource gate now keys deletion on the
/// origin-pinned `mem_pinned` witness, NOT the controller-gated display counter
/// `memory_current`. The decisive configuration is a MEMORY-controller-DISABLED
/// leaf C under a MEMORY-bearing parent P: a charge keyed to C lands its DISPLAY
/// on P (and root) but its PIN on C, so `memory_current(C)` stays permanently 0.
/// Under the OLD gate (`live_mem = memory_current`) the delete of C would have
/// SUCCEEDED while a live ancestor charge was still keyed to C's bare id — the
/// later `uncharge_memory(C, ..)` would then find no node and silently strand
/// P's `+N` forever (the R171-S-R170-2-01 / D-R170-DELETE-GATE-LEAF leak). Under
/// the SLICE-3 gate (`live_mem = mem_pinned`) the leaf is held undeletable until
/// every keyed charge is reconciled, then deletes cleanly. The matched
/// charge/uncharge sequence telescopes exactly, so `MEM_UNPIN_UNDERFLOW` stays 0
/// (a SOUND `mem_pinned == 0` witness, not a saturating-floored one).
pub fn run_cgroup_mem_pinned_delete_gate_self_test() {
    const PAGE: u64 = 0x1000;
    let mem = |n: &CgroupArc| n.stats.memory_current.load(Ordering::SeqCst);
    let pin = |n: &CgroupArc| n.stats.mem_pinned.load(Ordering::SeqCst);

    // Clear the shared tripwire so any over-uncharge surplus is attributable to
    // THIS test's matched sequence.
    let _ = mem_unpin_underflow_take();

    // P carries MEMORY (with a generous memory.max) + PIDS; C is a MEMORY-DISABLED
    // leaf under P (new_child rejects an empty controller set, so PIDS-only =
    // "MEMORY-disabled for the family the gate samples" — the exact blind config).
    let p =
        create_cgroup(0, CgroupControllers::MEMORY | CgroupControllers::PIDS).expect("create P");
    let p_id = p.id();
    p.set_limit(CgroupLimits {
        memory_max: Some(4096 * PAGE),
        ..Default::default()
    })
    .expect("set P.memory.max");
    let c = create_cgroup(p_id, CgroupControllers::PIDS).expect("create C");
    let c_id = c.id();
    let bytes = 7 * PAGE;

    // 1) Charge keyed to C: the DISPLAY lands on P (the MEMORY ancestor) only;
    //    the PIN lands on the ORIGIN node C. C's own display stays 0.
    try_charge_memory(c_id, bytes).expect("charge bytes keyed to MEMORY-disabled leaf C");
    assert_eq!(
        mem(&c),
        0,
        "C display memory stays 0 (MEMORY controller off)"
    );
    assert_eq!(
        pin(&c),
        bytes,
        "C mem_pinned tracks the live origin-keyed charge"
    );
    assert_eq!(
        mem(&p),
        bytes,
        "P (MEMORY ancestor) display absorbs C's charge"
    );
    assert_eq!(
        pin(&p),
        0,
        "P is NOT origin-pinned by a C-keyed charge (pin is origin-keyed)"
    );

    // 2) THE SLICE-3 FIX: the delete-gate must REJECT C while it is pinned, even
    //    though every display counter on C is 0 — the exact configuration that
    //    silently leaked under the pre-SLICE-3 `memory_current` gate.
    assert_eq!(
        delete_cgroup(c_id),
        Err(CgroupError::NotEmpty),
        "pinned MEMORY-disabled leaf must be undeletable (gate keys on mem_pinned)"
    );
    assert!(
        lookup_cgroup(c_id).is_some(),
        "C still registry-resident after refused delete"
    );

    // 3) Uncharge keyed to C: unpins the ORIGIN C and drains P's display — exactly
    //    the reconciliation the pre-SLICE-3 gate let the delete skip forever.
    uncharge_memory(c_id, bytes);
    assert_eq!(pin(&c), 0, "C unpinned after memory uncharge");
    assert_eq!(
        mem(&p),
        0,
        "P display memory drained after C's charge is uncharged"
    );
    assert_eq!(
        mem_unpin_underflow_take(),
        0,
        "matched charge/uncharge telescopes exactly (Σpin == Σunpin, floor never fires)"
    );

    // 4) The reconciled leaf now deletes cleanly; P (never origin-pinned, now
    //    childless) deletes after it.
    delete_cgroup(c_id).expect("delete reconciled C");
    delete_cgroup(p_id).expect("delete P");
    let _ = mem_unpin_underflow_take();
}

/// in-kernel self-test for the page-table-frame kmem accounting. The pt
/// charge rides the MEMORY controller (try_charge_memory / uncharge_memory /
/// migrate_memory_charges) EXACTLY like the mmap DATA charge, so this exercises
/// those primitives over the same hierarchy / migration / exit / fork balance
/// points that sys_mmap's pt charge, compute_cgroup_charged_bytes (migration),
/// free_process_resources (exit), and fork_inner (fork) depend on — including the
/// INV-5 trap that the MEMORY controller (unlike files/ports/vfs_dir) does NOT
/// exempt the root cgroup. Root counters carry live boot charges, so root
/// assertions use DELTAS; fresh task-less children start at 0 (absolute).
///
/// Every step now ALSO asserts the origin-keyed
/// `mem_pinned` (the controller-independent delete-gate counter) telescopes in
/// lockstep — origin-only on charge, re-homed on migrate, telescoped to 0 on the
/// fork-lump↔child-exit pair and on rollback, root-non-exempt. The PROOF artifact
/// that gated the SLICE-3 gate flip was the over-uncharge TRIPWIRE assertion: steps
/// 1-7 (all MATCHED sequences) must leave `MEM_UNPIN_UNDERFLOW == 0`, proving
/// Σunpin == Σpin (a SOUND `mem_pinned == 0` witness) rather than merely
/// Σunpin >= Σpin (which saturating unpin would otherwise mask); step 8's
/// deliberate over-uncharge then MUST trip it, proving the tripwire detects the
/// masking it guards against.
pub fn run_cgroup_pt_kmem_self_test() {
    const PAGE: u64 = 0x1000;
    let mem = |n: &CgroupArc| n.stats.memory_current.load(Ordering::SeqCst);
    // origin-pin reader (controller-independent delete-gate
    // counter, twin of fds_pinned/ports_pinned).
    let pin = |n: &CgroupArc| n.stats.mem_pinned.load(Ordering::SeqCst);

    // Clear the process-wide
    // over-uncharge tripwire so this test's MATCHED charge/uncharge sequences can
    // PROVE Σunpin == Σpin (tripwire stays 0), not merely Σunpin >= Σpin (which
    // mem_pinned == 0 alone admits under saturating unpin). A nonzero tripwire at
    // any matched-step assertion below is an over-uncharge accounting regression.
    let _ = mem_unpin_underflow_take();

    // Fresh, empty, task-less MEMORY cgroups under root:
    // A(memory.max=64 pages) ⊃ B(memory.max=8 pages), sibling C(memory.max=64 pages).
    let a = create_cgroup(0, CgroupControllers::MEMORY).expect("create A");
    let a_id = a.id();
    a.set_limit(CgroupLimits {
        memory_max: Some(64 * PAGE),
        ..Default::default()
    })
    .expect("set A.memory.max");
    let b = create_cgroup(a_id, CgroupControllers::MEMORY).expect("create B");
    let b_id = b.id();
    b.set_limit(CgroupLimits {
        memory_max: Some(8 * PAGE),
        ..Default::default()
    })
    .expect("set B.memory.max");
    let c = create_cgroup(a_id, CgroupControllers::MEMORY).expect("create C");
    let c_id = c.id();
    c.set_limit(CgroupLimits {
        memory_max: Some(64 * PAGE),
        ..Default::default()
    })
    .expect("set C.memory.max");

    // 1) FORCED PT charge + ANCESTOR propagation. charge_memory_forced is how
    //    sys_mmap records the page-table-frame kmem (the frame count is known only
    //    AFTER map_to runs ⇒ soft cap per IM-14). Charge 6 PT pages under B.
    charge_memory_forced(b_id, 6 * PAGE);
    assert_eq!(mem(&b), 6 * PAGE, "B after forced PT charge");
    assert_eq!(
        mem(&a),
        6 * PAGE,
        "A (ancestor) after forced PT charge under B"
    );
    // The forced charge PINS the ORIGIN (B) — and ONLY the origin,
    // controller-independently. The pin does NOT propagate to the ancestor A
    // (unlike the display counter, which the controller walk pushes up the
    // chain). This is the origin-keyed semantics the delete-gate now samples.
    assert_eq!(
        pin(&b),
        6 * PAGE,
        "B mem_pinned after forced PT charge (origin)"
    );
    assert_eq!(
        pin(&a),
        0,
        "A mem_pinned stays 0 (pin is origin-keyed, not hierarchical)"
    );

    // 2) SOFT overshoot: a forced PT charge NEVER rejects, even past memory.max.
    //    6 + 4 = 10 > B.max(8) is ALLOWED — the frames physically exist, and
    //    over-count is the safe direction (bounded by one mmap's tiny pt delta in
    //    practice). Both B and the ancestor A rise.
    charge_memory_forced(b_id, 4 * PAGE);
    assert_eq!(
        mem(&b),
        10 * PAGE,
        "B forced past memory.max (soft, over-count-safe)"
    );
    assert_eq!(mem(&a), 10 * PAGE, "A after forced overshoot under B");
    assert_eq!(
        pin(&b),
        10 * PAGE,
        "B mem_pinned tracks the soft overshoot (origin)"
    );

    // 3) The HARD gate RE-ENFORCES on the NEXT data-style allocation: now that B is
    //    over its max, try_charge_memory (the Phase-1 DATA gate) rejects — so the
    //    soft pt overshoot cannot be parlayed into an unbounded bypass.
    assert_eq!(
        try_charge_memory(b_id, PAGE),
        Err(CgroupError::MemoryLimitExceeded),
        "hard DATA gate re-enforces memory.max after pt overshoot",
    );
    assert_eq!(mem(&b), 10 * PAGE, "B unchanged after rejected hard charge");
    // ROLLBACK-UNPIN proof. The rejected hard charge pinned the
    // origin FIRST, then unpinned the full allocation in its Err arm — so B's pin
    // is UNCHANGED (10 pages), NOT 11. Omitting the rollback-unpin would leave a
    // permanent +1-page pin here (FA-04 undeletability) — caught by this assert.
    assert_eq!(
        pin(&b),
        10 * PAGE,
        "B mem_pinned unchanged after rejected hard charge (rollback-unpin)"
    );

    // 4) ROOT NOT EXEMPT (INV-5 trap): unlike files/ports/vfs_dir, the MEMORY
    //    controller charges the root cgroup. A root-targeted forced charge MUST
    //    move root.memory_current — asserted via delta (root carries live charges).
    let root = lookup_cgroup(0).expect("root");
    let root_before = mem(&root);
    // Root mem_pinned carries permanent boot pins, so use a DELTA.
    // The MEMORY pin (unlike fds/ports, which short-circuit id==0) MUST move for
    // root too — both pin AND unpin are id==0-non-exempt, so root telescopes.
    let root_pin_before = pin(&root);
    charge_memory_forced(0, 5 * PAGE);
    assert_eq!(
        mem(&root),
        root_before + 5 * PAGE,
        "root IS charged (no exemption)"
    );
    assert_eq!(
        pin(&root),
        root_pin_before + 5 * PAGE,
        "root mem_pinned moves (no id==0 exemption)"
    );
    uncharge_memory(0, 5 * PAGE);
    assert_eq!(
        mem(&root),
        root_before,
        "root PT uncharge restores baseline"
    );
    assert_eq!(
        pin(&root),
        root_pin_before,
        "root mem_pinned telescopes back (no id==0 exemption)"
    );

    // 5) MIGRATION TRANSFER (compute_cgroup_charged_bytes path): move B's 10 PT
    //    pages B → C. B's chain (B, A) drops by 10; C's chain (C, A) gains 10. The
    //    shared ancestor A nets 0; B ends at 0, C ends at 10.
    migrate_memory_charges(10 * PAGE, b_id, c_id).expect("migrate PT B→C");
    assert_eq!(mem(&b), 0, "B drained after PT migrate");
    assert_eq!(mem(&c), 10 * PAGE, "C charged after PT migrate");
    assert_eq!(
        mem(&a),
        10 * PAGE,
        "A (shared ancestor) net unchanged by sibling migrate"
    );
    // The pin RE-HOMES via the primitive composition
    // (try_charge_memory(C) pins C, uncharge_memory(B) unpins B) — no bespoke
    // migrate-level pin code. Source pin telescopes to EXACTLY 0 (the migrated
    // `bytes` == B's entire live pin), destination gains it. The shared ancestor
    // A was never pinned (origin-keyed), so it stays 0 across the sibling move.
    assert_eq!(
        pin(&b),
        0,
        "B mem_pinned drained to 0 by migrate source-unpin"
    );
    assert_eq!(
        pin(&c),
        10 * PAGE,
        "C mem_pinned gained by migrate dest-pin"
    );
    assert_eq!(
        pin(&a),
        0,
        "A mem_pinned stays 0 (origin-keyed, not hierarchical)"
    );

    // 6) EXIT BALANCE: last-exit uncharge of C's PT returns the chain to baseline.
    uncharge_memory(c_id, 10 * PAGE);
    assert_eq!(mem(&c), 0, "C drained after exit uncharge");
    assert_eq!(mem(&a), 0, "A drained after C exit uncharge");
    assert_eq!(
        pin(&c),
        0,
        "C mem_pinned telescopes to 0 after exit uncharge"
    );

    // 7) FORK == EXIT balance (per-process +X / -X): fork charges the inherited
    //    child PT to the PARENT cgroup with the HARD gate (the value is known
    //    pre-fork ⇒ hard per IM-14); the child's last-exit uncharge cancels it.
    try_charge_memory(a_id, 6 * PAGE).expect("fork: charge inherited child PT to parent cgroup");
    assert_eq!(mem(&a), 6 * PAGE, "A after fork PT charge");
    // The fork lump pins the PARENT-cgroup origin (here a_id).
    assert_eq!(
        pin(&a),
        6 * PAGE,
        "A mem_pinned after fork PT charge (parent-cgroup origin)"
    );
    uncharge_memory(a_id, 6 * PAGE); // child last-exit
    assert_eq!(
        mem(&a),
        0,
        "A back to baseline: fork PT charge cancelled by child exit"
    );
    // The fork-lump pin telescopes to 0 against the child's exit
    // uncharge AT THE SAME ORIGIN — proving the amount-asymmetry (1 lump add vs
    // N exit subs) is harmless for a COUNTER (telescopes on Σ equality), refuting
    // the historical FA-04 objection at the delete-gate (cgroup.rs:1822-1833).
    assert_eq!(
        pin(&a),
        0,
        "A mem_pinned telescopes to 0: fork lump cancelled by child exit"
    );

    // ── M2-1 SLICE-2 PROOF CHECKPOINT (lens SATURATING-UNPIN-MASKING) ──
    // EVERY step above (1-7) was a MATCHED charge/uncharge sequence. If the pin
    // truly telescopes (Σunpin == Σpin) then NO unpin ever clamped at the floor,
    // so the over-uncharge tripwire MUST read 0. This distinguishes a genuine
    // telescope from a masked over-uncharge — which `mem_pinned == 0` alone
    // CANNOT do under saturating unpin. Assert-then-CLEAR so the deliberate
    // step-8 saturation below starts from a known-zero tripwire.
    //
    // The tripwire is process-wide; like the absolute `mem(&x)==0` assertions on
    // fresh cgroups already in this test, it relies on the boot-quiescent
    // single-CPU init context (no concurrent memory uncharge from userspace,
    // which has not started yet). This is the same contract every cgroup
    // self-test here already assumes.
    assert_eq!(
        mem_unpin_underflow_take(),
        0,
        "M2-1 SLICE-2: matched charge/uncharge sequences (steps 1-7) telescoped \
         WITHOUT any saturating over-uncharge — mem_pinned==0 is a SOUND witness, \
         not merely a saturation artifact",
    );

    // 8) SATURATING uncharge (DELIBERATE over-uncharge): over-uncharge floors
    //    memory_current AND mem_pinned at 0 (never drives them below true usage →
    //    never a downstream memory.max bypass; for the pin, the transiently-LENIENT
    //    direction — never the FA-04 permanently-blocked direction). A starts
    //    reconciled at 0, so uncharging 999 pages is a pure saturation demo.
    uncharge_memory(a_id, 999 * PAGE);
    assert_eq!(mem(&a), 0, "A saturates at 0 on over-uncharge");
    assert_eq!(
        pin(&a),
        0,
        "A mem_pinned saturates at 0 on over-uncharge (lenient direction)"
    );
    // And CRUCIALLY — the tripwire FIRED on this deliberate
    // over-uncharge (pre-value 0 < 999 pages ⇒ the whole amount was absorbed by
    // the floor). This proves the tripwire actually DETECTS the masking that
    // step-8 demonstrates: had a real double-uncharge bug existed in steps 1-7 it
    // would have been caught above, NOT silently floored to mem_pinned==0.
    assert_eq!(
        mem_unpin_underflow_take(),
        999 * PAGE,
        "M2-1 SLICE-2: the tripwire detects the deliberate step-8 over-uncharge \
         (mem_pinned==0 ALONE would have masked it)",
    );

    // Cleanup: delete children before parents (no tasks attached).
    let _ = delete_cgroup(b_id);
    let _ = delete_cgroup(c_id);
    let _ = delete_cgroup(a_id);
}

/// item7 SLICE 4: matched-sequence telescoping self-test for the user-stack
/// demand-grow charge lane — the cgroup-level proof that `try_grow_user_stack`'s
/// accounting leaves NO stranded `mem_pinned` (the FA-04 failure mode: a grow charged
/// to a bucket teardown/compute never read would strand `mem_pinned>0` at exit and wedge
/// `delete_cgroup` forever).
///
/// The grow primitive HARD-charges the grow DATA (`try_charge_memory`, committed into
/// `elf_charged_bytes`) and SOFT-charges the page-table-frame kmem (`charge_memory_forced`
/// + `record_pt_charge`); a process exit uncharges BOTH lanes via `uncharge_memory` (the
/// DATA via the `elf_charged_bytes` teardown leg at `free_process_resources:4992`). This
/// drives those EXACT primitives over the grow → migrate → exit → rollback lifecycle and
/// asserts the origin-keyed pin telescopes to 0 with `MEM_UNPIN_UNDERFLOW == 0` (a SOUND
/// witness — Σunpin == Σpin — not a saturating-floored one). Panics on failure.
pub fn run_stack_grow_cgroup_self_test() {
    run_fault_memory_charge_self_test();

    const PAGE: u64 = 0x1000;
    let mem = |n: &CgroupArc| n.stats.memory_current.load(Ordering::SeqCst);
    let pin = |n: &CgroupArc| n.stats.mem_pinned.load(Ordering::SeqCst);

    // Clear the process-wide over-uncharge tripwire so the matched sequences below PROVE
    // Σunpin == Σpin (tripwire stays 0), not merely Σunpin >= Σpin.
    let _ = mem_unpin_underflow_take();

    // A(memory.max=256 pages) ⊃ B(leaf), sibling C — all fresh, task-less.
    let a = create_cgroup(0, CgroupControllers::MEMORY).expect("create A");
    let a_id = a.id();
    a.set_limit(CgroupLimits {
        memory_max: Some(256 * PAGE),
        ..Default::default()
    })
    .expect("set A.memory.max");
    let b = create_cgroup(a_id, CgroupControllers::MEMORY).expect("create B");
    let b_id = b.id();
    let c = create_cgroup(a_id, CgroupControllers::MEMORY).expect("create C");
    let c_id = c.id();

    // A grow of 4 DATA pages whose page-table materialization pulled 1 PT-frame page.
    const DATA: u64 = 4 * PAGE;
    const PT: u64 = PAGE;

    // 1) GROW: HARD DATA charge (try_charge_memory — committed into elf_charged_bytes by
    //    commit_stack_grow) + SOFT PT charge (charge_memory_forced). Both lanes pin B's
    //    origin and propagate the display counter to the ancestor A.
    try_charge_memory(b_id, DATA).expect("grow: HARD DATA charge within memory.max");
    charge_memory_forced(b_id, PT);
    assert_eq!(mem(&b), DATA + PT, "B after grow DATA+PT charge");
    assert_eq!(mem(&a), DATA + PT, "A (ancestor) after grow under B");
    assert_eq!(pin(&b), DATA + PT, "B mem_pinned after grow (origin-keyed)");
    assert_eq!(
        pin(&a),
        0,
        "A mem_pinned stays 0 (origin-keyed, not hierarchical)"
    );

    // 2) MIGRATE B→C (compute_cgroup_charged_bytes path): the grown footprint moves with
    //    the task. B drains to 0; C gains DATA+PT; shared ancestor A nets unchanged.
    migrate_memory_charges(DATA + PT, b_id, c_id).expect("migrate grown footprint B→C");
    assert_eq!(mem(&b), 0, "B drained after migrate");
    assert_eq!(mem(&c), DATA + PT, "C charged after migrate");
    assert_eq!(mem(&a), DATA + PT, "A net unchanged by sibling migrate");
    assert_eq!(
        pin(&b),
        0,
        "B mem_pinned drained to 0 by migrate source-unpin"
    );
    assert_eq!(
        pin(&c),
        DATA + PT,
        "C mem_pinned gained by migrate dest-pin"
    );

    // 3) EXIT/TEARDOWN: last-exit uncharges BOTH lanes — the DATA via the elf_charged_bytes
    //    teardown leg, the PT via free_process_resources' pt leg. Both route through
    //    uncharge_memory; the pin telescopes to EXACTLY 0 (FA-04 closed: no stranded pin).
    uncharge_memory(c_id, DATA); // elf_charged_bytes teardown uncharge
    uncharge_memory(c_id, PT); // pt teardown uncharge
    assert_eq!(mem(&c), 0, "C drained after exit uncharge");
    assert_eq!(mem(&a), 0, "A drained after C exit uncharge");
    assert_eq!(
        pin(&c),
        0,
        "C mem_pinned telescopes to 0 after exit — the FA-04 property: a stack-growing \
         exit strands NO pin, so delete_cgroup stays openable"
    );

    // 4) ROLLBACK (map-failure / ENOMEM after the DATA charge): the grow charged DATA then
    //    its error arm uncharged it to the CURRENT cgroup — a matched +DATA/-DATA pair that
    //    must telescope with no residual pin.
    try_charge_memory(b_id, DATA).expect("rollback: provisional DATA charge");
    assert_eq!(
        pin(&b),
        DATA,
        "B pinned by the provisional grow DATA charge"
    );
    uncharge_memory(b_id, DATA); // map-fail rollback uncharge
    assert_eq!(mem(&b), 0, "B drained after rollback uncharge");
    assert_eq!(pin(&b), 0, "B mem_pinned telescopes to 0 after rollback");

    // PROOF CHECKPOINT: every step above was a MATCHED charge/uncharge sequence, so if the
    // grow lane truly telescopes NO unpin ever clamped at the floor ⇒ the tripwire reads 0.
    assert_eq!(
        mem_unpin_underflow_take(),
        0,
        "M0-7 SLICE 4: the stack-grow charge lane telescopes WITHOUT any saturating \
         over-uncharge — mem_pinned==0 is a SOUND witness (no FA-04 strand)",
    );

    // Cleanup: delete children before parents (no tasks attached).
    let _ = delete_cgroup(b_id);
    let _ = delete_cgroup(c_id);
    let _ = delete_cgroup(a_id);
}

/// Focused receipt tests for rollback, limit rejection, partial DATA
/// refund, PT ownership transfer, and try-lock contention.
fn run_fault_memory_charge_self_test() {
    const PAGE: u64 = 0x1000;
    let mem = |node: &CgroupArc| node.stats.memory_current.load(Ordering::SeqCst);
    let pin = |node: &CgroupArc| node.stats.mem_pinned.load(Ordering::SeqCst);
    let _ = mem_unpin_underflow_take();

    let parent = create_cgroup(0, CgroupControllers::MEMORY).expect("fault charge parent");
    parent
        .set_limit(CgroupLimits {
            memory_max: Some(64 * PAGE),
            ..Default::default()
        })
        .expect("fault charge parent limit");
    let leaf = create_cgroup(parent.id(), CgroupControllers::MEMORY).expect("fault charge leaf");

    // An armed receipt owns the complete charge and Drop rolls it back exactly.
    {
        let receipt = FaultMemoryCharge::try_new(leaf.id(), 4 * PAGE).expect("initial DATA charge");
        assert_eq!(receipt.charged_bytes(), 4 * PAGE);
        assert_eq!(mem(&leaf), 4 * PAGE);
        assert_eq!(mem(&parent), 4 * PAGE);
        assert_eq!(pin(&leaf), 4 * PAGE);
    }
    assert_eq!(mem(&leaf), 0, "Drop rolls back leaf DATA");
    assert_eq!(mem(&parent), 0, "Drop rolls back ancestor DATA");
    assert_eq!(pin(&leaf), 0, "Drop rolls back the origin pin");

    // A contended limit lock fails before any counter or origin pin changes.
    let held_limit = leaf.limits.lock();
    assert!(matches!(
        FaultMemoryCharge::try_new(leaf.id(), PAGE),
        Err(FaultChargeError::Contended)
    ));
    assert_eq!(mem(&leaf), 0);
    assert_eq!(mem(&parent), 0);
    assert_eq!(pin(&leaf), 0);
    drop(held_limit);

    // PT addition rejection rolls back only that delta and preserves the DATA
    // reservation already owned by the transaction.
    leaf.set_limit(CgroupLimits {
        memory_max: Some(6 * PAGE),
        ..Default::default()
    })
    .expect("tight fault charge limit");
    {
        let mut receipt =
            FaultMemoryCharge::try_new(leaf.id(), 4 * PAGE).expect("DATA below tight limit");
        assert_eq!(
            receipt.try_add(3 * PAGE),
            Err(FaultChargeError::LimitExceeded)
        );
        assert_eq!(receipt.charged_bytes(), 4 * PAGE);
        assert_eq!(mem(&leaf), 4 * PAGE);
        assert_eq!(mem(&parent), 4 * PAGE);
        assert_eq!(pin(&leaf), 4 * PAGE);
    }
    assert_eq!(mem(&leaf), 0);
    assert_eq!(mem(&parent), 0);
    assert_eq!(pin(&leaf), 0);

    // Model 8 DATA + 2 PT pages, then a five-page unused DATA suffix. The
    // committed owner is exactly 3 DATA + 2 PT pages and teardown telescopes it.
    leaf.set_limit(CgroupLimits {
        memory_max: Some(32 * PAGE),
        ..Default::default()
    })
    .expect("raise fault charge limit");
    let mut receipt = FaultMemoryCharge::try_new(leaf.id(), 8 * PAGE).expect("eight DATA pages");
    receipt.try_add(2 * PAGE).expect("two PT pages");
    receipt.refund(5 * PAGE).expect("unused DATA suffix");
    assert_eq!(receipt.charged_bytes(), 5 * PAGE);
    assert_eq!(mem(&leaf), 5 * PAGE);
    assert_eq!(mem(&parent), 5 * PAGE);
    assert_eq!(pin(&leaf), 5 * PAGE);
    receipt.commit();
    uncharge_memory(leaf.id(), 5 * PAGE);
    assert_eq!(mem(&leaf), 0);
    assert_eq!(mem(&parent), 0);
    assert_eq!(pin(&leaf), 0);
    assert_eq!(
        mem_unpin_underflow_take(),
        0,
        "fault receipt matched sequences never trigger the underflow tripwire"
    );

    let _ = delete_cgroup(leaf.id());
    let _ = delete_cgroup(parent.id());
}

/// in-kernel self-test that the
/// origin-keyed `mem_pinned` aggregate is PER-PROCESS-EXACT under MULTI-PROCESS
/// CO-RESIDENCY, and that the saturating-unpin floor NEVER fires when ONE of N
/// co-resident processes migrates out.
///
/// WHY THIS IS THE LOAD-BEARING CASE the rest of the suite does NOT cover:
/// `run_cgroup_pt_kmem_self_test` migrates a cgroup that holds EXACTLY the
/// migrated amount (one notional process), so its source unpin drains the source
/// to 0 — it can never reveal whether the migration unpin is *bounded by the
/// migrating process's share* or whether it over-unpins and floors. The ONLY
/// configuration where the saturating floor (`saturating_sub` in
/// `unpin_origin_mem`) could MASK a real residual is `mem_pinned(S) > 0` AFTER a
/// migration: if migration unpinned MORE than the migrating process's
/// `compute(P)`, it would clamp S's aggregate LOW and silently strand the
/// co-resident processes' pins — and (post SLICE-3 gate flip) let S be deleted
/// while live charges keyed to it remain (the FA-09-adjacent under-count
/// failure). This test proves that does NOT happen: migration unpins EXACTLY
/// `compute(P)` (== the `bytes` arg, `<= mem_pinned(S)`), so `mem_pinned(S)`
/// lands on the precise residual `Σ_{j≠i} compute(proc_j)`, the floor never
/// fires, and the `MEM_UNPIN_UNDERFLOW` tripwire stays 0.
///
/// MODEL: two "processes" X and Y co-resident in source S (two independent
/// `try_charge_memory(s_id, ·)` calls, exactly as two live PIDs each charge their
/// own footprint to their shared current cgroup). Migrate ONLY X to D, then drain
/// each surviving process via its own last-exit `uncharge_memory`. Every step
/// asserts the origin pin, the controller-walked display counter, AND the
/// over-uncharge tripwire, so a future implementation that over-unpins on
/// migration (the masked-residual bug) FAILS here instead of silently passing a
/// `mem_pinned == 0` witness.
pub fn run_cgroup_mem_pinned_coresidency_self_test() {
    const PAGE: u64 = 0x1000;
    let mem = |n: &CgroupArc| n.stats.memory_current.load(Ordering::SeqCst);
    let pin = |n: &CgroupArc| n.stats.mem_pinned.load(Ordering::SeqCst);

    // Clear the shared tripwire so any over-uncharge surplus is attributable to
    // THIS test (read-and-cleared at each matched-sequence checkpoint below).
    let _ = mem_unpin_underflow_take();

    // Fresh, task-less MEMORY hierarchy under root:
    //   A (parent, generous memory.max) ⊃ { S (source), D (dest) }  — siblings.
    // A is the SHARED ancestor: every charge to S or D also moves A's display, so
    // A is exactly where a co-resident over-unpin would corrupt the shared total.
    let a = create_cgroup(0, CgroupControllers::MEMORY).expect("create A");
    let a_id = a.id();
    a.set_limit(CgroupLimits {
        memory_max: Some(1024 * PAGE),
        ..Default::default()
    })
    .expect("set A.memory.max");
    let s = create_cgroup(a_id, CgroupControllers::MEMORY).expect("create S");
    let s_id = s.id();
    s.set_limit(CgroupLimits {
        memory_max: Some(512 * PAGE),
        ..Default::default()
    })
    .expect("set S.memory.max");
    let d = create_cgroup(a_id, CgroupControllers::MEMORY).expect("create D");
    let d_id = d.id();
    d.set_limit(CgroupLimits {
        memory_max: Some(512 * PAGE),
        ..Default::default()
    })
    .expect("set D.memory.max");

    // Two DISTINCT per-process footprints (X != Y so a residual of the WRONG
    // process is detectable — a same-size pair could alias an over-unpin).
    let x: u64 = 7 * PAGE; // "process X" compute
    let y: u64 = 11 * PAGE; // "process Y" compute (co-resident with X in S)

    // 1) CO-RESIDENCY: charge BOTH processes to S (two separate charges, exactly
    //    as two live PIDs in one cgroup each charge their own footprint). The
    //    origin pin AGGREGATES: mem_pinned(S) == x + y.
    try_charge_memory(s_id, x).expect("charge process X to S");
    try_charge_memory(s_id, y).expect("charge process Y to S");
    assert_eq!(
        pin(&s),
        x + y,
        "S pin AGGREGATES both co-resident processes"
    );
    assert_eq!(mem(&s), x + y, "S display aggregates both processes");
    assert_eq!(
        mem(&a),
        x + y,
        "A (shared ancestor) display aggregates both"
    );
    assert_eq!(pin(&d), 0, "D not yet pinned");
    assert_eq!(mem(&d), 0, "D display still 0");
    assert_eq!(
        mem_unpin_underflow_take(),
        0,
        "no over-uncharge during co-resident charge"
    );

    // 2) MIGRATE ONLY PROCESS X: S -> D, transferring exactly compute(X) == x.
    //    migrate_memory_charges(x, s, d) = try_charge_memory(d, x) +
    //    uncharge_memory(s, x). The source unpin subtracts x from S's AGGREGATE
    //    pin (x + y). Because x <= x + y, the saturating floor does NOT engage:
    //    mem_pinned(S) lands on EXACTLY y.
    migrate_memory_charges(x, s_id, d_id).expect("migrate process X: S -> D");

    // THE GAP ASSERTIONS — per-process-exact unpin, floor never fires:
    assert_eq!(
        pin(&s),
        y,
        "S pin == Y: the co-resident process's share SURVIVES (NOT 0, NOT floored)"
    );
    assert_ne!(
        pin(&s),
        0,
        "S must NOT be drained to 0 by a single-process migrate"
    );
    assert_eq!(
        pin(&d),
        x,
        "D pin == X (exactly the migrated process's share)"
    );
    // Display counters telescope identically (S loses x, D gains x; shared A
    // unchanged — a sibling migrate nets 0 on the common ancestor).
    assert_eq!(mem(&s), y, "S display drops to Y after X migrates out");
    assert_eq!(mem(&d), x, "D display rises to X after X migrates in");
    assert_eq!(
        mem(&a),
        x + y,
        "A (shared ancestor) net unchanged by sibling migrate"
    );
    // THE FLOOR-NEVER-FIRED PROOF: the migration's source unpin
    // (uncharge_memory(s, x)) saw pre-value x + y >= x, so unpin_origin_mem never
    // clamped. The tripwire (fires IFF a saturating unpin absorbed a surplus) is
    // 0 — so mem_pinned(S) == y is a TRUE residual, not a floored one. This is
    // the exact distinction the `mem_pinned == 0` witness alone CANNOT make.
    assert_eq!(
        mem_unpin_underflow_take(),
        0,
        "single-process migrate out of a co-resident cgroup NEVER over-unpins (floor never fires)"
    );

    // 3) DRAIN PROCESS Y (its last-exit) from S: uncharge_memory(s, y) unpins the
    //    EXACT residual. S telescopes to 0 cleanly — and only NOW, because Y's pin
    //    was preserved across X's migration. A floored S in step 2 would have made
    //    this exit a NO-OP and stranded Y's display on the ancestor; instead it
    //    reconciles.
    uncharge_memory(s_id, y);
    assert_eq!(
        pin(&s),
        0,
        "S fully reconciled after its last process (Y) exits"
    );
    assert_eq!(mem(&s), 0, "S display drained after Y exits");
    assert_eq!(
        mem(&a),
        x,
        "A retains only the migrated process X (now keyed to D)"
    );

    // 4) DRAIN PROCESS X (its last-exit) from D: uncharge_memory(d, x).
    uncharge_memory(d_id, x);
    assert_eq!(pin(&d), 0, "D reconciled after migrated process X exits");
    assert_eq!(mem(&d), 0, "D display drained");
    assert_eq!(
        mem(&a),
        0,
        "A (shared ancestor) fully drained: every process exited"
    );
    // Σpin (x + y for the two charges, + x for the migrate dest charge) ==
    // Σunpin (x migrate source + y Y-exit + x X-exit). Tripwire confirms NO
    // saturating clamp anywhere in the matched sequence.
    assert_eq!(
        mem_unpin_underflow_take(),
        0,
        "co-residency charge/migrate/dual-exit telescopes exactly (Σpin == Σunpin, no floor)"
    );

    // 5) EXACT-RESIDUAL BOUNDARY: re-charge two co-resident processes to S, then
    //    migrate BOTH out one at a time. After the SECOND migrate the source unpin
    //    is uncharge_memory(s, y) with pre-value EXACTLY y — the boundary case
    //    where residual == unpin amount, which must still NOT trip the floor
    //    (pre == n, not pre < n).
    try_charge_memory(s_id, x).expect("re-charge X to S");
    try_charge_memory(s_id, y).expect("re-charge Y to S");
    assert_eq!(pin(&s), x + y, "S re-aggregates both processes");
    migrate_memory_charges(x, s_id, d_id).expect("migrate X out (1st)");
    assert_eq!(pin(&s), y, "S == Y after first co-resident migrate");
    migrate_memory_charges(y, s_id, d_id).expect("migrate Y out (2nd, exact-residual boundary)");
    assert_eq!(
        pin(&s),
        0,
        "S == 0 after BOTH migrate out (exact telescope, pre == n)"
    );
    assert_eq!(pin(&d), x + y, "D now holds both migrated processes");
    assert_eq!(mem(&a), x + y, "A still holds both (both now keyed to D)");
    assert_eq!(
        mem_unpin_underflow_take(),
        0,
        "exact-residual boundary migrate (pre == n) does NOT trip the floor"
    );
    // Drain D of both and confirm full reconciliation.
    uncharge_memory(d_id, x + y);
    assert_eq!(pin(&d), 0, "D drained of both migrated processes");
    assert_eq!(mem(&a), 0, "A fully drained again");
    assert_eq!(
        mem_unpin_underflow_take(),
        0,
        "final drain telescopes exactly (no floor)"
    );

    // Cleanup: children before parent (no tasks attached). Leave the shared
    // tripwire as we found it (0).
    let _ = delete_cgroup(s_id);
    let _ = delete_cgroup(d_id);
    let _ = delete_cgroup(a_id);
    let _ = mem_unpin_underflow_take();
}

/// in-kernel self-test that
/// the exec image-replace OLD-image uncharge (syscall.rs:4562-4602), the
/// ExecSpaceGuard rollback (syscall.rs:4247), and the process-exit uncharge
/// (process.rs:4318-4358) — all of which unpin at the CURRENT `proc.cgroup_id`
/// re-read under the Process lock — land on the cgroup the prior migration
/// RE-HOMED the old image's pin TO, by EXACTLY the migrated amount, with the
/// saturating floor NEVER firing.
///
/// WHY THIS IS THE LOAD-BEARING CASE the rest of the suite does NOT cover:
/// the production exec-replace path reads `cgroup_id = proc.cgroup_id` (a single
/// re-read under the held Process lock) and issues FOUR origin uncharges
/// (mmap-data / heap / elf / pt) against it. Its correctness rests on the
/// invariant that EVERY prior migration re-homed the old image's pin to that id
/// (migrate's `try_charge_memory(to) + uncharge_memory(from)` composition). The
/// existing suite proves the COMPONENTS but never the COMPOSED cross-origin
/// round in isolation:
///   * `run_cgroup_pt_kmem_self_test` step 5-6 migrates then uncharges at the
///     DESTINATION, but only on the FORCED pt lane (not the `try_charge_memory`
///     DATA/ELF origin the exec image-replace and ExecSpaceGuard actually use),
///     and it never reads the tripwire IMMEDIATELY after the destination uncharge
///     — the only matched-sequence tripwire read lumps steps 1-7 together, so an
///     over-unpin localized to the destination-exit would be diluted.
///   * `run_cgroup_mem_pinned_coresidency_self_test` migrates ONE of two
///     co-resident processes, so its migrate SOURCE always retains the other
///     (pre-value `x + y > x`, a STRICT-inequality case) — it never exercises the
///     SINGLE-process source that telescopes to EXACTLY 0 (pre == n on the
///     migrate-source), which is the precise boundary the exec/exit-after-migrate
///     path hits when the old image is the whole footprint.
///
/// So no test proves the CLEAN, ISOLATED `charge X to A -> migrate(X, A->B) ->
/// exec/exit-uncharge X at B` round where (a) A telescopes to EXACTLY 0 via the
/// migrate source-unpin (pre == n), (b) B is then unpinned to EXACTLY 0 by the
/// four-term old-image uncharge keyed to B, and (c) the over-uncharge tripwire is
/// read == 0 IMMEDIATELY after the destination uncharge — proving B's unpin found
/// a LIVE pin == X (the re-home LANDED on B), NOT a floored over-unpin masking an
/// A-vs-B origin mismatch. That distinction (true re-home vs masked over-unpin at
/// B) is exactly what `mem_pinned == 0` ALONE cannot make under saturating unpin,
/// and it was the precondition that gated the SLICE-3 delete-gate flip for the
/// cross-origin exec/exit case.
///
/// MODEL: ONE notional process whose OLD image is a FOUR-TERM footprint
/// (mmap-data via `try_charge_memory`, heap via `try_charge_memory`, elf via
/// `try_charge_memory`, pt via `charge_memory_forced` — exactly the production
/// charge primitives per lane). It is charged to A, MIGRATED A->B by the
/// aggregated `compute` lump (the single `migrate_memory_charges(total, A, B)`
/// call the real migration makes), and then the OLD image is uncharged at B as
/// the production exec image-replace does (FOUR separate `uncharge_memory`
/// calls at `proc.cgroup_id == B`). Asserts pin(A)==0 and pin(B)==0 at each
/// boundary and the tripwire == 0 at each checkpoint.
pub fn run_cgroup_mem_pinned_exec_after_migrate_self_test() {
    const PAGE: u64 = 0x1000;
    let mem = |n: &CgroupArc| n.stats.memory_current.load(Ordering::SeqCst);
    let pin = |n: &CgroupArc| n.stats.mem_pinned.load(Ordering::SeqCst);

    // Clear the shared tripwire so any over-uncharge surplus is attributable to
    // THIS test (read-and-cleared at each matched-sequence checkpoint below).
    let _ = mem_unpin_underflow_take();

    // Fresh, task-less MEMORY hierarchy under root:
    //   ROOT-OF-TEST (RT, generous memory.max) ⊃ { A (source), B (dest) } — siblings.
    // RT is the SHARED ancestor; A and B are the two distinct origins the old
    // image's pin must move BETWEEN (A == charge origin, B == post-migration
    // exec/exit-uncharge origin). Using siblings (not ancestor/descendant) makes
    // the shared-ancestor display net 0 across the move, isolating the A->B pin
    // re-home as the ONLY origin-keyed motion.
    let rt = create_cgroup(0, CgroupControllers::MEMORY).expect("create RT");
    let rt_id = rt.id();
    rt.set_limit(CgroupLimits {
        memory_max: Some(4096 * PAGE),
        ..Default::default()
    })
    .expect("set RT.memory.max");
    let a = create_cgroup(rt_id, CgroupControllers::MEMORY).expect("create A");
    let a_id = a.id();
    a.set_limit(CgroupLimits {
        memory_max: Some(2048 * PAGE),
        ..Default::default()
    })
    .expect("set A.memory.max");
    let b = create_cgroup(rt_id, CgroupControllers::MEMORY).expect("create B");
    let b_id = b.id();
    b.set_limit(CgroupLimits {
        memory_max: Some(2048 * PAGE),
        ..Default::default()
    })
    .expect("set B.memory.max");

    // OLD-image FOUR-TERM footprint, each term a DISTINCT size so a swapped /
    // mis-keyed lane is detectable (an aliased equal-size set could hide a
    // partial over-unpin). These mirror the four production exec-replace
    // uncharge terms at syscall.rs:4562-4602.
    let data: u64 = 13 * PAGE; // Σ non-PROT_NONE mmap region lengths (try_charge_memory)
    let heap: u64 = 5 * PAGE; // page_align(brk) - page_align(brk_start) (try_charge_memory)
    let elf: u64 = 9 * PAGE; // mm.elf_charged_bytes — PT_LOAD segs + stack (try_charge_memory)
    let pt: u64 = 3 * PAGE; // mm.pt_charged_bytes — page-table-frame kmem (charge_memory_forced)
    let total: u64 = data + heap + elf + pt; // == compute_cgroup_charged_bytes(proc)

    // 1) BUILD the old image AT A, lane-by-lane through the PRODUCTION primitives:
    //    three HARD `try_charge_memory` legs (data/heap/elf) + one FORCED
    //    `charge_memory_forced` leg (pt). The origin pin AGGREGATES across all four
    //    onto A — exactly as a live process's four charge lanes pin its current
    //    cgroup. (This is the charge side of "charged to cgroup A".)
    try_charge_memory(a_id, data).expect("old-image mmap-data charge to A");
    try_charge_memory(a_id, heap).expect("old-image heap charge to A");
    try_charge_memory(a_id, elf).expect("old-image elf charge to A");
    charge_memory_forced(a_id, pt); // forced (soft) — pt frame count known post-map_to
    assert_eq!(
        pin(&a),
        total,
        "A pin AGGREGATES the old image's four lanes (charge origin)"
    );
    assert_eq!(mem(&a), total, "A display holds the whole old image");
    assert_eq!(
        mem(&rt),
        total,
        "RT (shared ancestor) display holds it via the chain"
    );
    assert_eq!(pin(&b), 0, "B not yet touched");
    assert_eq!(mem(&b), 0, "B display still 0");
    assert_eq!(
        mem_unpin_underflow_take(),
        0,
        "building the old image (pure charges) never unpins — tripwire clean"
    );

    // 2) MIGRATE A -> B by the AGGREGATED compute lump (the SINGLE
    //    migrate_memory_charges(total, A, B) call the real sys_cgroup_attach /
    //    cgroupfs path makes — bytes == compute_cgroup_charged_bytes(proc) ==
    //    total here). This is "migrated to cgroup B before the exec uncharge".
    //
    //    migrate = try_charge_memory(B, total) + uncharge_memory(A, total). The
    //    SOURCE unpin sees pre-value EXACTLY `total` (A's entire pin == the whole
    //    old image == the migrated amount), so it telescopes to EXACTLY 0 with
    //    pre == n — the boundary case the co-residency test (pre == x + y > n)
    //    never reaches for a single process. The DEST pin gains exactly `total`.
    migrate_memory_charges(total, a_id, b_id).expect("migrate old image A -> B (whole footprint)");

    // THE RE-HOME ASSERTIONS — A drains to EXACTLY 0, B gains the whole image:
    assert_eq!(
        pin(&a),
        0,
        "A pin telescopes to EXACTLY 0 by the migrate source-unpin (pre == n)"
    );
    assert_eq!(
        pin(&b),
        total,
        "B pin == total: the old image's pin RE-HOMED to B"
    );
    assert_eq!(mem(&a), 0, "A display drained by the migrate");
    assert_eq!(mem(&b), total, "B display holds the re-homed old image");
    assert_eq!(
        mem(&rt),
        total,
        "RT (shared ancestor) net unchanged by the sibling A->B move"
    );
    // FLOOR-NEVER-FIRED on the SOURCE migrate: uncharge_memory(A, total) saw
    // pre-value total >= total, so unpin_origin_mem never clamped. A telescoping
    // to 0 here is a TRUE re-home, not a floored over-unpin of an aggregate that
    // happened to already be low.
    assert_eq!(
        mem_unpin_underflow_take(),
        0,
        "migrate source-unpin (pre == n == total) does NOT trip the floor — true re-home"
    );

    // 3) EXEC IMAGE-REPLACE at B (the syscall.rs:4562-4602 path): the old image is
    //    uncharged as FOUR SEPARATE uncharge_memory calls keyed to
    //    `cgroup_id = proc.cgroup_id`, which the migration MOVED to B. Each leg
    //    unpins B; together they must drain B's pin to EXACTLY 0. Because the
    //    re-home in step 2 landed the FULL `total` on B, every one of the four
    //    unpins finds a LIVE pin to cancel (pre >= n at each step) — the floor
    //    never fires. THIS is the proof that "the exec uncharge at the CURRENT
    //    cgroup unpins B (not A) by exactly the migrated amount."
    uncharge_memory(b_id, data); // exec-replace mmap-data leg (syscall.rs:4570)
    uncharge_memory(b_id, heap); // exec-replace heap leg (syscall.rs:4580)
    uncharge_memory(b_id, elf); // exec-replace elf leg (syscall.rs:4588)
    uncharge_memory(b_id, pt); // exec-replace pt leg (syscall.rs:4601)

    // THE GAP ASSERTIONS — the destination is fully reconciled, the source stays 0:
    assert_eq!(
        pin(&b),
        0,
        "B pin telescopes to EXACTLY 0: exec-uncharge at B cancelled the re-homed image"
    );
    assert_eq!(
        pin(&a),
        0,
        "A pin STAYS 0: the exec-uncharge did NOT touch the original charge origin"
    );
    assert_eq!(
        mem(&b),
        0,
        "B display drained by the exec image-replace uncharge"
    );
    assert_eq!(mem(&a), 0, "A display still 0");
    assert_eq!(
        mem(&rt),
        0,
        "RT (shared ancestor) fully drained: the whole old image released"
    );
    // THE DISTINGUISHING PROOF — true re-home vs masked over-unpin at B:
    // if the migration had FAILED to re-home the pin to B (the hazard the gap
    // flags: the exec uncharge relying on a re-home that didn't happen), B's pin
    // would have been < total when the four exec-uncharges ran, the saturating
    // floor would have absorbed the shortfall, and THIS tripwire would be NONZERO.
    // It reads 0 ⇒ each B-unpin found a LIVE pin == its term ⇒ the re-home landed
    // on B. mem_pinned(B) == 0 ALONE could not distinguish this from a floored
    // over-unpin; the tripwire does.
    assert_eq!(
        mem_unpin_underflow_take(),
        0,
        "M2-1 SLICE-2: every exec-uncharge leg at B found a LIVE re-homed pin == its term \
         (floor never fired) — the old image's pin TRULY re-homed A -> B, the exec uncharge \
         at the CURRENT cgroup unpins B by exactly the migrated amount, NOT A"
    );

    // 4) EXIT-AFTER-MIGRATE variant (process.rs:4318-4358) AND the ExecSpaceGuard
    //    ROLLBACK variant (syscall.rs:4247) share the identical property: a single
    //    aggregated uncharge at the post-migration cgroup. Re-run the round with a
    //    WHOLESALE single uncharge_memory(B, total) (the shape exit / guard-drop
    //    take after re-reading proc.cgroup_id) to prove the four-vs-one partition
    //    of the uncharge is irrelevant for a COUNTER (telescopes on Σ equality).
    try_charge_memory(a_id, data).expect("re-build: mmap-data to A");
    try_charge_memory(a_id, heap).expect("re-build: heap to A");
    try_charge_memory(a_id, elf).expect("re-build: elf to A");
    charge_memory_forced(a_id, pt);
    assert_eq!(pin(&a), total, "A re-pins the whole image");
    migrate_memory_charges(total, a_id, b_id).expect("re-migrate A -> B");
    assert_eq!(pin(&a), 0, "A drains to 0 on re-migrate (pre == n)");
    assert_eq!(pin(&b), total, "B holds the re-homed image again");
    // Exit / ExecSpaceGuard-rollback wholesale uncharge at the CURRENT (migrated) id:
    uncharge_memory(b_id, total);
    assert_eq!(
        pin(&b),
        0,
        "B telescopes to 0 on the wholesale exit/rollback uncharge at the migrated id"
    );
    assert_eq!(pin(&a), 0, "A untouched by the exit/rollback uncharge");
    assert_eq!(
        mem(&rt),
        0,
        "RT fully drained after the exit/rollback variant"
    );
    assert_eq!(
        mem_unpin_underflow_take(),
        0,
        "exit/ExecSpaceGuard wholesale uncharge at the post-migration cgroup telescopes \
         exactly (pre == n == total, floor never fires) — same re-home property as exec-replace"
    );

    // Cleanup: children before parent (no tasks attached). Leave the shared
    // tripwire as we found it (0).
    let _ = delete_cgroup(a_id);
    let _ = delete_cgroup(b_id);
    let _ = delete_cgroup(rt_id);
    let _ = mem_unpin_underflow_take();
}

/// in-kernel self-test
/// that the fork-charge-to-parent pin (fork.rs:240) telescopes to 0 when a
/// non-CLONE_VM clone child is aborted POST-charge-success via the ABNORMAL
/// teardown — `terminate_process(child) + cleanup_zombie(child)` — rather than the
/// ordinary process exit.
///
/// THE SEAM (verified by construction at the source):
/// `sys_clone` without CLONE_VM delegates the AS-creating charge to
/// `fork::sys_fork()`, which charges `fork_charge_bytes` to `parent_cgroup_id`
/// (fork.rs:240), pinning the PARENT-cgroup origin. fork_inner already joined the
/// cpuset and attached the cgroup, so the two POST-charge-success failure arms —
/// (1) LSM `hook_task_fork` denial (syscall.rs:3196-3205) and (2) namespace-
/// translation failure (syscall.rs:3216-3243) — deliberately abort the child with
/// `terminate_process(child_pid, …) + cleanup_zombie(child_pid)` (NOT
/// `cleanup_unscheduled_process`, whose callers ZERO `memory_space` to suppress
/// uncharge). `cleanup_zombie` reaps the Zombie through `free_process_resources`
/// (process.rs:4115), whose uncharge block (process.rs:4310) fires for an
/// independent-AS clone child because all three gate terms hold:
///   * `keep_address_space == false` — the COW-forked child has its OWN page-table
///     root; no other non-Terminated process shares its `memory_space`
///     (process.rs:4051-4066), so the share scan returns false.
///   * `mm_shared == false` — `fork_inner` gives the child an INDEPENDENT MmState
///     Arc (strong_count == 1; process.rs:4270).
///   * `memory_space != 0` — UNLIKE the `cleanup_unscheduled_process` error paths,
///     the `terminate_process`/`cleanup_zombie` path does NOT zero `memory_space`.
/// The four uncharge legs (process.rs:4318/4330/4336/4358) key to
/// `proc.cgroup_id`, and `child.cgroup_id == parent.cgroup_id == parent_cgroup_id`
/// (fork.rs:561). Because the child is NEVER scheduled before the abort
/// (the reserved scheduler admission is committed only on the success arm),
/// it can never migrate, so its uncharge origin is still EXACTLY the fork-charge
/// origin. The fork lump therefore telescopes to 0 — NO FA-09 strand, telescoping
/// NOT broken.
///
/// WHY THIS IS THE LOAD-BEARING CASE the rest of the suite does NOT cover:
/// `run_cgroup_pt_kmem_self_test` step 7 (cgroup.rs:3642-3652) is the ONLY existing
/// model of the fork-lump↔child-exit pair, and it drains the lump with a BARE
/// single `uncharge_memory(a_id, 6*PAGE)` comment-labeled "child last-exit" — the
/// shape of the NORMAL exit, NOT the ABNORMAL `terminate_process`/`cleanup_zombie`
/// teardown, and (being at the cgroup-primitive layer) it cannot construct a real
/// Process/clone fixture. So no test exercises the abnormal-abort SITE-PAIR
/// (fork.rs:240 pin ↔ `free_process_resources` unpin reached via
/// terminate_process/cleanup_zombie). Identically to the migration-while-pending
/// gap-fill, the property is closed BY CONSTRUCTION but UNPROVEN by a runtime
/// assertion — a latent pin!=compute divergence in this teardown window that would
/// surface under the SLICE-3 gate flip, which relies on `mem_pinned == 0` as the
/// witness. This test lands that gate-INDEPENDENT runtime witness.
///
/// MODEL: charge the inherited fork lump to PARENT cgroup A as the production
/// `fork::sys_fork()` does (`try_charge_memory(a_id, fork_charge_bytes)`), then
/// drain it via the EXACT multi-term uncharge shape `free_process_resources` runs
/// on the abnormal teardown — FOUR separate `uncharge_memory(a_id, ·)` legs
/// (mmap-data / heap / elf / pt), the same four-call partition as
/// process.rs:4318/4330/4336/4358 — keyed to the SAME origin (no migration: an
/// aborted, never-scheduled child cannot migrate). Assert pin(A) telescopes to
/// EXACTLY 0 AND the over-uncharge tripwire reads 0 IMMEDIATELY after the drain —
/// proving the four exit unpins found a LIVE pin == the fork lump (the floor never
/// fired), distinguishing a TRUE telescope from a masked over-unpin that
/// `mem_pinned == 0` alone cannot tell apart under saturating unpin.
pub fn run_cgroup_mem_pinned_clone_abort_self_test() {
    const PAGE: u64 = 0x1000;
    let mem = |n: &CgroupArc| n.stats.memory_current.load(Ordering::SeqCst);
    let pin = |n: &CgroupArc| n.stats.mem_pinned.load(Ordering::SeqCst);

    // Clear the shared tripwire so any over-uncharge surplus is attributable to
    // THIS test (read-and-cleared at each matched-sequence checkpoint below).
    let _ = mem_unpin_underflow_take();

    // Fresh, task-less MEMORY hierarchy under root:
    //   PARENT (P, generous memory.max) ⊃ CHILD-DIAG (CD) — CD is unused here but
    //   makes the parent a non-leaf, matching the realistic shape where the
    //   forking parent has descendants. P is the PARENT cgroup the fork charge
    //   keys to (== parent_cgroup_id == the aborted child's cgroup_id).
    let p = create_cgroup(0, CgroupControllers::MEMORY).expect("create P");
    let p_id = p.id();
    p.set_limit(CgroupLimits {
        memory_max: Some(4096 * PAGE),
        ..Default::default()
    })
    .expect("set P.memory.max");
    let cd = create_cgroup(p_id, CgroupControllers::MEMORY).expect("create CD");
    let cd_id = cd.id();
    cd.set_limit(CgroupLimits {
        memory_max: Some(2048 * PAGE),
        ..Default::default()
    })
    .expect("set CD.memory.max");

    // The inherited child footprint, by lane, each a DISTINCT size so a swapped /
    // mis-keyed exit-uncharge lane is detectable (an aliased equal-size set could
    // hide a partial over-unpin). These mirror the four terms `fork_charge_bytes`
    // aggregates (fork.rs:193-237) AND the four `free_process_resources` exit
    // uncharge legs (process.rs:4318/4330/4336/4358).
    let data: u64 = 11 * PAGE; // Σ non-PROT_NONE mmap regions (fork.rs:200-207 / process.rs:4312-4320)
    let heap: u64 = 7 * PAGE; // page_align(brk) - page_align(brk_start) (fork.rs:209-217 / process.rs:4322-4331)
    let elf: u64 = 4 * PAGE; // parent_mm.elf_charged_bytes (fork.rs:220 / process.rs:4334-4338)
    let pt: u64 = 2 * PAGE; // parent_mm.pt_charged_bytes (fork.rs:233 / process.rs:4356-4360)
                            // fork_charge_bytes is ONE aggregated lump (the single try_charge_memory call
                            // at fork.rs:240) — the amount-asymmetry seed: 1 charge add vs 4 exit subs.
    let fork_charge_bytes: u64 = data + heap + elf + pt;

    // 1) FORK CHARGE: `fork::sys_fork()` charges the inherited footprint as ONE
    //    aggregated lump to the PARENT cgroup (fork.rs:240). The child inherits the
    //    four MmState fields verbatim and `child.cgroup_id = parent.cgroup_id`
    //    (fork.rs:561), so the child's compute == fork_charge_bytes and its exit
    //    origin == this charge origin (P). The lump PINS P.
    try_charge_memory(p_id, fork_charge_bytes)
        .expect("fork: charge inherited child footprint to PARENT cgroup (fork.rs:240)");
    assert_eq!(
        pin(&p),
        fork_charge_bytes,
        "P pin == the fork lump (parent-cgroup origin)"
    );
    assert_eq!(mem(&p), fork_charge_bytes, "P display holds the fork lump");
    assert_eq!(
        pin(&cd),
        0,
        "sibling/descendant CD untouched by the fork charge (origin-keyed)"
    );
    assert_eq!(
        mem_unpin_underflow_take(),
        0,
        "the fork charge (pure add) never unpins — tripwire clean"
    );

    // 2) ABNORMAL ABORT TEARDOWN: an LSM `hook_task_fork` denial
    //    (syscall.rs:3196-3205) or a namespace-translation failure
    //    (syscall.rs:3216-3243) aborts the never-scheduled child via
    //    `terminate_process(child) + cleanup_zombie(child)`. `cleanup_zombie` reaps
    //    through `free_process_resources` (process.rs:4115), whose uncharge gate
    //    FIRES (keep_address_space == false, mm_shared == false, memory_space != 0
    //    for an independent-AS, never-`cleanup_unscheduled_process`'d child). The
    //    four uncharge legs (process.rs:4318/4330/4336/4358) key to
    //    `proc.cgroup_id == P` (the never-scheduled child never migrated). Model
    //    the EXACT four-call partition the abnormal teardown runs.
    //
    //    THIS is the distinguishing coverage vs step 7 of the pt-kmem self-test:
    //    that drains the lump with ONE bare uncharge (normal-exit shape); HERE the
    //    drain is the FOUR-TERM `free_process_resources` shape the abnormal
    //    terminate_process/cleanup_zombie teardown actually hits, asserted with the
    //    tripwire read IMMEDIATELY after — so a future regression that mis-keys or
    //    over-unpins ANY exit leg on the abnormal path fails HERE, not silently at
    //    the SLICE-3 gate flip.
    uncharge_memory(p_id, data); // free_process_resources mmap-data leg (process.rs:4318)
    uncharge_memory(p_id, heap); // free_process_resources heap leg (process.rs:4330)
    uncharge_memory(p_id, elf); // free_process_resources elf leg (process.rs:4336)
    uncharge_memory(p_id, pt); // free_process_resources pt leg (process.rs:4358)

    // THE GAP ASSERTIONS — the fork lump telescopes to EXACTLY 0 at the parent
    // origin via the ABNORMAL four-term teardown drain:
    assert_eq!(
        pin(&p),
        0,
        "P pin telescopes to EXACTLY 0: the fork lump (1 add) is cancelled by the abnormal \
         four-term terminate_process/cleanup_zombie teardown drain (4 subs) at the SAME origin \
         — amount-asymmetry harmless for a COUNTER (Σadd == Σsub)"
    );
    assert_eq!(
        mem(&p),
        0,
        "P display drained by the abnormal teardown uncharge"
    );
    // THE DISTINGUISHING PROOF — true telescope vs masked over-unpin:
    // if ANY exit leg had mis-keyed (e.g. uncharged a cgroup the child had NOT
    // charged, the FA-09 cross-origin hazard) or the lump had been under-pinned,
    // some unpin would have found pre-value < its term, the saturating floor would
    // have absorbed the shortfall, and THIS tripwire would be NONZERO. It reads 0
    // ⇒ each leg found a LIVE pin == its term ⇒ the abnormal teardown unpinned the
    // SAME live fork-lump pin. mem_pinned(P) == 0 ALONE could not distinguish this
    // from a floored over-unpin; the tripwire does. This is the gate-INDEPENDENT
    // witness the SLICE-3 flip requires for the abnormal-clone-abort window.
    assert_eq!(
        mem_unpin_underflow_take(),
        0,
        "M2-1 SLICE-2: every abnormal-teardown exit leg found a LIVE fork-lump pin == its term \
         (floor never fired) — the fork-charge-to-parent pin telescopes to 0 across the \
         terminate_process/cleanup_zombie teardown, NO FA-09 strand"
    );

    // 3) WHOLESALE-DRAIN VARIANT: the four-vs-one partition of the exit uncharge is
    //    irrelevant for a COUNTER. Re-run with the lump charged then drained by a
    //    SINGLE aggregated uncharge (the degenerate shape an empty-mmap child with
    //    only a heap/elf footprint would collapse to), proving telescoping on Σ
    //    equality regardless of leg count.
    try_charge_memory(p_id, fork_charge_bytes).expect("re-charge fork lump to P");
    assert_eq!(pin(&p), fork_charge_bytes, "P re-pins the whole fork lump");
    uncharge_memory(p_id, fork_charge_bytes); // wholesale abnormal-teardown drain
    assert_eq!(
        pin(&p),
        0,
        "P telescopes to 0 on the wholesale abnormal-teardown drain (pre == n)"
    );
    assert_eq!(
        mem(&p),
        0,
        "P display fully drained by the wholesale variant"
    );
    assert_eq!(
        mem_unpin_underflow_take(),
        0,
        "wholesale abnormal-teardown drain (pre == n == fork_charge_bytes) telescopes exactly — \
         floor never fires; the 4-vs-1 uncharge partition is irrelevant for a COUNTER"
    );

    // Cleanup: children before parent (no tasks attached). Leave the shared
    // tripwire as we found it (0).
    let _ = delete_cgroup(cd_id);
    let _ = delete_cgroup(p_id);
    let _ = mem_unpin_underflow_take();
}

// ============================================================================
// VFS Directory-Enumeration Budget (vfs_dir.max, MEMORY controller)
// ============================================================================

/// Minimum bytes a single directory-enumeration syscall is granted even when the
/// cgroup's `vfs_dir.max` headroom is below it, so enumeration always makes
/// forward progress (never a false end-of-directory). The resulting over-count
/// is bounded by (concurrent getdents in the cgroup) × this value — safe, since
/// over-count restricts further, it never bypasses (Safety > Efficiency).
pub const MIN_VFS_DIR_BUDGET: usize = 4096;

/// RAII budget for ONE directory-enumeration syscall (`getdents64`). Charges
/// `vfs_dir_current` on the target cgroup + every MEMORY-controller ancestor at
/// construction, and uncharges the SAME held `Arc<CgroupNode>` set on drop —
/// NEVER re-resolving the registry. Because the held Arcs keep each charged node
/// alive past `delete_cgroup` (which only removes the node from the registry and
/// its parent's child list — the object survives while an Arc exists, see
/// `migrate_memory_charges`), the uncharge-set == charge-set BY CONSTRUCTION:
/// migration- AND deletion-safe with no transfer needed (J2-10 mustFix A). The
/// cap is HARD (per-node CAS reservation, not a read-then-add soft cap, so
/// concurrent chargers cannot overshoot `vfs_dir.max`); it still degrades
/// gracefully by GRANTING the largest amount that fits (a getdents64 short read)
/// instead of failing the syscall. The only bounded over-count is a small
/// progress `floor` granted when the cgroup is already at its cap, so enumeration
/// never deadlocks — over-count restricts further, it never bypasses.
///
/// SCOPE: this bounds the per-tenant ACCUMULATED getdents64 kernel buffer (the
/// `entries` Vec + per-entry serialization, held across the syscall) — the
/// dominant, sustained, tenant-controllable allocation. A backend's TRANSIENT
/// per-`readdir(offset)` internal scratch (e.g. procfs rebuilding a PID listing)
/// is freed each call, is pre-existing, and is a separate cross-filesystem
/// concern not addressed here.
#[must_use = "the guard must outlive the directory enumeration it bounds"]
pub struct VfsDirBudgetGuard {
    chain: CgroupArcChain,
    bytes: u64,
    granted: usize,
}

impl VfsDirBudgetGuard {
    /// Charge up to `want` bytes, clamped to the tightest `vfs_dir.max` headroom
    /// in the chain but never below `min(MIN_VFS_DIR_BUDGET, want)` (bounded
    /// over-count for forward progress) and never above `want`. Root cgroup
    /// (id 0) is EXEMPT: no charge, full `want` granted. MUST be called with NO
    /// Process lock held — it acquires CGROUP_REGISTRY (Level 5).
    pub fn charge(cgroup_id: CgroupId, want: usize) -> Self {
        if cgroup_id == 0 || want == 0 {
            return Self {
                chain: CgroupArcChain::empty(),
                bytes: 0,
                granted: want,
            };
        }
        let Some(origin) = lookup_cgroup(cgroup_id) else {
            return Self {
                chain: CgroupArcChain::empty(),
                bytes: 0,
                granted: want,
            };
        };
        let chain = match collect_controller_chain(&origin, CgroupControllers::MEMORY) {
            Ok(chain) => chain,
            Err(_) => {
                return Self {
                    chain: CgroupArcChain::empty(),
                    bytes: 0,
                    granted: 0,
                }
            }
        };
        if chain.len == 0 {
            return Self {
                chain,
                bytes: 0,
                granted: want,
            };
        }
        let want_u = want as u64;
        let floor = (MIN_VFS_DIR_BUDGET as u64).min(want_u);
        // Snapshot each node's vfs_dir.max once (None = unlimited).
        let mut caps = [None; CGROUP_CHAIN_CAPACITY];
        for index in 0..chain.len {
            let Some(node) = chain.get(index) else {
                return Self {
                    chain,
                    bytes: 0,
                    granted: 0,
                };
            };
            caps[index] = node.limits.lock().vfs_dir_max;
        }

        // HARD reservation (NOT a soft read-then-add): grant the largest amount in
        // [floor, want] that fits EVERY node's vfs_dir.max right now, charged
        // atomically per node via CAS so concurrent chargers cannot all observe the
        // same headroom and overshoot (that would make the cap advisory, defeating
        // the memory bound). On a per-node CAS rejection (a concurrent charger
        // shrank the headroom between read and commit) roll back and retry a bounded
        // number of times. Fallback: when not even `floor` fits, force `floor` so
        // enumeration still makes forward progress — a BOUNDED over-count (≤ floor
        // per concurrent call) that restricts further, never bypasses.
        for _attempt in 0..4 {
            let mut headroom: u64 = u64::MAX;
            for (index, node) in chain.iter().enumerate() {
                if let Some(max) = caps[index] {
                    let cur = node.stats.vfs_dir_current.load(Ordering::Acquire);
                    headroom = headroom.min(max.saturating_sub(cur));
                }
            }
            if headroom < floor {
                for node in chain.iter() {
                    node.stats
                        .vfs_dir_current
                        .fetch_add(floor, Ordering::SeqCst); // lint-fetch-add: allow (statistics counter)
                }
                return Self {
                    chain,
                    bytes: floor,
                    granted: floor as usize,
                };
            }
            let grant = want_u.min(headroom); // in [floor, want]
            let mut charged_len = 0usize;
            let mut committed = true;
            for (index, node) in chain.iter().enumerate() {
                let max = caps[index];
                let res = node.stats.vfs_dir_current.fetch_update(
                    Ordering::SeqCst,
                    Ordering::Relaxed,
                    |cur| {
                        let new = cur.saturating_add(grant);
                        if let Some(m) = max {
                            if new > m {
                                return None; // would exceed vfs_dir.max
                            }
                        }
                        Some(new)
                    },
                );
                if res.is_ok() {
                    charged_len += 1;
                } else {
                    committed = false;
                    break;
                }
            }
            if committed {
                return Self {
                    chain,
                    bytes: grant,
                    granted: grant as usize,
                };
            }
            // Roll back the partial reservation (saturating) and retry.
            for rollback in 0..charged_len {
                if let Some(node) = chain.get(rollback) {
                    let _ = node.stats.vfs_dir_current.fetch_update(
                        Ordering::SeqCst,
                        Ordering::Relaxed,
                        |c| Some(c.saturating_sub(grant)),
                    );
                }
            }
        }
        // Retries exhausted under pathological contention. One FINAL attempt to
        // reserve exactly `floor` honoring the cap (CAS) — so the forced path
        // below is taken ONLY when not even `floor` fits, matching the design.
        let mut charged_len = 0usize;
        let mut committed = true;
        for (index, node) in chain.iter().enumerate() {
            let max = caps[index];
            let res = node.stats.vfs_dir_current.fetch_update(
                Ordering::SeqCst,
                Ordering::Relaxed,
                |cur| {
                    let new = cur.saturating_add(floor);
                    if let Some(m) = max {
                        if new > m {
                            return None;
                        }
                    }
                    Some(new)
                },
            );
            if res.is_ok() {
                charged_len += 1;
            } else {
                committed = false;
                break;
            }
        }
        if committed {
            return Self {
                chain,
                bytes: floor,
                granted: floor as usize,
            };
        }
        for rollback in 0..charged_len {
            if let Some(node) = chain.get(rollback) {
                let _ = node.stats.vfs_dir_current.fetch_update(
                    Ordering::SeqCst,
                    Ordering::Relaxed,
                    |c| Some(c.saturating_sub(floor)),
                );
            }
        }
        // Even `floor` does not fit under the cap → force it (bounded over-count
        // ≤ floor per concurrent call) so enumeration still makes forward progress.
        for node in chain.iter() {
            node.stats
                .vfs_dir_current
                .fetch_add(floor, Ordering::SeqCst); // lint-fetch-add: allow (statistics counter)
        }
        Self {
            chain,
            bytes: floor,
            granted: floor as usize,
        }
    }

    /// The byte budget granted to the caller (use as the readdir allocation cap).
    #[inline]
    pub fn granted(&self) -> usize {
        self.granted
    }

    /// Idempotently uncharge the held chain (saturating). Safe to call repeatedly
    /// — a second call (or Drop after an explicit release) uncharges nothing.
    pub fn release(&mut self) {
        if self.bytes == 0 {
            return;
        }
        let bytes = self.bytes;
        self.bytes = 0;
        for node in self.chain.iter() {
            let _ = node.stats.vfs_dir_current.fetch_update(
                Ordering::SeqCst,
                Ordering::Relaxed,
                |cur| Some(cur.saturating_sub(bytes)),
            );
        }
    }
}

impl Drop for VfsDirBudgetGuard {
    fn drop(&mut self) {
        self.release();
    }
}

/// In-kernel assertions for the per-cgroup VFS dir-enumeration budget. Panics on
/// failure; detected by `make test` / `make boot-check` via the serial log.
///
/// Covers: cap clamping (granted reduced to headroom, short read), ancestor
/// propagation, the headline DELETION-SAFETY property (charge under a leaf, then
/// delete the leaf, then drop the guard → the ancestor counter still returns to
/// 0 because the guard uncharges the held Arcs, not a re-resolved id), root
/// id==0 exemption, and release idempotency.
pub fn run_cgroup_vfs_dir_budget_self_test() {
    let vdir = |n: &CgroupArc| n.stats.vfs_dir_current.load(Ordering::SeqCst);

    // P(vfs_dir_max=10000) ⊃ A(vfs_dir_max unlimited): fresh, task-less.
    let p = create_cgroup(0, CgroupControllers::MEMORY).expect("create P");
    let p_id = p.id();
    p.set_limit(CgroupLimits {
        vfs_dir_max: Some(10_000),
        ..Default::default()
    })
    .expect("set P.vfs_dir_max");
    let a = create_cgroup(p_id, CgroupControllers::MEMORY).expect("create A");
    let a_id = a.id();

    // 1) Charge 3000 under A: A and ancestor P both reflect it; granted == want.
    {
        let g = VfsDirBudgetGuard::charge(a_id, 3000);
        assert_eq!(g.granted(), 3000, "full grant within headroom");
        assert_eq!(vdir(&a), 3000, "A vfs_dir_current");
        assert_eq!(vdir(&p), 3000, "P (ancestor) vfs_dir_current");
    } // guard drops → uncharge
    assert_eq!(vdir(&a), 0, "A uncharged on drop");
    assert_eq!(vdir(&p), 0, "P uncharged on drop");

    // 2) Cap clamping: want 50000 but P.headroom is 10000 → granted 10000 (short read).
    {
        let g = VfsDirBudgetGuard::charge(a_id, 50_000);
        assert_eq!(g.granted(), 10_000, "granted clamped to P's headroom");
        assert_eq!(vdir(&p), 10_000, "P at cap");
    }
    assert_eq!(vdir(&p), 0, "P back to 0 after clamped guard drop");

    // 3) DELETION SAFETY: charge under A, delete A, then drop the guard — the
    //    ancestor P counter MUST still return to 0 (guard uncharges held Arcs).
    {
        let g = VfsDirBudgetGuard::charge(a_id, 2000);
        assert_eq!(vdir(&p), 2000, "P charged via A");
        // Delete A out from under the live guard (no tasks/children on A).
        let _ = delete_cgroup(a_id);
        assert!(lookup_cgroup(a_id).is_none(), "A removed from registry");
        // g drops here → uncharges the HELD [A_arc, P_arc], not lookup(a_id).
    }
    assert_eq!(
        vdir(&p),
        0,
        "P uncharged despite A deletion (Arc-pinned uncharge)"
    );

    // 4) Root id==0 exemption: no charge, full grant.
    {
        let root = lookup_cgroup(0).expect("root");
        let before = root.stats.vfs_dir_current.load(Ordering::SeqCst);
        let g = VfsDirBudgetGuard::charge(0, 1234);
        assert_eq!(g.granted(), 1234, "root grants full want");
        assert_eq!(
            root.stats.vfs_dir_current.load(Ordering::SeqCst),
            before,
            "root id=0 not charged"
        );
    }

    // 5) Release idempotency: explicit release then Drop uncharges only once.
    {
        let mut g = VfsDirBudgetGuard::charge(p_id, 1000);
        assert_eq!(vdir(&p), 1000);
        g.release();
        assert_eq!(vdir(&p), 0, "released");
        g.release(); // no-op
        assert_eq!(vdir(&p), 0, "double release is a no-op");
    } // Drop after release → also a no-op
    assert_eq!(vdir(&p), 0, "no underflow after release+drop");

    let _ = delete_cgroup(p_id);
}

// ============================================================================
// Test Helpers
// ============================================================================

/// executable probe for exact physical Arc lifetime and detached
/// cgroup metadata publication.
pub fn run_cgroup_exact_lifetime_self_test() {
    init();
    let root = root_cgroup();
    let parent = CgroupNode::new_child(&root, CgroupControllers::PIDS)
        .expect("RF180-45 lifetime-test parent");

    // Prime registry growth before taking exact heap snapshots. Parent-child
    // backing is reclaimed when the primer is deleted, while the nonempty
    // global registry intentionally retains its bounded high-water backing.
    let primer = CgroupNode::new_child(&parent, CgroupControllers::PIDS)
        .expect("RF180-45 lifetime-test primer");
    let primer_id = primer.id();
    delete_cgroup(primer_id).expect("RF180-45 delete lifetime-test primer");
    drop(primer);

    let outer_bytes =
        arc_charge_bytes::<CgroupNode>().expect("RF180-45 cgroup Arc charge must be representable");
    let lifetime_before = mm::heap_class_snapshot(HeapClass::Cgroup);
    let slots_before = active_cgroup_arc_slots();
    let lifetime_child = CgroupNode::new_child_with_fault(
        &parent,
        CgroupControllers::PIDS,
        CgroupCreateFault {
            check_prepare_unlocked: true,
            check_deallocate_unlocked: true,
            ..CgroupCreateFault::default()
        },
    )
    .expect("RF180-45 lifetime-test child");
    let lifetime_id = lifetime_child.id();
    let lifetime_weak: CgroupWeak = Arc::downgrade(&lifetime_child);
    delete_cgroup(lifetime_id).expect("RF180-45 unregister lifetime-test child");
    drop(lifetime_child);
    assert!(lifetime_weak.upgrade().is_none());
    assert_eq!(active_cgroup_arc_slots(), slots_before + 1);
    let after_strong = mm::heap_class_snapshot(HeapClass::Cgroup);
    assert_eq!(after_strong.reserved_bytes, lifetime_before.reserved_bytes);
    assert_eq!(
        after_strong.committed_bytes,
        lifetime_before
            .committed_bytes
            .checked_add(outer_bytes)
            .expect("RF180-45 lifetime snapshot arithmetic"),
        "RF180-45 final Weak must retain exactly the outer Arc charge"
    );
    drop(lifetime_weak);
    assert_eq!(
        mm::heap_class_snapshot(HeapClass::Cgroup),
        lifetime_before,
        "RF180-45 ArcInner must deallocate before admission release"
    );
    assert_eq!(active_cgroup_arc_slots(), slots_before);

    // Forced Arc allocation failure must drop the payload Weak, release its
    // generation slot exactly once, and leave both hierarchy publications and
    // heap accounting untouched.
    let arc_failure_before = mm::heap_class_snapshot(HeapClass::Cgroup);
    let arc_failure_slots = active_cgroup_arc_slots();
    let arc_failure_count = cgroup_count();
    assert!(matches!(
        CgroupNode::new_child_with_fault(
            &parent,
            CgroupControllers::PIDS,
            CgroupCreateFault {
                fail_arc_allocation: true,
                ..CgroupCreateFault::default()
            },
        ),
        Err(CgroupError::OutOfMemory)
    ));
    assert_eq!(parent.children().expect("RF180-45 child snapshot").len(), 0);
    assert_eq!(cgroup_count(), arc_failure_count);
    assert_eq!(active_cgroup_arc_slots(), arc_failure_slots);
    assert_eq!(
        mm::heap_class_snapshot(HeapClass::Cgroup),
        arc_failure_before
    );

    // Force the nonempty registry to exact live capacity so the next creation
    // must execute its detached registry-prepare path. The old backing is
    // retired only after the registry writer is released.
    let exact_registry_len = cgroup_count();
    let exact_registry =
        PreparedAdmittedMapCapacity::try_new(HeapClass::Cgroup, exact_registry_len)
            .expect("RF180-45 exact registry backing");
    let retired_registry = {
        let mut registry = CGROUP_REGISTRY.write();
        registry
            .install_prepared_deferred(exact_registry)
            .expect("RF180-45 install exact registry backing")
    };
    drop(retired_registry);
    assert_eq!(CGROUP_REGISTRY.read().capacity(), exact_registry_len);

    let registry_failure_before = mm::heap_class_snapshot(HeapClass::Cgroup);
    let registry_failure_slots = active_cgroup_arc_slots();
    assert!(matches!(
        CgroupNode::new_child_with_fault(
            &parent,
            CgroupControllers::PIDS,
            CgroupCreateFault {
                fail_registry_prepare: true,
                check_prepare_unlocked: true,
                check_deallocate_unlocked: true,
                ..CgroupCreateFault::default()
            },
        ),
        Err(CgroupError::OutOfMemory)
    ));
    assert_eq!(active_cgroup_arc_slots(), registry_failure_slots);
    assert_eq!(cgroup_count(), exact_registry_len);
    assert_eq!(
        mm::heap_class_snapshot(HeapClass::Cgroup),
        registry_failure_before
    );

    // The registry candidate succeeds, then child backing preparation fails.
    // Both the unused detached registry allocation and the node Arc telescope.
    let children_failure_before = mm::heap_class_snapshot(HeapClass::Cgroup);
    let children_failure_slots = active_cgroup_arc_slots();
    assert!(matches!(
        CgroupNode::new_child_with_fault(
            &parent,
            CgroupControllers::PIDS,
            CgroupCreateFault {
                fail_children_prepare: true,
                check_prepare_unlocked: true,
                check_deallocate_unlocked: true,
                ..CgroupCreateFault::default()
            },
        ),
        Err(CgroupError::OutOfMemory)
    ));
    assert_eq!(active_cgroup_arc_slots(), children_failure_slots);
    assert_eq!(cgroup_count(), exact_registry_len);
    assert_eq!(
        mm::heap_class_snapshot(HeapClass::Cgroup),
        children_failure_before
    );

    // Fail after parent membership publication. Both prepared backings are
    // restored exactly and the detached node is destroyed only after locks.
    let rollback_before = mm::heap_class_snapshot(HeapClass::Cgroup);
    let rollback_slots = active_cgroup_arc_slots();
    let rollback_count = cgroup_count();
    assert!(matches!(
        CgroupNode::new_child_with_fault(
            &parent,
            CgroupControllers::PIDS,
            CgroupCreateFault {
                fail_after_children_insert: true,
                check_prepare_unlocked: true,
                check_deallocate_unlocked: true,
                ..CgroupCreateFault::default()
            },
        ),
        Err(CgroupError::OutOfMemory)
    ));
    assert_eq!(
        parent.children().expect("RF180-45 rollback snapshot").len(),
        0
    );
    assert_eq!(cgroup_count(), rollback_count);
    assert_eq!(active_cgroup_arc_slots(), rollback_slots);
    assert_eq!(mm::heap_class_snapshot(HeapClass::Cgroup), rollback_before);

    // Cross the former MAX_CGROUPS task-set clamp with real production attach /
    // detach entry points and valid process-domain IDs. Growth must reach 4097,
    // every hierarchical counter must move exactly, and the final empty backing
    // must retire outside the task-set lock.
    const TASK_BOUNDARY_COUNT: usize = MAX_CGROUPS + 1;
    const TASK_BOUNDARY_FIRST: TaskId =
        crate::process::PID_MAX as TaskId - TASK_BOUNDARY_COUNT as TaskId + 1;
    let membership_before = mm::heap_class_snapshot(HeapClass::Cgroup);
    let parent_pids_before = parent.stats.pids_current.load(Ordering::SeqCst);
    let root_pids_before = root.stats.pids_current.load(Ordering::SeqCst);
    for offset in 0..TASK_BOUNDARY_COUNT {
        parent
            .attach_task(TASK_BOUNDARY_FIRST + offset as TaskId)
            .expect("RF180-45 boundary attach task membership");
    }
    assert_eq!(parent.task_count(), TASK_BOUNDARY_COUNT);
    assert_eq!(
        parent.stats.pids_current.load(Ordering::SeqCst),
        parent_pids_before + TASK_BOUNDARY_COUNT as u64
    );
    assert_eq!(
        root.stats.pids_current.load(Ordering::SeqCst),
        root_pids_before + TASK_BOUNDARY_COUNT as u64
    );
    for offset in 0..TASK_BOUNDARY_COUNT {
        parent
            .detach_task(TASK_BOUNDARY_FIRST + offset as TaskId)
            .expect("RF180-45 boundary detach task membership");
    }
    assert_eq!(parent.task_count(), 0);
    assert_eq!(
        parent.stats.pids_current.load(Ordering::SeqCst),
        parent_pids_before
    );
    assert_eq!(
        root.stats.pids_current.load(Ordering::SeqCst),
        root_pids_before
    );
    assert_eq!(
        mm::heap_class_snapshot(HeapClass::Cgroup),
        membership_before,
        "RF180-45 task-set backing must retire outside its lock"
    );

    // A deeper target-exclusive ancestor rejects after the target leaf has
    // already reserved +1. The reservation must roll back before any source
    // membership/counter mutation, and freeze contention is retryable Busy.
    let migration_source =
        CgroupNode::new_child(&parent, CgroupControllers::PIDS).expect("RF180-45 migration source");
    let migration_branch =
        CgroupNode::new_child(&parent, CgroupControllers::PIDS).expect("RF180-45 migration branch");
    let migration_target = CgroupNode::new_child(&migration_branch, CgroupControllers::PIDS)
        .expect("RF180-45 migration target");
    let migration_task: TaskId = 0x4501;
    migration_source
        .attach_task(migration_task)
        .expect("RF180-45 migration source attach");
    assert_eq!(
        migrate_task(migration_task, migration_source.id(), migration_source.id()),
        Ok(()),
        "RF180-45 same-endpoint migration is a membership-preserving no-op"
    );
    migration_source
        .membership_frozen
        .store(true, Ordering::Release);
    let lifecycle_task: TaskId = 0x4505;
    migration_source
        .attach_task(lifecycle_task)
        .expect("RF180-45 endpoint attach must serialize during migration pin");
    migration_source
        .detach_task(lifecycle_task)
        .expect("RF180-45 endpoint detach must not strand exit membership");
    assert_eq!(
        migrate_task(migration_task, migration_source.id(), migration_target.id()),
        Err(CgroupError::Busy)
    );
    migration_source
        .membership_frozen
        .store(false, Ordering::Release);
    migration_branch
        .set_limit(CgroupLimits {
            pids_max: Some(0),
            ..CgroupLimits::default()
        })
        .expect("RF180-45 rejecting branch limit");
    let migration_before = mm::heap_class_snapshot(HeapClass::Cgroup);
    let parent_migration_pids = parent.stats.pids_current.load(Ordering::SeqCst);
    let root_migration_pids = root.stats.pids_current.load(Ordering::SeqCst);
    assert_eq!(
        migrate_task(migration_task, migration_source.id(), migration_target.id()),
        Err(CgroupError::PidsLimitExceeded)
    );
    assert!(migration_source.has_task(migration_task));
    assert!(!migration_target.has_task(migration_task));
    assert_eq!(
        migration_source.stats.pids_current.load(Ordering::SeqCst),
        1
    );
    assert_eq!(
        migration_target.stats.pids_current.load(Ordering::SeqCst),
        0
    );
    assert_eq!(
        migration_branch.stats.pids_current.load(Ordering::SeqCst),
        0
    );
    assert_eq!(
        parent.stats.pids_current.load(Ordering::SeqCst),
        parent_migration_pids
    );
    assert_eq!(
        root.stats.pids_current.load(Ordering::SeqCst),
        root_migration_pids
    );
    assert_eq!(
        mm::heap_class_snapshot(HeapClass::Cgroup),
        migration_before,
        "RF180-45 precommit migration rejection must telescope exactly"
    );
    migration_source
        .detach_task(migration_task)
        .expect("RF180-45 failed-migration cleanup detach");
    let migration_source_id = migration_source.id();
    let migration_branch_id = migration_branch.id();
    let migration_target_id = migration_target.id();
    delete_cgroup(migration_target_id).expect("RF180-45 delete migration target");
    delete_cgroup(migration_branch_id).expect("RF180-45 delete migration branch");
    delete_cgroup(migration_source_id).expect("RF180-45 delete migration source");
    drop(migration_target);
    drop(migration_branch);
    drop(migration_source);

    // At a full common ancestor, the migration must never publish temporary
    // headroom. A deterministic sibling attach uses existing spare backing, so
    // the probe itself is allocation-free while endpoint task locks are held.
    let delta_source = CgroupNode::new_child(&parent, CgroupControllers::PIDS)
        .expect("RF180-45 delta migration source");
    let delta_target = CgroupNode::new_child(&parent, CgroupControllers::PIDS)
        .expect("RF180-45 delta migration target");
    let delta_sibling = CgroupNode::new_child(&parent, CgroupControllers::PIDS)
        .expect("RF180-45 delta migration sibling");
    let delta_task: TaskId = 0x4502;
    let sibling_primer: TaskId = 0x4503;
    let sibling_probe_task: TaskId = 0x4504;
    delta_source
        .attach_task(delta_task)
        .expect("RF180-45 delta source attach");
    delta_sibling
        .attach_task(sibling_primer)
        .expect("RF180-45 sibling primer attach");
    parent
        .set_limit(CgroupLimits {
            pids_max: Some(2),
            ..CgroupLimits::default()
        })
        .expect("RF180-45 common ancestor pids limit");
    let delta_heap_before = mm::heap_class_snapshot(HeapClass::Cgroup);
    let delta_parent_before = parent.stats.pids_current.load(Ordering::SeqCst);
    let delta_root_before = root.stats.pids_current.load(Ordering::SeqCst);
    let sibling_probe = CgroupMigrationProbe {
        sibling: &delta_sibling,
        task: sibling_probe_task,
    };
    migrate_task_impl(
        delta_task,
        delta_source.id(),
        delta_target.id(),
        Some(&sibling_probe),
        None,
    )
    .expect("RF180-45 common-ancestor delta migration");
    assert!(!delta_source.has_task(delta_task));
    assert!(delta_target.has_task(delta_task));
    assert!(!delta_sibling.has_task(sibling_probe_task));
    assert_eq!(delta_source.stats.pids_current.load(Ordering::SeqCst), 0);
    assert_eq!(delta_target.stats.pids_current.load(Ordering::SeqCst), 1);
    assert_eq!(delta_sibling.stats.pids_current.load(Ordering::SeqCst), 1);
    assert_eq!(
        parent.stats.pids_current.load(Ordering::SeqCst),
        delta_parent_before,
        "RF180-45 common ancestor must remain unchanged across migration"
    );
    assert_eq!(
        root.stats.pids_current.load(Ordering::SeqCst),
        delta_root_before
    );
    assert_eq!(
        mm::heap_class_snapshot(HeapClass::Cgroup),
        delta_heap_before,
        "RF180-45 source/target task backing transfer must telescope"
    );
    delta_target
        .detach_task(delta_task)
        .expect("RF180-45 delta target cleanup detach");
    delta_sibling
        .detach_task(sibling_primer)
        .expect("RF180-45 sibling primer cleanup detach");
    let delta_source_id = delta_source.id();
    let delta_target_id = delta_target.id();
    let delta_sibling_id = delta_sibling.id();
    delete_cgroup(delta_source_id).expect("RF180-45 delete delta source");
    delete_cgroup(delta_target_id).expect("RF180-45 delete delta target");
    delete_cgroup(delta_sibling_id).expect("RF180-45 delete delta sibling");
    drop(delta_source);
    drop(delta_target);
    drop(delta_sibling);

    // Deterministically interleave a complete sibling creation between
    // detached preparation and publication. The outer creator must revalidate
    // both live capacities and publish without losing either child.
    let interleave_count = cgroup_count();
    let interleaved = CgroupNode::new_child_with_fault(
        &parent,
        CgroupControllers::PIDS,
        CgroupCreateFault {
            interleave_sibling_once: true,
            check_prepare_unlocked: true,
            check_deallocate_unlocked: true,
            ..CgroupCreateFault::default()
        },
    )
    .expect("RF180-45 interleaved child creation");
    let interleaved_id = interleaved.id();
    let children = parent
        .children()
        .expect("RF180-45 interleaved child snapshot");
    assert!(
        children.len() > 1,
        "RF180-45 interleave must stale the first prepared capacity"
    );
    assert_eq!(cgroup_count(), interleave_count + children.len());
    for child_id in children.iter().copied() {
        delete_cgroup(child_id).expect("RF180-45 delete interleaved child");
    }
    drop(children);
    drop(interleaved);
    assert!(lookup_cgroup(interleaved_id).is_none());
    assert_eq!(parent.children().expect("RF180-45 final snapshot").len(), 0);

    let parent_id = parent.id();
    delete_cgroup(parent_id).expect("RF180-45 delete lifetime-test parent");
    drop(parent);
    drop(root);
}

/// Returns true if the cgroup subsystem is initialized.
#[cfg(test)]
pub fn test_is_initialized() -> bool {
    CGROUP_REGISTRY.read().contains_key(&0)
}

#[cfg(test)]
mod hosted_test_mutex {
    extern crate std;
    pub(crate) struct SleepingTestMutex(std::sync::Mutex<()>);
    impl SleepingTestMutex {
        pub(crate) const fn new() -> Self {
            Self(std::sync::Mutex::new(()))
        }
        pub(crate) fn lock(&self) -> std::sync::MutexGuard<'_, ()> {
            self.0.lock().unwrap_or_else(|e| e.into_inner())
        }
    }
}

#[cfg(test)]
pub(crate) static HOSTED_CGROUP_REGISTRY_TEST_LOCK: hosted_test_mutex::SleepingTestMutex =
    hosted_test_mutex::SleepingTestMutex::new();

#[cfg(test)]
mod cgroup_limit_tests {
    extern crate std;

    use super::*;
    use crate::retry_hosted_contention;
    use core::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc as StdArc;
    use std::thread;

    /// HIGH-1/U06-1 regression: a deferred uncharge must wait for a registry
    /// writer and complete, rather than treating read-lock contention as a
    /// successful (but dropped) operation. The writer is held before the
    /// worker is released toward `uncharge_ports`, so an early return exposes
    /// the old lost-accounting behavior deterministically.
    #[test]
    fn uncharge_ports_waits_for_registry_writer() {
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        init();

        let node =
            create_cgroup(0, CgroupControllers::NET).expect("HIGH-1 regression cgroup creation");
        let id = node.id();
        try_charge_ports(id, 1).expect("HIGH-1 regression port charge");
        assert_eq!(
            node.stats.ports_pinned.load(Ordering::Acquire),
            1,
            "the test must begin with one origin pin"
        );

        // Hold the registry writer before allowing the worker to enter the
        // blocking lookup. This models create/delete contention without
        // exposing a test-only lock hook in the production API.
        let writer = CGROUP_REGISTRY.write();
        let ready = StdArc::new(AtomicBool::new(false));
        let release = StdArc::new(AtomicBool::new(false));
        let attempting = StdArc::new(AtomicBool::new(false));
        let done = StdArc::new(AtomicBool::new(false));
        let worker_ready = ready.clone();
        let worker_release = release.clone();
        let worker_attempting = attempting.clone();
        let worker_done = done.clone();
        let worker = thread::spawn(move || {
            worker_ready.store(true, Ordering::Release);
            while !worker_release.load(Ordering::Acquire) {
                thread::yield_now();
            }
            worker_attempting.store(true, Ordering::Release);
            uncharge_ports(id, 1);
            worker_done.store(true, Ordering::Release);
        });

        while !ready.load(Ordering::Acquire) {
            thread::yield_now();
        }
        release.store(true, Ordering::Release);
        while !attempting.load(Ordering::Acquire) {
            thread::yield_now();
        }

        // The old try-read implementation returns immediately here, while the
        // fixed blocking lookup cannot finish until `writer` is released.
        let mut returned_while_contended = false;
        for _ in 0..10_000 {
            if done.load(Ordering::Acquire) {
                returned_while_contended = true;
                break;
            }
            thread::yield_now();
        }
        drop(writer);
        worker.join().expect("HIGH-1 regression worker panicked");
        assert!(
            !returned_while_contended,
            "uncharge_ports returned while CGROUP_REGISTRY writer was held"
        );
        assert_eq!(
            node.stats.ports_pinned.load(Ordering::Acquire),
            0,
            "registry contention must not strand the origin pin"
        );
        assert_eq!(
            node.stats.ports_current.load(Ordering::Acquire),
            0,
            "registry contention must not strand the port display count"
        );

        delete_cgroup(id).expect("HIGH-1 regression cgroup cleanup");
    }

    #[test]
    fn fault_memory_charge_soft_deferred_allows_pt_overshoot_and_tracks_pin() {
        mm::publish_heap_budgets();
        init();
        let node = create_cgroup(0, CgroupControllers::MEMORY).expect("create soft-pt test cgroup");
        let id = node.id();
        // Set memory.max = 2 pages, memory.high = 1 page, and pre-fill memory.max.
        {
            let mut limits = node.limits.lock();
            limits.memory_max = Some(2 * 0x1000);
            limits.memory_high = Some(0x1000);
            node.memory_max_atomic.store(2 * 0x1000, Ordering::Release);
            node.memory_high_atomic.store(0x1000, Ordering::Release);
        }
        try_charge_memory(id, 2 * 0x1000).expect("fill up to memory.max");

        // Hard fault charge must fail at memory.max. Retry transient Contended
        // from parallel hosted tests that deliberately hold CGROUP_REGISTRY.write().
        let hard_res = loop {
            match FaultMemoryCharge::try_new(id, 0x1000) {
                Err(FaultChargeError::Contended) => thread::yield_now(),
                other => break other,
            }
        };
        assert!(matches!(hard_res, Err(FaultChargeError::LimitExceeded)));

        let acquire_soft = || loop {
            match FaultMemoryCharge::try_new_soft_deferred(id) {
                Ok(receipt) => return receipt,
                Err(FaultChargeError::Contended) => thread::yield_now(),
                Err(err) => panic!("unexpected soft receipt error: {:?}", err),
            }
        };

        // Soft deferred fault charge succeeds with 0 upfront bytes, then allows
        // charging 1 PT page above memory.max while updating memory_current,
        // mem_pinned, and memory_events_high, and releases cleanly on Drop.
        {
            let mut receipt = acquire_soft();
            assert_eq!(receipt.charged_bytes(), 0);
            receipt.try_add_soft(0x1000).expect("soft PT charge");
            assert_eq!(receipt.charged_bytes(), 0x1000);
            assert_eq!(
                node.stats.memory_current.load(Ordering::Acquire),
                3 * 0x1000
            );
            assert_eq!(node.stats.mem_pinned.load(Ordering::Acquire), 3 * 0x1000);
            assert!(node.stats.memory_events_high.load(Ordering::Acquire) >= 1);
            // Drop without commit must roll back the 1 PT page cleanly.
        }
        assert_eq!(
            node.stats.memory_current.load(Ordering::Acquire),
            2 * 0x1000
        );
        assert_eq!(node.stats.mem_pinned.load(Ordering::Acquire), 2 * 0x1000);

        // Commit retains the charge until explicitly uncharged.
        {
            let mut receipt = acquire_soft();
            receipt.try_add_soft(0x1000).expect("soft PT charge 2");
            receipt.commit();
        }
        assert_eq!(
            node.stats.memory_current.load(Ordering::Acquire),
            3 * 0x1000
        );
        assert_eq!(node.stats.mem_pinned.load(Ordering::Acquire), 3 * 0x1000);

        uncharge_memory(id, 3 * 0x1000);
        assert_eq!(node.stats.memory_current.load(Ordering::Acquire), 0);
        assert_eq!(node.stats.mem_pinned.load(Ordering::Acquire), 0);
        delete_cgroup(id).expect("delete soft-pt test cgroup");
    }

    use super::HOSTED_CGROUP_REGISTRY_TEST_LOCK as THROTTLE_TEST_LOCK;

    fn charge_with_retry(id: CgroupId, delta: u64, now: u64) -> CpuQuotaStatus {
        retry_hosted_contention(|| match charge_cpu_quota(id, delta, now) {
            CpuQuotaStatus::ContentionDeferred(_) => None,
            other => Some(other),
        })
    }

    // Under contention `effective_cpu_weight_scale` returns its default of 100, so
    // retry only that value. Tests must therefore expect some other scale.
    fn weight_scale_with_retry(id: CgroupId) -> u64 {
        retry_hosted_contention(|| match effective_cpu_weight_scale(id) {
            100 => None,
            scale => Some(scale),
        })
    }

    fn throttle_with_retry(id: CgroupId, now: u64, note_cpu: Option<usize>) -> Option<u64> {
        retry_hosted_contention(|| {
            let any_frozen = ANY_CGROUP_FROZEN.load(Ordering::Acquire) != 0;
            try_cpu_quota_is_throttled_for_cpu(id, now, note_cpu, any_frozen).ok()
        })
    }

    #[test]
    fn cpu_quota_contention_defers_without_partial_accounting() {
        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        init();
        let parent = create_cgroup(0, CgroupControllers::CPU).expect("create quota parent");
        let child = create_cgroup(parent.id(), CgroupControllers::CPU).expect("create quota child");
        for node in [&parent, &child] {
            node.set_limit(CgroupLimits {
                cpu_max: Some((20_000, 100_000)),
                ..Default::default()
            })
            .expect("set finite quota");
        }

        let delta = 1_000_000;
        let now = 10_000_000;
        let expected = CpuQuotaStatus::ContentionDeferred(20_000_000);
        let assert_usage = |expected_usage| {
            assert_eq!(child.cpu_quota.inner.lock().period_usage_ns, expected_usage);
            assert_eq!(
                parent.cpu_quota.inner.lock().period_usage_ns,
                expected_usage
            );
        };
        assert_usage(0);

        // Phase A: force registry contention on the real IRQ entry point.
        let status = {
            let _writer = CGROUP_REGISTRY.write();
            charge_cpu_quota(child.id(), delta, now)
        };
        assert_eq!(status, expected);
        assert_usage(0);

        // Phase B (sched-4): holding an ancestor `limits` lock no longer stalls
        // tick quota charging because `has_finite_limit` is mirrored atomically
        // and `CpuQuotaInner` holds the authoritative quota parameters.
        // Phase C: the child quota lock is acquired before the parent lock;
        // failure to acquire the latter must not partially charge the child.
        let status = {
            let _quota = parent.cpu_quota.inner.lock();
            charge_cpu_quota_for_origin(child.clone(), delta, now)
        };
        assert_eq!(status, expected);
        assert_usage(0);

        // The deferred delta must land exactly once at both hierarchy levels,
        // even while an ancestor `limits` mutex is held concurrently.
        let status = {
            let _limits = parent.limits.lock();
            charge_cpu_quota_for_origin(child.clone(), delta, now)
        };
        assert_eq!(status, CpuQuotaStatus::Allowed);
        assert_usage(delta);

        delete_cgroup(child.id()).expect("delete quota child");
        delete_cgroup(parent.id()).expect("delete quota parent");
    }

    #[test]
    fn frozen_scheduler_registry_contention_is_fail_closed() {
        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        init();
        let parent = create_cgroup(0, CgroupControllers::CPU).expect("create freeze parent");
        let child =
            create_cgroup(parent.id(), CgroupControllers::CPU).expect("create freeze child");
        let _ = poll_throttle_replenishment(u64::MAX);
        parent.set_frozen(true).expect("freeze parent");
        let now = 10_000_000;

        let (scheduler, charge) = {
            let _writer = CGROUP_REGISTRY.write();
            assert_eq!(
                try_cpu_quota_is_throttled_for_cpu(child.id(), now, Some(0), true),
                Err(())
            );
            assert!(!poll_throttle_replenishment(u64::MAX));
            (
                cpu_quota_is_throttled_for_cpu(child.id(), now, Some(0)),
                charge_cpu_quota(child.id(), 1_000_000, now),
            )
        };
        assert_eq!(scheduler, Some(11_000_000));
        assert_eq!(charge, CpuQuotaStatus::ContentionDeferred(20_000_000));
        assert!(!poll_throttle_replenishment(10_999_999));
        assert!(poll_throttle_replenishment(11_000_000));

        assert_eq!(
            throttle_with_retry(child.id(), now, Some(0)),
            Some(u64::MAX)
        );
        assert!(!poll_throttle_replenishment(50_000_000));
        assert_eq!(
            charge_with_retry(child.id(), 1_000_000, now),
            CpuQuotaStatus::Throttled(u64::MAX)
        );

        parent.set_frozen(false).expect("thaw parent");
        assert!(poll_throttle_replenishment(now));
        assert_eq!(throttle_with_retry(child.id(), now, None), None);
        let status = charge_with_retry(child.id(), 1_000_000, now);
        assert_eq!(status, CpuQuotaStatus::Unlimited);
        assert!(!poll_throttle_replenishment(50_000_000));

        delete_cgroup(child.id()).expect("delete freeze child");
        delete_cgroup(parent.id()).expect("delete freeze parent");
    }

    #[test]
    fn hierarchical_cpu_weight_quota_and_stat_replenishment() {
        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
        let parent = create_cgroup(0, CgroupControllers::CPU).expect("create parent cpu cg");
        let child =
            create_cgroup(parent.id(), CgroupControllers::CPU).expect("create child cpu cg");
        let sibling = create_cgroup(0, CgroupControllers::CPU).expect("create sibling cpu cg");

        parent
            .set_limit(CgroupLimits {
                cpu_weight: Some(200),
                cpu_max: Some((40_000, 100_000)),
                ..Default::default()
            })
            .expect("set parent cpu limits");
        child
            .set_limit(CgroupLimits {
                cpu_weight: Some(75),
                cpu_max: Some((20_000, 100_000)),
                ..Default::default()
            })
            .expect("set child cpu limits");
        sibling
            .set_limit(CgroupLimits {
                cpu_weight: Some(400),
                ..Default::default()
            })
            .expect("set sibling cpu limits");

        // Hierarchical weight: parent 200 * child 75 / 100 == 150; sibling == 400.
        assert_eq!(weight_scale_with_retry(parent.id()), 200);
        assert_eq!(weight_scale_with_retry(child.id()), 150);
        assert_eq!(weight_scale_with_retry(sibling.id()), 400);

        // Hierarchical CPU time accounting propagates to parent and root.
        let root_before = root_cgroup().get_stats().cpu_time_ns;
        while child.get_stats().cpu_time_ns == 0 {
            account_cpu_time(child.id(), 15_000_000);
            if child.get_stats().cpu_time_ns == 0 {
                thread::yield_now();
            }
        }
        assert_eq!(child.get_stats().cpu_time_ns, 15_000_000);
        assert_eq!(parent.get_stats().cpu_time_ns, 15_000_000);
        assert!(root_cgroup().get_stats().cpu_time_ns >= root_before + 15_000_000);

        // Charge child up to 20ms quota in period [100ms, 200ms) -> Allowed.
        assert_eq!(
            charge_with_retry(child.id(), 20_000_000, 100_000_000),
            CpuQuotaStatus::Allowed
        );
        // Exceed child quota by 1ms -> Throttled until 200ms, sibling unaffected!
        assert_eq!(
            charge_with_retry(child.id(), 1_000_000, 121_000_000),
            CpuQuotaStatus::Throttled(200_000_000)
        );
        assert_eq!(
            throttle_with_retry(child.id(), 150_000_000, Some(0)),
            Some(200_000_000)
        );
        assert_eq!(
            throttle_with_retry(sibling.id(), 150_000_000, Some(0)),
            None
        );
        // Replenishment not yet due at 199ms, fires at 200ms.
        assert!(!poll_throttle_replenishment(199_000_000));
        assert!(poll_throttle_replenishment(200_000_000));
        // Window refreshes cleanly at 200ms -> child unthrottled and cpu.stat updated!
        retry_hosted_contention(|| {
            assert_eq!(throttle_with_retry(child.id(), 200_000_000, Some(0)), None);
            (child.get_stats().cpu_nr_periods >= 2).then_some(())
        });
        let child_stats = child.get_stats();
        assert!(child_stats.cpu_nr_periods >= 2);
        assert_eq!(child_stats.cpu_nr_throttled, 1);
        assert_eq!(child_stats.cpu_throttled_ns, 79_000_000);

        // Verify exact rational hierarchy scaling without intermediate clamp distortion:
        // parent = 1, child = 5_000, grandchild = 5_000 -> 100 * 0.01 * 50 * 50 = 2_500.
        let grand = create_cgroup(child.id(), CgroupControllers::CPU).expect("create grand");
        parent
            .set_limit(CgroupLimits {
                cpu_weight: Some(1),
                ..Default::default()
            })
            .expect("set parent weight 1");
        child
            .set_limit(CgroupLimits {
                cpu_weight: Some(5_000),
                cpu_max: Some((u64::MAX, 100_000)),
                ..Default::default()
            })
            .expect("set child weight 5000 + unlimited");
        grand
            .set_limit(CgroupLimits {
                cpu_weight: Some(5_000),
                ..Default::default()
            })
            .expect("set grand weight 5000");
        assert_eq!(weight_scale_with_retry(grand.id()), 2_500);

        delete_cgroup(grand.id()).expect("delete grand");
        delete_cgroup(child.id()).expect("delete child");
        delete_cgroup(parent.id()).expect("delete parent");
        delete_cgroup(sibling.id()).expect("delete sibling");
    }

    #[test]
    fn cgroup_psi_freeze_peaks_nice_and_descendants_contract() {
        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1. PSI EWMA math: tick-0 initialization, sustained 20s 100% stall, idle decay,
        //    and trigger parser bounds (including leading-NUL rejection).
        let psi = PsiResourceState::new();
        let s0 = psi.snapshot(0);
        assert_eq!(s0.some_total_us, 0);
        assert_eq!(s0.some_avg10, (0, 0));

        // 1 second of stall inside first 2-second window = 50% instantaneous load.
        psi.record_stall(1_000_000_000, 500_000_000);
        let s1 = psi.snapshot(2_000_000_000);
        assert_eq!(s1.some_total_us, 1_000_000);
        assert_eq!(s1.full_total_us, 500_000);
        assert!(s1.some_avg10.0 > 0);
        assert!(s1.full_avg10.0 > 0);

        // Sustained 20s 100% stall across 10 periods must drive avg10 above 80% (not decay to 0!).
        psi.record_stall(20_000_000_000, 20_000_000_000);
        let s_sustained = psi.snapshot(22_000_000_000);
        assert!(
            s_sustained.some_avg10.0 >= 80,
            "20s continuous 100% stall must raise avg10 >= 80%, got {:?}",
            s_sustained.some_avg10
        );
        assert!(s_sustained.full_avg10.0 >= 80);

        // Long idle (>512 periods) decays EWMA back to 0.00 while preserving cumulative total_us.
        let s2 = psi.snapshot(22_000_000_000 + 2_000_000_000 * 600);
        assert_eq!(s2.some_avg10, (0, 0));
        assert_eq!(s2.some_total_us, 21_000_000);

        assert_eq!(
            parse_psi_trigger("some 150000 1000000"),
            Ok((false, 150_000, 1_000_000))
        );
        assert_eq!(
            parse_psi_trigger("full 500000 500000\n\0"),
            Ok((true, 500_000, 500_000))
        );
        assert!(parse_psi_trigger("\0some 150000 1000000").is_err());
        assert!(parse_psi_trigger("some 0 1000000").is_err());
        assert!(parse_psi_trigger("some 1000001 1000000").is_err());
        assert!(parse_psi_trigger("some 100000 400000").is_err());
        assert!(parse_psi_trigger("some 100000 11000000").is_err());
        assert!(parse_psi_trigger("bogus 100000 1000000").is_err());

        // 2. cpu.weight.nice <-> cpu.weight conversion parity.
        assert_eq!(cpu_weight_from_nice(0), Ok(100));
        assert_eq!(nice_from_cpu_weight(100), 0);
        assert!(cpu_weight_from_nice(-20).unwrap() > 8000);
        assert_eq!(cpu_weight_from_nice(19), Ok(1));
        assert!(cpu_weight_from_nice(-21).is_err());
        assert!(cpu_weight_from_nice(20).is_err());

        // 3. Controller gating on memory_min/low/oom_group.
        let no_mem = create_cgroup(0, CgroupControllers::CPU).expect("create cpu-only cgroup");
        assert_eq!(
            no_mem.set_limit(CgroupLimits {
                memory_min: Some(4096),
                ..Default::default()
            }),
            Err(CgroupError::ControllerDisabled)
        );
        assert_eq!(
            no_mem.set_limit(CgroupLimits {
                memory_low: Some(4096),
                ..Default::default()
            }),
            Err(CgroupError::ControllerDisabled)
        );
        assert_eq!(
            no_mem.set_limit(CgroupLimits {
                memory_oom_group: Some(true),
                ..Default::default()
            }),
            Err(CgroupError::ControllerDisabled)
        );
        delete_cgroup(no_mem.id()).expect("delete cpu-only cgroup");

        // 4. Hierarchical cgroup.freeze, scheduler preemption/sentinel, and no spurious 20ms wakeup.
        let parent = create_cgroup(0, CgroupControllers::all()).expect("create parent");
        let child = create_cgroup(parent.id(), CgroupControllers::all()).expect("create child");
        assert_eq!(parent.count_descendants(), 1);
        assert_eq!(child.count_descendants(), 0);

        // Root cannot be frozen or killed.
        assert!(root_cgroup().set_frozen(true).is_err());
        assert!(root_cgroup().kill_subtree().is_err());

        // Freezing parent freezes child hierarchically and throttles both scheduler pick
        // (with u64::MAX sentinel, without arming a periodic timer) and charge_cpu_quota.
        assert!(!parent.is_effectively_frozen());
        assert!(!child.is_effectively_frozen());
        let _ = poll_throttle_replenishment(u64::MAX);
        parent.set_frozen(true).expect("freeze parent");
        assert!(parent.is_self_frozen());
        assert!(!child.is_self_frozen());
        assert!(child.is_effectively_frozen());
        assert_eq!(
            throttle_with_retry(child.id(), 10_000_000, Some(0)),
            Some(u64::MAX)
        );
        // Frozen-only throttle must NOT arm a 20 ms timer wakeup on CPU 0.
        assert!(!poll_throttle_replenishment(50_000_000));
        // Running task in frozen cgroup (even without cpu.max) must preempt on tick.
        assert_eq!(
            charge_with_retry(child.id(), 1_000_000, 10_000_000),
            CpuQuotaStatus::Throttled(u64::MAX)
        );

        parent.set_frozen(false).expect("thaw parent");
        let _ = poll_throttle_replenishment(u64::MAX);
        assert!(!parent.is_effectively_frozen());
        assert!(!child.is_effectively_frozen());
        assert_eq!(throttle_with_retry(child.id(), 10_000_000, None), None);

        // 5. pids.peak tracks committed attaches, never inflates on rejected ancestor pids.max,
        //    and resets cleanly.
        parent
            .set_limit(CgroupLimits {
                pids_max: Some(1),
                ..Default::default()
            })
            .expect("set parent pids.max=1");
        child.attach_task(88_001).expect("attach task 1");
        assert_eq!(child.get_stats().pids_peak, 1);
        assert_eq!(parent.get_stats().pids_peak, 1);
        assert_eq!(
            child.attach_task(88_002),
            Err(CgroupError::PidsLimitExceeded)
        );
        // Rejected ancestor pids.max must NOT inflate child.pids_peak!
        assert_eq!(child.get_stats().pids_peak, 1);
        assert_eq!(parent.get_stats().pids_events_max, 1);
        // kill_subtree on populated cgroup returns Ok without panicking/diverging.
        assert!(parent.kill_subtree().is_ok());
        child.detach_task(88_001).expect("detach task 1");
        assert_eq!(child.get_stats().pids_current, 0);
        assert_eq!(child.get_stats().pids_peak, 1);
        child.reset_pids_peak();
        assert_eq!(child.get_stats().pids_peak, 0);

        // 6. memory.peak, memory.min/low/oom.group protection, and hierarchical PSI propagation
        //    all the way to root_cgroup() / system_psi_snapshot().
        let root_mem_psi_before = system_psi_snapshot(PsiResource::Memory, 1_000_000).full_total_us;
        parent
            .set_limit(CgroupLimits {
                memory_max: Some(8192),
                memory_min: Some(4096),
                memory_low: Some(6144),
                memory_oom_group: Some(true),
                ..Default::default()
            })
            .expect("set memory limits");
        let lim = parent.limits();
        assert_eq!(lim.memory_min, Some(4096));
        assert_eq!(lim.memory_low, Some(6144));
        assert_eq!(lim.memory_oom_group, Some(true));

        try_charge_memory(child.id(), 4096).expect("charge 4096");
        // Child has memory.min=0 while parent has 4096 -> hierarchical emin = 0 (unprotected)!
        assert_eq!(
            memory_protection_for_origin(child.clone()),
            MemoryProtection::None
        );
        // Once child also sets memory.min=4096 (<= parent's 4096), both are within min -> MinProtected.
        child
            .set_limit(CgroupLimits {
                memory_min: Some(4096),
                memory_low: Some(6144),
                ..Default::default()
            })
            .expect("set child memory min/low");
        assert_eq!(
            memory_protection_for_origin(child.clone()),
            MemoryProtection::MinProtected
        );
        // Delegated boundary check must block raising memory.min/low above parent's protection,
        // and root cgroup must reject memory_min/low/oom_group (CFTYPE_NOT_ON_ROOT).
        assert_eq!(
            child.check_limit_boundary(&CgroupLimits {
                memory_min: Some(u64::MAX),
                ..Default::default()
            }),
            Err(CgroupError::PermissionDenied)
        );
        assert_eq!(
            parent.check_limit_boundary(&CgroupLimits {
                memory_min: Some(4096),
                ..Default::default()
            }),
            Err(CgroupError::PermissionDenied)
        );
        assert_eq!(
            root_cgroup().set_limit(CgroupLimits {
                memory_min: Some(4096),
                ..Default::default()
            }),
            Err(CgroupError::InvalidLimit)
        );
        // note_throttle_expiry_on_cpu must ignore u64::MAX frozen sentinel (no leaked slot).
        note_throttle_expiry_on_cpu(0, u64::MAX);
        assert!(!poll_throttle_replenishment(u64::MAX));
        assert_eq!(child.get_stats().memory_peak, 4096);
        assert_eq!(parent.get_stats().memory_peak, 4096);
        // Rejected over-limit charge must NOT bump memory.peak, MUST propagate memory PSI
        // hierarchically across child, parent, and root/system PSI!
        assert_eq!(
            try_charge_memory(child.id(), 8192),
            Err(CgroupError::MemoryLimitExceeded)
        );
        assert_eq!(child.get_stats().memory_peak, 4096);
        assert!(child.psi_snapshot(PsiResource::Memory).full_total_us >= 2_000);
        assert!(parent.psi_snapshot(PsiResource::Memory).full_total_us >= 2_000);
        let root_mem_psi_after = system_psi_snapshot(PsiResource::Memory, 1_000_000).full_total_us;
        assert!(root_mem_psi_after >= root_mem_psi_before + 2_000);
        assert_eq!(
            root_mem_psi_after,
            root_cgroup()
                .psi_snapshot(PsiResource::Memory)
                .full_total_us
        );

        // OOM kill event records memory_events_oom_kill hierarchically.
        on_oom_kill_event_for_origin(child.clone(), 999_999, 137);
        assert!(child.get_stats().memory_events_oom_kill >= 1);
        assert!(parent.get_stats().memory_events_oom_kill >= 1);

        uncharge_memory(child.id(), 4096);
        assert_eq!(child.get_stats().memory_current, 0);
        assert_eq!(child.get_stats().memory_peak, 4096);
        child.reset_memory_peak();
        assert_eq!(child.get_stats().memory_peak, 0);

        // 7. Deleting a frozen child cleans ANY_CGROUP_FROZEN without affecting unrelated frozen cgroups.
        let other = create_cgroup(0, CgroupControllers::all()).expect("create other");
        other.set_frozen(true).expect("freeze other");
        child.set_frozen(true).expect("freeze child before delete");
        delete_cgroup(child.id()).expect("delete frozen empty child");
        assert!(other.is_effectively_frozen());
        assert_eq!(ANY_CGROUP_FROZEN.load(Ordering::Acquire), 1);
        other.set_frozen(false).expect("thaw other");
        let _ = poll_throttle_replenishment(u64::MAX);
        delete_cgroup(other.id()).expect("delete other");
        delete_cgroup(parent.id()).expect("delete parent");
        assert_eq!(ANY_CGROUP_FROZEN.load(Ordering::Acquire), 0);
    }

    #[test]
    fn memcg_subtree_reclaim_and_high_breach_queue_reclaim_only_target_subtree() {
        let parent = create_cgroup(0, CgroupControllers::MEMORY).expect("parent");
        let child = create_cgroup(parent.id(), CgroupControllers::MEMORY).expect("child");
        let sibling = create_cgroup(0, CgroupControllers::MEMORY).expect("sibling");

        // Subtree collection includes parent + child and excludes sibling.
        let mut ids = [0u64; 16];
        let n = collect_subtree_ids(parent.id(), &mut ids);
        assert_eq!(n, 2);
        assert!(ids[..n].contains(&parent.id()));
        assert!(ids[..n].contains(&child.id()));
        assert!(!ids[..n].contains(&sibling.id()));

        // Populate PAGE_CACHE entries owned by child and sibling.
        let inode_child = 0x9900_0001u64;
        let inode_sib = 0x9900_0002u64;
        let p_child = mm::find_or_create_page(
            inode_child,
            0,
            child.id(),
            |cg, bytes| try_charge_memory(cg, bytes).is_ok(),
            uncharge_memory,
            || Some(0x9100),
        )
        .expect("child cache page");
        p_child.set_state(mm::PageState::Uptodate);
        drop(p_child);

        let p_sib = mm::find_or_create_page(
            inode_sib,
            0,
            sibling.id(),
            |cg, bytes| try_charge_memory(cg, bytes).is_ok(),
            uncharge_memory,
            || Some(0x9101),
        )
        .expect("sibling cache page");
        p_sib.set_state(mm::PageState::Uptodate);
        drop(p_sib);

        // Proactive memory.reclaim on `parent` reclaims child's page without touching sibling.
        let before = mm::reclaim::vmstat_snapshot().memcg_reclaimed;
        let reclaimed = reclaim_cgroup_memory(parent.id(), 4096).expect("reclaim parent");
        assert_eq!(reclaimed, 4096);
        assert!(mm::PAGE_CACHE.find_get_page(inode_child, 0).is_none());
        assert!(mm::PAGE_CACHE.find_get_page(inode_sib, 0).is_some());
        assert!(mm::reclaim::vmstat_snapshot().memcg_reclaimed > before);

        // Breaching memory.high enqueues the cgroup for asynchronous kswapd0 reclaim.
        sibling
            .set_limit(CgroupLimits {
                memory_high: Some(1024),
                ..Default::default()
            })
            .expect("set sibling memory.high");
        assert!(try_charge_memory(sibling.id(), 4096).is_ok());
        assert!(has_pending_high_reclaim());
        let drained = drain_pending_high_reclaim_cgroups();
        assert!(drained >= 1);
        assert!(mm::PAGE_CACHE.find_get_page(inode_sib, 0).is_none());

        uncharge_memory(sibling.id(), 4096);
        delete_cgroup(child.id()).expect("delete child");
        delete_cgroup(parent.id()).expect("delete parent");
        delete_cgroup(sibling.id()).expect("delete sibling");
    }

    #[test]
    fn batch11a_delegated_migrate_requires_delegated_lca() {
        mm::publish_heap_budgets();
        init();
        let strict = create_cgroup(0, CgroupControllers::MEMORY).expect("strict");
        let loose = create_cgroup(0, CgroupControllers::MEMORY).expect("loose");
        let strict_a = create_cgroup(strict.id(), CgroupControllers::MEMORY).expect("strict_a");
        let loose_b = create_cgroup(loose.id(), CgroupControllers::MEMORY).expect("loose_b");
        let strict_a1 = create_cgroup(strict_a.id(), CgroupControllers::MEMORY).expect("strict_a1");
        let strict_a2 = create_cgroup(strict_a.id(), CgroupControllers::MEMORY).expect("strict_a2");

        // Delegate two disjoint subtrees (`strict/a` and `loose/b`) to UID 1000
        // while leaving `strict`, `loose`, and root undelegated (root-owned).
        delegate_cgroup(strict_a.id(), Some(1000), true).expect("delegate strict_a");
        delegate_cgroup(loose_b.id(), Some(1000), true).expect("delegate loose_b");
        assert!(strict_a.is_delegated_to(1000));
        assert!(!strict_a.is_delegated_by_ancestor(1000));
        assert!(strict_a1.is_delegated_by_ancestor(1000));
        assert!(!strict_a1.is_delegated_by_ancestor(1001));

        // Migrating across disjoint delegated subtrees must be denied because
        // their LCA (root) is NOT delegated to UID 1000.
        assert_eq!(
            authorize_cgroup_migrate(strict_a.id(), loose_b.id(), Some(1000), false, false),
            Err(CgroupError::PermissionDenied)
        );
        // Migrating between siblings inside the SAME delegated subtree (LCA = strict_a,
        // delegated to UID 1000) must succeed!
        assert_eq!(
            authorize_cgroup_migrate(strict_a1.id(), strict_a2.id(), Some(1000), false, false),
            Ok(())
        );

        delete_cgroup(strict_a1.id()).expect("del a1");
        delete_cgroup(strict_a2.id()).expect("del a2");
        delete_cgroup(strict_a.id()).expect("del a");
        delete_cgroup(loose_b.id()).expect("del b");
        delete_cgroup(strict.id()).expect("del strict");
        delete_cgroup(loose.id()).expect("del loose");
    }

    #[test]
    fn cgroup_effective_cpu_weight_scale_handles_32_level_deep_hierarchy() {
        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        init();
        assert_eq!(MAX_CGROUP_DEPTH, 32);
        let mut chain = alloc::vec::Vec::new();
        let mut parent = 0u64;
        for level in 0..MAX_CGROUP_DEPTH {
            let node = create_cgroup(parent, CgroupControllers::CPU).expect("create deep cgroup");
            // Alternate extreme weights (10_000 = 100x, 1 = 0.01x) across all 32
            // levels so naive u128 multiplication (100^32 = 1e64) would overflow,
            // while balanced pairs must evaluate back to 1.0x. The leaf's 3 leaves
            // a scale of 300, which differs from the default of 100.
            let w = match level {
                _ if level % 2 == 0 => 10_000,
                _ if level == MAX_CGROUP_DEPTH - 1 => 3,
                _ => 1,
            };
            node.cpu_weight_atomic.store(w, Ordering::Release);
            parent = node.id();
            chain.push(node);
        }
        // Exceeding MAX_CGROUP_DEPTH must fail with DepthLimit.
        assert_eq!(
            create_cgroup(parent, CgroupControllers::CPU).err(),
            Some(CgroupError::DepthLimit)
        );
        let leaf_id = chain.last().unwrap().id();
        assert_eq!(weight_scale_with_retry(leaf_id), 300);

        // Set all 32 levels to max weight (10_000): must saturate cleanly to 10_000.
        for node in &chain {
            node.cpu_weight_atomic.store(10_000, Ordering::Release);
        }
        bump_cpu_weight_generation();
        assert_eq!(weight_scale_with_retry(leaf_id), 10_000);

        // Set all 32 levels to min weight (1): must saturate cleanly to 1.
        for node in &chain {
            node.cpu_weight_atomic.store(1, Ordering::Release);
        }
        bump_cpu_weight_generation();
        assert_eq!(weight_scale_with_retry(leaf_id), 1);

        while let Some(node) = chain.pop() {
            delete_cgroup(node.id()).expect("delete deep cgroup");
        }
    }

    #[test]
    fn sched4_unlimited_charge_and_root_throttle_probes_take_no_global_locks() {
        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        init();

        let unlimited_child =
            create_cgroup(0, CgroupControllers::CPU).expect("create unlimited child");
        let limited_sibling =
            create_cgroup(0, CgroupControllers::CPU).expect("create limited sibling");
        limited_sibling
            .set_limit(CgroupLimits {
                cpu_max: Some((20_000, 100_000)),
                ..Default::default()
            })
            .expect("arm finite quota on unrelated sibling");

        // Holding ROOT_CGROUP.limits (and child.limits) while charging a task with
        // no cpu.max in its chain must return Unlimited, never ContentionDeferred.
        // Use `charge_cpu_quota_for_origin` for the child so an unrelated parallel
        // registry writer cannot introduce a spurious `ContentionDeferred`.
        {
            let _root_limits = ROOT_CGROUP.limits.lock();
            let _child_limits = unlimited_child.limits.lock();
            assert_eq!(
                charge_cpu_quota(0, 1_000_000, 10_000_000),
                CpuQuotaStatus::Unlimited
            );
            assert_eq!(
                charge_cpu_quota_for_origin(unlimited_child.clone(), 1_000_000, 10_000_000),
                CpuQuotaStatus::Unlimited
            );
        }

        // Probing 16 root-cgroup candidates must take zero CGROUP_REGISTRY reads
        // and zero CpuQuotaInner locks even while an unrelated sibling has an
        // active cpu.max.
        let reg_before = hotpath_test_counters::registry_reads();
        let quota_before = hotpath_test_counters::quota_locks();
        for _ in 0..16 {
            assert_eq!(cpu_quota_is_throttled_for_cpu(0, 10_000_000, None), None);
            assert_eq!(effective_cpu_weight_scale(0), 100);
        }
        assert_eq!(
            hotpath_test_counters::registry_reads(),
            reg_before,
            "root cgroup scheduler probes must not touch CGROUP_REGISTRY"
        );
        assert_eq!(
            hotpath_test_counters::quota_locks(),
            quota_before,
            "root cgroup scheduler probes must not acquire CpuQuotaInner"
        );

        delete_cgroup(limited_sibling.id()).expect("delete limited sibling");
        delete_cgroup(unlimited_child.id()).expect("delete unlimited child");
    }

    #[test]
    fn sched4_weight_generation_caches_hierarchical_weight_in_pcb() {
        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        init();

        let parent = create_cgroup(0, CgroupControllers::CPU).expect("create weight parent");
        let child =
            create_cgroup(parent.id(), CgroupControllers::CPU).expect("create weight child");
        parent
            .set_limit(CgroupLimits {
                cpu_weight: Some(200),
                ..Default::default()
            })
            .expect("set parent weight");
        child
            .set_limit(CgroupLimits {
                cpu_weight: Some(150),
                ..Default::default()
            })
            .expect("set child weight");

        let mut proc = crate::process::Process::new(9001, 1, alloc::string::String::from("w"), 120);
        proc.cgroup_id = child.id();
        // Retry if an unrelated parallel test temporarily contended
        // `CGROUP_REGISTRY.try_read()` or bumped `CGROUP_WEIGHT_GENERATION`.
        let expected_initial = crate::sched_policy::effective_fair_weight(0, 0, 300);
        let mut verified_cached = false;
        for _ in 0..32 {
            // Wait for any concurrent CGROUP_REGISTRY writer (such as
            // `uncharge_ports_waits_for_registry_writer`) before sampling.
            drop(CGROUP_REGISTRY.read());
            let gen_before = cpu_weight_generation();
            proc.refresh_eevdf_weight();
            if proc.eevdf.weight != expected_initial {
                core::hint::spin_loop();
                continue;
            }
            let reg_before = hotpath_test_counters::registry_reads();
            for _ in 0..16 {
                proc.refresh_eevdf_weight();
            }
            if cpu_weight_generation() == gen_before {
                assert_eq!(
                    hotpath_test_counters::registry_reads(),
                    reg_before,
                    "cached refresh_eevdf_weight must not re-walk CGROUP_REGISTRY"
                );
                verified_cached = true;
                break;
            }
        }
        assert!(
            verified_cached,
            "failed to observe stable cached refresh_eevdf_weight window"
        );

        // Updating an ancestor's cpu.weight bumps CGROUP_WEIGHT_GENERATION and
        // invalidates the weight cache automatically.
        parent
            .set_limit(CgroupLimits {
                cpu_weight: Some(400),
                ..Default::default()
            })
            .expect("bump parent weight");
        let expected_updated = crate::sched_policy::effective_fair_weight(0, 0, 600);
        let mut observed_updated = false;
        for _ in 0..32 {
            drop(CGROUP_REGISTRY.read());
            proc.refresh_eevdf_weight();
            if proc.eevdf.weight == expected_updated {
                observed_updated = true;
                break;
            }
            core::hint::spin_loop();
        }
        assert!(
            observed_updated,
            "expected weight {} after parent update, got {}",
            expected_updated, proc.eevdf.weight
        );

        delete_cgroup(child.id()).expect("delete weight child");
        delete_cgroup(parent.id()).expect("delete weight parent");
    }

    #[test]
    fn delete_cgroup_reparents_page_cache_and_shared_anon_without_underflow() {
        mm::publish_heap_budgets();
        init();
        let _ = mem_unpin_underflow_take();

        // Build 3-level tree: root -> P (MEMORY|PIDS) -> C (MEMORY|PIDS) -> G (PIDS-only).
        let p = create_cgroup(0, CgroupControllers::MEMORY | CgroupControllers::PIDS)
            .expect("create P");
        let p_id = p.id();
        let c = create_cgroup(p_id, CgroupControllers::MEMORY | CgroupControllers::PIDS)
            .expect("create C");
        let c_id = c.id();
        let g = create_cgroup(c_id, CgroupControllers::PIDS).expect("create G");
        let g_id = g.id();

        let pc_bytes = mm::page_cache::PAGE_CACHE_CGROUP_CHARGE_BYTES;
        let test_inode = 0x3940_C600_0001u64;

        // 1. Charge a real global PAGE_CACHE entry to MEMORY-disabled grandchild G,
        //    and another PAGE_CACHE entry to child C.
        let pg_g = mm::page_cache::find_or_create_page(
            test_inode,
            0,
            g_id,
            |cg, bytes| try_charge_memory(cg, bytes).is_ok(),
            uncharge_memory,
            || Some(0x8100),
        )
        .expect("charge G page cache");
        pg_g.set_state(mm::page_cache::PageState::Uptodate);
        let pg_c = mm::page_cache::find_or_create_page(
            test_inode,
            1,
            c_id,
            |cg, bytes| try_charge_memory(cg, bytes).is_ok(),
            uncharge_memory,
            || Some(0x8200),
        )
        .expect("charge C page cache");
        pg_c.set_state(mm::page_cache::PageState::Uptodate);

        // 2. Also charge a tracked SharedAnonRegion/SharedAnonPages object
        //    (1 primary + 1 alias slot) to child C (simulating a surviving
        //    shared mapping / memfd / io_uring).
        let shared =
            crate::fork::SharedAnonRegion::try_new(0x1000_0000, 0x2000, 3).expect("shared anon");
        try_charge_memory(c_id, 0x1000).expect("charge C shared anon");
        shared.with_slot_mut(0, |slot| {
            *slot = Some(crate::fork::SharedPage {
                phys_addr: 0x0,
                owner: c_id,
                secret_aliases: 0,
                is_alias: false,
            });
        });
        shared.with_slot_mut(1, |slot| {
            *slot = Some(crate::fork::SharedPage {
                phys_addr: 0x0,
                owner: c_id,
                secret_aliases: 0,
                is_alias: true,
            });
        });

        let expected_total = 2 * pc_bytes + 0x1000;
        assert_eq!(g.stats.mem_pinned.load(Ordering::SeqCst), pc_bytes);
        assert_eq!(g.stats.memory_current.load(Ordering::SeqCst), 0);
        assert_eq!(c.stats.mem_pinned.load(Ordering::SeqCst), pc_bytes + 0x1000);
        assert_eq!(
            c.stats.memory_current.load(Ordering::SeqCst),
            expected_total
        );
        assert_eq!(
            p.stats.memory_current.load(Ordering::SeqCst),
            expected_total
        );
        let p_peak_before = p.stats.memory_peak.load(Ordering::SeqCst);

        // 3. Deleting MEMORY-disabled leaf G reparents pg_g -> C without double-counting
        //    or inflating P's memory.peak.
        delete_cgroup(g_id).expect("delete G reparents page cache to C");
        assert!(lookup_cgroup(g_id).is_none());
        assert_eq!(pg_g.owner_cgroup_id(), c_id);
        assert_eq!(
            c.stats.mem_pinned.load(Ordering::SeqCst),
            2 * pc_bytes + 0x1000
        );
        assert_eq!(
            c.stats.memory_current.load(Ordering::SeqCst),
            expected_total
        );
        assert_eq!(
            p.stats.memory_current.load(Ordering::SeqCst),
            expected_total
        );
        assert_eq!(p.stats.memory_peak.load(Ordering::SeqCst), p_peak_before);

        // 4. Deleting C reparents both PAGE_CACHE entries + SharedAnonPages -> P.
        delete_cgroup(c_id).expect("delete C reparents page cache and shared anon to P");
        assert!(lookup_cgroup(c_id).is_none());
        assert_eq!(pg_g.owner_cgroup_id(), p_id);
        assert_eq!(pg_c.owner_cgroup_id(), p_id);
        assert_eq!(shared.slot(0).unwrap().owner, p_id);
        assert_eq!(shared.slot(1).unwrap().owner, p_id);
        assert_eq!(p.stats.mem_pinned.load(Ordering::SeqCst), expected_total);
        assert_eq!(
            p.stats.memory_current.load(Ordering::SeqCst),
            expected_total
        );
        assert_eq!(p.stats.memory_peak.load(Ordering::SeqCst), p_peak_before);

        // 5. Release the backing objects: charges uncharge cleanly from P (0 underflow)
        //    and P itself now deletes cleanly.
        drop(pg_g);
        drop(pg_c);
        assert_eq!(
            mm::page_cache::PAGE_CACHE.invalidate_range(test_inode, 0, 1),
            2
        );
        drop(shared);
        assert_eq!(p.stats.mem_pinned.load(Ordering::SeqCst), 0);
        assert_eq!(p.stats.memory_current.load(Ordering::SeqCst), 0);
        assert_eq!(mem_unpin_underflow_take(), 0);
        delete_cgroup(p_id).expect("delete reconciled P");

        // 6. Unbacked synthetic charges must still be rejected fail-closed.
        run_cgroup_mem_pinned_delete_gate_self_test();
    }

    #[test]
    fn io_max_bps_and_hierarchical_stat_and_episode_counting() {
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let parent = create_cgroup(0, CgroupControllers::IO).expect("create parent io cgroup");
        let child =
            create_cgroup(parent.id(), CgroupControllers::IO).expect("create child io cgroup");

        child
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(4096),
                ..Default::default()
            })
            .expect("set io.max bps");

        let clock_ns = core::cell::Cell::new(1_000_000_000u64);
        let start_ns = clock_ns.get();
        let mut sleeps = 0u64;
        for _ in 0..8 {
            let lease = acquire_io_lease_inner(
                4096,
                IoDirection::Read,
                || child.id(),
                || clock_ns.get(),
                || false,
                || false,
                || true,
                |until, now| {
                    sleeps += 1;
                    let step = until
                        .saturating_sub(now)
                        .clamp(1_000, MAX_IO_THROTTLE_SLEEP_NS);
                    clock_ns.set(clock_ns.get().saturating_add(step));
                },
            )
            .expect("admitted");
            lease.finish_at(4096, clock_ns.get());
        }
        let elapsed_ns = clock_ns.get() - start_ns;
        assert!(
            elapsed_ns >= 4 * NS_PER_SEC,
            "32 KiB at 4 KiB/s (16 KiB burst) must throttle >= 4s, got {} ns",
            elapsed_ns
        );
        assert!(sleeps > 0);
        let child_stats = child.get_stats();
        let parent_stats = parent.get_stats();
        assert_eq!(child_stats.io_read_bytes, 32_768);
        assert_eq!(child_stats.io_read_ios, 8);
        // 4 operations fit in burst (16 KiB), 4 operations throttle -> exactly 4 episodes,
        // NOT ~40 retry attempts!
        assert_eq!(child_stats.io_throttle_events, 4);
        assert!(parent_stats.io_read_bytes >= 32_768);
        assert!(parent_stats.io_read_ios >= 8);

        let _ = delete_cgroup(child.id());
        let _ = delete_cgroup(parent.id());
    }

    #[test]
    fn io_max_iops_one_makes_steady_progress_under_frequent_wakeups() {
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let iops_cg = create_cgroup(0, CgroupControllers::IO).expect("create iops=1 cgroup");
        iops_cg
            .set_limit(CgroupLimits {
                io_max_iops_per_sec: Some(1),
                ..Default::default()
            })
            .expect("set io.max iops=1");

        let iops_clock = core::cell::Cell::new(5_000_000_000u64);
        let iops_start = iops_clock.get();
        for _ in 0..6 {
            let lease = acquire_io_lease_inner(
                512,
                IoDirection::Write,
                || iops_cg.id(),
                || iops_clock.get(),
                || false,
                || false,
                || true,
                |_until, _now| {
                    iops_clock.set(iops_clock.get().saturating_add(10_000_000));
                },
            )
            .expect("admitted");
            lease.finish_at(512, iops_clock.get());
        }
        let iops_elapsed = iops_clock.get() - iops_start;
        assert!(
            iops_elapsed >= 2 * NS_PER_SEC && iops_elapsed <= 2 * NS_PER_SEC + 50_000_000,
            "6 IOs at 1 IOPS (burst 4) should complete in ~2s without starving, got {} ns",
            iops_elapsed
        );
        assert_eq!(iops_cg.get_stats().io_write_ios, 6);
        assert_eq!(iops_cg.get_stats().io_write_bytes, 6 * 512);
        // Operations 5 and 6 throttled -> exactly 2 episodes despite ~200 10 ms wakeups.
        assert_eq!(iops_cg.get_stats().io_throttle_events, 2);

        let _ = delete_cgroup(iops_cg.id());
    }

    #[test]
    fn io_max_sigkill_interrupt_aborts_and_refunds_partial_reservation() {
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let cg = create_cgroup(0, CgroupControllers::IO).expect("create sigkill cgroup");
        cg.set_limit(CgroupLimits {
            io_max_bytes_per_sec: Some(100),
            io_max_iops_per_sec: Some(1),
            ..Default::default()
        })
        .expect("set limits");

        let clock = core::cell::Cell::new(10_000_000_000u64);
        // Oversized 800-byte request (burst=400): reserves 400 bytes on first loop,
        // then gets SIGKILL during first sleep -> must abort and refund the 400 bytes
        // without consuming an IOPS token!
        let killed = core::cell::Cell::new(false);
        let mut sleeps = 0u32;
        let res = acquire_io_lease_inner(
            800,
            IoDirection::Write,
            || cg.id(),
            || clock.get(),
            || killed.get(),
            || false,
            || true,
            |_until, _now| {
                sleeps += 1;
                killed.set(true);
            },
        );
        assert_eq!(res.err(), Some(IoThrottleStatus::Interrupted));
        assert_eq!(sleeps, 1);

        // Full burst (400 bytes, 4 IOPS) must be restored cleanly after cancellation.
        let bucket = cg.io_throttle.state.lock();
        assert_eq!(bucket.byte_tokens, 400);
        assert_eq!(bucket.iops_tokens, 4);
        assert!(!bucket.has_waiters());
        drop(bucket);

        let _ = delete_cgroup(cg.id());
    }

    #[test]
    fn io_max_oversized_request_after_idle_and_sibling_fairness() {
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let cg = create_cgroup(0, CgroupControllers::IO).expect("create oversized cgroup");
        cg.set_limit(CgroupLimits {
            io_max_bytes_per_sec: Some(1),
            ..Default::default()
        })
        .expect("set bps=1");

        // Seed bucket at t=1s and consume 1 byte.
        assert_eq!(
            charge_io(cg.id(), 1, IoDirection::Read, NS_PER_SEC),
            IoThrottleStatus::Allowed
        );
        // Direct charge_io on oversized request (> 4B burst) must return NeedsReservation
        // and never bypass the 4B burst cap even after 100 seconds of idle time.
        let idle_t = 101 * NS_PER_SEC;
        assert_eq!(
            charge_io(cg.id(), 100, IoDirection::Read, idle_t),
            IoThrottleStatus::NeedsReservation
        );
        assert_eq!(cg.io_throttle.state.lock().byte_tokens, 4);

        // Full 100-byte request after 100s idle must take >= 96 seconds (not 0s!).
        let clock = core::cell::Cell::new(idle_t);
        let lease = acquire_io_lease_inner(
            100,
            IoDirection::Read,
            || cg.id(),
            || clock.get(),
            || false,
            || false,
            || true,
            |until, now| {
                let step = until
                    .saturating_sub(now)
                    .clamp(1_000, MAX_IO_THROTTLE_SLEEP_NS);
                clock.set(clock.get().saturating_add(step));
            },
        )
        .expect("oversized admitted");
        lease.finish_at(100, clock.get());
        assert!(
            clock.get() - idle_t >= 96 * NS_PER_SEC,
            "100B at 1 B/s (4B burst) after idle must take >= 96s, got {} ns",
            clock.get() - idle_t
        );

        // Competing 1-byte sibling requests must NOT starve an 8-byte oversized request:
        // start with empty bucket; sibling probes every 1s while oversized request waits.
        let fair_start = clock.get();
        let fair_clock = core::cell::Cell::new(fair_start);
        let mut sibling_admitted = 0u32;
        let lease2 = acquire_io_lease_inner(
            8,
            IoDirection::Read,
            || cg.id(),
            || fair_clock.get(),
            || false,
            || false,
            || true,
            |_until, _now| {
                // Advance 1s and let a 1-byte sibling attempt to grab the refilled byte first.
                fair_clock.set(fair_clock.get().saturating_add(NS_PER_SEC));
                if charge_io(cg.id(), 1, IoDirection::Read, fair_clock.get())
                    == IoThrottleStatus::Allowed
                {
                    sibling_admitted += 1;
                }
            },
        )
        .expect("oversized makes progress alongside sibling");
        lease2.finish_at(8, fair_clock.get());
        assert!(
            fair_clock.get() - fair_start <= 20 * NS_PER_SEC,
            "oversized request must not starve behind 1B sibling"
        );
        assert!(
            (2..=8).contains(&sibling_admitted),
            "BOTH oversized and 1B sibling must make positive bounded progress (got sibling_admitted={})",
            sibling_admitted
        );

        // Two concurrent queued AsyncIoReservation waiters (oversized 8B + 1B sibling)
        // sharing the 1 B/s bucket must alternate rather than oversized monopolizing it.
        let mut t_rr = fair_clock.get();
        let mut oversized = AsyncIoReservation::new(8, IoDirection::Read);
        let mut small = AsyncIoReservation::new(1, IoDirection::Read);
        let mut small_completed_before_oversized = false;
        let mut oversized_done = false;
        let mut small_done = false;
        for _ in 0..24 {
            if !oversized_done {
                if let AsyncIoStep::Admitted(l) = oversized.try_advance_at(cg.id(), t_rr) {
                    l.finish_at(8, t_rr);
                    oversized_done = true;
                }
            }
            if !small_done {
                if let AsyncIoStep::Admitted(l) = small.try_advance_at(cg.id(), t_rr) {
                    l.finish_at(1, t_rr);
                    small_done = true;
                    if !oversized_done {
                        small_completed_before_oversized = true;
                    }
                }
            }
            if oversized_done && small_done {
                break;
            }
            t_rr = t_rr.saturating_add(NS_PER_SEC);
        }
        assert!(oversized_done && small_done);
        assert!(
            small_completed_before_oversized,
            "queued 1B sibling must complete before oversized 8B waiter monopolizes ancestor"
        );

        let _ = delete_cgroup(cg.id());
    }

    #[test]
    fn io_max_transactional_ancestor_admission_no_partial_leak() {
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let parent = create_cgroup(0, CgroupControllers::IO).expect("create parent");
        let child_a = create_cgroup(parent.id(), CgroupControllers::IO).expect("create child_a");
        let child_b = create_cgroup(parent.id(), CgroupControllers::IO).expect("create child_b");

        parent
            .set_limit(CgroupLimits {
                io_max_iops_per_sec: Some(1),
                ..Default::default()
            })
            .expect("parent iops=1");
        child_a
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(1000),
                io_max_iops_per_sec: Some(10),
                ..Default::default()
            })
            .expect("child_a limits");
        child_b
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(1000),
                io_max_iops_per_sec: Some(10),
                ..Default::default()
            })
            .expect("child_b limits");

        let t = 10 * NS_PER_SEC;
        // Drain parent's 4-IOPS burst down to 1 remaining token using child_a.
        for _ in 0..3 {
            assert_eq!(
                charge_io(child_a.id(), 100, IoDirection::Read, t),
                IoThrottleStatus::Allowed
            );
        }
        assert_eq!(parent.io_throttle.state.lock().iops_tokens, 1);

        // Child A takes the last parent token; Child B must be throttled WITHOUT
        // losing any of Child B's own byte or IOPS tokens!
        assert_eq!(
            charge_io(child_a.id(), 100, IoDirection::Read, t),
            IoThrottleStatus::Allowed
        );
        assert!(matches!(
            charge_io(child_b.id(), 500, IoDirection::Read, t),
            IoThrottleStatus::Throttled(_)
        ));
        let b_bucket = child_b.io_throttle.state.lock();
        assert_eq!(
            b_bucket.byte_tokens, 4000,
            "child_b must not leak byte tokens"
        );
        assert_eq!(
            b_bucket.iops_tokens, 40,
            "child_b must not leak IOPS tokens"
        );
        drop(b_bucket);

        let _ = delete_cgroup(child_b.id());
        let _ = delete_cgroup(child_a.id());
        let _ = delete_cgroup(parent.id());
    }

    #[test]
    fn io_max_dynamic_limit_updates_and_generation_safe_refunds() {
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let parent = create_cgroup(0, CgroupControllers::IO).expect("create parent");
        let child = create_cgroup(parent.id(), CgroupControllers::IO).expect("create child");

        // 1. Lowering a limit clamps existing credit immediately.
        child
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(1000),
                ..Default::default()
            })
            .expect("set 1000");
        assert_eq!(
            charge_io(child.id(), 1000, IoDirection::Read, 10 * NS_PER_SEC),
            IoThrottleStatus::Allowed
        );
        assert_eq!(child.io_throttle.state.lock().byte_tokens, 3000);
        let _ = child
            .io_throttle
            .apply_limit(Some(Some(1)), None, 10 * NS_PER_SEC)
            .expect("apply_limit");
        assert_eq!(
            child.io_throttle.state.lock().byte_tokens,
            4,
            "tightening to 1 B/s must clamp 3000 stale tokens to 4B burst"
        );

        // 2. Raising a limit settles elapsed time at the OLD rate first (no manufactured credit).
        assert_eq!(
            charge_io(child.id(), 4, IoDirection::Read, 10 * NS_PER_SEC),
            IoThrottleStatus::Allowed
        );
        assert_eq!(child.io_throttle.state.lock().byte_tokens, 0);
        // 2 seconds elapse at 1 B/s -> earns 2 bytes, THEN rate is raised to 1000 B/s.
        let _ = child
            .io_throttle
            .apply_limit(Some(Some(1000)), None, 12 * NS_PER_SEC)
            .expect("apply_limit");
        assert_eq!(
            child.io_throttle.state.lock().byte_tokens,
            2,
            "raising limit must settle elapsed 2s at old 1 B/s rate, not new 1000 B/s"
        );

        // 3. Clearing a limit via u64::MAX resets bucket state cleanly.
        child
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(u64::MAX),
                ..Default::default()
            })
            .expect("clear limit via u64::MAX");
        assert_eq!(child.limits.lock().io_max_bytes_per_sec, None);
        assert_eq!(
            charge_io(child.id(), 10_000, IoDirection::Read, 12 * NS_PER_SEC),
            IoThrottleStatus::Unlimited
        );

        // 4. Unlimited -> limited during a lease, followed by cancellation, must NOT manufacture credit.
        child
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(100),
                ..Default::default()
            })
            .expect("child 100");
        let lease = acquire_io_lease_inner(
            100,
            IoDirection::Read,
            || child.id(),
            || 20 * NS_PER_SEC,
            || false,
            || false,
            || true,
            |_, _| {},
        )
        .expect("lease");
        // Parent becomes limited AFTER lease was admitted (parent had byte_debit == 0).
        parent
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(100),
                ..Default::default()
            })
            .expect("parent 100");
        assert_eq!(
            charge_io(parent.id(), 400, IoDirection::Read, 20 * NS_PER_SEC),
            IoThrottleStatus::Allowed
        );
        assert_eq!(parent.io_throttle.state.lock().byte_tokens, 0);
        lease.cancel_at(20 * NS_PER_SEC);
        assert_eq!(
            parent.io_throttle.state.lock().byte_tokens,
            0,
            "cancelling lease must not credit ancestor that was unlimited at admission"
        );

        // 5. Clear and re-enable limit before an old lease drops -> stale generation refund ignored.
        parent
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(u64::MAX),
                ..Default::default()
            })
            .expect("clear parent");
        let lease2 = acquire_io_lease_inner(
            200,
            IoDirection::Read,
            || child.id(),
            || 25 * NS_PER_SEC,
            || false,
            || false,
            || true,
            |_, _| {},
        )
        .expect("lease2");
        child
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(u64::MAX),
                ..Default::default()
            })
            .expect("clear");
        child
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(100),
                ..Default::default()
            })
            .expect("re-enable");
        assert_eq!(
            charge_io(child.id(), 400, IoDirection::Read, 25 * NS_PER_SEC),
            IoThrottleStatus::Allowed
        );
        assert_eq!(child.io_throttle.state.lock().byte_tokens, 0);
        lease2.cancel_at(25 * NS_PER_SEC);
        assert_eq!(
            child.io_throttle.state.lock().byte_tokens,
            0,
            "stale-generation lease drop must not inject credit into re-enabled bucket"
        );

        let _ = delete_cgroup(child.id());
        let _ = delete_cgroup(parent.id());
    }

    #[test]
    fn io_max_migration_and_deletion_surviving_ancestor_accounting() {
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let parent =
            create_cgroup(0, CgroupControllers::IO | CgroupControllers::MEMORY).expect("parent");
        let child_a = create_cgroup(parent.id(), CgroupControllers::IO).expect("child_a");
        let child_b = create_cgroup(parent.id(), CgroupControllers::IO).expect("child_b");

        child_a
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(100),
                ..Default::default()
            })
            .expect("child_a 100");

        // 1. Mid-reservation migration from child_a (throttled) to child_b (unlimited)
        //    must refund child_a's partial reservation and admit under child_b.
        let cur_cg = core::cell::Cell::new(child_a.id());
        let clock = core::cell::Cell::new(30 * NS_PER_SEC);
        let lease = acquire_io_lease_inner(
            800,
            IoDirection::Write,
            || cur_cg.get(),
            || clock.get(),
            || false,
            || false,
            || true,
            |_until, _now| {
                // Migrate mid-wait from child_a to child_b!
                cur_cg.set(child_b.id());
            },
        )
        .expect("admitted after migration");
        assert_eq!(
            child_a.io_throttle.state.lock().byte_tokens,
            400,
            "migrating away mid-reservation must refund old cgroup's partial debit"
        );
        lease.finish_at(800, clock.get());
        assert_eq!(child_a.get_stats().io_write_bytes, 0);
        assert_eq!(child_b.get_stats().io_write_bytes, 800);

        // 2. Origin cgroup deleted between admission and finish(): surviving parent
        //    and root must STILL receive exact completion statistics!
        let parent_before = parent.get_stats().io_read_bytes;
        let lease_del = acquire_io_lease_inner(
            256,
            IoDirection::Read,
            || child_a.id(),
            || 31 * NS_PER_SEC,
            || false,
            || false,
            || true,
            |_, _| {},
        )
        .expect("admitted");
        delete_cgroup(child_a.id()).expect("delete child_a while lease in-flight");
        lease_del.finish_at(256, 31 * NS_PER_SEC);
        assert_eq!(
            parent.get_stats().io_read_bytes,
            parent_before + 256,
            "surviving ancestor must receive io.stat even after origin cgroup deletion"
        );

        let _ = delete_cgroup(child_b.id());
        let _ = delete_cgroup(parent.id());
    }

    #[test]
    fn io_max_u64_max_arithmetic_and_monotonic_timestamps() {
        let mut bucket = IoBucketState {
            bps: Some(1u64 << 63),
            iops: Some(1u64 << 63),
            byte_gen: 1,
            iops_gen: 1,
            byte_initialized: true,
            byte_activated_ns: 0,
            last_byte_refill_ns: 10 * NS_PER_SEC,
            byte_rem_num: 0,
            byte_tokens: 0,
            iops_initialized: true,
            iops_activated_ns: 0,
            last_iops_refill_ns: 10 * NS_PER_SEC,
            iops_rem_num: 0,
            iops_tokens: 0,
            byte_waiters: AdmittedVec::new(HeapClass::Cgroup),
            iops_waiters: AdmittedVec::new(HeapClass::Cgroup),
        };
        // 2 seconds at 2^63 rate = 2^64 tokens -> must saturate to u64::MAX, NOT wrap to 0!
        bucket.refill(12 * NS_PER_SEC);
        assert_eq!(bucket.byte_tokens, u64::MAX);
        assert_eq!(bucket.iops_tokens, u64::MAX);
        assert_eq!(bucket.last_byte_refill_ns, 12 * NS_PER_SEC);

        // Reordered older timestamp must NEVER move last_byte_refill_ns backwards!
        bucket.refill(5 * NS_PER_SEC);
        assert_eq!(bucket.last_byte_refill_ns, 12 * NS_PER_SEC);
        assert_eq!(bucket.last_iops_refill_ns, 12 * NS_PER_SEC);

        // Huge deficit at 1 B/s: 2^55 * 10^9 ns overflows u64 -> must saturate, NOT wrap!
        bucket.bps = Some(1);
        bucket.byte_tokens = 0;
        bucket.byte_rem_num = 0;
        let until = bucket.byte_wait_until(1, 1u64 << 55, 100);
        assert_eq!(until, u64::MAX);
    }

    #[test]
    fn io_max_iops_not_consumed_until_final_admission_and_no_parent_byte_hoarding() {
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let parent =
            create_cgroup(0, CgroupControllers::IO | CgroupControllers::MEMORY).expect("parent");
        let child = create_cgroup(parent.id(), CgroupControllers::IO).expect("child");

        parent
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(1000),
                ..Default::default()
            })
            .expect("parent bps=1000");
        child
            .set_limit(CgroupLimits {
                io_max_iops_per_sec: Some(1),
                ..Default::default()
            })
            .expect("child iops=1");

        let t = 50 * NS_PER_SEC;
        // Exhaust child's 4 IOPS burst (consuming 4 * 100 = 400 bytes from parent).
        for _ in 0..4 {
            assert_eq!(
                charge_io(child.id(), 100, IoDirection::Read, t),
                IoThrottleStatus::Allowed
            );
        }
        assert_eq!(parent.io_throttle.state.lock().byte_tokens, 3600);
        assert_eq!(child.io_throttle.state.lock().iops_tokens, 0);

        // Now child is blocked PURELY on its leaf IOPS limit. Starting a 500-byte
        // request must NOT hoard parent's byte tokens while waiting for child's IOPS!
        let parent_tokens_during_sleep = core::cell::Cell::new(0u64);
        let clock = core::cell::Cell::new(t);
        let lease = acquire_io_lease_inner(
            500,
            IoDirection::Read,
            || child.id(),
            || clock.get(),
            || false,
            || false,
            || true,
            |_until, _now| {
                parent_tokens_during_sleep.set(parent.io_throttle.state.lock().byte_tokens);
                clock.set(clock.get().saturating_add(NS_PER_SEC));
            },
        )
        .expect("admitted after IOPS refill");
        assert_eq!(
            parent_tokens_during_sleep.get(),
            3600,
            "leaf IOPS wait must not hoard parent byte tokens"
        );
        lease.finish_at(500, clock.get());

        let _ = delete_cgroup(child.id());
        let _ = delete_cgroup(parent.id());
    }

    #[test]
    fn io_max_enabling_unlimited_ancestor_mid_reservation_restarts_cleanly() {
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let parent =
            create_cgroup(0, CgroupControllers::IO | CgroupControllers::MEMORY).expect("parent");
        let child = create_cgroup(parent.id(), CgroupControllers::IO).expect("child");
        child
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(100),
                ..Default::default()
            })
            .expect("child bps=100");

        // Subtest A: Full completion after enabling previously unlimited parent mid-reservation.
        let mut res = AsyncIoReservation::new(800, IoDirection::Read);
        let mut t = 10 * NS_PER_SEC;
        // First step reserves 400B from child while parent is unlimited.
        assert!(matches!(
            res.try_advance_at(child.id(), t),
            AsyncIoStep::Pending { .. }
        ));
        assert_eq!(child.io_throttle.state.lock().byte_tokens, 0);

        // Now enable parent at 100 B/s (400B burst) mid-reservation!
        parent
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(100),
                ..Default::default()
            })
            .expect("enable parent 100");
        // Next advance must detect parent's byte_gen bump, refund child's 400B,
        // and restart from reserved_bytes = 0 so ALL 800B are charged to BOTH parent and child!
        assert!(matches!(
            res.try_advance_at(child.id(), t),
            AsyncIoStep::Pending { .. }
        ));
        // After restart at t=10s, both parent and child seeded 400B and debited 400B (400B left).
        assert_eq!(parent.io_throttle.state.lock().byte_tokens, 0);
        assert_eq!(child.io_throttle.state.lock().byte_tokens, 0);

        // Advance 4 seconds so remaining 400B refill and admit the full 800B request.
        t += 4 * NS_PER_SEC;
        let lease_full = match res.try_advance_at(child.id(), t) {
            AsyncIoStep::Admitted(l) => l,
            AsyncIoStep::Pending { .. } | AsyncIoStep::OriginMissing => {
                panic!("expected full 800B admission")
            }
        };
        assert_eq!(parent.io_throttle.state.lock().byte_tokens, 0);
        // Subtest B: Short completion of 400B must refund exactly 400B (leaving 400B, not >400B,
        // and retaining the 400B actually transferred against parent!).
        lease_full.finish_at(400, t);
        assert_eq!(parent.io_throttle.state.lock().byte_tokens, 400);
        assert_eq!(child.io_throttle.state.lock().byte_tokens, 400);

        // Subtest C: Enable unlimited parent mid-reservation, then cancel -> clean restoration.
        parent
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(u64::MAX),
                ..Default::default()
            })
            .expect("clear parent");
        let mut res_cancel = AsyncIoReservation::new(800, IoDirection::Write);
        t += 10 * NS_PER_SEC;
        assert!(matches!(
            res_cancel.try_advance_at(child.id(), t),
            AsyncIoStep::Pending { .. }
        ));
        parent
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(100),
                ..Default::default()
            })
            .expect("re-enable parent");
        assert!(matches!(
            res_cancel.try_advance_at(child.id(), t),
            AsyncIoStep::Pending { .. }
        ));
        res_cancel.cancel_at(t);
        assert_eq!(parent.io_throttle.state.lock().byte_tokens, 400);
        assert_eq!(child.io_throttle.state.lock().byte_tokens, 400);

        let _ = delete_cgroup(child.id());
        let _ = delete_cgroup(parent.id());
    }

    #[test]
    fn io_max_non_sleepable_context_returns_wouldblock_and_refunds_partial() {
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let cg = create_cgroup(0, CgroupControllers::IO).expect("cg");
        cg.set_limit(CgroupLimits {
            io_max_bytes_per_sec: Some(100),
            io_max_iops_per_sec: Some(1),
            ..Default::default()
        })
        .expect("set limits");

        // Oversized 800B request against 400B burst in non-sleepable context MUST
        // NOT return an underfunded Ok(lease); it must return Err(WouldBlock) and
        // refund the 400B partial debit + release waiter turn cleanly.
        let res = acquire_io_lease_inner(
            800,
            IoDirection::Write,
            || cg.id(),
            || 20 * NS_PER_SEC,
            || false,
            || false,
            || false,
            |_, _| panic!("non-sleepable context must never invoke sleep_fn"),
        );
        assert_eq!(res.err(), Some(IoThrottleStatus::WouldBlock));
        let bucket = cg.io_throttle.state.lock();
        assert_eq!(bucket.byte_tokens, 400);
        assert_eq!(bucket.iops_tokens, 4);
        assert!(!bucket.has_waiters());
        drop(bucket);

        let _ = delete_cgroup(cg.id());
    }

    #[test]
    fn io_max_byte_plus_iops_exhaustion_to_pure_iops_wait_releases_parent_turn() {
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let parent =
            create_cgroup(0, CgroupControllers::IO | CgroupControllers::MEMORY).expect("parent");
        let child_a = create_cgroup(parent.id(), CgroupControllers::IO).expect("child_a");
        let child_b = create_cgroup(parent.id(), CgroupControllers::IO).expect("child_b");

        parent
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(200),
                ..Default::default()
            })
            .expect("parent bps=200");
        child_a
            .set_limit(CgroupLimits {
                io_max_iops_per_sec: Some(1),
                ..Default::default()
            })
            .expect("child_a iops=1");

        let t0 = 60 * NS_PER_SEC;
        // Exhaust BOTH parent bytes (800B burst -> 0) AND child_a IOPS (4 -> 0).
        for _ in 0..4 {
            assert_eq!(
                charge_io(child_a.id(), 200, IoDirection::Read, t0),
                IoThrottleStatus::Allowed
            );
        }
        assert_eq!(parent.io_throttle.state.lock().byte_tokens, 0);
        assert_eq!(child_a.io_throttle.state.lock().iops_tokens, 0);

        // Child A starts a 100B request while BOTH parent bytes and child_a IOPS are 0:
        // because child_a is already blocked on its own deeper IOPS limit, it must
        // NOT hoard an ancestor byte waiter turn on `parent` either at t0 or at t1.
        let mut res_a = AsyncIoReservation::new(100, IoDirection::Read);
        assert!(matches!(
            res_a.try_advance_at(child_a.id(), t0),
            AsyncIoStep::Pending { .. }
        ));
        assert!(
            !parent.io_throttle.state.lock().has_waiters(),
            "child_a blocked on its own IOPS must not hoard parent byte waiter turn"
        );

        // Advance 500 ms: parent refills 100B (enough for child_a's 100B), while
        // child_a still has 0 IOPS (needs 1000 ms for 1 IOPS).
        // Advancing child_a transitions to Case 2 (pure IOPS wait) and MUST release
        // its byte waiter turn on parent so sibling child_b is not blocked!
        let t1 = t0 + 500_000_000;
        assert!(matches!(
            res_a.try_advance_at(child_a.id(), t1),
            AsyncIoStep::Pending { .. }
        ));
        assert!(
            !parent.io_throttle.state.lock().has_waiters(),
            "transitioning into pure IOPS wait must release parent byte waiter turn"
        );
        assert_eq!(
            charge_io(child_b.id(), 100, IoDirection::Read, t1),
            IoThrottleStatus::Allowed,
            "sibling child_b must be able to use available parent bytes immediately"
        );

        res_a.cancel_at(t1);
        let _ = delete_cgroup(child_b.id());
        let _ = delete_cgroup(child_a.id());
        let _ = delete_cgroup(parent.id());
    }

    #[test]
    fn io_max_demand_fault_ptrace_and_atomic_interrupt_classification() {
        let _cpu_ctx = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let cg = create_cgroup(0, CgroupControllers::IO).expect("cg");
        cg.set_limit(CgroupLimits {
            io_max_bytes_per_sec: Some(100),
            ..Default::default()
        })
        .expect("set bps=100");

        // 1. Ptrace interruption during throttled wait (e.g. demand-fault with
        //    allow_ptrace_stop == false) must abort cleanly and refund partial debit
        //    without spinning.
        let ptrace_pending = core::cell::Cell::new(false);
        let mut sleeps = 0u32;
        let res = acquire_io_lease_inner(
            800,
            IoDirection::Read,
            || cg.id(),
            || 70 * NS_PER_SEC,
            || false,
            || ptrace_pending.get(),
            || true,
            |_, _| {
                sleeps += 1;
                ptrace_pending.set(true);
            },
        );
        assert_eq!(res.err(), Some(IoThrottleStatus::Interrupted));
        assert_eq!(sleeps, 1);
        assert_eq!(cg.io_throttle.state.lock().byte_tokens, 400);
        assert!(!cg.io_throttle.state.lock().has_waiters());

        // 2. Atomic exception-return classification: when BOTH pending_kill (exit 42)
        //    and raw SIGKILL pending bit are present, `classify_demand_fault_interrupt`
        //    must consume PendingExit(42) rather than misclassifying as group SIGKILL (137).
        struct ReservedPidCleanup {
            pid: crate::process::ProcessId,
            proc_arc: crate::process::ProcessArc,
        }
        impl Drop for ReservedPidCleanup {
            fn drop(&mut self) {
                let mut tbl = crate::process::PROCESS_TABLE.write();
                if let Some(slot) = tbl.get_mut(self.pid) {
                    if slot
                        .as_ref()
                        .is_some_and(|existing| Arc::ptr_eq(existing, &self.proc_arc))
                    {
                        *slot = None;
                    }
                }
            }
        }
        let [test_pid] = crate::process::reserve_test_pids::<1>();
        let proc_arc = crate::process::Process::try_new_pcb(
            test_pid,
            0,
            crate::process::ProcessNameSnapshot::from_parts("df-int", ""),
            120,
        )
        .expect("test process");
        {
            let mut tbl = crate::process::PROCESS_TABLE.write();
            tbl[test_pid] = Some(Arc::clone(&proc_arc));
        }
        let _pid_cleanup = ReservedPidCleanup {
            pid: test_pid,
            proc_arc: Arc::clone(&proc_arc),
        };
        {
            let mut p = proc_arc.lock();
            p.pending_exit_code.store(42, Ordering::Release);
            p.pending_kill.store(true, Ordering::Release);
            p.pending_signals.set(crate::signal::Signal::SIGKILL);
        }
        assert_eq!(
            crate::process::classify_demand_fault_interrupt(test_pid),
            crate::process::DemandFaultInterruptAction::PendingExit(42)
        );
        // Once PendingExit is consumed, remaining SIGKILL bit classifies cleanly as Sigkill.
        assert_eq!(
            crate::process::classify_demand_fault_interrupt(test_pid),
            crate::process::DemandFaultInterruptAction::Sigkill
        );
        drop(_pid_cleanup);
        let _ = delete_cgroup(cg.id());
    }

    #[test]
    fn io_max_nine_plus_waiters_overflow_fairness_and_origin_missing_rebind() {
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let parent =
            create_cgroup(0, CgroupControllers::IO | CgroupControllers::MEMORY).expect("parent");
        parent
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(1), // 1 B/s, burst 4B
                ..Default::default()
            })
            .expect("parent bps=1");

        let t0 = 100 * NS_PER_SEC;
        // Drain initial 4B burst completely.
        assert_eq!(
            charge_io(parent.id(), 4, IoDirection::Read, t0),
            IoThrottleStatus::Allowed
        );

        // 1. Adversarial overflow fairness with 10 contenders (9 oversized + 1 small)
        //    AND 17 contenders (16 oversized + 1 small): oversized contenders ALWAYS
        //    retry first on every tick; the trailing small waiter MUST STILL complete
        //    in strict bounded ticket order long before any 32B oversized waiter finishes!
        for num_big in [9usize, 16usize] {
            let base_t = t0 + (num_big as u64) * 100 * NS_PER_SEC;
            // Drain any refilled burst down to 0 tokens.
            assert_eq!(
                charge_io(parent.id(), 4, IoDirection::Read, base_t),
                IoThrottleStatus::Allowed
            );
            let mut big = alloc::vec::Vec::new();
            for _ in 0..num_big {
                big.push(AsyncIoReservation::new(32, IoDirection::Read));
            }
            let mut last_small = AsyncIoReservation::new(1, IoDirection::Read);
            let mut big_done = alloc::vec![false; num_big];
            let mut small_done_tick: Option<u64> = None;

            for b in &mut big {
                assert!(matches!(
                    b.try_advance_at(parent.id(), base_t),
                    AsyncIoStep::Pending { .. }
                ));
            }
            assert!(matches!(
                last_small.try_advance_at(parent.id(), base_t),
                AsyncIoStep::Pending { .. }
            ));

            // Adversarial polling: every tick, ALL oversized contenders (including
            // the overflow oversized ones!) poll BEFORE the trailing small waiter.
            for sec in 1..=60u64 {
                let now = base_t + sec * NS_PER_SEC;
                for (i, b) in big.iter_mut().enumerate() {
                    if !big_done[i] {
                        if let AsyncIoStep::Admitted(l) = b.try_advance_at(parent.id(), now) {
                            l.finish_at(32, now);
                            big_done[i] = true;
                        }
                    }
                }
                if small_done_tick.is_none() {
                    if let AsyncIoStep::Admitted(l) = last_small.try_advance_at(parent.id(), now) {
                        l.finish_at(1, now);
                        small_done_tick = Some(sec);
                    }
                }
                if small_done_tick.is_some() {
                    break;
                }
            }
            assert!(
                small_done_tick.is_some_and(|sec| sec <= (num_big as u64) + 5),
                "trailing small waiter among {} contenders must not starve (got {:?})",
                num_big + 1,
                small_done_tick
            );
            assert!(
                big_done.iter().all(|&d| !d),
                "trailing small waiter among {} contenders must complete before any 32B waiter finishes",
                num_big + 1
            );
            for b in &mut big {
                b.cancel_at(base_t + 61 * NS_PER_SEC);
            }
        }

        // 2. Origin deletion between membership read and admission: `try_advance_at`
        //    returns `OriginMissing` (NEVER silently admitting against root!), and
        //    `acquire_io_lease_inner` re-reads authoritative membership into cgroup B.
        let cg_a = create_cgroup(0, CgroupControllers::IO).expect("cg_a");
        let cg_b = create_cgroup(0, CgroupControllers::IO).expect("cg_b");
        cg_b.set_limit(CgroupLimits {
            io_max_bytes_per_sec: Some(100),
            ..Default::default()
        })
        .expect("cg_b 100");
        let deleted_a_id = cg_a.id();
        delete_cgroup(deleted_a_id).expect("delete cg_a");

        let mut single = AsyncIoReservation::new(50, IoDirection::Read);
        assert!(matches!(
            single.try_advance_at(deleted_a_id, t0),
            AsyncIoStep::OriginMissing
        ));

        let reads = core::cell::Cell::new(0u32);
        let lease = acquire_io_lease_inner(
            50,
            IoDirection::Read,
            || {
                let n = reads.get();
                reads.set(n + 1);
                if n == 0 {
                    deleted_a_id
                } else {
                    cg_b.id()
                }
            },
            || t0,
            || false,
            || false,
            || true,
            |_, _| {},
        )
        .expect("must rebind cleanly to cg_b");
        assert_eq!(lease.origin_cgroup_id(), cg_b.id());
        assert_eq!(
            cg_b.io_throttle.state.lock().byte_tokens,
            350,
            "must charge live migrated cgroup B instead of falling back to root"
        );
        lease.finish_at(50, t0);

        let _ = delete_cgroup(cg_b.id());
        let _ = delete_cgroup(parent.id());
    }

    #[test]
    fn io_max_bounded_waiter_ttl_slow_child_non_hol_and_mem_only_child_psi() {
        let _hosted = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        root_cgroup().reset_io_psi_tracker_for_test();
        // 1. Bounded FIFO waiter TTL across 120 sub-TTL rotations (never compounds head_exp!):
        let cg_ttl = create_cgroup(0, CgroupControllers::IO).expect("cg_ttl");
        cg_ttl
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(100), // 100 B/s, burst 400B, target 10B per 100ms
                ..Default::default()
            })
            .expect("set 100");
        let t0 = 500 * NS_PER_SEC;
        assert_eq!(
            charge_io(cg_ttl.id(), 400, IoDirection::Read, t0),
            IoThrottleStatus::Allowed
        );
        let mut res_a = AsyncIoReservation::new(50_000, IoDirection::Read);
        let mut res_b = AsyncIoReservation::new(50_000, IoDirection::Read);
        assert!(matches!(
            res_a.try_advance_at(cg_ttl.id(), t0),
            AsyncIoStep::Pending { .. }
        ));
        assert!(matches!(
            res_b.try_advance_at(cg_ttl.id(), t0),
            AsyncIoStep::Pending { .. }
        ));
        let mut now = t0;
        for _ in 0..120 {
            now += 100_000_000; // +100ms (10B refilled -> A progresses and rotates)
            let _ = res_a.try_advance_at(cg_ttl.id(), now);
            now += 10_000_000; // +10ms (B retries)
            let _ = res_b.try_advance_at(cg_ttl.id(), now);
            now += 90_000_000; // +90ms (10B refilled -> B progresses and rotates)
            let _ = res_b.try_advance_at(cg_ttl.id(), now);
            now += 10_000_000; // +10ms (A retries)
            let _ = res_a.try_advance_at(cg_ttl.id(), now);
        }
        // Suspend BOTH A and B without canceling them: a 3rd small request C must NOT
        // wait 15+ seconds — within 500ms (refill + 250ms TTL) A and B expire cleanly!
        let mut res_c = AsyncIoReservation::new(10, IoDirection::Read);
        let probe_t = now + 500_000_000; // +500ms (50B available, > 100ms refill + 250ms TTL)
        match res_c.try_advance_at(cg_ttl.id(), probe_t) {
            AsyncIoStep::Admitted(lease) => lease.finish_at(10, probe_t),
            other => panic!(
                "waiter TTL must remain bounded after 120 rotations (pending={})",
                matches!(other, AsyncIoStep::Pending { .. })
            ),
        }
        res_a.cancel_at(probe_t);
        res_b.cancel_at(probe_t);
        let _ = delete_cgroup(cg_ttl.id());

        // 2. Slow child (1 B/s) under fast parent (1000 B/s) must NEVER monopolize
        //    parent's FIFO turn and starve unrestricted sibling B!
        let parent =
            create_cgroup(0, CgroupControllers::IO | CgroupControllers::MEMORY).expect("parent");
        parent
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(1000),
                ..Default::default()
            })
            .expect("parent 1000");
        let slow_a = create_cgroup(parent.id(), CgroupControllers::IO).expect("slow_a");
        slow_a
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(1),
                ..Default::default()
            })
            .expect("slow_a 1");
        let fast_b = create_cgroup(parent.id(), CgroupControllers::IO).expect("fast_b");

        let t1 = 1000 * NS_PER_SEC;
        // Drain both parent (4000B) and slow_a (4B) completely.
        assert_eq!(
            charge_io(slow_a.id(), 4, IoDirection::Read, t1),
            IoThrottleStatus::Allowed
        );
        assert_eq!(
            charge_io(parent.id(), 3996, IoDirection::Read, t1),
            IoThrottleStatus::Allowed
        );
        let mut big_slow = AsyncIoReservation::new(4000, IoDirection::Read);
        assert!(matches!(
            big_slow.try_advance_at(slow_a.id(), t1),
            AsyncIoStep::Pending { .. }
        ));
        assert!(
            !parent.io_throttle.state.lock().has_waiters(),
            "slow child bottlenecked at 1 B/s must not hold parent 1000 B/s FIFO turn"
        );

        // Over 1 second (100 steps of 10ms), unrestricted sibling B issues 10B requests
        // every 10ms while slow_a retries periodically: B must utilize >= 900 B/s of parent!
        let mut b_admitted_bytes = 0u64;
        for step in 1..=100u64 {
            let cur = t1 + step * 10_000_000;
            if step % 10 == 0 {
                let _ = big_slow.try_advance_at(slow_a.id(), cur);
            }
            let mut req_b = AsyncIoReservation::new(10, IoDirection::Read);
            if let AsyncIoStep::Admitted(l) = req_b.try_advance_at(fast_b.id(), cur) {
                l.finish_at(10, cur);
                b_admitted_bytes += 10;
            } else {
                req_b.cancel_at(cur);
            }
        }
        assert!(
            b_admitted_bytes >= 900,
            "unrestricted sibling B must achieve high parent throughput despite slow child A (got {} B/s)",
            b_admitted_bytes
        );
        big_slow.cancel_at(t1 + 2 * NS_PER_SEC);
        let _ = delete_cgroup(fast_b.id());
        let _ = delete_cgroup(slow_a.id());

        // 2b. Cross-level FIFO head-of-line blocking: two contenders A and B in a
        //     99 B/s child beneath a 100 B/s parent. After 20ms (parent=2B, child=1B),
        //     B is blocked behind A on child; B MUST NOT acquire parent's FIFO turn
        //     and block an unrestricted sibling C wanting 1B from parent!
        let p_hol =
            create_cgroup(0, CgroupControllers::IO | CgroupControllers::MEMORY).expect("p_hol");
        p_hol
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(100),
                ..Default::default()
            })
            .expect("p_hol 100");
        let c_hol = create_cgroup(p_hol.id(), CgroupControllers::IO).expect("c_hol");
        c_hol
            .set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(99),
                ..Default::default()
            })
            .expect("c_hol 99");
        let sib_hol = create_cgroup(p_hol.id(), CgroupControllers::IO).expect("sib_hol");
        let t_hol = 1500 * NS_PER_SEC;
        // Drain both parent (400B) and child (396B).
        assert_eq!(
            charge_io(c_hol.id(), 396, IoDirection::Read, t_hol),
            IoThrottleStatus::Allowed
        );
        assert_eq!(
            charge_io(p_hol.id(), 4, IoDirection::Read, t_hol),
            IoThrottleStatus::Allowed
        );
        let mut req_a = AsyncIoReservation::new(396, IoDirection::Read);
        assert!(matches!(
            req_a.try_advance_at(c_hol.id(), t_hol),
            AsyncIoStep::Pending { .. }
        ));
        // Advance 20ms: parent refills 2B, child refills 1B (both one_byte_wait == 0).
        // Request B arrives and is blocked behind A on child -> MUST NOT hold parent turn!
        let t_hol_20ms = t_hol + 20_000_000;
        let mut req_b = AsyncIoReservation::new(396, IoDirection::Read);
        assert!(matches!(
            req_b.try_advance_at(c_hol.id(), t_hol_20ms),
            AsyncIoStep::Pending { .. }
        ));
        assert!(
            !p_hol.io_throttle.state.lock().has_waiters(),
            "child FIFO-blocked contender B must not acquire parent FIFO turn"
        );
        // Unrestricted sibling C wanting 1B from parent must be admitted immediately!
        let mut req_c = AsyncIoReservation::new(1, IoDirection::Read);
        match req_c.try_advance_at(sib_hol.id(), t_hol_20ms) {
            AsyncIoStep::Admitted(l) => l.finish_at(1, t_hol_20ms),
            _ => panic!("unrestricted sibling C must not be blocked on parent by child-queued B"),
        }
        req_a.cancel_at(t_hol_20ms);
        req_b.cancel_at(t_hol_20ms);
        let _ = delete_cgroup(sib_hol.id());
        let _ = delete_cgroup(c_hol.id());
        let _ = delete_cgroup(p_hol.id());

        // 3. Memory-only child beneath IO-limited parent: throttling through parent
        //    must increment IO PSI `some_ns` on the memory-only child, parent, AND root!
        let mem_only = create_cgroup(parent.id(), CgroupControllers::MEMORY).expect("mem_only");
        let root_cg = root_cgroup();
        let child_psi_before = mem_only.psi_snapshot(PsiResource::Io).some_total_us;
        let parent_psi_before = parent.psi_snapshot(PsiResource::Io).some_total_us;
        let root_psi_before = root_cg.psi_snapshot(PsiResource::Io).some_total_us;

        let t2 = 2000 * NS_PER_SEC;
        // Drain parent completely so mem_only child throttles through parent.
        assert_eq!(
            charge_io(parent.id(), 4000, IoDirection::Read, t2),
            IoThrottleStatus::Allowed
        );
        let clock = core::cell::Cell::new(t2);
        let lease = acquire_io_lease_inner(
            500,
            IoDirection::Read,
            || mem_only.id(),
            || clock.get(),
            || false,
            || false,
            || true,
            |until, _| clock.set(until),
        )
        .expect("mem_only lease admitted via parent");
        lease.finish_at(500, clock.get());

        assert!(
            mem_only.psi_snapshot(PsiResource::Io).some_total_us > child_psi_before,
            "memory-only child must receive IO PSI stall when throttled by IO-limited ancestor"
        );
        assert!(
            parent.psi_snapshot(PsiResource::Io).some_total_us > parent_psi_before,
            "IO-limited parent must receive IO PSI stall"
        );
        assert!(
            root_cg.psi_snapshot(PsiResource::Io).some_total_us > root_psi_before,
            "root cgroup must receive IO PSI stall"
        );

        let _ = delete_cgroup(mem_only.id());
        let _ = delete_cgroup(parent.id());
    }

    #[test]
    fn cgroup_cpuset_hierarchy_validation_and_delete_cleanup() {
        let _serial = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let online = 0b1111u64; // 4 simulated online CPUs (0..=3)
        let before_overrides = active_cpuset_override_count();

        let parent = create_cgroup(0, CgroupControllers::all()).expect("create parent cgroup");
        let child =
            create_cgroup(parent.id(), CgroupControllers::all()).expect("create child cgroup");

        // Root cannot be modified.
        assert_eq!(
            set_cpuset_cpus(0, 0b0010, online),
            Err(CgroupError::InvalidLimit)
        );
        assert_eq!(set_cpuset_mems(0, 1), Err(CgroupError::InvalidLimit));

        // Parent narrows to CPUs 1..=2; child inherits 1..=2 automatically.
        set_cpuset_cpus(parent.id(), 0b0110, online).expect("set parent cpuset.cpus");
        assert_eq!(effective_cpuset_cpus(parent.id(), online), 0b0110);
        assert_eq!(effective_cpuset_cpus(child.id(), online), 0b0110);
        assert_eq!(
            crate::retry_hosted_contention(|| try_effective_cpuset_cpus(child.id(), online)),
            0b0110
        );
        assert_eq!(active_cpuset_override_count(), before_overrides + 1);

        // Disjoint mask on child (CPU 0 only) has no CPU in common with parent -> EINVAL.
        assert_eq!(
            set_cpuset_cpus(child.id(), 0b0001, online),
            Err(CgroupError::InvalidLimit)
        );
        assert_eq!(effective_cpuset_cpus(child.id(), online), 0b0110);

        // Child narrows to CPU 1.
        set_cpuset_cpus(child.id(), 0b0010, online).expect("set child cpuset.cpus=1");
        assert_eq!(effective_cpuset_cpus(child.id(), online), 0b0010);
        assert_eq!(active_cpuset_override_count(), before_overrides + 2);

        // Narrowing parent to CPU 2 would strand child (CPU 1) with empty mask -> rejected!
        assert_eq!(
            set_cpuset_cpus(parent.id(), 0b0100, online),
            Err(CgroupError::InvalidLimit)
        );
        assert_eq!(effective_cpuset_cpus(parent.id(), online), 0b0110);
        assert_eq!(effective_cpuset_cpus(child.id(), online), 0b0010);

        // Clearing child override (0) restores inheritance from parent.
        set_cpuset_cpus(child.id(), 0, online).expect("clear child override");
        assert_eq!(effective_cpuset_cpus(child.id(), online), 0b0110);
        assert_eq!(active_cpuset_override_count(), before_overrides + 1);

        // Re-set child override and verify delete_cgroup cleans up active override count (vfs-pseudofs-8).
        set_cpuset_cpus(child.id(), 0b0010, online).expect("re-set child override");
        assert_eq!(active_cpuset_override_count(), before_overrides + 2);

        // cpuset.mems validates against online node 0.
        set_cpuset_mems(child.id(), 1).expect("set cpuset.mems=0");
        assert_eq!(child.effective_cpuset_mems_mask(), 1);
        assert_eq!(
            set_cpuset_mems(child.id(), 0b10),
            Err(CgroupError::InvalidLimit)
        );

        let child_id = child.id();
        let parent_id = parent.id();
        drop(child);
        drop(parent);
        delete_cgroup(child_id).expect("delete child cgroup");
        assert_eq!(active_cpuset_override_count(), before_overrides + 1);
        delete_cgroup(parent_id).expect("delete parent cgroup");
        assert_eq!(active_cpuset_override_count(), before_overrides);
    }

    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    #[test]
    fn cgroup_parent_leaf_is_atomic_across_concurrent_create_delete_and_rejects_full_table() {
        extern crate std;
        use core::sync::atomic::AtomicBool;
        use std::sync::Arc as StdArc;

        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1. Multi-level ancestor walk works for `create_cgroup` and clears
        //    parent rows atomically on delete.
        let p = create_cgroup(0, CgroupControllers::all()).expect("create parent");
        let c = create_cgroup(p.id, CgroupControllers::all()).expect("create child");
        let mut chain = [0u64; MAX_CGROUP_DEPTH as usize + 1];
        let len = cgroup_ancestor_chain_leaf(c.id, &mut chain);
        assert_eq!(&chain[..len], &[c.id, p.id, 0]);
        assert_eq!(CGROUP_PARENT_LEAF.read().lookup(c.id), Some(p.id));
        assert_eq!(CGROUP_PARENT_LEAF.read().lookup(p.id), Some(0));

        delete_cgroup(c.id).expect("delete child");
        assert_eq!(CGROUP_PARENT_LEAF.read().lookup(c.id), None);

        // 2. Hammer concurrent creation and immediate deletion strictly scoped to
        //    children of `p` (zero interference with sibling parallel tests):
        //    no deleted ID may ever leave a stale row in CGROUP_PARENT_LEAF.
        let created_ids = StdArc::new(spin::Mutex::new(alloc::vec::Vec::new()));
        let done = StdArc::new(AtomicBool::new(false));
        let p_id = p.id;
        let p_for_deleter = Arc::clone(&p);
        let created_prod = StdArc::clone(&created_ids);
        let done_prod = StdArc::clone(&done);
        let producer = std::thread::spawn(move || {
            for _ in 0..128 {
                if let Ok(child) = create_cgroup(p_id, CgroupControllers::all()) {
                    created_prod.lock().push(child.id);
                }
            }
            done_prod.store(true, Ordering::Release);
        });
        let done_del = StdArc::clone(&done);
        let deleter = std::thread::spawn(move || {
            while !done_del.load(Ordering::Acquire) {
                let target = p_for_deleter.children.lock().iter().next().copied();
                if let Some(cid) = target {
                    let _ = delete_cgroup(cid);
                } else {
                    std::thread::yield_now();
                }
            }
        });
        producer.join().expect("producer join");
        deleter.join().expect("deleter join");

        let all_ids = core::mem::take(&mut *created_ids.lock());
        for &cid in &all_ids {
            let _ = delete_cgroup(cid);
        }
        {
            let table = CGROUP_PARENT_LEAF.read();
            for &cid in &all_ids {
                assert_eq!(
                    table.lookup(cid),
                    None,
                    "stale parent-table row survived concurrent create/delete for cgroup {cid}"
                );
            }
        }

        // 3. Standalone CgroupParentLeafTable full-table rejection and
        //    backward-shift tombstone-free deletion under full capacity churn.
        let mut local_table = alloc::boxed::Box::new(CgroupParentLeafTable::new());
        for i in 1..=(CGROUP_PARENT_LEAF_CAP as u64) {
            local_table
                .insert(i, i.saturating_sub(1))
                .expect("insert up to cap");
        }
        assert_eq!(local_table.len, CGROUP_PARENT_LEAF_CAP);
        assert_eq!(
            local_table.insert((CGROUP_PARENT_LEAF_CAP as u64) + 1, 0),
            Err(CgroupError::CgroupLimit)
        );
        // Delete every odd ID and verify every even ID stays reachable via O(1) lookup.
        for i in (1..=(CGROUP_PARENT_LEAF_CAP as u64)).step_by(2) {
            assert!(local_table.remove(i));
        }
        assert_eq!(local_table.len, CGROUP_PARENT_LEAF_CAP / 2);
        for i in 1..=(CGROUP_PARENT_LEAF_CAP as u64) {
            if i % 2 == 1 {
                assert_eq!(local_table.lookup(i), None);
            } else {
                assert_eq!(local_table.lookup(i), Some(i - 1));
            }
        }
        // Refill freed slots with fresh IDs to prove zero tombstone exhaustion.
        for i in 1..=((CGROUP_PARENT_LEAF_CAP / 2) as u64) {
            let fresh = 1_000_000 + i;
            local_table
                .insert(fresh, 42)
                .expect("refill freed slot after churn");
            assert_eq!(local_table.lookup(fresh), Some(42));
        }
        assert_eq!(local_table.len, CGROUP_PARENT_LEAF_CAP);

        // 4. Full-table failure inside `CgroupNode::new_child_with_fault` must
        //    fail closed with CgroupError::CgroupLimit and cleanly roll back
        //    CGROUP_REGISTRY and `p.children` without polluting global state.
        let children_before = p.children.lock().len();
        let next_id_before = NEXT_CGROUP_ID.load(Ordering::Relaxed);
        let err = CgroupNode::new_child_with_fault(
            &p,
            CgroupControllers::all(),
            CgroupCreateFault {
                fail_parent_leaf_full: true,
                ..CgroupCreateFault::default()
            },
        )
        .expect_err("creation must fail closed when CGROUP_PARENT_LEAF is full");
        assert_eq!(err, CgroupError::CgroupLimit);
        assert_eq!(
            p.children.lock().len(),
            children_before,
            "failed creation must roll back parent.children"
        );
        {
            let reg = CGROUP_REGISTRY.read();
            let leaf = CGROUP_PARENT_LEAF.read();
            assert!(
                reg.get(&next_id_before).is_none_or(|other| {
                    other.parent_id != Some(p.id) && leaf.lookup(next_id_before).is_some()
                }),
                "rolled-back cgroup ID must not leak into CGROUP_REGISTRY"
            );
        }

        delete_cgroup(p.id).expect("delete parent");
        assert_eq!(CGROUP_PARENT_LEAF.read().lookup(p.id), None);
    }

    #[test]
    fn io_max_round1_audit_invariants_iops_fifo_softirq_psi_device_and_sizes() {
        let _hosted = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        root_cgroup().reset_io_psi_tracker_for_test();

        // 0. Coordinator CoreProcess PCB / struct size ceilings (64 PCBs must fit
        //    under 1x 512 KiB CoreProcess budget during QEMU/musl self-test).
        assert!(
            core::mem::size_of::<crate::process::Process>() <= 3776,
            "Process size {} exceeded 3776",
            core::mem::size_of::<crate::process::Process>()
        );
        assert!(
            core::mem::size_of::<crate::process::ThreadGroup>() <= 168,
            "ThreadGroup size {} exceeded 168",
            core::mem::size_of::<crate::process::ThreadGroup>()
        );
        assert!(
            core::mem::size_of::<crate::process::SharedCredentials>() <= 160,
            "SharedCredentials size {} exceeded 160",
            core::mem::size_of::<crate::process::SharedCredentials>()
        );
        assert!(
            core::mem::size_of::<crate::process::MmState>() <= 888,
            "MmState size {} exceeded 888",
            core::mem::size_of::<crate::process::MmState>()
        );

        // 1. Root cgroup rejects io.max aggregate & per-device limits (Linux cgroup v2 ABI).
        let root_cg = root_cgroup();
        assert_eq!(
            root_cg.set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(1024),
                ..Default::default()
            }),
            Err(CgroupError::InvalidLimit)
        );
        assert_eq!(
            root_cg.set_io_max_device_limit(
                IoDeviceKey::new(8, 16),
                Some(Some(1024)),
                None,
                None,
                None
            ),
            Err(CgroupError::InvalidLimit)
        );

        // 2. Active softirq handler MUST NOT enter blocking io.max admission (WouldBlock).
        {
            static SOFTIRQ_RESULT: core::sync::atomic::AtomicU8 =
                core::sync::atomic::AtomicU8::new(0);
            static SOFTIRQ_CGID: core::sync::atomic::AtomicU64 =
                core::sync::atomic::AtomicU64::new(0);
            fn test_softirq_io_probe() {
                let cgid = SOFTIRQ_CGID.load(Ordering::Acquire);
                if let Ok(_ov) = crate::process::IoCgroupOverrideGuard::try_enter(cgid) {
                    let res = acquire_io_lease_current(64, IoDirection::Read, false);
                    let code = match res {
                        Err(IoThrottleStatus::WouldBlock) => 1,
                        Ok(_) => 2,
                        Err(_) => 3,
                    };
                    SOFTIRQ_RESULT.store(code, Ordering::Release);
                }
            }
            struct RestoreSoftirq;
            impl Drop for RestoreSoftirq {
                fn drop(&mut self) {
                    crate::softirq::register_default_softirqs();
                }
            }
            let cg_sirq = create_cgroup(0, CgroupControllers::IO).expect("cg_sirq");
            cg_sirq
                .set_limit(CgroupLimits {
                    io_max_bytes_per_sec: Some(10),
                    ..Default::default()
                })
                .expect("set sirq limit");
            let now = io_throttle_now_ns();
            assert_eq!(
                charge_io(cg_sirq.id(), 40, IoDirection::Read, now),
                IoThrottleStatus::Allowed
            );
            SOFTIRQ_RESULT.store(0, Ordering::Release);
            SOFTIRQ_CGID.store(cg_sirq.id(), Ordering::Release);
            let _restore = RestoreSoftirq;
            crate::scheduler_hook::mark_process_deferred_work_ready();
            crate::softirq::register_default_softirqs();
            crate::softirq::open_softirq(crate::softirq::SoftirqVec::Block, test_softirq_io_probe);
            crate::softirq::raise_softirq(crate::softirq::SoftirqVec::Block);
            let ran = crate::softirq::do_softirq_inline();
            assert!(ran >= 1, "softirq probe handler must execute");
            assert_eq!(
                SOFTIRQ_RESULT.load(Ordering::Acquire),
                1,
                "active softirq handler must receive WouldBlock from blocking io.max admission"
            );
            drop(_restore);
            let _ = delete_cgroup(cg_sirq.id());
        }

        // 3. 100ms incremental retries under exhausted 200 B/s parent + 1 IOPS child
        //    requesting 100B must NOT hoard parent byte tokens during pure-IOPS wait;
        //    even if partial byte debits were accumulated before IOPS became 0,
        //    transitioning to pure-IOPS wait transactionally refunds them for siblings!
        {
            let p = create_cgroup(0, CgroupControllers::IO).expect("p_m3");
            let ca = create_cgroup(p.id(), CgroupControllers::IO).expect("ca_m3");
            let cb = create_cgroup(p.id(), CgroupControllers::IO).expect("cb_m3");
            p.set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(200),
                ..Default::default()
            })
            .unwrap();
            ca.set_limit(CgroupLimits {
                io_max_iops_per_sec: Some(1),
                ..Default::default()
            })
            .unwrap();
            let t0 = 60_000 * NS_PER_SEC;
            // Drain parent bytes (800B -> 0), leave 1 IOPS on ca so ca accumulates 80B
            // over 4x 100ms retries, then steal ca's last IOPS before 500ms!
            for _ in 0..3 {
                assert_eq!(
                    charge_io(ca.id(), 200, IoDirection::Read, t0),
                    IoThrottleStatus::Allowed
                );
            }
            assert_eq!(
                charge_io(p.id(), 200, IoDirection::Read, t0),
                IoThrottleStatus::Allowed
            );
            assert_eq!(p.io_throttle.state.lock().byte_tokens, 0);
            assert_eq!(ca.io_throttle.state.lock().iops_tokens, 1);

            let mut res_a = AsyncIoReservation::new(100, IoDirection::Read);
            for step in 0..=4u64 {
                assert!(matches!(
                    res_a.try_advance_at(ca.id(), t0 + step * 100_000_000),
                    AsyncIoStep::Pending { .. }
                ));
            }
            // At t0+400ms, res_a has accumulated 80B while 1 IOPS was still available.
            // Now steal ca's last IOPS at t0+450ms (using 0B/1-byte op from cb? No, on ca with 1B
            // after waiting or direct charge on ca's iops).
            ca.io_throttle.state.lock().iops_tokens = 0;
            // At t0+500ms, parent refills +20B -> remaining 20B ready, but IOPS==0!
            // Case 2 MUST transactionally refund all 80B back to parent and release turn!
            let t500 = t0 + 500_000_000;
            assert!(matches!(
                res_a.try_advance_at(ca.id(), t500),
                AsyncIoStep::Pending { .. }
            ));
            assert_eq!(
                p.io_throttle.state.lock().byte_tokens,
                100,
                "Case 2 pure-IOPS wait must refund previously accumulated 80B back to parent"
            );
            assert!(!p.io_throttle.state.lock().has_waiters());
            assert_eq!(
                charge_io(cb.id(), 100, IoDirection::Read, t500),
                IoThrottleStatus::Allowed,
                "sibling cb must immediately use all 100 refunded parent bytes"
            );
            res_a.cancel_at(t500);
            let _ = delete_cgroup(cb.id());
            let _ = delete_cgroup(ca.id());
            let _ = delete_cgroup(p.id());
        }

        // 4. Bounded FIFO IOPS waiter prevents indefinite IOPS-only starvation,
        //    and cancellation cleanly releases the IOPS waiter turn.
        {
            let cg = create_cgroup(0, CgroupControllers::IO).expect("cg_iops_fifo");
            cg.set_limit(CgroupLimits {
                io_max_iops_per_sec: Some(1), // burst = 4 IOPS
                ..Default::default()
            })
            .unwrap();
            let t0 = 61_000 * NS_PER_SEC;
            for _ in 0..4 {
                assert_eq!(
                    charge_io(cg.id(), 16, IoDirection::Read, t0),
                    IoThrottleStatus::Allowed
                );
            }
            let mut waiter_a = AsyncIoReservation::new(16, IoDirection::Read);
            assert!(matches!(
                waiter_a.try_advance_at(cg.id(), t0),
                AsyncIoStep::Pending { .. }
            ));
            // At t0+1s, 1 IOPS refills: newcomer B MUST NOT steal it ahead of waiter A!
            let t1 = t0 + NS_PER_SEC;
            assert!(
                matches!(
                    charge_io(cg.id(), 16, IoDirection::Read, t1),
                    IoThrottleStatus::Throttled(_)
                ),
                "direct charge_io newcomer must yield to FIFO IOPS waiter A"
            );
            let mut contender_b = AsyncIoReservation::new(16, IoDirection::Read);
            assert!(
                matches!(
                    contender_b.try_advance_at(cg.id(), t1),
                    AsyncIoStep::Pending { .. }
                ),
                "async contender B must wait behind FIFO IOPS waiter A"
            );
            match waiter_a.try_advance_at(cg.id(), t1) {
                AsyncIoStep::Admitted(l) => l.finish_at(16, t1),
                _ => panic!("FIFO IOPS head waiter A must be admitted at t1"),
            }
            // Cancel contender B and confirm no lingering IOPS waiter remains.
            contender_b.cancel_at(t1);
            assert!(!cg.io_throttle.state.lock().has_iops_waiters());
            let _ = delete_cgroup(cg.id());
        }

        // 5. Activation timestamp lower bound prevents pre-activation refill credit.
        {
            let cg = create_cgroup(0, CgroupControllers::IO).expect("cg_act");
            let t_before = io_throttle_now_ns();
            cg.set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(100), // burst = 400B
                ..Default::default()
            })
            .unwrap();
            let act_ns = cg.io_throttle.state.lock().byte_activated_ns;
            // Even if an admission passes an older timestamp `t_old < act_ns`,
            // `last_byte_refill_ns` is clamped to `>= act_ns`!
            let t_old = t_before.saturating_sub(10 * NS_PER_SEC);
            assert_eq!(
                charge_io(cg.id(), 400, IoDirection::Read, t_old),
                IoThrottleStatus::Allowed
            );
            assert!(
                cg.io_throttle.state.lock().last_byte_refill_ns >= act_ns,
                "initial refill timestamp must never precede limit activation"
            );
            // At `act_ns + 100ms`, only 10B should refill (not 400B from pre-activation delta!).
            assert!(matches!(
                charge_io(cg.id(), 20, IoDirection::Read, act_ns + 100_000_000),
                IoThrottleStatus::Throttled(_)
            ));
            let _ = delete_cgroup(cg.id());
        }

        // 6. Generation restart preserves request-level `io_throttle_events` deduplication.
        {
            let p = create_cgroup(0, CgroupControllers::IO).expect("p_dedup");
            let c = create_cgroup(p.id(), CgroupControllers::IO).expect("c_dedup");
            c.set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(100),
                ..Default::default()
            })
            .unwrap();
            let t0 = 62_000 * NS_PER_SEC;
            let mut res = AsyncIoReservation::new(800, IoDirection::Read);
            assert!(matches!(
                res.try_advance_at(c.id(), t0),
                AsyncIoStep::Pending { .. }
            ));
            assert_eq!(c.get_stats().io_throttle_events, 1);
            // Enable parent limit mid-reservation -> triggers byte_gen restart!
            p.set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(100),
                ..Default::default()
            })
            .unwrap();
            assert!(matches!(
                res.try_advance_at(c.id(), t0 + 100_000_000),
                AsyncIoStep::Pending { .. }
            ));
            assert_eq!(
                c.get_stats().io_throttle_events,
                1,
                "generation restart must NOT double-count io_throttle_events for same request"
            );
            res.cancel_at(t0 + 100_000_000);
            let _ = delete_cgroup(c.id());
            let _ = delete_cgroup(p.id());
        }

        // 7. Out-of-order `IoCgroupOverrideGuard` drop preserves remaining active override.
        {
            let cg_a = create_cgroup(0, CgroupControllers::IO).expect("ov_a");
            let cg_b = create_cgroup(0, CgroupControllers::IO).expect("ov_b");
            let g_a = crate::process::IoCgroupOverrideGuard::try_enter(cg_a.id()).expect("g_a");
            assert_eq!(
                crate::process::current_authoritative_io_cgroup_id(),
                cg_a.id()
            );
            let g_b = crate::process::IoCgroupOverrideGuard::try_enter(cg_b.id()).expect("g_b");
            assert_eq!(
                crate::process::current_authoritative_io_cgroup_id(),
                cg_b.id()
            );
            // Drop A BEFORE B: B must stay active!
            drop(g_a);
            assert_eq!(
                crate::process::current_authoritative_io_cgroup_id(),
                cg_b.id(),
                "out-of-order drop of older override A must preserve active override B"
            );
            drop(g_b);
            let _ = delete_cgroup(cg_b.id());
            let _ = delete_cgroup(cg_a.id());
        }

        // 8. Post-admission migration revalidation refunds old cgroup and retries under new cgroup.
        {
            let cg_old = create_cgroup(0, CgroupControllers::IO).expect("mig_old");
            let cg_new = create_cgroup(0, CgroupControllers::IO).expect("mig_new");
            cg_old
                .set_limit(CgroupLimits {
                    io_max_bytes_per_sec: Some(100), // 400B burst
                    ..Default::default()
                })
                .unwrap();
            cg_new
                .set_limit(CgroupLimits {
                    io_max_bytes_per_sec: Some(100), // 400B burst
                    ..Default::default()
                })
                .unwrap();
            let t0 = 63_000 * NS_PER_SEC;
            let reads = core::cell::Cell::new(0u32);
            let lease = acquire_io_lease_inner_with_ptrace(
                100,
                IoDirection::Read,
                IoDeviceKey::WILDCARD,
                || {
                    let n = reads.get();
                    reads.set(n + 1);
                    if n == 0 {
                        cg_old.id()
                    } else {
                        cg_new.id()
                    }
                },
                || t0,
                || false,
                |_res| false,
                || true,
                |_, _| {},
            )
            .expect("revalidated lease under cg_new");
            assert_eq!(
                cg_old.io_throttle.state.lock().byte_tokens,
                400,
                "post-admission migration must refund 100% of old cgroup tokens"
            );
            assert_eq!(cg_new.io_throttle.state.lock().byte_tokens, 300);
            lease.finish_at(100, t0);
            assert_eq!(cg_old.get_stats().io_read_bytes, 0);
            assert_eq!(cg_new.get_stats().io_read_bytes, 100);
            let _ = delete_cgroup(cg_new.id());
            let _ = delete_cgroup(cg_old.id());
        }

        // 9. Interval-based IO PSI: no overlapping `some` double-counting, `full` advances
        //    when all tasks stalled, AND pinned full ancestry delivers PSI to surviving P
        //    even after deleting controller-disabled intermediate M + leaf L!
        {
            let p =
                create_cgroup(0, CgroupControllers::IO | CgroupControllers::MEMORY).expect("psi_p");
            let m = create_cgroup(p.id(), CgroupControllers::MEMORY).expect("psi_m");
            let l = create_cgroup(m.id(), CgroupControllers::MEMORY).expect("psi_l");
            p.set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(10), // 40B burst
                ..Default::default()
            })
            .unwrap();
            let t0 = 64_000 * NS_PER_SEC;
            assert_eq!(
                charge_io(p.id(), 40, IoDirection::Read, t0),
                IoThrottleStatus::Allowed
            );

            // Two overlapping 100ms stalls at [t0, t0+100ms] must advance `some` by ~100ms, NOT 200ms!
            let some_before = p.psi_snapshot(PsiResource::Io).some_total_us;
            let full_before = p.psi_snapshot(PsiResource::Io).full_total_us;
            let mut r1 = AsyncIoReservation::new(20, IoDirection::Read);
            let mut r2 = AsyncIoReservation::new(20, IoDirection::Read);
            assert!(matches!(
                r1.try_advance_at(l.id(), t0),
                AsyncIoStep::Pending { .. }
            ));
            assert!(matches!(
                r2.try_advance_at(l.id(), t0),
                AsyncIoStep::Pending { .. }
            ));
            r1.begin_stall_at(t0);
            r2.begin_stall_at(t0);
            // Delete leaf L and controller-disabled intermediate M while r1/r2 are parked!
            let m_id = m.id();
            let l_id = l.id();
            drop(l);
            drop(m);
            delete_cgroup(l_id).expect("delete leaf L");
            delete_cgroup(m_id).expect("delete intermediate M");

            r1.end_stall_at(t0 + 100_000_000);
            r2.end_stall_at(t0 + 100_000_000);
            r1.cancel_at(t0 + 100_000_000);
            r2.cancel_at(t0 + 100_000_000);

            let snap = p.psi_snapshot(PsiResource::Io);
            assert_eq!(
                snap.some_total_us - some_before,
                100_000,
                "two overlapping 100ms async stalls must advance surviving P some_total by 100ms (not 200ms)"
            );
            assert_eq!(
                snap.full_total_us - full_before,
                0,
                "parked async io-wq stalls must advance some_total only, never full_total"
            );
            let _ = delete_cgroup(p.id());
        }

        // 10. Per-device directional `io.max` (8:16 rbps=100 vs wbps=max, 8:32 unlimited)
        //     + per-device `io.stat` + `record_io_discard` (dbytes/dios).
        {
            let cg = create_cgroup(0, CgroupControllers::IO).expect("cg_dev");
            let dev_a = IoDeviceKey::new(8, 16);
            let dev_b = IoDeviceKey::new(8, 32);
            cg.set_io_max_device_limit(dev_a, Some(Some(100)), None, None, None)
                .expect("set 8:16 rbps=100");
            let t0 = 65_000 * NS_PER_SEC;
            // Exhaust 8:16 read burst (400B -> 0):
            let mut ra = AsyncIoReservation::new_for_device(400, IoDirection::Read, dev_a);
            match ra.try_advance_at(cg.id(), t0) {
                AsyncIoStep::Admitted(l1) => l1.finish_at(400, t0),
                _ => panic!("400B read burst on 8:16 must admit"),
            }
            // Next read on 8:16 throttles:
            let mut ra2 = AsyncIoReservation::new_for_device(100, IoDirection::Read, dev_a);
            assert!(matches!(
                ra2.try_advance_at(cg.id(), t0),
                AsyncIoStep::Pending { .. }
            ));
            ra2.cancel_at(t0);
            // Write on 8:16 (wbps=max) and Read on 8:32 (unlimited) are NOT throttled!
            let mut rw = AsyncIoReservation::new_for_device(1024, IoDirection::Write, dev_a);
            match rw.try_advance_at(cg.id(), t0) {
                AsyncIoStep::Admitted(lw) => lw.finish_at(1024, t0),
                _ => panic!("write on 8:16 (wbps=max) must remain unthrottled"),
            }
            let mut rb = AsyncIoReservation::new_for_device(2048, IoDirection::Read, dev_b);
            match rb.try_advance_at(cg.id(), t0) {
                AsyncIoStep::Admitted(lb) => lb.finish_at(2048, t0),
                _ => panic!("read on 8:32 (unlimited) must remain unthrottled"),
            }
            record_io_discard(cg.id(), dev_a, 4096);

            let dev_stats = cg.io_device_stats_snapshot();
            let stat_a = dev_stats
                .iter()
                .flatten()
                .find(|s| s.dev == dev_a)
                .expect("8:16 stats");
            let stat_b = dev_stats
                .iter()
                .flatten()
                .find(|s| s.dev == dev_b)
                .expect("8:32 stats");
            assert_eq!(stat_a.rbytes, 400);
            assert_eq!(stat_a.wbytes, 1024);
            assert_eq!(stat_a.dbytes, 4096);
            assert_eq!(stat_a.dios, 1);
            assert_eq!(stat_b.rbytes, 2048);
            assert_eq!(stat_b.rios, 1);
            let _ = delete_cgroup(cg.id());
        }
    }

    #[test]
    fn io_max_round2_audit_invariants_gen_fairness_psi_overflow_and_scopes() {
        let _cpu_ctx = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        root_cgroup().reset_io_psi_tracker_for_test();

        // 1. [A-M1 / B-M4 / C-M1] Removing and recreating a per-device `io.max` rule
        //    must allocate a strictly fresh monotonic generation so cancelling an old
        //    lease from the previous rule instance CANNOT refund into the new bucket.
        {
            let cg = create_cgroup(0, CgroupControllers::IO).expect("cg_gen");
            let dev = IoDeviceKey::new(8, 16);
            cg.set_io_max_device_limit(dev, Some(Some(100)), None, None, None)
                .expect("set v1");
            let t0 = 70_000 * NS_PER_SEC;
            let mut r1 = AsyncIoReservation::new_for_device(400, IoDirection::Read, dev);
            let old_lease = match r1.try_advance_at(cg.id(), t0) {
                AsyncIoStep::Admitted(l) => l,
                _ => panic!("v1 lease must admit"),
            };
            // Delete rule completely, then recreate with the same device key:
            cg.set_io_max_device_limit(dev, Some(None), None, None, None)
                .expect("delete v1");
            cg.set_io_max_device_limit(dev, Some(Some(100)), None, None, None)
                .expect("recreate v2");
            let t1 = t0 + NS_PER_SEC;
            let mut r2 = AsyncIoReservation::new_for_device(400, IoDirection::Read, dev);
            let v2_lease = match r2.try_advance_at(cg.id(), t1) {
                AsyncIoStep::Admitted(l) => l,
                _ => panic!("v2 burst must admit"),
            };
            // Bucket is now at 0 tokens; cancelling `old_lease` MUST NOT refund!
            old_lease.cancel_at(t1);
            let tokens_after = cg
                .io_throttle
                .state
                .lock()
                .device_bucket(dev, IoDirection::Read)
                .expect("v2 bucket")
                .byte_tokens;
            assert_eq!(
                tokens_after, 0,
                "cancelling lease from deleted device rule must not refund into recreated rule"
            );
            v2_lease.finish_at(400, t1);
            let _ = delete_cgroup(cg.id());
        }

        // 2. [A-M2] Mixed byte + IOPS contention (`parent(dev A: iops=1) -> child(agg: bps=1)`):
        //    older request in `child` on `dev A` must admit in bounded time despite
        //    competing `other_child` (dev A) AND same-`child` (dev B) traffic.
        {
            let parent = create_cgroup(0, CgroupControllers::IO).expect("p_mix");
            let child = create_cgroup(parent.id(), CgroupControllers::IO).expect("c_mix");
            let other = create_cgroup(parent.id(), CgroupControllers::IO).expect("o_mix");
            let dev_a = IoDeviceKey::new(8, 16);
            let dev_b = IoDeviceKey::new(8, 32);
            parent
                .set_io_max_device_limit(dev_a, None, None, Some(Some(1)), None)
                .expect("parent dev_a riops=1");
            child
                .set_limit(CgroupLimits {
                    io_max_bytes_per_sec: Some(1),
                    ..Default::default()
                })
                .expect("child agg bps=1");
            let t0 = 71_000 * NS_PER_SEC;
            // Drain parent dev_a IOPS burst (4 -> 0) and leave child agg with 1 byte token:
            for _ in 0..4 {
                assert_eq!(
                    charge_io_for_device(other.id(), dev_a, 1, IoDirection::Read, t0),
                    IoThrottleStatus::Allowed
                );
            }
            for _ in 0..3 {
                assert_eq!(
                    charge_io_for_device(child.id(), dev_b, 1, IoDirection::Read, t0),
                    IoThrottleStatus::Allowed
                );
            }
            // Older request R1 in `child` on `dev_a`: child has 1 byte token, parent dev_a has 0 IOPS.
            let mut r1 = AsyncIoReservation::new_for_device(1, IoDirection::Read, dev_a);
            assert!(matches!(
                r1.try_advance_at(child.id(), t0),
                AsyncIoStep::Pending { .. }
            ));
            // Competing dev_b inside `child` and `other` on `dev_a` MUST NOT steal R1's turns!
            assert!(matches!(
                charge_io_for_device(child.id(), dev_b, 1, IoDirection::Read, t0 + 100_000),
                IoThrottleStatus::Throttled(_)
            ));
            assert!(matches!(
                charge_io_for_device(other.id(), dev_a, 1, IoDirection::Read, t0 + 100_000),
                IoThrottleStatus::Throttled(_)
            ));
            // Advance 1s: parent dev_a refills 1 IOPS, child still has its byte token -> R1 admits!
            let t1 = t0 + NS_PER_SEC;
            match r1.try_advance_at(child.id(), t1) {
                AsyncIoStep::Admitted(l) => l.finish_at(1, t1),
                _ => panic!("older mixed byte+IOPS contender R1 must admit in bounded time"),
            }
            let _ = delete_cgroup(other.id());
            let _ = delete_cgroup(child.id());
            let _ = delete_cgroup(parent.id());
        }

        // 3. [A-m1 / A-m2 / A-m3]
        //    - Slow device bucket (8:16 at 1 B/s) does NOT cause aggregate bucket (1000 B/s)
        //      at the same level to hold a FIFO byte waiter turn or delay unrelated device 8:32.
        //    - Wait deadlines with stale `now_ns < last_refill_ns` anchor to `last_refill_ns`.
        {
            let cg = create_cgroup(0, CgroupControllers::IO).expect("cg_dev_iso");
            let dev_slow = IoDeviceKey::new(8, 16);
            let dev_fast = IoDeviceKey::new(8, 32);
            cg.set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(1000),
                ..Default::default()
            })
            .expect("agg bps=1000");
            cg.set_io_max_device_limit(dev_slow, Some(Some(1)), None, None, None)
                .expect("slow dev bps=1");
            let t0 = 72_000 * NS_PER_SEC;
            // Drain slow device burst (4B -> 0); agg still has 3996B.
            assert_eq!(
                charge_io_for_device(cg.id(), dev_slow, 4, IoDirection::Read, t0),
                IoThrottleStatus::Allowed
            );
            let mut r_slow = AsyncIoReservation::new_for_device(1, IoDirection::Read, dev_slow);
            assert!(matches!(
                r_slow.try_advance_at(cg.id(), t0),
                AsyncIoStep::Pending { .. }
            ));
            assert!(
                !cg.io_throttle.state.lock().aggregate.has_waiters(),
                "slow device bucket must not hold a FIFO byte waiter on aggregate bucket"
            );
            assert_eq!(
                charge_io_for_device(cg.id(), dev_fast, 100, IoDirection::Read, t0),
                IoThrottleStatus::Allowed,
                "unrelated fast device must proceed immediately"
            );
            // Stale timestamp `t0 - 5s` must still compute wait deadline >= `t0 + 1s` (`last_refill_ns` anchor):
            match r_slow.try_advance_at(cg.id(), t0.saturating_sub(5 * NS_PER_SEC)) {
                AsyncIoStep::Pending { wait_until_ns } => {
                    assert!(
                        wait_until_ns >= t0 + NS_PER_SEC,
                        "stale-clock wait deadline must anchor at last_refill_ns (got {wait_until_ns}, expected >= {})",
                        t0 + NS_PER_SEC
                    );
                }
                _ => panic!("slow device must remain pending on stale timestamp"),
            }
            r_slow.cancel_at(t0);
            let _ = delete_cgroup(cg.id());
        }

        // 4. [C-M4 / A-M7 / A-M6 / B-M8 / C-M2]
        //    - Rolling PSI window across a window boundary fires trigger.
        //    - CPU & Memory `record_stall` directly evaluate and fire triggers.
        //    - Registering & unregistering 12 sequential triggers (> MAX_PSI_TRIGGERS = 8)
        //      succeeds cleanly without exhausting slots.
        {
            let cg = create_cgroup(0, CgroupControllers::all()).expect("cg_psi_r2");
            let state = PsiResourceState::new();
            let base_ns = 100 * NS_PER_SEC;
            let tid = state
                .register_trigger(false, 150_000, 1_000_000, base_ns)
                .expect("register rolling trigger");
            // 100ms stall at t = base + 950ms (below 150ms threshold):
            state
                .some_total_ns
                .fetch_add(100_000_000, Ordering::Relaxed); // lint-fetch-add: allow (test counter)
            assert!(!state.poll_trigger(tid, base_ns + 950_000_000, false));
            // 100ms stall at t = base + 1050ms (100ms after first -> total 200ms within 1000ms rolling window!):
            state
                .some_total_ns
                .fetch_add(100_000_000, Ordering::Relaxed); // lint-fetch-add: allow (test counter)
            assert!(
                state.poll_trigger(tid, base_ns + 1_050_000_000, true),
                "rolling PSI window must fire across nominal window boundaries"
            );
            assert!(
                !state.poll_trigger(tid, base_ns + 1_050_000_000, false),
                "consuming poll_trigger must clear fired latch"
            );

            // CPU & Memory `record_stall` directly fire registered triggers:
            let cpu_tid = cg
                .register_psi_trigger(PsiResource::Cpu, false, 1_000, 1_000_000)
                .expect("cpu trigger");
            let mem_tid = cg
                .register_psi_trigger(PsiResource::Memory, false, 1_000, 1_000_000)
                .expect("mem trigger");
            cg.stats.psi.cpu.record_stall(2_000_000, 0);
            cg.stats.psi.memory.record_stall(2_000_000, 0);
            assert!(cg.poll_psi_trigger(PsiResource::Cpu, cpu_tid, true));
            assert!(cg.poll_psi_trigger(PsiResource::Memory, mem_tid, true));
            assert!(cg.unregister_psi_trigger(PsiResource::Cpu, cpu_tid));
            assert!(cg.unregister_psi_trigger(PsiResource::Memory, mem_tid));

            // 12 sequential register+unregister cycles (> MAX_PSI_TRIGGERS = 8) succeed:
            for _ in 0..12 {
                let id = cg
                    .register_psi_trigger(PsiResource::Io, false, 1_000, 1_000_000)
                    .expect("sequential open/register/close must reclaim trigger slots");
                assert!(cg.unregister_psi_trigger(PsiResource::Io, id));
            }
            let _ = delete_cgroup(cg.id());
        }

        // 5. [C-M5] `io.pressure full` semantics:
        //    - Sync task stall with runnable sibling (`Ready`) advances `some` ONLY (`full == 0`).
        //    - Sync task stall with idle sleeping sibling (`Blocked`) advances BOTH `some` AND `full`.
        {
            let cg = create_cgroup(0, CgroupControllers::IO).expect("cg_psi_full");
            cg.set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(10),
                ..Default::default()
            })
            .expect("limit");
            let [pid1, pid2] = crate::process::reserve_test_pids::<2>();
            let p1 = crate::process::Process::try_new_pcb(
                pid1,
                0,
                crate::process::ProcessNameSnapshot::from_parts("psi-s1", ""),
                120,
            )
            .expect("p1");
            let p2 = crate::process::Process::try_new_pcb(
                pid2,
                0,
                crate::process::ProcessNameSnapshot::from_parts("psi-s2", ""),
                120,
            )
            .expect("p2");
            p1.lock().state = crate::process::ProcessState::Blocked;
            p2.lock().state = crate::process::ProcessState::Ready;
            struct PsiTaskFixtureGuard {
                cg_id: CgroupId,
                pids: [usize; 2],
            }
            impl Drop for PsiTaskFixtureGuard {
                fn drop(&mut self) {
                    for &pid in &self.pids {
                        detach_task_by_id(self.cg_id, pid as u64);
                    }
                    {
                        let mut tbl = crate::process::PROCESS_TABLE.write();
                        for &pid in &self.pids {
                            tbl[pid] = None;
                        }
                    }
                    let _ = delete_cgroup(self.cg_id);
                }
            }
            let _fixture_guard = PsiTaskFixtureGuard {
                cg_id: cg.id(),
                pids: [pid1, pid2],
            };
            {
                let mut tbl = crate::process::PROCESS_TABLE.write();
                tbl[pid1] = Some(Arc::clone(&p1));
                tbl[pid2] = Some(Arc::clone(&p2));
            }
            cg.attach_task(pid1 as u64).expect("attach p1");
            cg.attach_task(pid2 as u64).expect("attach p2");

            let t0 = 73_000 * NS_PER_SEC;
            assert_eq!(
                charge_io(cg.id(), 40, IoDirection::Read, t0),
                IoThrottleStatus::Allowed
            );
            let mut r = AsyncIoReservation::new(20, IoDirection::Read);
            assert!(matches!(
                r.try_advance_at(cg.id(), t0),
                AsyncIoStep::Pending { .. }
            ));
            // Sibling p2 is Ready -> `some` advances by 50ms, `full` stays 0:
            r.begin_task_stall_at(Some(pid1 as u64), t0);
            r.end_stall_at(t0 + 50_000_000);
            let s1 = cg.psi_snapshot(PsiResource::Io);
            assert_eq!(s1.some_total_us, 50_000);
            assert_eq!(s1.full_total_us, 0);

            // Sibling p2 goes idle (Blocked) -> BOTH `some` and `full` advance by 50ms:
            p2.lock().state = crate::process::ProcessState::Blocked;
            r.begin_task_stall_at(Some(pid1 as u64), t0 + 50_000_000);
            r.end_stall_at(t0 + 100_000_000);
            r.cancel_at(t0 + 100_000_000);
            let s2 = cg.psi_snapshot(PsiResource::Io);
            assert_eq!(s2.some_total_us, 100_000);
            assert_eq!(s2.full_total_us, 50_000);
            drop(cg);
            drop(_fixture_guard);
        }

        // 6. [C-M7 / A-m11] 17 distinct devices in `io.stat`: 17th device folds
        //    losslessly into the guaranteed `0:0` overflow accumulator.
        {
            let cg = create_cgroup(0, CgroupControllers::IO).expect("cg_17dev");
            for minor in 1..=17u32 {
                record_io_discard(cg.id(), IoDeviceKey::new(8, minor), 512);
            }
            let snap = cg.io_device_stats_snapshot();
            let count = snap.iter().flatten().count();
            assert_eq!(count, MAX_IO_DEVICE_STATS + 1);
            let total_dbytes: u64 = snap.iter().flatten().map(|e| e.dbytes).sum();
            let total_dios: u64 = snap.iter().flatten().map(|e| e.dios).sum();
            assert_eq!(total_dbytes, 17 * 512);
            assert_eq!(total_dios, 17);
            let overflow = snap
                .iter()
                .flatten()
                .find(|e| e.dev == IoDeviceKey::WILDCARD)
                .expect("0:0 overflow slot");
            assert_eq!(overflow.dbytes, 512);
            assert_eq!(overflow.dios, 1);
            let _ = delete_cgroup(cg.id());
        }

        // 7. [A-m5 / B-M1] Nested `NonBlockingIoThrottleGuard` isolates per-frame
        //    deferred state, and `SuspendPreAdmittedIoGuard` suspends outer scope.
        {
            let outer = NonBlockingIoThrottleGuard::try_enter().expect("outer nb");
            note_nonblocking_io_throttle_deferred(12_345);
            note_nonblocking_io_throttle_user_range(0x4000, 4096, true);
            {
                let inner = NonBlockingIoThrottleGuard::try_enter().expect("inner nb");
                assert!(!has_deferred_nonblocking_io_throttle());
                note_nonblocking_io_throttle_deferred(99_999);
                assert!(has_deferred_nonblocking_io_throttle());
                assert_eq!(
                    inner.take_deferred(),
                    Some(DeferredNestedIoThrottle {
                        wait_until_ns: 99_999,
                        user_range: None,
                        target: None,
                    })
                );
            }
            // Outer frame's deferred state must be completely intact!
            assert!(has_deferred_nonblocking_io_throttle());
            assert_eq!(
                outer.take_deferred(),
                Some(DeferredNestedIoThrottle {
                    wait_until_ns: 12_345,
                    user_range: Some((0x4000, 4096, true)),
                    target: None,
                })
            );
            // Remote target capture (`B3-M7`):
            note_nonblocking_io_throttle_deferred(55_555);
            note_nonblocking_io_throttle_remote_user_range(77, 999, 1234, 0x8000, 4096, true);
            assert_eq!(
                outer.take_deferred(),
                Some(DeferredNestedIoThrottle {
                    wait_until_ns: 55_555,
                    user_range: Some((0x8000, 4096, true)),
                    target: Some((77, 999, 1234)),
                })
            );
            drop(outer);

            let _pre = PreAdmittedIoScopeGuard::try_enter().expect("pre");
            assert!(has_pre_admitted_io_scope());
            {
                let _susp = SuspendPreAdmittedIoGuard::enter().expect("suspend");
                assert!(!has_pre_admitted_io_scope());
            }
            assert!(has_pre_admitted_io_scope());
        }
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn io_max_round3_audit_invariants_symmetric_fifo_psi_buckets_dedup_and_checked_gen() {
        let _cpu_ctx = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        root_cgroup().reset_io_psi_tracker_for_test();

        // 1. [A3-M1] Reverse hierarchical byte/IOPS contention:
        //    `parent(dev_a rbps=1)` + `child(agg riops=1)` with staggered refills
        //    and competing sibling `other` (on `dev_a`) + `child` (on `dev_b`)
        //    MUST admit older request R1 in bounded time without starvation.
        {
            let parent = create_cgroup(0, CgroupControllers::IO).expect("r3_p");
            let child = create_cgroup(parent.id(), CgroupControllers::IO).expect("r3_c");
            let other = create_cgroup(parent.id(), CgroupControllers::IO).expect("r3_o");
            let dev_a = IoDeviceKey::new(8, 16);
            let dev_b = IoDeviceKey::new(8, 32);
            parent
                .set_io_max_device_limit(dev_a, Some(Some(1)), None, None, None)
                .expect("parent dev_a rbps=1");
            child
                .set_limit(CgroupLimits {
                    io_max_iops_per_sec: Some(1),
                    ..Default::default()
                })
                .expect("child agg iops=1");
            let t0 = 80_000 * NS_PER_SEC;
            // Drain parent dev_a bytes (4 -> 0) and leave child agg IOPS with 1 token:
            for _ in 0..4 {
                assert_eq!(
                    charge_io_for_device(other.id(), dev_a, 1, IoDirection::Read, t0),
                    IoThrottleStatus::Allowed
                );
            }
            for _ in 0..3 {
                assert_eq!(
                    charge_io_for_device(child.id(), dev_b, 1, IoDirection::Read, t0),
                    IoThrottleStatus::Allowed
                );
            }
            let mut r1 = AsyncIoReservation::new_for_device(1, IoDirection::Read, dev_a);
            assert!(matches!(
                r1.try_advance_at(child.id(), t0),
                AsyncIoStep::Pending { .. }
            ));
            // Competing dev_b inside `child` MUST NOT steal R1's child IOPS token,
            // and sibling `other` on `dev_a` MUST NOT steal R1's parent byte turn!
            assert!(matches!(
                charge_io_for_device(child.id(), dev_b, 1, IoDirection::Read, t0 + 100_000),
                IoThrottleStatus::Throttled(_)
            ));
            assert!(matches!(
                charge_io_for_device(other.id(), dev_a, 1, IoDirection::Read, t0 + 100_000),
                IoThrottleStatus::Throttled(_)
            ));
            // Advance 1s: parent dev_a refills 1 byte while child still holds R1's IOPS token -> admits!
            let t1 = t0 + NS_PER_SEC;
            match r1.try_advance_at(child.id(), t1) {
                AsyncIoStep::Admitted(l) => l.finish_at(1, t1),
                _ => panic!("older reverse-hierarchy contender R1 must admit without starvation"),
            }
            let _ = delete_cgroup(other.id());
            let _ = delete_cgroup(child.id());
            let _ = delete_cgroup(parent.id());
        }

        // 2. [A3-m2 / C3-M2] Nested-subtree runnable detection + mid-interval runnable transition:
        //    - Parent P with stalled task in child A and runnable task in grandchild B/C
        //      must NOT falsely record `full`.
        //    - Waking a sibling mid-interval via `on_task_became_runnable_at` preserves
        //      preceding `full` pressure (`50ms`) while subsequent `50ms` accrues `some` only.
        {
            let p = create_cgroup(0, CgroupControllers::IO).expect("r3_psi_p");
            let a = create_cgroup(p.id(), CgroupControllers::IO).expect("r3_psi_a");
            let b = create_cgroup(p.id(), CgroupControllers::IO).expect("r3_psi_b");
            let c = create_cgroup(b.id(), CgroupControllers::IO).expect("r3_psi_c");
            let [pid1, pid2] = crate::process::reserve_test_pids::<2>();
            let t1 = crate::process::Process::try_new_pcb(
                pid1,
                0,
                crate::process::ProcessNameSnapshot::from_parts("r3-t1", ""),
                120,
            )
            .expect("t1");
            let t2 = crate::process::Process::try_new_pcb(
                pid2,
                0,
                crate::process::ProcessNameSnapshot::from_parts("r3-t2", ""),
                120,
            )
            .expect("t2");
            t1.lock().state = crate::process::ProcessState::Blocked;
            t2.lock().state = crate::process::ProcessState::Ready;

            struct NestedPsiGuard {
                a_id: CgroupId,
                c_id: CgroupId,
                b_id: CgroupId,
                p_id: CgroupId,
                pid1: usize,
                pid2: usize,
            }
            impl Drop for NestedPsiGuard {
                fn drop(&mut self) {
                    detach_task_by_id(self.a_id, self.pid1 as u64);
                    detach_task_by_id(self.c_id, self.pid2 as u64);
                    {
                        let mut tbl = crate::process::PROCESS_TABLE.write();
                        tbl[self.pid1] = None;
                        tbl[self.pid2] = None;
                    }
                    let _ = delete_cgroup(self.c_id);
                    let _ = delete_cgroup(self.b_id);
                    let _ = delete_cgroup(self.a_id);
                    let _ = delete_cgroup(self.p_id);
                }
            }
            let _guard = NestedPsiGuard {
                a_id: a.id(),
                c_id: c.id(),
                b_id: b.id(),
                p_id: p.id(),
                pid1,
                pid2,
            };
            {
                let mut tbl = crate::process::PROCESS_TABLE.write();
                tbl[pid1] = Some(Arc::clone(&t1));
                tbl[pid2] = Some(Arc::clone(&t2));
            }
            a.attach_task(pid1 as u64).expect("attach t1");
            c.attach_task(pid2 as u64).expect("attach t2");
            let now = 81_000 * NS_PER_SEC;
            p.begin_task_io_psi_stall_at(Some(pid1 as u64), now);
            p.end_task_io_psi_stall_at(Some(pid1 as u64), now + 50_000_000);
            let snap_nested = p.psi_snapshot(PsiResource::Io);
            assert_eq!(snap_nested.some_total_us, 50_000);
            assert_eq!(
                snap_nested.full_total_us, 0,
                "runnable grandchild in B/C must prevent P from recording full pressure"
            );

            // Mid-interval wakeup: t2 starts Blocked (so P is in full pressure for [t0, t0+50ms]),
            // then wakes at t0+50ms -> preceding 50ms MUST be preserved in `full`!
            t2.lock().state = crate::process::ProcessState::Blocked;
            let t_mid_base = now + 100_000_000;
            p.begin_task_io_psi_stall_at(Some(pid1 as u64), t_mid_base);
            t2.lock().state = crate::process::ProcessState::Ready;
            on_task_became_runnable_at(c.id(), t_mid_base + 50_000_000);
            p.end_task_io_psi_stall_at(Some(pid1 as u64), t_mid_base + 100_000_000);
            let snap_mid = p.psi_snapshot(PsiResource::Io);
            assert_eq!(snap_mid.some_total_us, 150_000);
            assert_eq!(
                snap_mid.full_total_us, 50_000,
                "mid-interval sibling wakeup must preserve preceding 50ms full pressure"
            );
            drop(p);
            drop(a);
            drop(b);
            drop(c);
            drop(_guard);
        }

        // 3. [A3-m5] Rolling PSI bucket proportional distribution across bucket boundaries:
        //    A 200ms stall spanning [0..200ms] in a 500ms window (50ms buckets) distributes
        //    50ms into each of buckets 0..3 rather than dumping 200ms into bucket 3.
        {
            let mut trig = PsiTriggerEntry::new(1, false, 150_000_000, 500_000_000, 0, 0);
            assert!(
                trig.update(200_000_000, 200_000_000),
                "200ms stall >= 150ms threshold must fire once"
            );
            trig.pending_event = false;
            // Advance to 600ms (buckets 0..1 have expired, leaving only 100ms in buckets 2..3;
            // 100ms < 150ms threshold so cooldown-elapsed update MUST NOT refire!).
            assert!(
                !trig.update(200_000_000, 700_000_000),
                "expired buckets must not stay pinned in newest bucket and refire"
            );
        }

        // 4. [A3-m8 / B3-m1] Exact `IoThrottleDedupSet` across >33 distinct cgroups:
        //    Revisiting cgroup #1 after 36 other cgroups (spilling into `overflow`)
        //    must NOT increment its counter twice, without exhausting global MAX_CGROUPS.
        {
            let mut dedup = IoThrottleDedupSet::new();
            let cg_first = create_cgroup(0, CgroupControllers::IO).expect("dedup_first");
            let cg_overflow = create_cgroup(0, CgroupControllers::IO).expect("dedup_overflow");
            dedup.note_unique(&cg_first);
            for synthetic_id in 0x10_0000u64..(0x10_0000u64 + 36) {
                assert!(dedup.mark_seen(synthetic_id));
            }
            assert!(
                !dedup.overflow.is_empty(),
                "37th distinct id must spill into overflow set"
            );
            dedup.note_unique(&cg_overflow);
            dedup.note_unique(&cg_overflow);
            dedup.note_unique(&cg_first);
            assert_eq!(
                cg_first.stats.io_throttle_events.load(Ordering::Relaxed),
                1,
                "revisiting first blocking cgroup after >33 distinct cgroups must not double-count"
            );
            assert_eq!(
                cg_overflow.stats.io_throttle_events.load(Ordering::Relaxed),
                1,
                "revisiting overflow-resident cgroup must not double-count"
            );
            let _ = delete_cgroup(cg_overflow.id());
            let _ = delete_cgroup(cg_first.id());
        }

        // 5. [A3-m9] Checked `next_gen` exhaustion rejects rate mutation before altering state.
        {
            let mut bucket = IoBucketState::new_unlimited();
            let mut next_gen = u64::MAX;
            assert_eq!(
                bucket.apply_limit(Some(Some(4096)), None, 1_000_000, &mut next_gen),
                Err(CgroupError::OutOfMemory)
            );
            assert_eq!(bucket.bps, None, "failed gen alloc must not mutate bucket");
            assert_eq!(next_gen, u64::MAX);
        }

        // 6. [A3-m1] Centralized mode-3 sleep predicate blocks ptrace wakes, allows SIGKILL.
        //    Standalone PCB not inserted into PROCESS_TABLE: do not leak reserve_test_pids.
        {
            let proc_arc = crate::process::Process::try_new_pcb(
                99_402,
                0,
                crate::process::ProcessNameSnapshot::from_parts("r3-m3", ""),
                120,
            )
            .expect("m3");
            let p = proc_arc.lock();
            p.set_sleep_killable_with_ptrace(false);
            assert!(p.sleep_blocks_signal_wake(false, true));
            assert!(p.sleep_blocks_signal_wake(false, false));
            assert!(!p.sleep_blocks_signal_wake(true, false));
            p.set_sleep_killable_with_ptrace(true);
            assert!(!p.sleep_blocks_signal_wake(false, true));
            assert!(p.sleep_blocks_signal_wake(false, false));
            assert!(!p.sleep_blocks_signal_wake(true, false));
        }
    }

    #[test]
    fn io_max_round4_audit_invariants_cycle_free_fifo_psi_full_window_and_delete_wake() {
        let _wk_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _cpu_ctx = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let _cg_reg = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        root_cgroup().reset_io_psi_tracker_for_test();

        // 1. [A4-B2 / A5-M1] Mixed byte+IOPS fairness & zero starvation:
        //    (a) Burst-fitting 2B request A under a sustained stream of 1B arrivals
        //        B, C, D, E keeps its unified FIFO turn and completes at 200ms!
        //    (b) Oversized 12B request (>10B burst cap) rotates unified byte+IOPS
        //        ticket behind 1B request without cycle OR partial-byte refund,
        //        allowing 1B to admit while oversized finishes in finite time.
        {
            let cg = create_cgroup(0, CgroupControllers::IO).expect("r4_cycle");
            cg.set_limit(CgroupLimits {
                io_max_bytes_per_sec: Some(10),
                io_max_iops_per_sec: Some(10),
                ..Default::default()
            })
            .expect("set 10B/s + 10 IOPS");
            let t0 = 90_000 * NS_PER_SEC;
            assert_eq!(
                charge_io(cg.id(), 40, IoDirection::Read, t0),
                IoThrottleStatus::Allowed
            );
            let mut req_a = AsyncIoReservation::new(2, IoDirection::Read);
            let mut req_b = AsyncIoReservation::new(1, IoDirection::Read);
            let mut req_c = AsyncIoReservation::new(1, IoDirection::Read);
            assert!(matches!(
                req_a.try_advance_at(cg.id(), t0),
                AsyncIoStep::Pending { .. }
            ));
            assert!(matches!(
                req_b.try_advance_at(cg.id(), t0 + 1_000),
                AsyncIoStep::Pending { .. }
            ));
            // At t0 + 100ms (1B refilled): burst-fitting A reserves 1B and keeps head turn.
            let t1 = t0 + 100_000_000;
            assert!(matches!(
                req_a.try_advance_at(cg.id(), t1),
                AsyncIoStep::Pending { .. }
            ));
            assert!(matches!(
                req_c.try_advance_at(cg.id(), t1 + 1_000),
                AsyncIoStep::Pending { .. }
            ));
            // At t0 + 200ms (2nd byte refilled): A completes without refund/starvation!
            let t2 = t0 + 200_000_000;
            match req_a.try_advance_at(cg.id(), t2) {
                AsyncIoStep::Admitted(l) => l.finish_at(2, t2),
                _ => panic!(
                    "burst-fitting request A must complete at 200ms under sustained 1B arrivals"
                ),
            }
            // At t0 + 300ms: B admits; at t0 + 400ms: C admits.
            let t3 = t0 + 300_000_000;
            match req_b.try_advance_at(cg.id(), t3) {
                AsyncIoStep::Admitted(l) => l.finish_at(1, t3),
                _ => panic!("queued request B must admit immediately after A"),
            }
            let t4 = t0 + 400_000_000;
            match req_c.try_advance_at(cg.id(), t4) {
                AsyncIoStep::Admitted(l) => l.finish_at(1, t4),
                _ => panic!("queued request C must admit immediately after B"),
            }

            // (b) Oversized 42B (>40B burst cap at 10 B/s * IO_BURST_SECS=4) vs 1B small contender:
            let mut req_big = AsyncIoReservation::new(42, IoDirection::Read);
            let mut req_small = AsyncIoReservation::new(1, IoDirection::Read);
            let tb0 = t4 + 1_000;
            assert!(matches!(
                req_big.try_advance_at(cg.id(), tb0),
                AsyncIoStep::Pending { .. }
            ));
            assert!(matches!(
                req_small.try_advance_at(cg.id(), tb0 + 1_000),
                AsyncIoStep::Pending { .. }
            ));
            // At +100ms: oversized takes 1B and rotates unified ticket behind req_small.
            let tb1 = tb0 + 100_000_000;
            assert!(matches!(
                req_big.try_advance_at(cg.id(), tb1),
                AsyncIoStep::Pending { .. }
            ));
            // At +200ms: req_small admits without byte/IOPS cycle!
            let tb2 = tb0 + 200_000_000;
            assert!(matches!(
                req_big.try_advance_at(cg.id(), tb2),
                AsyncIoStep::Pending { .. }
            ));
            match req_small.try_advance_at(cg.id(), tb2) {
                AsyncIoStep::Admitted(l) => l.finish_at(1, tb2),
                _ => panic!("small contender must admit after oversized unified ticket rotation"),
            }
            // Oversized retains its 1B reserved credit and completes within 42 more 100ms steps:
            let mut big_admitted = false;
            for step in 3..=46u64 {
                let ts = tb0 + step * 100_000_000;
                if let AsyncIoStep::Admitted(l) = req_big.try_advance_at(cg.id(), ts) {
                    l.finish_at(42, ts);
                    big_admitted = true;
                    break;
                }
            }
            assert!(
                big_admitted,
                "oversized request must finish in finite time without refund loop"
            );
            let _ = delete_cgroup(cg.id());
        }

        // 2. [A4-M6 / A5-M6 / C5-M7] Rolling PSI window reaches 100% (`stall == window`)
        //    at exact boundaries, 1ms steps, nonaligned registration phase (25ms),
        //    AND nonaligned stall-start phase (reg=0ms, idle=[0,25ms), stall=[25ms,525ms))!
        {
            // 2s window, 100% threshold, evaluated every 1ms for 2.005s:
            let mut trig2s = PsiTriggerEntry::new(1, false, 2_000_000_000, 2_000_000_000, 0, 0);
            let mut fired_at = None;
            for ms in 1..=2005u64 {
                let ns = ms * 1_000_000;
                if trig2s.update(ns, ns) {
                    fired_at = Some(ms);
                    break;
                }
            }
            assert_eq!(
                fired_at,
                Some(2000),
                "100% 2s PSI trigger must fire at exactly 2000ms under continuous 1ms evaluations"
            );

            // 500ms window, 100% threshold, evaluated at exact 50ms bucket boundaries:
            let mut trig500 = PsiTriggerEntry::new(2, false, 500_000_000, 500_000_000, 0, 0);
            let mut fired_boundary = None;
            for step in 1..=12u64 {
                let ns = step * 50_000_000;
                if trig500.update(ns, ns) {
                    fired_boundary = Some(step * 50);
                    break;
                }
            }
            assert_eq!(
                fired_boundary,
                Some(500),
                "100% 500ms PSI trigger must fire at exact 500ms bucket boundary"
            );

            // Nonaligned registration at 25ms (mid-bucket for 50ms buckets), continuous stall [25ms, 525ms]:
            let mut trig_phase_reg =
                PsiTriggerEntry::new(3, false, 500_000_000, 500_000_000, 0, 25_000_000);
            let mut fired_reg = None;
            for ms in 26..=530u64 {
                let ns = ms * 1_000_000;
                let stall = (ms - 25) * 1_000_000;
                if trig_phase_reg.update(stall, ns) {
                    fired_reg = Some(ms);
                    break;
                }
            }
            assert_eq!(
                fired_reg,
                Some(525),
                "100% 500ms PSI trigger registered at 25ms must fire at exactly 525ms"
            );

            // Registered at 0ms, idle [0, 25ms), continuous stall [25ms, 525ms]:
            let mut trig_phase_start =
                PsiTriggerEntry::new(4, false, 500_000_000, 500_000_000, 0, 0);
            assert!(!trig_phase_start.update(0, 25_000_000));
            let mut fired_start = None;
            for ms in 26..=530u64 {
                let ns = ms * 1_000_000;
                let stall = (ms - 25) * 1_000_000;
                if trig_phase_start.update(stall, ns) {
                    fired_start = Some(ms);
                    break;
                }
            }
            assert_eq!(
                fired_start,
                Some(525),
                "100% 500ms PSI trigger with stall starting at 25ms must fire at exactly 525ms"
            );

            // [C6-M7] Stall beginning strictly BETWEEN evaluations:
            // idle evaluation at 24ms, stall begins at 25ms (NO eval at 25ms!),
            // next eval at 26ms sees delta_stall=1ms over [24ms, 26ms]. Must anchor
            // span to [25ms, 26ms] and fire at exact 525ms without discounting bucket 0.
            let mut trig_mid_eval = PsiTriggerEntry::new(5, false, 500_000_000, 500_000_000, 0, 0);
            assert!(!trig_mid_eval.update(0, 24_000_000));
            let mut fired_mid_eval = None;
            for ms in 26..=530u64 {
                let ns = ms * 1_000_000;
                let stall = (ms - 25) * 1_000_000;
                if trig_mid_eval.update(stall, ns) {
                    fired_mid_eval = Some(ms);
                    break;
                }
            }
            assert_eq!(
                fired_mid_eval,
                Some(525),
                "100% 500ms PSI trigger with stall starting between 24ms and 26ms evals must fire at exact 525ms"
            );

            // [C8-M1] Disjoint short stall [0, 1ms] + idle [1ms, 25ms] + continuous
            // stall [25ms, 525ms] sharing bucket 0 must still fire 100% 500ms trigger
            // at exact 525ms (via `continuous_stall_ns`) without bucket dilution!
            let mut trig_disjoint = PsiTriggerEntry::new(6, false, 500_000_000, 500_000_000, 0, 0);
            assert!(!trig_disjoint.update(1_000_000, 1_000_000));
            assert!(!trig_disjoint.update(1_000_000, 24_000_000));
            let mut fired_disjoint = None;
            for ms in 26..=530u64 {
                let ns = ms * 1_000_000;
                let stall = 1_000_000 + (ms - 25) * 1_000_000;
                if trig_disjoint.update(stall, ns) {
                    fired_disjoint = Some(ms);
                    break;
                }
            }
            assert_eq!(
                fired_disjoint,
                Some(525),
                "100% 500ms PSI trigger with preceding 1ms disjoint stall in bucket 0 must fire at exact 525ms"
            );
        }

        // 3. [A5-B1 / A5-M5 / A5-m1 / B5-M2 / B5-M3 / B5-M4 / C5-M2..M6 / C5-m2]
        //    PSI full-pressure accuracy across:
        //    - Deferred contended event replay + paired runnable->blocked->runnable interval
        //    - Initial PCB contention recovery (C5-M5)
        //    - Armed sleep_until_tick and ptrace stop not suppressing `full` (B5-M4 / C5-M6)
        //    - Runnable task migration settling source & dest exclusively (B5-M3)
        //    - Zero synchronous wake under PCB lock + real deferred wake (C5-m2)
        //    - >64 deferred event ring overflow recovery (C5-M3)
        //    - Cgroup deletion waking surviving PSI WaitKeys (B4-M8)
        {
            let cg = create_cgroup(0, CgroupControllers::IO).expect("r4_psi_dir");
            let cg_dst = create_cgroup(0, CgroupControllers::IO).expect("r4_psi_dst");
            let [pid_a, pid_b] = crate::process::reserve_test_pids::<2>();
            struct R4Cleanup {
                pids: [usize; 2],
                cgs: [CgroupId; 2],
            }
            impl Drop for R4Cleanup {
                fn drop(&mut self) {
                    for &cid in &self.cgs {
                        if let Some(c) = lookup_cgroup(cid) {
                            for &pid in &self.pids {
                                let _ = c.detach_task(pid as u64);
                            }
                        }
                    }
                    let mut tbl = crate::process::PROCESS_TABLE.write();
                    for &pid in &self.pids {
                        if pid < tbl.len() {
                            tbl.as_mut_slice()[pid] = None;
                        }
                    }
                    for &cid in &self.cgs {
                        let _ = delete_cgroup(cid);
                    }
                }
            }
            let _cleanup = R4Cleanup {
                pids: [pid_a, pid_b],
                cgs: [cg.id(), cg_dst.id()],
            };
            let p_a = crate::process::Process::try_new_pcb(
                pid_a,
                0,
                crate::process::ProcessNameSnapshot::from_parts("r4-a", ""),
                120,
            )
            .expect("p_a");
            let p_b = crate::process::Process::try_new_pcb(
                pid_b,
                0,
                crate::process::ProcessNameSnapshot::from_parts("r4-b", ""),
                120,
            )
            .expect("p_b");
            p_a.lock().state = crate::process::ProcessState::Blocked;
            p_a.lock().cgroup_id = cg.id();
            p_b.lock().state = crate::process::ProcessState::Ready;
            p_b.lock().cgroup_id = cg.id();
            {
                let mut tbl = crate::process::PROCESS_TABLE.write();
                tbl.as_mut_slice()[pid_a] = Some(Arc::clone(&p_a));
                tbl.as_mut_slice()[pid_b] = Some(Arc::clone(&p_b));
            }
            cg.attach_task(pid_a as u64).expect("attach a");
            cg.attach_task(pid_b as u64).expect("attach b");

            let open_id = alloc_psi_open_id().expect("open_id");
            cg.register_psi_trigger_with_id(PsiResource::Io, open_id, false, 1_000, 500_000)
                .expect("register trigger");
            let wk = crate::wait_key::WaitKey::CgroupPsi(open_id);

            // 3a. Contended mid-interval Ready->Blocked replay:
            let t0 = 95_000 * NS_PER_SEC;
            cg.begin_task_io_psi_stall_at(Some(pid_a as u64), t0);
            p_b.lock().state = crate::process::ProcessState::Blocked;
            {
                let _contend = cg.io_psi_tracker.lock();
                on_task_left_runnable_pid_at(cg.id(), Some(pid_b as u64), t0 + 50_000_000);
            }
            cg.end_task_io_psi_stall_at(Some(pid_a as u64), t0 + 100_000_000);
            let snap = cg.psi_snapshot(PsiResource::Io);
            assert_eq!(snap.some_total_us, 100_000);
            assert_eq!(snap.full_total_us, 50_000);

            // 3b. [A5-m1 / B5-M2 / C5-M4] Complete runnable -> blocked -> runnable
            //     interval with ZERO intervening samples!
            //     [0..20ms] B runnable, [20..60ms] B blocked, [60..100ms] B runnable -> +40ms full!
            p_b.lock().state = crate::process::ProcessState::Ready;
            let t_pair = t0 + 200_000_000;
            cg.begin_task_io_psi_stall_at(Some(pid_a as u64), t_pair);
            p_b.lock().state = crate::process::ProcessState::Blocked;
            on_task_left_runnable_pid_at(cg.id(), Some(pid_b as u64), t_pair + 20_000_000);
            p_b.lock().state = crate::process::ProcessState::Ready;
            on_task_became_runnable_pid_at(cg.id(), Some(pid_b as u64), t_pair + 60_000_000);
            cg.end_task_io_psi_stall_at(Some(pid_a as u64), t_pair + 100_000_000);
            let snap_pair = cg.psi_snapshot(PsiResource::Io);
            assert_eq!(snap_pair.some_total_us, 200_000);
            assert_eq!(
                snap_pair.full_total_us, 90_000,
                "complete runnable->blocked->runnable interval between samples must record 40ms full"
            );

            // 3b2. [B6-M1 / C6-M1] Deferred departure + immediate arrival must NEVER
            //      overtake earlier queued sequence numbers!
            //      B blocks at +20ms while tracker is contended (queued), then wakes at +60ms
            //      after contention clears (before drain). Must still record exact +40ms full.
            p_b.lock().state = crate::process::ProcessState::Ready;
            let t_order = t_pair + 200_000_000;
            cg.begin_task_io_psi_stall_at(Some(pid_a as u64), t_order);
            p_b.lock().state = crate::process::ProcessState::Blocked;
            {
                let _contend = cg.io_psi_tracker.lock();
                on_task_left_runnable_pid_at(cg.id(), Some(pid_b as u64), t_order + 20_000_000);
            }
            p_b.lock().state = crate::process::ProcessState::Ready;
            on_task_became_runnable_pid_at(cg.id(), Some(pid_b as u64), t_order + 60_000_000);
            cg.end_task_io_psi_stall_at(Some(pid_a as u64), t_order + 100_000_000);
            let snap_order = cg.psi_snapshot(PsiResource::Io);
            assert_eq!(snap_order.some_total_us, 300_000);
            assert_eq!(
                snap_order.full_total_us, 130_000,
                "immediate arrival must not overtake earlier deferred departure (+40ms full)"
            );

            // 3c. [C5-M5] Initial PCB contention during `begin_task_io_psi_stall_at`
            //     must still resolve `full` when PCB is unlocked before `end_task_io_psi_stall_at`!
            let t_cont = t_order + 200_000_000;
            {
                let mut pb_guard = p_b.lock();
                pb_guard.state = crate::process::ProcessState::Blocked;
                // Hold `p_b.lock()` across `begin_task_io_psi_stall_at` so initial sample returns None!
                cg.begin_task_io_psi_stall_at(Some(pid_a as u64), t_cont);
            }
            cg.end_task_io_psi_stall_at(Some(pid_a as u64), t_cont + 30_000_000);
            let snap_cont = cg.psi_snapshot(PsiResource::Io);
            assert_eq!(snap_cont.some_total_us, 330_000);
            assert_eq!(
                snap_cont.full_total_us, 160_000,
                "initial PCB contention must mark full_state_dirty and recover +30ms full at end"
            );

            // 3c2. [B6-M3] Ending one of multiple synchronous stalls must clear stale
            //      `prev_is_full` and re-sample immediately so the newly unblocked task's
            //      subsequent runnable interval is NOT falsely charged as `full`!
            let t_multi = t_cont + 200_000_000;
            p_b.lock().state = crate::process::ProcessState::Blocked;
            cg.begin_task_io_psi_stall_at(Some(pid_a as u64), t_multi);
            cg.begin_task_io_psi_stall_at(Some(pid_b as u64), t_multi);
            assert!(cg.io_psi_tracker.lock().prev_is_full);
            // B completes its IO stall at +10ms and becomes runnable while A stays stalled.
            p_b.lock().state = crate::process::ProcessState::Ready;
            cg.end_task_io_psi_stall_at(Some(pid_b as u64), t_multi + 10_000_000);
            assert!(
                !cg.io_psi_tracker.lock().prev_is_full,
                "ending B's stall while B is runnable must clear prev_is_full immediately"
            );
            assert_eq!(cg.io_psi_tracker.lock().known_other_runnable, Some(1));
            // B runs for 20ms (+10ms..+30ms: NOT full), then blocks for 30ms (+30ms..+60ms: FULL).
            p_b.lock().state = crate::process::ProcessState::Blocked;
            on_task_left_runnable_pid_at(cg.id(), Some(pid_b as u64), t_multi + 30_000_000);
            cg.end_task_io_psi_stall_at(Some(pid_a as u64), t_multi + 60_000_000);
            let snap_multi = cg.psi_snapshot(PsiResource::Io);
            assert_eq!(snap_multi.some_total_us, 390_000);
            assert_eq!(
                snap_multi.full_total_us, 200_000,
                "multi-stall end: +10ms both stalled + 0ms B running + 30ms B blocked = +40ms full"
            );

            // 3d. [B5-M4 / A5-m2 / C5-M6 / B6-M4 / C6-M5 / B6-M5 / C6-M6]
            //     Sleeping (`sleep_until_tick` + `sleep_until_ns` + natural expiry),
            //     ptrace stop/resume, and job-control stop/resume must emit exact paired
            //     departure & arrival transitions on a real-clock cgroup!
            let t_sleep = t_multi + 200_000_000;
            let now_tick = crate::get_ticks();
            {
                let mut pb = p_b.lock();
                pb.state = crate::process::ProcessState::Ready;
                pb.set_sleep_until_tick_locked(now_tick.saturating_add(10_000), now_tick);
            }
            cg.begin_task_io_psi_stall_at(Some(pid_a as u64), t_sleep);
            cg.end_task_io_psi_stall_at(Some(pid_a as u64), t_sleep + 25_000_000);
            let snap_sleep = cg.psi_snapshot(PsiResource::Io);
            assert_eq!(
                snap_sleep.full_total_us, 225_000,
                "task parked on active sleep_until_tick must not suppress full pressure"
            );
            {
                let mut pb = p_b.lock();
                pb.clear_sleep_deadlines_locked(now_tick);
                pb.state = crate::process::ProcessState::Ready;
            }

            // 3e. [B6-B1 / C6-M4] Production migration lock contract: hold `p_b.lock()`
            //     ACROSS `migrate_task_with_runnable(..., Some(pb.is_effectively_runnable_at(..)))`!
            //     Must immediately transition source cgroup to `full` without touching
            //     `PROCESS_TABLE` or re-locking `p_b`.
            let t_mig = io_throttle_now_ns().max(t_sleep + 200_000_000);
            cg.begin_task_io_psi_stall_at(Some(pid_a as u64), t_mig);
            assert!(!cg.io_psi_tracker.lock().prev_is_full);
            {
                let mut pb = p_b.lock();
                let b_runnable = pb.is_effectively_runnable_at(crate::get_ticks());
                assert!(b_runnable);
                migrate_task_with_runnable(pid_b as u64, cg.id(), cg_dst.id(), Some(b_runnable))
                    .expect("migrate runnable B while holding PCB lock");
                pb.cgroup_id = cg_dst.id();
            }
            assert!(
                cg.io_psi_tracker.lock().prev_is_full,
                "migrating last runnable sibling out under PCB lock must immediately transition source cgroup to full"
            );
            cg.end_task_io_psi_stall_at(Some(pid_a as u64), t_mig + 20_000_000);
            {
                let mut pb = p_b.lock();
                let b_runnable = pb.is_effectively_runnable_at(crate::get_ticks());
                migrate_task_with_runnable(pid_b as u64, cg_dst.id(), cg.id(), Some(b_runnable))
                    .expect("migrate B back while holding PCB lock");
                pb.cgroup_id = cg.id();
            }

            // 3f. [A5-B1 / C5-M3 / C6-M2 / C6-M3 / C8-M2 / C8-M3]
            //     >64 contended alternating deferred PSI events + non-blocking drain under
            //     contention + 2-cgroup softirq flush with independent contention:
            //     1) 40 pairs (80 transitions) while holding `cg.io_psi_tracker.lock()`.
            //     2) Run non-blocking `drain_pending_psi_state_events(false)` WHILE `cg` is
            //        still locked (`C8-M2`): older ring slots must re-enqueue into the ring
            //        (NOT append after newer `PsiOverflowSummary`!).
            //     3) Hold unrelated `cg_dst.io_psi_tracker.lock()` with a queued event while
            //        `cg` is unlocked (`C8-M3`): `cg.flush_active_io_psi_softirq_only(t_ov + 95ms)`
            //        must return `false` and NOT advance `cg`'s `last_update_ns` past its
            //        unsettled overflow summary!
            //     4) Unlock `cg_dst`, drain cleanly, and assert exact +100ms `some` and +40ms `full`!
            let t_ov = t_mig + 200_000_000;
            let snap_before_ov = cg.psi_snapshot(PsiResource::Io);
            p_b.lock().state = crate::process::ProcessState::Ready;
            cg.begin_task_io_psi_stall_at(Some(pid_a as u64), t_ov);
            {
                // Hold unrelated `cg_dst` lock with 1 queued slot (slot 0 of 64)
                // so `cg` fills slots 1..63 and spills its remaining 17 transitions
                // into `cg.io_psi_overflow`!
                let _contend_b = cg_dst.io_psi_tracker.lock();
                enqueue_pending_psi_state_event(
                    cg_dst.id(),
                    Some(&cg_dst),
                    Some(pid_b as u64),
                    false,
                    true,
                    next_psi_state_seq(),
                    t_ov + 500_000,
                    false,
                );
                {
                    let _contend = cg.io_psi_tracker.lock();
                    for pair in 0..40u64 {
                        let t_leave = t_ov + (pair * 2 + 1) * 1_000_000;
                        let t_wake = t_ov + (pair * 2 + 2) * 1_000_000;
                        on_task_left_runnable_pid_at(cg.id(), Some(pid_b as u64), t_leave);
                        on_task_became_runnable_pid_at(cg.id(), Some(pid_b as u64), t_wake);
                    }
                    // [C8-M2] Non-blocking softirq drain while `cg` tracker is still locked:
                    assert!(!drain_pending_psi_state_events(false));
                    assert!(
                        !cg.io_psi_overflow.lock().out_of_order,
                        "failed non-blocking replay of older ring entries must NOT append behind newer PsiOverflowSummary"
                    );
                }
                assert!(
                    cg.psi_overflow_pending.load(Ordering::Acquire),
                    "80 contended transitions (>64 slots) must spill into per-node coalesced overflow summary"
                );
                // [C8-M3] `cg` is now unlocked so its 63 ring slots apply cleanly,
                // while `cg_dst`'s contended slot keeps `PENDING_PSI_STATE_COUNT == 1`.
                // `cg.flush_active_io_psi_softirq_only` must fail closed without advancing
                // `last_update_ns` past `cg`'s unsettled overflow summary!
                assert!(!drain_pending_psi_state_events(false));
                assert_eq!(PENDING_PSI_STATE_COUNT.load(Ordering::Acquire), 1);
                assert!(cg.psi_overflow_pending.load(Ordering::Acquire));
                assert!(
                    !cg.flush_active_io_psi_softirq_only(t_ov + 95_000_000),
                    "softirq flush must not advance last_update_ns past unsettled per-node overflow"
                );
            }
            assert!(drain_pending_psi_state_events(true));
            assert_eq!(
                PENDING_PSI_STATE_COUNT.load(Ordering::Acquire),
                0,
                "4-state deferred PSI ring must drain cleanly to 0 pending slots"
            );
            // Settle `cg`'s overflow summary now that global ring is drained:
            assert!(cg.flush_active_io_psi_softirq_only(t_ov + 95_000_000));
            assert!(
                !cg.psi_overflow_pending.load(Ordering::Acquire),
                "per-node coalesced overflow summary must drain cleanly"
            );
            cg.end_task_io_psi_stall_at(Some(pid_a as u64), t_ov + 100_000_000);
            let snap_after_ov = cg.psi_snapshot(PsiResource::Io);
            assert_eq!(
                snap_after_ov.some_total_us - snap_before_ov.some_total_us,
                100_000,
                "overflowing 80 alternating transitions must preserve exact 100ms some total"
            );
            assert_eq!(
                snap_after_ov.full_total_us - snap_before_ov.full_total_us,
                40_000,
                "overflowing 40 alternating 1ms blocked/runnable pairs must preserve exact 40ms full total"
            );

            // [C6-M3] Deleted-cgroup deferred event must retire cleanly on non-blocking drain
            // instead of looping forever on IrqPoll!
            {
                let cg_ephemeral = create_cgroup(0, CgroupControllers::IO).expect("ephemeral_cg");
                let eph_id = cg_ephemeral.id();
                drop(cg_ephemeral);
                delete_cgroup(eph_id).expect("delete ephemeral");
                enqueue_pending_psi_state_event(
                    eph_id,
                    None,
                    Some(pid_b as u64),
                    true,
                    false,
                    next_psi_state_seq(),
                    t_ov + 101_000_000,
                    false,
                );
                assert!(
                    drain_pending_psi_state_events(false),
                    "non-blocking drain must cleanly retire deferred events for deleted cgroups"
                );
                assert_eq!(PENDING_PSI_STATE_COUNT.load(Ordering::Acquire), 0);
            }

            // 3g. [A4-B1 / C5-m2 / C6-m2 / B6-M4 / C6-M5 / B6-M5 / C6-M6]
            //     Real monotonic clock (`io_throttle_now_ns()`) regression on fresh `cg_pcb`:
            //     1) Natural sleep expiry, hrtimer sleep, ptrace stop/resume, and job-control
            //        stop/resume all emit exact paired departure & arrival transitions.
            //     2) Threshold-crossing (>1ms) runnable arrival under `p_b.lock()` records the
            //        stall with ZERO synchronous WaitKey wake, and subsequent
            //        `drain_deferred_psi_notifications()` wakes the WaitKey and fires the trigger!
            {
                let cg_pcb = create_cgroup(0, CgroupControllers::IO).expect("r6_pcb_cg");
                let _ = cg.detach_task(pid_a as u64);
                let _ = cg.detach_task(pid_b as u64);
                p_a.lock().cgroup_id = cg_pcb.id();
                p_b.lock().cgroup_id = cg_pcb.id();
                cg_pcb
                    .attach_task(pid_a as u64)
                    .expect("attach a to pcb_cg");
                cg_pcb
                    .attach_task(pid_b as u64)
                    .expect("attach b to pcb_cg");

                p_b.lock().state = crate::process::ProcessState::Ready;
                let now_real = io_throttle_now_ns();
                cg_pcb.begin_task_io_psi_stall_at(Some(pid_a as u64), now_real);
                assert!(!cg_pcb.io_psi_tracker.lock().prev_is_full);

                // (i) Natural sleep deadline expiry (`clear_sleep_deadlines_locked` AFTER tick >= wake_tick):
                let tick0 = crate::get_ticks();
                {
                    let mut pb = p_b.lock();
                    pb.set_sleep_until_tick_locked(tick0.saturating_add(50), tick0);
                }
                assert!(
                    cg_pcb.io_psi_tracker.lock().prev_is_full,
                    "arming sleep_until_tick must transition cgroup to full"
                );
                {
                    let mut pb = p_b.lock();
                    // Passing `tick0 + 100 >= wake_tick` simulates natural deadline expiration!
                    pb.clear_sleep_deadlines_locked(tick0.saturating_add(100));
                }
                assert!(
                    !cg_pcb.io_psi_tracker.lock().prev_is_full,
                    "natural sleep deadline expiration must emit paired runnable arrival and clear full"
                );

                // (ii) High-resolution `set_sleep_until_ns_locked` departure + early wake:
                {
                    let mut pb = p_b.lock();
                    pb.set_sleep_until_ns_locked(now_real.saturating_add(50_000_000), tick0);
                }
                assert!(
                    cg_pcb.io_psi_tracker.lock().prev_is_full,
                    "hrtimer set_sleep_until_ns_locked must emit departure and enter full"
                );
                {
                    let mut pb = p_b.lock();
                    pb.clear_sleep_deadlines_locked(tick0);
                }
                assert!(!cg_pcb.io_psi_tracker.lock().prev_is_full);

                // (iii) Production ptrace stop (`try_mark_ptrace_stopped_locked` -> `transition_to_ptrace_stopped_locked(false)` -> `resume_ptrace_stop_locked`):
                {
                    let mut pb = p_b.lock();
                    assert!(crate::process::try_mark_ptrace_stopped_locked(&mut pb));
                    pb.transition_to_ptrace_stopped_locked(false);
                }
                assert!(
                    cg_pcb.io_psi_tracker.lock().prev_is_full,
                    "production ptrace stop publication must emit departure and enter full"
                );
                {
                    let mut pb = p_b.lock();
                    let expected_gen = pb.generation;
                    assert!(crate::process::resume_ptrace_stop_locked(
                        &mut pb,
                        pid_b,
                        expected_gen,
                    ));
                }
                assert!(
                    !cg_pcb.io_psi_tracker.lock().prev_is_full,
                    "production ptrace resume must emit arrival and clear full"
                );

                // (iv) Production job-control stop (`try_mark_job_control_stopped_locked` -> `resume_job_control_locked`):
                {
                    let mut pb = p_b.lock();
                    assert!(crate::process::try_mark_job_control_stopped_locked(&mut pb));
                }
                assert!(
                    cg_pcb.io_psi_tracker.lock().prev_is_full,
                    "production job-control SIGSTOP must emit departure and enter full"
                );
                {
                    let mut pb = p_b.lock();
                    let expected_gen = pb.generation;
                    assert!(crate::process::resume_job_control_locked(
                        &mut pb,
                        pid_b,
                        expected_gen,
                    ));
                }
                assert!(
                    !cg_pcb.io_psi_tracker.lock().prev_is_full,
                    "production job-control SIGCONT must emit arrival and clear full"
                );

                // (v) [C6-m2] Real threshold-crossing (>1ms) full interval settled inside
                //     `enter_ready_at()` while holding `p_b.lock()`: MUST NOT synchronously
                //     wake `wk_pcb`, and subsequent `drain_deferred_psi_notifications()` MUST
                //     wake `wk_pcb` and deliver the fired trigger!
                cg_pcb.end_task_io_psi_stall_at(Some(pid_a as u64), io_throttle_now_ns());
                cg_pcb.reset_io_psi_tracker_for_test();
                let open_pcb = alloc_psi_open_id().expect("open_pcb");
                cg_pcb
                    .register_psi_trigger_with_id(PsiResource::Io, open_pcb, true, 1_000, 500_000)
                    .expect("register full trigger on pcb_cg");
                let wk_pcb = crate::wait_key::WaitKey::CgroupPsi(open_pcb);
                let start_real = io_throttle_now_ns();
                p_b.lock().state = crate::process::ProcessState::Blocked;
                cg_pcb.begin_task_io_psi_stall_at(Some(pid_a as u64), start_real);
                assert!(cg_pcb.io_psi_tracker.lock().prev_is_full);
                // Snapshot BEFORE advancing the monotonic clock (since `psi_snapshot`
                // itself flushes active stalls up to `io_throttle_now_ns()`).
                let full_before = cg_pcb.psi_snapshot(PsiResource::Io).full_total_us;
                let wk_epoch_before = crate::wait_key::current_epoch(wk_pcb);
                // Advance the real monotonic clock by >=10ms (>1ms trigger threshold)
                // so `enter_ready_at()` settles a genuine threshold-crossing interval.
                let delta_ticks = (start_real / 1_000_000)
                    .saturating_sub(crate::get_ticks())
                    .saturating_add(10);
                crate::time::on_timer_tick_delta(delta_ticks);
                {
                    let mut pb = p_b.lock();
                    pb.enter_ready_at(crate::get_ticks());
                    assert_eq!(
                        crate::wait_key::current_epoch(wk_pcb),
                        wk_epoch_before,
                        "threshold-crossing runnable arrival under PCB lock must NEVER synchronously wake PSI WaitKeys"
                    );
                }
                let full_after = cg_pcb.psi_snapshot(PsiResource::Io).full_total_us;
                assert!(
                    full_after.saturating_sub(full_before) >= 10_000,
                    "enter_ready_at must have actually recorded the >=10ms (>1ms threshold) full stall"
                );
                drain_deferred_psi_notifications();
                assert!(
                    crate::wait_key::current_epoch(wk_pcb) > wk_epoch_before,
                    "drain_deferred_psi_notifications must deliver the deferred WaitKey wake after PCB unlock"
                );
                assert!(
                    cg_pcb.poll_psi_trigger(PsiResource::Io, open_pcb, true),
                    "deferred drain must mark the crossed PSI trigger pending"
                );

                cg_pcb.end_task_io_psi_stall_at(Some(pid_a as u64), io_throttle_now_ns());
                let _ = cg_pcb.detach_task(pid_a as u64);
                let _ = cg_pcb.detach_task(pid_b as u64);
                p_a.lock().cgroup_id = cg.id();
                p_b.lock().cgroup_id = cg.id();
                cg.attach_task(pid_a as u64).expect("reattach a");
                cg.attach_task(pid_b as u64).expect("reattach b");
                let pcb_cg_id = cg_pcb.id();
                drop(cg_pcb);
                delete_cgroup(pcb_cg_id).expect("delete pcb_cg");
            }

            // 3h. [B4-M8] Deleting `cg` MUST notify surviving `WaitKey::CgroupPsi(open_id)`!
            let epoch_before = crate::wait_key::current_epoch(wk);
            let _ = cg.detach_task(pid_a as u64);
            let _ = cg.detach_task(pid_b as u64);
            drop(p_a);
            drop(p_b);
            let cg_id = cg.id();
            drop(cg);
            delete_cgroup(cg_id).expect("delete monitored cgroup");
            assert!(
                crate::wait_key::current_epoch(wk) > epoch_before,
                "deleting a cgroup must notify surviving PSI monitor WaitKeys"
            );
        }

        // 4. [A5-M2 / C5-M1] Failed multi-field `io.max` device update under write-side
        //    waiter reservation OOM must NOT partially mutate the existing read limit!
        //    Uses device-scoped fault injection (instead of depleting the global `mm`
        //    heap pool) so parallel `unix_socket`/`user_namespace` tests never see ENOMEM.
        {
            struct FailWriteReserveGuard;
            impl Drop for FailWriteReserveGuard {
                fn drop(&mut self) {
                    TEST_FAIL_IO_MAX_WRITE_RESERVE_DEV.store(0, Ordering::Release);
                }
            }
            let cg = create_cgroup(0, CgroupControllers::IO).expect("r5_txn_io_max");
            let dev = IoDeviceKey::new(8, 16);
            let neighbor_dev = IoDeviceKey::new(8, 17);
            cg.set_io_max_device_limit(dev, Some(Some(4096)), None, None, None)
                .expect("initial rbps=4096");
            TEST_FAIL_IO_MAX_WRITE_RESERVE_DEV.store(
                ((dev.major as u64) << 32) | (dev.minor as u64),
                Ordering::Release,
            );
            let _fault_guard = FailWriteReserveGuard;
            // [C8-m2] Neighboring minor 8:17 must NOT alias fault injected on 8:16!
            cg.set_io_max_device_limit(neighbor_dev, Some(Some(2048)), None, None, None)
                .expect("initial neighbor rbps");
            cg.set_io_max_device_limit(neighbor_dev, None, Some(Some(2048)), None, None)
                .expect("neighbor minor 8:17 must NOT be aliased by fault injected on 8:16");
            let res = cg.set_io_max_device_limit(dev, Some(None), Some(Some(8192)), None, None);
            assert_eq!(
                res,
                Err(CgroupError::OutOfMemory),
                "injected write-side waiter reservation OOM must fail transactionally"
            );
            drop(_fault_guard);
            let rules = cg.io_max_device_rules();
            let rule = rules
                .iter()
                .flatten()
                .find(|r| r.dev == dev)
                .expect("failed multi-field io.max update must preserve existing device rule");
            assert_eq!(
                rule.rbps,
                Some(4096),
                "failed write-side update must NOT clear existing rbps=4096"
            );
            assert_eq!(rule.wbps, None);
            let _ = delete_cgroup(cg.id());
        }

        // 5. [A4-m7 / A4-M9] Frame-ID-isolated `PreAdmittedIoScopeGuard`:
        //    out-of-order outer drop must NOT clobber inner frame, and
        //    `note_pre_admitted_io_unthrottled()` marks only the active inner frame.
        {
            let dev_outer = IoDeviceKey::new(8, 16);
            let dev_inner = IoDeviceKey::new(8, 32);
            let g_outer = PreAdmittedIoScopeGuard::try_enter_for_device(dev_outer).expect("outer");
            let g_inner = PreAdmittedIoScopeGuard::try_enter_for_device(dev_inner).expect("inner");
            drop(g_outer); // Out-of-order drop!
            assert!(
                has_pre_admitted_io_scope_for_device(dev_inner),
                "out-of-order outer drop must leave inner frame intact"
            );
            assert!(!g_inner.was_mismatched());
            note_pre_admitted_io_unthrottled();
            assert!(
                g_inner.was_mismatched(),
                "unthrottled backing transition must mark active device-scoped frame mismatched"
            );
            drop(g_inner);
            assert!(!has_pre_admitted_io_scope());
        }
    }
}

#[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
mod cgroup_kill_race_tests {
    extern crate std;

    use super::*;
    use crate::process::child_creation_test_support::Fixture;
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{mpsc, Arc as StdArc, Barrier};
    use std::thread;
    use std::time::Duration;

    /// RAII guard that detaches EVERY tracked test task and deletes test
    /// cgroups in reverse order so assertion failures never pollute
    /// `CGROUP_REGISTRY`.
    struct TestCgroupScope {
        attached: alloc::vec::Vec<(CgroupId, TaskId)>,
        cgroups: alloc::vec::Vec<CgroupId>,
    }

    impl TestCgroupScope {
        fn new() -> Self {
            Self {
                attached: alloc::vec::Vec::new(),
                cgroups: alloc::vec::Vec::new(),
            }
        }

        fn create(&mut self, parent_id: CgroupId) -> CgroupArc {
            let cg = create_cgroup(parent_id, CgroupControllers::PIDS).expect("create test cgroup");
            self.cgroups.push(cg.id());
            cg
        }

        fn track_attach(&mut self, cg_id: CgroupId, tid: TaskId) {
            self.attached.push((cg_id, tid));
        }

        fn detach_now(&mut self, cg_id: CgroupId, tid: TaskId) {
            detach_task_by_id(cg_id, tid);
            self.attached.retain(|&pair| pair != (cg_id, tid));
        }

        fn untrack_cgroup(&mut self, cg_id: CgroupId) {
            self.cgroups.retain(|&id| id != cg_id);
        }
    }

    impl Drop for TestCgroupScope {
        fn drop(&mut self) {
            for &(cg_id, tid) in self.attached.iter().rev() {
                detach_task_by_id(cg_id, tid);
            }
            for &cg_id in self.cgroups.iter().rev() {
                let _ = delete_cgroup(cg_id);
            }
        }
    }

    /// Per-worker RAII guard ensuring synthetic tasks attached by a worker
    /// thread are always detached even if a test assertion panics.
    struct WorkerTaskGuard {
        tasks: alloc::vec::Vec<(CgroupId, TaskId)>,
    }

    impl WorkerTaskGuard {
        fn new() -> Self {
            Self {
                tasks: alloc::vec::Vec::new(),
            }
        }

        fn push(&mut self, cg_id: CgroupId, tid: TaskId) {
            self.tasks.push((cg_id, tid));
        }
    }

    impl Drop for WorkerTaskGuard {
        fn drop(&mut self) {
            for &(cg_id, tid) in self.tasks.iter().rev() {
                detach_task_by_id(cg_id, tid);
            }
        }
    }

    #[test]
    fn cgroup_kill_subtree_races_with_fork_window_and_signals_provisioning_child() {
        let _hosted_lock = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        init();

        let mut scope = TestCgroupScope::new();
        let parent_cg = scope.create(0);
        let child_cg = scope.create(parent_cg.id());
        let other_cg = scope.create(0);

        // Case 1: Production `try_attach_once_against_kill_with_hook` (shared
        // by both fork.rs and syscall/proc.rs) detects an overlapping ancestor
        // `kill_subtree()` between snapshot and attach, detaches the child, and
        // returns `NeedWaitAndRetry`.
        let seq_before = parent_cg.kill_seq();
        let overlap_step =
            try_attach_once_against_kill_with_hook(child_cg.id(), 90_001, true, || {
                parent_cg.kill_subtree().expect("ancestor kill_subtree");
            })
            .expect("overlap returns NeedWaitAndRetry");
        assert_eq!(overlap_step, KillSafeAttachStep::NeedWaitAndRetry);
        assert_eq!(parent_cg.kill_seq(), seq_before + 1);
        assert_eq!(parent_cg.active_kills(), 0);
        assert_eq!(child_cg.active_kills(), 0);
        assert_eq!(
            child_cg.task_count(),
            0,
            "production helper must detach child on [snapshot, attach] overlap"
        );

        // Production helper returns ParentKilled (mapped to EINTR) when parent
        // already has pending_kill set.
        assert_eq!(
            attach_task_serialized_against_kill(child_cg.id(), 90_004, false, || true),
            Err(KillSafeAttachError::ParentKilled)
        );
        assert_eq!(child_cg.task_count(), 0);

        // Case 2: Fresh clone AFTER kill completes succeeds cleanly via the
        // production serialized attach helper.
        attach_task_serialized_against_kill(child_cg.id(), 90_005, true, || false)
            .expect("post-kill strict attach succeeds");
        scope.track_attach(child_cg.id(), 90_005);
        assert!(child_cg.has_task(90_005));
        scope.detach_now(child_cg.id(), 90_005);

        // Case 3: Tentative active kill (e.g. before OOM abort) triggers
        // pre-commit detection, rejects migrations in/out, catches newly
        // mkdir'd descendants, and deterministically exercises the production
        // `wait_for_active_kills_to_drain` handshake until OOM abort clears.
        let pre_oom_token = snapshot_kill_state(child_cg.id());
        parent_cg
            .active_kills
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_add(1))
            .expect("increment active_kills");
        assert!(kill_state_triggered(child_cg.id(), pre_oom_token));
        assert!(
            !kill_committed_since(child_cg.id(), pre_oom_token),
            "tentative active kill without committed kill_seq must not trigger post-commit SIGKILL"
        );
        let late_descendant = scope.create(parent_cg.id());
        let late_token = snapshot_kill_state(late_descendant.id());
        assert!(
            late_token.is_active() && kill_state_triggered(late_descendant.id(), late_token),
            "newly created descendant under active ancestor kill must be gated"
        );
        // Migrations both into and out of an actively killed subtree return Busy.
        child_cg.attach_task(90_002).expect("seed source task");
        scope.track_attach(child_cg.id(), 90_002);
        assert_eq!(
            migrate_task(90_002, child_cg.id(), other_cg.id()),
            Err(CgroupError::Busy)
        );
        assert!(child_cg.has_task(90_002));
        other_cg.attach_task(90_003).expect("seed external task");
        scope.track_attach(other_cg.id(), 90_003);
        assert_eq!(
            migrate_task(90_003, other_cg.id(), late_descendant.id()),
            Err(CgroupError::Busy)
        );
        assert!(other_cg.has_task(90_003));

        // Deterministic channel handshake: only decrement `active_kills` AFTER
        // `wait_for_active_kills_to_drain_with_hook` actually observes the
        // tentative active kill and signals `wait_entered_tx`.
        let (wait_entered_tx, wait_entered_rx) = mpsc::channel::<()>();
        let wait_observed = StdArc::new(AtomicBool::new(false));
        let wait_observed_hook = StdArc::clone(&wait_observed);
        let parent_for_abort = parent_cg.clone();
        let abort_handle = thread::spawn(move || {
            let received = wait_entered_rx.recv_timeout(Duration::from_secs(5)).is_ok();
            parent_for_abort.active_kills.fetch_sub(1, Ordering::SeqCst);
            received
        });
        let attach_res = attach_task_serialized_against_kill_with_hooks(
            child_cg.id(),
            90_006,
            true,
            || false,
            || {},
            || {
                wait_observed_hook.store(true, Ordering::Release);
                let _ = wait_entered_tx.send(());
            },
        );
        let saw_handshake = abort_handle.join().expect("join OOM-abort helper");
        assert!(
            wait_observed.load(Ordering::Acquire) && saw_handshake,
            "production wait path must deterministically enter active-kill wait before OOM abort clears"
        );
        attach_res.expect("CLONE_INTO_CGROUP must succeed once tentative OOM-aborted kill clears");
        scope.track_attach(child_cg.id(), 90_006);
        assert!(!kill_state_triggered(child_cg.id(), pre_oom_token));
        assert!(!kill_committed_since(child_cg.id(), pre_oom_token));
        scope.detach_now(child_cg.id(), 90_006);
        scope.detach_now(child_cg.id(), 90_002);
        scope.detach_now(other_cg.id(), 90_003);
        delete_cgroup(late_descendant.id()).expect("delete late_descendant");
        scope.untrack_cgroup(late_descendant.id());
        let missing_token = snapshot_kill_state(late_descendant.id());
        assert!(
            missing_token.is_missing() && !missing_token.is_active(),
            "deleted target cgroup must report target_missing (for CLONE_INTO_CGROUP ENOENT), not active kill"
        );
        assert_eq!(
            attach_task_serialized_against_kill(late_descendant.id(), 90_007, true, || false),
            Err(KillSafeAttachError::CgroupNotFound)
        );

        // Case 4: A `Provisioning` child attached via the production serialized
        // attach helper before `proc.cgroup_id` is set MUST be signaled
        // atomically via `node.processes` without premature `Ready` transition.
        {
            let fixture = Fixture::new();
            let (parent_pid, child_pid) = fixture.pids();
            {
                let mut p = fixture.parent.lock();
                p.set_cgroup_id(child_cg.id());
                p.state = crate::process::ProcessState::Ready;
            }
            {
                let mut c = fixture.child.lock();
                c.state = crate::process::ProcessState::Provisioning;
                c.set_cgroup_id(0);
            }
            attach_task_serialized_against_kill(child_cg.id(), parent_pid as u64, false, || false)
                .expect("attach parent");
            scope.track_attach(child_cg.id(), parent_pid as u64);
            attach_task_serialized_against_kill(child_cg.id(), child_pid as u64, false, || false)
                .expect("attach provisioning child");
            scope.track_attach(child_cg.id(), child_pid as u64);

            let killed = parent_cg
                .kill_subtree()
                .expect("kill_subtree signals provisioning child");
            assert_eq!(killed, 2);
            assert!(fixture.parent.lock().pending_kill.load(Ordering::Acquire));
            assert!(
                fixture.child.lock().pending_kill.load(Ordering::Acquire),
                "Provisioning child in node.processes must receive pending_kill even before cgroup_id is set"
            );
            assert_eq!(
                fixture.child.lock().state,
                crate::process::ProcessState::Provisioning
            );

            // Also verify pinned-group rollback wakeup wakes a single-threaded
            // waiter whose `child_waiters == 0` (regression for Angle A/B #2).
            let group = Arc::clone(&fixture.parent.lock().thread_group);
            {
                let mut p = fixture.parent.lock();
                p.state = crate::process::ProcessState::Blocked;
                p.waiting_child = Some(child_pid);
            }
            crate::process::wake_thread_group_for_restored_wait_event(&group, child_pid);
            assert_eq!(
                fixture.parent.lock().state,
                crate::process::ProcessState::Ready,
                "single-threaded waiter with child_waiters == 0 must be woken on child rollback"
            );

            scope.detach_now(child_cg.id(), child_pid as u64);
            scope.detach_now(child_cg.id(), parent_pid as u64);
        }

        // Case 5: A task attached to an unrelated cgroup is untouched by
        // `parent_cg.kill_subtree()`.
        {
            let fixture = Fixture::new();
            let (other_pid, _) = fixture.pids();
            fixture.parent.lock().set_cgroup_id(other_cg.id());
            other_cg
                .attach_task(other_pid as u64)
                .expect("attach other");
            scope.track_attach(other_cg.id(), other_pid as u64);
            parent_cg.kill_subtree().expect("kill unrelated subtree");
            assert!(
                !fixture.parent.lock().pending_kill.load(Ordering::Acquire),
                "unrelated cgroup task must not be signaled"
            );
            scope.detach_now(other_cg.id(), other_pid as u64);
        }
    }

    #[test]
    fn cgroup_kill_subtree_concurrent_fork_attach_stress() {
        let _hosted_lock = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        init();

        let mut scope = TestCgroupScope::new();
        let parent_cg = scope.create(0);
        let child_cg = scope.create(parent_cg.id());
        let child_id = child_cg.id();

        // Phase 1 (Deterministic production-helper overlap with real registered PCBs):
        // Uses bounded channels carrying `Result` values so no error or panic
        // can ever strand a counterpart thread.
        {
            let fixture = Fixture::new();
            let (parent_pid, child_pid) = fixture.pids();
            {
                let mut p = fixture.parent.lock();
                p.set_cgroup_id(child_id);
                p.state = crate::process::ProcessState::Ready;
            }
            {
                let mut c = fixture.child.lock();
                c.state = crate::process::ProcessState::Provisioning;
                c.set_cgroup_id(0);
            }
            attach_task_serialized_against_kill(child_id, parent_pid as u64, false, || false)
                .expect("attach real parent");
            scope.track_attach(child_id, parent_pid as u64);

            // 1a. Force the production `try_attach_once_against_kill_with_hook`
            // path to overlap with a concurrent `kill_subtree()` on another
            // thread right between attach and verification: must detach and
            // request retry (and signal the real parent).
            let (fire_tx, fire_rx) = mpsc::channel::<()>();
            let (done_tx, done_rx) = mpsc::channel::<Result<usize, CgroupError>>();
            let killer_cg = parent_cg.clone();
            let killer = thread::spawn(move || {
                if fire_rx.recv_timeout(Duration::from_secs(5)).is_ok() {
                    let _ = done_tx.send(killer_cg.kill_subtree());
                }
            });
            let step =
                try_attach_once_against_kill_with_hook(child_id, child_pid as u64, true, || {
                    let _ = fire_tx.send(());
                    let kill_res = done_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("killer thread responded in time")
                        .expect("deterministic overlap kill succeeded");
                    assert!(kill_res >= 1);
                })
                .expect("overlap step completes");
            killer.join().expect("join deterministic killer");
            assert_eq!(step, KillSafeAttachStep::NeedWaitAndRetry);
            assert!(fixture.parent.lock().pending_kill.load(Ordering::Acquire));
            assert!(
                !child_cg.has_task(child_pid as u64),
                "production helper must detach overlapping child on rollback"
            );

            // 1b. Production `attach_task_serialized_against_kill` for a
            // surviving caller (e.g. CLONE_INTO_CGROUP): once attach completes
            // ahead of the next kill, that kill delivers SIGKILL to the real
            // Provisioning child PCB.
            fixture
                .child
                .lock()
                .pending_kill
                .store(false, Ordering::Release);
            attach_task_serialized_against_kill(child_id, child_pid as u64, true, || false)
                .expect("serialized post-kill attach succeeds");
            scope.track_attach(child_id, child_pid as u64);
            assert!(!fixture.child.lock().pending_kill.load(Ordering::Acquire));
            let killed_both = parent_cg
                .kill_subtree()
                .expect("post-attach kill signals committed child");
            assert!(killed_both >= 1);
            assert!(
                fixture.child.lock().pending_kill.load(Ordering::Acquire),
                "real Provisioning child attached via production helper must receive SIGKILL"
            );

            scope.detach_now(child_id, child_pid as u64);
            scope.detach_now(child_id, parent_pid as u64);
        }

        // Phase 2 (Deterministic production rollback + supplementary multi-thread stress):
        // Uses channel handshakes with timeouts and worker-owned RAII guards so
        // failures never deadlock or leak attached tasks.
        let stop = StdArc::new(AtomicBool::new(false));
        let start_barrier = StdArc::new(Barrier::new(5));
        let (attached_tx, attached_rx) = mpsc::channel::<Result<(), KillSafeAttachError>>();
        let (kill_done_tx, kill_done_rx) = mpsc::channel::<Result<(), CgroupError>>();
        let (committed_tx, committed_rx) = mpsc::channel::<Result<(), KillSafeAttachError>>();
        let attached_count = StdArc::new(AtomicUsize::new(0));
        let rolled_back = StdArc::new(AtomicUsize::new(0));
        let committed_count = StdArc::new(AtomicUsize::new(0));

        let mut kill_done_rx_opt = Some(kill_done_rx);
        let mut handles = alloc::vec::Vec::new();
        for worker in 0..4usize {
            let stop = StdArc::clone(&stop);
            let start_barrier = StdArc::clone(&start_barrier);
            let attached_tx = if worker == 0 {
                Some(attached_tx.clone())
            } else {
                None
            };
            let kill_done_rx = if worker == 0 {
                kill_done_rx_opt.take()
            } else {
                None
            };
            let committed_tx = if worker == 0 {
                Some(committed_tx.clone())
            } else {
                None
            };
            let attached_count = StdArc::clone(&attached_count);
            let rolled_back = StdArc::clone(&rolled_back);
            let committed_count = StdArc::clone(&committed_count);
            handles.push(thread::spawn(move || {
                let mut owned_tasks = WorkerTaskGuard::new();
                let mut attached_tx = attached_tx;
                let mut kill_done_rx = kill_done_rx;
                let mut committed_tx = committed_tx;
                start_barrier.wait();
                for iter in 0..120usize {
                    if stop.load(Ordering::Acquire) && iter > 0 {
                        break;
                    }
                    let fake_tid = 95_000u64 + (worker as u64) * 1_000 + (iter as u64);
                    let res = if worker == 0 && iter == 0 {
                        let tx = attached_tx.take();
                        let rx = kill_done_rx.take();
                        let mut signaled = false;
                        let step = try_attach_once_against_kill_with_hook(
                            child_id,
                            fake_tid,
                            true,
                            || {
                                // lint-fetch-add: allow
                                attached_count.fetch_add(1, Ordering::Relaxed);
                                signaled = true;
                                if let Some(ref tx) = tx {
                                    let _ = tx.send(Ok(()));
                                }
                                if let Some(ref rx) = rx {
                                    let _ = rx.recv_timeout(Duration::from_secs(15));
                                }
                            },
                        );
                        if !signaled {
                            if let Some(ref tx) = tx {
                                let _ = tx.send(match step {
                                    Ok(_) => Ok(()),
                                    Err(err) => Err(err),
                                });
                            }
                        }
                        // Deterministic post-rollback commit: retry via the
                        // production serialized helper right after the first
                        // kill finishes and acknowledge before the remaining
                        // 39 kills run, so `committed_count > 0` never flakes.
                        if let Some(ctx) = committed_tx.take() {
                            let commit_tid = 99_999u64;
                            let commit_res = attach_task_serialized_against_kill(
                                child_id,
                                commit_tid,
                                true,
                                || false,
                            );
                            if commit_res.is_ok() {
                                owned_tasks.push(child_id, commit_tid);
                                // lint-fetch-add: allow
                                committed_count.fetch_add(1, Ordering::Relaxed);
                            }
                            let _ = ctx.send(commit_res);
                        }
                        step
                    } else {
                        let step = try_attach_once_against_kill(child_id, fake_tid, true);
                        if step.is_ok() {
                            // lint-fetch-add: allow
                            attached_count.fetch_add(1, Ordering::Relaxed);
                        }
                        step
                    };
                    match res {
                        Ok(KillSafeAttachStep::Attached) => {
                            owned_tasks.push(child_id, fake_tid);
                            // lint-fetch-add: allow
                            committed_count.fetch_add(1, Ordering::Relaxed);
                        }
                        Ok(KillSafeAttachStep::NeedWaitAndRetry) => {
                            // lint-fetch-add: allow
                            rolled_back.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(_) => {}
                    }
                    thread::yield_now();
                }
            }));
        }
        drop(attached_tx);
        drop(committed_tx);

        start_barrier.wait();
        let worker0_ready = attached_rx
            .recv_timeout(Duration::from_secs(15))
            .expect("worker 0 signaled attach attempt");
        let kill_res = parent_cg.kill_subtree().map(|_| ());
        let _ = kill_done_tx.send(kill_res);
        worker0_ready.expect("worker 0 first attach succeeded");
        kill_res.expect("deterministic barrier kill_subtree");
        committed_rx
            .recv_timeout(Duration::from_secs(15))
            .expect("worker 0 signaled deterministic post-kill commit")
            .expect("worker 0 deterministic post-kill commit succeeded");

        let mut kill_calls = 1u64;
        for _ in 0..39 {
            parent_cg.kill_subtree().expect("stress kill_subtree");
            kill_calls += 1;
            thread::yield_now();
        }
        stop.store(true, Ordering::Release);
        for h in handles {
            h.join().expect("join fork-attach worker");
        }

        assert!(
            attached_count.load(Ordering::Acquire) > 0,
            "workers must exercise real attachments during concurrent kills"
        );
        assert!(
            rolled_back.load(Ordering::Acquire) > 0,
            "deterministic overlap must exercise at least one production attach rollback"
        );
        assert!(
            committed_count.load(Ordering::Acquire) > 0,
            "workers must also exercise successful production commits"
        );
        assert!(
            parent_cg.kill_seq() >= kill_calls,
            "origin kill_seq must advance monotonically on every kill_subtree"
        );
        assert_eq!(
            parent_cg.active_kills(),
            0,
            "active_kills must return to 0 after all kills complete"
        );
        assert_eq!(child_cg.active_kills(), 0);
        assert_eq!(child_cg.task_count(), 0);
        assert_eq!(child_cg.stats.pids_current.load(Ordering::Acquire), 0);
        assert_eq!(parent_cg.stats.pids_current.load(Ordering::Acquire), 0);
    }
}
