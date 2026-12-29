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
    sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering},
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

/// Lock-free stall accumulator + lazily updated 2-second EWMA for one PSI resource.
#[derive(Debug)]
pub struct PsiResourceState {
    some_total_ns: AtomicU64,
    full_total_ns: AtomicU64,
    ewma: Mutex<PsiEwmaState>,
}

impl PsiResourceState {
    pub const fn new() -> Self {
        Self {
            some_total_ns: AtomicU64::new(0),
            full_total_ns: AtomicU64::new(0),
            ewma: Mutex::new(PsiEwmaState::new()),
        }
    }

    /// Record stall durations (in nanoseconds). Lock-free and IRQ-safe.
    #[inline]
    pub fn record_stall(&self, some_ns: u64, full_ns: u64) {
        if some_ns != 0 {
            self.some_total_ns.fetch_add(some_ns, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
        }
        if full_ns != 0 {
            self.full_total_ns.fetch_add(full_ns, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
        }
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
/// Global committed generation counter for hierarchical `cpu.weight` changes.
///
/// Only advances AFTER every affected subtree cgroup's transition record and
/// publication timestamp have been published into lock-free per-cgroup storage,
/// so IRQ/owner readers seeing `committed_gen` are mathematically guaranteed
/// that all transitions `<= committed_gen` are visible without partial windows
/// (A7-MAJOR-01 / B7-01 / C7-M1).
static CGROUP_WEIGHT_COMMITTED_GEN: AtomicU64 = AtomicU64::new(1);
/// Generation for which Phase-2 `CgroupNode::last_weight_pub_mono_ns` updates
/// have completed across the entire affected subtree (`B23-03 / C23-M2`).
static CGROUP_WEIGHT_PHASE2_DONE_GEN: AtomicU64 = AtomicU64::new(1);

/// In-progress publication generation counter (equals `CGROUP_WEIGHT_COMMITTED_GEN`
/// when quiescent, or `committed_gen + 1` while `CPU_WEIGHT_PUBLISH_LOCK` is
/// mid-publication before the atomic commit point).
///
/// Used to invalidate `CGROUP_WEIGHT_SCALE_CACHE` immediately upon mutating
/// `cpu_weight_atomic` and to prevent `refresh_eevdf_weight()` from observing
/// uncommitted weights or prematurely advancing `weight_gen`.
static CGROUP_WEIGHT_PUBLISHING_GEN: AtomicU64 = AtomicU64::new(1);

/// Non-zero (`== published_gen`) during the commit-stage window AFTER Phase 1
/// has populated every affected subtree cgroup's transition slot and BEFORE
/// `CGROUP_WEIGHT_COMMITTED_GEN` advances to `published_gen` (A8-MAJOR-01 /
/// B8-01 / C8-M3).
static CGROUP_WEIGHT_COMMIT_STAGE: AtomicU64 = AtomicU64::new(0);
/// Monotonic sequence identifying each weight publication attempt (never
/// reused on abort, preventing ABA if a generation number is reused after an
/// unwind rollback — A10-MAJOR-02 / B10-04 / C10-M2).
static CGROUP_WEIGHT_PUB_SEQ: AtomicU64 = AtomicU64::new(0);
/// Non-zero (`== pub_seq`) while the commit-stage publication is in flight
/// (`0` when quiescent or after commit/abort).
static CGROUP_WEIGHT_ACTIVE_PUB_SEQ: AtomicU64 = AtomicU64::new(0);

#[inline(always)]
fn without_irqs_cgroup<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        x86_64::instructions::interrupts::without_interrupts(f)
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        f()
    }
}

/// Cgroup ID whose `cpu_weight_atomic` is currently being published (0 when
/// quiescent), paired with `PUBLISHING_ROOT_PREV_WEIGHT` so concurrent readers
/// of `try_effective_committed_cpu_weight_scale` reconstruct the exact
/// committed scale for every cgroup even mid-publication (A8-MAJOR-02 / B8-03 /
/// C8-M2).
static PUBLISHING_ROOT_CGROUP_ID: AtomicU64 = AtomicU64::new(0);
static PUBLISHING_ROOT_PREV_WEIGHT: AtomicU64 = AtomicU64::new(100);

/// Set while `ROOT_CGROUP` is transitioning to a finite `cpu.max` limit so
/// lock-free per-hierarchy quota probes fail closed (B8-04).
static ROOT_QUOTA_ACTIVATING: AtomicBool = AtomicBool::new(false);
/// Set if per-cgroup `quota_active` slot allocation ever overflows so lock-free
/// per-hierarchy quota probes fail closed (B8-04).
static QUOTA_ACTIVE_OVERFLOW: AtomicBool = AtomicBool::new(false);

/// Process-context lock serializing live `cpu.weight` publications, subtree
/// reconciliation sweeps, and deleted-cgroup history slot retirement so
/// publication generations, per-cgroup transition history, and PCB updates
/// always commit in strict monotonic order (A6-MAJOR-01 / A7-MAJOR-01 /
/// B6-03 / B7-01 / C6-M3 / C7-M1). NEVER acquired from IRQ context, under any
/// PCB lock, or while holding `CGROUP_REGISTRY`.
static CPU_WEIGHT_PUBLISH_LOCK: Mutex<()> = Mutex::new(());

/// Per-generation publication timestamp table (256-entry ring keyed by
/// `gen & 255`). Written right before `CGROUP_WEIGHT_COMMITTED_GEN` advances
/// so an entire up-to-4096-cgroup subtree publication commits its timestamp
/// atomically in one `Release` store (A7-MAJOR-01 / B7-01 / C7-M1).
const WEIGHT_GEN_PUB_MONO_CAP: usize = 256;

struct WeightGenPubMonoSlot {
    seq: AtomicU64,
    /// Dedicated staging fields written ONLY while `committed == false` and
    /// cleared on abort or commit — NEVER overwriting committed `gen`,
    /// `prev_gen`, or `prev2_gen` before commit (`A27-3 / B27-05`).
    staged_gen: AtomicU64,
    staged_pub_mono_ns: AtomicU64,
    staged_pub_seq: AtomicU64,
    /// Primary committed publication timestamp at `gen & 255`.
    gen: AtomicU64,
    pub_mono_ns: AtomicU64,
    pub_seq: AtomicU64,
    /// First committed shadow (`G + 256` displaced by `G + 512`).
    prev_gen: AtomicU64,
    prev_pub_mono_ns: AtomicU64,
    prev_pub_seq: AtomicU64,
    /// Second committed shadow (`G` displaced by `G + 512`, retained across
    /// commit until `G + 768` commits — `A25-6`).
    prev2_gen: AtomicU64,
    prev2_pub_mono_ns: AtomicU64,
    prev2_pub_seq: AtomicU64,
}

impl WeightGenPubMonoSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            staged_gen: AtomicU64::new(0),
            staged_pub_mono_ns: AtomicU64::new(0),
            staged_pub_seq: AtomicU64::new(0),
            gen: AtomicU64::new(0),
            pub_mono_ns: AtomicU64::new(0),
            pub_seq: AtomicU64::new(0),
            prev_gen: AtomicU64::new(0),
            prev_pub_mono_ns: AtomicU64::new(0),
            prev_pub_seq: AtomicU64::new(0),
            prev2_gen: AtomicU64::new(0),
            prev2_pub_mono_ns: AtomicU64::new(0),
            prev2_pub_seq: AtomicU64::new(0),
        }
    }
}

static WEIGHT_GEN_PUB_MONO: [WeightGenPubMonoSlot; WEIGHT_GEN_PUB_MONO_CAP] =
    [const { WeightGenPubMonoSlot::new() }; WEIGHT_GEN_PUB_MONO_CAP];

/// Active publisher execution-context token (`0` when no `sample_clock()`
/// critical section is running) so remote CPUs/threads can safely spin-wait on
/// `staged_pub_info` when all 256 pre-sample reserve nodes are exhausted without
/// ever deadlocking same-thread hosted test hooks (`A27-1 / B27-01 / C27-M1`).
static CGROUP_WEIGHT_SAMPLE_OWNER: AtomicU64 = AtomicU64::new(0);

/// Active publisher execution-context token armed across the ENTIRE staged
/// publication window (from setting `CGROUP_WEIGHT_COMMIT_STAGE` until commit
/// or rollback clears it), so neither post-sample hooks nor IRQs on the
/// publishing CPU can spin waiting for a publication that requires this same
/// execution context to resume (`A-01 / B29-01`).
static CGROUP_WEIGHT_PUB_OWNER: AtomicU64 = AtomicU64::new(0);

#[inline]
fn current_weight_sample_owner_token() -> u64 {
    #[cfg(any(test, all(feature = "host_harness", not(target_os = "none"))))]
    {
        extern crate std;
        static NEXT_TID: AtomicU64 = AtomicU64::new(1);
        std::thread_local! {
            static MY_TID: u64 = NEXT_TID
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| cur.checked_add(1))
                .expect("hosted thread id counter overflow");
        }
        MY_TID.with(|&id| id)
    }
    #[cfg(not(any(test, all(feature = "host_harness", not(target_os = "none")))))]
    {
        (crate::current_cpu_id() as u64).saturating_add(1)
    }
}

/// Returns `true` iff the current CPU (or hosted test thread) is itself inside
/// the publisher's IRQ-disabled `sample_clock()` critical section. Always
/// `false` for all production bare-metal SMP callers (`A27-1 / B27-01 / C27-M1`).
#[inline]
pub fn is_weight_sample_owner_on_current_exec() -> bool {
    let owner = CGROUP_WEIGHT_SAMPLE_OWNER.load(Ordering::Acquire);
    owner != 0 && owner == current_weight_sample_owner_token()
}

/// Returns `true` iff the current CPU (or hosted test thread) owns the active
/// `CGROUP_WEIGHT_COMMIT_STAGE` publication (`A-01 / B29-01`).
#[inline]
pub fn is_weight_pub_owner_on_current_exec() -> bool {
    let owner = CGROUP_WEIGHT_PUB_OWNER.load(Ordering::Acquire);
    owner != 0 && owner == current_weight_sample_owner_token()
}

#[cfg(test)]
mod test_odd_seq_tracker {
    extern crate std;
    use core::cell::Cell;

    std::thread_local! {
        static DEPTH: Cell<u32> = const { Cell::new(0) };
    }

    pub(super) struct Guard;

    impl Guard {
        #[inline]
        pub(super) fn enter() -> Self {
            DEPTH.with(|d| d.set(d.get().saturating_add(1)));
            Self
        }
    }

    impl Drop for Guard {
        #[inline]
        fn drop(&mut self) {
            DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        }
    }

    #[inline]
    pub(super) fn is_held() -> bool {
        DEPTH.with(|d| d.get() > 0)
    }
}

/// Returns `true` iff the current test thread artificially holds a synthetic
/// odd-seqlock test injector (`with_weight_gen_pub_mono_odd_seq` /
/// `with_weight_hist_index_odd_seq`), preventing same-thread self-deadlock on
/// active-stage contention retries while bare-metal production always retries
/// deterministically (`B-01`).
#[inline]
pub fn is_test_artificial_odd_seq_held_on_current_thread() -> bool {
    #[cfg(test)]
    {
        test_odd_seq_tracker::is_held()
    }
    #[cfg(not(test))]
    {
        false
    }
}

#[derive(Clone, Copy)]
struct ArchivedWeightTransition {
    cgroup_id: u64,
    gen: u64,
    pub_mono_ns: u64,
    new_scale: u32,
    pub_mono_valid: u8,
}

const HIST_ARCHIVE_CHUNK_CAP: usize = 32;
const PUB_MONO_ARCHIVE_CHUNK_CAP: usize = 16;

#[cfg(any(test, feature = "host_harness"))]
pub fn active_cpu_quota_count_for_test() -> u32 {
    ACTIVE_CPU_QUOTA_COUNT.load(Ordering::Acquire)
}

#[cfg(test)]
mod test_quota_delta_tracker {
    extern crate std;
    use core::cell::Cell;

    std::thread_local! {
        static DELTA: Cell<isize> = const { Cell::new(0) };
    }

    #[inline]
    pub(super) fn add(d: isize) {
        DELTA.with(|c| c.set(c.get().wrapping_add(d)));
    }

    #[inline]
    pub(super) fn get() -> isize {
        DELTA.with(|c| c.get())
    }
}

/// Thread-local net delta applied to `ACTIVE_CPU_QUOTA_COUNT` by the calling
/// thread (`C33-m2`), immune to unrelated parallel test threads.
#[cfg(test)]
pub fn thread_local_active_cpu_quota_delta_for_test() -> isize {
    test_quota_delta_tracker::get()
}

#[cfg(test)]
mod test_weight_archive_oom {
    extern crate std;
    use core::cell::Cell;

    std::thread_local! {
        static FAIL_ALLOC: Cell<bool> = const { Cell::new(false) };
    }

    pub(super) fn with_oom<R>(f: impl FnOnce() -> R) -> R {
        struct Guard(bool);
        impl Drop for Guard {
            fn drop(&mut self) {
                FAIL_ALLOC.with(|c| c.set(self.0));
            }
        }
        let prev = FAIL_ALLOC.with(|c| {
            let p = c.get();
            c.set(true);
            p
        });
        let _g = Guard(prev);
        f()
    }

    #[inline]
    pub(super) fn is_oom() -> bool {
        FAIL_ALLOC.with(|c| c.get())
    }
}

#[cfg(all(not(test), feature = "host_harness"))]
static TEST_FAIL_WEIGHT_ARCHIVE_ALLOC: AtomicBool = AtomicBool::new(false);

/// Hosted/test deterministic OOM injection helper for weight archive
/// pre-reservation rollback tests (`C31-M4 / C32-M6`, thread-local under
/// `#[cfg(test)]` for parallel test isolation).
#[cfg(any(test, feature = "host_harness"))]
pub fn with_weight_archive_alloc_oom<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(test)]
    {
        test_weight_archive_oom::with_oom(f)
    }
    #[cfg(not(test))]
    {
        struct Guard(bool);
        impl Drop for Guard {
            fn drop(&mut self) {
                TEST_FAIL_WEIGHT_ARCHIVE_ALLOC.store(self.0, Ordering::Release);
            }
        }
        let prev = TEST_FAIL_WEIGHT_ARCHIVE_ALLOC.swap(true, Ordering::AcqRel);
        let _g = Guard(prev);
        f()
    }
}

#[inline]
fn check_weight_archive_alloc_allowed() -> Result<(), CgroupError> {
    #[cfg(test)]
    if test_weight_archive_oom::is_oom() {
        return Err(CgroupError::OutOfMemory);
    }
    #[cfg(all(not(test), feature = "host_harness"))]
    if TEST_FAIL_WEIGHT_ARCHIVE_ALLOC.load(Ordering::Acquire) {
        return Err(CgroupError::OutOfMemory);
    }
    Ok(())
}

/// Process-context lock serializing all archive pre-reservation, directory
/// rebuilds, and stale-epoch reclamation (IRQs ENABLED; NEVER acquired on
/// scheduler/IRQ read paths — `A31-04 / B31-02 / B31-03 / A31-12 / B31-14`).
static WEIGHT_ARCHIVE_PROVISION_LOCK: Mutex<()> = Mutex::new(());

/// Packed atomic archive lifecycle state (`B32-06`):
/// - bits `0..16`  : active reservation pin count (`u16`)
/// - bit  `16`     : nonempty flag (`0` or `1`)
/// - bits `17..40` : monotonic write/pin sequence (`23` bits, bumped on every
///   reservation acquire and unresolved-pending transition so a delayed
///   invalidator can NEVER ABA-match a newer reservation)
/// - bits `40..64` : logical archive epoch (`24` bits, `>= 1`)
static WEIGHT_ARCHIVE_STATE: AtomicU64 = AtomicU64::new(1u64 << 40);
static WEIGHT_HIST_MAX_ARCHIVED_GEN_ATOMIC: AtomicU64 = AtomicU64::new(0);

/// Count of live cgroups with an active write-once regressed-clock future
/// clamp (`future_clamp_prev_scale != 0`). While non-zero, evicted transitions
/// of clamped cgroups are retained in `WEIGHT_HIST_EVICTED_ARCHIVE` so lagging
/// off-CPU tasks and fresh migrations preserve exact timestamp-aware pricing
/// across arbitrary historical rollover (`A37-01 / B37-01`).
static FUTURE_CLAMP_CGROUP_COUNT: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

const ARCHIVE_PIN_MASK: u64 = 0xFFFF;
const ARCHIVE_NONEMPTY_BIT: u64 = 1u64 << 16;
const ARCHIVE_WSEQ_SHIFT: u32 = 17;
const ARCHIVE_WSEQ_MASK: u64 = (1u64 << 23) - 1;
const ARCHIVE_EPOCH_SHIFT: u32 = 40;
const ARCHIVE_EPOCH_MASK: u64 = (1u64 << 24) - 1;

#[inline]
const fn archive_state_pin(s: u64) -> u16 {
    (s & ARCHIVE_PIN_MASK) as u16
}

#[inline]
const fn archive_state_nonempty(s: u64) -> bool {
    (s & ARCHIVE_NONEMPTY_BIT) != 0
}

#[inline]
const fn archive_state_wseq(s: u64) -> u64 {
    (s >> ARCHIVE_WSEQ_SHIFT) & ARCHIVE_WSEQ_MASK
}

#[inline]
const fn archive_state_epoch(s: u64) -> u64 {
    (s >> ARCHIVE_EPOCH_SHIFT) & ARCHIVE_EPOCH_MASK
}

#[inline]
const fn archive_state_pack(pin: u16, nonempty: bool, wseq: u64, epoch: u64) -> u64 {
    (pin as u64)
        | if nonempty { ARCHIVE_NONEMPTY_BIT } else { 0 }
        | ((wseq & ARCHIVE_WSEQ_MASK) << ARCHIVE_WSEQ_SHIFT)
        | ((epoch & ARCHIVE_EPOCH_MASK) << ARCHIVE_EPOCH_SHIFT)
}

#[inline]
const fn archive_next_epoch(epoch: u64) -> u64 {
    let next = epoch.wrapping_add(1) & ARCHIVE_EPOCH_MASK;
    if next == 0 {
        1
    } else {
        next
    }
}

/// Bump the archive write sequence when unresolved pending work transitions
/// `0 -> 1` so a delayed lock-free invalidator cannot linearize after a new
/// pending task starts (`B32-06`).
#[inline]
pub(crate) fn bump_weight_archive_write_seq() {
    let _ = WEIGHT_ARCHIVE_STATE.fetch_update(Ordering::AcqRel, Ordering::Acquire, |s| {
        Some(archive_state_pack(
            archive_state_pin(s),
            archive_state_nonempty(s),
            archive_state_wseq(s).wrapping_add(1),
            archive_state_epoch(s),
        ))
    });
}

#[inline]
fn mark_weight_archive_nonempty() {
    let _ = WEIGHT_ARCHIVE_STATE.fetch_update(Ordering::AcqRel, Ordering::Acquire, |s| {
        Some(archive_state_pack(
            archive_state_pin(s),
            true,
            archive_state_wseq(s).wrapping_add(1),
            archive_state_epoch(s),
        ))
    });
}

struct WeightArchiveReservationGuard {
    active: bool,
}

impl WeightArchiveReservationGuard {
    #[inline]
    fn none() -> Self {
        Self { active: false }
    }

    #[inline]
    fn acquire() -> Self {
        let _ = WEIGHT_ARCHIVE_STATE.fetch_update(Ordering::AcqRel, Ordering::Acquire, |s| {
            let pin = archive_state_pin(s).saturating_add(1);
            Some(archive_state_pack(
                pin,
                archive_state_nonempty(s),
                archive_state_wseq(s).wrapping_add(1),
                archive_state_epoch(s),
            ))
        });
        Self { active: true }
    }
}

impl Drop for WeightArchiveReservationGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let prev_pin = WEIGHT_ARCHIVE_STATE
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |s| {
                    let pin = archive_state_pin(s).saturating_sub(1);
                    Some(archive_state_pack(
                        pin,
                        archive_state_nonempty(s),
                        archive_state_wseq(s),
                        archive_state_epoch(s),
                    ))
                })
                .map_or(0, archive_state_pin);
            if prev_pin == 1 && crate::sched_policy::unresolved_weight_pending_count() == 0 {
                reclaim_empty_evicted_archives_process_ctx();
            }
        }
    }
}

struct AtomicHistEntry {
    gen: AtomicU64,
    pub_mono_ns: AtomicU64,
    new_scale: AtomicU32,
    pub_mono_valid: AtomicU8,
}

impl AtomicHistEntry {
    const fn zeroed() -> Self {
        Self {
            gen: AtomicU64::new(0),
            pub_mono_ns: AtomicU64::new(0),
            new_scale: AtomicU32::new(0),
            pub_mono_valid: AtomicU8::new(0),
        }
    }
}

struct AtomicHistChunk {
    len: AtomicUsize,
    entries: [AtomicHistEntry; HIST_ARCHIVE_CHUNK_CAP],
}

impl AtomicHistChunk {
    fn try_new() -> Result<Arc<Self>, CgroupError> {
        check_weight_archive_alloc_allowed()?;
        Arc::try_new(Self {
            len: AtomicUsize::new(0),
            entries: [const { AtomicHistEntry::zeroed() }; HIST_ARCHIVE_CHUNK_CAP],
        })
        .map_err(|_| CgroupError::OutOfMemory)
    }

    #[inline]
    fn last_gen(&self) -> Option<u64> {
        let len = self.len.load(Ordering::Relaxed);
        (len > 0).then(|| self.entries[len - 1].gen.load(Ordering::Relaxed))
    }

    #[inline]
    fn first_pos_after(&self, after_gen: u64) -> usize {
        let len = self.len.load(Ordering::Relaxed);
        let mut lo = 0usize;
        let mut hi = len;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.entries[mid].gen.load(Ordering::Relaxed) <= after_gen {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    #[inline]
    fn push(&self, e: ArchivedWeightTransition) -> bool {
        let len = self.len.load(Ordering::Relaxed);
        if len >= HIST_ARCHIVE_CHUNK_CAP {
            return false;
        }
        let dst = &self.entries[len];
        dst.gen.store(e.gen, Ordering::Relaxed);
        dst.pub_mono_ns.store(e.pub_mono_ns, Ordering::Relaxed);
        dst.new_scale.store(e.new_scale, Ordering::Relaxed);
        dst.pub_mono_valid
            .store(e.pub_mono_valid, Ordering::Relaxed);
        self.len.store(len + 1, Ordering::Relaxed);
        true
    }
}

#[derive(Clone, Copy, Default)]
struct PreRingBaseline {
    gen: u64,
    prev_max: u64,
    scale: u32,
    pub_mono_ns: u64,
    before_scale: u32,
    before_pub_mono_ns: u64,
    floor_gen: u64,
    floor_scale: u32,
    floor_pub_mono_ns: u64,
}

/// Shared per-cgroup archive metadata mutated in place under
/// `WEIGHT_HIST_EVICTED_ARCHIVE.lock()` so concurrent directory growth
/// (`pre_reserve_hist_archive_batch_provision_locked`) cloning the `Arc` can
/// NEVER overwrite concurrent `note_unarchived_cg_hist_eviction` resets or
/// `push_prereserved` updates (`B40-01`).
struct CgroupHistArchiveMeta {
    active_chunks: AtomicUsize,
    max_gen: AtomicU64,
    /// Per-cgroup highest generation evicted unarchived before or from this
    /// cgroup's archive (`B-01`), preventing unrelated cgroup evictions from
    /// marking a complete per-cgroup archive incomplete.
    cg_unarchived_max_gen: AtomicU64,
    /// Post-eviction baseline immediately preceding the first archived entry
    /// for this cgroup in the active epoch (`B32-02`), preserved across
    /// subsequent promotions and cgroup retirement.
    pre_arch_gen: AtomicU64,
    pre_arch_prev_max: AtomicU64,
    pre_arch_scale: AtomicU32,
    pre_arch_pub_mono_ns: AtomicU64,
    pre_arch_before_scale: AtomicU32,
    pre_arch_before_pub_mono_ns: AtomicU64,
    pre_arch_floor_gen: AtomicU64,
    pre_arch_floor_scale: AtomicU32,
    pre_arch_floor_pub_mono_ns: AtomicU64,
}

impl CgroupHistArchiveMeta {
    const fn new() -> Self {
        Self {
            active_chunks: AtomicUsize::new(0),
            max_gen: AtomicU64::new(0),
            cg_unarchived_max_gen: AtomicU64::new(0),
            pre_arch_gen: AtomicU64::new(0),
            pre_arch_prev_max: AtomicU64::new(0),
            pre_arch_scale: AtomicU32::new(0),
            pre_arch_pub_mono_ns: AtomicU64::new(0),
            pre_arch_before_scale: AtomicU32::new(0),
            pre_arch_before_pub_mono_ns: AtomicU64::new(0),
            pre_arch_floor_gen: AtomicU64::new(0),
            pre_arch_floor_scale: AtomicU32::new(0),
            pre_arch_floor_pub_mono_ns: AtomicU64::new(0),
        }
    }
}

struct CgroupHistArchive {
    chunks: alloc::vec::Vec<Arc<AtomicHistChunk>>,
    meta: Arc<CgroupHistArchiveMeta>,
}

impl CgroupHistArchive {
    #[inline]
    fn set_pre_arch_if_unset(&self, base: PreRingBaseline) {
        let m = &self.meta;
        if base.gen != 0
            && base.scale != 0
            && m.pre_arch_gen.load(Ordering::Relaxed) == 0
            && m.active_chunks.load(Ordering::Relaxed) == 0
        {
            m.pre_arch_prev_max.store(base.prev_max, Ordering::Relaxed);
            m.pre_arch_scale.store(base.scale, Ordering::Relaxed);
            m.pre_arch_pub_mono_ns
                .store(base.pub_mono_ns, Ordering::Relaxed);
            m.pre_arch_before_scale
                .store(base.before_scale, Ordering::Relaxed);
            m.pre_arch_before_pub_mono_ns
                .store(base.before_pub_mono_ns, Ordering::Relaxed);
            m.pre_arch_floor_gen
                .store(base.floor_gen, Ordering::Relaxed);
            m.pre_arch_floor_scale
                .store(base.floor_scale, Ordering::Relaxed);
            m.pre_arch_floor_pub_mono_ns
                .store(base.floor_pub_mono_ns, Ordering::Relaxed);
            m.pre_arch_gen.store(base.gen, Ordering::Relaxed);
            let cur_unarch = m.cg_unarchived_max_gen.load(Ordering::Relaxed);
            if base.gen > cur_unarch {
                m.cg_unarchived_max_gen.store(base.gen, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    fn pre_arch_baseline(&self) -> PreRingBaseline {
        let m = &self.meta;
        let gen = m.pre_arch_gen.load(Ordering::Relaxed);
        if gen == 0 {
            return PreRingBaseline::default();
        }
        PreRingBaseline {
            gen,
            prev_max: m.pre_arch_prev_max.load(Ordering::Relaxed),
            scale: m.pre_arch_scale.load(Ordering::Relaxed),
            pub_mono_ns: m.pre_arch_pub_mono_ns.load(Ordering::Relaxed),
            before_scale: m.pre_arch_before_scale.load(Ordering::Relaxed),
            before_pub_mono_ns: m.pre_arch_before_pub_mono_ns.load(Ordering::Relaxed),
            floor_gen: m.pre_arch_floor_gen.load(Ordering::Relaxed),
            floor_scale: m.pre_arch_floor_scale.load(Ordering::Relaxed),
            floor_pub_mono_ns: m.pre_arch_floor_pub_mono_ns.load(Ordering::Relaxed),
        }
    }

    #[inline]
    fn lookup_scale_at_gen(&self, target_gen: u64) -> Option<u64> {
        let m = &self.meta;
        let pre_g = m.pre_arch_gen.load(Ordering::Relaxed);
        if pre_g == target_gen {
            let s = m.pre_arch_scale.load(Ordering::Relaxed);
            if s != 0 {
                return Some(s as u64);
            }
        }
        let active_n = m.active_chunks.load(Ordering::Relaxed);
        if active_n == 0 {
            return None;
        }
        let active_chunks = &self.chunks[..active_n];
        let chunk_idx =
            active_chunks.partition_point(|c| c.last_gen().is_some_and(|g| g < target_gen));
        let ch = active_chunks.get(chunk_idx)?;
        let pos = ch.first_pos_after(target_gen.saturating_sub(1));
        let ch_len = ch.len.load(Ordering::Relaxed);
        if pos < ch_len && ch.entries[pos].gen.load(Ordering::Relaxed) == target_gen {
            let s = ch.entries[pos].new_scale.load(Ordering::Relaxed);
            if s != 0 {
                return Some(s as u64);
            }
        }
        None
    }

    #[inline]
    fn total_free_tail_slots(&self) -> usize {
        let active = self.meta.active_chunks.load(Ordering::Relaxed);
        let active_tail = if active > 0 {
            HIST_ARCHIVE_CHUNK_CAP
                .saturating_sub(self.chunks[active - 1].len.load(Ordering::Relaxed))
        } else {
            0
        };
        let spare_chunks = self.chunks.len().saturating_sub(active);
        active_tail.saturating_add(spare_chunks.saturating_mul(HIST_ARCHIVE_CHUNK_CAP))
    }

    #[inline]
    fn push_prereserved(&self, entry: ArchivedWeightTransition) -> bool {
        let m = &self.meta;
        let mut active = m.active_chunks.load(Ordering::Relaxed);
        if active > 0 {
            if self.chunks[active - 1]
                .last_gen()
                .is_some_and(|prev| entry.gen <= prev)
            {
                return true;
            }
        }
        let need_new_chunk = active == 0
            || self.chunks[active - 1].len.load(Ordering::Relaxed) >= HIST_ARCHIVE_CHUNK_CAP;
        if need_new_chunk {
            if active < self.chunks.len() {
                self.chunks[active].len.store(0, Ordering::Relaxed);
                active += 1;
                m.active_chunks.store(active, Ordering::Relaxed);
            } else {
                return false;
            }
        }
        if active > 0 && self.chunks[active - 1].push(entry) {
            let cur_max = m.max_gen.load(Ordering::Relaxed);
            if entry.gen > cur_max {
                m.max_gen.store(entry.gen, Ordering::Relaxed);
            }
            return true;
        }
        false
    }
}

struct WeightHistEvictedArchive {
    /// Active logical epoch matching `WEIGHT_ARCHIVE_LOGICAL_EPOCH`.
    epoch: u64,
    /// Sorted by `CgroupId` for O(log C) binary search; rebuilt with IRQs
    /// ENABLED under `WEIGHT_ARCHIVE_PROVISION_LOCK` and swapped in O(1) under
    /// `without_irqs_cgroup` (`A31-04 / B31-02 / B31-03 / A31-12 / B31-14`).
    by_cg: alloc::vec::Vec<(CgroupId, Arc<CgroupHistArchive>)>,
    dropped_max_gen: u64,
    max_gen: u64,
}

impl WeightHistEvictedArchive {
    const fn new() -> Self {
        Self {
            epoch: 1,
            by_cg: alloc::vec::Vec::new(),
            dropped_max_gen: 0,
            max_gen: 0,
        }
    }

    #[inline]
    fn push_prereserved(
        &mut self,
        entry: ArchivedWeightTransition,
        pre_ring: Option<PreRingBaseline>,
    ) {
        if let Ok(idx) = self
            .by_cg
            .binary_search_by_key(&entry.cgroup_id, |&(id, _)| id)
        {
            if let Some(base) = pre_ring {
                self.by_cg[idx].1.set_pre_arch_if_unset(base);
            }
            if self.by_cg[idx].1.push_prereserved(entry) {
                if entry.gen > self.max_gen {
                    self.max_gen = entry.gen;
                }
                let _ = WEIGHT_HIST_MAX_ARCHIVED_GEN_ATOMIC.fetch_update(
                    Ordering::AcqRel,
                    Ordering::Acquire,
                    |cur| (entry.gen > cur).then_some(entry.gen),
                );
                mark_weight_archive_nonempty();
                return;
            }
            let cur_unarch = self.by_cg[idx]
                .1
                .meta
                .cg_unarchived_max_gen
                .load(Ordering::Relaxed);
            if entry.gen > cur_unarch {
                self.by_cg[idx]
                    .1
                    .meta
                    .cg_unarchived_max_gen
                    .store(entry.gen, Ordering::Relaxed);
            }
        }
        if entry.gen > self.dropped_max_gen {
            self.dropped_max_gen = entry.gen;
        }
        note_unarchived_weight_hist_eviction(entry.gen);
    }
}

/// Highest generation ever evicted from `WEIGHT_HIST_SLOTS` without remaining
/// in `WEIGHT_HIST_EVICTED_ARCHIVE` (either evicted while pending count was 0
/// or cleared after pending count dropped to 0), ensuring non-archived lookups
/// NEVER falsely report `complete = true` for unarchived evictions (`B-06`).
static WEIGHT_HIST_UNARCHIVED_MAX_GEN: AtomicU64 = AtomicU64::new(0);

#[inline]
fn note_unarchived_weight_hist_eviction(gen: u64) {
    if gen == 0 {
        return;
    }
    let _ =
        WEIGHT_HIST_UNARCHIVED_MAX_GEN.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            (gen > cur).then_some(gen)
        });
}

/// Record an unarchived eviction on an unclamped cgroup (`A38-01 / B38-01 /
/// A39-01 / B39-02`): always advances `WEIGHT_HIST_UNARCHIVED_MAX_GEN` AND
/// resets any existing stale archive entry for `cgroup_id` in place (regardless
/// of whether a surviving clamp OR an unrelated reservation pin kept the
/// archive epoch alive across a pending==0 drain), so a subsequent query can
/// NEVER report `complete = true` across the skipped eviction.
#[inline]
fn note_unarchived_cg_hist_eviction(cgroup_id: CgroupId, gen: u64) {
    note_unarchived_weight_hist_eviction(gen);
    if cgroup_id == 0 || gen == 0 {
        return;
    }
    without_irqs_cgroup(|| {
        let arch = WEIGHT_HIST_EVICTED_ARCHIVE.lock();
        if let Ok(idx) = arch.by_cg.binary_search_by_key(&cgroup_id, |&(id, _)| id) {
            let m = &arch.by_cg[idx].1.meta;
            m.active_chunks.store(0, Ordering::Relaxed);
            m.max_gen.store(0, Ordering::Relaxed);
            m.pre_arch_gen.store(0, Ordering::Relaxed);
            let cur_unarch = m.cg_unarchived_max_gen.load(Ordering::Relaxed);
            if gen > cur_unarch {
                m.cg_unarchived_max_gen.store(gen, Ordering::Relaxed);
            }
        }
    });
}

#[derive(Clone, Copy)]
struct ArchivedPubMono {
    gen: u64,
    pub_mono_ns: u64,
    pub_seq: u64,
}

struct AtomicPubMonoEntry {
    gen: AtomicU64,
    pub_mono_ns: AtomicU64,
    pub_seq: AtomicU64,
}

impl AtomicPubMonoEntry {
    const fn zeroed() -> Self {
        Self {
            gen: AtomicU64::new(0),
            pub_mono_ns: AtomicU64::new(0),
            pub_seq: AtomicU64::new(0),
        }
    }
}

struct AtomicPubMonoChunk {
    len: AtomicUsize,
    entries: [AtomicPubMonoEntry; PUB_MONO_ARCHIVE_CHUNK_CAP],
}

impl AtomicPubMonoChunk {
    fn try_new() -> Result<Arc<Self>, CgroupError> {
        check_weight_archive_alloc_allowed()?;
        Arc::try_new(Self {
            len: AtomicUsize::new(0),
            entries: [const { AtomicPubMonoEntry::zeroed() }; PUB_MONO_ARCHIVE_CHUNK_CAP],
        })
        .map_err(|_| CgroupError::OutOfMemory)
    }

    #[inline]
    fn last_gen(&self) -> Option<u64> {
        let len = self.len.load(Ordering::Relaxed);
        (len > 0).then(|| self.entries[len - 1].gen.load(Ordering::Relaxed))
    }

    #[inline]
    fn push(&self, e: ArchivedPubMono) -> bool {
        let len = self.len.load(Ordering::Relaxed);
        if len >= PUB_MONO_ARCHIVE_CHUNK_CAP {
            return false;
        }
        let dst = &self.entries[len];
        dst.gen.store(e.gen, Ordering::Relaxed);
        dst.pub_mono_ns.store(e.pub_mono_ns, Ordering::Relaxed);
        dst.pub_seq.store(e.pub_seq, Ordering::Relaxed);
        self.len.store(len + 1, Ordering::Relaxed);
        true
    }

    #[inline]
    fn binary_search_gen(&self, gen: u64) -> Option<(u64, u64)> {
        let len = self.len.load(Ordering::Relaxed);
        let mut lo = 0usize;
        let mut hi = len;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let g = self.entries[mid].gen.load(Ordering::Relaxed);
            if g < gen {
                lo = mid + 1;
            } else if g > gen {
                hi = mid;
            } else {
                return Some((
                    self.entries[mid].pub_mono_ns.load(Ordering::Relaxed),
                    self.entries[mid].pub_seq.load(Ordering::Relaxed),
                ));
            }
        }
        None
    }
}

/// Per-ring-bucket archive guaranteeing strictly ascending `gen` order EVEN
/// when same-weight writes skip `WEIGHT_GEN_PUB_MONO` insertions (`A31-02 /
/// B31-01`).
struct PubMonoBucket {
    chunks: alloc::vec::Vec<Arc<AtomicPubMonoChunk>>,
    active_chunks: usize,
}

impl PubMonoBucket {
    const fn new() -> Self {
        Self {
            chunks: alloc::vec::Vec::new(),
            active_chunks: 0,
        }
    }

    #[inline]
    fn has_free_slot(&self) -> bool {
        if self.active_chunks > 0
            && self.chunks[self.active_chunks - 1]
                .len
                .load(Ordering::Relaxed)
                < PUB_MONO_ARCHIVE_CHUNK_CAP
        {
            return true;
        }
        self.active_chunks < self.chunks.len()
    }

    #[inline]
    fn push_prereserved(&mut self, entry: ArchivedPubMono) -> bool {
        if self.active_chunks > 0
            && self.chunks[self.active_chunks - 1]
                .last_gen()
                .is_some_and(|prev| entry.gen <= prev)
        {
            return true;
        }
        let need_new = self.active_chunks == 0
            || self.chunks[self.active_chunks - 1]
                .len
                .load(Ordering::Relaxed)
                >= PUB_MONO_ARCHIVE_CHUNK_CAP;
        if need_new {
            if self.active_chunks < self.chunks.len() {
                self.chunks[self.active_chunks]
                    .len
                    .store(0, Ordering::Relaxed);
                self.active_chunks += 1;
            } else {
                return false;
            }
        }
        self.active_chunks > 0 && self.chunks[self.active_chunks - 1].push(entry)
    }

    #[inline]
    fn lookup_gen(&self, gen: u64) -> Option<(u64, u64)> {
        if self.active_chunks == 0 {
            return None;
        }
        let active = &self.chunks[..self.active_chunks];
        let chunk_idx = active.partition_point(|c| c.last_gen().is_some_and(|g| g < gen));
        active.get(chunk_idx)?.binary_search_gen(gen)
    }
}

struct WeightPubMonoEvictedArchive {
    epoch: u64,
    /// Per-bucket (`gen & 255`) chunked archives allocated lazily as a single
    /// `Box<[PubMonoBucket; 256]>` so stale-epoch reclamation is a single O(1)
    /// `Option::take()` under `without_irqs_cgroup` (`A31-02 / B31-01 / A31-12 /
    /// B31-14`).
    buckets: Option<alloc::boxed::Box<[PubMonoBucket; WEIGHT_GEN_PUB_MONO_CAP]>>,
    dropped_max_gen: u64,
}

impl WeightPubMonoEvictedArchive {
    const fn new() -> Self {
        Self {
            epoch: 1,
            buckets: None,
            dropped_max_gen: 0,
        }
    }

    #[inline]
    fn push_prereserved(&mut self, entry: ArchivedPubMono) {
        let slot = (entry.gen as usize) & (WEIGHT_GEN_PUB_MONO_CAP - 1);
        if let Some(buckets) = self.buckets.as_mut() {
            if buckets[slot].push_prereserved(entry) {
                mark_weight_archive_nonempty();
                return;
            }
        }
        if entry.gen > self.dropped_max_gen {
            self.dropped_max_gen = entry.gen;
        }
    }

    #[inline]
    fn lookup_gen(&self, gen: u64) -> Option<(u64, u64)> {
        let slot = (gen as usize) & (WEIGHT_GEN_PUB_MONO_CAP - 1);
        self.buckets.as_ref()?[slot].lookup_gen(gen)
    }
}

/// Leaf-locked chunked archive preserving committed per-cgroup weight
/// transitions evicted from `WEIGHT_HIST_SLOTS` (or retired on `delete_cgroup`)
/// while unresolved weight segments are still pending (`B-06 / A30-07..09 /
/// B30-03..06 / B30-11..12 / A31-04 / A31-12`).
static WEIGHT_HIST_EVICTED_ARCHIVE: Mutex<WeightHistEvictedArchive> =
    Mutex::new(WeightHistEvictedArchive::new());

/// Leaf-locked per-bucket chunked archive preserving committed `(gen,
/// pub_mono_ns, pub_seq)` metadata evicted from `WEIGHT_GEN_PUB_MONO` after
/// `G+768` collisions (`B-07 / A31-02 / B31-01 / A31-12`).
static WEIGHT_PUB_MONO_EVICTED_ARCHIVE: Mutex<WeightPubMonoEvictedArchive> =
    Mutex::new(WeightPubMonoEvictedArchive::new());

/// Process-context helper (caller holds `WEIGHT_ARCHIVE_PROVISION_LOCK`):
/// synchronize both archives to the current `WEIGHT_ARCHIVE_LOGICAL_EPOCH` via
/// O(1) pointer swaps under `without_irqs_cgroup`, dropping stale backing
/// storage OUTSIDE `without_irqs_cgroup` (`A31-12 / B31-14`).
fn sync_archive_epochs_provision_locked() {
    let cur_epoch = archive_state_epoch(WEIGHT_ARCHIVE_STATE.load(Ordering::Acquire));
    let (old_hist_map, old_pub_buckets) = without_irqs_cgroup(|| {
        let mut old_h = None;
        let mut old_p = None;
        {
            let mut arch = WEIGHT_HIST_EVICTED_ARCHIVE.lock();
            if arch.epoch != cur_epoch {
                if arch.max_gen != 0 {
                    note_unarchived_weight_hist_eviction(arch.max_gen);
                }
                arch.epoch = cur_epoch;
                arch.dropped_max_gen = 0;
                arch.max_gen = 0;
                if !arch.by_cg.is_empty() || arch.by_cg.capacity() > 0 {
                    old_h = Some(core::mem::take(&mut arch.by_cg));
                }
            }
        }
        {
            let mut arch = WEIGHT_PUB_MONO_EVICTED_ARCHIVE.lock();
            if arch.epoch != cur_epoch {
                arch.epoch = cur_epoch;
                arch.dropped_max_gen = 0;
                old_p = arch.buckets.take();
            }
        }
        (old_h, old_p)
    });
    drop(old_hist_map);
    drop(old_pub_buckets);
}

/// Process-context fallible pre-reservation of dedicated per-cgroup archive
/// chunks for a batch of `(cgroup_id, slots)` pairs (IRQs ENABLED, serialized
/// under `WEIGHT_ARCHIVE_PROVISION_LOCK`, ZERO shared `spare_chunks`
/// double-counting, O(1) directory pointer swap under `without_irqs_cgroup` —
/// `A31-04 / B31-02 / B31-03 / A31-12 / B31-14`).
fn pre_reserve_hist_archive_batch_provision_locked(
    reqs: &[(CgroupId, usize)],
) -> Result<(), CgroupError> {
    pre_reserve_hist_archive_batch_provision_locked_with_hook(reqs, || {})
}

fn pre_reserve_hist_archive_batch_provision_locked_with_hook(
    reqs: &[(CgroupId, usize)],
    on_before_swap: impl FnOnce(),
) -> Result<(), CgroupError> {
    if reqs.is_empty() {
        return Ok(());
    }
    sync_archive_epochs_provision_locked();
    // Snapshot current directory handles with IRQs disabled only to read len +
    // clone Arc pointers? No — clone under IRQs enabled by taking a quick read
    // copy ONLY when any requested cgroup actually needs growth!
    let effective_reserve = if archive_state_pin(WEIGHT_ARCHIVE_STATE.load(Ordering::Acquire)) > 1 {
        WEIGHT_HIST_PER_CG_CAP + 4
    } else {
        0
    };
    let mut needs_update = false;
    without_irqs_cgroup(|| {
        let arch = WEIGHT_HIST_EVICTED_ARCHIVE.lock();
        for &(cid, slots) in reqs {
            if cid == 0 || slots == 0 {
                continue;
            }
            let want = slots.saturating_add(effective_reserve);
            match arch.by_cg.binary_search_by_key(&cid, |&(id, _)| id) {
                Ok(idx) => {
                    if arch.by_cg[idx].1.total_free_tail_slots() < want {
                        needs_update = true;
                        break;
                    }
                }
                Err(_) => {
                    needs_update = true;
                    break;
                }
            }
        }
    });
    if !needs_update {
        return Ok(());
    }
    check_weight_archive_alloc_allowed()?;

    // Because `WEIGHT_ARCHIVE_PROVISION_LOCK` serializes all archive writers,
    // no other task can mutate `arch.by_cg` while we build the replacement
    // directory with IRQs ENABLED.
    let existing_len = without_irqs_cgroup(|| WEIGHT_HIST_EVICTED_ARCHIVE.lock().by_cg.len());
    let mut new_by_cg: alloc::vec::Vec<(CgroupId, Arc<CgroupHistArchive>)> = alloc::vec::Vec::new();
    new_by_cg
        .try_reserve_exact(existing_len.saturating_add(reqs.len()))
        .map_err(|_| CgroupError::OutOfMemory)?;
    // Copy existing `(id, Arc)` handles in bounded 16-entry batches so no single
    // `without_irqs_cgroup` hold is unbounded (`A31-12 / B31-14`).
    let mut copy_off = 0usize;
    while copy_off < existing_len {
        let mut batch: [Option<(CgroupId, Arc<CgroupHistArchive>)>; 16] = [const { None }; 16];
        let mut taken = 0usize;
        without_irqs_cgroup(|| {
            let arch = WEIGHT_HIST_EVICTED_ARCHIVE.lock();
            let end = existing_len.min(copy_off + 16).min(arch.by_cg.len());
            for (dst, &(id, ref cg)) in batch.iter_mut().zip(arch.by_cg[copy_off..end].iter()) {
                *dst = Some((id, Arc::clone(cg)));
                taken += 1;
            }
        });
        for item in batch.iter_mut().take(taken) {
            if let Some(pair) = item.take() {
                new_by_cg.push(pair);
            }
        }
        if taken == 0 {
            break;
        }
        copy_off += taken;
    }

    // Build dedicated pre-allocated chunks for EVERY requested `(cid, slots)`
    // completely OUTSIDE `without_irqs_cgroup` (IRQs ENABLED!).
    for &(cid, slots) in reqs {
        if cid == 0 || slots == 0 {
            continue;
        }
        let want = slots.saturating_add(effective_reserve);
        match new_by_cg.binary_search_by_key(&cid, |&(id, _)| id) {
            Ok(idx) => {
                let existing = &new_by_cg[idx].1;
                let tail_free = existing.total_free_tail_slots();
                if tail_free >= want {
                    continue;
                }
                let extra_chunks = (want - tail_free).div_ceil(HIST_ARCHIVE_CHUNK_CAP);
                let mut chunks = alloc::vec::Vec::new();
                chunks
                    .try_reserve_exact(existing.chunks.len().saturating_add(extra_chunks))
                    .map_err(|_| CgroupError::OutOfMemory)?;
                for ch in &existing.chunks {
                    chunks.push(Arc::clone(ch));
                }
                for _ in 0..extra_chunks {
                    chunks.push(AtomicHistChunk::try_new()?);
                }
                check_weight_archive_alloc_allowed()?;
                // Share the live `Arc<CgroupHistArchiveMeta>` across directory
                // growth so concurrent `note_unarchived_cg_hist_eviction` /
                // `push_prereserved` updates can NEVER be overwritten (`B40-01`).
                let replacement = Arc::try_new(CgroupHistArchive {
                    chunks,
                    meta: Arc::clone(&existing.meta),
                })
                .map_err(|_| CgroupError::OutOfMemory)?;
                new_by_cg[idx].1 = replacement;
            }
            Err(ins_pos) => {
                let extra_chunks = want.div_ceil(HIST_ARCHIVE_CHUNK_CAP);
                let mut chunks = alloc::vec::Vec::new();
                chunks
                    .try_reserve_exact(extra_chunks)
                    .map_err(|_| CgroupError::OutOfMemory)?;
                for _ in 0..extra_chunks {
                    chunks.push(AtomicHistChunk::try_new()?);
                }
                check_weight_archive_alloc_allowed()?;
                let meta = Arc::try_new(CgroupHistArchiveMeta::new())
                    .map_err(|_| CgroupError::OutOfMemory)?;
                check_weight_archive_alloc_allowed()?;
                let entry = Arc::try_new(CgroupHistArchive { chunks, meta })
                    .map_err(|_| CgroupError::OutOfMemory)?;
                new_by_cg.insert(ins_pos, (cid, entry));
            }
        }
    }

    on_before_swap();

    // Install replacement directory with a SINGLE O(1) `core::mem::swap` under
    // `without_irqs_cgroup`, dropping the old directory with IRQs ENABLED!
    let old_by_cg = without_irqs_cgroup(|| {
        let mut arch = WEIGHT_HIST_EVICTED_ARCHIVE.lock();
        core::mem::replace(&mut arch.by_cg, new_by_cg)
    });
    drop(old_by_cg);
    Ok(())
}

/// Remove an empty unused reservation entry for `cgroup_id` after a failed
/// `delete_cgroup` attempt (`A31-16 / B31-15 / B32-05`). Only discards when
/// the caller is the sole active reservation holder (`pin == 1`) AND rechecks
/// `pin == 1 && active_chunks == 0` atomically under
/// `WEIGHT_HIST_EVICTED_ARCHIVE.lock()` at directory replacement so a losing
/// concurrent `delete_cgroup` can NEVER drop a winning transaction's live
/// reservation or omit a newly populated entry.
fn discard_empty_hist_archive_entry_process_ctx(cgroup_id: CgroupId) {
    if archive_state_pin(WEIGHT_ARCHIVE_STATE.load(Ordering::Acquire)) != 1 {
        return;
    }
    let _prov = WEIGHT_ARCHIVE_PROVISION_LOCK.lock();
    let (should_remove, snap_epoch, existing_len) = without_irqs_cgroup(|| {
        if archive_state_pin(WEIGHT_ARCHIVE_STATE.load(Ordering::Acquire)) != 1 {
            return (false, 0, 0);
        }
        let arch = WEIGHT_HIST_EVICTED_ARCHIVE.lock();
        let ok = arch
            .by_cg
            .binary_search_by_key(&cgroup_id, |&(id, _)| id)
            .ok()
            .is_some_and(|idx| arch.by_cg[idx].1.meta.active_chunks.load(Ordering::Relaxed) == 0);
        (ok, arch.epoch, arch.by_cg.len())
    });
    if !should_remove {
        return;
    }
    let mut new_by_cg: alloc::vec::Vec<(CgroupId, Arc<CgroupHistArchive>)> = alloc::vec::Vec::new();
    if new_by_cg.try_reserve_exact(existing_len).is_err() {
        return;
    }
    let mut copy_off = 0usize;
    while copy_off < existing_len {
        let mut batch: [Option<(CgroupId, Arc<CgroupHistArchive>)>; 16] = [const { None }; 16];
        let mut taken = 0usize;
        without_irqs_cgroup(|| {
            let arch = WEIGHT_HIST_EVICTED_ARCHIVE.lock();
            let end = existing_len.min(copy_off + 16).min(arch.by_cg.len());
            for (dst, &(id, ref cg)) in batch.iter_mut().zip(arch.by_cg[copy_off..end].iter()) {
                *dst = Some((id, Arc::clone(cg)));
                taken += 1;
            }
        });
        for item in batch.iter_mut().take(taken) {
            if let Some((id, cg)) = item.take() {
                if id != cgroup_id {
                    new_by_cg.push((id, cg));
                }
            }
        }
        if taken == 0 {
            break;
        }
        copy_off += taken;
    }
    let to_drop = without_irqs_cgroup(|| {
        let mut arch = WEIGHT_HIST_EVICTED_ARCHIVE.lock();
        let still_sole_empty = archive_state_pin(WEIGHT_ARCHIVE_STATE.load(Ordering::Acquire)) == 1
            && arch.epoch == snap_epoch
            && arch.by_cg.len() == existing_len
            && arch
                .by_cg
                .binary_search_by_key(&cgroup_id, |&(id, _)| id)
                .ok()
                .is_some_and(|idx| {
                    arch.by_cg[idx].1.meta.active_chunks.load(Ordering::Relaxed) == 0
                });
        if still_sole_empty {
            core::mem::replace(&mut arch.by_cg, new_by_cg)
        } else {
            new_by_cg
        }
    });
    drop(to_drop);
}

/// Process-context fallible pre-reservation of 1 entry in bucket `slot` of
/// `WEIGHT_PUB_MONO_EVICTED_ARCHIVE` BEFORE irreversible publication (`A31-02 /
/// B31-01 / A31-12 / B31-14`).
fn pre_reserve_pub_mono_archive_bucket_provision_locked(slot: usize) -> Result<(), CgroupError> {
    sync_archive_epochs_provision_locked();
    let (need_table, has_free, cur_chunks_len) = without_irqs_cgroup(|| {
        let arch = WEIGHT_PUB_MONO_EVICTED_ARCHIVE.lock();
        match arch.buckets.as_ref() {
            None => (true, false, 0),
            Some(buckets) => {
                let b = &buckets[slot];
                (false, b.has_free_slot(), b.chunks.len())
            }
        }
    });
    if !need_table && has_free {
        return Ok(());
    }
    check_weight_archive_alloc_allowed()?;
    let new_chunk = AtomicPubMonoChunk::try_new()?;
    if need_table {
        check_weight_archive_alloc_allowed()?;
        let mut table =
            alloc::boxed::Box::try_new([const { PubMonoBucket::new() }; WEIGHT_GEN_PUB_MONO_CAP])
                .map_err(|_| CgroupError::OutOfMemory)?;
        let mut chs = alloc::vec::Vec::new();
        chs.try_reserve_exact(1)
            .map_err(|_| CgroupError::OutOfMemory)?;
        chs.push(new_chunk);
        table[slot].chunks = chs;
        let old = without_irqs_cgroup(|| {
            let mut arch = WEIGHT_PUB_MONO_EVICTED_ARCHIVE.lock();
            arch.buckets.replace(table)
        });
        drop(old);
        return Ok(());
    }
    let mut new_chunks = alloc::vec::Vec::new();
    new_chunks
        .try_reserve_exact(cur_chunks_len.saturating_add(1))
        .map_err(|_| CgroupError::OutOfMemory)?;
    let mut copy_off = 0usize;
    while copy_off < cur_chunks_len {
        let mut batch: [Option<Arc<AtomicPubMonoChunk>>; 16] = [const { None }; 16];
        let mut taken = 0usize;
        without_irqs_cgroup(|| {
            let arch = WEIGHT_PUB_MONO_EVICTED_ARCHIVE.lock();
            if let Some(buckets) = arch.buckets.as_ref() {
                let src = &buckets[slot].chunks;
                let end = cur_chunks_len.min(copy_off + 16).min(src.len());
                for (dst, ch) in batch.iter_mut().zip(src[copy_off..end].iter()) {
                    *dst = Some(Arc::clone(ch));
                    taken += 1;
                }
            }
        });
        for item in batch.iter_mut().take(taken) {
            if let Some(ch) = item.take() {
                new_chunks.push(ch);
            }
        }
        if taken == 0 {
            break;
        }
        copy_off += taken;
    }
    new_chunks.push(new_chunk);
    let old_chunks = without_irqs_cgroup(|| {
        let mut arch = WEIGHT_PUB_MONO_EVICTED_ARCHIVE.lock();
        arch.buckets
            .as_mut()
            .map(|buckets| core::mem::replace(&mut buckets[slot].chunks, new_chunks))
    });
    drop(old_chunks);
    Ok(())
}

/// Pre-reserve all archive slots that a `cpu.weight` publication on
/// `root_cgroup_id` at generation `next_gen` may evict, BEFORE mutating any
/// limits, quota mirrors, or `CGROUP_WEIGHT_COMMIT_STAGE`, returning a pinned
/// guard that keeps reservations alive until publication finishes (`A31-04 /
/// B31-02 / B31-03 / A31-15 / B31-13 / C31-M4`).
fn pre_reserve_weight_archives_before_limit_locked(
    root_cgroup_id: CgroupId,
    next_gen: u64,
) -> Result<WeightArchiveReservationGuard, CgroupError> {
    reclaim_empty_evicted_archives_process_ctx();
    let pin = WeightArchiveReservationGuard::acquire();
    let _prov = WEIGHT_ARCHIVE_PROVISION_LOCK.lock();
    let pub_slot_idx = (next_gen as usize) & (WEIGHT_GEN_PUB_MONO_CAP - 1);
    let pub_slot = &WEIGHT_GEN_PUB_MONO[pub_slot_idx];
    let old_gen = pub_slot.gen.load(Ordering::Relaxed);
    if old_gen != 0
        && old_gen != next_gen
        && pub_slot.prev_gen.load(Ordering::Relaxed) != 0
        && pub_slot.prev2_gen.load(Ordering::Relaxed) != 0
    {
        pre_reserve_pub_mono_archive_bucket_provision_locked(pub_slot_idx)?;
    }
    const CG_BATCH: usize = 32;
    let mut cg_cursor = None;
    let mut cg_ids = [0u64; CG_BATCH];
    let mut reqs = [(0u64, 0usize); CG_BATCH];
    loop {
        let n_cgs =
            collect_registered_subtree_ids_batch(root_cgroup_id, &mut cg_cursor, &mut cg_ids);
        if n_cgs == 0 {
            break;
        }
        let mut n_reqs = 0usize;
        for &cid in &cg_ids[..n_cgs] {
            if let Ok(Some(slot_idx)) = lookup_weight_hist_slot_lockfree(cid) {
                let slot = &WEIGHT_HIST_SLOTS[slot_idx];
                if (slot.len.load(Ordering::Relaxed) as usize) >= WEIGHT_HIST_PER_CG_CAP
                    && slot.prev_evicted_gen.load(Ordering::Relaxed) != 0
                    && slot.prev2_evicted_gen.load(Ordering::Relaxed) != 0
                {
                    reqs[n_reqs] = (cid, 1);
                    n_reqs += 1;
                }
            }
        }
        if n_reqs > 0 {
            pre_reserve_hist_archive_batch_provision_locked(&reqs[..n_reqs])?;
        }
        if n_cgs < CG_BATCH {
            break;
        }
    }
    Ok(pin)
}

/// Process-context fallible pre-reservation for a single cgroup deletion
/// (`A31-03 / B31-04 / A31-16 / B31-15`).
fn pre_reserve_hist_archive_for_delete_process_ctx(
    cgroup_id: CgroupId,
    slots: usize,
) -> Result<WeightArchiveReservationGuard, CgroupError> {
    let pin = WeightArchiveReservationGuard::acquire();
    let _prov = WEIGHT_ARCHIVE_PROVISION_LOCK.lock();
    pre_reserve_hist_archive_batch_provision_locked(&[(cgroup_id, slots)])?;
    Ok(pin)
}

/// Process-context helper (IRQs enabled, zero `slot.seq` held): O(1) push of a
/// batch of evicted/retired per-cgroup transitions into pre-reserved
/// `WEIGHT_HIST_EVICTED_ARCHIVE` in a SINGLE atomic lock hold (`A31-03 /
/// B31-04 / A31-12 / B31-14`).
fn archive_evicted_weight_transitions_batch_process_ctx(
    entries: &[ArchivedWeightTransition],
    pre_ring: Option<PreRingBaseline>,
) {
    if entries.is_empty() {
        return;
    }
    without_irqs_cgroup(|| {
        let mut arch = WEIGHT_HIST_EVICTED_ARCHIVE.lock();
        for (i, &entry) in entries.iter().enumerate() {
            arch.push_prereserved(entry, if i == 0 { pre_ring } else { None });
        }
    });
}

/// Process-context helper (IRQs enabled, zero `slot.seq` held): O(1) push of an
/// evicted `(gen, pub_mono_ns, pub_seq)` entry into its pre-reserved bucket of
/// `WEIGHT_PUB_MONO_EVICTED_ARCHIVE` (`A31-02 / B31-01 / A31-12`).
fn archive_evicted_pub_mono_process_ctx(entry: ArchivedPubMono) {
    without_irqs_cgroup(|| {
        WEIGHT_PUB_MONO_EVICTED_ARCHIVE
            .lock()
            .push_prereserved(entry);
    });
}

/// Returns `true` if `cgroup_id` currently owns a live clamped slot in
/// `WEIGHT_HIST_SLOTS`, or conservatively `true` on transient index contention
/// so live clamped archives are never pruned erroneously (`A38-02 / B38-02`).
#[inline]
fn is_live_clamped_cgroup_lockfree(cgroup_id: CgroupId) -> bool {
    match lookup_weight_hist_slot_lockfree(cgroup_id) {
        Ok(Some(slot_idx)) => {
            let slot = &WEIGHT_HIST_SLOTS[slot_idx];
            slot.cgroup_id.load(Ordering::Acquire) == cgroup_id
                && slot.future_clamp_prev_scale.load(Ordering::Acquire) != 0
        }
        Ok(None) => false,
        Err(()) => true,
    }
}

/// Process-context pruning (caller holds `WEIGHT_ARCHIVE_PROVISION_LOCK`): when
/// `unresolved_weight_pending_count() == 0` and at least one live clamped cgroup
/// keeps the archive epoch active, reclaim `WEIGHT_PUB_MONO_EVICTED_ARCHIVE`
/// unconditionally and prune every deleted or unclamped cgroup from
/// `WEIGHT_HIST_EVICTED_ARCHIVE` in bounded 16-entry IRQ-off batches so a single
/// long-lived clamp never retains unrelated deleted-cgroup allocations or stale
/// unclamped histories (`A38-01 / A38-02 / B38-01 / B38-02`).
fn prune_non_clamped_archives_provision_locked() {
    prune_non_clamped_archives_provision_locked_with_hook(|| {});
}

fn prune_non_clamped_archives_provision_locked_with_hook(on_after_pass1: impl FnOnce()) {
    sync_archive_epochs_provision_locked();
    let old_pub_buckets = without_irqs_cgroup(|| {
        if archive_state_pin(WEIGHT_ARCHIVE_STATE.load(Ordering::Acquire)) != 0
            || crate::sched_policy::unresolved_weight_pending_count() != 0
        {
            return None;
        }
        let mut arch = WEIGHT_PUB_MONO_EVICTED_ARCHIVE.lock();
        arch.dropped_max_gen = 0;
        arch.buckets.take()
    });
    drop(old_pub_buckets);

    let existing_len = without_irqs_cgroup(|| WEIGHT_HIST_EVICTED_ARCHIVE.lock().by_cg.len());
    if existing_len == 0 {
        return;
    }
    let mut keep_count = 0usize;
    let mut any_drop = false;
    let mut dropped_max_g = 0u64;
    let mut scan_off = 0usize;
    while scan_off < existing_len {
        let mut batch = [(0u64, 0u64); 16];
        let mut taken = 0usize;
        without_irqs_cgroup(|| {
            let arch = WEIGHT_HIST_EVICTED_ARCHIVE.lock();
            let end = existing_len.min(scan_off + 16).min(arch.by_cg.len());
            for (dst, &(id, ref cg)) in batch.iter_mut().zip(arch.by_cg[scan_off..end].iter()) {
                *dst = (id, cg.meta.max_gen.load(Ordering::Relaxed));
                taken += 1;
            }
        });
        if taken == 0 {
            break;
        }
        for &(cid, cg_max) in batch.iter().take(taken) {
            if is_live_clamped_cgroup_lockfree(cid) {
                keep_count += 1;
            } else {
                any_drop = true;
                if cg_max > dropped_max_g {
                    dropped_max_g = cg_max;
                }
            }
        }
        scan_off += taken;
    }
    if !any_drop {
        return;
    }

    on_after_pass1();

    let mut new_by_cg: alloc::vec::Vec<(CgroupId, Arc<CgroupHistArchive>)> = alloc::vec::Vec::new();
    if keep_count > 0 && new_by_cg.try_reserve_exact(keep_count).is_err() {
        return;
    }
    let mut retained_max_g = 0u64;
    let mut copy_off = 0usize;
    while copy_off < existing_len {
        let mut batch: [Option<(CgroupId, Arc<CgroupHistArchive>)>; 16] = [const { None }; 16];
        let mut taken = 0usize;
        without_irqs_cgroup(|| {
            let arch = WEIGHT_HIST_EVICTED_ARCHIVE.lock();
            let end = existing_len.min(copy_off + 16).min(arch.by_cg.len());
            for (dst, &(id, ref cg)) in batch.iter_mut().zip(arch.by_cg[copy_off..end].iter()) {
                *dst = Some((id, Arc::clone(cg)));
                taken += 1;
            }
        });
        if taken == 0 {
            break;
        }
        for item in batch.iter_mut().take(taken) {
            if let Some((cid, cg)) = item.take() {
                if is_live_clamped_cgroup_lockfree(cid) {
                    // Never discard a live clamped archive if concurrent index
                    // contention made pass 2 retain more entries than pass 1
                    // reserved: abort this pruning pass cleanly (`A39-02 / B39-01`).
                    if new_by_cg.len() >= new_by_cg.capacity() {
                        drop(cg);
                        drop(batch);
                        drop(new_by_cg);
                        return;
                    }
                    let g = cg.meta.max_gen.load(Ordering::Relaxed);
                    if g > retained_max_g {
                        retained_max_g = g;
                    }
                    new_by_cg.push((cid, cg));
                } else {
                    let cg_max = cg.meta.max_gen.load(Ordering::Relaxed);
                    if cg_max > dropped_max_g {
                        dropped_max_g = cg_max;
                    }
                    drop(cg);
                }
            }
        }
        copy_off += taken;
    }

    let old_by_cg = without_irqs_cgroup(|| {
        if archive_state_pin(WEIGHT_ARCHIVE_STATE.load(Ordering::Acquire)) != 0
            || crate::sched_policy::unresolved_weight_pending_count() != 0
        {
            return Some(new_by_cg);
        }
        let mut arch = WEIGHT_HIST_EVICTED_ARCHIVE.lock();
        let old = core::mem::replace(&mut arch.by_cg, new_by_cg);
        // O(1) scalar assignment (`A39-04 / B39-04`), zero loop with IRQs off.
        arch.max_gen = retained_max_g;
        if dropped_max_g != 0 {
            note_unarchived_weight_hist_eviction(dropped_max_g);
        }
        Some(old)
    });
    drop(old_by_cg);
}

#[cfg(test)]
pub fn hist_archive_entry_count_for_test() -> usize {
    without_irqs_cgroup(|| {
        let arch = WEIGHT_HIST_EVICTED_ARCHIVE.lock();
        if arch.epoch != archive_state_epoch(WEIGHT_ARCHIVE_STATE.load(Ordering::Acquire)) {
            return 0;
        }
        arch.by_cg.len()
    })
}

#[cfg(test)]
pub fn hist_archive_has_active_for_test(cgroup_id: CgroupId) -> bool {
    without_irqs_cgroup(|| {
        let arch = WEIGHT_HIST_EVICTED_ARCHIVE.lock();
        if arch.epoch != archive_state_epoch(WEIGHT_ARCHIVE_STATE.load(Ordering::Acquire)) {
            return false;
        }
        arch.by_cg
            .binary_search_by_key(&cgroup_id, |&(id, _)| id)
            .ok()
            .is_some_and(|idx| arch.by_cg[idx].1.meta.active_chunks.load(Ordering::Relaxed) > 0)
    })
}

#[cfg(test)]
pub fn test_pre_reserve_hist_archive_concurrent_unarchived_eviction_for_test(
    cgroup_id: CgroupId,
    evicted_gen: u64,
    grow_slots: usize,
) -> (usize, u64) {
    let _prov = WEIGHT_ARCHIVE_PROVISION_LOCK.lock();
    let mut hook_ran = false;
    let res = pre_reserve_hist_archive_batch_provision_locked_with_hook(
        &[(cgroup_id, grow_slots)],
        || {
            hook_ran = true;
            note_unarchived_cg_hist_eviction(cgroup_id, evicted_gen);
        },
    );
    assert!(res.is_ok(), "B40-01 pre-reserve growth must succeed");
    assert!(hook_ran, "B40-01 growth swap hook must execute");
    without_irqs_cgroup(|| {
        let arch = WEIGHT_HIST_EVICTED_ARCHIVE.lock();
        let idx = arch
            .by_cg
            .binary_search_by_key(&cgroup_id, |&(id, _)| id)
            .expect("B40-01 cgroup entry must exist after growth");
        let meta = &arch.by_cg[idx].1.meta;
        (
            meta.active_chunks.load(Ordering::Relaxed),
            meta.cg_unarchived_max_gen.load(Ordering::Relaxed),
        )
    })
}

#[cfg(test)]
pub fn pub_mono_archive_empty_for_test() -> bool {
    without_irqs_cgroup(|| WEIGHT_PUB_MONO_EVICTED_ARCHIVE.lock().buckets.is_none())
}

#[cfg(test)]
pub fn with_weight_archive_reservation_pin_for_test<R>(f: impl FnOnce() -> R) -> R {
    let _pin = WeightArchiveReservationGuard::acquire();
    f()
}

#[cfg(test)]
pub fn prune_non_clamped_archives_with_pass2_odd_seq_for_test() {
    extern crate std;
    let _pub_guard = CPU_WEIGHT_PUBLISH_LOCK.lock();
    let _prov = WEIGHT_ARCHIVE_PROVISION_LOCK.lock();
    struct Pass2OddGuard(Option<u64>);
    impl Drop for Pass2OddGuard {
        fn drop(&mut self) {
            if let Some(s) = self.0.take() {
                WEIGHT_HIST_INDEX_SEQ.store(s.wrapping_add(2), Ordering::Release);
            }
        }
    }
    let mut odd_guard = Pass2OddGuard(None);
    prune_non_clamped_archives_provision_locked_with_hook(|| {
        let s = WEIGHT_HIST_INDEX_SEQ.load(Ordering::Acquire);
        WEIGHT_HIST_INDEX_SEQ.store(s.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::Release);
        odd_guard.0 = Some(s);
    });
    drop(odd_guard);
}

#[cfg(test)]
static BLOCKING_HIST_ARCH_CONTENDED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
static BLOCKING_PUB_MONO_ARCH_CONTENDED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub fn with_hist_archive_lock_held_until_blocking_fold_for_test<R>(f: impl FnOnce() -> R) -> R {
    extern crate std;
    let stop = Arc::new(AtomicBool::new(false));
    let observed = Arc::new(AtomicBool::new(false));
    struct JoinGuardArch(Option<std::thread::JoinHandle<()>>, Arc<AtomicBool>);
    impl JoinGuardArch {
        fn join_checked(mut self) {
            self.1.store(true, Ordering::Release);
            if let Some(h) = self.0.take() {
                h.join().expect("bg hist archive locker must not panic");
            }
        }
    }
    impl Drop for JoinGuardArch {
        fn drop(&mut self) {
            self.1.store(true, Ordering::Release);
            if let Some(h) = self.0.take() {
                let _ = h.join();
            }
        }
    }
    let before_fold = crate::sched_policy::pub_exhaust_blocking_fold_entered_count();
    let before_contended = BLOCKING_HIST_ARCH_CONTENDED.load(Ordering::Acquire);
    let (tx, rx) = std::sync::mpsc::channel();
    let stop_bg = Arc::clone(&stop);
    let obs_bg = Arc::clone(&observed);
    let guard = JoinGuardArch(
        Some(std::thread::spawn(move || {
            let _lock = WEIGHT_HIST_EVICTED_ARCHIVE.lock();
            let _ = tx.send(());
            let dl = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !stop_bg.load(Ordering::Acquire) {
                if BLOCKING_HIST_ARCH_CONTENDED.load(Ordering::Acquire) > before_contended {
                    obs_bg.store(true, Ordering::Release);
                    break;
                }
                if std::time::Instant::now() >= dl {
                    break;
                }
                std::thread::yield_now();
            }
        })),
        stop,
    );
    rx.recv_timeout(std::time::Duration::from_secs(5))
        .expect("bg hist archive locker ready");
    let res = f();
    guard.join_checked();
    assert!(
        observed.load(Ordering::Acquire),
        "background hist-archive locker must observe actual blocking try_lock failure before timeout (C41-m1)"
    );
    assert!(
        BLOCKING_HIST_ARCH_CONTENDED.load(Ordering::Acquire) > before_contended,
        "foreground blocking hist-archive lookup must observe real lock contention (C41-m1)"
    );
    assert!(
        crate::sched_policy::pub_exhaust_blocking_fold_entered_count() > before_fold,
        "foreground exhausted publisher accounting must enter blocking fold while archive lock is held (A40-04 / B40-05 / C40-M1)"
    );
    res
}

#[cfg(test)]
pub fn with_pub_mono_archive_lock_held_until_blocking_contended_for_test<R>(
    f: impl FnOnce() -> R,
) -> R {
    extern crate std;
    let stop = Arc::new(AtomicBool::new(false));
    let observed = Arc::new(AtomicBool::new(false));
    struct JoinGuardPubArch(Option<std::thread::JoinHandle<()>>, Arc<AtomicBool>);
    impl JoinGuardPubArch {
        fn join_checked(mut self) {
            self.1.store(true, Ordering::Release);
            if let Some(h) = self.0.take() {
                h.join().expect("bg pub-mono archive locker must not panic");
            }
        }
    }
    impl Drop for JoinGuardPubArch {
        fn drop(&mut self) {
            self.1.store(true, Ordering::Release);
            if let Some(h) = self.0.take() {
                let _ = h.join();
            }
        }
    }
    let before_fold = crate::sched_policy::pub_exhaust_blocking_fold_entered_count();
    let before_contended = BLOCKING_PUB_MONO_ARCH_CONTENDED.load(Ordering::Acquire);
    let (tx, rx) = std::sync::mpsc::channel();
    let stop_bg = Arc::clone(&stop);
    let obs_bg = Arc::clone(&observed);
    let guard = JoinGuardPubArch(
        Some(std::thread::spawn(move || {
            let _lock = WEIGHT_PUB_MONO_EVICTED_ARCHIVE.lock();
            let _ = tx.send(());
            let dl = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !stop_bg.load(Ordering::Acquire) {
                if BLOCKING_PUB_MONO_ARCH_CONTENDED.load(Ordering::Acquire) > before_contended {
                    obs_bg.store(true, Ordering::Release);
                    break;
                }
                if std::time::Instant::now() >= dl {
                    break;
                }
                std::thread::yield_now();
            }
        })),
        stop,
    );
    rx.recv_timeout(std::time::Duration::from_secs(5))
        .expect("bg pub-mono archive locker ready");
    let res = f();
    guard.join_checked();
    assert!(
        observed.load(Ordering::Acquire),
        "background pub-mono archive locker must observe actual blocking try_lock failure before timeout (C41-m2)"
    );
    assert!(
        BLOCKING_PUB_MONO_ARCH_CONTENDED.load(Ordering::Acquire) > before_contended,
        "foreground blocking pub-mono archive lookup must observe real lock contention (C41-m2)"
    );
    assert!(
        crate::sched_policy::pub_exhaust_blocking_fold_entered_count() > before_fold,
        "foreground exhausted publisher accounting must enter blocking fold while pub-mono archive lock is held (C41-m2)"
    );
    res
}

/// Reclaim backing storage from cleared/stale archives in process context (IRQs
/// enabled) when no unresolved weight work remains and no transaction holds a
/// reservation pin (`B30-12 / B31-03 / A31-12 / B31-14 / B32-06 / A38-01 /
/// A38-02 / B38-01 / B38-02`).
pub fn reclaim_empty_evicted_archives_process_ctx() {
    if archive_state_pin(WEIGHT_ARCHIVE_STATE.load(Ordering::Acquire)) != 0 {
        return;
    }
    let Some(_prov) = WEIGHT_ARCHIVE_PROVISION_LOCK.try_lock() else {
        return;
    };
    let state = WEIGHT_ARCHIVE_STATE.load(Ordering::Acquire);
    if archive_state_pin(state) != 0 {
        return;
    }
    if crate::sched_policy::unresolved_weight_pending_count() == 0 {
        if FUTURE_CLAMP_CGROUP_COUNT.load(Ordering::Acquire) == 0 {
            let max_g = WEIGHT_HIST_MAX_ARCHIVED_GEN_ATOMIC.load(Ordering::Acquire);
            let next = archive_state_pack(
                0,
                false,
                archive_state_wseq(state),
                archive_next_epoch(archive_state_epoch(state)),
            );
            if WEIGHT_ARCHIVE_STATE
                .compare_exchange(state, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
                && max_g != 0
            {
                note_unarchived_weight_hist_eviction(max_g);
            }
            sync_archive_epochs_provision_locked();
        } else {
            prune_non_clamped_archives_provision_locked();
        }
        return;
    }
    sync_archive_epochs_provision_locked();
}

/// O(1) lock-free logical invalidation of evicted weight archives when the last
/// unresolved pending task drains on scheduler/IRQ accounting paths (`A31-12 /
/// B31-14 / B32-06`). Uses a SINGLE atomic CAS over packed `(pin, nonempty,
/// write_seq, epoch)` so a delayed invalidator can NEVER race reservation
/// acquisition or invalidate a newer reservation.
#[inline]
pub fn maybe_clear_evicted_weight_archives() {
    let state = WEIGHT_ARCHIVE_STATE.load(Ordering::Acquire);
    if archive_state_pin(state) != 0 || !archive_state_nonempty(state) {
        return;
    }
    let max_g = WEIGHT_HIST_MAX_ARCHIVED_GEN_ATOMIC.load(Ordering::Acquire);
    if crate::sched_policy::unresolved_weight_pending_count() != 0
        || FUTURE_CLAMP_CGROUP_COUNT.load(Ordering::Acquire) != 0
    {
        return;
    }
    let next = archive_state_pack(
        0,
        false,
        archive_state_wseq(state),
        archive_next_epoch(archive_state_epoch(state)),
    );
    if WEIGHT_ARCHIVE_STATE
        .compare_exchange(state, next, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
        && max_g != 0
    {
        note_unarchived_weight_hist_eviction(max_g);
    }
}

/// Undo/staged-slot list for Phase-1 `WEIGHT_HIST_SLOTS` double-buffered
/// staging (`A27-3 / B27-05 / C27-M2`): Phase 1 writes ONLY each slot's
/// dedicated `(staged_gen, staged_scale)` without mutating the 8 committed ring
/// entries or committed shadows. Abort clears `staged_gen = 0`; commit promotes
/// `(staged_gen, staged_scale, pub_mono_ns)` atomically into the committed ring.
struct WeightHistStagedLog {
    len: usize,
    slot_indices: [u16; MAX_CGROUPS],
    /// Pre-resolved `CgroupArc` handles captured during Phase 1 BEFORE
    /// `CGROUP_WEIGHT_COMMIT_STAGE` is exposed (`B36-01`), so commit-point
    /// promotion NEVER acquires `CGROUP_REGISTRY.read()`.
    nodes: [Option<CgroupArc>; MAX_CGROUPS],
}

impl WeightHistStagedLog {
    const fn new() -> Self {
        Self {
            len: 0,
            slot_indices: [0u16; MAX_CGROUPS],
            nodes: [const { None }; MAX_CGROUPS],
        }
    }
}

static WEIGHT_HIST_STAGED: Mutex<WeightHistStagedLog> = Mutex::new(WeightHistStagedLog::new());

/// Per-cgroup dedicated weight transition history slot capacity (`MAX_CGROUPS`
/// live slots — ZERO cross-cgroup eviction even when a single hierarchical
/// update spans all live cgroups, A7-MAJOR-02 / B7-02 / C7-M2).
const WEIGHT_HIST_PER_CG_CAP: usize = 8;
const WEIGHT_HIST_INDEX_CAP: usize = MAX_CGROUPS * 2;
const WEIGHT_HIST_INDEX_MASK: usize = WEIGHT_HIST_INDEX_CAP - 1;
const WEIGHT_HIST_INDEX_EMPTY: u64 = 0;
const WEIGHT_HIST_INDEX_TOMBSTONE: u64 = u64::MAX;
const WEIGHT_HIST_TOMBSTONE_REHASH_THRESHOLD: usize = MAX_CGROUPS / 2;

const _: () = assert!(WEIGHT_HIST_INDEX_CAP.is_power_of_two());
const _: () = assert!(MAX_CGROUPS <= (u16::MAX as usize));

/// Lock-free seqlock-protected per-cgroup weight transition history & quota
/// applicability slot (all-zero initialized -> ELF `.bss`, zero heap
/// allocation, zero `CGROUP_REGISTRY` lock on IRQ/owner reads).
struct CgroupWeightHistorySlot {
    seq: AtomicU64,
    cgroup_id: AtomicU64,
    evicted_max_gen: AtomicU64,
    /// Committed generation and inherited hierarchical scale captured atomically
    /// when this child cgroup was published, so registry contention immediately
    /// after creation still resolves the exact inherited weight (B10-06).
    initial_gen: AtomicU64,
    initial_scale: AtomicU32,
    /// Number of valid ring entries in `0..=WEIGHT_HIST_PER_CG_CAP` (saturating;
    /// immune to 32-bit wrap — B8-M01).
    len: AtomicU8,
    /// Next write index in `0..WEIGHT_HIST_PER_CG_CAP` (modulo ring cap — B8-M01).
    write_idx: AtomicU8,
    /// Non-zero (`1`) iff this cgroup or any non-root ancestor currently has a
    /// finite `cpu.max` quota or is frozen (B8-04 / B9-M01).
    quota_active: AtomicU8,
    gens: [AtomicU64; WEIGHT_HIST_PER_CG_CAP],
    scales: [AtomicU32; WEIGHT_HIST_PER_CG_CAP],
    /// Per-entry committed `pub_mono_ns` backfilled on commit (guarded by
    /// `pub_mono_valid != 0` so every `0..=u64::MAX` timestamp is lossless and
    /// immune to global `WEIGHT_GEN_PUB_MONO` eviction by unrelated cgroups —
    /// `B25-04 / B25-07`).
    pub_mono_ns: [AtomicU64; WEIGHT_HIST_PER_CG_CAP],
    pub_mono_valid: [AtomicU8; WEIGHT_HIST_PER_CG_CAP],
    /// Double-buffered Phase-1 staging fields (`staged_gen == 0` when idle):
    /// written during Phase 1 and promoted into the committed ring ONLY on
    /// commit (cleared on abort), so tentative publications `T9, T10, T11, ...`
    /// NEVER hide or evict ANY committed history before commit (`A27-3 /
    /// B27-05 / B27-02 / C27-M2`).
    staged_gen: AtomicU64,
    staged_scale: AtomicU32,
    /// First committed-evicted shadow (most recent ring entry displaced on
    /// commit, kept lock-free across commit so pre-commit buffered readers
    /// flushing right after commit still observe it — `B21-03 / A22-2`).
    prev_evicted_gen: AtomicU64,
    prev_evicted_prev_max: AtomicU64,
    prev_evicted_scale: AtomicU32,
    prev_evicted_pub_mono_ns: AtomicU64,
    prev_evicted_pub_mono_valid: AtomicU8,
    /// Second committed-evicted shadow preserving `T1` across `T10` commit
    /// (`A24-4 / B24-06 / A25-6 / A25-8 / B25-05`).
    prev2_evicted_gen: AtomicU64,
    prev2_evicted_prev_max: AtomicU64,
    prev2_evicted_scale: AtomicU32,
    prev2_evicted_pub_mono_ns: AtomicU64,
    prev2_evicted_pub_mono_valid: AtomicU8,
    /// Latest transition evicted past `prev2_evicted` (`A31-05 / B32-01 /
    /// B32-02 / B-02 / C34-M3`): tracks `(gen, prev_max, scale, pub_mono_ns)`
    /// plus the immediately preceding scale/timestamp `(before_scale,
    /// before_pub_mono_ns)` displaced out of `pre_ring` so intervals starting in
    /// `[before_pub_mono_ns, pre_ring_pub_mono_ns)` retain exact pre-transition
    /// weight without ever bypassing completeness checks.
    pre_ring_gen: AtomicU64,
    pre_ring_prev_max: AtomicU64,
    pre_ring_scale: AtomicU32,
    pre_ring_pub_mono_ns: AtomicU64,
    pre_ring_before_scale: AtomicU32,
    pre_ring_before_pub_mono_ns: AtomicU64,
    /// Predecessor displaced out of `pre_ring_before` (`A36-01 / B36-04 /
    /// C36-M3`) so permissive replay over an overlapping eviction gap still
    /// prices prefixes strictly before `pre_ring_before_pub_mono_ns` accurately.
    pre_ring_floor_gen: AtomicU64,
    pre_ring_floor_scale: AtomicU32,
    pre_ring_floor_pub_mono_ns: AtomicU64,
    /// Full-64-bit write-once mirror of `CgroupNode`'s future clamp baseline
    /// (`B32-07 / A-03 / A-04 / B35-05 / B36-05`) so lock-free slot fallback
    /// under `CGROUP_REGISTRY` contention also works past `2^48`.
    future_clamp_prev_gen: AtomicU64,
    future_clamp_prev_scale: AtomicU32,
}

impl CgroupWeightHistorySlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            cgroup_id: AtomicU64::new(0),
            evicted_max_gen: AtomicU64::new(0),
            initial_gen: AtomicU64::new(0),
            initial_scale: AtomicU32::new(0),
            len: AtomicU8::new(0),
            write_idx: AtomicU8::new(0),
            quota_active: AtomicU8::new(0),
            gens: [const { AtomicU64::new(0) }; WEIGHT_HIST_PER_CG_CAP],
            scales: [const { AtomicU32::new(0) }; WEIGHT_HIST_PER_CG_CAP],
            pub_mono_ns: [const { AtomicU64::new(0) }; WEIGHT_HIST_PER_CG_CAP],
            pub_mono_valid: [const { AtomicU8::new(0) }; WEIGHT_HIST_PER_CG_CAP],
            staged_gen: AtomicU64::new(0),
            staged_scale: AtomicU32::new(0),
            prev_evicted_gen: AtomicU64::new(0),
            prev_evicted_prev_max: AtomicU64::new(0),
            prev_evicted_scale: AtomicU32::new(0),
            prev_evicted_pub_mono_ns: AtomicU64::new(0),
            prev_evicted_pub_mono_valid: AtomicU8::new(0),
            prev2_evicted_gen: AtomicU64::new(0),
            prev2_evicted_prev_max: AtomicU64::new(0),
            prev2_evicted_scale: AtomicU32::new(0),
            prev2_evicted_pub_mono_ns: AtomicU64::new(0),
            prev2_evicted_pub_mono_valid: AtomicU8::new(0),
            pre_ring_gen: AtomicU64::new(0),
            pre_ring_prev_max: AtomicU64::new(0),
            pre_ring_scale: AtomicU32::new(0),
            pre_ring_pub_mono_ns: AtomicU64::new(0),
            pre_ring_before_scale: AtomicU32::new(0),
            pre_ring_before_pub_mono_ns: AtomicU64::new(0),
            pre_ring_floor_gen: AtomicU64::new(0),
            pre_ring_floor_scale: AtomicU32::new(0),
            pre_ring_floor_pub_mono_ns: AtomicU64::new(0),
            future_clamp_prev_gen: AtomicU64::new(0),
            future_clamp_prev_scale: AtomicU32::new(0),
        }
    }
}

static WEIGHT_HIST_SLOTS: [CgroupWeightHistorySlot; MAX_CGROUPS] =
    [const { CgroupWeightHistorySlot::new() }; MAX_CGROUPS];

/// Double-buffered lock-free open-addressed hash index mapping
/// `cgroup_id` -> `slot_idx + 1` (`(cgroup_id_48 << 16) | (slot_idx + 1)`),
/// allowing full table compaction with interrupts enabled followed by a
/// 3-instruction IRQ-disabled bank flip (`A24-6`).
static WEIGHT_HIST_INDEX_BANKS: [[AtomicU64; WEIGHT_HIST_INDEX_CAP]; 2] = [
    [const { AtomicU64::new(0) }; WEIGHT_HIST_INDEX_CAP],
    [const { AtomicU64::new(0) }; WEIGHT_HIST_INDEX_CAP],
];
static WEIGHT_HIST_ACTIVE_BANK: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);
static WEIGHT_HIST_INDEX_SEQ: AtomicU64 = AtomicU64::new(0);
static WEIGHT_HIST_TOMBSTONES: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);
static WEIGHT_HIST_OVERFLOW_GEN: AtomicU64 = AtomicU64::new(0);

/// Snapshot of one published hierarchical `cpu.weight` transition for a cgroup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WeightTransition {
    pub gen: u64,
    pub pub_mono_ns: u64,
    pub new_scale: u64,
}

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
    /// Per-cgroup max committed weight publication `pub_mono_ns` (`u64::MAX` = unknown).
    last_pub_mono_ns: AtomicU64,
}

impl WeightCacheSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            gen: AtomicU64::new(0),
            id_and_scale: AtomicU64::new(0),
            last_pub_mono_ns: AtomicU64::new(u64::MAX),
        }
    }
}

/// Lock-free direct-mapped hierarchical `cpu.weight` scale cache (`cgroup_id < 2^48`).
///
/// Readers validate the seqlock sequence and full 64-bit generation atomically,
/// so `set_limit(cpu_weight)` and `delete_cgroup` invalidate every cached entry in
/// one atomic store without locking, zeroing, or 24-bit generation wrap.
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

/// Returns the current committed cgroup hierarchical `cpu.weight` generation.
#[inline]
pub fn cpu_weight_generation() -> u64 {
    CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire)
}

/// Returns the in-progress publishing generation (`== cpu_weight_generation()`
/// when no weight publication is mid-flight).
#[inline]
pub fn cpu_weight_publishing_generation() -> u64 {
    CGROUP_WEIGHT_PUBLISHING_GEN.load(Ordering::Acquire)
}

/// Returns the non-zero commit-stage generation while Phase 1 has finished
/// populating transition slots and the commit point is sampling/publishing
/// `pub_mono_ns` (0 otherwise — A8-MAJOR-01 / B8-01 / C8-M3).
#[inline]
pub fn cpu_weight_commit_stage() -> u64 {
    CGROUP_WEIGHT_COMMIT_STAGE.load(Ordering::Acquire)
}

/// Atomically read a coherent `(committed_gen, commit_stage)` snapshot.
///
/// Revalidates `CGROUP_WEIGHT_COMMITTED_GEN` after loading
/// `CGROUP_WEIGHT_COMMIT_STAGE` so a publication that commits AND clears
/// `commit_stage` between the two loads can NEVER return `(old_gen, 0)`
/// (A9-MAJOR-01 / B9-03 / C9-M1).
#[inline]
pub fn weight_pub_snapshot() -> (u64, u64) {
    let (com, stage, _) = weight_pub_snapshot_with_seq_inner(|| {});
    (com, stage)
}

/// Atomically read a coherent `(committed_gen, commit_stage, active_pub_seq)`
/// snapshot so buffering during `CGROUP_WEIGHT_COMMIT_STAGE` can never pair a
/// non-zero `commit_stage` with a cleared `active_pub_seq == 0` when the
/// publisher clears `CGROUP_WEIGHT_ACTIVE_PUB_SEQ` immediately after exiting
/// commit stage (A15-1 / B15-04).
#[inline]
pub fn weight_pub_snapshot_with_seq() -> (u64, u64, u64) {
    weight_pub_snapshot_with_seq_inner(|| {})
}

#[inline]
fn weight_pub_snapshot_with_seq_inner(mut on_after_first_load: impl FnMut()) -> (u64, u64, u64) {
    loop {
        let com1 = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
        on_after_first_load();
        let stage1 = CGROUP_WEIGHT_COMMIT_STAGE.load(Ordering::Acquire);
        let seq1 = if stage1 != 0 {
            CGROUP_WEIGHT_ACTIVE_PUB_SEQ.load(Ordering::Acquire)
        } else {
            0
        };
        let stage2 = CGROUP_WEIGHT_COMMIT_STAGE.load(Ordering::Acquire);
        let seq2 = if stage2 != 0 {
            CGROUP_WEIGHT_ACTIVE_PUB_SEQ.load(Ordering::Acquire)
        } else {
            0
        };
        core::sync::atomic::fence(Ordering::Acquire);
        let com2 = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
        if com1 == com2 && stage1 == stage2 && seq1 == seq2 && (stage1 == 0 || seq1 != 0) {
            return (com1, stage1, seq1);
        }
        core::hint::spin_loop();
    }
}

/// Hosted test helper allowing deterministic interleaving between the first
/// committed-generation load and the commit-stage load (C10-M5).
#[cfg(test)]
pub fn weight_pub_snapshot_with_hook(on_after_first_load: impl FnMut()) -> (u64, u64) {
    let (com, stage, _) = weight_pub_snapshot_with_seq_inner(on_after_first_load);
    (com, stage)
}

/// Hosted test helper returning a quiescent publication-state snapshot under
/// `CPU_WEIGHT_PUBLISH_LOCK` so unrelated concurrent `delete_cgroup` bumps
/// cannot race post-unwind assertions (C10-m1).
#[cfg(test)]
pub fn weight_pub_quiescent_state_for_test() -> (u64, u64, u64, u64) {
    let _pub_guard = CPU_WEIGHT_PUBLISH_LOCK.lock();
    (
        CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire),
        CGROUP_WEIGHT_PUBLISHING_GEN.load(Ordering::Acquire),
        CGROUP_WEIGHT_COMMIT_STAGE.load(Ordering::Acquire),
        PUBLISHING_ROOT_CGROUP_ID.load(Ordering::Acquire),
    )
}

#[inline]
fn invalidate_weight_scale_cache(cgroup_id: CgroupId) {
    if cgroup_id == 0 || cgroup_id >= CGROUP_WEIGHT_ID48_LIMIT {
        return;
    }
    let idx = (cgroup_id as usize) & (CGROUP_WEIGHT_CACHE_SLOTS - 1);
    let slot = &CGROUP_WEIGHT_SCALE_CACHE[idx];
    without_irqs_cgroup(|| loop {
        let s = slot.seq.load(Ordering::Acquire);
        if (s & 1) != 0 {
            core::hint::spin_loop();
            continue;
        }
        if slot
            .seq
            .compare_exchange(s, s.wrapping_add(1), Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            slot.gen.store(0, Ordering::Relaxed);
            slot.id_and_scale.store(0, Ordering::Relaxed);
            slot.last_pub_mono_ns.store(u64::MAX, Ordering::Relaxed);
            slot.seq.store(s.wrapping_add(2), Ordering::Release);
            break;
        }
    });
}

/// Hosted test helper clearing the direct-mapped weight-scale cache entry for
/// `cgroup_id` so committed-scale fallback regressions deterministically force
/// a cache miss (C10-M6).
#[cfg(test)]
pub fn invalidate_weight_scale_cache_for_test(cgroup_id: CgroupId) {
    invalidate_weight_scale_cache(cgroup_id);
}

/// Hosted test helper holding `cgroup_id`'s per-cgroup history `slot.seq` odd
/// across `f` so slot-level seqlock contention paths can be exercised
/// deterministically (`C34-M2 / C35-M2`).
#[cfg(test)]
pub fn with_weight_hist_slot_odd_seq_for_test<R>(cgroup_id: CgroupId, f: impl FnOnce() -> R) -> R {
    let _pub_guard = CPU_WEIGHT_PUBLISH_LOCK.lock();
    let slot_idx = lookup_weight_hist_slot_lockfree(cgroup_id)
        .ok()
        .flatten()
        .expect("cgroup_id must have an allocated WEIGHT_HIST_SLOTS entry");
    let _odd_guard = test_odd_seq_tracker::Guard::enter();
    let slot = &WEIGHT_HIST_SLOTS[slot_idx];
    struct SlotSeqGuard(&'static CgroupWeightHistorySlot, u64);
    impl Drop for SlotSeqGuard {
        fn drop(&mut self) {
            self.0.seq.store(self.1.wrapping_add(2), Ordering::Release);
        }
    }
    let s = slot.seq.load(Ordering::Acquire);
    slot.seq.store(s.wrapping_add(1), Ordering::Release);
    core::sync::atomic::fence(Ordering::Release);
    let _guard = SlotSeqGuard(slot, s);
    f()
}

/// Returns the current global publication attempt sequence counter (`#[cfg(test)]`
/// helper for deterministic rollback-ABA verification — `A26-1 / B26-01 / C26-m2`).
#[cfg(test)]
pub fn weight_pub_seq_for_test() -> u64 {
    CGROUP_WEIGHT_PUB_SEQ.load(Ordering::Acquire)
}

#[cfg(test)]
static ROLLBACK_BEFORE_RESTORE_PUB_SEQ: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static ROLLBACK_BEFORE_RESTORE_PUB_GEN: AtomicU64 = AtomicU64::new(0);

/// Returns `(pub_seq, publishing_gen)` captured inside `WeightPubRollbackGuard::drop`
/// immediately BEFORE `CGROUP_WEIGHT_PUBLISHING_GEN` is restored to quiescent
/// `prev_com_gen` (`A27-8 / B27-07 / C27-m2`).
#[cfg(test)]
pub fn rollback_before_restore_pub_gen_snapshot_for_test() -> (u64, u64) {
    (
        ROLLBACK_BEFORE_RESTORE_PUB_SEQ.load(Ordering::Acquire),
        ROLLBACK_BEFORE_RESTORE_PUB_GEN.load(Ordering::Acquire),
    )
}

/// Hold `CGROUP_REGISTRY.write()` across `f` so exhausted-pool fallback tests
/// can deterministically exercise simultaneous `WEIGHT_HIST_INDEX_SEQ` +
/// `CGROUP_REGISTRY` write contention (`C26-M4`).
#[cfg(test)]
pub fn with_cgroup_registry_write_lock<R>(f: impl FnOnce() -> R) -> R {
    let _guard = CGROUP_REGISTRY.write();
    f()
}

/// Returns the active commit-stage attempt sequence (`0` when quiescent).
#[inline]
pub fn weight_active_pub_seq() -> u64 {
    CGROUP_WEIGHT_ACTIVE_PUB_SEQ.load(Ordering::Acquire)
}

/// Lock-free lookup of the **committed** publication monotonic timestamp for
/// `gen`, if recorded and committed in `WEIGHT_GEN_PUB_MONO` (A8-MAJOR-01 /
/// B8-01 / C8-M3).
#[inline]
pub fn weight_gen_pub_mono_ns(gen: u64) -> Option<u64> {
    read_weight_gen_pub_mono(gen)
}

/// Lock-free lookup of staged or committed publication metadata
/// `(pub_mono_ns, pub_seq, is_committed)` for `gen`, distinguishing transient
/// seqlock contention (`Err(())`) from confirmed absence (`Ok(None)`).
#[inline]
pub fn try_weight_gen_staged_pub_info(gen: u64) -> Result<Option<(u64, u64, bool)>, ()> {
    read_weight_gen_pub_info_checked(gen)
}

/// Replay-safe publication metadata lookup (`B-07 / A-07 / B29-10 / C29-M1`):
/// consults the lock-free `WEIGHT_GEN_PUB_MONO` ring first, and ONLY on
/// `Ok(None)` while unresolved weight work is pending checks
/// `WEIGHT_PUB_MONO_EVICTED_ARCHIVE`. Returns `Err(())` (unavailable) if OOM
/// ever dropped `gen <= dropped_max_gen` so unavailable history is NEVER
/// misclassified as an aborted publication.
#[inline]
pub fn try_weight_gen_committed_or_archived_pub_info(
    gen: u64,
) -> Result<Option<(u64, u64, bool)>, ()> {
    try_weight_gen_committed_or_archived_pub_info_inner(gen, false)
}

/// Blocking-leaf-archive variant of
/// [`try_weight_gen_committed_or_archived_pub_info`] for non-spinning
/// publisher-context exhausted-pool FIFO draining (`A40-01 / B40-02`).
#[inline]
pub fn try_weight_gen_committed_or_archived_pub_info_blocking(
    gen: u64,
) -> Result<Option<(u64, u64, bool)>, ()> {
    try_weight_gen_committed_or_archived_pub_info_inner(gen, true)
}

#[inline]
fn try_weight_gen_committed_or_archived_pub_info_inner(
    gen: u64,
    block_on_arch: bool,
) -> Result<Option<(u64, u64, bool)>, ()> {
    if let Some(info) = read_weight_gen_pub_info_checked(gen)? {
        return Ok(Some(info));
    }
    if gen == 0 || crate::sched_policy::unresolved_weight_pending_count() == 0 {
        return Ok(None);
    }
    without_irqs_cgroup(|| {
        let arch = if block_on_arch {
            if let Some(g) = WEIGHT_PUB_MONO_EVICTED_ARCHIVE.try_lock() {
                g
            } else {
                #[cfg(test)]
                let _ = BLOCKING_PUB_MONO_ARCH_CONTENDED.fetch_update(
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                    |v| Some(v.saturating_add(1)),
                );
                WEIGHT_PUB_MONO_EVICTED_ARCHIVE.lock()
            }
        } else if let Some(g) = WEIGHT_PUB_MONO_EVICTED_ARCHIVE.try_lock() {
            g
        } else {
            return Err(());
        };
        if arch.epoch != archive_state_epoch(WEIGHT_ARCHIVE_STATE.load(Ordering::Acquire)) {
            return Ok(None);
        }
        if let Some((pub_mono_ns, pub_seq)) = arch.lookup_gen(gen) {
            return Ok(Some((pub_mono_ns, pub_seq, true)));
        }
        if gen <= arch.dropped_max_gen {
            return Err(());
        }
        Ok(None)
    })
}

/// Lock-free lookup of staged or committed publication metadata
/// `(pub_mono_ns, pub_seq, is_committed)` for `gen` (A10-MAJOR-02..03 /
/// B10-04..05 / C10-M2..M3).
#[inline]
pub fn weight_gen_staged_pub_info(gen: u64) -> Option<(u64, u64, bool)> {
    read_weight_gen_pub_info(gen)
}

/// Lock-free lookup of the committed publication sequence for `gen`, returning
/// `Err(())` on transient seqlock contention (`Ok(None)` iff confirmed
/// uncommitted or aborted — A12-5).
#[inline]
pub fn try_weight_gen_committed_seq(gen: u64) -> Result<Option<u64>, ()> {
    read_weight_gen_pub_info_checked(gen)
        .map(|opt| opt.and_then(|(_, seq, committed)| committed.then_some(seq)))
}

/// Lock-free lookup of the committed publication sequence for `gen` (`None` if
/// `gen` has not committed or was aborted).
#[inline]
pub fn weight_gen_committed_seq(gen: u64) -> Option<u64> {
    read_weight_gen_pub_info(gen).and_then(|(_, seq, committed)| committed.then_some(seq))
}

#[cfg(test)]
pub fn with_weight_gen_pub_mono_odd_seq<R>(gen: u64, f: impl FnOnce() -> R) -> R {
    let _pub_guard = CPU_WEIGHT_PUBLISH_LOCK.lock();
    with_weight_gen_pub_mono_odd_seq_already_locked(gen, f)
}

#[cfg(test)]
pub fn with_weight_gen_pub_mono_odd_seq_already_locked<R>(gen: u64, f: impl FnOnce() -> R) -> R {
    let _odd_guard = test_odd_seq_tracker::Guard::enter();
    let slot = &WEIGHT_GEN_PUB_MONO[(gen as usize) & (WEIGHT_GEN_PUB_MONO_CAP - 1)];
    struct SeqGuard(&'static WeightGenPubMonoSlot, u64);
    impl Drop for SeqGuard {
        fn drop(&mut self) {
            self.0.seq.store(self.1.wrapping_add(2), Ordering::Release);
        }
    }
    let s = slot.seq.load(Ordering::Acquire);
    slot.seq.store(s.wrapping_add(1), Ordering::Release);
    core::sync::atomic::fence(Ordering::Release);
    let _guard = SeqGuard(slot, s);
    f()
}

#[cfg(test)]
pub fn with_cgroup_registry_write_lock_for_test<R>(f: impl FnOnce() -> R) -> R {
    let _guard = CGROUP_REGISTRY.write();
    f()
}

/// Shared production write-once full-64-bit future-clamp installation on
/// `CgroupWeightHistorySlot` (caller holds `without_irqs_cgroup` with
/// `slot.seq` odd — `B36-05 / B38-05 / C38-m1`).
#[inline]
fn install_slot_future_clamp_once_odd_seq_locked(
    slot: &CgroupWeightHistorySlot,
    prev_gen: u64,
    prev_scale: u32,
) -> bool {
    if prev_scale == 0 || slot.future_clamp_prev_scale.load(Ordering::Relaxed) != 0 {
        return false;
    }
    slot.future_clamp_prev_gen
        .store(prev_gen, Ordering::Relaxed);
    slot.future_clamp_prev_scale
        .store(prev_scale, Ordering::Relaxed);
    let _ = FUTURE_CLAMP_CGROUP_COUNT.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |c| {
        Some(c.saturating_add(1))
    });
    true
}

/// Test-only isolated helper installing a write-once full-64-bit future clamp
/// `(prev_gen, prev_scale)` on one test cgroup via the shared production
/// slot-installation primitive WITHOUT mutating global generation counters or
/// `WEIGHT_GEN_PUB_MONO` (`B36-05 / B37-04 / C37-M2 / C37-m1 / B38-05 / C38-m1`).
#[cfg(test)]
pub fn install_future_clamp_for_test(cgroup_id: CgroupId, prev_gen: u64, prev_scale: u32) -> bool {
    let _pub_guard = CPU_WEIGHT_PUBLISH_LOCK.lock();
    let Some(node) = lookup_cgroup(cgroup_id) else {
        return false;
    };
    let Ok(Some(slot_idx)) = lookup_weight_hist_slot_lockfree(cgroup_id) else {
        return false;
    };
    let slot = &WEIGHT_HIST_SLOTS[slot_idx];
    let installed = without_irqs_cgroup(|| {
        let s = slot.seq.load(Ordering::Acquire);
        slot.seq.store(s.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::Release);
        let ok = install_slot_future_clamp_once_odd_seq_locked(slot, prev_gen, prev_scale);
        slot.seq.store(s.wrapping_add(2), Ordering::Release);
        ok
    });
    if installed {
        node.record_future_clamp_once(prev_gen, prev_scale);
        invalidate_weight_scale_cache(cgroup_id);
    }
    installed
}

#[cfg(test)]
pub fn with_weight_hist_index_odd_seq<R>(f: impl FnOnce() -> R) -> R {
    let _pub_guard = CPU_WEIGHT_PUBLISH_LOCK.lock();
    with_weight_hist_index_odd_seq_already_locked(f)
}

#[cfg(test)]
pub fn with_weight_hist_index_odd_seq_already_locked<R>(f: impl FnOnce() -> R) -> R {
    let _odd_guard = test_odd_seq_tracker::Guard::enter();
    struct HistSeqGuard(u64);
    impl Drop for HistSeqGuard {
        fn drop(&mut self) {
            WEIGHT_HIST_INDEX_SEQ.store(self.0.wrapping_add(2), Ordering::Release);
        }
    }
    let s = WEIGHT_HIST_INDEX_SEQ.load(Ordering::Acquire);
    WEIGHT_HIST_INDEX_SEQ.store(s.wrapping_add(1), Ordering::Release);
    core::sync::atomic::fence(Ordering::Release);
    let _guard = HistSeqGuard(s);
    f()
}

#[inline]
fn weight_hist_hash(cgroup_id: CgroupId) -> usize {
    ((cgroup_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 51) as usize & WEIGHT_HIST_INDEX_MASK
}

/// Record a staged (`committed == false`) or committed (`committed == true`)
/// publication timestamp in `WEIGHT_GEN_PUB_MONO[gen & 255]`.
///
/// Double-buffered staging (`A27-3 / B27-05`): staging writes ONLY `staged_*`
/// without mutating committed `gen`, `prev_gen`, or `prev2_gen`; abort simply
/// clears `staged_gen = 0`; commit shifts `prev -> prev2`, `gen -> prev`,
/// writes `(gen, pub_mono_ns, pub_seq)` into `gen`, and clears `staged_gen = 0`.
#[inline]
fn record_weight_gen_pub_mono_locked(gen: u64, pub_mono_ns: u64, pub_seq: u64, committed: bool) {
    let slot_idx = (gen as usize) & (WEIGHT_GEN_PUB_MONO_CAP - 1);
    let slot = &WEIGHT_GEN_PUB_MONO[slot_idx];
    // Archive any soon-to-be-evicted `prev2` BEFORE entering `without_irqs_cgroup`
    // and BEFORE incrementing `slot.seq` odd (`A-11 / B29-14`), so `slot.seq`
    // odd..even executes 100% pure atomic stores with ZERO nested locks!
    if committed {
        let old_gen = slot.gen.load(Ordering::Relaxed);
        if old_gen != 0 && old_gen != gen {
            let old_prev_gen = slot.prev_gen.load(Ordering::Relaxed);
            if old_prev_gen != 0 {
                let old_prev2_gen = slot.prev2_gen.load(Ordering::Relaxed);
                if old_prev2_gen != 0 && crate::sched_policy::unresolved_weight_pending_count() > 0
                {
                    let old_prev2_mono = slot.prev2_pub_mono_ns.load(Ordering::Relaxed);
                    let old_prev2_seq = slot.prev2_pub_seq.load(Ordering::Relaxed);
                    archive_evicted_pub_mono_process_ctx(ArchivedPubMono {
                        gen: old_prev2_gen,
                        pub_mono_ns: old_prev2_mono,
                        pub_seq: old_prev2_seq,
                    });
                }
            }
        }
    }
    without_irqs_cgroup(|| {
        let s = slot.seq.load(Ordering::Acquire);
        slot.seq.store(s.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::Release);
        if !committed {
            slot.staged_gen.store(gen, Ordering::Relaxed);
            slot.staged_pub_mono_ns
                .store(pub_mono_ns, Ordering::Relaxed);
            slot.staged_pub_seq.store(pub_seq, Ordering::Relaxed);
        } else {
            let old_gen = slot.gen.load(Ordering::Relaxed);
            if old_gen != 0 && old_gen != gen {
                let old_prev_gen = slot.prev_gen.load(Ordering::Relaxed);
                if old_prev_gen != 0 {
                    slot.prev2_gen.store(old_prev_gen, Ordering::Relaxed);
                    slot.prev2_pub_mono_ns.store(
                        slot.prev_pub_mono_ns.load(Ordering::Relaxed),
                        Ordering::Relaxed,
                    );
                    slot.prev2_pub_seq
                        .store(slot.prev_pub_seq.load(Ordering::Relaxed), Ordering::Relaxed);
                }
                slot.prev_gen.store(old_gen, Ordering::Relaxed);
                slot.prev_pub_mono_ns
                    .store(slot.pub_mono_ns.load(Ordering::Relaxed), Ordering::Relaxed);
                slot.prev_pub_seq
                    .store(slot.pub_seq.load(Ordering::Relaxed), Ordering::Relaxed);
            }
            slot.gen.store(gen, Ordering::Relaxed);
            slot.pub_mono_ns.store(pub_mono_ns, Ordering::Relaxed);
            slot.pub_seq.store(pub_seq, Ordering::Relaxed);
            slot.staged_gen.store(0, Ordering::Relaxed);
            slot.staged_pub_mono_ns.store(0, Ordering::Relaxed);
            slot.staged_pub_seq.store(0, Ordering::Relaxed);
        }
        slot.seq.store(s.wrapping_add(2), Ordering::Release);
    });
}

#[inline]
fn clear_staged_weight_gen_pub_mono_locked(gen: u64, pub_seq: u64) {
    if gen == 0 {
        return;
    }
    let slot_idx = (gen as usize) & (WEIGHT_GEN_PUB_MONO_CAP - 1);
    let slot = &WEIGHT_GEN_PUB_MONO[slot_idx];
    without_irqs_cgroup(|| {
        if slot.staged_gen.load(Ordering::Relaxed) == gen
            && slot.staged_pub_seq.load(Ordering::Relaxed) == pub_seq
        {
            let s = slot.seq.load(Ordering::Acquire);
            slot.seq.store(s.wrapping_add(1), Ordering::Release);
            core::sync::atomic::fence(Ordering::Release);
            slot.staged_gen.store(0, Ordering::Relaxed);
            slot.staged_pub_mono_ns.store(0, Ordering::Relaxed);
            slot.staged_pub_seq.store(0, Ordering::Relaxed);
            slot.seq.store(s.wrapping_add(2), Ordering::Release);
        }
    });
}

#[inline]
fn read_weight_gen_pub_info_checked(gen: u64) -> Result<Option<(u64, u64, bool)>, ()> {
    if gen == 0 {
        return Ok(None);
    }
    let slot = &WEIGHT_GEN_PUB_MONO[(gen as usize) & (WEIGHT_GEN_PUB_MONO_CAP - 1)];
    for _ in 0..8 {
        let s1 = slot.seq.load(Ordering::Acquire);
        if (s1 & 1) != 0 {
            core::hint::spin_loop();
            continue;
        }
        let sg = slot.staged_gen.load(Ordering::Relaxed);
        let smono = slot.staged_pub_mono_ns.load(Ordering::Relaxed);
        let sseq = slot.staged_pub_seq.load(Ordering::Relaxed);
        let g = slot.gen.load(Ordering::Relaxed);
        let mono = slot.pub_mono_ns.load(Ordering::Relaxed);
        let pub_seq = slot.pub_seq.load(Ordering::Relaxed);
        let pg = slot.prev_gen.load(Ordering::Relaxed);
        let pmono = slot.prev_pub_mono_ns.load(Ordering::Relaxed);
        let pseq = slot.prev_pub_seq.load(Ordering::Relaxed);
        let p2g = slot.prev2_gen.load(Ordering::Relaxed);
        let p2mono = slot.prev2_pub_mono_ns.load(Ordering::Relaxed);
        let p2seq = slot.prev2_pub_seq.load(Ordering::Relaxed);
        core::sync::atomic::fence(Ordering::Acquire);
        let s2 = slot.seq.load(Ordering::Acquire);
        if s1 == s2 {
            if sg == gen {
                return Ok(Some((smono, sseq, false)));
            }
            if g == gen {
                return Ok(Some((mono, pub_seq, true)));
            }
            if pg == gen {
                return Ok(Some((pmono, pseq, true)));
            }
            if p2g == gen {
                return Ok(Some((p2mono, p2seq, true)));
            }
            return Ok(None);
        }
        core::hint::spin_loop();
    }
    Err(())
}

#[inline]
fn read_weight_gen_pub_info(gen: u64) -> Option<(u64, u64, bool)> {
    read_weight_gen_pub_info_checked(gen).ok().flatten()
}

#[inline]
fn read_weight_gen_pub_mono(gen: u64) -> Option<u64> {
    read_weight_gen_pub_info(gen).and_then(|(mono, _, committed)| committed.then_some(mono))
}

/// Lock-free `(min_mono, max_mono)` bounds across all committed weight
/// publications in `(old_weight_gen..=up_to_gen]`, read strictly from
/// `WEIGHT_GEN_PUB_MONO` (never touches `WEIGHT_HIST_INDEX_SEQ` or
/// `WEIGHT_HIST_SLOTS`).
///
/// Returns:
/// - `Some(None)` if zero weight transitions exist in the range (quiescent bumps
///   or `up_to_gen <= old_weight_gen`).
/// - `Some(Some((min_mono, max_mono)))` with exact min/max timestamps.
/// - `None` if `up_to_gen - old_weight_gen > 256` or any slot is staged/contended.
///
/// Uses an inclusive range iterator to avoid overflow at `u64::MAX` (`B24-04`).
#[inline]
pub fn try_committed_weight_pub_mono_bounds_after(
    old_weight_gen: u64,
    up_to_gen: u64,
) -> Option<Option<(u64, u64)>> {
    if up_to_gen <= old_weight_gen {
        return Some(None);
    }
    let span = up_to_gen - old_weight_gen;
    if span > WEIGHT_GEN_PUB_MONO_CAP as u64 {
        return None;
    }
    let mut bounds: Option<(u64, u64)> = None;
    for g in (old_weight_gen + 1)..=up_to_gen {
        match read_weight_gen_pub_info_checked(g) {
            Ok(Some((mono, _, true))) => {
                bounds = Some(match bounds {
                    Some((mn, mx)) => (mn.min(mono), mx.max(mono)),
                    None => (mono, mono),
                });
            }
            // Quiescent generation bump (e.g. `delete_cgroup`) has no
            // weight-transition timestamp; since `span <= WEIGHT_GEN_PUB_MONO_CAP`
            // and callers verify `commit_stage == 0`, `g + 256` cannot have
            // evicted `g`.
            Ok(None) => {}
            Ok(Some((_, _, false))) | Err(()) => return None,
        }
    }
    Some(bounds)
}

/// Lock-free probe of `WEIGHT_HIST_INDEX` returning:
/// - `Ok(Some(slot_idx))` when `cgroup_id` has an active history slot
/// - `Ok(None)` when `cgroup_id` has no history slot (`cgroup_id == 0` or not yet allocated)
/// - `Err(())` when a table rehash is in progress OR `cgroup_id >= 2^48`
///   (fail closed — B10-M03)
#[inline]
fn lookup_weight_hist_slot_lockfree(cgroup_id: CgroupId) -> Result<Option<usize>, ()> {
    if cgroup_id == 0 {
        return Ok(None);
    }
    if cgroup_id >= CGROUP_WEIGHT_ID48_LIMIT {
        return Err(());
    }
    let s1 = WEIGHT_HIST_INDEX_SEQ.load(Ordering::Acquire);
    if (s1 & 1) != 0 {
        return Err(());
    }
    let bank = WEIGHT_HIST_ACTIVE_BANK.load(Ordering::Acquire) & 1;
    let index = &WEIGHT_HIST_INDEX_BANKS[bank];
    let start = weight_hist_hash(cgroup_id);
    let mut found = None;
    for probe in 0..WEIGHT_HIST_INDEX_CAP {
        let idx = (start + probe) & WEIGHT_HIST_INDEX_MASK;
        let entry = index[idx].load(Ordering::Acquire);
        if entry == WEIGHT_HIST_INDEX_EMPTY {
            break;
        }
        if entry != WEIGHT_HIST_INDEX_TOMBSTONE && (entry >> 16) == cgroup_id {
            let slot_plus_one = (entry & 0xFFFF) as usize;
            if slot_plus_one >= 1 && slot_plus_one <= MAX_CGROUPS {
                found = Some(slot_plus_one - 1);
            }
            break;
        }
    }
    core::sync::atomic::fence(Ordering::Acquire);
    let s2 = WEIGHT_HIST_INDEX_SEQ.load(Ordering::Acquire);
    if s1 != s2 {
        return Err(());
    }
    Ok(found)
}

/// Compact `WEIGHT_HIST_INDEX_BANKS` under `CPU_WEIGHT_PUBLISH_LOCK` by
/// rebuilding the inactive bank WITH INTERRUPTS ENABLED and publishing it in a
/// 3-instruction IRQ-disabled bank flip (`A24-6`).
fn rehash_weight_hist_index_locked() {
    let cur_bank = WEIGHT_HIST_ACTIVE_BANK.load(Ordering::Relaxed) & 1;
    let next_bank = cur_bank ^ 1;
    let next_index = &WEIGHT_HIST_INDEX_BANKS[next_bank];
    for entry in next_index.iter() {
        entry.store(WEIGHT_HIST_INDEX_EMPTY, Ordering::Relaxed);
    }
    for (slot_idx, slot) in WEIGHT_HIST_SLOTS.iter().enumerate() {
        let cid = slot.cgroup_id.load(Ordering::Relaxed);
        if cid == 0 || cid >= CGROUP_WEIGHT_ID48_LIMIT {
            continue;
        }
        let start = weight_hist_hash(cid);
        let packed = (cid << 16) | ((slot_idx as u64) + 1);
        for probe in 0..WEIGHT_HIST_INDEX_CAP {
            let idx = (start + probe) & WEIGHT_HIST_INDEX_MASK;
            if next_index[idx].load(Ordering::Relaxed) == WEIGHT_HIST_INDEX_EMPTY {
                next_index[idx].store(packed, Ordering::Relaxed);
                break;
            }
        }
    }
    without_irqs_cgroup(|| {
        let s = WEIGHT_HIST_INDEX_SEQ.load(Ordering::Acquire);
        WEIGHT_HIST_INDEX_SEQ.store(s.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::Release);
        WEIGHT_HIST_ACTIVE_BANK.store(next_bank, Ordering::Release);
        WEIGHT_HIST_TOMBSTONES.store(0, Ordering::Relaxed);
        WEIGHT_HIST_INDEX_SEQ.store(s.wrapping_add(2), Ordering::Release);
    });
}

/// Find or allocate the dedicated `WEIGHT_HIST_SLOTS` slot for `cgroup_id`
/// (caller MUST hold `CPU_WEIGHT_PUBLISH_LOCK`). Returns `(slot_idx, was_new_slot)`.
///
/// Accepts an optional already-held `CGROUP_REGISTRY` reference so callers
/// holding `CGROUP_REGISTRY.write()` (such as `new_child_with_fault`) never
/// re-acquire `CGROUP_REGISTRY` (B10-01 / B10-02 / B10-06).
fn ensure_weight_hist_slot_with_registry_locked(
    cgroup_id: CgroupId,
    existing_registry: Option<&AdmittedMap<CgroupId, CgroupArc>>,
) -> Option<(usize, bool)> {
    if cgroup_id == 0 || cgroup_id >= CGROUP_WEIGHT_ID48_LIMIT {
        return None;
    }
    // Check existing index entry first.
    let active_bank = WEIGHT_HIST_ACTIVE_BANK.load(Ordering::Relaxed) & 1;
    let active_index = &WEIGHT_HIST_INDEX_BANKS[active_bank];
    let start = weight_hist_hash(cgroup_id);
    let mut first_tombstone: Option<usize> = None;
    let mut insert_idx: Option<usize> = None;
    for probe in 0..WEIGHT_HIST_INDEX_CAP {
        let idx = (start + probe) & WEIGHT_HIST_INDEX_MASK;
        let entry = active_index[idx].load(Ordering::Relaxed);
        if entry == WEIGHT_HIST_INDEX_EMPTY {
            insert_idx = Some(first_tombstone.unwrap_or(idx));
            break;
        }
        if entry == WEIGHT_HIST_INDEX_TOMBSTONE {
            if first_tombstone.is_none() {
                first_tombstone = Some(idx);
            }
            continue;
        }
        if (entry >> 16) == cgroup_id {
            let slot_plus_one = (entry & 0xFFFF) as usize;
            if slot_plus_one >= 1 && slot_plus_one <= MAX_CGROUPS {
                return Some((slot_plus_one - 1, false));
            }
        }
    }

    // Allocate a free slot from `WEIGHT_HIST_SLOTS`.
    let mut free_slot = WEIGHT_HIST_SLOTS
        .iter()
        .position(|s| s.cgroup_id.load(Ordering::Relaxed) == 0);
    if free_slot.is_none() {
        // Defensive sweep: reclaim any slot whose cgroup is no longer in
        // `CGROUP_REGISTRY` (lock order: `CPU_WEIGHT_PUBLISH_LOCK` -> `CGROUP_REGISTRY`).
        let mut sweep = |registry: &AdmittedMap<CgroupId, CgroupArc>| {
            for (idx, slot) in WEIGHT_HIST_SLOTS.iter().enumerate() {
                let cid = slot.cgroup_id.load(Ordering::Relaxed);
                if cid != 0 && !registry.contains_key(&cid) {
                    without_irqs_cgroup(|| {
                        let s = slot.seq.load(Ordering::Acquire);
                        slot.seq.store(s.wrapping_add(1), Ordering::Release);
                        core::sync::atomic::fence(Ordering::Release);
                        slot.cgroup_id.store(0, Ordering::Relaxed);
                        slot.evicted_max_gen.store(0, Ordering::Relaxed);
                        slot.initial_gen.store(0, Ordering::Relaxed);
                        slot.initial_scale.store(0, Ordering::Relaxed);
                        slot.len.store(0, Ordering::Relaxed);
                        slot.write_idx.store(0, Ordering::Relaxed);
                        slot.quota_active.store(0, Ordering::Relaxed);
                        slot.staged_gen.store(0, Ordering::Relaxed);
                        slot.staged_scale.store(0, Ordering::Relaxed);
                        slot.prev_evicted_gen.store(0, Ordering::Relaxed);
                        slot.prev_evicted_prev_max.store(0, Ordering::Relaxed);
                        slot.prev_evicted_scale.store(0, Ordering::Relaxed);
                        slot.prev_evicted_pub_mono_ns.store(0, Ordering::Relaxed);
                        slot.prev_evicted_pub_mono_valid.store(0, Ordering::Relaxed);
                        slot.prev2_evicted_gen.store(0, Ordering::Relaxed);
                        slot.prev2_evicted_prev_max.store(0, Ordering::Relaxed);
                        slot.prev2_evicted_scale.store(0, Ordering::Relaxed);
                        slot.prev2_evicted_pub_mono_ns.store(0, Ordering::Relaxed);
                        slot.prev2_evicted_pub_mono_valid
                            .store(0, Ordering::Relaxed);
                        slot.pre_ring_gen.store(0, Ordering::Relaxed);
                        slot.pre_ring_prev_max.store(0, Ordering::Relaxed);
                        slot.pre_ring_scale.store(0, Ordering::Relaxed);
                        slot.pre_ring_pub_mono_ns.store(0, Ordering::Relaxed);
                        slot.pre_ring_before_scale.store(0, Ordering::Relaxed);
                        slot.pre_ring_before_pub_mono_ns.store(0, Ordering::Relaxed);
                        slot.pre_ring_floor_gen.store(0, Ordering::Relaxed);
                        slot.pre_ring_floor_scale.store(0, Ordering::Relaxed);
                        slot.pre_ring_floor_pub_mono_ns.store(0, Ordering::Relaxed);
                        slot.future_clamp_prev_gen.store(0, Ordering::Relaxed);
                        slot.future_clamp_prev_scale.store(0, Ordering::Relaxed);
                        for k in 0..WEIGHT_HIST_PER_CG_CAP {
                            slot.pub_mono_ns[k].store(0, Ordering::Relaxed);
                            slot.pub_mono_valid[k].store(0, Ordering::Relaxed);
                        }
                        slot.seq.store(s.wrapping_add(2), Ordering::Release);
                    });
                    if free_slot.is_none() {
                        free_slot = Some(idx);
                    }
                }
            }
        };
        if let Some(reg) = existing_registry {
            sweep(reg);
        } else {
            let registry = CGROUP_REGISTRY.read();
            sweep(&registry);
        }
        rehash_weight_hist_index_locked();
        insert_idx = None;
    }

    let slot_idx = free_slot?;
    let slot = &WEIGHT_HIST_SLOTS[slot_idx];
    without_irqs_cgroup(|| {
        let s = slot.seq.load(Ordering::Acquire);
        slot.seq.store(s.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::Release);
        slot.cgroup_id.store(cgroup_id, Ordering::Relaxed);
        slot.evicted_max_gen.store(0, Ordering::Relaxed);
        slot.initial_gen.store(0, Ordering::Relaxed);
        slot.initial_scale.store(0, Ordering::Relaxed);
        slot.len.store(0, Ordering::Relaxed);
        slot.write_idx.store(0, Ordering::Relaxed);
        slot.quota_active.store(0, Ordering::Relaxed);
        slot.staged_gen.store(0, Ordering::Relaxed);
        slot.staged_scale.store(0, Ordering::Relaxed);
        slot.prev_evicted_gen.store(0, Ordering::Relaxed);
        slot.prev_evicted_prev_max.store(0, Ordering::Relaxed);
        slot.prev_evicted_scale.store(0, Ordering::Relaxed);
        slot.prev_evicted_pub_mono_ns.store(0, Ordering::Relaxed);
        slot.prev_evicted_pub_mono_valid.store(0, Ordering::Relaxed);
        slot.prev2_evicted_gen.store(0, Ordering::Relaxed);
        slot.prev2_evicted_prev_max.store(0, Ordering::Relaxed);
        slot.prev2_evicted_scale.store(0, Ordering::Relaxed);
        slot.prev2_evicted_pub_mono_ns.store(0, Ordering::Relaxed);
        slot.prev2_evicted_pub_mono_valid
            .store(0, Ordering::Relaxed);
        slot.pre_ring_gen.store(0, Ordering::Relaxed);
        slot.pre_ring_prev_max.store(0, Ordering::Relaxed);
        slot.pre_ring_scale.store(0, Ordering::Relaxed);
        slot.pre_ring_pub_mono_ns.store(0, Ordering::Relaxed);
        slot.pre_ring_before_scale.store(0, Ordering::Relaxed);
        slot.pre_ring_before_pub_mono_ns.store(0, Ordering::Relaxed);
        slot.pre_ring_floor_gen.store(0, Ordering::Relaxed);
        slot.pre_ring_floor_scale.store(0, Ordering::Relaxed);
        slot.pre_ring_floor_pub_mono_ns.store(0, Ordering::Relaxed);
        slot.future_clamp_prev_gen.store(0, Ordering::Relaxed);
        slot.future_clamp_prev_scale.store(0, Ordering::Relaxed);
        for k in 0..WEIGHT_HIST_PER_CG_CAP {
            slot.pub_mono_ns[k].store(0, Ordering::Relaxed);
            slot.pub_mono_valid[k].store(0, Ordering::Relaxed);
        }
        slot.seq.store(s.wrapping_add(2), Ordering::Release);
    });

    if let Some(idx) = insert_idx {
        let cur_index =
            &WEIGHT_HIST_INDEX_BANKS[WEIGHT_HIST_ACTIVE_BANK.load(Ordering::Relaxed) & 1];
        let was_tombstone = cur_index[idx].load(Ordering::Relaxed) == WEIGHT_HIST_INDEX_TOMBSTONE;
        let packed = (cgroup_id << 16) | ((slot_idx as u64) + 1);
        cur_index[idx].store(packed, Ordering::Release);
        if was_tombstone {
            let _ =
                WEIGHT_HIST_TOMBSTONES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                    Some(v.saturating_sub(1))
                });
        }
    } else {
        rehash_weight_hist_index_locked();
    }
    // Mirror the slot index onto `CgroupNode` so exhausted-pool exact
    // split fallback can locate `WEIGHT_HIST_SLOTS[slot_idx]` even when
    // `WEIGHT_HIST_INDEX_SEQ` is contended (`A25-2 / B25-02 / C25-M1`).
    let slot_plus_one = (slot_idx + 1) as u16;
    if let Some(reg) = existing_registry {
        if let Some(node) = reg.get(&cgroup_id) {
            node.weight_hist_slot_plus_one
                .store(slot_plus_one, Ordering::Release);
        }
    } else {
        let registry = CGROUP_REGISTRY.read();
        if let Some(node) = registry.get(&cgroup_id) {
            node.weight_hist_slot_plus_one
                .store(slot_plus_one, Ordering::Release);
        }
    }
    Some((slot_idx, true))
}

fn ensure_weight_hist_slot_locked(cgroup_id: CgroupId) -> Option<usize> {
    ensure_weight_hist_slot_with_registry_locked(cgroup_id, None).map(|(idx, _)| idx)
}

/// Initialize a newly published child cgroup's dedicated slot atomically with
/// its inherited committed weight baseline `(com_gen, inherited_scale)` and
/// non-root `quota_active` mirror while holding `CPU_WEIGHT_PUBLISH_LOCK` ->
/// `CGROUP_REGISTRY.write()` (B10-01 / B10-02 / B10-06).
fn init_new_cgroup_slot_with_registry_locked(
    cgroup_id: CgroupId,
    com_gen: u64,
    inherited_scale: u64,
    quota_active: bool,
    registry: &AdmittedMap<CgroupId, CgroupArc>,
) {
    let Some((slot_idx, _)) =
        ensure_weight_hist_slot_with_registry_locked(cgroup_id, Some(registry))
    else {
        if quota_active {
            QUOTA_ACTIVE_OVERFLOW.store(true, Ordering::Release);
        }
        return;
    };
    let slot = &WEIGHT_HIST_SLOTS[slot_idx];
    without_irqs_cgroup(|| {
        let s = slot.seq.load(Ordering::Acquire);
        slot.seq.store(s.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::Release);
        slot.initial_gen.store(com_gen.max(1), Ordering::Relaxed);
        slot.initial_scale.store(
            inherited_scale.min(u32::MAX as u64) as u32,
            Ordering::Relaxed,
        );
        slot.quota_active
            .store(u8::from(quota_active), Ordering::Relaxed);
        slot.seq.store(s.wrapping_add(2), Ordering::Release);
    });
}

/// Stage one per-cgroup hierarchical weight transition into `cgroup_id`'s
/// double-buffered `(staged_gen, staged_scale)` slot without mutating ANY
/// committed ring entry or shadow (`A27-3 / B27-05 / B27-02 / C27-M2`),
/// retaining `node` for lock-free commit-point future-clamp installation
/// (`B36-01`).
fn record_weight_transition_locked(
    cgroup_id: CgroupId,
    gen: u64,
    new_scale: u64,
    node: Option<CgroupArc>,
) {
    let Some((slot_idx, _)) = ensure_weight_hist_slot_with_registry_locked(cgroup_id, None) else {
        WEIGHT_HIST_OVERFLOW_GEN.store(gen, Ordering::Release);
        return;
    };
    let dropped_prev = {
        let mut staged = WEIGHT_HIST_STAGED.lock();
        if staged.len < MAX_CGROUPS {
            let idx = staged.len;
            staged.slot_indices[idx] = slot_idx as u16;
            let prev = core::mem::replace(&mut staged.nodes[idx], node);
            staged.len = idx + 1;
            prev
        } else {
            node
        }
    };
    drop(dropped_prev);
    let slot = &WEIGHT_HIST_SLOTS[slot_idx];
    without_irqs_cgroup(|| {
        let s = slot.seq.load(Ordering::Acquire);
        slot.seq.store(s.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::Release);
        slot.staged_gen.store(gen, Ordering::Relaxed);
        slot.staged_scale
            .store(new_scale.min(u32::MAX as u64) as u32, Ordering::Relaxed);
        slot.seq.store(s.wrapping_add(2), Ordering::Release);
    });
}

/// Atomically promote every Phase-1 staged transition into its per-cgroup
/// committed ring with `pub_mono_ns` (`pub_mono_valid = 1`), preserving two
/// committed-evicted shadows (`prev_evicted_*`, `prev2_evicted_*`) across
/// commit BEFORE exposing global committed state (`B25-04 / B26-04 / A27-3`).
///
/// Acquires ZERO `CGROUP_REGISTRY` locks while `CGROUP_WEIGHT_COMMIT_STAGE != 0`
/// (`B36-01`), using pre-resolved `staged.nodes[i]` handles captured in Phase 1.
fn commit_weight_hist_staged_locked(published_gen: u64, pub_mono_ns: u64, raw_exec_now_ns: u64) {
    let regressed_clock = raw_exec_now_ns < pub_mono_ns;
    let staged = WEIGHT_HIST_STAGED.lock();
    for i in 0..staged.len {
        let slot = &WEIGHT_HIST_SLOTS[staged.slot_indices[i] as usize];
        // Pre-archive any soon-to-be-evicted `prev2_evicted` BEFORE entering
        // `without_irqs_cgroup` and BEFORE marking `slot.seq` odd (`A-11 /
        // B29-14 / B32-02`). Pass `slot`'s existing `pre_ring` baseline so
        // `CgroupHistArchive` preserves it across this and future promotions!
        if slot.staged_gen.load(Ordering::Relaxed) == published_gen
            && (slot.len.load(Ordering::Relaxed) as usize) >= WEIGHT_HIST_PER_CG_CAP
            && slot.prev_evicted_gen.load(Ordering::Relaxed) != 0
        {
            let old_prev2_gen = slot.prev2_evicted_gen.load(Ordering::Relaxed);
            if old_prev2_gen != 0 {
                let slot_clamped = slot.future_clamp_prev_scale.load(Ordering::Relaxed) != 0;
                if crate::sched_policy::unresolved_weight_pending_count() > 0
                    || slot_clamped
                    || regressed_clock
                {
                    let cid = slot.cgroup_id.load(Ordering::Relaxed);
                    let old_prev2_scale = slot.prev2_evicted_scale.load(Ordering::Relaxed);
                    let old_prev2_mono = slot.prev2_evicted_pub_mono_ns.load(Ordering::Relaxed);
                    let old_prev2_valid = slot.prev2_evicted_pub_mono_valid.load(Ordering::Relaxed);
                    let prev_pre_ring = PreRingBaseline {
                        gen: slot.pre_ring_gen.load(Ordering::Relaxed),
                        prev_max: slot.pre_ring_prev_max.load(Ordering::Relaxed),
                        scale: slot.pre_ring_scale.load(Ordering::Relaxed),
                        pub_mono_ns: slot.pre_ring_pub_mono_ns.load(Ordering::Relaxed),
                        before_scale: slot.pre_ring_before_scale.load(Ordering::Relaxed),
                        before_pub_mono_ns: slot
                            .pre_ring_before_pub_mono_ns
                            .load(Ordering::Relaxed),
                        floor_gen: slot.pre_ring_floor_gen.load(Ordering::Relaxed),
                        floor_scale: slot.pre_ring_floor_scale.load(Ordering::Relaxed),
                        floor_pub_mono_ns: slot.pre_ring_floor_pub_mono_ns.load(Ordering::Relaxed),
                    };
                    archive_evicted_weight_transitions_batch_process_ctx(
                        &[ArchivedWeightTransition {
                            cgroup_id: cid,
                            gen: old_prev2_gen,
                            pub_mono_ns: old_prev2_mono,
                            new_scale: old_prev2_scale,
                            pub_mono_valid: old_prev2_valid,
                        }],
                        (prev_pre_ring.gen != 0).then_some(prev_pre_ring),
                    );
                } else {
                    let cid = slot.cgroup_id.load(Ordering::Relaxed);
                    note_unarchived_cg_hist_eviction(cid, old_prev2_gen);
                }
            }
        }
        let mut reg_clamp_to_mirror: Option<(u64, u32)> = None;
        without_irqs_cgroup(|| {
            if slot.staged_gen.load(Ordering::Relaxed) == published_gen {
                let s = slot.seq.load(Ordering::Acquire);
                slot.seq.store(s.wrapping_add(1), Ordering::Release);
                core::sync::atomic::fence(Ordering::Release);
                let new_scale = slot.staged_scale.load(Ordering::Relaxed);
                let cur_len = slot.len.load(Ordering::Relaxed) as usize;
                let cur_write_idx = slot.write_idx.load(Ordering::Relaxed);
                // Record write-once full-64-bit future canonical weight clamp
                // (`B32-07 / A-03 / A-04 / B36-01 / B36-05`) BEFORE pushing
                // the new entry so `prev_scale` captures the exact prior
                // committed scale and is NEVER cleared globally!
                if regressed_clock && slot.future_clamp_prev_scale.load(Ordering::Relaxed) == 0 {
                    let prev_scale = if cur_len > 0 {
                        let last_pos = ((cur_write_idx as usize) + WEIGHT_HIST_PER_CG_CAP - 1)
                            & (WEIGHT_HIST_PER_CG_CAP - 1);
                        slot.scales[last_pos].load(Ordering::Relaxed)
                    } else {
                        let init_s = slot.initial_scale.load(Ordering::Relaxed);
                        if init_s != 0 {
                            init_s
                        } else {
                            100
                        }
                    };
                    let prev_gen = published_gen.saturating_sub(1);
                    if install_slot_future_clamp_once_odd_seq_locked(slot, prev_gen, prev_scale) {
                        reg_clamp_to_mirror = Some((prev_gen, prev_scale));
                    }
                }
                let pos = (cur_write_idx as usize) & (WEIGHT_HIST_PER_CG_CAP - 1);
                if cur_len >= WEIGHT_HIST_PER_CG_CAP {
                    let displaced_gen = slot.gens[pos].load(Ordering::Relaxed);
                    let displaced_scale = slot.scales[pos].load(Ordering::Relaxed);
                    let displaced_mono = slot.pub_mono_ns[pos].load(Ordering::Relaxed);
                    let displaced_valid = slot.pub_mono_valid[pos].load(Ordering::Relaxed);
                    let old_evicted_max = slot.evicted_max_gen.load(Ordering::Relaxed);
                    let old_prev_gen = slot.prev_evicted_gen.load(Ordering::Relaxed);
                    if old_prev_gen != 0 {
                        let old_prev2_gen = slot.prev2_evicted_gen.load(Ordering::Relaxed);
                        if old_prev2_gen != 0 {
                            let displaced_pre_gen = slot.pre_ring_gen.load(Ordering::Relaxed);
                            if displaced_pre_gen != 0 {
                                let prev_before_gen =
                                    slot.pre_ring_prev_max.load(Ordering::Relaxed);
                                let prev_before_scale =
                                    slot.pre_ring_before_scale.load(Ordering::Relaxed);
                                let prev_before_mono =
                                    slot.pre_ring_before_pub_mono_ns.load(Ordering::Relaxed);
                                if prev_before_gen != 0 && prev_before_scale != 0 {
                                    slot.pre_ring_floor_gen
                                        .store(prev_before_gen, Ordering::Relaxed);
                                    slot.pre_ring_floor_scale
                                        .store(prev_before_scale, Ordering::Relaxed);
                                    slot.pre_ring_floor_pub_mono_ns
                                        .store(prev_before_mono, Ordering::Relaxed);
                                }
                                slot.pre_ring_before_scale.store(
                                    slot.pre_ring_scale.load(Ordering::Relaxed),
                                    Ordering::Relaxed,
                                );
                                slot.pre_ring_before_pub_mono_ns.store(
                                    slot.pre_ring_pub_mono_ns.load(Ordering::Relaxed),
                                    Ordering::Relaxed,
                                );
                            } else {
                                let init_s = slot.initial_scale.load(Ordering::Relaxed);
                                slot.pre_ring_before_scale.store(
                                    if init_s != 0 { init_s } else { 100 },
                                    Ordering::Relaxed,
                                );
                                slot.pre_ring_before_pub_mono_ns.store(0, Ordering::Relaxed);
                                slot.pre_ring_floor_gen.store(0, Ordering::Relaxed);
                                slot.pre_ring_floor_scale.store(0, Ordering::Relaxed);
                                slot.pre_ring_floor_pub_mono_ns.store(0, Ordering::Relaxed);
                            }
                            slot.pre_ring_gen.store(old_prev2_gen, Ordering::Relaxed);
                            slot.pre_ring_prev_max.store(
                                slot.prev2_evicted_prev_max.load(Ordering::Relaxed),
                                Ordering::Relaxed,
                            );
                            slot.pre_ring_scale.store(
                                slot.prev2_evicted_scale.load(Ordering::Relaxed),
                                Ordering::Relaxed,
                            );
                            slot.pre_ring_pub_mono_ns.store(
                                slot.prev2_evicted_pub_mono_ns.load(Ordering::Relaxed),
                                Ordering::Relaxed,
                            );
                        }
                        slot.prev2_evicted_gen
                            .store(old_prev_gen, Ordering::Relaxed);
                        slot.prev2_evicted_prev_max.store(
                            slot.prev_evicted_prev_max.load(Ordering::Relaxed),
                            Ordering::Relaxed,
                        );
                        slot.prev2_evicted_scale.store(
                            slot.prev_evicted_scale.load(Ordering::Relaxed),
                            Ordering::Relaxed,
                        );
                        slot.prev2_evicted_pub_mono_ns.store(
                            slot.prev_evicted_pub_mono_ns.load(Ordering::Relaxed),
                            Ordering::Relaxed,
                        );
                        slot.prev2_evicted_pub_mono_valid.store(
                            slot.prev_evicted_pub_mono_valid.load(Ordering::Relaxed),
                            Ordering::Relaxed,
                        );
                    }
                    slot.prev_evicted_gen
                        .store(displaced_gen, Ordering::Relaxed);
                    slot.prev_evicted_prev_max
                        .store(old_evicted_max, Ordering::Relaxed);
                    slot.prev_evicted_scale
                        .store(displaced_scale, Ordering::Relaxed);
                    slot.prev_evicted_pub_mono_ns
                        .store(displaced_mono, Ordering::Relaxed);
                    slot.prev_evicted_pub_mono_valid
                        .store(displaced_valid, Ordering::Relaxed);
                    if displaced_gen > old_evicted_max {
                        slot.evicted_max_gen.store(displaced_gen, Ordering::Relaxed);
                    }
                }
                slot.gens[pos].store(published_gen, Ordering::Relaxed);
                slot.scales[pos].store(new_scale, Ordering::Relaxed);
                slot.pub_mono_ns[pos].store(pub_mono_ns, Ordering::Relaxed);
                slot.pub_mono_valid[pos].store(1, Ordering::Relaxed);
                slot.write_idx.store(
                    ((pos + 1) & (WEIGHT_HIST_PER_CG_CAP - 1)) as u8,
                    Ordering::Relaxed,
                );
                slot.len.store(
                    cur_len.saturating_add(1).min(WEIGHT_HIST_PER_CG_CAP) as u8,
                    Ordering::Relaxed,
                );
                slot.staged_gen.store(0, Ordering::Relaxed);
                slot.staged_scale.store(0, Ordering::Relaxed);
                slot.seq.store(s.wrapping_add(2), Ordering::Release);
            }
        });
        if let (Some(node), Some((prev_gen, prev_scale))) =
            (staged.nodes[i].as_ref(), reg_clamp_to_mirror)
        {
            node.record_future_clamp_once(prev_gen, prev_scale);
        }
    }
}

fn clear_weight_hist_undo_locked() {
    loop {
        let mut batch: [Option<CgroupArc>; 16] = [const { None }; 16];
        let mut taken = 0usize;
        {
            let mut staged = WEIGHT_HIST_STAGED.lock();
            while staged.len > 0 && taken < batch.len() {
                let idx = staged.len - 1;
                staged.len = idx;
                batch[taken] = staged.nodes[idx].take();
                taken += 1;
            }
        }
        drop(batch);
        if taken == 0 {
            break;
        }
    }
}

/// Discard every tentative Phase-1 `(staged_gen, staged_scale)` entry on abort
/// (committed ring & shadows were NEVER mutated — `A27-3 / B27-05 / C27-M2`).
fn rollback_weight_hist_undo_locked() {
    loop {
        let mut batch: [Option<CgroupArc>; 16] = [const { None }; 16];
        let mut taken = 0usize;
        {
            let mut staged = WEIGHT_HIST_STAGED.lock();
            while staged.len > 0 && taken < batch.len() {
                let idx = staged.len - 1;
                staged.len = idx;
                let slot = &WEIGHT_HIST_SLOTS[staged.slot_indices[idx] as usize];
                batch[taken] = staged.nodes[idx].take();
                taken += 1;
                without_irqs_cgroup(|| {
                    let s = slot.seq.load(Ordering::Acquire);
                    slot.seq.store(s.wrapping_add(1), Ordering::Release);
                    core::sync::atomic::fence(Ordering::Release);
                    slot.staged_gen.store(0, Ordering::Relaxed);
                    slot.staged_scale.store(0, Ordering::Relaxed);
                    slot.seq.store(s.wrapping_add(2), Ordering::Release);
                });
            }
        }
        drop(batch);
        if taken == 0 {
            break;
        }
    }
}

/// Retire a deleted cgroup's history slot (caller MUST hold
/// `CPU_WEIGHT_PUBLISH_LOCK` and MUST NOT hold `CGROUP_REGISTRY`).
fn retire_cgroup_weight_history_locked(cgroup_id: CgroupId) {
    if cgroup_id == 0 || cgroup_id >= CGROUP_WEIGHT_ID48_LIMIT {
        return;
    }
    let active_index =
        &WEIGHT_HIST_INDEX_BANKS[WEIGHT_HIST_ACTIVE_BANK.load(Ordering::Relaxed) & 1];
    let start = weight_hist_hash(cgroup_id);
    for probe in 0..WEIGHT_HIST_INDEX_CAP {
        let idx = (start + probe) & WEIGHT_HIST_INDEX_MASK;
        let entry = active_index[idx].load(Ordering::Relaxed);
        if entry == WEIGHT_HIST_INDEX_EMPTY {
            return;
        }
        if entry != WEIGHT_HIST_INDEX_TOMBSTONE && (entry >> 16) == cgroup_id {
            let slot_plus_one = (entry & 0xFFFF) as usize;
            if slot_plus_one >= 1 && slot_plus_one <= MAX_CGROUPS {
                let slot = &WEIGHT_HIST_SLOTS[slot_plus_one - 1];
                // Publish ALL committed transitions of this retired cgroup into
                // `WEIGHT_HIST_EVICTED_ARCHIVE` in a SINGLE atomic lock hold
                // strictly BEFORE tombstoning `WEIGHT_HIST_INDEX` or zeroing
                // `slot`, eliminating any SMP visibility gap between live-slot
                // withdrawal and archive visibility (`A31-03 / B31-04 / B30-06`).
                if crate::sched_policy::unresolved_weight_pending_count() > 0 {
                    let mut to_archive = [ArchivedWeightTransition {
                        cgroup_id: 0,
                        gen: 0,
                        pub_mono_ns: 0,
                        new_scale: 0,
                        pub_mono_valid: 0,
                    }; WEIGHT_HIST_PER_CG_CAP + 2];
                    let mut n_arch = 0usize;
                    let p2_g = slot.prev2_evicted_gen.load(Ordering::Relaxed);
                    if p2_g != 0 {
                        to_archive[n_arch] = ArchivedWeightTransition {
                            cgroup_id,
                            gen: p2_g,
                            pub_mono_ns: slot.prev2_evicted_pub_mono_ns.load(Ordering::Relaxed),
                            new_scale: slot.prev2_evicted_scale.load(Ordering::Relaxed),
                            pub_mono_valid: slot
                                .prev2_evicted_pub_mono_valid
                                .load(Ordering::Relaxed),
                        };
                        n_arch += 1;
                    }
                    let p1_g = slot.prev_evicted_gen.load(Ordering::Relaxed);
                    if p1_g != 0 {
                        to_archive[n_arch] = ArchivedWeightTransition {
                            cgroup_id,
                            gen: p1_g,
                            pub_mono_ns: slot.prev_evicted_pub_mono_ns.load(Ordering::Relaxed),
                            new_scale: slot.prev_evicted_scale.load(Ordering::Relaxed),
                            pub_mono_valid: slot
                                .prev_evicted_pub_mono_valid
                                .load(Ordering::Relaxed),
                        };
                        n_arch += 1;
                    }
                    let stored =
                        (slot.len.load(Ordering::Relaxed) as usize).min(WEIGHT_HIST_PER_CG_CAP);
                    let oldest = ((slot.write_idx.load(Ordering::Relaxed) as usize)
                        + WEIGHT_HIST_PER_CG_CAP
                        - stored)
                        & (WEIGHT_HIST_PER_CG_CAP - 1);
                    for offset in 0..stored {
                        let pos = (oldest + offset) & (WEIGHT_HIST_PER_CG_CAP - 1);
                        let g = slot.gens[pos].load(Ordering::Relaxed);
                        if g != 0 {
                            to_archive[n_arch] = ArchivedWeightTransition {
                                cgroup_id,
                                gen: g,
                                pub_mono_ns: slot.pub_mono_ns[pos].load(Ordering::Relaxed),
                                new_scale: slot.scales[pos].load(Ordering::Relaxed),
                                pub_mono_valid: slot.pub_mono_valid[pos].load(Ordering::Relaxed),
                            };
                            n_arch += 1;
                        }
                    }
                    let slot_pre_ring = PreRingBaseline {
                        gen: slot.pre_ring_gen.load(Ordering::Relaxed),
                        prev_max: slot.pre_ring_prev_max.load(Ordering::Relaxed),
                        scale: slot.pre_ring_scale.load(Ordering::Relaxed),
                        pub_mono_ns: slot.pre_ring_pub_mono_ns.load(Ordering::Relaxed),
                        before_scale: slot.pre_ring_before_scale.load(Ordering::Relaxed),
                        before_pub_mono_ns: slot
                            .pre_ring_before_pub_mono_ns
                            .load(Ordering::Relaxed),
                        floor_gen: slot.pre_ring_floor_gen.load(Ordering::Relaxed),
                        floor_scale: slot.pre_ring_floor_scale.load(Ordering::Relaxed),
                        floor_pub_mono_ns: slot.pre_ring_floor_pub_mono_ns.load(Ordering::Relaxed),
                    };
                    archive_evicted_weight_transitions_batch_process_ctx(
                        &to_archive[..n_arch],
                        (slot_pre_ring.gen != 0).then_some(slot_pre_ring),
                    );
                }
                let was_clamped = slot.future_clamp_prev_scale.load(Ordering::Relaxed) != 0;
                active_index[idx].store(WEIGHT_HIST_INDEX_TOMBSTONE, Ordering::Release);
                without_irqs_cgroup(|| {
                    let s = slot.seq.load(Ordering::Acquire);
                    slot.seq.store(s.wrapping_add(1), Ordering::Release);
                    core::sync::atomic::fence(Ordering::Release);
                    slot.cgroup_id.store(0, Ordering::Relaxed);
                    slot.evicted_max_gen.store(0, Ordering::Relaxed);
                    slot.initial_gen.store(0, Ordering::Relaxed);
                    slot.initial_scale.store(0, Ordering::Relaxed);
                    slot.len.store(0, Ordering::Relaxed);
                    slot.write_idx.store(0, Ordering::Relaxed);
                    slot.quota_active.store(0, Ordering::Relaxed);
                    slot.staged_gen.store(0, Ordering::Relaxed);
                    slot.staged_scale.store(0, Ordering::Relaxed);
                    slot.prev_evicted_gen.store(0, Ordering::Relaxed);
                    slot.prev_evicted_prev_max.store(0, Ordering::Relaxed);
                    slot.prev_evicted_scale.store(0, Ordering::Relaxed);
                    slot.prev_evicted_pub_mono_ns.store(0, Ordering::Relaxed);
                    slot.prev_evicted_pub_mono_valid.store(0, Ordering::Relaxed);
                    slot.prev2_evicted_gen.store(0, Ordering::Relaxed);
                    slot.prev2_evicted_prev_max.store(0, Ordering::Relaxed);
                    slot.prev2_evicted_scale.store(0, Ordering::Relaxed);
                    slot.prev2_evicted_pub_mono_ns.store(0, Ordering::Relaxed);
                    slot.prev2_evicted_pub_mono_valid
                        .store(0, Ordering::Relaxed);
                    slot.pre_ring_gen.store(0, Ordering::Relaxed);
                    slot.pre_ring_prev_max.store(0, Ordering::Relaxed);
                    slot.pre_ring_scale.store(0, Ordering::Relaxed);
                    slot.pre_ring_pub_mono_ns.store(0, Ordering::Relaxed);
                    slot.pre_ring_before_scale.store(0, Ordering::Relaxed);
                    slot.pre_ring_before_pub_mono_ns.store(0, Ordering::Relaxed);
                    slot.pre_ring_floor_gen.store(0, Ordering::Relaxed);
                    slot.pre_ring_floor_scale.store(0, Ordering::Relaxed);
                    slot.pre_ring_floor_pub_mono_ns.store(0, Ordering::Relaxed);
                    slot.future_clamp_prev_gen.store(0, Ordering::Relaxed);
                    slot.future_clamp_prev_scale.store(0, Ordering::Relaxed);
                    for k in 0..WEIGHT_HIST_PER_CG_CAP {
                        slot.pub_mono_ns[k].store(0, Ordering::Relaxed);
                        slot.pub_mono_valid[k].store(0, Ordering::Relaxed);
                    }
                    slot.seq.store(s.wrapping_add(2), Ordering::Release);
                });
                if was_clamped {
                    let _ = FUTURE_CLAMP_CGROUP_COUNT.fetch_update(
                        Ordering::AcqRel,
                        Ordering::Relaxed,
                        |c| Some(c.saturating_sub(1)),
                    );
                }
            } else {
                active_index[idx].store(WEIGHT_HIST_INDEX_TOMBSTONE, Ordering::Release);
            }
            let tombs = WEIGHT_HIST_TOMBSTONES
                .load(Ordering::Relaxed)
                .saturating_add(1);
            WEIGHT_HIST_TOMBSTONES.store(tombs, Ordering::Relaxed);
            if tombs >= WEIGHT_HIST_TOMBSTONE_REHASH_THRESHOLD {
                rehash_weight_hist_index_locked();
            }
            return;
        }
    }
}

/// Collect up to `out.len()` committed hierarchical weight transitions for
/// `cgroup_id` with `after_gen < tr.gen <= up_to_gen` in ascending publication
/// order.
///
/// Completely lock-free (ZERO `CGROUP_REGISTRY` acquisition, safe from IRQ
/// context and under held PCB locks). Because every live cgroup owns a
/// dedicated slot in `WEIGHT_HIST_SLOTS` and `CGROUP_WEIGHT_COMMITTED_GEN`
/// only advances AFTER Phase 1 records all affected subtree cgroups and their
/// publication timestamp, `(0, true)` for `up_to_gen <= committed_gen`
/// mathematically proves `cgroup_id` had no committed transition in
/// `(after_gen..=up_to_gen]` (A7-MAJOR-01 / A7-MAJOR-02 / B7-01 / B7-02 /
/// C7-M1 / C7-M2).
/// Lock-free collection of up to `out.len()` committed hierarchical weight
/// transitions for `cgroup_id` with `after_gen < tr.gen <= up_to_gen` in
/// ascending publication order, distinguishing **transient seqlock contention**
/// (`Err(())` on `WEIGHT_HIST_INDEX_SEQ`, slot seqlock, slot retirement race,
/// or `WEIGHT_GEN_PUB_MONO` seqlock) from definitive snapshots
/// (`Ok((count, complete))`, including permanent ring overflow/eviction —
/// `A20-2 / B20-02`).
pub fn try_collect_weight_transitions_after(
    cgroup_id: CgroupId,
    after_gen: u64,
    up_to_gen: u64,
    out: &mut [WeightTransition],
) -> Result<(usize, bool), ()> {
    let (n, complete_hist, output_full) =
        try_collect_weight_transitions_after_paged(cgroup_id, after_gen, up_to_gen, out)?;
    Ok((n, complete_hist && !output_full))
}

/// Paginated weight-transition query result including optional post-eviction
/// baseline `(pre_ring_scale, pre_ring_gen, pre_ring_pub_mono_ns)` so callers
/// can prove an execution interval starting at `start_ns >= pre_ring_pub_mono_ns`
/// lies strictly after all unarchived evictions (`A31-05`).
#[derive(Clone, Copy, Default)]
pub struct WeightTransitionPage {
    pub count: usize,
    pub complete: bool,
    pub output_full: bool,
    pub pre_ring_scale: u64,
    pub pre_ring_gen: u64,
    pub pre_ring_prev_max: u64,
    pub pre_ring_pub_mono_ns: u64,
    pub pre_ring_before_scale: u64,
    pub pre_ring_before_pub_mono_ns: u64,
    pub pre_ring_floor_gen: u64,
    pub pre_ring_floor_scale: u64,
    pub pre_ring_floor_pub_mono_ns: u64,
}

/// Paginated O(log C + log K + out.len()) lookup of archived transitions for
/// `cgroup_id` in `(after_gen..=arch_limit]` (`A30-09 / B30-05 / B30-06 /
/// B30-11 / A31-12`). When `block_on_arch` is `true` (exhausted-pool recovery),
/// acquires the strict leaf archive lock directly under `without_irqs_cgroup`
/// so transient archive contention cannot force cached-weight fallback (`B30-05`).
fn collect_archived_weight_transitions_paged(
    cgroup_id: CgroupId,
    after_gen: u64,
    arch_limit: u64,
    out: &mut [WeightTransition],
    count: &mut usize,
    prefer_slot_mono: bool,
    block_on_arch: bool,
) -> Result<(bool, bool, PreRingBaseline), ()> {
    let resolve_mono = |g: u64, slot_mono: u64, slot_valid: u8| -> Result<Option<u64>, ()> {
        if prefer_slot_mono && slot_valid != 0 {
            return Ok(Some(slot_mono));
        }
        match read_weight_gen_pub_info_checked(g) {
            Ok(Some((mono, _, true))) => Ok(Some(mono)),
            Ok(Some((_, _, false))) => Ok(None),
            Ok(None) if slot_valid != 0 => Ok(Some(slot_mono)),
            Ok(None) => Ok(None),
            Err(()) => Err(()),
        }
    };
    without_irqs_cgroup(|| {
        let arch = if block_on_arch {
            if let Some(g) = WEIGHT_HIST_EVICTED_ARCHIVE.try_lock() {
                g
            } else {
                #[cfg(test)]
                let _ = BLOCKING_HIST_ARCH_CONTENDED.fetch_update(
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                    |v| Some(v.saturating_add(1)),
                );
                WEIGHT_HIST_EVICTED_ARCHIVE.lock()
            }
        } else if let Some(g) = WEIGHT_HIST_EVICTED_ARCHIVE.try_lock() {
            g
        } else {
            return Err(());
        };
        if arch.epoch != archive_state_epoch(WEIGHT_ARCHIVE_STATE.load(Ordering::Acquire)) {
            return Ok((false, false, PreRingBaseline::default()));
        }
        let Ok(cg_idx) = arch.by_cg.binary_search_by_key(&cgroup_id, |&(id, _)| id) else {
            return Ok((false, false, PreRingBaseline::default()));
        };
        let cg_arch = &arch.by_cg[cg_idx].1;
        let active_n = cg_arch.meta.active_chunks.load(Ordering::Relaxed);
        if active_n == 0 {
            return Ok((false, false, PreRingBaseline::default()));
        }
        let pre_arch = cg_arch.pre_arch_baseline();
        let active_chunks = &cg_arch.chunks[..active_n];
        let cg_unarch = cg_arch.meta.cg_unarchived_max_gen.load(Ordering::Relaxed);
        let mut arch_complete = arch.dropped_max_gen <= after_gen && cg_unarch <= after_gen;
        let mut full = false;
        let mut emitted_pre_arch = false;
        // If `pre_arch` itself lies strictly inside `(after_gen..=arch_limit]`
        // and had NO unarchived eviction before it (`pre_arch.prev_max <=
        // after_gen`), emit it directly as the first transition (`B32-01 / B32-02`)!
        if !arch_complete
            && pre_arch.gen > after_gen
            && pre_arch.gen <= arch_limit
            && pre_arch.scale != 0
            && pre_arch.prev_max <= after_gen
            && arch.dropped_max_gen <= pre_arch.gen
            && cg_unarch <= pre_arch.gen
        {
            if *count < out.len() {
                out[*count] = WeightTransition {
                    gen: pre_arch.gen,
                    pub_mono_ns: pre_arch.pub_mono_ns,
                    new_scale: pre_arch.scale as u64,
                };
                *count += 1;
                emitted_pre_arch = true;
                arch_complete = true;
            } else {
                return Ok((true, true, PreRingBaseline::default()));
            }
        }
        let start_chunk = active_chunks.partition_point(|c: &Arc<AtomicHistChunk>| {
            c.last_gen().is_some_and(|g| g <= after_gen)
        });
        for ch in &active_chunks[start_chunk..] {
            let ch_len = ch.len.load(Ordering::Relaxed);
            let start_pos = ch.first_pos_after(after_gen);
            for pos in start_pos..ch_len {
                let e = &ch.entries[pos];
                let e_gen = e.gen.load(Ordering::Relaxed);
                if e_gen > arch_limit {
                    let ret_pre = if !arch_complete && !emitted_pre_arch && pre_arch.gen > after_gen
                    {
                        pre_arch
                    } else {
                        PreRingBaseline::default()
                    };
                    return Ok((arch_complete, full, ret_pre));
                }
                let e_mono = e.pub_mono_ns.load(Ordering::Relaxed);
                let e_valid = e.pub_mono_valid.load(Ordering::Relaxed);
                let e_scale = e.new_scale.load(Ordering::Relaxed);
                let Some(mono) = resolve_mono(e_gen, e_mono, e_valid)? else {
                    arch_complete = false;
                    continue;
                };
                if *count < out.len() {
                    out[*count] = WeightTransition {
                        gen: e_gen,
                        pub_mono_ns: mono,
                        new_scale: e_scale as u64,
                    };
                    *count += 1;
                } else {
                    full = true;
                    let ret_pre = if !arch_complete && !emitted_pre_arch && pre_arch.gen > after_gen
                    {
                        pre_arch
                    } else {
                        PreRingBaseline::default()
                    };
                    return Ok((arch_complete, full, ret_pre));
                }
            }
        }
        let ret_pre = if !arch_complete && !emitted_pre_arch && pre_arch.gen > after_gen {
            pre_arch
        } else {
            PreRingBaseline::default()
        };
        Ok((arch_complete, full, ret_pre))
    })
}

/// Paginated lock-free transition collector returning
/// `(count, complete_history, output_full)` (`A-08 / B29-08`): distinguishes
/// output-buffer capacity exhaustion (`output_full == true`, caller continues
/// with `after_gen = out[count - 1].gen`) from genuinely missing/evicted
/// history (`complete_history == false`).
pub fn try_collect_weight_transitions_after_paged(
    cgroup_id: CgroupId,
    after_gen: u64,
    up_to_gen: u64,
    out: &mut [WeightTransition],
) -> Result<(usize, bool, bool), ()> {
    let page = try_collect_weight_transitions_after_paged_with_baseline(
        cgroup_id, after_gen, up_to_gen, out,
    )?;
    Ok((page.count, page.complete, page.output_full))
}

pub fn try_collect_weight_transitions_after_paged_with_baseline(
    cgroup_id: CgroupId,
    after_gen: u64,
    up_to_gen: u64,
    out: &mut [WeightTransition],
) -> Result<WeightTransitionPage, ()> {
    if cgroup_id == 0 || after_gen >= up_to_gen {
        return Ok(WeightTransitionPage {
            complete: true,
            ..Default::default()
        });
    }
    if cgroup_id >= CGROUP_WEIGHT_ID48_LIMIT {
        return Ok(WeightTransitionPage::default());
    }
    if WEIGHT_HIST_OVERFLOW_GEN.load(Ordering::Acquire) > after_gen {
        return Ok(WeightTransitionPage::default());
    }
    let mut slot_idx_opt = None;
    for _ in 0..4 {
        match lookup_weight_hist_slot_lockfree(cgroup_id) {
            Ok(Some(idx)) => {
                slot_idx_opt = Some(idx);
                break;
            }
            Ok(None) => {
                // Deleted cgroup (`B30-06 / A31-03 / B31-04 / B32-02`): retirement
                // publishes the complete archived history + `pre_arch` baseline
                // BEFORE tombstoning `WEIGHT_HIST_INDEX`.
                if crate::sched_policy::unresolved_weight_pending_count() > 0 {
                    let mut count = 0usize;
                    let (arch_ok, arch_full, arch_pre) = collect_archived_weight_transitions_paged(
                        cgroup_id, after_gen, up_to_gen, out, &mut count, false, false,
                    )?;
                    let valid_pre = !arch_ok
                        && arch_pre.gen > after_gen
                        && arch_pre.gen <= up_to_gen
                        && arch_pre.scale != 0;
                    if count > 0 || arch_ok || valid_pre {
                        return Ok(WeightTransitionPage {
                            count,
                            complete: arch_ok,
                            output_full: arch_full,
                            pre_ring_scale: if valid_pre { arch_pre.scale as u64 } else { 0 },
                            pre_ring_gen: if valid_pre { arch_pre.gen } else { 0 },
                            pre_ring_prev_max: if valid_pre { arch_pre.prev_max } else { 0 },
                            pre_ring_pub_mono_ns: if valid_pre { arch_pre.pub_mono_ns } else { 0 },
                            pre_ring_before_scale: if valid_pre {
                                arch_pre.before_scale as u64
                            } else {
                                0
                            },
                            pre_ring_before_pub_mono_ns: if valid_pre {
                                arch_pre.before_pub_mono_ns
                            } else {
                                0
                            },
                            pre_ring_floor_gen: if valid_pre { arch_pre.floor_gen } else { 0 },
                            pre_ring_floor_scale: if valid_pre {
                                arch_pre.floor_scale as u64
                            } else {
                                0
                            },
                            pre_ring_floor_pub_mono_ns: if valid_pre {
                                arch_pre.floor_pub_mono_ns
                            } else {
                                0
                            },
                        });
                    }
                }
                return Ok(WeightTransitionPage {
                    complete: WEIGHT_HIST_UNARCHIVED_MAX_GEN.load(Ordering::Acquire) <= after_gen,
                    ..Default::default()
                });
            }
            Err(()) => core::hint::spin_loop(),
        }
    }
    let Some(slot_idx) = slot_idx_opt else {
        return Err(());
    };
    collect_weight_transitions_from_slot(slot_idx, cgroup_id, after_gen, up_to_gen, out, false, 4)
}

/// Lock-free / non-blocking exhausted-pool per-cgroup transition collector used
/// ONLY when all inline + general overflow storage is simultaneously full and
/// primary lookup failed (`A25-2 / B25-02 / C25-M1 / A26-3 / B26-02 / C26-M4`):
/// - Fast path: O(1) lookup of `CgroupNode::weight_hist_slot_plus_one` via
///   `CGROUP_REGISTRY.try_read()`.
/// - Mid-deletion fallback (`A31-03 / B31-04`): if `CGROUP_REGISTRY` already
///   removed `cgroup_id` before `retire_cgroup_weight_history_locked` published
///   the archive and tombstoned `WEIGHT_HIST_INDEX`, reads the still-live slot
///   via `lookup_weight_hist_slot_lockfree` before consulting the archive.
/// - Contended registry fallback (`C26-M4`): direct lock-free scan of
///   `WEIGHT_HIST_SLOTS[0..MAX_CGROUPS]` bypassing BOTH `WEIGHT_HIST_INDEX_SEQ`
///   and `CGROUP_REGISTRY`.
pub fn try_collect_weight_transitions_via_registry_after(
    cgroup_id: CgroupId,
    after_gen: u64,
    up_to_gen: u64,
    out: &mut [WeightTransition],
) -> Result<(usize, bool), ()> {
    let page = try_collect_weight_transitions_via_registry_after_paged_with_baseline(
        cgroup_id, after_gen, up_to_gen, out,
    )?;
    Ok((page.count, page.complete && !page.output_full))
}

pub fn try_collect_weight_transitions_via_registry_after_paged(
    cgroup_id: CgroupId,
    after_gen: u64,
    up_to_gen: u64,
    out: &mut [WeightTransition],
) -> Result<(usize, bool, bool), ()> {
    let page = try_collect_weight_transitions_via_registry_after_paged_with_baseline(
        cgroup_id, after_gen, up_to_gen, out,
    )?;
    Ok((page.count, page.complete, page.output_full))
}

pub fn try_collect_weight_transitions_via_registry_after_paged_with_baseline(
    cgroup_id: CgroupId,
    after_gen: u64,
    up_to_gen: u64,
    out: &mut [WeightTransition],
) -> Result<WeightTransitionPage, ()> {
    if cgroup_id == 0 || after_gen >= up_to_gen {
        return Ok(WeightTransitionPage {
            complete: true,
            ..Default::default()
        });
    }
    if cgroup_id >= CGROUP_WEIGHT_ID48_LIMIT {
        return Ok(WeightTransitionPage::default());
    }
    if WEIGHT_HIST_OVERFLOW_GEN.load(Ordering::Acquire) > after_gen {
        return Ok(WeightTransitionPage::default());
    }
    let find_live_slot_lockfree = || -> Option<usize> {
        if let Ok(Some(idx)) = lookup_weight_hist_slot_lockfree(cgroup_id) {
            return Some(idx);
        }
        for (idx, slot) in WEIGHT_HIST_SLOTS.iter().enumerate() {
            if slot.cgroup_id.load(Ordering::Acquire) == cgroup_id {
                return Some(idx);
            }
        }
        None
    };
    let slot_idx = if let Some(registry) = CGROUP_REGISTRY.try_read() {
        if let Some(node) = registry.get(&cgroup_id) {
            let slot_plus_one = node.weight_hist_slot_plus_one.load(Ordering::Acquire) as usize;
            drop(registry);
            if slot_plus_one == 0 || slot_plus_one > MAX_CGROUPS {
                return Ok(WeightTransitionPage {
                    complete: true,
                    ..Default::default()
                });
            }
            slot_plus_one - 1
        } else {
            drop(registry);
            // `delete_cgroup` removes from `CGROUP_REGISTRY` before retiring
            // `WEIGHT_HIST_SLOTS`. Check whether the live slot is still intact
            // BEFORE consulting the archive (`A31-03 / B31-04`).
            if let Some(idx) = find_live_slot_lockfree() {
                idx
            } else {
                if crate::sched_policy::unresolved_weight_pending_count() > 0 {
                    let mut count = 0usize;
                    let (arch_ok, arch_full, arch_pre) = collect_archived_weight_transitions_paged(
                        cgroup_id, after_gen, up_to_gen, out, &mut count, true, true,
                    )?;
                    let valid_pre = !arch_ok
                        && arch_pre.gen > after_gen
                        && arch_pre.gen <= up_to_gen
                        && arch_pre.scale != 0;
                    if count > 0 || arch_ok || valid_pre {
                        return Ok(WeightTransitionPage {
                            count,
                            complete: arch_ok,
                            output_full: arch_full,
                            pre_ring_scale: if valid_pre { arch_pre.scale as u64 } else { 0 },
                            pre_ring_gen: if valid_pre { arch_pre.gen } else { 0 },
                            pre_ring_prev_max: if valid_pre { arch_pre.prev_max } else { 0 },
                            pre_ring_pub_mono_ns: if valid_pre { arch_pre.pub_mono_ns } else { 0 },
                            pre_ring_before_scale: if valid_pre {
                                arch_pre.before_scale as u64
                            } else {
                                0
                            },
                            pre_ring_before_pub_mono_ns: if valid_pre {
                                arch_pre.before_pub_mono_ns
                            } else {
                                0
                            },
                            pre_ring_floor_gen: if valid_pre { arch_pre.floor_gen } else { 0 },
                            pre_ring_floor_scale: if valid_pre {
                                arch_pre.floor_scale as u64
                            } else {
                                0
                            },
                            pre_ring_floor_pub_mono_ns: if valid_pre {
                                arch_pre.floor_pub_mono_ns
                            } else {
                                0
                            },
                        });
                    }
                }
                return Ok(WeightTransitionPage {
                    complete: WEIGHT_HIST_UNARCHIVED_MAX_GEN.load(Ordering::Acquire) <= after_gen,
                    ..Default::default()
                });
            }
        }
    } else if let Some(idx) = find_live_slot_lockfree() {
        idx
    } else {
        if crate::sched_policy::unresolved_weight_pending_count() > 0 {
            let mut count = 0usize;
            let (arch_ok, arch_full, arch_pre) = collect_archived_weight_transitions_paged(
                cgroup_id, after_gen, up_to_gen, out, &mut count, true, true,
            )?;
            let valid_pre = !arch_ok
                && arch_pre.gen > after_gen
                && arch_pre.gen <= up_to_gen
                && arch_pre.scale != 0;
            if count > 0 || arch_ok || valid_pre {
                return Ok(WeightTransitionPage {
                    count,
                    complete: arch_ok,
                    output_full: arch_full,
                    pre_ring_scale: if valid_pre { arch_pre.scale as u64 } else { 0 },
                    pre_ring_gen: if valid_pre { arch_pre.gen } else { 0 },
                    pre_ring_prev_max: if valid_pre { arch_pre.prev_max } else { 0 },
                    pre_ring_pub_mono_ns: if valid_pre { arch_pre.pub_mono_ns } else { 0 },
                    pre_ring_before_scale: if valid_pre {
                        arch_pre.before_scale as u64
                    } else {
                        0
                    },
                    pre_ring_before_pub_mono_ns: if valid_pre {
                        arch_pre.before_pub_mono_ns
                    } else {
                        0
                    },
                    pre_ring_floor_gen: if valid_pre { arch_pre.floor_gen } else { 0 },
                    pre_ring_floor_scale: if valid_pre {
                        arch_pre.floor_scale as u64
                    } else {
                        0
                    },
                    pre_ring_floor_pub_mono_ns: if valid_pre {
                        arch_pre.floor_pub_mono_ns
                    } else {
                        0
                    },
                });
            }
        }
        return Ok(WeightTransitionPage {
            complete: WEIGHT_HIST_UNARCHIVED_MAX_GEN.load(Ordering::Acquire) <= after_gen,
            ..Default::default()
        });
    };
    collect_weight_transitions_from_slot(slot_idx, cgroup_id, after_gen, up_to_gen, out, true, 0)
}

fn collect_weight_transitions_from_slot(
    slot_idx: usize,
    cgroup_id: CgroupId,
    after_gen: u64,
    up_to_gen: u64,
    out: &mut [WeightTransition],
    prefer_slot_mono: bool,
    max_slot_retries: usize,
) -> Result<WeightTransitionPage, ()> {
    // When `max_slot_retries == 0` (exhausted-pool fallback), read under a
    // standard deadlock-free seqlock loop (`A27-4 / A-11 / B29-14`): every
    // writer of `slot.seq` executes 100% pure non-panicking atomic stores
    // inside `without_irqs_cgroup` with ZERO nested locks or callbacks, so
    // termination on SMP is guaranteed without stale-weight fallback.
    let slot = &WEIGHT_HIST_SLOTS[slot_idx];
    let mut attempts = 0usize;
    loop {
        if max_slot_retries != 0 && attempts >= max_slot_retries {
            return Err(());
        }
        if max_slot_retries == 0
            && is_test_artificial_odd_seq_held_on_current_thread()
            && attempts >= 16
        {
            return Err(());
        }
        attempts += 1;
        let s1 = slot.seq.load(Ordering::Acquire);
        if (s1 & 1) != 0 {
            core::hint::spin_loop();
            continue;
        }
        let cid = slot.cgroup_id.load(Ordering::Relaxed);
        let evicted_max = slot.evicted_max_gen.load(Ordering::Relaxed);
        let prev_evicted_gen = slot.prev_evicted_gen.load(Ordering::Relaxed);
        let prev_evicted_prev_max = slot.prev_evicted_prev_max.load(Ordering::Relaxed);
        let prev_evicted_scale = slot.prev_evicted_scale.load(Ordering::Relaxed);
        let prev_evicted_mono = slot.prev_evicted_pub_mono_ns.load(Ordering::Relaxed);
        let prev_evicted_mono_valid = slot.prev_evicted_pub_mono_valid.load(Ordering::Relaxed);
        let prev2_evicted_gen = slot.prev2_evicted_gen.load(Ordering::Relaxed);
        let prev2_evicted_prev_max = slot.prev2_evicted_prev_max.load(Ordering::Relaxed);
        let prev2_evicted_scale = slot.prev2_evicted_scale.load(Ordering::Relaxed);
        let prev2_evicted_mono = slot.prev2_evicted_pub_mono_ns.load(Ordering::Relaxed);
        let prev2_evicted_mono_valid = slot.prev2_evicted_pub_mono_valid.load(Ordering::Relaxed);
        let pre_ring_gen = slot.pre_ring_gen.load(Ordering::Relaxed);
        let pre_ring_prev_max = slot.pre_ring_prev_max.load(Ordering::Relaxed);
        let pre_ring_scale = slot.pre_ring_scale.load(Ordering::Relaxed) as u64;
        let pre_ring_pub_mono_ns = slot.pre_ring_pub_mono_ns.load(Ordering::Relaxed);
        let pre_ring_before_scale = slot.pre_ring_before_scale.load(Ordering::Relaxed);
        let pre_ring_before_pub_mono_ns = slot.pre_ring_before_pub_mono_ns.load(Ordering::Relaxed);
        let pre_ring_floor_gen = slot.pre_ring_floor_gen.load(Ordering::Relaxed);
        let pre_ring_floor_scale = slot.pre_ring_floor_scale.load(Ordering::Relaxed);
        let pre_ring_floor_pub_mono_ns = slot.pre_ring_floor_pub_mono_ns.load(Ordering::Relaxed);
        let slot_clamped = slot.future_clamp_prev_scale.load(Ordering::Relaxed) != 0;
        let len = slot.len.load(Ordering::Relaxed);
        let write_idx = slot.write_idx.load(Ordering::Relaxed);
        let mut gens = [0u64; WEIGHT_HIST_PER_CG_CAP];
        let mut scales = [0u32; WEIGHT_HIST_PER_CG_CAP];
        let mut monos = [0u64; WEIGHT_HIST_PER_CG_CAP];
        let mut mono_valids = [0u8; WEIGHT_HIST_PER_CG_CAP];
        for i in 0..WEIGHT_HIST_PER_CG_CAP {
            gens[i] = slot.gens[i].load(Ordering::Relaxed);
            scales[i] = slot.scales[i].load(Ordering::Relaxed);
            monos[i] = slot.pub_mono_ns[i].load(Ordering::Relaxed);
            mono_valids[i] = slot.pub_mono_valid[i].load(Ordering::Relaxed);
        }
        core::sync::atomic::fence(Ordering::Acquire);
        let s2 = slot.seq.load(Ordering::Acquire);
        if s1 != s2 {
            continue;
        }
        if cid != cgroup_id {
            return Err(());
        }
        // Committed ring + two committed-evicted shadows (`T1`, `T2`, `T3..T10`),
        // NEVER mutated during tentative staging (`A27-3 / B27-05 / C27-M2`).
        let has_prev = prev_evicted_gen != 0;
        let has_prev2 = has_prev && prev2_evicted_gen != 0;
        let effective_evicted_max = if has_prev2 {
            prev2_evicted_prev_max
        } else if has_prev {
            prev_evicted_prev_max
        } else {
            evicted_max
        };
        let mut complete = effective_evicted_max <= after_gen;
        let mut output_full = false;
        let stored = (len as usize).min(WEIGHT_HIST_PER_CG_CAP);
        let oldest =
            ((write_idx as usize) + WEIGHT_HIST_PER_CG_CAP - stored) & (WEIGHT_HIST_PER_CG_CAP - 1);
        let mut count = 0usize;
        let resolve_mono = |g: u64, slot_mono: u64, slot_valid: u8| -> Result<Option<u64>, ()> {
            if prefer_slot_mono && slot_valid != 0 {
                return Ok(Some(slot_mono));
            }
            match read_weight_gen_pub_info_checked(g) {
                Ok(Some((mono, _, true))) => Ok(Some(mono)),
                Ok(Some((_, _, false))) => Ok(None),
                Ok(None) if slot_valid != 0 => Ok(Some(slot_mono)),
                Ok(None) => Ok(None),
                Err(()) => Err(()),
            }
        };
        // If committed transitions older than `prev2_evicted` were evicted,
        // first recover archived transitions (and their preserved `pre_arch`
        // baseline — `B32-02`) when pending work exists, or emit `slot.pre_ring`
        // directly when `pre_ring` itself closes the gap (`pre_ring_prev_max <=
        // after_gen`, `B32-01`).
        let mut resolved_pre_ring = PreRingBaseline::default();
        if !complete && (crate::sched_policy::unresolved_weight_pending_count() > 0 || slot_clamped)
        {
            let arch_limit = effective_evicted_max.min(up_to_gen);
            let (arch_ok, arch_full, arch_pre) = collect_archived_weight_transitions_paged(
                cgroup_id,
                after_gen,
                arch_limit,
                out,
                &mut count,
                prefer_slot_mono,
                max_slot_retries == 0,
            )?;
            if arch_ok {
                complete = true;
            }
            if arch_full {
                output_full = true;
            }
            if arch_pre.gen != 0 {
                resolved_pre_ring = arch_pre;
            }
        }
        if !complete
            && !output_full
            && resolved_pre_ring.gen == 0
            && count == 0
            && pre_ring_gen != 0
            && pre_ring_gen == effective_evicted_max
            && pre_ring_scale != 0
        {
            if pre_ring_prev_max <= after_gen
                && pre_ring_gen > after_gen
                && pre_ring_gen <= up_to_gen
            {
                if count < out.len() {
                    out[count] = WeightTransition {
                        gen: pre_ring_gen,
                        pub_mono_ns: pre_ring_pub_mono_ns,
                        new_scale: pre_ring_scale,
                    };
                    count += 1;
                    complete = true;
                } else {
                    output_full = true;
                }
            } else {
                resolved_pre_ring = PreRingBaseline {
                    gen: pre_ring_gen,
                    prev_max: pre_ring_prev_max,
                    scale: pre_ring_scale as u32,
                    pub_mono_ns: pre_ring_pub_mono_ns,
                    before_scale: pre_ring_before_scale,
                    before_pub_mono_ns: pre_ring_before_pub_mono_ns,
                    floor_gen: pre_ring_floor_gen,
                    floor_scale: pre_ring_floor_scale,
                    floor_pub_mono_ns: pre_ring_floor_pub_mono_ns,
                };
            }
        }
        let mut ring_mono_lost = false;
        if !output_full
            && has_prev2
            && prev2_evicted_gen > after_gen
            && prev2_evicted_gen <= up_to_gen
        {
            match resolve_mono(
                prev2_evicted_gen,
                prev2_evicted_mono,
                prev2_evicted_mono_valid,
            )? {
                Some(mono) => {
                    if count < out.len() {
                        out[count] = WeightTransition {
                            gen: prev2_evicted_gen,
                            pub_mono_ns: mono,
                            new_scale: prev2_evicted_scale as u64,
                        };
                        count += 1;
                    } else {
                        output_full = true;
                    }
                }
                None => {
                    complete = false;
                    ring_mono_lost = true;
                }
            }
        }
        if !output_full && has_prev && prev_evicted_gen > after_gen && prev_evicted_gen <= up_to_gen
        {
            match resolve_mono(prev_evicted_gen, prev_evicted_mono, prev_evicted_mono_valid)? {
                Some(mono) => {
                    if count < out.len() {
                        out[count] = WeightTransition {
                            gen: prev_evicted_gen,
                            pub_mono_ns: mono,
                            new_scale: prev_evicted_scale as u64,
                        };
                        count += 1;
                    } else {
                        output_full = true;
                    }
                }
                None => {
                    complete = false;
                    ring_mono_lost = true;
                }
            }
        }
        if !output_full {
            for offset in 0..stored {
                let pos = (oldest + offset) & (WEIGHT_HIST_PER_CG_CAP - 1);
                let gen = gens[pos];
                if gen <= after_gen || gen > up_to_gen {
                    continue;
                }
                let Some(pub_mono_ns) = resolve_mono(gen, monos[pos], mono_valids[pos])? else {
                    complete = false;
                    ring_mono_lost = true;
                    continue;
                };
                if count < out.len() {
                    out[count] = WeightTransition {
                        gen,
                        pub_mono_ns,
                        new_scale: scales[pos] as u64,
                    };
                    count += 1;
                } else {
                    output_full = true;
                    break;
                }
            }
        }
        let valid_pre_ring = !complete
            && !ring_mono_lost
            && resolved_pre_ring.gen > after_gen
            && resolved_pre_ring.gen <= up_to_gen
            && resolved_pre_ring.scale != 0;
        return Ok(WeightTransitionPage {
            count,
            complete,
            output_full,
            pre_ring_scale: if valid_pre_ring {
                resolved_pre_ring.scale as u64
            } else {
                0
            },
            pre_ring_gen: if valid_pre_ring {
                resolved_pre_ring.gen
            } else {
                0
            },
            pre_ring_prev_max: if valid_pre_ring {
                resolved_pre_ring.prev_max
            } else {
                0
            },
            pre_ring_pub_mono_ns: if valid_pre_ring {
                resolved_pre_ring.pub_mono_ns
            } else {
                0
            },
            pre_ring_before_scale: if valid_pre_ring {
                resolved_pre_ring.before_scale as u64
            } else {
                0
            },
            pre_ring_before_pub_mono_ns: if valid_pre_ring {
                resolved_pre_ring.before_pub_mono_ns
            } else {
                0
            },
            pre_ring_floor_gen: if valid_pre_ring {
                resolved_pre_ring.floor_gen
            } else {
                0
            },
            pre_ring_floor_scale: if valid_pre_ring {
                resolved_pre_ring.floor_scale as u64
            } else {
                0
            },
            pre_ring_floor_pub_mono_ns: if valid_pre_ring {
                resolved_pre_ring.floor_pub_mono_ns
            } else {
                0
            },
        });
    }
}

pub fn collect_weight_transitions_after(
    cgroup_id: CgroupId,
    after_gen: u64,
    up_to_gen: u64,
    out: &mut [WeightTransition],
) -> (usize, bool) {
    try_collect_weight_transitions_after(cgroup_id, after_gen, up_to_gen, out).unwrap_or((0, false))
}

/// Lock-free lookup of `cgroup_id`'s Phase-1 transition scale at `target_gen`
/// (returns `Ok(Some(new_scale))` when `cgroup_id` is in the publishing subtree,
/// `Ok(None)` when unaffected, or `Err(())` on transient rehash/seqlock
/// contention — A8-MAJOR-01 / A10-MAJOR-02 / B10-04 / C10-M2 / A25-8 / B25-05).
pub fn weight_transition_scale_at_gen(
    cgroup_id: CgroupId,
    target_gen: u64,
) -> Result<Option<u64>, ()> {
    if cgroup_id == 0 || target_gen == 0 {
        return Ok(None);
    }
    if WEIGHT_HIST_OVERFLOW_GEN.load(Ordering::Acquire) >= target_gen {
        return Err(());
    }
    let Some(slot_idx) = lookup_weight_hist_slot_lockfree(cgroup_id)? else {
        return Ok(None);
    };
    read_weight_transition_scale_from_slot(slot_idx, cgroup_id, target_gen, 4)
}

/// Registry / direct-slot fallback for [`weight_transition_scale_at_gen`] used
/// during active commit-stage recovery when `WEIGHT_HIST_INDEX_SEQ` or a
/// bounded `slot.seq` retry contended (`B-01`). Uses a standard deadlock-free
/// seqlock loop (`max_slot_retries = 0`) on `slot.seq`.
pub fn weight_transition_scale_at_gen_via_registry(
    cgroup_id: CgroupId,
    target_gen: u64,
) -> Result<Option<u64>, ()> {
    if cgroup_id == 0 || target_gen == 0 {
        return Ok(None);
    }
    if WEIGHT_HIST_OVERFLOW_GEN.load(Ordering::Acquire) >= target_gen {
        return Err(());
    }
    let slot_idx = if let Some(registry) = CGROUP_REGISTRY.try_read() {
        let Some(node) = registry.get(&cgroup_id) else {
            return Ok(None);
        };
        let slot_plus_one = node.weight_hist_slot_plus_one.load(Ordering::Acquire) as usize;
        drop(registry);
        if slot_plus_one == 0 || slot_plus_one > MAX_CGROUPS {
            return Ok(None);
        }
        slot_plus_one - 1
    } else {
        let mut found = None;
        for (idx, slot) in WEIGHT_HIST_SLOTS.iter().enumerate() {
            if slot.cgroup_id.load(Ordering::Acquire) == cgroup_id {
                found = Some(idx);
                break;
            }
        }
        let Some(idx) = found else {
            return Ok(None);
        };
        idx
    };
    read_weight_transition_scale_from_slot(slot_idx, cgroup_id, target_gen, 0)
}

/// Lock-free lookup of `cgroup_id`'s Phase-1 or committed transition scale at
/// `target_gen`, searching live `WEIGHT_HIST_SLOTS` (including `staged`, ring,
/// `prev_evicted`, `prev2_evicted`, and `pre_ring`) and falling back to
/// `WEIGHT_HIST_EVICTED_ARCHIVE` when `target_gen` has since been evicted or
/// `cgroup_id` was retired (`B-04`). Returns `Err(())` on transient contention.
pub fn weight_transition_scale_at_gen_or_archived(
    cgroup_id: CgroupId,
    target_gen: u64,
) -> Result<Option<u64>, ()> {
    weight_transition_scale_at_gen_or_archived_inner(cgroup_id, target_gen, false)
}

/// Blocking-leaf-archive variant of [`weight_transition_scale_at_gen_or_archived`]
/// for non-spinning publisher-context exhausted-pool FIFO draining (`A40-01 / B40-02`).
pub fn weight_transition_scale_at_gen_or_archived_blocking(
    cgroup_id: CgroupId,
    target_gen: u64,
) -> Result<Option<u64>, ()> {
    weight_transition_scale_at_gen_or_archived_inner(cgroup_id, target_gen, true)
}

fn weight_transition_scale_at_gen_or_archived_inner(
    cgroup_id: CgroupId,
    target_gen: u64,
    block_on_arch: bool,
) -> Result<Option<u64>, ()> {
    if let Some(scale) = weight_transition_scale_at_gen(cgroup_id, target_gen)? {
        return Ok(Some(scale));
    }
    if cgroup_id == 0
        || target_gen == 0
        || crate::sched_policy::unresolved_weight_pending_count() == 0
    {
        return Ok(None);
    }
    without_irqs_cgroup(|| {
        let arch = if block_on_arch {
            if let Some(g) = WEIGHT_HIST_EVICTED_ARCHIVE.try_lock() {
                g
            } else {
                #[cfg(test)]
                let _ = BLOCKING_HIST_ARCH_CONTENDED.fetch_update(
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                    |v| Some(v.saturating_add(1)),
                );
                WEIGHT_HIST_EVICTED_ARCHIVE.lock()
            }
        } else if let Some(g) = WEIGHT_HIST_EVICTED_ARCHIVE.try_lock() {
            g
        } else {
            return Err(());
        };
        if arch.epoch != archive_state_epoch(WEIGHT_ARCHIVE_STATE.load(Ordering::Acquire)) {
            return Ok(None);
        }
        let Ok(cg_idx) = arch.by_cg.binary_search_by_key(&cgroup_id, |&(id, _)| id) else {
            return Ok(None);
        };
        Ok(arch.by_cg[cg_idx].1.lookup_scale_at_gen(target_gen))
    })
}

fn read_weight_transition_scale_from_slot(
    slot_idx: usize,
    cgroup_id: CgroupId,
    target_gen: u64,
    max_slot_retries: usize,
) -> Result<Option<u64>, ()> {
    let slot = &WEIGHT_HIST_SLOTS[slot_idx];
    let mut attempts = 0usize;
    loop {
        if max_slot_retries != 0 && attempts >= max_slot_retries {
            return Err(());
        }
        if max_slot_retries == 0
            && is_test_artificial_odd_seq_held_on_current_thread()
            && attempts >= 16
        {
            return Err(());
        }
        attempts += 1;
        let s1 = slot.seq.load(Ordering::Acquire);
        if (s1 & 1) != 0 {
            core::hint::spin_loop();
            continue;
        }
        let cid = slot.cgroup_id.load(Ordering::Relaxed);
        let staged_gen = slot.staged_gen.load(Ordering::Relaxed);
        let staged_scale = slot.staged_scale.load(Ordering::Relaxed);
        let prev_evicted_gen = slot.prev_evicted_gen.load(Ordering::Relaxed);
        let prev_evicted_scale = slot.prev_evicted_scale.load(Ordering::Relaxed);
        let prev2_evicted_gen = slot.prev2_evicted_gen.load(Ordering::Relaxed);
        let prev2_evicted_scale = slot.prev2_evicted_scale.load(Ordering::Relaxed);
        let pre_ring_gen = slot.pre_ring_gen.load(Ordering::Relaxed);
        let pre_ring_scale = slot.pre_ring_scale.load(Ordering::Relaxed);
        let len = slot.len.load(Ordering::Relaxed);
        let write_idx = slot.write_idx.load(Ordering::Relaxed);
        let mut gens = [0u64; WEIGHT_HIST_PER_CG_CAP];
        let mut scales = [0u32; WEIGHT_HIST_PER_CG_CAP];
        for i in 0..WEIGHT_HIST_PER_CG_CAP {
            gens[i] = slot.gens[i].load(Ordering::Relaxed);
            scales[i] = slot.scales[i].load(Ordering::Relaxed);
        }
        core::sync::atomic::fence(Ordering::Acquire);
        let s2 = slot.seq.load(Ordering::Acquire);
        if s1 != s2 {
            continue;
        }
        if cid != cgroup_id {
            return Err(());
        }
        if staged_gen == target_gen {
            return Ok(Some(staged_scale as u64));
        }
        if prev_evicted_gen == target_gen {
            return Ok(Some(prev_evicted_scale as u64));
        }
        if prev2_evicted_gen == target_gen {
            return Ok(Some(prev2_evicted_scale as u64));
        }
        if pre_ring_gen == target_gen && pre_ring_scale != 0 {
            return Ok(Some(pre_ring_scale as u64));
        }
        let stored = (len as usize).min(WEIGHT_HIST_PER_CG_CAP);
        let oldest =
            ((write_idx as usize) + WEIGHT_HIST_PER_CG_CAP - stored) & (WEIGHT_HIST_PER_CG_CAP - 1);
        for offset in 0..stored {
            let pos = (oldest + offset) & (WEIGHT_HIST_PER_CG_CAP - 1);
            if gens[pos] == target_gen {
                return Ok(Some(scales[pos] as u64));
            }
        }
        return Ok(None);
    }
}

/// Lock-free check whether `cgroup_id`'s dedicated slot already carries a
/// Phase-1 transition record for `target_gen`.
pub fn has_weight_transition_at_gen(cgroup_id: CgroupId, target_gen: u64) -> Result<bool, ()> {
    weight_transition_scale_at_gen(cgroup_id, target_gen).map(|opt| opt.is_some())
}

/// Lock-free check whether `cgroup_id` or any ancestor currently has an active
/// finite `cpu.max` quota or freeze (`Ok(false)` proves the hierarchy is
/// strictly unlimited and unfrozen — B8-04). Fails closed (`Err(())`) for any
/// unrepresentable ID `>= 2^48` even when root quota is active (B10-M03 / B11-07).
pub fn cgroup_has_active_quota_or_frozen_lockfree(cgroup_id: CgroupId) -> Result<bool, ()> {
    if cgroup_id >= CGROUP_WEIGHT_ID48_LIMIT {
        return Err(());
    }
    if ROOT_CGROUP.cpu_quota.has_finite_limit() || ROOT_QUOTA_ACTIVATING.load(Ordering::Acquire) {
        return Ok(true);
    }
    if cgroup_id == 0 {
        return Ok(false);
    }
    if QUOTA_ACTIVE_OVERFLOW.load(Ordering::Acquire) {
        return Err(());
    }
    let Some(slot_idx) = lookup_weight_hist_slot_lockfree(cgroup_id)? else {
        return Ok(false);
    };
    let slot = &WEIGHT_HIST_SLOTS[slot_idx];
    for _ in 0..4 {
        let s1 = slot.seq.load(Ordering::Acquire);
        if (s1 & 1) != 0 {
            core::hint::spin_loop();
            continue;
        }
        let cid = slot.cgroup_id.load(Ordering::Relaxed);
        let active = slot.quota_active.load(Ordering::Relaxed);
        core::sync::atomic::fence(Ordering::Acquire);
        let s2 = slot.seq.load(Ordering::Acquire);
        if s1 != s2 {
            continue;
        }
        if cid != cgroup_id {
            return Err(());
        }
        return Ok(active != 0);
    }
    Err(())
}

/// Check whether `cgroup_id` or any non-root ancestor has a finite `cpu.max`
/// quota or `frozen == true` using an already-held `CGROUP_REGISTRY` guard.
fn ancestry_has_nonroot_quota_or_frozen_in_registry(
    registry: &AdmittedMap<CgroupId, CgroupArc>,
    cgroup_id: CgroupId,
) -> bool {
    if cgroup_id == 0 {
        return false;
    }
    let Some(origin) = registry.get(&cgroup_id) else {
        return false;
    };
    let mut depth: u32 = 0;
    let mut cur: Option<&CgroupNode> = Some(&**origin);
    while let Some(node) = cur {
        if node.id == 0 {
            break;
        }
        if node.frozen.load(Ordering::Acquire)
            || (node.controllers.contains(CgroupControllers::CPU)
                && node.cpu_quota.has_finite_limit())
        {
            return true;
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cur = match node.parent_id {
            Some(0) | None => None,
            Some(pid) => registry.get(&pid).map(|arc| &**arc),
        };
    }
    false
}

/// Blocking process-context walk checking whether `cgroup_id` or any non-root
/// ancestor has a finite `cpu.max` quota or `frozen == true` (B8-04 / B9-M01 /
/// C9-m1). Root quota enforcement is checked directly via `ROOT_CGROUP` so
/// root quota removal never leaves stale `quota_active` bits on descendants.
fn cgroup_ancestry_has_quota_or_frozen_blocking(cgroup_id: CgroupId) -> bool {
    if cgroup_id == 0 {
        return false;
    }
    let registry = CGROUP_REGISTRY.read();
    ancestry_has_nonroot_quota_or_frozen_in_registry(&registry, cgroup_id)
}

/// Set `quota_active` on `cgroup_id`'s dedicated slot under
/// `CPU_WEIGHT_PUBLISH_LOCK` (allocating the slot only when `active == true`).
fn set_cgroup_quota_active_locked(cgroup_id: CgroupId, active: bool) {
    if cgroup_id == 0 || cgroup_id >= CGROUP_WEIGHT_ID48_LIMIT {
        return;
    }
    let slot_idx = if active {
        match ensure_weight_hist_slot_locked(cgroup_id) {
            Some(idx) => idx,
            None => {
                QUOTA_ACTIVE_OVERFLOW.store(true, Ordering::Release);
                return;
            }
        }
    } else {
        match lookup_weight_hist_slot_lockfree(cgroup_id) {
            Ok(Some(idx)) => idx,
            _ => return,
        }
    };
    let slot = &WEIGHT_HIST_SLOTS[slot_idx];
    without_irqs_cgroup(|| {
        let s = slot.seq.load(Ordering::Acquire);
        slot.seq.store(s.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::Release);
        slot.quota_active.store(u8::from(active), Ordering::Relaxed);
        slot.seq.store(s.wrapping_add(2), Ordering::Release);
    });
}

/// Refresh per-hierarchy `quota_active` across `root_cgroup_id`'s subtree under
/// `CPU_WEIGHT_PUBLISH_LOCK` (must NOT hold `CGROUP_REGISTRY`, `children`, or
/// `limits` locks — B8-04).
fn refresh_subtree_quota_active_locked(root_cgroup_id: CgroupId, force_active: bool) {
    if root_cgroup_id == 0 {
        return;
    }
    const CG_BATCH: usize = 32;
    let mut cg_cursor = None;
    let mut cg_ids = [0u64; CG_BATCH];
    loop {
        let n_cgs =
            collect_registered_subtree_ids_batch(root_cgroup_id, &mut cg_cursor, &mut cg_ids);
        if n_cgs == 0 {
            break;
        }
        for &cid in &cg_ids[..n_cgs] {
            let active = if force_active {
                true
            } else {
                cgroup_ancestry_has_quota_or_frozen_blocking(cid)
            };
            set_cgroup_quota_active_locked(cid, active);
        }
        if n_cgs < CG_BATCH {
            break;
        }
    }
}

/// Acquire `CPU_WEIGHT_PUBLISH_LOCK`; in hosted tests, invoke
/// `on_lock_contended` once after observing a failed `try_lock()` attempt so
/// forced-overlap tests deterministically prove competing lock acquisition
/// before releasing the holder (C12-M2).
#[inline]
fn acquire_cpu_weight_publish_lock(
    on_lock_contended: impl FnOnce(),
) -> spin::MutexGuard<'static, ()> {
    #[cfg(test)]
    {
        let mut on_lock_contended = Some(on_lock_contended);
        loop {
            if let Some(guard) = CPU_WEIGHT_PUBLISH_LOCK.try_lock() {
                return guard;
            }
            if let Some(cb) = on_lock_contended.take() {
                cb();
            }
            core::hint::spin_loop();
        }
    }
    #[cfg(not(test))]
    {
        let _ = on_lock_contended;
        CPU_WEIGHT_PUBLISH_LOCK.lock()
    }
}

/// Reconcile a node's subtree `quota_active` mirrors after a tentative
/// `delete_cgroup` rolls back `node.deleted = false` (B11-01).
fn reconcile_after_failed_delete(cgroup_id: CgroupId) {
    let _pub_guard = CPU_WEIGHT_PUBLISH_LOCK.lock();
    refresh_subtree_quota_active_locked(cgroup_id, false);
}

/// Lock-free lookup of the most recently committed `(scale, committed_gen)`
/// pair for `cgroup_id` in its dedicated `WEIGHT_HIST_SLOTS` entry (fallback
/// when `CGROUP_REGISTRY` is transiently contended — A6-MAJOR-02 / B6-04 /
/// C6-M1 / A9-MAJOR-06 / B9-06 / C9-M5 / B10-06).
///
/// Validates `CGROUP_WEIGHT_COMMITTED_GEN` BEFORE and AFTER reading the slot
/// so an intervening commit can NEVER tag an older scale with a newer
/// committed generation.
fn latest_published_weight_scale_and_gen(cgroup_id: CgroupId) -> Option<(u64, u64)> {
    latest_published_weight_scale_and_gen_inner(cgroup_id, true, || {})
}

fn latest_published_weight_scale_and_gen_inner(
    cgroup_id: CgroupId,
    allow_direct_slot_fallback: bool,
    mut on_before_revalidate: impl FnMut(),
) -> Option<(u64, u64)> {
    let slot_idx = match lookup_weight_hist_slot_lockfree(cgroup_id) {
        Ok(Some(idx)) => idx,
        Ok(None) => return None,
        Err(()) if allow_direct_slot_fallback => {
            // `WEIGHT_HIST_INDEX_SEQ` contended simultaneously with
            // `CGROUP_REGISTRY.write()` (`B-03 / C29-M2 / C29-M3`): locate the
            // cgroup's dedicated `WEIGHT_HIST_SLOTS` entry directly without
            // acquiring any lock so migration NEVER falls back to neutral 100!
            let mut found = None;
            for (idx, slot) in WEIGHT_HIST_SLOTS.iter().enumerate() {
                if slot.cgroup_id.load(Ordering::Acquire) == cgroup_id {
                    found = Some(idx);
                    break;
                }
            }
            found?
        }
        Err(()) => return None,
    };
    let slot = &WEIGHT_HIST_SLOTS[slot_idx];
    let max_com_retries = if allow_direct_slot_fallback { 16 } else { 4 };
    let mut com_attempts = 0usize;
    loop {
        // Read `slot.seq` STRICTLY BEFORE `CGROUP_WEIGHT_COMMITTED_GEN` so
        // `s1 == s2` proves the slot remained completely immutable across BOTH
        // `com1` and the entire scan (`A31-06 / B31-12`).
        let s1 = slot.seq.load(Ordering::Acquire);
        if (s1 & 1) != 0 {
            if !allow_direct_slot_fallback || is_test_artificial_odd_seq_held_on_current_thread() {
                com_attempts += 1;
                if com_attempts >= max_com_retries {
                    return None;
                }
            }
            core::hint::spin_loop();
            continue;
        }
        let com1 = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
        let cid = slot.cgroup_id.load(Ordering::Relaxed);
        let future_clamp_gen = slot.future_clamp_prev_gen.load(Ordering::Relaxed);
        let future_clamp_scale = slot.future_clamp_prev_scale.load(Ordering::Relaxed);
        let ev_max = slot.evicted_max_gen.load(Ordering::Relaxed);
        let init_gen = slot.initial_gen.load(Ordering::Relaxed);
        let init_scale = slot.initial_scale.load(Ordering::Relaxed) as u64;
        let len = slot.len.load(Ordering::Relaxed);
        let write_idx = slot.write_idx.load(Ordering::Relaxed);
        let stored = (len as usize).min(WEIGHT_HIST_PER_CG_CAP);
        let oldest =
            ((write_idx as usize) + WEIGHT_HIST_PER_CG_CAP - stored) & (WEIGHT_HIST_PER_CG_CAP - 1);
        let mut best_gen = if init_gen != 0 && init_gen <= com1 {
            init_gen
        } else {
            0
        };
        let mut best_scale = if best_gen != 0 { init_scale } else { 0 };
        for offset in 0..stored {
            let pos = (oldest + offset) & (WEIGHT_HIST_PER_CG_CAP - 1);
            let g = slot.gens[pos].load(Ordering::Relaxed);
            if g <= com1 && g > best_gen {
                best_gen = g;
                best_scale = slot.scales[pos].load(Ordering::Relaxed) as u64;
            }
        }
        on_before_revalidate();
        core::sync::atomic::fence(Ordering::Acquire);
        let s2 = slot.seq.load(Ordering::Acquire);
        let com2 = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
        let coherent_at_com1 =
            cid == cgroup_id && best_gen != 0 && best_scale != 0 && ev_max <= com1;
        let clamped_result = if cid == cgroup_id && future_clamp_scale != 0 {
            Some((future_clamp_scale as u64, future_clamp_gen))
        } else {
            coherent_at_com1.then_some((best_scale, com1))
        };
        if s1 == s2 && com1 == com2 {
            return clamped_result;
        }
        if s1 == s2 {
            // `slot.seq` did NOT change from before `com1` through `s2`, and
            // `ev_max <= com1` proves no post-`com1` eviction occurred, so
            // `best_scale` is 100% coherent and exact for committed generation
            // `com1` even under global churn (`A30-03 / B30-02 / A31-06 / B31-12`).
            com_attempts += 1;
            if allow_direct_slot_fallback && com_attempts >= 4 {
                return clamped_result;
            }
            if !allow_direct_slot_fallback && com_attempts >= max_com_retries {
                return None;
            }
        } else if !allow_direct_slot_fallback {
            com_attempts += 1;
            if com_attempts >= max_com_retries {
                return None;
            }
        }
    }
}

/// Hosted test helper allowing deterministic publication between reading a
/// history slot and revalidating `CGROUP_WEIGHT_COMMITTED_GEN` (C10-M6).
#[cfg(test)]
pub fn latest_published_weight_scale_and_gen_with_hook(
    cgroup_id: CgroupId,
    on_before_revalidate: impl FnMut(),
) -> Option<(u64, u64)> {
    latest_published_weight_scale_and_gen_inner(cgroup_id, false, on_before_revalidate)
}

/// Hosted test helper: block until any concurrent `CGROUP_REGISTRY.write()`
/// holder (e.g. `uncharge_ports_waits_for_registry_writer`) releases the lock.
#[cfg(test)]
#[inline]
pub fn wait_for_registry_quiesce_for_test() {
    drop(CGROUP_REGISTRY.read());
}

#[inline]
fn bump_cpu_weight_generation_quiescent_locked() {
    let next = CGROUP_WEIGHT_COMMITTED_GEN
        .load(Ordering::Acquire)
        .wrapping_add(1)
        .max(2);
    CGROUP_WEIGHT_PUBLISHING_GEN.store(next, Ordering::Release);
    CGROUP_WEIGHT_COMMITTED_GEN.store(next, Ordering::Release);
    CGROUP_WEIGHT_PHASE2_DONE_GEN.store(next, Ordering::Release);
}

#[cfg(test)]
#[inline]
fn bump_cpu_weight_generation() {
    let _pub_guard = CPU_WEIGHT_PUBLISH_LOCK.lock();
    bump_cpu_weight_generation_quiescent_locked();
}

// ============================================================================
// Statistics
// ============================================================================

/// Lock-free statistics for a cgroup node.
///
/// Uses atomic operations to allow updates from interrupt context
/// and non-preemptible scheduler paths without taking locks.
#[derive(Debug)]
pub struct CgroupStats {
    /// Cumulative CPU time consumed in nanoseconds.
    pub cpu_time_ns: AtomicU64,
    /// Cumulative user-mode CPU time consumed in nanoseconds (`cpu.stat` `user_usec`).
    pub cpu_user_ns: AtomicU64,
    /// Cumulative kernel-mode CPU time consumed in nanoseconds (`cpu.stat` `system_usec`).
    pub cpu_system_ns: AtomicU64,
    /// Accepted unclassified remote CPU time (ns) awaiting mode-split
    /// reconciliation (`user + sys + unclassified <= total` by conservation —
    /// A9-MINOR-02 / B9-01; internal only, not part of `CgroupStatsBuf` ABI).
    pub cpu_unclassified_ns: AtomicU64,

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
    /// Number of times I/O was throttled due to io.max limit.
    pub io_throttle_events: AtomicU64,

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
            cpu_user_ns: AtomicU64::new(0),
            cpu_system_ns: AtomicU64::new(0),
            cpu_unclassified_ns: AtomicU64::new(0),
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
            io_throttle_events: AtomicU64::new(0),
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
        // Load mode-specific counters (Acquire) strictly BEFORE `cpu_time_ns`
        // (Acquire), paired with Release stores in writers (`cpu_time_ns` first,
        // then `cpu_user_ns` / `cpu_system_ns`), and clamp in `u128` so every
        // concurrent or saturating snapshot satisfies
        // `(cpu_user_ns as u128) + (cpu_system_ns as u128) <= cpu_time_ns as u128`
        // (B5-M02 / B8-M03).
        let mut cpu_user_ns = self.cpu_user_ns.load(Ordering::Acquire);
        let mut cpu_system_ns = self.cpu_system_ns.load(Ordering::Acquire);
        let cpu_time_ns = self.cpu_time_ns.load(Ordering::Acquire);
        let mode_sum = (cpu_user_ns as u128) + (cpu_system_ns as u128);
        if mode_sum > (cpu_time_ns as u128) {
            let excess = (mode_sum - (cpu_time_ns as u128)) as u64;
            let trim_sys = cpu_system_ns.min(excess);
            cpu_system_ns -= trim_sys;
            let rem_excess = excess - trim_sys;
            cpu_user_ns = cpu_user_ns.saturating_sub(rem_excess);
        }
        CgroupStatsSnapshot {
            cpu_time_ns,
            cpu_user_ns,
            cpu_system_ns,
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

    /// Atomically saturating-add `delta` to `counter` and return the exact
    /// accepted headroom (`next - prev <= delta`).
    #[inline]
    fn saturating_add_accepted(counter: &AtomicU64, delta: u64) -> u64 {
        if delta == 0 {
            return 0;
        }
        let mut accepted = 0u64;
        let _ = counter.fetch_update(Ordering::Release, Ordering::Relaxed, |cur| {
            let next = cur.saturating_add(delta);
            accepted = next - cur;
            Some(next)
        });
        accepted
    }

    /// Records additional CPU time consumed by this cgroup with explicit
    /// `(delta_ns, sys_ns)` mode attribution (all counters saturating on `u64::MAX`,
    /// preserving `(cpu_user_ns as u128) + (cpu_system_ns as u128) <= cpu_time_ns as u128`
    /// even at `u64::MAX` saturation — B5-M02 / B8-M03).
    #[inline]
    pub fn add_cpu_time_split(&self, delta_ns: u64, sys_ns: u64) {
        if delta_ns == 0 {
            return;
        }
        let clamped_sys = sys_ns.min(delta_ns);
        let raw_user = delta_ns.saturating_sub(clamped_sys);
        // Publish total `cpu_time_ns` with Release strictly BEFORE mode counters
        // so concurrent `snapshot()` Acquire reads (mode first, total last)
        // never observe `cpu_user_ns + cpu_system_ns > cpu_time_ns`, and only
        // attribute up to the exact non-saturated `accepted` headroom (B8-M03).
        let accepted = Self::saturating_add_accepted(&self.cpu_time_ns, delta_ns);
        if accepted == 0 {
            return;
        }
        let user_ns = raw_user.min(accepted);
        let sys_add = clamped_sys.min(accepted - user_ns);
        if user_ns > 0 {
            let _ = self
                .cpu_user_ns
                .fetch_update(Ordering::Release, Ordering::Relaxed, |cur| {
                    Some(cur.saturating_add(user_ns))
                });
        }
        if sys_add > 0 {
            let _ = self
                .cpu_system_ns
                .fetch_update(Ordering::Release, Ordering::Relaxed, |cur| {
                    Some(cur.saturating_add(sys_add))
                });
        }
    }

    /// Records additional CPU time consumed by this cgroup without yet
    /// attributing user vs system mode (used by remote settlements before the
    /// owning CPU resolves deferred tick samples so `cpu_user_ns` never
    /// provisionally overcounts or decreases — B4-04 / A4-MINOR-02 / C4-M4 /
    /// A9-MINOR-02 / B9-01).
    #[inline]
    pub fn add_cpu_time_unclassified(&self, delta_ns: u64) {
        if delta_ns == 0 {
            return;
        }
        let accepted = Self::saturating_add_accepted(&self.cpu_time_ns, delta_ns);
        if accepted > 0 {
            let _ = Self::saturating_add_accepted(&self.cpu_unclassified_ns, accepted);
        }
    }

    /// Reconciles previously unclassified remote execution into hierarchical
    /// `cpu_user_ns` / `cpu_system_ns` WITHOUT adding to `cpu_time_ns` or
    /// charging quota a second time (B4-04 / A4-MINOR-02 / C4-M4).
    ///
    /// Atomically reserves exact credit from `cpu_unclassified_ns` before
    /// updating `cpu_user_ns`/`cpu_system_ns` so concurrent ordinary
    /// `add_cpu_time_split` updates can never steal attribution headroom and
    /// concurrent `add_cpu_mode_split_only` callers can never double-spend
    /// headroom or cause `snapshot()` to decrease reported mode totals
    /// (A9-MINOR-02 / B9-01).
    #[inline]
    pub fn add_cpu_mode_split_only(&self, user_ns: u64, sys_ns: u64) {
        let req = user_ns.saturating_add(sys_ns);
        if req == 0 {
            return;
        }
        let mut reserved = 0u64;
        let _ = self
            .cpu_unclassified_ns
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                reserved = cur.min(req);
                Some(cur - reserved)
            });
        if reserved == 0 {
            return;
        }
        let add_u = user_ns.min(reserved);
        let add_s = sys_ns.min(reserved - add_u);
        if add_u > 0 {
            let _ = self
                .cpu_user_ns
                .fetch_update(Ordering::Release, Ordering::Relaxed, |cur| {
                    Some(cur.saturating_add(add_u))
                });
        }
        if add_s > 0 {
            let _ = self
                .cpu_system_ns
                .fetch_update(Ordering::Release, Ordering::Relaxed, |cur| {
                    Some(cur.saturating_add(add_s))
                });
        }
    }

    /// Records additional CPU time consumed by this cgroup (saturating on u64::MAX).
    #[inline]
    pub fn add_cpu_time(&self, delta_ns: u64) {
        self.add_cpu_time_split(delta_ns, 0);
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
    pub cpu_user_ns: u64,
    pub cpu_system_ns: u64,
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

#[cfg(test)]
pub(crate) use HOSTED_CGROUP_REGISTRY_TEST_LOCK as THROTTLE_TEST_LOCK;

#[cfg(any(test, feature = "host_harness"))]
pub fn reset_throttle_trackers_for_test() {
    for tracker in &THROTTLE_EXPIRY_TRACKERS {
        tracker.reset_for_test();
    }
}

#[cfg(any(test, feature = "host_harness"))]
pub fn reset_throttle_tracker_on_cpu_for_test(cpu: usize) {
    if cpu < cpu_local::MAX_CPUS {
        THROTTLE_EXPIRY_TRACKERS[cpu].reset_for_test();
    }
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
    /// True while a throttle duration segment is open (`B-08`: distinguishes
    /// an active throttle starting at `now_ns == 0` from no active throttle).
    throttled_active: bool,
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
            throttled_active: false,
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
        if self.throttled_active {
            let cap = if self.throttled_until_ns != 0 {
                end_ns.min(self.throttled_until_ns)
            } else {
                end_ns
            };
            let delta = cap.saturating_sub(self.throttled_start_ns);
            if delta > 0 {
                self.throttled_ns = self.throttled_ns.saturating_add(delta);
            }
            self.throttled_active = false;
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
            self.throttled_active = false;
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
        if !self.throttled_active {
            self.throttled_active = true;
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
            #[cfg(test)]
            test_quota_delta_tracker::add(-1);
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
                #[cfg(test)]
                test_quota_delta_tracker::add(-1);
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
                    #[cfg(test)]
                    test_quota_delta_tracker::add(-1);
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
                    #[cfg(test)]
                    test_quota_delta_tracker::add(1);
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
                    // Refresh against `new_period_ns` in case shortening the
                    // period expired the active window, then immediately
                    // throttle if accumulated usage already exceeds the newly
                    // lowered quota (`B-04`).
                    if inner.period_started {
                        inner.refresh_window_locked(now_ns, new_period_ns);
                    }
                    if inner.period_started && inner.period_usage_ns > new_max_ns {
                        let new_deadline = inner
                            .period_start_ns
                            .saturating_add(new_period_ns)
                            .max(now_ns.saturating_add(1));
                        inner.record_throttle_locked(now_ns, new_deadline);
                        self.cached_throttled_until_ns
                            .store(new_deadline, Ordering::Release);
                        true
                    } else {
                        self.cached_throttled_until_ns.store(0, Ordering::Release);
                        false
                    }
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

    #[inline]
    fn snapshot_stats_from_inner(inner: &CpuQuotaInner, now_ns: u64) -> (u64, u64, u64) {
        let mut periods = inner.nr_periods;
        if inner.period_started {
            periods = periods.saturating_add(1);
        }
        let mut throttled_ns = inner.throttled_ns;
        if inner.throttled_active && inner.throttled_until_ns != 0 {
            let end = now_ns.min(inner.throttled_until_ns);
            throttled_ns =
                throttled_ns.saturating_add(end.saturating_sub(inner.throttled_start_ns));
        }
        (periods, inner.nr_throttled, throttled_ns)
    }

    #[cfg(any(test, feature = "host_harness"))]
    #[inline]
    fn snapshot_stats_at(&self, now_ns: u64) -> (u64, u64, u64) {
        with_quota_irq_lock(|| {
            let inner = self.inner.lock();
            Self::snapshot_stats_from_inner(&inner, now_ns)
        })
    }

    /// Monotonic, race-free `cpu.stat` snapshot under the leaf quota lock.
    /// Samples `now_ns` strictly inside `self.inner.lock()` so it is totally
    /// ordered with `apply_limit` and `clear_on_delete`.
    #[inline]
    fn snapshot_stats(&self) -> (u64, u64, u64) {
        with_quota_irq_lock(|| {
            let inner = self.inner.lock();
            let now_ns = crate::get_ticks().saturating_mul(1_000_000);
            Self::snapshot_stats_from_inner(&inner, now_ns)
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
    /// NOTHING was accumulated because `CGROUP_REGISTRY` was transiently
    /// contended while this task's cgroup hierarchy has NO active finite
    /// `cpu.max` or freeze (`(ACTIVE_CPU_QUOTA_COUNT == 0 && ANY_CGROUP_FROZEN == 0)`
    /// or `cgroup_has_active_quota_or_frozen_lockfree(cgroup_id) == Ok(false)`).
    /// The caller stashes `delta_ns` into `ExecAcctExt::cpu_usage_debt_ns`
    /// for eventual exact `cpuacct`-only repayment, without imposing mandatory
    /// quota preemption or retroactively billing any subsequently installed
    /// `cpu.max` quota (B8-04 / B9-M03).
    UsageContentionDeferred,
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
}

/// Maximum burst window for IO token bucket (seconds).
///
/// Allows short bursts of up to 4 seconds worth of tokens, smoothing
/// out bursty workloads while still enforcing long-term average limits.
const IO_BURST_SECS: u64 = 4;

/// Nanoseconds per second constant.
const NS_PER_SEC: u64 = 1_000_000_000;

/// Internal token bucket state for IO bandwidth and IOPS throttling.
///
/// Each cgroup has one of these, tracking both bytes/sec and IOPS tokens.
/// Protected by a mutex in `IoThrottleState`.
#[derive(Debug)]
struct IoBucketState {
    /// Last time tokens were refilled (nanoseconds since boot).
    last_refill_ns: u64,
    /// Current available byte tokens (decremented on IO, refilled over time).
    byte_tokens: u64,
    /// Current available IOPS tokens (decremented on IO, refilled over time).
    iops_tokens: u64,
    /// If non-zero, throttled until this time (nanoseconds since boot).
    throttle_until_ns: u64,
}

impl IoBucketState {
    /// Refill tokens based on elapsed time since last refill.
    ///
    /// Token bucket algorithm: tokens accumulate at the configured rate,
    /// normally capped at `rate * IO_BURST_SECS` to allow bounded bursts.
    ///
    /// # CODEX FIX: Stale Token Clamping
    ///
    /// When limits change from unlimited to limited, tokens may be at u64::MAX.
    /// This function now clamps tokens to the cap to prevent limit bypass.
    ///
    /// # CODEX FIX: Oversized I/O Support
    ///
    /// A single I/O larger than the burst capacity would deadlock because refill
    /// caps at `rate * burst`. To prevent this, `requested_bytes` extends the
    /// effective cap so large I/Os can eventually accumulate enough tokens.
    fn refill(&mut self, limits: &CgroupLimits, now_ns: u64, requested_bytes: u64) {
        let elapsed = if self.last_refill_ns == 0 {
            0
        } else {
            now_ns.saturating_sub(self.last_refill_ns)
        };

        // Refill byte tokens
        if let Some(bps) = limits.io_max_bytes_per_sec {
            let burst_cap = bps.saturating_mul(IO_BURST_SECS);
            // Allow cap to grow to requested_bytes to prevent deadlock on large I/O
            let effective_cap = burst_cap.max(requested_bytes);

            if self.last_refill_ns == 0 {
                // First refill: grant full burst capacity (not request-extended)
                self.byte_tokens = burst_cap;
            } else {
                // CODEX FIX: Clamp stale tokens when limit tightened or toggled on
                if self.byte_tokens > effective_cap {
                    self.byte_tokens = effective_cap;
                }
                if elapsed > 0 && self.byte_tokens < effective_cap {
                    // Proportional refill: tokens = elapsed_secs * rate
                    let add = ((elapsed as u128 * bps as u128) / NS_PER_SEC as u128) as u64;
                    self.byte_tokens =
                        core::cmp::min(effective_cap, self.byte_tokens.saturating_add(add));
                }
            }
        } else {
            self.byte_tokens = u64::MAX;
        }

        // Refill IOPS tokens
        if let Some(iops) = limits.io_max_iops_per_sec {
            let cap = iops.saturating_mul(IO_BURST_SECS);
            if self.last_refill_ns == 0 {
                self.iops_tokens = cap;
            } else {
                // CODEX FIX: Clamp stale tokens when limit tightened or toggled on
                if self.iops_tokens > cap {
                    self.iops_tokens = cap;
                }
                if elapsed > 0 && self.iops_tokens < cap {
                    let add = ((elapsed as u128 * iops as u128) / NS_PER_SEC as u128) as u64;
                    self.iops_tokens = core::cmp::min(cap, self.iops_tokens.saturating_add(add));
                }
            }
        } else {
            self.iops_tokens = u64::MAX;
        }

        // Clear expired throttle
        if self.throttle_until_ns != 0 && now_ns >= self.throttle_until_ns {
            self.throttle_until_ns = 0;
        }

        self.last_refill_ns = now_ns;
    }
}

/// Per-cgroup IO throttle state.
///
/// Wraps `IoBucketState` in a mutex for thread-safe access.
/// The mutex is only held during token accounting (microsecond-scale),
/// never while waiting for IO or rescheduling, avoiding deadlock with
/// the block layer's device locks.
#[derive(Debug)]
struct IoThrottleState {
    state: Mutex<IoBucketState>,
}

impl IoThrottleState {
    const fn new() -> Self {
        Self {
            state: Mutex::new(IoBucketState {
                last_refill_ns: 0,
                byte_tokens: 0,
                iops_tokens: 0,
                throttle_until_ns: 0,
            }),
        }
    }

    /// Charge IO tokens for a single operation.
    ///
    /// Refills tokens based on elapsed time, then attempts to consume tokens
    /// for the given operation. If insufficient tokens are available, computes
    /// the time until enough tokens will have accumulated and returns
    /// `Throttled(until_ns)`.
    ///
    /// # Arguments
    ///
    /// * `limits` - Current cgroup limits (must be locked by caller)
    /// * `bytes` - Number of bytes in this I/O operation
    /// * `now_ns` - Current time in nanoseconds since boot
    /// * `stats` - Cgroup stats for recording throttle events
    fn charge(
        &self,
        limits: &CgroupLimits,
        bytes: u64,
        now_ns: u64,
        stats: &CgroupStats,
    ) -> IoThrottleStatus {
        let mut bucket = self.state.lock();
        bucket.refill(limits, now_ns, bytes);

        // If still in a throttle window, return immediately
        if bucket.throttle_until_ns != 0 && now_ns < bucket.throttle_until_ns {
            return IoThrottleStatus::Throttled(bucket.throttle_until_ns);
        }

        let mut throttle_until = 0u64;

        // Check byte budget
        if let Some(bps) = limits.io_max_bytes_per_sec {
            if bucket.byte_tokens < bytes {
                // Not enough tokens: compute wait time for deficit to refill
                let deficit = bytes - bucket.byte_tokens;
                let wait_ns =
                    ((deficit as u128 * NS_PER_SEC as u128) + (bps as u128 - 1)) / bps as u128;
                throttle_until = now_ns.saturating_add(wait_ns as u64);
            } else {
                bucket.byte_tokens = bucket.byte_tokens.saturating_sub(bytes);
            }
        }

        // Check IOPS budget
        if let Some(iops) = limits.io_max_iops_per_sec {
            if bucket.iops_tokens == 0 {
                // No IOPS tokens: wait for one token to refill
                let nanos_per_io = NS_PER_SEC.checked_div(iops.max(1)).unwrap_or(NS_PER_SEC);
                throttle_until = throttle_until.max(now_ns.saturating_add(nanos_per_io));
            } else {
                bucket.iops_tokens = bucket.iops_tokens.saturating_sub(1);
            }
        }

        if throttle_until != 0 {
            bucket.throttle_until_ns = throttle_until;
            stats.io_throttle_events.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
            return IoThrottleStatus::Throttled(throttle_until);
        }

        IoThrottleStatus::Allowed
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
    /// Monotonic max `pub_mono_ns` across all committed weight publications
    /// affecting this cgroup's hierarchy, updated in Phase 2 before
    /// `CGROUP_WEIGHT_PHASE2_DONE_GEN` advances (`B23-03 / C23-M2`).
    last_weight_pub_mono_ns: AtomicU64,
    /// Write-once full-64-bit pre-boundary baseline `(future_clamp_prev_gen,
    /// future_clamp_prev_scale)` set when a regressed publication clock clamps
    /// a transition into the future (`A-03 / A-04 / B35-05 / B36-05 / C35-M2`).
    /// Read completely lock-free under `CGROUP_REGISTRY` with zero
    /// `WEIGHT_HIST_SLOTS` seqlock dependency and zero 48-bit generation ceiling.
    future_clamp_prev_gen: AtomicU64,
    future_clamp_prev_scale: AtomicU32,
    /// 1-based index into `WEIGHT_HIST_SLOTS` (`0` = no slot allocated yet),
    /// enabling exact exhausted-pool fallback even when `WEIGHT_HIST_INDEX_SEQ`
    /// is contended (`A25-2 / B25-02 / C25-M1`).
    weight_hist_slot_plus_one: core::sync::atomic::AtomicU16,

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
    /// Write-once full-64-bit future-clamp baseline (`A-03 / A-04 / B35-05 /
    /// B36-05 / C35-M2`). Stores `future_clamp_prev_gen` before publishing
    /// `future_clamp_prev_scale` (`!= 0`) via Release CAS so lock-free readers
    /// observe a coherent `(scale, gen)` pair across the full `u64` range.
    #[inline]
    fn record_future_clamp_once(&self, prev_gen: u64, prev_scale: u32) {
        if prev_scale == 0 || self.future_clamp_prev_scale.load(Ordering::Acquire) != 0 {
            return;
        }
        self.future_clamp_prev_gen
            .store(prev_gen, Ordering::Relaxed);
        let _ = self.future_clamp_prev_scale.compare_exchange(
            0,
            prev_scale,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    #[inline]
    fn future_clamp_baseline(&self) -> Option<(u64, u64)> {
        let s = self.future_clamp_prev_scale.load(Ordering::Acquire);
        if s == 0 {
            None
        } else {
            let g = self.future_clamp_prev_gen.load(Ordering::Relaxed);
            Some((s as u64, g))
        }
    }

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
                last_weight_pub_mono_ns: AtomicU64::new(0),
                future_clamp_prev_gen: AtomicU64::new(0),
                future_clamp_prev_scale: AtomicU32::new(0),
                weight_hist_slot_plus_one: core::sync::atomic::AtomicU16::new(0),
                stats: CgroupStats::new(),
                processes: Mutex::new(AdmittedSet::new(HeapClass::Cgroup)),
                membership_frozen: AtomicBool::new(false),
                ref_count: AtomicU32::new(1),
                deleted: AtomicBool::new(false),
                delegate_uid: Mutex::new(None),
                cpu_quota: CpuQuotaState::new(), // CPU quota tracking
                io_throttle: IoThrottleState::new(), // IO throttle state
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
                eff_io_bps = Some(eff_io_bps.map_or(v, |e: u64| e.min(v)));
            }
            if let Some(v) = al.io_max_iops_per_sec {
                eff_io_iops = Some(eff_io_iops.map_or(v, |e: u64| e.min(v)));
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

        // io.max bytes per sec
        if let Some(bps) = updated.io_max_bytes_per_sec {
            if let Some(ebps) = eff_io_bps {
                if bps > ebps {
                    return Err(CgroupError::PermissionDenied);
                }
            }
        }

        // io.max IOPS
        if let Some(iops) = updated.io_max_iops_per_sec {
            if let Some(eiops) = eff_io_iops {
                if iops > eiops {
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

        // Enforce strict `< 2^48` ID cap so every allocated cgroup ID is
        // representable in the 48-bit packed `WEIGHT_HIST_INDEX` and
        // `CGROUP_WEIGHT_SCALE_CACHE` slots without silent fallback (B10-M03).
        let id = NEXT_CGROUP_ID
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |id| {
                let next = id.checked_add(1)?;
                (id < CGROUP_WEIGHT_ID48_LIMIT).then_some(next)
            })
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
                last_weight_pub_mono_ns: AtomicU64::new(0),
                future_clamp_prev_gen: AtomicU64::new(0),
                future_clamp_prev_scale: AtomicU32::new(0),
                weight_hist_slot_plus_one: core::sync::atomic::AtomicU16::new(0),
                stats: CgroupStats::new(),
                processes: Mutex::new(AdmittedSet::new(HeapClass::Cgroup)),
                membership_frozen: AtomicBool::new(false),
                ref_count: AtomicU32::new(1),
                deleted: AtomicBool::new(false),
                delegate_uid: Mutex::new(None),
                cpu_quota: CpuQuotaState::new(), // CPU quota tracking
                io_throttle: IoThrottleState::new(), // IO throttle state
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
                // Serialize child publication with weight/quota/freeze writers
                // (`CPU_WEIGHT_PUBLISH_LOCK` -> `CGROUP_REGISTRY.write()` ->
                // `parent.children`) so the child's inherited weight baseline
                // and non-root `quota_active` mirror are initialized atomically
                // BEFORE the child becomes visible in `CGROUP_REGISTRY`
                // (B10-01 / B10-02 / B10-06).
                let _pub_guard = CPU_WEIGHT_PUBLISH_LOCK.lock();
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
                        // Still holding BOTH `CPU_WEIGHT_PUBLISH_LOCK` and
                        // `CGROUP_REGISTRY.write()`: initialize the child's
                        // inherited committed weight baseline, cache entry, and
                        // non-root `quota_active` mirror BEFORE releasing
                        // `registry` so no caller can ever observe an
                        // uninitialized child (B10-01 / B10-02 / B10-06).
                        let com_gen = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
                        let inherited_scale =
                            compute_effective_cpu_weight_scale_from_registry(&registry, id)
                                .unwrap_or(100);
                        let active =
                            ancestry_has_nonroot_quota_or_frozen_in_registry(&registry, id);
                        init_new_cgroup_slot_with_registry_locked(
                            id,
                            com_gen,
                            inherited_scale,
                            active,
                            &registry,
                        );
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
    /// Apply limits to this cgroup node (production entry point sampling live clocks).
    pub fn set_limit(&self, updated: CgroupLimits) -> Result<(), CgroupError> {
        self.set_limit_with_clock_internal(
            updated,
            || {
                (
                    crate::time::monotonic_ns(),
                    crate::time::get_ticks().saturating_mul(1_000_000),
                )
            },
            || {},
            || {},
            || {},
            || {},
        )
    }

    /// Apply limits with an injected `(now_mono_ns, now_budget_ns)` clock for
    /// deterministic live-weight-boundary testing (A4-MAJOR-03). Restricted to
    /// test/hosted builds so production bare-metal `sample_clock()` is provably
    /// non-reentrant `monotonic_ns()` under `without_irqs_cgroup` (`A27-1`).
    #[cfg(any(test, feature = "host_harness"))]
    pub fn set_limit_with_clock(
        &self,
        updated: CgroupLimits,
        sample_clock: impl FnMut() -> (u64, u64),
    ) -> Result<(), CgroupError> {
        self.set_limit_with_clock_internal(updated, sample_clock, || {}, || {}, || {}, || {})
    }

    /// Hosted test helper: invoke `on_before_commit` after reserving the new
    /// publishing generation and storing `cpu_weight_atomic`, BEFORE Phase 1
    /// writes transition records and advances `CGROUP_WEIGHT_COMMITTED_GEN`
    /// (A7-MAJOR-01 / B7-01 / C7-M1).
    #[cfg(any(test, feature = "host_harness"))]
    pub fn set_limit_with_clock_and_hook(
        &self,
        updated: CgroupLimits,
        sample_clock: impl FnMut() -> (u64, u64),
        on_before_commit: impl FnOnce(),
    ) -> Result<(), CgroupError> {
        self.set_limit_with_clock_internal(
            updated,
            sample_clock,
            on_before_commit,
            || {},
            || {},
            || {},
        )
    }

    /// Hosted test helper: invoke BOTH `on_before_commit` (before Phase 1) AND
    /// `on_after_sample_before_commit` (after `sample_clock()` returns
    /// `pub_mono_ns`, BEFORE `WEIGHT_GEN_PUB_MONO` and
    /// `CGROUP_WEIGHT_COMMITTED_GEN` are published — A8-MAJOR-01 / B8-01 / C8-M3).
    #[cfg(any(test, feature = "host_harness"))]
    pub fn set_limit_with_clock_and_hooks(
        &self,
        updated: CgroupLimits,
        sample_clock: impl FnMut() -> (u64, u64),
        on_before_commit: impl FnOnce(),
        on_after_sample_before_commit: impl FnOnce(),
    ) -> Result<(), CgroupError> {
        self.set_limit_with_clock_internal(
            updated,
            sample_clock,
            on_before_commit,
            on_after_sample_before_commit,
            || {},
            || {},
        )
    }

    /// Hosted test helper: invoke `on_after_quota_mirror` between mirror
    /// activation and applying `cpu_quota.apply_limit` (C10-m3).
    #[cfg(test)]
    pub fn set_limit_cpu_max_with_hook(
        &self,
        updated: CgroupLimits,
        on_after_quota_mirror: impl FnOnce(),
    ) -> Result<(), CgroupError> {
        self.set_limit_with_clock_internal(
            updated,
            || {
                (
                    crate::time::monotonic_ns(),
                    crate::time::get_ticks().saturating_mul(1_000_000),
                )
            },
            || {},
            || {},
            on_after_quota_mirror,
            || {},
        )
    }

    /// Hosted test helper: invoke `on_lock_contended` after observing a failed
    /// `CPU_WEIGHT_PUBLISH_LOCK.try_lock()` attempt so forced-overlap tests
    /// prove deterministic competing lock acquisition (C12-M2).
    #[cfg(test)]
    pub fn set_limit_with_lock_contention_hook(
        &self,
        updated: CgroupLimits,
        on_lock_contended: impl FnOnce(),
    ) -> Result<(), CgroupError> {
        self.set_limit_with_clock_internal(
            updated,
            || {
                (
                    crate::time::monotonic_ns(),
                    crate::time::get_ticks().saturating_mul(1_000_000),
                )
            },
            || {},
            || {},
            || {},
            on_lock_contended,
        )
    }

    fn set_limit_with_clock_internal(
        &self,
        updated: CgroupLimits,
        mut sample_clock: impl FnMut() -> (u64, u64),
        on_before_commit: impl FnOnce(),
        on_after_sample_before_commit: impl FnOnce(),
        on_after_quota_mirror: impl FnOnce(),
        on_lock_contended: impl FnOnce(),
    ) -> Result<(), CgroupError> {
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

        // Serialize weight publications AND `cpu.max` quota-applicability
        // updates under `CPU_WEIGHT_PUBLISH_LOCK` so generations, per-cgroup
        // transition history, subtree reconciliation, and `quota_active`
        // mirrors always commit in strict total order without finite-vs-
        // unlimited races (A4-MAJOR-03 / A5-MAJOR-02 / A6-MAJOR-01 /
        // A9-MAJOR-08 / B9-02 / C9-M4).
        //
        // Unwind-safe RAII rollback guard ensures a panic inside hosted test
        // hooks (`on_before_commit` / `on_after_sample_before_commit`) never
        // leaves global publication markers dirty (C9-m3).
        struct WeightPubRollbackGuard<'a> {
            node: &'a CgroupNode,
            prev_weight: u32,
            prev_limits_weight: Option<u32>,
            prev_com_gen: u64,
            aborted_gen: u64,
            aborted_pub_seq: u64,
            active: bool,
        }
        impl Drop for WeightPubRollbackGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    self.node
                        .cpu_weight_atomic
                        .store(self.prev_weight, Ordering::Release);
                    {
                        let mut limits = self.node.limits.lock();
                        limits.cpu_weight = self.prev_limits_weight;
                    }
                    rollback_weight_hist_undo_locked();
                    clear_staged_weight_gen_pub_mono_locked(self.aborted_gen, self.aborted_pub_seq);
                    // Advance `CGROUP_WEIGHT_PUB_SEQ` BEFORE exposing the
                    // restored quiescent `CGROUP_WEIGHT_PUBLISHING_GEN` (and
                    // clearing `PUBLISHING_ROOT_CGROUP_ID`) so NO reader that
                    // sampled `seq1` after sequence reservation and read a
                    // tentative weight can ever validate `seq2 == seq1 &&
                    // pub2 == com2` in the gap between stores (`A25-7 / B25-06 /
                    // A26-1 / B26-01 / C26-m2`).
                    let _ = CGROUP_WEIGHT_PUB_SEQ.fetch_update(
                        Ordering::AcqRel,
                        Ordering::Acquire,
                        |s| Some(s.wrapping_add(1).max(1)),
                    );
                    #[cfg(test)]
                    {
                        ROLLBACK_BEFORE_RESTORE_PUB_SEQ.store(
                            CGROUP_WEIGHT_PUB_SEQ.load(Ordering::Acquire),
                            Ordering::Release,
                        );
                        ROLLBACK_BEFORE_RESTORE_PUB_GEN.store(
                            CGROUP_WEIGHT_PUBLISHING_GEN.load(Ordering::Acquire),
                            Ordering::Release,
                        );
                    }
                    CGROUP_WEIGHT_COMMIT_STAGE.store(0, Ordering::Release);
                    CGROUP_WEIGHT_ACTIVE_PUB_SEQ.store(0, Ordering::Release);
                    PUBLISHING_ROOT_CGROUP_ID.store(0, Ordering::Release);
                    CGROUP_WEIGHT_PUBLISHING_GEN.store(self.prev_com_gen, Ordering::Release);
                }
            }
        }
        struct RootQuotaActivatingGuard(bool);
        impl Drop for RootQuotaActivatingGuard {
            fn drop(&mut self) {
                if self.0 {
                    ROOT_QUOTA_ACTIVATING.store(false, Ordering::Release);
                }
            }
        }

        let mut wake_unthrottled = false;
        let mut weight_kick_mask = 0u64;
        let cpu_max_finite = updated.cpu_max.map(|(max_us, _)| max_us != u64::MAX);
        if updated.cpu_weight.is_some() || updated.cpu_max.is_some() {
            let _pub_guard = acquire_cpu_weight_publish_lock(on_lock_contended);
            // Pre-reserve any evicted history/pub_mono archive chunks BEFORE
            // arming tentative quota mirrors, mutating `self.limits`, or
            // entering `CGROUP_WEIGHT_COMMIT_STAGE` so OOM cleanly aborts
            // `set_limit` with `OutOfMemory` and ZERO observable side effects
            // (`A30-07..08 / B30-03..04 / A31-15 / B31-13 / C31-M4`).
            let _archive_pin = if let Some(v) = updated.cpu_weight {
                if v != self.cpu_weight_atomic.load(Ordering::Acquire) {
                    let prev_com = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
                    let next_gen = prev_com.wrapping_add(1).max(2);
                    pre_reserve_weight_archives_before_limit_locked(self.id, next_gen)?
                } else {
                    WeightArchiveReservationGuard::none()
                }
            } else {
                WeightArchiveReservationGuard::none()
            };
            let _root_quota_guard = if cpu_max_finite == Some(true) && self.id == 0 {
                ROOT_QUOTA_ACTIVATING.store(true, Ordering::Release);
                RootQuotaActivatingGuard(true)
            } else {
                if cpu_max_finite == Some(true) {
                    refresh_subtree_quota_active_locked(self.id, true);
                }
                RootQuotaActivatingGuard(false)
            };
            on_after_quota_mirror();
            let mut weight_change_gen: Option<(u64, u64)> = None;
            let mut pub_rollback = WeightPubRollbackGuard {
                node: self,
                prev_weight: 100,
                prev_limits_weight: None,
                prev_com_gen: 1,
                aborted_gen: 0,
                aborted_pub_seq: 0,
                active: false,
            };
            {
                let mut limits = self.limits.lock();
                if let Some(v) = updated.cpu_weight {
                    let prev = self.cpu_weight_atomic.load(Ordering::Acquire);
                    let prev_limits_w = limits.cpu_weight;
                    limits.cpu_weight = Some(v);
                    if v != prev {
                        let prev_com = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
                        let next_gen = prev_com.wrapping_add(1).max(2);
                        let pub_seq = CGROUP_WEIGHT_PUB_SEQ
                            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |s| {
                                Some(s.wrapping_add(1).max(1))
                            })
                            .map(|prev_s| prev_s.wrapping_add(1).max(1))
                            .unwrap_or(1);
                        clear_weight_hist_undo_locked();
                        // Arm unwind-safe rollback guard BEFORE publishing
                        // `CGROUP_WEIGHT_PUBLISHING_GEN` / `cpu_weight_atomic`.
                        pub_rollback.prev_weight = prev;
                        pub_rollback.prev_limits_weight = prev_limits_w;
                        pub_rollback.prev_com_gen = prev_com;
                        pub_rollback.aborted_gen = next_gen;
                        pub_rollback.aborted_pub_seq = pub_seq;
                        pub_rollback.active = true;
                        PUBLISHING_ROOT_PREV_WEIGHT.store(prev as u64, Ordering::Release);
                        PUBLISHING_ROOT_CGROUP_ID.store(self.id, Ordering::Release);
                        CGROUP_WEIGHT_PUBLISHING_GEN.store(next_gen, Ordering::Release);
                        self.cpu_weight_atomic.store(v, Ordering::Release);
                        weight_change_gen = Some((next_gen, pub_seq));
                    } else {
                        self.cpu_weight_atomic.store(v, Ordering::Release);
                        bump_cpu_weight_generation_quiescent_locked();
                    }
                }
                if let Some(v) = updated.cpu_max {
                    limits.cpu_max = Some(v);
                    wake_unthrottled = self.cpu_quota.apply_limit(v.0, v.1);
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
                    limits.io_max_bytes_per_sec = Some(v);
                }
                if let Some(v) = updated.io_max_iops_per_sec {
                    limits.io_max_iops_per_sec = Some(v);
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
            drop(_root_quota_guard);
            if cpu_max_finite == Some(false) && self.id != 0 {
                refresh_subtree_quota_active_locked(self.id, false);
            }
            if let Some((published_gen, pub_seq)) = weight_change_gen {
                on_before_commit();
                weight_kick_mask = reconcile_subtree_after_weight_change_locked(
                    self.id,
                    published_gen,
                    pub_seq,
                    &mut sample_clock,
                    on_after_sample_before_commit,
                    &mut pub_rollback.active,
                );
            }
        } else {
            let mut limits = self.limits.lock();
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
                limits.io_max_bytes_per_sec = Some(v);
            }
            if let Some(v) = updated.io_max_iops_per_sec {
                limits.io_max_iops_per_sec = Some(v);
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
        if weight_kick_mask != 0 {
            crate::process::notify_cpuset_kick_cpus(weight_kick_mask);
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

    /// Returns whether this cgroup currently holds a finite `cpu.max` quota
    /// registered in `ACTIVE_CPU_QUOTA_COUNT` (`C33-m2`).
    #[cfg(test)]
    pub fn has_active_cpu_quota_for_test(&self) -> bool {
        self.cpu_quota.has_finite_limit.load(Ordering::Acquire)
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

    /// Snapshot per-cgroup PSI metrics (`cpu.pressure`, `memory.pressure`, `io.pressure`).
    pub fn psi_snapshot(&self, resource: PsiResource) -> PsiSnapshot {
        let now_ns = crate::get_ticks().saturating_mul(1_000_000);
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
        self.set_frozen_internal(freeze, || {}, || {})
    }

    #[cfg(test)]
    pub fn set_frozen_with_hook(
        &self,
        freeze: bool,
        on_after_mirror_before_flag: impl FnOnce(),
    ) -> Result<(), CgroupError> {
        self.set_frozen_internal(freeze, on_after_mirror_before_flag, || {})
    }

    #[cfg(test)]
    pub fn set_frozen_with_lock_contention_hook(
        &self,
        freeze: bool,
        on_lock_contended: impl FnOnce(),
    ) -> Result<(), CgroupError> {
        self.set_frozen_internal(freeze, || {}, on_lock_contended)
    }

    fn set_frozen_internal(
        &self,
        freeze: bool,
        on_after_mirror_before_flag: impl FnOnce(),
        on_lock_contended: impl FnOnce(),
    ) -> Result<(), CgroupError> {
        if self.id == 0 {
            return Err(CgroupError::InvalidLimit);
        }
        // Serialize freeze/thaw mutation AND subtree `quota_active` mirror
        // reconciliation under `CPU_WEIGHT_PUBLISH_LOCK` -> `self.freeze_lock`
        // so concurrent freeze/thaw/cpu.max writers can never leave a stale
        // `quota_active == false` mirror on a frozen hierarchy (A9-MAJOR-08 /
        // B9-02 / C9-M4).
        let changed = {
            let _pub_guard = acquire_cpu_weight_publish_lock(on_lock_contended);
            if freeze {
                // Always arm subtree `quota_active` mirrors BEFORE checking
                // `self.deleted` under `self.freeze_lock` so a tentative
                // `delete_cgroup` that later rolls back can never cause
                // `set_frozen(true)` to skip mirror activation (B11-01).
                refresh_subtree_quota_active_locked(self.id, true);
            }
            on_after_mirror_before_flag();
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
                        let _ = ANY_CGROUP_FROZEN.fetch_update(
                            Ordering::AcqRel,
                            Ordering::Relaxed,
                            |v| Some(v.saturating_add(1)),
                        );
                        self.frozen.store(true, Ordering::Release);
                    } else {
                        // Clear self.frozen BEFORE decrementing global counter so another
                        // frozen node can never see ANY_CGROUP_FROZEN dip to 0 prematurely.
                        self.frozen.store(false, Ordering::Release);
                        let _ = ANY_CGROUP_FROZEN.fetch_update(
                            Ordering::AcqRel,
                            Ordering::Relaxed,
                            |v| Some(v.saturating_sub(1)),
                        );
                    }
                    true
                } else {
                    false
                }
            };
            if changed && !freeze {
                refresh_subtree_quota_active_locked(self.id, false);
            }
            changed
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
pub fn try_lookup_cgroup(id: CgroupId) -> Option<CgroupArc> {
    if id == 0 {
        return Some(ROOT_CGROUP.clone());
    }
    CGROUP_REGISTRY.try_read().and_then(|g| g.get(&id).cloned())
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
    delete_cgroup_internal(id, || {})
}

#[cfg(test)]
fn delete_cgroup_with_tentative_hook(
    id: CgroupId,
    on_while_tentatively_deleted: impl FnOnce(),
) -> Result<(), CgroupError> {
    delete_cgroup_internal(id, on_while_tentatively_deleted)
}

fn delete_cgroup_internal(
    id: CgroupId,
    on_while_tentatively_deleted: impl FnOnce(),
) -> Result<(), CgroupError> {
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

    // Validate candidate existence and basic emptiness BEFORE provisioning
    // retired-history archive capacity so failed deletes of nonexistent or
    // busy cgroups never grow `WEIGHT_HIST_EVICTED_ARCHIVE.by_cg` (`A31-16 /
    // B31-15`).
    {
        let pre_node = lookup_cgroup(id).ok_or(CgroupError::NotFound)?;
        if pre_node.membership_frozen.load(Ordering::Acquire)
            || pre_node.deleted.load(Ordering::Acquire)
            || !pre_node.children.lock().is_empty()
            || !pre_node.processes.lock().is_empty()
        {
            return Err(CgroupError::NotEmpty);
        }
    }
    struct DeleteArchiveCleanupGuard {
        id: CgroupId,
        armed: bool,
        _pin: WeightArchiveReservationGuard,
    }
    impl Drop for DeleteArchiveCleanupGuard {
        fn drop(&mut self) {
            if self.armed {
                discard_empty_hist_archive_entry_process_ctx(self.id);
            }
        }
    }
    let slot_has_history = lookup_weight_hist_slot_lockfree(id)
        .ok()
        .flatten()
        .is_some_and(|i| {
            WEIGHT_HIST_SLOTS[i].len.load(Ordering::Relaxed) > 0
                || WEIGHT_HIST_SLOTS[i]
                    .prev_evicted_gen
                    .load(Ordering::Relaxed)
                    != 0
        });
    let mut _delete_archive_guard = if crate::sched_policy::unresolved_weight_pending_count() > 0
        || slot_has_history
    {
        let pin = pre_reserve_hist_archive_for_delete_process_ctx(id, WEIGHT_HIST_PER_CG_CAP + 2)?;
        DeleteArchiveCleanupGuard {
            id,
            armed: true,
            _pin: pin,
        }
    } else {
        DeleteArchiveCleanupGuard {
            id,
            armed: false,
            _pin: WeightArchiveReservationGuard::none(),
        }
    };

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
        reconcile_after_failed_delete(id);
        return Err(CgroupError::NotEmpty);
    }
    if !node.processes.lock().is_empty() {
        // Rollback deleted flag since deletion failed
        node.deleted.store(false, Ordering::Release);
        drop(registry);
        drop(node);
        reconcile_after_failed_delete(id);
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
        reconcile_after_failed_delete(id);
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
        on_while_tentatively_deleted();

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
            reconcile_after_failed_delete(id);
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
    {
        let _pub_guard = CPU_WEIGHT_PUBLISH_LOCK.lock();
        retire_cgroup_weight_history_locked(id);
        _delete_archive_guard.armed = false;
        bump_cpu_weight_generation_quiescent_locked();
    }
    drop(_delete_archive_guard);
    reclaim_empty_evicted_archives_process_ctx();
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
    migrate_task_impl(task, from_id, to_id, None)
}

fn migrate_task_impl(
    task: TaskId,
    from_id: CgroupId,
    to_id: CgroupId,
    probe: Option<&CgroupMigrationProbe<'_>>,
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

        drop(source_chain);
        drop(target_chain);
        drop(freeze);

        match outcome {
            LockedMigrationOutcome::Retry {
                preferred,
                required,
            } => {
                drop(prepared_target.take());
                prepared_target = Some(prepare_set_capacity_with_fallback(preferred, required)?);
            }
            LockedMigrationOutcome::Complete {
                retired_target,
                retired_source,
            } => {
                drop(prepared_target.take());
                drop(retired_target);
                drop(retired_source);
                return Ok(());
            }
            LockedMigrationOutcome::Failed {
                error,
                retired_target,
            } => {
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
/// Returns `None` if the cgroup table cannot be locked without blocking, or
/// `Some(scale)` where `100` == 1.0x, clamped to `[1, 10_000]`.
fn compute_effective_cpu_weight_scale_from_registry(
    registry: &AdmittedMap<CgroupId, CgroupArc>,
    cgroup_id: CgroupId,
) -> Option<u64> {
    compute_effective_cpu_weight_scale_from_registry_override(registry, cgroup_id, None)
}

fn compute_effective_cpu_weight_scale_from_registry_override(
    registry: &AdmittedMap<CgroupId, CgroupArc>,
    cgroup_id: CgroupId,
    override_node: Option<(CgroupId, u64)>,
) -> Option<u64> {
    let origin = registry.get(&cgroup_id)?;
    // Exact fixed-size multiword integer arithmetic (`100 * prod(w_i) / 100^k`)
    // avoids intermediate truncation error and `u128` overflow across all
    // `MAX_CGROUP_DEPTH = 32` levels (`100 * 10_000^33 < 2^446 < 2^512`) with
    // zero heap allocation. Walk borrowed `&CgroupNode` references under the
    // held registry read guard to avoid `Arc::clone` / `Weak::upgrade` churn.
    let mut limbs: [u64; 8] = [100, 0, 0, 0, 0, 0, 0, 0];
    let mut cpu_levels: u32 = 0;
    let mut depth: u32 = 0;
    let mut cursor: Option<&CgroupNode> = Some(&**origin);
    while let Some(cgroup) = cursor {
        if cgroup.depth > 0 && cgroup.controllers.contains(CgroupControllers::CPU) {
            let raw_w = match override_node {
                Some((ov_id, ov_w)) if cgroup.id == ov_id => ov_w,
                _ => cgroup.cpu_weight_atomic.load(Ordering::Acquire) as u64,
            };
            let w = raw_w.clamp(1, 10_000) as u128;
            let mut carry: u128 = 0;
            for limb in &mut limbs {
                let prod = (*limb as u128) * w + carry;
                *limb = prod as u64;
                carry = prod >> 64;
            }
            cpu_levels = cpu_levels.saturating_add(1);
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
    // Divide the exact product by `100^cpu_levels` once at the end (using
    // repeated short division by 10_000 / 100; integer floor division is
    // associative: `floor(floor(N / a) / b) == floor(N / (a * b))`).
    let mut rem_levels = cpu_levels;
    while rem_levels > 0 {
        let div: u128 = if rem_levels >= 2 {
            rem_levels -= 2;
            10_000
        } else {
            rem_levels -= 1;
            100
        };
        let mut rem: u128 = 0;
        for limb in limbs.iter_mut().rev() {
            let cur = (rem << 64) | (*limb as u128);
            *limb = (cur / div) as u64;
            rem = cur % div;
        }
    }
    let scale = if limbs[1..].iter().any(|&x| x != 0) || limbs[0] >= 10_000 {
        10_000
    } else {
        limbs[0].clamp(1, 10_000)
    };
    Some(scale)
}

#[inline]
fn populate_weight_scale_cache(
    cgroup_id: CgroupId,
    gen_before: u64,
    pub_seq_before: u64,
    scale: u64,
    last_pub_mono_ns: u64,
) {
    if cgroup_id >= CGROUP_WEIGHT_ID48_LIMIT || gen_before == 0 {
        return;
    }
    let pub_after = CGROUP_WEIGHT_PUBLISHING_GEN.load(Ordering::Acquire);
    let com_after = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
    let seq_after = CGROUP_WEIGHT_PUB_SEQ.load(Ordering::Acquire);
    if pub_after == gen_before && com_after == gen_before && seq_after == pub_seq_before {
        let cache_idx = (cgroup_id as usize) & (CGROUP_WEIGHT_CACHE_SLOTS - 1);
        let slot = &CGROUP_WEIGHT_SCALE_CACHE[cache_idx];
        without_irqs_cgroup(|| {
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
                slot.last_pub_mono_ns
                    .store(last_pub_mono_ns, Ordering::Relaxed);
                slot.seq.store(s.wrapping_add(2), Ordering::Release);
            }
        });
    }
}

/// Lock-free / non-blocking hierarchical `cpu.weight` scale + per-cgroup max
/// committed publication timestamp lookup (`(committed_scale, committed_gen,
/// max_pub_mono_ns)`) when quiescent (`pub_gen == com_gen`), independent of
/// `WEIGHT_HIST`, immune to publication-abort ABA via `CGROUP_WEIGHT_PUB_SEQ`,
/// and valid across arbitrarily many unrelated cgroup commits
/// (`B23-03 / C23-M2 / A24-5`).
pub fn try_effective_committed_cpu_weight_scale_and_mono(
    cgroup_id: CgroupId,
) -> Option<(u64, u64, u64)> {
    if cgroup_id == 0 {
        return Some((100, CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire), 0));
    }
    let cacheable = cgroup_id < CGROUP_WEIGHT_ID48_LIMIT;
    let cache_idx = (cgroup_id as usize) & (CGROUP_WEIGHT_CACHE_SLOTS - 1);
    let pub_before = CGROUP_WEIGHT_PUBLISHING_GEN.load(Ordering::Acquire);
    let com_before = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
    if pub_before == 0 || pub_before != com_before {
        return None;
    }
    if cacheable {
        let slot = &CGROUP_WEIGHT_SCALE_CACHE[cache_idx];
        let s1 = slot.seq.load(Ordering::Acquire);
        if (s1 & 1) == 0 {
            let slot_gen = slot.gen.load(Ordering::Relaxed);
            let id_scale = slot.id_and_scale.load(Ordering::Relaxed);
            let slot_mono = slot.last_pub_mono_ns.load(Ordering::Relaxed);
            core::sync::atomic::fence(Ordering::Acquire);
            let s2 = slot.seq.load(Ordering::Relaxed);
            if s1 == s2
                && slot_gen == com_before
                && (id_scale >> 16) == cgroup_id
                && slot_mono != u64::MAX
            {
                return Some(((id_scale & 0xFFFF) as u64, com_before, slot_mono));
            }
        }
    }
    let registry = CGROUP_REGISTRY.try_read()?;
    for _ in 0..3 {
        let seq1 = CGROUP_WEIGHT_PUB_SEQ.load(Ordering::Acquire);
        let com1 = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
        let pub1 = CGROUP_WEIGHT_PUBLISHING_GEN.load(Ordering::Acquire);
        let done1 = CGROUP_WEIGHT_PHASE2_DONE_GEN.load(Ordering::Acquire);
        if pub1 != com1 {
            return None;
        }
        let origin = registry.get(&cgroup_id)?;
        if origin.future_clamp_baseline().is_some() {
            return None;
        }
        let scale = compute_effective_cpu_weight_scale_from_registry(&registry, cgroup_id)?;
        let node_mono = origin.last_weight_pub_mono_ns.load(Ordering::Acquire);
        let effective_mono = if done1 >= com1 {
            node_mono
        } else if done1.wrapping_add(1) == com1 {
            let latest_mono = read_weight_gen_pub_mono(com1)?;
            node_mono.max(latest_mono)
        } else {
            return None;
        };
        core::sync::atomic::fence(Ordering::Acquire);
        let com2 = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
        let pub2 = CGROUP_WEIGHT_PUBLISHING_GEN.load(Ordering::Acquire);
        let seq2 = CGROUP_WEIGHT_PUB_SEQ.load(Ordering::Acquire);
        if com1 == com2 && pub1 == pub2 && seq1 == seq2 {
            drop(registry);
            populate_weight_scale_cache(cgroup_id, com1, seq1, scale, effective_mono);
            return Some((scale, com1, effective_mono));
        }
    }
    None
}

/// Lock-free / non-blocking hierarchical `cpu.weight` scale lookup returning
/// `(committed_scale, committed_gen)` that NEVER observes uncommitted weights
/// even while another cgroup's publication is paused mid-flight or aborts
/// (`A8-MAJOR-02 / B8-03 / C8-M2 / A24-5 / B-05 / A-04 / B35-05 / C35-M2`).
pub fn try_effective_committed_cpu_weight_scale(cgroup_id: CgroupId) -> Option<(u64, u64)> {
    if cgroup_id == 0 {
        return Some((100, CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire)));
    }
    let cacheable = cgroup_id < CGROUP_WEIGHT_ID48_LIMIT;
    let cache_idx = (cgroup_id as usize) & (CGROUP_WEIGHT_CACHE_SLOTS - 1);
    let seq_before = CGROUP_WEIGHT_PUB_SEQ.load(Ordering::Acquire);
    let pub_before = CGROUP_WEIGHT_PUBLISHING_GEN.load(Ordering::Acquire);
    let com_before = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
    if cacheable && pub_before != 0 && pub_before == com_before {
        let slot = &CGROUP_WEIGHT_SCALE_CACHE[cache_idx];
        let s1 = slot.seq.load(Ordering::Acquire);
        if (s1 & 1) == 0 {
            let slot_gen = slot.gen.load(Ordering::Relaxed);
            let id_scale = slot.id_and_scale.load(Ordering::Relaxed);
            core::sync::atomic::fence(Ordering::Acquire);
            let s2 = slot.seq.load(Ordering::Relaxed);
            if s1 == s2 && slot_gen == com_before && (id_scale >> 16) == cgroup_id {
                return Some(((id_scale & 0xFFFF) as u64, com_before));
            }
        }
    }
    #[cfg(test)]
    hotpath_test_counters::inc_registry_reads();
    let Some(registry) = CGROUP_REGISTRY.try_read() else {
        let (scale, com_snap) = latest_published_weight_scale_and_gen(cgroup_id)?;
        if pub_before == com_before && com_snap == com_before {
            populate_weight_scale_cache(cgroup_id, com_before, seq_before, scale, u64::MAX);
        }
        return Some((scale, com_snap));
    };
    for _ in 0..3 {
        let seq1 = CGROUP_WEIGHT_PUB_SEQ.load(Ordering::Acquire);
        let com1 = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
        let pub1 = CGROUP_WEIGHT_PUBLISHING_GEN.load(Ordering::Acquire);
        let done1 = CGROUP_WEIGHT_PHASE2_DONE_GEN.load(Ordering::Acquire);
        let pub_root = PUBLISHING_ROOT_CGROUP_ID.load(Ordering::Acquire);
        let prev_w = PUBLISHING_ROOT_PREV_WEIGHT.load(Ordering::Acquire);
        let origin = registry.get(&cgroup_id)?;
        // Check lock-free write-once full-64-bit future clamp INSIDE the coherent
        // `(com1, pub1, pub_root, seq1) == (com2, pub2, pub_root2, seq2)`
        // snapshot window (`B-05 / A-04 / B35-05 / B36-05 / C35-M2`), completely
        // independent of `WEIGHT_HIST_SLOTS` seqlock contention!
        if let Some((clamp_scale, clamp_gen)) = origin.future_clamp_baseline() {
            return Some((clamp_scale, clamp_gen));
        }
        let override_node = (pub_root != 0 && pub1 != com1).then_some((pub_root, prev_w));
        let scale = compute_effective_cpu_weight_scale_from_registry_override(
            &registry,
            cgroup_id,
            override_node,
        )?;
        let cache_mono = if pub1 == com1 && done1 >= com1 {
            origin.last_weight_pub_mono_ns.load(Ordering::Acquire)
        } else {
            u64::MAX
        };
        core::sync::atomic::fence(Ordering::Acquire);
        let com2 = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
        let pub2 = CGROUP_WEIGHT_PUBLISHING_GEN.load(Ordering::Acquire);
        let pub_root2 = PUBLISHING_ROOT_CGROUP_ID.load(Ordering::Acquire);
        let seq2 = CGROUP_WEIGHT_PUB_SEQ.load(Ordering::Acquire);
        if com1 == com2 && pub1 == pub2 && pub_root == pub_root2 && seq1 == seq2 {
            drop(registry);
            if pub1 == com1 {
                populate_weight_scale_cache(cgroup_id, com1, seq1, scale, cache_mono);
            }
            return Some((scale, com1));
        }
    }
    drop(registry);
    latest_published_weight_scale_and_gen(cgroup_id)
}

pub fn try_effective_cpu_weight_scale(cgroup_id: CgroupId) -> Option<u64> {
    try_effective_committed_cpu_weight_scale(cgroup_id).map(|(scale, _)| scale)
}

/// Process-context blocking hierarchical cgroup v2 `cpu.weight` scale lookup
/// returning `(committed_scale, committed_gen)` that NEVER observes uncommitted
/// weights even while another publication is in flight (`B-03 / B-05 / A-04 /
/// B35-05 / C35-M2`). Safe to call from `sys_cgroup_attach` so migrated tasks
/// always start with an exact destination baseline rather than neutral scale 100.
pub fn effective_committed_cpu_weight_scale_blocking(cgroup_id: CgroupId) -> Option<(u64, u64)> {
    if cgroup_id == 0 {
        return Some((100, CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire)));
    }
    let registry = CGROUP_REGISTRY.read();
    for _ in 0..8 {
        let seq1 = CGROUP_WEIGHT_PUB_SEQ.load(Ordering::Acquire);
        let com1 = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
        let pub1 = CGROUP_WEIGHT_PUBLISHING_GEN.load(Ordering::Acquire);
        let done1 = CGROUP_WEIGHT_PHASE2_DONE_GEN.load(Ordering::Acquire);
        let pub_root = PUBLISHING_ROOT_CGROUP_ID.load(Ordering::Acquire);
        let prev_w = PUBLISHING_ROOT_PREV_WEIGHT.load(Ordering::Acquire);
        let origin = registry.get(&cgroup_id)?;
        if let Some((clamp_scale, clamp_gen)) = origin.future_clamp_baseline() {
            return Some((clamp_scale, clamp_gen));
        }
        let override_node = (pub_root != 0 && pub1 != com1).then_some((pub_root, prev_w));
        let scale = compute_effective_cpu_weight_scale_from_registry_override(
            &registry,
            cgroup_id,
            override_node,
        )?;
        let cache_mono = if pub1 == com1 && done1 >= com1 {
            origin.last_weight_pub_mono_ns.load(Ordering::Acquire)
        } else {
            u64::MAX
        };
        core::sync::atomic::fence(Ordering::Acquire);
        let com2 = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
        let pub2 = CGROUP_WEIGHT_PUBLISHING_GEN.load(Ordering::Acquire);
        let pub_root2 = PUBLISHING_ROOT_CGROUP_ID.load(Ordering::Acquire);
        let seq2 = CGROUP_WEIGHT_PUB_SEQ.load(Ordering::Acquire);
        if com1 == com2 && pub1 == pub2 && pub_root == pub_root2 && seq1 == seq2 {
            drop(registry);
            if pub1 == com1 {
                populate_weight_scale_cache(cgroup_id, com1, seq1, scale, cache_mono);
            }
            return Some((scale, com1));
        }
        core::hint::spin_loop();
    }
    drop(registry);
    latest_published_weight_scale_and_gen(cgroup_id)
}

/// Process-context blocking hierarchical cgroup v2 `cpu.weight` scale lookup
/// (strictly called outside PCB locks, e.g. live `cpu.weight` subtree refresh,
/// so transient `CGROUP_REGISTRY` write contention never drops a weight update
/// — A5-MAJOR-02 / B5-04 / C5-M1).
pub fn effective_cpu_weight_scale_blocking(cgroup_id: CgroupId) -> Option<u64> {
    if cgroup_id == 0 {
        return Some(100);
    }
    let seq_before = CGROUP_WEIGHT_PUB_SEQ.load(Ordering::Acquire);
    let pub_before = CGROUP_WEIGHT_PUBLISHING_GEN.load(Ordering::Acquire);
    let com_before = CGROUP_WEIGHT_COMMITTED_GEN.load(Ordering::Acquire);
    let done_before = CGROUP_WEIGHT_PHASE2_DONE_GEN.load(Ordering::Acquire);
    let registry = CGROUP_REGISTRY.read();
    let origin = registry.get(&cgroup_id)?;
    let is_clamped = origin.future_clamp_baseline().is_some();
    let scale = compute_effective_cpu_weight_scale_from_registry(&registry, cgroup_id)?;
    let cache_mono = if pub_before == com_before && done_before >= com_before {
        origin.last_weight_pub_mono_ns.load(Ordering::Acquire)
    } else {
        u64::MAX
    };
    drop(registry);
    if pub_before == com_before && !is_clamped {
        populate_weight_scale_cache(cgroup_id, com_before, seq_before, scale, cache_mono);
    }
    Some(scale)
}

/// Compute effective hierarchical CPU weight scale for a cgroup, defaulting to
/// `100` (1.0x) on root or transient lookup failure.
pub fn effective_cpu_weight_scale(cgroup_id: CgroupId) -> u64 {
    try_effective_cpu_weight_scale(cgroup_id).unwrap_or(100)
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
pub fn charge_io(
    cgroup_id: CgroupId,
    bytes: u64,
    _op: IoDirection,
    now_ns: u64,
) -> IoThrottleStatus {
    if bytes == 0 {
        return IoThrottleStatus::Allowed;
    }

    // Hierarchical io.max enforcement.
    //
    // In cgroups v2, ancestor io.max limits apply to all descendants.
    // Walk the ancestor chain and charge each level's IO token bucket.
    // If any level is throttled, return the most restrictive deadline.
    //
    // Two-phase approach to avoid partial token consumption:
    //   Phase 1: Query all ancestors to determine if any are throttled,
    //            WITHOUT consuming tokens.
    //   Phase 2: If none are throttled, commit token consumption at
    //            every level.
    //
    // This prevents "token leakage" where a child's tokens are consumed
    // but the IO is not issued because an ancestor is throttled.
    let Some(origin) = lookup_cgroup(cgroup_id) else {
        return IoThrottleStatus::Unlimited;
    };
    let chain = match collect_controller_chain(&origin, CgroupControllers::IO) {
        Ok(chain) => chain,
        Err(_) => return IoThrottleStatus::Throttled(u64::MAX),
    };
    let mut limits_snapshot: [Option<CgroupLimits>; CGROUP_CHAIN_CAPACITY] =
        core::array::from_fn(|_| None);
    let mut active = 0usize;
    for index in 0..chain.len {
        let Some(cgroup) = chain.get(index) else {
            return IoThrottleStatus::Throttled(u64::MAX);
        };
        let limits = cgroup.limits.lock().clone();
        if limits.io_max_bytes_per_sec.is_some() || limits.io_max_iops_per_sec.is_some() {
            limits_snapshot[index] = Some(limits);
            active += 1;
        }
    }

    if active == 0 {
        return IoThrottleStatus::Unlimited;
    }

    // Phase 1: Check all levels for throttle status WITHOUT consuming tokens.
    // We use the IoThrottleState's existing throttle_until_ns window to detect
    // active throttling, and check token availability without decrementing.
    let mut overall_throttle_until: u64 = 0;

    for index in 0..chain.len {
        let Some(limits) = limits_snapshot[index].as_ref() else {
            continue;
        };
        let Some(cgroup) = chain.get(index) else {
            return IoThrottleStatus::Throttled(u64::MAX);
        };
        let bucket = cgroup.io_throttle.state.lock();

        // Check if currently in a throttle window.
        if bucket.throttle_until_ns != 0 && now_ns < bucket.throttle_until_ns {
            overall_throttle_until = overall_throttle_until.max(bucket.throttle_until_ns);
            continue;
        }

        // Check byte budget (without consuming).
        if let Some(bps) = limits.io_max_bytes_per_sec {
            if bucket.byte_tokens < bytes {
                let deficit = bytes - bucket.byte_tokens;
                let wait_ns =
                    ((deficit as u128 * 1_000_000_000u128) + (bps as u128 - 1)) / bps as u128;
                let until = now_ns.saturating_add(wait_ns as u64);
                overall_throttle_until = overall_throttle_until.max(until);
            }
        }

        // Check IOPS budget (without consuming).
        if let Some(iops) = limits.io_max_iops_per_sec {
            if bucket.iops_tokens == 0 {
                let nanos_per_io = 1_000_000_000u64
                    .checked_div(iops.max(1))
                    .unwrap_or(1_000_000_000);
                let until = now_ns.saturating_add(nanos_per_io);
                overall_throttle_until = overall_throttle_until.max(until);
            }
        }
    }

    // If any level would throttle, record hierarchical IO PSI stall and return
    // the most restrictive deadline WITHOUT consuming any tokens.
    if overall_throttle_until != 0 {
        let stall_ns = overall_throttle_until
            .saturating_sub(now_ns)
            .clamp(1_000, 100_000_000);
        record_psi_stall_hierarchical(&origin, PsiResource::Io, stall_ns, stall_ns);
        return IoThrottleStatus::Throttled(overall_throttle_until);
    }

    // Phase 2: All levels have sufficient tokens.  Commit consumption at
    // every level by calling the existing charge() method.
    //
    // NOTE: The return value from charge() is intentionally discarded.
    // A narrow TOCTOU race exists: an ancestor could transition to Throttled
    // between Phase 1 check and Phase 2 commit (due to a concurrent IO charge
    // on another CPU). If this occurs, one IO operation exceeds the throttle
    // deadline. This is self-correcting: the next charge_io() call will see
    // the throttle state and wait. The performance cost of full rollback +
    // retry outweighs the impact of a single leaked IO in this microsecond
    // race window.
    let mut phase2_stall_until = 0u64;
    for index in 0..chain.len {
        let Some(limits) = limits_snapshot[index].as_ref() else {
            continue;
        };
        let Some(cgroup) = chain.get(index) else {
            return IoThrottleStatus::Throttled(u64::MAX);
        };
        if let IoThrottleStatus::Throttled(until) =
            cgroup
                .io_throttle
                .charge(limits, bytes, now_ns, &cgroup.stats)
        {
            phase2_stall_until = phase2_stall_until.max(until);
        }
    }
    if phase2_stall_until != 0 {
        let stall_ns = phase2_stall_until
            .saturating_sub(now_ns)
            .clamp(1_000, 100_000_000);
        record_psi_stall_hierarchical(&origin, PsiResource::Io, stall_ns, stall_ns);
    }

    IoThrottleStatus::Allowed
}

/// Block until IO tokens are available (process context only).
///
/// Called by the block layer before issuing I/O. This function will yield
/// the CPU and retry until tokens become available. **Must not be called
/// from IRQ context** as it may reschedule.
///
/// # Arguments
///
/// * `cgroup_id` - The cgroup to throttle against
/// * `bytes` - Number of bytes in this I/O operation
/// * `op` - Read or Write direction
///
/// # Returns
///
/// Always returns `Allowed` once tokens are available.
pub fn wait_for_io_window(cgroup_id: CgroupId, bytes: u64, op: IoDirection) -> IoThrottleStatus {
    let mut now_ns = crate::current_timestamp_ms().saturating_mul(1_000_000);

    loop {
        match charge_io(cgroup_id, bytes, op, now_ns) {
            IoThrottleStatus::Allowed | IoThrottleStatus::Unlimited => {
                return IoThrottleStatus::Allowed
            }
            IoThrottleStatus::Throttled(until) => {
                // Yield CPU to allow other tasks to run while we wait for tokens.
                // SAFETY: This is only called from process context (block layer)
                // where rescheduling is safe.
                crate::scheduler_hook::force_reschedule();

                // Update timestamp for next check
                let next = crate::current_timestamp_ms().saturating_mul(1_000_000);
                now_ns = core::cmp::max(next, now_ns.saturating_add(1_000_000));

                if now_ns < until {
                    continue;
                }
            }
        }
    }
}

/// Record IO completion statistics after a successful transfer.
///
/// Called by the block layer after an I/O operation completes successfully.
/// Updates the read/write byte counters for the cgroup.
///
/// # Arguments
///
/// * `cgroup_id` - The cgroup that performed the I/O
/// * `bytes` - Number of bytes transferred
/// * `op` - Read or Write direction
///
/// # WARNING (R170-1 sweep): process-context ONLY — blocking L5 read below.
///
/// This uses the BLOCKING `lookup_cgroup` (`CGROUP_REGISTRY.read()`). Every
/// current caller is the block layer's process-context completion path, so it
/// is safe today — but if I/O completion ever moves into an IRQ handler or an
/// IRQs-disabled bottom half, this becomes a 5th instance of the R169-2/R170-1
/// same-CPU writer-vs-IRQ self-deadlock and MUST be converted to
/// `try_lookup_cgroup` (fail-open: a dropped statistics sample is benign).
pub fn record_io_completion(cgroup_id: CgroupId, bytes: u64, op: IoDirection) {
    if bytes == 0 {
        return;
    }

    if let Some(cgroup) = lookup_cgroup(cgroup_id) {
        if cgroup.controllers.contains(CgroupControllers::IO) {
            match op {
                IoDirection::Read => {
                    cgroup
                        .stats
                        .io_read_bytes
                        .fetch_add(bytes, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                    cgroup.stats.io_read_ios.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                }
                IoDirection::Write => {
                    cgroup
                        .stats
                        .io_write_bytes
                        .fetch_add(bytes, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                    cgroup.stats.io_write_ios.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
                }
            }
        }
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
/// Atomically charge both hierarchical `cpuacct` (`cpu_time_ns`) and `cpu.max`
/// quota for `delta_ns` in a single non-blocking IRQ-safe transaction.
///
/// If `CGROUP_REGISTRY`, any ancestor `limits`, or any finite-quota node lock
/// is contended, returns `CpuQuotaStatus::ContentionDeferred` with **zero**
/// mutations to either `cpu_time_ns` or `period_usage_ns` so the caller can
/// accumulate `delta_ns` into `Process::cpu_quota_debt_ns` and retry/flush
/// both statistics and quota exactly once without loss or duplication.
pub fn charge_cgroup_exec(cgroup_id: CgroupId, delta_ns: u64, now_ns: u64) -> CpuQuotaStatus {
    charge_cgroup_exec_split(cgroup_id, delta_ns, 0, now_ns)
}

/// Mode-attributed variant of [`charge_cgroup_exec`] carrying `sys_ns <= delta_ns`
/// for hierarchical cgroup v2 `cpu.stat` (`user_usec` / `system_usec`) parity.
pub fn charge_cgroup_exec_split(
    cgroup_id: CgroupId,
    delta_ns: u64,
    sys_ns: u64,
    now_ns: u64,
) -> CpuQuotaStatus {
    charge_cgroup_exec_with_mode(cgroup_id, delta_ns, Some(sys_ns.min(delta_ns)), now_ns)
}

/// Unclassified variant of [`charge_cgroup_exec`] used by remote settlements
/// when the owning CPU has not yet resolved user vs system mode attribution:
/// charges hierarchical `cpu_time_ns` and `cpu.max` quota ONCE without
/// provisionally adding to `cpu_user_ns` or `cpu_system_ns` (B4-04 / C4-M4).
pub fn charge_cgroup_exec_unclassified(
    cgroup_id: CgroupId,
    delta_ns: u64,
    now_ns: u64,
) -> CpuQuotaStatus {
    charge_cgroup_exec_with_mode(cgroup_id, delta_ns, None, now_ns)
}

fn charge_cgroup_exec_with_mode(
    cgroup_id: CgroupId,
    delta_ns: u64,
    sys_ns: Option<u64>,
    now_ns: u64,
) -> CpuQuotaStatus {
    if delta_ns == 0 {
        return CpuQuotaStatus::Allowed;
    }

    if cgroup_id == 0 {
        return charge_cgroup_exec_borrowed(None, &ROOT_CGROUP, delta_ns, sys_ns, now_ns, true);
    }

    let Some(registry) = CGROUP_REGISTRY.try_read() else {
        if (ACTIVE_CPU_QUOTA_COUNT.load(Ordering::Acquire) == 0
            && ANY_CGROUP_FROZEN.load(Ordering::Acquire) == 0)
            || cgroup_has_active_quota_or_frozen_lockfree(cgroup_id) == Ok(false)
        {
            return CpuQuotaStatus::UsageContentionDeferred;
        }
        return CpuQuotaStatus::ContentionDeferred(
            now_ns.saturating_add(LOCK_CONTENTION_THROTTLE_NS),
        );
    };
    let Some(origin) = registry.get(&cgroup_id) else {
        if (ACTIVE_CPU_QUOTA_COUNT.load(Ordering::Acquire) == 0
            && ANY_CGROUP_FROZEN.load(Ordering::Acquire) == 0)
            || cgroup_has_active_quota_or_frozen_lockfree(cgroup_id) == Ok(false)
        {
            return CpuQuotaStatus::UsageContentionDeferred;
        }
        return CpuQuotaStatus::ContentionDeferred(
            now_ns.saturating_add(LOCK_CONTENTION_THROTTLE_NS),
        );
    };

    charge_cgroup_exec_borrowed(Some(&registry), origin, delta_ns, sys_ns, now_ns, true)
}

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
        return charge_cgroup_exec_borrowed(None, &ROOT_CGROUP, delta_ns, Some(0), now_ns, false);
    }

    // Phase A (R169-2 FIX, D1-CGROUP-IRQ-L5): hold `CGROUP_REGISTRY.try_read()`
    // across the entire IRQ-context quota walk so every `&CgroupNode` stays
    // pinned in the registry with ZERO `Arc::clone`, `Weak::upgrade`, or
    // `CgroupArc::drop` (avoiding `CgroupArcAllocator::deallocate` in ISR).
    #[cfg(test)]
    hotpath_test_counters::inc_registry_reads();
    let Some(registry) = CGROUP_REGISTRY.try_read() else {
        if (ACTIVE_CPU_QUOTA_COUNT.load(Ordering::Acquire) == 0
            && ANY_CGROUP_FROZEN.load(Ordering::Acquire) == 0)
            || cgroup_has_active_quota_or_frozen_lockfree(cgroup_id) == Ok(false)
        {
            return CpuQuotaStatus::UsageContentionDeferred;
        }
        return CpuQuotaStatus::ContentionDeferred(
            now_ns.saturating_add(LOCK_CONTENTION_THROTTLE_NS),
        );
    };
    let Some(origin) = registry.get(&cgroup_id) else {
        if (ACTIVE_CPU_QUOTA_COUNT.load(Ordering::Acquire) == 0
            && ANY_CGROUP_FROZEN.load(Ordering::Acquire) == 0)
            || cgroup_has_active_quota_or_frozen_lockfree(cgroup_id) == Ok(false)
        {
            return CpuQuotaStatus::UsageContentionDeferred;
        }
        return CpuQuotaStatus::ContentionDeferred(
            now_ns.saturating_add(LOCK_CONTENTION_THROTTLE_NS),
        );
    };

    charge_cgroup_exec_borrowed(Some(&registry), origin, delta_ns, Some(0), now_ns, false)
}

// Keep the snapshot/charge phases separate from registry admission. This also
// permits deterministic hosted tests of the later locks without a competing
// registry writer obscuring which phase is exercised.
const LOCK_CONTENTION_THROTTLE_NS: u64 = 10_000_000; // 10ms retry hint

fn charge_cgroup_exec_borrowed(
    registry: Option<&AdmittedMap<CgroupId, CgroupArc>>,
    origin: &CgroupNode,
    delta_ns: u64,
    sys_ns: Option<u64>,
    now_ns: u64,
    include_cpuacct: bool,
) -> CpuQuotaStatus {
    // Phase B: collect the usage and quota-bearing chains and detect
    // hierarchical freeze using lock-free atomic mirrors (`has_finite_limit` /
    // `frozen`) BEFORE any accumulation or mutex acquisition. Fixed-size stack
    // storage — IRQ context, no heap, zero `limits.try_lock()`, zero
    // `CgroupArc` refcount mutations.
    let any_frozen = ANY_CGROUP_FROZEN.load(Ordering::Acquire) != 0;
    let mut is_frozen = false;
    let mut usage_chain: [Option<&CgroupNode>; (MAX_CGROUP_DEPTH as usize) + 1] =
        [None; (MAX_CGROUP_DEPTH as usize) + 1];
    let mut usage_len: usize = 0;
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
            if include_cpuacct
                && (cgroup.id == 0 || cgroup.controllers.contains(CgroupControllers::CPU))
            {
                usage_chain[usage_len] = Some(cgroup);
                usage_len += 1;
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
        if include_cpuacct {
            for cgroup in usage_chain.iter().take(usage_len).flatten() {
                match sys_ns {
                    Some(s) => cgroup.stats.add_cpu_time_split(delta_ns, s),
                    None => cgroup.stats.add_cpu_time_unclassified(delta_ns),
                }
            }
        }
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

    // All locks acquired: commit hierarchical cpuacct and quota together.
    if include_cpuacct {
        for cgroup in usage_chain.iter().take(usage_len).flatten() {
            match sys_ns {
                Some(s) => cgroup.stats.add_cpu_time_split(delta_ns, s),
                None => cgroup.stats.add_cpu_time_unclassified(delta_ns),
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
            .charge_under_guard(inner, delta_ns, now_ns, true);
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
    // Delegate directly to the production borrowed charging path under a
    // blocking registry read guard so tests exercise the exact production
    // lock-preacquisition and rollback semantics without unrelated parallel
    // registry writers obscuring the leaf quota-lock phase.
    if origin.id() == 0 {
        return charge_cgroup_exec_borrowed(None, &ROOT_CGROUP, delta_ns, Some(0), now_ns, false);
    }
    let registry = CGROUP_REGISTRY.read();
    charge_cgroup_exec_borrowed(Some(&registry), &origin, delta_ns, Some(0), now_ns, false)
}

/// Non-blocking hierarchical `cpuacct` (`cpu_time_ns`, `cpu_user_ns`, `cpu_system_ns`)
/// charge ONLY, touching zero `cpu.max` quota buckets or freeze state.
///
/// Used to repay historical `Process::cpu_usage_debt_ns` accrued while the host
/// had no finite quotas (`UsageContentionDeferred`) without ever charging a
/// subsequently installed `cpu.max` quota. Returns `true` if committed, or
/// `false` if `CGROUP_REGISTRY.try_read()` contended (or cgroup absent).
pub fn try_charge_cgroup_usage_only(cgroup_id: CgroupId, delta_ns: u64) -> bool {
    try_charge_cgroup_usage_only_split(cgroup_id, delta_ns, 0)
}

/// Mode-attributed variant of [`try_charge_cgroup_usage_only`] preserving
/// `sys_ns <= delta_ns` for hierarchical `cpu.stat` (`user_usec` / `system_usec`).
pub fn try_charge_cgroup_usage_only_split(cgroup_id: CgroupId, delta_ns: u64, sys_ns: u64) -> bool {
    if delta_ns == 0 {
        return true;
    }
    let clamped_sys = sys_ns.min(delta_ns);
    if cgroup_id == 0 {
        ROOT_CGROUP.stats.add_cpu_time_split(delta_ns, clamped_sys);
        return true;
    }
    let Some(registry) = CGROUP_REGISTRY.try_read() else {
        return false;
    };
    let Some(origin) = registry.get(&cgroup_id) else {
        return false;
    };
    let mut depth: u32 = 0;
    let mut cur: Option<&CgroupNode> = Some(&**origin);
    while let Some(cgroup) = cur {
        if cgroup.id == 0 || cgroup.controllers.contains(CgroupControllers::CPU) {
            cgroup.stats.add_cpu_time_split(delta_ns, clamped_sys);
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cur = match cgroup.parent_id {
            Some(0) => Some(&ROOT_CGROUP),
            Some(pid) => registry.get(&pid).map(|arc| &**arc),
            None => None,
        };
    }
    true
}

/// Unclassified usage-only (`cpuacct`) variant of [`try_charge_cgroup_usage_only`]:
/// adds `delta_ns` ONLY to hierarchical `cpu_time_ns` without attributing user vs
/// system mode yet (used when replaying remotely settled unclassified usage debt
/// before the owning CPU drains its tick samples — A5-MINOR-02 / B5-01 / C5-M2).
pub fn try_charge_cgroup_usage_only_unclassified(cgroup_id: CgroupId, delta_ns: u64) -> bool {
    if delta_ns == 0 {
        return true;
    }
    if cgroup_id == 0 {
        ROOT_CGROUP.stats.add_cpu_time_unclassified(delta_ns);
        return true;
    }
    let Some(registry) = CGROUP_REGISTRY.try_read() else {
        return false;
    };
    let Some(origin) = registry.get(&cgroup_id) else {
        return false;
    };
    let mut depth: u32 = 0;
    let mut cur: Option<&CgroupNode> = Some(&**origin);
    while let Some(cgroup) = cur {
        if cgroup.id == 0 || cgroup.controllers.contains(CgroupControllers::CPU) {
            cgroup.stats.add_cpu_time_unclassified(delta_ns);
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cur = match cgroup.parent_id {
            Some(0) => Some(&ROOT_CGROUP),
            Some(pid) => registry.get(&pid).map(|arc| &**arc),
            None => None,
        };
    }
    true
}

/// Synchronously land historical usage-only (`cpuacct`) debt on its origin
/// cgroup hierarchy WITHOUT touching any `cpu.max` quota buckets.
///
/// PROCESS-CONTEXT ONLY (blocking `lookup_cgroup`). Called alongside
/// [`flush_cpu_quota_debt`] at cgroup migration and exit so historical unlimited
/// execution is never retroactively billed to a newly installed quota.
pub fn flush_cpu_usage_debt(cgroup_id: CgroupId, usage_debt_ns: u64) {
    flush_cpu_usage_debt_split(cgroup_id, usage_debt_ns, 0);
}

/// Mode-attributed variant of [`flush_cpu_usage_debt`].
pub fn flush_cpu_usage_debt_split(cgroup_id: CgroupId, usage_debt_ns: u64, sys_debt_ns: u64) {
    if usage_debt_ns == 0 {
        return;
    }
    let clamped_sys = sys_debt_ns.min(usage_debt_ns);
    let mut depth: u32 = 0;
    let mut cursor = lookup_cgroup(cgroup_id);
    while let Some(cgroup) = cursor {
        if cgroup.id == 0 || cgroup.controllers.contains(CgroupControllers::CPU) {
            cgroup.stats.add_cpu_time_split(usage_debt_ns, clamped_sys);
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = cgroup.parent();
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
    flush_cpu_quota_debt_split(cgroup_id, debt_ns, 0, now_ns);
}

/// Mode-attributed variant of [`flush_cpu_quota_debt`].
pub fn flush_cpu_quota_debt_split(
    cgroup_id: CgroupId,
    debt_ns: u64,
    sys_debt_ns: u64,
    now_ns: u64,
) {
    let _ = flush_cpu_quota_debt_split_returning_throttle(cgroup_id, debt_ns, sys_debt_ns, now_ns);
}

/// Mode-attributed variant of [`flush_cpu_quota_debt`] returning the maximum
/// throttle deadline (`Some(until_ns)`) if flushing the debt tripped any
/// ancestor's finite `cpu.max` quota (A8-MAJOR-05).
pub fn flush_cpu_quota_debt_split_returning_throttle(
    cgroup_id: CgroupId,
    debt_ns: u64,
    sys_debt_ns: u64,
    now_ns: u64,
) -> Option<u64> {
    if debt_ns == 0 {
        return None;
    }
    let clamped_sys = sys_debt_ns.min(debt_ns);
    let mut depth: u32 = 0;
    let mut cursor = lookup_cgroup(cgroup_id);
    let mut max_until = 0u64;
    while let Some(cgroup) = cursor {
        if cgroup.id == 0 || cgroup.controllers.contains(CgroupControllers::CPU) {
            cgroup.stats.add_cpu_time_split(debt_ns, clamped_sys);
        }
        if cgroup.controllers.contains(CgroupControllers::CPU) {
            let until = cgroup.cpu_quota.charge_blocking_debt(debt_ns, now_ns);
            if until != 0 {
                note_throttle_expiry(until);
                max_until = max_until.max(until);
            }
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = cgroup.parent();
    }
    (max_until != 0).then_some(max_until)
}

/// Non-blocking hierarchical mode-attribution reconciliation ONLY: adds
/// `(user_ns, sys_ns)` to `cpu_user_ns` / `cpu_system_ns` across `cgroup_id`'s
/// ancestor chain WITHOUT touching `cpu_time_ns` or `cpu.max` quota (B4-04 /
/// A4-MINOR-02 / C4-M4).
///
/// Returns `true` if committed, or `false` if `CGROUP_REGISTRY.try_read()`
/// contended.
pub fn try_add_cpu_mode_split(cgroup_id: CgroupId, user_ns: u64, sys_ns: u64) -> bool {
    if user_ns == 0 && sys_ns == 0 {
        return true;
    }
    if cgroup_id == 0 {
        ROOT_CGROUP.stats.add_cpu_mode_split_only(user_ns, sys_ns);
        return true;
    }
    let Some(registry) = CGROUP_REGISTRY.try_read() else {
        return false;
    };
    let Some(origin) = registry.get(&cgroup_id) else {
        return true;
    };
    let mut depth: u32 = 0;
    let mut cur: Option<&CgroupNode> = Some(&**origin);
    while let Some(cgroup) = cur {
        if cgroup.id == 0 || cgroup.controllers.contains(CgroupControllers::CPU) {
            cgroup.stats.add_cpu_mode_split_only(user_ns, sys_ns);
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cur = match cgroup.parent_id {
            Some(0) => Some(&ROOT_CGROUP),
            Some(pid) => registry.get(&pid).map(|arc| &**arc),
            None => None,
        };
    }
    true
}

/// Process-context blocking hierarchical mode-attribution flush ONLY (used at
/// migration / exit so `cpu_user_ns` / `cpu_system_ns` land on the originating
/// cgroup hierarchy without double-charging `cpu_time_ns` or quota — B4-04 / C4-M4).
pub fn flush_cpu_mode_split(cgroup_id: CgroupId, user_ns: u64, sys_ns: u64) {
    if user_ns == 0 && sys_ns == 0 {
        return;
    }
    let mut depth: u32 = 0;
    let mut cursor = lookup_cgroup(cgroup_id);
    while let Some(cgroup) = cursor {
        if cgroup.id == 0 || cgroup.controllers.contains(CgroupControllers::CPU) {
            cgroup.stats.add_cpu_mode_split_only(user_ns, sys_ns);
        }
        if depth >= MAX_CGROUP_DEPTH {
            break;
        }
        depth = depth.saturating_add(1);
        cursor = cgroup.parent();
    }
}

/// Collect the next batch (up to `out.len()`) of attached task PIDs in
/// `node.processes` with `pid > after_pid` (zero heap allocation).
fn collect_cgroup_pids_batch(
    node: &CgroupNode,
    after_pid: &mut Option<TaskId>,
    out: &mut [TaskId],
) -> usize {
    if out.is_empty() {
        return 0;
    }
    let mut count = 0usize;
    let procs = node.processes.lock();
    for &tid in procs.iter() {
        if after_pid.is_some_and(|prev| tid <= prev) {
            continue;
        }
        out[count] = tid;
        count += 1;
        *after_pid = Some(tid);
        if count >= out.len() {
            break;
        }
    }
    count
}

/// Post-publication live `cpu.weight` reconciliation across `root_cgroup_id`'s
/// subtree (caller MUST hold `CPU_WEIGHT_PUBLISH_LOCK` — A5-MAJOR-02 /
/// A6-MAJOR-01 / A6-MAJOR-02 / A7-MAJOR-01 / A7-MAJOR-02 / B6-03 / B6-04 /
/// B7-01 / B7-02 / C6-M1 / C6-M3 / C7-M1 / C7-M2):
///
/// 1. Phase 1 records EVERY affected subtree cgroup's exact `(published_gen,
///    new_scale)` into its dedicated per-cgroup slot in `WEIGHT_HIST_SLOTS`
///    (zero cross-cgroup eviction for up to `MAX_CGROUPS` live cgroups) BEFORE
///    advancing `CGROUP_WEIGHT_COMMITTED_GEN`.
/// 2. Commit point: samples `(pub_mono_ns, pub_budget_ns)`, writes
///    `WEIGHT_GEN_PUB_MONO[published_gen & 255]`, and atomically publishes
///    `CGROUP_WEIGHT_COMMITTED_GEN = published_gen` (`Release`), making the
///    entire subtree's transitions visible in one atomic store.
/// 3. Phase 2 sweeps attached members once: settles any active execution
///    starting before `pub_mono_ns`, applies `(new_scale, published_gen)`
///    monotonically, and returns `kick_mask` for caller to flush after dropping
///    all locks.
fn reconcile_subtree_after_weight_change_locked(
    root_cgroup_id: CgroupId,
    published_gen: u64,
    pub_seq: u64,
    sample_clock: &mut impl FnMut() -> (u64, u64),
    on_after_sample_before_commit: impl FnOnce(),
    rollback_active: &mut bool,
) -> u64 {
    const CG_BATCH: usize = 32;
    const PID_BATCH: usize = 64;
    // Phase 1: stage per-cgroup transition records into each slot's dedicated
    // `(staged_gen, staged_scale)` without touching ANY committed ring entry
    // (`A27-3 / B27-05 / C27-M2`).
    let mut min_pub_mono_ns = 0u64;
    {
        let mut cg_cursor = None;
        let mut cg_ids = [0u64; CG_BATCH];
        loop {
            let n_cgs =
                collect_registered_subtree_ids_batch(root_cgroup_id, &mut cg_cursor, &mut cg_ids);
            if n_cgs == 0 {
                break;
            }
            for &cid in &cg_ids[..n_cgs] {
                let node = lookup_cgroup(cid);
                if let Some(ref n) = node {
                    min_pub_mono_ns =
                        min_pub_mono_ns.max(n.last_weight_pub_mono_ns.load(Ordering::Acquire));
                }
                if let Some(new_cg_scale) = effective_cpu_weight_scale_blocking(cid) {
                    record_weight_transition_locked(cid, published_gen, new_cg_scale, node);
                }
            }
            if n_cgs < CG_BATCH {
                break;
            }
        }
    }

    // Commit point: enter commit-stage, record publisher context token, sample
    // `(pub_mono_ns, pub_budget_ns)` clamped monotonically against the subtree's
    // prior committed `last_weight_pub_mono_ns` (`B30-10`), and publish the
    // double-buffered staged timestamp in one short IRQ-disabled critical
    // section with zero nested locks (`A8-MAJOR-01 / B10-04..05 / A27-1 / A27-3`).
    struct SampleOwnerGuard;
    impl Drop for SampleOwnerGuard {
        fn drop(&mut self) {
            CGROUP_WEIGHT_SAMPLE_OWNER.store(0, Ordering::Release);
        }
    }
    struct PubOwnerGuard;
    impl Drop for PubOwnerGuard {
        fn drop(&mut self) {
            CGROUP_WEIGHT_PUB_OWNER.store(0, Ordering::Release);
        }
    }
    let owner_token = current_weight_sample_owner_token();
    CGROUP_WEIGHT_PUB_OWNER.store(owner_token, Ordering::Release);
    let _pub_owner_guard = PubOwnerGuard;
    let (raw_exec_now_ns, pub_mono_ns, pub_budget_ns) = without_irqs_cgroup(|| {
        CGROUP_WEIGHT_SAMPLE_OWNER.store(owner_token, Ordering::Release);
        let _owner_guard = SampleOwnerGuard;
        CGROUP_WEIGHT_ACTIVE_PUB_SEQ.store(pub_seq, Ordering::Release);
        CGROUP_WEIGHT_COMMIT_STAGE.store(published_gen, Ordering::Release);
        let raw_sampled = sample_clock();
        let canon_mono = raw_sampled.0.max(min_pub_mono_ns);
        record_weight_gen_pub_mono_locked(published_gen, canon_mono, pub_seq, false);
        (raw_sampled.0, canon_mono, raw_sampled.1)
    });
    on_after_sample_before_commit();
    // Commit double-buffered staged per-slot transitions (with `pub_mono_ns`)
    // BEFORE exposing global committed state so committed history is atomic
    // and never suffers reversible tentative eviction (`B25-04 / B26-04 / A27-3`).
    commit_weight_hist_staged_locked(published_gen, pub_mono_ns, raw_exec_now_ns);
    record_weight_gen_pub_mono_locked(published_gen, pub_mono_ns, pub_seq, true);
    CGROUP_WEIGHT_COMMITTED_GEN.store(published_gen, Ordering::Release);
    PUBLISHING_ROOT_CGROUP_ID.store(0, Ordering::Release);
    CGROUP_WEIGHT_COMMIT_STAGE.store(0, Ordering::Release);
    CGROUP_WEIGHT_ACTIVE_PUB_SEQ.store(0, Ordering::Release);
    drop(_pub_owner_guard);
    // Publication committed cleanly; disarm unwind rollback guard and clear staged log (C9-m3 / C10-m2).
    *rollback_active = false;
    clear_weight_hist_undo_locked();

    // Phase 2: settle active pre-boundary members (and any buffered unresolved
    // commit-stage spans) and apply new scale monotonically.
    let mut cg_cursor = None;
    let mut cg_ids = [0u64; CG_BATCH];
    let mut kick_mask = 0u64;
    loop {
        let n_cgs =
            collect_registered_subtree_ids_batch(root_cgroup_id, &mut cg_cursor, &mut cg_ids);
        if n_cgs == 0 {
            break;
        }
        for &cid in &cg_ids[..n_cgs] {
            let Some(node) = lookup_cgroup(cid) else {
                continue;
            };
            let prev_mono = node
                .last_weight_pub_mono_ns
                .fetch_max(pub_mono_ns, Ordering::Release);
            let node_mono = prev_mono.max(pub_mono_ns);
            let new_cg_scale = effective_cpu_weight_scale_blocking(cid).unwrap_or(100);
            let node_clamped = node.future_clamp_baseline().is_some();
            if raw_exec_now_ns >= pub_mono_ns && !node_clamped {
                populate_weight_scale_cache(cid, published_gen, pub_seq, new_cg_scale, node_mono);
            } else {
                invalidate_weight_scale_cache(cid);
            }
            let mut pid_cursor = None;
            let mut pids = [0u64; PID_BATCH];
            loop {
                let n_pids = collect_cgroup_pids_batch(&node, &mut pid_cursor, &mut pids);
                if n_pids == 0 {
                    break;
                }
                for &tid in &pids[..n_pids] {
                    let Some(pcb) = crate::process::get_process(tid as usize) else {
                        continue;
                    };
                    let mut proc = pcb.lock();
                    if proc.cgroup_id != cid {
                        continue;
                    }
                    if crate::sched_policy::flush_unresolved_fair_weight_exec(&mut proc, 1_000_000)
                        && proc.on_cpu.load(Ordering::Acquire)
                    {
                        let owner_cpu = (proc.last_cpu as usize).min(cpu_local::MAX_CPUS - 1);
                        if owner_cpu < 64 {
                            kick_mask |= 1u64 << owner_cpu;
                        }
                    }
                    if proc.exec_ext().weight_gen >= published_gen {
                        continue;
                    }
                    if proc.on_cpu.load(Ordering::Acquire)
                        && proc.eevdf.is_exec_active()
                        && proc.eevdf.exec_start_ns < raw_exec_now_ns
                    {
                        // Settle ONLY actual observed elapsed physical time
                        // (`raw_exec_now_ns`), NEVER fabricating physical
                        // execution up to a clamped future `pub_mono_ns`
                        // (`B31-11`).
                        if let Some(outcome) =
                            crate::process::settle_exec_for_sched_param_locked_at_with_outcome(
                                &mut proc,
                                raw_exec_now_ns,
                                pub_budget_ns,
                            )
                        {
                            if outcome.need_kick && outcome.owner_cpu < 64 {
                                kick_mask |= 1u64 << outcome.owner_cpu;
                            }
                        }
                    }
                    // Preserve timestamp-aware baseline for registered off-CPU
                    // members on cgroups with an active future clamp (`B36-02`)
                    // until their own local execution clock crosses the boundary.
                    if raw_exec_now_ns >= pub_mono_ns && !node_clamped {
                        proc.apply_eevdf_weight_scale_if_newer(new_cg_scale, published_gen);
                    }
                }
                if n_pids < PID_BATCH {
                    break;
                }
            }
        }
        if n_cgs < CG_BATCH {
            break;
        }
    }
    CGROUP_WEIGHT_PHASE2_DONE_GEN.store(published_gen, Ordering::Release);
    // If any task still holds unresolved commit-stage work (e.g., migrated to a
    // different cgroup before commit), flush all live `PROCESS_TABLE` entries in
    // bounded batches BEFORE releasing `CPU_WEIGHT_PUBLISH_LOCK` so no migrated
    // or off-CPU task can ever outlive `WEIGHT_GEN_PUB_MONO` (A10-MAJOR-02 /
    // B10-04 / C10-M2).
    if crate::sched_policy::unresolved_weight_pending_count() > 0 {
        let mut cursor = 0usize;
        loop {
            let mut batch: [Option<crate::process::ProcessArc>; PID_BATCH] =
                [const { None }; PID_BATCH];
            let mut count = 0usize;
            let done = {
                let table = crate::process::PROCESS_TABLE.lock();
                let len = table.len();
                while cursor < len && count < PID_BATCH {
                    if let Some(ref arc) = table[cursor] {
                        batch[count] = Some(arc.clone());
                        count += 1;
                    }
                    cursor += 1;
                }
                cursor >= len
            };
            for slot in batch.iter_mut().take(count) {
                if let Some(pcb) = slot.take() {
                    let mut proc = pcb.lock();
                    if proc.exec_ext().has_unresolved_weight_work()
                        && crate::sched_policy::flush_unresolved_fair_weight_exec(
                            &mut proc, 1_000_000,
                        )
                        && proc.on_cpu.load(Ordering::Acquire)
                    {
                        let owner_cpu = (proc.last_cpu as usize).min(cpu_local::MAX_CPUS - 1);
                        if owner_cpu < 64 {
                            kick_mask |= 1u64 << owner_cpu;
                        }
                    }
                }
            }
            if done || crate::sched_policy::unresolved_weight_pending_count() == 0 {
                break;
            }
        }
    }
    reclaim_empty_evicted_archives_process_ctx();
    kick_mask
}

/// Scheduler-facing quota eligibility probe distinguishing confirmed eligibility
/// from registry contention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuQuotaEligibility {
    Eligible,
    ThrottledUntil(u64),
    Contended,
}

/// Non-blocking scheduler eligibility check that distinguishes confirmed
/// eligibility from transient `CGROUP_REGISTRY` contention.
pub fn check_cpu_quota_eligibility_for_cpu(
    cgroup_id: CgroupId,
    now_ns: u64,
    note_cpu: Option<usize>,
) -> CpuQuotaEligibility {
    let any_frozen = ANY_CGROUP_FROZEN.load(Ordering::Acquire) != 0;
    match try_cpu_quota_is_throttled_for_cpu(cgroup_id, now_ns, note_cpu, any_frozen) {
        Ok(Some(until)) => CpuQuotaEligibility::ThrottledUntil(until),
        Ok(None) => CpuQuotaEligibility::Eligible,
        Err(()) if any_frozen => {
            let retry = now_ns.saturating_add(1_000_000);
            if let Some(cpu) = note_cpu {
                note_throttle_expiry_on_cpu(cpu, retry);
            }
            CpuQuotaEligibility::ThrottledUntil(retry)
        }
        Err(()) => CpuQuotaEligibility::Contended,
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

/// Collect the next batch of registry-resident subtree IDs (including nodes
/// with tentative `deleted == true` whose deletion has not yet unlinked from
/// `CGROUP_REGISTRY`, so quota/freeze/weight mirror updates are never missed
/// when a tentative deletion rolls back — B11-01).
fn collect_registered_subtree_ids_batch(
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
pub(crate) static HOSTED_CGROUP_REGISTRY_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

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
        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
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
        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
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

    #[test]
    fn charge_cgroup_exec_atomic_under_limits_contention_and_flush_credits_cpuacct() {
        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
        reset_throttle_trackers_for_test();
        mm::publish_heap_budgets();
        init();

        let parent = create_cgroup(0, CgroupControllers::CPU).expect("create atomic parent");
        let child =
            create_cgroup(parent.id(), CgroupControllers::CPU).expect("create atomic child");
        parent
            .set_limit(CgroupLimits {
                cpu_max: Some((10_000, 100_000)),
                ..Default::default()
            })
            .expect("set parent quota");

        let root_before = root_cgroup().get_stats().cpu_time_ns;
        // Hold parent's quota lock to force ContentionDeferred: ZERO cpuacct or quota mutation.
        // (`limits` is no longer acquired on the hot path since `has_finite_limit`
        // is mirrored atomically.)
        {
            let _held = parent.cpu_quota.inner.lock();
            assert!(matches!(
                charge_cgroup_exec(child.id(), 700_000, 10_000_000),
                CpuQuotaStatus::ContentionDeferred(_)
            ));
        }
        assert_eq!(child.get_stats().cpu_time_ns, 0);
        assert_eq!(parent.get_stats().cpu_time_ns, 0);
        assert_eq!(parent.cpu_quota.inner.lock().period_usage_ns, 0);

        // Retry lands both cpuacct (including unlimited child + limited parent + root) and quota once.
        let status =
            retry_hosted_contention(
                || match charge_cgroup_exec(child.id(), 700_000, 10_000_000) {
                    CpuQuotaStatus::ContentionDeferred(_) => None,
                    other => Some(other),
                },
            );
        assert_eq!(status, CpuQuotaStatus::Allowed);
        assert_eq!(child.get_stats().cpu_time_ns, 700_000);
        assert_eq!(parent.get_stats().cpu_time_ns, 700_000);
        assert!(root_cgroup().get_stats().cpu_time_ns >= root_before + 700_000);
        assert_eq!(parent.cpu_quota.inner.lock().period_usage_ns, 700_000);

        // Blocking debt flush (used on migration/exit) also lands both cpuacct and quota.
        flush_cpu_quota_debt(child.id(), 300_000, 11_000_000);
        assert_eq!(child.get_stats().cpu_time_ns, 1_000_000);
        assert_eq!(parent.get_stats().cpu_time_ns, 1_000_000);
        assert_eq!(parent.cpu_quota.inner.lock().period_usage_ns, 1_000_000);

        let _ = delete_cgroup(child.id());
        let _ = delete_cgroup(parent.id());
        reset_throttle_trackers_for_test();
    }

    #[test]
    fn cgroup_hierarchical_weight_exact_multiword_and_saturating_cpu_time() {
        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        init();

        // Exact integer ratios that dyadic intermediate truncation rounded down (B-M-03).
        let cases: &[([u32; 3], u64)] = &[
            ([10_000, 2, 1], 2),
            ([10_000, 3, 1], 3),
            ([10_000, 7, 7], 49),
            ([10_000, 99, 99], 9_801),
        ];
        for &(weights, expected) in cases {
            let a = create_cgroup(0, CgroupControllers::CPU).expect("create level a");
            let b = create_cgroup(a.id(), CgroupControllers::CPU).expect("create level b");
            let c = create_cgroup(b.id(), CgroupControllers::CPU).expect("create level c");
            a.set_limit(CgroupLimits {
                cpu_weight: Some(weights[0]),
                ..Default::default()
            })
            .expect("weight a");
            b.set_limit(CgroupLimits {
                cpu_weight: Some(weights[1]),
                ..Default::default()
            })
            .expect("weight b");
            c.set_limit(CgroupLimits {
                cpu_weight: Some(weights[2]),
                ..Default::default()
            })
            .expect("weight c");

            let got = weight_scale_with_retry(c.id());
            assert_eq!(
                got, expected,
                "hierarchical weight product {weights:?} must equal exact {expected}"
            );

            delete_cgroup(c.id()).expect("delete c");
            delete_cgroup(b.id()).expect("delete b");
            delete_cgroup(a.id()).expect("delete a");
        }

        // Saturating cpu_time_ns never wraps modulo 2^64 (B-M-04).
        let stats = CgroupStats::new();
        stats.cpu_time_ns.store(u64::MAX - 50, Ordering::Release);
        stats.add_cpu_time(100);
        assert_eq!(stats.cpu_time_ns.load(Ordering::Acquire), u64::MAX);
    }

    #[test]
    fn unlimited_cgroup_exec_registry_contention_defers_usage_without_mandatory_preempt() {
        use crate::process::{Process, ProcessNameSnapshot};

        struct CgroupTestCleanup {
            ids: [Option<CgroupId>; 4],
        }
        impl Drop for CgroupTestCleanup {
            fn drop(&mut self) {
                for id in self.ids.iter().rev().flatten().copied() {
                    let _ = delete_cgroup(id);
                }
                crate::sched_policy::reset_deferred_cgroup_debt_for_test();
                reset_throttle_trackers_for_test();
            }
        }

        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
        reset_throttle_trackers_for_test();
        crate::sched_policy::reset_deferred_cgroup_debt_for_test();
        mm::publish_heap_budgets();
        init();

        assert_eq!(
            ACTIVE_CPU_QUOTA_COUNT.load(Ordering::Acquire),
            0,
            "precondition: THROTTLE_TEST_LOCK must own an unlimited host with 0 active quotas"
        );
        assert_eq!(
            ANY_CGROUP_FROZEN.load(Ordering::Acquire),
            0,
            "precondition: THROTTLE_TEST_LOCK must own an unfrozen host"
        );

        let parent = create_cgroup(0, CgroupControllers::CPU).expect("create unlimited parent");
        let cg = create_cgroup(parent.id(), CgroupControllers::CPU).expect("create unlimited cg");
        let mut cleanup = CgroupTestCleanup {
            ids: [Some(parent.id()), Some(cg.id()), None, None],
        };

        let pcb = Process::try_new_pcb(
            910_201,
            0,
            ProcessNameSnapshot::from_parts("unlim_contend", ""),
            120,
        )
        .expect("unlim pcb");
        let mut proc = pcb.lock();
        proc.cgroup_id = cg.id();
        {
            let _writer = CGROUP_REGISTRY.write();
            assert_eq!(
                charge_cgroup_exec(cg.id(), 500_000, 10_000_000),
                CpuQuotaStatus::UsageContentionDeferred
            );
            let out = crate::sched_policy::charge_task_exec_budgets(
                &mut proc, 1, 10_000_000, 500_000, 1_000_000,
            );
            assert!(
                !out.preempted_by_quota,
                "unlimited cgroup accounting contention must not force quota preemption"
            );
            assert!(
                !out.quota_contention_deferred,
                "unlimited cgroup accounting contention must not arm mandatory desched"
            );
            assert_eq!(proc.cpu_quota_debt_ns, 0);
            assert_eq!(proc.exec_ext().cpu_usage_debt_ns, 500_000);
            assert_eq!(proc.cpu_quota_debt_cgid, cg.id());
        }

        // Install a tight finite quota (300 us < 500 us historical usage) on
        // `parent` BEFORE repayment! Historical usage-only debt MUST land on
        // cpuacct WITHOUT consuming the newly installed quota or throttling.
        parent
            .set_limit(CgroupLimits {
                cpu_max: Some((300, 100_000)),
                ..Default::default()
            })
            .expect("install finite quota after deferral");

        let retry_status = retry_hosted_contention(|| {
            match crate::sched_policy::retry_cgroup_exec_debt_locked(&mut proc, 10_000_000) {
                CpuQuotaStatus::ContentionDeferred(_) | CpuQuotaStatus::UsageContentionDeferred => {
                    wait_for_registry_quiesce_for_test();
                    None
                }
                other => Some(other),
            }
        });
        assert_eq!(retry_status, CpuQuotaStatus::Allowed);
        assert_eq!(proc.exec_ext().cpu_usage_debt_ns, 0);
        assert_eq!(proc.cpu_quota_debt_ns, 0);
        assert_eq!(cg.get_stats().cpu_time_ns, 500_000);
        assert_eq!(parent.get_stats().cpu_time_ns, 500_000);
        assert_eq!(
            parent.cpu_quota.inner.lock().period_usage_ns,
            0,
            "historical usage-only debt must NEVER be retroactively charged to a newly installed quota"
        );

        // Blocking flush path (used at migration and exit) must likewise flush
        // usage-only debt exclusively into cpuacct without touching quota.
        {
            let ext = proc.exec_ext_mut();
            ext.cpu_usage_debt_ns = 400_000;
            ext.cpu_usage_sys_debt_ns = 150_000;
            ext.cpu_quota_sys_debt_ns = 40_000;
        }
        proc.cpu_quota_debt_ns = 100_000;
        proc.cpu_quota_debt_cgid = cg.id();
        let debts = crate::process::take_cgroup_debts_locked(&mut proc);
        crate::process::flush_cgroup_debt_snapshot(debts, 10_000_000);
        assert_eq!(cg.get_stats().cpu_time_ns, 1_000_000);
        assert_eq!(parent.get_stats().cpu_time_ns, 1_000_000);
        assert_eq!(cg.get_stats().cpu_system_ns, 190_000);
        assert_eq!(cg.get_stats().cpu_user_ns, 810_000);
        assert_eq!(parent.get_stats().cpu_system_ns, 190_000);
        assert_eq!(parent.get_stats().cpu_user_ns, 810_000);
        assert_eq!(
            parent.cpu_quota.inner.lock().period_usage_ns,
            100_000,
            "only quota-bearing debt (100 us) may charge the finite quota; 400 us usage-only debt must not"
        );

        drop(proc);
        delete_cgroup(cg.id()).expect("delete unlimited test child");
        cleanup.ids[1] = None;
        delete_cgroup(parent.id()).expect("delete unlimited test parent");
        cleanup.ids[0] = None;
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
        retry_hosted_contention(|| {
            let scale = try_effective_cpu_weight_scale(id);
            if scale.is_none() {
                wait_for_registry_quiesce_for_test();
            }
            scale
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
        retry_hosted_contention(|| {
            account_cpu_time(child.id(), 15_000_000);
            (child.get_stats().cpu_time_ns > 0).then_some(())
        });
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
        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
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
        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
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
            // Publish via `set_limit()` so registry, generation, and history stay
            // coherent under parallel contention (C11-M1).
            let w = match level {
                _ if level % 2 == 0 => 10_000,
                _ if level == MAX_CGROUP_DEPTH - 1 => 3,
                _ => 1,
            };
            node.set_limit(CgroupLimits {
                cpu_weight: Some(w),
                ..Default::default()
            })
            .expect("set deep level weight");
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
            node.set_limit(CgroupLimits {
                cpu_weight: Some(10_000),
                ..Default::default()
            })
            .expect("set deep max weight");
        }
        assert_eq!(weight_scale_with_retry(leaf_id), 10_000);

        // Set all 32 levels to min weight (1): must saturate cleanly to 1.
        for node in &chain {
            node.set_limit(CgroupLimits {
                cpu_weight: Some(1),
                ..Default::default()
            })
            .expect("set deep min weight");
        }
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
        for _ in 0..128 {
            // Wait for any concurrent CGROUP_REGISTRY writer (such as
            // `uncharge_ports_waits_for_registry_writer`) before sampling.
            drop(CGROUP_REGISTRY.read());
            let gen_before = cpu_weight_generation();
            // Reset weight before each attempt so matching `expected_initial`
            // proves `try_effective_cpu_weight_scale` actually populated the
            // cache under `gen_before` rather than preserving a prior value on
            // lock contention.
            proc.eevdf.weight = 0;
            proc.refresh_eevdf_weight();
            if proc.eevdf.weight != expected_initial || cpu_weight_generation() != gen_before {
                #[cfg(feature = "host_harness")]
                std::thread::yield_now();
                #[cfg(not(feature = "host_harness"))]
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
        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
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
        assert_eq!(shared.with_slot_ref(0, |s| s.unwrap().owner), p_id);
        assert_eq!(shared.with_slot_ref(1, |s| s.unwrap().owner), p_id);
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
            retry_hosted_contention(|| try_effective_cpuset_cpus(child.id(), online)),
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

        // Serialize against sibling global-registry tests (C5-M1) while keeping
        // full internal producer/deleter thread concurrency below.
        let _throttle_guard = THROTTLE_TEST_LOCK.lock();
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
        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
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
        let _throttle_serial = THROTTLE_TEST_LOCK.lock();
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

    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    #[test]
    fn cgroup_stats_snapshot_preserves_user_plus_sys_le_total_under_concurrency() {
        extern crate std;
        use core::sync::atomic::AtomicBool;
        use std::sync::{Arc as StdArc, Barrier};
        use std::time::{Duration, Instant};

        const TOTAL_ITERS: u64 = 20_000;
        const HALF_ITERS: u64 = 10_000;
        let stats = StdArc::new(CgroupStats::new());
        let start_barrier = StdArc::new(Barrier::new(2));
        let mid_observed = StdArc::new(AtomicBool::new(false));
        let done = StdArc::new(AtomicBool::new(false));

        let stats_w = StdArc::clone(&stats);
        let sb_w = StdArc::clone(&start_barrier);
        let mid_w = StdArc::clone(&mid_observed);
        let done_w = StdArc::clone(&done);
        let writer = std::thread::spawn(move || {
            sb_w.wait();
            let wait_start = Instant::now();
            for i in 0..TOTAL_ITERS {
                if (i & 1) == 0 {
                    stats_w.add_cpu_time_split(1000, 400);
                } else {
                    stats_w.add_cpu_time_unclassified(1000);
                    stats_w.add_cpu_mode_split_only(600, 400);
                }
                if i == HALF_ITERS {
                    // Pause deterministically mid-flight until reader observes at
                    // least one concurrent intermediate snapshot (C6-m3).
                    while !mid_w.load(Ordering::Acquire)
                        && wait_start.elapsed() < Duration::from_secs(2)
                    {
                        std::thread::yield_now();
                    }
                }
            }
            done_w.store(true, Ordering::Release);
        });

        start_barrier.wait();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut observed_intermediate = 0u64;
        while Instant::now() < deadline {
            let snap = stats.snapshot();
            assert!(
                (snap.cpu_user_ns as u128) + (snap.cpu_system_ns as u128)
                    <= (snap.cpu_time_ns as u128),
                "concurrent snapshot violated u128 mode sum <= total: user={}, sys={}, total={}",
                snap.cpu_user_ns,
                snap.cpu_system_ns,
                snap.cpu_time_ns
            );
            if snap.cpu_time_ns > 0 && snap.cpu_time_ns < TOTAL_ITERS * 1000 {
                observed_intermediate = observed_intermediate.saturating_add(1);
                mid_observed.store(true, Ordering::Release);
            }
            if done.load(Ordering::Acquire) || writer.is_finished() {
                break;
            }
        }
        mid_observed.store(true, Ordering::Release);
        writer.join().expect("join stats writer");
        assert!(
            observed_intermediate > 0,
            "reader must observe at least one concurrent mid-flight snapshot (C6-m3)"
        );
        let final_snap = stats.snapshot();
        assert_eq!(final_snap.cpu_time_ns, TOTAL_ITERS * 1000);
        assert_eq!(final_snap.cpu_user_ns, TOTAL_ITERS * 600);
        assert_eq!(final_snap.cpu_system_ns, TOTAL_ITERS * 400);

        // Near-`u64::MAX` saturation consistency (B8-M03): even when `cpu_time_ns`
        // saturates, `(cpu_user_ns as u128) + (cpu_system_ns as u128) <= cpu_time_ns as u128`.
        let sat = CgroupStats::new();
        sat.add_cpu_time_split(u64::MAX - 500, 0);
        sat.add_cpu_time_split(2_500, 2_500);
        let sat_snap = sat.snapshot();
        assert_eq!(sat_snap.cpu_time_ns, u64::MAX);
        assert_eq!(sat_snap.cpu_user_ns, u64::MAX - 500);
        assert_eq!(sat_snap.cpu_system_ns, 500);
        assert!(
            (sat_snap.cpu_user_ns as u128) + (sat_snap.cpu_system_ns as u128)
                <= (sat_snap.cpu_time_ns as u128)
        );
        // Unclassified mode reconciliation near saturation also respects u128 headroom.
        sat.add_cpu_mode_split_only(1_000, 1_000);
        let sat_snap2 = sat.snapshot();
        assert!(
            (sat_snap2.cpu_user_ns as u128) + (sat_snap2.cpu_system_ns as u128)
                <= (sat_snap2.cpu_time_ns as u128)
        );

        // A9-MINOR-02 / B9-01: Dedicated `cpu_unclassified_ns` credit counter
        // prevents ordinary `add_cpu_time_split` updates from stealing
        // reconciliation headroom and prevents duplicate `add_cpu_mode_split_only`
        // calls from exceeding `cpu_time_ns`!
        let credit = CgroupStats::new();
        credit.add_cpu_time_unclassified(1_000_000);
        credit.add_cpu_time_split(1_000_000, 0); // 1 ms ordinary user
        credit.add_cpu_mode_split_only(0, 1_000_000); // reconcile 1 ms sys
        credit.add_cpu_mode_split_only(0, 1_000_000); // excess duplicate MUST be ignored
        let cs = credit.snapshot();
        assert_eq!(cs.cpu_time_ns, 2_000_000);
        assert_eq!(cs.cpu_user_ns, 1_000_000);
        assert_eq!(
            cs.cpu_system_ns, 1_000_000,
            "ordinary user charge must not steal unclassified mode credit (A9-MINOR-02 / B9-01)"
        );
        assert_eq!(credit.cpu_unclassified_ns.load(Ordering::Acquire), 0);
    }

    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    #[test]
    fn quota_active_mirror_stays_consistent_under_concurrent_finite_vs_unlimited_and_registry_contention(
    ) {
        extern crate std;
        use std::sync::{Arc as StdArc, Barrier};

        let _throttle_guard = THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        init();

        let cg_parent = create_cgroup(0, CgroupControllers::CPU).expect("race parent");
        let cg_leaf = create_cgroup(cg_parent.id(), CgroupControllers::CPU).expect("race leaf");
        struct Cleanup(u64, u64);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = delete_cgroup(self.1);
                let _ = delete_cgroup(self.0);
                reset_throttle_trackers_for_test();
            }
        }
        reset_throttle_trackers_for_test();
        let _cleanup = Cleanup(cg_parent.id(), cg_leaf.id());

        // C10-m3 / C11-M2 / A9-MAJOR-08 / B9-02 / C9-M4: Deterministic two-phase
        // forced overlap (entry barrier + competing writer launch & yield +
        // release barrier) for BOTH finite-vs-unlimited `cpu.max` AND
        // freeze-vs-thaw `set_frozen`, verifying exact intended winner and
        // immediate `ContentionDeferred` BEFORE any corrective write, PLUS
        // 64-iteration concurrent writer stress!
        {
            // (a) Finite writer pauses mid-lock; competing unlimited writer enters
            // and contends on `CPU_WEIGHT_PUBLISH_LOCK` before finite releases ->
            // unlimited MUST win (`Ok(false)`).
            let b_enter = StdArc::new(Barrier::new(2));
            let b_release = StdArc::new(Barrier::new(2));
            let be = StdArc::clone(&b_enter);
            let br = StdArc::clone(&b_release);
            let p_fin = cg_parent.clone();
            let t_fin = std::thread::spawn(move || {
                p_fin
                    .set_limit_cpu_max_with_hook(
                        CgroupLimits {
                            cpu_max: Some((500, 100_000)),
                            ..Default::default()
                        },
                        || {
                            be.wait();
                            br.wait();
                        },
                    )
                    .expect("hooked finite");
            });
            b_enter.wait();
            let (tx_unl, rx_unl) = std::sync::mpsc::channel::<()>();
            let p_unl = cg_parent.clone();
            let t_unl = std::thread::spawn(move || {
                p_unl
                    .set_limit_with_lock_contention_hook(
                        CgroupLimits {
                            cpu_max: Some((u64::MAX, 100_000)),
                            ..Default::default()
                        },
                        || {
                            let _ = tx_unl.send(());
                        },
                    )
                    .expect("contending unlimited");
            });
            let t2_contended = rx_unl
                .recv_timeout(std::time::Duration::from_secs(5))
                .is_ok();
            b_release.wait();
            t_fin.join().expect("join fin");
            t_unl.join().expect("join unl");
            assert!(
                t2_contended,
                "writer 2 must observe failed CPU_WEIGHT_PUBLISH_LOCK.try_lock() before writer 1 releases (C12-M2 / C13-m1)"
            );
            assert!(!cg_parent.cpu_quota.has_finite_limit());
            assert_eq!(
                cgroup_has_active_quota_or_frozen_lockfree(cg_leaf.id()),
                Ok(false),
                "finite->unlimited forced overlap must leave unlimited winner with mirror false (C11-M2)"
            );

            // (b) Reverse forced overlap: unlimited pauses mid-lock while finite
            // contends on `CPU_WEIGHT_PUBLISH_LOCK` -> finite MUST win with mirror
            // `Ok(true)` and immediate `ContentionDeferred` BEFORE any corrective write!
            cg_parent
                .set_limit(CgroupLimits {
                    cpu_max: Some((500, 100_000)),
                    ..Default::default()
                })
                .expect("arm finite");
            let b_enter2 = StdArc::new(Barrier::new(2));
            let b_release2 = StdArc::new(Barrier::new(2));
            let be2 = StdArc::clone(&b_enter2);
            let br2 = StdArc::clone(&b_release2);
            let p_unl2 = cg_parent.clone();
            let t_unl2 = std::thread::spawn(move || {
                p_unl2
                    .set_limit_cpu_max_with_hook(
                        CgroupLimits {
                            cpu_max: Some((u64::MAX, 100_000)),
                            ..Default::default()
                        },
                        || {
                            be2.wait();
                            br2.wait();
                        },
                    )
                    .expect("hooked unlim");
            });
            b_enter2.wait();
            let (tx_fin2, rx_fin2) = std::sync::mpsc::channel::<()>();
            let p_fin2 = cg_parent.clone();
            let t_fin2 = std::thread::spawn(move || {
                p_fin2
                    .set_limit_with_lock_contention_hook(
                        CgroupLimits {
                            cpu_max: Some((500, 100_000)),
                            ..Default::default()
                        },
                        || {
                            let _ = tx_fin2.send(());
                        },
                    )
                    .expect("contending finite");
            });
            let t2_contended2 = rx_fin2
                .recv_timeout(std::time::Duration::from_secs(5))
                .is_ok();
            b_release2.wait();
            t_unl2.join().expect("join unl2");
            t_fin2.join().expect("join fin2");
            assert!(
                t2_contended2,
                "finite writer must observe failed CPU_WEIGHT_PUBLISH_LOCK.try_lock() before unlimited releases (C12-M2 / C13-m1)"
            );
            assert!(cg_parent.cpu_quota.has_finite_limit());
            assert_eq!(
                cgroup_has_active_quota_or_frozen_lockfree(cg_leaf.id()),
                Ok(true)
            );
            {
                let _reg_w = CGROUP_REGISTRY.write();
                assert!(
                    matches!(
                        charge_cgroup_exec_split(cg_leaf.id(), 400_000, 100_000, 10_000_000),
                        CpuQuotaStatus::ContentionDeferred(_)
                    ),
                    "raced finite winner must immediately return ContentionDeferred without corrective write (C11-M2)"
                );
            }
            cg_parent
                .set_limit(CgroupLimits {
                    cpu_max: Some((u64::MAX, 100_000)),
                    ..Default::default()
                })
                .expect("clear finite before freeze test");

            // (c) Concurrent freeze->thaw AND thaw->freeze forced overlaps (C11-M2):
            let b_frz_in = StdArc::new(Barrier::new(2));
            let b_frz_rel = StdArc::new(Barrier::new(2));
            let bfi = StdArc::clone(&b_frz_in);
            let bfr = StdArc::clone(&b_frz_rel);
            let p_frz = cg_parent.clone();
            let t_frz = std::thread::spawn(move || {
                p_frz
                    .set_frozen_with_hook(true, || {
                        bfi.wait();
                        bfr.wait();
                    })
                    .expect("hooked freeze");
            });
            b_frz_in.wait();
            let (tx_thw, rx_thw) = std::sync::mpsc::channel::<()>();
            let p_thw = cg_parent.clone();
            let t_thw = std::thread::spawn(move || {
                p_thw
                    .set_frozen_with_lock_contention_hook(false, || {
                        let _ = tx_thw.send(());
                    })
                    .expect("contending thaw");
            });
            let thw_contended = rx_thw
                .recv_timeout(std::time::Duration::from_secs(5))
                .is_ok();
            b_frz_rel.wait();
            t_frz.join().expect("join frz");
            t_thw.join().expect("join thw");
            assert!(
                thw_contended,
                "thaw writer must observe failed CPU_WEIGHT_PUBLISH_LOCK.try_lock() before freeze releases (C12-M2 / C13-m1)"
            );
            assert!(!cg_parent.is_self_frozen());
            assert_eq!(
                cgroup_has_active_quota_or_frozen_lockfree(cg_leaf.id()),
                Ok(false),
                "freeze->thaw forced overlap must leave thawed winner with mirror false (C11-M2)"
            );

            // Reverse: thaw pauses while freeze contends -> freeze MUST win (`Ok(true)`) + ContentionDeferred!
            cg_parent.set_frozen(true).expect("arm frozen");
            let b_thw_in = StdArc::new(Barrier::new(2));
            let b_thw_rel = StdArc::new(Barrier::new(2));
            let bti = StdArc::clone(&b_thw_in);
            let btr = StdArc::clone(&b_thw_rel);
            let p_thw2 = cg_parent.clone();
            let t_thw2 = std::thread::spawn(move || {
                p_thw2
                    .set_frozen_with_hook(false, || {
                        bti.wait();
                        btr.wait();
                    })
                    .expect("hooked thaw");
            });
            b_thw_in.wait();
            let (tx_frz2, rx_frz2) = std::sync::mpsc::channel::<()>();
            let p_frz2 = cg_parent.clone();
            let t_frz2 = std::thread::spawn(move || {
                p_frz2
                    .set_frozen_with_lock_contention_hook(true, || {
                        let _ = tx_frz2.send(());
                    })
                    .expect("contending freeze");
            });
            let frz_contended = rx_frz2
                .recv_timeout(std::time::Duration::from_secs(5))
                .is_ok();
            b_thw_rel.wait();
            t_thw2.join().expect("join thw2");
            t_frz2.join().expect("join frz2");
            assert!(
                frz_contended,
                "freeze writer must observe failed CPU_WEIGHT_PUBLISH_LOCK.try_lock() before thaw releases (C12-M2 / C13-m1)"
            );
            assert!(cg_parent.is_self_frozen());
            assert_eq!(
                cgroup_has_active_quota_or_frozen_lockfree(cg_leaf.id()),
                Ok(true)
            );
            {
                let _reg_w = CGROUP_REGISTRY.write();
                assert!(
                    matches!(
                        charge_cgroup_exec_split(cg_leaf.id(), 400_000, 100_000, 10_000_000),
                        CpuQuotaStatus::ContentionDeferred(_)
                    ),
                    "raced frozen winner must immediately return ContentionDeferred (C11-M2)"
                );
            }
            cg_parent.set_frozen(false).expect("thaw cleanup");

            // (d) Repeated 64-iteration concurrent finite vs unlimited stress!
            let sb = StdArc::new(Barrier::new(2));
            let sb1 = StdArc::clone(&sb);
            let sp1 = cg_parent.clone();
            let st1 = std::thread::spawn(move || {
                sb1.wait();
                for _ in 0..64 {
                    sp1.set_limit(CgroupLimits {
                        cpu_max: Some((500, 100_000)),
                        ..Default::default()
                    })
                    .expect("stress finite");
                }
            });
            let sb2 = StdArc::clone(&sb);
            let sp2 = cg_parent.clone();
            let st2 = std::thread::spawn(move || {
                sb2.wait();
                for _ in 0..64 {
                    sp2.set_limit(CgroupLimits {
                        cpu_max: Some((u64::MAX, 100_000)),
                        ..Default::default()
                    })
                    .expect("stress unlim");
                }
            });
            st1.join().expect("join st1");
            st2.join().expect("join st2");
            assert_eq!(
                cgroup_has_active_quota_or_frozen_lockfree(cg_leaf.id()),
                Ok(cg_parent.cpu_quota.has_finite_limit())
            );
            cg_parent
                .set_limit(CgroupLimits {
                    cpu_max: Some((u64::MAX, 100_000)),
                    ..Default::default()
                })
                .expect("reset after stress");
        }

        // B10-01 / B10-02 / B10-06 / B10-M03: Untouched child created beneath a
        // weighted (300) AND finite-quota parent MUST immediately resolve its
        // inherited committed scale (300) under `CGROUP_REGISTRY.write()` AND
        // report `quota_active == Ok(true)`; IDs >= 2^48 must fail closed (`Err(())`)!
        {
            cg_parent
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(300),
                        cpu_max: Some((500, 100_000)),
                        ..Default::default()
                    },
                    || (18_000_000, 18_000_000),
                )
                .expect("parent weight 300 + finite quota");
            let cg_untouched =
                create_cgroup(cg_parent.id(), CgroupControllers::CPU).expect("untouched child");
            let untouched_id = cg_untouched.id();
            assert_eq!(
                cgroup_has_active_quota_or_frozen_lockfree(untouched_id),
                Ok(true),
                "new child under finite parent must immediately have quota_active=true (B10-01 / B10-02)"
            );
            invalidate_weight_scale_cache_for_test(untouched_id);
            let reads_before = hotpath_test_counters::registry_reads();
            let pair = {
                let _reg_w = CGROUP_REGISTRY.write();
                try_effective_committed_cpu_weight_scale(untouched_id)
            };
            assert!(
                hotpath_test_counters::registry_reads() > reads_before,
                "invalidated cache must enter registry/history fallback path (B10-06 / C10-M6)"
            );
            assert_eq!(
                pair.map(|(s, _)| s),
                Some(300),
                "untouched descendant under registry contention must resolve inherited scale 300, never neutral 100 (B10-06)"
            );
            assert_eq!(
                cgroup_has_active_quota_or_frozen_lockfree(CGROUP_WEIGHT_ID48_LIMIT),
                Err(()),
                "IDs >= 2^48 must fail closed rather than Ok(false) (B10-M03)"
            );
            // B11-07: Oversized ID >= 2^48 MUST still return `Err(())` even while
            // `ROOT_CGROUP` has an active finite quota!
            ROOT_CGROUP
                .set_limit(CgroupLimits {
                    cpu_max: Some((800, 100_000)),
                    ..Default::default()
                })
                .expect("arm root quota for B11-07");
            let oversized_under_root =
                cgroup_has_active_quota_or_frozen_lockfree(CGROUP_WEIGHT_ID48_LIMIT);
            ROOT_CGROUP
                .set_limit(CgroupLimits {
                    cpu_max: Some((u64::MAX, 100_000)),
                    ..Default::default()
                })
                .expect("clear root quota after B11-07");
            assert_eq!(
                oversized_under_root,
                Err(()),
                "IDs >= 2^48 must return Err(()) unconditionally even under active root quota (B11-07)"
            );
            let _ = delete_cgroup(untouched_id);
            cg_parent
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(100),
                        cpu_max: Some((u64::MAX, 100_000)),
                        ..Default::default()
                    },
                    || (19_000_000, 19_000_000),
                )
                .expect("restore parent");
        }

        // A9-MAJOR-06 / B9-06 / C9-M5 / C10-M6: Force a genuine cache miss AND
        // deterministically commit `250 -> 500` between slot read and `com2`
        // revalidation inside `latest_published_weight_scale_and_gen_with_hook`,
        // proving retry returns exact `(500, com_at_500)` (NEVER torn `(250, com_at_500)`)!
        cg_leaf
            .set_limit_with_clock(
                CgroupLimits {
                    cpu_weight: Some(250),
                    ..Default::default()
                },
                || (20_000_000, 20_000_000),
            )
            .expect("leaf weight 250");
        invalidate_weight_scale_cache_for_test(cg_leaf.id());
        let reads_before = hotpath_test_counters::registry_reads();
        let contended_pair = {
            let _reg_w = CGROUP_REGISTRY.write();
            try_effective_committed_cpu_weight_scale(cg_leaf.id())
        };
        assert!(
            hotpath_test_counters::registry_reads() > reads_before,
            "C10-M6: cache miss must enter contended history fallback"
        );
        assert_eq!(contended_pair.map(|(s, _)| s), Some(250));

        // C11-m3: Isolate `com1 == com2` validation independently of slot `seq`
        // by interleaving a publication on an UNRELATED cgroup (`cg_other`) so
        // `cg_leaf`'s slot `seq` stays untouched while `CGROUP_WEIGHT_COMMITTED_GEN`
        // advances — `latest_published_weight_scale_and_gen` MUST still retry!
        {
            let cg_other = create_cgroup(0, CgroupControllers::CPU).expect("cg other for C11-m3");
            let mut unrel_hits = 0usize;
            let mut gen_after_other = 0u64;
            let unrel_pair = latest_published_weight_scale_and_gen_with_hook(cg_leaf.id(), || {
                unrel_hits += 1;
                if unrel_hits == 1 {
                    cg_other
                        .set_limit_with_clock(
                            CgroupLimits {
                                cpu_weight: Some(180),
                                ..Default::default()
                            },
                            || (20_500_000, 20_500_000),
                        )
                        .expect("unrelated weight pub");
                    gen_after_other = cpu_weight_generation();
                }
            });
            let _ = delete_cgroup(cg_other.id());
            assert!(
                unrel_hits >= 2,
                "unrelated publication advancing com_gen must force retry even with unchanged slot seq (C11-m3)"
            );
            let (u_scale, u_gen) = unrel_pair.expect("unrelated-retry fallback must return Some");
            assert_eq!(u_scale, 250);
            assert!(u_gen >= gen_after_other);
        }

        let mut hook_hits = 0usize;
        let mut gen_at_500 = 0u64;
        let retried_pair = latest_published_weight_scale_and_gen_with_hook(cg_leaf.id(), || {
            hook_hits += 1;
            if hook_hits == 1 {
                cg_leaf
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(500),
                            ..Default::default()
                        },
                        || (21_000_000, 21_000_000),
                    )
                    .expect("interleaved leaf weight 500");
                gen_at_500 = cpu_weight_generation();
            }
        });
        assert!(
            hook_hits >= 2,
            "latest_published_weight_scale_and_gen must retry when commit occurs before com2 revalidation (C10-M6)"
        );
        let (r_scale, r_gen) = retried_pair.expect("retried fallback must return Some");
        assert_eq!(r_scale, 500, "retried fallback must return post-commit scale 500, never torn (250, gen_at_500) (C10-M6)");
        assert!(r_gen >= gen_at_500);

        // C12-m1 / B11-01: Targeted failed-delete rollback regression.
        // Force a tentative `delete_cgroup` (`node.deleted == true` with
        // `CGROUP_REGISTRY` dropped), publish parent weight + finite `cpu.max` +
        // freeze while `cg_del.deleted == true`, let `delete_cgroup` roll back
        // (`Err(NotEmpty)`), and verify the surviving child's inherited scale,
        // `quota_active` mirror, and `ContentionDeferred` behavior!
        {
            let cg_dp = create_cgroup(0, CgroupControllers::CPU | CgroupControllers::MEMORY)
                .expect("B11-01 parent");
            let cg_dc = create_cgroup(
                cg_dp.id(),
                CgroupControllers::CPU | CgroupControllers::MEMORY,
            )
            .expect("B11-01 child");
            struct DelCleanup {
                p: CgroupArc,
                c: CgroupArc,
                pinned: bool,
            }
            impl Drop for DelCleanup {
                fn drop(&mut self) {
                    if self.pinned {
                        self.c.stats.mem_pinned.fetch_sub(1, Ordering::AcqRel);
                    }
                    let _ = self.p.set_frozen(false);
                    let _ = self.p.set_limit(CgroupLimits {
                        cpu_max: Some((u64::MAX, 100_000)),
                        ..Default::default()
                    });
                    let _ = delete_cgroup(self.c.id());
                    let _ = delete_cgroup(self.p.id());
                }
            }
            let _ = cg_dc
                .stats
                .mem_pinned
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                    Some(v.saturating_add(1))
                });
            let mut del_guard = DelCleanup {
                p: cg_dp.clone(),
                c: cg_dc.clone(),
                pinned: true,
            };
            let mut hook_ran = false;
            let del_res = delete_cgroup_with_tentative_hook(cg_dc.id(), || {
                hook_ran = true;
                assert!(
                    cg_dc.deleted.load(Ordering::Acquire),
                    "child must be tentatively deleted inside B11-01 hook"
                );
                cg_dp
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(300),
                            cpu_max: Some((500, 100_000)),
                            ..Default::default()
                        },
                        || (25_000_000, 25_000_000),
                    )
                    .expect("publish weight + quota while child tentatively deleted");
                cg_dp
                    .set_frozen(true)
                    .expect("freeze parent while child tentatively deleted");
                assert_eq!(
                    cg_dc.set_frozen(true),
                    Err(CgroupError::NotFound),
                    "direct set_frozen on tentatively-deleted child returns NotFound after arming mirror"
                );
                assert_eq!(
                    cgroup_has_active_quota_or_frozen_lockfree(cg_dc.id()),
                    Ok(true),
                    "tentatively-deleted child must still receive subtree mirror updates (B11-01)"
                );
            });
            assert!(hook_ran);
            assert_eq!(del_res, Err(CgroupError::NotEmpty));
            cg_dc.stats.mem_pinned.fetch_sub(1, Ordering::AcqRel);
            del_guard.pinned = false;
            assert!(!cg_dc.deleted.load(Ordering::Acquire));
            invalidate_weight_scale_cache_for_test(cg_dc.id());
            let scale_after = {
                let _reg_w = CGROUP_REGISTRY.write();
                let s = try_effective_committed_cpu_weight_scale(cg_dc.id());
                assert!(
                    matches!(
                        charge_cgroup_exec_split(cg_dc.id(), 400_000, 100_000, 10_000_000),
                        CpuQuotaStatus::ContentionDeferred(_)
                    ),
                    "surviving child after failed delete must return ContentionDeferred under active quota/freeze (B11-01 / C12-m1)"
                );
                s
            };
            assert_eq!(
                scale_after.map(|(s, _)| s),
                Some(300),
                "surviving child after failed delete must retain Phase-1 inherited weight scale 300 (B11-01 / C12-m1)"
            );
            assert_eq!(
                cgroup_has_active_quota_or_frozen_lockfree(cg_dc.id()),
                Ok(true)
            );
            cg_dp.set_frozen(false).expect("thaw B11-01 parent");
            cg_dp
                .set_limit(CgroupLimits {
                    cpu_max: Some((u64::MAX, 100_000)),
                    ..Default::default()
                })
                .expect("clear B11-01 parent quota");
            assert_eq!(
                cgroup_has_active_quota_or_frozen_lockfree(cg_dc.id()),
                Ok(false),
                "clearing parent quota and freeze must return surviving child mirror to Ok(false)"
            );
            drop(del_guard);
        }

        // C12-m2 / B11-05: Targeted 256-entry `WEIGHT_GEN_PUB_MONO` ring collision
        // rollback regression. Establish committed `(mono0, seq0, true)` at gen `g0`,
        // advance to `g0 + 255`, stage an aborting publication at `g0 + 256`
        // colliding on the exact same ring index, panic after staging, and verify
        // `g0`'s timestamp, sequence, and committed status are restored bit-for-bit!
        {
            let cg_ring = create_cgroup(0, CgroupControllers::CPU).expect("B11-05 ring cgroup");
            struct RingCleanup(CgroupId);
            impl Drop for RingCleanup {
                fn drop(&mut self) {
                    let _ = delete_cgroup(self.0);
                }
            }
            let _ring_cleanup = RingCleanup(cg_ring.id());
            let mut verified_ring_restore = false;
            for attempt in 0..16u32 {
                let base_w = if attempt % 2 == 0 { 120 } else { 125 };
                // Strictly increasing, nonoverlapping timestamp window per attempt
                // so canonical timestamp clamping never breaks retries (`C32-M1`).
                let base_ts = 77_000_000u64 + (attempt as u64) * 10_000_000;
                let mono0 = base_ts;
                let pad_ts = base_ts + 1_000_000;
                let collide_ts = base_ts + 5_000_000;
                let g0_captured = AtomicU64::new(0);
                cg_ring
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(base_w),
                            ..Default::default()
                        },
                        || {
                            g0_captured.store(cpu_weight_commit_stage(), Ordering::Release);
                            (mono0, mono0)
                        },
                    )
                    .expect("publish base gen g0");
                let g0 = g0_captured.load(Ordering::Acquire);
                let Some((got_mono0, seq0, true)) = weight_gen_staged_pub_info(g0) else {
                    continue;
                };
                if got_mono0 != mono0 {
                    continue;
                }
                let mut toggle = false;
                while cpu_weight_generation() < g0 + (WEIGHT_GEN_PUB_MONO_CAP as u64 - 1) {
                    toggle = !toggle;
                    let w = if toggle { 121 } else { 122 };
                    cg_ring
                        .set_limit_with_clock(
                            CgroupLimits {
                                cpu_weight: Some(w),
                                ..Default::default()
                            },
                            || (pad_ts, pad_ts),
                        )
                        .expect("advance gen toward ring collision");
                }
                if cpu_weight_generation() != g0 + (WEIGHT_GEN_PUB_MONO_CAP as u64 - 1) {
                    continue;
                }
                let staged_gen_seen = std::sync::atomic::AtomicU64::new(0);
                let staged_seq_seen = std::sync::atomic::AtomicU64::new(0);
                let in_hook_staged = std::sync::Mutex::new(None);
                let in_hook_old = std::sync::Mutex::new(None);
                let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = cg_ring.set_limit_with_clock_and_hooks(
                        CgroupLimits {
                            cpu_weight: Some(130),
                            ..Default::default()
                        },
                        || (collide_ts, collide_ts),
                        || {},
                        || {
                            let sg = cpu_weight_commit_stage();
                            let ss = weight_active_pub_seq();
                            staged_gen_seen.store(sg, Ordering::Release);
                            staged_seq_seen.store(ss, Ordering::Release);
                            *in_hook_staged.lock().unwrap() = weight_gen_staged_pub_info(sg);
                            *in_hook_old.lock().unwrap() = weight_gen_staged_pub_info(g0);
                            panic!("inject B11-05 ring collision abort");
                        },
                    );
                }));
                assert!(panic_res.is_err());
                let sg = staged_gen_seen.load(Ordering::Acquire);
                let ss = staged_seq_seen.load(Ordering::Acquire);
                if sg == g0 + (WEIGHT_GEN_PUB_MONO_CAP as u64) {
                    assert_eq!(
                        *in_hook_staged.lock().unwrap(),
                        Some((collide_ts, ss, false)),
                        "colliding staged gen g0+256 must occupy the ring slot before abort"
                    );
                    assert_eq!(
                        *in_hook_old.lock().unwrap(),
                        Some((mono0, seq0, true)),
                        "colliding staged gen g0+256 must keep g0's committed timestamp visible via shadow fields until commit/rollback (B21-03)"
                    );
                    let _pub_guard = CPU_WEIGHT_PUBLISH_LOCK.lock();
                    if cpu_weight_generation() == sg - 1 {
                        assert_eq!(
                            weight_gen_staged_pub_info(g0),
                            Some((mono0, seq0, true)),
                            "aborting g0+256 must restore g0 timestamp, sequence, and committed status bit-for-bit (B11-05 / C12-m2)"
                        );
                        assert_eq!(
                            weight_gen_staged_pub_info(sg),
                            None,
                            "aborted g0+256 must no longer appear in WEIGHT_GEN_PUB_MONO"
                        );
                        verified_ring_restore = true;
                        break;
                    }
                }
            }
            assert!(
                verified_ring_restore,
                "B11-05 256-entry ring collision rollback regression must execute"
            );
        }

        // B-04 & B-08:
        // (1) Lowering an active quota below accumulated usage while previously
        //     eligible MUST immediately throttle and return `true` to trigger
        //     CPU rescheduling (`B-04`).
        // (2) Exceeding quota at `now_ns == 0` MUST preserve `throttled_ns`
        //     both mid-period (snapshot) and after finalization (`B-08`).
        {
            let q = CpuQuotaState::new();
            let now_ns = crate::get_ticks().saturating_mul(1_000_000);
            assert!(!q.apply_limit(40_000, 100_000));
            let res = q.charge_blocking_debt(30_000_000, now_ns);
            assert_eq!(res, 0);
            assert!(q.try_check_throttled(now_ns).is_none());
            // Lower quota from 40ms to 20ms while 30ms already consumed:
            assert!(
                q.apply_limit(20_000, 100_000),
                "lowering active quota below accumulated usage must immediately trigger throttle kick (B-04)"
            );
            let until = q.try_check_throttled(now_ns).expect(
                "cgroup must be immediately throttled after lowering quota below usage (B-04)",
            );
            assert!(until > now_ns);
            let (_, nr_throttled, _) = q.snapshot_stats();
            assert_eq!(nr_throttled, 1);

            // B-08 / C29-m4 / B29-12: throttle beginning at timestamp zero
            // preserves duration statistics through the production snapshot
            // calculation AND maintains balanced `ACTIVE_CPU_QUOTA_COUNT`!
            let active_before = ACTIVE_CPU_QUOTA_COUNT.load(Ordering::Acquire);
            {
                let q0 = CpuQuotaState::new();
                assert!(!q0.apply_limit(10_000, 100_000));
                assert_eq!(
                    ACTIVE_CPU_QUOTA_COUNT.load(Ordering::Acquire),
                    active_before + 1
                );
                {
                    let mut inner = q0.inner.lock();
                    let until0 = q0.charge_under_guard(&mut inner, 15_000_000, 0, false);
                    assert_eq!(until0, 100_000_000);
                    assert!(inner.throttled_active);
                    assert_eq!(inner.throttled_start_ns, 0);
                }
                // Exercise the production snapshot predicate directly at t = 50ms!
                assert_eq!(
                    q0.snapshot_stats_at(50_000_000),
                    (1, 1, 50_000_000),
                    "production snapshot_stats_at(50ms) for throttle starting at t=0 must report 50ms throttled_ns (B-08 / C29-m4)"
                );
                {
                    let mut inner = q0.inner.lock();
                    inner.finalize_throttle_segment(100_000_000);
                    assert!(!inner.throttled_active);
                    assert_eq!(
                        inner.throttled_ns, 100_000_000,
                        "throttle starting at timestamp 0 must record full 100ms throttled_ns (B-08)"
                    );
                }
            }
            assert_eq!(
                ACTIVE_CPU_QUOTA_COUNT.load(Ordering::Acquire),
                active_before,
                "balanced apply_limit + Drop must restore ACTIVE_CPU_QUOTA_COUNT (B29-12 / C29-m4)"
            );
        }

        reset_throttle_trackers_for_test();
    }
}
