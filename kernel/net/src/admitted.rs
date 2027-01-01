//! Aggregate-admitted retained containers for the socket subsystem.
//!
//! Stable `no_std` `BTreeMap`/`VecDeque` growth is infallible.  R180-11
//! requires every user-reachable retained socket allocation to reserve from
//! the whole-kernel heap ledger *before* allocation and before publication.
//! These containers grow detached backing storage under a reservation, then
//! replace the live backing without another allocation.  The old allocation
//! is destroyed before its lifetime charge is released.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::borrow::Borrow;
#[cfg(test)]
use core::cell::Cell;
use core::hash::{Hash, Hasher};
use core::ops::{Deref, DerefMut, Index, IndexMut, RangeBounds};
use core::sync::atomic::{AtomicU64, Ordering};

#[cfg(test)]
extern crate std;

use mm::fallible_map::{FallibleOrderedMap, PreparedOrderedMapBacking};
use mm::{
    try_reserve_heap, vec_charge_bytes, HeapAdmissionError, HeapCharge, HeapClass, HeapReservation,
    NsBudgetLease, NsByteBudget,
};

/// Allocation/admission failure for retained socket containers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum AdmittedAllocError {
    NoMemory,
    Arithmetic,
    Duplicate,
    CapacityInvariant,
}

/// Reserved, aggregate-admitted prefix space carried by every non-empty wire
/// owner. It covers Ethernet II plus the maximum IPv4 header (including one
/// VLAN tag) so a stateful L4 response can be encapsulated without a second
/// allocator request after TCP state becomes durable.
const WIRE_ENCAPSULATION_HEADROOM: usize = 80;

#[cfg(test)]
std::thread_local! {
    /// REVIEW FIX: fault injection is scoped to the invoking test
    /// thread. A process-global flag let parallel builders consume another
    /// test's injected failure and made both positive and negative assertions
    /// nondeterministic.
    static FAIL_NEXT_WIRE_ADMISSION: Cell<bool> = const { Cell::new(false) };
}

/// An owned serialized packet whose allocator backing remains aggregate-admitted
/// for its exact lifetime.
///
/// Production protocol builders must not return a merely fallible
/// `Vec<u8>`. A successful allocator request is charged to `SocketPayload`
/// before allocation, and the nested [`AdmittedVec`] destroys its backing before
/// releasing that charge. The type intentionally does not implement `Clone`:
/// every additional wire owner must pass through a fallible admitted copy.
pub struct WirePacket {
    bytes: AdmittedVec<u8>,
    start: usize,
    /// True when TCPv4 wire checksum computation was deferred until the L2/L3
    /// offload decision (`net-tcp-stack-11`), leaving bytes `[16..18]` zeroed.
    tcp_csum_deferred: bool,
}

impl WirePacket {
    pub(crate) const fn new() -> Self {
        Self {
            bytes: AdmittedVec::new(HeapClass::SocketPayload),
            start: 0,
            tcp_csum_deferred: false,
        }
    }

    fn test_admission_gate() -> Result<(), AdmittedAllocError> {
        #[cfg(test)]
        {
            // Hosted protocol tests predate the boot-time publisher. Keep the
            // production requirement unchanged while making each unit test
            // independently runnable.
            mm::publish_heap_budgets();
            if FAIL_NEXT_WIRE_ADMISSION.with(|fail_next| fail_next.replace(false)) {
                return Err(AdmittedAllocError::NoMemory);
            }
        }
        Ok(())
    }

    pub(crate) fn try_zeroed(len: usize) -> Result<Self, AdmittedAllocError> {
        Self::test_admission_gate()?;
        if len == 0 {
            return Ok(Self::new());
        }
        let allocation_len = WIRE_ENCAPSULATION_HEADROOM
            .checked_add(len)
            .ok_or(AdmittedAllocError::Arithmetic)?;
        Ok(Self {
            bytes: AdmittedVec::try_zeroed(HeapClass::SocketPayload, allocation_len)?,
            start: WIRE_ENCAPSULATION_HEADROOM,
            tcp_csum_deferred: false,
        })
    }

    pub(crate) fn try_copy_from_slice(source: &[u8]) -> Result<Self, AdmittedAllocError> {
        let mut packet = Self::try_zeroed(source.len())?;
        packet.as_mut_slice().copy_from_slice(source);
        Ok(packet)
    }

    #[cfg(any(test, not(target_os = "none")))]
    pub fn try_copy_from_slice_for_test(source: &[u8]) -> Option<Self> {
        Self::try_copy_from_slice(source).ok()
    }

    /// Allocate one exact packet and copy all parts into it without any later
    /// heap growth. Arithmetic overflow and admission failure both fail closed.
    pub(crate) fn try_from_slices(parts: &[&[u8]]) -> Result<Self, AdmittedAllocError> {
        let total = parts.iter().try_fold(0usize, |total, part| {
            total
                .checked_add(part.len())
                .ok_or(AdmittedAllocError::Arithmetic)
        })?;
        let mut packet = Self::try_zeroed(total)?;
        let mut offset = 0usize;
        for part in parts {
            let end = offset + part.len();
            packet.as_mut_slice()[offset..end].copy_from_slice(part);
            offset = end;
        }
        Ok(packet)
    }

    /// Prepend discontiguous protocol headers into the already admitted
    /// encapsulation reserve. This method performs no allocation and therefore
    /// cannot invalidate an L4 transaction that committed after constructing
    /// this packet.
    pub(crate) fn try_prepend_from_slices(
        &mut self,
        parts: &[&[u8]],
    ) -> Result<(), AdmittedAllocError> {
        let prefix_len = parts.iter().try_fold(0usize, |total, part| {
            total
                .checked_add(part.len())
                .ok_or(AdmittedAllocError::Arithmetic)
        })?;
        if prefix_len > self.start {
            return Err(AdmittedAllocError::CapacityInvariant);
        }
        let new_start = self.start - prefix_len;
        let mut offset = new_start;
        for part in parts {
            let end = offset + part.len();
            self.bytes.as_mut_slice()[offset..end].copy_from_slice(part);
            offset = end;
        }
        self.start = new_start;
        Ok(())
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes.as_slice()[self.start..]
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.bytes.as_mut_slice()[self.start..]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.bytes.len().saturating_sub(self.start)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub(crate) fn tcp_csum_deferred(&self) -> bool {
        self.tcp_csum_deferred
    }

    #[inline]
    pub(crate) fn set_tcp_csum_deferred(&mut self, deferred: bool) {
        self.tcp_csum_deferred = deferred;
    }

    #[cfg(test)]
    pub(crate) fn fail_next_admission_for_test() {
        FAIL_NEXT_WIRE_ADMISSION.with(|fail_next| fail_next.set(true));
    }

    #[cfg(test)]
    pub(crate) fn charged_bytes_for_test(&self) -> usize {
        self.bytes.charged_bytes_for_test()
    }
}

impl Default for WirePacket {
    fn default() -> Self {
        Self::new()
    }
}

impl Deref for WirePacket {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for WirePacket {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl AsRef<[u8]> for WirePacket {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl core::fmt::Debug for WirePacket {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("WirePacket").field(&self.as_slice()).finish()
    }
}

impl PartialEq for WirePacket {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for WirePacket {}

impl From<HeapAdmissionError> for AdmittedAllocError {
    fn from(error: HeapAdmissionError) -> Self {
        match error {
            HeapAdmissionError::ArithmeticOverflow => Self::Arithmetic,
            HeapAdmissionError::NotPublished
            | HeapAdmissionError::GlobalLimit
            | HeapAdmissionError::ClassLimit
            | HeapAdmissionError::OwnerLimit
            | HeapAdmissionError::OwnerClassLimit
            | HeapAdmissionError::BlockingIoOwnerLimit
            | HeapAdmissionError::UidLimit
            | HeapAdmissionError::UidClassLimit
            | HeapAdmissionError::BlockingIoUidLimit
            | HeapAdmissionError::UidDomainLimit
            | HeapAdmissionError::AllocationFailed => Self::NoMemory,
            HeapAdmissionError::CorruptState => Self::CapacityInvariant,
        }
    }
}

#[inline]
fn growth_target(current: usize, required: usize) -> Result<usize, AdmittedAllocError> {
    if required <= current {
        return Ok(current);
    }
    // Amortize normal growth, but callers retry the exact requirement if the
    // larger reservation is rejected.  Admission therefore never reduces the
    // logical socket/backlog/window contract merely to obtain spare capacity.
    let doubled = current
        .max(4)
        .checked_mul(2)
        .ok_or(AdmittedAllocError::Arithmetic)?;
    Ok(required.max(doubled))
}

fn reserve_vec<T>(
    class: HeapClass,
    capacity: usize,
) -> Result<HeapReservation, AdmittedAllocError> {
    let bytes = vec_charge_bytes::<T>(capacity)?;
    Ok(try_reserve_heap(class, bytes)?)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CapacityPlan {
    class: HeapClass,
    required: usize,
    preferred: usize,
}

impl CapacityPlan {
    #[inline]
    pub(crate) fn required(self) -> usize {
        self.required
    }

    #[inline]
    pub(crate) fn preferred(self) -> usize {
        self.preferred
    }

    #[inline]
    pub(crate) fn class(self) -> HeapClass {
        self.class
    }
}

fn capacity_plan(
    class: HeapClass,
    len: usize,
    capacity: usize,
    additional: usize,
) -> Result<Option<CapacityPlan>, AdmittedAllocError> {
    let required = len
        .checked_add(additional)
        .ok_or(AdmittedAllocError::Arithmetic)?;
    if required <= capacity {
        return Ok(None);
    }
    Ok(Some(CapacityPlan {
        class,
        required,
        preferred: growth_target(capacity, required)?,
    }))
}

/// Detached aggregate-admitted `Vec` capacity. Allocation and ledger
/// reservation happen before the live owner is borrowed; installation only
/// moves elements and swaps already-owned backing.
///
/// D3 NETNS-SUBBUDGET-1: when the owning [`AdmittedVec`] carries a per-owner
/// [`NsByteBudget`], the matching [`NsBudgetLease`] is attached here BEFORE
/// installation, so a rejected lease drops the whole prepared object and its
/// class reservation rolls back with it (failure-atomic dual admission).
pub(crate) struct PreparedAdmittedVecCapacity<T> {
    values: Vec<T>,
    reservation: HeapReservation,
    ns_lease: Option<NsBudgetLease>,
}

/// Obsolete `Vec` backing and its matching charge. Callers that install under a
/// spin lock retain this owner until every relevant lock/IRQ guard is gone.
#[must_use = "retired admitted Vec backing must be dropped outside metadata locks"]
pub(crate) struct RetiredAdmittedVecCapacity<T> {
    _values: Vec<T>,
    _charge: Option<HeapCharge>,
    _ns_lease: Option<NsBudgetLease>,
}

impl<T> PreparedAdmittedVecCapacity<T> {
    pub(crate) fn try_from_plan(plan: CapacityPlan) -> Result<Self, AdmittedAllocError> {
        match Self::try_new(plan.class(), plan.preferred()) {
            Ok(prepared) => Ok(prepared),
            Err(error) if plan.preferred() != plan.required() => {
                Self::try_new(plan.class(), plan.required()).map_err(|_| error)
            }
            Err(error) => Err(error),
        }
    }

    pub(crate) fn try_new(class: HeapClass, target: usize) -> Result<Self, AdmittedAllocError> {
        let mut reservation = reserve_vec::<T>(class, target)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(target)
            .map_err(|_| AdmittedAllocError::NoMemory)?;
        reservation.resize(vec_charge_bytes::<T>(values.capacity())?)?;
        Ok(Self {
            values,
            reservation,
            ns_lease: None,
        })
    }

    pub(crate) fn capacity(&self) -> usize {
        self.values.capacity()
    }

    /// D3 NETNS-SUBBUDGET-1: attach the per-owner lease mirroring this
    /// prepared backing's class reservation. Must cover exactly
    /// `self.reservation.bytes()`; installation rejects a budgeted owner
    /// whose prepared capacity arrives without a lease.
    pub(crate) fn attach_ns_lease(&mut self, lease: NsBudgetLease) {
        debug_assert!(
            self.ns_lease.is_none(),
            "prepared admitted Vec capacity double-leased"
        );
        self.ns_lease = Some(lease);
    }
}

/// Detached aggregate-admitted ordered-map capacity.
pub(crate) struct PreparedAdmittedMapCapacity<K: Ord, V> {
    backing: PreparedOrderedMapBacking<K, V>,
    reservation: HeapReservation,
}

/// Obsolete ordered-map backing and its matching charge.
#[must_use = "retired admitted map backing must be dropped outside metadata locks"]
pub(crate) struct RetiredAdmittedMapCapacity<K: Ord, V> {
    _backing: PreparedOrderedMapBacking<K, V>,
    _charge: Option<HeapCharge>,
}

impl<K: Ord, V> PreparedAdmittedMapCapacity<K, V> {
    pub(crate) fn try_from_plan(plan: CapacityPlan) -> Result<Self, AdmittedAllocError> {
        match Self::try_new(plan.class(), plan.preferred()) {
            Ok(prepared) => Ok(prepared),
            Err(error) if plan.preferred() != plan.required() => {
                Self::try_new(plan.class(), plan.required()).map_err(|_| error)
            }
            Err(error) => Err(error),
        }
    }

    pub(crate) fn try_new(class: HeapClass, target: usize) -> Result<Self, AdmittedAllocError> {
        let mut reservation = reserve_vec::<(K, V)>(class, target)?;
        let backing = FallibleOrderedMap::try_prepare_backing_exact(target)
            .map_err(|_| AdmittedAllocError::NoMemory)?;
        reservation.resize(vec_charge_bytes::<(K, V)>(backing.capacity())?)?;
        Ok(Self {
            backing,
            reservation,
        })
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.backing.capacity()
    }
}

/// A retained `Vec` whose backing allocation owns a whole-heap charge.
///
/// `values` is deliberately declared before `charge` and `ns_lease`: Rust
/// drops fields in declaration order, so the allocator backing is gone before
/// either ledger (class charge, per-owner budget lease) releases its bytes on
/// final destruction.
pub struct AdmittedVec<T> {
    values: Vec<T>,
    charge: Option<HeapCharge>,
    class: HeapClass,
    /// D3 NETNS-SUBBUDGET-1: optional per-owner byte budget. When present,
    /// every growth takes a dual lease (class reservation + owner budget)
    /// and the live backing keeps the lease in `ns_lease`.
    budget: Option<Arc<NsByteBudget>>,
    ns_lease: Option<NsBudgetLease>,
    #[cfg(test)]
    fail_next_growth: bool,
}

impl<T> AdmittedVec<T> {
    pub(crate) const fn new(class: HeapClass) -> Self {
        Self {
            values: Vec::new(),
            charge: None,
            class,
            budget: None,
            ns_lease: None,
            #[cfg(test)]
            fail_next_growth: false,
        }
    }

    /// D3 NETNS-SUBBUDGET-1: a Vec whose growth charges BOTH the shared
    /// class ledger and the given per-owner byte budget. The budget limit is
    /// a ceiling, not an entitlement — class exhaustion can still reject
    /// growth below the owner's limit.
    pub(crate) fn with_ns_budget(class: HeapClass, budget: Arc<NsByteBudget>) -> Self {
        Self {
            values: Vec::new(),
            charge: None,
            class,
            budget: Some(budget),
            ns_lease: None,
            #[cfg(test)]
            fail_next_growth: false,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Detach the backing allocation of an empty `AdmittedVec` so the caller can
    /// drop its retained capacity and `HeapClass` charge outside any spinlock.
    pub(crate) fn take_empty_backing(&mut self) -> Option<Self> {
        if !self.values.is_empty() || self.values.capacity() == 0 {
            return None;
        }
        let mut empty = Self::new(self.class);
        empty.budget = self.budget.clone();
        Some(core::mem::replace(self, empty))
    }

    #[cfg(test)]
    pub(crate) fn backing_capacity(&self) -> usize {
        self.values.capacity()
    }

    /// Snapshot a detached growth request without allocating. This is the only
    /// part called while a metadata lock is held; preparation follows after the
    /// lock is released and publication revalidates the live length/capacity.
    pub(crate) fn capacity_plan_for(
        &mut self,
        additional: usize,
    ) -> Result<Option<CapacityPlan>, AdmittedAllocError> {
        #[cfg(test)]
        if core::mem::take(&mut self.fail_next_growth) {
            return Err(AdmittedAllocError::NoMemory);
        }
        capacity_plan(
            self.class,
            self.values.len(),
            self.values.capacity(),
            additional,
        )
    }

    /// Install prepared backing without freeing the obsolete allocation.
    pub(crate) fn install_prepared_deferred(
        &mut self,
        mut prepared: PreparedAdmittedVecCapacity<T>,
    ) -> Result<RetiredAdmittedVecCapacity<T>, AdmittedAllocError> {
        // D3 NETNS-SUBBUDGET-1: a budgeted owner only accepts backing that
        // carries its matching lease, and an unbudgeted owner never accepts
        // a leased one — either mismatch means the dual accounting would
        // diverge, so refuse the install (fail-closed).
        if prepared.values.capacity() < self.values.len()
            || prepared.reservation.class() != self.class
            || self.budget.is_some() != prepared.ns_lease.is_some()
        {
            return Err(AdmittedAllocError::CapacityInvariant);
        }
        // Admission conversion is fallible when the shared ledger detects a
        // corrupted reservation. Propagate the failure so an attacker cannot
        // turn a recoverable growth/publication error into a kernel abort.
        let replacement_charge = prepared
            .reservation
            .commit()
            .map_err(|_| AdmittedAllocError::CapacityInvariant)?;
        let mut old_values = core::mem::take(&mut self.values);
        for value in old_values.drain(..) {
            prepared.values.push(value);
        }
        self.values = prepared.values;
        let old_charge = self.charge.replace(replacement_charge);
        // The retiring lease must outlive the retiring backing exactly like
        // the retiring class charge does: both ride in the Retired owner and
        // release together once every relevant lock/IRQ guard is gone.
        let old_ns_lease = core::mem::replace(&mut self.ns_lease, prepared.ns_lease.take());
        Ok(RetiredAdmittedVecCapacity {
            _values: old_values,
            _charge: old_charge,
            _ns_lease: old_ns_lease,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.values
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.values
    }

    #[inline]
    pub(crate) fn iter(&self) -> core::slice::Iter<'_, T> {
        self.values.iter()
    }

    #[inline]
    pub(crate) fn iter_mut(&mut self) -> core::slice::IterMut<'_, T> {
        self.values.iter_mut()
    }

    #[inline]
    pub(crate) fn front(&self) -> Option<&T> {
        self.values.first()
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.values.get_mut(index)
    }

    /// Ensure `additional` elements can be published without allocation.
    pub(crate) fn ensure_capacity_for(
        &mut self,
        additional: usize,
    ) -> Result<(), AdmittedAllocError> {
        let Some(plan) = self.capacity_plan_for(additional)? else {
            return Ok(());
        };
        let mut prepared = PreparedAdmittedVecCapacity::try_from_plan(plan)?;
        if let Some(budget) = &self.budget {
            // D3 NETNS-SUBBUDGET-1: dual lease — the per-owner budget
            // mirrors the class reservation byte-for-byte. On rejection
            // `prepared` drops here and its reservation Drop rolls the class
            // ledger back, so neither ledger retains a phantom charge
            // (failure-atomic). Realloc peak (old charge + new reservation
            // coexisting until the Retired owner drops) is charged to the
            // budget the same way it is to the class.
            //
            // Deliberate fail-closed asymmetry (round-6 review): the class
            // path retries at plan.required() when preferred fails, but a
            // budget rejection of the realized (preferred) capacity is NOT
            // retried at required — growth near the budget edge rejects
            // slightly early rather than adding a second lease path. This
            // only ever rejects MORE, never over-admits.
            let lease = budget
                .try_lease(prepared.reservation.bytes())
                .map_err(|_| AdmittedAllocError::NoMemory)?;
            prepared.attach_ns_lease(lease);
        }
        match self.install_prepared_deferred(prepared) {
            Ok(retired) => {
                drop(retired);
                Ok(())
            }
            Err(_) => Err(AdmittedAllocError::CapacityInvariant),
        }
    }

    /// Publish one element after `ensure_capacity_for(1)`.
    pub(crate) fn push_reserved(&mut self, value: T) -> Result<(), T> {
        if self.values.len() == self.values.capacity() {
            return Err(value);
        }
        self.values.push(value);
        Ok(())
    }

    pub(crate) fn try_push(&mut self, value: T) -> Result<(), (AdmittedAllocError, T)> {
        if let Err(error) = self.ensure_capacity_for(1) {
            return Err((error, value));
        }
        self.push_reserved(value)
            .map_err(|value| (AdmittedAllocError::CapacityInvariant, value))
    }

    /// Publish at a sorted/queue position after capacity preparation.
    pub(crate) fn insert_reserved(&mut self, index: usize, value: T) -> Result<(), T> {
        if index > self.values.len() || self.values.len() == self.values.capacity() {
            return Err(value);
        }
        self.values.insert(index, value);
        Ok(())
    }

    #[inline]
    pub(crate) fn remove(&mut self, index: usize) -> Option<T> {
        if index < self.values.len() {
            Some(self.values.remove(index))
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn pop_front(&mut self) -> Option<T> {
        self.remove(0)
    }

    /// Remove the first `count` elements in a single O(N) memmove (or O(1)
    /// when `count >= len`), avoiding O(N^2) byte-by-byte `pop_front()` loops.
    #[inline]
    pub(crate) fn drain_prefix(&mut self, count: usize) {
        let n = count.min(self.values.len());
        if n == 0 {
            return;
        }
        if n == self.values.len() {
            self.values.clear();
        } else {
            self.values.drain(..n);
        }
    }

    #[inline]
    pub(crate) fn pop(&mut self) -> Option<T> {
        self.values.pop()
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.values.clear();
    }

    #[inline]
    pub(crate) fn retain<F>(&mut self, keep: F)
    where
        F: FnMut(&T) -> bool,
    {
        self.values.retain(keep);
    }

    #[cfg(test)]
    pub(crate) fn fail_next_growth_for_test(&mut self) {
        self.fail_next_growth = true;
    }

    #[cfg(test)]
    pub(crate) fn charged_bytes_for_test(&self) -> usize {
        self.charge.as_ref().map_or(0, HeapCharge::bytes)
    }
}

impl<T: Copy> AdmittedVec<T> {
    pub(crate) fn try_copy_from_slice(
        class: HeapClass,
        source: &[T],
    ) -> Result<Self, AdmittedAllocError> {
        let mut out = Self::new(class);
        out.ensure_capacity_for(source.len())?;
        out.values.extend_from_slice(source);
        Ok(out)
    }

    pub(crate) fn try_extend_from_slice(&mut self, source: &[T]) -> Result<(), AdmittedAllocError> {
        self.ensure_capacity_for(source.len())?;
        self.values.extend_from_slice(source);
        Ok(())
    }
}

impl AdmittedVec<u8> {
    pub(crate) fn try_zeroed(class: HeapClass, len: usize) -> Result<Self, AdmittedAllocError> {
        let mut out = Self::new(class);
        out.ensure_capacity_for(len)?;
        out.values.resize(len, 0);
        Ok(out)
    }
}

impl<T> Deref for AdmittedVec<T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

impl<T> Index<usize> for AdmittedVec<T> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        &self.values[index]
    }
}

impl<T> IndexMut<usize> for AdmittedVec<T> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.values[index]
    }
}

impl<'a, T> IntoIterator for &'a AdmittedVec<T> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut AdmittedVec<T> {
    type Item = &'a mut T;
    type IntoIter = core::slice::IterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter_mut()
    }
}

impl<T: core::fmt::Debug> core::fmt::Debug for AdmittedVec<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AdmittedVec")
            .field("values", &self.values)
            .field("capacity", &self.values.capacity())
            .field("class", &self.class)
            .finish()
    }
}

/// A fallible ordered map with aggregate-admitted detached capacity growth.
///
/// As with `AdmittedVec`, map backing is declared before its charge so final
/// destruction deallocates before releasing admission.
pub(crate) struct AdmittedMap<K: Ord, V> {
    map: FallibleOrderedMap<K, V>,
    charge: Option<HeapCharge>,
    class: HeapClass,
    #[cfg(test)]
    fail_next_growth: bool,
}

impl<K: Ord, V> AdmittedMap<K, V> {
    pub(crate) const fn new(class: HeapClass) -> Self {
        Self {
            map: FallibleOrderedMap::new(),
            charge: None,
            class,
            #[cfg(test)]
            fail_next_growth: false,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub(crate) fn capacity_plan_for(
        &mut self,
        additional: usize,
    ) -> Result<Option<CapacityPlan>, AdmittedAllocError> {
        #[cfg(test)]
        if core::mem::take(&mut self.fail_next_growth) {
            return Err(AdmittedAllocError::NoMemory);
        }
        capacity_plan(self.class, self.map.len(), self.map.capacity(), additional)
    }

    pub(crate) fn install_prepared_deferred(
        &mut self,
        prepared: PreparedAdmittedMapCapacity<K, V>,
    ) -> Result<RetiredAdmittedMapCapacity<K, V>, AdmittedAllocError> {
        if prepared.backing.capacity() < self.map.len()
            || prepared.reservation.class() != self.class
        {
            return Err(AdmittedAllocError::CapacityInvariant);
        }
        // Admission conversion is fallible when the shared ledger detects a
        // corrupted reservation. Propagate the failure instead of panicking
        // on a runtime publication path.
        let replacement_charge = prepared
            .reservation
            .commit()
            .map_err(|_| AdmittedAllocError::CapacityInvariant)?;
        let retired_backing = match self.map.replace_backing_deferred(prepared.backing) {
            Ok(retired) => retired,
            Err(_) => {
                drop(replacement_charge);
                return Err(AdmittedAllocError::CapacityInvariant);
            }
        };
        let old_charge = self.charge.replace(replacement_charge);
        Ok(RetiredAdmittedMapCapacity {
            _backing: retired_backing,
            _charge: old_charge,
        })
    }

    #[inline]
    pub(crate) fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.map.get(key)
    }

    #[inline]
    pub(crate) fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.map.get_mut(key)
    }

    #[inline]
    pub(crate) fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.map.contains_key(key)
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl DoubleEndedIterator<Item = (&K, &V)> {
        self.map.iter()
    }

    #[inline]
    pub(crate) fn iter_mut(&mut self) -> impl DoubleEndedIterator<Item = (&K, &mut V)> {
        self.map.iter_mut()
    }

    #[inline]
    pub(crate) fn values(&self) -> impl DoubleEndedIterator<Item = &V> {
        self.map.values()
    }

    #[inline]
    pub(crate) fn keys(&self) -> impl DoubleEndedIterator<Item = &K> {
        self.map.keys()
    }

    #[inline]
    pub(crate) fn range<R>(&self, range: R) -> impl DoubleEndedIterator<Item = (&K, &V)>
    where
        R: RangeBounds<K>,
    {
        self.map.range(range)
    }

    #[inline]
    pub(crate) fn range_mut<R>(&mut self, range: R) -> impl DoubleEndedIterator<Item = (&K, &mut V)>
    where
        R: RangeBounds<K>,
    {
        self.map.range_mut(range)
    }

    #[inline]
    pub(crate) fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.map.remove(key)
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.map.clear();
    }

    #[inline]
    pub(crate) fn retain<F>(&mut self, keep: F)
    where
        F: FnMut(&K, &V) -> bool,
    {
        self.map.retain(keep);
    }

    #[inline]
    pub(crate) fn retain_range<R, F>(&mut self, range: R, keep: F) -> usize
    where
        R: RangeBounds<K>,
        F: FnMut(&K, &V) -> bool,
    {
        self.map.retain_range(range, keep)
    }

    /// Prepare/install backing for `additional` allocation-free publications.
    pub(crate) fn ensure_capacity_for(
        &mut self,
        additional: usize,
    ) -> Result<(), AdmittedAllocError> {
        let Some(plan) = self.capacity_plan_for(additional)? else {
            return Ok(());
        };
        let prepared = PreparedAdmittedMapCapacity::try_from_plan(plan)?;
        match self.install_prepared_deferred(prepared) {
            Ok(retired) => {
                drop(retired);
                Ok(())
            }
            Err(_) => Err(AdmittedAllocError::CapacityInvariant),
        }
    }

    /// Allocation-free unique insertion after capacity preparation.
    pub(crate) fn insert_unique_reserved(&mut self, key: K, value: V) -> Result<(), (K, V)> {
        self.map.insert_unique_reserved(key, value)
    }

    /// Fallible insertion for sites with no preceding external side effects.
    pub(crate) fn try_insert(
        &mut self,
        key: K,
        value: V,
    ) -> Result<Option<V>, (AdmittedAllocError, K, V)> {
        if self.map.contains_key(&key) {
            return self
                .map
                .try_insert(key, value)
                .map_err(|_| unreachable!("replacement cannot allocate"));
        }
        if let Err(error) = self.ensure_capacity_for(1) {
            return Err((error, key, value));
        }
        match self.map.insert_unique_reserved(key, value) {
            Ok(()) => Ok(None),
            Err((key, value)) => Err((AdmittedAllocError::Duplicate, key, value)),
        }
    }

    #[cfg(test)]
    pub(crate) fn fail_next_growth_for_test(&mut self) {
        self.fail_next_growth = true;
    }

    #[cfg(test)]
    pub(crate) fn charged_bytes_for_test(&self) -> usize {
        self.charge.as_ref().map_or(0, HeapCharge::bytes)
    }
}

impl<K: Ord + core::fmt::Debug, V: core::fmt::Debug> core::fmt::Debug for AdmittedMap<K, V> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AdmittedMap")
            .field("map", &self.map)
            .field("capacity", &self.map.capacity())
            .field("class", &self.class)
            .finish()
    }
}

/// Lazily-initialized per-boot secret seed for [`AdmittedHashMap`] and sharded
/// connection tables, preventing remote attackers from crafting hash-collision
/// floods into a single shard or probe chain.
static ADMITTED_HASH_SEED: AtomicU64 = AtomicU64::new(0);

/// Initialize the per-boot hash seed outside any leaf spinlock (e.g. during
/// network subsystem init or socket creation) so hot-path table lookups never
/// invoke the CSPRNG under a shard or counter lock.
pub(crate) fn init_admitted_hash_seed() -> u64 {
    let seed = ADMITTED_HASH_SEED.load(Ordering::Relaxed);
    if seed != 0 {
        return seed;
    }
    let mut buf = [0u8; 8];
    let fresh = if security::fill_random(&mut buf).is_ok() {
        u64::from_ne_bytes(buf)
    } else {
        // Mix stack/code address entropy when CSPRNG is not yet seeded so we
        // never permanently latch a fixed public constant under KASLR.
        let addr_entropy = (&ADMITTED_HASH_SEED as *const AtomicU64 as usize as u64)
            ^ (buf.as_ptr() as usize as u64).rotate_left(17);
        KeyedMixHasher::mix(0x517c_c1b7_2722_0a95 ^ addr_entropy)
    } | 1;
    match ADMITTED_HASH_SEED.compare_exchange(0, fresh, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => fresh,
        Err(existing) => existing,
    }
}

#[inline]
fn admitted_hash_seed() -> u64 {
    let seed = ADMITTED_HASH_SEED.load(Ordering::Relaxed);
    if seed != 0 {
        return seed;
    }
    init_admitted_hash_seed()
}

struct KeyedMixHasher {
    state: u64,
}

impl KeyedMixHasher {
    #[inline]
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn mix(mut x: u64) -> u64 {
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
}

impl Hasher for KeyedMixHasher {
    #[inline]
    fn finish(&self) -> u64 {
        Self::mix(self.state)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            self.state = Self::mix(self.state ^ word.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            let word = u64::from_ne_bytes(tail);
            self.state = Self::mix(
                self.state ^ word.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (rem.len() as u64),
            );
        }
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.state = Self::mix(self.state ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.state = Self::mix(self.state ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.state = Self::mix(self.state ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    }
}

/// Compute a keyed 64-bit hash suitable for both shard selection (top bits) and
/// intra-shard open-addressed probing (low bits).
#[inline]
pub(crate) fn admitted_hash_u64<T: Hash + ?Sized>(value: &T) -> u64 {
    let mut hasher = KeyedMixHasher::new(admitted_hash_seed());
    value.hash(&mut hasher);
    hasher.finish()
}

/// A fallible, aggregate-admitted open-addressed hash map with backward-shift
/// deletion (zero tombstones, O(1) average lookup/insert/remove, O(cap) zero-alloc
/// `retain`).
///
/// `slots` is declared before `charge` so final destruction deallocates backing
/// storage before releasing the `HeapClass` charge (R180-11).
pub(crate) struct AdmittedHashMap<K, V> {
    slots: Vec<Option<(K, V)>>,
    len: usize,
    charge: Option<HeapCharge>,
    class: HeapClass,
    #[cfg(test)]
    fail_next_growth: bool,
}

impl<K, V> AdmittedHashMap<K, V> {
    pub(crate) const fn new(class: HeapClass) -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
            charge: None,
            class,
            #[cfg(test)]
            fail_next_growth: false,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    fn max_entries_for_cap(cap: usize) -> usize {
        // Keep load factor <= 70% and strictly < cap so every probe chain
        // terminates at an empty `None` slot.
        (cap.saturating_mul(7)) / 10
    }

    fn required_table_cap(required_entries: usize) -> Result<usize, AdmittedAllocError> {
        if required_entries == 0 {
            return Ok(0);
        }
        let mut cap = 4usize;
        while Self::max_entries_for_cap(cap) < required_entries {
            cap = cap.checked_mul(2).ok_or(AdmittedAllocError::Arithmetic)?;
        }
        Ok(cap)
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.slots
            .iter()
            .filter_map(|slot| slot.as_ref().map(|(k, v)| (k, v)))
    }

    #[inline]
    pub(crate) fn values(&self) -> impl Iterator<Item = &V> {
        self.slots
            .iter()
            .filter_map(|slot| slot.as_ref().map(|(_, v)| v))
    }

    #[inline]
    pub(crate) fn keys(&self) -> impl Iterator<Item = &K> {
        self.slots
            .iter()
            .filter_map(|slot| slot.as_ref().map(|(k, _)| k))
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.len = 0;
        self.release_empty_backing();
    }

    /// Release retained backing storage and its `HeapClass` charge when the map
    /// is empty (allocation-free), ensuring burst traffic cannot permanently
    /// pin heap budget after connections drain.
    #[inline]
    fn release_empty_backing(&mut self) {
        if self.len != 0 || self.slots.is_empty() {
            return;
        }
        let old_slots = core::mem::take(&mut self.slots);
        let old_charge = self.charge.take();
        drop(old_slots);
        drop(old_charge);
    }

    #[cfg(test)]
    pub(crate) fn fail_next_growth_for_test(&mut self) {
        self.fail_next_growth = true;
    }

    #[cfg(test)]
    pub(crate) fn charged_bytes_for_test(&self) -> usize {
        self.charge.as_ref().map_or(0, HeapCharge::bytes)
    }
}

impl<K: Eq + Hash, V> AdmittedHashMap<K, V> {
    #[inline]
    fn find_slot<Q>(&self, key: &Q) -> Option<usize>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        if self.len == 0 || self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (admitted_hash_u64(key) as usize) & mask;
        loop {
            match &self.slots[idx] {
                Some((k, _)) if k.borrow() == key => return Some(idx),
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    #[inline]
    pub(crate) fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let idx = self.find_slot(key)?;
        self.slots[idx].as_ref().map(|(_, v)| v)
    }

    #[inline]
    pub(crate) fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let idx = self.find_slot(key)?;
        self.slots[idx].as_mut().map(|(_, v)| v)
    }

    #[inline]
    pub(crate) fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.find_slot(key).is_some()
    }

    /// Ensure backing storage can absorb `additional` unique insertions without
    /// allocating during publication. Growth reserves whole-heap admission
    /// before allocating detached storage and frees the old backing before
    /// releasing its charge.
    pub(crate) fn ensure_capacity_for(
        &mut self,
        additional: usize,
    ) -> Result<(), AdmittedAllocError> {
        #[cfg(test)]
        if core::mem::take(&mut self.fail_next_growth) {
            return Err(AdmittedAllocError::NoMemory);
        }
        let required = self
            .len
            .checked_add(additional)
            .ok_or(AdmittedAllocError::Arithmetic)?;
        if required <= Self::max_entries_for_cap(self.slots.len()) {
            return Ok(());
        }
        let target_cap = Self::required_table_cap(required)?;
        let mut reservation = reserve_vec::<Option<(K, V)>>(self.class, target_cap)?;
        let mut new_slots: Vec<Option<(K, V)>> = Vec::new();
        new_slots
            .try_reserve_exact(target_cap)
            .map_err(|_| AdmittedAllocError::NoMemory)?;
        reservation.resize(vec_charge_bytes::<Option<(K, V)>>(new_slots.capacity())?)?;
        let replacement_charge = reservation
            .commit()
            .map_err(|_| AdmittedAllocError::CapacityInvariant)?;
        for _ in 0..target_cap {
            new_slots.push(None);
        }
        let mask = target_cap - 1;
        let mut old_slots = core::mem::replace(&mut self.slots, new_slots);
        for entry in old_slots.drain(..).flatten() {
            let mut idx = (admitted_hash_u64(&entry.0) as usize) & mask;
            while self.slots[idx].is_some() {
                idx = (idx + 1) & mask;
            }
            self.slots[idx] = Some(entry);
        }
        let old_charge = self.charge.replace(replacement_charge);
        drop(old_slots);
        drop(old_charge);
        Ok(())
    }

    /// Allocation-free unique insertion after [`Self::ensure_capacity_for`].
    pub(crate) fn insert_unique_reserved(&mut self, key: K, value: V) -> Result<(), (K, V)> {
        if self.slots.is_empty() || self.len >= Self::max_entries_for_cap(self.slots.len()) {
            return Err((key, value));
        }
        let mask = self.slots.len() - 1;
        let mut idx = (admitted_hash_u64(&key) as usize) & mask;
        loop {
            match &self.slots[idx] {
                Some((existing, _)) if *existing == key => return Err((key, value)),
                Some(_) => idx = (idx + 1) & mask,
                None => {
                    self.slots[idx] = Some((key, value));
                    self.len += 1;
                    return Ok(());
                }
            }
        }
    }

    /// Fallible insert/replace (returns `Ok(Some(old))` on key replacement
    /// without allocating).
    pub(crate) fn try_insert(
        &mut self,
        key: K,
        value: V,
    ) -> Result<Option<V>, (AdmittedAllocError, K, V)> {
        if let Some(existing) = self.get_mut(&key) {
            return Ok(Some(core::mem::replace(existing, value)));
        }
        if let Err(error) = self.ensure_capacity_for(1) {
            return Err((error, key, value));
        }
        match self.insert_unique_reserved(key, value) {
            Ok(()) => Ok(None),
            Err((key, value)) => Err((AdmittedAllocError::Duplicate, key, value)),
        }
    }

    /// Fallibly shrink backing storage with hysteresis when load drops to
    /// `<= 12.5%` (cap >= 32), releasing empty tables immediately. On OOM or
    /// admission failure, silently retains the existing backing so removal /
    /// retention paths remain infallible.
    fn maybe_shrink(&mut self) {
        if self.len == 0 {
            self.release_empty_backing();
            return;
        }
        let cur_cap = self.slots.len();
        if cur_cap < 32 || self.len > cur_cap / 8 {
            return;
        }
        // Target ~25-35% post-shrink load so subsequent growth has >2x
        // hysteresis before hitting the 70% grow threshold.
        let Ok(target_cap) = Self::required_table_cap(self.len.saturating_mul(2)) else {
            return;
        };
        if target_cap >= cur_cap {
            return;
        }
        let Ok(mut reservation) = reserve_vec::<Option<(K, V)>>(self.class, target_cap) else {
            return;
        };
        let mut new_slots: Vec<Option<(K, V)>> = Vec::new();
        if new_slots.try_reserve_exact(target_cap).is_err() {
            return;
        }
        let Ok(actual_bytes) = vec_charge_bytes::<Option<(K, V)>>(new_slots.capacity()) else {
            return;
        };
        if reservation.resize(actual_bytes).is_err() {
            return;
        }
        let Ok(replacement_charge) = reservation.commit() else {
            return;
        };
        for _ in 0..target_cap {
            new_slots.push(None);
        }
        let mask = target_cap - 1;
        let mut old_slots = core::mem::replace(&mut self.slots, new_slots);
        for entry in old_slots.drain(..).flatten() {
            let mut idx = (admitted_hash_u64(&entry.0) as usize) & mask;
            while self.slots[idx].is_some() {
                idx = (idx + 1) & mask;
            }
            self.slots[idx] = Some(entry);
        }
        let old_charge = self.charge.replace(replacement_charge);
        drop(old_slots);
        drop(old_charge);
    }

    /// Remove and return the value for `key` in O(1) average time using
    /// backward-shift deletion (no tombstones).
    pub(crate) fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let mut hole = self.find_slot(key)?;
        let (_, removed) = self.slots[hole].take()?;
        self.len -= 1;

        if self.len == 0 {
            self.release_empty_backing();
            return Some(removed);
        }

        let mask = self.slots.len() - 1;
        let mut probe = (hole + 1) & mask;
        while let Some((ref k, _)) = self.slots[probe] {
            let natural = (admitted_hash_u64(k) as usize) & mask;
            let dist_probe = probe.wrapping_sub(natural) & mask;
            let dist_hole = hole.wrapping_sub(natural) & mask;
            if dist_hole < dist_probe {
                self.slots[hole] = self.slots[probe].take();
                hole = probe;
            }
            probe = (probe + 1) & mask;
        }
        self.maybe_shrink();
        Some(removed)
    }

    /// In-place `retain`: evaluates `keep` strictly once per entry, restores
    /// canonical linear-probing invariants in O(capacity), and releases or
    /// fallibly shrinks backing storage when occupancy falls below the
    /// hysteresis threshold.
    pub(crate) fn retain<F>(&mut self, mut keep: F)
    where
        F: FnMut(&K, &V) -> bool,
    {
        if self.len == 0 || self.slots.is_empty() {
            self.release_empty_backing();
            return;
        }
        let cap = self.slots.len();
        let mask = cap - 1;
        // Because load factor < 1, at least one empty slot exists before
        // removal; no existing entry's probe chain crosses `start`.
        let Some(start) = self.slots.iter().position(Option::is_none) else {
            return;
        };
        let mut removed_any = false;
        for step in 1..cap {
            let idx = (start + step) & mask;
            let drop_entry = match &self.slots[idx] {
                Some((k, v)) => !keep(k, v),
                None => false,
            };
            if drop_entry {
                self.slots[idx] = None;
                self.len -= 1;
                removed_any = true;
            }
        }
        if !removed_any {
            return;
        }
        if self.len == 0 {
            self.release_empty_backing();
            return;
        }
        // Re-seat surviving entries in clockwise order from `start`. Since
        // `start` was empty before removal, every surviving entry's natural
        // slot lies in `(start, idx]` and re-probing terminates at or before
        // `idx`, never colliding with unvisited slots.
        for step in 1..cap {
            let idx = (start + step) & mask;
            let Some(entry) = self.slots[idx].take() else {
                continue;
            };
            let mut probe = (admitted_hash_u64(&entry.0) as usize) & mask;
            while self.slots[probe].is_some() {
                probe = (probe + 1) & mask;
            }
            self.slots[probe] = Some(entry);
        }
        self.maybe_shrink();
    }
}

impl<K: core::fmt::Debug, V: core::fmt::Debug> core::fmt::Debug for AdmittedHashMap<K, V> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AdmittedHashMap")
            .field("len", &self.len)
            .field("capacity", &self.slots.len())
            .field("class", &self.class)
            .finish()
    }
}

/// Aggregate-admitted FIFO byte queue with an O(1) read cursor (`head`) to
/// avoid O(N) `memmove` shifts on every stream read (e.g. 4 KiB TCP loopback
/// reads draining a 64 KiB receive buffer).
///
/// The underlying `AdmittedVec<u8>` retains its exact pre-admitted heap charge
/// and compacts lazily only when `head` reaches `>= 32 KiB` (and half of the
/// buffered tail) or before growing capacity, keeping `len()` exact for window
/// and per-namespace receive-footprint accounting.
pub(crate) struct AdmittedByteQueue {
    buf: AdmittedVec<u8>,
    head: usize,
}

impl AdmittedByteQueue {
    pub(crate) const fn new(class: HeapClass) -> Self {
        Self {
            buf: AdmittedVec::new(class),
            head: 0,
        }
    }

    /// Detach drained backing without freeing it under the caller's metadata lock.
    /// Unread bytes must remain available until the transport consumes them.
    pub(crate) fn take_empty_backing(&mut self) -> Option<Self> {
        if !self.is_empty() {
            return None;
        }
        let mut empty = Self::new(self.buf.class);
        empty.buf.budget = self.buf.budget.clone();
        Some(core::mem::replace(self, empty))
    }

    #[cfg(test)]
    pub(crate) fn backing_capacity(&self) -> usize {
        self.buf.values.capacity()
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.buf.len().saturating_sub(self.head)
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.buf.as_slice()[self.head..]
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.buf.clear();
        self.head = 0;
    }

    #[inline]
    pub(crate) fn drain_prefix(&mut self, count: usize) {
        let take = count.min(self.len());
        if take == 0 {
            return;
        }
        self.head += take;
        if self.head >= self.buf.len() {
            self.buf.clear();
            self.head = 0;
        } else if self.head >= 32_768 && self.head.saturating_mul(2) >= self.buf.len() {
            self.buf.drain_prefix(self.head);
            self.head = 0;
        }
    }

    pub(crate) fn ensure_capacity_for(
        &mut self,
        additional: usize,
    ) -> Result<(), AdmittedAllocError> {
        if self.head > 0 && self.buf.len().saturating_add(additional) > self.buf.values.capacity() {
            self.buf.drain_prefix(self.head);
            self.head = 0;
        }
        self.buf.ensure_capacity_for(additional)
    }

    pub(crate) fn try_push(&mut self, value: u8) -> Result<(), (AdmittedAllocError, u8)> {
        if self.head > 0 && self.buf.len() >= self.buf.values.capacity() {
            self.buf.drain_prefix(self.head);
            self.head = 0;
        }
        self.buf.try_push(value)
    }

    pub(crate) fn try_extend_from_slice(
        &mut self,
        source: &[u8],
    ) -> Result<(), AdmittedAllocError> {
        if source.is_empty() {
            return Ok(());
        }
        if self.head > 0 && self.buf.len().saturating_add(source.len()) > self.buf.values.capacity()
        {
            self.buf.drain_prefix(self.head);
            self.head = 0;
        }
        self.buf.try_extend_from_slice(source)
    }

    #[cfg(test)]
    pub(crate) fn fail_next_growth_for_test(&mut self) {
        self.buf.fail_next_growth_for_test();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drained_byte_queue_detaches_backing_but_preserves_unread_data() {
        mm::publish_heap_budgets();
        let mut queue = AdmittedByteQueue::new(HeapClass::SocketPayload);
        queue.try_extend_from_slice(&[1, 2, 3, 4]).unwrap();
        queue.drain_prefix(2);
        assert!(queue.take_empty_backing().is_none());
        assert_eq!(queue.as_slice(), &[3, 4]);
        queue.drain_prefix(2);
        let old_capacity = queue.backing_capacity();
        assert!(old_capacity >= 4);
        let detached = queue.take_empty_backing().unwrap();
        assert_eq!(detached.backing_capacity(), old_capacity);
        assert_eq!(queue.backing_capacity(), 0);
        drop(detached);
        queue.try_extend_from_slice(&[5, 6]).unwrap();
        assert_eq!(queue.as_slice(), &[5, 6]);
    }

    #[test]
    fn wire_owner_reports_charge_and_fault_is_retryable() {
        mm::publish_heap_budgets();

        let packet = WirePacket::try_copy_from_slice(&[0x5a; 128])
            .expect("wire packet admission must succeed");
        let charged = packet.charged_bytes_for_test();
        assert!(
            charged > 128 + WIRE_ENCAPSULATION_HEADROOM,
            "allocator charge includes encapsulation reserve and bookkeeping slack"
        );
        assert_eq!(packet.as_slice(), &[0x5a; 128]);

        drop(packet);

        WirePacket::fail_next_admission_for_test();
        assert!(matches!(
            WirePacket::try_copy_from_slice(&[1, 2, 3, 4]),
            Err(AdmittedAllocError::NoMemory)
        ));
        assert_eq!(
            WirePacket::try_copy_from_slice(&[1, 2, 3, 4])
                .expect("one-shot admission fault must be retryable")
                .as_slice(),
            &[1, 2, 3, 4]
        );
    }

    #[test]
    fn multipart_bytes_and_in_place_prepend_are_exact() {
        let mut packet = WirePacket::try_from_slices(&[&[1, 2], &[3, 4, 5]])
            .expect("multipart packet admission");
        assert_eq!(packet.as_slice(), &[1, 2, 3, 4, 5]);

        packet
            .try_prepend_from_slices(&[&[0xaa, 0xbb], &[0xcc]])
            .expect("reserved-headroom prepend");
        assert_eq!(packet.as_slice(), &[0xaa, 0xbb, 0xcc, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn admitted_hash_map_insert_remove_retain_and_oom_invariants() {
        mm::publish_heap_budgets();
        let mut map: AdmittedHashMap<u64, u64> = AdmittedHashMap::new(HeapClass::SocketObject);
        assert!(map.is_empty());
        assert_eq!(map.capacity(), 0);
        assert_eq!(map.charged_bytes_for_test(), 0);

        // Growth failure leaves map untouched and retryable.
        map.fail_next_growth_for_test();
        assert!(matches!(
            map.try_insert(1, 10),
            Err((AdmittedAllocError::NoMemory, 1, 10))
        ));
        assert!(map.is_empty());

        // Populate across multiple doublings (0 -> 8 -> 16 -> ... -> 512).
        for k in 0..300u64 {
            assert_eq!(map.try_insert(k, k * 3).unwrap(), None);
        }
        assert_eq!(map.len(), 300);
        assert!(map.charged_bytes_for_test() > 0);
        for k in 0..300u64 {
            assert_eq!(map.get(&k), Some(&(k * 3)));
        }

        // Replacement preserves length and updates value without growing.
        let cap_before = map.capacity();
        assert_eq!(map.try_insert(42, 9999).unwrap(), Some(126));
        assert_eq!(map.len(), 300);
        assert_eq!(map.capacity(), cap_before);
        assert_eq!(map.get(&42), Some(&9999));

        // Remove every 3rd key (exercises backward-shift across probe chains and wrap-around).
        for k in (0..300u64).step_by(3) {
            let expected = if k == 42 { 9999 } else { k * 3 };
            assert_eq!(map.remove(&k), Some(expected));
        }
        assert_eq!(map.len(), 200);
        for k in 0..300u64 {
            if k % 3 == 0 {
                assert_eq!(map.get(&k), None);
            } else {
                assert_eq!(map.get(&k), Some(&(k * 3)));
            }
        }

        // Zero-allocation `retain`: predicate called exactly once per live entry.
        let mut visits = 0usize;
        map.retain(|k, _| {
            visits += 1;
            k % 2 == 0
        });
        assert_eq!(visits, 200);
        assert_eq!(map.len(), 100);
        for k in 0..300u64 {
            if k % 3 != 0 && k % 2 == 0 {
                assert_eq!(map.get(&k), Some(&(k * 3)));
            } else {
                assert_eq!(map.get(&k), None);
            }
        }

        // Re-insert removed keys and remove all remaining keys cleanly.
        for k in 0..300u64 {
            let _ = map.try_insert(k, k + 7).unwrap();
        }
        assert_eq!(map.len(), 300);
        for k in 0..300u64 {
            assert_eq!(map.remove(&k), Some(k + 7));
        }
        assert!(map.is_empty());
        assert_eq!(map.iter().count(), 0);
    }
}
